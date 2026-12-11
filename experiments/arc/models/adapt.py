"""Scaling to Adapt (Yan, Dong, An, Wu and Tian, arXiv 2611.38657): a latent world model whose predictor
cross-attends to K observed transitions of the same world, with frozen weights at deployment; read out to the
wrist angles.

Taken from the official code (github.com/yuhaoyan04/scaling-to-adapt, src/world_model_icl), under its own names
so that its weights would load, in the configuration of its continuous-control recipes (PointMass, Reacher:
data/experiment_result/protocols):

    model.py                   VisualEncoder (learned_cnn), CrossAttentionBlock and GenericLatentWorldModel with
                               continuous actions: a transition token from the two latents, a dilated CNN over the
                               two feature maps and the action (encode_context); the query token, one block of
                               cross-attention over the tokens, a learned null token when there is none, and the
                               residual predictor on the base and attended queries (predictor_features,
                               predict_latent); many queries sharing a context are attended together, as the
                               official frozen roll-outs do
    objective.py               generic_latent_world_model_loss: squared error to the successor latent, with its
                               gradient, plus 0.09 SIGReg of the query and successor latents; its SIGReg is
                               LeWorldModel's (lewm.SIGReg), which is all that the code shares with LeWM: the encoder
                               is the paper's own CNN, trained jointly from scratch (no pretrained LeWM)
    cli/train_world_model.py   AdamW (3e-4, decay 1e-4) at a constant rate, gradients clipped at 1, batch 64, one
                               K per step, validation every 500 steps
    data.py                    sample_transition_batch: the context of a query is transitions of its own world;
                               sample_training_context_count: K uniform over the integers (``uniform_integer``)

Deviations:
  * a world is an episode (one hidden disturbance), so the context of a query transition is the K transitions that
    precede it in its episode, K uniform in 0..history - 1 as every such K occurs when a prefix is traced
    (official: the first K of 256 records of other trajectories of the same environment; its continuous recipes
    draw K from 0, 1, 2, 4, ..., 256); every query of a batch has its own episode (official: 4 to 16 queries share
    one context); the frames that two transitions share are encoded once;
  * observations are single frames of 224 px brought to the official 64 px with antialiasing (official: frames
    rendered at 64 px, and for PointMass and Reacher a mosaic of two consecutive frames); ``image=224`` keeps the
    frames as they are, the encoder then pooling its features by 7 instead of 2;
  * the loss is the one-step objective of the grid and Continuous2D recipes (PointMass and Reacher: the two-step
    recursive one); 40000 steps, the registered default (continuous recipes: 80000);
  * the weights kept are those of the validation with the lowest held-out prediction loss at the largest context,
    on the scored transition (the Reacher recipe's ``max_context_prediction_mse``), divided by the variance of the
    target latents so that a contracting latent cannot win;
  * discrete actions, the other aggregators and backbones, the auxiliary decoders, the distance head and the
    planner are not part of this world model.

A full run (40000 steps of 64 episodes) is bound by reading 64 x (K + 2) frames of 224 px per step from the memory
map, not by the model (1.7 million parameters on 64 px frames): sized for 0.1 s a step in all, about an hour.
"""
from math import gcd
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cwm import io

from . import PREFIX, Readout, Set, World, images, lewm, split

SIZES = dict(image=64, hidden=64, dim=128, context=128, spatial=8, heads=8, layers=1, feedforward=256, dropout=.1,
             groups=8)


class VisualEncoder(nn.Module):
    """Images (n, 3, H, W) in [0, 1] to feature maps (n, hidden, s, s) (``features``) and latents (``project``)."""

    def __init__(self, image, hidden, dim, spatial, groups):
        super().__init__()
        norm, side = (lambda: nn.GroupNorm(gcd(groups, hidden), hidden)), (image + 3) // 4
        pool = nn.AvgPool2d(side // spatial) if side % spatial == 0 else nn.AdaptiveAvgPool2d(spatial)
        self.features = nn.Sequential(
            nn.Conv2d(3, hidden, 5, stride=2, padding=2), norm(), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1), norm(), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, stride=1, padding=1), norm(), nn.GELU(), pool)
        self.project = nn.Sequential(nn.Flatten(), nn.Linear(hidden * spatial * spatial, dim), nn.LayerNorm(dim))


class CrossAttentionBlock(nn.Module):
    """Query-to-set attention and a feed-forward layer, each followed by its normalization."""

    def __init__(self, width, heads, feedforward, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.attention_norm, self.attention_dropout = nn.LayerNorm(width), nn.Dropout(dropout)
        self.feedforward = nn.Sequential(nn.Linear(width, feedforward), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(feedforward, width))
        self.feedforward_norm, self.feedforward_dropout = nn.LayerNorm(width), nn.Dropout(dropout)

    def forward(self, query, memory):
        update, _ = self.attention(query, memory, memory, need_weights=False)
        query = self.attention_norm(query + self.attention_dropout(update))
        return self.feedforward_norm(query + self.feedforward_dropout(self.feedforward(query)))


class GenericLatentWorldModel(nn.Module):
    def __init__(self, action_dim, *, image, hidden, dim, context, spatial, heads, layers, feedforward, dropout,
                 groups):
        super().__init__()
        token = lambda width: nn.Sequential(nn.Linear(width, context), nn.LayerNorm(context), nn.GELU(),
                                            nn.Linear(context, context))
        self.encoder = VisualEncoder(image, hidden, dim, spatial, groups)
        self.action_embedding = token(action_dim)
        self.state_to_context = (nn.Identity() if dim == context
                                 else nn.Sequential(nn.Linear(dim, context), nn.LayerNorm(context)))
        self.transition_token = token(3 * context)
        convolutions = []
        for dilation in (1, 2, 3, 1):
            convolutions += [nn.Conv2d(hidden if convolutions else 2 * hidden, hidden, 3, padding=dilation,
                                       dilation=dilation), nn.GroupNorm(gcd(groups, hidden), hidden), nn.GELU()]
        self.transition_visual = nn.Sequential(*convolutions)
        self.transition_spatial_projection = nn.Sequential(
            nn.Flatten(), nn.Linear(hidden * spatial * spatial, context), nn.LayerNorm(context), nn.GELU())
        self.query_token = token(dim)
        self.attention = nn.ModuleList(CrossAttentionBlock(context, heads, feedforward, dropout)
                                       for _ in range(layers))
        self.null_context = nn.Parameter(torch.zeros(1, 1, context))
        self.predictor = nn.Sequential(nn.LayerNorm(2 * context), nn.Linear(2 * context, feedforward), nn.GELU(),
                                       nn.Linear(feedforward, dim))

    def encode(self, x):
        """Latents (..., d) and feature maps (..., hidden, s, s) of images (..., 3, H, W) in [0, 1]."""
        spatial = self.encoder.features(x.flatten(0, -4))
        return self.encoder.project(spatial).unflatten(0, x.shape[:-3]), spatial.unflatten(0, x.shape[:-3])

    def encode_context(self, latent, spatial, actions):
        """Tokens (B, K, c) of the K transitions between K + 1 consecutive frames, given their latents (B, K + 1, d),
        feature maps and the actions (B, K, A) between them."""
        if latent.shape[1] < 2:
            return latent.new_zeros((len(latent), 0, self.null_context.shape[-1]))
        pairs = torch.cat((spatial[:, :-1], spatial[:, 1:]), 2)
        temporal = self.transition_spatial_projection(self.transition_visual(pairs.flatten(0, 1)))
        state = self.state_to_context(latent)
        visual = self.transition_token(torch.cat((state[:, :-1], state[:, 1:],
                                                  temporal.unflatten(0, pairs.shape[:2])), -1))
        return visual + self.action_embedding(actions)

    def predict_latent(self, latent, actions, tokens):
        """Successor latents (B, Q, d) of the latents (B, d) under each action (B, Q, A), given the tokens (B, K, c)
        of the context."""
        base = self.query_token(latent)[:, None] + self.action_embedding(actions)
        memory = tokens if tokens.shape[1] else self.null_context.expand(len(latent), -1, -1)
        query = base
        for block in self.attention:
            query = block(query, memory)
        return latent[:, None] + self.predictor(torch.cat((base, query), -1))

    def forward(self, x, actions, queries):
        """The latents (B, Q, d) that follow the last of the frames (B, L, 3, H, W) under each query action
        (B, Q, A); the context is the L - 1 transitions between the frames, with their actions (B, L - 1, A)."""
        latent, spatial = self.encode(x)
        return self.predict_latent(latent[:, -1], queries, self.encode_context(latent, spatial, actions))


def pixels(frames, size, device):
    """uint8 frames (..., H, W, 3) as images (..., 3, size, size) in [0, 1]; a reduction is antialiased."""
    x = images(frames, frames.shape[-2], (0., 0., 0.), (1., 1., 1.), device)
    if x.shape[-1] == size:
        return x
    small = F.interpolate(x.flatten(0, -4), size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return small.unflatten(0, x.shape[:-3])


def fit(out, root, *, history=PREFIX + 1, steps=40000, seed=0, device="cuda", batch_size=64, lr=3e-4,
        weight_decay=1e-4, sigreg_weight=.09, knots=17, projections=1024, interval=500, readout_steps=5000,
        **sizes):
    if set(sizes) - set(SIZES) or not 1 <= history <= PREFIX + 1:
        raise ValueError(f"sizes are {sorted(SIZES)} and history is at most {PREFIX + 1}")
    out, sizes, device = Path(out), {**SIZES, **sizes}, torch.device(device)
    data = Set(root, "corpus")
    fit_rows, held_rows = split(len(data), seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GenericLatentWorldModel(data.actions.shape[-1], **sizes).to(device)
    sigreg = lewm.SIGReg(knots, projections).to(device)

    def forward(rows, first, k):
        """Latents (n, 2, d) of the query frame, which k transitions precede from frame ``first`` (n,) on, and of
        its successor; and the prediction (n, d) of the latter."""
        frames, actions = lewm.clips(data, rows, first, k + 2)
        actions = torch.as_tensor(actions, device=device)
        latent, spatial = model.encode(pixels(frames, sizes["image"], device))
        tokens = model.encode_context(latent[:, :-1], spatial[:, :-1], actions[:, :-1])
        return latent[:, -2:], model.predict_latent(latent[:, -2], actions[:, -1:], tokens)[:, 0]

    def objective():
        k = int(rng.integers(0, history))
        rows = rng.choice(fit_rows, batch_size, replace=len(fit_rows) < batch_size)
        latent, predicted = forward(rows, rng.integers(k, PREFIX + 1, len(rows)) - k, k)
        prediction, regularizer = F.mse_loss(predicted, latent[:, 1]), sigreg(latent.transpose(0, 1))
        return prediction + sigreg_weight * regularizer, prediction, regularizer

    def validate():
        parts = [forward(held_rows[i:i + 64], np.full(len(held_rows[i:i + 64]), PREFIX + 1 - history), history - 1)
                 for i in range(0, len(held_rows), 64)]
        return lewm.relative(torch.cat([p for _, p in parts]), torch.cat([z[:, 1] for z, _ in parts]))

    state, selected, log = lewm.train(model, objective, validate, steps=steps, lr=lr, weight_decay=weight_decay,
                                      warmup=None, interval=interval, amp=False, name="adapt")
    meta = dict(model="adapt", history=history, steps=steps, seed=seed, fit_episodes=len(fit_rows),
                held_episodes=len(held_rows), selected_step=selected, batch_size=batch_size, lr=lr,
                weight_decay=weight_decay, sigreg_weight=sigreg_weight, knots=knots, projections=projections,
                sizes=sizes, parameters=sum(p.numel() for p in model.parameters()), log=log)
    saved = dict(meta=meta, model=state, action_dim=data.actions.shape[-1])
    world = Adapt(saved, device)
    world.readout = lewm.read_out(world, data, fit_rows, readout_steps, seed)
    meta["held_mse"] = lewm.held_error(world, data, held_rows)
    io.write_json(meta, out / "fit.json")
    io.save(dict(saved, readout=world.readout.state_dict()), out / "fit.pt")
    return meta


class Adapt(World):
    batch = 64

    def __init__(self, saved, device):
        self.meta, self.device, self.history = saved["meta"], torch.device(device), saved["meta"]["history"]
        self.model = GenericLatentWorldModel(saved["action_dim"], **self.meta["sizes"]).to(self.device)
        self.model.load_state_dict(saved["model"])
        self.model.eval().requires_grad_(False)
        self.readout = Readout(self.meta["sizes"]["dim"]).to(self.device).eval()
        if "readout" in saved:
            self.readout.load_state_dict(saved["readout"])

    @torch.no_grad()
    def embed(self, frames):
        """Latents (n, L, d) of uint8 frames (n, L, H, W, 3)."""
        return self.model.encode(pixels(frames, self.meta["sizes"]["image"], self.device))[0]

    @torch.no_grad()
    def wrist(self, z):
        return self.readout(z).double().cpu().numpy()

    def read(self, obs, actions):
        return self.wrist(self.embed(obs[:, -1:])[:, 0])

    @torch.no_grad()
    def predict(self, obs, actions, queries):
        own = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
        return self.wrist(self.model(pixels(obs, self.meta["sizes"]["image"], self.device), own(actions),
                                     own(queries)))


def load(out, device="cuda"):
    return Adapt(io.load(Path(out) / "fit.pt"), device)
