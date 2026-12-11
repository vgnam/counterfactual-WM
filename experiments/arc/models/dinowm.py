"""DINO-WM (Zhou, Pan, LeCun, Pinto, "DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot
Planning"): a causal transformer that predicts the patch tokens a frozen DINOv2 gives the next frame from those of
the last ``history`` frames and the actions taken from them; the tokens are read out to the wrist angles.

Taken from the official code (github.com/gaoyuezhou/dino_wm), whose module and parameter names are kept, so that
the predictor has the official state-dict keys:

    models/dino.py, conf/encoder/dino.yaml   frozen DINOv2 ViT-S/14, its normalized patch tokens as the latent
    models/vit.py, conf/predictor/vit.yaml   ViTPredictor: pre-norm transformer of depth 6, 16 heads of 64, MLP 2048,
                                             dropout 0.1, a learned position per (frame, patch) drawn from N(0, 1), a
                                             final LayerNorm, and the mask of generate_mask_matrix: a token attends
                                             to every token of its own and of earlier frames
    models/proprio.py, conf/train.yaml       the action embedding (a Conv1d of kernel 1, i.e. a linear map; 10
                                             dimensions, repeated once) of the normalized action
    models/visual_world_model.py             concat_dim=1: the action embedding is concatenated to every patch token
                                             of the frame it is taken from (encode); every one of the num_hist
                                             frames of a window predicts the next under teacher forcing, with the
                                             MSE on the visual dimensions of the output (forward, num_pred=1);
                                             inference on the last frames, the last output frame being the
                                             prediction (rollout), also when fewer than num_hist frames are observed
    train.py, conf/train.yaml                num_hist=3, AdamW at 5e-4 (default weight decay, no schedule, no
                                             clipping) on the predictor and the action embedding, batches of 32
                                             windows drawn from all slices of num_hist + 1 frames of the episodes,
                                             actions normalized by their statistics on the fitting set, float32

Deviations:

    - no proprioception: the official model also concatenates a 10-dimensional proprioceptive embedding to every
      token and predicts it; no pixel model of this comparison reads proprioception, so tokens are 384 + 10 wide
      instead of 384 + 10 + 10;
    - no decoder and no planner (has_decoder=False of train.py; the decoder never trains the predictor);
    - frames enter the encoder at 224 px with the pixel normalization of the repository's encoder specification:
      256 patch tokens a frame. The official code normalizes pixels by mean and std 0.5 and resizes to 196 px (196
      tokens, the grid of its decoder); ``image=196`` gives that grid;
    - the encoder is the repository's pinned timm copy of the same DINOv2 weights instead of torch.hub;
    - frameskip 1: a transition is one 20-dimensional action (the official tasks concatenate 5 actions);
    - training is counted in steps, not in the 100 epochs of conf/train.yaml: the default 10000 steps of 32 windows
      are 16 epochs of the 19659 windows that 6553 fitting episodes of 6 frames give at history 3. Windows are
      reshuffled at every epoch (the official slices are shuffled once);
    - the checkpoint with the lowest held-out teacher-forced loss is kept (the official code keeps the last one);
      the loss is validated every ``validate`` steps on ``validation_episodes`` held-out episodes;
    - attention is computed by torch's scaled_dot_product_attention (the same function as models/vit.py);
    - the readout to the wrist angles (models.Readout on patch tokens) is the comparison's, not the paper's. It is
      fitted on observed frames after the predictor is frozen, and applied to predicted tokens unchanged.

Frames are encoded on the fly. Assumed throughput on one GB10 in float32, at history 3: a step is 128 frames
through ViT-S/14 and 32 x 768 tokens forward and backward through the 19.7 M parameter predictor, about 0.5 to 0.8
s, so 10000 steps take 1.5 to 2.5 hours; validation and the readout (4000 steps of 64 frames) add about 15 minutes.
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cwm import encoders, io

from . import PREFIX, Readout, Set, World, chunked, fit_readout, images, split

ENCODER = "dinov2s_cls"                 # the checkpoint of conf/encoder/dino.yaml; its patch tokens are read here
SIZES = dict(depth=6, heads=16, dim_head=64, mlp_dim=2048, dropout=.1, emb_dropout=0., action_emb_dim=10)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        self.heads, self.rate = heads, dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_head * heads * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim_head * heads, dim), nn.Dropout(dropout))

    def forward(self, x, mask):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.to_qkv(self.norm(x)).chunk(3, -1))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.rate if self.training else 0.)
        return self.to_out(out.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(nn.ModuleList([Attention(dim, heads, dim_head, dropout),
                                                   FeedForward(dim, mlp_dim, dropout)]) for _ in range(depth))

    def forward(self, x, mask):
        for attention, feedforward in self.layers:
            x = attention(x, mask) + x
            x = feedforward(x) + x
        return self.norm(x)


class ViTPredictor(nn.Module):
    """models/vit.py: tokens (B, T * num_patches, dim) of T <= num_frames frames to those of the frames after."""

    def __init__(self, *, num_patches, num_frames, dim, depth, heads, mlp_dim, dim_head=64, dropout=0.,
                 emb_dropout=0.):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames * num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        frame = torch.arange(num_frames).repeat_interleave(num_patches)
        self.register_buffer("mask", frame[:, None] >= frame[None], persistent=False)     # True: may attend

    def forward(self, x):
        n = x.shape[1]
        return self.transformer(self.dropout(x + self.pos_embedding[:, :n]), self.mask[:n, :n])


class DinoWM(nn.Module):
    """VWorldModel of models/visual_world_model.py with concat_dim=1, without proprioception and decoder, on the
    tokens of the frozen encoder; actions are normalized by the statistics held in ``mean`` and ``std``."""

    def __init__(self, *, patches, history, emb_dim, action_dim, action_emb_dim, **predictor):
        super().__init__()
        self.action_encoder = nn.Linear(action_dim, action_emb_dim)
        self.predictor = ViTPredictor(num_patches=patches, num_frames=history, dim=emb_dim + action_emb_dim,
                                      **predictor)
        self.register_buffer("mean", torch.zeros(action_dim))
        self.register_buffer("std", torch.ones(action_dim))

    def forward(self, z, actions):
        """Tokens (B, T, P, d) predicted for the frame after each of T <= history frames with tokens ``z``
        (B, T, P, d), given the actions (B, T, A) taken from them."""
        action = self.action_encoder((actions - self.mean) / self.std)
        x = torch.cat((z, action[:, :, None].expand(-1, -1, z.shape[2], -1)), -1)
        return self.predictor(x.flatten(1, 2)).unflatten(1, z.shape[1:3])[..., :z.shape[-1]]


@torch.no_grad()
def tokens(encoder, frames, device, image):
    """Patch tokens (..., P, d) of uint8 frames (..., H, W, 3): x_norm_patchtokens of models/dino.py."""
    spec, vit = encoder.spec, encoder.backbone
    x = images(frames, image, spec["mean"], spec["std"], device)
    z = torch.cat([vit.forward_features(c)[:, vit.num_prefix_tokens:] for c in x.flatten(0, -4).split(256)])
    return z.reshape(*x.shape[:-3], *z.shape[1:])


def epochs(count, size, rng):
    """Shuffled batches of ``size`` of ``count`` items, epoch after epoch."""
    while True:
        order = rng.permutation(count)
        yield from (order[i:i + size] for i in range(0, count - size + 1, size))


def fit(out, root, *, history=3, steps=10000, seed=0, device="cuda", batch_size=32, lr=5e-4, validate=500,
        validation_episodes=256, readout_steps=4000, readout_batch=64, image=None, **sizes):
    out = Path(out)
    if (out / "fit.pt").exists():
        raise FileExistsError(out / "fit.pt")
    data, encoder = Set(root, "corpus"), encoders.load(ENCODER, device)
    fit_rows, held_rows = split(len(data), seed)
    states, actions = data.observations("states", np.arange(len(data)), 0), data.actions[:, :PREFIX + 1]
    frames, image = states.shape[1], image or encoder.spec["size"]
    span = min(history, frames - 1)                                 # source frames of a window; one more is read
    embed = lambda x: tokens(encoder, x, device, image)
    windows = lambda rows: np.stack(np.meshgrid(rows, np.arange(frames - span), indexing="ij"), -1).reshape(-1, 2)
    patches, dim = embed(data.observations("frames", fit_rows[:1], 0)[:, 0]).shape[1:]
    config = dict(patches=patches, history=history, emb_dim=dim, action_dim=actions.shape[-1], **{**SIZES, **sizes})

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DinoWM(**config).to(device).train()
    fitted = torch.as_tensor(actions[fit_rows]).flatten(0, 1)
    model.mean.copy_(fitted.mean(0)), model.std.copy_(fitted.std(0).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    def loss(pairs):
        """Teacher-forced loss of windows (episode, first frame): every frame predicts the next."""
        t = pairs[:, 1:] + np.arange(span + 1)
        z = embed(data.observations("frames", pairs[:, 0], 0)[np.arange(len(pairs))[:, None], t])
        return F.mse_loss(model(z[:, :-1], torch.as_tensor(actions[pairs[:, :1], t[:, :-1]], device=device)), z[:, 1:])

    @torch.no_grad()
    def held_loss():
        model.eval()
        total = sum(float(loss(held[i:i + 64])) * len(held[i:i + 64]) for i in range(0, len(held), 64))
        model.train()
        return total / len(held)

    train, held = windows(fit_rows), windows(held_rows[:validation_episodes])
    batches, best, log, running, start = epochs(len(train), min(batch_size, len(train)), rng), None, [], [], time.time()
    for step in range(1, steps + 1):
        value = loss(train[next(batches)])
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        running.append(value.item())
        if step % validate == 0 or step == steps:
            log.append(dict(step=step, train=float(np.mean(running)), held=held_loss(),
                            seconds=round(time.time() - start, 1)))
            print("dinowm", *(f"{k} {v:.6g}" for k, v in log[-1].items()), flush=True)
            if best is None or log[-1]["held"] < best[0]["held"]:
                best = log[-1], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            running = []
    if not math.isfinite(best[0]["held"]):
        raise ValueError("nonfinite held-out loss")

    def sample(count):
        """Tokens and wrist angles of random observed frames of the fitting episodes."""
        rows, t = rng.choice(fit_rows, count), rng.integers(frames, size=count)
        return embed(data.observations("frames", rows, 0)[np.arange(count), t]), states[rows, t]
    readout = Readout(dim, tokens=True)
    readout.scale(sample(256)[0], states[fit_rows])
    fit_readout(readout, lambda step: sample(readout_batch), readout_steps, device=device)

    meta = dict(model="dinowm", encoder=ENCODER, image=image, history=history, steps=steps, seed=seed,
                batch_size=batch_size, lr=lr, sizes=config, parameters=sum(p.numel() for p in model.parameters()),
                fit_episodes=len(fit_rows), validation_episodes=len(held_rows), selected_step=best[0]["step"],
                held_loss=best[0]["held"], readout_steps=readout_steps, readout_batch=readout_batch)
    saved = dict(meta=meta, model=best[1], readout={k: v.cpu() for k, v in readout.state_dict().items()})
    world, h = DinoWorld(saved, device, encoder), min(history, PREFIX + 1)

    def scored(rows):
        """Squared errors of the scored transition and of the reading of the frame before it."""
        obs = data.observations("frames", rows)[:, -h:]
        wrist = world.predict(obs, actions[rows, PREFIX + 1 - h:PREFIX], actions[rows, PREFIX:])[:, 0]
        return np.stack((np.square(wrist - states[rows, PREFIX + 1]).sum(-1),
                         np.square(world.read(obs, None) - states[rows, PREFIX]).sum(-1)), 1)
    meta["held_mse"], meta["held_readout_mse"] = chunked(scored, world.batch, held_rows).mean(0).tolist()
    meta.update(seconds=round(time.time() - start, 1), log=log)
    print("dinowm held mse", meta["held_mse"], "readout", meta["held_readout_mse"], flush=True)
    io.write_json(meta, out / "fit.json")
    io.save(saved, out / "fit.pt")
    return meta


class DinoWorld(World):
    inputs = "frames"

    def __init__(self, saved, device, encoder=None):
        self.meta, self.device = saved["meta"], device
        self.history, self.batch = self.meta["history"], 64
        self.encoder = encoder or encoders.load(self.meta["encoder"], device)
        self.model, self.readout = DinoWM(**self.meta["sizes"]), Readout(self.meta["sizes"]["emb_dim"], tokens=True)
        self.model.load_state_dict(saved["model"]), self.readout.load_state_dict(saved["readout"])
        self.model.to(device).eval(), self.readout.to(device).eval()

    def tokens(self, obs):
        return tokens(self.encoder, obs, self.device, self.meta["image"])

    @torch.no_grad()
    def read(self, obs, actions):
        return self.readout(self.tokens(obs[:, -1])).double().cpu().numpy()

    @torch.no_grad()
    def predict(self, obs, actions, queries):
        obs = obs[:, -self.history:]
        (n, length), k = obs.shape[:2], queries.shape[1]
        past = np.broadcast_to(actions[:, None, actions.shape[1] + 1 - length:], (n, k, length - 1, queries.shape[-1]))
        action = torch.as_tensor(np.concatenate((past, queries[:, :, None]), 2), dtype=torch.float32)
        z = self.tokens(obs)[:, None].expand(-1, k, -1, -1, -1).flatten(0, 1)       # every query on the same frames
        wrist = [self.readout(self.model(x, a.to(self.device))[:, -1])
                 for x, a in zip(z.split(64), action.flatten(0, 1).split(64))]
        return torch.cat(wrist).reshape(n, k, -1).double().cpu().numpy()


def load(out, device="cuda"):
    return DinoWorld(io.load(Path(out) / "fit.pt"), device)
