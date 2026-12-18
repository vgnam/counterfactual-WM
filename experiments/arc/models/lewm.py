"""LeWorldModel (Maes, Le Lidec, Scieur, LeCun and Balestriero, arXiv 2603.19312): a joint-embedding predictive
world model trained end to end from pixels with two loss terms, read out to the wrist angles.

Taken from the official code (github.com/lucas-maes/le-wm), under its own names so that its weights would load:

    module.py                     SIGReg, Attention, FeedForward, ConditionalBlock, Transformer, ARPredictor, Embedder
                                  and MLP (einops replaced by reshapes)
    jepa.py                       JEPA.encode (the class token of the ViT through the projector is the embedding) and
                                  JEPA.predict (the predictor, then its projector)
    train.py                      lejepa_forward: the embeddings of ``history`` frames and the actions that follow
                                  them predict the next embedding at every position; the loss is that squared error
                                  plus 0.09 SIGReg of the embeddings of all the frames, each time step on its own
    config/train/lewm.yaml        history 3, embeddings of 192, batch 128, AdamW (5e-5, decay 1e-3), gradients clipped
                                  at 1, bfloat16 on a GPU, SIGReg with 17 knots and 1024 projections
    config/train/model/lewm.yaml  ViT-tiny with patches of 14 at 224 px, built by the same constructor
                                  (stable_pretraining.backbone.utils.vit_hf, a HuggingFace ViTModel); predictor of 6
                                  blocks, 16 heads of 64, MLP of 2048, dropout 0.1; projectors 192-2048-192 with
                                  batch normalization; actions through a 1x1 convolution to 10, then an MLP to 192
    utils.py                      frames with the ImageNet statistics, actions z-scored on the fitting episodes

Deviations:
  * one transition is one action (frameskip 1, official 5); no proprioception;
  * episodes hold PREFIX + 2 frames, so a batch draws windows of ``history + 1`` consecutive frames uniformly
    (official: shuffled epochs of such windows), and 15000 steps are about the official 100 epochs of the corpus;
  * the learning rate warms up over the first 1% of the steps and then follows a cosine at every step: the official
    configuration names that scheduler with lengths counted in steps but advances it once per epoch;
  * the weights kept are those of the validation with the lowest held-out prediction loss, taken on the scored
    transition and divided by the variance of the target embeddings so that a contracting embedding cannot win
    (official: the last epoch); the two loss terms, validation and deployment are evaluated in float32;
  * with fewer than ``history`` observations the predictor reads the ones it has, as JEPA.rollout does.

A full run (15000 steps of 128 windows of 4 frames, 7.7 million frames through the ViT) is sized for about 1300
frames per second of ViT-tiny/14 training in bfloat16 on the target GPU and 0.1 s per batch of memory-map reads:
about two hours, plus a few minutes for 60 validations and the readout.
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cwm import io

from . import PREFIX, Readout, Set, World, fit_readout, images, split

MEAN, STD = (.485, .456, .406), (.229, .224, .225)
SIZES = dict(image=224, patch=14, dim=192, encoder_depth=12, encoder_heads=3, depth=6, heads=16, dim_head=64,
             mlp_dim=2048, projector=2048, smoothed=10, dropout=.1)


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regularizer: the Epps-Pulley statistic of random projections of embeddings
    (T, B, D), taken over B and averaged over T and the projections."""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t, dt = torch.linspace(0, 3, knots, dtype=torch.float32), 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        return ((err @ self.weights) * proj.size(-2)).mean()


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """Causal scaled dot-product attention."""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner = dim_head * heads
        self.heads, self.dropout = heads, dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = (nn.Identity() if heads == 1 and dim_head == dim
                       else nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout)))

    def forward(self, x, causal=True):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.to_qkv(self.norm(x)).chunk(3, -1))
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.,
                                             is_causal=causal)
        return self.to_out(out.transpose(1, 2).flatten(2))


class ConditionalBlock(nn.Module):
    """Transformer block whose normalizations are modulated by the condition (AdaLN-zero)."""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(self.norm1(x) * (1 + scale_msa) + shift_msa)
        return x + gate_mlp * self.mlp(self.norm2(x) * (1 + scale_mlp) + shift_mlp)


class Transformer(nn.Module):
    """Conditional blocks and a final normalization (the input, condition and output projections of the official
    class are identities at its sizes, and are left out)."""

    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([ConditionalBlock(dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)])

    def forward(self, x, c):
        for block in self.layers:
            x = block(x, c)
        return self.norm(x)


class ARPredictor(nn.Module):
    """Autoregressive predictor: at every position, the next embedding from the embeddings (B, T, d) up to there,
    conditioned on the action embeddings (B, T, d)."""

    def __init__(self, *, num_frames, depth, heads, mlp_dim, dim, dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

    def forward(self, x, c):
        return self.transformer(self.dropout(x + self.pos_embedding[:, :x.size(1)]), c)


class Embedder(nn.Module):
    """Actions (B, T, A) to embeddings (B, T, emb_dim)."""

    def __init__(self, input_dim=10, smoothed_dim=10, emb_dim=10, mlp_scale=4):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(nn.Linear(smoothed_dim, mlp_scale * emb_dim), nn.SiLU(),
                                   nn.Linear(mlp_scale * emb_dim, emb_dim))

    def forward(self, x):
        return self.embed(self.patch_embed(x.float().permute(0, 2, 1)).permute(0, 2, 1))


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=None, norm_fn=nn.LayerNorm, act_fn=nn.GELU):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), norm_fn(hidden_dim), act_fn(),
                                 nn.Linear(hidden_dim, output_dim or input_dim))

    def forward(self, x):
        return self.net(x)


class JEPA(nn.Module):
    def __init__(self, action_dim, history, *, image, patch, dim, encoder_depth, encoder_heads, depth, heads,
                 dim_head, mlp_dim, projector, smoothed, dropout):
        super().__init__()
        from stable_pretraining.backbone.utils import vit_hf
        self.encoder = vit_hf("tiny", patch_size=patch, image_size=image, pretrained=False, use_mask_token=False,
                              hidden_size=dim, num_hidden_layers=encoder_depth, num_attention_heads=encoder_heads,
                              intermediate_size=4 * dim)
        self.predictor = ARPredictor(num_frames=history, depth=depth, heads=heads, mlp_dim=mlp_dim, dim=dim,
                                     dim_head=dim_head, dropout=dropout)
        self.action_encoder = Embedder(action_dim, smoothed, dim)
        self.projector = MLP(dim, projector, dim, norm_fn=nn.BatchNorm1d)
        self.pred_proj = MLP(dim, projector, dim, norm_fn=nn.BatchNorm1d)

    def encode(self, pixels):
        """Embeddings (B, T, d) of normalized frames (B, T, 3, H, W)."""
        tokens = self.encoder(pixels.flatten(0, 1), interpolate_pos_encoding=True).last_hidden_state
        return self.projector(tokens[:, 0]).unflatten(0, pixels.shape[:2])

    def predict(self, emb, actions):
        """The next embedding at every position (B, T, d), from embeddings (B, T, d) and z-scored actions."""
        out = self.predictor(emb, self.action_encoder(actions))
        return self.pred_proj(out.flatten(0, 1)).unflatten(0, emb.shape[:2])


def clips(data, rows, first, length):
    """uint8 frames (n, length, H, W, 3) of episodes ``rows`` from frame ``first`` (n,) on, frame PREFIX + 1 being the
    outcome of the scored transition, and the actions (n, length - 1, A) between them. Only these frames are read."""
    if data.frames is None:
        raise FileNotFoundError("this set has no frames: run gain_dial.py render")
    frames = np.empty((len(rows), length, *data.frames.shape[2:]), np.uint8)
    for i in np.argsort(rows, kind="stable"):                           # memory maps read fastest in file order
        seen = data.frames[rows[i], first[i]:first[i] + length]
        frames[i, :len(seen)] = seen
        if len(seen) < length:
            frames[i, -1] = data.outcomes[rows[i], 0]
    return frames, data.actions[np.asarray(rows)[:, None], np.asarray(first)[:, None] + np.arange(length - 1)]


def relative(predicted, target):
    """Squared error of predicted embeddings (n, d) as a fraction of the variance of the targets over n."""
    predicted, target = predicted.float(), target.float()
    return float((predicted - target).square().mean() / target.var(0).mean().clamp_min(1e-12))


def train(model, objective, validate, *, steps, lr, weight_decay, warmup, interval, amp, name="lewm"):
    """AdamW on ``objective() -> (loss, prediction, regularizer)`` with gradients clipped at 1, constant rate or
    linear warm-up over the fraction ``warmup`` of the steps and then a cosine. Every ``interval`` steps
    ``validate()`` gives the held-out prediction loss; returns the weights with the lowest one, their step and
    the log."""
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    w = max(1, int(warmup * steps)) if warmup else 0
    rate = lambda s: 1. if not w else s / w if s < w else (1 + math.cos(math.pi * (s - w) / max(1, steps - w))) / 2
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    best, log, sums, count, started = (math.inf, None, 0), [], np.zeros(3), 0, time.time()
    for step in range(1, steps + 1):
        model.train()
        with torch.autocast(device.type, torch.bfloat16, enabled=amp):
            values = objective()
        if not torch.isfinite(values[0]):
            raise FloatingPointError(f"{name}: loss {float(values[0].detach())} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        values[0].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        schedule.step()
        sums, count = sums + [float(v.detach()) for v in values], count + 1
        if step % interval == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                held = validate()
            row = dict(zip(("loss", "prediction", "sigreg"), (sums / count).tolist()), step=step, held=held,
                       seconds=time.time() - started)
            log.append(row)
            print(f"{name} step {step}  loss {row['loss']:.4f}  prediction {row['prediction']:.4f}  sigreg "
                  f"{row['sigreg']:.4f}  held {held:.4f}  {row['seconds']:.0f} s", flush=True)
            if held < best[0]:
                best = (held, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, step)
            sums, count = np.zeros(3), 0
    if best[1] is None:
        raise FloatingPointError("no finite held-out prediction loss")
    return best[1], best[2], log


def read_out(world, data, rows, steps, seed):
    """The readout of a frozen ``world``, fitted on its embeddings of the observed frames of episodes ``rows``."""
    states = torch.as_tensor(data.observations("states", rows, 0)).float()
    z = torch.cat([world.embed(data.observations("frames", rows[i:i + 32], 0)).float().cpu()
                   for i in range(0, len(rows), 32)])
    readout = Readout(z.shape[-1])
    readout.scale(z, states)
    generator = torch.Generator().manual_seed(seed)

    def batch(step):
        e = torch.randint(len(z), (256,), generator=generator)
        t = torch.randint(z.shape[1], (256,), generator=generator)
        return z[e, t], states[e, t]
    return fit_readout(readout, batch, steps, device=world.device)


def held_error(world, data, rows):
    """Mean over episodes ``rows`` of the squared error, summed over the wrist angles, of the scored transition as
    ``world`` predicts it from the last ``history`` frames of the prefix and the executed action."""
    first = PREFIX + 1 - min(world.history, PREFIX + 1)
    predicted = np.concatenate([world.predict(
        data.observations("frames", r)[:, first:], data.actions[r, first:PREFIX], data.actions[r, PREFIX:PREFIX + 1])
        for r in (rows[i:i + world.batch] for i in range(0, len(rows), world.batch))])[:, 0]
    return float(np.square(predicted - data.observations("states", rows, 0)[:, PREFIX + 1]).sum(-1).mean())


def fit(out, root, *, history=3, steps=15000, seed=0, device="cuda", batch_size=128, lr=5e-5, weight_decay=1e-3,
        sigreg_weight=.09, knots=17, projections=1024, interval=250, readout_steps=5000, **sizes):
    if set(sizes) - set(SIZES) or not 1 <= history <= PREFIX + 1:
        raise ValueError(f"sizes are {sorted(SIZES)} and history is at most {PREFIX + 1}")
    out, sizes, device = Path(out), {**SIZES, **sizes}, torch.device(device)
    data = Set(root, "corpus")
    fit_rows, held_rows = split(len(data), seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    commands = torch.as_tensor(data.actions[fit_rows, :PREFIX + 1]).flatten(0, 1)
    shift, scale = commands.mean(0).to(device), commands.std(0).clamp_min(1e-6).to(device)
    model, sigreg = JEPA(commands.shape[-1], history, **sizes).to(device), SIGReg(knots, projections).to(device)

    def forward(rows, first):
        frames, actions = clips(data, rows, first, history + 1)
        emb = model.encode(images(frames, sizes["image"], MEAN, STD, device))
        return emb, model.predict(emb[:, :-1], (torch.as_tensor(actions, device=device) - shift) / scale)

    def objective():
        rows = rng.choice(fit_rows, batch_size, replace=len(fit_rows) < batch_size)
        emb, predicted = (x.float() for x in forward(rows, rng.integers(0, PREFIX + 2 - history, len(rows))))
        with torch.autocast(device.type, enabled=False):
            prediction, regularizer = (predicted - emb[:, 1:]).pow(2).mean(), sigreg(emb.transpose(0, 1))
        return prediction + sigreg_weight * regularizer, prediction, regularizer

    def validate():
        parts = [forward(held_rows[i:i + 64], np.full(len(held_rows[i:i + 64]), PREFIX + 1 - history))
                 for i in range(0, len(held_rows), 64)]
        return relative(torch.cat([p[:, -1] for _, p in parts]), torch.cat([e[:, -1] for e, _ in parts]))

    state, selected, log = train(model, objective, validate, steps=steps, lr=lr, weight_decay=weight_decay,
                                 warmup=.01, interval=interval, amp=device.type == "cuda")
    meta = dict(model="lewm", history=history, steps=steps, seed=seed, fit_episodes=len(fit_rows),
                held_episodes=len(held_rows), selected_step=selected, batch_size=batch_size, lr=lr,
                weight_decay=weight_decay, sigreg_weight=sigreg_weight, knots=knots, projections=projections,
                sizes=sizes, parameters=sum(p.numel() for p in model.parameters()), log=log)
    saved = dict(meta=meta, model=state, action_dim=commands.shape[-1], shift=shift.cpu(), scale=scale.cpu())
    world = LeWM(saved, device)
    world.readout = read_out(world, data, fit_rows, readout_steps, seed)
    meta["held_mse"] = held_error(world, data, held_rows)
    io.write_json(meta, out / "fit.json")
    io.save(dict(saved, readout=world.readout.state_dict()), out / "fit.pt")
    return meta


class LeWM(World):
    batch = 64

    def __init__(self, saved, device):
        self.meta, self.device, self.history = saved["meta"], torch.device(device), saved["meta"]["history"]
        self.model = JEPA(saved["action_dim"], self.history, **self.meta["sizes"]).to(self.device)
        self.model.load_state_dict(saved["model"])
        self.model.eval().requires_grad_(False)
        self.shift, self.scale = saved["shift"].to(self.device), saved["scale"].to(self.device)
        self.readout = Readout(self.meta["sizes"]["dim"]).to(self.device).eval()
        if "readout" in saved:
            self.readout.load_state_dict(saved["readout"])

    @torch.no_grad()
    def embed(self, frames):
        """Embeddings (n, L, d) of uint8 frames (n, L, H, W, 3)."""
        return self.model.encode(images(frames, self.meta["sizes"]["image"], MEAN, STD, self.device))

    @torch.no_grad()
    def wrist(self, z):
        return self.readout(z).double().cpu().numpy()

    def read(self, obs, actions):
        return self.wrist(self.embed(obs[:, -1:])[:, 0])

    @torch.no_grad()
    def predict(self, obs, actions, queries):
        own = lambda x: (torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device) - self.shift
                         ) / self.scale
        emb, k = self.embed(obs), queries.shape[1]
        commands = torch.cat((own(actions)[:, None].expand(-1, k, -1, -1), own(queries)[:, :, None]), 2)
        predicted = self.model.predict(emb[:, None].expand(-1, k, -1, -1).flatten(0, 1), commands.flatten(0, 1))
        return self.wrist(predicted[:, -1].unflatten(0, (len(emb), k)))


def load(out, device="cuda"):
    return LeWM(io.load(Path(out) / "fit.pt"), device)
