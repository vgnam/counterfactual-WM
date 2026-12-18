"""The world model of DreamerV3 (Hafner et al., "Mastering Diverse Domains through World Models"), ported to PyTorch
from the official JAX code (github.com/danijar/dreamerv3) and read out to the wrist angles. Only the world model is
here: no reward head, no continue head, no actor, no critic.

Taken from the official code, at the official size ``size25m`` (dreamerv3/configs.yaml: deter 3072, hidden 384,
32 x 24 classes, depth 24, units 384; 16.8M parameters without the heads this module leaves out):
    dreamerv3/rssm.py     Encoder (5x5 convolutions of depth x (2, 3, 4, 4), each max-pooled by 2, RMS norm, SiLU, on
                          64 x 64 images in [-.5, .5]); RSSM (the block GRU ``_core`` of 8 blocks with its three input
                          layers, the prior of 2 layers on the deterministic state, the posterior of 1 layer on the
                          deterministic state and the image tokens, categorical latents with 1% uniform mixture and
                          straight-through one-hot samples, zero initial state, actions clipped to [-1, 1]); Decoder
                          (block-linear of the deterministic state plus a 2-layer MLP of the stochastic state to a
                          4 x 4 map, nearest upsampling and 5x5 convolutions, sigmoid output)
    dreamerv3/agent.py    the loss: squared error to the image in [0, 1] summed over pixels (scale 1), the dynamics
                          loss KL(sg(posterior) || prior) (scale 1) and the representation loss KL(posterior ||
                          sg(prior)) (scale .1), each clipped below at 1 nat per time step; the optimizer ``_make_opt``
    embodied/jax/nets.py  Linear, BlockLinear, Conv2D, Norm("rms", eps 1e-4, a scale and no shift) and the truncated
                          normal fan-in initializer (x 1.1368), zero biases
    embodied/jax/opt.py   adaptive gradient clipping (.3, per tensor), RMS scaling (beta .999, eps 1e-20), then
                          momentum (.9), both bias-corrected; learning rate 4e-5 after a linear warm-up of 1000 steps
    embodied/jax/outs.py  the categorical distribution with uniform mixture, its KL, and the image MSE

Deviations:
    * One transition is one 20-dimensional action and the only observation is the image, resized from 224 x 224 to
      the official 64 x 64 by antialiased bilinear interpolation (what the PIL resize of embodied/envs/atari.py
      does when it reduces an image) and rounded to uint8.
    * The data are episodes of PREFIX + 2 frames, each trained from the initial state as one sequence that begins
      with a reset, 170 per batch (the 1024 frames of the official 16 x 64 batch); there is no replay buffer, so
      neither the replay context nor the latents stored in the replay.
    * float32 by default; ``amp=True`` computes in bfloat16 as the official ``jax.compute_dtype`` does.
    * The checkpoint with the lowest held-out world-model loss is kept (the official agent keeps the last one).
    * Reading and predicting are deterministic. The official agent samples the stochastic state when it filters;
      here the mode of each posterior is carried to the next step (sampling is kept for training). The latent that
      is read out is the deterministic state concatenated with the class probabilities (uniform mixture included)
      of the stochastic state: those of the posterior for an observed frame, those of the prior after one step of
      the block GRU for a predicted one. Both go through the same readout, which is fitted on posterior latents
      only: those of every frame of the fitting episodes, filtered from the initial state at every earlier frame
      at most ``history`` before it. That covers the windows of ``World.read`` (at most ``history`` observations)
      and gives the readout the deterministic state after as many steps as a prediction takes (``history`` + 1).
    * The readout centres its input per dimension but divides it by one global deviation: the latent is bounded,
      and the deviations of the sharp posterior probabilities would amplify the more diffuse prior ones.

Throughput (assumed, not measured): a step is 1020 frames through the encoder and the decoder, about 2e12
floating-point operations with its backward pass. At the 3 to 6 steps a second this should give on one recent GPU
in float32, the default 20000 steps (about 520 passes over the 6553 fitting episodes of a full cell) take one to
two hours and the readout a few minutes more; the 64 x 64 frames (0.6 GB) and the readout latents (2 GB) are cached.
"""
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cwm import io

from . import PREFIX, WRIST, Readout, Set, World, chunked, fit_readout, split

SIZE = 64                                                               # the official image resolution
SIZE25M = dict(deter=3072, hidden=384, stoch=32, classes=24, depth=24, units=384, blocks=8, bspace=8)
MULTS, KERNEL, UNIMIX, FREE_NATS = (2, 3, 4, 4), 5, .01, 1.
SCALES = dict(rec=1., dyn=1., rep=.1)


def small(frames, device):
    """uint8 frames (..., H, W, 3) as uint8 images (..., 3, SIZE, SIZE) on ``device``."""
    x = torch.as_tensor(np.ascontiguousarray(frames), device=device)
    lead, x = x.shape[:-3], x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2)
    if x.shape[-2:] != (SIZE, SIZE):
        x = F.interpolate(x.float(), size=(SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False)
        x = x.round().clamp(0, 255).to(torch.uint8)
    return x.reshape(*lead, 3, SIZE, SIZE)


def init(weight, fan):
    """Initializer("trunc_normal", "in") of embodied/jax/nets.py (every ``outscale`` of the world model is 1)."""
    nn.init.trunc_normal_(weight, 0., 1., -2., 2.)
    with torch.no_grad():
        weight.mul_(1.1368 / fan ** .5)


class Linear(nn.Linear):
    def __init__(self, inputs, units):
        super().__init__(inputs, units)
        init(self.weight, inputs), nn.init.zeros_(self.bias)


class Conv(nn.Conv2d):
    def __init__(self, inputs, depth):
        super().__init__(inputs, depth, KERNEL, padding=KERNEL // 2)
        init(self.weight, inputs * KERNEL ** 2), nn.init.zeros_(self.bias)


class BlockLinear(nn.Module):
    """A linear layer whose input and output are split in ``blocks`` groups that do not mix."""

    def __init__(self, inputs, units, blocks):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(blocks, inputs // blocks, units // blocks))
        self.bias = nn.Parameter(torch.zeros(units))
        init(self.weight, inputs)                                       # the fan-in the official initializer computes

    def forward(self, x):
        lead, blocks = x.shape[:-1], len(self.weight)
        x = torch.bmm(x.reshape(-1, blocks, x.shape[-1] // blocks).transpose(0, 1), self.weight)
        return x.transpose(0, 1).reshape(*lead, -1) + self.bias.to(x.dtype)


class Norm(nn.Module):
    """RMS normalization over the features (``axis`` 1 for a map (B, C, H, W)), computed in float32."""

    def __init__(self, units, axis=-1):
        super().__init__()
        self.scale, self.axis = nn.Parameter(torch.ones(units)), axis

    def forward(self, x):
        y, scale = x.float(), self.scale if self.axis == -1 else self.scale.view(-1, 1, 1)
        return (y * (torch.rsqrt(y.square().mean(self.axis, keepdim=True) + 1e-4) * scale)).to(x.dtype)


def layer(inputs, units):
    return nn.Sequential(Linear(inputs, units), Norm(units), nn.SiLU())


def double(x):
    """A map (B, C, H, W) with every pixel repeated 2 x 2."""
    b, c, h, w = x.shape
    return x[:, :, :, None, :, None].expand(b, c, h, 2, w, 2).reshape(b, c, 2 * h, 2 * w)


class Encoder(nn.Module):
    def __init__(self, depth):
        super().__init__()
        depths = (3, *(depth * m for m in MULTS))
        self.convs = nn.ModuleList(Conv(i, o) for i, o in zip(depths, depths[1:]))
        self.norms = nn.ModuleList(Norm(o, 1) for o in depths[1:])
        self.tokens = depths[-1] * (SIZE // 2 ** len(MULTS)) ** 2

    def forward(self, image):
        """uint8 images (..., 3, SIZE, SIZE) -> tokens (..., d)."""
        x = image.reshape(-1, *image.shape[-3:]).float() / 255 - .5
        for conv, norm in zip(self.convs, self.norms):
            x = F.silu(norm(F.max_pool2d(conv(x), 2)))
        return x.reshape(*image.shape[:-3], -1)


class RSSM(nn.Module):
    def __init__(self, tokens, actions, deter, hidden, stoch, classes, blocks):
        super().__init__()
        self.deter, self.stoch, self.classes, self.blocks = deter, stoch, classes, blocks
        self.dynin = nn.ModuleList(layer(i, hidden) for i in (deter, stoch * classes, actions))
        self.dynhid = nn.Sequential(BlockLinear(deter + blocks * 3 * hidden, deter, blocks), Norm(deter), nn.SiLU())
        self.dyngru = BlockLinear(deter, 3 * deter, blocks)
        self.prior = nn.Sequential(layer(deter, hidden), layer(hidden, hidden), Linear(hidden, stoch * classes))
        self.posterior = nn.Sequential(layer(deter + tokens, hidden), Linear(hidden, stoch * classes))

    def core(self, deter, stoch, action):
        """The next deterministic state (..., deter) from the last one, the last stochastic state (..., stoch,
        classes) and the action taken since (``_core``)."""
        groups = lambda x: x.unflatten(-1, (self.blocks, -1))
        action = action / action.abs().clamp_min(1).detach()
        x = torch.cat([f(v) for f, v in zip(self.dynin, (deter, stoch.flatten(-2), action))], -1)
        x = torch.cat((groups(deter), x[..., None, :].expand(*x.shape[:-1], self.blocks, -1)), -1).flatten(-2)
        reset, candidate, update = (v.flatten(-2) for v in groups(self.dyngru(self.dynhid(x))).chunk(3, -1))
        candidate, update = torch.tanh(torch.sigmoid(reset) * candidate), torch.sigmoid(update - 1)
        return update * candidate + (1 - update) * deter

    def probs(self, logits):
        """Class probabilities (..., stoch, classes) with the uniform mixture."""
        p = logits.float().unflatten(-1, (self.stoch, self.classes)).softmax(-1)
        return (1 - UNIMIX) * p + UNIMIX / self.classes

    def sample(self, probs, generator=None):
        """A one-hot sample with straight-through gradients; the mode without a generator."""
        index = probs.argmax(-1) if generator is None else torch.multinomial(
            probs.reshape(-1, self.classes), 1, generator=generator).reshape(probs.shape[:-1])
        return F.one_hot(index, self.classes).to(probs.dtype) + probs - probs.detach()

    def observe(self, tokens, actions, generator=None):
        """Filter the tokens (B, T, d) and the actions (B, T - 1, A) between them from the initial state: the
        deterministic states (B, T, deter), the posterior probabilities and the stochastic states (B, T, stoch,
        classes). As after a reset in the official code, the first step runs on zeros."""
        deter = tokens.new_zeros(len(tokens), self.deter, dtype=torch.float32)
        stoch = deter.new_zeros(len(tokens), self.stoch, self.classes)
        actions = torch.cat((actions.new_zeros(len(tokens), 1, actions.shape[-1]), actions), 1)
        out = []
        for t in range(tokens.shape[1]):
            deter = self.core(deter, stoch, actions[:, t]).float()
            posterior = self.probs(self.posterior(torch.cat((deter, tokens[:, t]), -1)))
            stoch = self.sample(posterior, generator)
            out.append((deter, posterior, stoch))
        return tuple(torch.stack(x, 1) for x in zip(*out))


class Decoder(nn.Module):
    def __init__(self, deter, stoch, depth, units, bspace):
        super().__init__()
        depths = [depth * m for m in MULTS][::-1]
        self.shape, self.bspace = (depths[0], SIZE // 2 ** len(MULTS), SIZE // 2 ** len(MULTS)), bspace
        size = int(np.prod(self.shape))
        self.sp0 = BlockLinear(deter, size, bspace)
        self.sp1 = nn.Sequential(layer(stoch, 2 * units), Linear(2 * units, size))
        self.spnorm = Norm(depths[0], 1)
        self.convs = nn.ModuleList(Conv(i, o) for i, o in zip(depths, depths[1:]))
        self.norms = nn.ModuleList(Norm(o, 1) for o in depths[1:])
        self.imgout = Conv(depths[-1], 3)

    def forward(self, deter, stoch):
        """Images in [0, 1] (..., 3, SIZE, SIZE) from the states (..., deter) and (..., stoch, classes)."""
        (c, h, w), g = self.shape, self.bspace
        x0 = self.sp0(deter).reshape(-1, g, h, w, c // g).permute(0, 1, 4, 2, 3).reshape(-1, c, h, w)
        x1 = self.sp1(stoch.flatten(-2)).reshape(-1, h, w, c).permute(0, 3, 1, 2)
        x = F.silu(self.spnorm(x0 + x1))
        for conv, norm in zip(self.convs, self.norms):
            x = F.silu(norm(conv(double(x))))
        return torch.sigmoid(self.imgout(double(x)).float()).reshape(*deter.shape[:-1], 3, SIZE, SIZE)


def kl(p, q):
    """KL(p || q) of the stochastic state: summed over its categoricals (..., stoch, classes)."""
    return (p * (p.log() - q.log())).sum((-2, -1))


class Model(nn.Module):
    def __init__(self, actions, amp=False, *, deter, hidden, stoch, classes, depth, units, blocks, bspace):
        super().__init__()
        self.amp = amp
        self.encoder = Encoder(depth)
        self.rssm = RSSM(self.encoder.tokens, actions, deter, hidden, stoch, classes, blocks)
        self.decoder = Decoder(deter, stoch * classes, depth, units, bspace)
        self.dim = deter + stoch * classes

    def cast(self, x):
        return torch.autocast(x.device.type, torch.bfloat16, enabled=self.amp)

    def loss(self, image, actions, generator):
        """The world-model loss of dreamerv3/agent.py on uint8 images (B, T, 3, SIZE, SIZE) and the actions
        (B, T - 1, A) between them, and its terms."""
        with self.cast(image):
            deter, posterior, stoch = self.rssm.observe(self.encoder(image), actions, generator)
            prior = self.rssm.probs(self.rssm.prior(deter))
            recon = self.decoder(deter, stoch)
        terms = dict(rec=(recon - image.float() / 255).square().sum((-3, -2, -1)).mean(),
                     dyn=kl(posterior.detach(), prior).clamp_min(FREE_NATS).mean(),
                     rep=kl(posterior, prior.detach()).clamp_min(FREE_NATS).mean())
        return sum(SCALES[k] * v for k, v in terms.items()), {k: float(v.detach()) for k, v in terms.items()}

    def filtered(self, image, actions):
        """``RSSM.observe`` of the images from the initial state, the mode of every posterior carried on."""
        if actions.shape[1] != image.shape[1] - 1:
            raise ValueError(f"{image.shape[1]} observations need the {image.shape[1] - 1} actions between them, "
                             f"got {actions.shape[1]}")
        return self.rssm.observe(self.encoder(image), actions)

    @torch.no_grad()
    def read(self, image, actions):
        """The posterior latents (B, L, dim) of the images (B, L, 3, SIZE, SIZE), each given those before it."""
        with self.cast(image):
            deter, posterior, _ = self.filtered(image, actions)
        return torch.cat((deter, posterior.flatten(-2)), -1)

    @torch.no_grad()
    def predict(self, image, actions, queries):
        """The prior latents (B, k, dim) one step after the images for each query action (B, k, A)."""
        with self.cast(image):
            deter, _, stoch = (x[:, -1:].expand(-1, queries.shape[1], *x.shape[2:])
                               for x in self.filtered(image, actions))
            deter = self.rssm.core(deter, stoch, queries).float()
            prior = self.rssm.probs(self.rssm.prior(deter))
        return torch.cat((deter, prior.flatten(-2)), -1)


class LaProp:
    """The optimizer of dreamerv3/agent.py (``_make_opt``): adaptive gradient clipping, scaling by the root mean
    square of the gradients, then momentum, with a linear warm-up of the learning rate from zero."""

    def __init__(self, parameters, lr=4e-5, agc=.3, eps=1e-20, beta1=.9, beta2=.999, warmup=1000):
        self.parameters = [p for p in parameters if p.requires_grad]
        self.lr, self.agc, self.eps, self.beta1, self.beta2, self.warmup, self.count = lr, agc, eps, beta1, beta2, \
            warmup, 0
        self.nu, self.mu = ([torch.zeros_like(p) for p in self.parameters] for _ in range(2))

    @torch.no_grad()
    def step(self):
        lr = self.lr * min(1., self.count / self.warmup)               # the schedule is read before the count grows
        self.count += 1
        for p, nu, mu in zip(self.parameters, self.nu, self.mu):
            g = p.grad / torch.clamp_min(p.grad.norm() / (self.agc * p.norm().clamp_min(1e-3)), 1.)
            nu.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            g = g / ((nu / (1 - self.beta2 ** self.count)).sqrt() + self.eps)
            mu.mul_(self.beta1).add_(g, alpha=1 - self.beta1)
            p.add_(mu, alpha=-lr / (1 - self.beta1 ** self.count))
            p.grad = None


def fit(out, root, *, history=PREFIX + 1, steps=20000, seed=0, device="cuda", batch=170, validate=250,
        readout_steps=5000, amp=False, **sizes):
    out, device, started = Path(out), torch.device(device), time.time()
    sizes = {**SIZE25M, **sizes}
    torch.manual_seed(seed)
    data = Set(root, "corpus")
    rows = np.arange(len(data))
    frames = torch.cat([small(data.observations("frames", rows[i:i + 64], 0), device)
                        for i in range(0, len(rows), 64)])               # (N, PREFIX + 2, 3, SIZE, SIZE) uint8
    actions = torch.as_tensor(data.actions[:, :PREFIX + 1], device=device)
    states = torch.as_tensor(data.observations("states", rows, 0)).float()
    fit_rows, held_rows = (torch.as_tensor(r, device=device) for r in split(len(data), seed))
    model = Model(actions.shape[-1], amp, **sizes).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"dreamer: {parameters:,} parameters, {len(fit_rows)} fitting and {len(held_rows)} held-out episodes",
          flush=True)
    optimizer, generator = LaProp(model.parameters()), torch.Generator().manual_seed(seed)
    noise = torch.Generator(device=device).manual_seed(seed)             # samples the stochastic states

    @torch.no_grad()
    def held_loss():
        """The world-model loss on the held-out episodes, with the same latent noise at every call."""
        fixed, total = torch.Generator(device=device).manual_seed(seed + 1), 0.
        for i in range(0, len(held_rows), 256):
            e = held_rows[i:i + 256]
            total += float(model.loss(frames[e], actions[e], fixed)[0]) * len(e)
        return total / len(held_rows)

    best, mean = (float("inf"), 0, None), {}
    cudnn, torch.backends.cudnn.deterministic = torch.backends.cudnn.deterministic, True
    for step in range(1, steps + 1):
        e = fit_rows[torch.randint(len(fit_rows), (batch,), generator=generator).to(device)]
        loss, terms = model.loss(frames[e], actions[e], noise)
        loss.backward()
        optimizer.step()
        mean = {k: mean.get(k, 0.) + v for k, v in terms.items()}
        if step % validate == 0 or step == steps:
            held, count = held_loss(), (step - 1) % validate + 1
            if held < best[0]:
                best = (held, step, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            print(f"dreamer step {step}: " + " ".join(f"{k} {v / count:.3f}" for k, v in mean.items())
                  + f" held {held:.3f} (best {best[0]:.3f} at {best[1]}) {time.time() - started:.0f}s", flush=True)
            mean = {}
    torch.backends.cudnn.deterministic = cudnn
    model.load_state_dict(best[2])
    model.eval().requires_grad_(False)

    # the readout: posterior latents of every frame, filtered from every earlier frame at most ``history`` before it
    starts = range(frames.shape[1])
    frame = torch.cat([torch.arange(s, min(len(starts), s + history + 1)) for s in starts])
    z = torch.cat([torch.cat([model.read(frames[e, s:s + history + 1], actions[e, s:s + history]).cpu()
                              for s in starts], 1) for e in fit_rows.split(256)])
    fit_rows, held_rows = fit_rows.cpu(), held_rows.cpu()
    readout = Readout(model.dim)
    readout.scale(z, states[fit_rows][:, frame])
    readout.xs.fill_(float(z.flatten(0, 1).var(0).mean().sqrt()))        # one deviation for the bounded latent

    def pairs(step):
        e = torch.randint(len(fit_rows), (256,), generator=generator)
        i = torch.randint(z.shape[1], (256,), generator=generator)
        return z[e, i], states[fit_rows[e], frame[i]]
    fit_readout(readout, pairs, readout_steps, device=device)
    first = max(0, PREFIX + 1 - history)
    with torch.no_grad():
        predicted = torch.cat([readout(model.predict(
            frames[e, first:PREFIX + 1], actions[e, first:PREFIX], actions[e, PREFIX:PREFIX + 1]))[:, 0].cpu()
            for e in held_rows.to(device).split(256)])
    meta = dict(model="dreamer", size="size25m" if sizes == SIZE25M else "custom", sizes=sizes, amp=amp,
                actions=actions.shape[-1], parameters=parameters, history=history, steps=steps, seed=seed,
                batch=batch, readout_steps=readout_steps, selected_step=best[1], held_loss=best[0],
                fit_episodes=len(fit_rows), seconds=time.time() - started,
                held_mse=float((predicted - states[held_rows, PREFIX + 1]).square().sum(-1).mean()))
    io.write_json(meta, out / "fit.json")
    io.save(dict(meta=meta, model=best[2], readout={k: v.cpu() for k, v in readout.state_dict().items()}),
            out / "fit.pt")
    return meta


class Dreamer(World):
    inputs, batch = "frames", 64

    def __init__(self, saved, device):
        self.meta, self.device, self.history = saved["meta"], torch.device(device), saved["meta"]["history"]
        self.model = Model(self.meta["actions"], self.meta["amp"], **self.meta["sizes"])
        self.model.load_state_dict(saved["model"])
        self.model.to(self.device).eval().requires_grad_(False)
        self.readout = Readout(self.model.dim)
        self.readout.load_state_dict(saved["readout"])
        self.readout.to(self.device).eval()

    def actions(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def read(self, obs, actions):
        latent = self.model.read(small(obs, self.device), self.actions(actions))[:, -1]
        return self.readout(latent).double().cpu().numpy()

    @torch.no_grad()
    def predict(self, obs, actions, queries):
        latent = self.model.predict(small(obs, self.device), self.actions(actions), self.actions(queries))
        return self.readout(latent).double().cpu().numpy()

    def trace(self, obs, actions):
        """World.trace, with the L - 1 actions between the L observations of every window: the shared one hands
        the read of the last observation one action too few, which only a model that reads actions notices."""
        first = lambda t: max(0, t + 1 - self.history)
        read = [chunked(self.read, self.batch, obs[:, first(t):t + 1], actions[:, first(t):t])
                for t in range(obs.shape[1])]
        predicted = [chunked(self.predict, self.batch, obs[:, first(t):t + 1], actions[:, first(t):t],
                             actions[:, t:t + 1])[:, 0] for t in range(obs.shape[1] - 1)]
        return np.stack(read, 1), np.stack(predicted, 1) if predicted else np.empty((len(obs), 0, len(WRIST)))


def load(out, device="cuda"):
    return Dreamer(io.load(Path(out) / "fit.pt"), device)
