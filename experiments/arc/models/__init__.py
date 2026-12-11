"""World models compared on the gain-fault dial (experiments/arc/compare.py), behind one interface.

Each module of this package is one world model, fitted on the factual ``corpus`` set of a dial cell and read out to
the two wrist angles, the coordinates every arm is scored in:

    fit(out, root, *, history, steps, seed, device)    writes out/fit.pt (last) and out/fit.json, which holds
                                                       ``held_mse``: the held-out error of the scored transition
    load(out, device) -> World

``root`` is a cell written by gain_dial.py (``simulate``, then ``render`` for the models that read pixels). A
``World`` answers two questions on at most ``history`` observations, frames (N, L, H, W, 3) uint8 or wrist states
(N, L, 2), with the actions (N, L - 1, A) executed between them: what the wrist angles of the last observation are
(``read``) and what they will be after each of some query actions (``predict``). The observed residual is carried
between actions outside the model (compare.py), so a module holds nothing but the world model of its paper.

    paper     the repository's history predictor on a frozen encoder (the paper's world model), or on wrist states
    dinowm    DINO-WM: a causal transformer over frozen DINOv2 patch tokens
    adapt     Scaling to Adapt: an in-context predictor that attends to the transitions of the prefix
    picr      PICR: Lagrangian dynamics conditioned on a context inferred from the recent wrist states
"""
import numpy as np
import torch

from cwm import predictor
from gain_dial import PREFIX, WRIST


class Set:
    """A simulated set of a dial cell: wrist ``states`` (N, PREFIX + 1, 2) of the prefix, ``actions`` (N, PREFIX +
    queries, A), ``truth`` (N, draws, queries, 2), the bootstrap ``weights`` and, once rendered, ``frames``
    (N, PREFIX + 1, H, W, 3) and ``outcomes`` (N, draws, H, W, 3) as memory maps."""

    def __init__(self, root, name):
        data = np.load(root / f"{name}.npz")
        self.states, self.actions = data["states"][..., WRIST], data["actions"].astype(np.float32)
        self.truth, self.weights = data["truth"][..., WRIST], data["parent_bootstrap_weights"]
        self.frames = self.outcomes = None
        if (root / f"{name}_frames.json").exists():
            self.frames = np.load(root / f"{name}_frames.npy", mmap_mode="r")
            self.outcomes = np.load(root / f"{name}_outcomes.npy", mmap_mode="r")

    def __len__(self):
        return len(self.states)

    def observations(self, inputs, rows, draw=None):
        """Observations of parents ``rows``: the prefix (len, PREFIX + 1, ...), followed by the outcome of the
        executed action under ``draw`` if given (len, PREFIX + 2, ...)."""
        rows = np.asarray(rows)
        if inputs == "states":
            return self.states[rows] if draw is None else np.concatenate(
                (self.states[rows], self.truth[rows, draw, :1]), 1)
        if self.frames is None:
            raise FileNotFoundError("this set has no frames: run gain_dial.py render")
        order = np.argsort(rows, kind="stable")                         # memory maps read fastest in file order
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        frames = self.frames[rows[order]]
        if draw is not None:
            frames = np.concatenate((frames, self.outcomes[rows[order], draw][:, None]), 1)
        return frames[inverse]


def split(episodes, seed):
    """Fitting and validation episodes of a factual set (cwm.predictor.split_episodes; the third part is reserved)."""
    fit, held, _ = predictor.split_episodes(episodes, seed)
    return fit.numpy(), held.numpy()


def images(frames, size, mean, std, device):
    """uint8 frames (..., H, W, 3) as normalized images (..., 3, size, size) on ``device``."""
    x = torch.as_tensor(np.ascontiguousarray(frames), device=device)
    lead, x = x.shape[:-3], x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2).float() / 255
    if x.shape[-1] != size or x.shape[-2] != size:
        x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    scale = lambda v: torch.tensor(v, device=device).view(1, 3, 1, 1)
    return ((x - scale(mean)) / scale(std)).reshape(*lead, 3, size, size)


class Readout(torch.nn.Module):
    """A latent to the wrist angles: a two-layer MLP on a vector latent (..., d), or on the attention-pooled tokens
    of a latent (..., tokens, d). Inputs and targets are standardized by the statistics passed to ``scale``."""

    def __init__(self, dim, tokens=False, hidden=512, out=len(WRIST)):
        super().__init__()
        if tokens:
            self.query = torch.nn.Parameter(torch.zeros(1, 1, dim))
            self.pool = torch.nn.MultiheadAttention(dim, 4, batch_first=True)
        self.tokens = tokens
        self.mlp = torch.nn.Sequential(torch.nn.Linear(dim, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, hidden),
                                       torch.nn.GELU(), torch.nn.Linear(hidden, out))
        for name, value in (("xm", torch.zeros(dim)), ("xs", torch.ones(dim)), ("ym", torch.zeros(out)),
                            ("ys", torch.ones(out))):
            self.register_buffer(name, value)

    def scale(self, latents, targets):
        flat = latents.reshape(-1, latents.shape[-1]).float()
        self.xm.copy_(flat.mean(0)), self.xs.copy_(flat.std(0).clamp_min(1e-4))
        targets = torch.as_tensor(targets).reshape(-1, targets.shape[-1]).float()
        self.ym.copy_(targets.mean(0)), self.ys.copy_(targets.std(0).clamp_min(1e-6))

    def normalized(self, latent):
        x = (latent.float() - self.xm) / self.xs
        if self.tokens:
            lead, x = x.shape[:-2], x.reshape(-1, *x.shape[-2:])
            x = self.pool(self.query.expand(len(x), -1, -1), x, x, need_weights=False)[0][:, 0].reshape(*lead, -1)
        return self.mlp(x)

    def loss(self, latent, target):
        return torch.nn.functional.mse_loss(self.normalized(latent), (target.float() - self.ym) / self.ys)

    def forward(self, latent):
        return self.normalized(latent) * self.ys + self.ym


def fit_readout(readout, batch, steps, lr=1e-3, device="cuda"):
    """Fit ``readout`` on batches ``batch(step) -> (latent, wrist angles)`` of a frozen model (AdamW, cosine)."""
    readout.to(device).train()
    optimizer = torch.optim.AdamW(readout.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        latent, target = batch(step)
        loss = readout.loss(latent.to(device), torch.as_tensor(target, device=device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return readout.eval()


class World:
    """A fitted world model and its readout. A subclass sets ``inputs`` ("frames" or "states"), ``history`` (the
    most observations it reads) and ``batch``, and defines ``read`` and ``predict`` on numpy arrays; both return
    float64 wrist angles."""
    inputs, history, batch = "frames", 1, 64

    def read(self, obs, actions):
        """Wrist angles (N, 2) of the last of the observations (N, L, ...), L <= history."""
        raise NotImplementedError

    def predict(self, obs, actions, queries):
        """Wrist angles (N, k, 2) after the observations (N, L, ...) for each query action (N, k, A)."""
        raise NotImplementedError

    def trace(self, obs, actions):
        """The wrist angles read from every observation given those before it (N, L, 2), and those predicted for
        each next observation under the executed action (N, L - 1, 2)."""
        first = lambda t: max(0, t + 1 - self.history)
        read = [chunked(self.read, self.batch, obs[:, first(t):t + 1], actions[:, first(t):t])
                for t in range(obs.shape[1])]
        predicted = [chunked(self.predict, self.batch, obs[:, first(t):t + 1], actions[:, first(t):t],
                             actions[:, t:t + 1])[:, 0] for t in range(obs.shape[1] - 1)]
        return np.stack(read, 1), np.stack(predicted, 1) if predicted else np.empty((len(obs), 0, len(WRIST)))


def chunked(function, size, *arrays):
    """``function`` on consecutive chunks of ``size`` rows of the arrays, concatenated."""
    return np.concatenate([np.asarray(function(*(x[i:i + size] for x in arrays)), np.float64)
                           for i in range(0, len(arrays[0]), size)])


def quiet():
    """stable-pretraining settings for the many short fits of this folder: no per-epoch requeue checkpoint, no
    hardware log at every step, and no POSIX-signal report where the platform has no SIGUSR1."""
    import signal
    import stable_pretraining
    if not hasattr(signal, "SIGUSR1"):
        stable_pretraining.manager.print_signal_info = lambda *a, **k: None
    stable_pretraining.set(requeue_checkpoint=False)
    stable_pretraining.callbacks.HardwareMonitor.on_train_batch_end = lambda *a, **k: None


__all__ = ["PREFIX", "WRIST", "Set", "World", "Readout", "chunked", "fit_readout", "images", "quiet", "split"]
