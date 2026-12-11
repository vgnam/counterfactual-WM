"""PICR (Lee, Kim, On, Yang, "Physics-Informed Causal Reasoning for Nonstationary Robot Dynamics", arXiv 2611.19251):
Lagrangian dynamics of the two wrist joints, conditioned through FiLM on a context that an MLP infers from the recent
wrist states and commands. Written from the paper and its released code (github.com/jungbbal/PICR, ``src/cdelan``
with ``configs/picr.yaml``), which settles what the paper leaves open.

Taken from the paper:
  context     Sec. 4.2.1, App. A.1, Eqs. 4-8: an MLP with two SiLU layers of 256 units reads the flattened window of
              frames (q_k, dq_k, input of the step before k) and gives a 4-d Gaussian; mu = 10 tanh(. / 10), the log
              variance is clipped to [-10, 5], z = 10 tanh((mu + sigma eps) / 10) in training and z = mu afterwards.
  Lagrangian  Sec. 4.2.2, App. A.2, Eqs. 9-17: three networks of q, each one SiLU layer and two FiLM layers of 1024
              units, a <- (1 + psi(gamma(z))) (W h + b) + psi(beta(z)) with psi(u) = 0.3 * 3 tanh(u / 3) and gamma,
              beta linear in z and zero at the start: the diagonal and the strict lower triangle of A, with
              H = A A' + 1e-4 I and A_ii = softplus(.) + 1e-3 (Eq. 13), and the potential V. Their derivatives in q
              are carried forward along the layers (Eqs. 16-17); c(q, dq) = (dH/dt) dq - d(dq' H dq / 2)/dq and
              g = dV/dq follow from them, and the motion is q'' = H^-1 (tau - c - g) (Eq. 1) with z fixed.
  integration Sec. 4.2.2, App. E: dq <- dq + q'' dt, q <- q + (dq + dq_next) dt / 2 (trapezoid) with dt = 20 ms.
  losses      Sec. 4.2.3: lambda_a L_qdd + lambda_ID L_ID + lambda_con L_con + lambda_KL L_KL with lambda_con = 0.1,
              lambda_KL = 1e-4 and the contrastive loss of Eq. 3 on the directions of mu at temperature 0.1.
  training    Table 2, App. B.1: Adam, learning rate 3e-4 on a cosine schedule, batches of 256. From the code:
              lambda_a = 1, weight decay 1e-6, the schedule ends at a tenth of the rate, gradients clipped at norm
              10, a weight average of decay 0.999 that is the model validated and kept, H solved with 1e-6 I added
              and accelerations clamped to 1e3 rad/s^2.

Adapted to this benchmark (wrist angles only, every 0.16 s; position commands; no label of the disturbance):
  velocities  none is measured: dq_k = (q_k - q_{k-1}) / 0.16 s, the mean velocity of the transition before k. The
              motion starts from that of the last observation, and from zero when one observation is given.
  units       the dynamics take angles (rad) and commands as they are; time is counted in the paper's steps of
              20 ms, so dt = 1, velocities are rad per step and the clamp on accelerations is 0.4 rad per step^2. A
              joint that settles within an observation interval then has forces and inertia of the order of one,
              the scale of the networks at their start; counted in seconds they are of the order of 1e3 (the
              paper's torques are measured, and carry that scale themselves).
  window      a frame needs the observation before it, so L given observations make L - 1 frames (q_k, dq_k, the
              command executed before k), at most history - 1 = 4 where the paper has 12; they fill the last slots
              of the encoder input, each with a flag, and the other slots are zero. One observation gives the empty
              window, so its context is a constant the encoder learns (a default context). The channels of a frame
              are standardized with the statistics of the fitting episodes (an option of the code, off in its
              configuration): angles and commands below 0.7 leave the SiLU encoder close to linear, and a gain
              fault, the product of a command and the disturbance, was then not found by the context.
  actuator    the input is a normalized position target held for 0.16 s, not a torque, and no torque is measured.
              tau = f(command, q, dq; z) is one more network of the same FiLM form (64 units) in front of the
              Lagrangian terms: the generalized force of the position servo, damping included, with the context
              conditioning it as it conditions H and V. Nothing else is added: no residual on the acceleration and
              no direct path from the command to the next state.
  integration the command is held while the motion is integrated over the 0.16 s in 8 trapezoid steps of the
              paper's 20 ms.
  losses      L_qdd and L_ID compare with measured accelerations and torques. L_qdd, the one-step prediction of the
              model in acceleration units scaled per joint, becomes the squared error of the angles predicted for
              the next observation, scaled by the standard deviation of each joint's displacement between
              observations; L_ID has no counterpart, the torque being the model's own. The loss backpropagates
              through the 8 steps, the actuator and z.
  contrastive the weights of Eq. 3 are a kernel on the payload labels. No label is given here, so w_ij = 1 for two
              windows of one episode (they share the hidden disturbance) and 0 otherwise, the ``episode`` form of
              the code: a batch holds two windows of each of 128 episodes. The code wants the two a full window
              apart; an episode of six observations has no such pair, so they only share no frame, and empty
              windows take no part.
  training    every window predicts the transition after it. The first window of an episode has 1..history given
              observations, uniformly, and ends at any transition with that many before it; the second ends at
              another transition, with a length drawn uniformly among those that share no frame with the first.
              The 40 epochs become ``steps``; the weights kept are those of the lowest held-out error on the scored
              transition, validated every 250 steps.
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from cwm import io

from . import PREFIX, WRIST, Set, World, split

DT = 8.                                                    # two observations are 0.16 s apart: 8 steps of 20 ms
SIZES = dict(latent=4, encoder=256, hidden=1024, actuator=64, depth=2, substeps=8)
WEIGHTS = dict(prediction=1., contrastive=.1, kl=1e-4)
BATCH, RATE, DECAY, AVERAGE, CLIP, TEMPERATURE, VALIDATE = 256, 3e-4, 1e-6, .999, 10., .1, 250
LIMIT = 1e3 * .02 ** 2                                     # the clamp on accelerations, 1e3 rad/s^2, per step^2


def slope(x):
    """SiLU'(x)."""
    s = torch.sigmoid(x)
    return s * (1 + x * (1 - s))


class Film(torch.nn.Module):
    """y(x; z) of Eqs. 9-15: a SiLU layer, ``depth`` FiLM layers and a linear output. ``jacobian`` also returns
    dy/dx (B, out, in) at fixed z, carried forward along the layers (Eqs. 16-17)."""

    def __init__(self, inputs, hidden, out, latent, depth, limit=.3, temperature=3.):
        super().__init__()
        self.limit, self.temperature = limit, temperature
        self.first, self.last = torch.nn.Linear(inputs, hidden), torch.nn.Linear(hidden, out)
        self.layers = torch.nn.ModuleList(torch.nn.Linear(hidden, hidden) for _ in range(depth))
        self.films = torch.nn.ModuleList(torch.nn.Linear(latent, 2 * hidden) for _ in range(depth))
        for film in self.films:                            # gamma and beta: the network starts unconditioned
            torch.nn.init.zeros_(film.weight), torch.nn.init.zeros_(film.bias)

    def forward(self, x, z, jacobian=False):
        through = lambda layer, j: F.linear(j.mT, layer.weight).mT
        a = self.first(x)
        h, j = F.silu(a), slope(a)[..., None] * self.first.weight if jacobian else None
        for layer, film in zip(self.layers, self.films):
            gamma, beta = (self.limit * self.temperature * torch.tanh(film(z) / self.temperature)).chunk(2, -1)
            a = (1 + gamma) * layer(h) + beta
            h, j = F.silu(a), (slope(a) * (1 + gamma))[..., None] * through(layer, j) if jacobian else None
        return (self.last(h), through(self.last, j)) if jacobian else self.last(h)


class Lagrangian(torch.nn.Module):
    """The inertia H (B, n, n), the Coriolis and centrifugal force c (B, n) and the gradient g (B, n) of the
    potential at (q, dq), conditioned on z."""

    def __init__(self, dof, hidden, latent, depth):
        super().__init__()
        self.diagonal, self.lower, self.potential = (Film(dof, hidden, out, latent, depth)
                                                     for out in (dof, dof * (dof - 1) // 2, 1))
        self.register_buffer("below", torch.tril_indices(dof, dof, -1), persistent=False)

    def forward(self, q, dq, z):
        n, (row, column) = q.shape[-1], self.below
        (d, dd), (o, do), (_, dv) = (net(q, z, True) for net in (self.diagonal, self.lower, self.potential))
        a, da, i = q.new_zeros(len(q), n, n), q.new_zeros(len(q), n, n, n), torch.arange(n, device=q.device)
        a[:, i, i], da[:, i, i] = F.softplus(d) + 1e-3, torch.sigmoid(d)[..., None] * dd
        a[:, row, column], da[:, row, column] = o, do
        h = a @ a.mT + 1e-4 * torch.eye(n, device=q.device)
        dh = torch.einsum("bim,bjmk->bijk", a, da)
        dh = dh + dh.transpose(1, 2)                       # dH_ij / dq_k
        c = torch.einsum("bijk,bj,bk->bi", dh, dq, dq) - .5 * torch.einsum("bijk,bi,bj->bk", dh, dq, dq)
        return h, c, dv[:, 0]


class Dynamics(torch.nn.Module):
    """PICR on windows of ``history`` observations q (B, history, n) with the commands u (B, history - 1, m)
    between them, of which the last ``given`` (B,) are known; m = ``actions`` commands drive the n coordinates
    (one each unless given)."""

    def __init__(self, history, latent, encoder, hidden, actuator, depth, substeps, dof=len(WRIST), actions=None):
        super().__init__()
        actions = actions or dof
        self.history, self.substeps, self.frame = history, substeps, 2 * dof + actions + 1
        widths = [max(history - 1, 1) * self.frame, encoder, encoder]
        self.encoder = torch.nn.Sequential(*(m for a, b in zip(widths, widths[1:])
                                             for m in (torch.nn.Linear(a, b), torch.nn.SiLU())))
        self.mean, self.logvar = torch.nn.Linear(encoder, latent), torch.nn.Linear(encoder, latent)
        self.lagrangian = Lagrangian(dof, hidden, latent, depth)
        self.actuator = Film(2 * dof + actions, actuator, dof, latent, depth)
        for name, size in (("center", 2 * dof + actions), ("spread", 2 * dof + actions), ("scale", dof)):
            self.register_buffer(name, torch.zeros(size) if name == "center" else torch.ones(size))

    def standardize(self, q, u):
        """Set the statistics of the frames, and of the displacement between two observations, from episodes."""
        move = q[:, 1:] - q[:, :-1]
        frames = torch.cat((q[:, 1:], move / DT, u), -1).flatten(0, 1)
        self.center.copy_(frames.mean(0)), self.spread.copy_(frames.std(0)), self.scale.copy_(move.flatten(0, 1).std(0))

    def context(self, q, u, given):
        """Mean and log variance of the context (B, latent), and the velocity at the last observation (B, n)."""
        known = (torch.arange(self.history - 1, device=q.device) >= self.history - given[:, None])[..., None]
        dq = (q[:, 1:] - q[:, :-1]) / DT * known
        frames = (torch.cat((q[:, 1:], dq, u), -1) - self.center) / self.spread
        frames = torch.cat((frames, torch.ones_like(u[..., :1])), -1) * known
        if self.history == 1:                              # no frame: the one slot stays empty
            frames, dq = q.new_zeros(len(q), 1, self.frame), q.new_zeros(len(q), 1, q.shape[-1])
        h = self.encoder(frames.flatten(1))
        return 10 * torch.tanh(self.mean(h) / 10), self.logvar(h).clamp(-10, 5), dq[:, -1]

    def step(self, q, dq, u, z):
        """The angles (B, n) reached from (q, dq) under the command u held for DT."""
        dt, damping = DT / self.substeps, 1e-6 * torch.eye(q.shape[-1], device=q.device)
        for _ in range(self.substeps):
            h, c, g = self.lagrangian(q, dq, z)
            tau = self.actuator(torch.cat((u, q, dq), -1), z)
            a = torch.linalg.solve(h + damping, (tau - c - g)[..., None])[..., 0]
            new = dq + torch.nan_to_num(a, 0., LIMIT, -LIMIT).clamp(-LIMIT, LIMIT) * dt
            q, dq = q + .5 * (dq + new) * dt, new
        return q

    def forward(self, q, u, given, command, noise=None):
        mean, logvar, dq = self.context(q, u, given)
        z = mean if noise is None else 10 * torch.tanh((mean + noise * torch.exp(.5 * logvar)) / 10)
        return self.step(q[:, -1], dq, command, z), mean, logvar

    @torch.no_grad()
    def predict(self, q, u, commands):
        """The angles (N, k, n) after L <= history observations q (N, L, n), with the commands u (N, L - 1, n)
        between them, for each of the commands (N, k, n)."""
        pad, k, given = self.history - q.shape[1], commands.shape[1], q.new_full((len(q),), q.shape[1])
        q = torch.cat((q[:, :1].expand(-1, pad, -1), q), 1)
        mean, _, dq = self.context(q, torch.cat((u.new_zeros(len(u), pad, u.shape[-1]), u), 1), given)
        each = lambda x: x[:, None].expand(-1, k, -1).flatten(0, 1)
        return self.step(each(q[:, -1]), each(dq), commands.flatten(0, 1), each(mean)).reshape(len(q), k, -1)


def contrastive(mean, episode, valid):
    """Eq. 3 on the windows ``valid`` (B,): the positives of a window are the other windows of its episode."""
    z, eye = F.normalize(mean, dim=-1), torch.eye(len(mean), dtype=torch.bool, device=mean.device)
    similarity = (z @ z.T / TEMPERATURE).masked_fill(eye | ~valid, torch.finfo(z.dtype).min)
    positive = (episode[:, None] == episode) & ~eye & valid & valid[:, None]
    log = (similarity - similarity.logsumexp(1, keepdim=True)).masked_fill(~positive, 0.)
    anchors = positive.any(1)
    return (-log.sum(1) / positive.sum(1).clamp_min(1))[anchors].mean() if anchors.any() else mean.new_zeros(())


def fit(out, root, *, history=PREFIX + 1, steps=10000, seed=0, device="cuda", **sizes):
    out, sizes, start = Path(out), {**SIZES, **sizes}, time.time()
    data = Set(root, "corpus")
    q = torch.as_tensor(data.observations("states", np.arange(len(data)), 0), dtype=torch.float32, device=device)
    u = torch.as_tensor(data.actions[:, :PREFIX + 1][..., WRIST], device=device)
    fit_rows, held_rows = (torch.as_tensor(rows, device=device) for rows in split(len(data), seed))
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = Dynamics(history, **sizes).to(device)
    model.standardize(q[fit_rows], u[fit_rows])
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(AVERAGE)).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE, weight_decay=DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.1 * RATE)
    pairs, transitions, first = min(BATCH // 2, len(fit_rows)), u.shape[1], max(PREFIX + 1 - history, 0)

    def batch():
        """Two windows of each of ``pairs`` episodes that share no frame: the transition t each one predicts and
        the number of observations given before it."""
        among = lambda low, high: low + (torch.rand(pairs, generator=generator) * (high - low + 1)).long()
        e = fit_rows[torch.randperm(len(fit_rows), generator=generator)[:pairs].to(device)].repeat(2)
        given = among(1, min(history, transitions))
        t = among(given - 1, transitions - 1)
        other = (t + among(1, transitions - 1)) % transitions
        free = torch.where(other > t, other - t + 1, torch.where(other <= t - given + 1, other + 1, 1))
        t, given = torch.cat((t, other)), torch.cat((given, among(1, free.clamp_max(history))))
        noise = torch.randn(2 * pairs, sizes["latent"], generator=generator)
        t, given, noise = t.to(device), given.to(device), noise.to(device)
        index = (t[:, None] + torch.arange(1 - history, 1, device=device)).clamp_min(0)
        return e, (q[e[:, None], index], u[e[:, None], index[:, :-1]], given, u[e, t], noise), q[e, t + 1]

    def held(module):
        predicted = module.predict(q[held_rows, first:PREFIX + 1], u[held_rows, first:PREFIX], u[held_rows, PREFIX:])
        return float((predicted[:, 0] - q[held_rows, PREFIX + 1]).square().sum(-1).mean())

    best = (math.inf, None, 0)
    for step in range(1, steps + 1):
        e, inputs, target = batch()
        predicted, mean, logvar = model(*inputs)
        terms = dict(prediction=((predicted - target) / model.scale).square().mean(),
                     contrastive=contrastive(mean, e, inputs[2] > 1),
                     kl=-.5 * (1 + logvar - mean.square() - logvar.exp()).sum(-1).mean())
        optimizer.zero_grad()
        sum(WEIGHTS[name] * term for name, term in terms.items()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        schedule.step()
        average.update_parameters(model)
        if step % VALIDATE == 0 or step == steps:
            error = held(average.module)
            if error < best[0] or best[1] is None:
                best = (error, {k: v.detach().cpu().clone() for k, v in average.module.state_dict().items()}, step)
            print(f"picr step {step}  " + "  ".join(f"{name} {term.item():.4g}" for name, term in terms.items())
                  + f"  held {error:.3e}  {time.time() - start:.0f} s", flush=True)
    meta = dict(model="picr", history=history, steps=steps, seed=seed, **sizes, selected_step=best[2],
                parameters=sum(p.numel() for p in model.parameters()), fit_episodes=len(fit_rows),
                seconds=round(time.time() - start, 1), held_mse=best[0])
    io.write_json(meta, out / "fit.json")
    io.save(dict(meta=meta, sizes=sizes, state=best[1]), out / "fit.pt")
    return meta


class PICR(World):
    inputs = "states"

    def __init__(self, saved, device):
        self.meta, self.device = saved["meta"], device
        self.history, self.batch = saved["meta"]["history"], 256
        self.model = Dynamics(self.history, **saved["sizes"])
        self.model.load_state_dict(saved["state"])
        self.model.to(device).eval()

    def read(self, obs, actions):
        return np.asarray(obs[:, -1], np.float64)

    def predict(self, obs, actions, queries):
        own = lambda x: torch.as_tensor(np.asarray(x)[..., WRIST], dtype=torch.float32, device=self.device)
        obs = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        return self.model.predict(obs, own(actions), own(queries)).double().cpu().numpy()


def load(out, device="cuda"):
    return PICR(io.load(Path(out) / "fit.pt"), device)
