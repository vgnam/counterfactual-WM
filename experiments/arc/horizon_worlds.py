"""Learned world models on the windows of experiments/arc/horizon.py, each alone, with the paper's residual transport
and with ARC on top.

    python experiments/arc/horizon.py simulate --set corpus
    python experiments/arc/horizon_worlds.py encode --task reacher                  # g100/features/<encoder>/
    python experiments/arc/horizon_worlds.py fit --task reacher --model paper --inputs states
    python experiments/arc/horizon_worlds.py score                                  # arc/horizon/worlds.json

A world model is fitted on the factual ``corpus`` set and rolled out over the H transitions of a window on its own
output (``--limit N``: on its first N episodes, 768 being the size of the set the programs are fitted and
selected on; states only). It reads observations as vectors: the state coordinates that move, standardized
(``states``), or the features of a frozen encoder (``frames``; the frames are encoded as they are rendered and
none is kept), which a readout fitted on the corpus maps to the scored coordinates. No model is trained on pixels.

    paper    the repository's history predictor (cwm.predictor), the world model of the paper: the last observation
             on states, the last three on frames; the weight decay of the lower held-out error, of .3 and 1e-4
    adapt    an in-context predictor after Scaling to Adapt (arXiv 2611.38657; models/adapt.py is the official
             model, on pixels): the query, a latent and an action, cross-attends to tokens of transitions observed
             in the same world, with a learned null token when there is none, and a residual head predicts the
             successor. The official model learns a CNN encoder with SIGReg and builds a transition token from two
             latents and their feature maps; here the latent is the observation vector, so the token reads the
             first latent and the scaled displacement, and there is no regularizer. The context of a query is K
             consecutive transitions of its episode that do not contain it, K uniform in 0..H; batches of 256
             (official: 64)
    picr     PICR (arXiv 2611.19251, models/picr.py): Lagrangian dynamics of the scored coordinates, standardized,
             conditioned on a context inferred from a window of them; velocities are differences of observations.
             States only

``adapt`` and ``picr`` read the fault from observed transitions. For a counterfactual they are given the executed
segment itself, which carries the fault of the question under every draw, and predict every queried sequence from
its first state. Arms, in the scored coordinates, as in horizon.py:

    predictor     the rollout under the queried actions, without the observed outcome
    other         (adapt, picr) the same, given the executed segment of another draw of the fault: what the rollout
                  owes to reading the fault of the question
    cwm           y + mu(a') - mu(a): residual transport, y the scored coordinates read from the executed segment
    shuffled      the same with the executed segment of another draw of the fault (the paper's control)
    arc/P         cwm + h(a', eps) - h(a, eps): h is what the program P adds to its own run at zero latents, and eps
                  is abduced from the residual y - mu(a) of the executed segment; its prior and noise are calibrated
                  on the same residuals of the factual set. P is ``linear`` or, on states, ``described`` (the
                  written program selected in horizon.py). What ``linear`` adds does not depend on the state, so on
                  frames it needs none.
"""
import argparse
import concurrent.futures
import math
import multiprocessing
import time

import numpy as np
import torch
from torch import nn

import horizon
import tasks
from cwm import arc, io, predictor
from horizon import FIT, H, OUT
from models import Readout, fit_readout, picr, quiet, split

ENCODER = "dinov2s_cls"
MODELS = ("paper", "adapt", "picr")
SETS = ("corpus", "factual", "population")
DECAYS = (.3, 1e-4)
ADAPT = dict(width=128, heads=8, layers=1, feedforward=256, dropout=.1)       # the official sizes


def frames(task, name):
    """The frames of a simulated set, parent by parent: every run of the parent is replayed, checked against its
    recorded states and rendered; (H + 1 + draws * actions * H, 224, 224, 3), the context and then the segments."""
    root, seed = OUT / task / "g100", horizon.SEEDS[name]
    data = np.load(root / f"{name}.npz")
    env = tasks.Task(tasks.spec(task, 1., seed, horizon.STEPS.get(task)))
    try:
        for i in range(len(data["epsilon"])):
            context, segments = [], []
            for e, j in np.ndindex(*data["truth"].shape[1:3]):
                state, first = env.reset(seed + i), not segments
                for t in range(H + 1):
                    if first:
                        np.testing.assert_allclose(state, data["states"][i, t], atol=1e-6, rtol=0)
                        context.append(env.render())
                    if t < H:
                        state = env.step(data["context"][i, t], data["epsilon"][i, 0])
                for t in range(H):
                    state = env.step(data["queries"][i, j, t], data["epsilon"][i, e])
                    np.testing.assert_allclose(state, data["truth"][i, e, j, t], atol=1e-6, rtol=0)
                    segments.append(env.render())
            yield np.stack(context + segments)
    finally:
        env.close()


def encode(task, names, device, most=1024):
    """``features/<encoder>/<set>.npz`` of a cell: ``states`` (N, H + 1, f) and ``truth`` (N, draws, actions, H, f),
    the features of the frames in the layout of the simulated set."""
    from cwm import encoders
    root, frozen = OUT / task / "g100", None
    for name in names:
        out = root / "features" / ENCODER / f"{name}.npz"
        if out.exists() or not (root / f"{name}.npz").exists():
            continue
        frozen = frozen or encoders.load(ENCODER, device)
        shape, pending, features = np.load(root / f"{name}.npz")["truth"].shape[:4], [], []
        for i, parent in enumerate(frames(task, name)):
            pending.append(parent)
            if (len(pending) + 1) * len(parent) > most or i + 1 == shape[0]:
                features.append(encoders.encode(frozen, np.concatenate(pending), 256).float().numpy())
                pending = []
                print(task, name, "encoded", i + 1, "/", shape[0], flush=True)
        z = np.concatenate(features).reshape(shape[0], -1, features[0].shape[-1])
        io.savez(out, states=z[:, :H + 1], truth=z[:, H + 1:].reshape(*shape, -1))
        print("done", out, flush=True)


class Cell:
    """The sets of a cell as a world model reads them: observations as float32 vectors (see the module docstring),
    the commands that vary, scaled to unit spread, and ``read``, from observations to the scored coordinates."""

    def __init__(self, root, inputs, device="cpu", limit=None):
        self.root, self.inputs, self.device, self.readout = root, inputs, device, None
        self.raw = {n: dict(np.load(root / f"{n}.npz")) for n in SETS if (root / f"{n}.npz").exists()}
        if limit:
            self.raw["corpus"] = {k: v[:limit] if k in ("states", "truth", "context", "queries", "epsilon") else v
                                  for k, v in self.raw["corpus"].items()}
        states, commands = horizon.episodes(self.raw["corpus"])
        varies = lambda x: np.where(x.std((0, 1)) > 1e-6 * (1 + np.abs(x).mean((0, 1))))[0]
        self.scored, self.mean_state = self.raw["factual"]["scored"], states.mean((0, 1))
        self.unit = horizon.spread(horizon.episodes(self.raw["factual"])[0][:FIT])[self.scored]
        self.axes = varies(commands)
        self.gain = commands[..., self.axes].std((0, 1))
        if inputs == "states":
            self.source, self.coords = self.raw, np.union1d(varies(states), self.scored)
            self.where, x = np.searchsorted(self.coords, self.scored), states[..., self.coords]
        else:
            folder = root / "features" / ENCODER
            self.source = {n: dict(np.load(folder / f"{n}.npz")) for n in self.raw}
            self.coords, x = slice(None), horizon.episodes(self.source["corpus"] | dict(
                queries=self.raw["corpus"]["queries"], context=self.raw["corpus"]["context"]))[0]
        self.centre, self.deviation = x.mean((0, 1)), x.std((0, 1)).clip(1e-6)

    def vectors(self, x):
        return ((x[..., self.coords] - self.centre) / self.deviation).astype(np.float32)

    def commands(self, a):
        return (a[..., self.axes] / self.gain).astype(np.float32)

    def set(self, name):
        """A set in the layout of horizon.py, its observations and commands as the world model reads them."""
        return dict(states=self.vectors(self.source[name]["states"]), truth=self.vectors(self.source[name]["truth"]),
                    context=self.commands(self.raw[name]["context"]), queries=self.commands(self.raw[name]["queries"]))

    def fit_readout(self, steps=5000, seed=0):
        """The readout of frames: an MLP from features to the scored coordinates, fitted on the corpus."""
        file = self.root / "features" / ENCODER / "readout.pt"
        x = torch.as_tensor(horizon.episodes(self.set("corpus"))[0])
        s = torch.as_tensor(horizon.episodes(self.raw["corpus"])[0][..., self.scored]).float()
        self.readout = Readout(x.shape[-1], out=s.shape[-1])
        if file.exists():
            self.readout.load_state_dict(io.load(file))
        else:
            rows = torch.as_tensor(split(len(x), seed)[0])
            self.readout.scale(x[rows], s[rows])
            generator = torch.Generator().manual_seed(seed)

            def batch(step):
                e = rows[torch.randint(len(rows), (256,), generator=generator)]
                t = torch.randint(x.shape[1], (256,), generator=generator)
                return x[e, t], s[e, t]
            fit_readout(self.readout, batch, steps, device=self.device)
            io.save(self.readout.state_dict(), file)
        self.readout.to(self.device).eval()

    @torch.no_grad()
    def read(self, x):
        """Scored coordinates (..., d), in their own units, of observations (..., dx)."""
        if self.inputs == "states":
            return np.asarray(x, np.float64)[..., self.where] * self.deviation[self.where] + self.centre[self.where]
        if self.readout is None:
            self.fit_readout()
        x = torch.as_tensor(np.asarray(x), device=self.device)
        return torch.cat([self.readout(part) for part in x.split(4096)]).double().cpu().numpy()


class Paper:
    """cwm.predictor, rolled out: its history holds the last observations, those it predicted included."""
    hindsight, reads = False, True

    def __init__(self, cell, saved, device):
        self.cell, self.fit, self.history, self.device = cell, saved["predictor"], saved["meta"]["history"], device

    def rollout(self, past, past_actions, actions, seen=None):
        obs, done, actions, out = torch.as_tensor(past), torch.as_tensor(past_actions), torch.as_tensor(actions), []
        for h in range(actions.shape[1]):
            obs = obs[:, -self.history:]
            done = torch.cat((done[:, done.shape[1] - (obs.shape[1] - 1):], actions[:, h:h + 1]), 1)
            out.append(predictor.predict(self.fit, obs, done, actions[:, h:h + 1], self.device)[:, 0])
            obs = torch.cat((obs, out[-1][:, None]), 1)
        return torch.stack(out, 1).numpy()


def fit_paper(cell, out, steps, seed, device):
    quiet()
    x, a = (torch.as_tensor(v) for v in horizon.episodes(cell.set("corpus")))
    history, fits = 1 if cell.inputs == "states" else 3, []
    for decay in DECAYS:
        if not (out / f"wd{decay:g}" / "fit.pt").exists():
            predictor.fit(out / f"wd{decay:g}", x, a, history=history, anchor_time=H, weight_decay=decay,
                          steps=steps, seed=seed, device=device)
        fits.append(io.load(out / f"wd{decay:g}" / "fit.pt"))
    best = min(fits, key=lambda f: f["meta"]["held_mse"])
    meta = dict(model="paper", history=history, steps=steps, seed=seed, held_mse=best["meta"]["held_mse"],
                weight_decay=best["meta"]["weight_decay"], selected_step=best["meta"]["selected_step"])
    return meta, dict(predictor=best)


class CrossAttentionBlock(nn.Module):
    """Query-to-set attention and a feed-forward layer, each followed by its normalization (as models/adapt.py)."""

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


class InContext(nn.Module):
    """The successor of a latent x (B, dx) under an action (B, da), given tokens (B, K, width) of transitions of
    the same world (GenericLatentWorldModel of models/adapt.py, on vectors)."""

    def __init__(self, dx, da, width, heads, layers, feedforward, dropout):
        super().__init__()
        token = lambda n: nn.Sequential(nn.Linear(n, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))
        self.transition_token, self.query_token, self.action_embedding = token(2 * dx), token(dx), token(da)
        self.attention = nn.ModuleList(CrossAttentionBlock(width, heads, feedforward, dropout) for _ in range(layers))
        self.null_context = nn.Parameter(torch.zeros(1, 1, width))
        self.predictor = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, feedforward), nn.GELU(),
                                       nn.Linear(feedforward, dx))
        self.register_buffer("scale", torch.ones(dx))

    def tokens(self, x, a):
        """Tokens of the K transitions between consecutive latents x (B, K + 1, dx), with their actions (B, K, da)."""
        if x.shape[1] < 2:
            return x.new_zeros(len(x), 0, self.null_context.shape[-1])
        move = (x[:, 1:] - x[:, :-1]) / self.scale
        return self.transition_token(torch.cat((x[:, :-1], move), -1)) + self.action_embedding(a)

    def forward(self, x, a, tokens):
        base = self.query_token(x) + self.action_embedding(a)
        query, memory = base[:, None], tokens if tokens.shape[1] else self.null_context.expand(len(x), -1, -1)
        for block in self.attention:
            query = block(query, memory)
        return x + self.scale * self.predictor(torch.cat((base, query[:, 0]), -1))


def fit_adapt(cell, out, steps, seed, device, batch=256, rate=3e-4, decay=1e-4, interval=500):
    x, a = (torch.as_tensor(v, device=device) for v in horizon.episodes(cell.set("corpus")))
    rows, held = (torch.as_tensor(r, device=device) for r in split(len(x), seed))
    torch.manual_seed(seed)
    model, length = InContext(x.shape[-1], a.shape[-1], **ADAPT).to(device), a.shape[1]
    model.scale.copy_((x[rows, 1:] - x[rows, :-1]).flatten(0, 1).std(0).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)

    def loss(e, t, first, k):
        """The error of transition t (B,) of episodes e, given the k transitions from ``first`` (B,) on."""
        at = first[:, None] + torch.arange(k + 1, device=device)
        tokens = model.tokens(x[e[:, None], at], a[e[:, None], at[:, :-1]])
        return ((model(x[e, t], a[e, t], tokens) - x[e, t + 1]) / model.scale).square().mean()

    best, start = (math.inf, None, 0), time.time()
    for step in range(1, steps + 1):
        k = int(torch.randint(0, H + 1, ()))                     # one context size per step, as in the official code
        e = rows[torch.randint(len(rows), (batch,), device=device)]
        first = torch.randint(0, length - k + 1, (batch,), device=device)
        t = torch.randint(0, length - k, (batch,), device=device)
        value = loss(e, torch.where(t < first, t, t + k), first, k)   # a query outside its context
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % interval == 0 or step == steps:
            model.eval()
            with torch.no_grad():       # the last transition of the context window, given the whole segment
                error = float(loss(held, torch.full_like(held, H - 1), torch.full_like(held, H), H))
            model.train()
            if error < best[0] or best[1] is None:
                best = (error, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, step)
            print(f"adapt step {step}  loss {value.item():.4g}  held {error:.4g}  {time.time() - start:.0f} s",
                  flush=True)
    meta = dict(model="adapt", steps=steps, seed=seed, held_mse=best[0], selected_step=best[2], **ADAPT)
    return meta, dict(state=best[1], sizes=(x.shape[-1], a.shape[-1]))


class Adapt:
    hindsight, reads = True, True

    def __init__(self, cell, saved, device):
        self.cell, self.device = cell, device
        self.model = InContext(*saved["sizes"], **ADAPT).to(device).eval()
        self.model.load_state_dict(saved["state"])

    @torch.no_grad()
    def rollout(self, past, past_actions, actions, seen=None):
        own = lambda v: torch.as_tensor(v, device=self.device)
        x, actions, out = own(past[:, -1]), own(actions), []
        tokens = self.model.tokens(own(seen[0]), own(seen[1])) if seen else self.model.tokens(x[:, None], None)
        for h in range(actions.shape[1]):
            x = self.model(x, actions[:, h], tokens)
            out.append(x)
        return torch.stack(out, 1).cpu().numpy()


class Picr:
    """models.picr.Dynamics on the scored coordinates of the observations (standardized, as the cell gives them),
    rolled out: the velocity of a state is the difference from the state before it, as in its training."""
    hindsight, reads = True, False

    def __init__(self, cell, saved, device):
        self.cell, self.device = cell, device
        self.model = picr.Dynamics(H + 1, **picr.SIZES, dof=len(cell.scored), actions=len(cell.axes)).to(device)
        self.model.load_state_dict(saved["state"])
        self.model.eval()

    @torch.no_grad()
    def rollout(self, past, past_actions, actions, seen=None):
        own = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=self.device)
        where, actions = self.cell.where, own(actions)
        q = own(past[:, -2:][..., where])
        q, dq = q[:, -1], (q[:, -1] - q[:, 0]) / picr.DT          # at rest if one observation is given
        window, u = (own(seen[0][..., where]), own(seen[1])) if seen else (q[:, None], actions[:, :0])
        pad, given = self.model.history - window.shape[1], q.new_full((len(q),), window.shape[1])
        z, out = self.model.context(torch.cat((window[:, :1].expand(-1, pad, -1), window), 1),
                                    torch.cat((u.new_zeros(len(u), pad, u.shape[-1]), u), 1), given)[0], []
        for h in range(actions.shape[1]):
            new = self.model.step(q, dq, actions[:, h], z)
            q, dq = new, (new - q) / picr.DT
            out.append(q)
        return torch.stack(out, 1).double().cpu().numpy() * self.cell.deviation[where] + self.cell.centre[where]


def fit_picr(cell, out, steps, seed, device):
    """The training of models/picr.py (its losses, its pairs of windows of an episode that share no frame, its
    weight average) on the corpus episodes of a cell."""
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    x, u = horizon.episodes(cell.set("corpus"))
    q, u = (torch.as_tensor(v, device=device) for v in (x[..., cell.where], u))
    fit_rows, held_rows = (torch.as_tensor(rows, device=device) for rows in split(len(q), seed))
    torch.manual_seed(seed)
    generator, history, start = torch.Generator().manual_seed(seed), H + 1, time.time()
    model = picr.Dynamics(history, **picr.SIZES, dof=q.shape[-1], actions=u.shape[-1]).to(device)
    model.standardize(q[fit_rows], u[fit_rows])
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(picr.AVERAGE)).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=picr.RATE, weight_decay=picr.DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.1 * picr.RATE)
    pairs, transitions = min(picr.BATCH // 2, len(fit_rows)), u.shape[1]

    def batch():
        among = lambda low, high: low + (torch.rand(pairs, generator=generator) * (high - low + 1)).long()
        e = fit_rows[torch.randperm(len(fit_rows), generator=generator)[:pairs].to(device)].repeat(2)
        given = among(1, min(history, transitions))
        t = among(given - 1, transitions - 1)
        other = (t + among(1, transitions - 1)) % transitions
        free = torch.where(other > t, other - t + 1, torch.where(other <= t - given + 1, other + 1, 1))
        t, given = torch.cat((t, other)), torch.cat((given, among(1, free.clamp_max(history))))
        noise = torch.randn(2 * pairs, picr.SIZES["latent"], generator=generator)
        t, given, noise = t.to(device), given.to(device), noise.to(device)
        index = (t[:, None] + torch.arange(1 - history, 1, device=device)).clamp_min(0)
        return e, (q[e[:, None], index], u[e[:, None], index[:, :-1]], given, u[e, t], noise), q[e, t + 1]

    def held(module):
        predicted = module.predict(q[held_rows, :H + 1], u[held_rows, :H], u[held_rows, H:H + 1])[:, 0]
        return float((predicted - q[held_rows, H + 1]).square().sum(-1).mean())

    best = (math.inf, None, 0)
    for step in range(1, steps + 1):
        e, inputs, target = batch()
        predicted, mean, logvar = model(*inputs)
        terms = dict(prediction=((predicted - target) / model.scale).square().mean(),
                     contrastive=picr.contrastive(mean, e, inputs[2] > 1),
                     kl=-.5 * (1 + logvar - mean.square() - logvar.exp()).sum(-1).mean())
        optimizer.zero_grad()
        sum(picr.WEIGHTS[name] * term for name, term in terms.items()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), picr.CLIP)
        optimizer.step()
        schedule.step()
        average.update_parameters(model)
        if step % picr.VALIDATE == 0 or step == steps:
            error = held(average.module)
            if error < best[0] or best[1] is None:
                best = (error, {k: v.detach().cpu().clone() for k, v in average.module.state_dict().items()}, step)
            print(f"picr step {step}  " + "  ".join(f"{name} {term.item():.4g}" for name, term in terms.items())
                  + f"  held {error:.3e}  {time.time() - start:.0f} s", flush=True)
    meta = dict(model="picr", steps=steps, seed=seed, held_mse=best[0], selected_step=best[2])
    return meta, dict(state=best[1])


WORLDS = dict(paper=(fit_paper, Paper, 5000), adapt=(fit_adapt, Adapt, 20000), picr=(fit_picr, Picr, 6000))


def fit(root, model, inputs, steps, seed, device, limit=None):
    out = root / "worlds" / (f"{model}_{inputs}" + (f"_n{limit}" if limit else ""))
    if (out / "fit.pt").exists() or ((model == "picr" or limit) and inputs != "states"):
        return
    out.mkdir(parents=True, exist_ok=True)
    cell = Cell(root, inputs, device, limit)
    if inputs == "frames":
        cell.fit_readout()
    meta, saved = WORLDS[model][0](cell, out, steps or WORLDS[model][2], seed, device)
    meta = dict(meta, limit=limit)
    io.write_json(meta, out / "fit.json")
    io.save(dict(saved, meta=meta), out / "fit.pt")
    print("done", out, "held", meta["held_mse"], flush=True)


def chunks(world, past, past_actions, actions, seen, size=2048):
    """``world.rollout`` in chunks of rows: the scored coordinates (R, H, d) it predicts."""
    read, parts = world.cell.read if world.reads else (lambda v: v), []
    for i in range(0, len(past), size):
        part = slice(i, i + size)
        parts.append(read(world.rollout(past[part], past_actions[part], actions[part],
                                        (seen[0][part], seen[1][part]) if world.hindsight else None)))
    return np.concatenate(parts)


def traces(world, cell):
    """What a world model says in the scored coordinates. On the population: P (N, draws, actions, H, d), its
    rollouts of every queried sequence, and Y (N, draws, H, d), the executed segments as read. On the factual set:
    the same for the two windows of every episode under the executed commands, (E, 2, H, d) each. Last, P of a
    model that reads the executed segment when it is given that of the next draw instead (None otherwise)."""
    data = cell.set("population")
    n, draws, actions = data["truth"].shape[:3]
    rows = lambda v: v.reshape(-1, *v.shape[3:])                                    # (N, draws, actions, ...)
    each = lambda v: np.broadcast_to(v[:, None, None], (n, draws, actions) + v.shape[1:])
    executed = np.concatenate((each(data["states"])[:, :, 0, -1:], data["truth"][:, :, 0]), 2)
    segment = lambda v: (rows(np.broadcast_to(v[:, :, None], (n, draws, actions) + v.shape[2:])),
                         rows(each(data["queries"][:, 0])))
    other = None
    queried = np.broadcast_to(data["queries"][:, None], (n, draws) + data["queries"].shape[1:])
    if world.hindsight:
        p, other = (chunks(world, rows(each(data["states"])), rows(each(data["context"])), rows(queried),
                           segment(v)).reshape(n, draws, actions, H, -1) for v in (executed, np.roll(executed, 1, 1)))
    else:                                                       # the same under every draw
        p = chunks(world, rows(each(data["states"])[:, :1]), rows(each(data["context"])[:, :1]),
                   rows(queried[:, :1]), None).reshape(n, 1, actions, H, -1).repeat(draws, 1)
    x, a = horizon.episodes(cell.set("factual"))
    windows = [(x[:, :1], a[:, :0], a[:, :H], (x[:, :H + 1], a[:, :H])),
               (x[:, :H + 1], a[:, :H], a[:, H:], (x[:, H:], a[:, H:]))]
    return (p, cell.read(data["truth"][:, :, 0]), np.stack([chunks(world, *w) for w in windows], 1),
            np.stack([cell.read(x[:, 1:H + 1]), cell.read(x[:, H + 1:])], 1), other)


def programs(cell):
    """The programs that ARC adds to a world model: name -> (the window program g, its latents)."""
    factual, scored, task = cell.raw["factual"], cell.scored, cell.root.parent.name
    states, commands = horizon.episodes(factual)
    linear = horizon.Linear(states[:FIT], factual["axes"], factual["scored"])
    found = dict(linear=(horizon.fit(linear, states, commands, scored, cell.unit)[1].g, linear.latents))
    file = OUT / "llm_scores.json"
    record = horizon.selected(io.read_json(file), task, cell.root.name, "described", ("candidate", "repair")) if (
        file.exists() and cell.inputs == "states") else None
    if record:
        source = (cell.root / "llm" / "described" / f"{record['name']}.py").read_text(encoding="utf-8")
        written = horizon.Written(source, states.shape[-1], commands.shape[-1])
        constants = np.concatenate([np.ravel(record["fitted"][k]) for k in written.candidate.shapes] or [np.zeros(0)])
        found["described"] = (horizon.window(written.step(constants), scored, cell.unit), written.latents)
    return found


def added(program, cell, p, y, fp, fy):
    """h(a', eps) - h(a, eps) (N, draws, actions, H d) of a program on top of a world model: see the docstring."""
    g, latents = program
    zero, unit, scored = np.zeros(len(latents)), cell.unit, cell.scored
    known = (lambda s: s) if cell.inputs == "states" else (lambda s: np.broadcast_to(cell.mean_state, s.shape))
    s, a, _ = horizon.split(*horizon.episodes(cell.raw["factual"]), scored, unit)
    model = arc.Model(lambda s, a, eps: g(s, a, eps) - g(s, a, zero), latents)
    model = arc.calibrate(model, known(s), a, ((fy - fp) / unit).reshape(len(s), 2, -1))
    start, a, _ = horizon.targets(cell.raw["population"], scored, unit)
    start, out = known(start), np.zeros(p.shape[:3] + (H * len(scored),))
    for i, e in np.ndindex(*p.shape[:2]):
        eps = horizon.abduce(model, start[i][None], a[i, :1], ((y[i, e] - p[i, e, 0]) / unit).reshape(1, -1))
        out[i, e] = model.g(start[i], a[i], eps) - model.g(start[i], a[i, 0], eps)
    return out


def score_world(job):
    """The arms of one world model on its cell, kept beside its weights."""
    root, folder, device = job
    kept = root / "worlds" / folder / "score.json"
    if kept.exists():
        return io.read_json(kept)
    torch.set_num_threads(1)
    saved = io.load(kept.with_name("fit.pt"))
    name, inputs, limit = saved["meta"]["model"], folder.split("_")[1], saved["meta"].get("limit")
    cell = Cell(root, inputs, device, limit)
    p, y, fp, fy, other = traces(WORLDS[name][1](cell, saved, device), cell)
    start, _, truth = horizon.targets(cell.raw["population"], cell.scored, cell.unit)
    w, here = cell.raw["population"]["parent_bootstrap_weights"], start[:, None, None, None, cell.scored]
    flat = lambda v: ((v - here) / cell.unit).reshape(*v.shape[:3], -1)
    transport = lambda seen: flat(seen[:, :, None] + p - p[:, :, :1])
    arms = dict(predictor=flat(p), cwm=transport(y), shuffled=transport(np.roll(y, 1, 1)))
    if other is not None:
        arms["other"] = flat(other)
    for label, program in programs(cell).items():
        arms[f"arc/{label}"] = arms["cwm"] + added(program, cell, p, y, fp, fy)
    read = cell.read(cell.set("population")["states"]) - cell.raw["population"]["states"][..., cell.scored]
    record = dict(task=root.parent.name, cell=root.name, inputs=inputs, model=name, limit=limit, fit=saved["meta"],
                  readout_error=float(np.square(read / cell.unit).mean()),
                  factual_error=float(np.square((fy - fp) / cell.unit).mean()),
                  arms={k: horizon.table(v, truth, w) for k, v in arms.items()})
    io.write_json(record, kept)
    print("scored", root.parent.name, folder, " ".join(
        f"{k} {100 * v['segment']['r2']:.1f}" for k, v in record["arms"].items()), flush=True)
    return record


def summary(records):
    """R^2 (%) over the segment, per task: one row for every world model and kind of input."""
    arms = ("predictor", "other", "cwm", "shuffled", "arc/linear", "arc/described")
    for task, cell in sorted({(r["task"], r["cell"]) for r in records}):
        print(f"\n{task + ' ' + cell:22s}" + "".join(f"{arm:>15s}" for arm in arms))
        rows = sorted((r for r in records if (r["task"], r["cell"]) == (task, cell)),
                      key=lambda r: (r["inputs"], r["model"], r.get("limit") or 0))
        for r in rows:
            label = r["model"] + (f" n={r['limit']}" if r.get("limit") else "")
            print(f"  {r['inputs']:7s} {label:12s}" + "".join(
                f"{100 * r['arms'][arm]['segment']['r2']:15.1f}" if arm in r["arms"] else f"{'':15s}" for arm in arms))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["encode", "fit", "score", "table"])
    p.add_argument("--task", nargs="+", choices=sorted(tasks.TASKS), default=sorted(tasks.TASKS))
    p.add_argument("--set", nargs="+", choices=SETS, default=list(SETS))
    p.add_argument("--model", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--inputs", nargs="+", choices=["states", "frames"], default=["states"])
    p.add_argument("--steps", type=int, help="training steps; the model's own setting if omitted")
    p.add_argument("--limit", type=int, help="fit on the first episodes of the corpus only (states)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cell", default="g100", help="the cells of each task, as a pattern (frames exist for g100 only)")
    args = p.parse_args()
    roots = [root for task in args.task for root in sorted((OUT / task).glob(args.cell))
             if (root / "corpus.npz").exists()]
    if args.stage == "encode":
        for task in args.task:
            encode(task, args.set, args.device)
    elif args.stage == "fit":
        for root in roots:
            for inputs in args.inputs:
                for model in args.model:
                    fit(root, model, inputs, args.steps, args.seed, args.device, args.limit)
    elif args.stage == "score":
        jobs = [(root, file.parent.name, args.device) for root in roots
                for file in sorted((root / "worlds").glob("*/fit.pt"))]
        with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
            scores = list(pool.map(score_world, jobs))
        key = lambda r: (r["task"], r["cell"], r["inputs"], r["model"], r.get("limit"))
        done = {key(r) for r in scores}                       # the world models that were not scored now keep theirs
        old = io.read_json(OUT / "worlds.json") if (OUT / "worlds.json").exists() else []
        io.write_json([r for r in old if key(r) not in done] + scores, OUT / "worlds.json")
    if args.stage in ("score", "table"):
        summary(io.read_json(OUT / "worlds.json"))
