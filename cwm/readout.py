"""Physical readouts of frozen embeddings, fitted on factual transitions with ``cwm.train``.

The state readout pi maps an embedding to physical coordinates; readout transport and every reported R^2 use it.
The disturbance readout maps (z_t, a_t, z_{t+1}) to the episode disturbance; it is used only to check that the
benchmark is identifiable (the qualification gates), never by the counterfactual world model.
Both are fitted on the anchor transition of each episode; fit and held-out episodes follow one fixed split.
"""
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import torch

from cwm import io, train


def episode_split(episodes):
    """80% fitting and 10% held-out episodes (the last 10% are reserved), fixed for every readout."""
    order = torch.randperm(episodes, generator=torch.Generator().manual_seed(0))
    fit, held = int(.8 * episodes), int(.1 * episodes)
    return order[:fit].sort().values, order[fit:fit + held].sort().values


def inputs(role, z, actions, rows):
    """Readout inputs of the transitions ``rows`` (episode, time): the embedding pair for the state readout (stacked,
    z_t then z_{t+1}) and (z_t, a_t, z_{t+1}) for the disturbance readout."""
    z0, z1 = z[rows[:, 0], rows[:, 1]].float(), z[rows[:, 0], rows[:, 1] + 1].float()
    if role == "state":
        return torch.cat((z0, z1))
    return torch.cat((z0, torch.as_tensor(actions[rows[:, 0], rows[:, 1]]).float(), z1), -1)


def targets(role, physical, epsilon, rows):
    if role == "state":
        now, after = physical[rows[:, 0], rows[:, 1]], physical[rows[:, 0], rows[:, 1] + 1]
        return np.concatenate((now, after)).astype(np.float32)
    return np.asarray(epsilon[rows[:, 0], rows[:, 1]], dtype=np.float32).reshape(len(rows), -1)


def fit(out, role, z, actions, physical, epsilon, *, anchor_time, hidden, steps=30000, batch_size=256, lr=3e-4,
        weight_decay=1e-4, seed=0, validation_interval=500, device="cuda"):
    """Fit the ``role`` ("state" or "epsilon") readout on factual episodes: ``z`` (E, T+1, d), ``actions`` (E, T, a),
    ``physical`` (E, T+1, p), ``epsilon`` (E, T, ...). Writes ``out/readout.pt`` and ``out/results.json``."""
    out = Path(out)
    if (out / "readout.pt").exists():
        raise FileExistsError(out / "readout.pt")
    fit_ids, held_ids = episode_split(len(z))
    rows = {k: torch.stack((v, torch.full_like(v, anchor_time)), -1) for k, v in (("fit", fit_ids), ("held", held_ids))}
    xf, xt = (inputs(role, z, actions, rows[k]) for k in ("fit", "held"))
    yf, yt = (targets(role, physical, epsilon, rows[k]) for k in ("fit", "held"))
    xm, xs = xf.mean(0), xf.std(0, correction=0).clamp_min(1e-4)
    ym, ys = yf.mean(0), yf.std(0).clip(1e-4)
    x = torch.cat(((xf - xm) / xs, (xt - xm) / xs))
    y = torch.from_numpy(np.concatenate(((yf - ym) / ys, (yt - ym) / ys)))
    if hidden[-1] != y.shape[-1]:
        raise ValueError("the readout output width must match its targets")
    torch.manual_seed(seed)
    model = spt.backbone.MLP(x.shape[1], list(hidden)).to(device)
    run = train.fit(model, x, y, rows=torch.arange(len(xf)), held=torch.arange(len(xf), len(x)), steps=steps,
                    batch_size=batch_size, lr=lr, weight_decay=weight_decay, seed=seed, out=out / "spt",
                    device=device, validation_interval=validation_interval)
    model.cpu()
    with torch.no_grad():
        prediction = model(x[len(xf):]).numpy() * ys + ym
    truth = y[len(xf):].numpy() * ys + ym
    sse = np.square(prediction.astype(np.float64) - truth).sum(0)
    sst = np.square(truth.astype(np.float64) - truth.mean(0)).sum(0)
    result = dict(role=role, hidden=list(hidden), seed=seed, anchor_time=anchor_time, fit_episodes=len(fit_ids),
                  held_episodes=len(held_ids), held_r2=[float(1 - a / b) if b > 0 else None for a, b in zip(sse, sst)],
                  **{k: run[k] for k in ("selected_step", "selected_validation_loss")})
    io.write_json(result, out / "results.json")
    io.save(dict(state_dict=model.state_dict(), hidden=list(hidden), xm=xm.numpy(), xs=xs.numpy(), ym=ym, ys=ys,
                 result=result), out / "readout.pt")   # last: done
    return result


@torch.no_grad()
def predict(readout, z):
    """Apply a fitted readout to inputs (..., d); returns a numpy array (..., p)."""
    readout = io.load(readout) if isinstance(readout, (str, Path)) else readout
    x = torch.as_tensor(z).float()
    with torch.random.fork_rng(devices=[]):
        model = spt.backbone.MLP(x.shape[-1], readout["hidden"])
    model.load_state_dict(readout["state_dict"])
    y = model.eval()((x.reshape(-1, x.shape[-1]) - torch.as_tensor(readout["xm"])) / torch.as_tensor(readout["xs"]))
    return (y.numpy() * np.asarray(readout["ys"]) + np.asarray(readout["ym"])).reshape(*x.shape[:-1], -1)
