"""Stage 4: does the fitted predictor leave an input-predictable residual?
(app:frozen-mean-checks, tab:frozen-mean-residual, fig:conditional-residual-oracle)

    python experiments/4_evaluate/conditional_mean.py [--list | --index I]   # appendix/conditional_mean/<fit>.json
    python experiments/4_evaluate/conditional_mean.py --controls             # appendix/conditional_mean/controls.json

For each fit of tag ``conditional``, R = z_{t+1} - mu(X_t), X_t the predictor's input (four frames of features and the
action). Corrections c(X) (linear, and an MLP with two 2048-wide layers) are fitted (cwm.train) to R on the fit's
reserved episodes, which neither trained nor selected the predictor, with checkpoints selected on a tenth of them; a
correction that does not beat no correction there is replaced by zero. phi = 1 - sum ||R - c(X)||^2 / sum ||R||^2 is
measured on the corpus' report episodes: by the projection identity, a phi above zero detects E[R | X] != 0.
Intervals: 10,000 episode-bootstrap draws; the primary split and four alternate splits of the reserved episodes.
Controls: deterministic X-dependent errors of 0.5, 1 and 2% of the residual energy, added to R, calibrate the power.
"""
import shutil

import numpy as np
import stable_pretraining as spt
import torch

from cwm import io, predictor, registry, train

SPLITS, DRAWS, SEEDS = (27001, 27002, 27003, 27004, 27005), 10000, 27101
OUT = registry.OUT / "appendix" / "conditional_mean"


def residuals(f, name, device, episodes=None):
    """X (E, T, 4d + a) and R (E, T, d) of corpus ``name`` (only ``episodes`` if given) under fit ``f``."""
    z = io.load(registry.features(name, f["encoder"]))["z"]
    actions = torch.as_tensor(np.load(registry.data(name, "rollouts.npz"))["actions"])
    if episodes is not None:
        z, actions = z[episodes], actions[episodes]
    r = z[:, 1:].float() - predictor.predict_episodes(registry.OUT / "fits" / f["key"] / "fit.pt", z, actions, device)
    e, t = actions.shape[:2]
    padded = torch.cat((torch.zeros(e, f["history"] - 1, z.shape[-1]), z[:, :-1].float()), 1)
    context = torch.stack([padded[:, i:i + t] for i in range(f["history"])], 2).reshape(e, t, -1)
    return torch.cat((context, actions.float()), -1), r


def data(f, device):
    """(X, R) on the fit's reserved episodes, (X, R) on the report episodes."""
    reserved = io.load(registry.OUT / "fits" / f["key"] / "fit.pt")["reserved_episodes"]
    return residuals(f, f["dataset"], device, reserved), residuals(f, f"{f['dataset']}_val", device)


def energies(r, c, length):
    """Per-episode sums of ||r - c||^2 for rows grouped by episode."""
    return (r - c).square().sum(-1).reshape(-1, length).sum(1).double()


def correction(kind, fitting, report, split, device, out, steps=20000):
    """(residual energy, corrected energy) of each report episode and whether the correction was kept, saved in
    ``out`` so that a requeued job skips the corrections it finished."""
    if (out / "energies.npz").exists():
        saved = np.load(out / "energies.npz")
        return saved["base"], saved["corrected"], bool(saved["kept"])
    shutil.rmtree(out, ignore_errors=True)    # an unfinished correction restarts from scratch (it takes minutes)
    (x, r), (xt, rt) = fitting, report
    e, t = x.shape[:2]
    order = torch.randperm(e, generator=torch.Generator().manual_seed(split))
    held, a = order[:max(2, e // 10)], order[max(2, e // 10):]
    mean, std = x[a].reshape(-1, x.shape[-1]).mean(0), x[a].reshape(-1, x.shape[-1]).std(0).clamp_min(1e-4)
    scale = r[a].std().clamp_min(1e-8)
    xs, rs = ((x - mean) / std).reshape(e * t, -1), (r / scale).reshape(e * t, -1)
    rows = lambda ids: (ids[:, None] * t + torch.arange(t)).reshape(-1)
    torch.manual_seed(split)
    model = (torch.nn.Linear(xs.shape[1], rs.shape[1]) if kind == "linear" else
             spt.backbone.MLP(xs.shape[1], [2048, 2048, rs.shape[1]])).to(device)
    train.fit(model, xs, rs, rows=rows(a), held=rows(held), steps=steps, batch_size=1024, lr=3e-4, weight_decay=0.,
              seed=split, out=out, device=device, validation_interval=100)
    with torch.no_grad():
        apply = lambda v: torch.cat([model(u.to(device)).cpu() for u in v.split(65536)])
        held_rows = rows(held)
        keep = bool(energies(rs[held_rows], apply(xs[held_rows]), t).sum() < energies(rs[held_rows], 0, t).sum())
        flat = ((xt - mean) / std).reshape(-1, xt.shape[-1])
        c = apply(flat) * scale if keep else torch.zeros_like(rt.reshape(-1, rt.shape[-1]))
    rt = rt.reshape(-1, rt.shape[-1])
    base, corrected = energies(rt, 0, xt.shape[1]).numpy(), energies(rt, c, xt.shape[1]).numpy()
    io.savez(out / "energies.npz", base=base, corrected=corrected, kept=keep)
    return base, corrected, keep


def summarize(base, corrected, seed):
    idx = np.random.default_rng(seed).integers(0, len(base), (DRAWS, len(base)))
    draws = 1 - corrected[idx].sum(1) / base[idx].sum(1)
    return dict(phi=float(1 - corrected.sum() / base.sum()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                upper99=float(np.quantile(draws, .99)), episodes=len(base))


def cell(f, device):
    path = OUT / f"{f['key']}.json"
    if path.exists():
        return
    fitting, report = data(f, device)
    out = dict(dataset=f["dataset"], encoder=f["encoder"], fit=f["key"],
               train_windows=int(np.prod(np.load(registry.data(f["dataset"], "rollouts.npz"))["actions"].shape[:2])),
               correction_episodes=len(fitting[0]), baseline_mse=float(report[1].square().mean()))
    for kind in ("linear", "mlp"):
        runs = [correction(kind, fitting, report, s, device, OUT / "spt" / f"{f['key']}_{kind}_{s}") for s in SPLITS]
        out[kind] = [dict(split=s, kept=kept, **summarize(base, corrected, SEEDS + i))
                     for i, (s, (base, corrected, kept)) in enumerate(zip(SPLITS, runs))]
    io.write_json(out, path)


def controls(device, fractions=(.005, .01, .02)):
    """Injected X-dependent errors b(X) = k tanh(W X), with k setting their energy to a fraction of the residual's on
    the report episodes; the same b is added to the residuals the corrections are fitted on."""
    f = registry.fits("conditional")[0]
    (x, r), (xt, rt) = data(f, device)
    flat = x.reshape(-1, x.shape[-1])
    mean, std = flat.mean(0), flat.std(0).clamp_min(1e-4)
    w = torch.randn(x.shape[-1], r.shape[-1], generator=torch.Generator().manual_seed(0)) / x.shape[-1] ** .5
    g, gt = torch.tanh((x - mean) / std @ w), torch.tanh((xt - mean) / std @ w)
    out = []
    for fraction in fractions:
        k = (fraction * rt.square().sum() / gt.square().sum()).sqrt()
        oracle = float(1 - rt.square().sum() / (rt + k * gt).square().sum())
        base, corrected, kept = correction("mlp", (x, r + k * g), (xt, rt + k * gt), SPLITS[0], device,
                                           OUT / "spt" / f"controls_{fraction}")
        out.append(dict(fraction=fraction, oracle_gain=oracle, kept=kept, **summarize(base, corrected, SEEDS)))
    io.write_json(dict(fit=f["key"], controls=out), OUT / "controls.json")


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("--controls", action="store_true")
    a = p.parse_args()
    if a.controls:
        (OUT / "controls.json").exists() or controls(a.device)
    else:
        registry.run(a, [(f["key"], f) for f in registry.fits("conditional")], lambda f: cell(f, a.device))
