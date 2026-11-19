"""Stage 4: the boat teaser (fig:teaser) and the current-field study (fig:boat-field, tab:boat-field).

    python experiments/4_evaluate/boat.py teaser            # boat/teaser.npz, from dataset boat
    python experiments/4_evaluate/boat.py field DATASET     # boat/field/DATASET.json

Each dataset has two fits (weight decay 0.3 and 1e-4); the one with the lower held-out factual loss is used. Both
steps score fresh anchor events (seeds 2e7 + e) under 16 alternative headings with the realized current held fixed.
"""
import json

import numpy as np
import torch

from cwm import io, registry
from cwm.model import WorldModel
from cwm.sims import boat

ALTS = np.linspace(-1, 1, 17)[:-1]


def model(name, device):
    fit = registry.best_fit("boat", name)
    return WorldModel("mae_cls", registry.OUT / "fits" / fit / "fit.pt", registry.readout(name, "mae_cls", "state"),
                      device), fit


def views(end, start, command):
    """Distance to the view centre, and drift angle (degrees): course over ground minus the commanded heading."""
    move = end - start
    drift = (np.degrees(np.arctan2(move[..., 1], move[..., 0])) - 180 * command + 180) % 360 - 180
    return dict(centre=np.linalg.norm(end, axis=-1), drift=drift)


WRAP = dict(centre=lambda x: x, drift=lambda x: (x + 180) % 360 - 180)
r2 = lambda err, ref: float(1 - (err ** 2).sum() / ((ref - ref.mean(0)) ** 2).sum())


def oracle_mean(p0, alts, seed, current, m=512):
    """The oracle predictor without the outcome: the mean endpoint over m currents drawn from the collection law."""
    r = np.random.default_rng([3, seed])
    shape = (len(alts), m)
    mean = np.broadcast_to(current["current"] * np.tanh(r.standard_normal(m)), shape)
    eddy = {k: np.broadcast_to(v, (len(alts), *v.shape)) for k, v in boat.eddies(r, current, (m,)).items()}
    return boat.advect(np.broadcast_to(p0, (*shape, 2)), np.broadcast_to(np.pi * np.asarray(alts)[:, None], shape), 0.,
                       mean, eddy).mean(1)


def teaser(device):
    current = registry.dataset("boat")["current"]
    m, fit = model("boat", device)
    cmd = lambda a: torch.as_tensor(np.reshape(a, (-1, 1)), dtype=torch.float32, device=device)
    sweep, grid = np.linspace(-1, 1, 81), np.linspace(-1, 1, 21)
    # The event (simulator only, before any prediction): 80th percentile of |eps| among 32 fresh anchor transitions.
    events = [boat.episode(10 ** 7 + e, current) for e in range(32)]
    chosen = int(np.argsort([abs(ev[2]) for ev in events])[int(round(.8 * 31))])
    states, actions, eps = events[chosen]
    eddy = boat.episode_eddies(10 ** 7 + chosen, current)
    s0, af = states[0], float(actions[0, 0])
    truth = np.array([boat.step(s0, a, eps, current, eddy)[:2] for a in sweep])
    draws = np.tanh(np.random.default_rng(7).standard_normal((len(grid), 300)))
    futures = boat.advect(np.broadcast_to(s0[:2], (*draws.shape, 2)), np.broadcast_to(np.pi * grid[:, None], draws.shape),
                          0., current["current"] * draws, boat.eddies(np.random.default_rng(8), current, draws.shape))
    s1 = boat.step(s0, af, eps, current, eddy)
    frame_in, frame_obs = boat.render(*s0), boat.render(*s1)
    z, z_obs = m.encode(frame_in), m.encode(frame_obs)
    trained = m.decode(m.predict(z, cmd(sweep))).cpu().numpy()
    shift = (m.decode(z_obs) - m.decode(m.predict(z, cmd(af)))[0]).cpu().numpy()
    counterfactual, start_read = trained + shift, m.decode(z).cpu().numpy()
    plotted = dict(truth=views(truth, s0[:2], sweep), futures=views(futures, s0[:2], grid[:, None]),
                   factual=views(s1[:2], s0[:2], af), trained=views(trained, start_read, sweep),
                   counterfactual=views(counterfactual, start_read, sweep))
    # Population check (App. J): 1000 fresh anchor events x 16 alternative headings, displacement R^2 and view R^2.
    arms = ("trained", "counterfactual", "oracle_no_outcome", "factual_copy")
    moves, true, view_pred, view_true = {k: [] for k in arms}, [], {k: dict(centre=[], drift=[]) for k in arms}, \
        dict(centre=[], drift=[])
    for e in range(1000):
        st, ac, ep = boat.episode(2 * 10 ** 7 + e, current)
        ed = boat.episode_eddies(2 * 10 ** 7 + e, current)
        p0, p1 = st[0], boat.step(st[0], ac[0, 0], ep, current, ed)
        z0, z1 = m.encode(boat.render(*p0)), m.encode(boat.render(*p1))
        f = m.decode(m.predict(z0, cmd(ALTS))).cpu().numpy()
        r = (m.decode(z1) - m.decode(m.predict(z0, cmd(ac[0, 0])))[0]).cpu().numpy()
        t = np.array([boat.step(p0, a, ep, current, ed)[:2] for a in ALTS])
        ends = dict(trained=f, counterfactual=f + r, oracle_no_outcome=oracle_mean(p0[:2], ALTS, e, current),
                    factual_copy=np.repeat(m.decode(z1).cpu().numpy()[None], len(ALTS), 0))
        true.append(t - p0[:2])
        read0 = m.decode(z0).cpu().numpy()
        for k, end in ends.items():
            moves[k].append(end - p0[:2])
            for v, val in views(end, p0[:2] if k == "oracle_no_outcome" else read0, ALTS).items():
                view_pred[k][v].append(val)
        for v, val in views(t, p0[:2], ALTS).items():
            view_true[v].append(val)
    true = np.concatenate(true)
    population = dict(
        displacement_r2={k: r2(np.concatenate(v) - true, true) for k, v in moves.items()},
        east_r2={k: r2(np.concatenate(v)[:, 0] - true[:, 0], true[:, 0]) for k, v in moves.items()},
        view_r2={v: {k: r2(WRAP[v](np.concatenate(view_pred[k][v]) - np.concatenate(view_true[v])),
                           np.concatenate(view_true[v])) for k in arms} for v in view_true})
    out = registry.OUT / "boat" / "teaser.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    io.savez(out, sweep=sweep, grid=grid, truth=truth, futures=futures, trained=trained, counterfactual=counterfactual,
             factual_command=af, factual=s1[:2], start=s0[:2], start_read=start_read, frame_in=frame_in,
             frame_obs=frame_obs, shift=shift, event_driver=np.arctanh(eps), current_scale=current["current"],
             episode=chosen, fit=fit, population=json.dumps(population), **{f"eddy_{k}": v for k, v in eddy.items()},
             **{f"{v}_{k}": plotted[k][v] for k in plotted for v in ("centre", "drift")})


def field(name, device, events=1000, m=512, boot=2000):
    """Field-study scores of one dataset's fit. Per event, m paired currents from the collection law (the same draws
    under every heading) give the oracle without outcome, ideal readout transport with exact means, and the
    interaction ratio rho = tr Var(Y(a') - Y(a)) / tr Var(Y(a')). Relative risk is the summed squared position error
    over the oracle's. Intervals: 95% percentile bootstrap over events."""
    current = registry.dataset(name)["current"]
    wm, fit = model(name, device)
    cmd = lambda a: torch.as_tensor(np.reshape(a, (-1, 1)), dtype=torch.float32, device=device)
    keys = ("counterfactual", "trained", "oracle_no_outcome", "ideal_residual", "factual_copy", "true_factual_copy")
    learned = ("counterfactual", "trained", "factual_copy")    # read the start from the frame
    ends, starts = {k: [] for k in keys}, {k: [] for k in keys}
    truth, source, var_y, var_d, reads = [], [], [], [], []
    for e in range(events):
        seed = 2 * 10 ** 7 + e
        st, ac, ep = boat.episode(seed, current)
        ed, af = boat.episode_eddies(seed, current), float(ac[0, 0])
        p0, p1 = st[0], boat.step(st[0], af, ep, current, ed)
        z0, z1 = wm.encode(boat.render(*p0)), wm.encode(boat.render(*p1))
        f = wm.decode(wm.predict(z0, cmd(ALTS))).cpu().numpy()
        read0, read1 = wm.decode(z0).cpu().numpy(), wm.decode(z1).cpu().numpy()
        r = read1 - wm.decode(wm.predict(z0, cmd(af)))[0].cpu().numpy()
        rng = np.random.default_rng([4, seed])
        commands = np.append(ALTS, af)
        shape = (len(commands), m)
        eddy = {k: np.broadcast_to(v, (len(commands), *v.shape)) for k, v in boat.eddies(rng, current, (m,)).items()}
        paired = boat.advect(np.broadcast_to(p0[:2], (*shape, 2)), np.broadcast_to(np.pi * commands[:, None], shape),
                             0., np.broadcast_to(current["current"] * np.tanh(rng.standard_normal(m)), shape), eddy)
        mu = paired.mean(1)
        pred = dict(counterfactual=f + r, trained=f, oracle_no_outcome=mu[:-1], ideal_residual=p1[:2] + mu[:-1] - mu[-1],
                    factual_copy=np.repeat(read1[None], len(ALTS), 0),
                    true_factual_copy=np.repeat(p1[None, :2], len(ALTS), 0))
        for k in keys:
            ends[k].append(pred[k])
            starts[k].append(read0 if k in learned else p0[:2])
        truth.append([boat.step(p0, a, ep, current, ed)[:2] for a in ALTS])
        source.append(p0[:2])
        var_y.append(paired[:-1].var(1, ddof=1).sum(-1))
        var_d.append((paired[:-1] - paired[-1:]).var(1, ddof=1).sum(-1))
        reads.append([read0, p0[:2], read1, p1[:2]])
    ends, starts = {k: np.array(v) for k, v in ends.items()}, {k: np.array(v) for k, v in starts.items()}
    truth, source, var_y, var_d, reads = map(np.array, (truth, source, var_y, var_d, reads))
    true_view = views(truth, source[:, None], ALTS)

    def scores(idx):
        out = dict(rho=float(var_d[idx].sum() / var_y[idx].sum()))
        for k in keys:
            err = ends[k][idx] - truth[idx]
            view = views(ends[k][idx], starts[k][idx][:, None], ALTS)
            out[k] = dict(relative_risk=float((err ** 2).sum() / var_y[idx].sum()),
                          displacement_r2=r2(err.reshape(-1, 2), (truth[idx] - source[idx][:, None]).reshape(-1, 2)),
                          position_r2=[r2(err[..., c].ravel(), truth[idx][..., c].ravel()) for c in (0, 1)],
                          **{f"{v}_r2": r2(WRAP[v](view[v] - true_view[v][idx]).ravel(), true_view[v][idx].ravel())
                             for v in ("centre", "drift")})
        return out
    full = scores(np.arange(events))
    rng = np.random.default_rng(0)
    draws = [scores(rng.integers(0, events, events)) for _ in range(boot)]
    leaves = lambda d, pre=(): [x for k, v in d.items()
                                for x in (leaves(v, pre + (k,)) if isinstance(v, dict) else [(pre + (k,), v)])]
    get = lambda d, path: d[path[0]] if len(path) == 1 else get(d[path[0]], path[1:])
    ci = {"/".join(p): np.percentile([get(dr, p) for dr in draws], [2.5, 97.5], axis=0).T.tolist() for p, _ in leaves(full)}
    readout_r2 = [r2((reads[:, i, c] - reads[:, i + 1, c]), reads[:, i + 1, c]) for i in (0, 2) for c in (0, 1)]
    io.write_json(dict(dataset=name, current=current, fit=fit, events=events, alternatives=len(ALTS), mc_draws=m,
                       bootstrap=boot, scores=full, ci95=ci, readout_r2_source_xy_outcome_xy=readout_r2,
                       rho_pair_mean=float(np.mean(var_d / var_y))), registry.OUT / "boat" / "field" / f"{name}.json")


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("step", choices=["teaser", "field"])
    p.add_argument("dataset", nargs="?", default="boat")
    a = p.parse_args()
    out = registry.OUT / "boat" / ("teaser.npz" if a.step == "teaser" else f"field/{a.dataset}.json")
    registry.run(a, [(f"{a.step} {a.dataset}", None)], lambda _: out.exists() or (
        teaser(a.device) if a.step == "teaser" else field(a.dataset, a.device)))
