"""ARC on the ten tasks of the benchmark (experiments/arc/tasks.py), in physical state coordinates: no image.

    python experiments/arc/suite.py simulate --task reacher --set corpus    # arc/suite/reacher/g100/corpus.npz
    python experiments/arc/suite.py score                                   # arc/suite/scores.json, and a table
    python experiments/arc/suite.py encode --task reacher --encoder dinov2s_cls   # g100/features/dinov2s_cls/

The sets are those of gain_dial.py: ``factual`` fits the program, ``population`` holds per parent the outcome of 4
actions under the episode's fault (draw 0) and under fresh draws of it, ``corpus`` is a larger factual set for the
learned world models, and ``fresh`` is one in which every transition has its own fault.

The declared program is the same for every task: the scored coordinates after a transition are linear in the
state and in the commands, and each faulty axis has a gain and an offset latent on its command. Its constants are
fitted on the factual transitions, its prior and noise calibrated on the factual episodes (cwm.arc.calibrate). What
is scored is the change of the scored coordinates over the transition, each divided by its spread on the factual
set: where a parent starts does not count as outcome variance, and an angle and a position weigh the same.

Arms, as counterfactual R^2: ``copy``, ``cwm`` (residual transport with the fitted nominal program), ``cwm_ideal``
(with exact means over fresh draws), ``arc_declared`` and ``arc`` (ARC with the declared and the calibrated prior)
and ``arc/K`` (the calibrated one, abducing from the scored transition and K prefix transitions);
``one_transition`` scores every draw and ``episode`` draw 0, as in gain_dial.py.
"""
import argparse

import numpy as np

import tasks
from cwm import arc, io, metrics, registry
from gain_dial import PREFIX, r2

OUT = registry.OUT / "arc" / "suite"
SEEDS = dict(factual=3101000000, population=3102000000, corpus=3103000000, fresh=3104000000)
CONTEXTS = (0, 1, 2, 4)


def simulate(spec, parents, draws, actions, fresh=False):
    """States (N, PREFIX + 1, D) of the prefix, commands (N, PREFIX + actions, A) and outcomes (N, draws, actions,
    D) of the scored transition under each draw of eps (N, draws); draw 0 is the fault of the prefix, unless
    ``fresh`` gives every prefix transition its own (``prefix_epsilon`` (N, PREFIX) holds what the prefix had)."""
    env = tasks.Task(spec)
    try:
        width = len(env.reset(spec["seed"]))
        states, truth = np.empty((parents, PREFIX + 1, width)), np.empty((parents, draws, actions, width))
        commands, eps = np.empty((parents, PREFIX + actions, env.action_dim)), np.empty((parents, draws))
        before = np.empty((parents, PREFIX))
        for i in range(parents):
            rng = np.random.default_rng(np.random.SeedSequence([spec["seed"], i]))
            eps[i] = env.epsilon(rng.standard_normal(draws))
            commands[i] = env.fix_actions(rng.uniform(-env.action_limit, env.action_limit, commands[i].shape))
            before[i] = env.epsilon(np.random.default_rng(np.random.SeedSequence([spec["seed"], i, 1]))
                                    .standard_normal(PREFIX)) if fresh else eps[i, 0]
            for e in range(draws):
                for j in range(actions):
                    replay = [env.reset(spec["seed"] + i)] + [env.step(c, x)
                                                              for c, x in zip(commands[i, :PREFIX], before[i])]
                    truth[i, e, j] = env.query(commands[i, PREFIX + j], eps[i, e])
            states[i] = replay
            if (i + 1) % 64 == 0:
                print(spec["name"], "parents", i + 1, "/", parents, flush=True)
        return dict(states=states, actions=commands, epsilon=eps, prefix_epsilon=before, truth=truth,
                    scored=np.array(spec["scored"]), axes=np.array(spec["axes"]),
                    gain_fraction=spec["gain_fraction"],
                    parent_bootstrap_weights=np.random.default_rng(spec["seed"] + 317).multinomial(
                        parents, np.full(parents, 1 / parents), size=512))
    finally:
        env.close()


def run(task, gain, name, sizes, folder=None):
    out = OUT / task / (folder or f"g{round(100 * gain):03d}") / f"{name}.npz"
    if not out.exists():
        size = dict(factual=(sizes["episodes"], 1, 1), population=(sizes["parents"], sizes["draws"], 4),
                    corpus=(sizes["corpus"], 1, 1), fresh=(sizes["corpus"], 1, 1))[name]
        io.savez(out, **simulate(tasks.spec(task, gain, SEEDS[name]), *size, fresh=name == "fresh"))
        print("done", out, flush=True)


def frames(task, gain, name):
    """The frames of a simulated set, parent by parent: each is replayed, checked against its recorded states and
    rendered, the PREFIX + 1 frames of the prefix and then the outcome of the first action under every draw."""
    data, seed = np.load(OUT / task / f"g{round(100 * gain):03d}" / f"{name}.npz"), SEEDS[name]
    env = tasks.Task(tasks.spec(task, gain, seed))
    try:
        for i in range(len(data["epsilon"])):
            out = []
            for e in range(data["epsilon"].shape[1]):
                state = env.reset(seed + i)
                for t in range(PREFIX + 1):
                    if e == 0:
                        np.testing.assert_allclose(state, data["states"][i, t], atol=1e-6, rtol=0)
                        out.append(env.render())
                    if t < PREFIX:
                        state = env.step(data["actions"][i, t], data["prefix_epsilon"][i, t])
                state = env.query(data["actions"][i, PREFIX], data["epsilon"][i, e])
                np.testing.assert_allclose(state, data["truth"][i, e, 0], atol=1e-6, rtol=0)
                out.append(env.render())
            yield np.stack(out)
    finally:
        env.close()


def encode(task, gain, encoder, names, device, batch=64):
    """Features of the sets under a frozen encoder (cwm.encoders), for the world models of suite_worlds.py:
    ``features/<encoder>/<set>.npz`` holds ``frames`` (N, PREFIX + 1, d) and ``outcomes`` (N, draws, d). The frames
    are encoded as they are rendered; none is kept."""
    import torch

    from cwm import encoders
    root, frozen = OUT / task / f"g{round(100 * gain):03d}", None
    for name in names:
        out = root / "features" / encoder / f"{name}.npz"
        if out.exists() or not (root / f"{name}.npz").exists():
            continue
        frozen = frozen or encoders.load(encoder, device)
        pending, features = [], []
        for i, parent in enumerate(frames(task, gain, name)):
            pending.append(parent)
            if len(pending) == batch:
                features.append(encoders.encode(frozen, np.concatenate(pending), 256).float())
                pending = []
                print(task, name, "encoded", i + 1, flush=True)
        if pending:
            features.append(encoders.encode(frozen, np.concatenate(pending), 256).float())
        z = torch.cat(features).numpy().reshape(i + 1, -1, features[0].shape[-1])
        io.savez(out, frames=z[:, :PREFIX + 1], outcomes=z[:, PREFIX + 1:])
        print("done", out, flush=True)


def preview(task, gain, parents=4):
    """``preview.png`` of a cell: the prefix and the first outcome of a few factual parents, one row each."""
    from PIL import Image
    rows = [np.concatenate(list(parent[:PREFIX + 2]), 1)
            for parent, _ in zip(frames(task, gain, "factual"), range(parents))]
    out = OUT / task / f"g{round(100 * gain):03d}" / "preview.png"
    Image.fromarray(np.concatenate(rows)).save(out)
    print("done", out, flush=True)


def episodes(data):
    """States (E, PREFIX + 1, D), commands (E, PREFIX + 1, A) and next scored coordinates (E, PREFIX + 1, d) of
    factual episodes."""
    scored = data["scored"]
    after = np.concatenate((data["states"][:, 1:], data["truth"][:, 0, :1]), 1)[..., scored]
    return data["states"], data["actions"][:, :PREFIX + 1], after


def scale(factual):
    """The spread of the one-transition change of each scored coordinate on the factual set."""
    s, _, after = episodes(factual)
    return (after - s[..., factual["scored"]]).std((0, 1))


def program(factual, constants=None):
    """g(s, a, eps) = W [1, standardized s, u]: the scored coordinates after a transition, linear in the state and
    in the commands u, u = a (1 + gain latent) + offset latent on each faulty axis. ``constants`` is W."""
    s, _, _ = episodes(factual)
    centre, spread = s.mean((0, 1)), s.std((0, 1))
    spread, axes, n = np.where(spread > 1e-9, spread, 1.), factual["axes"], len(factual["axes"])

    def features(s, a, eps):
        u = np.array(np.broadcast_to(a, np.broadcast_shapes(a.shape, s.shape[:-1] + a.shape[-1:])), dtype=float)
        u[..., axes] = u[..., axes] * (1 + eps[:n]) + eps[n:]
        x = np.broadcast_to((s - centre) / spread, u.shape[:-1] + s.shape[-1:])
        return np.concatenate((np.ones(u.shape[:-1] + (1,)), x, u), -1)
    if constants is None:
        return features
    return lambda s, a, eps: features(s, a, eps) @ constants.T


def latents(factual):
    return tuple(arc.Latent(f"{kind}_{i}", coupling, std) for kind, coupling, std in (
        ("gain", "multiplicative_gain", 1.), ("offset", "additive_force", .5)) for i in factual["axes"])


def models(factual, rounds=30):
    """The declared and the calibrated model, fitted on the factual episodes: the constants by least squares given
    every episode's latents, alternated until they settle with the abduction of those latents and the calibration
    of their prior (the first fit is at zero latents)."""
    (s, a, after), manifest = episodes(factual), latents(factual)
    zero, features = np.zeros(len(manifest)), program(factual)

    def fit(eps):
        x = np.concatenate([features(s[e], a[e], eps[e]) for e in range(len(s))])
        return np.linalg.lstsq(x, after.reshape(len(x), -1), rcond=None)[0].T
    constants = fit(np.zeros((len(s), len(zero))))
    for _ in range(rounds):
        calibrated = arc.calibrate(arc.Model(program(factual, constants), manifest), s, a, after)
        eps = np.array([arc.abduce(calibrated, s[e], a[e], after[e])[0] for e in range(len(s))])
        last, constants = constants, fit(eps - eps.mean(0))   # zero is the nominal plant: a mean gain is the rate's
        g, old = program(factual, constants), program(factual, last)
        if np.abs(g(s, a, zero) - old(s, a, zero)).max() < 1e-3 * scale(factual).min():
            break
    g = program(factual, constants)
    declared = arc.Model(g, manifest, noise=np.diag(np.square(after - g(s, a, zero)).mean((0, 1))))
    return declared, arc.calibrate(declared, s, a, after)


def predict(model, population, draws, history):
    """ARC outcomes (N, draws, 4, d) of every action, abducing from the last ``history`` prefix transitions (they
    carry the fault of draw 0 only) and the scored transition."""
    scored = population["scored"]
    s, a, y = population["states"], population["actions"], population["truth"][:, :draws][..., scored]
    out = y[:, :, :1].repeat(y.shape[2], 2)
    for i, e in np.ndindex(*y.shape[:2]):
        first = PREFIX - history
        eps, _ = arc.abduce(model, s[i, first:], a[i, first:PREFIX + 1],
                            np.r_[s[i, first + 1:][:, scored], y[i, e, :1]])
        out[i, e, 1:] = arc.reuse(model, s[i, PREFIX], a[i, PREFIX], y[i, e, 0], a[i, PREFIX + 1:], eps)
    return out


def score_cell(root):
    factual, population = dict(np.load(root / "factual.npz")), dict(np.load(root / "population.npz"))
    declared, calibrated = models(factual)
    zero, unit = np.zeros(len(declared.latents)), scale(factual)
    nominal = arc.Model(lambda s, a, eps: declared.g(s, a, zero))       # nothing to abduce: the factual model
    scored, w = population["scored"], population["parent_bootstrap_weights"]
    change = lambda x: (x - population["states"][:, PREFIX, scored][:, None, None]) / unit
    y = change(population["truth"][..., scored])
    draws, screen = y.shape[1], metrics.simulator_only(y, w)
    fresh = np.broadcast_to(y[:, 1:].mean(1, keepdims=True), y.shape)   # exact means, without the scored draw
    copy, cwm = np.broadcast_to(y[:, :, :1], y.shape), change(predict(nominal, population, draws, 0))
    one = dict(copy=dict(r2=screen["copy_r2"], ci95=screen["copy_ci95"]), cwm=r2(cwm, y, w),
               cwm_ideal=dict(r2=screen["ideal_r2"], ci95=screen["ideal_ci95"]),
               arc_declared=r2(change(predict(declared, population, draws, 0)), y, w),
               arc=r2(change(predict(calibrated, population, draws, 0)), y, w))
    episode = dict(copy=r2(copy, y, w, True), cwm=r2(cwm, y, w, True),
                   cwm_ideal=r2(copy + fresh - fresh[:, :, :1], y, w, True))
    for k in CONTEXTS:
        episode[f"arc/{k}"] = r2(change(predict(calibrated, population, 1, k)), y, w, True)
    s, a, after = episodes(factual)
    explained = 1 - np.square((after - declared.g(s, a, zero)) / unit).mean() / np.square(
        (after - s[..., factual["scored"]]) / unit).mean()
    return dict(task=root.parent.name, gain_fraction=float(factual["gain_fraction"]), population=list(y.shape[:3]),
                state=int(factual["states"].shape[-1]), actions=int(factual["actions"].shape[-1]),
                rho=screen["rho"], oracle_r2=screen["oracle_r2"], nominal_fit_r2=float(explained),
                prior=calibrated.prior.tolist(), noise=np.diag(calibrated.noise).tolist(),
                one_transition=one, episode=episode)


def score(names, folders="g*"):
    records = []
    for task in names:
        for root in sorted((OUT / task).glob(folders)):
            if (root / "factual.npz").exists() and (root / "population.npz").exists():
                records.append(score_cell(root))
                print("scored", task, root.name, flush=True)
    io.write_json(records, OUT / ("scores.json" if folders == "g*" else f"scores_{folders}.json"))
    show = lambda v: f"{100 * v['r2']:7.1f} [{100 * v['ci95'][0]:6.1f}, {100 * v['ci95'][1]:6.1f}]"
    for r in records:
        print(f"\n{r['task']}   gain fraction {r['gain_fraction']:g}   rho {r['rho']:.3f}   oracle "
              f"{100 * r['oracle_r2']:.1f}   nominal fit {100 * r['nominal_fit_r2']:.1f}   state {r['state']}")
        for part in ("one_transition", "episode"):
            print(f"  {part}")
            for name, v in r[part].items():
                print(f"    {name:14s} {show(v)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["simulate", "score", "encode", "preview"])
    p.add_argument("--task", nargs="+", choices=sorted(tasks.TASKS), default=sorted(tasks.TASKS))
    p.add_argument("--set", nargs="+", choices=sorted(SEEDS), default=sorted(SEEDS))
    p.add_argument("--gain", type=float, default=1., help="gain fraction of the dial: 0 offset, 1 gain fault")
    p.add_argument("--episodes", type=int, default=768)
    p.add_argument("--parents", type=int, default=128)
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--corpus", type=int, default=8192)
    p.add_argument("--encoder", default="dinov2s_cls", help="a frozen encoder of experiments/configs/encoders")
    p.add_argument("--device", default="cuda")
    p.add_argument("--folder", help="a trial: write the cell under this name instead of g<gain>, or score it")
    a = p.parse_args()
    if a.stage == "simulate":
        for task in a.task:
            for name in a.set:
                run(task, a.gain, name, vars(a), a.folder)
    elif a.stage == "score":
        score(a.task, a.folder or "g*")
    else:
        for task in a.task:
            preview(task, a.gain) if a.stage == "preview" else encode(task, a.gain, a.encoder, a.set, a.device)
