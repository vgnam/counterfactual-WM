"""ARC on the gain-fault dial of the paper (HandReach wrist, tab:dial), in physical state coordinates: no image, no
network. The actuator disturbance of the two wrist joints goes from an offset (--gain 0) to a gain fault (--gain 1).

    python experiments/arc/gain_dial.py simulate --gain 1    # arc/gain_dial/g100/{factual,population,corpus}.npz
    python experiments/arc/gain_dial.py render --gain 1      # g100/<set>_{frames,outcomes}.npy (for compare.py)
    python experiments/arc/gain_dial.py fit --gain 1         # g100/history/: the history predictors (optional)
    python experiments/arc/gain_dial.py score                # arc/gain_dial/scores.json, and a table

Episodes hold one disturbance eps: PREFIX transitions with uniform actions, then the scored transition. ``factual``
has the episodes that fit the model; ``population`` has, per parent, the outcome of 4 actions under the episode's eps
(draw 0) and under fresh draws of eps, the prefix being replayed for every branch; ``corpus`` is a larger factual
set for the history predictor and the world models of compare.py; ``fresh`` is a factual set of the same size in
which every transition has its own eps, as in the paper: the state of its episodes carries no disturbance to learn.

The declared program is first-order tracking of each wrist joint's position target, with a gain and an offset
latent on each command. Its constants are fitted on the factual transitions; its prior and noise are either the
declared ones or calibrated on the factual episodes (cwm.arc.calibrate). Scored arms, as counterfactual R^2:

    copy                the observed outcome
    cwm                 residual transport with the fitted nominal program as factual model
    cwm_ideal           residual transport with the exact mean outcome over fresh draws (the paper's ideal transport)
    arc_declared/K      ARC with the declared prior, abducing from the scored transition and K prefix transitions
    arc_calibrated/K    the same with the calibrated prior
    cwm_history/S/K     residual transport with the repository's history predictor (cwm.predictor) as factual model,
                        fitted on the wrist states of set S with K prefix transitions in its context
    direct_history/S/K  that predictor alone, without the observed residual

``one_transition`` scores every draw (a fresh disturbance, as in the paper; no prefix carries it); ``episode``
scores draw 0, whose disturbance is also the one of the prefix. The history arms are scored on ``episode`` only:
their predictor is fitted on episodes whose state already carries the disturbance of the prefix.
"""
import argparse
import itertools

import numpy as np

from cwm import arc, io, metrics, registry

OUT = registry.OUT / "arc" / "gain_dial"
PREFIX, WRIST = 4, [0, 1]                 # prefix transitions; the wrist coordinates and their commands
SETS, HISTORIES, DECAYS = ("factual", "corpus"), (1, 2, 3, 5), (.3, 1e-4)   # history predictor: data, tokens, decay
LATENTS = tuple(arc.Latent(f"{kind}_{i}", coupling, std) for i in WRIST for kind, coupling, std in (
    ("gain", "multiplicative_gain", 1.), ("offset", "additive_force", .5)))


def simulate(spec, parents, draws, actions, fresh=False):
    """States (N, PREFIX + 1, D) of the prefix, commands (N, PREFIX + actions, A) and outcomes (N, draws, actions,
    D) of the scored transition under each draw of eps (N, draws); draw 0 is the disturbance of the prefix, unless
    ``fresh`` gives every prefix transition its own (``prefix_epsilon`` (N, PREFIX) holds what the prefix had)."""
    from cwm.sims import make
    env = make(spec)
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
            if (i + 1) % 32 == 0:
                print("parents", i + 1, "/", parents, flush=True)
        model = env.env.model
        return dict(states=states, actions=commands, epsilon=eps, prefix_epsilon=before, truth=truth,
                    control_range=model.actuator_ctrlrange[WRIST], command_gain=env.action_gain,
                    parent_bootstrap_weights=np.random.default_rng(spec["seed"] + 317).multinomial(
                        parents, np.full(parents, 1 / parents), size=512))
    finally:
        env.close()


def run(gain, episodes, parents, draws, corpus):
    spec = dict(registry.simulator("dial_hand_affine100", "screen"), mechanism="actuator_affine", gain_fraction=gain)
    out = OUT / f"g{round(100 * gain):03d}"
    parts = dict(factual=(3101000000, episodes, 1, 1), population=(3102000000, parents, draws, 4),
                 corpus=(3103000000, corpus, 1, 1), fresh=(3104000000, corpus, 1, 1))
    for name, (seed, *size) in parts.items():
        if not (out / f"{name}.npz").exists():
            io.savez(out / f"{name}.npz", **simulate(dict(spec, seed=seed), *size, fresh=name == "fresh"))
            print("done", out / f"{name}.npz", flush=True)


def render(gain, names=("factual", "population", "corpus", "fresh")):
    """Frames of the simulated sets, for the world models that read pixels (experiments/arc/compare.py): each parent
    is replayed, checked against its recorded states and rendered into ``<set>_frames.npy`` (N, PREFIX + 1, 224,
    224, 3), the prefix, and ``<set>_outcomes.npy`` (N, draws, 224, 224, 3), the outcome of the first action under
    each draw. A file is finished when ``<set>_frames.json`` exists."""
    from cwm.sims import make
    spec = dict(registry.simulator("dial_hand_affine100", "screen"), mechanism="actuator_affine", gain_fraction=gain)
    root = OUT / f"g{round(100 * gain):03d}"
    for name in names:
        if (root / f"{name}_frames.json").exists():
            continue
        data = dict(np.load(root / f"{name}.npz"))
        seed = dict(factual=3101000000, population=3102000000, corpus=3103000000, fresh=3104000000)[name]
        (parents, draws), env = data["epsilon"].shape, make(dict(spec, seed=seed))
        before = data.get("prefix_epsilon", data["epsilon"][:, :1].repeat(PREFIX, 1))
        try:
            shape = env.render().shape
            prefix = np.lib.format.open_memmap(root / f"{name}_frames.npy", "w+", np.uint8,
                                               (parents, PREFIX + 1, *shape))
            outcome = np.lib.format.open_memmap(root / f"{name}_outcomes.npy", "w+", np.uint8,
                                                (parents, draws, *shape))
            for i in range(parents):
                for e in range(draws):
                    state = env.reset(seed + i)
                    for t in range(PREFIX + 1):
                        if e == 0:
                            np.testing.assert_allclose(state, data["states"][i, t], atol=1e-6, rtol=0)
                            prefix[i, t] = env.render()
                        if t < PREFIX:
                            state = env.step(data["actions"][i, t], before[i, t])
                    state = env.query(data["actions"][i, PREFIX], data["epsilon"][i, e])
                    np.testing.assert_allclose(state, data["truth"][i, e, 0], atol=1e-6, rtol=0)
                    outcome[i, e] = env.render()
                if (i + 1) % 64 == 0:
                    print(name, "rendered", i + 1, "/", parents, flush=True)
            prefix.flush(), outcome.flush()
        finally:
            env.close()
        io.write_json(dict(parents=parents, draws=draws, shape=list(shape)), root / f"{name}_frames.json")
        print("done", root / f"{name}_frames.npy", flush=True)


def episodes(data):
    """Wrist states (E, PREFIX + 2, 2) and commands (E, PREFIX + 1, 2) of factual episodes."""
    return (np.concatenate((data["states"], data["truth"][:, 0]), 1)[..., WRIST],
            data["actions"][:, :PREFIX + 1, WRIST])


def fit_history(root, device, steps, sets=SETS):
    """The repository's history predictor on the wrist states of ``factual`` (the episodes ARC is fitted on) and of
    ``corpus``: one fit per history length and weight decay, the scored transition being the validation anchor."""
    import signal

    import stable_pretraining.manager
    import torch

    from cwm import predictor
    if not hasattr(signal, "SIGUSR1"):        # Windows: the manager's report of the POSIX signal handlers fails
        stable_pretraining.manager.print_signal_info = lambda *a, **k: None
    # Not needed here and most of the time of a small fit: a requeue checkpoint per epoch (12 steps on ``factual``)
    # and the hardware metrics logged at every step.
    stable_pretraining.set(requeue_checkpoint=False)
    stable_pretraining.callbacks.HardwareMonitor.on_train_batch_end = lambda *a, **k: None
    for name, h, decay in itertools.product(sets, HISTORIES, DECAYS):
        out = root / "history" / f"{name}_h{h}_wd{decay:g}"
        if (root / f"{name}.npz").exists() and not (out / "fit.pt").exists():
            s, a = episodes(dict(np.load(root / f"{name}.npz")))
            meta = predictor.fit(out, torch.as_tensor(s), a, history=h, anchor_time=PREFIX, weight_decay=decay,
                                 steps=steps, device=device)
            print("done", out, "step", meta["selected_step"], "held mse", meta["held_mse"], flush=True)


def history_arms(root, population, y, w):
    """History-CWM on draw 0, by fitting set and number of prefix transitions in the context: residual transport
    with the history predictor as factual model, and that predictor alone (``direct``). Of the weight decays, the
    fit with the lower held-out factual error is kept, as for the boat study of the paper."""
    import torch

    from cwm import predictor
    s, a = (torch.as_tensor(population[k][..., WRIST]) for k in ("states", "actions"))
    arms, selected = {}, {}
    for name, h in itertools.product(SETS, HISTORIES):
        fits = [io.load(f) for f in sorted((root / "history").glob(f"{name}_h{h}_wd*/fit.pt"))]
        if fits:
            fit = min(fits, key=lambda f: f["meta"]["held_mse"])
            mu = predictor.predict(fit, s, a[:, :PREFIX + 1], a[:, PREFIX:]).double().numpy()[:, None]
            key = f"{name}/{h - 1}"
            arms[f"cwm_history/{key}"] = r2(y[:, :1, :1] + mu - mu[:, :, :1], y, w, True)
            arms[f"direct_history/{key}"] = r2(mu, y, w, True)
            selected[key] = {k: fit["meta"][k] for k in ("weight_decay", "selected_step", "held_mse", "fit_episodes")}
    return arms, selected


def program(data, keep=0., rate=1., bias=0.):
    """q' = keep q + rate target + bias for each wrist joint, target = centre + half range x command and
    command = command gain x action x (1 + gain latent) + offset latent."""
    low, high = data["control_range"].T
    centre, half, command_gain = (low + high) / 2, (high - low) / 2, float(data["command_gain"])

    def g(s, a, eps):
        return keep * s + rate * (centre + half * (command_gain * a * (1 + eps[0::2]) + eps[1::2])) + bias
    return g


def models(factual, rounds=50):
    """The declared and the calibrated model, fitted on the factual episodes: the three constants of each joint by
    least squares given every episode's latents, alternated until they settle with the abduction of those latents
    and the calibration of their prior (the first fit is at zero latents)."""
    (s, a), zero = episodes(factual), np.zeros(len(LATENTS))
    before, after = s[:, :-1], s[:, 1:]

    def fit(eps):
        target = np.stack([program(factual)(before[e], a[e], eps[e]) for e in range(len(s))])
        return np.array([np.linalg.lstsq(
            np.c_[before[..., i].ravel(), target[..., i].ravel(), np.ones(target[..., i].size)], after[..., i].ravel(),
            rcond=None)[0] for i in range(len(WRIST))]).T
    constants = fit(np.zeros((len(s), len(zero))))
    for _ in range(rounds):
        calibrated = arc.calibrate(arc.Model(program(factual, *constants), LATENTS), before, a, after)
        eps = np.array([arc.abduce(calibrated, before[e], a[e], after[e])[0] for e in range(len(s))])
        last, constants = constants, fit(eps - eps.mean(0))   # zero is the nominal plant: a mean gain is the rate's
        if np.abs(constants - last).max() < 1e-3:
            break
    g = program(factual, *constants)
    declared = arc.Model(g, LATENTS, noise=np.diag(np.square(after - g(before, a, zero)).mean((0, 1))))
    return declared, arc.calibrate(declared, before, a, after), dict(zip(("keep", "rate", "bias"), constants.tolist()))


def predict(model, population, draws, history):
    """ARC outcomes (N, draws, 4, 2) of every action, abducing from the last ``history`` prefix transitions (they
    carry the disturbance of draw 0 only) and the scored transition."""
    s, a = population["states"][..., WRIST], population["actions"][..., WRIST]
    y = population["truth"][:, :draws][..., WRIST]
    out = y[:, :, :1].repeat(y.shape[2], 2)
    for i, e in np.ndindex(*y.shape[:2]):
        past = slice(PREFIX - history, PREFIX)
        eps, _ = arc.abduce(model, s[i, PREFIX - history:], a[i, PREFIX - history:PREFIX + 1],
                            np.r_[s[i, 1:][past], y[i, e, :1]])
        out[i, e, 1:] = arc.reuse(model, s[i, PREFIX], a[i, PREFIX], y[i, e, 0], a[i, PREFIX + 1:], eps)
    return out


def r2(prediction, truth, weights, draw0=False):
    """Counterfactual R^2 with its whole-parent interval, over every draw or over draw 0 (repeated: the scores need
    two draws per parent)."""
    if draw0:
        prediction, truth = (x[:, :1].repeat(2, 1) for x in (prediction, truth))
    s = metrics.scores(prediction, truth, truth[:, :, 0], weights)
    return dict(r2=s["r2"], ci95=s["ci95"])


def score():
    records = []
    for root in sorted(OUT.glob("g*")):
        factual, population = dict(np.load(root / "factual.npz")), dict(np.load(root / "population.npz"))
        declared, calibrated, fitted = models(factual)
        zero = np.zeros(len(LATENTS))
        nominal = arc.Model(lambda s, a, eps: declared.g(s, a, zero))       # nothing to abduce: the factual model
        y, w = population["truth"][..., WRIST], population["parent_bootstrap_weights"]
        draws, screen = y.shape[1], metrics.simulator_only(y, w)
        fresh = np.broadcast_to(y[:, 1:].mean(1, keepdims=True), y.shape)   # exact means, without the scored draw
        copy, cwm = np.broadcast_to(y[:, :, :1], y.shape), predict(nominal, population, draws, 0)
        one = dict(copy=dict(r2=screen["copy_r2"], ci95=screen["copy_ci95"]), cwm=r2(cwm, y, w),
                   cwm_ideal=dict(r2=screen["ideal_r2"], ci95=screen["ideal_ci95"]),
                   arc_declared=r2(predict(declared, population, draws, 0), y, w),
                   arc_calibrated=r2(predict(calibrated, population, draws, 0), y, w))
        episode = dict(copy=r2(copy, y, w, True), cwm=r2(cwm, y, w, True),
                       cwm_ideal=r2(copy + fresh - fresh[:, :, :1], y, w, True))
        for name, model in (("arc_declared", declared), ("arc_calibrated", calibrated)):
            for k in (0, 1, 2, 4):
                episode[f"{name}/{k}"] = r2(predict(model, population, 1, k), y, w, True)
        arms, selected = history_arms(root, population, y, w) if (root / "history").exists() else ({}, {})
        records.append(dict(gain_fraction=int(root.name[1:]) / 100, population=list(y.shape[:3]), fitted=fitted,
                            rho=screen["rho"], oracle_r2=screen["oracle_r2"], prior=calibrated.prior.tolist(),
                            noise=np.diag(calibrated.noise).tolist(), one_transition=one,
                            episode=dict(episode, **arms), history_fits=selected))
    io.write_json(records, OUT / "scores.json")
    show = lambda v: f"{100 * v['r2']:7.1f} [{100 * v['ci95'][0]:6.1f}, {100 * v['ci95'][1]:6.1f}]"
    for r in records:
        print(f"\ngain fraction {r['gain_fraction']:g}   rho {r['rho']:.3f}   population {r['population']}")
        for part in ("one_transition", "episode"):
            print(f"  {part}")
            for name, v in r[part].items():
                print(f"    {name:20s} {show(v)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["simulate", "render", "fit", "score"])
    p.add_argument("--gain", type=float, default=1., help="gain fraction of the dial: 0 offset, 1 gain fault")
    p.add_argument("--episodes", type=int, default=768)
    p.add_argument("--parents", type=int, default=128)
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--corpus", type=int, default=8192, help="episodes of the larger set for the history predictor")
    p.add_argument("--steps", type=int, default=5000, help="steps of a history-predictor fit")
    p.add_argument("--sets", nargs="+", choices=SETS, default=SETS, help="fitting sets of the history predictor")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.stage == "simulate":
        run(a.gain, a.episodes, a.parents, a.draws, a.corpus)
    elif a.stage == "render":
        render(a.gain)
    elif a.stage == "fit":
        fit_history(OUT / f"g{round(100 * a.gain):03d}", a.device, a.steps, a.sets)
    else:
        score()
