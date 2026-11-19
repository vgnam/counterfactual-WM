"""Factual collection: episodes of three transitions, the training data of predictors and readouts.

Episode e (seed + e) resets the simulator, takes two behavior-policy transitions and then one uniformly random action
(the anchor, t = 2), each under its disturbance eps_t = transform(driver_t) (``cwm.sims.fields``). The four frames
are rendered by replaying the same episode, so rendering never changes a command or a transition. Only factual
transitions are recorded: no counterfactual outcome enters the collection.
"""
from pathlib import Path

import numpy as np

from cwm import io
from cwm.sims import make, resolve
from cwm.sims.fields import conditional_driver


def episode(env, spec, parent):
    prefix, query, noise = [np.random.default_rng(np.random.SeedSequence([spec["seed"], parent, tag]))
                            for tag in (317, 337, 357)]
    v = float(spec.get("benchmark_design", {}).get("iid_fraction", 1.))
    state = env.reset(spec["seed"] + parent)
    states, actions, epsilon, terminated = [env.target(state).copy()], [], [], [bool(env.done)]
    basis, drivers = [], []
    for t in range(3):
        if v == 1.:
            driver = (prefix if t < 2 else noise).standard_normal()
        elif t < 2:
            where = env.location(state, t)
            basis.append(env.field.basis(where))
            driver = np.sqrt(1 - v) * env.field(where, parent)[0] + np.sqrt(v) * prefix.standard_normal()
            drivers.append(driver)
        else:
            mean, var = conditional_driver(np.asarray(basis), np.asarray(drivers),
                                           env.field.basis(env.location(state, t)), v)
            driver = mean + np.sqrt(var) * noise.standard_normal()
        eps = float(env.epsilon(driver))
        action = (env.behavior_action(t, prefix) if t < 2 else
                  env.fix_actions(query.uniform(-env.action_limit, env.action_limit, env.action_dim)))
        state = env.query(action, eps) if t == 2 else env.step(action, eps)
        actions.append(np.asarray(action).copy())
        epsilon.append([eps])
        states.append(env.target(state).copy())
        terminated.append(bool(env.done))
    frames = []
    for t in range(4):
        replayed = env.reset(spec["seed"] + parent)
        for j in range(t):
            replayed = env.query(actions[j], epsilon[j][0]) if j == 2 else env.step(actions[j], epsilon[j][0])
        np.testing.assert_allclose(env.target(replayed), states[t], atol=1e-8, rtol=0)
        frames.append(env.render())
    return np.asarray(frames), dict(physical=np.asarray(states), actions=np.asarray(actions),
                                    epsilon=np.asarray(epsilon), terminated=np.asarray(terminated))


def collect(spec, out, start, count):
    """Episodes start..start+count-1 into ``out/{frames.npy, rollouts.npz, range.json}``."""
    out, spec = Path(out), resolve(spec)
    out.mkdir(parents=True)
    env = make(spec)
    frames, rows = None, []
    try:
        for j, parent in enumerate(range(start, start + count)):
            rgb, row = episode(env, spec, parent)
            if frames is None:
                frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8,
                                                   shape=(count, *rgb.shape))
            frames[j] = rgb
            rows.append(row)
        frames.flush()
    finally:
        env.close()
    io.write_json([start, start + count], out / "range.json")
    io.savez(out / "rollouts.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
             coordinates=np.array(env.names))


def merge(shards, out, total):
    """Concatenate the shards of episodes 0..total-1 into ``out/{frames.npy, rollouts.npz}``."""
    parts = sorted((io.read_json(p / "range.json"), p) for p in Path(shards).iterdir() if (p / "rollouts.npz").exists())
    stops = [stop for (_, stop), _ in parts]
    if [start for (start, _), _ in parts] != [0] + stops[:-1] or stops[-1:] != [total]:
        raise ValueError(f"the shards do not cover episodes 0..{total - 1}: run every shard first")
    shapes = [np.load(p / "frames.npy", mmap_mode="r").shape for _, p in parts]
    frames = np.lib.format.open_memmap(Path(out) / "frames.npy", mode="w+", dtype=np.uint8,
                                       shape=(parts[-1][0][1], *shapes[0][1:]))
    arrays = []
    for ((start, stop), p) in parts:
        frames[start:stop] = np.load(p / "frames.npy", mmap_mode="r")
        arrays.append(dict(np.load(p / "rollouts.npz")))
    frames.flush()
    io.savez(Path(out) / "rollouts.npz", coordinates=arrays[0]["coordinates"], **{
        k: np.concatenate([a[k] for a in arrays]) for k in arrays[0] if k != "coordinates"})
