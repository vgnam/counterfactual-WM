"""Counterfactual evaluation populations: for each parent, the outcome of every queried action under every draw.

Parent i (seed + i) replays two behavior-policy transitions (the observed prefix), then queries k = 4 actions (the
executed one, uniform, and three uniform alternatives) under each of E disturbance draws of the scored transition,
drawn from the driver law given the prefix. Every (draw, action) branch is simulated by replaying the prefix exactly.
The prefix frames are rendered by replaying the prefix (rendering can refresh simulator kinematics that a behavior
policy reads); ``prefix_rendering: interleaved`` renders them during the prefix instead, as some archived HandReach
populations were. Written to ``out``: branches.npz (sources, past_actions, past_epsilon, actions, epsilon,
truth (N, E, k, coordinates), posterior, parent_bootstrap_weights), results.json, resolved.json and, if
``save_frames``, frames.npy (N x E, 3 + k, H, W, 3): the three prefix frames, then the outcome of each action.
"""
from pathlib import Path

import numpy as np

from cwm import io
from cwm.sims import make, resolve
from cwm.sims.fields import conditional_driver


def run(spec, out):
    out, spec = Path(out), resolve(spec)
    out.mkdir(parents=True)
    io.write_json(spec, out / "resolved.json")
    env = make(spec)
    rng = np.random.default_rng(spec["seed"] + 317)
    n, e, k, v = spec.get("parents", 128), spec.get("fields", 32), 4, float(spec.get("innovation_variance", .025))
    width = len(env.target(env.state()))
    sources, truth = np.empty((n, 3, width)), np.empty((n, e, k, width))
    past_actions, past_eps = np.empty((n, 2, env.action_dim)), np.empty((n, 2))
    actions, eps, posterior = np.empty((n, k, env.action_dim)), np.empty((n, e)), np.empty((n, 2))
    save, interleaved = spec.get("save_frames", True), spec.get("prefix_rendering") == "interleaved"
    frames = None
    shape = lambda frame: (n * e, 3 + k, *frame.shape)
    try:
        if save and interleaved:
            frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=shape(env.render()))
        for i in range(n):
            prefix_rng, query_rng, noise_rng = [np.random.default_rng(np.random.SeedSequence([spec["seed"], i, tag]))
                                                for tag in (317, 337, 357)]
            state = env.reset(spec["seed"] + i)
            basis, observed, prefix_frames = [], [], []
            for t in range(2):
                sources[i, t] = env.target(state)
                if save and interleaved:
                    prefix_frames.append(env.render())
                location = env.location(state, t)
                basis.append(env.field.basis(location))
                g = float(np.sqrt(1 - v) * env.field(location, i)[0] + np.sqrt(v) * prefix_rng.standard_normal())
                past_eps[i, t] = env.epsilon(g)
                past_actions[i, t] = env.behavior_action(t, prefix_rng)
                observed.append(g)
                state = env.step(past_actions[i, t], past_eps[i, t])
            sources[i, 2] = env.target(state)
            if save and interleaved:
                prefix_frames.append(env.render())
            mu, var = conditional_driver(np.asarray(basis), np.asarray(observed),
                                         env.field.basis(env.location(state, 2)), v)
            posterior[i] = mu, var
            eps[i] = env.epsilon(mu + np.sqrt(var) * noise_rng.standard_normal(e))
            actions[i, 0] = env.fix_actions(query_rng.uniform(-env.action_limit, env.action_limit, env.action_dim))
            actions[i, 1:] = env.fix_actions(query_rng.uniform(-env.action_limit, env.action_limit,
                                                               (k - 1, env.action_dim)))
            if save and not interleaved:      # render the prefix by replay, so frames never alter its commands
                env.reset(spec["seed"] + i)
                prefix_frames = [env.render()]
                for t in range(2):
                    env.step(past_actions[i, t], past_eps[i, t])
                    prefix_frames.append(env.render())
                if frames is None:
                    frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8,
                                                       shape=shape(prefix_frames[0]))
            for j in range(e):
                if frames is not None:
                    frames[i * e + j, :3] = prefix_frames
                for a in range(k):
                    replay = env.reset(spec["seed"] + i)
                    for t in range(2):
                        replay = env.step(past_actions[i, t], past_eps[i, t])
                    np.testing.assert_allclose(replay, state, rtol=0, atol=1e-8)
                    truth[i, j, a] = env.target(env.query(actions[i, a], eps[i, j]))
                    if frames is not None:
                        frames[i * e + j, 3 + a] = env.render()
            if (i + 1) % 8 == 0:
                print("parents", i + 1, "/", n, flush=True)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=512)
        if frames is not None:
            frames.flush()
        io.savez(out / "branches.npz", truth=truth, epsilon=eps, sources=sources, past_actions=past_actions,
                 past_epsilon=past_eps, actions=actions, posterior=posterior, parent_bootstrap_weights=weights)
        io.write_json(dict(coordinates=list(env.names), shape=list(truth.shape)), out / "results.json")
    finally:
        env.close()
