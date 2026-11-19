"""A tiny synthetic benchmark through readouts, predictor, scoring, qualification and summary (CPU, seconds)."""
import json

import numpy as np
import torch

from cwm import evaluate, io, predictor, readout


def synthetic(tmp_path, episodes=48, n=6, e=5, k=4, d=8):
    """States s in R^2 move by the action plus a held disturbance; features are a fixed linear embedding of s."""
    rng = np.random.default_rng(0)
    embed = rng.normal(size=(2, d))
    s0 = rng.normal(size=(episodes, 2))
    actions = rng.uniform(-1, 1, (episodes, 3, 2))
    eps = rng.normal(size=(episodes, 3, 1))
    physical = np.cumsum(np.concatenate([s0[:, None], actions + .3 * eps], 1), 1)
    z = torch.as_tensor(physical @ embed).half()
    # population: parents with a 2-transition prefix, k actions under e draws of the scored transition
    src = rng.normal(size=(n, 3, 2))
    acts = rng.uniform(-1, 1, (n, k, 2))
    draws = rng.normal(size=(n, e))
    truth = src[:, None, None, -1] + acts[:, None] + .3 * draws[:, :, None, None]
    frames = np.concatenate([np.broadcast_to(src[:, None], (n, e, 3, 2)), truth], 2)
    feats = torch.as_tensor(frames @ embed).half().reshape(n * e, 3 + k, d)
    pop = tmp_path / "population"
    pop.mkdir()
    np.savez(pop / "branches.npz", truth=truth, epsilon=.3 * draws, sources=src,
             past_actions=rng.uniform(-1, 1, (n, 2, 2)), actions=acts,
             parent_bootstrap_weights=rng.multinomial(n, np.full(n, 1 / n), size=32))
    (pop / "results.json").write_text(json.dumps(dict(coordinates=["x", "y"])))
    io.save(dict(z=feats), pop / "features.pt")
    return z, actions, physical, eps, pop


def test_end_to_end_on_a_synthetic_benchmark(tmp_path):
    z, actions, physical, eps, pop = synthetic(tmp_path)
    kw = dict(anchor_time=2, steps=20, validation_interval=10, device="cpu")
    state = readout.fit(tmp_path / "state", "state", z, actions, physical, eps, hidden=[32, 2], **kw)
    assert len(state["held_r2"]) == 2
    readout.fit(tmp_path / "epsilon", "epsilon", z, actions, physical, eps, hidden=[32, 1], **kw)
    assert readout.predict(tmp_path / "state" / "readout.pt", z[:, 0]).shape == (len(z), 2)
    fits = []
    for seed in (0, 1):
        predictor.fit(tmp_path / f"fit{seed}", z, actions, history=1, hidden=[16, 16], seed=seed, **kw)
        fits.append(tmp_path / f"fit{seed}" / "fit.pt")
    evaluate.score(tmp_path / "scored", fits, pop, pop / "features.pt",
                   dict(primary=(tmp_path / "state" / "readout.pt", [0, 1], [0, 1])), device="cpu")
    q = evaluate.qualify(tmp_path / "q.json", pop, pop / "features.pt", [0, 1], tmp_path / "state" / "readout.pt",
                         tmp_path / "epsilon" / "readout.pt")
    record = evaluate.summarize(tmp_path / "scored", pop, tmp_path / "q.json")
    group = record["groups"]["primary"]
    assert record["seeds"] == [0, 1] and set(q["coordinates"][0]["gates"]) == {
        "state_recovery", "epsilon_recovery", "oracle_without_outcome", "factual_copy"}
    for arm in ("readout", "feature", "predictor", "copy", "shuffled", "readout_ensemble"):
        assert np.isfinite(group[arm]["r2"]) and len(group[arm]["ci95"]) == 2
    assert group["ideal"]["rho"] < 1e-9                 # the synthetic disturbance is additive
