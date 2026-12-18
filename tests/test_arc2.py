import numpy as np
import pytest

from cwm import arc2, io
from experiments.arc import arc2_dial


def test_risk_gap_is_paired_and_clustered_by_episode():
    proxy = np.ones((3, 5, 1))
    effects = {"base": np.zeros_like(proxy), "good": proxy, "equal": np.zeros_like(proxy)}
    effects["noisy"] = np.broadcast_to(np.array([1., 1., 2.])[:, None, None], proxy.shape)
    report = arc2.rank_effects(effects, proxy, "base")
    assert report["selected"] == "good"
    assert report["candidates"]["good"]["gap"] == -1
    assert report["candidates"]["noisy"]["se"] == pytest.approx(1 / 3)
    del effects["good"]
    assert arc2.rank_effects(effects, proxy, "base")["selected"] == "base"
    assert arc2.rank_effects(effects, proxy, "base", penalty=0)["selected"] == "noisy"
    with pytest.raises(ValueError):
        arc2.rank_effects({"base": proxy}, proxy[:1], "base")
    with pytest.raises(ValueError):
        arc2.rank_effects({"base": proxy * np.nan}, proxy, "base")


def test_temporal_bridge_with_rotating_latent_and_redundant_sensors():
    b = np.array([[1., 0.], [0., 1.], [1., -1.]])
    f = np.array([[0., -.6], [.8, 0.]])
    p = np.diag([1., 1.2])
    lag = lambda k: b @ np.linalg.matrix_power(f, k) @ p @ b.T
    np.testing.assert_allclose(arc2.temporal_coupling(lag(1), lag(2), 2), lag(0), atol=1e-12)
    with pytest.raises(ValueError, match="rank"):
        arc2.temporal_coupling(lag(1), lag(2), 3)
    with pytest.raises(ValueError, match="rank"):
        arc2.temporal_coupling(lag(1), np.zeros((3, 3)), 1)


def test_proxy_recovers_signed_effect_from_balanced_context():
    # Both actions have identical marginal distributions for symmetric z.
    # Within an episode their responses have opposite signs.
    x = np.array([[[1., -1.], [1., 1.]]] * 2)
    residual = np.array([[[-2.], [2.]], [[2.], [-2.]]])
    d = np.array([[[0., -2.]]] * 2)
    proxy = arc2.action_proxy(x, residual, d, np.zeros((2, 1, 1)))
    np.testing.assert_allclose(proxy[:, 0, 0], [-4., 4.])
    with pytest.raises(ValueError):
        arc2.action_proxy(x[:, :0], residual[:, :0], d, proxy)


def episodes(n=720):
    rng = np.random.default_rng(321)
    a = rng.uniform(-.45, .45, (n, 5, 2))
    z = rng.uniform(-.9, .9, (n, 1))
    s = np.zeros((n, 6, 2))
    for t in range(5):
        s[:, t + 1] = .2 * s[:, t] + a[:, t] * (1 + z * [1, -1])
    return s, a, z


def test_random_response_inference_and_disjoint_context():
    s, a, z = episodes(3000)
    model = arc2.RandomResponse.fit(s, a, .45)
    s, a, z = s[:100], a[:100], z[:100]
    other = -a[:, -1:]
    proxy = model.proxy(s, a, other)
    changed = s.copy()
    changed[:, -1] += 1e4
    np.testing.assert_array_equal(proxy, model.proxy(changed, a, other))
    truth = (other - a[:, -1:]) * (1 + z[:, None] * [1, -1])
    predict = lambda p: model.effect(s[:, -2], a[:, -1], s[:, -1], other, p)
    temporal = arc2.positive_part(arc2.temporal_coupling(model.lag_one, model.lag_two, 1))
    assert np.mean((predict(temporal) - truth)**2) < .05 * np.mean((predict(None) - truth)**2)
    with pytest.raises(ValueError, match="underidentified"):
        arc2.RandomResponse.fit(s, a * 0, .45)


def test_selection_ignores_population_and_latent_labels(tmp_path):
    s, a, _ = episodes()
    factual = dict(states=s[:, :-1], actions=a, truth=s[:, None, None, -1])
    io.savez(tmp_path / "factual.npz", **factual)
    first = arc2_dial.run(tmp_path, tmp_path / "result", fit=400)
    assert first["selected"] != "nominal"
    assert io.read_json(tmp_path / "result" / "selection.json") == first
    (tmp_path / "population.npz").write_bytes(b"evaluation data may not be opened")
    io.savez(tmp_path / "factual.npz", **factual, epsilon=np.full(len(a), np.nan))
    assert arc2_dial.select(tmp_path, fit=400)[0] == first
    factual["truth"] = factual["truth"].repeat(2, axis=2)
    io.savez(tmp_path / "factual.npz", **factual)
    with pytest.raises(ValueError, match="one action"):
        arc2_dial.select(tmp_path, fit=400)


def test_written_programs_and_failed_repair(tmp_path):
    s, a, _ = episodes(64)
    io.savez(tmp_path / "factual.npz", states=s[:, :-1], actions=a, truth=s[:, None, None, -1])
    folder = tmp_path / "llm"
    folder.mkdir()
    source = "LATENTS=[]\nPARAMS={}\ndef g(s, a, eps, p):\n    return .2*s+a\n"
    (folder / "candidate_0.py").write_text(source)
    (folder / "repair_0.py").write_text("this is invalid python")
    report, predictors = arc2_dial.select(tmp_path, fit=32, programs=True)
    assert report["programs"]["incumbent"] == "candidate_0"
    assert "repair_0" in report["failures"]
    assert "repair_0" not in predictors
    assert "candidate_0" in predictors
