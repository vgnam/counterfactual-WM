import numpy as np

from cwm import metrics


def population(n=16, e=8, k=4, d=2, seed=0, interaction=0.):
    """y(a, e) = f(s, a) + e + interaction a e, with weights resampling whole parents."""
    rng = np.random.default_rng(seed)
    a, eps = rng.normal(size=(n, 1, k, d)), rng.normal(size=(n, e, 1, d))
    y = np.sin(a) + eps + interaction * a * eps
    weights = rng.multinomial(n, np.full(n, 1 / n), size=64)
    return y, weights


def test_exact_predictions_score_one():
    y, w = population()
    s = metrics.scores(y, y, y[:, :, 0], w)
    assert s["r2"] == 1 and s["ci95"] == [1., 1.] and s["action_effect_r2"] == 1


def test_oracle_without_outcome_is_the_within_parent_mean():
    y, w = population()
    e = y.shape[1]
    mean = np.broadcast_to(y.mean(1, keepdims=True), y.shape)
    s = metrics.scores(mean, y, y[:, :, 0], w)
    # the sample mean's risk is the biased within-parent variance; the oracle's numerator is the unbiased one
    assert abs((1 - s["r2"]) - (1 - s["oracle_r2"]) * (e - 1) / e) < 1e-12


def test_interaction_ratio_is_zero_for_an_additive_disturbance_and_grows_with_interaction():
    y, w = population()
    m = metrics.interaction(y, w)
    assert abs(m["rho"]) < 1e-12 and abs(m["ideal_r2"] - 1) < 1e-12
    assert metrics.interaction(*population(interaction=.5))["rho"] > .05


def test_seed_parent_pools_seeds_and_matches_a_single_seed():
    y, w = population()
    noisy = y + np.random.default_rng(3).normal(scale=.1, size=y.shape)
    one = metrics.seed_parent([noisy], y, w)
    assert abs(one["r2"] - metrics.scores(noisy, y, y[:, :, 0], w)["r2"]) < 1e-12
    assert len(metrics.seed_parent([noisy, noisy], y, w)["per_seed_r2"]) == 2


def test_gates_fail_pass_and_pending():
    ok = metrics.gates([.99], [.97], [.5], [.4])
    assert ok["qualified"]
    bad = metrics.gates([.9], [.97], [.5], [.4])
    assert not bad["qualified"] and bad["gates"]["state_recovery"]["status"] == "fail"
    pending = metrics.gates([.99], [None], [.5], [.4])
    assert pending["gates"]["epsilon_recovery"]["status"] == "pending"
