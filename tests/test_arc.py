import numpy as np

from cwm import arc
from cwm.counterfactual import residual_transport

LATENTS = (arc.Latent("gain", "multiplicative_gain", .5), arc.Latent("load", "additive_force", .5))


def plant(s, a, eps):
    """One axis with an actuator gain fault and an external load."""
    return s + a * (1 + eps[0]) + eps[1]


def episodes(rng, count, length, prior, noise):
    """Factual episodes of the plant: one (gain, load) per episode and fresh noise per transition."""
    eps = rng.multivariate_normal(np.zeros(2), prior, count)
    s, a = rng.normal(size=(count, length, 1)), rng.uniform(-1, 1, (count, length, 1))
    s_next = s + a * (1 + eps[:, None, :1]) + eps[:, None, 1:] + np.sqrt(noise) * rng.normal(size=s.shape)
    return eps, s, a, s_next


def test_reuse_without_latents_is_residual_transport():
    rng = np.random.default_rng(0)
    model = arc.Model(lambda s, a, eps: s + np.tanh(a))
    s, a, s_next, alternatives = rng.normal(size=2), rng.normal(size=2), rng.normal(size=2), rng.normal(size=(3, 2))
    eps, covariance = arc.abduce(model, s[None], a[None], s_next[None])
    assert eps.shape == (0,) and covariance.shape == (0, 0)
    predicted = model.g(s, np.r_[a[None], alternatives], eps)
    np.testing.assert_allclose(arc.reuse(model, s, a, s_next, alternatives, eps),
                               residual_transport(s_next, predicted)[1:])


def test_abduction_error_follows_the_posterior_and_falls_with_the_episode_length():
    """The error of reuse is the declared interaction times the abduction error: its mean square is J cov J^T, it
    falls with the number of transitions of the episode, and it is below the error at the nominal latents."""
    rng = np.random.default_rng(1)
    prior, noise = np.diag([.25, .25]), .01
    model = arc.Model(plant, LATENTS, noise=np.array([[noise]]))
    eps, s, a, s_next = episodes(rng, 1500, 8, prior, noise)
    alternative = rng.uniform(-1, 1, (len(eps), 1, 1))
    truth = s_next[:, -1] + (alternative[:, 0] - a[:, -1]) * (1 + eps[:, :1])     # same gain, load and noise
    query = lambda i: (s[i, -1], a[i, -1], s_next[i, -1], alternative[i])
    error = lambda i, e: np.square(arc.reuse(model, *query(i), e) - truth[i]).sum()
    nominal = np.mean([error(i, np.zeros(2)) for i in range(len(eps))])
    errors = {}
    for k in (1, 8):
        squared, predicted = [], []
        for i in range(len(eps)):
            e, covariance = arc.abduce(model, s[i, -k:], a[i, -k:], s_next[i, -k:])
            squared.append(error(i, e))
            effect = arc.effect_covariance(model, s[i, -1], a[i, -1], alternative[i], e, covariance)
            predicted.append(np.trace(effect[0]))
        errors[k] = np.mean(squared)
        np.testing.assert_allclose(errors[k], np.mean(predicted), rtol=.15)
    assert errors[8] < .5 * errors[1] < .5 * nominal


def test_calibration_recovers_the_prior_and_the_noise_from_factual_episodes():
    rng = np.random.default_rng(2)
    prior = np.array([[.3, -.12], [-.12, .08]])
    _, s, a, s_next = episodes(rng, 6000, 4, prior, .01)
    fitted = arc.calibrate(arc.Model(plant, LATENTS), s, a, s_next)
    np.testing.assert_allclose(fitted.prior, prior, atol=.03)
    np.testing.assert_allclose(fitted.noise, [[.01]], atol=.01)


def test_gate_corrects_an_undeclared_gain_and_reuses_an_additive_residual():
    rng = np.random.default_rng(3)
    a = rng.uniform(-1, 1, (12, 1))
    noise = .02 * rng.normal(size=(12, 1))
    additive = arc.gate(.4 + noise, a, np.ones(1))
    assert additive["decision"] == "reuse"
    gain = arc.gate(.4 + .6 * a + noise, a, np.ones(1))
    assert gain["decision"] == "correct"
    np.testing.assert_allclose(gain["correction"], [.6], atol=.05)
    assert arc.gate((.4 + .6 * a)[:2], a[:2], np.ones(1))["decision"] == "untested"


def test_reuse_does_not_carry_a_residual_across_a_contact_mode():
    """A pusher moves the object only when it reaches it; friction, unknown to the model, slows the pushed object."""
    reach = lambda s, a: bool(a[0] > s[0])
    model = arc.Model(lambda s, a, eps: s + np.maximum(a - s, 0), mode=reach)
    s, a, eps = np.array([.2]), np.array([.7]), np.zeros(0)
    s_next = model.g(s, a, eps) - .1                                   # in contact: friction takes 0.1
    alternatives = np.array([[.9], [.1]])
    np.testing.assert_array_equal(arc.same_mode(model, s, a, alternatives), [True, False])
    np.testing.assert_allclose(arc.reuse(model, s, a, s_next, alternatives, eps), [[.8], [.2]])
    history = (np.array([[.5], [.5]]), np.array([[.3], [.8]]), np.array([[.52], [.7]]))   # a free residual of 0.02
    np.testing.assert_allclose(arc.reuse(model, s, a, s_next, alternatives, eps, history), [[.8], [.22]])
