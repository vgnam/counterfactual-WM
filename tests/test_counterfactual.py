import numpy as np
import torch

from cwm.counterfactual import readout_transport, residual_transport


def test_residual_transport_keeps_the_observed_outcome_and_the_predicted_effects():
    rng = np.random.default_rng(0)
    observed, predicted = rng.normal(size=(5, 3)), rng.normal(size=(5, 4, 3))
    cf = residual_transport(observed, predicted)
    np.testing.assert_allclose(cf[:, 0], observed)
    np.testing.assert_allclose(cf - cf[:, :1], predicted - predicted[:, :1])


def test_residual_transport_is_exact_for_an_additive_disturbance():
    """y(a, e) = f(a) + g(e): with the exact mean effect f, transport recovers every counterfactual outcome."""
    rng = np.random.default_rng(1)
    f, g = rng.normal(size=(4, 2)), rng.normal(size=(7, 1, 2))
    truth = f[None] + g                                  # (draws, actions, d)
    cf = residual_transport(truth[:, 0], np.broadcast_to(f, truth.shape))
    np.testing.assert_allclose(cf, truth)


def test_readout_transport_applies_the_rule_after_the_readout_in_torch():
    readout = torch.nn.Linear(3, 2)
    observed, predicted = torch.randn(6, 3), torch.randn(6, 4, 3)
    with torch.no_grad():
        cf = readout_transport(readout, observed, predicted)
        torch.testing.assert_close(cf, readout(observed)[:, None] + readout(predicted) - readout(predicted[:, :1]))
