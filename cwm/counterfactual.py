"""The counterfactual world model: the observed outcome plus the factual world model's effect of changing the action.

Residual transport, with mu the factual world model:

    z_cf(a') = z_{t+1} + mu(z_t, a') - mu(z_t, a_t)

Readout transport applies the same arithmetic after a readout pi of physical quantities:

    pi_cf(a') = pi(z_{t+1}) + pi(mu(z_t, a')) - pi(mu(z_t, a_t))

Arrays follow the layout of the evaluation populations, (..., actions, features), where action 0 is the executed
action and the others are the queried alternatives. Both functions accept numpy arrays and torch tensors.
"""


def residual_transport(observed, predicted):
    """``observed``: (..., d) outcome of the executed action; ``predicted``: (..., k, d) predictions for k actions,
    index 0 being the executed one. Returns (..., k, d); index 0 reproduces the observed outcome."""
    return observed[..., None, :] + predicted - predicted[..., :1, :]


def readout_transport(readout, observed, predicted):
    """Residual transport in the coordinates of ``readout`` (a callable mapping (..., d) to (..., p))."""
    return residual_transport(readout(observed), readout(predicted))
