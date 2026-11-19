"""Counterfactual R^2 over evaluation populations, with whole-parent bootstrap intervals.

A population has the layout (parents, disturbance draws, actions, coordinates); action 0 is the executed one and
only the alternatives (1:) are scored. ``weights`` (draws, parents) are the population's stored parent-bootstrap
multiplicities, so every table resamples whole parents the same way.
"""
import numpy as np


def r2(prediction, truth):
    """Pooled 1 - SSE/SST over rows."""
    p, y = np.asarray(prediction, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    return float(1 - np.square(p - y).sum() / max(np.square(y - y.mean(0)).sum(), 1e-12))


def _interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def scores(prediction, truth, factual, weights):
    """R^2 of counterfactual predictions (N, E, A, D) against ``truth``; ``factual`` (N, E, D) is the observed outcome.

    ``oracle_r2`` is the oracle predictor without the outcome (the within-parent mean over disturbance draws); its
    numerator is the unbiased within-parent variance. ``action_effect_r2`` scores the predicted change from the
    observed outcome."""
    p, y = np.asarray(prediction, np.float64)[:, :, 1:], np.asarray(truth, np.float64)[:, :, 1:]
    factual, w = np.asarray(factual, np.float64), np.asarray(weights, np.float64)
    n, m = len(y), y.shape[1] * y.shape[2]
    variance = np.mean(np.sum((y - y.mean((0, 1, 2))) ** 2, -1))
    loss = np.mean(np.sum((p - y) ** 2, -1), axis=(1, 2))
    noise = y.var(axis=1, ddof=1).sum(-1).mean(-1)
    den = (w @ (y * y).sum((1, 2, 3))) / (n * m) - np.sum(((w @ y.sum((1, 2))) / (n * m)) ** 2, axis=1)
    if variance <= 0 or np.any(den <= 0):
        raise ValueError("counterfactual R^2 needs positive outcome variance in every bootstrap draw")
    effect, predicted_effect = y - factual[:, :, None], p - factual[:, :, None]
    return dict(r2=float(1 - loss.mean() / variance), ci95=_interval(1 - (w @ loss) / n / den),
                oracle_r2=float(1 - noise.mean() / variance), oracle_ci95=_interval(1 - (w @ noise) / n / den),
                action_effect_r2=r2(predicted_effect.reshape(-1, y.shape[-1]), effect.reshape(-1, y.shape[-1])))


def factual_r2(prediction, truth, weights):
    """R^2 of factual predictions (N, E, D) and its whole-parent interval (same estimator as ``scores``)."""
    p, y = np.asarray(prediction), np.asarray(truth)
    s = scores(np.repeat(p[:, :, None], 2, axis=2), np.repeat(y[:, :, None], 2, axis=2), y, weights)
    return s["r2"], s["ci95"]


def gates(state, epsilon, oracle, copy):
    """The four qualification gates (paper App. B.3): held-out state and disturbance recovery at least 95%, and the
    95% upper bounds of the oracle without outcome and of factual copying strictly below 60%. A missing value is
    pending, never a pass."""
    rules = dict(state_recovery=(state, .95, True), epsilon_recovery=(epsilon, .95, True),
                 oracle_without_outcome=(oracle, .60, False), factual_copy=(copy, .60, False))
    result = {}
    for name, (values, threshold, at_least) in rules.items():
        v = np.asarray([np.nan if x is None else x for x in values], dtype=np.float64)
        ok = v >= threshold if at_least else v < threshold
        result[name] = dict(values=[None if np.isnan(x) else float(x) for x in v],
                            status="fail" if np.any(np.isfinite(v) & ~ok) else "pending" if not np.isfinite(v).all()
                            or not len(v) else "pass")
    return dict(gates=result, qualified=all(g["status"] == "pass" for g in result.values()))


def seed_parent(predictions, truth, weights):
    """R^2 pooled over fitting seeds, with a paired whole-parent x seed bootstrap interval (512 draws)."""
    p, y = np.stack(predictions)[:, :, :, 1:], truth[:, :, 1:]
    s, n, e, a, d = p.shape
    losses = np.square(p - y).sum(-1).mean((2, 3))
    sw = np.random.default_rng(517).multinomial(s, np.full(s, 1 / s), size=len(weights)) / s
    boot_loss = np.einsum("bs,sn,bn->b", sw, losses, weights) / n
    variance = np.square(y - y.mean((0, 1, 2))).sum(-1).mean()
    den = weights @ np.square(y).sum((1, 2, 3)) / (n * e * a) - np.square(weights @ y.sum((1, 2)) / (n * e * a)).sum(1)
    return dict(r2=float(1 - losses.mean() / variance), ci95=_interval(1 - boot_loss / den),
                per_seed_r2=(1 - losses.mean(1) / variance).tolist(), bootstrap=1 - boot_loss / den)


def interaction(y, weights):
    """Interaction ratio rho (variance of the action effect over the outcome variance across disturbance draws) and
    the R^2 of residual transport with exact within-parent means (the ideal readout transport)."""
    y = np.asarray(y, dtype=np.float64)
    n, e, k, d = y.shape
    cf = y[:, :, 1:]
    noise = cf.var(1, ddof=1).sum(-1).mean(-1)
    effect = (cf - y[:, :, :1]).var(1, ddof=1).sum(-1).mean(-1)
    sums, squares, m = cf.sum((1, 2)), np.square(cf).sum((1, 2, 3)), e * (k - 1)
    total = squares.mean() / m - np.square(sums.mean(0) / m).sum()
    boot_total = weights @ squares / (n * m) - np.square(weights @ sums / (n * m)).sum(-1)
    boot_effect, boot_noise = weights @ effect / n, weights @ noise / n
    return dict(rho=float(effect.mean() / noise.mean()), rho_ci95=_interval(boot_effect / boot_noise),
                ideal_r2=float(1 - effect.mean() / total), ideal_ci95=_interval(1 - boot_effect / boot_total))


def simulator_only(y, weights):
    """Statistics of a population that need no model: the oracle without outcome and outcome copying (R^2 with
    intervals), readout transport with exact means (``ideal``) and the interaction ratio ``rho``."""
    s, m = scores(np.broadcast_to(y[:, :, :1], y.shape), y, y[:, :, 0], weights), interaction(y, weights)
    return dict(oracle_r2=s["oracle_r2"], oracle_ci95=s["oracle_ci95"], copy_r2=s["r2"], copy_ci95=s["ci95"],
                ideal_r2=m["ideal_r2"], ideal_ci95=m["ideal_ci95"], rho=m["rho"], rho_ci95=m["rho_ci95"])
