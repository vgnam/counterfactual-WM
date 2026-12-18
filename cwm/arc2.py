"""ARC 2.0. Estimate differences in counterfactual risk using only factual episodes.

The proxy assumes a shared random action response, randomized commands and a
separate context. Its error must be orthogonal to the *difference* between
the candidate effects. This is a modeling assumption, not implied by splitting.
"""
from dataclasses import dataclass

import numpy as np


def rank_effects(effects, proxy, incumbent, penalty=2.5):
    """Compare predicted effects (episode, query, coordinate) to a fixed incumbent.

    Average paired squared-loss differences within each episode before computing
    standard errors. A challenger must improve the penalized score strictly.
    This penalty does not cover proxy bias or adaptive multiple comparisons.
    """
    proxy = np.asarray(proxy, float)
    if proxy.ndim != 3 or min(proxy.shape) < 1 or len(proxy) < 2 or not np.isfinite(proxy).all():
        raise ValueError("need finite proxy effects on at least two episodes")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")

    def losses(value):
        d = np.asarray(value, float)
        if d.shape != proxy.shape:
            raise ValueError("all effects must have the same shape as the proxy")
        with np.errstate(over="raise", invalid="raise"):
            result = np.square(d - proxy).sum(-1).mean(-1)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite candidate loss")
        return result

    reference = losses(effects[incumbent])
    rows, selected, best = {}, incumbent, 0.
    for name, effect in effects.items():
        delta = losses(effect) - reference
        gap = float(delta.mean())
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        score = gap + penalty * se
        if not np.isfinite(score):
            raise ValueError(f"nonfinite risk score for {name}")
        rows[name] = dict(gap=gap, se=se, score=score)
        if score < best:
            selected, best = name, score
    return dict(incumbent=incumbent, selected=selected, penalty=penalty, episodes=len(proxy),
                queries=proxy.shape[1], candidates=rows)


def action_proxy(context_features, context_residuals, contrast, nominal):
    """Estimate effects at new actions from disjoint contextual transitions.

    phi has identity second moment under the action policy, r_t = phi_t @ B_e
    + noise, and contrast = phi(alternative) - phi(executed). Then the episode
    mean of phi_t.T @ r_t estimates B_e. No latent labels are required.
    """
    x, r, d, m = [np.asarray(v, float) for v in (context_features, context_residuals, contrast, nominal)]
    if (any(v.ndim != 3 for v in (x, r, d, m)) or not x.shape[1] or x.shape[:2] != r.shape[:2]
            or x.shape[0] != d.shape[0] or x.shape[-1] != d.shape[-1] or m.shape != (*d.shape[:2], r.shape[-1])):
        raise ValueError("expected aligned context and query tensors")
    return m + d @ (x.swapaxes(1, 2) @ r / x.shape[1])


def temporal_coupling(lag_one, lag_two, rank, rcond=1e-6):
    """Recover the same-time signal block C1 C2^+ C1 at a specified signal rank.

    For stationary z with transition F, Ck = B F^k P B.T. Recovery of B P B.T
    requires full column rank B, nonsingular F and P and temporally white
    observation errors. A fresh component invisible at both lags cannot be
    recovered. Fail explicitly on a weak bridge instead of extrapolating it.
    """
    a, b = np.asarray(lag_one, float), np.asarray(lag_two, float)
    if a.ndim != 2 or a.shape != b.shape or a.shape[0] != a.shape[1] or not 1 <= rank <= len(a):
        raise ValueError("need two equal square matrices and a valid rank")
    if not 0 < rcond < 1 or not np.isfinite([a, b]).all():
        raise ValueError("invalid tolerance or lag moments")
    u, s, vt = np.linalg.svd(b, full_matrices=False)
    if s[rank - 1] <= rcond * max(s[0], np.linalg.norm(a, 2)):
        raise ValueError("lag two does not support requested rank")
    return (a @ vt[:rank].T / s[:rank]) @ (u[:, :rank].T @ a)


def positive_part(matrix):
    """Project a noisy estimate onto the cone of covariance matrices."""
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * values.clip(0)) @ vectors.T


@dataclass(frozen=True)
class RandomResponse:
    """Affine reference and action-dependent random coefficients for randomized trials.

    state and command have the same width in the lagged-command IV fit. The
    centered uniform commands must independently excite the state coordinates.
    """
    weights: np.ndarray
    limit: float
    second: np.ndarray
    lag_one: np.ndarray
    lag_two: np.ndarray

    def features(self, actions):
        return np.concatenate((np.ones_like(actions[..., :1]), actions * np.sqrt(3) / self.limit), -1)

    def mean(self, state, actions):
        return np.concatenate((state, self.features(actions)), -1) @ self.weights

    @classmethod
    def fit(cls, states, actions, limit, method="iv"):
        """Training episodes only. Instruments are previous commands and current features."""
        s, a = np.asarray(states, float), np.asarray(actions, float)
        if (s.ndim != 3 or a.ndim != 3 or s.shape[:2] != (len(a), a.shape[1] + 1)
                or not len(a) or a.shape[1] < 3 or not np.isfinite(limit) or limit <= 0
                or not np.isfinite(a).all() or not np.isfinite(s).all()):
            raise ValueError("need finite training episodes with at least three steps and a positive limit")
        features = np.concatenate((np.ones_like(a[..., :1]), a * np.sqrt(3) / limit), -1)
        design = np.concatenate((s[:, :-1], features), -1)
        rows = lambda x: x.reshape(-1, x.shape[-1])
        if method == "iv":
            if a.shape[-1] != s.shape[-1]:
                raise ValueError("lagged-command IV requires equal state and action dimensions")
            iv = rows(np.concatenate((a[:, :-1], features[:, 1:]), -1))
            left, right = iv.T @ rows(design[:, 1:]), iv.T @ rows(s[:, 2:])
        elif method == "ols":
            left, right = rows(design), rows(s[:, 1:])
        else:
            raise ValueError(f"unknown fit method {method}")
        w, _, rank, _ = np.linalg.lstsq(left, right, rcond=None)
        if rank < left.shape[1]:
            raise ValueError("reference fit is underidentified")
        residual = s[:, 1:] - design @ w
        z = (features[..., None] * residual[..., None, :]).reshape(*a.shape[:2], -1)
        n, t = a.shape[:2]
        sums = z.sum(1)
        second = (sums.T @ sums - rows(z).T @ rows(z)) / (n * t * (t - 1))

        def lag(k):
            return rows(z[:, k:]).T @ rows(z[:, :-k]) / (n * (t - k))
        return cls(w, limit, second, lag(1), lag(2))

    def proxy(self, states, actions, alternatives):
        """Reserve all but the last step for estimating the hidden response."""
        x = self.features(actions)
        residuals = states[:, 1:-1] - self.mean(states[:, :-2], actions[:, :-1])
        contrast = self.features(alternatives) - x[:, -1:]
        return action_proxy(x[:, :-1], residuals, contrast, contrast @ self.weights[-x.shape[-1]:])

    def effect(self, state, action, observed, alternatives, prior=None, noise=1e-5):
        """A single observed transition per episode, without access to proxy context."""
        x = self.features(action)
        contrast = self.features(alternatives) - x[:, None]
        nominal = contrast @ self.weights[-x.shape[-1]:]
        if prior is None:
            return nominal
        if not np.isfinite(noise) or noise <= 0:
            raise ValueError("observation noise variance must be positive")
        dim = observed.shape[-1]
        h = (x[:, None, :, None] * np.eye(dim)[None, :, None, :]).reshape(len(x), dim, -1)
        residual = observed - self.mean(state, action)
        gain = np.linalg.solve(h @ prior @ h.swapaxes(1, 2) + noise * np.eye(dim), h @ prior)
        coefficients = (residual[:, None] @ gain).reshape(len(x), x.shape[-1], dim)
        return nominal + contrast @ coefficients
