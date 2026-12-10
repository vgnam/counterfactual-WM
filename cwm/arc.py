"""ARC (Abduce, Reuse, Correct): residual transport on a model that declares how each hidden quantity enters.

A model is a program g(s, a, eps) for the next state and a manifest of its latents eps (0 is the nominal plant),
held fixed during an episode. For an observed transition (s, a, s') and an alternative action a':

    abduce   eps_hat = argmin sum_k |s'_k - g(s_k, a_k; eps)|^2_{R^-1} + |eps|^2_{P^-1}   over the episode's transitions
    reuse    s'(a') = s' + g(s, a'; eps_hat) - g(s, a; eps_hat)
    gate     regress the episode's residuals on its actions: does what the model leaves out depend on the action?

The model carries the effect of the action under the abduced physics, and the observed residual carries what the
model leaves out. Without latents, ``reuse`` is ``cwm.counterfactual.residual_transport`` with mu = g.
``calibrate`` estimates the prior P and the noise R from factual episodes, and ``effect_covariance`` is the part of
the error that abduction leaves, J cov J^T. Physical state coordinates, numpy only.
"""
import dataclasses
from typing import Callable, Optional

import numpy as np

COUPLINGS = ("additive_force", "multiplicative_gain", "parameter")


@dataclasses.dataclass(frozen=True)
class Latent:
    """One hidden quantity of the manifest: its declared coupling and its prior scale around the nominal value 0.

    The coupling is a declaration for whoever writes or repairs the program; the arithmetic only uses g."""
    name: str
    coupling: str
    std: float = 1.

    def __post_init__(self):
        if self.coupling not in COUPLINGS:
            raise ValueError(f"coupling {self.coupling!r} is not one of {COUPLINGS}")


@dataclasses.dataclass(frozen=True)
class Model:
    """``g(s, a, eps)`` maps states (..., ds), actions (..., da) and latents (p,) to next states (..., d), with
    numpy broadcasting over the leading axes. ``mode(s, a)`` names the contact mode of one transition. ``prior``
    (p, p) defaults to the declared scales and ``noise`` (d, d), the covariance of what g leaves out, to identity."""
    g: Callable
    latents: tuple = ()
    mode: Optional[Callable] = None
    prior: Optional[np.ndarray] = None
    noise: Optional[np.ndarray] = None

    def covariances(self, d):
        prior = np.diag([x.std ** 2 for x in self.latents]) if self.prior is None else np.asarray(self.prior, float)
        return prior, np.eye(d) if self.noise is None else np.asarray(self.noise, float)


def jacobian(model, s, a, eps, step=1e-4):
    """dg/d eps at ``eps`` by central differences, (..., d, p)."""
    eps, columns = np.asarray(eps, float), []
    for j, latent in enumerate(model.latents):
        h = np.zeros(len(eps))
        h[j] = step * latent.std
        columns.append((model.g(s, a, eps + h) - model.g(s, a, eps - h)) / (2 * h[j]))
    return np.stack(columns, -1)


def abduce(model, s, a, s_next, iterations=8):
    """MAP latents of an episode from its transitions ``s`` (K, ds), ``a`` (K, da), ``s_next`` (K, d), and their
    posterior covariance (Laplace). Gauss-Newton in the outcome space, so a rank-deficient prior is allowed."""
    s, a, s_next = (np.asarray(x, float) for x in (s, a, s_next))
    p, (k, d) = len(model.latents), s_next.shape
    if not p:
        return np.zeros(0), np.zeros((0, 0))
    prior, noise = model.covariances(d)
    eps = np.zeros(p)
    for _ in range(iterations):
        h = jacobian(model, s, a, eps).reshape(k * d, p)
        gain = np.linalg.solve(h @ prior @ h.T + np.kron(np.eye(k), noise), h @ prior).T
        new = gain @ ((s_next - model.g(s, a, eps)).ravel() + h @ eps)
        done = np.allclose(new, eps, rtol=1e-9, atol=1e-12)
        eps = new
        if done:
            break
    return eps, prior - gain @ h @ prior


def same_mode(model, s, a, alternatives):
    """Whether each alternative (k, da) keeps the contact mode of the executed action."""
    if model.mode is None:
        return np.ones(len(alternatives), bool)
    return np.array([model.mode(s, x) == model.mode(s, a) for x in alternatives])


def reuse(model, s, a, s_next, alternatives, eps, history=None):
    """Counterfactual outcomes (k, d) of ``alternatives`` (k, da) for the transition (s, a, s_next).

    An alternative in another contact mode does not inherit the observed residual: it gets g alone, plus the mean
    residual of the transitions of ``history`` = (s, a, s_next) of its own mode, if any."""
    alternatives = np.asarray(alternatives, float)
    out = np.asarray(s_next, float) + model.g(s, alternatives, eps) - model.g(s, a, eps)
    moved = ~same_mode(model, s, a, alternatives)
    if moved.any():
        out[moved] = model.g(s, alternatives[moved], eps)
        if history is not None:
            hs, ha, hn = (np.asarray(x, float) for x in history)
            residuals, modes = hn - model.g(hs, ha, eps), [model.mode(x, u) for x, u in zip(hs, ha)]
            for j in np.where(moved)[0]:
                match = np.array([m == model.mode(s, alternatives[j]) for m in modes], bool)
                if match.any():
                    out[j] += residuals[match].mean(0)
    return out


def effect_covariance(model, s, a, alternatives, eps, covariance):
    """Covariance (k, d, d) of the predicted action effect under the abduction posterior: J cov J^T with
    J = d/d eps [g(s, a'; eps) - g(s, a; eps)], the action-latent interaction that the model declares."""
    alternatives = np.asarray(alternatives, float)
    if not len(model.latents):
        return np.zeros((len(alternatives), 1, 1))
    j = jacobian(model, s, alternatives, eps) - jacobian(model, s, a, eps)
    return j @ covariance @ np.swapaxes(j, -1, -2)


def calibrate(model, s, a, s_next):
    """Prior and noise from factual episodes ``s`` (E, T, ds), ``a`` (E, T, da), ``s_next`` (E, T, d), T >= 2.

    The latents are shared by the transitions of an episode and the noise is not, so the residuals r = s' - g(., 0)
    of two transitions satisfy E[r_t r_u^T] = H_t P H_u^T with H = dg/d eps: least squares on these cross moments
    gives P (projected on the positive semidefinite cone), and the variance it leaves gives a diagonal R."""
    s, a, s_next = (np.asarray(x, float) for x in (s, a, s_next))
    p, (episodes, length) = len(model.latents), s_next.shape[:2]
    if length < 2 or not p:
        raise ValueError("calibration needs latents and episodes of at least two transitions")
    zero = np.zeros(p)
    r, h = s_next - model.g(s, a, zero), jacobian(model, s, a, zero)
    pairs = [(i, j) for i in range(p) for j in range(i, p)]
    basis = np.zeros((len(pairs), p, p))
    for m, (i, j) in enumerate(pairs):
        basis[m, i, j] = basis[m, j, i] = 1
    t, u = np.triu_indices(length, 1)
    design = np.einsum("enik,mkl,enjl->enijm", h[:, t], basis, h[:, u]).reshape(-1, len(pairs))
    target = np.einsum("eni,enj->enij", r[:, t], r[:, u]).ravel()
    values, vectors = np.linalg.eigh(np.einsum("m,mkl->kl", np.linalg.lstsq(design, target, rcond=None)[0], basis))
    prior = (vectors * values.clip(0)) @ vectors.T
    total = np.square(r).mean((0, 1))
    noise = total - np.einsum("etik,kl,etil->i", h, prior, h) / (episodes * length)
    return dataclasses.replace(model, prior=prior, noise=np.diag(noise.clip(1e-4 * total)))


def gate(residuals, actions, delta, threshold=.5, z=2.):
    """Does the episode's residual depend on the action? Ordinary least squares e_k = alpha + B a_k on its K
    transitions, ``residuals`` (K, d) and ``actions`` (K, da), for a query that changes the action by ``delta``.

    ``rho`` is |B delta| over the residual scale and ``z`` is |B delta| over its standard error. The decision is
    ``correct`` (add ``correction`` = B delta to the reused outcome) when the dependence is both large (rho >=
    threshold) and resolved (z), ``untested`` when the episode is too short for the regression, else ``reuse``."""
    e, x, delta = np.asarray(residuals, float), np.asarray(actions, float), np.asarray(delta, float)
    k, da = x.shape
    design = np.c_[np.ones(k), x]
    if k < da + 2 or np.linalg.matrix_rank(design) < da + 1:
        return dict(decision="untested", rho=None, z=None, correction=np.zeros(e.shape[1]))
    coefficients = np.linalg.lstsq(design, e, rcond=None)[0]
    variance = np.square(e - design @ coefficients).sum(0) / (k - da - 1)
    correction = coefficients[1:].T @ delta
    error = np.sqrt(variance * (delta @ np.linalg.inv(design.T @ design)[1:, 1:] @ delta))
    size, tiny = np.linalg.norm(correction), np.finfo(float).tiny
    rho, score = size / max(np.sqrt(variance.sum()), tiny), size / max(np.linalg.norm(error), tiny)
    return dict(decision="correct" if rho >= threshold and score >= z else "reuse", rho=float(rho), z=float(score),
                slope=coefficients[1:].T, correction=correction)
