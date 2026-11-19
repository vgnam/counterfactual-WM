"""The episode disturbance: a Gaussian driver per transition, eps = transform(driver).

The driver mixes a smooth field of the episode (weight 1 - v) with fresh innovation (weight v):
driver_t = sqrt(1 - v) f(x_t) + sqrt(v) n_t. The paper's benchmarks are IID (v = 1); the fresh-share datasets use
v < 1, where the field is a random Fourier function of the (scaled) state and time with independent coefficients
per episode, so every point has unit variance.
"""
import numpy as np


class EpisodeField:
    def __init__(self, seed, scale, indices=None, modes=32):
        self.seed, self.scale, self.indices, self.modes = int(seed), np.asarray(scale, float), indices, modes
        dim = len(self.scale) if indices is None else len(indices)
        self.frequencies = np.random.default_rng(202609601).normal(size=(dim, modes))

    def basis(self, x):
        x = np.asarray(x, dtype=np.float64) / self.scale
        if self.indices is not None:
            x = x[..., list(self.indices)]
        phase = x @ self.frequencies
        return np.concatenate((np.cos(phase), np.sin(phase)), axis=-1) / np.sqrt(self.modes)

    def __call__(self, x, episode):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(episode), 609]))
        return self.basis(x) @ rng.normal(size=(2 * self.modes, 1))


def native_field(spec, width):
    """The field of a native simulator over its recorded state and the transition index (time only by default)."""
    scales = spec.get("field_state_scale", [1.0] * width)
    indices = [width] if spec.get("field_time_only", False) else spec.get("field_coordinate_indices")
    return EpisodeField(spec["seed"], np.r_[scales, spec.get("field_time_scale_steps", 20.0)], indices)


def conditional_driver(history_basis, history_drivers, query_basis, v):
    """Mean and variance of the next driver given the past drivers, under the field prior and innovation v."""
    h = np.asarray(history_basis, dtype=np.float64)
    g = np.asarray(history_drivers, dtype=np.float64)
    q = np.asarray(query_basis, dtype=np.float64)
    if not len(h):
        return 0., 1.
    covariance = (1 - v) * (h @ h.T) + v * np.eye(len(h))
    cross = (1 - v) * (h @ q)
    if v == 0:
        values, vectors = np.linalg.eigh(covariance)
        supported = values > np.finfo(float).eps * len(h) * max(1., values.max()) * 10
        basis = vectors[:, supported]
        solved = basis @ ((basis.T @ cross) / values[supported])
    else:
        solved = np.linalg.solve(covariance, cross)
    return float(solved @ g), max(v, float(1 - cross @ solved))
