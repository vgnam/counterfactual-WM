"""The boat of the teaser (paper App. J): a boat picks its compass heading, and a hidden current drifts it.

One transition: the heading command a in [-1, 1] sets the heading pi*a and the boat moves one boat length along it;
the east-west current adds S*eps, eps = tanh(driver), driver ~ N(0, 1), held for the two transitions of an episode.
With eddies (G > 0) the water also carries a random divergence-free field per episode, the curl of a stream function
of a few plane waves with wavelengths in [L, 2L] boat lengths whose phases drift by at most D radians per
transition; the boat moves through the water and the water moves it (Runge-Kutta). The first transition (the anchor)
has a uniform command; the second heads back towards the centre (behavior policy). Frames are 224x224 top-down.
``current`` holds S, G, L, D: {"current": 0.5, "eddies": 0.4, "length": 10, "drift": 0.3}.
"""
import numpy as np
from PIL import Image, ImageDraw

from cwm import io

HALF, PX, SS, MODES = 3.9, 224, 3, 3   # half-width of the view (boat lengths), frame size, supersampling, eddy modes
_tex = np.random.default_rng(0).standard_normal((PX // 8 + 2, PX // 8 + 2))
_tex = np.asarray(Image.fromarray(((_tex - _tex.min()) / np.ptp(_tex) * 255).astype(np.uint8)).resize(
    (PX * SS, PX * SS), Image.BICUBIC), float) / 255
WATER = (np.array([38, 110, 150])[None, None] * (0.86 + 0.22 * _tex[..., None])).clip(0, 255).astype(np.uint8)
HULL = np.array([[.5, 0], [.28, .2], [-.42, .19], [-.5, .12], [-.5, -.12], [-.42, -.19], [.28, -.2]])
CABIN = np.array([[.12, .1], [-.22, .1], [-.22, -.1], [.12, -.1]])


def render(x, y, psi):
    img = Image.fromarray(WATER.copy())
    draw = ImageDraw.Draw(img)
    rot = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
    to_px = lambda p: [((q[0] + x + HALF) / (2 * HALF) * PX * SS, (HALF - q[1] - y) / (2 * HALF) * PX * SS)
                       for q in p @ rot.T]
    draw.polygon(to_px(HULL), fill=(244, 241, 234), outline=(29, 43, 54), width=SS * 2)
    draw.polygon(to_px(CABIN), fill=(192, 57, 43))
    return np.asarray(img.resize((PX, PX), Image.LANCZOS))


def eddies(r, current, shape=()):
    """Random eddy fields: per mode a wave vector (uniform direction, wavelength in [L, 2L]), a phase, a phase drift
    rate and a velocity amplitude G N(0, 1/MODES)."""
    size, length = (*shape, MODES), current["length"]
    angle, wavenumber = r.uniform(0, 2 * np.pi, size), 2 * np.pi / r.uniform(length, 2 * length, size)
    return dict(k=wavenumber[..., None] * np.stack([np.cos(angle), np.sin(angle)], -1),
                phase=r.uniform(0, 2 * np.pi, size), rate=r.uniform(-current["drift"], current["drift"], size),
                amp=current["eddies"] * r.standard_normal(size) / np.sqrt(MODES))


def episode_eddies(seed, current):
    return eddies(np.random.default_rng(np.random.SeedSequence([20261011, seed, 1])), current) \
        if current["eddies"] else None


def velocity(p, t, mean, eddy):
    """Water velocity (boat lengths per transition) at positions p (..., 2) and time t: the east-west mean plus the
    curl of psi = sum_k amp_k / |k| sin(k.p + phase_k + rate_k t)."""
    arg = np.einsum("...d,...kd->...k", p, eddy["k"]) + eddy["phase"] + eddy["rate"] * t
    across = np.stack([eddy["k"][..., 1], -eddy["k"][..., 0]], -1) / np.linalg.norm(eddy["k"], axis=-1, keepdims=True)
    mean = np.asarray(mean, float)
    return np.einsum("...k,...kd->...d", eddy["amp"] * np.cos(arg), across) + np.stack([mean, np.zeros_like(mean)], -1)


def advect(p, psi, t, mean, eddy, n=8):
    """End of one transition from p: one boat length along heading psi through moving water (RK4, n substeps)."""
    v, h = np.stack([np.cos(psi), np.sin(psi)], -1), 1 / n
    f = lambda q, s: v + velocity(q, s, mean, eddy)
    for i in range(n):
        s = t + i * h
        k1 = f(p, s); k2 = f(p + h / 2 * k1, s + h / 2); k3 = f(p + h / 2 * k2, s + h / 2); k4 = f(p + h * k3, s + h)
        p = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return p


def step(state, a, eps, current, eddy=None, t=0.):
    x, y, _ = state
    psi = np.pi * float(a)
    if eddy is None:
        return np.array([x + np.cos(psi) + current["current"] * eps, y + np.sin(psi), psi])
    return np.array([*advect(np.array([x, y], float), psi, t, current["current"] * eps, eddy), psi])


def episode(seed, current):
    """Two transitions under one current: uniform anchor command, then a noisy heading back towards the centre."""
    r = np.random.default_rng(np.random.SeedSequence([20261011, seed]))
    eddy = episode_eddies(seed, current)
    s0 = np.array([*r.uniform(-1, 1, 2), r.uniform(-np.pi, np.pi)])
    eps = float(np.tanh(r.standard_normal()))
    a1 = r.uniform(-1, 1)
    s1 = step(s0, a1, eps, current, eddy, 0.)
    back = np.arctan2(-s1[1], -s1[0]) + np.radians(30) * r.standard_normal()
    a2 = (back + np.pi) % (2 * np.pi) / np.pi - 1
    s2 = step(s1, a2, eps, current, eddy, 1.)
    return np.stack([s0, s1, s2]), np.array([[a1], [a2]]), eps


def _render(state):
    return render(*state)


def collect(out, current, episodes, workers=8):
    """Write ``out/rollouts.npz`` (states, actions, physical = positions, epsilon) and ``out/frames.npy``.

    epsilon is each transition's realized drift with eddies (the move minus the commanded boat length) and the
    held current eps otherwise."""
    from multiprocessing import Pool
    out.mkdir(parents=True, exist_ok=True)
    rows = [episode(i, current) for i in range(episodes)]
    states, commands = np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])
    frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(episodes, 3, PX, PX, 3))
    flat = frames.reshape(-1, PX, PX, 3)
    with Pool(workers) as pool:
        for i, img in enumerate(pool.imap(_render, states.reshape(-1, 3), chunksize=256)):
            flat[i] = img
    frames.flush()
    if current["eddies"]:
        heading = np.pi * commands[..., 0]
        epsilon = states[:, 1:, :2] - states[:, :-1, :2] - np.stack([np.cos(heading), np.sin(heading)], -1)
    else:
        epsilon = np.repeat(np.array([r[2] for r in rows])[:, None, None], 2, 1)
    io.savez(out / "rollouts.npz", states=states, actions=commands.astype(np.float32), physical=states[..., :2],
             epsilon=epsilon)
