"""Stage 4: residual transport in pixels, in frozen MAE-B features and in the state readout (app:pixel-transport).

    python experiments/4_evaluate/pixel_transport.py [--events 16] [--draws 32]      # boat/pixel_transport.json

On the boat under a uniform current, each representation Y of the rendered outcome is transported with its exact
conditional means m(a) = E_eps[Y(a) | s0] (the same current draws for every heading), T(a') = Y(a) + m(a') - m(a), and
scored by the interaction ratio rho = E ||T(a') - Y(a')||^2 / E tr Var(Y(a') | s0) (one is the risk of predicting the
mean). The transported pixels and features are also read out as positions and scored against the true position. A
duration h scales both the commanded move and the current. Uses the fit and readout of the uniform-current boat
(dataset boat_uniform).
"""
from multiprocessing import get_context

import numpy as np
import torch

from cwm import encoders, io, registry
from cwm.model import WorldModel
from cwm.sims import boat as sim

DURATIONS = (1.0, .5, .25, .1, .05)
ALTS = np.linspace(-1, 1, 9)[:-1] + 1 / 8          # eight alternative headings, away from the +-180 seam
S = 0.5                                             # uniform current scale (boat lengths)


def step_h(s0, a, eps, h):
    psi = np.pi * float(a)
    return np.array([s0[0] + h * np.cos(psi) + h * S * eps, s0[1] + h * np.sin(psi), psi])


def render(state):
    return sim.render(*state)


def run(events, draws, device):
    fit = registry.best_fit("boat", "boat_uniform")
    model = WorldModel("mae_cls", registry.OUT / "fits" / fit / "fit.pt",
                       registry.readout("boat_uniform", "mae_cls", "state"), device)
    encode = lambda imgs: encoders.encode(model.encoder, imgs).float().to(device)
    decode = lambda z: model.decode(torch.as_tensor(z, device=device)).cpu().numpy()
    current = dict(current=S, eddies=0, length=10, drift=.3)
    draws_eps = np.tanh(np.random.default_rng(20261104).standard_normal(draws))
    reps, phys = ("pixels", "mae_features", "readout", "state"), ("pixels_then_readout", "features_then_readout",
                                                                   "readout_transport")
    num = {h: dict.fromkeys(reps + phys, 0.) for h in DURATIONS}
    den = {h: dict.fromkeys(reps + phys, 0.) for h in DURATIONS}
    with get_context("fork").Pool(16) as pool:
        for e in range(events):
            states, actions, eps = sim.episode(3 * 10 ** 7 + e, current)
            s0, a = states[0], float(actions[0, 0])
            for h in DURATIONS:
                heads = np.concatenate([[a], ALTS])
                grid = [step_h(s0, b, d, h) for b in heads for d in draws_eps]
                truth = [step_h(s0, b, eps, h) for b in heads]
                imgs = np.stack(pool.map(render, grid + truth, chunksize=16))
                px = imgs.astype(np.float32) / 255
                z = encode(imgs)
                st = np.array([g[:2] for g in grid + truth])
                transported = {}
                for name, y in (("pixels", px.reshape(len(px), -1)), ("mae_features", z.cpu().numpy()),
                                ("readout", decode(z)), ("state", st)):
                    law, obs = y[:len(grid)].reshape(len(heads), draws, -1), y[len(grid):]
                    m = law.mean(1)
                    transported[name] = obs[0] + m[1:] - m[0]
                    num[h][name] += float(((transported[name] - obs[1:]) ** 2).sum())
                    den[h][name] += float(((law - m[:, None]) ** 2).sum(-1).mean(1)[1:].sum())
                state_law = st[:len(grid)].reshape(len(heads), draws, -1)
                state_var = ((state_law - state_law.mean(1, keepdims=True)) ** 2).sum(-1).mean(1)[1:].sum()
                target = st[len(grid) + 1:]
                img = np.clip(np.rint(transported["pixels"].reshape(-1, *px.shape[1:]) * 255), 0, 255).astype(np.uint8)
                reads = dict(pixels_then_readout=decode(encode(img)), features_then_readout=decode(
                    transported["mae_features"]), readout_transport=transported["readout"])
                for name, r in reads.items():
                    num[h][name] += float(((r - target) ** 2).sum())
                    den[h][name] += float(state_var)
            print("event", e + 1, "/", events, flush=True)
    io.write_json(dict(rho={str(h): {r: num[h][r] / den[h][r] for r in reps + phys} for h in DURATIONS}, fit=fit,
                       events=events, draws=draws, alternatives=ALTS.tolist(), durations=list(DURATIONS)),
                  registry.OUT / "boat" / "pixel_transport.json")


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("--events", type=int, default=16)
    p.add_argument("--draws", type=int, default=32)
    a = p.parse_args()
    registry.run(a, [("pixel transport", None)], lambda _: (registry.OUT / "boat" / "pixel_transport.json").exists()
                 or run(a.events, a.draws, a.device))
