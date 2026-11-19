"""Stage 4: simulator-only statistics, no image, readout or fitted model (fig:theory-checks, tab:stress-physical, tab:dial).

    python experiments/4_evaluate/screens.py physical   # screens/physical.json, every coordinate of the 7 benchmarks
    python experiments/4_evaluate/screens.py dial       # screens/dial.json, HandReach and Ball-in-Cup gain-fault dial
    python experiments/4_evaluate/screens.py pendulum   # screens/pendulum.json, the relative-rate check

Each record is cwm.metrics.simulator_only of the population's outcomes: the oracle without outcome, outcome copying,
readout transport with exact means and the interaction ratio rho, with whole-parent intervals.
"""

import numpy as np

from cwm import io, metrics, registry

BENCHMARKS = ["hand", "cup", "fetch", "racetrack", "bluerov", "passwater", "pusht"]


def physical():
    records = []
    for name in BENCHMARKS:
        root = registry.data(name, "population")
        b, names = np.load(root / "branches.npz"), io.read_json(root / "results.json")["coordinates"]
        design = registry.simulator(name)["benchmark_design"]
        groups = dict(design["coordinate_groups"], **{f"single:{c}": [i] for i, c in enumerate(names)})
        for group, idx in groups.items():
            y = b["truth"][..., idx]
            r = dict(dataset=name, group=group, coordinates=[names[i] for i in idx],
                     primary=group == design["primary_group"])
            if np.var(y[:, :, 1:]) < 1e-14:
                records.append(dict(r, status="constant coordinate"))
                continue
            try:
                records.append(dict(r, **metrics.simulator_only(y, b["parent_bootstrap_weights"])))
            except ValueError as error:
                records.append(dict(r, status=str(error)))
    return records


def dial():
    records = []
    for env in ("hand", "cup"):
        for lam, root in ((0., registry.data(env, "population")),
                          (.5, registry.OUT / "screens" / f"dial_{env}_affine50"),
                          (1., registry.OUT / "screens" / f"dial_{env}_affine100")):
            b = np.load(root / "branches.npz")
            y = b["truth"][..., [0, 1]]
            records.append(dict(dataset=env, gain_fraction=lam, population=list(y.shape[:3]),
                                **metrics.simulator_only(y, b["parent_bootstrap_weights"])))
    return records


def pendulum():
    """theta'' = -sin(theta) - 0.2 c theta' + u with u = a + e (additive force), a (1 + e) (gain fault),
    1.2 tanh((a + e) / 1.2) (saturating actuator), or u = a and damping c = 1 + 1.5 e; rho against duration h."""
    rng = np.random.default_rng(20261006)
    p, e = 400, 256
    th0, om0 = rng.uniform(-1.5, 1.5, p), rng.uniform(-1, 1, p)
    a, ap = rng.uniform(-1, 1, p), rng.uniform(-1, 1, p)
    eps = rng.uniform(-0.6, 0.6, e)
    laws = {"additive force": lambda a, e: (a + e, 1.), "gain fault": lambda a, e: (a * (1 + e), 1.),
            "saturating actuator": lambda a, e: (1.2 * np.tanh((a + e) / 1.2), 1.),
            "damping coefficient": lambda a, e: (a + 0 * e, 1 + 1.5 * e)}

    def rollout(uc, h, n=200):
        u, c = uc
        th, om = np.broadcast_to(th0[:, None], u.shape).copy(), np.broadcast_to(om0[:, None], u.shape).copy()
        dt = h / n
        f = lambda th, om: (om, -np.sin(th) - 0.2 * c * om + u)
        for _ in range(n):
            k1 = f(th, om); k2 = f(th + dt / 2 * k1[0], om + dt / 2 * k1[1])
            k3 = f(th + dt / 2 * k2[0], om + dt / 2 * k2[1]); k4 = f(th + dt * k3[0], om + dt * k3[1])
            th = th + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            om = om + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        return th
    out = {}
    for name, law in laws.items():
        out[name] = []
        for h in np.geomspace(0.02, 2.0, 11):
            y, yp = rollout(law(a[:, None], eps[None]), h), rollout(law(ap[:, None], eps[None]), h)
            out[name].append(dict(h=float(h), rho=float(np.var(yp - y, axis=1).mean() / np.var(yp, axis=1).mean())))
    return out


if __name__ == "__main__":
    p = registry.parser(__doc__)
    p.add_argument("screen", choices=["physical", "dial", "pendulum"])
    a = p.parse_args()
    registry.run(a, [(a.screen, a.screen)], lambda s: io.write_json(
        dict(physical=physical, dial=dial, pendulum=pendulum)[s](), registry.OUT / "screens" / f"{s}.json"))
