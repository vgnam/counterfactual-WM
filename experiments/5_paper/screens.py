"""Simulator-only results (no image, readout or fitted model): theory_checks.pdf, interaction_vs_duration.pdf,
tab:stress-physical, tab:dial, tab:plant-screen and numbers/screens.json.

Inputs under $CWM_OUTPUTS/screens: physical.json, dial.json and pendulum.json (experiments/4_evaluate/screens.py), and
cohorts <name>/{branches.npz, results.json}: hand_{offset,gain}_n<k> score one transition of k native control steps
(0.04 s each); hand_load_dev, hand_damping_n<k>, cup_damping_n<k> and cup_wind are the disturbance mechanisms of
tab:plant-screen, next to the HandReach evaluation population.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import style
from cwm import io, metrics, registry

S = registry.OUT / "screens"
FLOOR = 1e-4


def cohort(root, groups):
    b = np.load(root / "branches.npz")
    names = io.read_json(root / "results.json")["coordinates"]
    return {g: metrics.simulator_only(b["truth"][..., [names.index(c) if isinstance(c, str) else c for c in idx]],
                     b["parent_bootstrap_weights"]) for g, idx in groups.items()}


def number(v, fmt=".1f"):
    t = f"{v:{fmt}}"
    return f"${t}$" if t.startswith("-") else t


def span(records, key, fmt=".1f", scale=100):
    lo, hi = (number(scale * f([r[key] for r in records]), fmt) for f in (min, max))
    return lo if len(records) == 1 else f"{lo}--{hi}"


def physical(screen, dial):
    rec = lambda d, g: next(r for r in screen if r["dataset"] == d and r["group"] == g)
    fingers = [r for r in screen if r["dataset"] == "hand" and r["group"].startswith("single:fingertip")
               and r["oracle_r2"] < .6 and r["copy_r2"] < .6]
    blocks = [(f"single:block_{k}", n) for k, n in (("vx", "v_x"), ("vy", "v_y"), ("omega", "\\omega"))]
    rows = [("HandReach", "wrist angles$^\\dagger$", "direct offset", "additive", [rec("hand", "wrist")]),
            ("HandReach", "fingertips$^\\ddagger$", "forward kinematics", "smooth", fingers),
            ("BlueROV2", "body velocities", "hydrodynamics", "smooth", [rec("bluerov", "velocities")]),
            ("BlueROV2", "$\\sin(\\mathrm{pitch})^\\dagger$", "direct thrust", "additive",
             [rec("bluerov", "single:sin_pitch")]),
            ("BlueROV2", "$\\cos(\\mathrm{pitch})$", "folded coordinate", "fold", [rec("bluerov", "single:cos_pitch")]),
            ("Push-T", "pusher $x,y^\\dagger$", "kinematic", "additive", [rec("pusht", "pusher_position")])]
    rows += [("Push-T", f"block ${n}$", "contact", "non-smooth", [rec("pusht", g)]) for g, n in blocks]
    style.write_table("stress-physical", style.tabular("llllrrrr", [
        "Environment & Coordinates & Mechanism & Theory & Oracle & Copy & Ideal resid. & $\\rho$"],
        [[*r[:4], span(r[4], "oracle_r2"), span(r[4], "copy_r2"), span(r[4], "ideal_r2"), span(r[4], "rho", ".3f", 1)]
         for r in rows], typed=True))
    design = [("hand", "qpos[0]", "HandReach", "wrist WRJ1"), ("hand", "qpos[1]", "HandReach", "wrist WRJ0"),
              ("cup", "qpos[0]", "Ball-in-Cup", "cup $x$"), ("cup", "qpos[1]", "Ball-in-Cup", "cup $z$"),
              *[("fetch", f"native_observation[{i}]", "FetchReach", f"end-effector ${c}$") for i, c in enumerate("xyz")],
              ("racetrack", "heading", "Racetrack", "heading"), ("racetrack", "lane_lateral_offset", "Racetrack", "lane offset"),
              ("bluerov", "sin_pitch", "BlueROV2", "$\\sin$(pitch)"), ("passwater", "glass_x", "PassWater", "glass $x$"),
              ("pusht", "agent_x", "Push-T", "pusher $x$"), ("pusht", "agent_y", "Push-T", "pusher $y$")]
    def ci(r, key):
        lo, hi = r[f"{key}_ci95"]
        return f"{100 * r[f'{key}_r2']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

    style.write_table("physical-design-confirmation", style.tabular("llrr", [
        "Environment & Coordinate & Oracle (no outcome) $R^2$ & Factual-copy $R^2$"],
        [[env, label, ci(rec(d, f"single:{c}"), "oracle"), ci(rec(d, f"single:{c}"), "copy")]
         for d, c, env, label in design]))
    lines = []
    for env in ("hand", "cup"):
        lines += ["\\addlinespace"] if lines else []
        for i, r in enumerate(sorted((r for r in dial if r["dataset"] == env), key=lambda r: r["gain_fraction"])):
            lam = r["gain_fraction"]
            lines.append([style.NAME[env] if i == 0 else "", f"{lam:g}", number(100 * r["oracle_r2"]),
                          number(100 * r["copy_r2"]), number(100 * r["ideal_r2"]), f"{r['rho']:.3f}",
                          f"{2 * lam ** 2 / (3 * ((1 - lam) ** 2 + lam ** 2 / 3)):g}"])
    style.write_table("dial", style.tabular("lrrrrrr", [
        "Environment & $\\lambda$ & Oracle & Copy & Ideal residual & $\\rho$ measured & $\\rho$ predicted"],
        lines, typed=True))

    # Left: rho by how the scored coordinate couples to the disturbance. Right: the gain-fault dial against the
    # equilibrium prediction rho = 2 lambda^2 / [3 m(lambda)], m = (1 - lambda)^2 + lambda^2 / 3.
    style.use(9.5)
    kinds = dict(additive=style.BLUE, smooth=style.GREEN, fold=style.PURPLE, contact="#d1495b")
    bars = ([("HandReach wrist", rec("hand", "wrist"), "additive")]
            + [(f"fingertip {r['group'].split('_', 1)[1].replace('_', ' ')}", r, "smooth") for r in fingers]
            + [("BlueROV2 sin(pitch)", rec("bluerov", "single:sin_pitch"), "additive"),
               ("BlueROV2 body velocities", rec("bluerov", "velocities"), "smooth"),
               ("BlueROV2 cos(pitch)", rec("bluerov", "single:cos_pitch"), "fold"),
               ("Push-T pusher", rec("pusht", "pusher_position"), "additive")]
            + [(f"Push-T block ${n}$", rec("pusht", g), "contact") for g, n in blocks])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.06, 3.1), gridspec_kw=dict(width_ratios=[1.25, 1]))
    y = np.arange(len(bars))[::-1]
    for yi, (_, r, kind) in zip(y, bars):
        a1.barh(yi, max(r["rho"], FLOOR), left=FLOOR, color=kinds[kind], height=.7, zorder=3)
    a1.axvline(1, color=style.BAR, lw=1, ls=(0, (3, 2)), zorder=4)
    a1.set_xscale("log"); a1.set_xlim(FLOOR, 4)
    a1.set_yticks(y, [n for n, _, _ in bars])
    a1.set_xlabel(r"Interaction ratio $\rho$ (exact means)")
    style.clean(a1, dict(axis="x", zorder=0))
    a1.legend(handles=[Patch(color=c, label=k) for k, c in kinds.items()], frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1), ncol=4, handlelength=1, columnspacing=.9, borderaxespad=.2)   # above the bars
    lam = np.linspace(0, 1, 101)
    a2.plot(lam, 2 * lam ** 2 / (3 * ((1 - lam) ** 2 + lam ** 2 / 3)), color=style.BAR, lw=1.4,
            label="Equilibrium prediction", zorder=3)
    for env, color, marker in (("hand", style.ORANGE, "o"), ("cup", style.BLUE, "s")):
        rr = sorted((r for r in dial if r["dataset"] == env), key=lambda r: r["gain_fraction"])
        x, v = np.array([r["gain_fraction"] for r in rr]), np.array([r["rho"] for r in rr])
        lo, hi = np.array([r["rho_ci95"] for r in rr]).T
        a2.errorbar(x, v, yerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)], fmt=marker, color=color, ms=5,
                    capsize=2, label=style.NAME[env], zorder=4)
    a2.axhline(1, color=style.BAR, lw=1, ls=(0, (3, 2)), zorder=2)
    a2.set_xlabel(r"Gain fraction $\lambda$ (offset $\to$ gain fault)"); a2.set_ylabel(r"Interaction ratio $\rho$")
    a2.set_xticks([0, .5, 1]); a2.set_ylim(-.1, 3.2); a2.set_yticks([0, .5, 1, 1.5, 2])   # legend above the points
    style.clean(a2, dict(zorder=0))
    a2.legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=1.5)
    style.save(fig, "residual/theory_checks")


def duration():
    """rho against the duration of the scored transition: exact pendulum laws and native HandReach servos."""
    groups = dict(wrist=[0, 1], fingertips=registry.dataset("hand")["fingertips"]["names"])
    records = [dict(mechanism=m, steps=k, **cohort(S / f"hand_{m}_n{k}", groups))
               for m in ("offset", "gain") for k in (1, 2, 4, 8, 16)]
    style.use(9)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.06, 3.0))
    pendulum = io.read_json(S / "pendulum.json")
    for (name, rows), c in zip(pendulum.items(), [style.BLUE, style.ORANGE, style.GREEN, style.PURPLE]):
        h, rho = np.array([r["h"] for r in rows]), np.array([r["rho"] for r in rows])
        keep = rho > 1e-11
        ax.plot(h[keep], rho[keep], marker="o", ms=3, lw=1.4, color=c, label=name.split()[0])
        if name == "additive force":
            hh = np.array([h[keep][0], h[keep][-1]])
            ax.plot(hh, rho[keep][-1] * (hh / hh[-1]) ** 8, ls="--", lw=1, color=style.GRAY, label=r"$\propto h^8$")
        if name == "damping coefficient":
            ax.plot(h[:6], 1.5 * rho[0] * (h[:6] / h[0]) ** 2, ls=":", lw=1, color=style.GRAY, label=r"$\propto h^2$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-11, 10)
    ax.set_xlabel("Duration $h$ (pendulum units)"); ax.set_ylabel(r"Interaction ratio $\rho$")
    ax.set_title("Exact pendulum", loc="left", pad=3)
    for m, g, c, label in [("offset", "wrist", style.BLUE, "offset fault, wrist"),
                           ("offset", "fingertips", style.GRAY, "offset fault, fingertips"),
                           ("gain", "wrist", style.ORANGE, "gain fault, wrist")]:
        rr = [r for r in records if r["mechanism"] == m]
        h, rho = np.array([r["steps"] for r in rr]) * 0.04, np.array([r[g]["rho"] for r in rr])
        lo, hi = np.array([r[g]["rho_ci95"] for r in rr]).T
        ax2.errorbar(h, rho, yerr=[np.maximum(rho - lo, 0), np.maximum(hi - rho, 0)], marker="o", ms=4, lw=1.6,
                     capsize=2, color=c, label=label)
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_xlabel("Duration (s)")
    ax2.set_xticks([0.04, 0.08, 0.16, 0.32, 0.64], ["0.04", "0.08", "0.16", "0.32", "0.64"]); ax2.minorticks_off()
    ax2.set_title("HandReach servos (MuJoCo)", loc="left", pad=3)
    for a in (ax, ax2):
        style.clean(a, dict(which="both", lw=.6), ticks=False)
        a.legend(frameon=False, handlelength=1.4, borderaxespad=.2, fontsize=8)  # as printed
    fig.tight_layout()
    style.save(fig, "residual/interaction_vs_duration", dpi=200)
    return records


def plant():
    """One configuration switch per mechanism; benchmark actions, queries, resets and coordinates."""
    damping = "joint damping $\\times(1\\pm0.9)$"
    rows = [("hand", "HandReach", "actuator offset (benchmark)", "command", "0.16"),
            ("hand_load_dev", "HandReach", "external load on the palm", "plant, force", "0.16"),
            ("hand_damping_n1", "HandReach", damping, "plant, state", "0.04"),
            ("hand_damping_n4", "HandReach", damping, "plant, state", "0.16"),
            ("cup_damping_n4", "Ball-in-Cup", damping, "plant, state", "0.08"),
            ("cup_damping_n16", "Ball-in-Cup", damping, "plant, state", "0.32"),
            ("cup_wind", "Ball-in-Cup", "wind on the ball", "plant, force", "0.32")]
    records, lines = [], []
    for name, *text in rows:
        root = registry.data("hand", "population") if name == "hand" else S / name
        r = dict(cohort=name, **cohort(root, dict(wrist_0=[0], wrist_1=[1], wrist=[0, 1])))
        per = [r[f"wrist_{i}"] for i in (0, 1)]
        gate = all(.42 <= p["oracle_r2"] <= .58 and p["copy_r2"] < .6 for p in per)
        w = r["wrist"]
        lines.append([*text, *(style.minus(f"{100 * w[k]:.1f}") for k in ("oracle_r2", "copy_r2", "ideal_r2")),
                      f"{w['rho']:.3f}", "pass" if gate else "fail"])
        records.append(r)
    style.write_table("plant-screen", style.tabular("lllrrrrrl", [
        "Environment & Disturbance & Enters & $h$ (s) & Oracle & Copy & Ideal resid. & $\\rho$ & Gates"], lines))
    return records


if __name__ == "__main__":
    style.require("screens/physical.json", "screens/dial.json", "screens/pendulum.json", "data/hand/population")
    physical(io.read_json(S / "physical.json"), io.read_json(S / "dial.json"))
    style.write_numbers("screens", dict(duration=duration(), disturbance=plant()))
