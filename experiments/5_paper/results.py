"""Main results from the stage-4 summaries and qualification gates (no fitting or selection): main_cf.pdf,
scaling.pdf, stress_learned.pdf, tab:main-cf, tab:wm-quality, tab:data-size, tab:plant-learned, tab:dial-learned,
tab:encoder-breadth and numbers/results.json.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from cwm import io, registry
from style import pct, f1, fci

MAIN = ["hand", "cup", "fetch", "passwater", "pusht", "bluerov"]
QUALIFIED = MAIN[:4]
ENCODERS = ["mae_cls", "dinov2s_cls", "dinov2b_cls"]
LIMITS = [819, 1638, 3276, None]  # None: all 6,553 fitting episodes
# BlueROV2 nested collections: (fitting episodes, dataset, limit).
BLUE = [(6553, "bluerov32k", 6553), (13107, "bluerov32k", 13107), (26214, "bluerov32k", None),
        (52428, "bluerov128k", 52428), (104857, "bluerov128k", None)]
LABEL = dict(style.NAME, bluerov="BlueROV2 (8k)", bluerov32k="BlueROV2 (32k)", bluerov128k="BlueROV2 (128k)")
DAGGER = "$^\\dagger$"
ARMS = ("copy", "predictor", "oracle", "feature", "readout", "readout_ensemble", "ideal")


def thousands(n):
    return f"{n:,}".replace(",", "{,}")


def figures(R):
    g = lambda d, e, limit=None: R[(d, e, 1, limit)]["groups"]["primary"]
    color = {e: style.ENCODER_STYLE[e][0] for e in ENCODERS}
    style.use(9.5)

    # Counterfactual accuracy per environment and encoder, same factual data everywhere.
    fig, ax = plt.subplots(figsize=(6.06, 2.45))
    width = .8 / len(ENCODERS)
    for i, d in enumerate(MAIN):
        oracle = []
        for j, e in enumerate(ENCODERS):
            m, x = g(d, e), i + (j - 1) * width
            v, (lo, hi) = pct(m["readout"]), 100 * np.array(m["readout"]["ci95"])
            ax.bar(x, v, width=width - .04, color=color[e], zorder=3)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=style.BAR, capsize=1.5, elinewidth=.8,
                        zorder=4)
            ax.plot([x - width / 2 + .03, x + width / 2 - .03], [pct(m["predictor"])] * 2, color=style.INK, lw=1.6,
                    zorder=5)
            oracle.append(pct(m["oracle"]))
        ax.plot([i - .45, i + .45], [np.mean(oracle)] * 2, color=style.GRAY, lw=1.4, ls=(0, (3, 2)), zorder=6)
    ax.set_xticks(range(len(MAIN)), ["HandReach", "Ball-in-\nCup", "Fetch-\nReach", "Liquid\ntransport",
                                     "Push-T" + DAGGER, "BlueROV2"])
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("CF $R^2$ (%)")
    style.clean(ax, dict(axis="y", zorder=0))
    handles = [Patch(facecolor=color[e], label=f"{style.ENCODER[e]}: Counterfactual world model") for e in ENCODERS] + [
        Line2D([], [], color=style.INK, lw=1.6, label="Trained predictor (same encoder)"),
        Line2D([], [], color=style.GRAY, lw=1.4, ls=(0, (3, 2)), label="Oracle predictor (no outcome)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.0),
               handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, .78))
    style.save(fig, "residual/main_cf")

    # Counterfactual accuracy against the amount of factual data.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.06, 2.55), gridspec_kw=dict(width_ratios=[1, 1.15]))
    marks = dict(hand="o", cup="s", fetch="^", passwater="D")
    sizes, oracles = [819, 1638, 3276, 6553], []
    for d, marker in marks.items():
        gs = [g(d, "mae_cls", n) for n in LIMITS]
        a1.plot(sizes, [pct(m["readout"]) for m in gs], color=style.ORANGE, marker=marker, ms=4.5, lw=1.6, zorder=4)
        a1.plot(sizes, [pct(m["predictor"]) for m in gs], color=style.GREEN, marker=marker, ms=4.5, lw=1.3, ls="--",
                zorder=3)
        oracles.append(pct(gs[-1]["oracle"]))
    a1.axhspan(min(oracles), max(oracles), color=style.GRAY, alpha=.25, lw=0, zorder=1)
    a1.set_xscale("log", base=2); a1.set_xticks(sizes, ["819", "1.6k", "3.3k", "6.6k"])
    a1.set_xlabel("Factual fitting episodes"); a1.set_ylabel("CF $R^2$ (%)"); a1.set_ylim(0, 100)
    a1.set_title("MAE-B, four environments", loc="left", pad=3)
    style.clean(a1, dict(axis="y", zorder=0))
    for e in ENCODERS:
        gs = [g(d, e, limit) for _, d, limit in BLUE]
        xs = [n for n, _, _ in BLUE]
        a2.plot(xs, [pct(m["readout"]) for m in gs], color=color[e], marker=style.ENCODER_STYLE[e][1], ms=4.5, lw=1.6,
                zorder=4)
        a2.plot(xs, [pct(m["predictor"]) for m in gs], color=style.GREEN, marker=style.ENCODER_STYLE[e][1], ms=4.5,
                lw=1.3, ls="--", zorder=3)
    a2.axhline(pct(gs[-1]["oracle"]), color=style.GRAY, lw=1.4, ls=(0, (3, 2)), zorder=2)
    a2.set_xscale("log", base=2); a2.set_xticks(xs, ["6.6k", "13k", "26k", "52k", "105k"])
    a2.set_xlabel("Factual fitting episodes"); a2.set_ylim(0, 100)
    a2.set_title("BlueROV2, three encoders", loc="left", pad=3)
    style.clean(a2, dict(axis="y", zorder=0))
    handles = ([Line2D([], [], color=style.ORANGE, lw=1.6, label="Counterfactual world model"),
                Line2D([], [], color=style.GREEN, lw=1.3, ls="--", label="Trained predictor"),
                Patch(facecolor=style.GRAY, alpha=.5, label="Oracle predictor (no outcome)")]
               + [Line2D([], [], color=style.INK, marker=m, ls="none", ms=4.5, label=style.NAME[d])
                  for d, m in marks.items()]
               + [Line2D([], [], color=color[e], marker=style.ENCODER_STYLE[e][1], lw=1.6, ms=4.5,
                         label=style.ENCODER[e]) for e in ENCODERS])
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1),
               handlelength=1.6, columnspacing=1.2)   # above the panels, no wider than them
    fig.tight_layout(w_pad=1.2)
    style.save(fig, "residual/scaling")

    # The learned recipe under an external load on the plant and along the gain-fault dial (MAE-B bars, DINOv2-S ticks).
    conditions = [("Actuator offset\n($\\lambda=0$)", "hand"), ("External load\non the plant", "hand_load"),
                  ("Gain dial\n$\\lambda=0.5$", "hand_affine50"), ("Gain fault\n$\\lambda=1$", "hand_affine100")]
    arms = [("predictor", "Trained predictor"), ("oracle", "Oracle predictor (no outcome)"),
            ("feature", "Counterfactual world model, feature transport"),
            ("readout", "Counterfactual world model, readout transport")]
    fig, ax = plt.subplots(figsize=(6.06, 2.45))
    width = .2
    for i, (_, d) in enumerate(conditions):
        for j, (key, _) in enumerate(arms):
            m, x = g(d, "mae_cls")[key], i + (j - 1.5) * width
            v = pct(m)
            ax.bar(x, v, width=width - .03, color=style.ARM_COLOR[key], zorder=3)
            if "ci95" in m:
                lo, hi = 100 * np.array(m["ci95"])
                ax.errorbar(x, v, yerr=[[max(0, v - lo)], [max(0, hi - v)]], fmt="none", ecolor=style.BAR, capsize=1.5,
                            elinewidth=.8, zorder=4)
            if key != "oracle":
                dv = pct(g(d, "dinov2s_cls")[key])
                ax.plot([x - width / 2 + .03, x + width / 2 - .03], [dv, dv], color=style.INK, lw=1.6, zorder=5)
    ax.axhline(0, color=style.BAR, lw=.8, zorder=2)
    ax.set_xticks(range(len(conditions)), [n for n, _ in conditions])
    ax.set_ylim(-25, 100); ax.set_yticks([-25, 0, 25, 50, 75, 100]); ax.set_ylabel("CF $R^2$ (%)")
    style.clean(ax, dict(axis="y", zorder=0))
    handles = [Patch(facecolor=style.ARM_COLOR[k], label=n) for k, n in arms] + [
        Line2D([], [], color=style.INK, lw=1.6, label="DINOv2-S")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.0),
               handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, .8))
    style.save(fig, "residual/stress_learned")


def tables(R, original):
    rec = lambda d, e, limit=None: R[(d, e, 1, limit)]
    g = lambda d, e, limit=None: rec(d, e, limit)["groups"]["primary"]
    label = lambda d: LABEL[d] + (DAGGER if d == "pusht" else "")

    def by_encoder(encoders, row):
        out = []
        for e in encoders:
            out += ["\\addlinespace"] if out else []
            out += row(e)
        return out

    cells = MAIN + ["bluerov32k", "bluerov128k"]
    style.write_table("main-cf", style.tabular("llrrrllr", [
        "& & & & Oracle & \\multicolumn{3}{c}{Counterfactual world model} \\\\ \\cmidrule(lr){6-8}",
        "Encoder & Environment & Copy & Predictor & (no outcome) & Feature & Readout & Readout, ens."],
        by_encoder(ENCODERS, lambda e: [
            [style.ENCODER[e], label(d), *(f1(g(d, e)[k]) for k in ("copy", "predictor", "oracle")),
             fci(g(d, e)["feature"]), fci(g(d, e)["readout"]), f1(g(d, e)["readout_ensemble"])] for d in cells])))

    rows = []
    for d in MAIN:
        o, n = original[(d, "mae_cls", 1, None)], rec(d, "mae_cls")
        gain = 1 - np.mean(n["held_mse"]) / np.mean(o["held_mse"]) if o["held_mse"][0] else None
        rows.append([label(d)]
                    + [f1(r["groups"]["primary"][k]) for k in ("predictor", "feature", "readout") for r in (o, n)]
                    + [f"{100 * gain:.1f}" if gain is not None else "--"])
    style.write_table("wm-quality", style.tabular("lrrrrrrr", [
        "& \\multicolumn{2}{c}{Predictor} & \\multicolumn{2}{c}{CF WM, feature} & "
        "\\multicolumn{2}{c}{CF WM, readout} & Factual \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
        "Environment & orig. & sel. & orig. & sel. & orig. & sel. & MSE gain"], rows))

    sizes = " & ".join(thousands(n) for n in (819, 1638, 3276, 6553))
    style.write_table("data-size", style.tabular("lrrrrrrrr", [
        "& \\multicolumn{4}{c}{CF WM, readout} & \\multicolumn{4}{c}{Trained predictor} \\\\ "
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}", f"Fitting episodes & {sizes} & {sizes}"],
        [[LABEL[d]] + [f1(g(d, "mae_cls", n)[k]) for k in ("readout", "predictor") for n in LIMITS]
         for d in QUALIFIED]),
        style.tabular("ll" + "r" * len(BLUE), [
            "\\multicolumn{2}{l}{BlueROV2 fitting episodes} & " + " & ".join(thousands(n) for n, _, _ in BLUE)],
            sum(([[style.ENCODER[e], "CF WM, readout"] + [f1(g(d, e, n)["readout"]) for _, d, n in BLUE],
                  ["", "Trained predictor"] + [f1(g(d, e, n)["predictor"]) for _, d, n in BLUE]]
                 for e in ENCODERS), [])))

    def learned(name, spec, column, conditions, arms):
        style.write_table(name, style.tabular(spec, [
            f"Encoder & {column} & $\\varepsilon$ rec. & Oracle & {'Copy & ' if 'copy' in arms else ''}Predictor & "
            "CF WM, feature & CF WM, readout & Ideal resid."],
            by_encoder(["mae_cls", "dinov2s_cls"], lambda e: [
                [style.ENCODER[e], text, f"{100 * rec(d, e)['epsilon_recovery']:.1f}",
                 *(f1(g(d, e)[k]) for k in arms), fci(g(d, e)["feature"]), fci(g(d, e)["readout"]),
                 f1(g(d, e)["ideal"])]
                for text, d in conditions])))

    learned("plant-learned", "llrrrrllr", "Disturbance", [("actuator offset", "hand"), ("external load", "hand_load")],
            ("oracle", "copy", "predictor"))
    learned("dial-learned", "lrrrrllr", "$\\lambda$",
            [("0", "hand"), ("0.5", "hand_affine50"), ("1", "hand_affine100")], ("oracle", "predictor"))

    style.write_table("encoder-breadth", style.tabular("llrrrllr", [
        "& & & & & \\multicolumn{3}{c}{Counterfactual world model} \\\\ \\cmidrule(lr){6-8}",
        "Encoder & Environment & $\\varepsilon$ rec. & Copy & Predictor & Feature & Readout & Readout, ens."],
        by_encoder(["dinov3b_global", "siglipb_global", "clipb_global", "eva02b_global"], lambda e: [
            [style.ENCODER[e], LABEL[d] + ("" if rec(d, e)["qualified"] and d != "pusht" else DAGGER),
             f"{100 * rec(d, e)['epsilon_recovery']:.1f}", f1(g(d, e)["copy"]), f1(g(d, e)["predictor"]),
             fci(g(d, e)["feature"]), fci(g(d, e)["readout"]), f1(g(d, e)["readout_ensemble"])] for d in MAIN])))


def gates(dataset, encoder):
    """Lowest recovery and highest 95% upper bounds over the coordinates (paper App. B.3), in percent."""
    q = io.read_json(registry.OUT / "qualification" / dataset / f"{encoder}.json")
    c, eps = q["coordinates"], q["epsilon"]
    p = lambda v: round(100 * v, 1)
    return dict(state_held=p(min(x["held_r2"] for x in c)), state_population=p(min(x["population_r2"] for x in c)),
                epsilon_held=p(min(eps["held_r2"])), epsilon_population=p(eps["population_r2"]),
                epsilon_population_ci95=[p(v) for v in eps["population_ci95"]],
                oracle_upper=p(max(x["oracle_ci95"][1] for x in c)),
                copy_upper=p(max(max(x["true_copy_ci95"][1], x["image_copy_ci95"][1]) for x in c)),
                qualified=q["qualified"])


def numbers(R, original):
    g = lambda d, e, limit=None: R[(d, e, 1, limit)]["groups"]["primary"]
    r1 = lambda m: round(pct(m), 1)
    pool = [g(d, e) for d in QUALIFIED for e in ENCODERS]
    return dict(
        # Ranges over HandReach, Ball-in-Cup, FetchReach and liquid transport with the three encoders.
        main={k: [round(100 * f(m[k]["r2"] for m in pool), 1) for f in (min, max)] for k in ARMS + ("shuffled",)},
        original_vs_final={d: {k: [r1(original[(d, "mae_cls", 1, None)]["groups"]["primary"][k]),
                                   r1(g(d, "mae_cls")[k])] for k in ("feature", "readout")} for d in MAIN},
        cells={f"{d}_{e}": {k: r1(g(d, e)[k]) for k in ARMS}
               for e in ENCODERS for d in MAIN + ["bluerov32k", "bluerov128k"]},
        dinov2b_gates={d: gates(d, "dinov2b_cls") for d in MAIN},
        bluerov_gates={e: gates("bluerov", e) for e in ENCODERS},
        bluerov_scaling={e: {n: [r1(g(d, e, limit)[k]) for k in ("readout", "predictor")] for n, d, limit in BLUE}
                         for e in ENCODERS},
        fingertips_mae={k: r1(R[("hand", "mae_cls", 1, None)]["groups"]["fingertips"][k])
                        for k in ("copy", "predictor", "oracle", "feature", "readout", "ideal")})


if __name__ == "__main__":
    tags = ("final", "dinob", "limits", "blue32k", "blue128k", "dial", "load", "enc4")
    style.require(*(f"summaries/{t}.json" for t in tags + ("original",)), "qualification")
    R, original = style.summaries(*tags), style.summaries("original")
    figures(R)
    tables(R, original)
    style.write_numbers("results", numbers(R, original))
