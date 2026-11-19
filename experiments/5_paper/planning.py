"""Closed-loop planning results: closed_loop.pdf, closed_loop_tolerance.pdf, closed_loop_why.pdf, oneshot.pdf,
oneshot_tolerance.pdf, tab:retry, tab:closed-loop, tab:oneshot and numbers/planning.json.

Inputs: $CWM_OUTPUTS/planning/{replan,oneshot}/design.json and one directory per run, <dataset>_<encoder>_s<seed>
for the learned arms (one per predictor seed) or <dataset>_privileged_e<first episode> for the one-shot oracle
planners, each with episodes.jsonl (one record per episode and arm). Success: standardized distance of the true
coordinates to the goal below the design tolerance. Intervals are 95% episode bootstraps, paired across arms.
"""
import json
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from cwm import io, registry

P = registry.OUT / "planning"
DRAWS = 2000
CELLS = ["hand", "cup", "fetch", "bluerov"]
RETRY = CELLS + ["passwater"]  # liquid transport runs the retry task only: its native episode is too short to replan
ENCS = ["mae_cls", "dinov2s_cls"]
ARMS = [("trained_predictor", "Trained predictor", style.GREEN),
        ("counterfactual", "Counterfactual world model (readout)", style.ORANGE)]
# Where the residual comes from, relative to the decision it corrects.
SETTINGS = [("retry", "fresh", "Same event, retried", "#4a3aa7", "o"),
            ("retry", "none", "Same event, no disturbance", "#4a3aa7", "o"),
            ("replan", "persistent", "Next transition, persistent fault", style.BLUE, "s"),
            ("replan", "fresh", "Next transition, fresh disturbance", "#eda100", "^"),
            ("replan", "none", "Next transition, no disturbance", style.GRAY, "D")]
RETRY_COLUMNS = [("Disturbance, 2nd attempt", "fresh", 1), ("Disturbance, 3rd attempt", "fresh", 2),
                 ("No disturbance, 3rd attempt", "none", 2)]


def read(path, learned=True):
    """Records of a planning run. A learned run must have finished: its run.json is written last."""
    if learned and not (path.parent / "run.json").exists():
        sys.exit(f"unfinished planning run {path.parent}: run experiments/4_evaluate/planning.py first")
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def span(values, digits=0):
    return [round(min(values), digits), round(max(values), digits)]


def signed(v):
    t = f"{v:+.0f}"
    return "0" if t in ("+0", "-0") else style.minus(t)


def delta(d):
    return f"{signed(d['points'])} {{\\scriptsize[{signed(d['ci95'][0])},{signed(d['ci95'][1])}]}}"


def interval(b):
    return [100 * float(np.percentile(b, 2.5)), 100 * float(np.percentile(b, 97.5))]


def comparison(columns, cells, get):
    """Pred., CF and paired difference per column, MAE-B rows then DINOv2-S rows."""
    head = [" & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{name}}}" for name in columns) + " \\\\",
            "".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(columns))),
            "Encoder & Environment & " + " & ".join(["Pred.", "CF", "$\\Delta$"] * len(columns))]
    rows = []
    for enc in ENCS:
        rows += ["\\addlinespace"] if rows else []
        for i, cell in enumerate(cells):
            rows.append([style.ENCODER[enc] if i == 0 else "", style.NAME[cell]] + sum(
                ([f"{r['trained_predictor']['success']:.0f}", f"{r['counterfactual']['success']:.0f}",
                  delta(r["difference"])] for r in get(cell, enc)), []))
    return style.tabular("ll" + "rrr" * len(columns), head, rows)


def replan():
    """Three replanning steps (persistent fault, fresh disturbance, none) and same-event retries."""
    design = io.read_json(P / "replan" / "design.json")
    tau, rng = design["success_tolerance"], np.random.default_rng(0)
    seeds = design["predictor_seeds"]
    runs = {(c, e): [r for s in seeds for r in read(P / "replan" / f"{c}_{e}_s{s}" / "episodes.jsonl")]
            for c in RETRY for e in ENCS}
    sigma = {(c, e): np.array(io.read_json(P / "replan" / f"{c}_{e}_s{seeds[-1]}" / "run.json")["sigma"])
             for c in RETRY for e in ENCS}

    def boot(x):
        return interval(x[rng.integers(0, len(x), (DRAWS, len(x)))].mean(1))

    def paired(rows, task, condition, step=-1):
        by = {}
        for r in rows:
            if r["task"] == task and r["condition"] == condition:
                by.setdefault(r["episode"], {})[r["arm"]] = r
        eps = sorted(e for e, v in by.items() if len(v) == 2)
        if not eps:
            return None
        s = {a: np.array([by[e][a]["distances"][step] < tau for e in eps], float) for a, _, _ in ARMS}
        out = {a: dict(success=100 * s[a].mean(), ci95=boot(s[a])) for a, _, _ in ARMS}
        diff = s["counterfactual"] - s["trained_predictor"]
        out["difference"] = dict(points=100 * diff.mean(), ci95=boot(diff))
        out["by_step"] = {a: [100 * float(np.mean([by[e][a]["distances"][k] < tau for e in eps]))
                              for k in range(len(by[eps[0]][a]["distances"]))] for a, _, _ in ARMS}
        out["pairs"] = {e: by[e] for e in eps}
        return out

    def mechanism(rows, task, condition, sigma):
        """Executed commands of the counterfactual arm: error of the trained prediction against the residual added."""
        first = 1 if task == "retry" else 0
        per = [((np.array(r["outcomes"]) - np.array(r["trained_predictions"]))[first:] / sigma,
                np.array(r["residuals"])[first:] / sigma) for r in rows
               if r["task"] == task and r["condition"] == condition and r["arm"] == "counterfactual"]
        if not per:
            return None
        E, X = np.stack([p[0] for p in per]), np.stack([p[1] for p in per])
        removed = lambda i: 1 - ((E[i] - X[i]) ** 2).sum() / (E[i] ** 2).sum()
        b = np.array([removed(i) for i in rng.integers(0, len(per), (DRAWS, len(per)))])
        one = X.shape[-1] == 1  # one scored coordinate: keep the points for the scatter panels
        return dict(error_removed=float(removed(np.arange(len(per)))),
                    ci95=[float(np.percentile(b, q)) for q in (2.5, 97.5)],
                    residual=X.reshape(-1) if one else None, error=E.reshape(-1) if one else None)

    summary = {}
    for c in RETRY:
        for e in ENCS:
            rows = runs[(c, e)]
            v = summary[(c, e)] = dict(
                replan={k: paired(rows, "replan", k) for k in design["conditions"]},
                retry={k: paired(rows, "retry", k) for k in design["retry_conditions"]},
                mechanism={f"{t}|{k}": mechanism(rows, t, k, sigma[(c, e)]) for t, k, *_ in SETTINGS})
            persistent = v["replan"]["persistent"]
            if persistent is None:
                continue
            by = persistent["pairs"]
            eps = sorted(by)
            fault = np.abs(np.tanh([by[x]["trained_predictor"]["fault_driver"] for x in eps]))
            edges = np.quantile(fault, [0, 1 / 3, 2 / 3, 1])
            persistent["by_fault_tercile"] = [
                {a: 100 * float(np.mean([by[x][a]["final_distance"] < tau
                                         for x, f in zip(eps, fault) if lo <= f <= hi])) for a, _, _ in ARMS}
                for lo, hi in zip(edges[:-1], edges[1:])]
    retry = {(c, e, k, step): paired(runs[(c, e)], "retry", k, step)
             for c in RETRY for e in ENCS for _, k, step in RETRY_COLUMNS}

    style.write_table("retry", comparison([n for n, _, _ in RETRY_COLUMNS], RETRY,
                                          lambda c, e: [retry[(c, e, k, s)] for _, k, s in RETRY_COLUMNS]))
    style.write_table("closed-loop", comparison(
        ["Persistent fault", "Fresh disturbance", "No disturbance"], CELLS,
        lambda c, e: [summary[(c, e)]["replan"][k] for k in ("persistent", "fresh", "none")]))

    # Why: (a-c) BlueROV2, MAE-B, residual added against the error of the trained prediction for the executed command;
    # (d) success gain against the error removed, every environment, encoder and setting.
    style.use(9)
    fig = plt.figure(figsize=(6.06, 4.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, .85])
    axes = [fig.add_subplot(gs[0, j]) for j in range(3)] + [fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[1, 2])]
    short = {"retry|fresh": "Same event,\nretried", "replan|persistent": "Next transition,\npersistent fault",
             "replan|fresh": "Next transition,\nfresh disturbance"}
    lim = 2.2
    for j, key in enumerate(short):
        ax, m = axes[j], summary[("bluerov", "mae_cls")]["mechanism"][key]
        color = next(s[3] for s in SETTINGS if f"{s[0]}|{s[1]}" == key)
        ax.plot([-lim, lim], [-lim, lim], color=style.RULE, lw=1, zorder=1)
        ax.axhline(0, color=style.GRID, lw=.8, zorder=0); ax.axvline(0, color=style.GRID, lw=.8, zorder=0)
        ax.scatter(m["residual"], m["error"], s=5, color=color, alpha=.35, linewidths=0, zorder=2)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([-2, -1, 0, 1, 2])
        style.clean(ax)
        ax.set_title(f'({"abc"[j]}) {short[key]}', loc="left", pad=3)
        ax.text(.97, .03, f"{100 * m['error_removed']:.0f}% removed".replace("-", "−"), transform=ax.transAxes,
                ha="right", va="bottom", color=style.BAR, fontsize=8.5, zorder=5,
                bbox=dict(boxstyle="round,pad=.15", facecolor="white", edgecolor="none", alpha=.85))
        ax.set_xlabel("Residual added (std.)")
    axes[0].set_ylabel("Prediction error (std.)")
    ax = axes[3]
    for t, k, name, color, marker in SETTINGS:
        pts = [(100 * summary[(c, e)]["mechanism"][f"{t}|{k}"]["error_removed"],
                (summary[(c, e)][t][k] if t == "replan" else retry[(c, e, k, 2)])["difference"]["points"])
               for c in RETRY for e in ENCS if summary[(c, e)]["mechanism"][f"{t}|{k}"] is not None]
        hollow = (t, k) == ("retry", "none")
        ax.scatter(*zip(*pts), s=34, marker=marker, facecolor="white" if hollow else color,
                   edgecolor=color if hollow else "white", linewidths=1.3 if hollow else .8, zorder=3, label=name)
    ax.axhline(0, color=style.RULE, lw=1, zorder=1); ax.axvline(0, color=style.RULE, lw=1, zorder=1)
    style.clean(ax, dict(zorder=0))
    ax.set_xlabel("Prediction error removed (%)"); ax.set_ylabel("Success gain (points)")
    ax.set_title("(d) All environments, encoders and settings", loc="left", pad=3)
    axes[4].axis("off")
    axes[4].legend(*ax.get_legend_handles_labels(), loc="center left", frameon=False, handletextpad=.3,
                   labelspacing=.9, borderaxespad=0)
    fig.tight_layout(h_pad=1.0, w_pad=.8)
    style.save(fig, "closed_loop/closed_loop_why")

    # Persistent-fault replanning by fault tercile, 2 x 2.
    encoder_lines = [("mae_cls", "-", "o"), ("dinov2s_cls", "--", "s")]
    fig, axes = plt.subplots(2, 2, figsize=(6.06, 4.9), sharey=True)
    for ax, c in zip(axes.flat, CELLS):
        for e, ls, marker in encoder_lines:
            terciles = summary[(c, e)]["replan"]["persistent"]["by_fault_tercile"]
            for a, _, color in ARMS:
                ax.plot([1, 2, 3], [x[a] for x in terciles], color=color, ls=ls, lw=1.8, marker=marker, ms=5.5,
                        mec="white", mew=1, zorder=3)
        ax.axhline(summary[(c, "mae_cls")]["replan"]["none"]["trained_predictor"]["success"], color=style.GRAY,
                   lw=1.1, ls=":")
        ax.set_xticks([1, 2, 3], ["small", "medium", "large"]); ax.set_xlim(.7, 3.3); ax.set_ylim(0, 75)
        style.clean(ax, dict(axis="y", zorder=0))
        ax.set_title(style.NAME[c], loc="left", pad=3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Success (%)")
    for ax in axes[1]:
        ax.set_xlabel("Fault size (tercile)")
    handles = ([Line2D([], [], color=c, lw=1.8, label=n) for _, n, c in ARMS]
               + [Line2D([], [], color=style.BAR, lw=1.8, ls=ls, marker=m, ms=5.5, mec="white", label=style.ENCODER[e])
                  for e, ls, m in encoder_lines]
               + [Line2D([], [], color=style.GRAY, lw=1.1, ls=":", label="Trained predictor, no disturbance")])
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.07), columnspacing=1.0)
    fig.tight_layout(h_pad=1.0)
    style.save(fig, "closed_loop/closed_loop")

    # Replanning success against the tolerance, one row per environment (persistent, fresh).
    taus = np.linspace(0.05, 1.0, 20)
    fig, axes = plt.subplots(len(CELLS), 2, figsize=(6.06, 1.75 * len(CELLS) + .4), sharey=True, sharex=True)
    for col, (k, name) in enumerate([("persistent", "persistent fault"), ("fresh", "fresh disturbance")]):
        for row, c in enumerate(CELLS):
            ax = axes[row, col]
            for e, ls, _ in encoder_lines:
                for a, _, color in ARMS:
                    d = np.array([r["final_distance"] for r in runs[(c, e)]
                                  if r["task"] == "replan" and r["condition"] == k and r["arm"] == a])
                    ax.plot(taus, [100 * float((d < t).mean()) for t in taus], color=color, ls=ls, lw=1.8)
            ax.axvline(tau, color=style.GRAY, lw=1, ls=":")
            ax.set_ylim(0, 102)
            style.clean(ax, dict())
            ax.set_title(f"{style.NAME[c]}, {name}", loc="left", pad=3)
            if row == len(CELLS) - 1:
                ax.set_xlabel("Tolerance (std.)")
        for row in range(len(CELLS)):
            axes[row, 0].set_ylabel("Success (%)")
    handles = [Line2D([], [], color=c, lw=1.8, label=n) for _, n, c in ARMS] + [
        Line2D([], [], color=style.BAR, lw=1.8, ls=ls, label=style.ENCODER[e]) for e, ls, _ in encoder_lines]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout(h_pad=.8)
    style.save(fig, "closed_loop/closed_loop_tolerance")

    K, KR = [(c, e) for c in CELLS for e in ENCS], [(c, e) for c in RETRY for e in ENCS]
    rep = lambda k, arm: [summary[x]["replan"][k][arm] for x in K]
    ret = lambda step, k, f: [f(retry[(*x, k, step)]) for x in KR]
    return dict(
        replan_persistent_trained=span([r["success"] for r in rep("persistent", "trained_predictor")]),
        replan_persistent_cf=span([r["success"] for r in rep("persistent", "counterfactual")]),
        replan_persistent_gain=span([r["points"] for r in rep("persistent", "difference")]),
        replan_persistent_gain_lower=min(r["ci95"][0] for r in rep("persistent", "difference")),
        replan_fresh_gain=span([r["points"] for r in rep("fresh", "difference")]),
        replan_none_gain=span([r["points"] for r in rep("none", "difference")]),
        replan_none_trained=span([r["success"] for r in rep("none", "trained_predictor")]),
        largest_tercile_trained=span([r[-1]["trained_predictor"] for r in rep("persistent", "by_fault_tercile")]),
        smallest_tercile_trained=span([r[0]["trained_predictor"] for r in rep("persistent", "by_fault_tercile")]),
        retry_first=span([summary[x]["retry"]["fresh"]["by_step"]["trained_predictor"][0] for x in KR]),
        retry_first_mae={c: round(summary[(c, "mae_cls")]["retry"]["fresh"]["by_step"]["trained_predictor"][0])
                         for c in RETRY},
        retry3_trained=span(ret(2, "fresh", lambda r: r["trained_predictor"]["success"])),
        retry3_cf=span(ret(2, "fresh", lambda r: r["counterfactual"]["success"])),
        retry3_gain=span(ret(2, "fresh", lambda r: r["difference"]["points"])),
        retry3_gain_lower=min(ret(2, "fresh", lambda r: r["difference"]["ci95"][0])),
        retry2_cf=span(ret(1, "fresh", lambda r: r["counterfactual"]["success"])),
        retry_none3_gain=span(ret(2, "none", lambda r: r["difference"]["points"])),
        removed={f"{t}|{k}": span([100 * summary[x]["mechanism"][f"{t}|{k}"]["error_removed"]
                                   for x in (KR if t == "retry" else K)]) for t, k, *_ in SETTINGS},
        bluerov_removed={k: round(100 * summary[("bluerov", "mae_cls")]["mechanism"][k]["error_removed"])
                         for k in short})


def oneshot():
    """One-shot hindsight planning: four planners choose the command that would have reached the goal in an event
    they observed once; the oracle planners use the true simulator, without (no outcome) or with the disturbance."""
    design = io.read_json(P / "oneshot" / "design.json")
    tau, rng = design["success_tolerance"], np.random.default_rng(0)
    planners = [("trained_predictor", "Trained predictor", style.GREEN),
                ("oracle_no_outcome", "Oracle planner (no outcome)", style.GRAY),
                ("counterfactual", "Counterfactual world model (readout)", style.ORANGE)]
    arms = ["trained_predictor", "counterfactual", "oracle_no_outcome", "oracle_true_disturbance"]

    def episodes(cell, enc):
        """episode -> {arm: record}; learned arms of this encoder, oracle planners shared across encoders."""
        by = {}
        for s in design["predictor_seeds"]:
            for r in read(P / "oneshot" / f"{cell}_{enc}_s{s}" / "episodes.jsonl"):
                by.setdefault(r["episode"], {})[r["arm"]] = r
        for d in sorted((P / "oneshot").glob(f"{cell}_privileged_e*")):
            for r in read(d / "episodes.jsonl", learned=False):
                if r["episode"] in by:
                    by[r["episode"]][r["arm"]] = r
        for e, v in by.items():
            assert len({tuple(np.round(x["goal"], 9)) for x in v.values()}) == 1, f"{cell} episode {e}: events differ"
        return by

    def summarize(by, arms):
        eps = sorted(e for e, v in by.items() if all(a in v for a in arms))
        d = {a: np.array([by[e][a]["final_distance"] for e in eps]) for a in arms}
        s = {a: (d[a] < tau).astype(float) for a in arms}
        idx = rng.integers(0, len(eps), (DRAWS, len(eps)))
        out = dict(episodes=len(eps))
        for a in arms:
            out[a] = dict(success=100 * s[a].mean(), ci95=interval(s[a][idx].mean(1)),
                          median_distance=float(np.median(d[a])))
        for x, y in [("counterfactual", "trained_predictor"), ("counterfactual", "oracle_no_outcome")]:
            if x in arms and y in arms:
                diff = s[x] - s[y]
                out[f"{x}_minus_{y}"] = dict(points=100 * diff.mean(), ci95=interval(diff[idx].mean(1)))
        out["curve"] = {a: [100 * float((d[a] < t).mean()) for t in np.linspace(0.05, 1.0, 20)] for a in arms}
        return out

    summary = {}
    for c in RETRY:
        for e in ENCS:
            by = episodes(c, e)
            # The learned arms alone on every episode: unused, drawn first to reproduce the published intervals.
            summarize(by, ["trained_predictor", "counterfactual"])
            summary[(c, e)] = summarize(by, arms)

    rows = []
    for e in ENCS:
        rows += ["\\addlinespace"] if rows else []
        for i, c in enumerate(RETRY):
            r = summary[(c, e)]
            rows.append([style.ENCODER[e] if i == 0 else "", style.NAME[c]]
                        + [f"{r[a]['success']:.0f}"
                           for a in ("trained_predictor", "oracle_no_outcome", "oracle_true_disturbance", "counterfactual")]
                        + [delta(r[f"counterfactual_minus_{a}"]) for a in ("trained_predictor", "oracle_no_outcome")])
    style.write_table("oneshot", style.tabular("llrrrrll", [
        "& & & \\multicolumn{2}{c}{Oracle planner} & & \\multicolumn{2}{c}{Counterfactual world model minus} \\\\ "
        "\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}",
        "Encoder & Environment & Predictor & No outcome & True dist. & CF WM & Predictor & Oracle (no outcome)"], rows))

    # MAE-B bars, DINOv2-S ticks; the oracle planner with the true disturbance (a reachability check) is in the table.
    style.use(9)
    fig, ax = plt.subplots(figsize=(6.06, 2.75))
    centers, width = np.arange(len(RETRY)) * 1.15, .3
    for i, c in enumerate(RETRY):
        v, w = summary[(c, "mae_cls")], summary[(c, "dinov2s_cls")]
        for j, (a, _, color) in enumerate(planners):
            x = centers[i] + (j - 1) * width
            val, (lo, hi) = v[a]["success"], v[a]["ci95"]
            ax.bar(x, val, width=width - .04, color=color, zorder=3)
            ax.errorbar(x, val, yerr=[[val - lo], [hi - val]], fmt="none", ecolor=style.BAR, capsize=2, elinewidth=.9,
                        zorder=4)
            top = hi
            if a != "oracle_no_outcome":
                ax.plot([x - width / 2 + .04, x + width / 2 - .04], [w[a]["success"]] * 2, color=style.INK, lw=1.6,
                        zorder=5)
                top = max(top, w[a]["success"])
            ax.text(x, top + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=8, color=style.BAR)  # as printed
    ax.set_xticks(centers, [style.NAME[c].replace("Liquid ", "Liquid\n") for c in RETRY])
    ax.set_ylim(0, 82); ax.set_yticks(range(0, 81, 20))
    style.clean(ax, dict(axis="y", zorder=0))
    ax.set_ylabel("Success rate (%)")
    handles = [Patch(facecolor=c, label=n) for _, n, c in planners] + [
        Line2D([], [], color=style.INK, lw=1.6, label="DINOv2-S")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.16), columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, .9))
    style.save(fig, "closed_loop/oneshot", dpi=200)

    fig, axes = plt.subplots(2, 3, figsize=(6.06, 4.1), sharey=True, sharex=True)
    axes[1, 2].axis("off")
    for ax, c in zip(axes.flat, RETRY):
        for a, _, color in planners:
            ax.plot(np.linspace(0.05, 1.0, 20), summary[(c, "mae_cls")]["curve"][a], color=color, lw=2)
        ax.axvline(tau, color=style.RULE, lw=1, ls=":")
        ax.set_ylim(0, 102)
        style.clean(ax, dict())
        ax.set_title(style.NAME[c], loc="left", pad=3); ax.set_xlabel("Tolerance (std.)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Success (%)")
    axes[1, 2].legend(handles=[Line2D([], [], color=c, lw=1.8, label=n) for _, n, c in planners], loc="center",
                      frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .9))
    style.save(fig, "closed_loop/oneshot_tolerance", dpi=200)

    K = list(summary)
    A = lambda a: span([summary[k][a]["success"] for k in K], None)
    D = lambda a: [summary[k][f"counterfactual_minus_{a}"] for k in K]
    return dict(trained=A("trained_predictor"), oracle_no_outcome=A("oracle_no_outcome"),
                oracle_true_disturbance=A("oracle_true_disturbance"), counterfactual=A("counterfactual"),
                cf_minus_trained=span([d["points"] for d in D("trained_predictor")], None),
                cf_minus_trained_lower=min(d["ci95"][0] for d in D("trained_predictor")),
                cf_minus_oracle=span([d["points"] for d in D("oracle_no_outcome")], None),
                cf_minus_oracle_lower=min(d["ci95"][0] for d in D("oracle_no_outcome")),
                cf_beats_oracle_cells=int(sum(d["ci95"][0] > 0 for d in D("oracle_no_outcome"))), cells=len(K),
                median_distance={a: span([100 * summary[k][a]["median_distance"] for k in K], None)
                                 for a in arms},
                episodes={c: summary[(c, "mae_cls")]["episodes"] for c in RETRY})


if __name__ == "__main__":
    style.require("planning/replan/design.json", "planning/oneshot/design.json")
    style.write_numbers("planning", dict(replan=replan(), oneshot=oneshot()))
