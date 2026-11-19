"""The title-page boat: teaser/teaser.pdf (fig:teaser), residual/boat_field.pdf (fig:boat-field), tab:boat-field and
numbers/boat.json (the teaser prose of App. J, the field study and the pixel-transport comparison).

Inputs (experiments/4_evaluate/boat.py and pixel_transport.py): $CWM_OUTPUTS/boat/teaser.npz, boat/field/<dataset>.json,
boat/pixel_transport.json and readouts/<dataset>/mae_cls/{state,epsilon}/results.json of the field datasets.
"""
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

import style
from cwm import io, registry
from cwm.sims import boat

B = registry.OUT / "boat"
SPACE = ["boat_L1.25", "boat_L2.5", "boat_L5", "boat", "boat_L20", "boat_L1000"]  # shortest eddy wavelength
TIME = ["boat_D0", "boat", "boat_D1", "boat_D3"]                                   # eddy phase rate
CLOUD = "#8a8983"
WRAP = dict(centre=lambda e: e, drift=lambda e: (e + 180) % 360 - 180)


def hull_px(pos, heading):
    """Hull outline in image coordinates (pixel centres at integers), as boat.render draws it."""
    psi = np.radians(heading)
    p = boat.HULL @ np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]]).T + pos
    return np.stack([(p[:, 0] + boat.HALF) / (2 * boat.HALF) * boat.PX - .5,
                     (boat.HALF - p[:, 1]) / (2 * boat.HALF) * boat.PX - .5], 1)


def teaser():
    """Two views of the endpoint over the headings (distance to the view centre, drift off heading), the input and
    observed frames, and the true counterfactual frame of one alternative heading with each model's predicted hull."""
    d = np.load(B / "teaser.npz")
    x, grid, af = 180 * d["sweep"], 180 * d["grid"], 180 * float(d["factual_command"])  # heading 180 a' degrees
    span, rng = x[-1] - x[0], np.random.default_rng(0)
    style.use(10.5, small=10)  # the figure is 7 in wide and printed at 6.06 in: 10 pt prints at 8.7 pt

    def panel(ax, truth, trained, cf, futures, yf):
        """Possible futures (sina columns: horizontal spread proportional to the outcome density), the three curves
        and the observed outcome."""
        half, spread = .42 * (grid[1] - grid[0]), np.ones_like(futures)
        for i, col in enumerate(futures):
            if np.ptp(col) > 1e-6 * (1 + abs(col).max()):
                edges = np.linspace(col.min(), col.max(), 26)
                dens = np.convolve(np.histogram(col, edges)[0], np.ones(3) / 3, mode="same")
                spread[i] = dens[np.clip(np.digitize(col, edges) - 1, 0, len(dens) - 1)] / dens.max()
        ax.scatter((grid[:, None] + rng.uniform(-1, 1, futures.shape) * half * spread).ravel(), futures.ravel(), s=2.2,
                   color=CLOUD, alpha=.32, linewidths=0, zorder=1, rasterized=True)
        ax.plot(x, trained, color=style.GREEN, lw=2.4, zorder=3)
        ax.plot(x, cf, color=style.ORANGE, lw=2.4, zorder=4)
        ax.plot(x, truth, color=style.INK, lw=1.6, ls=(0, (1.2, 1.4)), zorder=5, dash_capstyle="round")
        ax.scatter([af], [yf], marker="D", s=70, color=style.INK, edgecolor="white", linewidth=1.2, zorder=7)
        ax.set_xlim(x[0] - .017 * span, x[-1] + .017 * span)
        style.clean(ax, dict(color=style.FAINT, zorder=0))

    def frame(img, left, bottom, title, crop):
        a = fig.add_axes([left, bottom, w, fh])
        a.imshow(img, zorder=0); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_edgecolor(style.RULE); s.set_linewidth(1)
        r0, c0, size = crop  # zoom on the model's own pixels
        a.set_xlim(c0 - .5, c0 + size - .5); a.set_ylim(r0 + size - .5, r0 - .5)
        a.set_title(title, fontsize=10, pad=3)
        return a

    # The drawn alternative: at least 150 degrees from the executed heading, where both models' position errors are
    # closest to their medians over the sweep (a typical heading, not the best one for either model). Its frame is
    # the true counterfactual, rendered like the model inputs but seen by no model.
    err = [np.linalg.norm(d[k] - d["truth"], axis=1) for k in ("trained", "counterfactual")]
    far = abs((x - af + 180) % 360 - 180) >= 150
    alt = int(np.argmin(np.where(far, sum(abs(np.log(e / np.median(e))) for e in err), np.inf)))
    assert np.array_equal(boat.render(*d["factual"], np.radians(af)), d["frame_obs"])
    frame_cf = boat.render(*d["truth"][alt], np.radians(x[alt]))
    hulls = [(hull_px(d[k][alt], x[alt]), c) for k, c in (("trained", style.GREEN), ("counterfactual", style.ORANGE))]
    mean, scale = float(d["current_scale"]) * np.tanh(float(d["event_driver"])), boat.PX / (2 * boat.HALF)
    eddy = {k: d[f"eddy_{k}"] for k in ("k", "phase", "rate", "amp")}

    def flow_px(gc, gr):
        """Drift of the water mid-transition at pixel (gc, gr), in pixels (rows grow southwards)."""
        pos = np.array([(gc + .5) / boat.PX * 2 * boat.HALF - boat.HALF,
                        boat.HALF - (gr + .5) / boat.PX * 2 * boat.HALF])
        u = boat.velocity(pos, .5, mean, eddy) * boat.PX / (2 * boat.HALF)
        return u[0], -u[1]

    views = (("centre", "Distance to center\n(boat lengths)"), ("drift", "Drift off heading\n(deg)"))
    H, PH, w = 3.45, .386, .17  # figure height (in), panel and frame heights (figure fraction), frame width
    fh = w * 7.0 / H
    fig = plt.figure(figsize=(7.0, H))
    axes = [fig.add_axes([0.3, 0.565, 0.48, PH]), fig.add_axes([0.3, 0.135, 0.48, PH])]
    for ax, (v, label) in zip(axes, views):
        panel(ax, d[f"{v}_truth"], d[f"{v}_trained"], d[f"{v}_counterfactual"], d[f"{v}_futures"],
              float(d[f"{v}_factual"]))
        ax.set_ylabel(label, fontsize=10)
        ax.yaxis.set_label_coords(-.1, .5)  # same offset in both panels (their tick labels differ in width)
        ax.set_xticks([-180, x[alt], 0, af, 180],
                      ["−180", f"{x[alt]:.0f}".replace("-", "−"), "0", "$a_t$", "180"])
        ax.plot([af, af], [0, .07], transform=ax.get_xaxis_transform(), color=style.INK, lw=2.6, clip_on=False,
                solid_capstyle="butt", zorder=8)  # the executed heading
        ax.axvline(x[alt], color=style.RULE, lw=1.1, zorder=2)  # the heading of the counterfactual frame
        if v == "drift":
            # Where the mean current and the eddies line up, the water can turn the course by up to 180 degrees: the
            # axis spans the curves and the central 99% of the possible futures.
            fut = d[f"{v}_futures"]
            curves = np.concatenate([d[f"{v}_{k}"] for k in ("truth", "trained", "counterfactual")])
            lo, hi = min(np.quantile(fut, .005), curves.min()), max(np.quantile(fut, .995), curves.max())
            ax.set_ylim(lo - .06 * (hi - lo), hi + .06 * (hi - lo))
            clipped = float(np.mean((fut < ax.get_ylim()[0]) | (fut > ax.get_ylim()[1])))
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel("Alternative heading $a'$ (deg)")
    # One square crop for every frame: the boat in each (light hull on dark water), the outlines and the view centre.
    n = len(d["frame_in"])
    rows, cols = np.nonzero(np.any([f[..., 0] > 100 for f in (d["frame_in"], d["frame_obs"], frame_cf)], 0))
    pts = np.concatenate([h for h, _ in hulls])[:, ::-1]  # (row, col)
    lo = np.min([[rows.min(), cols.min()], [(n - 1) / 2] * 2, pts.min(0)], 0) - 10
    hi = np.max([[rows.max(), cols.max()], [(n - 1) / 2] * 2, pts.max(0)], 0) + 10
    size = int(np.ceil((hi - lo).max()))
    crop = (*np.clip(np.round((lo + hi) / 2 - size / 2), 0, n - size).astype(int), size)
    frame(d["frame_in"], 0.0, 0.54 - fh / 2, r"Input frame $o_t$", crop)
    a_obs = frame(d["frame_obs"], 1 - w, 0.565 + PH - fh, r"Observed $o_{t+1}$", crop)
    a_cf = frame(frame_cf, 1 - w, 0.135, f"Had it headed {x[alt]:.0f}°".replace("-", "−"), crop)
    # Annotations leave the pixels untouched: the hidden current as faint arrows, each as long as the drift it causes
    # over the transition there; on the counterfactual frame, each model's predicted boat.
    r0, c0, size = crop
    drawn = [hull_px(d["truth"][alt], x[alt])] + [h for h, _ in hulls]
    for a, boats in ((a_obs, [hull_px(d["factual"], af)]), (a_cf, drawn)):
        centres = np.array([b.mean(0) for b in boats])
        for gr in np.linspace(r0 + .16 * size, r0 + .84 * size, 3):
            for gc in np.linspace(c0 + .16 * size, c0 + .84 * size, 3):
                if np.hypot(centres[:, 0] - gc, centres[:, 1] - gr).min() > .85 * scale:
                    dx, dy = flow_px(gc, gr)
                    a.annotate("", xy=(gc + dx / 2, gr + dy / 2), xytext=(gc - dx / 2, gr - dy / 2), zorder=2,
                               arrowprops=dict(arrowstyle="-|>", color="white", alpha=.45, lw=1.1, mutation_scale=7,
                                               shrinkA=0, shrinkB=0))
    for hull, color in hulls:
        a_cf.add_patch(Polygon(hull, closed=True, fill=False, joinstyle="round", zorder=3, edgecolor=color, lw=1.9))
    handles = [Line2D([], [], color=CLOUD, marker="o", ls="none", ms=4, alpha=.6, label="Possible futures"),
               Line2D([], [], color=style.INK, marker="D", ls="none", ms=7, mec="white", label="Observed outcome"),
               Line2D([], [], color=style.INK, lw=1.6, ls=(0, (1.2, 1.4)), label="True counterfactual"),
               Line2D([], [], color=style.GREEN, lw=2.4, label="JEPA"),
               Line2D([], [], color=style.ORANGE, lw=2.4, label="Counterfactual world model (ours)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.13),
               columnspacing=1.0, handletextpad=.5)
    style.save(fig, "teaser/teaser")
    population = json.loads(str(d["population"]))
    names = ("trained", "counterfactual")
    return dict(heading_deg=round(float(x[alt])),
                position_error={k: round(float(e[alt]), 2) for k, e in zip(names, err)},
                median_position_error={k: round(float(np.median(e)), 2) for k, e in zip(names, err)},
                median_abs_error={v: {k: round(float(np.median(abs(WRAP[v](d[f"{v}_{k}"] - d[f"{v}_truth"])))), 2)
                                      for k in names} for v, _ in views},
                population_r2={k: {a: round(100 * r, 1) for a, r in population[k].items()}
                               for k in ("displacement_r2", "east_r2")},
                population_view_r2={v: {a: round(100 * r, 1) for a, r in rs.items()}
                                    for v, rs in population["view_r2"].items()},
                futures_outside_axis=round(100 * clipped, 2), alternatives=len(x), future_headings=len(grid),
                futures_per_heading=d["futures"].shape[1])


def field():
    """Relative risk (summed squared position error over the oracle's) as the eddies shrink and drift faster."""
    runs = {t: io.read_json(B / "field" / f"{t}.json") for t in dict.fromkeys(SPACE + TIME)}
    heads = {t: {role: io.read_json(registry.OUT / "readouts" / t / "mae_cls" / role / "results.json")["held_r2"]
                 for role in ("state", "epsilon")} for t in runs}
    style.use(9.5)
    series = [("trained", "JEPA (trained predictor)", style.GREEN, "--", "o"),
              ("counterfactual", "Counterfactual world model", style.ORANGE, "-", "o"),
              ("ideal_residual", r"Residual reuse with exact means ($\rho$)", style.INK, ":", "s")]
    fig, axes = plt.subplots(1, 2, figsize=(5.98, 2.5), sharey=True, gridspec_kw=dict(width_ratios=[1.45, 1]))
    for ax, tags, key, xlabel in ((axes[0], SPACE, "length", "Shortest eddy wavelength (boat lengths)"),
                                  (axes[1], TIME, "drift", "Eddy phase rate (rad per transition)")):
        x = np.arange(len(tags))
        ax.axhline(1, color=style.BAR, lw=1, ls=(0, (3, 2)), zorder=2)
        for k, _, color, ls, marker in series:
            v = np.array([runs[t]["scores"][k]["relative_risk"] for t in tags])
            lo, hi = np.array([runs[t]["ci95"][f"{k}/relative_risk"] for t in tags]).T
            ax.errorbar(x, v, yerr=[v - lo, hi - v], color=color, ls=ls, marker=marker, ms=4.2, lw=1.5, capsize=2,
                        elinewidth=1, zorder=4)
        title_page = tags.index("boat")
        ax.axvline(title_page, color="#d9d8d4", lw=5, zorder=0)
        ax.text(title_page, .55, "title page", ha="center", va="center", fontsize=8.5, color=style.GRAY,
                bbox=dict(fc="white", ec="none", pad=1))
        ax.set_xticks(x, [f"{runs[t]['current'][key]:g}" for t in tags])
        ax.set_xlabel(xlabel)
        style.clean(ax, dict(axis="y", color=style.FAINT, zorder=0))
    axes[0].set_ylabel("Relative risk")
    axes[0].set_ylim(-.04, 1.3)
    axes[0].text(.98, .95, "oracle predictor (no outcome)", transform=axes[0].get_yaxis_transform(), fontsize=8.5,
                 color=style.BAR, ha="right", va="top")
    fig.legend(handles=[Line2D([], [], color=c, ls=ls, marker=m, ms=4.2, lw=1.5, label=lab)
                        for _, lab, c, ls, m in series],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.1), columnspacing=.8)
    fig.tight_layout(w_pad=1.2)
    style.save(fig, "residual/boat_field")

    pct = lambda v, digits=1: style.minus(f"{100 * v:.{digits}f}")
    rows = []
    for t in SPACE + [u for u in TIME if u not in SPACE]:
        rows += ["\\midrule"] if t == TIME[0] else []
        c, s = runs[t]["current"], runs[t]["scores"]
        rows.append([f"{c['length']:g}", f"{c['drift']:g}", f"{s['rho']:.3f}",
                     *(f"{s[k]['relative_risk']:.3f}" for k in ("counterfactual", "trained", "oracle_no_outcome")),
                     pct(s["counterfactual"]["drift_r2"]), pct(s["trained"]["drift_r2"]),
                     pct(min(heads[t]["epsilon"]), 2), pct(min(heads[t]["state"]), 2),
                     pct(max(s["oracle_no_outcome"]["position_r2"])),
                     pct(max(s["factual_copy"]["position_r2"]))])
    style.write_table("boat-field", style.tabular("rrrrrrrrrrrr", [
        "\\multicolumn{2}{c}{Eddies} & & \\multicolumn{3}{c}{Relative risk} & \\multicolumn{2}{c}{Drift $R^2$ (\\%)} & "
        "\\multicolumn{4}{c}{Observability gates, $R^2$ (\\%)} \\\\ "
        "\\cmidrule(lr){1-2}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-12}",
        "$L$ & Rate & $\\rho$ & CF & JEPA & Oracle & CF & JEPA & Drift head & Readout & Oracle & Copy"], rows))
    risk = lambda t, k: runs[t]["scores"][k]["relative_risk"]
    span = lambda v, digits=3: [round(min(v), digits), round(max(v), digits)]
    return dict(
        rho={t: runs[t]["scores"]["rho"] for t in runs},
        space_cf_minus_rho=span([risk(t, "counterfactual") - runs[t]["scores"]["rho"] for t in SPACE]),
        space_cf=span([risk(t, "counterfactual") for t in SPACE]),
        space_trained=span([risk(t, "trained") for t in SPACE]),
        time_rho=span([runs[t]["scores"]["rho"] for t in TIME]),
        time_cf=span([risk(t, "counterfactual") for t in TIME]),
        readout_held=round(100 * min(min(h["state"]) for h in heads.values()), 2),
        drift_held_east_north=[span([100 * heads[t]["epsilon"][i] for t in runs], 2) for i in (0, 1)],
        oracle_position_r2=span([100 * v for t in runs
                                 for v in runs[t]["scores"]["oracle_no_outcome"]["position_r2"]], 1),
        copy_position_r2_max=round(100 * max(v for t in runs for k in ("factual_copy", "true_factual_copy")
                                            for v in runs[t]["scores"][k]["position_r2"]), 1))


def pixel_transport():
    """Residual reuse in pixels, MAE-B features and the readout with exact means (app:pixel-transport)."""
    rho = io.read_json(B / "pixel_transport.json")["rho"]
    return dict(rho_h1={k: round(rho["1.0"][k], 2) for k in ("pixels", "mae_features")},
                rho_range={k: [round(f(r[k] for r in rho.values()), 2) for f in (min, max)]
                           for k in ("pixels", "mae_features")},
                relative_risk={h: {k: round(rho[h][k], 3 if k == "readout_transport" else 2)
                                   for k in ("pixels_then_readout", "features_then_readout", "readout_transport")}
                               for h in ("1.0", "0.5", "0.25")})


if __name__ == "__main__":
    style.require("boat/teaser.npz", "boat/pixel_transport.json", *(f"boat/field/{t}.json" for t in SPACE + TIME))
    style.write_numbers("boat", dict(teaser=teaser(), field=field(), pixel_transport=pixel_transport()))
