"""History length and fresh share of the disturbance (stage-4 summaries of tag hist): iid_history_<encoder>.pdf,
hand_iid_history_mae_cls.pdf, tab:pinned-half-iid-mae-cls, tab:pinned-half-iid-dinov2s-cls, tab:pinned-hand-iid and
numbers/history.json.

<env> is the 100% fresh-share benchmark, <env>_iid50 its 50% share (both encoders), hand_iid25 and hand_iid75 the
extra HandReach shares (MAE-B); k is the number of history frames.
"""
import numpy as np
import matplotlib.pyplot as plt

import style
from style import f1, fci

ENVS = [("hand", "Hand wrist"), ("cup", "Cup position"), ("fetch", "Fetch position"), ("passwater", "Glass position")]
ENCODERS = ["mae_cls", "dinov2s_cls"]
SHARES = [("25", "hand_iid25"), ("50", "hand_iid50"), ("75", "hand_iid75"), ("100", "hand")]
ARMS = [("predictor", "Trained predictor"), ("readout", "Counterfactual world model (readout)")]


def value(R, d, e, h, arm):
    return 100 * R[(d, e, h)][arm]["r2"] if (d, e, h) in R else np.nan


def heatmaps(R, panels, ylabels, name):
    """One row per panel (name, datasets, encoder): each arm of ARMS as datasets x history frames."""
    fig, axes = plt.subplots(len(panels), 2, figsize=(6.06, 1.35 * len(panels) + (0.75 if len(panels) == 1 else 0.6)),
                             squeeze=False, gridspec_kw=dict(hspace=0.45, wspace=0.08))
    for i, (title, datasets, e) in enumerate(panels):
        last = i == len(panels) - 1
        for j, (arm, label) in enumerate(ARMS):
            ax = axes[i, j]
            grid = np.array([[value(R, d, e, h, arm) for h in (1, 2, 3)] for d in datasets])
            im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=100, aspect="auto")
            for (a, b), v in np.ndenumerate(grid):
                ax.text(b, a, "--" if np.isnan(v) else f"{v:.1f}", ha="center", va="center", fontsize=8.75,
                        fontweight="bold", color="white" if v > 62 else "#1b2a3a")
            ax.set_xticks(range(3), ["1", "2", "3"] if last else ["", "", ""])
            ax.set_yticks(range(len(datasets)), ylabels if j == 0 else [""] * len(datasets))
            if i == 0:
                ax.set_title(label, loc="left", pad=3)
            if last:
                ax.set_xlabel("History frames $k$")
            if j == 0:
                ax.set_ylabel(f"{title}\nFresh share")
    fig.colorbar(im, ax=axes, shrink=.8, fraction=.05, pad=.02, label="CF $R^2$ (%)")
    style.save(fig, f"residual/{name}", dpi=200)


def table(R, name, first, groups, encoder):
    """Rows (group label, dataset) x k = 1, 2, 3."""
    rows = [[text if h == 1 else "", str(h),
             *(fci(R[(d, encoder, h)][k], 1, ", ") for k in ("predictor", "feature", "readout")),
             f1(R[(d, encoder, h)]["copy"]), f1(R[(d, encoder, h)]["oracle"])]
            for text, d in groups for h in (1, 2, 3)]
    style.write_table(name, style.tabular("lrlllrr", [
        f"{first} & $k$ & Trained predictor & CF WM, feature & CF WM, readout & Copy & Oracle"], rows))


if __name__ == "__main__":
    style.require("summaries/hist.json")
    R = {k[:3]: r["groups"]["primary"] for k, r in style.summaries("hist").items() if k[3] is None}
    style.use(9, small=8.75)   # printed at .92 of the text width: 8.75 pt prints at 8.5
    for e in ENCODERS:
        heatmaps(R, [(name, [f"{env}_iid50", env], e) for env, name in ENVS], ["50%", "100%"], f"iid_history_{e}")
        table(R, f"pinned-half-iid-{e.replace('_', '-')}", "Environment", [(n, f"{env}_iid50") for env, n in ENVS], e)
    heatmaps(R, [("Hand wrist", [d for _, d in SHARES], "mae_cls")], [f"{s}%" for s, _ in SHARES],
             "hand_iid_history_mae_cls")
    table(R, "pinned-hand-iid", "Fresh share", [(f"{s}\\%", d) for s, d in SHARES], "mae_cls")

    v = lambda d, e, h, arm: value(R, d, e, h, arm)
    numbers = {f"hand_share_k1_{arm}": [round(v(d, "mae_cls", 1, arm), 1) for _, d in SHARES]
               for arm in ("predictor", "feature", "readout", "oracle")}
    for e in ENCODERS:
        for arm in ("readout", "feature", "predictor"):
            vals = [v(f"{env}_iid50", e, h, arm) for env, _ in ENVS for h in (1, 2, 3)]
            numbers[f"iid50_{e}_{arm}_range"] = [round(min(vals), 1), round(max(vals), 1)]
    for datasets, tag in [([f"{env}_iid50" for env, _ in ENVS], "iid50"), ([env for env, _ in ENVS], "iid100"),
                          (["hand_iid25", "hand_iid75"], "hand_extra")]:
        for arm in ("predictor", "readout"):
            deltas = [v(d, e, h, arm) - v(d, e, 1, arm) for d in datasets for e in ENCODERS for h in (2, 3)
                      if not np.isnan(v(d, e, h, arm) - v(d, e, 1, arm))]
            numbers[f"history_delta_{tag}_{arm}"] = [round(min(deltas), 1), round(max(deltas), 1)]
    style.write_numbers("history", numbers)
