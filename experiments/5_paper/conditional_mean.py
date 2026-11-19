"""The conditional-mean check (experiments/4_evaluate/conditional_mean.py): tab:frozen-mean-residual,
method/conditional_residual_oracle.pdf and numbers/conditional_mean.json.

phi is the fraction of residual energy that the MLP correction removes on held-out report episodes (in percent);
the primary split is the first of five, the others give the alternate-split range.
"""
import re

import matplotlib.pyplot as plt

import style
from cwm import io, registry

CELLS = [("antmaze", "dinov2s_cls", "AntMaze"), ("antmaze", "vjepa2l", "AntMaze"),
         ("humanoidmaze", "dinov2s_cls", "HumanoidMaze"), ("humanoidmaze", "vjepa2l", "HumanoidMaze"),
         ("lewm_pusht", "dinov2s_cls", "PushT")]
ENC = dict(style.ENCODER, vjepa2l="V-JEPA~2")
MARGIN = 1.0  # predeclared correction margin (percent)
ROOT = "appendix/conditional_mean"


def p(v):
    """Three decimals without the leading zero, for math mode."""
    return re.sub(r"^(-?)0\.", r"\1.", f"{v:.3f}")


def windows(n):
    return f"{n / 1e6:.4g}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def main():
    keys = {(f["dataset"], f["encoder"]): f["key"] for f in registry.fits("conditional")}
    style.require(*(f"{ROOT}/{keys[(d, e)]}.json" for d, e, _ in CELLS), f"{ROOT}/controls.json")
    cells = [(io.read_json(registry.OUT / ROOT / f"{keys[(d, e)]}.json"), name, e) for d, e, name in CELLS]
    rows = []
    for c, name, e in cells:
        first, alt = c["mlp"][0], [100 * r["phi"] for r in c["mlp"][1:]]
        lo, hi = (100 * v for v in first["ci95"])
        kept = f"{sum(r['kept'] for r in c['mlp'])}/{len(c['mlp'])}"   # MLP corrections kept over the splits
        rows.append([name, ENC[e], windows(c["train_windows"]), f"{first['episodes']:,}",
                     f"${p(100 * first['phi'])}\\;[{p(lo)},{p(hi)}]$", f"${p(100 * first['upper99'])}$",
                     f"$[{p(min(alt))},{p(max(alt))}]$" if alt else "n/a", kept])
    style.write_table("frozen-mean-residual", style.tabular("llrrcccc", [
        "Environment & Frozen encoder & Fit & Report & $100\\phi$ & 99\\% & Alt.\\ split & Kept \\\\",
        " & & windows & episodes & [95\\% CI] & upper & range & "], rows, typed=True))

    # Left: primary interval (orange) and alternate splits (gray) per cell, with the margin. Right: injected errors.
    controls = io.read_json(registry.OUT / ROOT / "controls.json")["controls"]
    style.use(9)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.06, 2.6), gridspec_kw=dict(width_ratios=[2, 1]))
    left.axhspan(0, MARGIN, color=style.GREEN, alpha=.15, lw=0)
    left.axhline(0, color=style.RULE, lw=.8)
    for i, (c, _, _) in enumerate(cells):
        first = c["mlp"][0]
        left.plot([i, i], [100 * v for v in first["ci95"]], color=style.ORANGE, lw=2.2)
        left.plot(i, 100 * first["phi"], "o", color=style.ORANGE, ms=4)
        left.plot([i + .18] * len(c["mlp"][1:]), [100 * r["phi"] for r in c["mlp"][1:]], "o", ms=3, color=style.GRAY)
    left.set_xticks(range(len(cells)), [f"{n}, {ENC[e].replace('~', ' ')}" for _, n, e in cells], rotation=20,
                    ha="right", rotation_mode="anchor")
    left.set_ylabel(r"Residual removed, $100\phi$ (%)")
    style.clean(left, dict(axis="y"))
    x = [100 * r["oracle_gain"] for r in controls]
    right.plot([0, max(x) * 1.1], [0, max(x) * 1.1], color=style.RULE, lw=.8, ls=(0, (3, 2)))
    for r, v in zip(controls, x):
        right.plot([v, v], [100 * u for u in r["ci95"]], color=style.BLUE, lw=2)
        right.plot(v, 100 * r["phi"], "o", color=style.BLUE, ms=4)
    right.set_xlabel("Injected error (%)")
    right.set_ylabel(r"Removed, $100\phi$ (%)")
    style.clean(right, dict(axis="both"))
    fig.tight_layout()
    style.save(fig, "method/conditional_residual_oracle")
    style.write_numbers("conditional_mean", dict(
        cells=[dict(dataset=c["dataset"], encoder=c["encoder"], phi=100 * c["mlp"][0]["phi"],
                    ci95=[100 * v for v in c["mlp"][0]["ci95"]], upper99=100 * c["mlp"][0]["upper99"],
                    linear_phi=100 * c["linear"][0]["phi"], alternates=[100 * r["phi"] for r in c["mlp"][1:]],
                    kept=[r["kept"] for r in c["mlp"]], linear_kept=[r["kept"] for r in c["linear"]])
               for c, _, _ in cells],
        all_below_margin=all(100 * c["mlp"][0]["upper99"] < MARGIN for c, _, _ in cells),
        controls=[dict(injected=100 * r["oracle_gain"], recovered=100 * r["phi"]) for r in controls]))


if __name__ == "__main__":
    main()
