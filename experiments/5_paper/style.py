"""Shared look and outputs of the paper scripts: palette, fonts, display names, number formatting, file writers.

Figures are written to ``$CWM_FIGURES/<subdir>/<name>.pdf`` (default ``$CWM_OUTPUTS/paper/figures``), tables to
``$CWM_OUTPUTS/paper/tables/<name>.tex`` (only the tabular environments of ``tab:<name>``), quoted numbers to
``$CWM_OUTPUTS/paper/numbers/<name>.json``.
"""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cwm import io, registry

SKIPPED = 3  # exit status of a script whose inputs are missing; build.py skips it
FIGURES = Path(os.environ.get("CWM_FIGURES", registry.OUT / "paper" / "figures"))
PAPER = registry.OUT / "paper"

GREEN, GRAY, BLUE, ORANGE, PURPLE = "#1baf7a", "#7a7974", "#2a78d6", "#eb6834", "#8a5cd0"
INK, BAR, GRID, RULE, FAINT = "#111111", "#333333", "#e8e8e6", "#b4b2ab", "#efeeeb"
# Arms: trained predictor, oracle predictor (no outcome), counterfactual world model with feature / readout transport.
ARM_COLOR = dict(predictor=GREEN, oracle=GRAY, feature=BLUE, readout=ORANGE)
ENCODER = dict(mae_cls="MAE-B", dinov2s_cls="DINOv2-S", dinov2b_cls="DINOv2-B", dinov3b_global="DINOv3-B",
               siglipb_global="SigLIP 2-B", clipb_global="CLIP-B", eva02b_global="EVA-02-B")
ENCODER_STYLE = dict(mae_cls=("#eb6834", "o"), dinov2s_cls=("#f2a25c", "s"), dinov2b_cls=("#a8441a", "^"))
NAME = dict(hand="HandReach", cup="Ball-in-Cup", fetch="FetchReach", passwater="Liquid transport", pusht="Push-T",
            bluerov="BlueROV2")


def use(size, small=8.5):
    """Fonts of one figure: labels and titles at ``size`` points, ticks and legends at ``small``."""
    plt.rcParams.update({"font.size": size, "axes.labelsize": size, "axes.titlesize": size,
                         "xtick.labelsize": small, "ytick.labelsize": small, "legend.fontsize": small})


def clean(ax, grid=None, ticks=True):
    """Light grid (``grid``: keyword arguments of ``ax.grid``), no tick marks, no top or right spine."""
    if grid is not None:
        ax.grid(**{"color": GRID, **grid})
    if ticks:
        ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name, dpi=250, root=None):
    path = (root or FIGURES) / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def minus(text):
    """Typographic minus signs in LaTeX text."""
    return text.replace("-", "$-$")


def pct(m):
    return 100 * m["r2"]


def f1(m):
    return minus(f"{pct(m):.1f}")


def fci(m, digits=0, sep=","):
    """R^2 in percent with its 95% interval in small type."""
    lo, hi = (100 * c for c in m["ci95"])
    return minus(f"{pct(m):.1f} {{\\scriptsize[{lo:.{digits}f}{sep}{hi:.{digits}f}]}}")


def tabular(spec, head, rows, typed=False):
    """A booktabs tabular: header lines (the last is followed by the mid rule), then rows, each a list of cells or a
    raw line such as ``\\addlinespace``. ``typed`` keeps the layout of the tables typed in main.tex."""
    end, brk = ("\\\\", "\n") if typed else (" \\\\", "")
    lines = [f"\\begin{{tabular}}{{{spec}}}{brk}\\toprule", *head[:-1], head[-1] + end + (brk or " ") + "\\midrule"]
    lines += [r if isinstance(r, str) else " & ".join(r) + end for r in rows]
    return "\n".join(lines + [f"\\bottomrule{brk}\\end{{tabular}}"])


def write_table(name, *tabulars):
    path = PAPER / "tables" / f"{name}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(tabulars) + "\n")


def write_numbers(name, numbers):
    io.write_json(numbers, PAPER / "numbers" / f"{name}.json")


def require(*paths):
    """Exit with status SKIPPED, naming the missing inputs, unless every path (relative to $CWM_OUTPUTS) exists."""
    missing = [str(p) for p in paths if not (registry.OUT / p).exists()]
    if missing:
        print("missing inputs under", registry.OUT, ":", ", ".join(missing))
        sys.exit(SKIPPED)


def summaries(*tags):
    """Stage-4 summary records of the tags, by (dataset, encoder, history, limit)."""
    return {(r["dataset"], r["encoder"], r["history"], r["limit"]): r
            for tag in tags for r in io.read_json(registry.OUT / "summaries" / f"{tag}.json")}
