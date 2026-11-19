"""Fig. 5: one input frame of each benchmark, from its evaluation population.

    python experiments/5_paper/environments.py      # $CWM_OUTPUTS/paper/pinned_environments.pdf

Each panel is data/<dataset>/population/frames.npy[0, 2], the last prefix frame of the first parent (the
observation before the scored transition). Not a build step, and written next to the other outputs: the printed figure
(figures/residual/pinned_environments.pdf) has hand-edited labels, and five of its panels (all but HandReach and
BlueROV2) show the same frame of earlier development cohorts of these benchmarks.
"""
import numpy as np
import matplotlib.pyplot as plt

import style
from cwm import registry

PANELS = [("racetrack", "Racetrack"), ("hand", "HandReach"), ("cup", "Ball-in-Cup"), ("fetch", "FetchReach"),
          ("pusht", "Push-T"), ("bluerov", "BlueROV2"), ("passwater", "PassWater")]

if __name__ == "__main__":
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6), layout="constrained")
    for ax, (name, label) in zip(axes.flat, PANELS):
        ax.imshow(np.load(registry.data(name, "population", "frames.npy"), mmap_mode="r")[0, 2])
        ax.set_title(label, fontsize=25, pad=10)
        ax.axis("off")
    axes.flat[-1].axis("off")
    style.save(fig, "pinned_environments", dpi=220, root=style.PAPER)   # never over the hand-labelled Fig. 5
