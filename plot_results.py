"""Draw results/learning.png from results/learning.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
d = json.load(open("results/learning.json"))
n = d["start"] + d["step"] * np.arange(d["rounds"] + 1)
fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
series = [("asks", "#257de0", "It asks a person\nabout the hard ones"),
          ("random", "#f47230", "A person labels\nrandom ones"),
          ("itself", "#00b894", "It trains on\nits own guesses")]
for key, color, label in series:
    v = np.array(d["curves"][key])
    mean, sd = v.mean(0), v.std(0, ddof=1)
    ax.fill_between(n, mean - sd, mean + sd, color=color, alpha=0.13, lw=0)
    ax.plot(n, mean, color=color, lw=2)
    ax.plot(n[-1], mean[-1], "o", color=color, ms=8, mec="white", mew=2, clip_on=False, zorder=5)
    ax.text(n[-1] + 12, mean[-1], label, color=INK, fontsize=9.5, va="center")
ax.axhline(d["all_labels_ap"], color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(n[0], d["all_labels_ap"] + 0.0028, f"trained on all {d['pool']:,} labels", color=MUTED, fontsize=9)
ax.set_xlim(n[0], n[-1])
ax.set_ylim(0.91, 0.99)
ax.set_xlabel("Training examples", color=MUTED)
ax.set_ylabel("Average precision on unseen plots", color=MUTED)
ax.set_title("It learns faster when it chooses the questions", loc="left", color=INK, fontsize=14, weight="bold", pad=30)
ax.text(0, 1.035, f"Mean of {d['seeds']} runs; shading is ±1 standard deviation. The vertical axis starts at 0.91.",
        transform=ax.transAxes, color=MUTED, fontsize=9.5)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.subplots_adjust(left=0.09, right=0.8, top=0.84, bottom=0.12)
fig.savefig("results/learning.png")
