"""Figure: how every policy earns its task reward on the three GPI tasks, from gpi_log.txt.

Each bar is split into the task's weighted rewards (w_j * reward_j per step, e.g. + light and
- 2 bump); the diamond and the number on the right are the net task reward. GPI row shaded.
Colours match the BTP slide deck. Run from this folder: python3 gpi_figure.py
"""

import ast
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK, MUTED, BG, BAND = "#141821", "#5A6170", "#F3EEE3", "#E4DAC4"
# one colour per reward, the same in every panel (checked with the dataviz palette validator)
COLORS = {
    "light": "#eda100",
    "avoid": "#2a78d6",
    "velocity": "#1baf7a",
    "bump": "#e34948",
}

# gpi_log.txt: "TASK <name>: weights {...}" then rows "  <policy>  <task> <5 rewards>"
tasks = {}
for line in open("gpi_log.txt"):
    if line.startswith("TASK "):
        name = line[5:].split(":")[0]
        tasks[name] = (ast.literal_eval(line.split("weights ")[1]), {})
    m = re.match(r"  (\S.*?)\s+((?:-?\d+\.\d+\s*){6})$", line)
    if m and tasks:
        v = [float(x) for x in m.group(2).split()]
        tasks[name][1][m.group(1)] = (v[0], dict(zip(tasks[name][0], v[1:])))

plt.rcParams.update({"font.size": 18, "font.family": "sans-serif"})
# same policy order in every panel, so only the first one names them
fig, axes = plt.subplots(1, 3, figsize=(16.64, 4.4), facecolor=BG, sharey=True)
for ax, (task, (w, scores)) in zip(axes, tasks.items()):
    ax.set_facecolor(BG)
    names = list(scores)[::-1]  # GPI on top
    terms = [k for k in w if w[k]]  # rewards this task uses
    lo = hi = 0.0
    for y, n in enumerate(names):
        total, r = scores[n]
        if n == "GPI":
            ax.axhspan(y - 0.5, y + 0.5, color=BAND, zorder=0)
        # positive terms stack right of zero, negative terms left of it
        pos = neg = 0.0
        for k in terms:
            c = w[k] * r[k]
            left = pos if c >= 0 else neg + c
            ax.barh(y, abs(c), left=left, height=0.62, color=COLORS[k], ec=BG, lw=2)
            pos, neg = (pos + c, neg) if c >= 0 else (pos, neg + c)
        lo, hi = min(lo, neg), max(hi, pos)
        ax.plot(total, y, "D", color=INK, ms=9, mec=BG, mew=1.5, zorder=5)
        ax.text(
            1.02,
            y,
            f"{total:.3f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=INK if n == "GPI" else MUTED,
            fontweight="bold" if n == "GPI" else "normal",
        )
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    ax.set_xlim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    ax.set_ylim(-0.5, len(names) - 0.5)
    ax.set_yticks(range(len(names)), names)
    title = task.replace("hide from the light", "hide from light")
    ax.set_title(title, color=INK, fontsize=20, loc="left", pad=40)
    labels = [
        f"{'+' if w[k] > 0 else '−'} {'' if abs(w[k]) == 1 else f'{abs(w[k]):g} '}{k}"
        for k in terms
    ]
    ax.legend(
        [Patch(color=COLORS[k]) for k in terms],
        labels,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=2,
        frameon=False,
        handlelength=1,
        columnspacing=1.2,
    )
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    for lbl in ax.get_yticklabels():
        lbl.set_fontweight("bold" if lbl.get_text() == "GPI" else "normal")
    ax.tick_params(labelleft=ax is axes[0])
fig.legend(
    [Line2D([], [], marker="D", ls="", color=INK, ms=9)],
    ["task reward per step = sum of the bars (number on the right)"],
    loc="lower center",
    frameon=False,
)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=3)
fig.savefig("gpi_results.png", dpi=200, facecolor=BG)
for task, (w, scores) in tasks.items():
    print(task, {k: v for k, v in scores["GPI"][1].items() if w[k]})
