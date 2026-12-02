"""GIF: the GPI policy on the three tasks, with no training on the tasks.

5 robots per task, from the first 5 EVAL_STARTS (the control-eval starts), 250 steps each.
Trail colour = whose successor features gave the max task value that step. GPI then acts
best for the task as if following that policy next: it often differs from that policy's own action.
Run from this folder: PYTHONPATH=../.. python3 gpi_gif.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter

from demons import DEMONS
from env import ARENA, BUMP, LIGHT, OBSTACLES, Action, Robot
from gpi import TASKS, VALUE
from horde import Horde
from main import CTRL_STEPS, EVAL_STARTS

N_STARTS, EVERY = 5, 2
# max task value from: seek, spin, avoid
COLORS = ["tab:orange", "tab:purple", "tab:green"]
horde = Horde(DEMONS)
horde.theta = np.load("checkpoint.npz")["theta"]
reward_fns = [DEMONS[k]["r"] for k in VALUE[0]]

# roll out GPI; runs[task]: starts x steps x (x, y, heading, policy, task reward, bump)
runs = {}
for task, w in TASKS.items():
    w, sim, paths = np.array(w, float), Robot(seed=0), []
    for st in EVAL_STARTS[:N_STARTS]:
        sim.set_state(st)
        obs, path = sim.obs(), []
        for _ in range(CTRL_STEPS):
            # policies x actions
            task_value = (horde.q(obs)[VALUE] * w[None, :, None]).sum(1)
            p, a = np.unravel_index(np.argmax(task_value), task_value.shape)
            obs = sim.step(Action(int(a)))
            x, y, th = sim.get_state()[:3]
            path.append((x, y, th, p, w @ [r(obs) for r in reward_fns], obs[BUMP]))
        paths.append(path)
    runs[task] = np.array(paths)

fig, axes = plt.subplots(1, 3, figsize=(12, 5))
artists = []
for ax, task in zip(axes, runs):
    ax.set(xlim=(0, ARENA), ylim=(0, ARENA), aspect="equal", xticks=[], yticks=[])
    ax.set_title(task, fontsize=10)
    ax.plot(*LIGHT, marker="*", ms=20, color="gold", mec="k", zorder=3)
    for cx, cy, r in OBSTACLES:
        ax.add_patch(plt.Circle((cx, cy), r, color="gray"))
    trail = ax.scatter([], [], s=5)
    # robot: coloured like the trail, so a robot parked in place still shows its colour
    dot = ax.scatter([], [], s=110, edgecolors="k", linewidths=1.5, zorder=4)
    (head,) = ax.plot([], [], color="k", lw=2, zorder=5)
    text = ax.text(
        0.5, -0.03, "", transform=ax.transAxes, fontsize=9, ha="center", va="top"
    )
    artists.append((trail, dot, head, text))
fig.legend(
    [plt.Line2D([], [], marker="o", ls="", color=c) for c in COLORS],
    ["task value from seek-light", "task value from spin", "task value from avoid"],
    loc="lower center",
    ncol=3,
)
fig.suptitle(
    f"GPI on new tasks, no training on them (3M checkpoint, {N_STARTS} starts)"
)
fig.tight_layout(rect=(0, 0.07, 1, 1))

with PillowWriter(fps=25).saving(fig, "gpi_tasks.gif", dpi=80) as writer:
    for t in range(EVERY, CTRL_STEPS + 1, EVERY):
        for (task, path), (trail, dot, head, text) in zip(runs.items(), artists):
            x, y, th = path[:, t - 1, 0], path[:, t - 1, 1], path[:, t - 1, 2]
            trail.set_offsets(path[:, :t, :2].reshape(-1, 2))
            trail.set_color([COLORS[int(p)] for p in path[:, :t, 3].ravel()])
            dot.set_offsets(np.c_[x, y])
            dot.set_facecolor([COLORS[int(p)] for p in path[:, t - 1, 3]])
            # one heading line per robot, separated by nan
            hx = np.stack([x, x + 0.15 * np.cos(th), np.full(N_STARTS, np.nan)], 1)
            hy = np.stack([y, y + 0.15 * np.sin(th), np.full(N_STARTS, np.nan)], 1)
            head.set_data(hx.ravel(), hy.ravel())
            text.set_text(
                f"step {t}   task reward/step {path[:, :t, 4].mean():.2f}   "
                f"bumps {int(path[:, :t, 5].sum())}"
            )
        writer.grab_frame()
    for _ in range(25):  # hold the last frame for 1 s
        writer.grab_frame()

for task, path in runs.items():
    share = (
        np.bincount(path[:, :, 3].astype(int).ravel(), minlength=3) / path[:, :, 3].size
    )
    print(
        f"{task:<38} task/step {path[:, :, 4].mean():.3f} | "
        f"seek {share[0]:.0%}  spin {share[1]:.0%}  avoid {share[2]:.0%}"
    )
