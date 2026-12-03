"""GIF of how every skill learned: rows are the control demons, columns are the weights saved
during training (main.py SNAPS); every cell drives the robot greedily from the same start.
Run from the code folder, with the world of the run:
    WORLD=E3 PYTHONPATH=. python3 docs/figures/learning_gif.py ../code2-runs/world_e3"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter

from demons import DEMONS, greedy
from env import TRAP_NEAR, Action, Robot
from horde import Horde
from worlds import ARENA, CHARGER, CURR_LIGHTS, PILLAR_VEL, TRAP, WORLD, ZONE_R

RUN = sys.argv[1]  # the run folder, with results/theta_<step>.npy
STEPS, EVERY = 250, 5  # steps driven per cell, steps per frame
START = (
    4.8,
    1.0,
    np.pi / 2,
    0.0,
    0.0,
    0.0,
)  # x, y, heading (north), v, w, bump: away from the trap
CTRL = [i for i, d in enumerate(DEMONS) if d["pi"] is greedy and "follow" not in d]
# step 0 has all-zero weights; then every snapshot that exists so far
SNAPS = [0] + sorted(
    int(f[6:-4]) for f in os.listdir(f"{RUN}/results") if f.startswith("theta_")
)

horde = Horde(DEMONS)
paths, pillars, score = {}, {}, {}  # per (demon, snapshot)
for t in SNAPS:
    horde.theta = (
        horde.vec(np.load(f"{RUN}/results/theta_{t}.npy")) if t else horde.theta * 0
    )
    for i in CTRL:
        sim = Robot(seed=0)  # same sensor noise in every cell
        sim.set_state(START)
        o, xy, pil, r = sim.obs(), [], [], 0.0
        for _ in range(STEPS):
            if not o[TRAP_NEAR]:  # a dead robot stays where it died
                o = sim.step(Action(int(np.argmax(horde.q(o)[i]))))
                r += DEMONS[i]["r"](o)
            xy.append(sim.get_state()[:2])
            pil.append(sim.obst.copy())
        paths[i, t], pillars[i, t], score[i, t] = np.array(xy), np.array(pil), r / STEPS

fig, axes = plt.subplots(
    len(CTRL), len(SNAPS), figsize=(2 * len(SNAPS), 2 * len(CTRL)), squeeze=False
)
artists = []
for row, i in enumerate(CTRL):
    for col, t in enumerate(SNAPS):
        ax = axes[row, col]
        ax.set(xlim=(0, ARENA), ylim=(0, ARENA), aspect="equal", xticks=[], yticks=[])
        ax.set_facecolor("#f8fafc")
        if row == 0:
            ax.set_title(f"{t:,} steps", fontsize=10)
        if col == 0:
            ax.set_ylabel(DEMONS[i]["name"].replace(" [ctrl]", ""), fontsize=10)
        ax.plot(*CURR_LIGHTS.T, "*", ms=9, color="#facc15", mec="#334155", mew=0.5)
        for zone, col_ in ((CHARGER, "#22c55e"), (TRAP, "#ef4444")):
            if zone:
                ax.add_patch(plt.Circle(zone, ZONE_R, color=col_, alpha=0.3, lw=0))
        discs = [
            plt.Circle(p[:2], p[2], fc="#fb923c" if PILLAR_VEL[k].any() else "#94a3b8")
            for k, p in enumerate(pillars[i, t][0])
        ]
        for d in discs:
            ax.add_patch(d)
        (trail,) = ax.plot([], [], lw=1, color="#2563eb")
        (dot,) = ax.plot([], [], "o", ms=4, color="#f43f5e")
        ax.text(
            0.04, 0.04, f"{score[i, t]:.2f}/step", transform=ax.transAxes, fontsize=7
        )
        artists.append((i, t, trail, dot, discs))
fig.suptitle(
    f"{WORLD}: every skill from the same start\nas training goes on", fontsize=11
)
fig.tight_layout(rect=(0, 0, 1, 0.97))  # room for the title

out = f"docs/figures/learning_{WORLD}"
with PillowWriter(fps=20).saving(fig, out + ".gif", dpi=60) as writer:
    for s in range(EVERY, STEPS + 1, EVERY):
        for i, t, trail, dot, discs in artists:
            trail.set_data(*paths[i, t][:s].T)
            dot.set_data(*paths[i, t][s - 1 : s].T)
            for d, p in zip(discs, pillars[i, t][s - 1]):
                d.center = p[:2]
        writer.grab_frame()
fig.savefig(out + ".png", dpi=80)  # the last frame: whole paths, for the report
print("wrote", out + ".gif", out + ".png")
