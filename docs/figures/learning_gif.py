"""One GIF per skill (control demon) showing how it learned: columns are the weights saved
during training (main.py SNAPS); every cell drives the robot greedily from the same start: the one of
the 100 evaluation starts (main.EVAL_STARTS) where that skill gained most from the first snapshot
(50k) to the last (3M). Each panel shows reward/step from this start and the average over all 100
starts from the training evaluation, so a lucky start cannot hide a skill that did not learn.
Run from the code folder, with the world of the run:
    WORLD=E3 PYTHONPATH=. python3 docs/figures/learning_gif.py ../code2-runs/runs/E3/seed0"""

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
from main import EVAL_STARTS
from worlds import ARENA, CHARGER, CURR_LIGHTS, PILLAR_VEL, TRAP, WORLD, ZONE_R

RUN = sys.argv[1]  # the run folder, with results/theta_<step>.npy
STEPS, EVERY = 250, 5  # steps driven per cell, steps per frame
CTRL = [i for i, d in enumerate(DEMONS) if d["pi"] is greedy and "follow" not in d]
# each skill's reward, as written in demons.py
REWARD = {
    "seek-light": "light_FL + light_FR",
    "spin": "|ang_vel| / 3",
    "avoid-obstacles": "1 - max(IR_F, IR_L, IR_R, IR_B) - bump",
    "seek-charger": "on_charger",
    "trap_saf": "1 - in_trap",
    "light-on-left": "min(light_FL, light_BL) * max(vel, 0)",
    "wall-on-right": "IR_R * max(vel, 0)",
}
# step 0 has all-zero weights; then every snapshot that exists so far
SNAPS = [0] + sorted(
    int(f[6:-4]) for f in os.listdir(f"{RUN}/results") if f.startswith("theta_")
)
# average reward/step over all 100 starts at every training evaluation (main.evaluate), per skill
PER = np.load(f"{RUN}/results/eval_per_start.npz")
AVG = dict(zip(PER["t"], PER["scores"].mean(2)))


def drive(i, start):
    """Skill i drives greedily from start with the weights now in horde: path, pillars, reward/step."""
    sim = Robot(seed=0)  # same sensor noise in every cell
    sim.set_state(start)
    o, xy, pil, r = sim.obs(), [], [], 0.0
    for _ in range(STEPS):
        if not o[TRAP_NEAR]:  # a dead robot stays where it died
            o = sim.step(Action(int(np.argmax(horde.q(o)[i]))))
            r += DEMONS[i]["r"](o)
        xy.append(sim.get_state()[:2])
        pil.append(sim.obst.copy())
    return np.array(xy), np.array(pil), r / STEPS


horde = Horde(DEMONS)
load = lambda t: horde.vec(np.load(f"{RUN}/results/theta_{t}.npy")) if t else horde.theta * 0
# each skill's start: the evaluation start where it gained most from the first snapshot to the last
gain = np.zeros((len(CTRL), len(EVAL_STARTS)))
for t, sign in ((SNAPS[1], -1), (SNAPS[-1], 1)):
    horde.theta = load(t)
    for row, i in enumerate(CTRL):
        for k, st in enumerate(EVAL_STARTS):
            gain[row, k] += sign * drive(i, st)[2]
START = {i: EVAL_STARTS[k] for i, k in zip(CTRL, gain.argmax(1))}

paths, pillars, score = {}, {}, {}  # per (demon, snapshot)
for t in SNAPS:
    horde.theta = load(t)
    for i in CTRL:
        paths[i, t], pillars[i, t], score[i, t] = drive(i, START[i])

os.makedirs(f"docs/figures/learning_{WORLD}", exist_ok=True)
for i in CTRL:  # one GIF per skill: its snapshots side by side
    name = DEMONS[i]["name"].replace(" [ctrl]", "")
    fig, axes = plt.subplots(1, len(SNAPS), figsize=(2.4 * len(SNAPS), 3.2))
    artists = []
    for ax, t in zip(axes, SNAPS):
        ax.set(xlim=(0, ARENA), ylim=(0, ARENA), aspect="equal", xticks=[], yticks=[])
        ax.set_facecolor("#f8fafc")
        avg = f"{AVG[t][CTRL.index(i)]:.2f}" if t in AVG else "-"
        ax.set_title(f"{t:,} steps\nthis start {score[i, t]:.2f}, all starts {avg}", fontsize=9)
        ax.plot(*CURR_LIGHTS.T, "*", ms=9, color="#facc15", mec="#334155", mew=0.5)
        for zone, col in ((CHARGER, "#22c55e"), (TRAP, "#ef4444")):
            if zone:
                ax.add_patch(plt.Circle(zone, ZONE_R, color=col, alpha=0.3, lw=0))
        discs = [
            plt.Circle(p[:2], p[2], fc="#fb923c" if PILLAR_VEL[k].any() else "#94a3b8")
            for k, p in enumerate(pillars[i, t][0])
        ]
        for d in discs:
            ax.add_patch(d)
        (trail,) = ax.plot([], [], lw=1, color="#2563eb")
        (dot,) = ax.plot([], [], "o", ms=4, color="#f43f5e")
        artists.append((t, trail, dot, discs))
    fig.suptitle(f"{WORLD}: {name},  reward = {REWARD[name]}", fontsize=12)
    fig.tight_layout()

    out = f"docs/figures/learning_{WORLD}/{name}"
    with PillowWriter(fps=20).saving(fig, out + ".gif", dpi=80) as writer:
        for s in range(EVERY, STEPS + 1, EVERY):
            for t, trail, dot, discs in artists:
                trail.set_data(*paths[i, t][:s].T)
                dot.set_data(*paths[i, t][s - 1 : s].T)
                for d, p in zip(discs, pillars[i, t][s - 1]):
                    d.center = p[:2]
            writer.grab_frame()
    fig.savefig(out + ".png", dpi=100)  # the last frame: whole paths, for the report
    plt.close(fig)
    print("wrote", out + ".gif", out + ".png")
