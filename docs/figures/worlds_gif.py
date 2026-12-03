"""GIF of the five worlds (to scale) with the robot driven by the sticky-random behaviour.
Run from the code folder: PYTHONPATH=. python3 docs/figures/worlds_gif.py"""

import importlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter

import env
import worlds

STEPS, EVERY, TAIL = 600, 3, 90  # steps simulated, steps per frame, trail length in steps
BG, FLOOR, INK = "white", "#f8fafc", "#1e293b"
paths, pillars, lanes = {}, {}, {}
for w in worlds.WORLDS:
    os.environ["WORLD"] = w
    worlds = importlib.reload(worlds)  # the world is read when worlds is imported
    env = importlib.reload(env)
    rng, robot, prev, st, pil = np.random.default_rng(0), env.Robot(seed=0), 0, [], []
    for _ in range(STEPS):
        p = np.full(5, 0.04)
        p[prev] += 0.8  # sticky random: repeat the last action with probability 0.8
        prev = rng.choice(5, p=p)
        robot.step(env.Action(prev))
        st.append(robot.get_state()[:3])  # x, y, heading
        pil.append(robot.obst[:, :2].copy())  # where the pillars are at this step
    paths[w], pillars[w] = np.array(st), np.array(pil)
    lanes[w] = {i: (env.PILLAR_LO[i], env.PILLAR_HI[i]) for i in range(len(pil[0])) if env.PILLAR_VEL[i].any()}

sizes = [worlds.WORLDS[w]["arena"] for w in paths]
fig, axes = plt.subplots(1, 5, figsize=(20, 4.9), width_ratios=sizes, facecolor=BG)
artists = []
for ax, w in zip(axes, paths):
    W = worlds.WORLDS[w]
    A = W["arena"]
    ax.set(xlim=(0, A), ylim=(0, A), aspect="equal", xticks=[], yticks=[], facecolor=FLOOR)
    for side in ax.spines.values():
        side.set_color("#94a3b8")
        side.set_linewidth(2)
    sub = f"{A:g} m  ·  {len(W['lights'])} light{'s' * (len(W['lights']) > 1)}  ·  {len(W['pillars'])} pillars"
    ax.set_title(f"{w}\n{sub}" + ("  ·  2 sliding" if "slide" in W else ""), color=INK, fontsize=10)
    for lamp in W["lights"]:  # a soft glow around each light
        for rad, a in ((A / 6, 0.07), (A / 10, 0.1), (A / 18, 0.18)):
            ax.add_patch(plt.Circle(lamp, rad, color="#facc15", alpha=a, lw=0))
        ax.plot(*lamp, "*", ms=15, color="#facc15", mec="#334155", mew=0.8, zorder=3)
    for key, col in (("charger", "#22c55e"), ("trap", "#ef4444")):
        if key in W:
            ax.add_patch(plt.Circle(W[key], env.ZONE_R, color=col, alpha=0.25, lw=0))  # the zone itself
            ax.plot(*W[key], "s" if key == "charger" else "X", ms=11, color=col, mec="#334155", mew=1, zorder=3)
    for i, (lo, hi) in lanes[w].items():  # dashed line along each pillar's slide
        ax.plot([lo[0], hi[0]], [lo[1], hi[1]], "--", color="#fb923c", lw=1.3, alpha=0.8, zorder=1)
    discs = [
        plt.Circle(p[:2], p[2], fc="#fb923c" if i in lanes[w] else "#94a3b8", ec="#475569", lw=1.2, zorder=2)
        for i, p in enumerate(W["pillars"])
    ]
    for d in discs:
        ax.add_patch(d)
    (trail,) = ax.plot([], [], lw=1.4, color="#2563eb", alpha=0.75, zorder=3)
    arrow = ax.quiver([0], [0], [1], [0], color="#f43f5e", scale=26, width=0.01, headwidth=4, zorder=5)
    (dot,) = ax.plot([], [], "o", ms=9, color="#f43f5e", mec="#334155", mew=1.2, zorder=4)
    artists.append((trail, dot, arrow, discs))
handles = [
    plt.Line2D([], [], marker="*", ls="", color="#facc15", mec="#334155", ms=12),
    plt.Line2D([], [], marker="s", ls="", color="#22c55e", mec="#334155", ms=9),
    plt.Line2D([], [], marker="X", ls="", color="#ef4444", mec="#334155", ms=10),
    plt.Line2D([], [], marker="o", ls="", color="#fb923c", mec="#334155", ms=10),
    plt.Line2D([], [], marker="o", ls="", color="#f43f5e", mec="#334155", ms=8),
]
labels = ["light", "charging spot, 0.5 m (E3, E4)", "death trap, 0.5 m (E3, E4)", "sliding pillar (E4)", "robot (random driving)"]
leg = fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=10)
for txt in leg.get_texts():
    txt.set_color(INK)
fig.tight_layout(rect=(0, 0.07, 1, 0.9))

with PillowWriter(fps=25).saving(fig, "docs/figures/worlds.gif", dpi=90) as writer:
    for t in range(EVERY, STEPS + 1, EVERY):
        for (trail, dot, arrow, discs), w in zip(artists, paths):
            x, y, th = paths[w][t - 1]
            tail = paths[w][max(0, t - TAIL) : t]
            trail.set_data(tail[:, 0], tail[:, 1])
            dot.set_data([x], [y])
            arrow.set_offsets([[x, y]])
            arrow.set_UVC([np.cos(th)], [np.sin(th)])
            for disc, centre in zip(discs, pillars[w][t - 1]):
                disc.center = centre
        writer.grab_frame()
