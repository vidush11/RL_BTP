"""
Various worlds for simulation
Author: Vidush Jindal (jindalv)
"""

import os

import numpy as np

# pillars of the 6 x 6 m worlds, (x, y, radius)
PILLARS = [
    [1.9, 4.1, 0.25],
    [4.2, 1.9, 0.3],
    [1.2, 1.4, 0.3],
    [5.0, 4.3, 0.3],
    [3.9, 3.7, 0.25],
]
LIGHTS = [[0.8, 5.2], [5.4, 2.9], [1.0, 0.5]]  # three lights in the 6 x 6 m worlds
WORLDS = {
    # E0: small 3X3 arena, one light and two pillars
    "E0": dict(
        arena=3.0, lights=[[0.4, 2.6]], pillars=[[0.95, 2.05, 0.25], [2.1, 0.95, 0.3]]
    ),
    # E1: 6X6 arena, three lights, 2 pillars
    "E1": dict(arena=6.0, lights=LIGHTS, pillars=[[1.9, 4.1, 0.25], [4.2, 1.9, 0.3]]),
    # E2: 6X6 arena, 3 lights, 5 pillars
    "E2": dict(arena=6.0, lights=LIGHTS, pillars=PILLARS),
    # E3: 6X6 arena, 3 lights, 5 pillars,  1 charging spot, 1 death trap
    "E3": dict(
        arena=6.0, lights=LIGHTS, pillars=PILLARS, charger=[5.2, 5.2], trap=[3.0, 1.2]
    ),
    # E4: 6X6 arena, 3 lights, 3 static pillars, 2 moving pillars  1 charging spot, 1 death trap
    "E4": dict(
        arena=6.0,
        lights=LIGHTS,
        pillars=[
            [1.5, 2.9, 0.25],
            [4.0, 2.0, 0.3],
            [1.2, 1.4, 0.3],
            [5.0, 4.3, 0.3],
            [2.0, 4.4, 0.25],
        ],
        charger=[5.2, 5.2],
        trap=[3.0, 1.2],
        velocity=[[0.1, 0], [0, 0.12], [0, 0], [0, 0], [0, 0]],
        # each sliding pillar: its lowest and its highest end point
        slide={0: [[0.3, 2.9], [3.0, 2.9]], 1: [[4.0, 0.4], [4.0, 4.8]]},
    ),
}

# the world of this run
WORLD = os.environ.get("WORLD", "E0")
w = WORLDS[WORLD]

# arena length and width
ARENA = w["arena"]
CURR_LIGHTS = np.array(w["lights"])

CURR_PILLARS = np.array(w["pillars"])
# Pillars * (x_vel, y_vel)
PILLAR_VEL = np.array(w.get("velocity", np.zeros((len(CURR_PILLARS), 2))))

# a pillar turns round when it leaves [PILLAR_LO, PILLAR_HI]
# At two end points of its slide or radius, arena-radius
PILLAR_LO = np.repeat(CURR_PILLARS[:, 2:], 2, axis=1)
PILLAR_HI = ARENA - PILLAR_LO
for i, (lo, hi) in w.get("slide", {}).items():
    PILLAR_LO[i], PILLAR_HI[i] = np.maximum(lo, PILLAR_LO[i]), np.minimum(
        hi, PILLAR_HI[i]
    )

# charging spot and death trap: centre (x, y), or None in worlds without them
CHARGER, TRAP = w.get("charger"), w.get("trap")
ZONE_R = 0.5  # radius of charger, trap
