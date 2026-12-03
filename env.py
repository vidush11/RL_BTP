"""
A simulated multi-sensor robot in a square arena.
Author: Vidush Jindal (jindalv)
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from worlds import ARENA  # the world picked for this run, see worlds.py
from worlds import (
    CHARGER,
    CURR_LIGHTS,
    CURR_PILLARS,
    PILLAR_HI,
    PILLAR_LO,
    PILLAR_VEL,
    TRAP,
    ZONE_R,
)


class Action(IntEnum):
    """Actions that robot can take"""

    FORWARD = 0
    BACKWARD = 1
    LEFT = 2
    RIGHT = 3
    STOP = 4


N_ACTIONS = 5
# sensor ranges grow with the arena so the larger world is still learnable
S = ARENA / 3.0

# observation layout -- index these constants, never raw numbers
IR_F, IR_L, IR_R, IR_B = range(4)  # infrared: front, left, right, back
LIGHT_FL, LIGHT_FR, LIGHT_BL, LIGHT_BR = range(4, 8)  # light: the four diagonals
VEL, ANG_VEL, BUMP, COMPASS_X, COMPASS_Y = range(8, 13)
CHARGE, TRAP_NEAR = 13, 14  # zero for worlds without charge, trap
N_SENSORS = 15


class Robot:
    """Simulates a robot"""

    DT = 0.5  # 500 ms step, as in the paper's light-seeking experiment

    # friction is per step: 0.41 per 0.5 s step = same slowing as 0.10 per 0.1 s (1 - 0.9**5)
    def __init__(self, seed: int = 0, friction: float = 0.41):
        self.rng = np.random.default_rng(seed)
        self.friction = friction  # change this mid-run to switch "floor surface"
        self.x, self.y, self.th = ARENA / 2, ARENA / 2, 0.0
        self.v = self.w = self.bump = 0.0
        self.obst, self.pv = CURR_PILLARS.copy(), PILLAR_VEL.copy()

    def get_state(self) -> tuple[float, float, float, float, float, float]:
        """Returns the state of robot

        :return: State of robot
        :rtype: tuple[float, float, float, float, float, float]
        """
        # the robot, then the pillar positions and velocities, so a saved state replays exactly
        return (
            self.x,
            self.y,
            self.th,
            self.v,
            self.w,
            self.bump,
            *self.obst[:, :2].ravel(),
            *self.pv.ravel(),
        )

    def set_state(self, s: tuple[float, ...]) -> None:
        """Sets the state to given state

        :param s: state to set to
        :type s: tuple[float, float, float, float, float, float]
        """
        self.x, self.y, self.th, self.v, self.w, self.bump = s[:6]
        if (
            len(s) > 6
        ):  # a state with the pillars; a plain 6-tuple leaves them where they are
            n = len(self.obst)
            self.obst[:, :2] = np.reshape(s[6 : 6 + 2 * n], (n, 2))
            self.pv = np.reshape(s[6 + 2 * n :], (n, 2))

    def obs(self) -> np.ndarray:
        """
        Returns distance to the nearest wall along a ray, then squash into proximity (IR sensor)
        Real IR sensors return a large value when something is close and fall off nonlinearly.

        :return: the sensor data
        :rtype: np.ndarray
        """

        def prox(rel):
            dx, dy = np.cos(self.th + rel), np.sin(
                self.th + rel
            )  # dx and dy are unit vectors along self.th+rel direction
            t = np.inf
            if abs(dx) > 1e-9:
                t = min(t, ((ARENA - self.x) if dx > 0 else -self.x) / dx)
            if abs(dy) > 1e-9:
                t = min(t, ((ARENA - self.y) if dy > 0 else -self.y) / dy)
            # ray-circle intersection: solve |p + t*d - c| = r for the nearest t > 0
            for cx, cy, r in self.obst:
                fx, fy = self.x - cx, self.y - cy
                b = fx * dx + fy * dy
                disc = b * b - (fx * fx + fy * fy - r * r)
                if disc >= 0 and -b - np.sqrt(disc) > 0:
                    t = min(t, -b - np.sqrt(disc))
            return float(np.exp(-t / (0.6 * S)))
            # t is always positive

        angles = np.array(
            [np.pi / 4, -np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4]
        )  # FL, FR, BL, BR
        light = np.zeros(4)  # every light adds to the same four sensors
        for lamp in CURR_LIGHTS:
            d = lamp - np.array([self.x, self.y])
            dist = float(np.linalg.norm(d))
            u = d / (dist + 1e-9)  # unit vector towards this light
            brightness = (
                0.25 * S**2 / (0.25 * S**2 + dist**2)
            )  # inverse square, softened inside ~0.5 m
            facing = [
                max(0.0, float(np.cos(self.th + a) * u[0] + np.sin(self.th + a) * u[1]))
                for a in angles
            ]
            # a pillar blocks if the line passes through it and it lies between robot and light
            c = self.obst[:, :2] - [
                self.x,
                self.y,
            ]  # pillar centres relative to the robot
            s = (
                c @ u
            )  # distance along the robot->light line to the point closest to each pillar
            perp = np.linalg.norm(
                c - s[:, None] * u, axis=1
            )  # pillar centre to the line
            brightness *= float(
                not np.any((perp < self.obst[:, 2]) & (s > 0) & (s < dist))
            )
            light += np.array(facing) * brightness
        # IR sensors have a beam, not a single ray (a real IR LED lights a cone): each
        # reading is a weighted average of 5 rays across +-40 degrees, strongest in the
        # middle.
        beam = np.radians([-40.0, -20.0, 0.0, 20.0, 40.0])
        w = np.cos(beam) / np.cos(beam).sum()
        o = np.array(
            [
                w @ [prox(k) for k in beam],  # IR front
                w @ [prox(np.pi / 2 + k) for k in beam],  # IR left
                w @ [prox(-np.pi / 2 + k) for k in beam],  # IR right
                w @ [prox(np.pi + k) for k in beam],  # IR back
                light[0],  # light front-left
                light[1],  # light front-right
                light[2],  # light back-left
                light[3],  # light back-right
                self.v,
                self.w,
                self.bump,  # has the robot bumped into a wall or pillar
                np.cos(self.th),
                np.sin(self.th),
                0.0,  # on the charging spot, set below
                0.0,  # in the death trap, set below
            ]
        )
        o += self.rng.normal(0, 0.005, N_SENSORS)  # every sensor is noisy
        # except the three switches: bump, and whether we stand on the charger / in the trap
        o[BUMP] = self.bump
        o[CHARGE] = float(
            bool(CHARGER)
            and np.hypot(self.x - CHARGER[0], self.y - CHARGER[1]) < ZONE_R
        )
        o[TRAP_NEAR] = float(
            bool(TRAP) and np.hypot(self.x - TRAP[0], self.y - TRAP[1]) < ZONE_R
        )
        return o

    def step(self, a: Action) -> np.ndarray:
        """Steps the robot according to mentioned action

        :param a: one of the action from valid actions
        :type a: Action
        :return: the observation of robot
        :rtype: tuple[float, float, float, float, float, float]
        """
        # pillars slide at constant velocity and turn round at the end of their slide
        new = self.obst[:, :2] + self.pv * self.DT
        # turn is pillars*(x,y)
        # if along x or y axis it cross its thershold
        turn = ((new < PILLAR_LO) | (new > PILLAR_HI)).any(1)
        self.pv[turn] *= -1
        self.obst[~turn, :2] = new[~turn]
        if a == Action.FORWARD:
            self.v += 0.8 * self.DT
        elif a == Action.BACKWARD:
            self.v -= 0.8 * self.DT
        elif a == Action.LEFT:
            self.w += 3.0 * self.DT
        elif a == Action.RIGHT:
            self.w -= 3.0 * self.DT
        self.v *= 1 - self.friction  # STOP just coasts to a halt
        self.w *= 1 - self.friction
        self.v = float(np.clip(self.v, -0.6, 0.6))
        self.w = float(np.clip(self.w, -3.0, 3.0))

        self.th += self.w * self.DT
        nx = self.x + self.v * np.cos(self.th) * self.DT
        ny = self.y + self.v * np.sin(self.th) * self.DT
        m, self.bump = 0.12, 0.0
        if not (m <= nx <= ARENA - m and m <= ny <= ARENA - m):
            self.bump, self.v = 1.0, 0.0  # hit a wall, keep going
            nx, ny = np.clip(nx, m, ARENA - m), np.clip(ny, m, ARENA - m)
        if np.any(
            np.hypot(nx - self.obst[:, 0], ny - self.obst[:, 1]) < self.obst[:, 2] + m
        ):
            self.bump, self.v = 1.0, 0.0  # hit a pillar: blocked, stay where we were
            nx, ny = self.x, self.y
        self.x, self.y = float(nx), float(ny)
        return self.obs()
