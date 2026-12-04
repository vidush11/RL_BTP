"""
The questions. Each demon is just four functions (pi, gamma, rewards, terminal reward fn).

This is the essence of the paper: the learning machinery does not change, only
these four functions.
We can easily learn a new question or policy by adding a dictionary here

Author: Vidush Jindal(jindalv)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from env import (
    ANG_VEL,
    BUMP,
    CHARGE,
    CHARGER,
    IR_B,
    IR_F,
    IR_R,
    LIGHT_BL,
    LIGHT_BR,
    LIGHT_FL,
    LIGHT_FR,
    N_ACTIONS,
    TRAP_NEAR,
    VEL,
    Action,
)


def fixed(a: Action) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """
     a prediction demon: always the same action

    :param a: _description_
    :type a: Action
    :return: _description_
    :rtype: Callable[[np.ndarray, np.ndarray], np.ndarray]
    """

    p = np.zeros(N_ACTIONS)
    p[a] = 1.0
    return lambda obs, q: p


def greedy(obs: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Returns a stochastic policy pi wrt state action values.
    Every action keeps some probability, so rho is never 0 and traces fade instead
    of being cut.

    :param obs: observation of robot
    :type obs: np.ndarray
    :param q: the state action values
    :type q: np.ndarray
    :return: probability of each action, proportional to exp(q / 0.1)
    :rtype: np.ndarray
    """
    p = np.exp(
        (q - q.max()) / 0.1
    )  # temperature 0.1: best in the sweep; minus max avoids overflow
    return p / p.sum()


ZERO = lambda obs: 0.0

DEMONS = [
    # Prediction Demon: How many steps until I hit something, if I just keep driving forward?
    # r=1 per step and gamma=0 at the wall makes the return a step count.
    dict(
        name="steps-to-obstacle",
        pi=fixed(Action.FORWARD),
        r=lambda obs: 1.0,
        z=ZERO,
        # episode ends (gamma=0) when the wall is close ahead OR we bumped into it.
        # Checking IR_F alone is not enough: hitting a wall at a shallow angle makes
        # the robot slide along it while the forward ray never gets close, so the
        # "episode" dragged on for hundreds of steps and made the targets very noisy.
        gamma=lambda obs: 0.0 if obs[IR_F] > 0.6 or obs[BUMP] else 1.0,
        lam=0.4,
        alpha=0.3,
        beta=0.001,
    ),
    # Prediction Demon: How many steps do I need to come to a stop?
    # Change env.friction mid-run and watch this one adapt (Figure 3).
    dict(
        name="steps-to-stop",
        pi=fixed(Action.STOP),
        r=lambda obs: 1.0,
        z=ZERO,
        gamma=lambda obs: 0.0 if abs(obs[VEL]) < 0.03 else 1.0,
        lam=0.4,
        alpha=0.3,  # tried 0.1: learned slower and ended up worse (error 5.7 vs 4.6)
        beta=0.001,
    ),
    # Prediction Demon: How much light will I accumulate if I drive forward?  A discounted
    # sensor prediction -- the "nexting" flavour of GVF.
    dict(
        name="light-if-forward",
        pi=fixed(Action.FORWARD),
        # total light seen by all four light sensors; largest close to the light
        r=lambda obs: obs[LIGHT_FL : LIGHT_BR + 1].sum(),
        z=ZERO,
        gamma=lambda o: 0.9,
        lam=0.4,
        alpha=0.2,
        beta=0.001,
    ),
    # Prediction Demon: Am I about to bump? If I keep running forward.
    # A discounted probability of collision.
    dict(
        name="bump-soon",
        pi=fixed(Action.FORWARD),
        r=lambda obs: obs[BUMP],
        z=ZERO,
        gamma=lambda o: 0.8,
        lam=0.4,
        alpha=0.2,
        beta=0.001,
    ),
    # Control demon: learn a policy that maximises the light sensor.
    dict(
        name="seek-light [ctrl]",
        pi=greedy,
        r=lambda obs: obs[LIGHT_FL]
        + obs[LIGHT_FR],  # front light only, so turning toward it pays
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,  # sweep (tests/sweep_alpha_lambda): 4.5x random vs 1.4x at 0.03
        beta=0.01,
    ),
    # Control demon: maximise angular velocity, i.e. learn to spin (Section 5.2).
    dict(
        name="spin [ctrl]",
        pi=greedy,
        r=lambda o: abs(o[ANG_VEL]) / 3.0,
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    # Control demon: keep away from the nearest obstacle in any of the four directions.
    dict(
        name="avoid-obstacles [ctrl]",
        pi=greedy,
        r=lambda o: 1.0 - o[IR_F : IR_B + 1].max() - o[BUMP],
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,  # sweep: 1.74x random vs 1.53x at 0.03; 0.3 collapses with lam 0.3
        beta=0.01,
    ),
    # Successor features for GPI: Each demon below predicts one reward while
    # following other control demon's policy (follow = index of that control demon above).
    # Following seek-light (4): rewards collected on the way
    dict(
        name="seek-light | spin",
        follow=4,
        pi=greedy,
        r=lambda o: abs(o[ANG_VEL]) / 3.0,
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    dict(
        name="seek-light | avoid",
        follow=4,
        pi=greedy,
        r=lambda o: 1.0 - o[IR_F : IR_B + 1].max() - o[BUMP],
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    dict(
        name="seek-light | velocity",
        follow=4,
        pi=greedy,
        r=lambda o: o[VEL],  # signed: forward +, reverse -
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    dict(
        name="seek-light | bump",
        follow=4,
        pi=greedy,
        r=lambda o: o[BUMP],
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    # Following spin (5): rewards collected on the way
    dict(
        name="spin | seek-light",
        follow=5,
        pi=greedy,
        r=lambda obs: obs[LIGHT_FL] + obs[LIGHT_FR],
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    dict(
        name="spin | avoid",
        follow=5,
        pi=greedy,
        r=lambda o: 1.0 - o[IR_F : IR_B + 1].max() - o[BUMP],
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    dict(
        name="spin | velocity",
        follow=5,
        pi=greedy,
        r=lambda o: o[VEL],  # signed: forward +, reverse -
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    dict(
        name="spin | bump",
        follow=5,
        pi=greedy,
        r=lambda o: o[BUMP],
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    # Following avoid (6): rewards collected on the way
    dict(
        name="avoid | seek-light",
        follow=6,
        pi=greedy,
        r=lambda obs: obs[LIGHT_FL] + obs[LIGHT_FR],
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    dict(
        name="avoid | spin",
        follow=6,
        pi=greedy,
        r=lambda o: abs(o[ANG_VEL]) / 3.0,
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    dict(
        name="avoid | velocity",
        follow=6,
        pi=greedy,
        r=lambda o: o[VEL],  # signed: forward +, reverse -
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
    dict(
        name="avoid | bump",
        follow=6,
        pi=greedy,
        r=lambda o: o[BUMP],
        z=ZERO,
        gamma=lambda o: 0.95,
        lam=0.3,
        alpha=0.1,
        beta=0.01,
    ),
]

# some more skills and cumulants
# Cumulants ("higher is better"):
#   charge     1 on the charging spot, else 0            trap_saf  0 in the death trap, else 1
#   light-on-left  light on the left while driving forward   (circle a light counter-clockwise)
#   wall-on-right  wall on the right while driving forward   (follow a wall with the right hand)
# The charger and the trap are felt only when standing on them, so every demon about them (the
# seek-charger and trap_saf skills, and every demon predicting charge or trap_saf) looks ~100 steps
# ahead (gamma 0.99) instead of ~20 (0.95): far enough to find the charger, or keep away from the
# trap, across the 6 m arena.
# Indices: 19 seek-charger, 20 trap_saf, 21 light-on-left, 22 wall-on-right (control demons),
# then the successor demons "<policy> | <cumulant>" for the policies seek-light (4), spin (5),
# avoid (6), seek-charger (19) and trap_saf (20), and (41-54) for light-on-left (21) and
# wall-on-right (22) on all 7 cumulants; then (55-66) every policy on the cumulants of
# light-on-left and wall-on-right.

# if charger or trap is present
if CHARGER:
    DEMONS += [
        dict(
            name="seek-charger [ctrl]",
            pi=greedy,
            r=lambda o: o[CHARGE],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="trap_saf [ctrl]",
            pi=greedy,
            r=lambda o: 1.0 - o[TRAP_NEAR],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="light-on-left [ctrl]",
            pi=greedy,
            r=lambda o: min(o[LIGHT_FL], o[LIGHT_BL]) * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="wall-on-right [ctrl]",
            pi=greedy,
            r=lambda o: o[IR_R] * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-light | charge",
            follow=4,
            pi=greedy,
            r=lambda o: o[CHARGE],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-light | trap_saf",
            follow=4,
            pi=greedy,
            r=lambda o: 1.0 - o[TRAP_NEAR],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="spin | charge",
            follow=5,
            pi=greedy,
            r=lambda o: o[CHARGE],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="spin | trap_saf",
            follow=5,
            pi=greedy,
            r=lambda o: 1.0 - o[TRAP_NEAR],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="avoid | charge",
            follow=6,
            pi=greedy,
            r=lambda o: o[CHARGE],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="avoid | trap_saf",
            follow=6,
            pi=greedy,
            r=lambda o: 1.0 - o[TRAP_NEAR],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-charger | light",
            follow=19,
            pi=greedy,
            r=lambda o: o[LIGHT_FL] + o[LIGHT_FR],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-charger | spin",
            follow=19,
            pi=greedy,
            r=lambda o: abs(o[ANG_VEL]) / 3.0,
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-charger | avoid",
            follow=19,
            pi=greedy,
            r=lambda o: 1.0 - o[IR_F : IR_B + 1].max() - o[BUMP],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-charger | velocity",
            follow=19,
            pi=greedy,
            r=lambda o: o[VEL],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-charger | bump",
            follow=19,
            pi=greedy,
            r=lambda o: o[BUMP],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-charger | trap_saf",
            follow=19,
            pi=greedy,
            r=lambda o: 1.0 - o[TRAP_NEAR],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="trap_saf | light",
            follow=20,
            pi=greedy,
            r=lambda o: o[LIGHT_FL] + o[LIGHT_FR],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="trap_saf | spin",
            follow=20,
            pi=greedy,
            r=lambda o: abs(o[ANG_VEL]) / 3.0,
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="trap_saf | avoid",
            follow=20,
            pi=greedy,
            r=lambda o: 1.0 - o[IR_F : IR_B + 1].max() - o[BUMP],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="trap_saf | velocity",
            follow=20,
            pi=greedy,
            r=lambda o: o[VEL],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="trap_saf | bump",
            follow=20,
            pi=greedy,
            r=lambda o: o[BUMP],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="trap_saf | charge",
            follow=20,
            pi=greedy,
            r=lambda o: o[CHARGE],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="light-on-left | light",
            follow=21,
            pi=greedy,
            r=lambda o: o[LIGHT_FL] + o[LIGHT_FR],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="light-on-left | spin",
            follow=21,
            pi=greedy,
            r=lambda o: abs(o[ANG_VEL]) / 3.0,
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="light-on-left | avoid",
            follow=21,
            pi=greedy,
            r=lambda o: 1.0 - o[IR_F : IR_B + 1].max() - o[BUMP],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="light-on-left | velocity",
            follow=21,
            pi=greedy,
            r=lambda o: o[VEL],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="light-on-left | bump",
            follow=21,
            pi=greedy,
            r=lambda o: o[BUMP],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="light-on-left | charge",
            follow=21,
            pi=greedy,
            r=lambda o: o[CHARGE],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="light-on-left | trap_saf",
            follow=21,
            pi=greedy,
            r=lambda o: 1.0 - o[TRAP_NEAR],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="wall-on-right | light",
            follow=22,
            pi=greedy,
            r=lambda o: o[LIGHT_FL] + o[LIGHT_FR],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="wall-on-right | spin",
            follow=22,
            pi=greedy,
            r=lambda o: abs(o[ANG_VEL]) / 3.0,
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="wall-on-right | avoid",
            follow=22,
            pi=greedy,
            r=lambda o: 1.0 - o[IR_F : IR_B + 1].max() - o[BUMP],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="wall-on-right | velocity",
            follow=22,
            pi=greedy,
            r=lambda o: o[VEL],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="wall-on-right | bump",
            follow=22,
            pi=greedy,
            r=lambda o: o[BUMP],
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="wall-on-right | charge",
            follow=22,
            pi=greedy,
            r=lambda o: o[CHARGE],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="wall-on-right | trap_saf",
            follow=22,
            pi=greedy,
            r=lambda o: 1.0 - o[TRAP_NEAR],
            z=ZERO,
            gamma=lambda o: 0.99,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-light | light-on-left",
            follow=4,
            pi=greedy,
            r=lambda o: min(o[LIGHT_FL], o[LIGHT_BL]) * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-light | wall-on-right",
            follow=4,
            pi=greedy,
            r=lambda o: o[IR_R] * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="spin | light-on-left",
            follow=5,
            pi=greedy,
            r=lambda o: min(o[LIGHT_FL], o[LIGHT_BL]) * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="spin | wall-on-right",
            follow=5,
            pi=greedy,
            r=lambda o: o[IR_R] * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="avoid | light-on-left",
            follow=6,
            pi=greedy,
            r=lambda o: min(o[LIGHT_FL], o[LIGHT_BL]) * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="avoid | wall-on-right",
            follow=6,
            pi=greedy,
            r=lambda o: o[IR_R] * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-charger | light-on-left",
            follow=19,
            pi=greedy,
            r=lambda o: min(o[LIGHT_FL], o[LIGHT_BL]) * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="seek-charger | wall-on-right",
            follow=19,
            pi=greedy,
            r=lambda o: o[IR_R] * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="trap_saf | light-on-left",
            follow=20,
            pi=greedy,
            r=lambda o: min(o[LIGHT_FL], o[LIGHT_BL]) * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="trap_saf | wall-on-right",
            follow=20,
            pi=greedy,
            r=lambda o: o[IR_R] * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="light-on-left | wall-on-right",
            follow=21,
            pi=greedy,
            r=lambda o: o[IR_R] * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
        dict(
            name="wall-on-right | light-on-left",
            follow=22,
            pi=greedy,
            r=lambda o: min(o[LIGHT_FL], o[LIGHT_BL]) * max(o[VEL], 0.0),
            z=ZERO,
            gamma=lambda o: 0.95,
            lam=0.3,
            alpha=0.1,
            beta=0.01,
        ),
    ]

# the death trap ends every demon's episode (gamma = 0), as hitting the wall does for demon 0
if CHARGER:
    for d in DEMONS:
        d["gamma"] = lambda o, g=d["gamma"]: 0.0 if o[TRAP_NEAR] else g(o)
