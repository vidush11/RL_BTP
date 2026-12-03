"""
Implements the research paper: Successor Features for Transfer in Reinforcement Learning
GPI over various policies: we combine returns from an policy to immediately get q(s,a) values for that policy on new combine rewards without any new training
Then take argmax over all policies.
i.e GPI action = the action with the highest task value under any of the policies

Author: Vidush Jindal (jindalv)
"""

import logging

import numpy as np

from demons import DEMONS
from env import CHARGER, N_ACTIONS, TRAP_NEAR, Action, Robot
from horde import Horde
from main import CTRL_STEPS, EVAL_STARTS

# the rewards a task can weigh (the columns of VALUE) and the policies GPI follows (the rows,
# one control demon each): those of every world, then those of the worlds with the zones
REWARDS = ["light", "spin", "avoid", "velocity", "bump"]
NAMES = ["seek", "spin", "avoid"]
if CHARGER:
    REWARDS += ["charge", "trap_saf", "light-on-left", "wall-on-right", "valet-park"]
    NAMES += ["charger", "trap_saf", "light-on-left", "wall-on-right", "valet-park"]

# demon index: row = policy followed, column = reward (all 8 x 10, as in the zone worlds)
VALUE = np.array(
    [
        [4, 7, 8, 9, 10, 24, 25, 63, 64, 65],
        [11, 5, 12, 13, 14, 26, 27, 66, 67, 68],
        [15, 16, 6, 17, 18, 28, 29, 69, 70, 71],
        [30, 31, 32, 33, 34, 19, 35, 72, 73, 74],
        [36, 37, 38, 39, 40, 41, 20, 75, 76, 77],
        [42, 43, 44, 45, 46, 47, 48, 21, 78, 79],
        [49, 50, 51, 52, 53, 54, 55, 80, 22, 81],
        [56, 57, 58, 59, 60, 61, 62, 82, 83, 23],
    ]
)
# each policy's own reward: VALUE[i, OWN[i]] is its control demon
OWN = [0, 1, 2, 5, 6, 7, 8, 9]
# keep only the rows and columns this world has
VALUE, OWN = VALUE[: len(NAMES), : len(REWARDS)], OWN[: len(NAMES)]

# new tasks: a weight per reward, in REWARDS order
TASKS = {  # light, spin, avoid, velocity, bump
    "seek light safely": [1, 0, 0, 0, -2],
    "hide from the light, avoid obstacles": [-1, 0, 1, 0, 0],
    "move fast safely": [0, 0, 1, 1, 0],
    "spin safely": [0, 1, 0, 0, -2],
    "seek light, keep distance": [1, 0, 1, 0, 0],
    "seek light fast": [1, 0, 0, 1, 0],
    "spin in the dark": [-1, 1, 0, 0, 0],
    "spin and avoid": [0, 1, 1, 0, 0],
}
if CHARGER:
    # tasks with the zones
    TASKS |= {  # light, spin, avoid, velocity, bump, charge, trap_saf
        "charge safely": [0, 0, 0, 0, -2, 1, 0],
        "charge, avoid the trap": [0, 0, 0, 0, 0, 1, 3],
        "sunbathe, avoid the trap": [1, 0, 0, 0, 0, 0, 3],
        "night owl": [-1, 0, 0, 1, 0, 0, 0],  # keep moving in the dark
        "courier": [0, 0, 1, 1, 0, 1, 0],  # fast and clear of obstacles, then charge
        "pirouette on the charger": [0, 1, 0, 0, 0, 1, 0],
        "stealth charging": [-1, 0, 0, 0, -1, 1, 0],  # charge, unlit, no bumps
    }
    # tasks with the last three skills' rewards; light-on-left is about 10x smaller than the others
    TASKS |= {  # ..., light-on-left, wall-on-right, valet-park
        "circle the light safely": [0, 0, 0, 0, -2, 0, 0, 10, 0, 0],
        "patrol the walls, avoid the trap": [0, 0, 0, 0, 0, 0, 3, 0, 1, 0],
        "park in the dark": [-1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    }
    # every task gets 0 for the rewards it does not name
    TASKS = {task: w + [0] * (len(REWARDS) - len(w)) for task, w in TASKS.items()}
POLICIES = ["random"] + [n + " alone" for n in NAMES] + ["local demons", "GPI"]

if __name__ == "__main__":  # importable: onpolicy.py uses TASKS, VALUE
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler("results/gpi_log.txt", mode="w"),
            logging.StreamHandler(),
        ],
    )
    log = logging.info

    checkpoint = np.load("results/checkpoint.npz")
    horde = Horde(DEMONS)
    horde.theta = horde.vec(checkpoint["theta"])
    # demons for any polocy would have same reward functions hence 0
    reward_fns = [DEMONS[k]["r"] for k in VALUE[0]]  # in REWARDS order
    log(
        f"checkpoint step {int(checkpoint['t']):,} | {len(EVAL_STARTS)} starts x {CTRL_STEPS} steps"
    )

    for task, w in TASKS.items():
        w = np.array(w, dtype=float)
        log(f"\nTASK {task}: weights {dict(zip(REWARDS, w.tolist()))}")
        log(
            f"  {'policy':<22}{'task':>8}"
            + "".join(f"{r:>14}" for r in REWARDS)
            + "   (per step)"
        )

        for policy in POLICIES:
            # same action and sensor noise for every policy
            rng, sim = np.random.default_rng(0), Robot(seed=0)
            reward_sum = np.zeros(len(REWARDS))
            task_sum = 0.0
            for start in EVAL_STARTS:
                sim.set_state(start)
                obs = sim.obs()
                for _ in range(CTRL_STEPS):
                    q = horde.q(obs)  # value of every action for every demon
                    if policy == "random":
                        a = rng.integers(N_ACTIONS)
                    # old way: add the control demons' own values, each weighed by its own reward
                    elif policy == "local demons":
                        a = np.argmax(
                            sum(w[o] * q[VALUE[i, o]] for i, o in enumerate(OWN))
                        )
                    # GPI: each policy's value on the task (policies x actions), best of all
                    elif policy == "GPI":
                        # each policy's rewards weighed by current task
                        task_value = (q[VALUE] * w[None, :, None]).sum(1)
                        # task_value-> policies X actions
                        a = np.argmax(task_value.max(0))
                    else:  # one control demon alone
                        i = POLICIES.index(policy) - 1
                        a = np.argmax(q[VALUE[i, OWN[i]]])
                    obs = sim.step(Action(int(a)))
                    # each reward this step, and what this action earned on the task
                    rewards = np.array([r(obs) for r in reward_fns])
                    reward_sum += rewards
                    task_sum += w @ rewards
                    if obs[TRAP_NEAR]:
                        break  # died in the death trap: the remaining steps earn 0

            n_steps = len(EVAL_STARTS) * CTRL_STEPS
            per_step = reward_sum / n_steps
            log(
                f"  {policy:<22}{task_sum / n_steps:>8.3f}"
                + "".join(f"{v:>14.3f}" for v in per_step)
            )
