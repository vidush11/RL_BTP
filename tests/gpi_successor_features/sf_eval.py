"""Successor-demon accuracy on the 3M checkpoint, scored once on many states.

For each policy i (seek, spin, avoid) and reward j: predicted value sum_b pi_i(b) psi_ij(b)
vs the discounted return of rollouts under pi_i. One rollout gives all 5 rewards at once.
Run from this folder: PYTHONPATH=../.. python3 -u sf_eval.py > sf_eval.txt
"""

import numpy as np

from demons import DEMONS
from env import N_ACTIONS, Action, Robot
from horde import Horde

N_STATES, N_ROLL, HORIZON, GAMMA = 200, 5, 400, 0.95  # all 15 demons use gamma 0.95
REWARDS = ["light", "spin", "avoid", "velocity", "bump"]
VALUE = np.array([[4, 7, 8, 9, 10], [11, 5, 12, 13, 14], [15, 16, 6, 17, 18]])  # as gpi.py

ck = np.load("checkpoint.npz")
horde = Horde(DEMONS)
horde.theta = ck["theta"]
reward_fns = [DEMONS[k]["r"] for k in VALUE[0]]
rng, sim = np.random.default_rng(0), Robot(seed=0)
states = ck["visited"][rng.choice(len(ck["visited"]), N_STATES, replace=False)]

# pred: (policy, reward, state); G: (policy, reward, state, rollout)
pred = np.zeros((3, len(REWARDS), N_STATES))
G = np.zeros((3, len(REWARDS), N_STATES, N_ROLL))
for p, row in enumerate(VALUE):
    follow = row[p]  # the control demon whose policy is followed
    for s, st in enumerate(states):
        sim.set_state(st)
        o = sim.obs()
        q = horde.q(o)
        pred[p, :, s] = q[row] @ DEMONS[follow]["pi"](o, q[follow])
        for k in range(N_ROLL):
            sim.set_state(st)
            o, disc = sim.obs(), 1.0
            for _ in range(HORIZON):
                pi = DEMONS[follow]["pi"](o, horde.q(o)[follow])
                o = sim.step(Action(rng.choice(N_ACTIONS, p=pi)))
                G[p, :, s, k] += disc * np.array([r(o) for r in reward_fns])
                disc *= GAMMA
                if disc < 1e-3:
                    break

actual = G.mean(3)
err = np.abs(pred - actual)
# rollout noise left in "actual": sd over rollouts / sqrt(N_ROLL)
noise = G.std(3, ddof=1) / np.sqrt(N_ROLL)
print(f"checkpoint step {int(ck['t']):,} | {N_STATES} visited states x {N_ROLL} rollouts")
print(
    f"{'demon':<24}{'pred':>7}{'actual':>8}{'|err|':>7}{'+-se':>6}{'bias':>7}"
    f"{'|err|/|actual|':>16}{'corr':>6}{'noise':>7}"
)
for p, row in enumerate(VALUE):
    for j, k in enumerate(row):
        e, a, b = err[p, j], actual[p, j], pred[p, j]
        rel = e.mean() / max(np.abs(a).mean(), 1e-9)
        corr = np.corrcoef(b, a)[0, 1] if a.std() > 1e-9 and b.std() > 1e-9 else np.nan
        print(
            f"{DEMONS[k]['name']:<24}{b.mean():>7.2f}{a.mean():>8.2f}{e.mean():>7.2f}"
            f"{e.std() / np.sqrt(N_STATES):>6.2f}{(b - a).mean():>7.2f}{rel:>16.0%}"
            f"{corr:>6.2f}{noise[p, j].mean():>7.2f}"
        )
np.savez("sf_eval.npz", pred=pred, G=G, states=states, value=VALUE)
