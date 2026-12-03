"""The Horde: GQ(lambda) run for every demon at once.

theta, w and e are (n_demons x n_features) matrices, so one call to update()
advances the entire bank. Per-demon quantities (gamma, lambda, rho, r, z) are
length-D vectors. They live on the GPU when there is one (torch), since every step updates
all of them; DEVICE=cpu keeps them on the CPU.

Author: Vidush Jindal(jindalv)
"""

import os

import numpy as np
import torch

from env import N_ACTIONS, Action
from features import N_ACTIVE, N_FEATURES, N_STATE, phi

# where theta, w and e live: the GPU if there is one, unless DEVICE=cpu is set
DEVICE = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


class Horde:
    """
    A general class to perform updates on demons according to horde architecture.
    It contains the parameter theta which can be used to compute state action values
    """

    def __init__(self, demons):
        self.demons = demons
        no_D = len(demons)
        self.theta = torch.zeros((no_D, N_FEATURES), dtype=torch.float64, device=DEVICE)
        self.w = torch.zeros_like(self.theta)
        self.e = torch.zeros_like(self.theta)
        self.lam = self.vec([demon["lam"] for demon in demons])
        # scale step sizes by the number of active features, as we would take sum
        # in computing q(s,a)= theta * phi(s,a) and theta computation uses a_th, a_w
        self.a_th = self.vec([demon["alpha"] for demon in demons]) / N_ACTIVE
        self.a_w = self.vec([demon["beta"] for demon in demons]) / N_ACTIVE

    def vec(self, x) -> torch.Tensor:
        """x (numbers or a numpy array) as a float64 tensor on the weights' device"""
        return torch.as_tensor(np.asarray(x, dtype=np.float64), device=DEVICE)

    def active(self, obs: np.ndarray) -> torch.Tensor:
        """Active features of (obs, every action), actions x active, on the weights' device"""
        idx = phi(obs, 0) + N_STATE * np.arange(N_ACTIONS)[:, None]
        return torch.as_tensor(idx, device=DEVICE)

    def q(self, obs: np.ndarray) -> np.ndarray:
        """Returns the state action value i.e q^(s,a,theta)

        :param obs: observation from sensors that is s
        :type obs: np.ndarray
        :return: State action values per demon, the shape is (D X actions)
        :rtype: np.ndarray
        """

        # demons share phi(obs,a)
        # the features of horde are binary hence we do not have to do matrix multiplication
        # phi(obs, a) is phi(obs, 0) shifted by a * N_STATE, so tile the state only once
        return self.theta[:, self.active(obs)].sum(2).cpu().numpy()

    def pi(self, obs: np.ndarray, q_sa: np.ndarray) -> np.ndarray:
        """Returns the stochastic distribution of target policy actions for each demon

        :param obs: current observation from the sensors
        :type obs: np.ndarray
        :param Q_sa: the state actions values for all demons as a matrix (Demons X Actions)
        :type Q_sa: np.ndarray
        :return: Target policy probabilities. Control demons derive it from Q[demon]
        :rtype: np.ndarray
        """

        # Demons either follow their own policy or demons act by the policy of demon "follow";
        return np.stack(
            [
                demon["pi"](obs, q_sa[demon.get("follow", ind)])
                for ind, demon in enumerate(self.demons)
            ]
        )

    def update(self, obs: np.ndarray, a: Action, obs2: np.ndarray, mu: float):
        """
        We take an action a in obs and get obs2, rewards.
        This updates the state varaibles of horde architecture w, theta, e.

        :param obs: The current sensor readings
        :type obs: np.ndarray
        :param a: Target policy action
        :type a: Action
        :param obs2: Next state sensor readings
        :type obs2: np.ndarray
        :param mu: the probability of take action a in behavious policy
        :type mu: float
        :return: del_t a temporary quantity that can be used to detect divergence
        :rtype: _type_
        """
        idx = self.active(obs)[a]
        # active features of (obs2, every action): actions x active
        idx2 = self.active(obs2)
        Q2 = self.theta[:, idx2].sum(2)  # demons x actions
        # each demon's policy, discount and reward are small and computed on the CPU
        pi_t = self.pi(obs, self.q(obs))
        pi_2 = self.vec(self.pi(obs2, Q2.cpu().numpy()))
        g = self.vec([d["gamma"](obs) for d in self.demons])
        g2 = self.vec([d["gamma"](obs2) for d in self.demons])
        r = self.vec([d["r"](obs2) for d in self.demons])
        z = self.vec([d["z"](obs2) for d in self.demons])

        # delta_t = r + (1-gamma')z + gamma' * theta^T phi_bar - theta^T phi
        q_bar = (pi_2 * Q2).sum(1)
        delta = r + (1 - g2) * z + g2 * q_bar - self.theta[:, idx].sum(1)

        # e_t = phi + gamma*lambda*min(1, rho)*e_{t-1}; rho=0 zeroes the trace off-policy.
        # rho is capped at 1 in the trace (as in Retrace): uncapped, a rare behaviour action
        # the target likes (rho ~ 25) multiplied the trace by ~7 and blew up seek/avoid
        rho = self.vec(pi_t[:, a] / mu)
        self.e *= (g * self.lam * rho.clamp(max=1.0))[:, None]
        self.e[:, idx] += 1.0

        wte = (self.w * self.e).sum(1)
        wphi = self.w[:, idx].sum(1)

        self.theta += (self.a_th * delta)[:, None] * self.e
        c = self.a_th * g2 * (1 - self.lam) * wte  # the gradient correction
        for b in range(N_ACTIONS):
            self.theta[:, idx2[b]] -= (c * pi_2[:, b])[:, None]

        self.w += (self.a_w * delta)[:, None] * self.e
        self.w[:, idx] -= (self.a_w * wphi)[:, None]
        return delta.cpu().numpy()
