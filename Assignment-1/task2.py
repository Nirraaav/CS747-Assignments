import numpy as np
from typing import List, Optional, Dict, Tuple
import math

# =========================================================
# ===============   ENVIRONMENT (Poisson)   ===============
# =========================================================

class PoissonDoorsEnv:
    """
    This creates a Poisson environment. There are K doors and each has an associated mean.
    In each step you pick an arm i. Damage to a door is drawn from its corresponding
    Poisson Distribution. Initial health of each door is H0 and decreases by damage in each step.
    Game ends when any door's health < 0.
    """
    def __init__(self, mus: List[float], H0: int = 100, rng: Optional[np.random.Generator] = None):
        self.mus = np.array(mus, dtype=float)
        assert np.all(self.mus > 0), "Poisson means must be > 0"
        self.K = len(mus)
        self.H0 = H0
        self.rng = rng if rng is not None else np.random.default_rng()
        self.reset()

    def reset(self):
        self.health = np.full(self.K, self.H0, dtype=float)
        self.t = 0
        return self.health.copy()

    def step(self, arm: int) -> Tuple[float, bool, Dict]:
        reward = float(self.rng.poisson(self.mus[arm]))
        self.health[arm] -= reward
        self.t += 1
        done = np.any(self.health < 0.0)
        return reward, done, {"reward": reward, "health": self.health.copy(), "t": self.t}


# =========================================================
# =====================   POLICIES   ======================
# =========================================================

class Policy:
    """
    Base Policy interface.
    - Implement select_arm(self, t) to return an int in [0, K-1] to choose an arm.
    - Optionally override update(...) for custom learning.
    """
    def __init__(self, K: int, rng: Optional[np.random.Generator] = None):
        self.K = K
        self.rng = rng if rng is not None else np.random.default_rng()
        self.counts = np.zeros(K, dtype=int)
        self.sums   = np.zeros(K, dtype=float)

    def reset_stats(self):
        self.counts[:] = 0
        self.sums[:]   = 0.0

    def update(self, arm: int, reward: float):
        self.counts[arm] += 1
        self.sums[arm]   += reward

    @property
    def means(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.sums / np.maximum(self.counts, 1)

    def select_arm(self, t: int) -> int:
        raise NotImplementedError

## TASK 2: Make changes here to implement your policy ###

# class StudentPolicy(Policy):
    # """
    # Aggressive Health-to-Mean Ratio Policy.
    # Selects the arm that maximizes estimated_mean / current_health.
    # This tends to end the game in fewer steps by focusing on weak doors.
    # """
    # def __init__(self, K: int, H0: int = 100, rng: Optional[np.random.Generator] = None):
    #     super().__init__(K, rng)
    #     self.healths = np.full(K, H0, dtype=float)

    # def select_arm(self, t: int) -> int:
    #     for a in range(self.K):
    #         if self.counts[a] == 0:
    #             return a
    #     # calculate kl_ucb for each arm for poisson
    #     # then divide by current health
    #     # choose the arm with maximum score
    #     # kl_ucbs = np.zeros(self.K)
    #     # for a in range(self.K):
    #         # kl_ucbs[a] = kl_ucb(self.means[a], self.counts[a], t)
    #     # scores = kl_ucbs ** 2 / np.maximum(self.healths, 1e-9)
    #     scores = self.means / np.maximum(self.healths, 1e-9)
    #     return int(np.argmax(scores))

    # def update(self, arm: int, reward: float, current_health: Optional[np.ndarray] = None):
    #     super().update(arm, reward)
    #     if current_health is not None:
    #         self.healths = current_health.copy()


def kl_divergence_poisson(x: float, y: float) -> float:
    x = max(x, 1e-12)
    if y <= 0.0:
        return np.inf
    return x * (math.log(x) - math.log(y)) + y - x

def kl_ucb(p: float, n: int, t: int, c: float = 3.0) -> float:
    if n <= 0:
        return np.inf

    log_t = math.log(t)
    log_log_t = math.log(max(1, log_t))
    rhs = (log_t + c * log_log_t)
    low = max(p, 1e-8)
    high = min(3, 10 * p + 10 * math.sqrt(p / n))  # heuristic upper bound
    
    for iter in range(60):
        mid = 0.5 * (low + high)
        if n * kl_divergence_poisson(p, mid) <= rhs:
            high = mid
        else:
            low = mid
        if high - low < 1e-8:
            break

    return 0.5 * (low + high)

class StudentPolicy(Policy):
    def __init__(self, K: int, rng: Optional[np.random.Generator] = None, c: float = 3.0):
        super().__init__(K, rng)
        self.c = 3.0
        self.current_health = np.zeros(K, dtype=float)
        self.eps = 1e-8

    def select_arm(self, t: int) -> int:
        for a in range(self.K):
            if self.counts[a] == 0:
                return a

        # kl_ucbs = np.zeros(self.K)
        # for a in range(self.K):
            # kl_ucbs[a] = kl_ucb(self.means[a], self.counts[a], t, self.c)
        # choice = kl_ucbs / np.maximum(self.current_health, self.eps)

        average_reward = np.zeros(self.K)
        for a in range(self.K):
            average_reward[a] = self.sums[a] / self.counts[a] if self.counts[a] > 0 else 0.0
        # expected_counts = (kl_ucbs) / np.maximum(self.current_health ** 4, self.eps) 
        expected_counts = average_reward / np.maximum(self.current_health ** 4, self.eps)
        # expected_counts = (expected_counts1 + expected_counts2) / 2
        # expected_counts = self.current_health / np.maximum(kl_ucbs, self.eps) 
        # counts = kl_ucbs ** 2 / np.maximum(expected_counts, self.eps)  
        return int(np.argmax(expected_counts))

    def update(self, arm: int, reward: float, current_health: Optional[np.ndarray] = None):
        super().update(arm, reward)
        # for a in range(self.K):
            # print(self.current_health[a], self.means[a], (self.means[a] ** 3) / self.current_health[a] if self.current_health[a] > 0 else float('inf'))
        if current_health is not None:
            self.current_health = current_health.copy()
