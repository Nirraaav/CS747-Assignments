"""
Task 3: Optimized KL-UCB Implementation

This file implements both standard and optimized KL-UCB algorithms for multi-armed bandits.
The optimized version aims to reduce computational overhead while maintaining good regret performance.
"""

import math
import numpy as np
import matplotlib.pyplot as plt

# ------------------ Base Algorithm Class ------------------

class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
    
    def give_pull(self):
        raise NotImplementedError
    
    def get_reward(self, arm_index, reward):
        raise NotImplementedError

# ------------------ KL-UCB utilities ------------------
## You can define other helper functions here if needed

def kl_bernoulli(p, q, eps=1e-12):
    """KL divergence between Bernoulli(p) and Bernoulli(q)."""
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

def kl_ucb_index(emp_mean, n, t, c=3.0, tol=1e-6, max_iter=25):
    """Compute KL-UCB index for Bernoulli with binary search."""
    if n == 0:
        return 1.0
    bound = (math.log(t) + c * math.log(max(math.log(max(t, 2)), 1.0000001))) / n
    lo, hi = emp_mean, 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        kl_ucb = kl_bernoulli(emp_mean, mid)
        # if abs(kl_ucb - bound) < tol:
            # return mid
        if kl_ucb > bound:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)

# ------------------ Optimized KL-UCB Algorithm ------------------

class KL_UCB_Optimized(Algorithm):
    """
    Optimized KL-UCB algorithm that reduces computation while maintaining identical regret.
    This implements a batched KL-UCB with exponential+binary search for safe pulls of the current best arm.
    """
    ## You can define other functions also in the class if needed
    
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # can initialize member variables here
        #START EDITING HERE
        self.pull_counts = np.zeros(num_arms, dtype=int)
        self.success_counts = np.zeros(num_arms, dtype=float)
        self.t = 0
        self.c = 2.0
        self.current_best_arm = -1
        self.pulls_remaining_in_batch = 0
        #END EDITING HERE

    def give_pull_old(self) -> int:   
        n = self.num_arms

        self.t += 1

        if self.t <= n:
            return self.t - 1

        if self.pulls_remaining_in_batch > 0:
            self.pulls_remaining_in_batch -= 1
            return self.current_best_arm

        kl_ucbs = np.zeros(n)
        for arm in range(n):
            emp_mean = self.success_counts[arm] / self.pull_counts[arm]
            kl_ucbs[arm] = kl_ucb_index(emp_mean, self.pull_counts[arm], self.t, self.c)

        sorted_indices = np.argsort(kl_ucbs)
        best_arm_idx = sorted_indices[-1]
        challenger_arm_idx = sorted_indices[-2]

        n_chal = self.pull_counts[challenger_arm_idx]
        s_chal = self.success_counts[challenger_arm_idx]
        mean_chal = s_chal / n_chal if n_chal > 0 else 0.5

        def check_condition(m: int) -> bool:
            n_best = self.pull_counts[best_arm_idx]
            s_best = self.success_counts[best_arm_idx]
            
            future_t = self.t + m
            
            future_pulls_best = n_best + m
            future_mean_best = s_best / future_pulls_best 
            pessimistic_ucb_best = kl_ucb_index(future_mean_best, future_pulls_best, future_t, self.c)
            
            future_ucb_chal = kl_ucb_index(mean_chal, n_chal, future_t, self.c)

            return pessimistic_ucb_best >= future_ucb_chal

        batch_size = 1
        if not check_condition(batch_size):
            pass
        else:
            m = 1
            while (self.t + m) <= self.horizon and check_condition(m):
                m *= 2
            
            low = m // 2
            high = min(m, self.horizon - self.t)
            
            while low < high:
                mid = (low + high + 1) // 2
                if check_condition(mid):
                    low = mid 
                else:
                    high = mid - 1
            
            batch_size = low

        self.current_best_arm = best_arm_idx
        self.pulls_remaining_in_batch = batch_size - 1
        return self.current_best_arm
    
    def give_pull(self):
        #START EDITING HERE
        if self.t < self.num_arms:
            arm_to_pull = self.t
            self.t += 1
            return arm_to_pull

        if self.pulls_remaining_in_batch > 0:
            self.pulls_remaining_in_batch -= 1
            self.t += 1
            return self.current_best_arm

        
        kl_ucbs = np.zeros(self.num_arms)
        for arm in range(self.num_arms):
            emp_mean = self.success_counts[arm] / self.pull_counts[arm]
            kl_ucbs[arm] = kl_ucb_index(emp_mean, self.pull_counts[arm], self.t + 1, self.c)

        best_arm_idx = np.argmax(kl_ucbs)
        second_highest_ucb = np.partition(kl_ucbs, -2)[-2]

        def get_future_ucb_lower_bound(m: int, kl_ucbs: np.ndarray, best_arm_idx: int) -> float:
            """
            Estimates a pessimistic (lower bound) on the UCB of the best arm after 'm' additional pulls, assuming minimal rewards, given by the lower confidence bound (LCB).
            """
            n_best = self.pull_counts[best_arm_idx]
            s_best = self.success_counts[best_arm_idx]
            current_mean = s_best / n_best
            
            future_t = self.t + m
            future_pulls = n_best + m
            
            lcb = max(0.0, current_mean - math.sqrt(2 * future_t) / future_pulls)
            # calculate lcb using thompson sampling formula
            # lcb = max(0.0, 2 * current_mean - np.random.beta(s_best + 1, n_best - s_best + 1))

            estimated_future_success = s_best + m * lcb
            estimated_future_mean = estimated_future_success / future_pulls
            return kl_ucb_index(estimated_future_mean, future_pulls, future_t, self.c)
        
        # Exponential + Binary search to find max 'm' such that future UCB >= second highest UCB
        
        m = 1
        while (self.t + m) <= self.horizon and get_future_ucb_lower_bound(m, kl_ucbs, best_arm_idx) >= second_highest_ucb:
            m *= 2

        low = m // 2
        high = min(m, self.horizon - self.t)
        batch_size = low

        while low <= high:
            mid = (low + high) // 2
            if mid == 0: break
            
            if get_future_ucb_lower_bound(mid, kl_ucbs, best_arm_idx) >= second_highest_ucb:
                batch_size = mid
                low = mid + 1
            else:
                high = mid - 1
        
        self.current_best_arm = best_arm_idx
        self.pulls_remaining_in_batch = batch_size - 1
        
        self.t += 1
        return self.current_best_arm
        #END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        #START EDITING HERE
        self.pull_counts[arm_index] += 1
        self.success_counts[arm_index] += reward
        #END EDITING HERE

# ------------------ Bonus KL-UCB Algorithm (Optional - 1 bonus mark) ------------------

class KL_UCB_Bonus(Algorithm):
    """
    BONUS ALGORITHM (Optional - 1 bonus mark)
    
    This algorithm must produce EXACTLY IDENTICAL regret trajectories to KL_UCB_Standard
    while achieving significant speedup. Students implementing this will earn 1 bonus mark.
    
    Requirements for bonus:
    - Must produce identical regret trajectories (checked with strict tolerance)
    - Must achieve specified speedup thresholds on bonus testcases
    - Must include detailed explanation in report
    """
    # You can define other functions also in the class if needed

    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # can initialize member variables here
        #START EDITING HERE
        self.pull_counts = np.zeros(num_arms, dtype=int)
        self.success_counts = np.zeros(num_arms, dtype=float)
        self.t = 0
        self.c = 3.0
        self.current_best_arm = -1
        self.pulls_remaining_in_batch = 0
        #END EDITING HERE
    
    def give_pull(self):
        #START EDITING HERE
        n = self.num_arms
        
        self.t += 1

        if self.t <= n:
            return self.t - 1

        if self.pulls_remaining_in_batch > 0:
            self.pulls_remaining_in_batch -= 1
            return self.current_best_arm

        kl_ucbs = np.zeros(n)
        for arm in range(n):
            emp_mean = self.success_counts[arm] / self.pull_counts[arm]
            kl_ucbs[arm] = kl_ucb_index(emp_mean, self.pull_counts[arm], self.t, self.c)

        best_arm_idx = np.argmax(kl_ucbs)
        second_highest_ucb = np.partition(kl_ucbs, -2)[-2]

        def estimate_pessimistic_future_ucb(m: int) -> float:
            n_best = self.pull_counts[best_arm_idx]
            s_best = self.success_counts[best_arm_idx]
            
            future_pulls = n_best + m
            future_mean = s_best / future_pulls
            future_t = self.t + m
            
            return kl_ucb_index(future_mean, future_pulls, future_t, self.c)

        # Exponential + Binary search to find max 'm' such that future UCB >= second highest UCB
        batch_size = 1
        if estimate_pessimistic_future_ucb(batch_size) < second_highest_ucb:
            pass
        else:
            m = 1
            while (self.t + m) <= self.horizon and estimate_pessimistic_future_ucb(m) >= second_highest_ucb:
                m *= 2
            
            low = m // 2
            high = min(m, self.horizon - self.t)
            
            while low < high:
                mid = (low + high + 1) // 2
                if estimate_pessimistic_future_ucb(mid) >= second_highest_ucb:
                    low = mid
                else:
                    high = mid - 1
            
            batch_size = low

        # if batch_size > 1:
        #     print(batch_size, best_arm_idx, self.t)
        self.current_best_arm = best_arm_idx
        self.pulls_remaining_in_batch = batch_size - 1
        
        return self.current_best_arm
        #END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        #START EDITING HERE
        self.pull_counts[arm_index] += 1
        self.success_counts[arm_index] += reward
        #END EDITING HERE
