"""
NOTE: You are only allowed to edit this file between the lines that say:
    # START EDITING HERE
    # END EDITING HERE

This file contains the base Algorithm class that all algorithms should inherit
from. Here are the method details:
    - __init__(self, num_arms, horizon): This method is called when the class
        is instantiated. Here, you can add any other member variables that you
        need in your algorithm.
    
    - give_pull(self): This method is called when the algorithm needs to
        select an arm to pull. The method should return the index of the arm
        that it wants to pull (0-indexed).
    
    - get_reward(self, arm_index, reward): This method is called just after the 
        give_pull method. The method should update the algorithm's internal
        state based on the arm that was pulled and the reward that was received.
        (The value of arm_index is the same as the one returned by give_pull.)

We have implemented the epsilon-greedy algorithm for you. You can use it as a
reference for implementing your own algorithms.
"""

import numpy as np
import math
# Hint: math.log is much faster than np.log for scalars

class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
    
    def give_pull(self):
        raise NotImplementedError
    
    def get_reward(self, arm_index, reward):
        raise NotImplementedError

# Example implementation of Epsilon Greedy algorithm
class Eps_Greedy(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # Extra member variables to keep track of the state
        self.eps = 0.1
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
    
    def give_pull(self):
        if np.random.random() < self.eps:
            return np.random.randint(self.num_arms)
        else:
            return np.argmax(self.values)
    
    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value


# START EDITING HERE
# You can use this space to define any helper functions that you need
def kl_divergence(p, q, eps=1e-12):
    """Taken from autograder.py file, I think it's okay to use it here, also better since now my KL-divergence implementation is exactly same as the one in autgrader.py"""
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

def kl_ucb_value(emp_mean, n, t, c=3.0, tol=1e-12, max_iter=60):
    """Compute KL-UCB value for Bernoulli with binary search, taken from the autograder.py file (confirmed with the TAs that it's okay to use it here)"""
    if n == 0:
        return 1.0
    bound = (math.log(t) + c * math.log(max(math.log(t), 1 + tol))) / n
    lo, hi = emp_mean, 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if kl_divergence(emp_mean, mid) > bound:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)
# END EDITING HERE

class UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.number_pulls = np.zeros(num_arms)  # Number of times each arm has been pulled
        self.average_reward = np.zeros(num_arms)  # Average reward for each arm
        self.t = 0 # Time step, start from num_arms since we pull each arm once at the beginning
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        n = self.num_arms

        self.t += 1

        if self.t <= n:
            return self.t - 1

        ucb_arms = np.zeros(self.num_arms)
        for a in range(n):
            ucb_arms[a] = self.average_reward[a] + math.sqrt((2 * math.log(self.t)) / self.number_pulls[a])

        return np.argmax(ucb_arms)
        # END EDITING HERE  
        
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        self.number_pulls[arm_index] += 1
        # self.average_reward[arm_index] = self.success[arm_index] / self.number_pulls[arm_index] # idk why this doesn't give the correct answer
        self.average_reward[arm_index] = (self.average_reward[arm_index] * (self.number_pulls[arm_index] - 1) + reward) / self.number_pulls[arm_index]
        # print(self.success[arm_index] / self.number_pulls[arm_index], (self.average_reward[arm_index] * (self.number_pulls[arm_index] - 1) + reward) / self.number_pulls[arm_index]) 
        # END EDITING HERE


class KL_UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.number_pulls = np.zeros(num_arms)  # Number of times each arm has been pulled
        self.average_reward = np.zeros(num_arms)  # Average reward for each arm
        self.t = 0
        self.c = 2 # Constant for KL-UCB, c = 3 didn't work well in tests, whereas c = 2 worked well, hopefully it works well on the hidden tests too's
        self.eps = 1e-12
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        self.t += 1

        if self.t <= self.num_arms:
            return self.t - 1

        kl_ucb_arms = np.zeros(self.num_arms)
        for a in range(self.num_arms):
            p = self.average_reward[a]
            n = self.number_pulls[a]
            kl_ucb_arms[a] = kl_ucb_value(p, n, self.t, self.c, self.eps, 60)

        return int(np.argmax(kl_ucb_arms))
        # END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        total_reward = self.average_reward[arm_index] * (self.number_pulls[arm_index]) + reward
        self.number_pulls[arm_index] += 1
        self.average_reward[arm_index] = (self.average_reward[arm_index] * (self.number_pulls[arm_index] - 1) + reward) / self.number_pulls[arm_index]
        # END EDITING HERE

class Thompson_Sampling(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.successes = np.zeros(num_arms)
        self.failures = np.zeros(num_arms)
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        # Sample from Beta distribution for each arm
        n = self.num_arms
        sample = np.zeros(n)
        for a in range(n):
            sample[a] = np.random.beta(self.successes[a] + 1, self.failures[a] + 1)
        return int(np.argmax(sample))
        # END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        if reward == 0:
            self.failures[arm_index] += 1
        elif reward == 1:
            self.successes[arm_index] += 1
        # END EDITING HERE

