import argparse
import numpy as np
import pulp
import sys

# set numpy to use 10^-12 precision
np.set_printoptions(precision=12, suppress=True)

def parse_mdp(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    S, A, gamma = 0, 0, 0.0
    end_states = set()
    mdptype = ''
    
    T = None
    R = None

    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        
        keyword = parts[0]

        if keyword == 'numStates':
            S = int(parts[1])
        elif keyword == 'numActions':
            A = int(parts[1])
            T = [[{} for _ in range(A)] for _ in range(S)]
            R = [[{} for _ in range(A)] for _ in range(S)]
        elif keyword == 'end':
            end_states = {int(p) for p in parts[1:] if p != '-1'}
        elif keyword == 'transition':
            state, action, state_dash, reward, probability = int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4]), float(parts[5])
            if probability > 0:
                T[state][action][state_dash] = probability
                R[state][action][state_dash] = reward
        elif keyword == 'mdptype':
            mdptype = parts[1]
        elif keyword == 'discount':
            gamma = float(parts[1])

    return S, A, end_states, T, R, mdptype, gamma

# this ended up being too slow for large MDPs
# def policy_evaluation(mdp_data, policy):
#     S, A, end_states, T, R, _, gamma = mdp_data

#     # A_mat corresponds to (I - gamma * P_pi), where P_pi is the transition matrix for the policy
#     A_mat = np.identity(S)
#     # b_vec corresponds to R_pi
#     b_vec = np.zeros(S)

#     for s in range(S):
#         if s in end_states:
#             continue

#         action = policy[s]
        
#         expected_reward = 0
#         for s_dash, probability in T[s][action].items():
#             expected_reward += probability * R[s][action][s_dash]
#         b_vec[s] = expected_reward
        
#         for s_dash, probability in T[s][action].items():
#             A_mat[s, s_dash] -= gamma * probability

#     # V = np.linalg.solve(A_mat, b_vec)
#     try:
#         V = np.linalg.solve(A_mat, b_vec)
#     except np.linalg.LinAlgError:
#         # # If matrix is singular, use pseudo-inverse
#         # V = np.linalg.pinv(A_mat) @ b_vec
#         # if matrix is singular, use least squares solution
#         V, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
#     return V

def policy_evaluation(mdp_data, policy, tol=1e-9, max_iter=20000):
    S, A, end_states, T, R, _, gamma = mdp_data
    
    V = np.zeros(S)
    
    for _ in range(max_iter):
        # print(f"Policy Evaluation Iteration: iteration={_}, {V}", file=sys.stderr)
        delta = 0
        V_new = np.copy(V)
        
        for s in range(S):
            if s in end_states:
                continue

            a = policy[s]
            val = 0
            for s_dash, prob in T[s][a].items():
                val += prob * (R[s][a][s_dash] + gamma * V[s_dash])
            
            V_new[s] = val
            delta = max(delta, abs(V_new[s] - V[s]))
        
        V = V_new
        if delta < tol:
            break    
    return V

# def policy_evaluation(mdp_data, policy, tol=1e-12, max_iter=50000):
#     S, A, end_states, T, R, _, gamma = mdp_data
    
#     V = np.zeros(S, dtype=np.float64)
    
#     np.set_printoptions(precision=12, suppress=False)
    
#     for it in range(max_iter):
#         print(f"Policy Evaluation Iteration: iteration={it}, {np.round(V, 12)}", file=sys.stderr)
        
#         delta = 0.0
#         V_new = np.copy(V)
        
#         for s in range(S):
#             if s in end_states:
#                 continue

#             a = policy[s]
#             val = 0.0
#             for s_dash, prob in T[s][a].items():
#                 val += prob * (R[s][a][s_dash] + gamma * V[s_dash])
            
#             V_new[s] = val
#             delta = max(delta, abs(V_new[s] - V[s]))
        
#         V = np.round(V_new, 12)   # ensure values are precise up to 12 decimals
        
#         if delta < tol:
#             break    
    
#     return np.round(V, 12)

def howards_policy_iteration(mdp_data):
    S, A, end_states, T, R, _, gamma = mdp_data
    policy = np.zeros(S, dtype=int)
    V = np.zeros(S)

    while True:
        V = policy_evaluation(mdp_data, policy)
        
        policy_stable = True
        new_policy = policy.copy()
        
        for s in range(S):
            if s in end_states:
                continue

            old_action = policy[s]
            
            q_values = np.zeros(A)
            for a in range(A):
                q_s_a = 0
                for s_dash, p in T[s][a].items():
                    reward = R[s][a][s_dash]
                    q_s_a += p * (reward + gamma * V[s_dash])
                q_values[a] = q_s_a

            new_policy[s] = np.argmax(q_values)

            if old_action != new_policy[s]:
                policy_stable = False
        
        policy = new_policy
        
        if policy_stable:
            break
            
    return V, policy

def linear_programming(mdp_data):
    S, A, end_states, T, R, _, gamma = mdp_data
    
    prob = pulp.LpProblem("MDP_LP_Solver", pulp.LpMinimize)
    V_vars = [pulp.LpVariable(f"V_{s}") for s in range(S)]
    prob += pulp.lpSum(V_vars)
    
    for s in range(S):
        if s in end_states:
            prob += V_vars[s] == 0
            continue
        
        for a in range(A):
            expected_R = pulp.lpSum([p * R[s][a][s_dash] for s_dash, p in T[s][a].items()])
            expected_V = pulp.lpSum([p * V_vars[s_dash] for s_dash, p in T[s][a].items()])
            
            prob += V_vars[s] >= expected_R + gamma * expected_V
    
    tolerance = 1e-12
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    # More aggressive options for the CBC solver
    # prob.solve(pulp.PULP_CBC_CMD(msg=False, 
    #                         options=[
    #                             '-primalTolerance', '1e-12', 
    #                             '-dualTolerance', '1e-12',
    #                             '-presolve', 'off',
    #                             '-scaling', 'off'
    #                         ]))
  
    V_star = np.array([v.varValue for v in V_vars])
    
    pi_star = np.zeros(S, dtype=int)
    for s in range(S):
        if s in end_states:
            continue
            
        q_values = np.zeros(A)
        for a in range(A):
            q_s_a = 0
            for s_dash, p in T[s][a].items():
                reward = R[s][a][s_dash]
                q_s_a += p * (reward + gamma * V_star[s_dash])
            q_values[a] = q_s_a
        pi_star[s] = np.argmax(q_values)
        
    return V_star, pi_star

parser = argparse.ArgumentParser(description="MDP Planner")
parser.add_argument("--mdp", required=True, help="Path to the MDP file")
parser.add_argument("--algorithm", default="lp", choices=["hpi", "lp"], help="Algorithm to use (default: Howard's Policy Iteration)")
parser.add_argument("--policy", help="Path to a policy file to evaluate")
args = parser.parse_args()

mdp_data = parse_mdp(args.mdp)
S = mdp_data[0]

if args.policy:
    try:
        policy_to_eval = np.loadtxt(args.policy, dtype=int)
        if policy_to_eval.size != S:
            print(f"Error: Policy file has {policy_to_eval.size} states, but MDP has {S} states.")
            raise ValueError("Policy file does not match the number of states.")
        V = policy_evaluation(mdp_data, policy_to_eval)
        policy = policy_to_eval
    except Exception as e:
        print(f"Error reading policy file: {e}")
        exit(1)
else:
    if args.algorithm == 'hpi':
        V, policy = howards_policy_iteration(mdp_data)
    elif args.algorithm == 'lp':
        V, policy = linear_programming(mdp_data)

for i in range(len(V)):
    print(f"{V[i]:.12f}\t{policy[i]}")
    # print(f"{i}\t{V[i]:.12f}\t{policy[i]}")
    # print(f"{policy[i]}")

# 22b0935@iitb.ac.in