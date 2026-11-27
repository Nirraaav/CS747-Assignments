# import argparse
# from collections import deque
# import sys

# def get_card_value(card_idx):
#     """Returns the numeric value of a card given its index (0-25)."""
#     return (card_idx % 13) + 1

# def get_hand_sum(hand_tuple):
#     """Calculates the sum of card values in a hand."""
#     return sum(get_card_value(c) for c in hand_tuple)

# def card_str_to_idx(card_str):
#     """Converts a card string like '1H' or '13D' to an index 0-25."""
#     suit = card_str[-1]
#     val = int(card_str[:-1])
#     if suit == 'H':
#         return val - 1
#     else: # 'D'
#         return val - 1 + 13

# def idx_to_card_str(card_idx):
#     """Converts a card index 0-25 to a string like '1H' or '13D'."""
#     val = (card_idx % 13) + 1
#     suit = 'H' if card_idx < 13 else 'D'
#     return f"{val}{suit}"

# def parse_hand_str(hand_str):
#     """Parses a space-separated string of cards into a sorted tuple of indices."""
#     if not hand_str:
#         return ()
#     cards = hand_str.strip().split()
#     return tuple(sorted([card_str_to_idx(c) for c in cards]))

# def generate_states(threshold):
#     """
#     Generates all possible valid hands (states) for the MDP.
#     This function MUST be identical to the one in encoder.py.
#     """
#     states = [()]  # list of hand tuples, index is state_id
#     state_map = {(): 0}  # map from hand tuple to state_id
    
#     q = deque([()])
    
#     while q:
#         current_hand = q.popleft()
        
#         for card_idx in range(26):
#             if card_idx not in current_hand:
#                 new_hand_list = sorted(list(current_hand) + [card_idx])
#                 new_hand_tuple = tuple(new_hand_list)
                
#                 if new_hand_tuple not in state_map:
#                     if get_hand_sum(new_hand_tuple) < threshold:
#                         new_state_id = len(states)
#                         states.append(new_hand_tuple)
#                         state_map[new_hand_tuple] = new_state_id
#                         q.append(new_hand_tuple)
#     return states, state_map

# parser = argparse.ArgumentParser(description="Decode policy for the card game.")
# parser.add_argument("--value_policy", required=True, help="Path to the value and policy file from planner.py.")
# parser.add_argument("--testcase", help="Path to the testcase file.")
# parser.add_argument("--automate", help="Path to game config to generate full policy.")
# args = parser.parse_args()

# if not args.testcase and not args.automate:
#     raise ValueError("Either --testcase or --automate argument must be provided.")

# # --- 1. Load Policy ---
# with open(args.value_policy, 'r') as f:
#     policy = [int(line.strip().split()[1]) for line in f.readlines()]

# # --- 2. Parse Game Config ---
# config_path = args.automate if args.automate else args.testcase
# with open(config_path, 'r') as f:
#     lines = [line.strip() for line in f.readlines()]
# threshold = int(lines[1])

# # --- 3. Re-generate State Space to get the mapping ---
# states, state_map = generate_states(threshold)

# if args.automate:
#     for s_idx, hand_tuple in enumerate(states):
#         action = policy[s_idx]
#         hand_str_list = [idx_to_card_str(c) for c in hand_tuple]
#         hand_str_list.sort(key=lambda x: (x[-1], int(x[:-1])))
#         hand_str_repr = " ".join(hand_str_list)
#         if not hand_str_repr:
#             hand_str_repr = "EMPTY" # Represent empty hand explicitly if needed
#         print(f"{hand_str_repr} -> {action}")

# else:
#     config_end_line = 0
#     for i, line in enumerate(lines):
#         try:
#             # The line with the 3-number sequence marks the end of the config
#             parts = list(map(int, line.split()))
#             if len(parts) == 3:
#                 config_end_line = i
#                 break
#         except (ValueError, IndexError):
#             continue

#     # Iterate through the rest of the file to find and process hand instances
#     for i in range(config_end_line + 1, len(lines)):
#         line_content = lines[i].strip()
#         if not line_content:
#             continue

#         # --- Robust validation logic to skip headers/comments ---
#         parts = line_content.split()
#         is_valid_hand = True
#         if not parts: 
#             is_valid_hand = False
#         else:
#             for part in parts:
#                 # A valid card must end in H/D and the rest must be a number
#                 if not (part[:-1].isdigit() and part[-1] in ['H', 'D']):
#                     is_valid_hand = False
#                     break
    
#         # If the line is a valid hand, process it
#         if is_valid_hand:
#             hand_tuple = parse_hand_str(line_content)
#             state_idx = state_map.get(hand_tuple)

#             if state_idx is not None:
#                 action = policy[state_idx]
#                 print(action)
#             else:
#                 print(f"Error: Hand '{line_content}' not found in state space.", file=sys.stderr)

import argparse
from collections import deque, defaultdict
import sys


def get_hand_sum_from_counts(hand_counts_dict):
    """Calculates hand sum from a {value: count} dictionary."""
    return sum(val * count for val, count in hand_counts_dict.items())

def generate_states_simplified(threshold):
    """
    Generates states based on {value: count}, ignoring suits.
    """
    initial_state = frozenset()
    states = [initial_state]
    state_map = {initial_state: 0}
    q = deque([initial_state])
    while q:
        current_hand_fs = q.popleft()
        current_hand_dict = dict(current_hand_fs)
        current_sum = get_hand_sum_from_counts(current_hand_dict)
        for value_to_add in range(1, 14):
            if current_hand_dict.get(value_to_add, 0) < 2:
                if current_sum + value_to_add < threshold:
                    new_hand_dict = current_hand_dict.copy()
                    new_hand_dict[value_to_add] = new_hand_dict.get(value_to_add, 0) + 1
                    new_hand_fs = frozenset(new_hand_dict.items())
                    if new_hand_fs not in state_map:
                        new_state_id = len(states)
                        states.append(new_hand_fs)
                        state_map[new_hand_fs] = new_state_id
                        q.append(new_hand_fs)
    return states, state_map

def parse_card(card_str):
    """Parses a card string '5D' into its value (5) and suit ('D')."""
    return int(card_str[:-1]), card_str[-1]

def is_valid_hand_line(parts):
    """Checks if a list of strings represents a valid hand."""
    if not parts: return False
    for part in parts:
        if not (part[:-1].isdigit() and part[-1] in ['H', 'D']): return False
    return True

def generate_all_suit_combinations(state_fs):
    """Generates all possible suit combinations for a simplified state."""
    if not state_fs:
        return [[]]
    
    combinations = [[]]
    
    for value, count in state_fs:
        new_combinations = []
        
        # Generate all possible ways to represent 'count' cards of this value
        if count == 1:
            # Can be either H or D
            for combo in combinations:
                new_combinations.append(combo + [f"{value}H"])
                new_combinations.append(combo + [f"{value}D"])
        elif count == 2:
            # Must be both H and D
            for combo in combinations:
                new_combinations.append(combo + [f"{value}H", f"{value}D"])
        
        combinations = new_combinations
    
    # Sort each combination
    for combo in combinations:
        combo.sort(key=lambda x: (int(x[:-1]), x[-1]))
    
    return combinations

parser = argparse.ArgumentParser(description="Decode and validate policy for the card game MDP.")
parser.add_argument("--value_policy", required=True, help="Path to the value and policy file from planner.")
parser.add_argument("--testcase", help="Path to the testcase file.")
parser.add_argument("--automate", help="Path to game config to generate full policy.")
args = parser.parse_args()

if not args.testcase and not args.automate:
    raise ValueError("Either --testcase or --automate argument must be provided.")

with open(args.value_policy, 'r') as f:
    # policy = [int(line.strip().split()[1]) for line in f.readlines()]
    value_function_policy = [line.strip().split() for line in f.readlines()]

# --- Load config file (either testcase or automate) ---
config_path = args.automate if args.automate else args.testcase
with open(config_path, 'r') as f:
    lines = [line.strip() for line in f.readlines()]
threshold = int(lines[1])

states, state_to_index_map = generate_states_simplified(threshold)

def convert_policy_action_to_specific_action(policy_action, card_strings):
    """Convert a policy action (based on simplified state) to specific action based on actual cards."""
    if policy_action == 0 or policy_action == 27:
        return policy_action  # PULL or STOP actions
    
    if not (1 <= policy_action <= 26):
        return policy_action
    
    # Policy action is a swap action
    value_to_swap = policy_action if policy_action <= 13 else policy_action - 13
    
    # Check what cards of this value are actually in the hand
    available_cards = [card for card in card_strings if int(card[:-1]) == value_to_swap]
    
    if not available_cards:
        # No cards of this value available - return original action
        return policy_action
    
    # Prefer Hearts over Diamonds if both are available
    heart_card = f"{value_to_swap}H"
    diamond_card = f"{value_to_swap}D"
    
    if heart_card in available_cards:
        return value_to_swap  # Action 1-13 for Hearts
    elif diamond_card in available_cards:
        return value_to_swap + 13  # Action 14-26 for Diamonds
    else:
        # Fallback to original action
        return policy_action

if args.automate:
    # --- AUTOMATE MODE: Generate full policy for all valid hands ---
    for s_idx, hand_fs in enumerate(states):
        # policy_action = policy[s_idx]
        policy_action = int(value_function_policy[s_idx][1])
        value_function = float(value_function_policy[s_idx][0])
        suit_combinations = generate_all_suit_combinations(hand_fs)
        
        for card_strings in suit_combinations:
            if not card_strings:
                hand_repr = "EMPTY"
            else:
                hand_repr = " ".join(card_strings)
            # sort hand representation first by number then then by suit, H first and then D
            hand_repr = " ".join(sorted(card_strings, key=lambda x: (int(x[:-1]), 0 if x[-1] == 'H' else 1)))
            
            # Convert policy action to specific action based on actual cards
            specific_action = convert_policy_action_to_specific_action(policy_action, card_strings)
            
            # print(f"{hand_repr} -> {specific_action}, {value_function}")
            print(f"{hand_repr} -> {specific_action}")

else:
    # --- TESTCASE MODE: Process specific hands from testcase file ---
    idx = 0
    for line in lines:
        idx += 1
        if idx >= 16:
            break
        parts = line.split()

        if parts and not is_valid_hand_line(parts):
            continue

        value_counts = defaultdict(int)
        for card_str in parts: # This loop won't run for an empty hand
            value, suit = parse_card(card_str)
            value_counts[value] += 1
        
        hand_representation = frozenset(value_counts.items())
        state_idx = state_to_index_map.get(hand_representation)

        if state_idx is None:
            print(f"Error: Hand '{line}' not found in state space.")
            continue

        # suggested_action = policy[state_idx]
        suggested_action = int(value_function_policy[state_idx][1])
        value_function = float(value_function_policy[state_idx][0])

        final_action = suggested_action
        if 1 <= suggested_action <= 26: # It's a swap action
            value_to_swap = suggested_action if suggested_action <= 13 else suggested_action - 13
            suggested_suit = 'H' if suggested_action <= 13 else 'D'
            
            if f"{value_to_swap}{suggested_suit}" not in parts:
                if f"{value_to_swap}H" in parts:
                    final_action = value_to_swap
                elif f"{value_to_swap}D" in parts:
                    final_action = value_to_swap + 13
        
        # print(value_function, final_action)
        print(final_action)