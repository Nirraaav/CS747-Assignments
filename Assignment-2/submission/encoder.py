#!/usr/bin/env python3

import argparse
from collections import deque, defaultdict

def get_card_value(card_idx):
    """Returns the numeric value of a card given its index."""
    return (card_idx % 13) + 1

def get_hand_sum(hand_tuple):
    """Calculates the sum of card values in a hand."""
    return sum(get_card_value(c) for c in hand_tuple)

def check_bonus(hand_tuple, bonus_seq):
    """Checks if the hand contains the special bonus sequence."""
    hand_values = {get_card_value(c) for c in hand_tuple}
    return bonus_seq.issubset(hand_values)

def generate_states(threshold):
    """Generates all possible valid hands (states) for the MDP."""
    states = [()]  # list of hand tuples, index is state_id
    state_map = {(): 0}  # map from hand tuple to state_id
    
    q = deque([()])
    
    while q:
        current_hand = q.popleft()
        
        # Try adding each possible card to the current hand
        for card_idx in range(26):
            if card_idx not in current_hand:
                new_hand_list = sorted(list(current_hand) + [card_idx])
                new_hand_tuple = tuple(new_hand_list)
                
                if new_hand_tuple not in state_map:
                    if get_hand_sum(new_hand_tuple) < threshold:
                        new_state_id = len(states)
                        states.append(new_hand_tuple)
                        state_map[new_hand_tuple] = new_state_id
                        q.append(new_hand_tuple)
    return states, state_map

def get_hand_sum_from_counts(hand_counts_dict):
    """Calculates hand sum from a {value: count} dictionary."""
    return sum(val * count for val, count in hand_counts_dict.items())

def check_bonus_from_counts(hand_counts_dict, bonus_seq):
    """Checks for the bonus sequence in a {value: count} dictionary."""
    return bonus_seq.issubset(hand_counts_dict.keys())

def generate_states_simplified(threshold):
    """
    Generates states based on {value: count}, ignoring suits.
    A state is represented as a frozenset of (value, count) items.
    """
    # Start with the empty hand, represented by an empty frozenset
    initial_state = frozenset()
    states = [initial_state]
    state_map = {initial_state: 0}
    
    q = deque([initial_state])
    
    while q:
        current_hand_fs = q.popleft()
        current_hand_dict = dict(current_hand_fs)
        current_sum = get_hand_sum_from_counts(current_hand_dict)

        # Try adding a card of each value from 1 to 13
        for value_to_add in range(1, 14):
            # A hand can have at most 2 cards of the same value
            if current_hand_dict.get(value_to_add, 0) < 2:
                if current_sum + value_to_add < threshold:
                    new_hand_dict = current_hand_dict.copy()
                    new_hand_dict[value_to_add] = new_hand_dict.get(value_to_add, 0) + 1
                    
                    # Convert dict to a frozenset for hashing
                    new_hand_fs = frozenset(new_hand_dict.items())
                    
                    if new_hand_fs not in state_map:
                        new_state_id = len(states)
                        states.append(new_hand_fs)
                        state_map[new_hand_fs] = new_state_id
                        q.append(new_hand_fs)
                        
    return states, state_map

def main():
    parser = argparse.ArgumentParser(description="Encode card game as a simplified MDP.")
    parser.add_argument("--game_config", required=True, help="Path to the game configuration file.")
    args = parser.parse_args()

    with open(args.game_config, 'r') as f:
        lines = [line.strip() for line in f.readlines()]
    
    threshold = int(lines[1])
    bonus_value = int(lines[2])
    bonus_seq = set(map(int, lines[3].split()))

    states, state_map = generate_states_simplified(threshold)

    # for i in state_map:
    #     print(i)
    #     hand_dict = dict(i)
    #     print(f"State {state_map[i]}: Hand {hand_dict} Sum {get_hand_sum_from_counts(hand_dict)}")
    
    s_terminal_idx = len(states)
    num_total_states = len(states) + 1
    num_actions = 28
    
    print(f"numStates {num_total_states}")
    print(f"numActions {num_actions}")
    print(f"end {s_terminal_idx}")

    for s_idx, hand_fs in enumerate(states):
        hand_counts = dict(hand_fs)
        num_cards_in_hand = sum(hand_counts.values())
        num_rem_cards = 26 - num_cards_in_hand

        rem_deck_counts = defaultdict(lambda: 2)
        for val, count in hand_counts.items():
            rem_deck_counts[val] = 2 - count

        final_score = get_hand_sum_from_counts(hand_counts)
        if check_bonus_from_counts(hand_counts, bonus_seq):
            final_score += bonus_value
        print(f"transition {s_idx} 27 {s_terminal_idx} {float(final_score)} 1.0")

        if num_rem_cards == 0:
            continue

        next_state_probs_add = defaultdict(float)
        for value_drawn in range(1, 14):
            if rem_deck_counts[value_drawn] > 0:
                prob = rem_deck_counts[value_drawn] / num_rem_cards
                new_hand = hand_counts.copy()
                new_hand[value_drawn] = new_hand.get(value_drawn, 0) + 1
                
                if get_hand_sum_from_counts(new_hand) >= threshold:
                    next_state_probs_add[s_terminal_idx] += prob
                else:
                    s_next_idx = state_map[frozenset(new_hand.items())]
                    next_state_probs_add[s_next_idx] += prob
        
        for s_next, p in next_state_probs_add.items():
            print(f"transition {s_idx} 0 {s_next} 0.0 {p}")

        for action_id in range(1, 27):
            value_to_swap = action_id if action_id <= 13 else action_id - 13
            
            if hand_counts.get(value_to_swap, 0) > 0:
                next_state_probs_swap = defaultdict(float)
                temp_hand = hand_counts.copy()
                temp_hand[value_to_swap] -= 1
                if temp_hand[value_to_swap] == 0:
                    del temp_hand[value_to_swap]
                
                for value_drawn in range(1, 14):
                    if rem_deck_counts[value_drawn] > 0:
                        prob = rem_deck_counts[value_drawn] / num_rem_cards
                        new_hand = temp_hand.copy()
                        new_hand[value_drawn] = new_hand.get(value_drawn, 0) + 1

                        if get_hand_sum_from_counts(new_hand) >= threshold:
                           next_state_probs_swap[s_terminal_idx] += prob
                        else:
                           s_next_idx = state_map[frozenset(new_hand.items())]
                           next_state_probs_swap[s_next_idx] += prob
                
                for s_next, p in next_state_probs_swap.items():
                    print(f"transition {s_idx} {action_id} {s_next} 0.0 {p}")
            else:
                # Action is invalid (e.g., swapping a 5 when you have no 5s)
                # This is an impossible action, so no transition is generated.
                pass

    print("mdptype episodic")
    # print("discount 0.999999")
    print("discount 1.0")

if __name__ == "__main__":
    main()