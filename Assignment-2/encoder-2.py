#!/usr/bin/env python3
import argparse
from collections import Counter

def parse_game_config(path):
    with open(path, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]
    threshold = int(lines[1])
    bonus = int(lines[2])
    sequence = list(map(int, lines[3].split()))
    return threshold, bonus, sequence

def swap_action_index(card):
    value, suit = card
    return value if suit == 'H' else 13 + value

def add_action_index():
    return 0

def stop_action_index():
    return 27

def has_special_sequence(hand, sequence):
    values_in_hand = set(v for v, _ in hand)
    return all(s in values_in_hand for s in sequence)

def enumerate_hands(max_sum):
    hand_to_id = {}
    id_to_hand = {}

    def dfs(hand, counts, total_sum):
        if total_sum >= max_sum:
            return
        h = tuple(sorted(hand))
        if h not in hand_to_id:
            sid = len(hand_to_id)
            hand_to_id[h] = sid
            id_to_hand[sid] = h
        # Try adding each card not already in hand
        for value in range(1, 14):
            for suit in ['H', 'D']:
                card = (value, suit)
                if counts[card] < 1:  # only one copy per suit
                    counts[card] += 1
                    dfs(hand + (card,), counts, total_sum + value)
                    counts[card] -= 1

    counts = Counter()
    dfs((), counts, 0)
    return hand_to_id, id_to_hand

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--game_config', required=True)
    args = parser.parse_args()

    threshold, bonus, sequence = parse_game_config(args.game_config)
    hand_to_id, id_to_hand = enumerate_hands(threshold)
    S = len(hand_to_id)
    numStates = S + 2  # dummy terminal states: bust + stop
    A = 28  # Add + Swap(1-26) + Stop
    bust_state = S
    stop_state = S + 1

    print(f"numStates {numStates}")
    print(f"numActions {A}")

    # Generate transitions for each hand
    for hand, sid in hand_to_id.items():
        total_sum = sum(v for v, _ in hand)
        hand_counts = Counter(hand)

        # Build remaining deck
        deck_counts = Counter()
        for value in range(1, 14):
            deck_counts[(value, 'H')] = 2 - hand_counts.get((value, 'H'), 0)
            deck_counts[(value, 'D')] = 2 - hand_counts.get((value, 'D'), 0)
        remaining_cards = []
        for card, cnt in deck_counts.items():
            remaining_cards.extend([card] * cnt)
        total_remaining = len(remaining_cards)

        # Action 0: Add
        if total_remaining > 0:
            for card in remaining_cards:
                new_hand = hand + (card,)
                new_sum = total_sum + card[0]
                if new_sum >= threshold:
                    nsid = bust_state
                    reward = 0.0
                else:
                    nsid = hand_to_id[new_hand]
                    reward = 0.0
                p = 1.0 / total_remaining
                print(f"transition {sid} 0 {nsid} {reward} {p}")

        # Swap actions 1-26
        for card in hand:
            action = swap_action_index(card)
            if total_remaining == 0:
                continue
            for draw in remaining_cards:
                new_hand = list(hand)
                new_hand.remove(card)
                new_hand.append(draw)
                new_hand_sorted = tuple(sorted(new_hand))
                new_sum = sum(v for v, _ in new_hand_sorted)
                if new_sum >= threshold:
                    nsid = bust_state
                    reward = 0.0
                else:
                    nsid = hand_to_id[new_hand_sorted]
                    reward = 0.0
                p = 1.0 / total_remaining
                print(f"transition {sid} {action} {nsid} {reward} {p}")

        # Stop action 27
        reward = total_sum
        if has_special_sequence(hand, sequence):
            reward += bonus
        print(f"transition {sid} 27 {stop_state} {reward} 1.0")

    # End states
    print(f"end {bust_state} {stop_state}")
    print("mdptype episodic")
    print("discount 1.0")

if __name__ == "__main__":
    main()
