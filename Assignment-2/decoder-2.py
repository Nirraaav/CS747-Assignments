#!/usr/bin/env python3
import argparse
from collections import Counter

def read_value_policy(path):
    policy = {}
    with open(path, 'r') as f:
        for i, line in enumerate(f):
            action = int(line.strip().split()[1])
            policy[i] = action
    return policy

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
        for value in range(1, 14):
            for suit in ['H', 'D']:
                card = (value, suit)
                if counts[card] < 1:
                    counts[card] += 1
                    dfs(hand + (card,), counts, total_sum + value)
                    counts[card] -= 1

    counts = Counter()
    dfs((), counts, 0)
    return hand_to_id, id_to_hand

def parse_testcase(path):
    hands = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                cards = line.strip().split()
                hand = []
                for c in cards:
                    val = int(c[:-1])
                    suit = c[-1]
                    hand.append((val, suit))
                hands.append(tuple(sorted(hand)))
    return hands

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--value_policy', required=True)
    parser.add_argument('--testcase')
    parser.add_argument('--automate')
    parser.add_argument('--game_config')
    args = parser.parse_args()

    policy = read_value_policy(args.value_policy)

    max_sum = 26
    if args.game_config:
        with open(args.game_config, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]
            max_sum = int(lines[1])

    hand_to_id, id_to_hand = enumerate_hands(max_sum)

    if args.testcase:
        hands = parse_testcase(args.testcase)
        for hand in hands:
            sid = hand_to_id[hand]
            print(policy[sid])
    elif args.automate:
        for hand in sorted(hand_to_id.keys()):
            sid = hand_to_id[hand]
            action = policy[sid]
            hand_str = " ".join([f"{v}{s}" for (v, s) in hand])
            print(f"{hand_str} -> {action}")

if __name__ == "__main__":
    main()
