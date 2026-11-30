"""Terminal demo: watch two agents play, or play against one yourself.

    python scripts/play.py --watch q_self pg_self          # watch two trained agents
    python scripts/play.py --watch mcts bot_bluffer         # MCTS vs a scripted bot
    python scripts/play.py --play pg_self                   # you vs an agent

Agent names: any file in models/ (e.g. q_bluffer, pg_self), mcts, mcts_model (reads the bids), random,
or bot_bluffer / bot_honest / bot_caller. Run scripts/train.py first.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from liarsdice import bots                                         # noqa: E402
from liarsdice.game import LEGAL, LIAR, action_name, is_bluff, last_bid, liar_payoff, to_move  # noqa: E402
from liarsdice.mcts import DeterminizedMCTS                        # noqa: E402
from liarsdice.policy import TabularPolicy                         # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def load(name):
    if name == "mcts":
        return DeterminizedMCTS()
    if name == "mcts_model":
        return DeterminizedMCTS(belief="model")
    if name == "random":
        return TabularPolicy.uniform()
    if name.startswith("bot_"):
        return bots.preset(name[4:])
    return TabularPolicy.load_npz(os.path.join(ROOT, "models", f"{name}.npz"))


def thinking(agent, die, mask):
    if isinstance(agent, TabularPolicy):
        return agent.describe(die, mask)
    if isinstance(agent, DeterminizedMCTS):
        d = agent.visit_distribution(die, mask)
        top = [a for a in np.argsort(-d) if d[a] > 0.01][:5]
        return "MCTS visits: " + ", ".join(f"{action_name(a)} {d[a]:.0%}" for a in top)
    return ""


def hand(agents, names, human, rng):
    d = [int(x) for x in rng.integers(1, 7, size=2)]
    mask = 0
    print(f"\n--- new hand: {names[0]} opens ---")
    if human is not None:
        print(f"Your die: {d[human]}")
    while True:
        p = to_move(mask)
        if p == human:
            opts = LEGAL[mask]
            print("  options: " + "  ".join(f"[{i}] {action_name(a)}" for i, a in enumerate(opts)))
            while True:
                s = input("  your choice: ").strip()
                if s.isdigit() and int(s) < len(opts):
                    a = opts[int(s)]
                    break
        else:
            if human is None:
                print(f"  ({names[p]} holds {d[p]}; thinking: {thinking(agents[p], d[p], mask)})")
            a = agents[p](d[p], mask, rng)
        tag = ""
        if a != LIAR and human is None:
            tag = "   <- BLUFF" if is_bluff(a, d[p]) else "   (honest)"
        print(f"{names[p]}: {action_name(a)}{tag}")
        if a == LIAR:
            r = liar_payoff(mask, d[0], d[1])
            print(f"Reveal: dice {d[0]} and {d[1]}. Claim '{action_name(last_bid(mask))}' -> "
                  f"{names[0] if r > 0 else names[1]} wins")
            return r
        mask |= 1 << a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", nargs=2, metavar=("AGENT0", "AGENT1"))
    ap.add_argument("--play", metavar="AGENT")
    ap.add_argument("--hands", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.watch:
        names = list(args.watch)
        agents = [load(n) for n in names]
        score = [0, 0]
        for _ in range(args.hands):
            r = hand(agents, names, None, rng)
            score[0 if r > 0 else 1] += 1
        print(f"\nScore: {names[0]} {score[0]} - {score[1]} {names[1]}")
    elif args.play:
        opponent = load(args.play)
        score = [0, 0]
        for i in range(args.hands):
            human = i % 2
            agents = [None, opponent] if human == 0 else [opponent, None]
            names = ["You", args.play] if human == 0 else [args.play, "You"]
            r = hand(agents, names, human, rng)
            you_won = (r > 0) == (human == 0)
            score[0 if you_won else 1] += 1
        print(f"\nScore: You {score[0]} - {score[1]} {args.play}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
