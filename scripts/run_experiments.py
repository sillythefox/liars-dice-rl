"""Tweak experiments for the report: change one setting at a time, measure the effect.

    python scripts/run_experiments.py --list                 # show all experiments
    python scripts/run_experiments.py --only q_alpha q_method # run some
    python scripts/run_experiments.py                         # run all
    python scripts/run_experiments.py --quick                 # tiny version (smoke test)
    python scripts/run_experiments.py --seeds 3               # repeat with 3 seeds (error bars)

Each experiment writes results/exp_<name>.csv with one row per (setting, seed):
  setting, seed, episodes, exploitability, vs_bluffer, vs_honest, vs_caller, opening_bluff_rate
(MCTS rows use sampled means instead of exact values and leave exploitability empty.)
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from liarsdice import bots, evaluate as ev           # noqa: E402
from liarsdice.mcts import DeterminizedMCTS          # noqa: E402
from liarsdice.qlearning import QLearner             # noqa: E402
from liarsdice.reinforce import Reinforce            # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OPP = {n: bots.preset(n) for n in bots.PRESETS}
MIXED = list(OPP.values())
OPPONENTS = {"bluffer": OPP["bluffer"], "honest": OPP["honest"], "caller": OPP["caller"], "mixed": MIXED, "self": "self"}

# name -> (question it answers, list of (setting label, factory(seed) -> trained-agent-builder))
# Each factory returns (agent, training opponent, episodes).
EXPERIMENTS = {
    "q_alpha": ("Q-learning: effect of the learning rate alpha (trained vs bluffer)",
                [(f"alpha={a}", lambda s, a=a: (QLearner(alpha=a, seed=s), "bluffer", 200_000)) for a in (0.01, 0.05, 0.2, 0.5)]),
    "q_epsilon": ("Q-learning: effect of exploration epsilon (trained vs bluffer)",
                  [(f"epsilon={e}", lambda s, e=e: (QLearner(epsilon=e, seed=s), "bluffer", 200_000)) for e in (0.01, 0.1, 0.3, 0.5)]),
    "q_method": ("Q-learning vs SARSA vs Monte Carlo targets (trained vs bluffer)",
                 [(m, lambda s, m=m: (QLearner(method=m, seed=s), "bluffer", 200_000)) for m in ("q", "sarsa", "mc")]),
    "q_episodes": ("Q-learning: how much training is enough? (trained vs bluffer)",
                   [(f"{n:,}", lambda s, n=n: (QLearner(seed=s), "bluffer", n)) for n in (5_000, 20_000, 100_000, 400_000)]),
    "train_opponent": ("Who you train against: does it generalise to other opponents? (Q-learning)",
                       [(o, lambda s, o=o: (QLearner(seed=s), o, 400_000)) for o in ("bluffer", "honest", "caller", "mixed", "self")]),
    "pg_baseline": ("REINFORCE with vs without a baseline (self-play)",
                    [(f"baseline={b}", lambda s, b=b: (Reinforce(baseline=b, seed=s), "self", 500_000)) for b in (True, False)]),
    "pg_lr": ("REINFORCE: learning rate (self-play)",
              [(f"lr={lr}", lambda s, lr=lr: (Reinforce(lr=lr, seed=s), "self", 500_000)) for lr in (0.01, 0.1, 0.5)]),
    "q_vs_pg_self": ("Self-play: greedy Q-learning vs stochastic REINFORCE",
                     [("Q-learning", lambda s: (QLearner(seed=s), "self", 500_000)),
                      ("REINFORCE", lambda s: (Reinforce(seed=s), "self", 500_000))]),
    "mcts_iterations": ("MCTS: iterations per determinization",
                        [(f"iters={n}", lambda s, n=n: (DeterminizedMCTS(iterations=n, seed=s), None, 0)) for n in (25, 100, 400)]),
    "mcts_determinizations": ("MCTS: number of sampled guesses of the hidden die",
                              [(f"dets={n}", lambda s, n=n: (DeterminizedMCTS(n_determinizations=n, seed=s), None, 0)) for n in (1, 4, 16)]),
    "mcts_c": ("MCTS: UCB exploration constant c",
               [(f"c={c}", lambda s, c=c: (DeterminizedMCTS(c=c, seed=s), None, 0)) for c in (0.5, 1.4, 3.0)]),
    "mcts_belief": ("MCTS: uniform guesses vs guesses weighted by the opponent's bids",
                    [(f"belief={b}", lambda s, b=b: (DeterminizedMCTS(belief=b, seed=s), None, 0)) for b in ("uniform", "model")]),
}

FIELDS = ["setting", "seed", "episodes", "exploitability", "vs_bluffer", "vs_honest", "vs_caller",
          "opening_bluff_rate", "seconds"]


def run_one(factory, seed, scale, mcts_hands):
    agent, opp_name, episodes = factory(seed)
    t = time.time()
    row = {"seed": seed}
    if isinstance(agent, DeterminizedMCTS):
        for n, b in OPP.items():
            row[f"vs_{n}"] = ev.simulate(agent, b, mcts_hands, seed=seed)["mean"]
        row.update(episodes=0, exploitability="", opening_bluff_rate="")
    else:
        episodes = max(1000, int(episodes * scale))
        agent.train(OPPONENTS[opp_name], episodes)
        pol = agent.policy()
        row.update(episodes=episodes, exploitability=ev.exploitability(pol),
                   opening_bluff_rate=ev.opening_bluff_rate(pol),
                   **{f"vs_{n}": ev.head_to_head(pol, b) for n, b in OPP.items()})
    row["seconds"] = round(time.time() - t, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--quick", action="store_true", help="5%% of the training, few MCTS hands")
    ap.add_argument("--seeds", type=int, default=1)
    args = ap.parse_args()
    if args.list:
        for k, (q, s) in EXPERIMENTS.items():
            print(f"{k:22s} {q}  [{', '.join(x[0] for x in s)}]")
        return
    scale = 0.05 if args.quick else 1.0
    mcts_hands = 100 if args.quick else 1000
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    for name in args.only or EXPERIMENTS:
        question, settings = EXPERIMENTS[name]
        print(f"\n== {name}: {question}")
        path = os.path.join(ROOT, "results", f"exp_{name}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for label, factory in settings:
                for seed in range(args.seeds):
                    row = run_one(factory, seed, scale, mcts_hands)
                    row["setting"] = label
                    w.writerow(row)
                    ex = f"{row['exploitability']:.3f}" if row["exploitability"] != "" else "  n/a"
                    print(f"  {label:16s} seed {seed}  exploit {ex}  vs bluffer {row['vs_bluffer']:+.3f}  "
                          f"honest {row['vs_honest']:+.3f}  caller {row['vs_caller']:+.3f}  ({row['seconds']}s)")
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
