"""Tweak experiments for the report: change one setting at a time, measure the effect.

    python scripts/run_experiments.py --list                 # show all experiments
    python scripts/run_experiments.py --only pg_lr mcts_belief # run some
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
from liarsdice.nn_reinforce import NeuralReinforce, train_selfplay_averaged  # noqa: E402
from liarsdice.reinforce import Reinforce            # noqa: E402


class AveragedSelfPlayNet:
    """Neural-net REINFORCE in self-play, scored on its strategy averaged over checkpoints."""

    def __init__(self, seed):
        self.net = NeuralReinforce(lr=0.005, seed=seed)
        self._policy = None

    def train(self, opponent, episodes):
        self._policy = train_selfplay_averaged(self.net, episodes, start=episodes // 4)
        return self

    def policy(self):
        return self._policy

ROOT = os.path.join(os.path.dirname(__file__), "..")
OPP = {n: bots.preset(n) for n in bots.PRESETS}
MIXED = list(OPP.values())
OPPONENTS = {"bluffer": OPP["bluffer"], "honest": OPP["honest"], "caller": OPP["caller"], "mixed": MIXED, "self": "self"}

# name -> (question it answers, list of (setting label, factory(seed) -> trained-agent-builder))
# Each factory returns (agent, training opponent, episodes).
EXPERIMENTS = {
    "pg_episodes": ("REINFORCE: how much self-play training is enough?",
                    [(f"{n:,}", lambda s, n=n: (Reinforce(seed=s), "self", n)) for n in (20_000, 100_000, 300_000, 1_000_000)]),
    "train_opponent": ("Who you train against: does it generalise to other opponents? (REINFORCE)",
                       [(o, lambda s, o=o: (Reinforce(seed=s), o, 400_000)) for o in ("bluffer", "honest", "caller", "mixed", "self")]),
    "nn_vs_table": ("Same REINFORCE rule, table vs neural network (400,000 hands each)",
                    [("table, self-play", lambda s: (Reinforce(seed=s), "self", 400_000)),
                     ("network, self-play", lambda s: (AveragedSelfPlayNet(s), "self", 400_000)),
                     ("table, vs all bots", lambda s: (Reinforce(seed=s), "mixed", 400_000)),
                     ("network, vs all bots", lambda s: (NeuralReinforce(lr=0.005, seed=s), "mixed", 400_000))]),
    "pg_baseline": ("REINFORCE with vs without a baseline (self-play)",
                    [(f"baseline={b}", lambda s, b=b: (Reinforce(baseline=b, seed=s), "self", 500_000)) for b in (True, False)]),
    "pg_lr": ("REINFORCE: learning rate (self-play)",
              [(f"lr={lr}", lambda s, lr=lr: (Reinforce(lr=lr, seed=s), "self", 500_000)) for lr in (0.01, 0.1, 0.5)]),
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
