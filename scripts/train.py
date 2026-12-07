"""Train every agent with its default settings and write the baseline results.

    python scripts/train.py            # full run
    python scripts/train.py --quick    # 5% of the training, for a fast smoke test

Outputs
  models/<agent>.npz            trained policy tables (load with TabularPolicy.load_npz)
  exports/<agent>.json          the same policies in a compact JSON for the web front end
  results/baseline.json         every number in the results table (see README)
  results/training_curves.json  exploitability / win rate during training
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from liarsdice import bots, evaluate as ev                      # noqa: E402
from liarsdice.mcts import DeterminizedMCTS                     # noqa: E402
from liarsdice.policy import TabularPolicy                      # noqa: E402
from liarsdice.nn_reinforce import NeuralReinforce, train_selfplay_averaged
from liarsdice.reinforce import Reinforce                       # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    k = 0.05 if args.quick else 1.0
    for d in ("models", "exports", "results"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)

    opp = {n: bots.preset(n) for n in bots.PRESETS}
    mixed = list(opp.values())

    # name -> (constructor, training opponent, episodes, description)
    runs = {
        "pg_bluffer": (lambda: Reinforce(seed=args.seed), opp["bluffer"], 400_000, "REINFORCE trained vs the bluffer bot"),
        "pg_mixed":  (lambda: Reinforce(seed=args.seed), mixed, 400_000, "REINFORCE trained vs all three bots"),
        "pg_self":   (lambda: Reinforce(seed=args.seed), "self", 1_000_000, "REINFORCE self-play"),
    }

    results, curves, policies = {"agents": {}}, {}, {}
    for name, (make, train_opp, episodes, desc) in runs.items():
        episodes = int(episodes * k)
        agent = make()
        curve = []
        ref = opp["bluffer"] if train_opp == "self" else (train_opp if not isinstance(train_opp, list) else None)

        def log(a, curve=curve, ref=ref):
            pol = a.policy()
            pt = {"episodes": a.episodes, "exploitability": ev.exploitability(pol)}
            if ref is not None:
                pt["vs_train_opponent"] = ev.head_to_head(pol, ref)
            curve.append(pt)

        t = time.time()
        agent.train(train_opp, episodes, callback=log, callback_every=max(1, episodes // 20))
        pol = agent.policy(name)
        policies[name] = pol
        pol.save_npz(os.path.join(ROOT, "models", f"{name}.npz"))
        pol.export_json(os.path.join(ROOT, "exports", f"{name}.json"))
        curves[name] = curve
        print(f"trained {name:11s} {episodes:>9,} hands in {time.time() - t:6.1f}s")
        results["agents"][name] = {"description": desc, "episodes": episodes}

    # ---- the same REINFORCE rule with a small neural network instead of a table ----
    def nn_log(net, curve):
        curve.append({"episodes": net.episodes, "exploitability": ev.exploitability(net.policy())})

    t = time.time()
    net = NeuralReinforce(lr=0.005, seed=args.seed, name="nn_self")
    curves["nn_self"] = []
    pol = train_selfplay_averaged(net, int(400_000 * k), start=int(100_000 * k), every=max(1000, int(10_000 * k)),
                                  callback=lambda n: nn_log(n, curves["nn_self"]))
    pol.name = "nn_self"
    net.save(os.path.join(ROOT, "models", "nn_self_network.npz"))
    net.export_weights_json(os.path.join(ROOT, "exports", "nn_self_network.json"))
    print(f"trained nn_self     {net.episodes:>9,} hands in {time.time() - t:6.1f}s  ({net.n_parameters():,} weights)")
    results["agents"]["nn_self"] = {"description": "REINFORCE neural net, self-play, strategy averaged over checkpoints",
                                    "episodes": net.episodes, "weights": net.n_parameters()}
    policies["nn_self"] = pol

    t = time.time()
    net = NeuralReinforce(lr=0.005, seed=args.seed, name="nn_mixed")
    curves["nn_mixed"] = []
    net.train(mixed, int(400_000 * k), callback=lambda n: nn_log(n, curves["nn_mixed"]),
              callback_every=max(1000, int(20_000 * k)))
    pol = net.policy("nn_mixed")
    net.save(os.path.join(ROOT, "models", "nn_mixed_network.npz"))
    print(f"trained nn_mixed    {net.episodes:>9,} hands in {time.time() - t:6.1f}s")
    results["agents"]["nn_mixed"] = {"description": "REINFORCE neural net trained vs all three bots",
                                     "episodes": net.episodes, "weights": net.n_parameters()}
    policies["nn_mixed"] = pol
    for name in ("nn_self", "nn_mixed"):
        policies[name].save_npz(os.path.join(ROOT, "models", f"{name}.npz"))
        policies[name].export_json(os.path.join(ROOT, "exports", f"{name}.json"))

    for n, p in opp.items():
        policies["bot_" + n] = p
    policies["random"] = TabularPolicy.uniform()

    # exact metrics for every tabular policy
    for name, pol in policies.items():
        row = results["agents"].setdefault(name, {"description": pol.name})
        row["exploitability"] = ev.exploitability(pol)
        row["opening_bluff_rate"] = ev.opening_bluff_rate(pol)
        row["bluff_share"] = ev.bluff_share(pol)
        row["vs_bots"] = {n: ev.head_to_head(pol, b) for n, b in opp.items()}
        row["vs_random"] = ev.head_to_head(pol, policies["random"])

    # head-to-head matrix between the learned agents (exact)
    learned = list(runs) + ["nn_self", "nn_mixed"]
    results["h2h_matrix"] = {a: {b: (ev.head_to_head(policies[a], policies[b]) if a != b else 0.0)
                                  for b in learned} for a in learned}

    # MCTS is not a table, so it is evaluated by simulated hands
    hands = max(100, int(2000 * k))
    mcts = DeterminizedMCTS(n_determinizations=8, iterations=200, seed=args.seed)
    t = time.time()
    results["agents"]["mcts"] = {
        "description": mcts.name,
        "vs_bots": {n: ev.simulate(mcts, b, hands, seed=1) for n, b in opp.items()},
        "vs_agents": {n: ev.simulate(mcts, policies[n], hands, seed=2) for n in learned},
        "note": "sampled: mean payoff per hand +- stderr over `hands` hands",
    }
    print(f"evaluated MCTS in {time.time() - t:.1f}s")

    with open(os.path.join(ROOT, "results", "baseline.json"), "w") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(ROOT, "results", "training_curves.json"), "w") as f:
        json.dump(curves, f, indent=1)

    # short summary table
    print(f"\n{'agent':12s} {'exploit.':>9s} {'vs bluffer':>11s} {'vs honest':>10s} {'vs caller':>10s} {'open-bluff':>11s}")
    for name, r in results["agents"].items():
        vb = r["vs_bots"]
        g = (lambda x: x["mean"]) if name == "mcts" else (lambda x: x)
        ex = f"{r['exploitability']:9.3f}" if "exploitability" in r else f"{'n/a':>9s}"
        ob = f"{r['opening_bluff_rate']:11.2f}" if "opening_bluff_rate" in r else f"{'n/a':>11s}"
        print(f"{name:12s} {ex} {g(vb['bluffer']):11.3f} {g(vb['honest']):10.3f} {g(vb['caller']):10.3f} {ob}")


if __name__ == "__main__":
    main()
