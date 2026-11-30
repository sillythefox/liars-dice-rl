# Liar's Dice: can reinforcement learning learn to bluff?

CSE 352 (Fall 2026) project · Yadanshee Parikh & Nirupam

We compare three ways of playing a bluffing game with hidden information:

| Agent | Idea | Course topic |
|---|---|---|
| **Determinized MCTS** | Guess the opponent's hidden die, run UCT tree search as if it were visible, repeat and vote | Games: MCTS |
| **Q-learning** (+ SARSA, Monte Carlo variants) | Learn the value of every bid in every situation from wins and losses, ε-greedy exploration | RL: MDPs, Q-learning |
| **REINFORCE** | Learn a *probability* for every bid with policy gradient, so it can mix in bluffs | RL: policy gradient |

They train against scripted opponents with human-like styles (a bluffer, an honest player and a paranoid caller) or against themselves (self-play).

## The game (simplified)
Two players, **one six-sided die each**, hidden. Players take turns claiming something about *both* dice together ("at least one 4", "two 3s"). Each claim must be higher than the last. Instead of bidding, a player may call **"Liar!"**: the dice are revealed and whoever was wrong loses (+1 / −1). A **bluff** is a bid your own die doesn't back up.

**As a search problem:**
- **State:** both dice + the bid history. A player only sees an *information set*: own die + bid history (6 × 4,096 = 24,576 of them).
- **Actions:** 12 bids ("one 1" … "two 6s") higher than the last bid, plus "Liar!" (not on the opening move).
- **Transition:** add the bid to the history and pass the turn. "Liar!" ends the hand.
- **Terminal test / payoff:** "Liar!" called → reveal → ±1.
- **Branching factor:** at most 13, shrinking as bids rise. **Depth:** at most 13. **Tree size:** 36 deals × 4,096 histories.
- **Uncertainty:** random dice (chance), the hidden die (sampled by MCTS), random MCTS rollouts, ε-greedy exploration, stochastic REINFORCE policies and stochastic opponents.

## How we measure
The game is small enough to compute values **exactly** instead of estimating them from simulated games:
- **vs bot X:** average payoff per hand against bot X, over both seats (+1 = always win).
- **Exploitability:** how much a *perfect* counter-strategy wins per hand against the agent, found by searching the whole game tree. 0 = unbeatable; higher = easier to beat.
- **Opening bluff rate:** share of opening bids the agent's own die doesn't back up.
- MCTS isn't a table, so it's evaluated by simulating 2,000 hands (± ~0.02).

## Baseline results (`results/baseline.json`)

| Agent | Exploitability ↓ | vs bluffer | vs honest | vs caller | Opening bluff rate |
|---|---|---|---|---|---|
| Q-learning, trained vs bluffer | 0.755 | **0.666** | 0.382 | 0.396 | 0.17 |
| Q-learning, trained vs all 3 bots | 0.782 | 0.624 | **0.557** | **0.595** | 0.00 |
| Q-learning, self-play | 0.333 | 0.489 | 0.173 | 0.208 | 0.33 |
| REINFORCE, trained vs bluffer | 0.856 | 0.540 | 0.060 | 0.210 | 0.00 |
| REINFORCE, self-play | **0.248** | 0.313 | 0.224 | 0.263 | 0.33 |
| Determinized MCTS (8 guesses × 200 iterations) | n/a | 0.195 | −0.470 | −0.387 | n/a |
| Uniform random | 0.880 | −0.723 | −0.827 | −0.823 | 0.92 |
| *Best possible vs that bot (exact best response)* | | *0.681* | *0.561* | *0.620* | |

**What the baseline shows so far:**
1. **RL exploits the opponent it trains against almost perfectly.** Q-learning vs the bluffer earns 0.666 of a possible 0.681. Trained against all three bots, it comes within 0.004 of the best possible against the honest bot.
2. **...and that makes it easy to exploit.** The specialised agents have exploitability ≈ 0.76–0.86. A player who knows how they play beats them badly.
3. **Self-play trades exploitation for safety.** Self-play agents are much harder to exploit (0.25–0.33) but win less against any particular bot.
4. **How they bluff differs.** Both self-play agents bluff on about a third of opening bids. Q-learning is greedy, so for a given die it *always* bluffs or *always* tells the truth, which is predictable. REINFORCE mixes probabilities.
5. **Determinized MCTS ignores evidence.** Every guess of the hidden die is uniform, so it ignores the fact that the opponent's bid is a clue. Facing "one 4" while holding a 2, it calls Liar about 61% of the time, so it loses to honest players. More iterations help only slowly (−0.57 → −0.28 against the honest bot going from 100 to 1,600 iterations).

## Repository layout
```
liarsdice/
  game.py        rules, action/bid-history encoding, payoffs, bluff definition
  policy.py      TabularPolicy: a probability table for all 24,576 information sets (+ save/export)
  bots.py        scripted opponents (bluff rate, call rate) and the 3 presets
  evaluate.py    exact head-to-head values, best response, exploitability, bluff stats, simulate()
  mcts.py        determinized MCTS (UCT + random rollouts)
  qlearning.py   tabular Q-learning / SARSA / Monte Carlo, epsilon-greedy
  reinforce.py   tabular REINFORCE (softmax policy gradient) with optional baseline
scripts/
  train.py            train all agents -> models/, exports/, results/baseline.json, results/training_curves.json
  run_experiments.py  tweak experiments for the report -> results/exp_*.csv
  play.py             terminal demo: watch agents or play against one
tests/                pytest sanity tests (rules, payoffs, known exploitability values, learning works)
models/               trained policies (.npz)
exports/              trained policies as JSON for the web front end
results/              baseline numbers, training curves, experiment CSVs
```

## Running it
```bash
pip install -r requirements.txt
python -m pytest -q                         # 13 tests, a few seconds
python scripts/train.py                     # trains everything (about 1 minute on a fast machine; may take a few minutes on a laptop)
python scripts/train.py --quick             # 5% of the training, as a smoke test
python scripts/run_experiments.py --list    # see the tweak experiments
python scripts/run_experiments.py --only q_alpha mcts_iterations --seeds 3
python scripts/play.py --watch q_self pg_self
python scripts/play.py --play pg_self       # you vs the agent
```

## Front-end data format (`exports/*.json`)
`policy[die - 1][mask]` is a list of `[action, probability]` pairs. `mask` is the bid history as a 12-bit integer: bit *b* is set if bid *b* was made. Bid *b* means quantity `b // 6 + 1` of face `b % 6 + 1`; action 12 is "Liar!". The player to move is `(number of set bits) % 2`. The same rules are in `liarsdice/game.py`.

## References
- R. Sutton & A. Barto, *Reinforcement Learning: An Introduction* (2nd ed.): Q-learning, SARSA, REINFORCE.
- L. Kocsis & C. Szepesvári (2006), *Bandit based Monte-Carlo Planning*: UCT.
- P. Cowling, E. Powley & D. Whitehouse (2012), *Information Set Monte Carlo Tree Search*: why determinization struggles with hidden information ("strategy fusion").
- T. Neller & M. Lanctot (2013), *An Introduction to Counterfactual Regret Minimization*: Liar's Dice as a standard imperfect-information game.
