# Liar's Dice: can reinforcement learning learn to bluff?

CSE 352 (Fall 2026) project · Yadanshee Parikh & Nirupam

**Website:** play against the agents, watch them play each other, and see every chart at `web/` (GitHub Pages link: _add once Pages is on_). The [About page](web/about.html) is our write-up; this README has the same content.

We compare three ways of playing a bluffing game with hidden information:

| Agent | Idea | Course topic |
|---|---|---|
| **Determinized MCTS** | Guess the opponent's hidden die, run UCT tree search as if it were visible, repeat and vote. Our addition: weight the guesses by what the opponent's bids say | Games: MCTS |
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
| Determinized MCTS, uniform guesses (8 × 200), seed 0 | n/a | 0.195 | −0.470 | −0.387 | n/a |
| Determinized MCTS, uniform guesses, mean of 8 seeds | n/a | 0.29 | −0.24 | −0.14 | n/a |
| Determinized MCTS, guesses weighted by bids, mean of 8 seeds | n/a | 0.29 | 0.03 | 0.07 | n/a |
| Uniform random | 0.880 | −0.723 | −0.827 | −0.823 | 0.92 |
| *Best possible vs that bot (exact best response)* | | *0.681* | *0.561* | *0.620* | |

**What the baseline shows so far:**
1. **RL exploits the opponent it trains against almost perfectly.** Q-learning vs the bluffer earns 0.666 of a possible 0.681. Trained against all three bots, it comes within 0.004 of the best possible against the honest bot.
2. **...and that makes it easy to exploit.** The specialised agents have exploitability ≈ 0.76–0.86. A player who knows how they play beats them badly.
3. **Self-play trades exploitation for safety.** Self-play agents are much harder to exploit (0.25–0.33) but win less against any particular bot.
4. **How they bluff differs.** Both self-play agents bluff on about a third of opening bids. Q-learning is greedy, so for a given die it *always* bluffs or *always* tells the truth, which is predictable. REINFORCE mixes probabilities.
5. **Determinized MCTS ignores evidence.** Every guess of the hidden die is uniform, so it ignores the fact that the opponent's bid is a clue. Facing "one 4" while holding a 2, it calls Liar about 61% of the time, so it loses to honest players. More iterations help only slowly (−0.57 → −0.28 against the honest bot going from 100 to 1,600 iterations).

The MCTS scores vary a lot between seeds (about ±0.15 per hand), because each seed caches one search per situation and so plays a slightly different fixed strategy. Seed 0 above is at the unlucky end: over 8 seeds uniform MCTS averages −0.24 against the honest bot.

## Improving MCTS: reading the bids
`DeterminizedMCTS(belief="model")` weights each guess *g* of the hidden die by how likely the opponent's bids would be if it held *g*: the product over its bids of `bots.scripted_dist(g, history_before_bid, bluff=0.3, call=0.5)[bid]`. If no die explains the bids (all weights 0) it falls back to uniform. `belief="uniform"` is the original.

Experiment `mcts_belief` (8 seeds × 1,000 hands per bot):

| | vs bluffer | vs honest | vs caller |
|---|---|---|---|
| uniform guesses | 0.29 | −0.24 | −0.14 |
| weighted by bids | 0.29 | **0.03** | **0.07** |

Against the honest bot it improved in all 8 seeds (average gain 0.27 ± 0.07 standard error); against the caller +0.21; no change against the bluffer, whose bids are lies 60% of the time. Facing "one 4" while holding a 2, the share of search visits on Liar drops from 64% to 24%.

## Tweak experiments
`python scripts/run_experiments.py --seeds 3` (MCTS ones with `--seeds 8`) writes `results/exp_*.csv`; `python scripts/make_charts.py` turns them into `web/charts/*.png`. Means over seeds, ± one standard deviation in the charts. Full charts and explanations: [web/results.html](web/results.html).

| Experiment | What happened | Why we think so |
|---|---|---|
| `q_episodes` | Score vs bluffer 0.53 → 0.67 by 100k hands, then flat (best possible 0.681). Exploitability stays 0.74–0.82. | It only ever learns to punish the bluffer; nothing punishes its own habits. |
| `train_opponent` | Each bot is beaten best by the agent trained on it (0.67 / 0.56 / 0.62). Mixed is within 0.06 everywhere. Bluffer-trained drops to 0.44 vs honest. Self-play: 0.08–0.39 vs bots but exploitability 0.37 vs ~0.8. | Training on a liar teaches calling Liar a lot, the wrong habit against an honest player. |
| `q_method` | Q-learning 0.674, SARSA 0.675, Monte Carlo 0.654 vs bluffer (0.37 vs 0.46 vs honest). | MC targets include later exploratory moves, so they are noisier. |
| `q_alpha` | 0.05 best. 0.01 not done learning at 200k (0.619); 0.5 noisy (0.593, wide spread). | Too small is slow; too big overreacts to each hand. |
| `q_epsilon` | No effect (0.674–0.677). | The game is tiny and the bluffer is random enough that everything gets visited anyway. |
| `pg_baseline` | Exploitability 0.267 ± 0.005 with, 0.334 ± 0.070 without. | The baseline cuts gradient noise, so seeds end in the same place. |
| `pg_lr` | 0.1 best (0.27). 0.01 too slow (0.38). 0.5 unstable (0.57). | Big steps in self-play make both sides overreact to each other. |
| `q_vs_pg_self` | Self-play exploitability: Q-learning 0.43 ± 0.09, REINFORCE 0.27 ± 0.005. | Greedy play makes bluffs predictable; a safe bluffing strategy has to be random. |
| `mcts_iterations` | 25 → 100 iterations: −0.53 → −0.27 vs honest. 400: no further gain. | Searching harder can't fix a wrong guess of the hidden die. |
| `mcts_determinizations` | 1 → 16 guesses: −0.34 → −0.26 vs honest, overlapping error bars. | More uniform guesses just average towards the same wrong belief. |
| `mcts_c` | No clear effect. | At most 13 moves per node and hundreds of visits, so every move gets tried. |
| `mcts_belief` | See above: −0.24 → +0.03 vs honest. | The new part: the belief, not the search, was the problem. |

Also from `results/training_curves.json`: during self-play training Q-learning's exploitability jumps between 0.22 and 0.61 between checkpoints instead of settling, while REINFORCE settles smoothly at 0.25.

## Limitations
- **One die each.** Makes exact evaluation possible; five dice each would need function approximation instead of tables.
- **Scripted opponents.** Two fixed numbers each; real people adapt.
- **No exploitability for MCTS.** Only simulated scores against the bots, and they vary between seeds.
- **The MCTS opponent model is a guess** (a 30%-bluffing bot). Bids it thinks nobody would make give zero weight to every die, and it falls back to uniform. Its playouts still assume random play, so it sometimes raises with a bluff that a real opponent calls at once.
- **Strategy fusion.** Each MCTS search still plans as if it knew the hidden die, so it never bluffs deliberately.

## Repository layout
```
liarsdice/
  game.py        rules, action/bid-history encoding, payoffs, bluff definition
  policy.py      TabularPolicy: a probability table for all 24,576 information sets (+ save/export)
  bots.py        scripted opponents (bluff rate, call rate) and the 3 presets
  evaluate.py    exact head-to-head values, best response, exploitability, bluff stats, simulate()
  mcts.py        determinized MCTS (UCT + random rollouts), belief="uniform" or "model"
  qlearning.py   tabular Q-learning / SARSA / Monte Carlo, epsilon-greedy
  reinforce.py   tabular REINFORCE (softmax policy gradient) with optional baseline
scripts/
  train.py            train all agents -> models/, exports/, results/baseline.json, results/training_curves.json
  run_experiments.py  tweak experiments for the report -> results/exp_*.csv
  make_charts.py      charts for the website -> web/charts/*.png (needs matplotlib)
  play.py             terminal demo: watch agents or play against one
web/                  static website: Play, Watch, Results, About (rules and MCTS ported to js/)
tests/                pytest sanity tests (rules, payoffs, known exploitability values, learning works, MCTS belief)
models/               trained policies (.npz)
exports/              trained policies as JSON for the web front end
results/              baseline numbers, training curves, experiment CSVs
```

## Running it
```bash
pip install -r requirements.txt
python -m pytest -q                         # 14 tests, a few seconds
python scripts/train.py                     # trains everything (about 1 minute on a fast machine; may take a few minutes on a laptop)
python scripts/train.py --quick             # 5% of the training, as a smoke test
python scripts/run_experiments.py --list    # see the tweak experiments
python scripts/run_experiments.py --only q_alpha mcts_iterations --seeds 3
python scripts/make_charts.py               # needs matplotlib
python scripts/play.py --watch q_self pg_self
python scripts/play.py --play pg_self       # you vs the agent
python scripts/play.py --watch pg_self mcts_model   # MCTS that reads the bids
python -m http.server                       # then open http://localhost:8000/web/
```

The website is static (no server code). It loads the agents from `exports/*.json`, so serve the repository root, not `web/`. On GitHub Pages, deploy from `main` with folder `/ (root)`; the root `index.html` forwards to `web/`.

## Front-end data format (`exports/*.json`)
`policy[die - 1][mask]` is a list of `[action, probability]` pairs. `mask` is the bid history as a 12-bit integer: bit *b* is set if bid *b* was made. Bid *b* means quantity `b // 6 + 1` of face `b % 6 + 1`; action 12 is "Liar!". The player to move is `(number of set bits) % 2`. The same rules are in `liarsdice/game.py`.

## Who did what
- **Yadanshee Parikh:** game engine, scripted bots, determinized MCTS, Q-learning (with SARSA and Monte Carlo targets), REINFORCE, exact evaluation and exploitability, training script, experiment runner, terminal demo, first README.
- **Nirupam:** ran the experiments and made the charts, MCTS that reads the opponent's bids (plus its experiment and test), the website (rules and MCTS ported to JavaScript), the About page and this README update.

## References
- R. Sutton & A. Barto, *Reinforcement Learning: An Introduction* (2nd ed.): Q-learning, SARSA, REINFORCE.
- L. Kocsis & C. Szepesvári (2006), *Bandit based Monte-Carlo Planning*: UCT.
- P. Cowling, E. Powley & D. Whitehouse (2012), *Information Set Monte Carlo Tree Search*: why determinization struggles with hidden information ("strategy fusion").
- T. Neller & M. Lanctot (2013), *An Introduction to Counterfactual Regret Minimization*: Liar's Dice as a standard imperfect-information game.
