# Liar's Dice: can reinforcement learning learn to bluff?

CSE 352 (Fall 2026) project · Yadanshee Parikh & Nirupam

**Website:** https://sillythefox.github.io/liars-dice-rl/ : play against the agents, watch them play each other, and see every chart. The [About page](web/about.html) is our write-up, and [What we learned](web/learned.html) explains the project in plain words.

We compare two ways of playing a bluffing game with hidden information, search and reinforcement learning:

| Agent | Idea | Course topic |
|---|---|---|
| **Determinized MCTS** | Guess the opponent's hidden die, run UCT tree search as if it were visible, repeat and vote. Our addition: weight the guesses by what the opponent's bids say | Games: MCTS |
| **REINFORCE** | Learn a *probability* for every bid with policy gradient, so it can mix in bluffs | RL: policy gradient |
| **REINFORCE with a neural network** | Same rule, but a small network (18 inputs → 64 hidden ReLU units → 13 move scores, 2,061 weights, numpy from scratch) produces the probabilities instead of a table | RL: policy gradient, function approximation |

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
| REINFORCE, trained vs bluffer | 0.856 | 0.540 | 0.060 | 0.210 | 0.00 |
| REINFORCE, trained vs all 3 bots | 0.833 | **0.613** | **0.534** | **0.618** | 0.00 |
| Neural net REINFORCE, trained vs all 3 bots | 0.417 | 0.631 | 0.225 | 0.185 | 0.33 |
| Neural net REINFORCE, self-play (averaged) | 0.318 | 0.499 | 0.335 | 0.417 | 0.16 |
| REINFORCE, self-play | **0.248** | 0.313 | 0.224 | 0.263 | 0.33 |
| Determinized MCTS, uniform guesses (8 × 200), seed 0 | n/a | 0.195 | −0.470 | −0.387 | n/a |
| Determinized MCTS, uniform guesses, mean of 8 seeds | n/a | 0.29 | −0.24 | −0.14 | n/a |
| Determinized MCTS, guesses weighted by bids, mean of 8 seeds | n/a | 0.29 | 0.03 | 0.07 | n/a |
| Uniform random | 0.880 | −0.723 | −0.827 | −0.823 | 0.92 |
| *Best possible vs that bot (exact best response)* | | *0.681* | *0.561* | *0.620* | |

**What the baseline shows so far:**
1. **RL learns to beat the opponents it trains against.** REINFORCE trained on all three bots earns 0.61 / 0.53 / 0.62 per hand against them; the best possible is 0.68 / 0.56 / 0.62.
2. **...and that makes it easy to exploit.** The specialised agents have exploitability ≈ 0.83–0.86. A player who knows how they play beats them badly.
3. **Self-play trades exploitation for safety.** The self-play agent is much harder to exploit (0.25) but wins less against any particular bot.
4. **It learns to bluff, mostly in a fixed pattern.** Self-play REINFORCE bluffs on about a third of opening bids, but usually the same bluff with the same die. It mixes its moves only in some spots, which is why it is still beatable.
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
| `pg_episodes` | Self-play exploitability 0.65 (20k hands) → 0.36 (100k) → 0.37 (300k) → 0.25 (1M). | Each update is a small nudge from one noisy hand, so self-play needs a lot of hands. |
| `train_opponent` | Training on all three bots is best or within 0.02 everywhere (0.61 / 0.53 / 0.62). Bluffer-trained: 0.53 vs bluffer, 0.03 vs honest. Self-play: 0.28–0.34 vs bots, exploitability 0.37 vs 0.84–0.86. | Training on a liar teaches calling Liar a lot. It even underperforms against the bluffer: once a move's probability nears zero REINFORCE stops trying it, and varied opponents keep it exploring. |
| `nn_vs_table` | Same 400k hands. Self-play: network exploitability 0.29 vs table 0.37, and higher vs every bot. Vs all bots: table 0.61 / 0.53 / 0.62 but exploitability 0.84; network 0.64 / 0.29 / 0.30, exploitability 0.49. | The network shares its weights across situations: it learns faster and leaves fewer holes, but can't memorise a separate counter for every situation. Its self-play strategy swings between checkpoints, so it is scored averaged over the last 3/4 of training. |
| `pg_baseline` | Exploitability 0.267 ± 0.005 with, 0.334 ± 0.070 without. | The baseline cuts gradient noise, so seeds end in the same place. |
| `pg_lr` | 0.1 best (0.27). 0.01 too slow (0.38). 0.5 unstable (0.57). | Big steps in self-play make both sides overreact to each other. |
| `mcts_iterations` | 25 → 100 iterations: −0.53 → −0.27 vs honest. 400: no further gain. | Searching harder can't fix a wrong guess of the hidden die. |
| `mcts_determinizations` | 1 → 16 guesses: −0.34 → −0.26 vs honest, overlapping error bars. | More uniform guesses just average towards the same wrong belief. |
| `mcts_c` | No clear effect. | At most 13 moves per node and hundreds of visits, so every move gets tried. |
| `mcts_belief` | See above: −0.24 → +0.03 vs honest. | The new part: the belief, not the search, was the problem. |

Also from `results/training_curves.json`: the agents trained on bots stay above 0.8 exploitability throughout training, while self-play REINFORCE bounces early and settles at 0.25.

We first also built a Q-learning agent but dropped it to keep the project focused on one learning method plus the search method from class.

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
  reinforce.py   tabular REINFORCE (softmax policy gradient) with optional baseline
  nn_reinforce.py  REINFORCE with a small numpy neural network, plus checkpoint averaging for self-play
scripts/
  train.py            train all agents -> models/, exports/, results/baseline.json, results/training_curves.json
  run_experiments.py  tweak experiments for the report -> results/exp_*.csv
  make_charts.py      charts for the website -> web/charts/*.png (needs matplotlib)
  play.py             terminal demo: watch agents or play against one
web/                  static website: Play, Watch, Results, About, What we learned (rules and MCTS ported to js/)
tests/                pytest sanity tests (rules, payoffs, known exploitability values, learning works, MCTS belief)
models/               trained policies (.npz)
exports/              trained policies as JSON for the web front end
results/              baseline numbers, training curves, experiment CSVs
```

## Running it
```bash
pip install -r requirements.txt
python -m pytest -q                         # 16 tests, a few seconds
python scripts/train.py                     # trains everything (about 1 minute on a fast machine; may take a few minutes on a laptop)
python scripts/train.py --quick             # 5% of the training, as a smoke test
python scripts/run_experiments.py --list    # see the tweak experiments
python scripts/run_experiments.py --only pg_lr mcts_iterations --seeds 3
python scripts/make_charts.py               # needs matplotlib
python scripts/play.py --watch pg_self pg_mixed
python scripts/play.py --play pg_self       # you vs the agent
python scripts/play.py --watch pg_self mcts_model   # MCTS that reads the bids
python -m http.server                       # then open http://localhost:8000/web/
```

The website is static (no server code). It loads the agents from `exports/*.json`, so serve the repository root, not `web/`. On GitHub Pages, deploy from `main` with folder `/ (root)`; the root `index.html` forwards to `web/`.

## Front-end data format (`exports/*.json`)
`policy[die - 1][mask]` is a list of `[action, probability]` pairs. `mask` is the bid history as a 12-bit integer: bit *b* is set if bid *b* was made. Bid *b* means quantity `b // 6 + 1` of face `b % 6 + 1`; action 12 is "Liar!". The player to move is `(number of set bits) % 2`. The same rules are in `liarsdice/game.py`.

## Who did what
- **Yadanshee Parikh:** game engine, scripted bots, determinized MCTS, REINFORCE, exact evaluation and exploitability, training script, experiment runner, terminal demo, first README, the switch to REINFORCE only (new training experiments), the neural-network REINFORCE and the What we learned page.
- **Nirupam:** ran the experiments and made the charts, MCTS that reads the opponent's bids (plus its experiment and test), the website (rules and MCTS ported to JavaScript), the About page and this README update.

## References
- R. Sutton & A. Barto, *Reinforcement Learning: An Introduction* (2nd ed.): policy gradients and REINFORCE.
- R. J. Williams (1992), *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*: the original REINFORCE paper.
- L. Kocsis & C. Szepesvári (2006), *Bandit based Monte-Carlo Planning*: UCT.
- P. Cowling, E. Powley & D. Whitehouse (2012), *Information Set Monte Carlo Tree Search*: why determinization struggles with hidden information ("strategy fusion").
- T. Neller & M. Lanctot (2013), *An Introduction to Counterfactual Regret Minimization*: Liar's Dice as a standard imperfect-information game.
