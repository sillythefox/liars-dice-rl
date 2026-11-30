"""Determinized Monte Carlo Tree Search (the tree-search baseline).

MCTS from class needs to see the whole state, but the opponent's die is hidden.
Determinization fixes that by guessing:
  1. sample a guess for the opponent's die (uniformly at random, or with
     belief="model" weighted by how well each guess explains the opponent's bids)
  2. run normal UCT MCTS on that now-fully-visible game
       selection (UCB1) -> expansion -> random rollout -> backpropagation
  3. repeat for n_determinizations guesses, add up the root visit counts,
     and play the most-visited action.
Known weakness (a key point for the report): each search plans as if it KNEW the
opponent's die ("strategy fusion"), so it bids confidently on guesses instead of
bluffing deliberately, and it never reasons about what its own bids reveal.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .bots import scripted_dist
from .game import LEGAL, LIAR, LIAR_PAYOFF, NUM_ACTIONS, NUM_BIDS, NUM_FACES, TO_MOVE


class DeterminizedMCTS:
    def __init__(self, n_determinizations: int = 8, iterations: int = 200, c: float = 1.4,
                 seed: int = 0, cache: bool = True, name: str | None = None,
                 belief: str = "uniform", model_bluff: float = 0.3, model_call: float = 0.5):
        if belief not in ("uniform", "model"):
            raise ValueError("belief must be 'uniform' or 'model'")
        self.belief = belief
        self.model_bluff = model_bluff   # guessed opponent model used when belief="model"
        self.model_call = model_call
        self.n_det = n_determinizations
        self.iters = iterations
        self.c = c
        self.rand = random.Random(seed)
        self.cache = {} if cache else None   # (die, mask) -> visit distribution
        self.name = name or f"MCTS(det={n_determinizations}, iters={iterations}, c={c}, belief={belief})"

    # ---------- what the opponent's bids say about its die ----------
    def guess_weights(self, mask: int) -> list[float]:
        """Weight for each possible opponent die g = 1..6.

        uniform: all equal.
        model:   P(opponent made the bids it made | it holds g), using a scripted
                 bot (bluff rate model_bluff, call rate model_call) as a guess of
                 how the opponent plays. Bids go up, so walking the set bits from
                 low to high replays the history in order.
        """
        if self.belief == "uniform":
            return [1.0] * NUM_FACES
        opp = 1 - TO_MOVE[mask]
        w = [1.0] * NUM_FACES
        before, k = 0, 0
        for b in range(NUM_BIDS):
            if not mask >> b & 1:
                continue
            if k % 2 == opp:                     # the opponent made bid b
                for g in range(1, NUM_FACES + 1):
                    w[g - 1] *= float(scripted_dist(g, before, self.model_bluff, self.model_call)[b])
            before |= 1 << b
            k += 1
        if sum(w) <= 0:                          # bids the model calls impossible: fall back
            return [1.0] * NUM_FACES
        return w

    # ---------- one UCT search on a fully visible game ----------
    def _rollout(self, mask, d0, d1):
        """Random play until someone calls Liar. Returns payoff to player 0."""
        while True:
            a = self.rand.choice(LEGAL[mask])
            if a == LIAR:
                return LIAR_PAYOFF[mask, d0 - 1, d1 - 1]
            mask |= 1 << a

    def _uct(self, root, d0, d1):
        N, Na, Wa = {}, {}, {}  # node visits, edge visits, edge total value (for the player who moved)
        for _ in range(self.iters):
            mask, path = root, []
            while True:
                acts = LEGAL[mask]
                untried = [a for a in acts if (mask, a) not in Na]
                if untried:                      # expansion
                    a = self.rand.choice(untried)
                    path.append((mask, a))
                    value = (LIAR_PAYOFF[mask, d0 - 1, d1 - 1] if a == LIAR
                             else self._rollout(mask | (1 << a), d0, d1))
                    break
                n = N[mask]                      # selection with UCB1
                logn = math.log(n)
                p = TO_MOVE[mask]
                best, best_a = -1e18, None
                for a in acts:
                    na = Na[(mask, a)]
                    s = Wa[(mask, a)] / na + self.c * math.sqrt(logn / na)
                    if s > best:
                        best, best_a = s, a
                path.append((mask, best_a))
                if best_a == LIAR:
                    value = LIAR_PAYOFF[mask, d0 - 1, d1 - 1]
                    break
                mask |= 1 << best_a
            for (m, a) in path:                  # backpropagation
                sign = 1.0 if TO_MOVE[m] == 0 else -1.0
                N[m] = N.get(m, 0) + 1
                Na[(m, a)] = Na.get((m, a), 0) + 1
                Wa[(m, a)] = Wa.get((m, a), 0.0) + sign * value
        visits = np.zeros(NUM_ACTIONS)
        for a in LEGAL[root]:
            visits[a] = Na.get((root, a), 0)
        return visits

    # ---------- public API ----------
    def visit_distribution(self, die: int, mask: int) -> np.ndarray:
        key = (die, mask)
        if self.cache is not None and key in self.cache:
            return self.cache[key]
        me = TO_MOVE[mask]
        total = np.zeros(NUM_ACTIONS)
        weights = self.guess_weights(mask)
        for _ in range(self.n_det):
            if self.belief == "uniform":                     # the sampled hidden die
                guess = self.rand.randint(1, NUM_FACES)
            else:
                guess = self.rand.choices(range(1, NUM_FACES + 1), weights=weights)[0]
            d0, d1 = (die, guess) if me == 0 else (guess, die)
            total += self._uct(mask, d0, d1)
        dist = total / total.sum()
        if self.cache is not None:
            self.cache[key] = dist
        return dist

    def __call__(self, die: int, mask: int, rng=None) -> int:
        """Play the most-visited action (signature used by game.play_hand)."""
        return int(np.argmax(self.visit_distribution(die, mask)))
