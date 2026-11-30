"""Determinized Monte Carlo Tree Search (the tree-search baseline).

MCTS from class needs to see the whole state, but the opponent's die is hidden.
Determinization fixes that by guessing:
  1. sample a guess for the opponent's die (uniformly at random)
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

from .game import LEGAL, LIAR, LIAR_PAYOFF, NUM_ACTIONS, NUM_FACES, TO_MOVE


class DeterminizedMCTS:
    def __init__(self, n_determinizations: int = 8, iterations: int = 200, c: float = 1.4,
                 seed: int = 0, cache: bool = True, name: str | None = None):
        self.n_det = n_determinizations
        self.iters = iterations
        self.c = c
        self.rand = random.Random(seed)
        self.cache = {} if cache else None   # (die, mask) -> visit distribution
        self.name = name or f"MCTS(det={n_determinizations}, iters={iterations}, c={c})"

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
        for _ in range(self.n_det):
            guess = self.rand.randint(1, NUM_FACES)           # the sampled hidden die
            d0, d1 = (die, guess) if me == 0 else (guess, die)
            total += self._uct(mask, d0, d1)
        dist = total / total.sum()
        if self.cache is not None:
            self.cache[key] = dist
        return dist

    def __call__(self, die: int, mask: int, rng=None) -> int:
        """Play the most-visited action (signature used by game.play_hand)."""
        return int(np.argmax(self.visit_distribution(die, mask)))
