"""Tabular Q-learning (and SARSA / Monte Carlo variants) for Liar's Dice.

From the learner's point of view the opponent is part of the environment, so
the game becomes an episodic MDP:
  state  s = information set (own die, bid history)          24,576 states
  action a = a legal bid or LIAR                              up to 13
  reward   = +1 / -1 when the hand ends, 0 otherwise; gamma = 1
  next state s' = the learner's NEXT decision point (after the opponent replies)

Update rules (method=...):
  "q"     Q(s,a) += alpha * (r + max_a' Q(s',a') - Q(s,a))     off-policy, Lecture 10
  "sarsa" Q(s,a) += alpha * (r + Q(s',a') - Q(s,a))            on-policy (a' = action actually taken)
  "mc"    Q(s,a) += alpha * (G - Q(s,a))                        G = final reward of the hand
Exploration: epsilon-greedy (random legal action with probability epsilon).
Training opponent: a TabularPolicy, a list of them (one picked per hand), or "self"
(self-play: both seats use and update the same Q-table).
"""
from __future__ import annotations

import random

import numpy as np

from .game import LEGAL, LIAR, LIAR_PAYOFF, NUM_ACTIONS, NUM_FACES, NUM_MASKS, TO_MOVE
from .policy import TabularPolicy


def sample_from(probs_row, mask, rand):
    """Sample a legal action from a probability row (fast, no numpy rng)."""
    r = rand.random()
    acts = LEGAL[mask]
    for a in acts:
        r -= probs_row[a]
        if r <= 0:
            return a
    return acts[-1]


class QLearner:
    def __init__(self, alpha=0.05, epsilon=0.1, method="q", seed=0, name=None):
        assert method in ("q", "sarsa", "mc")
        self.alpha, self.epsilon, self.method = alpha, epsilon, method
        self.Q = np.zeros((NUM_FACES, NUM_MASKS, NUM_ACTIONS))
        self.visits = np.zeros((NUM_FACES, NUM_MASKS), dtype=np.int64)
        self.rand = random.Random(seed)
        self.episodes = 0
        self.name = name or f"Q-learning({method}, a={alpha}, eps={epsilon})"

    def greedy_action(self, die, mask):
        q = self.Q[die - 1, mask]
        acts = LEGAL[mask]
        best = max(q[a] for a in acts)
        return self.rand.choice([a for a in acts if q[a] >= best - 1e-12])

    def act(self, die, mask, explore=True):
        if explore and self.rand.random() < self.epsilon:
            return self.rand.choice(LEGAL[mask])
        return self.greedy_action(die, mask)

    def _update(self, traj, reward):
        """traj = list of (die, mask, action) for one seat, in order; reward from that seat's view."""
        Q, al = self.Q, self.alpha
        for i, (d, m, a) in enumerate(traj):
            if self.method == "mc" or i == len(traj) - 1:
                target = reward
            else:
                d2, m2, a2 = traj[i + 1]
                target = Q[d2 - 1, m2, a2] if self.method == "sarsa" else max(Q[d2 - 1, m2, b] for b in LEGAL[m2])
            Q[d - 1, m, a] += al * (target - Q[d - 1, m, a])
            self.visits[d - 1, m] += 1

    def play_training_hand(self, opponent, seat):
        """One hand with exploration. opponent: TabularPolicy or None (= self-play)."""
        rand = self.rand
        d = (rand.randint(1, NUM_FACES), rand.randint(1, NUM_FACES))
        traj = ([], [])
        mask = 0
        while True:
            p = TO_MOVE[mask]
            die = d[p]
            if opponent is None or p == seat:
                a = self.act(die, mask)
                traj[p].append((die, mask, a))
            else:
                a = sample_from(opponent.probs[die - 1, mask], mask, rand)
            if a == LIAR:
                r0 = LIAR_PAYOFF[mask, d[0] - 1, d[1] - 1]
                break
            mask |= 1 << a
        for s in ((0, 1) if opponent is None else (seat,)):
            if traj[s]:
                self._update(traj[s], r0 if s == 0 else -r0)
        return r0 if seat == 0 else -r0

    def train(self, opponent, episodes, callback=None, callback_every=None):
        """opponent: TabularPolicy | list[TabularPolicy] | "self"."""
        for i in range(episodes):
            if opponent == "self":
                opp = None
            elif isinstance(opponent, list):
                opp = opponent[self.rand.randrange(len(opponent))]
            else:
                opp = opponent
            self.play_training_hand(opp, seat=self.episodes % 2)
            self.episodes += 1
            if callback and callback_every and self.episodes % callback_every == 0:
                callback(self)
        return self

    def policy(self, name=None) -> TabularPolicy:
        """Greedy policy (exploration off). Ties are split evenly."""
        probs = np.zeros_like(self.Q)
        for m in range(NUM_MASKS):
            acts = LEGAL[m]
            q = self.Q[:, m, acts]                       # (6, n)
            best = q.max(axis=1, keepdims=True)
            ties = (q >= best - 1e-12).astype(float)
            probs[:, m, acts] = ties / ties.sum(axis=1, keepdims=True)
        return TabularPolicy(probs, name or self.name)
