"""Tabular REINFORCE (policy gradient, Lecture 11).

The agent stores a *probability* for every move:
    pi(a | s) = softmax(theta[s, :]) over the legal actions
After each hand with final reward G (+1/-1), for every decision (s, a) it made:
    theta[s, b] += lr * (G - baseline) * (1[b == a] - pi(b | s))     for each legal b
(the gradient of log pi(a|s) for a softmax policy). The baseline is a running
average of past rewards; subtracting it reduces variance without adding bias.

Because the policy stays stochastic, it is able to MIX bids, i.e. bluff only
some of the time. In practice most of its moves still end up nearly fixed.
average_policy() returns the visit-weighted average of the policy over training
(self-play learners often oscillate; the average is sometimes more stable).
"""
from __future__ import annotations

import math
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


class Reinforce:
    def __init__(self, lr=0.1, baseline=True, seed=0, name=None):
        self.lr, self.use_baseline = lr, baseline
        self.theta = np.zeros((NUM_FACES, NUM_MASKS, NUM_ACTIONS))
        self.avg = np.zeros((NUM_FACES, NUM_MASKS, NUM_ACTIONS))
        self.rand = random.Random(seed)
        self.baseline = [0.0, 0.0]        # running mean reward per seat
        self.episodes = 0
        self.name = name or f"REINFORCE(lr={lr}, baseline={baseline})"

    def probs(self, die, mask):
        acts = LEGAL[mask]
        th = self.theta[die - 1, mask]
        mx = max(th[a] for a in acts)
        e = [math.exp(th[a] - mx) for a in acts]
        s = sum(e)
        return acts, [x / s for x in e]

    def act(self, die, mask):
        acts, p = self.probs(die, mask)
        r = self.rand.random()
        for a, pa in zip(acts, p):
            r -= pa
            if r <= 0:
                return a, acts, p
        return acts[-1], acts, p

    def play_training_hand(self, opponent, seat):
        rand = self.rand
        d = (rand.randint(1, NUM_FACES), rand.randint(1, NUM_FACES))
        traj = ([], [])
        mask = 0
        while True:
            p = TO_MOVE[mask]
            die = d[p]
            if opponent is None or p == seat:
                a, acts, pr = self.act(die, mask)
                traj[p].append((die, mask, a, acts, pr))
            else:
                a = sample_from(opponent.probs[die - 1, mask], mask, rand)
            if a == LIAR:
                r0 = LIAR_PAYOFF[mask, d[0] - 1, d[1] - 1]
                break
            mask |= 1 << a
        for s in ((0, 1) if opponent is None else (seat,)):
            G = r0 if s == 0 else -r0
            adv = G - (self.baseline[s] if self.use_baseline else 0.0)
            for (die, m, a, acts, pr) in traj[s]:
                row, avg = self.theta[die - 1, m], self.avg[die - 1, m]
                for b, pb in zip(acts, pr):
                    row[b] += self.lr * adv * ((1.0 if b == a else 0.0) - pb)
                    avg[b] += pb
            self.baseline[s] += 0.01 * (G - self.baseline[s])
        return r0 if seat == 0 else -r0

    def train(self, opponent, episodes, callback=None, callback_every=None):
        """opponent: TabularPolicy | list[TabularPolicy] | "self"."""
        for _ in range(episodes):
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
        """Current softmax policy."""
        probs = np.zeros_like(self.theta)
        for m in range(NUM_MASKS):
            acts = LEGAL[m]
            th = self.theta[:, m, acts]
            e = np.exp(th - th.max(axis=1, keepdims=True))
            probs[:, m, acts] = e / e.sum(axis=1, keepdims=True)
        return TabularPolicy(probs, name or self.name)

    def average_policy(self, name=None) -> TabularPolicy:
        probs = np.zeros_like(self.avg)
        for m in range(NUM_MASKS):
            acts = LEGAL[m]
            s = self.avg[:, m, acts].sum(axis=1, keepdims=True)
            probs[:, m, acts] = np.where(s > 0, self.avg[:, m, acts] / np.maximum(s, 1e-12), 1.0 / len(acts))
        return TabularPolicy(probs, name or self.name + " (average)")
