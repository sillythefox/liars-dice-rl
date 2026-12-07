"""REINFORCE with a small neural network instead of a table.

The table version stores a separate score for every (situation, move): about
320,000 numbers, and each situation only learns from hands where it came up.
Here a neural network computes the scores instead, so what it learns in one
situation also shifts its play in similar situations.

Network (written from scratch with numpy, no deep-learning library):
  input   18 numbers: which die I hold (6, one-hot) + which of the 12 bids
          have been made (12, 0 or 1)
  hidden  H units (default 64): h = ReLU(W1 x + b1)
  output  13 scores, one per move: z = W2 h + b2
          illegal moves are masked out, softmax turns the rest into probabilities

Learning is the same REINFORCE rule as the table version. After a hand with
result G, for every move a it made:
    nudge the scores toward  (G - baseline) * (onehot(a) - pi)
and backpropagation passes that nudge back through W2 and W1, so the network
works out which of its weights to change. That is the only difference from the
table: the table changes one row directly, the network changes shared weights.
"""
from __future__ import annotations

import json
import random

import numpy as np

from .game import LEGAL_MASK, LIAR, LIAR_PAYOFF, NUM_ACTIONS, NUM_BIDS, NUM_FACES, NUM_MASKS, TO_MOVE
from .policy import TabularPolicy

N_IN = NUM_FACES + NUM_BIDS  # 18

# Feature vectors for every information set, built once: FEATS[die-1, mask] -> 18 numbers
FEATS = np.zeros((NUM_FACES, NUM_MASKS, N_IN), dtype=np.float32)
for _d in range(NUM_FACES):
    FEATS[_d, :, _d] = 1.0
    for _b in range(NUM_BIDS):
        FEATS[_d, :, NUM_FACES + _b] = (np.arange(NUM_MASKS) >> _b) & 1


def features(die: int, mask: int) -> np.ndarray:
    return FEATS[die - 1, mask]


class NeuralReinforce:
    def __init__(self, hidden=64, lr=0.02, baseline=True, seed=0, name=None):
        self.rng = np.random.default_rng(seed)
        self.rand = random.Random(seed)
        self.H, self.lr, self.use_baseline = hidden, lr, baseline
        self.W1 = (self.rng.standard_normal((hidden, N_IN)) * np.sqrt(2 / N_IN)).astype(np.float64)
        self.b1 = np.zeros(hidden)
        self.W2 = (self.rng.standard_normal((NUM_ACTIONS, hidden)) * 0.01).astype(np.float64)
        self.b2 = np.zeros(NUM_ACTIONS)
        self.baseline = [0.0, 0.0]
        self.episodes = 0
        self.name = name or f"REINFORCE neural net (hidden={hidden}, lr={lr})"

    # ---- forward pass ----
    def _forward(self, x, mask):
        h_pre = self.W1 @ x + self.b1
        h = np.maximum(h_pre, 0.0)
        z = self.W2 @ h + self.b2
        z = np.where(LEGAL_MASK[mask], z, -np.inf)
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        return h_pre, h, p

    def probs(self, die, mask):
        return self._forward(features(die, mask), mask)[2]

    def act(self, die, mask):
        x = features(die, mask)
        h_pre, h, p = self._forward(x, mask)
        r, a = self.rand.random(), -1
        for a in np.flatnonzero(p):
            r -= p[a]
            if r <= 0:
                break
        return int(a), (x, h_pre, h, p)

    # ---- learning ----
    def _update(self, steps, adv):
        """steps: list of (x, h_pre, h, p, action). Gradient ascent on adv * log pi(a|s)."""
        gW1 = np.zeros_like(self.W1); gb1 = np.zeros_like(self.b1)
        gW2 = np.zeros_like(self.W2); gb2 = np.zeros_like(self.b2)
        for x, h_pre, h, p, a in steps:
            dz = -p.copy()
            dz[a] += 1.0                      # d log pi(a) / d scores = onehot(a) - pi
            dz *= adv
            gW2 += np.outer(dz, h); gb2 += dz
            dh = (self.W2.T @ dz) * (h_pre > 0)   # backpropagate through ReLU
            gW1 += np.outer(dh, x); gb1 += dh
        self.W1 += self.lr * gW1; self.b1 += self.lr * gb1
        self.W2 += self.lr * gW2; self.b2 += self.lr * gb2

    def play_training_hand(self, opponent, seat):
        rand = self.rand
        d = (rand.randint(1, NUM_FACES), rand.randint(1, NUM_FACES))
        traj = ([], [])
        mask = 0
        while True:
            p_ = TO_MOVE[mask]
            die = d[p_]
            if opponent is None or p_ == seat:
                a, (x, h_pre, h, p) = self.act(die, mask)
                traj[p_].append((x, h_pre, h, p, a))
            else:
                row, r, a = opponent.probs[die - 1, mask], rand.random(), -1
                for a in np.flatnonzero(LEGAL_MASK[mask]):
                    r -= row[a]
                    if r <= 0:
                        break
            if a == LIAR:
                r0 = LIAR_PAYOFF[mask, d[0] - 1, d[1] - 1]
                break
            mask |= 1 << a
        for s in ((0, 1) if opponent is None else (seat,)):
            if not traj[s]:
                continue
            G = r0 if s == 0 else -r0
            adv = G - (self.baseline[s] if self.use_baseline else 0.0)
            self._update(traj[s], adv)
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

    # ---- turn the network into a table, so evaluate.py can score it exactly ----
    def policy(self, name=None) -> TabularPolicy:
        X = FEATS.reshape(-1, N_IN).astype(np.float64)              # every information set at once
        H = np.maximum(X @ self.W1.T + self.b1, 0.0)
        Z = H @ self.W2.T + self.b2
        Z = Z.reshape(NUM_FACES, NUM_MASKS, NUM_ACTIONS)
        Z = np.where(LEGAL_MASK[None, :, :], Z, -np.inf)
        Z = Z - Z.max(axis=2, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=2, keepdims=True)
        return TabularPolicy(P, name or self.name)

    def n_parameters(self):
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def save(self, path):
        np.savez_compressed(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def export_weights_json(self, path):
        """Weights for the website, which runs the same forward pass in JavaScript."""
        r = lambda a: np.round(a, 5).tolist()
        with open(path, "w") as f:
            json.dump({"name": self.name, "inputs": "die one-hot (6) + bids made (12)", "hidden": self.H,
                       "W1": r(self.W1), "b1": r(self.b1), "W2": r(self.W2), "b2": r(self.b2)},
                      f, separators=(",", ":"))


def train_selfplay_averaged(net: NeuralReinforce, episodes: int, start: int, every: int = 10_000, callback=None):
    """Self-play training that also averages the network's strategy over checkpoints.

    In self-play the network keeps chasing its own latest habits, so its strategy
    swings from one checkpoint to the next. Averaging the strategy recorded every
    `every` hands after `start` hands smooths those swings out (the same idea as
    the "average policy" in fictitious play). Returns the averaged TabularPolicy.
    """
    total, count = None, 0
    while net.episodes < episodes:
        net.train("self", min(every, episodes - net.episodes))
        if callback:
            callback(net)
        if net.episodes > start:
            p = net.policy().probs
            total = p if total is None else total + p
            count += 1
    if count == 0:
        return net.policy()
    return TabularPolicy(total / count, net.name + " (averaged over checkpoints)")
