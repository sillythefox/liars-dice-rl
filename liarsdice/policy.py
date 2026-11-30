"""Policies as probability tables.

A TabularPolicy stores probs[die-1, mask, action] for all 24,576 information
sets. Every learned agent (Q-learning, REINFORCE) and every scripted bot can be
turned into one, which lets evaluate.py compute exact values.
"""
from __future__ import annotations

import json

import numpy as np

from .game import LEGAL, LEGAL_MASK, NUM_ACTIONS, NUM_FACES, NUM_MASKS, action_name


class TabularPolicy:
    def __init__(self, probs: np.ndarray, name: str = "policy"):
        assert probs.shape == (NUM_FACES, NUM_MASKS, NUM_ACTIONS)
        self.probs = probs
        self.name = name

    @classmethod
    def uniform(cls, name="uniform random"):
        p = LEGAL_MASK.astype(float)
        p /= np.maximum(p.sum(axis=1, keepdims=True), 1)
        return cls(np.broadcast_to(p, (NUM_FACES, NUM_MASKS, NUM_ACTIONS)).copy(), name)

    @classmethod
    def from_function(cls, fn, name="policy"):
        """fn(die, mask) -> length-13 probability vector."""
        probs = np.zeros((NUM_FACES, NUM_MASKS, NUM_ACTIONS))
        for d in range(1, NUM_FACES + 1):
            for m in range(NUM_MASKS):
                probs[d - 1, m] = fn(d, m)
        return cls(probs, name)

    def dist(self, die: int, mask: int) -> np.ndarray:
        return self.probs[die - 1, mask]

    def __call__(self, die: int, mask: int, rng: np.random.Generator) -> int:
        """Sample an action (signature used by game.play_hand)."""
        acts = LEGAL[mask]
        p = self.probs[die - 1, mask, acts]
        return int(acts[rng.choice(len(acts), p=p / p.sum())])

    def describe(self, die: int, mask: int, top: int = 5) -> str:
        p = self.dist(die, mask)
        order = [a for a in np.argsort(-p) if p[a] > 0.005][:top]
        return ", ".join(f"{action_name(a)} {p[a]:.0%}" for a in order)

    # ---- save / load ----
    def save_npz(self, path):
        np.savez_compressed(path, probs=self.probs.astype(np.float32), name=self.name)

    @classmethod
    def load_npz(cls, path):
        z = np.load(path)
        return cls(z["probs"].astype(float), str(z["name"]))

    def export_json(self, path, decimals: int = 4):
        """Compact JSON for the web front end.
        policy[die-1][mask] = list of [action, probability] for nonzero actions."""
        out = []
        for d in range(NUM_FACES):
            rows = []
            for m in range(NUM_MASKS):
                p = self.probs[d, m]
                rows.append([[int(a), round(float(p[a]), decimals)] for a in LEGAL[m] if p[a] >= 10 ** -decimals])
            out.append(rows)
        with open(path, "w") as f:
            json.dump({"name": self.name, "num_masks": NUM_MASKS,
                       "actions": [action_name(a) for a in range(NUM_ACTIONS)],
                       "encoding": "policy[die-1][mask] -> [[action, prob], ...]; see game.py",
                       "policy": out}, f, separators=(",", ":"))
