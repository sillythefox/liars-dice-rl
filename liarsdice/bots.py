"""Scripted opponents with a simple, human-like style.

A ScriptedBot has two knobs:
  bluff  - when it COULD make an honest bid, how often it bluffs instead
           (bluffs = one of the 3 cheapest bids its own die doesn't support)
  call   - when facing a claim that is possible but not certain from its view
           (1-in-6 chance of being true), how often it calls "Liar!"
It always calls a claim its own die proves impossible, and never calls a claim
its die proves true.
"""
from __future__ import annotations

import numpy as np

from .game import LIAR, NUM_ACTIONS, NUM_BIDS, last_bid, p_true_own
from .policy import TabularPolicy


def scripted_dist(die: int, mask: int, bluff: float, call: float) -> np.ndarray:
    out = np.zeros(NUM_ACTIONS)
    L = last_bid(mask)
    p_continue = 1.0
    if L >= 0:
        pt = p_true_own(L, die)
        if pt == 0.0:
            out[LIAR] = 1.0
            return out
        if pt < 1.0:
            out[LIAR] = call
            p_continue = 1.0 - call
    bids = list(range(L + 1, NUM_BIDS))
    if not bids:
        out[LIAR] = 1.0
        return out
    honest = [b for b in bids if p_true_own(b, die) == 1.0]
    bluffs = [b for b in bids if p_true_own(b, die) < 1.0][:3]
    if honest and bluffs:
        for b in honest:
            out[b] += p_continue * (1 - bluff) / len(honest)
        for b in bluffs:
            out[b] += p_continue * bluff / len(bluffs)
    elif honest or bluffs:
        pool = honest or bluffs
        for b in pool:
            out[b] += p_continue / len(pool)
    else:
        out[LIAR] += p_continue
    return out


def scripted_bot(bluff: float, call: float, name: str | None = None) -> TabularPolicy:
    return TabularPolicy.from_function(lambda d, m: scripted_dist(d, m, bluff, call),
                                       name or f"bot(bluff={bluff}, call={call})")


# The three opponents used throughout the project
PRESETS = {
    "bluffer": (0.60, 0.30),   # bluffs a lot, rarely calls
    "honest": (0.05, 0.80),    # almost never bluffs, calls often
    "caller": (0.20, 0.95),    # paranoid: calls nearly every uncertain claim
}


def preset(name: str) -> TabularPolicy:
    b, c = PRESETS[name]
    return scripted_bot(b, c, name)
