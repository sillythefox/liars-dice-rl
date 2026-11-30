"""Rules of simplified two-player Liar's Dice.

Setup: each player rolls ONE six-sided die and keeps it hidden.
Player 0 opens with a bid. A bid is a claim about BOTH dice together,
e.g. "one 4" = "there is at least one 4 on the table".
Each new bid must be strictly higher than the previous one. Instead of
bidding, a player may call "Liar!" on the previous bid; the dice are
revealed and whoever was wrong loses (+1 to the winner, -1 to the loser).

Encoding (used everywhere in the project):
  * Bids are integers 0..11.  bid b means quantity q = b // 6 + 1 and face f = b % 6 + 1
      0 = "one 1", 1 = "one 2", ..., 5 = "one 6", 6 = "two 1s", ..., 11 = "two 6s".
    Because bids are ordered by this index, "higher bid" == "larger index".
  * Action 12 = LIAR.
  * Bid history = 12-bit integer mask. Bids only go up, so the set of bids
    made also tells you their order. mask 0 = nobody has bid yet.
  * Whose turn it is = number of bids so far mod 2 (player 0 opens).
  * An information set (what a player can actually see) = (own die, mask).
    There are 6 * 4096 = 24,576 of them.
Dice values are 1..6 in the public API; tables are indexed by die - 1.
"""
from __future__ import annotations

import numpy as np

NUM_FACES = 6
NUM_BIDS = 12           # quantities 1-2 x faces 1-6
LIAR = 12               # action index for calling "Liar!"
NUM_ACTIONS = 13
NUM_MASKS = 1 << NUM_BIDS  # 4096 possible bid histories
DICE = range(1, NUM_FACES + 1)


def bid_quantity(b: int) -> int:
    return b // NUM_FACES + 1


def bid_face(b: int) -> int:
    return b % NUM_FACES + 1


def action_name(a: int) -> str:
    if a == LIAR:
        return "Liar!"
    q, f = bid_quantity(a), bid_face(a)
    return f"one {f}" if q == 1 else f"two {f}s"


def last_bid(mask: int) -> int:
    """Index of the most recent (= highest) bid, or -1 if no bid yet."""
    return mask.bit_length() - 1


def num_bids(mask: int) -> int:
    return bin(mask).count("1")


def to_move(mask: int) -> int:
    """Player (0 or 1) who acts at this history."""
    return num_bids(mask) % 2


def legal_actions(mask: int) -> list[int]:
    """Any bid higher than the last one; LIAR only once someone has bid."""
    acts = list(range(last_bid(mask) + 1, NUM_BIDS))
    if mask != 0:
        acts.append(LIAR)
    return acts


# Precomputed tables (speed): legal actions and a boolean legality matrix
LEGAL = [legal_actions(m) for m in range(NUM_MASKS)]
LEGAL_MASK = np.zeros((NUM_MASKS, NUM_ACTIONS), dtype=bool)
for _m in range(NUM_MASKS):
    LEGAL_MASK[_m, LEGAL[_m]] = True
TO_MOVE = np.array([to_move(m) for m in range(NUM_MASKS)], dtype=np.int8)


def claim_true(b: int, d0: int, d1: int) -> bool:
    """Is bid b true given both dice?"""
    f = bid_face(b)
    return (int(d0 == f) + int(d1 == f)) >= bid_quantity(b)


def liar_payoff(mask: int, d0: int, d1: int) -> int:
    """Payoff to PLAYER 0 when the player to move at `mask` calls Liar."""
    caller = to_move(mask)
    caller_wins = not claim_true(last_bid(mask), d0, d1)
    p0_wins = (caller == 0) == caller_wins
    return 1 if p0_wins else -1


# LIAR_PAYOFF[mask, d0-1, d1-1] = payoff to player 0 (0 where Liar is illegal)
LIAR_PAYOFF = np.zeros((NUM_MASKS, NUM_FACES, NUM_FACES))
for _m in range(1, NUM_MASKS):
    for _a in DICE:
        for _b in DICE:
            LIAR_PAYOFF[_m, _a - 1, _b - 1] = liar_payoff(_m, _a, _b)


def p_true_own(b: int, die: int) -> float:
    """Chance bid b is true from the bidder's point of view
    (knows own die, opponent's die assumed uniform)."""
    need = bid_quantity(b) - int(die == bid_face(b))
    if need <= 0:
        return 1.0
    return 1.0 / NUM_FACES if need == 1 else 0.0


def is_bluff(b: int, die: int) -> bool:
    """Project definition of a bluff: a bid your own die does not back up."""
    return b != LIAR and p_true_own(b, die) < 1.0


def play_hand(policy0, policy1, d0: int, d1: int, rng: np.random.Generator):
    """Play one hand. policyX(die, mask, rng) -> action.
    Returns (payoff to player 0, history list of (player, die, mask, action))."""
    mask, hist = 0, []
    while True:
        p = to_move(mask)
        die = d0 if p == 0 else d1
        a = (policy0 if p == 0 else policy1)(die, mask, rng)
        assert LEGAL_MASK[mask, a], f"illegal action {a} at mask {mask}"
        hist.append((p, die, mask, a))
        if a == LIAR:
            return liar_payoff(mask, d0, d1), hist
        mask |= 1 << a
