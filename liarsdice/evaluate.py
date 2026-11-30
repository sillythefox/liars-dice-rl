"""Exact evaluation of tabular policies (no sampling noise).

The whole game tree is small (36 deals x 4,096 bid histories), so instead of
estimating win rates from simulated games we can compute them exactly:

  match_value(A, B)     expected payoff to A when A sits in seat 0 and B in seat 1
  head_to_head(A, B)    same, averaged over both seatings (the fair number to report)
  best_response(P, s)   the best value ANY strategy can get against P from seat s,
                        found by searching the game tree (expectimax over the
                        opponent's moves and the hidden die)
  exploitability(P)     average best-response value against P over both seats.
                        0 = unbeatable on average; larger = easier to beat.
For sampled play (e.g. MCTS, which is not tabular) use simulate().
"""
from __future__ import annotations

import numpy as np

from .game import (LEGAL, LIAR, LIAR_PAYOFF, NUM_ACTIONS, NUM_BIDS, NUM_FACES, NUM_MASKS,
                   TO_MOVE, is_bluff, play_hand)
from .policy import TabularPolicy

F = NUM_FACES


def match_value(pol0: TabularPolicy, pol1: TabularPolicy) -> float:
    """Expected payoff to seat 0 (exact, averaged over all 36 deals)."""
    P0, P1 = pol0.probs, pol1.probs
    d0_idx = np.repeat(np.arange(F), F)   # deal k -> (d0, d1)
    d1_idx = np.tile(np.arange(F), F)

    def walk(mask: int, reach: np.ndarray) -> float:
        if not reach.any():
            return 0.0
        p = TO_MOVE[mask]
        probs = P0[d0_idx, mask] if p == 0 else P1[d1_idx, mask]  # (36, 13)
        v = 0.0
        for a in LEGAL[mask]:
            r = reach * probs[:, a]
            if a == LIAR:
                v += float(r @ LIAR_PAYOFF[mask].reshape(-1))
            else:
                v += walk(mask | (1 << a), r)
        return v

    return walk(0, np.full(F * F, 1.0 / (F * F)))


def head_to_head(a: TabularPolicy, b: TabularPolicy) -> float:
    """Average payoff per hand to `a` against `b`, both seats played equally."""
    return 0.5 * (match_value(a, b) - match_value(b, a))


def best_response(pol: TabularPolicy, br_seat: int):
    """Best response against `pol` playing seat 1 - br_seat.
    Returns (value per hand for the best responder, action table act[die-1, mask])."""
    P = pol.probs
    act = np.full((F, NUM_MASKS), -1, dtype=np.int8)
    sign = 1.0 if br_seat == 0 else -1.0

    def term(mask, my_die, opp_reach):
        pay = LIAR_PAYOFF[mask, my_die - 1, :] if br_seat == 0 else LIAR_PAYOFF[mask, :, my_die - 1]
        return sign * float(opp_reach @ pay)

    def walk(mask: int, my_die: int, opp_reach: np.ndarray) -> float:
        if TO_MOVE[mask] == br_seat:            # our move: pick the best action
            best, best_a = -np.inf, -1
            for a in LEGAL[mask]:
                v = term(mask, my_die, opp_reach) if a == LIAR else walk(mask | (1 << a), my_die, opp_reach)
                if v > best + 1e-12:
                    best, best_a = v, a
            act[my_die - 1, mask] = best_a
            return best
        v = 0.0                                  # opponent's move: average over its policy
        probs = P[:, mask, :]                    # (opp die, action)
        for a in LEGAL[mask]:
            r = opp_reach * probs[:, a]
            if not r.any():
                continue
            v += term(mask, my_die, r) if a == LIAR else walk(mask | (1 << a), my_die, r)
        return v

    total = sum(walk(0, d, np.full(F, 1.0 / (F * F))) for d in range(1, F + 1))
    return total, act


def exploitability(pol: TabularPolicy) -> float:
    return 0.5 * (best_response(pol, 0)[0] + best_response(pol, 1)[0])


def best_response_value(pol: TabularPolicy) -> float:
    """What a perfect counter-strategy earns per hand against pol (= exploitability)."""
    return exploitability(pol)


# ---------------- bluffing statistics ----------------
def opening_bluff_rate(pol: TabularPolicy) -> float:
    """Share of opening bids (averaged over the 6 dice) its own die doesn't back up."""
    r = 0.0
    for d in range(1, F + 1):
        p = pol.dist(d, 0)
        r += sum(p[b] for b in range(NUM_BIDS) if is_bluff(b, d)) / F
    return float(r)


def bluff_share(pol: TabularPolicy) -> float:
    """Over all bids made in self-play (probability-weighted), the share that are bluffs."""
    tot = [0.0, 0.0]

    def walk(mask, d0, d1, pr):
        if pr < 1e-9:
            return
        p = TO_MOVE[mask]
        d = d0 if p == 0 else d1
        dist = pol.dist(d, mask)
        for a in LEGAL[mask]:
            if dist[a] <= 0 or a == LIAR:
                continue
            w = pr * dist[a]
            tot[1] += w
            if is_bluff(a, d):
                tot[0] += w
            walk(mask | (1 << a), d0, d1, w)

    for d0 in range(1, F + 1):
        for d1 in range(1, F + 1):
            walk(0, d0, d1, 1 / 36)
    return tot[0] / tot[1]


def greedy_from_table(act: np.ndarray, name="best response") -> TabularPolicy:
    """Turn a best-response action table into a (deterministic) TabularPolicy."""
    probs = np.zeros((F, NUM_MASKS, NUM_ACTIONS))
    for d in range(F):
        for m in range(NUM_MASKS):
            if act[d, m] >= 0:
                probs[d, m, act[d, m]] = 1.0
            else:  # unreachable for the responder: fill uniformly so it's a valid policy
                probs[d, m, LEGAL[m]] = 1.0 / len(LEGAL[m])
    return TabularPolicy(probs, name)


# ---------------- sampled evaluation (for non-tabular agents like MCTS) ----------------
def simulate(agent, opponent, hands: int = 1000, seed: int = 0) -> dict:
    """Play `hands` hands, alternating seats. agent/opponent: callables (die, mask, rng) -> action.
    Returns mean payoff to agent, its standard error and win rate."""
    rng = np.random.default_rng(seed)
    pays = np.empty(hands)
    for i in range(hands):
        d0, d1 = rng.integers(1, F + 1, size=2)
        if i % 2 == 0:
            r, _ = play_hand(agent, opponent, int(d0), int(d1), rng)
        else:
            r, _ = play_hand(opponent, agent, int(d0), int(d1), rng)
            r = -r
        pays[i] = r
    return {"mean": float(pays.mean()), "stderr": float(pays.std(ddof=1) / np.sqrt(hands)),
            "win_rate": float((pays > 0).mean()), "hands": hands}
