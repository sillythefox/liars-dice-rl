"""Sanity tests.  Run:  python -m pytest -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from liarsdice import bots, evaluate as ev                    # noqa: E402
from liarsdice.game import (LEGAL, LIAR, NUM_MASKS, action_name, claim_true, is_bluff,  # noqa: E402
                            liar_payoff, play_hand, to_move)
from liarsdice.mcts import DeterminizedMCTS                   # noqa: E402
from liarsdice.policy import TabularPolicy                    # noqa: E402
from liarsdice.nn_reinforce import FEATS, NeuralReinforce
from liarsdice.reinforce import Reinforce                     # noqa: E402


def test_encoding():
    assert action_name(0) == "one 1" and action_name(5) == "one 6"
    assert action_name(6) == "two 1s" and action_name(11) == "two 6s" and action_name(LIAR) == "Liar!"


def test_legal_actions():
    assert LEGAL[0] == list(range(12))                    # opening: any bid, no Liar
    assert LEGAL[1 << 11] == [LIAR]                       # after "two 6s" you must call
    assert LEGAL[1 << 3] == list(range(4, 12)) + [LIAR]
    assert to_move(0) == 0 and to_move(1 << 3) == 1 and to_move((1 << 3) | (1 << 5)) == 0


def test_payoffs():
    assert claim_true(3, 4, 1) and not claim_true(3, 2, 1)   # "one 4"
    assert claim_true(9, 4, 4) and not claim_true(9, 4, 1)   # "two 4s"
    # P0 bids "one 4"; P1 calls. Dice (4, 2): claim true -> P0 wins
    assert liar_payoff(1 << 3, 4, 2) == 1
    assert liar_payoff(1 << 3, 5, 2) == -1


def test_bluff_definition():
    assert not is_bluff(4, 5)          # "one 5" holding 5 is honest
    assert is_bluff(0, 5)              # "one 1" holding 5 is a bluff
    assert is_bluff(10, 5)             # "two 5s" holding one 5 needs the opponent -> bluff


def test_policies_are_distributions():
    for pol in (TabularPolicy.uniform(), bots.preset("bluffer")):
        s = pol.probs.sum(axis=2)
        assert np.allclose(s[:, :NUM_MASKS], 1.0)


def test_zero_sum_and_symmetry():
    b = bots.preset("bluffer")
    assert abs(ev.head_to_head(b, b)) < 1e-9


def test_exploitability_known_values():
    assert abs(ev.exploitability(TabularPolicy.uniform()) - 0.8803) < 1e-3
    assert abs(ev.exploitability(bots.preset("bluffer")) - 0.6808) < 1e-3


def test_best_response_beats_policy():
    b = bots.preset("honest")
    v, act = ev.best_response(b, 0)
    br = ev.greedy_from_table(act)
    assert abs(ev.match_value(br, b) - v) < 1e-9   # the BR table achieves its claimed value


def test_simulation_matches_exact():
    b, u = bots.preset("bluffer"), TabularPolicy.uniform()
    exact = ev.head_to_head(b, u)
    sim = ev.simulate(b, u, hands=4000, seed=3)
    assert abs(sim["mean"] - exact) < 4 * sim["stderr"]


def test_hand_runs():
    rng = np.random.default_rng(0)
    r, hist = play_hand(TabularPolicy.uniform(), TabularPolicy.uniform(), 3, 4, rng)
    assert r in (1, -1) and hist[-1][3] == LIAR


def test_reinforce_learns_to_beat_bot():
    b = bots.preset("bluffer")
    r = Reinforce(seed=0).train(b, 30_000)
    assert ev.head_to_head(r.policy(), b) > ev.head_to_head(TabularPolicy.uniform(), b) + 0.5


def test_reinforce_improves_in_selfplay():
    r = Reinforce(seed=0).train("self", 30_000)
    assert ev.exploitability(r.policy()) < ev.exploitability(TabularPolicy.uniform())


def test_mcts_returns_legal_actions():
    m = DeterminizedMCTS(n_determinizations=2, iterations=30)
    rng = np.random.default_rng(0)
    for mask in (0, 1 << 3, (1 << 3) | (1 << 9)):
        assert m(5, mask, rng) in LEGAL[mask]


def test_mcts_belief_reads_bids():
    uniform = DeterminizedMCTS(belief="uniform")
    model = DeterminizedMCTS(belief="model")
    assert uniform.guess_weights(1 << 3) == [1.0] * 6
    w = model.guess_weights(1 << 3)
    assert max(range(6), key=lambda i: w[i]) == 3
    assert model.guess_weights(0) == [1.0] * 6
    rng = np.random.default_rng(0)
    small = DeterminizedMCTS(n_determinizations=2, iterations=30, belief="model")
    assert small(2, 1 << 3, rng) in LEGAL[1 << 3]


def test_network_features_and_policy():
    assert FEATS.shape == (6, 4096, 18)
    assert FEATS[2, 0, 2] == 1 and FEATS[2, 0].sum() == 1          # holding a 3, no bids yet
    assert FEATS[0, 1 << 3, 6 + 3] == 1                             # bid "one 4" made
    pol = NeuralReinforce(seed=0).policy()
    assert np.allclose(pol.probs.sum(axis=2), 1.0)
    assert pol.probs[0, 0, LIAR] == 0                              # Liar is illegal on the opening move


def test_network_learns_to_beat_bot():
    b = bots.preset("bluffer")
    n = NeuralReinforce(seed=0).train(b, 20_000)
    assert ev.head_to_head(n.policy(), b) > ev.head_to_head(TabularPolicy.uniform(), b) + 0.5
