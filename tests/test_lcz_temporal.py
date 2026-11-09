"""Per-cell HMM smoothing of yearly LCZ probabilities (utils/lcz_temporal.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.lcz_temporal import plausible_moves, transition_matrix, viterbi  # noqa: E402


def onehot(seq, conf=0.6):
    """``(T, 17, 1)`` probabilities peaking on the 1-based classes of ``seq``."""
    p = np.full((len(seq), 17, 1), (1 - conf) / 16)
    for t, c in enumerate(seq):
        p[t, c - 1, 0] = conf
    return p


def test_transition_rows_and_plausibility():
    t = transition_matrix(0.95)
    assert np.allclose(t.sum(1), 1) and np.allclose(np.diag(t)[1:], 0.95, atol=1e-3)
    assert t[0, 0] > 0.999                                     # LCZ 1 has no plausible move
    m = plausible_moves()
    assert m[13, 5] and m[5, 2] and m[8, 5]            # D -> 6, 6 -> 3 (open -> compact), 9 -> 6
    assert not m[2, 5] and not m[5, 13]                 # 3 -> 6 (compact -> open), 6 -> D (de-urbanisation)
    assert t[5, 13] < t[13, 5] / 100


def test_a_single_year_flip_is_smoothed_away():
    path = viterbi(onehot([6, 6, 6, 3, 6, 6, 6, 6]), stay=0.95)[:, 0] + 1
    assert (path == 6).all()


def test_sustained_plausible_change_is_kept():
    path = viterbi(onehot([14, 14, 14, 6, 6, 6, 6, 6], conf=0.7), stay=0.95)[:, 0] + 1
    assert path[0] == 14 and path[-1] == 6 and np.count_nonzero(np.diff(path)) == 1


def test_a_late_change_is_kept_only_in_the_plausible_direction():
    """Two years of evidence keep natural -> built, but not built -> natural."""
    built = viterbi(onehot([14] * 6 + [6, 6], conf=0.7), stay=0.95)[:, 0] + 1
    natural = viterbi(onehot([6] * 6 + [14, 14], conf=0.7), stay=0.95)[:, 0] + 1
    assert built[-1] == 6 and (natural == 6).all()


def test_missing_years_carry_the_path():
    p = onehot([2, 2, 2, 2, 2, 2, 2, 2])
    p[3:5] = 0.0
    assert (viterbi(p, stay=0.9)[:, 0] + 1 == 2).all()


def test_clearing_makes_demolition_to_bare_plausible():
    plan, clear = plausible_moves(), plausible_moves(clearing=True)
    assert not plan[7, 15] and clear[7, 15] and clear[0, 14]   # 8 -> F, 1 -> E
    assert not clear[7, 10]                                    # 8 -> A stays a reversal
    # an 8 -> F demolition seen for four years survives decoding only with clearing
    p = np.full((8, 17, 1), 0.04)
    p[:4, 7], p[4:, 15] = 0.3, 0.3
    assert (viterbi(p, 0.5)[4:, 0] != 15).all()                # the plan moves never reach F
    assert list(viterbi(p, 0.5, clearing=True)[:, 0]) == [7] * 4 + [15] * 4


def test_conservative_moves_keep_only_large_changes():
    from utils.lcz_temporal import MOVES
    m = plausible_moves(**MOVES["conservative"])
    assert m[13, 7] and m[15, 2] and m[7, 15]        # D -> 8, F -> 3 (expansion), 8 -> F (demolition)
    assert not m[6, 2] and not m[5, 4] and not m[2, 1]   # 7 -> 3, 6 -> 5, 3 -> 2: Bechtel-similar
    assert not m[12, 15] and not m[13, 15]           # B -> F, D -> F: natural swaps
    assert m[16, 13] and m[13, 16]                   # G <-> D: water change is kept
    t = transition_matrix(0.8, **MOVES["conservative"])
    assert np.allclose(t.sum(1), 1) and np.allclose(np.diag(t), 0.8, atol=2e-3)


def test_sustained_drift_between_similar_classes_is_not_change():
    """Four years of 7 then four of 3 (similar classes): kept as change with the clearing
    moves, smoothed to one class with the conservative ones (an implausible move still
    happens on overwhelming evidence, so the evidence here is moderate)."""
    from utils.lcz_temporal import MOVES
    p = onehot([7] * 4 + [3] * 4, conf=0.3)
    assert len(set(viterbi(p, 0.8, **MOVES["clearing"])[:, 0])) == 2
    assert len(set(viterbi(p, 0.8, **MOVES["conservative"])[:, 0])) == 1


def test_growth_moves_keep_urban_expansion_but_not_built_drift():
    """The growth set = conservative, but natural -> built is never similarity-gated."""
    from utils.lcz_temporal import MOVES
    m, cons = plausible_moves(**MOVES["growth"]), plausible_moves(**MOVES["conservative"])
    assert m[11, 8] and m[12, 8] and m[10, 5]               # B -> 9, C -> 9, A -> 6: the urban fringe
    assert not cons[11, 8] and not cons[12, 8]
    assert not m[6, 2] and not m[5, 4] and not m[13, 15] and not m[11, 15]   # 7 -> 3, 6 -> 5, D -> F, B -> F
    assert np.allclose(transition_matrix(0.6, **MOVES["growth"]).sum(1), 1)
    # four years of scrub then four of sparsely built, moderate evidence
    p = onehot([13] * 4 + [9] * 4, conf=0.3)
    assert len(set(viterbi(p, 0.6, **MOVES["conservative"])[:, 0])) == 1
    assert list(viterbi(p, 0.6, **MOVES["growth"])[:, 0] + 1) == [13] * 4 + [9] * 4


def test_bar_decoding_charges_every_plausible_move_the_same():
    """With a bar, a move's cost no longer depends on how many moves its class has: a
    3 -> F demolition (2 plausible moves) and a D -> 9 expansion (11) need the same evidence."""
    from utils.lcz_temporal import MOVES, penalty_scores
    s = penalty_scores(2.0, **MOVES["growth"])
    assert s[2, 15] == s[13, 8] == -2.0 and np.all(np.diag(s) == 0)
    assert np.isclose(s[5, 13], -2.0 - np.log(1e3))                     # 6 -> D (de-urbanisation)
    for a, b in ((3, 16), (14, 9)):
        p = np.full((8, 17, 1), 0.02)
        p[:4, a - 1], p[4:, b - 1] = 0.4, 0.4                            # log(0.4 / 0.02) = 3.0 nats per year
        gain = 4 * np.log(0.4 / 0.02)                                    # four years after the change
        assert len(set(viterbi(p, bar=gain - 0.1, **MOVES["growth"])[:, 0])) == 2
        assert len(set(viterbi(p, bar=gain + 0.1, **MOVES["growth"])[:, 0])) == 1


def test_critical_bar_is_where_the_decoded_path_stops_changing():
    from utils.lcz_temporal import MOVES, critical_bar
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.full(17, 0.3), size=(8, 300)).transpose(0, 2, 1)   # (T, 17, N) noisy series
    p[:4, 13, :100] += 1.5                                                  # some D -> 9 changes
    p[4:, 8, :100] += 1.5
    p /= p.sum(1, keepdims=True)
    p[2:4, :, 200:220] = 0.0                                                # missing years
    crit = critical_bar(p, **MOVES["growth"])
    assert (crit[:100] > 0).all()
    for c in (0.5, 2.0, 5.0):
        path = viterbi(p, bar=c, **MOVES["growth"])
        changes = (np.diff(path, axis=0) != 0).any(0)
        off_tie = np.abs(crit - c) > 1e-6
        assert (changes[off_tie] == (crit[off_tie] > c)).all()
