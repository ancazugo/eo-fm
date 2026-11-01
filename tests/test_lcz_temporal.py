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
    assert np.allclose(t.sum(1), 1) and np.allclose(np.diag(t), 0.95)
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
