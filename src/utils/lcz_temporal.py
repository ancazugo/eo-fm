"""Temporal smoothing of yearly LCZ probabilities: a per-cell HMM decoded with Viterbi
(PLAN-multitemporal S2.4).

Each cell (pixel, map cell or label unit) is a chain over years. Emissions are the
calibrated yearly class probabilities; the transition matrix keeps a class with
probability ``stay`` and spreads ``1 - stay`` over *plausible* moves only:

* natural -> built (any natural class or water to any built class);
* open -> compact (4->1, 5->2, 6->3) and low -> mid/high rise (3->2->1, 6->5->4, ...);
* densification: sparsely built (9) and lightweight low-rise (7) -> other built forms,
  large low-rise (8) and heavy industry (10) -> mid/high-rise;
* natural <-> natural, water included (vegetation and water extent do change; the
  S2.1 manual check found drained and filled lakes).

De-urbanisation (built -> natural) and other reversals get ``eps`` of the off-diagonal
mass: possible, never favoured. ``clearing=True`` also makes built -> bare (E, F)
plausible: demolition leaves bare ground before anything is rebuilt, and 3 of the ~6
class-level changes in the S2.1 manual check were exactly that. Emission probabilities stand in for likelihoods
(posterior / uniform prior), as usual for hybrid HMMs.
"""

from __future__ import annotations

import numpy as np

N_LCZ = 17
NATURAL = list(range(11, 18))          # A-F and G (water)
_UP = {                                # plausible moves between built classes (from -> to), 1-based
    1: [], 2: [1], 3: [1, 2], 4: [1], 5: [1, 2, 4], 6: [1, 2, 3, 4, 5],
    7: [2, 3, 5, 6], 8: [1, 2, 4, 5], 9: [1, 2, 3, 4, 5, 6, 8], 10: [1, 2, 4, 5, 8],
}


BARE = [15, 16]                        # E bare rock / paved, F bare soil / sand


def plausible_moves(clearing: bool = False) -> np.ndarray:
    """``(17, 17)`` bool, [from, to] (0-based): the moves that get the off-diagonal mass."""
    m = np.zeros((N_LCZ, N_LCZ), bool)
    if clearing:
        m[:10, [b - 1 for b in BARE]] = True               # built -> bare (demolition)
    for a, tos in _UP.items():
        m[a - 1, [t - 1 for t in tos]] = True
    for a in NATURAL:
        m[a - 1, :10] = True                               # natural -> any built
        m[a - 1, [b - 1 for b in NATURAL if b != a]] = True  # natural <-> natural
    return m


def transition_matrix(stay: float, eps: float = 1e-3, clearing: bool = False) -> np.ndarray:
    """Row-stochastic ``(17, 17)``: ``1 - stay`` shared over the plausible moves, ``eps``
    of one such share on every other move, the rest on the diagonal (``~stay``). A class
    with no plausible move (LCZ 1) keeps ~all its mass instead of spreading it evenly,
    which would let a path launder an implausible move through it (8 -> 1 -> F)."""
    m = plausible_moves(clearing)
    off = np.where(m, 1.0, eps)
    np.fill_diagonal(off, 0.0)
    t = off * (1.0 - stay) / np.maximum(m.sum(1, keepdims=True), 1)
    np.fill_diagonal(t, 1.0 - t.sum(1))
    return t


def viterbi(probs: np.ndarray, stay: float, eps: float = 1e-3, floor: float = 1e-6,
            clearing: bool = False) -> np.ndarray:
    """Most likely class path per cell.

    ``probs``: ``(T, K, N)`` yearly probabilities (``K`` = 17 classes, ``N`` cells); a
    year whose column is all zero or NaN (no data) emits uniformly, so the path
    carries through gaps. Returns ``(T, N)`` 0-based classes.
    """
    T, K, N = probs.shape
    p = np.nan_to_num(np.asarray(probs, np.float64), nan=0.0)
    missing = p.sum(1, keepdims=True) <= 0
    p = np.where(missing, 1.0 / K, p)
    logp = np.log(np.maximum(p, floor))
    logt = np.log(transition_matrix(stay, eps, clearing))           # [from, to]
    delta = logp[0] - np.log(K)
    back = np.zeros((T, K, N), np.int16)
    for t in range(1, T):
        cand = delta[:, None, :] + logt[:, :, None]      # (from, to, N)
        back[t] = cand.argmax(0)
        delta = cand.max(0) + logp[t]
    path = np.zeros((T, N), np.int64)
    path[-1] = delta.argmax(0)
    for t in range(T - 1, 0, -1):
        path[t - 1] = np.take_along_axis(back[t], path[t][None], 0)[0]
    return path
