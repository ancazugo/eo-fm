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

The yearly embeddings drift gradually (S2.2), so the model's drift between similar classes
looks like a sustained change, which a stay probability alone does not remove. The
``conservative`` move set (``MOVES``, adopted after the S2.4 map check) therefore also
drops natural <-> natural swaps except to or from water, and every move between classes at
least 0.67 similar in the Bechtel et al. (2020) matrix (water moves exempt), e.g. 7 -> 3,
6 -> 5, 3 -> 2. What remains is urban expansion, demolition and water change.

That gate also caught the commonest urban-fringe moves (B, C -> 9 and A, B -> 6 are 0.67-0.75
similar), so the maps barely changed where cities grow. The ``growth`` set (adopted after a
second map check, used with stay 0.6) exempts natural -> built from the similarity gate;
built <-> built and natural <-> natural stay gated, because opening them (e.g. 7 -> 3 at
< 0.8) brings back drift that arrives in a single year over whole districts.

**Bar decoding** (``viterbi(..., bar=...)``, S2.5 calibration). Splitting ``1 - stay``
evenly makes each move's penalty depend on how many moves its class happens to have
(1.1 nats for 3 -> E/F, 3.2 for water at stay 0.6). With ``bar``, every plausible move
costs the same ``bar`` nats and any other move ``bar + log(1 / eps)``: a cell changes only
where the evidence for the new class, summed over the years after the change, exceeds
the bar. ``critical_bar`` gives, per cell, the largest bar at which its path still
changes, so the bar can be set from series known not to have changed
(``src/diagnostics/s25_hmm_calibration.py``).
"""

from __future__ import annotations

import numpy as np

N_LCZ = 17
NATURAL = list(range(11, 18))          # A-F and G (water)
WATER = 17
_UP = {                                # plausible moves between built classes (from -> to), 1-based
    1: [], 2: [1], 3: [1, 2], 4: [1], 5: [1, 2, 4], 6: [1, 2, 3, 4, 5],
    7: [2, 3, 5, 6], 8: [1, 2, 4, 5], 9: [1, 2, 3, 4, 5, 6, 8], 10: [1, 2, 4, 5, 8],
}


BARE = [15, 16]                        # E bare rock / paved, F bare soil / sand

# Move sets by name: the plan's, + demolition to bare (the S2.4 sweep's pick), the
# conservative set of the S2.4 map check, and the growth set of the second map check (both
# 2026-11-03). Pass as ``viterbi(..., **MOVES[name])``.
MOVES = {
    "plan": {},
    "clearing": {"clearing": True},
    "conservative": {"clearing": True, "natural_swaps": False, "max_similarity": 0.67},
    "growth": {"clearing": True, "natural_swaps": False, "max_similarity": 0.67, "gate_growth": False},
}


def plausible_moves(clearing: bool = False, natural_swaps: bool = True,
                    max_similarity: float | None = None, gate_growth: bool = True) -> np.ndarray:
    """``(17, 17)`` bool, [from, to] (0-based): the moves that get the off-diagonal mass.

    ``natural_swaps=False`` keeps natural <-> natural moves only to or from water.
    ``max_similarity`` drops the moves between classes at least that similar in the
    Bechtel matrix, except to or from water (drained and filled lakes are real changes)
    and, with ``gate_growth=False``, natural -> built (urban expansion).
    """
    m = np.zeros((N_LCZ, N_LCZ), bool)
    if clearing:
        m[:10, [b - 1 for b in BARE]] = True               # built -> bare (demolition)
    for a, tos in _UP.items():
        m[a - 1, [t - 1 for t in tos]] = True
    for a in NATURAL:
        m[a - 1, :10] = True                               # natural -> any built
        m[a - 1, [b - 1 for b in NATURAL if b != a and (natural_swaps or WATER in (a, b))]] = True
    if max_similarity is not None:
        from training.lcz_metrics import load_similarity_matrix   # lazy: the training package imports torch
        keep = load_similarity_matrix() < max_similarity
        keep[WATER - 1, :] = keep[:, WATER - 1] = True
        if not gate_growth:
            keep[10:, :10] = True
        m &= keep
    return m


def transition_matrix(stay: float, eps: float = 1e-3, clearing: bool = False, natural_swaps: bool = True,
                      max_similarity: float | None = None, gate_growth: bool = True) -> np.ndarray:
    """Row-stochastic ``(17, 17)``: ``1 - stay`` shared over the plausible moves, ``eps``
    of one such share on every other move, the rest on the diagonal (``~stay``). A class
    with no plausible move (LCZ 1) keeps ~all its mass instead of spreading it evenly,
    which would let a path launder an implausible move through it (8 -> 1 -> F)."""
    m = plausible_moves(clearing, natural_swaps, max_similarity, gate_growth)
    off = np.where(m, 1.0, eps)
    np.fill_diagonal(off, 0.0)
    t = off * (1.0 - stay) / np.maximum(m.sum(1, keepdims=True), 1)
    np.fill_diagonal(t, 1.0 - t.sum(1))
    return t


def penalty_scores(bar: float, eps: float = 1e-3, clearing: bool = False, natural_swaps: bool = True,
                   max_similarity: float | None = None, gate_growth: bool = True) -> np.ndarray:
    """Log transition scores ``(17, 17)`` [from, to] of bar decoding: 0 to stay, ``-bar``
    for a plausible move, ``-(bar + log(1 / eps))`` for any other."""
    m = plausible_moves(clearing, natural_swaps, max_similarity, gate_growth)
    s = np.where(m, -float(bar), -float(bar) - np.log(1.0 / eps))
    np.fill_diagonal(s, 0.0)
    return s


def _log_emissions(probs: np.ndarray, floor: float) -> np.ndarray:
    """``(T, K, N)`` log probabilities; a year with no data (all zero or NaN) emits uniformly."""
    K = probs.shape[1]
    p = np.nan_to_num(np.asarray(probs, np.float64), nan=0.0)
    missing = p.sum(1, keepdims=True) <= 0
    return np.log(np.maximum(np.where(missing, 1.0 / K, p), floor))


def viterbi(probs: np.ndarray, stay: float | None = None, eps: float = 1e-3, floor: float = 1e-6,
            clearing: bool = False, natural_swaps: bool = True,
            max_similarity: float | None = None, gate_growth: bool = True,
            bar: float | None = None) -> np.ndarray:
    """Most likely class path per cell.

    ``probs``: ``(T, K, N)`` yearly probabilities (``K`` = 17 classes, ``N`` cells); a
    year whose column is all zero or NaN (no data) emits uniformly, so the path
    carries through gaps. ``bar`` (nats) switches to bar decoding (``penalty_scores``)
    and ``stay`` is then unused. Returns ``(T, N)`` 0-based classes.
    """
    T, K, N = probs.shape
    logp = _log_emissions(probs, floor)
    if bar is not None:
        logt = penalty_scores(bar, eps, clearing, natural_swaps, max_similarity, gate_growth)
    elif stay is not None:
        logt = np.log(transition_matrix(stay, eps, clearing, natural_swaps, max_similarity, gate_growth))   # [from, to]
    else:
        raise ValueError("viterbi needs a stay probability or a bar")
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


def critical_bar(probs: np.ndarray, eps: float = 1e-3, floor: float = 1e-6, max_changes: int | None = None,
                 clearing: bool = False, natural_swaps: bool = True, max_similarity: float | None = None,
                 gate_growth: bool = True, chunk: int = 20000) -> np.ndarray:
    """Per cell, the largest bar (nats) at which bar decoding still changes its class.

    ``S_k`` is the best path score with exactly ``k`` changes (each move that is not
    plausible costing ``log(1 / eps)`` more); bar decoding keeps a change iff some
    ``S_k - k * bar > S_0``, i.e. iff ``bar < max_k (S_k - S_0) / k``, which is returned
    (<= 0: the path never changes at any bar >= 0). ``max_changes`` defaults to ``T - 1``
    (exact). ``probs`` as in ``viterbi``; returns ``(N,)`` float32.
    """
    T, K, N = probs.shape
    kmax = T - 1 if max_changes is None else min(max_changes, T - 1)
    if kmax < 1:
        return np.full(N, -np.inf, np.float32)
    extra = np.where(plausible_moves(clearing, natural_swaps, max_similarity, gate_growth), 0.0, -np.log(1.0 / eps))
    np.fill_diagonal(extra, -np.inf)                       # a change goes to another class
    out = np.empty(N, np.float32)
    for i in range(0, N, chunk):
        logp = _log_emissions(probs[:, :, i:i + chunk], floor)          # (T, K, n)
        n = logp.shape[2]
        v = np.full((kmax + 1, K, n), -np.inf)                          # best score ending in each class with k changes
        v[0] = logp[0]
        for t in range(1, T):
            moved = (v[:-1, :, None, :] + extra[None, :, :, None]).max(1)   # (k, to, n): one more change
            v[1:] = np.maximum(v[1:], moved)
            v += logp[t][None]
        s = v.max(1)                                                    # (k + 1, n)
        out[i:i + n] = ((s[1:] - s[0]) / np.arange(1, kmax + 1)[:, None]).max(0)
    return out
