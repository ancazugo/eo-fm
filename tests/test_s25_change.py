"""S2.5 change-sample strata, allocation and estimator (src/diagnostics/s25_change.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostics.s25_change import (STRATA, allocate, classify_cells, draw,  # noqa: E402
                                    population_estimate)

T = 8


def stack(*paths):
    """``(T, 1, W)`` maps from per-cell year paths."""
    return np.array(paths, np.uint8).T[:, None, :]


def test_strata_follow_the_path_and_the_raw_maps():
    hmm = stack([14] * 4 + [6] * 4,       # D -> 6: natural -> built
                [3] * 5 + [16] * 3,        # 3 -> F: built -> bare
                [17] * 2 + [16] * 6,       # G -> F: water change
                [6] * 3 + [5] * 5,         # 6 -> 5: other change
                [6] * 8,                   # stable, next to change: buffer
                [11] * 8)                  # stable too, but also within 300 m of change
    raw = np.array([[14, 3, 17, 6, 6, 11]] * 4, np.uint8)[:, None, :]
    s, year = classify_cells(hmm, raw)
    names = [STRATA[i] for i in s[0]]
    assert names[:5] == ["natural>built", "built>bare", "water change", "other change", "buffer"]
    assert year[0].tolist()[:4] == [2022, 2023, 2020, 2021]
    assert year[0, 4] == 0


def test_held_back_needs_agreeing_raw_years_and_9_ha():
    hmm = np.full((T, 20, 20), 6, np.uint8)            # nothing changes after smoothing
    raw = np.full((4, 20, 20), 6, np.uint8)
    raw[2:, :3, :3] = 5                                # 2024-25 say 5 over 9 cells: held back
    raw[2:, 10:12, 10:12] = 5                          # only 4 cells: too small, stays stable
    raw[3, 15, 15] = 5                                 # one raw year only: not held back
    s, _ = classify_cells(hmm, raw)
    held = s == STRATA.index("held back")
    assert held[:3, :3].all() and held.sum() == 9
    assert (s[10:12, 10:12] == STRATA.index("stable built")).all()


def test_nodata_in_any_year_leaves_the_cell_out():
    hmm = stack([6] * 8, [6] * 7 + [0])
    raw = np.full((4, 1, 2), 6, np.uint8)
    s, _ = classify_cells(hmm, raw)
    assert s[0, 1] == -1 and s[0, 0] >= 0


def test_allocation_is_even_and_capped():
    rng = np.random.default_rng(0)
    a = allocate(pd.Series({"x": 100, "y": 2, "z": 0, "w": 100}), 10, rng)
    assert a["z"] == 0 and a["y"] == 2 and a.sum() == 10
    assert abs(a["x"] - a["w"]) <= 1


def test_draw_keeps_sites_apart():
    rng = np.random.default_rng(1)
    taken = []
    out = draw(np.arange(400), 50, taken, rng, (20, 20))
    rc = [divmod(i, 20) for i in out]
    assert len(out) >= 4
    for i, (r, c) in enumerate(rc):
        for r0, c0 in rc[:i]:
            assert max(abs(r - r0), abs(c - c0)) >= 5


def test_population_estimate_weights_by_stratum_area():
    lab = pd.DataFrame({"stratum": ["natural>built"] * 4 + ["stable built"] * 4,
                        "ref": [1, 1, 1, 0, 0, 0, 0, 1], "w": 1.0})
    cells = pd.Series({"natural>built": 100.0, "stable built": 900.0})
    e = population_estimate(lab, cells)
    assert e["map_change_ha"] == 100
    assert np.isclose(e["users_acc"], 0.75)
    assert np.isclose(e["real_change_ha"], 75 + 225)
    assert np.isclose(e["producers_acc"], 75 / 300)
