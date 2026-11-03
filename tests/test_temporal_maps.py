"""Map-level steps of the S2.4 smoothing (src/temporal_maps.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from temporal_maps import drop_small_changes, fine_series, flip_counts, flip_stats, segments  # noqa: E402


def test_small_change_patches_revert_and_large_ones_stay():
    path = np.full((3, 8, 8), 5, np.uint8)
    path[2, 0, :2] = 6                        # a 2-cell patch
    path[1:, 4:7, 3:7] = 14                   # a 12-cell patch
    const = np.full((8, 8), 5, np.uint8)
    assert drop_small_changes(path, const, 9) == 2
    assert (path[:, 0, :2] == 5).all() and (path[2, 4:7, 3:7] == 14).all()


def test_segments_count_changes_along_the_path():
    path = np.array([9, 9, 8, 8, 8, 3])[:, None]
    assert segments(path)[:, 0].tolist() == [0, 0, 1, 1, 1, 2]


def test_fine_pixels_change_only_with_their_cell():
    raw = np.array([[3, 9, 5], [3, 9, 6], [6, 8, 0], [3, 8, 0]], np.uint8)[:, None, :]   # (T=4, 1, 3)
    seg = np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 0]], np.uint8)[:, None, :]
    coarse = np.array([[3, 9, 6], [3, 9, 6], [3, 8, 6], [3, 8, 6]], np.uint8)[:, None, :]
    out = fine_series(raw, seg, coarse)[:, 0]
    assert out[:, 0].tolist() == [3, 3, 3, 3]          # a one-year flip inside a constant cell
    assert out[:, 1].tolist() == [9, 9, 8, 8]          # the cell's change, at the cell's year
    assert out[:, 2].tolist() == [6, 6, 0, 0]          # 5/6 tie goes to the cell's class; nodata kept


def test_flip_counts_add_up_over_chunks():
    rng = np.random.default_rng(0)
    cls = rng.integers(0, 4, (5, 6, 7)).astype(np.uint8)
    whole = flip_counts(cls)
    assert (flip_counts(cls[:, :3]) + flip_counts(cls[:, 3:]) == whole).all()
    s = flip_stats(whole, list(range(2018, 2023)))
    assert set(s) >= {"2018-2019", "mean_flip_rate", "any_change"}
