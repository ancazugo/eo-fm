"""Offline tests for the family@year + nodata-mask extensions of tessera_product_check."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from diagnostics import tessera_product_check as tpc  # noqa: E402


def test_parse_key():
    assert tpc.parse_key("tesserav1.1_dclimate@2021") == ("tesserav1.1_dclimate", "2021")
    assert tpc.parse_key("tesserav1.1_cambridge", "2017") == ("tesserav1.1_cambridge", "2017")


def _write(root, split, family_dir, year, pid, arr):
    d = root / split / family_dir / year
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"patch_{pid}.npy", arr.astype(np.float32))


def test_year_pair_masks_nodata(tmp_path):
    rng = np.random.default_rng(0)
    sub = tpc.FAMILIES["tesserav1.1_dclimate"]["subdir"]
    for i in range(6):
        a = rng.normal(size=(4, 3, 3))
        b = a * 1.0
        a[:, 0, 0] = np.nan          # nodata in one year
        b[:, 1, 1] = 0.0             # merge-sentinel in the other
        _write(tmp_path, "validation", sub, "2017", f"{i:06d}", a)
        _write(tmp_path, "validation", sub, "2021", f"{i:06d}", b)
    ia = tpc.build_key_index(tmp_path, "tesserav1.1_dclimate@2017", ["validation", "testing"], "2017")
    ib = tpc.build_key_index(tmp_path, "tesserav1.1_dclimate@2021", ["validation"], "2017")
    assert set(ia) == set(ib) and all(k.startswith("validation/") for k in ia)
    ids = sorted(ia)
    A, B, groups, geom = tpc.load_pair(ids, ia, ib, "tesserav1.1_dclimate@2017", "tesserav1.1_dclimate@2021")
    assert geom["n_pixels_masked_nodata"] == 12 and A.shape == (4, 6 * 7)
    s = tpc.compare(A, B, groups)
    assert np.isfinite(s["pearson_r_matched_channels"]["median"])
    assert tpc.verdict(s)[0] == "same_product"
