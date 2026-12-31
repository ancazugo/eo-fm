"""The 2017 benchmark scorer with seeds (three-seed replication, 2026-12-22).

Offline: synthetic probability files and manifests in a temporary folder.

What must hold:
* a sixth ``--run`` field is the seed, and the old four- and five-field forms
  still parse;
* the two-level bootstrap gives a zero-width interval for identical inputs and
  excludes zero when one input is clearly better;
* end to end, two seeds of two inputs give one seed-mean row per cell (with
  ``n_seeds`` 2) and one seed-pair row per model, and paired differences in
  ``bench2017_pairs.csv`` are taken only within a seed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostics import bench2017_score as bs  # noqa: E402

K = bs.NUM_CLASSES


def test_parse_run_forms():
    r = bs.parse_run("A|classification|m-s|/x/p.npz")
    assert r.key is None and r.seed is None
    r = bs.parse_run("A|classification|m-s|/x/p.npz|k")
    assert r.key == "k" and r.seed is None
    r = bs.parse_run("A|classification|m-s|/x/p.npz||2")
    assert r.key is None and r.seed == "2"
    r = bs.parse_run("A|segmentation|u-s|/x/p.npz|k|1")
    assert (r.key, r.seed) == ("k", "1")


def _city_cms(rng, n_city, acc):
    """Per-city confusion matrices of a classifier with accuracy about ``acc``."""
    out = np.zeros((n_city, K, K))
    for c in range(n_city):
        y = rng.integers(0, K, 400)
        p = np.where(rng.random(400) < acc, y, rng.integers(0, K, 400))
        np.add.at(out[c], (y, p), 1)
    return out


def test_seed_pair_interval_identical_is_zero():
    rng = np.random.default_rng(0)
    cms = [_city_cms(rng, 6, 0.6) for _ in range(3)]
    lo, hi = bs.seed_pair_interval(cms, cms, np.random.default_rng(1), 300)
    # Same cities, but each input resamples its own seeds: the width is the seed
    # spread only, so it is small, and it straddles zero.
    assert lo <= 0 <= hi
    one = [cms[0]]
    lo, hi = bs.seed_pair_interval(one, one, np.random.default_rng(1), 300)
    assert lo == pytest.approx(0) and hi == pytest.approx(0)


def test_seed_pair_interval_detects_clear_gap():
    rng = np.random.default_rng(0)
    good = [_city_cms(rng, 8, 0.8) for _ in range(3)]
    bad = [_city_cms(rng, 8, 0.4) for _ in range(3)]
    lo, hi = bs.seed_pair_interval(good, bad, np.random.default_rng(1), 500)
    assert lo > 0.2


def test_seed_mean_draws_one_seed_is_city_bootstrap():
    rng = np.random.default_rng(0)
    cms = _city_cms(rng, 5, 0.7)
    counts = bs.city_draws(5, np.random.default_rng(3), 50)
    got = bs.seed_mean_draws([cms], counts, np.random.default_rng(4))
    want = bs.kappa_from_cms(np.einsum("bc,cij->bij", counts, cms))
    np.testing.assert_allclose(got, want)


def _write_case(tmp: Path):
    rng = np.random.default_rng(0)
    cities = np.repeat(["A", "B", "C", "D"], 60)
    pids = np.array([f"{i:06d}" for i in range(len(cities))])
    lcz = rng.integers(1, K + 1, len(cities))
    man = pd.DataFrame(dict(dataset="testing", patch_id=pids, city=cities, lcz=lcz,
                            in_manifest=True))
    man.to_parquet(tmp / "manifest.parquet")
    labels = lcz - 1
    specs = []
    for prod, acc in [("P1", 0.8), ("P2", 0.5)]:
        for seed in ("0", "1"):
            hit = rng.random(len(labels)) < acc
            pred = np.where(hit, labels, rng.integers(0, K, len(labels)))
            probs = np.full((len(labels), K), 0.01)
            probs[np.arange(len(labels)), pred] = 1.0
            f = tmp / f"{prod}_s{seed}.npz"
            np.savez(f, labels=labels, patch_ids=pids, m=probs)
            specs += ["--run", f"{prod}|classification|net-small|{f}|m|{seed}"]
    return specs


def test_end_to_end_with_seeds(tmp_path, monkeypatch):
    specs = _write_case(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["bench2017_score.py", *specs,
                                      "--base-manifest", str(tmp_path / "manifest.parquet"),
                                      "--common-manifest", str(tmp_path / "manifest.parquet"),
                                      "--output-dir", str(out), "--n-boot", "200"])
    bs.main()
    means = pd.read_csv(out / "bench2017_seed_means.csv")
    m = means[means.population == "common"]
    assert set(m["product"]) == {"P1", "P2"}
    assert (m["n_seeds"] == 2).all()
    assert m.set_index("product").loc["P1", "kappa_mean"] > m.set_index("product").loc["P2", "kappa_mean"]
    sp = pd.read_csv(out / "bench2017_seed_pairs.csv")
    sp = sp[sp.population == "common"]
    # product_a is the alphabetically first input, so the row is P1 - P2 > 0
    assert len(sp) == 1 and sp.iloc[0]["diff"] > 0 and sp.iloc[0]["diff_lo"] > 0
    pairs = pd.read_csv(out / "bench2017_pairs.csv", dtype={"seed": str})
    pairs = pairs[pairs.population == "common"]
    assert sorted(pairs["seed"]) == ["0", "1"]          # one pair per seed, none across seeds
