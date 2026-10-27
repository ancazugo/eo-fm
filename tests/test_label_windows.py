"""Offline tests for the label-window planner/fetcher (src/extract_label_windows.py)."""

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import extract_label_windows as elw  # noqa: E402
from datasets import label_windows as lw  # noqa: E402
from datasets import zone_zarr as zz  # noqa: E402


def test_merge_boxes_merges_overlaps_not_distant():
    boxes = np.array([[0, 100, 0, 100], [50, 150, 50, 150],      # overlap -> merge
                      [0, 100, 5000, 5100]])                       # far -> separate
    out = elw.merge_boxes(boxes)
    assert len(out) == 2
    assert sorted(map(tuple, out)) == [(0, 100, 5000, 5100), (0, 150, 0, 150)]


def test_lattice_and_transform_roundtrip():
    w = lw.Window("w", 2017, 37, 100, 200, 64, 32)
    minx, miny, maxx, maxy = w.bounds
    assert lw.bounds_to_lattice(minx, miny, maxx, maxy) == (100, 164, 200, 232)
    assert w.transform.c == lw.ZONE_X0 + 2000 and w.transform.f == lw.ZONE_Y0 - 1000


def _fp(lon, lat, side_deg, **kw):
    return {"geometry": box(lon, lat, lon + side_deg, lat + side_deg), "source": "wudapt", "aoi": "a",
            "year": 2019, "role": "train", "split": "train", "class": 2, "pid": 0, "label_key": "k", **kw}


def test_plan_windows_zone_split_and_coverage():
    fp = gpd.GeoDataFrame([_fp(35.99, -1.3, 0.002), _fp(36.01, -1.3, 0.002),      # zones 36 | 37
                           _fp(36.5, -1.3, 0.002), _fp(36.5015, -1.3, 0.002)],    # same component
                          crs=4326)
    win, fpw = elw.plan_windows(fp)
    assert set(win.zone) == {36, 37}
    assert (fpw.window_id != "").all()
    assert win.groupby("zone").size().to_dict() == {36: 1, 37: 2}
    # every window is chunk-aligned and contains its buffered footprints
    assert ((win.row0 % elw.CHUNK) == 0).all() and ((win.height % elw.CHUNK) == 0).all()
    for r in win.itertuples():
        w = lw.Window.from_row(r)
        geoms = fpw[fpw.window_id == r.window_id].geometry.to_crs(w.epsg).buffer(elw.BUFFER_M[("wudapt", "train")])
        assert geoms.within(box(*w.bounds).buffer(1e-6)).all()


def test_dequantise_matches_geotessera():
    from geotessera.store import TesseraAccessor
    rng = np.random.default_rng(0)
    emb = rng.integers(-128, 127, (5, 6, 4), dtype=np.int8)
    scales = rng.random((5, 6)).astype(np.float32)
    scales[0, 0], scales[1, 1] = np.nan, np.inf
    ref = TesseraAccessor.dequantise(np.moveaxis(emb, -1, 0), scales).transpose(2, 0, 1)
    np.testing.assert_array_equal(lw.dequantise(emb, scales), ref)


@pytest.fixture
def fake_zone(monkeypatch):
    rng = np.random.default_rng(1)
    R, C = 300, 2500
    emb = rng.integers(-128, 127, (9, 128, R, C), dtype=np.int8)
    scales = rng.random((9, R, C)).astype(np.float32)
    scales[2, 10:20, 30:40] = np.nan
    scales[2, 0, 0] = np.inf
    zone = {"embeddings": emb, "group": {"scales": scales}, "x0": lw.ZONE_X0, "y0": lw.ZONE_Y0,
            "px": lw.ZONE_PX, "shape": (R, C), "years": list(range(2017, 2026))}
    monkeypatch.setattr(zz, "_zone", lambda *a, **k: zone)
    return zone


def test_fetch_blocks_skip_existing_and_stats(tmp_path, fake_zone, monkeypatch):
    monkeypatch.setattr(elw, "BLOCK", 128)
    win = pd.DataFrame([{"window_id": "w0", "source": "wudapt", "aoi": "a", "year": 2019, "zone": 37,
                         "row0": 5, "col0": 7, "height": 200, "width": 300},
                        {"window_id": "w1", "source": "wudapt", "aoi": "a", "year": 2019, "zone": 37,
                         "row0": 250, "col0": 2400, "height": 96, "width": 160}])   # runs off the zone
    win.to_parquet(tmp_path / "windows.parquet")
    args = argparse.Namespace(out_root=tmp_path, source=None, years=None, aoi=None, window_id=None,
                              workers=2, skip_existing=True, cache_dir=tmp_path / "c")
    elw.cmd_fetch(args)

    w0 = lw.Window.from_row(win.iloc[0].to_dict())
    e, s = lw.open_window(w0, tmp_path)
    np.testing.assert_array_equal(e, np.moveaxis(fake_zone["embeddings"][2, :, 5:205, 7:307], 0, -1))
    np.testing.assert_array_equal(s, fake_zone["group"]["scales"][2, 5:205, 7:307])
    side = json.loads(w0.paths(tmp_path)["json"].read_text())
    assert side["n_px"] == 200 * 300 and side["n_nan"] == 100 and side["n_posinf"] == 0

    w1 = lw.Window.from_row(win.iloc[1].to_dict())
    _, s1 = lw.open_window(w1, tmp_path)
    assert np.isnan(s1[50:]).all() and np.isnan(s1[:, 100:]).all()      # beyond the zone array
    assert np.isfinite(s1[:50, :100]).all()

    mtime = w0.paths(tmp_path)["json"].stat().st_mtime_ns
    elw.cmd_fetch(args)                                                    # nothing left to do
    assert w0.paths(tmp_path)["json"].stat().st_mtime_ns == mtime

    crop = lw.read_crop(w0, tmp_path, -2, 0, 4, 3)
    assert np.isnan(crop[:, :2]).all()
    ref = fake_zone["embeddings"][2, :, 5:7, 7:10].astype(np.float32) * fake_zone["group"]["scales"][2, 5:7, 7:10]
    np.testing.assert_allclose(crop[:, 2:], ref, rtol=1e-6)


def test_pwrite_roundtrip_and_header_repair(tmp_path):
    p = tmp_path / "a.npy"
    off = lw.create_npy(p, np.int8, (5, 7, 3))
    blk = np.arange(2 * 4 * 3, dtype=np.int8).reshape(2, 4, 3)
    lw.pwrite_block(p, off, (5, 7, 3), blk, 1, 2)
    a = np.load(p)
    assert a.shape == (5, 7, 3) and (a[1:3, 2:6] == blk).all() and a.sum() == blk.sum()
    with open(p, "r+b") as f:
        f.write(b"\0" * 16)
    assert not lw.ensure_header(p, np.int8, (5, 7, 3))
    assert lw.ensure_header(p, np.int8, (5, 7, 3))
    np.testing.assert_array_equal(np.load(p), a)


def test_verify_detects_corruption(tmp_path, fake_zone, monkeypatch):
    monkeypatch.setattr(elw, "BLOCK", 128)
    win = pd.DataFrame([{"window_id": "w0", "source": "wudapt", "aoi": "a", "year": 2019, "zone": 37,
                         "row0": 5, "col0": 7, "height": 64, "width": 64}])
    win.to_parquet(tmp_path / "windows.parquet")
    args = argparse.Namespace(out_root=tmp_path, source=None, years=None, aoi=None, window_id=None,
                              workers=1, skip_existing=True, cache_dir=tmp_path / "c")
    elw.cmd_fetch(args)
    vargs = argparse.Namespace(**vars(args), tiles=8, tag="t", invalidate=True)
    elw.cmd_verify(vargs)
    assert pd.read_parquet(tmp_path / "verify_t.parquet").ok.all()
    w = lw.Window.from_row(win.iloc[0].to_dict())
    p = w.paths(tmp_path)["emb.npy"]
    off = len(lw.npy_header(np.int8, (64, 64, 128)))
    lw.pwrite_block(p, off, (64, 64, 128), np.full((64, 64, 128), 99, np.int8), 0, 0)
    elw.cmd_verify(argparse.Namespace(**vars(vargs) | {"tiles": 2}))
    assert not pd.read_parquet(tmp_path / "verify_t.parquet").ok.any()
    assert not w.is_complete(tmp_path)


def test_scales_only_fetch_then_report(tmp_path, fake_zone, monkeypatch):
    monkeypatch.setattr(elw, "BLOCK", 128)
    win = pd.DataFrame([{"window_id": "w0", "source": "wudapt", "aoi": "a", "year": 2019, "zone": 37,
                         "row0": 5, "col0": 7, "height": 64, "width": 96, "split": "test_B"}])
    win.to_parquet(tmp_path / "windows.parquet")
    w = lw.Window.from_row(win.iloc[0].to_dict())
    minx, miny, maxx, maxy = w.bounds
    fp = gpd.GeoDataFrame({"window_id": ["w0"], "year": [2019], "class": [17]},
                          geometry=[box(minx + 100, miny + 100, maxx - 100, maxy - 100)],
                          crs=w.epsg).to_crs(4326)
    fp.to_parquet(tmp_path / "footprints.parquet")
    args = argparse.Namespace(out_root=tmp_path, source=None, years=None, aoi=None, window_id=None,
                              workers=1, skip_existing=True, scales_only=True, cache_dir=tmp_path / "c")
    elw.cmd_fetch(args)
    p = w.paths(tmp_path)
    assert w.has_scales(tmp_path) and not w.is_complete(tmp_path) and not p["emb.npy"].exists()
    np.testing.assert_array_equal(np.load(p["scales.npy"]), fake_zone["group"]["scales"][2, 5:69, 7:103])
    elw.cmd_report(argparse.Namespace(**vars(args) | {"tag": "t"}))
    cov = pd.read_parquet(tmp_path / "coverage_t.parquet").iloc[0]
    # NaN square at zone rows 10:20 x cols 30:40 -> window rows 5:15 x cols 23:33; the label starts at row 10
    assert cov.G_px == cov.label_px > 0 and cov.G_nan == 5 * 10
