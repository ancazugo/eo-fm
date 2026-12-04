"""Offline tests for src/global_maps.py (PLAN-multitemporal stage 3): the tile grid and the
cross-tile minimum change patch of the smoothing step."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import global_maps as gm  # noqa: E402

YEARS = list(range(2018, 2026))
SETTINGS = {"moves": "growth", "stay": 0.6, "min_change_ha": 9.0, "bar": None}


def test_tile_grid_sits_on_the_10m_lattice():
    t, h, w = gm.tile_grid(37, 3, -15)
    assert (h, w) == (gm.TILE_CELLS, gm.TILE_CELLS) and t.a == gm.CELL_M and t.e == -gm.CELL_M
    assert t.c % 100 == 0 and t.f % 100 == 0                        # 100 m edges are 10 m lattice lines
    assert (t.c - 163_840) % 10 == 0                                # the store's zone origin
    minx, miny, maxx, maxy = gm.tile_bounds(3, -15)
    assert (maxx - minx, maxy - miny) == (gm.TILE_M, gm.TILE_M) and t.f == maxy
    assert gm.tile_id(37, 3, -15) == "z37_+0003_-0015"


def _write_tile(out: Path, tile: str, zone: int, ix: int, iy: int, patch: tuple[slice, slice] | None):
    import rasterio

    transform, h, w = gm.tile_grid(zone, ix, iy)
    d = out / "tiles" / tile
    d.mkdir(parents=True, exist_ok=True)
    prof = {"driver": "GTiff", "height": h, "width": w, "dtype": "uint8", "crs": gm.zone_crs(zone),
            "transform": transform, "nodata": None}
    for y in YEARS:
        p = np.full((17, h, w), 0.05 / 16, np.float32)
        p[13] = 0.95                                                   # LCZ D everywhere
        if patch is not None and y >= 2022:
            p[:, patch[0], patch[1]] = 0.05 / 16
            p[8, patch[0], patch[1]] = 0.95                             # -> LCZ 9 from 2022
        gm._rewrite(d / f"{tile}_{y}_raw_probs.tif", np.round(p * 255).astype(np.uint8), prof)


@pytest.fixture
def two_tiles(tmp_path):
    a, b = gm.tile_id(37, 3, -15), gm.tile_id(37, 4, -15)            # b is east of a
    rows = slice(100, 102)
    _write_tile(tmp_path, a, 37, 3, -15, (rows, slice(509, 512)))     # 6 cells at a's east edge
    _write_tile(tmp_path, b, 37, 4, -15, (rows, slice(0, 2)))         # 4 cells at b's west edge
    tiles = pd.DataFrame([{"tile": a, "zone": 37, "ix": 3, "iy": -15},
                          {"tile": b, "zone": 37, "ix": 4, "iy": -15}]).set_index("tile", drop=False)
    return tmp_path, tiles, a, b


def _changed(out: Path, tile: str) -> np.ndarray:
    import rasterio

    with rasterio.open(out / "tiles" / tile / f"{tile}_change.tif") as d:
        return d.read(1) > 0


def test_change_patch_split_over_two_tiles_is_kept(two_tiles):
    out, tiles, a, b = two_tiles
    gm.smooth_tile(out, tiles, tiles.loc[a], YEARS, SETTINGS)
    gm.smooth_tile(out, tiles, tiles.loc[b], YEARS, SETTINGS)
    ca, cb = _changed(out, a), _changed(out, b)
    assert ca[100:102, 509:512].all() and cb[100:102, 0:2].all()     # 6 + 4 = 10 cells >= 9 ha
    assert ca.sum() == 6 and cb.sum() == 4


def test_without_the_neighbour_the_part_patch_reverts(two_tiles):
    out, tiles, a, _ = two_tiles
    gm.smooth_tile(out, tiles.loc[[a]], tiles.loc[a], YEARS, SETTINGS)
    assert not _changed(out, a).any()                                  # 6 cells < 9 ha alone


def test_qa_layer_counts_observed_years(two_tiles):
    import rasterio

    out, tiles, a, _ = two_tiles
    f = out / "tiles" / a / f"{a}_2020_raw_probs.tif"
    with rasterio.open(f) as d:
        p, prof = d.read(), d.profile
    p[:, :10, :10] = 0                                                 # no data in 2020 there
    gm._rewrite(f, p, prof)
    gm.smooth_tile(out, tiles, tiles.loc[a], YEARS, SETTINGS)
    with rasterio.open(out / "tiles" / a / f"{a}_qa.tif") as d:
        n_valid, bits = d.read(1), d.read(2)
    with rasterio.open(out / "tiles" / a / f"{a}_lcz_2018-2025.tif") as d:
        lcz = d.read()
    assert n_valid[0, 0] == 7 and n_valid[20, 20] == 8
    assert bits[0, 0] == 0xFF & ~(1 << 2) and bits[20, 20] == 0xFF
    assert (lcz[:, 0, 0] == 14).all()                                  # the gap year is filled (LCZ D)


# ── shared work queue (--claim-dir) ─────────────────────────────────────────

def _claim_all(args):
    d, items = args
    return [(t, y) for t, y in items if gm.claim(Path(d), t, y)]


def test_claim_is_exclusive_across_racing_processes(tmp_path):
    from concurrent.futures import ProcessPoolExecutor

    items = [(f"z30_+{i:04d}_+0100", y) for i in range(60) for y in (2018, 2025)]
    with ProcessPoolExecutor(6) as ex:
        got = list(ex.map(_claim_all, [(str(tmp_path), items)] * 6))
    taken = [x for g in got for x in g]
    assert sorted(taken) == sorted(items)                  # every tile-year once, none twice
    assert not gm.claim(tmp_path, *items[0])               # and a claim stays taken


def test_read_manifest_merges_worker_files_and_done_wins(tmp_path):
    import json

    def write(name, recs):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in recs))

    write("manifest.shard1of4.jsonl", [{"tile": "a", "year": 2018, "status": "failed"},
                                       {"tile": "b", "year": 2018, "status": "done"}])
    write("manifest.q-gpu.jsonl", [{"tile": "a", "year": 2018, "status": "done"}])
    write("manifest.jsonl", [{"tile": "c", "year": 2019, "status": "failed"}])
    m = gm.read_manifest(tmp_path).set_index(["tile", "year"]).status
    assert m.to_dict() == {("a", 2018): "done", ("b", 2018): "done", ("c", 2019): "failed"}
