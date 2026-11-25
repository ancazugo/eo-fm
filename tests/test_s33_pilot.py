"""Offline test for src/diagnostics/s33_pilot.py: unit class histograms from tile rasters."""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ("src", "src/diagnostics")]

import global_maps as gm  # noqa: E402
import s33_pilot as sp  # noqa: E402


def test_tile_histograms_reads_series_and_raw(tmp_path):
    zone, ix, iy = 37, 9, -15                                          # mid-zone (x ~ 470 km)
    tile = gm.tile_id(zone, ix, iy)
    tr, h, w = gm.tile_grid(zone, ix, iy)
    prof = {"driver": "GTiff", "height": h, "width": w, "dtype": "uint8", "crs": gm.zone_crs(zone),
            "transform": tr, "nodata": 0}
    d = tmp_path / "tiles" / tile
    d.mkdir(parents=True)
    series = np.full((len(sp.YEARS), h, w), 14, np.uint8)
    series[3:, 100:110, 100:110] = 9                                  # LCZ 9 from 2021 in a 1 km block
    gm._rewrite(d / f"{tile}_lcz_{sp.YEARS[0]}-{sp.YEARS[-1]}.tif", series, prof)
    for k, y in enumerate(sp.YEARS):
        gm._rewrite(d / f"{tile}_{y}_raw.tif", series[k:k + 1], prof)
    x0, y0 = tr * (100, 110)                                           # lower-left of the block
    big = box(x0 + 10, y0 + 10, x0 + 990, y0 + 990)                   # inside the block
    tiny = box(x0 + 20, y0 + 20, x0 + 60, y0 + 60)                    # smaller than a cell
    u = gpd.GeoDataFrame({"test": ["B", "B"]}, geometry=[big, tiny], crs=gm.zone_crs(zone)).to_crs(4326)
    tiles = pd.DataFrame([{"tile": tile, "zone": zone, "ix": ix, "iy": iy}])
    hs, hr = sp.tile_histograms(tmp_path, u, tiles)
    ys = sp.mode(hs)
    assert (ys[:, :3] == 14).all() and (ys[:, 3:] == 9).all()        # both units, before and after 2021
    assert hs[1].sum(-1).max() == 1                                   # the tiny unit takes its centre cell
    assert (sp.mode(hr) == ys).all()


def test_sample_cells_reads_each_side_from_its_own_zone(tmp_path):
    from pyproj import Transformer

    lat = np.array([51.50, 51.51])
    for zone, lon, k in ((30, -0.001, 3), (31, 0.001, 5)):                # London, either side of 0°
        x, y = Transformer.from_crs(4326, gm.zone_crs(zone), always_xy=True).transform(lon, lat[0])
        ix, iy = int(np.floor(x / gm.TILE_M)), int(np.floor(y / gm.TILE_M)) + 1
        tile = gm.tile_id(zone, ix, iy)
        tr, h, w = gm.tile_grid(zone, ix, iy)
        prof = {"driver": "GTiff", "height": h, "width": w, "dtype": "uint8", "crs": gm.zone_crs(zone),
                "transform": tr, "nodata": 0}
        d = tmp_path / "tiles" / tile
        d.mkdir(parents=True)
        gm._rewrite(d / f"{tile}_2024_raw.tif", np.full((1, h, w), k, np.uint8), prof)
        p = np.zeros((17, h, w), np.uint8)
        p[k - 1] = 255
        gm._rewrite(d / f"{tile}_2024_raw_probs.tif", p, prof | {"count": 17, "nodata": None})
    sp._tile_year.cache_clear()
    cls, probs = sp.sample_cells(tmp_path, np.array([-0.0005, 0.0005, -0.0005, 0.0005]),
                                 np.r_[lat[:1], lat[:1], lat[1:], lat[1:]], 2024)
    assert cls.tolist() == [3, 5, 3, 5]
    assert np.allclose(probs[[0, 2], 2], 1) and np.allclose(probs[[1, 3], 4], 1)


def test_mosaic_west_keeps_the_western_grid_and_fills_the_east(tmp_path):
    from pyproj import Transformer

    for zone, lon, k in ((30, -0.05, 3), (31, 0.05, 5)):
        x, y = Transformer.from_crs(4326, gm.zone_crs(zone), always_xy=True).transform(lon, 51.5)
        ix, iy = int(np.floor(x / gm.TILE_M)), int(np.floor(y / gm.TILE_M)) + 1
        tile = gm.tile_id(zone, ix, iy)
        tr, h, w = gm.tile_grid(zone, ix, iy)
        prof = {"driver": "GTiff", "height": h, "width": w, "dtype": "uint8", "crs": gm.zone_crs(zone),
                "transform": tr, "nodata": 0}
        d = tmp_path / "tiles" / tile
        d.mkdir(parents=True)
        gm._rewrite(d / f"{tile}_2024_raw.tif", np.full((1, h, w), k, np.uint8), prof)
        gm._rewrite(d / f"{tile}_2024_raw_probs.tif", np.full((17, h, w), 15, np.uint8), prof | {"count": 17, "nodata": None})
    sp._tile_year.cache_clear()
    probs, cls, tr, crs = sp.mosaic_west(tmp_path, (-0.03, 51.49, 0.03, 51.51), 0.0, 2024)
    assert crs == gm.zone_crs(30) and tr.c % 100 == 0 and tr.f % 100 == 0
    assert set(np.unique(cls)) == {3, 5} and (cls[:, 0] == 3).all() and (cls[:, -1] == 5).all()
    assert probs.shape == (17, *cls.shape)
