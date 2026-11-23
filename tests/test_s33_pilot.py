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
