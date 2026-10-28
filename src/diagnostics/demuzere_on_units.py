"""S1.4 external comparator: the Demuzere et al. (2022) global LCZ map on the stage-1 test units.

D5: an AI product, so it is **reported, never used**. For every WUDAPT polygon
footprint of test B and every So2Sat culture-10 *testing* patch box (test A), the
map's majority class over the pixels whose centre falls inside the unit (all
touched pixels when none does; 0 = no data is ignored). Reads the filtered map
(``lcz_filter_v3.tif``, EPSG:4326, ~100 m) one AOI window at a time.

Writes ``<out-dir>/<name>/{test_B,test_A}_units.parquet`` (+ ``_cities.csv``,
``metrics.json``) in the segmentation runs' unit format. Test A is restricted to
the patch keys a reference run scored (``--ref-run``), so the units match.

Note its training overlap: the map was trained on WUDAPT submissions up to
December 2021, so test-B polygons labelled before 2022 may be ground it has seen.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from loguru import logger
from rasterio.features import rasterize
from rasterio.windows import from_bounds

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from training.polygon_eval import score_units  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))


def majority(arr: np.ndarray, mask: np.ndarray) -> int:
    v = arr[mask]
    v = v[(v >= 1) & (v <= 17)]
    return int(np.bincount(v, minlength=18).argmax()) if len(v) else 0


def unit_classes(units: gpd.GeoDataFrame, src) -> np.ndarray:
    """Majority map class per unit; units grouped by AOI so each AOI is one window read."""
    pred = np.zeros(len(units), np.int64)
    for aoi, g in units.groupby("aoi"):
        minx, miny, maxx, maxy = g.total_bounds
        pad = 2 * src.res[0]
        win = from_bounds(minx - pad, miny - pad, maxx + pad, maxy + pad, src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win, boundless=True, fill_value=0)
        tr = src.window_transform(win)
        for i, geom in zip(g.index, g.geometry.values):
            m = rasterize([(geom, 1)], out_shape=arr.shape, transform=tr, fill=0, dtype="uint8").astype(bool)
            if not m.any():
                m = rasterize([(geom, 1)], out_shape=arr.shape, transform=tr, fill=0, dtype="uint8",
                              all_touched=True).astype(bool)
            pred[units.index.get_loc(i)] = majority(arr, m)
    return pred


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=Path, default=DATA_DIR / "input/Demuzere_2022_complete/lcz_filter_v3.tif")
    ap.add_argument("--windows-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
    ap.add_argument("--ref-run", type=Path,
                    default=DATA_DIR / "output/lcz_multitemporal/seg_runs/s13b-r2-unet-small-s0")
    ap.add_argument("--name", default="s14-demuzere2022")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "output/lcz_multitemporal/seg_runs")
    ap.add_argument("--min-city-n", type=int, default=10)
    args = ap.parse_args()

    fp = gpd.read_parquet(args.windows_root / "footprints.parquet").to_crs(4326)
    tb = fp[(fp.source == "wudapt") & (fp.split == "test_B")].drop_duplicates("pid")
    tb = tb[["pid", "aoi", "year", "class", "geometry"]].rename(columns={"class": "y"}).reset_index(drop=True)
    keys = set(pd.read_parquet(args.ref_run / "test_A_units.parquet", columns=["label_key"]).label_key)
    ta = fp[(fp.source == "so2sat") & fp.label_key.isin(keys)].drop_duplicates("label_key")
    ta = ta[["label_key", "aoi", "class", "geometry"]].rename(columns={"class": "y"}).reset_index(drop=True)

    d = args.out_dir / args.name
    d.mkdir(parents=True, exist_ok=True)
    metrics = {"map": str(args.map)}
    with rasterio.open(args.map) as src:
        for name, units in [("test_B", tb), ("test_A", ta)]:
            units = units.assign(pred=unit_classes(units, src), y=units.y.astype(int))
            m, cities = score_units(pd.DataFrame(units.drop(columns="geometry")), name, args.min_city_n)
            metrics.update(m)
            pd.DataFrame(units.drop(columns="geometry")).to_parquet(d / f"{name}_units.parquet", index=False)
            cities.to_csv(d / f"{name}_cities.csv", index=False)
            logger.info(f"{name}: {len(units):,} units, {int((units.pred == 0).sum()):,} without map data; "
                        + " ".join(f"{k}={v:.4f}" for k, v in m.items()
                                   if k.endswith(("_kappa", "_kappa_w", "city_kappa"))))
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
