"""Cut So2Sat patch .npy files out of label windows -- no second download.

The patch classifier, ``tessera_product_check.py`` and the E3 teacher read
``{so2sat_dir}/{split}/{output_name}/{year}/patch_{id}.npy`` (float32, C x H x W,
dequantised, NaN where the store has no data). ``extract_so2sat_embeddings.py``
streams those patch by patch; this cuts them from the windows that
``extract_label_windows.py fetch`` already stored, with the same pixel
selection: each patch is clipped by ``rio.clip_box`` on a DataArray that sits on
the zone's own lattice, exactly as ``tiles.crop_patch`` clips a virtual cell.

``--verify`` compares against existing extractions instead of writing, and
reports how many are identical (NaN-aware).

Example::

    python src/cut_so2sat_patches.py --year 2017 --workers 16 --skip-existing
    python src/cut_so2sat_patches.py --year 2017 --cities Nairobi --verify
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
from loguru import logger
from pyproj import Transformer
from shapely.ops import transform as shapely_transform

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from datasets.label_windows import ZONE_PX, Window, dequantise, open_window  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
MARGIN = 3   # px around the patch bounds handed to clip_box


def clip_patch(w: Window, root: Path, geom_4326, _tf={}) -> np.ndarray | None:
    """Dequantised ``(C,h,w)`` patch, selected like ``crop_patch`` does on a cell."""
    t = _tf.get(w.epsg)
    if t is None:
        t = _tf[w.epsg] = Transformer.from_crs("EPSG:4326", f"EPSG:{w.epsg}", always_xy=True)
    minx, miny, maxx, maxy = shapely_transform(t.transform, geom_4326).bounds
    tr = w.transform
    c0 = max(int(np.floor((minx - tr.c) / ZONE_PX)) - MARGIN, 0)
    c1 = min(int(np.ceil((maxx - tr.c) / ZONE_PX)) + MARGIN, w.width)
    r0 = max(int(np.floor((tr.f - maxy) / ZONE_PX)) - MARGIN, 0)
    r1 = min(int(np.ceil((tr.f - miny) / ZONE_PX)) + MARGIN, w.height)
    if r1 <= r0 or c1 <= c0:
        return None
    xs = tr.c + (np.arange(c0, c1) + 0.5) * ZONE_PX
    ys = tr.f - (np.arange(r0, r1) + 0.5) * ZONE_PX
    idx = xr.DataArray(np.arange((r1 - r0) * (c1 - c0)).reshape(r1 - r0, c1 - c0),
                       coords={"y": ys, "x": xs}, dims=("y", "x"))
    idx = idx.rio.write_crs(f"EPSG:{w.epsg}").rio.write_transform()
    try:
        sel = idx.rio.clip_box(minx, miny, maxx, maxy)
    except Exception:
        return None
    if sel.size == 0:
        return None
    flat = sel.values
    rr, cc = flat // (c1 - c0) + r0, flat % (c1 - c0) + c0
    ra, ca = slice(rr.min(), rr.max() + 1), slice(cc.min(), cc.max() + 1)
    emb, scales = open_window(w, root)
    return dequantise(emb[ra, ca], scales[ra, ca])


def _work(task) -> tuple[int, int, int, int]:
    """Cut (or verify) every patch of one window. Returns (written, skipped, identical, differs)."""
    wrow, root, rows, out_dirs, skip, verify = task
    w = Window.from_row(wrow)
    n_w = n_s = n_same = n_diff = 0
    for (dataset, pid, geom) in rows:
        out = Path(out_dirs[dataset]) / f"patch_{pid}.npy"
        if verify:
            if not out.exists():
                continue
            arr = clip_patch(w, root, geom)
            ref = np.load(out)
            same = (arr is not None and arr.shape == ref.shape
                    and np.array_equal(arr, ref.astype(np.float32), equal_nan=True))
            n_same += same
            n_diff += not same
            continue
        if skip and out.exists():
            n_s += 1
            continue
        arr = clip_patch(w, root, geom)
        if arr is None:
            continue
        np.save(out, arr.astype(np.float32))
        n_w += 1
    return n_w, n_s, n_same, n_diff


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
    ap.add_argument("--so2sat-dir", type=Path, default=DATA_DIR / "input/So2Sat-LCZ42/v4")
    ap.add_argument("--output-name", default="GeoTessera_v1.1_dClimate")
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--cities", nargs="*", help="So2Sat city dir names (default: all)")
    ap.add_argument("--patches-file", type=Path, help="gpkg with patch_id, dataset: cut only these")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--verify", action="store_true", help="compare with existing files; write nothing")
    args = ap.parse_args()

    root = args.windows_root
    win = pd.read_parquet(root / "windows.parquet")
    win = win[(win.source == "so2sat") & (win.year == args.year)]
    if args.cities:
        win = win[win.aoi.isin([f"so2sat:{c}" for c in args.cities])]
    win = win[[Window.from_row(r).is_complete(root) for r in win.itertuples(index=False)]]
    fp = pd.read_parquet(root / "footprints.parquet", columns=["source", "year", "window_id", "label_key"])
    fp = fp[(fp.source == "so2sat") & (fp.year == args.year) & fp.window_id.isin(win.window_id)]
    fp[["dataset", "patch_id"]] = fp.label_key.str.split("/", n=1, expand=True)

    geo = gpd.read_file(args.so2sat_dir / "patches_reference_rxr.gpkg", columns=["patch_id", "dataset"])
    fp = fp.merge(geo, on=["dataset", "patch_id"], how="inner")
    if args.patches_file:
        keep = gpd.read_file(args.patches_file, columns=["patch_id", "dataset"], ignore_geometry=True)
        fp = fp.merge(keep[["patch_id", "dataset"]].drop_duplicates(), on=["patch_id", "dataset"], how="inner")
    out_dirs = {d: str(args.so2sat_dir / d / args.output_name / str(args.year))
                for d in ("training", "validation", "testing")}
    for d in out_dirs.values():
        Path(d).mkdir(parents=True, exist_ok=True)

    tasks = []
    for r in win.itertuples(index=False):
        sub = fp[fp.window_id == r.window_id]
        row = {k: getattr(r, k) for k in ("window_id", "year", "zone", "row0", "col0", "height", "width")}
        # one task per ~2000 patches so big cities spread over the pool
        for k in range(0, len(sub), 2000):
            part = sub.iloc[k:k + 2000]
            tasks.append((row, root, list(zip(part.dataset, part.patch_id, part.geometry)),
                          out_dirs, args.skip_existing, args.verify))
    logger.info(f"{len(fp):,} patches in {len(win):,} complete windows -> {len(tasks)} tasks")
    tot = np.zeros(4, int)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for i, res in enumerate(pool.map(_work, tasks), 1):
            tot += res
            if i % 20 == 0 or i == len(tasks):
                logger.info(f"  {i}/{len(tasks)} tasks | written {tot[0]:,} skipped {tot[1]:,} "
                            f"identical {tot[2]:,} differ {tot[3]:,}")
    if args.verify:
        print(f"verify: {tot[2]:,} identical, {tot[3]:,} differ")


if __name__ == "__main__":
    main()
