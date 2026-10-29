"""Stage-2 labels on the stability-extended windows (PLAN-multitemporal S2.3, rung R4).

For every *training* unit whose S2.1 rule (``labels/stability.parquet``) extended its
``valid_years``, the unit's stage-1 label pixels are copied, unchanged, from its
source-year label raster onto the ``ext_*`` window of each extra year
(``extract_label_windows.py plan-extend``). All windows share the zone lattice, so
this is a pixel copy: no re-burning, no new consensus. The bitmask, weight (including
the E3 veto), source and pid are exactly what training saw at the source year.

Which pixels: every labelled pixel under the unit footprint rasterised on its source
window (pixel centres), whichever polygon it came from. Stability is a property of the
ground, and a newer revision burnt on top of the unit carries another pid (that was
~half the WUDAPT unit-years when restricted to the unit's own pid). Pixels keep their
source pid. R1 (water) units are eroded by ``erode_px`` (2 px), as S2.1 specifies.
Val / test units are never extended: evaluation stays at each unit's label year.

Writes ``<out>/<year>/<window_id>.labels.npz`` (the ``build_multitemporal_labels.py``
format) and ``<out>/ext_units.parquet`` (fp_row, year, window_id, n_px copied).

Example::

    python src/build_extended_labels.py --workers 32
"""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy.ndimage import binary_erosion

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets.label_windows import Window  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
WROOT = DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows"
LABELS = DATA_DIR / "output/lcz_multitemporal/labels"
STABILITY = LABELS / "stability.parquet"
OUT = DATA_DIR / "output/lcz_multitemporal/labels_ext"
KEYS = ("bitmask", "weight", "source", "pid")
_G: dict = {}


@lru_cache(maxsize=64)
def _labels(path: str) -> dict:
    z = np.load(path)
    return {k: z[k] for k in KEYS}


def _unit_pixels(u) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """Lattice (rows, cols) and label values of one unit on its source window."""
    w = _G["windows"][(u.src_window, u.label_year)]
    lab = _labels(str(LABELS / str(u.label_year) / f"{u.src_window}.labels.npz"))
    geom = gpd.GeoSeries([u.geometry], crs=4326).to_crs(w.epsg).iloc[0]
    t = w.transform
    minx, miny, maxx, maxy = geom.bounds
    c0 = max(0, int(np.floor((minx - t.c) / t.a)) - 1)
    c1 = min(w.width, int(np.ceil((maxx - t.c) / t.a)) + 1)
    r0 = max(0, int(np.floor((t.f - maxy) / -t.e)) - 1)
    r1 = min(w.height, int(np.ceil((t.f - miny) / -t.e)) + 1)
    if r1 <= r0 or c1 <= c0:
        return None
    sub_t = Affine(t.a, 0, t.c + c0 * t.a, 0, t.e, t.f + r0 * t.e)
    mask = rasterize([(geom, 1)], out_shape=(r1 - r0, c1 - c0), transform=sub_t, fill=0, dtype="uint8") > 0
    sl = (slice(r0, r1), slice(c0, c1))
    mask &= lab["bitmask"][sl] > 0
    if u.erode_px:
        mask = binary_erosion(mask, iterations=int(u.erode_px))
    rr, cc = np.nonzero(mask)
    if not len(rr):
        return None
    vals = {k: lab[k][sl][rr, cc] for k in KEYS}
    return rr + r0 + w.row0, cc + c0 + w.col0, vals


def _build(task) -> list[dict]:
    (wid, year), units = task
    w = _G["windows"][(wid, year)]
    out = {"bitmask": np.zeros((w.height, w.width), np.uint32), "weight": np.zeros((w.height, w.width), np.float16),
           "source": np.zeros((w.height, w.width), np.uint8), "pid": np.zeros((w.height, w.width), np.int32)}
    stats = []
    for u in units.itertuples():
        got = _unit_pixels(u)
        n = 0
        if got is not None:
            rr, cc, vals = got
            rr, cc = rr - w.row0, cc - w.col0
            ok = (rr >= 0) & (rr < w.height) & (cc >= 0) & (cc < w.width)
            for k in KEYS:
                out[k][rr[ok], cc[ok]] = vals[k][ok]
            n = int(ok.sum())
        stats.append({"fp_row": u.fp_row, "year": year, "window_id": wid, "n_px": n})
    d = _G["out"] / str(year)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{wid}.labels.npz", **out)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stability", type=Path, default=STABILITY)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    st = pd.read_parquet(args.stability, columns=["fp_row", "rule", "erode_px"])
    st = st[st.rule.isin(["R1", "R2", "R3"])]
    fp = gpd.read_parquet(WROOT / "footprints.parquet", columns=["source", "pid", "split", "year", "window_id",
                                                                 "geometry"])
    fp = fp.iloc[st.fp_row.to_numpy()].assign(fp_row=st.fp_row.to_numpy(), erode_px=st.erode_px.to_numpy())
    fp = fp[fp.split == "train"].rename(columns={"year": "label_year", "window_id": "src_window"})
    ext = pd.read_parquet(WROOT / "footprints_extend.parquet", columns=["fp_row", "year", "window_id"])
    ext = ext.merge(fp, on="fp_row")
    win = pd.concat([pd.read_parquet(WROOT / "windows.parquet"), pd.read_parquet(WROOT / "windows_extend.parquet")])
    _G["windows"] = {(r.window_id, int(r.year)): Window.from_row(r) for r in win.itertuples(index=False)}
    _G["out"] = args.out
    tasks = [(k, g) for k, g in ext.groupby(["window_id", "year"])]
    logger.info(f"{fp.fp_row.nunique():,} extended training units -> {len(ext):,} unit-years in "
                f"{len(tasks):,} ext windows")
    stats = []
    with get_context("fork").Pool(args.workers) as pool:
        for i, s in enumerate(pool.imap_unordered(_build, tasks, chunksize=8)):
            stats += s
            if (i + 1) % 2000 == 0:
                logger.info(f"  {i + 1:,} / {len(tasks):,} windows")
    df = pd.DataFrame(stats)
    df.to_parquet(args.out / "ext_units.parquet", index=False)
    logger.info(f"{(df.n_px > 0).mean():.1%} of unit-years got pixels; {df.n_px.sum() / 1e6:.1f} M px copied "
                f"-> {args.out}")


if __name__ == "__main__":
    main()
