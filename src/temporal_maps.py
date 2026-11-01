"""Yearly LCZ maps -> HMM-smoothed series per map cell (PLAN-multitemporal S2.4).

Input: one AOI's ``<stem>_<year>_probs.tif`` from ``infer_roi.py --save-probs`` (the
pooled per-class probabilities of the primary map, uint8 / 255). Every year shares one
grid, because the bbox, CRS and resolution are fixed. Each cell's 2018-2025 series is
decoded with ``utils.lcz_temporal.viterbi`` at ``--stay`` (``--clearing`` also allows
built -> bare, the S2.4 sweep's pick). The yearly probabilities are kept, so re-running
this with another stay is seconds per AOI, not another GPU pass.

Writes, beside the inputs:
- ``<stem>_<year>_hmm.tif``: the smoothed class per year;
- ``<stem>_change_hmm.tif``: the number of class changes 2018-2025 per cell;
- ``<stem>_temporal.json``: the flip rate per year pair and the share of cells that ever
  change, raw (per-year argmax) and smoothed.

The probability volumes are already spatially pooled (the 100 m ``--aggregate gaussian``
maps), so the plan's "after Viterbi, the spatial Gaussian" runs before it here: the
spatial step is part of every yearly map.

Example::

    python src/temporal_maps.py --stem ${MAPS}/Nairobi --years 2018-2025 --stay 0.95
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import rasterio.windows
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.lcz_temporal import viterbi  # noqa: E402


def _years(spec: str) -> list[int]:
    a, b = spec.split("-") if "-" in spec else (spec, spec)
    return list(range(int(a), int(b) + 1))


def flip_stats(cls: np.ndarray, years: list[int]) -> dict:
    """``cls`` ``(T, H, W)`` 1-based, 0 = nodata."""
    out = {}
    for t, (y0, y1) in enumerate(zip(years[:-1], years[1:])):
        ok = (cls[t] > 0) & (cls[t + 1] > 0)
        out[f"{y0}-{y1}"] = float((cls[t] != cls[t + 1])[ok].mean()) if ok.any() else float("nan")
    allv = (cls > 0).all(0)
    changes = (np.diff(cls, axis=0) != 0).sum(0)
    out["mean_flip_rate"] = float(np.nanmean([v for k, v in out.items()]))
    out["any_change"] = float((changes[allv] > 0).mean()) if allv.any() else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stem", type=Path, required=True, help="maps are <stem>_<year>_probs.tif")
    ap.add_argument("--years", default="2018-2025")
    ap.add_argument("--stay", type=float, default=0.95)
    ap.add_argument("--clearing", action="store_true", help="also allow built -> bare (E, F)")
    ap.add_argument("--rows", type=int, default=256, help="rows decoded per chunk")
    args = ap.parse_args()
    years = _years(args.years)
    files = [Path(f"{args.stem}_{y}_probs.tif") for y in years]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing yearly probability maps: {missing}")
    t0 = time.time()
    with rasterio.open(files[0]) as d:
        profile, H, W = d.profile, d.height, d.width
    for f in files[1:]:
        with rasterio.open(f) as d:
            if (d.height, d.width) != (H, W) or d.transform != profile["transform"]:
                raise SystemExit(f"{f.name} is not on the grid of {files[0].name}")
    raw = np.zeros((len(years), H, W), np.uint8)
    smooth = np.zeros_like(raw)
    for r0 in range(0, H, args.rows):
        r1 = min(H, r0 + args.rows)
        win = rasterio.windows.Window(0, r0, W, r1 - r0)
        parts = []
        for f in files:
            with rasterio.open(f) as d:
                parts.append(d.read(window=win))
        vol = np.stack(parts).astype(np.float32) / 255.0                  # (T, 17, h, W)
        have = vol.sum(1) > 0
        raw[:, r0:r1] = np.where(have, vol.argmax(1) + 1, 0)
        path = viterbi(vol.reshape(len(years), 17, -1), args.stay, clearing=args.clearing).reshape(len(years), r1 - r0, W) + 1
        smooth[:, r0:r1] = np.where(have, path, 0)
    stats = {"stay": args.stay, "clearing": args.clearing, "years": years, "cells": int((raw > 0).all(0).sum()),
             "raw": flip_stats(raw, years), "hmm": flip_stats(smooth, years),
             "seconds": round(time.time() - t0, 1)}
    prof = {**profile, "count": 1, "dtype": "uint8", "nodata": 0, "compress": "deflate"}
    for y, band in zip(years, smooth):
        with rasterio.open(f"{args.stem}_{y}_hmm.tif", "w", **prof) as dst:
            dst.write(band, 1)
    with rasterio.open(f"{args.stem}_change_hmm.tif", "w", **prof) as dst:
        dst.write(np.where((smooth > 0).all(0), (np.diff(smooth, axis=0) != 0).sum(0), 0).astype(np.uint8), 1)
    Path(f"{args.stem}_temporal.json").write_text(json.dumps(stats, indent=2))
    logger.info(f"{args.stem.name}: flip rate raw {stats['raw']['mean_flip_rate']:.3f} -> hmm "
                f"{stats['hmm']['mean_flip_rate']:.3f}; any change {stats['raw']['any_change']:.3f} -> "
                f"{stats['hmm']['any_change']:.3f} ({stats['seconds']} s)")


if __name__ == "__main__":
    main()
