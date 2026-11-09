"""Yearly LCZ maps -> HMM-smoothed series per map cell (PLAN-multitemporal S2.4).

Input: one AOI's ``<stem>_<year>_raw_probs.tif`` from ``infer_roi.py --save-probs`` (the
pooled per-class probabilities of the primary map, uint8 / 255; ``_raw`` = the per-year
model output). Every year shares one grid, because the bbox, CRS and resolution are fixed.
Each cell's 2018-2025 series is decoded with ``utils.lcz_temporal.viterbi`` at ``--stay``
with the ``--moves`` set (default ``growth`` at stay 0.6, the pick of the second S2.4 map
check; ``conservative`` at 0.8 was the first, and too strict where cities grow); ``--bar``
decodes with one penalty per change instead (``utils.lcz_temporal`` bar decoding, calibrated
in S2.5). Change patches under ``--min-change-ha`` (8-connected cells whose path changes) then revert to
each cell's best constant class. The yearly probabilities are kept, so re-running this
with other settings is seconds per AOI, not another GPU pass.

``--fine`` also smooths the native 10 m maps (``<stem>_<year>_raw_10m.tif``, on the 100 m
lattice): each 10 m pixel takes its most frequent raw class within each segment of its
100 m cell's smoothed path, ties going to the 100 m class. A 10 m pixel therefore changes
only where and when its 100 m cell does.

Writes, beside the inputs:
- ``<stem>_<year>_hmm.tif`` and ``.png``: the smoothed class per year (``_hmm_10m`` too
  with ``--fine``);
- ``<stem>_change_hmm.tif``: the number of class changes 2018-2025 per cell, and
  ``<stem>_change_hmm.png``: the cells that change, coloured by their last-year class;
- ``<stem>_temporal.json``: the settings, the flip rate per year pair and the share of
  cells that ever change, raw (per-year argmax) and smoothed.

The probability volumes are already spatially pooled (the 100 m ``--aggregate gaussian``
maps), so the plan's "after Viterbi, the spatial Gaussian" runs before it here: the
spatial step is part of every yearly map.

Example::

    python src/temporal_maps.py --stem ${MAPS}/Nairobi --years 2018-2025 --fine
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
from rasterio.warp import transform_bounds
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.lcz_temporal import MOVES, N_LCZ, viterbi  # noqa: E402
from utils.plot_lcz import save_lcz_map  # noqa: E402

FLOOR = 1e-6          # viterbi's probability floor, reused for the best constant class
FINE = 10             # 10 m pixels per 100 m cell side


def _years(spec: str) -> list[int]:
    a, b = spec.split("-") if "-" in spec else (spec, spec)
    return list(range(int(a), int(b) + 1))


def flip_counts(cls: np.ndarray) -> np.ndarray:
    """``cls`` ``(T, ...)`` 1-based, 0 = nodata -> ``(T, 2)``: [pairs with data, flips] per
    consecutive year pair, then [cells with data every year, those that ever change].
    Counts add up over chunks of one map."""
    out = np.zeros((cls.shape[0], 2), np.int64)
    for t in range(cls.shape[0] - 1):
        ok = (cls[t] > 0) & (cls[t + 1] > 0)
        out[t] = ok.sum(), (ok & (cls[t] != cls[t + 1])).sum()
    allv = (cls > 0).all(0)
    out[-1] = allv.sum(), (allv & (np.diff(cls, axis=0) != 0).any(0)).sum()
    return out


def flip_stats(counts: np.ndarray, years: list[int]) -> dict:
    out = {f"{y0}-{y1}": float(f / n) if n else float("nan")
           for (n, f), y0, y1 in zip(counts[:-1], years[:-1], years[1:])}
    out["mean_flip_rate"] = float(np.nanmean(list(out.values())))
    n, a = counts[-1]
    out["any_change"] = float(a / n) if n else float("nan")
    return out


def drop_small_changes(path: np.ndarray, const: np.ndarray, min_cells: int) -> int:
    """Revert change patches (8-connected cells whose ``(T, H, W)`` path changes) of fewer
    than ``min_cells`` cells to each cell's best constant class ``const``, in place.
    Returns the number of cells reverted."""
    changed = (np.diff(path, axis=0) != 0).any(0)
    lab, n = ndimage.label(changed, structure=np.ones((3, 3), bool))
    if n == 0 or min_cells <= 1:
        return 0
    small = changed & (np.bincount(lab.ravel())[lab] < min_cells)
    path[:, small] = const[small]
    return int(small.sum())


def segments(path: np.ndarray) -> np.ndarray:
    """Segment id per year: the number of class changes so far along each cell's path."""
    seg = np.zeros(path.shape, np.uint8)
    seg[1:] = np.cumsum(np.diff(path, axis=0) != 0, axis=0)
    return seg


def fine_series(raw: np.ndarray, seg: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """10 m classes that change only with their 100 m cell: each pixel's most frequent raw
    class within each segment of the cell's path, ties going to the cell's class.
    ``raw`` ``(T, h, w)`` 1-based (0 = nodata, kept); ``seg`` and ``coarse`` are the cell's
    segment id and smoothed class per year, broadcast to the pixels."""
    out = np.zeros_like(raw)
    for k in np.unique(seg):
        inseg = seg == k
        votes = np.zeros((N_LCZ + 1,) + raw.shape[1:], np.uint8)
        for c in range(1, N_LCZ + 1):
            votes[c] = 2 * ((raw == c) & inseg).sum(0) + ((coarse == c) & inseg).any(0)
        out[inseg] = np.broadcast_to(votes.argmax(0), raw.shape)[inseg]
    return np.where(raw > 0, out, 0)


def smooth_fine(stem: Path, years: list[int], path: np.ndarray, transform, title: str,
                bbox: tuple, rows: int = 64) -> dict:
    """Write ``<stem>_<year>_hmm_10m.tif``/``.png`` from the raw 10 m maps and the smoothed
    100 m ``path`` (1-based, gaps filled); returns the raw and smoothed 10 m flip stats."""
    srcs = [rasterio.open(f"{stem}_{y}_raw_10m.tif") for y in years]
    d = srcs[0]
    t = d.transform
    if (t.a, t.e) != (transform.a / FINE, transform.e / FINE) or (t.c, t.f) != (transform.c, transform.f):
        raise SystemExit(f"{Path(d.name).name} is not on the 100 m lattice")
    T, Hc, Wc = path.shape
    H, W = d.height, d.width
    seg = segments(path)
    out = np.zeros((T, H, W), np.uint8)
    n_raw, n_out = np.zeros((T, 2), np.int64), np.zeros((T, 2), np.int64)
    cc = np.arange(W) // FINE
    for p0 in range(0, H, rows * FINE):
        p1 = min(H, p0 + rows * FINE)
        win = rasterio.windows.Window(0, p0, W, p1 - p0)
        raw = np.stack([s.read(1, window=win) for s in srcs])
        rr = np.arange(p0, p1) // FINE
        inside = (rr < Hc)[:, None] & (cc < Wc)[None, :]      # the 10 m grid overhangs by < 1 cell
        ri, ci = np.minimum(rr, Hc - 1)[:, None], np.minimum(cc, Wc - 1)[None, :]
        out[:, p0:p1] = fine_series(raw, np.where(inside, seg[:, ri, ci], 0), np.where(inside, path[:, ri, ci], 0))
        n_raw += flip_counts(raw)
        n_out += flip_counts(out[:, p0:p1])
    prof = {**d.profile, "count": 1, "dtype": "uint8", "nodata": 0, "compress": "deflate"}
    for s in srcs:
        s.close()
    for y, band in zip(years, out):
        f = Path(f"{stem}_{y}_hmm_10m.tif")
        with rasterio.open(f, "w", **prof) as dst:
            dst.write(band, 1)
        save_lcz_map(band, f"LCZ {stem.name} {y}, 10 m ({title})", f.with_suffix(".png"), extent=bbox)
    return {"raw_10m": flip_stats(n_raw, years), "hmm_10m": flip_stats(n_out, years)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stem", type=Path, required=True, help="maps are <stem>_<year>_raw_probs.tif")
    ap.add_argument("--years", default="2018-2025")
    ap.add_argument("--stay", type=float, default=0.6)
    ap.add_argument("--bar", type=float, default=None,
                    help="bar decoding: every plausible change costs this many nats (replaces --stay)")
    ap.add_argument("--moves", choices=list(MOVES), default="growth",
                    help="plausible-move set (utils.lcz_temporal.MOVES)")
    ap.add_argument("--min-change-ha", type=float, default=9.0,
                    help="revert change patches smaller than this to their best constant class (0 = off)")
    ap.add_argument("--fine", action="store_true", help="also smooth the 10 m maps (<stem>_<year>_raw_10m.tif)")
    ap.add_argument("--rows", type=int, default=256, help="rows decoded per chunk")
    args = ap.parse_args()
    years = _years(args.years)
    files = [Path(f"{args.stem}_{y}_raw_probs.tif") for y in years]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing yearly probability maps: {missing}")
    t0 = time.time()
    with rasterio.open(files[0]) as d:
        profile, H, W = d.profile, d.height, d.width
        bbox = transform_bounds(d.crs, "EPSG:4326", *d.bounds)
    for f in files[1:]:
        with rasterio.open(f) as d:
            if (d.height, d.width) != (H, W) or d.transform != profile["transform"]:
                raise SystemExit(f"{f.name} is not on the grid of {files[0].name}")
    T = len(years)
    raw = np.zeros((T, H, W), np.uint8)
    path = np.zeros_like(raw)                     # the decoded path, gaps filled
    have = np.zeros((T, H, W), bool)
    const = np.zeros((H, W), np.uint8)            # best constant class (the no-change path)
    for r0 in range(0, H, args.rows):
        r1 = min(H, r0 + args.rows)
        win = rasterio.windows.Window(0, r0, W, r1 - r0)
        parts = []
        for f in files:
            with rasterio.open(f) as d:
                parts.append(d.read(window=win))
        vol = np.stack(parts).astype(np.float32) / 255.0                  # (T, 17, h, W)
        have[:, r0:r1] = vol.sum(1) > 0
        raw[:, r0:r1] = np.where(have[:, r0:r1], vol.argmax(1) + 1, 0)
        path[:, r0:r1] = viterbi(vol.reshape(T, 17, -1), args.stay, bar=args.bar,
                                 **MOVES[args.moves]).reshape(T, r1 - r0, W) + 1
        const[r0:r1] = np.log(np.maximum(vol, FLOOR)).sum(0).argmax(0) + 1
    tr = profile["transform"]
    min_cells = int(round(args.min_change_ha * 1e4 / abs(tr.a * tr.e)))
    reverted = drop_small_changes(path, const, min_cells)
    smooth = np.where(have, path, 0).astype(np.uint8)
    stats = {"stay": None if args.bar is not None else args.stay, "bar": args.bar,
             "moves": args.moves, "move_rules": MOVES[args.moves], "min_change_ha": args.min_change_ha, "reverted_cells": reverted, "years": years,
             "cells": int((raw > 0).all(0).sum()),
             "raw": flip_stats(flip_counts(raw), years), "hmm": flip_stats(flip_counts(smooth), years)}
    title = (f"smoothed: bar {args.bar:g} nats" if args.bar is not None else f"smoothed: HMM stay {args.stay:g}") + \
        f", {args.moves} moves" + (f", change >= {args.min_change_ha:g} ha" if min_cells > 1 else "")
    prof = {**profile, "count": 1, "dtype": "uint8", "nodata": 0, "compress": "deflate"}
    for y, band in zip(years, smooth):
        f = Path(f"{args.stem}_{y}_hmm.tif")
        with rasterio.open(f, "w", **prof) as dst:
            dst.write(band, 1)
        save_lcz_map(band, f"LCZ {args.stem.name} {y} ({title})", f.with_suffix(".png"), extent=bbox)
    n_changes = np.where((smooth > 0).all(0), (np.diff(smooth, axis=0) != 0).sum(0), 0).astype(np.uint8)
    with rasterio.open(f"{args.stem}_change_hmm.tif", "w", **prof) as dst:
        dst.write(n_changes, 1)
    save_lcz_map(np.where(n_changes > 0, smooth[-1], 0),
                 f"{args.stem.name}: cells changing {years[0]}-{years[-1]} "
                 f"({stats['hmm']['any_change']:.1%}), by {years[-1]} class ({title})",
                 Path(f"{args.stem}_change_hmm.png"), extent=bbox)
    if args.fine:
        stats.update(smooth_fine(args.stem, years, path, tr, title, bbox))
    stats["seconds"] = round(time.time() - t0, 1)
    Path(f"{args.stem}_temporal.json").write_text(json.dumps(stats, indent=2))
    logger.info(f"{args.stem.name}: flip rate raw {stats['raw']['mean_flip_rate']:.3f} -> hmm "
                f"{stats['hmm']['mean_flip_rate']:.3f}; any change {stats['raw']['any_change']:.3f} -> "
                f"{stats['hmm']['any_change']:.3f}, {reverted} cells in patches < {min_cells} reverted "
                f"({stats['seconds']} s)")


if __name__ == "__main__":
    main()
