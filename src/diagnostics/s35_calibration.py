"""Audit item B2.7 (2026-11-27): are the released v1.0 probabilities calibrated, per region and year?

The released rasters keep each 100 m cell's class probabilities (``<tile>_<year>_raw_probs.tif``,
17 bands, p x 255; the R2 ensemble after temperature T = 0.912 and gaussian pooling). These
are the HMM's input, so a region where they are over-confident gets more confident change
decisions at the same bar (3 nats) than one where they are under-confident.

For every held-out test unit (test B: WUDAPT polygons at their label year; test A: So2Sat
patches, 2018), each 100 m cell under the unit is one prediction: confidence = the largest
probability (renormalised to sum 1), correct = its class is the unit's label. Reported per
region, per label year and per test set (Guo et al. 2017; Ovadia et al. 2019):

- **ECE**, expected calibration error: 15 equal-width confidence bins, |accuracy - confidence|
  averaged with the bins' weights;
- **mean confidence - accuracy** (> 0 = over-confident);
- **Brier score**, sum over the 17 classes of (p - 1[label])^2 (0 = perfect, lower is better).

Each unit weighs the same (its cells share a weight of 1), so large polygons do not dominate.
The same is given per unit, from the unit's mean probability vector. Training units are never
used.

    python src/diagnostics/s35_calibration.py   # -> diagnostics/multitemporal_s35/calibration.md + csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.features

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO / "src/diagnostics")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import global_maps as gm  # noqa: E402
import s33_pilot as s33  # noqa: E402

OUT = REPO / "diagnostics/multitemporal_s35"
BINS = 15


def collect(out: Path, u, tiles) -> tuple[np.ndarray, np.ndarray]:
    """Per 100 m cell under a unit, at the unit's label year: (unit index, 17 probabilities uint8)."""
    idx, probs = [], []
    lon = u.geometry.representative_point().x.to_numpy()
    zone = np.clip(((lon + 180) // 6).astype(int) + 1, 1, 60)
    for z in np.unique(zone):
        sel = np.flatnonzero(zone == z)
        uz = u.iloc[sel].to_crs(gm.zone_crs(int(z)))
        b = uz.geometry.bounds
        for t in tiles[tiles.zone == z].itertuples():
            minx, miny, maxx, maxy = gm.tile_bounds(t.ix, t.iy)
            hit = np.flatnonzero((b.maxx.to_numpy() > minx) & (b.minx.to_numpy() < maxx)
                                 & (b.maxy.to_numpy() > miny) & (b.miny.to_numpy() < maxy))
            if not len(hit):
                continue
            years = uz.eval_year.to_numpy()[hit]
            for y in np.unique(years):
                hy = hit[years == y]
                with rasterio.open(out / "tiles" / t.tile / f"{t.tile}_{y}_raw_probs.tif") as src:
                    p, tr = src.read(), src.transform
                ids = rasterio.features.rasterize(((g, i + 1) for i, g in enumerate(uz.geometry.iloc[hy])),
                                                  out_shape=p.shape[1:], transform=tr, fill=0, dtype="int32")
                seen = np.zeros(len(hy), bool)
                rr, cc = np.nonzero(ids)
                k = ids[rr, cc] - 1
                seen[np.unique(k)] = True
                for j in np.flatnonzero(~seen):            # units under one cell: their centre cell
                    pt = uz.geometry.iloc[hy[j]].representative_point()
                    c, r = ~tr * (pt.x, pt.y)
                    r, c = int(r), int(c)
                    if 0 <= r < p.shape[1] and 0 <= c < p.shape[2]:
                        rr, cc, k = np.r_[rr, r], np.r_[cc, c], np.r_[k, j]
                idx.append(sel[hy[k]])
                probs.append(p[:, rr, cc].T)
        print(f"zone {z}: {len(sel)} units", flush=True)
    return np.concatenate(idx), np.concatenate(probs)


def calib(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """``p`` (n, 17) probabilities summing to 1, ``y`` 1-based labels, ``w`` weights."""
    conf, pred = p.max(1), p.argmax(1) + 1
    hit = (pred == y).astype(float)
    W = w.sum()
    b = np.minimum((conf * BINS).astype(int), BINS - 1)
    ece = 0.0
    for k in range(BINS):
        m = b == k
        if m.any():
            ece += w[m].sum() / W * abs(np.average(hit[m], weights=w[m]) - np.average(conf[m], weights=w[m]))
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y - 1] = 1
    return {"units": None, "ece": ece, "conf_minus_acc": np.average(conf - hit, weights=w),
            "mean_conf": np.average(conf, weights=w), "accuracy": np.average(hit, weights=w),
            "brier": np.average(((p - onehot) ** 2).sum(1), weights=w)}


def table(u, ix, P, by: str) -> pd.DataFrame:
    """Per group of ``by``: cell-level (unit-equal weights) and unit-level calibration."""
    n_cells = np.bincount(ix, minlength=len(u))
    w = 1.0 / np.maximum(n_cells[ix], 1)
    up = np.zeros((len(u), 17))
    np.add.at(up, ix, P)
    has = n_cells > 0
    up[has] /= up[has].sum(1, keepdims=True)
    rows = []
    keys = u[by].to_numpy()
    for key in [*sorted(pd.unique(keys[has])), "all"]:
        mu = has & ((keys == key) if key != "all" else True)
        mc = mu[ix]
        if mu.sum() < 30:
            continue
        rc = calib(P[mc], u.y.to_numpy()[ix[mc]], w[mc])
        ru = calib(up[mu], u.y.to_numpy()[mu], np.ones(mu.sum()))
        rows.append({by: key, "units": int(mu.sum()), "cells": int(mc.sum()),
                     **{f"cell_{k}": v for k, v in rc.items() if k != "units"},
                     **{f"unit_{k}": v for k, v in ru.items() if k != "units"}})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=gm.DEFAULT_OUT)
    args = ap.parse_args()
    tiles = gm.load_tiles(args.out)
    u = s33.units()
    aoi = pd.read_parquet(REPO / "data/global_split_design/aoi_table.parquet", columns=["aoi", "region"])
    u = u.merge(aoi, on="aoi", how="left")
    u["region"] = u.region.fillna("So2Sat (test A)")
    cache = args.out / "scoring" / "calibration_cells.npz"
    if cache.exists() and int(np.load(cache)["n"]) == len(u):
        z = np.load(cache)
        ix, P8 = z["ix"], z["p"]
    else:
        ix, P8 = collect(args.out, u, tiles)
        np.savez_compressed(cache, ix=ix, p=P8, n=len(u))
    ok = P8.sum(1) > 0                                   # nodata cells carry all-zero probabilities
    ix, P = ix[ok], P8[ok].astype(np.float64)
    P /= P.sum(1, keepdims=True)

    res = {}
    for test in ("A", "B"):
        m = (u.test == test).to_numpy()
        sub = u[m].reset_index(drop=True)
        remap = np.full(len(u), -1)
        remap[np.flatnonzero(m)] = np.arange(m.sum())
        keep = remap[ix] >= 0
        res[test] = (sub, remap[ix[keep]], P[keep])
    sb, ib, pb = res["B"]
    sa, ia, pa = res["A"]
    t_all = pd.concat([table(sa.assign(set="test A"), ia, pa, "set"), table(sb.assign(set="test B"), ib, pb, "set")])
    t_all = t_all[t_all.set != "all"]
    t_reg = table(sb, ib, pb, "region")
    t_year = table(sb, ib, pb, "eval_year")
    for name, df in (("calibration", t_all), ("calibration_by_region", t_reg), ("calibration_by_year", t_year)):
        df.to_csv(OUT / f"{name}.csv", index=False)

    def tab(df: pd.DataFrame, by: str) -> list[str]:
        L = [f"| {by} | units | cells | ECE (cells) | conf − acc (cells) | Brier (cells) | ECE (units) | "
             "conf − acc (units) | accuracy (units) |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {getattr(r, by)} | {r.units:,} | {r.cells:,} | {r.cell_ece:.3f} | {r.cell_conf_minus_acc:+.3f} | "
              f"{r.cell_brier:.3f} | {r.unit_ece:.3f} | {r.unit_conf_minus_acc:+.3f} | {r.unit_accuracy:.3f} |"
              for r in df.itertuples()]
        return L + [""]

    L = ["# Audit B2.7 — calibration of the released v1.0 probabilities", "",
         f"`src/diagnostics/s35_calibration.py` on `{args.out}`. Each 100 m cell under a held-out test unit, at "
         "the unit's label year, is one prediction (`_raw_probs.tif`, renormalised); each unit weighs the same. "
         f"ECE: {BINS} equal-width confidence bins. conf − acc > 0 means over-confident. Brier: sum over the 17 "
         "classes, lower is better. 'Units' columns use the unit's mean probability vector.", "",
         "## By test set", ""] + tab(t_all, "set") + ["## Test B by region", ""] + tab(t_reg, "region") + \
        ["## Test B by label year", ""] + tab(t_year, "eval_year")
    (OUT / "calibration.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
