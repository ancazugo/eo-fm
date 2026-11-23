"""PLAN-multitemporal GATE S3.3: does the released product score like the model?

Reads the pilot's tile rasters (``global_maps.py`` outputs under ``…/global/v1.0-pilot``) and
checks the pre-registered GATE S3.3 criteria:

1. **The product scores like the model.** Each test-B polygon (at its label year) and test-A
   patch (2018) takes the most frequent 100 m class under it in the smoothed series
   (``<tile>_lcz_2018-2025.tif``) and, separately, in the raw yearly map. The same units'
   crop-scored predictions of the R2 ensemble (``seg_runs/s14-r2-ens3``) are the reference:
   mean city kappa (cities with >= 10 units) on the units both score. Targets: test B within
   0.03 of the crop-scored value, test A within 0.02 of 0.675; the gap is also given by
   polygon size, since a 4 ha polygon is four 100 m cells.
2. **No bad year:** units S2.1 marks stable in both their label year and year y, kappa on the
   year-y map minus kappa on the label-year map, pooled per test set (>= -0.03).
3. Seams: S3.1.1 (`s31_zone_seams.py`), not repeated here.
4. **A clean run:** failed tile-years after three tries (< 1%), and done records whose
   outputs are missing (0).
5. **Drift check** per tile: the share of cells ever changing, and the share of changed cells
   whose first change falls in the single most common year. Tiles above 60% in one year (with
   >= 50 changed cells) or above 10% ever changing are listed for a look.

    python src/diagnostics/s33_pilot.py     # -> diagnostics/multitemporal_s33/report.md + csv
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO / "src/diagnostics")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import global_maps as gm  # noqa: E402
from utils.paths import DATA_DIR  # noqa: E402

MT = Path(DATA_DIR) / "output/lcz_multitemporal"
RUN = MT / "seg_runs/s14-r2-ens3"
FOOTPRINTS = gm.FOOTPRINTS
STABILITY = MT / "labels/stability_v2.parquet"
OUT = REPO / "diagnostics/multitemporal_s33"
YEARS = gm.YEARS
MIN_CITY = 10


def units() -> gpd.GeoDataFrame:
    """Test-A and test-B units the crop-scored model predicts, with their footprint and year."""
    fp = gpd.read_parquet(FOOTPRINTS)
    fp["fp_row"] = np.arange(len(fp))
    b = pd.read_parquet(RUN / "test_B_units.parquet", columns=["pid", "aoi", "y", "pred"])
    a = pd.read_parquet(RUN / "test_A_units.parquet", columns=["label_key", "aoi", "y", "pred"])
    tb = fp[fp.split == "test_B"].merge(b, on="pid", suffixes=("", "_u"))
    ta = fp[fp.split == "test_A"].merge(a, on="label_key", suffixes=("", "_u"))
    u = pd.concat([tb.assign(test="B"), ta.assign(test="A")], ignore_index=True)
    u["eval_year"] = u.year.clip(YEARS[0], YEARS[-1]).astype(int)
    u["area_ha"] = u.to_crs(gm.EQUAL_AREA).area / 1e4
    return gpd.GeoDataFrame(u[["fp_row", "test", "aoi", "y", "pred", "eval_year", "area_ha", "geometry"]],
                            geometry="geometry", crs=fp.crs)


def tile_histograms(out: Path, u: gpd.GeoDataFrame, tiles: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per unit and year, the 100 m class counts under it: smoothed (series) and raw maps.
    Returns two ``(n_units, T, 18)`` int arrays (class 0 = nodata, ignored)."""
    T = len(YEARS)
    hs = np.zeros((len(u), T, 18), np.int32)
    hr = np.zeros((len(u), T, 18), np.int32)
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
            d = out / "tiles" / t.tile
            f_series = d / f"{t.tile}_lcz_{YEARS[0]}-{YEARS[-1]}.tif"
            if not f_series.exists():
                continue
            with rasterio.open(f_series) as src:
                series, tr = src.read(), src.transform
            raw = np.stack([rasterio.open(d / f"{t.tile}_{y}_raw.tif").read(1) for y in YEARS])
            shape = series.shape[1:]
            # one id raster per unit set; small units (< 1 cell) fall back to their centre cell
            geoms = uz.geometry.iloc[hit]
            ids = rasterio.features.rasterize(((g, i + 1) for i, g in enumerate(geoms)), out_shape=shape,
                                              transform=tr, fill=0, dtype="int32")
            seen = np.zeros(len(hit), bool)
            rr, cc = np.nonzero(ids)
            k = ids[rr, cc] - 1
            seen[np.unique(k)] = True
            rows_u = sel[hit][k]
            for yi in range(T):
                np.add.at(hs, (rows_u, yi, series[yi, rr, cc]), 1)
                np.add.at(hr, (rows_u, yi, raw[yi, rr, cc]), 1)
            for j in np.flatnonzero(~seen):
                p = geoms.iloc[j].representative_point()
                c, r = ~tr * (p.x, p.y)
                r, c = int(math.floor(r)), int(math.floor(c))
                if 0 <= r < shape[0] and 0 <= c < shape[1]:
                    for yi in range(T):
                        hs[sel[hit[j]], yi, series[yi, r, c]] += 1
                        hr[sel[hit[j]], yi, raw[yi, r, c]] += 1
        print(f"zone {z}: {len(sel)} units", flush=True)
    return hs, hr


def mode(h: np.ndarray) -> np.ndarray:
    """Most frequent non-zero class per row of ``(..., 18)`` counts; 0 if none."""
    h = h.copy()
    h[..., 0] = 0
    return np.where(h.sum(-1) > 0, h.argmax(-1), 0)


def city_kappa(df: pd.DataFrame, col: str) -> float:
    ks = [cohen_kappa_score(g.y, g[col]) for _, g in df.groupby("aoi") if len(g) >= MIN_CITY and g.y.nunique() > 1]
    return float(np.mean(ks)) if ks else np.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=gm.DEFAULT_OUT.parent / "v1.0-pilot")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tiles = gm.load_tiles(args.out)
    man = gm.read_manifest(args.out)
    u = units()
    hs, hr = tile_histograms(args.out, u, tiles)
    ys = mode(hs)                                               # (n, T) smoothed class per year
    yr = mode(hr)
    ey = u.eval_year.to_numpy() - YEARS[0]
    u["series"] = ys[np.arange(len(u)), ey]
    u["raw"] = yr[np.arange(len(u)), ey]
    u.drop(columns="geometry").to_parquet(OUT / "units.parquet")
    L = ["# GATE S3.3 — the pilot product", "",
         f"`src/diagnostics/s33_pilot.py` on `{args.out}`. Units: the test-A/B units the crop-scored R2 "
         "ensemble predicts (`s14-r2-ens3`); a unit's product class is the most frequent 100 m class under it "
         "at its label year.", ""]

    # 1. product vs model
    rows = []
    for test, target in (("B", None), ("A", 0.675)):
        g = u[(u.test == test) & (u.series > 0)]
        rec = {"test": test, "units": len(g), "of": int((u.test == test).sum()),
               "model": city_kappa(g, "pred"), "series": city_kappa(g, "series"), "raw": city_kappa(g, "raw"),
               "pooled_model": cohen_kappa_score(g.y, g.pred), "pooled_series": cohen_kappa_score(g.y, g.series)}
        rec["gap"] = rec["series"] - rec["model"]
        rec["target"] = "within 0.03 of the model" if test == "B" else "within 0.02 of 0.675"
        rec["pass"] = abs(rec["gap"]) <= 0.03 if test == "B" else abs(rec["series"] - 0.675) <= 0.02
        rows.append(rec)
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "product_vs_model.csv", index=False)
    L += ["## 1. The product scores like the model (mean city κ, same units)", "",
          "| test | units scored | model (crop) | product, smoothed | product, raw | gap (smoothed − model) | target | pass |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.test} | {r.units:,} / {r.of:,} | {r.model:.3f} | {r.series:.3f} | {r.raw:.3f} | {r.gap:+.3f} | "
          f"{r.target} | {'yes' if r['pass'] else '**no**'} |" for _, r in t1.iterrows()]
    bins = [0, 4, 10, 25, 100, np.inf]
    labels = ["< 4 ha", "4–10 ha", "10–25 ha", "25–100 ha", "> 100 ha"]
    gb = u[(u.test == "B") & (u.series > 0)].assign(size=lambda d: pd.cut(d.area_ha, bins, labels=labels))
    L += ["", "Test B by polygon size (pooled κ):", "", "| size | units | model | product | gap |", "|---|---|---|---|---|"]
    for s, g in gb.groupby("size", observed=True):
        if len(g) >= 30:
            km, kp = cohen_kappa_score(g.y, g.pred), cohen_kappa_score(g.y, g.series)
            L.append(f"| {s} | {len(g):,} | {km:.3f} | {kp:.3f} | {kp - km:+.3f} |")

    # 2. paired per-year check on S2.1-stable units
    st = pd.read_parquet(STABILITY, columns=["fp_row", "valid_years"]).drop_duplicates("fp_row").set_index("fp_row")
    vy = st.valid_years.reindex(u.fp_row).fillna(0).astype(int).to_numpy()
    rows = []
    for test in ("A", "B"):
        for yi, y in enumerate(YEARS):
            ok = (u.test.to_numpy() == test) & (((vy >> (y - 2017)) & 1) == 1) & \
                 (((vy >> (u.eval_year.to_numpy() - 2017)) & 1) == 1) & (ys[:, yi] > 0) & (u.series.to_numpy() > 0)
            if ok.sum() < 30:
                continue
            k_y = cohen_kappa_score(u.y.to_numpy()[ok], ys[ok, yi])
            k_l = cohen_kappa_score(u.y.to_numpy()[ok], u.series.to_numpy()[ok])
            rows.append({"test": test, "year": y, "n": int(ok.sum()), "delta": k_y - k_l})
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "paired.csv", index=False)
    worst = t2.delta.min() if len(t2) else np.nan
    L += ["", "## 2. No bad year (paired, S2.1-stable units)", "",
          f"Worst Δκ = {worst:+.3f} (target ≥ −0.03: {'pass' if worst >= -0.03 else '**fail**'}).", "",
          t2.pivot_table(index="test", columns="year", values="delta").round(3).to_markdown() if len(t2) else "", ""]

    # 4. run health
    total = len(tiles) * len(YEARS)
    done = man[man.status == "done"] if len(man) else man
    failed = man[man.status == "failed"] if len(man) else man
    missing = sum(not (args.out / "tiles" / r.tile / f"{r.tile}_{r.year}_raw_probs.tif").exists()
                  for r in done.itertuples())
    L += ["## 4. Run health", "",
          f"{len(done):,} / {total:,} tile-years done, {len(failed)} failed after retries "
          f"({len(failed) / max(total, 1):.2%}; target < 1%), {missing} done without outputs (target 0).", ""]
    if len(done) and "seconds" in done:
        L += [f"Throughput: {done.seconds.sum() / 3600:,.1f} h of compute for {len(done):,} tile-years "
              f"(median {done.seconds.median():.0f} s per tile-year).", ""]

    # 5. drift check per tile
    rows = []
    for t in tiles.itertuples():
        f = args.out / "tiles" / t.tile / f"{t.tile}_change.tif"
        if not f.exists():
            continue
        with rasterio.open(f) as d:
            n_ch, first, y0 = d.read(1), d.read(2), d.read(3)
        mapped = y0 > 0
        ch = (n_ch > 0) & mapped
        if not mapped.any():
            continue
        yrs = first[ch]
        top = np.bincount(yrs).max() / ch.sum() if ch.any() else 0.0
        rows.append({"tile": t.tile, "region": t.region, "cells": int(mapped.sum()), "changed": int(ch.sum()),
                     "ever_changing": float(ch.sum() / mapped.sum()), "one_year_share": float(top),
                     "top_year": int(2000 + np.bincount(yrs).argmax()) if ch.any() else 0})
    t5 = pd.DataFrame(rows)
    t5.to_csv(OUT / "drift_tiles.csv", index=False)
    if len(t5):
        flag = t5[((t5.one_year_share > 0.6) & (t5.changed >= 50)) | (t5.ever_changing > 0.10)]
        L += ["## 5. Drift check (per tile)", "",
              f"{len(t5)} tiles smoothed; median cells ever changing {t5.ever_changing.median():.2%}. "
              f"Flagged (> 60% of change in one year with >= 50 changed cells, or > 10% ever changing): {len(flag)}.", ""]
        if len(flag):
            L += [flag.sort_values("changed", ascending=False).head(30).to_markdown(index=False, floatfmt=".3f"), ""]
    (OUT / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
