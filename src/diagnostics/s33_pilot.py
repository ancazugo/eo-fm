"""PLAN-multitemporal GATE S3.3: does the released product score like the model?

Reads the pilot's tile rasters (``global_maps.py`` outputs under ``…/global/v1.0-pilot``) and
checks the pre-registered GATE S3.3 criteria:

1. **The product scores like the model.** Each test-B polygon (at its label year) and test-A
   patch (2018) takes the most frequent 100 m class under it in the smoothed series
   (``<tile>_lcz_2018-2025.tif``) and, separately, in the raw yearly map. The same units'
   crop-scored predictions of the R2 ensemble (``seg_runs/s14-r2-ens3``) are the reference:
   mean city kappa (cities with >= 10 units) on the units both score. Targets: test B within
   0.03 of the crop-scored value, test A **pooled** kappa within 0.02 of 0.675 (the S1.4 test-A
   number is pooled, not a mean over cities); the gap is also given by polygon size, since a
   4 ha polygon is four 100 m cells.
2. **No bad year:** units S2.1 marks stable in both their label year and year y, kappa on the
   year-y map minus kappa on the label-year map, pooled per test set (>= -0.03). Scored on the
   smoothed series (the product) and on the raw yearly maps (the smoothing pins a stable unit
   to one class, so the smoothed check alone is close to vacuous).
3. **Seams on the real maps:** the S3.1.1 test on the pilot tiles, mosaicked as a user would:
   per seam city, the 2024 raw tiles of both zones are put on the western zone's 100 m grid
   (nearest cell; the western side is its own grid, unchanged) and ``s31_zone_seams.crossings``
   compares the boundary meridian with the 20 control meridians. Pass: the boundary is at or
   below the controls' p90 for both the probability jump and the class change on >= 5 cities.
   (Reading the two cells of a boundary pair straight from two different grids, with the
   controls from one, is NOT a fair test: on the seamless single-grid S3.1.1 blend maps that
   alone raises the jump 1.2-1.5x.)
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
from functools import lru_cache
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from pyproj import Transformer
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
SEAM_CITIES = REPO / "diagnostics/multitemporal_s31/seam_cities.tsv"
SEAM_YEAR = 2024
SEAM_OFFSETS = [round(k * 0.02, 2) for k in range(-10, 11) if k != 0]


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


@lru_cache(maxsize=64)
def _tile_year(out: Path, tile: str, year: int):
    """(class, probs, transform) of one tile-year's raw map, or None if absent."""
    f = out / "tiles" / tile / f"{tile}_{year}_raw.tif"
    if not f.exists():
        return None
    with rasterio.open(f) as d:
        cls, tr = d.read(1), d.transform
    with rasterio.open(out / "tiles" / tile / f"{tile}_{year}_raw_probs.tif") as d:
        probs = d.read()
    return cls, probs, tr


def sample_cells(out: Path, lon: np.ndarray, lat: np.ndarray, year: int) -> tuple[np.ndarray, np.ndarray]:
    """Class ``(n,)`` and probabilities ``(n, 17)`` at each point, read from the tile of the
    point's own UTM zone (class 0 where nothing is mapped)."""
    n = len(lon)
    cls = np.zeros(n, np.uint8)
    probs = np.zeros((n, 17), np.float32)
    zone = np.clip(((lon + 180) // 6).astype(int) + 1, 1, 60)
    for z in np.unique(zone):
        sel = np.flatnonzero(zone == z)
        x, y = Transformer.from_crs("EPSG:4326", gm.zone_crs(int(z)), always_xy=True).transform(lon[sel], lat[sel])
        ix = np.floor(x / gm.TILE_M).astype(int)
        iy = np.floor(y / gm.TILE_M).astype(int) + 1
        for a, b in set(zip(ix.tolist(), iy.tolist())):
            got = _tile_year(out, gm.tile_id(int(z), a, b), year)
            if got is None:
                continue
            c, p, tr = got
            m = (ix == a) & (iy == b)
            col, row = ~tr * (x[m], y[m])
            row, col = np.floor(row).astype(int), np.floor(col).astype(int)
            ok = (row >= 0) & (row < c.shape[0]) & (col >= 0) & (col < c.shape[1])
            idx = sel[m][ok]
            cls[idx] = c[row[ok], col[ok]]
            probs[idx] = p[:, row[ok], col[ok]].T.astype(np.float32) / 255.0
    return cls, probs


def mosaic_west(out: Path, bbox: tuple[float, float, float, float], boundary: float, year: int):
    """Both zones' tiles over ``bbox`` on the western zone's 100 m grid (nearest cell).
    Returns ``(probs (17, H, W) float, class (H, W), transform, crs)``."""
    from rasterio.transform import from_origin

    zone = int((boundary - 1e-6 + 180) // 6) + 1
    crs = gm.zone_crs(zone)
    x0, y0, x1, y1 = bbox
    xs, ys = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    c0, c1 = math.floor(min(xs) / gm.CELL_M), math.ceil(max(xs) / gm.CELL_M)
    r1, r0 = math.floor(min(ys) / gm.CELL_M), math.ceil(max(ys) / gm.CELL_M)
    tr = from_origin(c0 * gm.CELL_M, r0 * gm.CELL_M, gm.CELL_M, gm.CELL_M)
    h, w = r0 - r1, c1 - c0
    cc, rr = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x, y = tr * (cc.ravel(), rr.ravel())
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    cls, probs = sample_cells(out, np.asarray(lon), np.asarray(lat), year)
    return probs.T.reshape(17, h, w), cls.reshape(h, w), tr, crs


def seam_check(out: Path) -> pd.DataFrame:
    """S3.1.1 on the pilot tiles: per city, boundary vs control lines (see the module doc)."""
    from s31_zone_seams import crossings

    cities = pd.read_csv(SEAM_CITIES, sep="\t", header=None, names=["name", "bbox", "boundary"])
    summ = []
    for c in cities.itertuples():
        bbox = tuple(map(float, c.bbox.split(",")))
        probs, cls, tr, crs = mosaic_west(out, bbox, float(c.boundary), SEAM_YEAR)
        lines = []
        for off in [0.0] + SEAM_OFFSETS:
            tv, ch = crossings(probs, cls, tr, crs, float(c.boundary) + off)
            if len(tv) >= 30:
                lines.append({"offset": off, "rows": len(tv), "tv": float(tv.mean()), "change": float(ch.mean())})
        df = pd.DataFrame(lines)
        if df.empty or (df.offset == 0).sum() == 0 or (df.offset != 0).sum() < 5:
            summ.append({"city": c.name, "rows": 0})
            continue
        b, ctl = df[df.offset == 0].iloc[0], df[df.offset != 0]
        rec = {"city": c.name, "rows": int(b.rows)}
        for m in ("tv", "change"):
            med, hi = np.percentile(ctl[m], [50, 90])
            rec |= {f"{m}_boundary": b[m], f"{m}_ctl_med": med, f"{m}_ctl_p90": hi,
                    f"{m}_ratio": b[m] / med if med > 0 else np.nan, f"{m}_inside": bool(b[m] <= hi)}
        summ.append(rec)
    return pd.DataFrame(summ)


def drift_figure(out: Path, flag: pd.DataFrame, tiles: pd.DataFrame) -> None:
    """First year of change per cell for the flagged tiles, cropped to their mapped cells."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    yrs = list(range(YEARS[1], YEARS[-1] + 1))
    cmap = ListedColormap(plt.get_cmap("viridis", len(yrs))(np.arange(len(yrs))))
    norm = BoundaryNorm(np.arange(yrs[0] - 0.5, yrs[-1] + 1), len(yrs))
    n = len(flag)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax, r in zip(axes.flat, flag.itertuples()):
        with rasterio.open(out / "tiles" / r.tile / f"{r.tile}_change.tif") as d:
            n_ch, first, y0 = d.read(1), d.read(2), d.read(3)
        mapped = y0 > 0
        rr, cc = np.nonzero(mapped)
        sl = np.s_[rr.min():rr.max() + 1, cc.min():cc.max() + 1]
        ax.imshow(np.where(mapped[sl], 0.85, 1.0), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        yr = np.where((n_ch[sl] > 0) & mapped[sl], 2000 + first[sl].astype(int), np.nan)
        im = ax.imshow(yr, cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(f"{r.tile} ({r.region})\n{r.changed} changed, {r.one_year_share:.0%} in {r.top_year}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, ticks=yrs, label="first year of change")
    fig.savefig(OUT / "drift_tiles.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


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
    cache = OUT / "histograms.npz"
    if cache.exists() and np.load(cache)["n"] == len(u):
        z = np.load(cache)
        hs, hr = z["hs"], z["hr"]
    else:
        hs, hr = tile_histograms(args.out, u, tiles)
        np.savez_compressed(cache, hs=hs, hr=hr, n=len(u))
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
        rec["target"] = "mean city κ within 0.03 of the model" if test == "B" else "pooled κ within 0.02 of 0.675"
        rec["pass"] = (abs(rec["gap"]) <= 0.03 if test == "B"
                       else abs(rec["pooled_series"] - target) <= 0.02)
        rows.append(rec)
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "product_vs_model.csv", index=False)
    L += ["## 1. The product scores like the model (mean city κ, same units)", "",
          "| test | units scored | model (crop) | product, smoothed | product, raw | gap (smoothed − model) | "
          "pooled κ: model → product | target | pass |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.test} | {r.units:,} / {r.of:,} | {r.model:.3f} | {r.series:.3f} | {r.raw:.3f} | {r.gap:+.3f} | "
          f"{r.pooled_model:.3f} → {r.pooled_series:.3f} | {r.target} | {'yes' if r['pass'] else '**no**'} |"
          for _, r in t1.iterrows()]
    L += ["", "The test-A target (0.675) is the S1.4 pooled κ of the ensemble; on these units the crop-scored "
          f"model pools to {t1.pooled_model.iloc[1]:.3f}."]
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
    for maps, yy, lab in (("smoothed", ys, u.series.to_numpy()), ("raw", yr, u.raw.to_numpy())):
        for test in ("A", "B"):
            for yi, y in enumerate(YEARS):
                ok = (u.test.to_numpy() == test) & (((vy >> (y - 2017)) & 1) == 1) & \
                     (((vy >> (u.eval_year.to_numpy() - 2017)) & 1) == 1) & (yy[:, yi] > 0) & (lab > 0)
                if ok.sum() < 30:
                    continue
                k_y = cohen_kappa_score(u.y.to_numpy()[ok], yy[ok, yi])
                k_l = cohen_kappa_score(u.y.to_numpy()[ok], lab[ok])
                rows.append({"maps": maps, "test": test, "year": y, "n": int(ok.sum()), "delta": k_y - k_l,
                             "differ": float((yy[ok, yi] != lab[ok]).mean())})
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "paired.csv", index=False)
    L += ["", "## 2. No bad year (paired, S2.1-stable units)", "",
          "κ on the year-y map minus κ on the label-year map, on units stable in both years. The smoothed "
          "series is the product and carries the criterion; the raw maps show what the smoothing absorbed.", ""]
    for maps in ("smoothed", "raw"):
        g = t2[t2["maps"] == maps]
        if not len(g):
            continue
        worst = g.delta.min()
        crit = f" (target ≥ −0.03: {'pass' if worst >= -0.03 else '**fail**'})" if maps == "smoothed" else ""
        L += [f"**{maps}** — worst Δκ = {worst:+.3f}{crit}; units whose class differs from the label year: "
              f"median {g.differ.median():.1%}, max {g.differ.max():.1%}.", "",
              g.pivot_table(index="test", columns="year", values="delta").round(3).to_markdown(), ""]

    # 3. seams on the real maps
    t3 = seam_check(args.out)
    t3.to_csv(OUT / "seams_pilot.csv", index=False)
    sc = t3[t3.rows > 0]
    n_ok = int((sc.tv_inside & sc.change_inside).sum()) if len(sc) else 0
    L += ["## 3. Seams on the pilot tiles (S3.1.1, 2024 raw maps mosaicked on the western zone's grid)", "",
          f"Boundary at or below the controls' p90 on both measures: **{n_ok} of {len(sc)} cities "
          f"({'pass' if n_ok >= 5 else '**fail**'}; target ≥ 5)**. Ratio = boundary / control median.", "",
          "| city | rows | probability jump (ratio) | inside | class change (ratio) | inside |", "|---|---|---|---|---|---|"]
    for r in sc.itertuples():
        L.append(f"| {r.city} | {r.rows} | {r.tv_boundary:.3f} ({r.tv_ratio:.2f}) | {'yes' if r.tv_inside else '**no**'} | "
                 f"{r.change_boundary:.3f} ({r.change_ratio:.2f}) | {'yes' if r.change_inside else '**no**'} |")
    missing = t3[t3.rows == 0].city.tolist()
    if missing:
        L += ["", f"Not in the pilot tiles: {', '.join(missing)}."]
    L += [""]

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
            drift_figure(args.out, flag.sort_values("changed", ascending=False).head(12), tiles)
            L += ["Quick look at the 12 largest: `drift_tiles.png` (first year of change per 100 m cell, "
                  "mapped cells grey).", ""]
    (OUT / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
