"""S2.2: embedding drift on OSM-stable sites, and the model's flip rate (PLAN-multitemporal S2.2).

Stable sites are label units whose S2.1 rule (R1/R2/R3, ``labels/stability.parquet``)
makes them valid in every year 2018-2025, with every year's window on disk (stage-1
windows at the source year, ``windows_extend.parquet`` for the rest). 2018 is the
reference year: it is the first year the windows hold (2017 is gappy in this product).
All windows sit on one zone lattice, so the same pixels are read in every year.

Writes into ``diagnostics/multitemporal_s22/``:

* ``drift.csv`` -- per region x year against 2018: median cosine / L2 distance of the
  same pixel, median L2 norm, mean per-channel shift (|mean_y - mean_2018| / mean
  norm) and matched-channel r;
* ``flips.csv`` -- the stage-1 map model (R2 seed ensemble) on a 96 px crop per
  unit-year: the unit's majority class per year, the flip rate per consecutive year
  pair and the accuracy against the label, for each mitigation;
* ``report.md``.

Mitigations (fitted on the stable pixels of half the AOIs, scored on the other half):
``norm`` maps each year's channel mean/sd onto 2018's; ``affine`` regresses the 2018
embedding of a pixel on its year-y embedding (129 x 128 least squares, ridge).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
from loguru import logger
from rasterio.features import geometry_mask

SRC = Path(__file__).resolve().parents[1]
REPO = SRC.parent
for p in (str(SRC), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datasets.label_windows import Window, dequantise, open_window, zone_epsg  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
WROOT = DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows"
STABILITY = DATA_DIR / "output/lcz_multitemporal/labels/stability.parquet"
RUNS = DATA_DIR / "output/lcz_multitemporal/seg_runs"
SEEDS = [RUNS / f"s13b-r2-unet-small-s{s}" for s in range(3)]
OUT = REPO / "diagnostics/multitemporal_s22"
YEARS = list(range(2018, 2026))
REF = 2018
CROP = 96


def stable_units(n_per_region: int, seed: int, splits: list[str] | None = None) -> pd.DataFrame:
    """Stable units valid 2018-2025 with a window for every year; one row per unit-year."""
    st = pd.read_parquet(STABILITY)
    full = sum(1 << (y - 2017) for y in YEARS)
    st = st[st.rule.isin(["R1", "R2", "R3"]) & ((st.valid_years & full) == full)]
    if splits:
        st = st[st.split.isin(splits)]
    fp = gpd.read_parquet(WROOT / "footprints.parquet", columns=["window_id", "geometry"])
    ext = pd.read_parquet(WROOT / "footprints_extend.parquet", columns=["fp_row", "year", "window_id"])
    rows = [st[["fp_row", "label_year"]].assign(year=st.label_year,
                                                window_id=fp.window_id.to_numpy()[st.fp_row])]
    rows.append(ext[ext.fp_row.isin(st.fp_row)][["fp_row", "year", "window_id"]])
    uy = pd.concat(rows).drop_duplicates(["fp_row", "year"])[["fp_row", "year", "window_id"]]
    uy = uy[uy.year.isin(YEARS)]
    win = pd.concat([pd.read_parquet(WROOT / "windows.parquet"), pd.read_parquet(WROOT / "windows_extend.parquet")])
    win = win.drop_duplicates(["window_id", "year"]).set_index(["window_id", "year"])
    done = np.array([Window.from_row({**win.loc[(w, y)].to_dict(), "window_id": w, "year": y}).is_complete(WROOT)
                     if (w, y) in win.index else False for w, y in zip(uy.window_id, uy.year)])
    uy = uy[done]
    complete = uy.groupby("fp_row").year.nunique() == len(YEARS)
    st = st[st.fp_row.isin(complete.index[complete])]
    aoi = pd.read_parquet(REPO / "data/global_split_design/aoi_table.parquet", columns=["aoi", "region"])
    st = st.merge(aoi, on="aoi", how="left").fillna({"region": "unknown"})
    st = st.sample(frac=1.0, random_state=seed).groupby("region").head(n_per_region)
    st["geometry"] = fp.geometry.to_numpy()[st.fp_row]
    st["fold"] = [int(hashlib.md5(a.encode()).hexdigest(), 16) % 2 for a in st.aoi]   # 0 fit, 1 held out
    logger.info(f"{len(st):,} stable units with all {len(YEARS)} years: "
                + ", ".join(f"{r} {n}" for r, n in st.region.value_counts().items()))
    return st, uy[uy.fp_row.isin(st.fp_row)], win


def read_unit(unit, uy_unit: pd.DataFrame, win: pd.DataFrame, n_px: int, rng) -> dict:
    """Per year: the dequantised ``(C, CROP, CROP)`` crop around the unit and the unit's
    sampled pixel positions inside it (the same lattice pixels every year)."""
    w0 = uy_unit.iloc[0]
    w = Window.from_row({**win.loc[(w0.window_id, w0.year)].to_dict(), "window_id": w0.window_id, "year": w0.year})
    geom = gpd.GeoSeries([unit.geometry], crs=4326).to_crs(zone_epsg(w.zone)).iloc[0]
    t = w.transform                         # window lattice -> lattice row/col via the window offsets
    c_x, c_y = geom.representative_point().coords[0]
    cc = int((c_x - t.c) / t.a) + w.col0
    cr = int((c_y - t.f) / t.e) + w.row0
    r0, c0 = cr - CROP // 2, cc - CROP // 2
    from rasterio.transform import Affine
    crop_t = Affine(t.a, 0, t.c + (c0 - w.col0) * t.a, 0, t.e, t.f + (r0 - w.row0) * t.e)
    inside = ~geometry_mask([geom], (CROP, CROP), crop_t, all_touched=False)
    inner = np.zeros_like(inside)
    inner[16:-16, 16:-16] = True
    rr, cc_ = np.nonzero(inside & inner)
    if len(rr) == 0:
        return {}
    k = rng.choice(len(rr), min(n_px, len(rr)), replace=False)
    pix = (rr[k], cc_[k])
    out = {"pix": pix}
    for r in uy_unit.itertuples():
        wy = Window.from_row({**win.loc[(r.window_id, r.year)].to_dict(), "window_id": r.window_id, "year": r.year})
        emb, sc = open_window(wy, WROOT)
        x = np.full((emb.shape[2], CROP, CROP), np.nan, np.float32)
        a0, b0 = r0 - wy.row0, c0 - wy.col0
        ya, yb = max(0, a0), min(wy.height, a0 + CROP)
        xa, xb = max(0, b0), min(wy.width, b0 + CROP)
        if yb > ya and xb > xa:
            x[:, ya - a0:yb - a0, xa - b0:xb - b0] = dequantise(emb[ya:yb, xa:xb], sc[ya:yb, xa:xb])
        out[r.year] = x
    return out


def fit_mitigations(px: dict, units: pd.DataFrame, ridge: float = 1e-2) -> dict:
    """Per year y != REF: channel stats (``norm``) and a ridge affine map onto REF (``affine``),
    from the sampled pixels of fold-0 units, finite in both years."""
    fit = units.fp_row[units.fold == 0]
    ref = np.concatenate([px[u][REF] for u in fit if u in px])
    out = {"norm": {}, "affine": {}}
    mu_r, sd_r = np.nanmean(ref, 0), np.nanstd(ref, 0) + 1e-6
    for y in YEARS:
        if y == REF:
            continue
        xy = np.concatenate([px[u][y] for u in fit if u in px])
        ok = np.isfinite(xy).all(1) & np.isfinite(ref).all(1)
        mu_y, sd_y = xy[ok].mean(0), xy[ok].std(0) + 1e-6
        out["norm"][y] = (mu_y, sd_y, mu_r, sd_r)
        a = np.c_[xy[ok], np.ones(ok.sum())]
        w = np.linalg.solve(a.T @ a + ridge * len(a) * np.eye(a.shape[1]), a.T @ ref[ok])
        out["affine"][y] = w
    return out


def apply(x: np.ndarray, y: int, how: str, mit: dict) -> np.ndarray:
    """Map a ``(C, H, W)`` year-y crop with mitigation ``how`` (NaN stays NaN)."""
    if how == "none" or y == REF:
        return x
    c = x.reshape(x.shape[0], -1).T
    if how == "norm":
        mu_y, sd_y, mu_r, sd_r = mit["norm"][y]
        c = (c - mu_y) / sd_y * sd_r + mu_r
    else:
        c = np.c_[c, np.ones(len(c))] @ mit["affine"][y]
    return c.T.reshape(x.shape).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-region", type=int, default=400)
    ap.add_argument("--px", type=int, default=32, help="pixels sampled per unit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--runs", type=Path, nargs="+", default=SEEDS, help="seed runs scored as one ensemble")
    ap.add_argument("--splits", nargs="*", default=None,
                    help="only units of these splits (val test_B test_A: never trained on in other years)")
    ap.add_argument("--mitigations", nargs="+", default=["none", "norm", "affine"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    units, uy, win = stable_units(args.per_region, args.seed, args.splits)
    crops, px = {}, {}
    for i, u in enumerate(units.itertuples()):
        d = read_unit(u, uy[uy.fp_row == u.fp_row], win, args.px, rng)
        if not d:
            continue
        pix = d.pop("pix")
        crops[u.fp_row] = (d, pix)
        px[u.fp_row] = {y: d[y][:, pix[0], pix[1]].T for y in YEARS}
        if (i + 1) % 500 == 0:
            logger.info(f"  read {i + 1:,} / {len(units):,} units")
    units = units[units.fp_row.isin(px)]

    # ── embedding drift against REF ──────────────────────────────────────────
    rows = []
    for region, g in [*units.groupby("region"), ("all", units)]:
        ref = np.concatenate([px[u][REF] for u in g.fp_row])
        for y in YEARS:
            xy = np.concatenate([px[u][y] for u in g.fp_row])
            ok = np.isfinite(xy).all(1) & np.isfinite(ref).all(1)
            a, b = xy[ok], ref[ok]
            na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            cos = 1 - (a * b).sum(1) / np.maximum(na * nb, 1e-9)
            r = [np.corrcoef(a[:, c], b[:, c])[0, 1] for c in range(a.shape[1])]
            rows.append({"region": region, "year": y, "units": len(g), "px": int(ok.sum()),
                         "cos_dist_med": np.median(cos), "l2_med": np.median(np.linalg.norm(a - b, axis=1)),
                         "norm_med": np.median(na),
                         "channel_shift": np.linalg.norm(a.mean(0) - b.mean(0)) / nb.mean(),
                         "channel_r": float(np.nanmean(r))})
    drift = pd.DataFrame(rows)
    drift.to_csv(args.out / "drift.csv", index=False)

    # ── model: majority class per unit-year, flips, accuracy, per mitigation ──
    from training.multisource import load_seed_ensemble

    model, _ = load_seed_ensemble(args.runs)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    mit = fit_mitigations(px, units)
    keys = list(units.fp_row)
    preds = []
    for how in args.mitigations:
        for y in YEARS:
            for s in range(0, len(keys), args.batch):
                ks = keys[s:s + args.batch]
                xb = np.stack([apply(crops[k][0][y], y, how, mit) for k in ks])
                with torch.no_grad():
                    p = model(torch.from_numpy(xb).to(dev)).argmax(1).cpu().numpy() + 1
                for j, k in enumerate(ks):
                    rr, cc = crops[k][1]
                    v = p[j][rr, cc]
                    v = v[np.isfinite(xb[j][0][rr, cc])]
                    preds.append({"how": how, "fp_row": k, "year": y,
                                  "pred": int(np.bincount(v).argmax()) if len(v) else 0})
        logger.info(f"  predicted all years with mitigation '{how}'")
    pr = pd.DataFrame(preds).merge(units[["fp_row", "cls", "region", "fold", "rule"]], on="fp_row")
    pr.to_parquet(args.out / "unit_year_preds.parquet", index=False)
    pr = pr[pr.pred > 0]
    wide = pr.pivot_table(index=["how", "fp_row"], columns="year", values="pred")
    flips = []
    for how, g in wide.groupby(level="how"):
        meta = units.set_index("fp_row").loc[g.index.get_level_values("fp_row")]
        for y0, y1 in zip(YEARS[:-1], YEARS[1:]):
            ok = g[y0].notna() & g[y1].notna()
            for fold in (0, 1):
                m = ok.to_numpy() & (meta.fold.to_numpy() == fold)
                flips.append({"how": how, "fold": "fit" if fold == 0 else "held_out", "pair": f"{y0}-{y1}",
                              "units": int(m.sum()),
                              "flip_rate": float((g[y0].to_numpy()[m] != g[y1].to_numpy()[m]).mean())})
    flips = pd.DataFrame(flips)
    flips.to_csv(args.out / "flips.csv", index=False)
    acc = pr.assign(ok=pr.pred == pr.cls).pivot_table(index=["how", "fold"], columns="year", values="ok")
    acc_reg = (pr[pr.how == "none"].assign(ok=pr.pred == pr.cls)
               .pivot_table(index="region", columns="year", values="ok"))
    any_flip = (wide.nunique(axis=1) > 1).groupby(level="how").mean()

    ftab = flips.pivot_table(index=["how", "fold"], columns="pair", values="flip_rate")
    lines = ["# S2.2 — embedding drift and flip rate on OSM-stable sites", "",
             f"{len(units):,} stable units (S2.1 R1/R2/R3, valid 2018–2025, every year on disk), up to "
             f"{args.per_region} per region, {args.px} px each; reference year {REF}. "
             f"Mitigations fitted on the AOIs of fold `fit`, scored on `held_out` (AOI-hashed halves).", "",
             "## Embedding drift against 2018 (all regions)", "",
             drift[drift.region == "all"].set_index("year").drop(columns="region").to_markdown(floatfmt=".3f"), "",
             "Cosine distance to 2018 by region:", "",
             drift.pivot_table(index="region", columns="year", values="cos_dist_med").to_markdown(floatfmt=".3f"), "",
             "## Flip rate of the stage-1 model (majority class per unit, consecutive years)", "",
             ftab.to_markdown(floatfmt=".3f"), "",
             "Units with any class change across 2018–2025: "
             + ", ".join(f"{h} {v:.3f}" for h, v in any_flip.items()), "",
             "## Accuracy against the label, per year", "", acc.to_markdown(floatfmt=".3f"), "",
             "No mitigation, by region:", "", acc_reg.to_markdown(floatfmt=".3f"), ""]
    (args.out / "report.md").write_text("\n".join(lines))
    print(f"wrote {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
