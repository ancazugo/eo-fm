"""PLAN-multitemporal S3.5 items 1-2: how accurate is the released v1.0 product?

Scores the frozen v1.0 rasters (``global_maps.py`` outputs under ``.../global/v1.0``), not the
model: each test unit takes the most frequent 100 m class under it in the smoothed series
(``<tile>_lcz_2018-2025.tif``) at its label year, as in GATE S3.3 (``s33_pilot.py``, whose unit
list and histogram code are reused). The raw yearly maps and the crop-scored R2 ensemble
(``seg_runs/s14-r2-ens3``) are given beside it for reference only.

1. **Accuracy at the label year.** Test A (So2Sat culture-10 patches, 2018) and test B (held-out
   WUDAPT polygons, 2018-2024): mean city kappa with a city-bootstrap 95% CI (cities with
   >= 10 units and more than one class; the rural sample counts as one group, as in S1.4 and
   S3.3), pooled kappa, OA, OA_w and kappa_w (Bechtel et al. 2020 similarity weights), OA_u and
   OA_bu (Demuzere et al. 2022), macro-F1, quantity and allocation disagreement (Pontius &
   Millones 2011), and per-class user's and producer's accuracy. Test B is also split by region,
   Koppen main group and label-year bin, with built-versus-natural accuracy (built = LCZ 1-10).
   Audit item B2.6: test B is also scored **leak-free**, without the four So2Sat training
   cities that sit in test B and without units within 20 km of any So2Sat training patch.
2. **Series checks** (S2.5 style, every test AOI): on units S2.1 marks stable in both their
   label year and year y, kappa on the year-y map minus kappa on the label-year map, and the
   share whose class differs (the flip rate). Audit B2.1/B2.2: the label year itself is left out
   (it is a self-comparison), and test A is also given on all units, not only stable ones.

Training units are never scored. No pre-registered threshold applies here (S3.5 reports; the
gates were S3.3 and earlier).

    python src/diagnostics/s35_scoring.py      # -> diagnostics/multitemporal_s35/report.md + csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO / "src/diagnostics")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import global_maps as gm  # noqa: E402
import s33_pilot as s33  # noqa: E402
from training.lcz_metrics import kappa_weighted, load_similarity_matrix, oa_built_natural, oa_urban, oa_weighted  # noqa: E402

OUT = REPO / "diagnostics/multitemporal_s35"
YEARS = gm.YEARS
MIN_CITY = 10
# So2Sat training cities whose WUDAPT polygons were put in test B (audit 2026-11-27, B2.6)
SO2SAT_TRAIN_IN_B = ["Buenos_Aires__30_207", "Caracas__30_12684", "Chicago__30_12453", "Philadelphia__30_12532"]
LEAK_KM = 20.0
YEAR_BINS = {2018: "2018", 2019: "2019–2021", 2020: "2019–2021", 2021: "2019–2021",
             2022: "2022–2024", 2023: "2022–2024", 2024: "2022–2024"}
LCZ = [str(i) for i in range(1, 11)] + list("ABCDEFG")


def leak_free(u) -> np.ndarray:
    """Test-B units outside the four So2Sat training cities and > ``LEAK_KM`` from any So2Sat training patch."""
    from sklearn.neighbors import BallTree
    import geopandas as gpd

    fp = gpd.read_parquet(gm.FOOTPRINTS, columns=["source", "split", "geometry"])
    tr = fp[(fp.source == "so2sat") & (fp.split == "train")].geometry.to_crs(4326).representative_point()
    tree = BallTree(np.radians(np.c_[tr.y, tr.x]), metric="haversine")
    p = u.geometry.to_crs(4326).representative_point()
    d_km = tree.query(np.radians(np.c_[p.y, p.x]), k=1)[0][:, 0] * 6371.0
    return (~u.aoi.isin(SO2SAT_TRAIN_IN_B).to_numpy()) & (d_km > LEAK_KM)


def confusion(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    cm = np.zeros((17, 17), np.int64)
    np.add.at(cm, (np.asarray(y) - 1, np.asarray(p) - 1), 1)
    return cm


def scores(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> dict:
    cm = confusion(y, p)
    n = cm.sum()
    oa = np.trace(cm) / n
    row, col = cm.sum(1), cm.sum(0)
    present = (row + col) > 0
    f1 = np.where(row + col > 0, 2 * np.diag(cm) / np.maximum(row + col, 1), np.nan)[present]
    qd = np.abs(row - col).sum() / 2 / n
    return {"units": int(n), "pooled_kappa": cohen_kappa_score(y, p), "oa": oa,
            "oa_w": oa_weighted(cm, w), "kappa_w": kappa_weighted(cm, w),
            "oa_u": oa_urban(cm), "oa_bu": oa_built_natural(cm), "macro_f1": float(np.nanmean(f1)),
            "qd": qd, "ad": (1 - oa) - qd}


def city_kappas(d: pd.DataFrame, col: str) -> pd.Series:
    return pd.Series({a: cohen_kappa_score(g.y, g[col]) for a, g in d.groupby("aoi")
                      if len(g) >= MIN_CITY and g.y.nunique() > 1}, dtype=float)


def boot_ci(x: np.ndarray, rng, n: int = 2000) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    return tuple(np.percentile(rng.choice(x, (n, len(x))).mean(1), [2.5, 97.5]))


def headline(d: pd.DataFrame, name: str, w, rng) -> dict:
    """One row: the product (smoothed) with its CI; raw maps and the crop-scored model beside it."""
    g = d[d.series > 0]
    ck = city_kappas(g, "series")
    lo, hi = boot_ci(ck.to_numpy(), rng)
    gr = d[d.raw > 0]
    return {"set": name, "of": len(d), **scores(g.y.to_numpy(), g.series.to_numpy(), w),
            "cities": len(ck), "city_kappa": ck.mean(), "ci_lo": lo, "ci_hi": hi,
            "city_kappa_raw": city_kappas(gr, "raw").mean(), "city_kappa_model": city_kappas(g, "pred").mean(),
            "pooled_kappa_model": cohen_kappa_score(g.y, g.pred)}


def by_group(d: pd.DataFrame, by: str, rng) -> pd.DataFrame:
    rows = []
    for key, g in list(d[d.series > 0].groupby(by)) + [("all", d[d.series > 0])]:
        ck = city_kappas(g, "series")
        lo, hi = boot_ci(ck.to_numpy(), rng)
        yb, pb = g.y.to_numpy() <= 10, g.series.to_numpy() <= 10
        rows.append({by: key, "units": len(g), "cities": len(ck), "city_kappa": ck.mean(), "ci_lo": lo, "ci_hi": hi,
                     "pooled_kappa": cohen_kappa_score(g.y, g.series) if g.y.nunique() > 1 else np.nan,
                     "oa": float((g.y == g.series).mean()), "built_share": yb.mean(), "bn_acc": float((yb == pb).mean()),
                     "built_recall": pb[yb].mean() if yb.any() else np.nan,
                     "natural_recall": (~pb[~yb]).mean() if (~yb).any() else np.nan})
    return pd.DataFrame(rows)


def per_class(d: pd.DataFrame) -> pd.DataFrame:
    g = d[d.series > 0]
    cm = confusion(g.y, g.series)
    row, col = cm.sum(1), cm.sum(0)
    return pd.DataFrame({"lcz": LCZ, "reference": row, "mapped": col,
                         "users_acc": np.where(col > 0, np.diag(cm) / np.maximum(col, 1), np.nan),
                         "producers_acc": np.where(row > 0, np.diag(cm) / np.maximum(row, 1), np.nan)})


def paired(u: pd.DataFrame, ys: np.ndarray, yr: np.ndarray, vy: np.ndarray) -> pd.DataFrame:
    """Δκ (year y vs label year) and flip rate; label year excluded; stable units, and all units for test A."""
    rows = []
    ey = u.eval_year.to_numpy()
    for maps, yy in (("smoothed", ys), ("raw", yr)):
        lab = yy[np.arange(len(u)), ey - YEARS[0]]
        for test, units in (("A", "stable"), ("A", "all"), ("B", "stable")):
            for yi, y in enumerate(YEARS):
                ok = (u.test.to_numpy() == test) & (ey != y) & (yy[:, yi] > 0) & (lab > 0)
                if units == "stable":
                    ok &= (((vy >> (y - 2017)) & 1) == 1) & (((vy >> (ey - 2017)) & 1) == 1)
                if ok.sum() < 30:
                    continue
                yt = u.y.to_numpy()[ok]
                rows.append({"maps": maps, "test": test, "units": units, "year": y, "n": int(ok.sum()),
                             "delta": cohen_kappa_score(yt, yy[ok, yi]) - cohen_kappa_score(yt, lab[ok]),
                             "flip": float((yy[ok, yi] != lab[ok]).mean())})
    return pd.DataFrame(rows)


def per_aoi_flips(u: pd.DataFrame, ys: np.ndarray, vy: np.ndarray) -> pd.DataFrame:
    """Per test AOI: stable units whose smoothed class differs, in any other stable year, from the label year."""
    ey = u.eval_year.to_numpy() - YEARS[0]
    lab = ys[np.arange(len(u)), ey]
    stable = np.stack([((vy >> (y - 2017)) & 1) == 1 for y in YEARS], 1)          # (n, T)
    other = stable & (np.arange(len(YEARS))[None] != ey[:, None]) & (ys > 0)
    ok = stable[np.arange(len(u)), ey] & other.any(1) & (lab > 0)
    flip = ((ys != lab[:, None]) & other).any(1)
    d = pd.DataFrame({"test": u.test, "aoi": u.aoi, "ok": ok, "flip": flip & ok})
    d = d[d.ok].groupby(["test", "aoi"]).agg(stable_units=("ok", "size"), flipped=("flip", "sum")).reset_index()
    d["flip_rate"] = d.flipped / d.stable_units
    return d


def run_health(out: Path, tiles, man) -> list[str]:
    done = man[man.status == "done"]
    failed = man[man.status == "failed"]
    miss_raw = sum(not (out / "tiles" / r.tile / f"{r.tile}_{r.year}_raw_probs.tif").exists() for r in done.itertuples())
    miss_s = [t for t in tiles.tile if not all((out / "tiles" / t / f"{t}_{s}.tif").exists()
                                               for s in (f"lcz_{YEARS[0]}-{YEARS[-1]}", "change", "qa"))]
    return [f"{len(done):,} / {len(tiles) * len(YEARS):,} tile-years done, {len(failed)} failed; "
            f"{miss_raw} done records without their probability raster; {len(miss_s)} of {len(tiles):,} tiles "
            f"missing a smoothed, change or QA raster" + (f" ({', '.join(miss_s[:10])})" if miss_s else "") + "."]


def fmt_ci(r) -> str:
    return f"{r.city_kappa:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" if np.isfinite(r.ci_lo) else f"{r.city_kappa:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=gm.DEFAULT_OUT)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    w = load_similarity_matrix()
    tiles = gm.load_tiles(args.out)
    man = gm.read_manifest(args.out)

    u = s33.units()
    aoi = pd.read_parquet(REPO / "data/global_split_design/aoi_table.parquet", columns=["aoi", "region", "koppen"])
    aoi["koppen_group"] = aoi.koppen.astype(str).str[0]
    u = u.merge(aoi, on="aoi", how="left")
    u["leak_free"] = False
    b = (u.test == "B").to_numpy()
    u.loc[b, "leak_free"] = leak_free(u[b])

    cache_dir = args.out / "scoring"                     # release-specific cache, beside the rasters
    cache_dir.mkdir(exist_ok=True)
    cache = cache_dir / "histograms.npz"
    if cache.exists() and int(np.load(cache)["n"]) == len(u):
        z = np.load(cache)
        hs, hr = z["hs"], z["hr"]
    else:
        hs, hr = s33.tile_histograms(args.out, u, tiles)
        np.savez_compressed(cache, hs=hs, hr=hr, n=len(u))
    ys, yr = s33.mode(hs), s33.mode(hr)
    ey = u.eval_year.to_numpy() - YEARS[0]
    u["series"] = ys[np.arange(len(u)), ey]
    u["raw"] = yr[np.arange(len(u)), ey]
    u["year_bin"] = u.eval_year.map(YEAR_BINS)
    u.drop(columns="geometry").to_parquet(cache_dir / "units_scored.parquet")

    A, B = u[u.test == "A"], u[u.test == "B"]
    t1 = pd.DataFrame([headline(A, "test A (So2Sat, 2018)", w, rng),
                       headline(B, "test B (frozen split)", w, rng),
                       headline(B[B.leak_free], "test B, leak-free", w, rng)])
    t1.to_csv(OUT / "accuracy.csv", index=False)
    reg, kg, yb = by_group(B, "region", rng), by_group(B, "koppen_group", rng), by_group(B, "year_bin", rng)
    reg_lf = by_group(B[B.leak_free], "region", rng)
    for name, df in (("region", reg), ("koppen", kg), ("year_bin", yb), ("region_leak_free", reg_lf)):
        df.to_csv(OUT / f"accuracy_by_{name}.csv", index=False)
    pa, pb = per_class(A), per_class(B)
    pd.concat([pa.assign(test="A"), pb.assign(test="B")]).to_csv(OUT / "accuracy_by_class.csv", index=False)

    st = pd.read_parquet(s33.STABILITY, columns=["fp_row", "valid_years"]).drop_duplicates("fp_row").set_index("fp_row")
    vy = st.valid_years.reindex(u.fp_row).fillna(0).astype(int).to_numpy()
    t2 = paired(u, ys, yr, vy)
    t2.to_csv(OUT / "paired.csv", index=False)
    fl = per_aoi_flips(u, ys, vy)
    fl.to_csv(OUT / "flips_by_aoi.csv", index=False)

    # ── report ──
    L = ["# S3.5 — accuracy of the released v1.0 product", "",
         f"`src/diagnostics/s35_scoring.py` on `{args.out}`. A unit's product class is the most frequent "
         "100 m class under it, in the smoothed series, at its label year. Raw maps and the crop-scored "
         "R2 ensemble (`s14-r2-ens3`) are shown for reference. Mean city κ: cities with ≥ "
         f"{MIN_CITY} units and > 1 class (the rural sample is one group); CI = city bootstrap (2,000).", "",
         "## 0. Run health", ""] + run_health(args.out, tiles, man) + ["",
         "## 1. Accuracy at the label year", "",
         "| units | scored / all | cities | **mean city κ [95% CI]** | pooled κ | OA | OA_w | κ_w | OA_u | OA_bu | "
         "macro-F1 | QD | AD | mean city κ: raw maps / model |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.set} | {r.units:,} / {r.of:,} | {r.cities} | **{fmt_ci(r)}** | {r.pooled_kappa:.3f} | {r.oa:.3f} | "
          f"{r.oa_w:.3f} | {r.kappa_w:.3f} | {r.oa_u:.3f} | {r.oa_bu:.3f} | {r.macro_f1:.3f} | {r.qd:.3f} | {r.ad:.3f} | "
          f"{r.city_kappa_raw:.3f} / {r.city_kappa_model:.3f} |" for r in t1.itertuples()]
    n_lf = int(B.leak_free.sum())
    L += ["", f"Leak-free test B keeps {n_lf:,} of {len(B):,} units: it drops the four So2Sat training cities in "
          f"test B ({', '.join(c.split('__')[0] for c in SO2SAT_TRAIN_IN_B)}) and every unit within {LEAK_KM:.0f} km "
          "of a So2Sat training patch. OA_w/κ_w: Bechtel et al. (2020) similarity weights; OA_u: built classes only; "
          "OA_bu: built vs natural; QD/AD: quantity and allocation disagreement (Pontius & Millones 2011), "
          "QD + AD = 1 − OA.", ""]

    def grp_table(df: pd.DataFrame, by: str, title: str) -> list[str]:
        out = [f"### {title}", "", f"| {by} | units | cities | mean city κ [95% CI] | pooled κ | OA | built share | "
               "built-vs-natural acc | built recall | natural recall |", "|---|---|---|---|---|---|---|---|---|---|"]
        out += [f"| {getattr(r, by)} | {r.units:,} | {r.cities} | {fmt_ci(r)} | {r.pooled_kappa:.3f} | {r.oa:.3f} | "
                f"{r.built_share:.2f} | {r.bn_acc:.3f} | {r.built_recall:.3f} | {r.natural_recall:.3f} |"
                for r in df.itertuples()]
        return out + [""]

    L += grp_table(reg, "region", "Test B by region")
    L += grp_table(reg_lf, "region", "Test B, leak-free, by region")
    L += grp_table(kg, "koppen_group", "Test B by Köppen main group")
    L += grp_table(yb, "year_bin", "Test B by label year")
    L += ["### Per class (user's / producer's accuracy, pooled)", "",
          "| LCZ | test A: reference | UA | PA | test B: reference | UA | PA |", "|---|---|---|---|---|---|---|"]
    for ra, rb in zip(pa.itertuples(), pb.itertuples()):
        f = lambda v: f"{v:.2f}" if np.isfinite(v) else "–"  # noqa: E731
        L.append(f"| {ra.lcz} | {ra.reference:,} | {f(ra.users_acc)} | {f(ra.producers_acc)} | "
                 f"{rb.reference:,} | {f(rb.users_acc)} | {f(rb.producers_acc)} |")
    L += ["", "## 2. Series checks", "",
          "Δκ = κ on the year-y map − κ on the label-year map, for units S2.1 marks stable in both years "
          "(and, for test A, also all units); the label year itself is left out. Flip = share of those units "
          "whose class in year y differs from the label year.", ""]
    for maps in ("smoothed", "raw"):
        g = t2[t2["maps"] == maps]
        for (test, units), gg in g.groupby(["test", "units"]):
            L += [f"**{maps}, test {test}, {units} units** — worst Δκ {gg.delta.min():+.3f}; flip rate median "
                  f"{gg.flip.median():.1%}, max {gg.flip.max():.1%}.", "",
                  gg.set_index("year")[["n", "delta", "flip"]].T.round(3).to_markdown(), ""]
    tot = fl.groupby("test")[["stable_units", "flipped"]].sum()
    L += ["Per AOI (smoothed series; `flips_by_aoi.csv`): stable units whose class changes in any other stable year: "
          + "; ".join(f"test {t}: {int(r.flipped):,} of {int(r.stable_units):,} ({r.flipped / r.stable_units:.2%})"
                      for t, r in tot.iterrows()) + ".", ""]
    big = fl[fl.stable_units >= 30].sort_values("flip_rate", ascending=False).head(10)
    if len(big):
        L += ["Highest flip rates (AOIs with ≥ 30 stable units):", "",
              big.to_markdown(index=False, floatfmt=".3f"), ""]
    (OUT / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
