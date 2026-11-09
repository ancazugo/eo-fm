"""PLAN-multitemporal S2.5: the change bar of the yearly-map smoothing, set from data.

The S2.4 HMM keeps a class with probability ``stay`` and splits ``1 - stay`` evenly over
the class's plausible moves, so a move's penalty depends on how many moves the class has
(1.1-3.2 nats at stay 0.6). Bar decoding (``utils.lcz_temporal``) charges every plausible
move the same bar, and ``critical_bar`` gives, per series, the largest bar at which its
decoded path still changes. This script measures that on ground known not to have
changed, sets the bar at a target false-change rate, and shows what the bar does to maps.

Null observations (no change 2018-2025; val/test units, never trained on):
- ``v2``: stable in all 8 years under the GATE S2.1 rules (R1 water, R2 built LCZ 1-8,
  R3 park/cemetery/aerodrome);
- ``v1-only``: stable under the rules before the GATE S2.1 tightening but not after (LCZ
  9/10 and industrial R2/R3, embedding-vetoed water). Pessimistic: the user's check found
  real change among them, which is why the gate dropped them;
each seen two ways: ``map`` = 100 m cells of the R2 maps wholly inside the unit (unit
eroded by 71 m), in the 15 GATE S2.4 areas; ``series`` = the S2.4 unit series (mean
calibrated probability over up to 32 unit pixels), global, <= 400 units per region.
Plus the user's S2.1 imagery check (``verified``): 273 unchanged and 21 changed sites.

A unit counts once (its cells share weight 1). Water never produces change evidence,
so rates are given per land type (built LCZ 1-10, natural A-F, water G).

Subcommands::

    s25_hmm_calibration.py null                     # -> <out>/null_obs.parquet, null_p.npy
    s25_hmm_calibration.py calibrate                # -> curves, bars per target rate (AOI bootstrap)
    s25_hmm_calibration.py maps --bars 1 2 3        # -> critical-bar rasters, change share vs bar,
                                                    #    exact decodes at those bars, label-year kappa
    s25_hmm_calibration.py figures --aois Nairobi ...   # -> side-by-side change maps per bar
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from scipy import ndimage

REPO = Path("/home/acz25/repos/eo_fm")
for _p in (str(REPO / "src"), str(REPO / "src/diagnostics"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import s24_maps as sm                                                     # noqa: E402
from temporal_maps import FLOOR, drop_small_changes                       # noqa: E402
from utils.lcz_temporal import MOVES, critical_bar, transition_matrix, viterbi   # noqa: E402

OUT = sm.MT / "hmm_calibration"
YEARS = sm.YEARS
ALL = sum(1 << (y - 2017) for y in YEARS)
STAB_V1 = sm.MT / "labels/stability.parquet"
V_RULES = ("R1", "R2", "R3")
ERODE_M = 71.0
MOVESET = "growth"
CURRENT = {"stay": 0.6, **MOVES[MOVESET]}
MIN_CHANGE_HA = 9.0
ALPHAS = (0.005, 0.01, 0.02, 0.05)
GRID = np.round(np.arange(0.0, 6.001, 0.1), 2)
CODE = [str(i) for i in range(1, 11)] + list("ABCDEFG")
EXTRA = REPO / "diagnostics/multitemporal_s25/extra_aois.tsv"


def land(cls):
    cls = np.asarray(cls)
    return np.where(cls <= 10, "built", np.where(cls <= 16, "natural", "water"))


def stem_of(aoi: str) -> Path:
    return sm.MAPS / "r2" / re.sub(r"[:/]", "_", aoi)


def read_probs(aoi: str):
    vols = []
    for y in YEARS:
        with rasterio.open(f"{stem_of(aoi)}_{y}_raw_probs.tif") as d:
            vols.append(d.read())
            tr, crs, shape = d.transform, d.crs, (d.height, d.width)
    return np.stack(vols), tr, crs, shape                 # (T, 17, H, W) uint8


def aois() -> pd.DataFrame:
    rep = pd.read_csv(sm.MAPS / "r2/aoi_list.tsv", sep="\t", header=None, names=["aoi", "bbox"])
    ext = pd.read_csv(EXTRA, sep="\t", header=None, names=["aoi", "bbox", "region", "why"])
    return pd.concat([rep.assign(population="representative"), ext[["aoi", "bbox"]].assign(population="enriched")],
                     ignore_index=True)


def decode(flat: np.ndarray, chunk: int = 50000, **kw) -> np.ndarray:
    """``viterbi`` over ``(T, 17, N)`` in chunks of cells -> ``(T, N)`` 0-based classes."""
    out = np.zeros((flat.shape[0], flat.shape[2]), np.uint8)
    for i in range(0, flat.shape[2], chunk):
        out[:, i:i + chunk] = viterbi(flat[:, :, i:i + chunk], **kw)
    return out


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q), len(x) - 1)])


# ---------------------------------------------------------------- null

def _null_groups(units1: pd.DataFrame, units2: pd.DataFrame) -> pd.Series:
    """'v2' / 'v1-only' / None per unit (index fp_row) from the two stability tables."""
    v2 = ((units2.valid_years & ALL) == ALL) & units2.rule.isin(V_RULES)
    v1 = ((units1.valid_years.reindex(units2.index).fillna(0).astype(int) & ALL) == ALL) & \
        units1.rule.reindex(units2.index).isin(V_RULES)
    return pd.Series(np.where(v2, "v2", np.where(v1, "v1-only", None)), index=units2.index)


def _map_null(job):
    name, units = job
    vol, tr, crs, shape = read_probs(name)
    have = (vol.sum(1) > 0).all(0)
    g = units.to_crs(crs)
    g["geometry"] = g.geometry.buffer(-ERODE_M)
    g = g[~g.geometry.is_empty]
    if g.empty:
        return None
    ids = rasterio.features.rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)),
                                      out_shape=shape, transform=tr, fill=0, dtype="int32")
    r, c = np.nonzero((ids > 0) & have)
    u = g.iloc[ids[r, c] - 1]
    p = vol[:, :, r, c].transpose(2, 0, 1).astype(np.float32) / 255.0
    meta = pd.DataFrame({"source": "map", "null": u["null"].to_numpy(), "aoi": name, "fp_row": u.index.to_numpy(),
                         "rule": u.rule.to_numpy(), "cls": u["class"].to_numpy()})
    print(f"null map cells: {name} {len(meta)} cells, {meta.fp_row.nunique()} units", flush=True)
    return meta, p


def cmd_null(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fp = gpd.read_parquet(sm.FOOTPRINTS)
    cols = ["fp_row", "valid_years", "rule"]
    s1 = pd.read_parquet(STAB_V1, columns=cols).drop_duplicates("fp_row").set_index("fp_row")
    s2 = pd.read_parquet(sm.STABILITY, columns=cols).drop_duplicates("fp_row").set_index("fp_row")
    jobs = []
    for name in pd.read_csv(sm.MAPS / "r2/aoi_list.tsv", sep="\t", header=None)[0]:
        u2 = sm.aoi_units(name, fp, s2)
        u2["null"] = _null_groups(s1, u2)
        u2 = u2[u2["null"].notna()]
        if len(u2):
            jobs.append((name, u2[["class", "rule", "null", "geometry"]]))
    with ProcessPoolExecutor(len(jobs)) as ex:
        parts = [r for r in ex.map(_map_null, jobs) if r is not None]
    # unit series: the S2.4 stable set (v1 rules, valid 2018-2025) and the verified sites
    st = pd.read_parquet(sm.STABILITY, columns=["fp_row", "aoi", "rule", "cls", "split"]).drop_duplicates("fp_row").set_index("fp_row")
    grp = _null_groups(s1, s2)
    ver = pd.read_parquet(sm.OUT / "verified_sites.parquet").drop_duplicates("fp_row").set_index("fp_row").ok
    pcols = [f"p{k:02d}" for k in range(1, 18)]
    for setname, f in (("stable", "series_r2.parquet"), ("verified", "series_r2_verified.parquet")):
        s = pd.read_parquet(sm.OUT / f)
        s = s[s["set"] == setname]
        units = np.sort(s.fp_row.unique())
        p = np.full((len(units), len(YEARS), 17), np.nan, np.float32)
        p[np.searchsorted(units, s.fp_row.to_numpy()), np.searchsorted(YEARS, s.year.to_numpy())] = s[pcols].to_numpy()
        ok = ~np.isnan(p).any((1, 2))
        units, p = units[ok], p[ok]
        meta = pd.DataFrame({"source": "series" if setname == "stable" else "verified", "aoi": st.aoi.reindex(units).to_numpy(),
                             "fp_row": units, "rule": st.rule.reindex(units).to_numpy(), "cls": st.cls.reindex(units).to_numpy(),
                             "split": st.split.reindex(units).to_numpy()})
        if setname == "stable":
            meta["null"] = grp.reindex(units).to_numpy()
        else:
            meta["null"] = np.where(ver.reindex(units).to_numpy() == True, "verified unchanged", "verified changed")   # noqa: E712
        keep = meta["null"].notna().to_numpy()
        parts.append((meta[keep], p[keep]))
    meta = pd.concat([m for m, _ in parts], ignore_index=True)
    p = np.concatenate([q for _, q in parts])
    meta["land"] = land(meta.cls)
    meta["w"] = 1.0 / meta.groupby(["source", "fp_row"]).fp_row.transform("size")
    meta.to_parquet(OUT / "null_obs.parquet")
    np.save(OUT / "null_p.npy", p)
    print(meta.groupby(["source", "null", "land"]).agg(obs=("fp_row", "size"), units=("fp_row", "nunique"),
                                                       aois=("aoi", "nunique")).to_string())


# ---------------------------------------------------------------- calibrate

def load_null():
    meta = pd.read_parquet(OUT / "null_obs.parquet")
    p = np.load(OUT / "null_p.npy").transpose(1, 2, 0).astype(np.float64)       # (T, 17, N)
    meta["crit"] = critical_bar(p, **MOVES[MOVESET])
    path = decode(p, **CURRENT)
    meta["current"] = (np.diff(path.astype(int), axis=0) != 0).any(0)
    return meta, p


def bar_at(g: pd.DataFrame, alpha: float) -> float:
    """Smallest bar >= 0 at which at most ``alpha`` of the (unit-weighted) series change."""
    return max(0.0, wquantile(g.crit.to_numpy(), g.w.to_numpy(), 1 - alpha))


def cmd_calibrate(args) -> None:
    meta, p = load_null()
    rng = np.random.default_rng(0)
    curves, bars = [], []
    groups = list(meta.groupby(["source", "null", "land"]))
    pooled = meta[meta.source.isin(["series", "verified"]) & meta["null"].isin(["v2", "verified unchanged"])
                  & (meta.land != "water")]
    groups.append((("series+verified", "v2 + verified unchanged", "built + natural"), pooled))
    for (src, null, lnd), g in groups:
        w = g.w.to_numpy()
        for c in GRID:
            curves.append({"source": src, "null": null, "land": lnd, "bar": c,
                           "changes": float(np.average(g.crit > c, weights=w))})
        row = {"source": src, "null": null, "land": lnd, "units": g.fp_row.nunique(), "aois": g.aoi.nunique(),
               "current": float(np.average(g.current, weights=w))}
        names = g.aoi.unique()
        by = {a: x for a, x in g.groupby("aoi")}
        boot = []
        for _ in range(args.boot):
            s = pd.concat([by[n] for n in rng.choice(names, len(names))])
            boot.append([bar_at(s, a) for a in ALPHAS])
        boot = np.array(boot)
        for j, a in enumerate(ALPHAS):
            row[f"bar@{a:g}"] = bar_at(g, a)
            row[f"lo@{a:g}"], row[f"hi@{a:g}"] = np.percentile(boot[:, j], [2.5, 97.5])
        bars.append(row)
        print(f"{src:8s} {null:20s} {lnd:15s} units {row['units']:5d}  " +
              " ".join(f"{a:g}: {row[f'bar@{a:g}']:.2f} [{row[f'lo@{a:g}']:.2f}, {row[f'hi@{a:g}']:.2f}]" for a in ALPHAS),
              flush=True)
    pd.DataFrame(curves).to_csv(OUT / "calibration_curves.csv", index=False)
    pd.DataFrame(bars).to_csv(OUT / "calibration_bars.csv", index=False)
    # when the drift-only changes happen, at a few bars (exact decode)
    rows = []
    for c in (0.5, 1.0, 2.0):
        d = np.diff(decode(p, bar=c, **MOVES[MOVESET]).astype(int), axis=0) != 0
        first = np.where(d.any(0), d.argmax(0) + 1, 0)
        for (src, null), g in meta.groupby(["source", "null"]):
            ch = first[g.index] > 0
            if ch.any():
                yrs = pd.Series(np.array(YEARS)[first[g.index][ch]]).value_counts().sort_index()
                rows += [{"bar": c, "source": src, "null": null, "year": int(y), "changes": int(n)} for y, n in yrs.items()]
    pd.DataFrame(rows).to_csv(OUT / "calibration_years.csv", index=False)


# ---------------------------------------------------------------- maps

def _patch_share(changed: np.ndarray, valid: np.ndarray, min_cells: int) -> float:
    lab, n = ndimage.label(changed, structure=np.ones((3, 3), bool))
    if n and min_cells > 1:
        changed = changed & (np.bincount(lab.ravel())[lab] >= min_cells)
    return float(changed[valid].mean()) if valid.any() else float("nan")


def _kind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Change kind from the first and last class (1-based)."""
    built_a, built_b = a <= 10, b <= 10
    return np.select([a == b, (a == 17) | (b == 17), ~built_a & built_b, built_a & np.isin(b, [15, 16]),
                      built_a & built_b, ~built_a & ~built_b, built_a & ~built_b],
                     ["excursion", "water", "expansion", "demolition", "built change", "natural change", "reversal"],
                     "none")


def _maps_aoi(job):
    name, population, bars, units = job
    vol, tr, crs, shape = read_probs(name)
    T, K, H, W = vol.shape
    flat = vol.reshape(T, K, -1).astype(np.float32) / 255.0
    have = vol.sum(1) > 0
    valid = have.all(0)
    min_cells = int(round(MIN_CHANGE_HA * 1e4 / abs(tr.a * tr.e)))
    crit = critical_bar(flat, **MOVES[MOVESET]).reshape(H, W)
    crit[~have.any(0)] = np.nan
    prof = {"driver": "GTiff", "height": H, "width": W, "count": 1, "dtype": "float32", "crs": crs,
            "transform": tr, "nodata": np.nan, "compress": "deflate"}
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    with rasterio.open(OUT / "maps" / f"{stem_of(name).name}_critical_bar.tif", "w", **prof) as d:
        d.write(crit.astype(np.float32), 1)
    curve = [{"aoi": name, "population": population, "bar": c,
              "share_prepatch": float((crit > c)[valid].mean()),
              "share": _patch_share(np.nan_to_num(crit, nan=-1) > c, valid, min_cells)} for c in GRID]
    const = np.log(np.maximum(flat, FLOOR)).sum(0).argmax(0).reshape(H, W).astype(np.uint8) + 1
    with rasterio.open(f"{stem_of(name)}_change_hmm.tif") as d:
        cur_changes = d.read(1)
    with rasterio.open(f"{stem_of(name)}_2025_hmm.tif") as d:
        cur_last = d.read(1)
    rows, figs = [], {"current": np.where(cur_changes > 0, cur_last, 0)}
    ids = None
    if units is not None and len(units):
        ids = rasterio.features.rasterize(((g, i + 1) for i, g in enumerate(units.to_crs(crs).geometry)),
                                          out_shape=shape, transform=tr, fill=0, dtype="int32")
        ey = np.searchsorted(YEARS, units.eval_year.to_numpy())
    preds = []
    for c in ["current"] + list(bars):
        kw = CURRENT if c == "current" else {"bar": c, **MOVES[MOVESET]}
        path = decode(flat, **kw).reshape(T, H, W) + 1
        drop_small_changes(path, const, min_cells)
        path = np.where(have, path, 0)
        ever = (np.diff(path, axis=0) != 0).any(0) & valid
        first, last = path[0][ever], path[-1][ever]
        yr = (np.diff(path, axis=0) != 0)[:, ever].argmax(0) + 1
        kinds = pd.Series(_kind(first, last)).value_counts()
        row = {"aoi": name, "population": population, "setting": str(c), "share": float(ever[valid].mean()),
               **{f"kind:{k}": int(v) for k, v in kinds.items()},
               **{f"year:{YEARS[y]}": int(v) for y, v in pd.Series(yr).value_counts().items()}}
        rows.append(row)
        if c != "current":
            figs[str(c)] = np.where(ever, path[-1], 0)
        if ids is not None:
            u = ids > 0
            uid = ids[u] - 1
            cls = path[:, u][ey[uid], np.arange(len(uid))]
            tab = np.zeros((len(units), 18), np.int64)
            np.add.at(tab, (uid, cls), 1)
            tab[:, 0] = 0
            preds.append(pd.DataFrame({"aoi": name, "setting": str(c), "y": units["class"].to_numpy(),
                                       "pred": np.where(tab.sum(1) > 0, tab.argmax(1), 0)}))
    np.savez_compressed(OUT / "maps" / f"{stem_of(name).name}_changes.npz",
                        keys=np.array(list(figs)), arr=np.stack(list(figs.values())), crit=crit)
    print(f"maps: {name}", flush=True)
    return curve, rows, (pd.concat(preds) if preds else None)


def cmd_maps(args) -> None:
    fp = gpd.read_parquet(sm.FOOTPRINTS)
    stab = pd.read_parquet(sm.STABILITY, columns=["fp_row", "valid_years", "rule"]).drop_duplicates("fp_row").set_index("fp_row")
    table = aois()
    jobs = []
    for a in table.itertuples():
        units = sm.aoi_units(a.aoi, fp, stab)[["class", "eval_year", "geometry"]] if a.population == "representative" else None
        jobs.append((a.aoi, a.population, args.bars, units))
    with ProcessPoolExecutor(min(len(jobs), args.workers)) as ex:
        res = list(ex.map(_maps_aoi, jobs))
    pd.DataFrame([r for c, _, _ in res for r in c]).to_csv(OUT / "maps_curve.csv", index=False)
    pd.DataFrame([r for _, rr, _ in res for r in rr]).fillna(0).to_csv(OUT / "maps_settings.csv", index=False)
    pr = pd.concat([p for _, _, p in res if p is not None])
    pr.to_parquet(OUT / "maps_preds.parquet")


# ---------------------------------------------------------------- figures + report

def cmd_figures(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.plot_lcz import lcz_colormap                                  # noqa: E402
    cmap, _ = lcz_colormap()
    st = pd.read_csv(OUT / "maps_settings.csv").set_index(["aoi", "setting"])
    (OUT / "figs").mkdir(exist_ok=True)
    for name in args.aois:
        z = np.load(OUT / "maps" / f"{stem_of(name).name}_changes.npz")
        keys = list(z["keys"])
        fig, ax = plt.subplots(1, len(keys) + 1, figsize=(4.2 * (len(keys) + 1), 4.6))
        for i, k in enumerate(keys):
            ax[i].imshow(z["arr"][i], cmap=cmap, vmin=0, vmax=17, interpolation="nearest")
            lab = "current (stay 0.6)" if k == "current" else f"bar {float(k):g} nats (x{np.exp(float(k)):.0f})"
            ax[i].set_title(f"{lab}\n{st.loc[(name, k), 'share']:.2%} of cells change", fontsize=10)
        cb = ax[-1].imshow(np.clip(z["crit"], 0, 6), cmap="magma_r", vmin=0, vmax=6, interpolation="nearest")
        ax[-1].set_title("critical bar (nats): change kept\nbelow this bar", fontsize=10)
        fig.colorbar(cb, ax=ax[-1], fraction=0.04)
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
        fig.suptitle(f"{name}: cells changing 2018-2025, by 2025 class ({MOVESET} moves, change >= {MIN_CHANGE_HA:g} ha)")
        fig.tight_layout()
        fig.savefig(OUT / "figs" / f"{stem_of(name).name}_bars.png", dpi=110)
        plt.close(fig)
        print(f"figure: {name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("null")
    c = sub.add_parser("calibrate")
    c.add_argument("--boot", type=int, default=500)
    m = sub.add_parser("maps")
    m.add_argument("--bars", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    m.add_argument("--workers", type=int, default=27)
    f = sub.add_parser("figures")
    f.add_argument("--aois", nargs="+", required=True)
    args = ap.parse_args()
    {"null": cmd_null, "calibrate": cmd_calibrate, "maps": cmd_maps, "figures": cmd_figures}[args.cmd](args)


if __name__ == "__main__":
    main()
