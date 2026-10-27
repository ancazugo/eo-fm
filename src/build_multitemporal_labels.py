"""Stage-1 label rasters on the embedding windows (PLAN-multitemporal S1.2).

Every window from ``extract_label_windows.py plan`` gets four rasters on its own
zone lattice, so labels and embeddings are pixel-aligned by construction. They
are mostly empty (labels are a few percent of a window), so they are stored as
one compressed ``<labels>/<year>/<window_id>.labels.npz`` (~1% of the raw size;
the /maps quota rules out raw rasters) with arrays:

    bitmask  uint32   17-bit LCZ label set (bit c-1 = LCZ c), 0 = none
    weight   float16  per-pixel loss weight
    source   uint8    1 So2Sat, 2 WUDAPT, 0 none
    pid      int32    WUDAPT pid (row in the cleaned parquet),
                      -(1 + row in patches_reference_rxr.gpkg) for So2Sat, 0 none

**So2Sat** windows burn one hard class per patch at weight 1.0.

**WUDAPT** windows run the ``lcz_wudapt`` consensus *within one label year*
(windows are per AOI x clipped label year, so votes never pool across years),
with sets admitted only between similar classes (``--min-set-similarity``,
Bechtel et al. 2020). Weight = ``w_qc * w_acc * w_size`` (``w_time`` = 1: the
embedding year is the label year) x consensus confidence; polygons vetoed by
the E3 teacher (``--veto``) get weight 0. Pixels under any So2Sat patch are
cleared: So2Sat is authoritative where it exists.

Large windows are decided in tiles with the prior and mean annotator weight
pooled over the whole window first, so tiling does not change any decision.

Reports (``<labels>/reports``): per-window class histograms (hard pixels, and
set pixels split 1/|S| per member), the hard / set / unlabelled shares at
several similarity thresholds, and a per-window summary.

Example::

    python src/build_multitemporal_labels.py --workers 16
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger
from rasterio.enums import MergeAlg
from rasterio.features import rasterize
from rasterio.transform import Affine

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
for p in (str(SRC), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datasets.label_windows import Window  # noqa: E402
from lcz_wudapt.config import WudaptConfig  # noqa: E402
from lcz_wudapt.consensus import ConsensusGrid, _accumulate, _decide, burn_order, prior_terms  # noqa: E402
from lcz_wudapt.quality import polygon_weights  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
N_LCZ = 17
TILE = 3072                      # consensus tile side (px): (17, T, T) float32 ~ 640 MB
SWEEP = (None, 0.5, 0.67, 0.8)   # similarity thresholds reported (open decision 5)

_G: dict = {}                    # fork-inherited globals: frames too large to pickle per task


def window_grid(w: Window) -> ConsensusGrid:
    return ConsensusGrid(w.transform, f"EPSG:{w.epsg}", (w.height, w.width), 10.0)


def _class_hist(bitmask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-class (hard pixels, fractional set pixels counting 1/|S| per member)."""
    bm = bitmask[bitmask > 0].astype(np.uint32)
    bits = ((bm[:, None] >> np.arange(N_LCZ, dtype=np.uint32)) & 1).astype(np.float32)
    size = bits.sum(1)
    hard = bits[size == 1].sum(0)
    soft = (bits[size > 1] / size[size > 1, None]).sum(0)
    return hard, soft


def _so2sat_mask(w: Window, grid: ConsensusGrid) -> np.ndarray:
    """True where any So2Sat patch covers a pixel of this window."""
    bb = _G["to_wgs84"][w.zone].transform_bounds(*w.bounds)
    idx = _G["s2s_tree"].query(shapely.box(*bb))
    if len(idx) == 0:
        return np.zeros(grid.shape, bool)
    t = _G["to_zone"][w.zone]
    geoms = shapely.transform(_G["s2s_geoms"][idx], lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))
    return rasterize(((g, 1) for g in geoms), out_shape=grid.shape, transform=grid.transform,
                     fill=0, dtype="uint8").astype(bool)


def build_so2sat(w: Window, fp: pd.DataFrame) -> tuple[dict, dict]:
    grid = window_grid(w)
    geoms = gpd.GeoSeries(fp.geometry.values, crs=4326).to_crs(w.epsg).values
    cls = rasterize(zip(geoms, fp["class"].astype("uint8")), out_shape=grid.shape,
                    transform=grid.transform, fill=0, dtype="uint8")
    pid = rasterize(zip(geoms, fp["s2s_uid"].astype("int32")), out_shape=grid.shape,
                    transform=grid.transform, fill=0, dtype="int32")
    bitmask = np.where(cls > 0, np.left_shift(np.uint32(1), (cls.astype(np.uint32) - 1)), 0).astype(np.uint32)
    weight = (cls > 0).astype(np.float16)
    source = (cls > 0).astype(np.uint8)
    return {"bitmask": bitmask, "weight": weight, "source": source, "pid": pid}, {}


def build_wudapt(w: Window, fp: pd.DataFrame, cfg: WudaptConfig) -> tuple[dict, dict]:
    grid = window_grid(w)
    rows = _G["clean"].iloc[fp["pid"].to_numpy()].copy()
    rows["pid"] = fp["pid"].to_numpy()
    rows["geometry"] = fp.geometry.values                     # cores, not full polygons
    rows["qc_step1"] = True                                   # re-derived qc1 already applied
    rows = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)
    wt = polygon_weights(rows, cfg, target_year=None)
    weights = (wt["w_qc"] * wt["w_acc"] * wt["w_size"]).to_numpy()
    if _G.get("veto"):
        weights = np.where(rows["pid"].isin(_G["veto"]).to_numpy(), 0.0, weights)
    rows = burn_order(rows.assign(_w=weights))
    weights = rows.pop("_w").to_numpy("float64")
    rows_z = rows.to_crs(w.epsg)
    sidx = rows_z.sindex

    H, W = grid.shape
    tiles = [(r, c, min(TILE, H - r), min(TILE, W - c)) for r in range(0, H, TILE) for c in range(0, W, TILE)]

    def tile_grid(r, c, h, wd) -> ConsensusGrid:
        return ConsensusGrid(grid.transform * Affine.translation(c, r), grid.crs, (h, wd), 10.0)

    def tile_rows(tg: ConsensusGrid) -> np.ndarray:
        minx, maxy = tg.transform.c, tg.transform.f
        return np.sort(sidx.query(shapely.box(minx, maxy - tg.shape[0] * 10.0, minx + tg.shape[1] * 10.0, maxy)))

    # Pass 1 (tiled windows only): the prior and mean annotator weight of the WHOLE window.
    prior = mean_w = None
    if len(tiles) > 1:
        mass, pa_sum, pa_n = np.zeros(N_LCZ), 0.0, 0
        for (r, c, h, wd) in tiles:
            tg = tile_grid(r, c, h, wd)
            ii = tile_rows(tg)
            if len(ii):
                m, s_, n = prior_terms(*_accumulate(rows.iloc[ii], weights[ii], tg))
                mass, pa_sum, pa_n = mass + m, pa_sum + s_, pa_n + n
        prior, mean_w = mass, (pa_sum / pa_n if pa_n else 1.0)

    out = {"bitmask": np.zeros((H, W), np.uint32), "weight": np.zeros((H, W), np.float16),
           "source": np.zeros((H, W), np.uint8), "pid": np.zeros((H, W), np.int32)}
    sweep = {t: np.zeros(3, np.int64) for t in SWEEP}       # hard, set, voted-but-unlabelled px
    thr = cfg.consensus.min_set_similarity
    for (r, c, h, wd) in tiles:
        tg = tile_grid(r, c, h, wd)
        ii = tile_rows(tg)
        if len(ii) == 0:
            continue
        sub, sub_w = rows.iloc[ii], weights[ii]
        S, W1, W2 = _accumulate(sub, sub_w, tg)
        voted = int((W1 > 0).sum())
        keep = None
        for t in SWEEP:
            cfg.consensus.min_set_similarity = t
            res = _decide(S, W1, W2, cfg, tg, prior=prior, mean_w=mean_w)
            hard = int((res.set_size == 1).sum())
            sweep[t] += [hard, len(res) - hard, voted - len(res)]
            if t == thr:
                keep = res
        cfg.consensus.min_set_similarity = thr
        del S, W1, W2
        # Loss weight = mean polygon weight under the pixel x consensus confidence.
        gz = rows_z.geometry.values[ii]
        kw = dict(out_shape=(h, wd), transform=tg.transform, fill=0, dtype="float32", merge_alg=MergeAlg.add)
        pos = sub_w > 0
        wsum = rasterize(zip(gz[pos], sub_w[pos].astype("float32")), **kw) if pos.any() else np.zeros((h, wd), np.float32)
        wcnt = rasterize(((g, 1) for g in gz[pos]), **kw) if pos.any() else np.zeros((h, wd), np.float32)
        poly_w = np.divide(wsum, wcnt, out=np.zeros_like(wsum), where=wcnt > 0)
        # pid: the polygon on top in burn order (newest revision), for crop caps / per-polygon eval
        pid_t = rasterize(zip(gz, sub["pid"].astype("int32")), out_shape=(h, wd), transform=tg.transform,
                          fill=0, dtype="int32")
        rr, cc = np.divmod(keep.index, wd)
        out["bitmask"][r + rr, c + cc] = keep.bitmask
        out["weight"][r + rr, c + cc] = (keep.confidence * poly_w[rr, cc]).astype(np.float16)
        out["source"][r + rr, c + cc] = 2
        out["pid"][r + rr, c + cc] = pid_t[rr, cc]

    s2s = _so2sat_mask(w, grid)
    n_s2s = int((s2s & (out["bitmask"] > 0)).sum())
    for k in out:
        out[k][s2s] = 0
    extra = {"cleared_by_so2sat": n_s2s, "n_polygons": len(rows), "n_vetoed": int((weights <= 0).sum())}
    for t, (hd, st, rej) in sweep.items():
        tag = "off" if t is None else f"{t:g}"
        extra.update({f"sim_{tag}_hard": int(hd), f"sim_{tag}_set": int(st), f"sim_{tag}_unlab": int(rej)})
    return out, extra


def _work(task) -> dict:
    wrow, cfg_json, out_root = task
    w = Window.from_row(wrow)
    t0 = time.time()
    idx = _G["fp_groups"].get((w.window_id, w.year))
    fp = _G["fp"].loc[idx] if idx is not None else _G["fp"].iloc[:0]
    if fp.empty:   # a merge leftover with no footprints of its own: empty labels
        out = {"bitmask": np.zeros((w.height, w.width), np.uint32),
               "weight": np.zeros((w.height, w.width), np.float16),
               "source": np.zeros((w.height, w.width), np.uint8),
               "pid": np.zeros((w.height, w.width), np.int32)}
        extra = {}
    elif wrow["source"] == "so2sat":
        out, extra = build_so2sat(w, fp)
    else:
        out, extra = build_wudapt(w, fp, WudaptConfig.model_validate_json(cfg_json))
    d = Path(out_root) / str(w.year)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{w.window_id}.labels.tmp.npz"
    np.savez_compressed(tmp, **out)
    tmp.replace(d / f"{w.window_id}.labels.npz")
    hard, soft = _class_hist(out["bitmask"])
    rec = {"window_id": w.window_id, "year": w.year, "source": wrow["source"], "aoi": wrow["aoi"],
           "split": wrow["split"], "label_px": int((out["bitmask"] > 0).sum()),
           "hard_px": int(hard.sum()), "set_px": int(round(soft.sum())),
           "mean_weight": float(out["weight"][out["bitmask"] > 0].astype(np.float32).mean())
           if (out["bitmask"] > 0).any() else np.nan,
           "seconds": round(time.time() - t0, 1), **extra}
    for c in range(N_LCZ):
        rec[f"hard_{c + 1}"] = float(hard[c])
        rec[f"set_{c + 1}"] = float(soft[c])
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
    ap.add_argument("--out-root", type=Path, default=DATA_DIR / "output/lcz_multitemporal/labels")
    ap.add_argument("--wudapt-clean", type=Path,
                    default=DATA_DIR / "output/lcz_wudapt/wudapt_clean_af539f4873b4.parquet")
    ap.add_argument("--so2sat-dir", type=Path, default=DATA_DIR / "input/So2Sat-LCZ42/v4")
    ap.add_argument("--min-set-similarity", type=float, default=0.67)
    ap.add_argument("--veto", type=Path, help="parquet with pid, vetoed (E3 teacher)")
    ap.add_argument("--source", nargs="*", default=["so2sat", "wudapt"])
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--aoi", nargs="*")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", default="v1", help="report file suffix")
    args = ap.parse_args()

    win = pd.read_parquet(args.windows_root / "windows.parquet")
    win = win[win.source.isin(args.source)]
    if args.years:
        win = win[win.year.isin(args.years)]
    if args.aoi:
        win = win[win.aoi.isin(args.aoi)]
    fp = gpd.read_parquet(args.windows_root / "footprints.parquet")
    fp = fp[fp.window_id.isin(win.window_id)]

    # So2Sat patch uids: -(1 + row in patches_reference_rxr.gpkg)
    rxr = gpd.read_file(args.so2sat_dir / "patches_reference_rxr.gpkg", columns=["patch_id", "dataset"])
    rxr["s2s_uid"] = -(np.arange(len(rxr), dtype=np.int64) + 1)
    rxr["label_key"] = rxr["dataset"] + "/" + rxr["patch_id"].astype(str)
    fp = fp.merge(rxr[["label_key", "s2s_uid"]], on="label_key", how="left")
    _G["fp"] = fp
    _G["fp_groups"] = fp.groupby(["window_id", "year"]).groups
    if "wudapt" in args.source:
        _G["clean"] = gpd.read_parquet(args.wudapt_clean)
        from pyproj import Transformer
        s2s = rxr.geometry.values
        _G["s2s_geoms"] = s2s
        _G["s2s_tree"] = shapely.STRtree(s2s)
        _G["to_zone"] = {z: Transformer.from_crs(4326, 32600 + z, always_xy=True) for z in range(1, 61)}
        _G["to_wgs84"] = {z: Transformer.from_crs(32600 + z, 4326, always_xy=True) for z in range(1, 61)}
    if args.veto:
        v = pd.read_parquet(args.veto)
        _G["veto"] = set(v.loc[v.vetoed.astype(bool), "pid"].astype(int))
        logger.info(f"veto: {len(_G['veto']):,} polygons get weight 0")

    cfg = WudaptConfig()
    cfg.consensus.min_set_similarity = args.min_set_similarity
    cfg_json = cfg.model_dump_json()
    # biggest windows first so the pool's tail is short
    win = win.assign(_px=win.height.astype(np.int64) * win.width).sort_values("_px", ascending=False)
    tasks = [(r._asdict() | {}, cfg_json, str(args.out_root)) for r in win.drop(columns="_px").itertuples(index=False)]
    logger.info(f"{len(tasks):,} window-years ({win.source.value_counts().to_dict()}), "
                f"{win._px.sum() / 1e9:.2f} Gpx, workers {args.workers}")
    recs, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        futs = {pool.submit(_work, t): t[0]["window_id"] for t in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                recs.append(f.result())
            except Exception as exc:
                logger.exception(f"{futs[f]} failed: {exc}")
            if i % 100 == 0 or i == len(tasks):
                logger.info(f"  {i:,}/{len(tasks):,} windows ({(time.time() - t0) / 60:.1f} min)")
    rep = args.out_root / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(recs)
    df.to_parquet(rep / f"windows_{args.tag}.parquet", index=False)
    logger.info(f"wrote {rep / f'windows_{args.tag}.parquet'}: {len(df):,} windows, "
                f"{df.label_px.sum() / 1e6:,.1f} M labelled px ({len(tasks) - len(df)} failed)")


if __name__ == "__main__":
    main()
