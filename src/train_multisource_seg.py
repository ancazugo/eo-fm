"""Stage-1 segmentation ladder on So2Sat + WUDAPT label windows (PLAN-multitemporal S1.3).

One run = one rung x one seed. Crops come from the label index built by
``datasets/multisource_seg.py build-index`` over the current label build (v5:
per-class E3 veto with LCZ 7 exempt, set-similarity 0.67), on the downloaded
global Tessera v1.1 (``tesserav1.1_dclimate``) at each label's own year: So2Sat at
2018, WUDAPT at its clipped label year. ``--train-year 2024`` (ablation A1) reads
every training crop from 2024 windows instead; eval is unchanged.

Rungs map to flags:

    R1  --sources so2sat
    R2  --sources so2sat wudapt              (--source-mix 0.45 0.55)
    A1  R2 + --train-year 2024
    R5a R2 + --smoothing-eps {0.05,0.1};  R5b R2 + --cost-lambda {0.1,0.3}

Early stopping on pooled val polygon kappa_w (WUDAPT val blocks). At the end the
best checkpoint is scored with dihedral TTA on val B (WUDAPT val polygons), val A
(So2Sat culture-10 *validation* patches, 2018), test B (WUDAPT held-out blocks, at
each polygon's label year) and test A (So2Sat culture-10 *testing* patches, 2018),
written to ``<run_dir>/metrics.json`` and ``<run_dir>/<set>_units.parquet``.
``--rescore RUN_DIR...`` repeats only that scoring for finished runs, and
``--ensemble RUN_DIR... --run-name NAME`` scores the mean softmax of finished seed
runs the same way. Unit tables carry the mean probability per class (``p01``-``p17``).

S1.4 holdouts: ``--holdout-region`` / ``--holdout-koppen`` drop every training AOI of
one region / Koppen main group (``data/global_split_design/aoi_table.parquet``) and
restrict early stopping to val polygons outside it; scoring still covers everything.

Example::

    python src/train_multisource_seg.py --family unet --preset small --sources so2sat wudapt \\
        --seed 0 --run-name r2-unet-small-s0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
for p in (str(SRC), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datasets.multisource_seg import (  # noqa: E402
    INDEX_ROOT, SOURCES, WINDOWS_ROOT, CropDataset, EvalCrops, HierBatchSampler, LabelIndex,
    collate_crops, window_paths,
)
from models import build_model  # noqa: E402
from training.lcz_metrics import load_similarity_matrix  # noqa: E402
from training.loop import run_training_loop  # noqa: E402
from datasets.registry import provenance  # noqa: E402
from training.multisource import (  # noqa: E402
    MultiSourceSegTask, load_member, load_seed_ensemble, patch_frame, polygon_frame,
)
from training.polygon_eval import score_units  # noqa: E402
from utils.runtime import init_run, resolve_device  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
A1_ROOT = DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows_a1"


class _DataModule:
    def __init__(self, train_loader):
        self._train = train_loader

    def setup(self):
        pass

    def train_dataloader(self):
        return self._train

    def val_dataloader(self):
        return [None]          # MultiSourceSegTask scores the whole val set in compute_val_logs


def channel_stats(ds: CropDataset, sampler: HierBatchSampler, n_batches: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean / std over finite pixels of a sample of training crops."""
    s1 = s2 = None
    n = 0
    for i, batch in enumerate(sampler):
        if i >= n_batches:
            break
        for a in batch:
            it = ds[a]
            if it is None:
                continue
            f = np.isfinite(it["s"])
            x = it["x"][f].astype(np.float64) * it["s"][f][:, None]
            s1 = x.sum(0) if s1 is None else s1 + x.sum(0)
            s2 = (x ** 2).sum(0) if s2 is None else s2 + (x ** 2).sum(0)
            n += len(x)
    mean = s1 / n
    return mean.astype(np.float32), np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12)).astype(np.float32)


def wudapt_items(index: LabelIndex, wclass: pd.Series) -> pd.DataFrame:
    """WUDAPT polygons of a split that kept any labelled pixel (the pid raster holds the top polygon)."""
    pol = index.polygons[index.polygons.pid > 0].copy()
    pol["aoi"] = index.windows.aoi.to_numpy()[pol.win.to_numpy()]
    pol["year"] = index.windows.year.to_numpy()[pol.win.to_numpy()]
    pol["y"] = pol.pid.map(wclass).fillna(0).astype(int)
    return pol[pol.y > 0].sort_values(["win", "pid"]).reset_index(drop=True)


def so2sat_items(index: LabelIndex, windows_root: Path, half: str = "testing") -> pd.DataFrame:
    """Every So2Sat culture-10 patch of one half ("testing" = test A, "validation" = val A),
    with its footprint box on its window's lattice."""
    import geopandas as gpd

    from datasets.label_windows import ZONE_PX, ZONE_X0, ZONE_Y0, zone_epsg

    fp = gpd.read_parquet(windows_root / "footprints.parquet",
                          columns=["source", "label_key", "class", "window_id", "geometry"])
    fp = fp[(fp.source == "so2sat") & fp.label_key.str.startswith(f"{half}/")]
    w = index.windows.reset_index().rename(columns={"index": "win"})
    fp = fp.merge(w[["win", "window_id", "zone", "row0", "col0", "aoi"]], on="window_id")
    parts = []
    for zone, g in fp.groupby("zone"):
        b = g.to_crs(zone_epsg(zone)).bounds
        br0 = np.round((ZONE_Y0 - b.maxy) / ZONE_PX).astype(int) - g.row0
        br1 = np.round((ZONE_Y0 - b.miny) / ZONE_PX).astype(int) - g.row0
        bc0 = np.round((b.minx - ZONE_X0) / ZONE_PX).astype(int) - g.col0
        bc1 = np.round((b.maxx - ZONE_X0) / ZONE_PX).astype(int) - g.col0
        parts.append(pd.DataFrame({"win": g.win, "label_key": g.label_key, "aoi": g.aoi, "y": g["class"],
                                   "br0": br0, "br1": br1, "bc0": bc0, "bc1": bc1}))
    items = pd.concat(parts, ignore_index=True)
    items["r"], items["c"] = (items.br0 + items.br1) // 2, (items.bc0 + items.bc1) // 2
    items["pid"] = -(np.arange(len(items)) + 1)      # placeholder: patches are scored by box
    return items.sort_values(["win", "r", "c"]).reset_index(drop=True)


def final_scoring(task: MultiSourceSegTask, device, args, run_dir: Path, wclass: pd.Series,
                  val_crops: EvalCrops | None = None) -> dict:
    """Best checkpoint, dihedral TTA: val B (WUDAPT val polygons), val A (So2Sat validation
    patches), and unless --no-test, test B and test A. Per-unit tables go to run_dir."""
    task.eval()
    metrics = {}
    if val_crops is None:
        vi = LabelIndex(args.index_dir, "val")
        val_crops = EvalCrops.cached(vi, wudapt_items(vi, wclass), args.index_dir / "val" / f"eval_{args.eval_crop}",
                                     size=args.eval_crop)
    counts, meanp = task.predict_crops(val_crops, device, tta=True)
    df = polygon_frame(val_crops.items, counts, val_crops.setmask)
    m, cities = score_units(df, "val_tta", args.min_city_n)
    metrics.update(m)
    _write_units(df, meanp, cities, run_dir, "val_tta")
    ta = LabelIndex(args.index_dir, "test_A")
    sets = [("val_A", ta, lambda: so2sat_items(ta, WINDOWS_ROOT, "validation"), f"eval_{args.eval_crop}_box_val")]
    if not args.no_test:
        tb = LabelIndex(args.index_dir, "test_B")
        sets += [("test_B", tb, lambda: wudapt_items(tb, wclass), f"eval_{args.eval_crop}"),
                 ("test_A", ta, lambda: so2sat_items(ta, WINDOWS_ROOT, "testing"), f"eval_{args.eval_crop}_box")]
    for name, index, make, cache in sets:
        so2sat = name.endswith("_A")
        crops = EvalCrops.cached(index, make(), args.index_dir / index.split / cache, size=args.eval_crop,
                                 erode=not so2sat)
        counts, meanp = task.predict_crops(crops, device, tta=True)
        df = (patch_frame(crops.items, meanp, counts) if so2sat
              else polygon_frame(crops.items, counts, crops.setmask))
        m, cities = score_units(df, name, args.min_city_n)
        metrics.update(m)
        _write_units(df, meanp, cities, run_dir, name)
    return metrics


def _write_units(df: pd.DataFrame, meanp: np.ndarray, cities: pd.DataFrame, run_dir: Path, name: str) -> None:
    df = df.drop(columns=[c for c in ("r", "c", "br0", "br1", "bc0", "bc1") if c in df])
    df = df.assign(**{f"p{c + 1:02d}": meanp[:, c] for c in range(meanp.shape[1])})
    df.to_parquet(run_dir / f"{name}_units.parquet", index=False)
    cities.to_csv(run_dir / f"{name}_cities.csv", index=False)


def _wudapt_classes() -> pd.Series:
    wclass = pd.read_parquet(WINDOWS_ROOT / "footprints.parquet", columns=["source", "pid", "class"])
    return wclass[wclass.source == "wudapt"].drop_duplicates("pid").set_index("pid")["class"]


def ensemble(run_dirs: list[Path], args) -> None:
    """Score the mean softmax of finished seed runs like a single run (dihedral TTA per member)."""
    model, cfg = load_seed_ensemble(run_dirs)
    task = MultiSourceSegTask(model, lr=0.0, weight_decay=0.0, mean=np.zeros(1), std=np.ones(1),
                              class_weights=np.ones(17), normalise=False)
    device = resolve_device("auto")
    task.to(device)
    args.eval_crop, args.min_city_n = cfg.get("eval_crop", 96), cfg.get("min_city_n", 10)
    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**cfg, "ensemble": [str(d) for d in run_dirs],
                                                     "run_name": args.run_name}, indent=2))
    m = final_scoring(task, device, args, run_dir, _wudapt_classes())
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    logger.info(f"ensemble {args.run_name}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items()
                                                       if k.endswith(("_kappa", "_kappa_w", "city_kappa"))))


def rescore(run_dir: Path, args) -> None:
    """Re-run final_scoring on a finished run's best checkpoint; merges into its metrics.json."""
    cfg, model, mean, std = load_member(run_dir)
    task = MultiSourceSegTask(model, lr=0.0, weight_decay=0.0, mean=mean.numpy(), std=std.numpy(),
                              class_weights=np.ones(17))
    device = resolve_device("auto")
    task.to(device)
    args.eval_crop, args.min_city_n = cfg.get("eval_crop", 96), cfg.get("min_city_n", 10)
    m = final_scoring(task, device, args, run_dir, _wudapt_classes())
    old = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
    (run_dir / "metrics.json").write_text(json.dumps({**old, **m}, indent=2))
    logger.info(f"rescored {run_dir.name}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items()
                                                       if k.endswith(("_kappa", "_kappa_w", "city_kappa"))))


def fit_temperature(run_dirs: list[Path], args) -> None:
    """S1.5.2: one temperature for the seed ensemble's per-pixel probabilities.

    Minimises the set-marginal NLL (-log of the probability mass on the unit's label
    set, as in the loss) over pixels of val B (WUDAPT val polygons, eroded) and val A
    (So2Sat validation patch boxes), without TTA, as the map runs. Up to ``--temp-px``
    pixels per unit. Writes ``<output-dir>/<run-name>/temperature.json`` with the NLL
    and the top-1 ECE (hard-labelled pixels, 15 bins) before and after.
    """
    model, cfg = load_seed_ensemble(run_dirs)
    task = MultiSourceSegTask(model, lr=0.0, weight_decay=0.0, mean=np.zeros(1), std=np.ones(1),
                              class_weights=np.ones(17), normalise=False)
    device = resolve_device("auto")
    task.to(device).eval()
    size = cfg.get("eval_crop", 96)
    wclass = _wudapt_classes()
    vi, ta = LabelIndex(args.index_dir, "val"), LabelIndex(args.index_dir, "test_A")
    sets = [EvalCrops.cached(vi, wudapt_items(vi, wclass), args.index_dir / "val" / f"eval_{size}", size=size),
            EvalCrops.cached(ta, so2sat_items(ta, WINDOWS_ROOT, "validation"),
                             args.index_dir / "test_A" / f"eval_{size}_box_val", size=size, erode=False)]
    rng = np.random.default_rng(0)
    bits = np.arange(17)
    zs, allowed = [], []
    for crops in sets:
        for b in crops.batches(task.eval_batch):
            with torch.no_grad():
                z = task.model(task.prep(b["x"].to(device), b["s"].to(device))).cpu().numpy()
            m = b["mask"].numpy()
            for j, i in enumerate(b["i"].numpy()):
                rr, cc = np.nonzero(m[j])
                if not len(rr):
                    continue
                k = rng.choice(len(rr), min(args.temp_px, len(rr)), replace=False)
                zs.append(z[j][:, rr[k], cc[k]].T)
                allowed.append(np.repeat((((int(crops.setmask[i]) >> bits) & 1) > 0)[None], len(k), 0))
    z, a = torch.from_numpy(np.concatenate(zs)), torch.from_numpy(np.concatenate(allowed))
    hard = a.sum(1) == 1

    def nll(t: float) -> float:
        logp = torch.log_softmax(z / t, 1)
        return float(-torch.logsumexp(logp.masked_fill(~a, float("-inf")), 1).mean())

    def ece(t: float, n_bins: int = 15) -> float:
        p = torch.softmax(z[hard] / t, 1)
        conf, pred = p.max(1)
        acc = a[hard].gather(1, pred[:, None])[:, 0].float()
        edges = torch.linspace(0, 1, n_bins + 1)
        out = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (conf > lo) & (conf <= hi)
            if sel.any():
                out += float(sel.float().mean() * (conf[sel].mean() - acc[sel].mean()).abs())
        return out

    grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 121))
    losses = [nll(t) for t in grid]
    t_best = float(grid[int(np.argmin(losses))])
    res = {"temperature": t_best, "n_px": int(len(z)), "n_hard_px": int(hard.sum()),
           "nll_T1": nll(1.0), "nll_T": nll(t_best), "ece_T1": ece(1.0), "ece_T": ece(t_best),
           "members": [str(d) for d in run_dirs], "px_per_unit": args.temp_px, "tta": False}
    out = args.output_dir / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "temperature.json").write_text(json.dumps(res, indent=2))
    logger.info(f"temperature {t_best:.3f} over {len(z):,} val px: NLL {res['nll_T1']:.4f} -> {res['nll_T']:.4f}, "
                f"ECE {res['ece_T1']:.4f} -> {res['ece_T']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", default="unet")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--sources", nargs="+", default=["so2sat", "wudapt"], choices=list(SOURCES))
    ap.add_argument("--source-mix", type=float, nargs="+", default=[0.45, 0.55],
                    help="weights in --sources order (OSM deferred, so the plan's 40/50/10 renormalised)")
    ap.add_argument("--alpha", type=float, default=0.4)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--crop-so2sat", type=int, default=96)
    ap.add_argument("--crop-wudapt", type=int, default=64)
    ap.add_argument("--pid-cap", type=int, default=5)
    ap.add_argument("--min-label-px", type=int, default=200)
    ap.add_argument("--min-valid", type=float, default=0.75)
    ap.add_argument("--train-year", type=int, help="A1: read every training crop at this year")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--smoothing-eps", type=float, default=0.0)
    ap.add_argument("--cost-lambda", type=float, default=0.0)
    ap.add_argument("--consistency-lambda", type=float, default=0.0,
                    help="S2.3 R4b: weight of the symmetric KL between two years' predictions on "
                         "stable pixels (needs an index with ext windows, label_index_ext)")
    ap.add_argument("--epoch-crops", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min-epochs", type=int, default=10)
    ap.add_argument("--warmup-epochs", type=int, default=0)
    ap.add_argument("--eval-crop", type=int, default=96)
    ap.add_argument("--min-city-n", type=int, default=10, help="units a city needs for its own kappa")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--index-dir", type=Path, default=INDEX_ROOT)
    ap.add_argument("--output-dir", type=Path, default=DATA_DIR / "output/lcz_multitemporal/seg_runs")
    ap.add_argument("--run-name")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--no-test", action="store_true", help="skip the final test-A / test-B scoring")
    ap.add_argument("--class-weight-power", type=float, default=0.5,
                    help="class weight = train frequency^-power (0.5 = sqrt inverse frequency, 0 = none)")
    ap.add_argument("--rescore", type=Path, nargs="+", metavar="RUN_DIR",
                    help="only re-score these finished runs (adds val A to older runs)")
    ap.add_argument("--ensemble", type=Path, nargs="+", metavar="RUN_DIR",
                    help="score the mean softmax of these finished runs into --output-dir/--run-name")
    ap.add_argument("--fit-temperature", type=Path, nargs="+", metavar="RUN_DIR",
                    help="fit the seed ensemble's temperature on val into --output-dir/--run-name")
    ap.add_argument("--temp-px", type=int, default=16, help="--fit-temperature: pixels sampled per unit")
    ap.add_argument("--holdout-region", help="S1.4 LORO: drop this region's training AOIs")
    ap.add_argument("--holdout-koppen", help="S1.4 LOKO: drop this Koppen main group's training AOIs")
    args = ap.parse_args()
    if args.rescore:
        for d in args.rescore:
            rescore(d, args)
        return
    if args.fit_temperature:
        if not args.run_name:
            ap.error("--fit-temperature needs --run-name")
        fit_temperature(args.fit_temperature, args)
        return
    if args.ensemble:
        if not args.run_name:
            ap.error("--ensemble needs --run-name")
        ensemble(args.ensemble, args)
        return
    if len(args.source_mix) != len(args.sources):
        ap.error("--source-mix needs one weight per --sources entry")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device("auto")
    t0 = time.time()

    # ── data ─────────────────────────────────────────────────────────────────
    train = LabelIndex(args.index_dir, "train")
    src_codes = [SOURCES[s] for s in args.sources]
    anchors = pd.read_parquet(train.anchors_path)
    anchors = anchors[anchors.source.isin(src_codes)].reset_index(drop=True)
    win = train.windows
    stage1 = ~win.window_id.str.startswith("ext_")      # ext windows (S2.3 R4) repeat stage-1 units
    aoi_px = (win.off1 - win.off0)[stage1].groupby(win.aoi[stage1]).sum()
    freq_path = args.index_dir / "train" / f"class_freq_{'_'.join(args.sources)}.npy"
    if freq_path.exists():
        freq = np.load(freq_path)
    else:
        freq = train.class_frequency(src_codes)
        np.save(freq_path, freq)
    cw = np.where(freq > 0, freq, np.nan) ** -args.class_weight_power
    cw = np.nan_to_num(cw / np.nanmean(cw), nan=0.0)
    logger.info(f"{len(anchors):,} anchors, {anchors.aoi.nunique():,} AOIs; class weights "
                + " ".join(f"{c + 1}:{w:.2f}" for c, w in enumerate(cw)))

    aoi_table = pd.read_parquet(REPO / "data/global_split_design/aoi_table.parquet",
                                columns=["aoi", "region", "koppen"])
    regions = sorted(aoi_table.region.dropna().unique())
    region_code = {a: regions.index(r) + 1 for a, r in zip(aoi_table.aoi, aoi_table.region) if r in regions}
    held = set()
    if args.holdout_region:
        held |= set(aoi_table.aoi[aoi_table.region == args.holdout_region])
    if args.holdout_koppen:
        held |= set(aoi_table.aoi[aoi_table.koppen.astype(str).str[0] == args.holdout_koppen])
    if args.holdout_region or args.holdout_koppen:
        if not held:
            raise SystemExit(f"holdout {args.holdout_region or args.holdout_koppen}: no AOI matches")
        n0 = len(anchors)
        anchors = anchors[~anchors.aoi.isin(held)].reset_index(drop=True)
        logger.info(f"holdout: {len(held):,} AOIs held out, {n0 - len(anchors):,} of {n0:,} anchors dropped "
                    "(class frequencies stay the full-train ones)")

    roots, year_of_window = None, None
    if args.train_year:
        a1 = set(pd.read_parquet(A1_ROOT / "windows.parquet").window_id) if args.train_year == 2024 else set()
        roots, missing = {}, 0
        for i, (wid, y) in enumerate(zip(win.window_id, win.year)):
            if int(y) == args.train_year:
                continue
            if wid not in a1 or not (A1_ROOT / str(args.train_year) / f"{wid}.json").exists():
                missing += 1
            roots[i] = (A1_ROOT, args.train_year)
        if missing:
            raise SystemExit(f"--train-year {args.train_year}: {missing} training windows not downloaded "
                             f"under {A1_ROOT}")
        year_of_window = np.full(len(win), args.train_year)
    paths = window_paths(train, roots)
    crop_px = {SOURCES["so2sat"]: args.crop_so2sat, SOURCES["wudapt"]: args.crop_wudapt}
    pairs = None
    if args.consistency_lambda > 0:
        wins = anchors.groupby("pid").win.unique()
        pairs = {int(p): np.asarray(w, np.int64) for p, w in wins.items() if len(w) > 1}
        if not pairs:
            raise SystemExit("--consistency-lambda needs pids in several year-windows (label_index_ext)")
        logger.info(f"R4b: {len(pairs):,} pids have windows in several years")
    ds = CropDataset(train, anchors, paths, crop_px, args.min_label_px, args.min_valid,
                     region_code, year_of_window, pairs)
    mix = dict(zip(src_codes, args.source_mix))
    n_batches = args.epoch_crops // args.batch_size
    sampler = HierBatchSampler(anchors, aoi_px, freq, mix, args.alpha, args.beta, args.batch_size,
                               n_batches, args.pid_cap, args.seed)
    mean, std = channel_stats(ds, HierBatchSampler(anchors, aoi_px, freq, mix, args.alpha, args.beta,
                                                   args.batch_size, 8, args.pid_cap, 10_000 + args.seed), 8)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=args.workers, collate_fn=collate_crops,
                        persistent_workers=True, prefetch_factor=4, pin_memory=True)

    wclass = _wudapt_classes()
    val = LabelIndex(args.index_dir, "val")
    val_items = wudapt_items(val, wclass)
    val_crops = EvalCrops.cached(val, val_items, args.index_dir / "val" / f"eval_{args.eval_crop}",
                                 size=args.eval_crop)
    val_items = val_crops.items
    logger.info(f"val: {len(val_items):,} polygons in {val_items.aoi.nunique()} AOIs preloaded "
                f"({time.time() - t0:.0f}s since start)")

    # ── model ────────────────────────────────────────────────────────────────
    model = build_model(args.family, args.preset, in_channels=len(mean), num_classes=17)
    names = {"src": {v: k for k, v in SOURCES.items()}, "region": {i + 1: r for i, r in enumerate(regions)}}
    val_keep = ~val_items.aoi.isin(held).to_numpy() if held else None
    if val_keep is not None:
        logger.info(f"early stopping on {int(val_keep.sum()):,} of {len(val_keep):,} val polygons (holdout excluded)")
    task = MultiSourceSegTask(model, lr=args.lr, weight_decay=args.weight_decay, mean=mean, std=std,
                              class_weights=cw, smoothing_eps=args.smoothing_eps,
                              cost_lambda=args.cost_lambda, similarity=load_similarity_matrix(),
                              consistency_lambda=args.consistency_lambda,
                              val_crops=val_crops, val_items=val_items, code_names=names, val_keep=val_keep)
    cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "embedding": "tesserav1.1_dclimate", "labels": "v5", "n_anchors": len(anchors),
           "n_params": sum(p.numel() for p in model.parameters())}
    run_dir = init_run(args.output_dir, cfg, args.run_name, args.run_name or "multisource_seg",
                       no_wandb=args.no_wandb)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    norm_meta = {"normalize": "channel", "channel_mean": mean, "channel_std": std, "nodata_mode": "zero",
                 "family": args.family, "preset": args.preset, **provenance("tesserav1.1_dclimate")}
    task, ckpt = run_training_loop(task, _DataModule(loader), device, args.max_epochs, args.patience, run_dir,
                                   f"{args.family}_{args.preset}", warmup_epochs=args.warmup_epochs,
                                   norm_meta=norm_meta, min_epochs=args.min_epochs)
    pd.DataFrame(task.history).to_csv(run_dir / "train_history.csv", index=False)
    best_epoch = int(torch.load(ckpt, map_location="cpu")["epoch"]) if ckpt else None

    # ── final scoring ────────────────────────────────────────────────────────
    metrics = {"best_epoch": best_epoch, **final_scoring(task, device, args, run_dir, wclass, val_crops)}
    metrics["minutes"] = round((time.time() - t0) / 60, 1)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("FINAL " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                    for k, v in metrics.items() if not k.endswith(("_lo", "_hi"))))
    import wandb
    if wandb.run:
        wandb.run.summary.update(metrics)
        wandb.finish()


if __name__ == "__main__":
    main()
