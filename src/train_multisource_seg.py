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
``--rescore RUN_DIR...`` repeats only that scoring for finished runs.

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
from training.multisource import MultiSourceSegTask, patch_frame, polygon_frame  # noqa: E402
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
    counts, _ = task.predict_crops(val_crops, device, tta=True)
    m, _ = score_units(polygon_frame(val_crops.items, counts, val_crops.setmask), "val_tta", args.min_city_n)
    metrics.update(m)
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
        df.drop(columns=[c for c in ("r", "c", "br0", "br1", "bc0", "bc1") if c in df]).to_parquet(
            run_dir / f"{name}_units.parquet", index=False)
        cities.to_csv(run_dir / f"{name}_cities.csv", index=False)
    return metrics


def rescore(run_dir: Path, args) -> None:
    """Re-run final_scoring on a finished run's best checkpoint; merges into its metrics.json."""
    cfg = json.loads((run_dir / "config.json").read_text())
    ckpt_path = next(run_dir.glob("*-best.pt"))
    ck = torch.load(ckpt_path, map_location="cpu")
    model = build_model(cfg["family"], cfg["preset"], in_channels=len(ck["channel_mean"]), num_classes=17)
    model.load_state_dict(ck["model_state_dict"])
    task = MultiSourceSegTask(model, lr=0.0, weight_decay=0.0, mean=ck["channel_mean"].numpy(),
                              std=ck["channel_std"].numpy(), class_weights=np.ones(17))
    device = resolve_device("auto")
    task.to(device)
    args.eval_crop, args.min_city_n = cfg.get("eval_crop", 96), cfg.get("min_city_n", 10)
    wclass = pd.read_parquet(WINDOWS_ROOT / "footprints.parquet", columns=["source", "pid", "class"])
    wclass = wclass[wclass.source == "wudapt"].drop_duplicates("pid").set_index("pid")["class"]
    m = final_scoring(task, device, args, run_dir, wclass)
    old = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
    (run_dir / "metrics.json").write_text(json.dumps({**old, **m}, indent=2))
    logger.info(f"rescored {run_dir.name}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items()
                                                       if k.endswith(("_kappa", "_kappa_w", "city_kappa"))))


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
    args = ap.parse_args()
    if args.rescore:
        for d in args.rescore:
            rescore(d, args)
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
    aoi_px = (win.off1 - win.off0).groupby(win.aoi).sum()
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

    aoi_table = pd.read_parquet(REPO / "data/global_split_design/aoi_table.parquet", columns=["aoi", "region"])
    regions = sorted(aoi_table.region.dropna().unique())
    region_code = {a: regions.index(r) + 1 for a, r in zip(aoi_table.aoi, aoi_table.region) if r in regions}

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
    ds = CropDataset(train, anchors, paths, crop_px, args.min_label_px, args.min_valid,
                     region_code, year_of_window)
    mix = dict(zip(src_codes, args.source_mix))
    n_batches = args.epoch_crops // args.batch_size
    sampler = HierBatchSampler(anchors, aoi_px, freq, mix, args.alpha, args.beta, args.batch_size,
                               n_batches, args.pid_cap, args.seed)
    mean, std = channel_stats(ds, HierBatchSampler(anchors, aoi_px, freq, mix, args.alpha, args.beta,
                                                   args.batch_size, 8, args.pid_cap, 10_000 + args.seed), 8)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=args.workers, collate_fn=collate_crops,
                        persistent_workers=True, prefetch_factor=4, pin_memory=True)

    wclass = pd.read_parquet(WINDOWS_ROOT / "footprints.parquet", columns=["source", "pid", "class"])
    wclass = wclass[wclass.source == "wudapt"].drop_duplicates("pid").set_index("pid")["class"]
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
    task = MultiSourceSegTask(model, lr=args.lr, weight_decay=args.weight_decay, mean=mean, std=std,
                              class_weights=cw, smoothing_eps=args.smoothing_eps,
                              cost_lambda=args.cost_lambda, similarity=load_similarity_matrix(),
                              val_crops=val_crops, val_items=val_items, code_names=names)
    cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "embedding": "tesserav1.1_dclimate", "labels": "v5", "n_anchors": len(anchors),
           "n_params": sum(p.numel() for p in model.parameters())}
    run_dir = init_run(args.output_dir, cfg, args.run_name, args.run_name or "multisource_seg",
                       no_wandb=args.no_wandb)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    norm_meta = {"normalize": "channel", "channel_mean": mean, "channel_std": std,
                 "family": args.family, "preset": args.preset, "embedding": "tesserav1.1_dclimate"}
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
