"""E3 teacher veto for the stage-1 WUDAPT labels (PLAN-multitemporal S1.2.1).

The teacher is our own So2Sat-trained patch classifier on the downloaded v1.1
(``tesserav1.1_dclimate``) -- not an AI product, so D5 allows it. For every WUDAPT
**training** polygon (val / test-B labels are never filtered by a model), up to
``--points`` 33 x 33 px patches are cut around points inside the polygon's core,
from the label window of the polygon's own (clipped) label year, and scored with
the teacher through its exact training input path (``PatchDataset``: nodata
mask, resize to 32, channel normalisation, dihedral TTA). Probabilities are
averaged over a polygon's usable patches (>= 50% valid pixels).

The veto threshold tau is the ``--veto-quantile`` (0.10) quantile of the
teacher's p(true class) on So2Sat validation patches at ``--val-year``, as in
``build_wudapt_train_gpkg.py``'s E2/E3 arms. A polygon is vetoed when
p(its class) < tau. ``--tau-mode per_class`` (the default) takes that quantile
within each class, so the veto removes the same share of every class the
teacher is weak on instead of concentrating on them: a global tau vetoed 63% of
LCZ 7 and 4% of LCZ 8 polygons. Classes with fewer than ``--min-class-val``
val patches fall back to the global tau. ``--exempt-classes`` are never vetoed:
LCZ 7 is exempt in labels v5, because against So2Sat val the veto did not
separate agreeing from disagreeing LCZ 7 polygons (AUC 0.46,
``diagnostics/veto_vs_so2sat.py``). Writes ``pid, p_label, n_patches,
vetoed, tau`` to ``--out``, the parquet ``build_multitemporal_labels.py --veto``
reads; ``--reuse-scores`` re-thresholds an earlier ``--out`` without rescoring
the polygons (only the val pass reruns).

Example::

    python src/score_wudapt_teacher.py --teacher-checkpoint <run>/mobilenet_small_...-best.pt \\
        --out ${DATA_DIR}/output/lcz_multitemporal/wudapt_teacher_veto.parquet
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from datasets.label_windows import ZONE_PX, Window, dequantise, open_window  # noqa: E402

DATA_DIR = Path(os.environ.get("DATA_DIR", "/maps/acz25/phd-thesis-data"))
HALF = 16          # 33 x 33 px around the point, the native So2Sat patch footprint


def class_taus(p_true: np.ndarray, y: np.ndarray, q: float, mode: str, min_n: int) -> tuple[float, dict]:
    """The global tau and the tau per LCZ class (1-17) from val p(true) and labels."""
    tau = float(np.quantile(p_true, q))
    taus = {}
    for c in range(1, 18):
        sel = y == c
        taus[c] = float(np.quantile(p_true[sel], q)) if mode == "per_class" and sel.sum() >= min_n else tau
    return tau, taus


class _MemStore:
    """Stands in for ``PackedPatchStore``: ``PatchDataset`` reads arrays by key."""

    def __init__(self, arrays: dict):
        self.arrays = arrays

    def get(self, key):
        return self.arrays.get(key)


def sample_points(geom, k: int, rng: np.random.Generator) -> list:
    """The pole of inaccessibility (point on surface) plus up to k-1 random interior points."""
    pts = [shapely.point_on_surface(geom)]
    minx, miny, maxx, maxy = geom.bounds
    tries = 0
    while len(pts) < k and tries < 20 * k:
        tries += 1
        p = shapely.Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
        if geom.contains(p):
            pts.append(p)
    return pts


def iter_patches(fp: gpd.GeoDataFrame, win: pd.DataFrame, root: Path, k: int, seed: int, chunk: int):
    """Yield ``(arrays, keys, pids)`` chunks of (C, 33, 33) float32 patches around polygon points.

    Patches come from each polygon's own label window. Chunked so that RAM stays
    bounded (~0.56 MB per patch).
    """
    rng = np.random.default_rng(seed)
    arrays, keys, pids = {}, [], []
    wins = win.set_index(["window_id", "year"])
    for (wid, year), g in fp.groupby(["window_id", "year"]):
        w = Window.from_row({**wins.loc[(wid, year)].to_dict(), "window_id": wid, "year": year})
        if not w.is_complete(root):
            continue
        emb, scales = open_window(w, root)
        gz = gpd.GeoSeries(g.geometry.values, crs=4326).to_crs(w.epsg)
        tr = w.transform
        for pid, geom in zip(g["pid"].to_numpy(), gz.values):
            for i, pt in enumerate(sample_points(geom, k, rng)):
                col = int((pt.x - tr.c) // ZONE_PX)
                row = int((tr.f - pt.y) // ZONE_PX)
                r0, c0 = row - HALF, col - HALF
                if r0 < 0 or c0 < 0 or r0 + 2 * HALF + 1 > w.height or c0 + 2 * HALF + 1 > w.width:
                    continue
                sl = (slice(r0, r0 + 2 * HALF + 1), slice(c0, c0 + 2 * HALF + 1))
                arr = dequantise(emb[sl], scales[sl])
                if np.isfinite(arr).all(axis=0).mean() < 0.5:
                    continue
                key = f"mem:{pid}:{i}"
                arrays[key] = arr
                keys.append(key)
                pids.append(int(pid))
        if len(keys) >= chunk:
            yield arrays, keys, np.array(pids)
            arrays, keys, pids = {}, [], []
    if keys:
        yield arrays, keys, np.array(pids)


class Teacher:
    """The checkpoint plus its normalisation, loaded once; scores via ``PatchDataset``."""

    def __init__(self, args):
        import torch

        from datasets.registry import get_nodata_predicate
        from infer_roi import load_model_and_normalize

        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, normalize = load_model_and_normalize(
            args.teacher_checkpoint, args.family, args.embedding_name, self.device,
            preset=args.preset, patch_size=args.patch_size)
        self.mean, self.std = normalize if normalize is not None else (None, None)
        self.predicate = get_nodata_predicate(args.embedding_name)

    def predict(self, keys, arrays, labels) -> np.ndarray:
        import torch
        from torch.utils.data import DataLoader

        from datasets.so2sat import PatchDataset, PatchItem
        from training.evaluate import predict_probs

        items = [PatchItem(path=k, label=int(lab), split="train") for k, lab in zip(keys, labels)]
        ds = PatchDataset(items, self.args.patch_size, nodata_mode="mask", nodata_predicate=self.predicate,
                          normalize="channel" if self.mean is not None else "none",
                          channel_mean=self.mean, channel_std=self.std)
        ds.packed = _MemStore(arrays)
        loader = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0)
        with torch.no_grad():
            return predict_probs(self.model, loader, self.device, tta=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-checkpoint", type=Path, required=True)
    ap.add_argument("--family", default="mobilenet")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--patch-size", type=int, default=32)
    ap.add_argument("--embedding-name", default="tesserav1.1_dclimate")
    ap.add_argument("--windows-root", type=Path, default=DATA_DIR / "input/GeoTessera/v1.1-dclimate_windows")
    ap.add_argument("--so2sat-dir", type=Path, default=DATA_DIR / "input/So2Sat-LCZ42/v4")
    ap.add_argument("--output-name", default="GeoTessera_v1.1_dClimate")
    ap.add_argument("--val-year", type=int, default=2018)
    ap.add_argument("--veto-quantile", type=float, default=0.10)
    ap.add_argument("--tau-mode", choices=["per_class", "global"], default="per_class")
    ap.add_argument("--min-class-val", type=int, default=50,
                    help="val patches a class needs for its own tau (else the global one)")
    ap.add_argument("--exempt-classes", type=int, nargs="*", default=[],
                    help="LCZ classes (1-17) the veto never applies to")
    ap.add_argument("--reuse-scores", type=Path, help="earlier --out parquet: re-threshold its p_label, no rescoring")
    ap.add_argument("--points", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=20000, help="patches held in RAM per scoring pass")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "output/lcz_multitemporal/wudapt_teacher_veto.parquet")
    args = ap.parse_args()

    # tau from the teacher's p(true) on So2Sat validation patches
    val_dir = args.so2sat_dir / "validation" / args.output_name / str(args.val_year)
    ref = gpd.read_file(args.so2sat_dir / "patches_reference_rxr.gpkg", columns=["patch_id", "dataset", "LCZ_class"],
                        ignore_geometry=True)
    ref = ref[ref.dataset == "validation"]
    ref = ref[[(val_dir / f"patch_{p}.npy").exists() for p in ref.patch_id]]
    teacher = Teacher(args)
    v_arrays = {f"val:{p}": np.load(val_dir / f"patch_{p}.npy").astype(np.float32) for p in ref.patch_id}
    v_probs = teacher.predict(list(v_arrays), v_arrays, ref.LCZ_class.to_numpy() - 1)
    del v_arrays
    y_val = ref.LCZ_class.to_numpy()
    p_true = v_probs[np.arange(len(ref)), y_val - 1]
    tau, taus = class_taus(p_true, y_val, args.veto_quantile, args.tau_mode, args.min_class_val)
    logger.info(f"tau = q{args.veto_quantile:g} of p(true) on {len(ref):,} So2Sat val patches ({args.val_year}) = {tau:.4f}")
    if args.tau_mode == "per_class":
        counts = pd.Series(y_val).value_counts()
        logger.info("per-class tau: " + ", ".join(f"{c}: {t:.4f} (n={counts.get(c, 0)})" for c, t in taus.items()))

    fp = gpd.read_parquet(args.windows_root / "footprints.parquet")
    fp = fp[(fp.source == "wudapt") & (fp.split == "train")]
    if args.reuse_scores:
        out = pd.read_parquet(args.reuse_scores)[["pid", "p_label", "n_patches", "class", "year", "aoi"]]
        logger.info(f"re-thresholding {len(out):,} polygon scores from {args.reuse_scores}")
    else:
        win = pd.read_parquet(args.windows_root / "windows.parquet")
        cls = fp.drop_duplicates("pid").set_index("pid")["class"]
        parts = []
        for arrays, keys, pids in iter_patches(fp, win, args.windows_root, args.points, args.seed, args.chunk):
            labels = cls.loc[pids].to_numpy() - 1
            probs = teacher.predict(keys, arrays, labels)
            parts.append(pd.DataFrame({"pid": pids, "p": probs[np.arange(len(pids)), labels]}))
            logger.info(f"  scored {sum(len(x) for x in parts):,} patches")
        df = pd.concat(parts, ignore_index=True)
        out = df.groupby("pid").agg(p_label=("p", "mean"), n_patches=("p", "size")).reset_index()
        out = out.merge(fp.drop_duplicates("pid")[["pid", "class", "year", "aoi"]], on="pid", how="left")
    out["tau"] = out["class"].astype(int).map(taus)
    out["vetoed"] = (out.p_label < out.tau) & ~out["class"].astype(int).isin(args.exempt_classes)
    if args.exempt_classes:
        logger.info(f"exempt from the veto: LCZ {args.exempt_classes}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    rate = out.groupby("year").vetoed.mean().round(3).to_dict()
    by_cls = out.groupby("class").vetoed.mean().round(3).to_dict()
    logger.info(f"vetoed {int(out.vetoed.sum()):,} / {len(out):,} scored train polygons "
                f"({out.vetoed.mean():.3f}); by label year {rate}; by class {by_cls}; "
                f"unscored (no usable patch) {fp.pid.nunique() - len(out):,} -> kept")


if __name__ == "__main__":
    main()
