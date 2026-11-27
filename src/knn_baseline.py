"""Non-parametric baselines (cosine-kNN / per-class GMM density) on pooled So2Sat patch embeddings.

Features are extracted from pre-computed embedding .npy patches via global
average pooling (or mean+std concatenation), cached to disk, z-score
normalised using training-set statistics, then classified either by majority
vote over the k nearest training neighbours (cosine distance) or by a
LUCERA-style generative rule: one GaussianMixture per LCZ class fitted in
embedding space, prediction = argmax_c log p(x|c) + log P(c).

Both classifiers are also evaluated on the validation split (val_* metrics):
select hyperparameters (--knn-k, --gmm-*, --pca-dim) on val, report test once.

Linear probe training now lives in the main pipeline:
    python src/patch_classification.py --family linear_probe ...
(use --arch mean_std for mean+std pooling). ROI inference for those
checkpoints goes through infer_roi.py --model-type linear_probe.

Example (per-city, AlphaEarth):
    python src/knn_baseline.py \\
        --so2sat-dir /maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4 \\
        --cities-dir /maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4/cities \\
        --cities Nairobi \\
        --output-name AlphaEarth --year 2017 \\
        --embedding-name alpha_earth \\
        --pooling gap --knn-k 20 \\
        --output-dir /maps/acz25/phd-thesis-data/output/lcz-classification/dl

Example (global split, seamless — dequantize applied automatically):
    python src/knn_baseline.py \\
        --so2sat-dir /maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4 \\
        --global-split \\
        --cities-dir /maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4/cities \\
        --output-name Seamless --year 2017 \\
        --embedding-name seamless \\
        --pooling mean_std \\
        --output-dir /maps/acz25/phd-thesis-data/output/lcz-classification/dl

Example (per-class GMM density classifier, Tessera v1.1):
    python src/knn_baseline.py \\
        --so2sat-dir /maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4 \\
        --cities-dir /maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4/cities \\
        --cities Nairobi \\
        --output-name GeoTessera_v1.1 --year 2017 \\
        --embedding-name tesserav1.1 \\
        --pooling gap \\
        --classifier gmm --gmm-components 3 \\
        --output-dir /maps/acz25/phd-thesis-data/output/lcz-classification/dl
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb
from loguru import logger
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

_src = Path(__file__).parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from datasets.registry import available_embeddings, get_nodata_predicate, resolve_embedding_name
from datasets.so2sat import build_so2sat_items
from utils.constants import lcz_dict
from utils.pooling_features import (
    POOLING_RECIPES,
    compose_features,
    extract_blocks_and_cache,
    feature_dim as recipe_feature_dim,
    masked_cache_key,
    pool_blocks,
    recipe_blocks,
)
from utils.runtime import init_run, resolve_dequantize


# ── Feature extraction ────────────────────────────────────────────────────────

def _pool(arr: np.ndarray, pooling: str, valid: np.ndarray | None = None) -> np.ndarray:
    """Apply spatial pooling to (C, H, W) float32 → 1-D feature vector.

    Delegates to ``utils.pooling_features``, which owns the block vocabulary.
    ``gap`` and ``mean_std`` keep their historical layouts exactly — existing
    caches and every linear-probe checkpoint depend on that.
    """
    blocks = recipe_blocks(pooling)
    got = pool_blocks(arr, blocks, valid=valid)
    return np.concatenate([got[b] for b in blocks]) if len(blocks) > 1 else got[blocks[0]]


def extract_and_cache(
    items: list[tuple],
    pooling: str,
    dequantize_fn,
    cache_dir: Path,
    cache_key: str,
    no_cache: bool = False,
    *,
    nodata_predicate=None,
    workers: int = 1,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Extract and cache pooled features for all splits.

    Returns:
        feats:  {"train": (N,D), "val": (N,D), "test": (N,D)}
        labels: {"train": (N,), "val": (N,), "test": (N,)}
        mean:   (D,) — training-set feature mean
        std:    (D,) — training-set feature std

    Features are composed from the per-block caches written by
    ``utils.pooling_features.extract_blocks_and_cache``, so adding a recipe costs
    a column slice rather than another pass over the npy tree.

    The legacy ``{cache_key}_{split}_feats.npy`` layout is still read *and*
    written for the two historical unmasked recipes, so caches produced before
    the block split keep loading byte-for-byte.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    stats_path = cache_dir / f"{cache_key}_stats.npz"
    splits = ("train", "val", "test")
    blocks = recipe_blocks(pooling)
    legacy_layout = pooling in ("gap", "mean_std") and nodata_predicate is None

    def _cache_paths(s: str):
        return (
            cache_dir / f"{cache_key}_{s}_feats.npy",
            cache_dir / f"{cache_key}_{s}_labels.npy",
        )

    all_cached = (
        legacy_layout
        and not no_cache
        and stats_path.exists()
        and all(fp.exists() and lp.exists() for fp, lp in (_cache_paths(s) for s in splits))
    )

    if all_cached:
        logger.info(f"Loading feature cache ({cache_key}) from {cache_dir}")
        feats = {s: np.load(_cache_paths(s)[0]) for s in splits}
        labels = {s: np.load(_cache_paths(s)[1]) for s in splits}
        stats = np.load(stats_path)
        return feats, labels, stats["mean"], stats["std"]

    logger.info(
        f"Extracting features (pooling={pooling}, blocks={list(blocks)}, "
        f"masked={nodata_predicate is not None}) …"
    )
    # Blocks are recipe-independent, so strip the pooling suffix from the key:
    # `gap` and `ring` then share one `mean` cache instead of pooling it twice.
    stem = cache_key[: -len(pooling) - 1] if cache_key.endswith(f"_{pooling}") else cache_key
    block_key = masked_cache_key(stem, nodata_predicate is not None)
    extract_blocks_and_cache(
        items, blocks, dequantize_fn, cache_dir, block_key,
        nodata_predicate=nodata_predicate, workers=workers, no_cache=no_cache,
        splits=splits,
    )

    feats: dict[str, np.ndarray] = {}
    labels_out: dict[str, np.ndarray] = {}
    for s in splits:
        feats[s] = compose_features(cache_dir, block_key, pooling, s).astype(np.float32)
        labels_out[s] = np.load(cache_dir / f"{block_key}_{s}_labels.npy")
        if feats[s].shape[0]:
            logger.info(f"  {s}: {feats[s].shape[0]} patches, dim={feats[s].shape[1]}")
        if legacy_layout:
            fp, lp = _cache_paths(s)
            np.save(fp, feats[s])
            np.save(lp, labels_out[s])

    mean = feats["train"].mean(axis=0)
    std = feats["train"].std(axis=0)
    np.savez(stats_path, mean=mean, std=std)
    logger.info(f"Stats saved → {stats_path.name}")

    return feats, labels_out, mean, std


def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / (std + 1e-8)


# ── kNN ───────────────────────────────────────────────────────────────────────

def run_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int = 20,
    n_jobs: int = 4,
) -> np.ndarray:
    """L2-normalise, cosine-kNN, majority vote over k neighbours.

    ``n_jobs`` defaults to 4 because a brute cosine search on a large reference
    set can otherwise overflow OpenBLAS's thread count on this host. That cap is
    expensive when it is not needed: measured on 24k queries against 40k
    references, n_jobs=4 takes 387 s and n_jobs=24 takes 46 s. Callers that
    already control the thread environment should raise it.
    """
    def _l2(X: np.ndarray) -> np.ndarray:
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    nbrs = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute",
                            n_jobs=n_jobs)
    nbrs.fit(_l2(X_train))
    _, indices = nbrs.kneighbors(_l2(X_test))  # (N_test, k)

    neighbor_labels = y_train[indices]          # (N_test, k)
    preds = np.empty(len(X_test), dtype=np.int64)
    for i in range(len(X_test)):
        valid_nl = neighbor_labels[i][neighbor_labels[i] >= 0]
        if valid_nl.size == 0:
            preds[i] = -1
        else:
            counts = np.bincount(valid_nl.astype(np.intp))
            preds[i] = int(counts.argmax())
    return preds


# ── GMM density classifier ────────────────────────────────────────────────────

LOG_FLOOR = -1e30  # score for classes with no fitted GMM


def fit_gmm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int = 17,
    n_components: int = 3,
    covariance_type: str = "diag",
    reg_covar: float = 1e-4,
    prior: str = "uniform",
    pca_dim: int = 0,
    seed: int = 42,
) -> dict:
    """Fit one GaussianMixture per class (plus optional PCA-whitening).

    Returns a dict {"models": list[GaussianMixture | None], "log_priors": (C,),
    "pca": PCA | None} consumed by predict_gmm. models[c] is None for classes
    with fewer than 2 training samples.
    """
    pca = None
    if pca_dim > 0:
        pca = PCA(n_components=pca_dim, whiten=True, random_state=seed)
        X_train = pca.fit_transform(X_train)
        logger.info(
            f"  PCA: dim {pca.n_features_in_} → {pca_dim}"
            f" (explained var {pca.explained_variance_ratio_.sum():.3f})"
        )

    mask = y_train >= 0
    counts = np.bincount(y_train[mask].astype(np.intp), minlength=num_classes)
    if counts.sum() == 0:
        logger.warning("No labelled training samples — all predictions will be -1")

    models: list[GaussianMixture | None] = [None] * num_classes
    log_priors = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        n_c = int(counts[c])
        if n_c < 2:  # GaussianMixture needs ≥2 samples even for one component
            logger.info(f"  class {c + 1}: n={n_c} — skipped")
            continue
        # ≥10 samples per component (also satisfies sklearn's n_samples ≥ n_components)
        k_c = min(n_components, max(1, n_c // 10))
        gm = GaussianMixture(
            n_components=k_c,
            covariance_type=covariance_type,
            reg_covar=reg_covar,
            max_iter=200,
            init_params="kmeans",
            random_state=seed,
        )
        gm.fit(X_train[mask & (y_train == c)])
        models[c] = gm
        if prior == "empirical":
            log_priors[c] = float(np.log(n_c / counts.sum()))
        logger.info(f"  class {c + 1}: n={n_c} components={k_c}")

    return {"models": models, "log_priors": log_priors, "pca": pca}


def predict_gmm(fitted: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classify X with fitted per-class GMMs: argmax_c log p(x|c) + log P(c).

    Returns:
        preds:     (N,) int64 — -1 if no class could be fitted
        log_joint: (N, num_classes) float32 — log p(x|c) + log P(c),
                   LOG_FLOOR for classes without a fitted GMM
    """
    if fitted["pca"] is not None:
        X = fitted["pca"].transform(X)

    num_classes = len(fitted["models"])
    log_joint = np.full((len(X), num_classes), LOG_FLOOR, dtype=np.float64)
    for c, gm in enumerate(fitted["models"]):
        if gm is not None:
            log_joint[:, c] = gm.score_samples(X) + fitted["log_priors"][c]

    if all(gm is None for gm in fitted["models"]):
        preds = np.full(len(X), -1, dtype=np.int64)
    else:
        preds = log_joint.argmax(axis=1).astype(np.int64)
    return preds, log_joint.astype(np.float32)


# ── Evaluation ────────────────────────────────────────────────────────────────

def _eval_and_save(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    method: str,
    num_classes: int,
    run_dir: Path,
    use_wandb: bool,
    loss: float | None = None,
    split: str = "test",
) -> dict[str, float]:
    valid = y_true != -1
    yt, yp = y_true[valid], y_pred[valid]

    oa = float(accuracy_score(yt, yp))
    f1_macro = float(f1_score(yt, yp, average="macro", zero_division=0))
    f1_micro = float(f1_score(yt, yp, average="micro", zero_division=0))
    try:
        kappa = float(cohen_kappa_score(yt, yp))
    except Exception:
        kappa = float("nan")

    prec, rec, f1_per, support = precision_recall_fscore_support(
        yt, yp, labels=list(range(num_classes)), average=None, zero_division=0,
    )
    acc_macro = float(np.mean(rec))  # mean per-class recall = macro accuracy

    logger.info(
        f"[{method}/{split}] OA={oa:.4f}  Acc_macro={acc_macro:.4f}"
        f"  F1_macro={f1_macro:.4f}  F1_micro={f1_micro:.4f}  Kappa={kappa:.4f}"
    )

    # Per-class metrics CSV
    cls_csv = run_dir / f"per_class_metrics_{split}_{method}.csv"
    with cls_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class_id", "class_name", "precision", "recall", "f1", "support"])
        for i in range(num_classes):
            cid = i + 1
            cname = lcz_dict.get(cid, {}).get("name", str(cid))
            w.writerow([cid, cname, f"{prec[i]:.4f}", f"{rec[i]:.4f}", f"{f1_per[i]:.4f}", int(support[i])])

    # Confusion matrix
    present = sorted(set(yt.tolist()) | set(yp.tolist()))
    display_labels = [lcz_dict.get(l + 1, {}).get("name", str(l + 1)) for l in present]
    cm = confusion_matrix(yt, yp, labels=present)

    cm_csv = run_dir / f"{split}_confusion_matrix_{method}.csv"
    with cm_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true\\pred"] + display_labels)
        for row_label, row in zip(display_labels, cm):
            w.writerow([row_label] + list(row))

    fig, ax = plt.subplots(figsize=(13, 11))
    ConfusionMatrixDisplay(cm).plot(
        ax=ax, colorbar=True, xticks_rotation=45,
    )
    from training.evaluate import style_lcz_ticklabels
    style_lcz_ticklabels(ax, [l + 1 for l in present])
    ax.set_title(f"{split.capitalize()} Confusion Matrix — {method}")
    plt.tight_layout()
    cm_png = run_dir / f"{split}_confusion_matrix_{method}.png"
    fig.savefig(cm_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Confusion matrix → {cm_png.name}")

    if use_wandb and wandb.run:
        per_cls_acc = np.array([
            float(accuracy_score(yt[yt == i], yp[yt == i])) if (yt == i).any() else 0.0
            for i in range(num_classes)
        ])
        log_dict = {
            f"{split}_oa":        oa,
            f"{split}_acc_macro": acc_macro,
            f"{split}_f1_macro":  f1_macro,
            f"{split}_f1_micro":  f1_micro,
            f"{split}_kappa":     kappa,
            f"{split}_confusion_matrix": wandb.Image(str(cm_png)),
        }
        if loss is not None:
            log_dict[f"{split}_loss"] = loss
        wandb.log(log_dict)
        from utils.wandb import log_per_class_metrics
        log_per_class_metrics(per_cls_acc, f1_per, num_classes, prefix=split)

    return {"oa": oa, "acc_macro": acc_macro, "f1_macro": f1_macro, "f1_micro": f1_micro, "kappa": kappa}


def _per_city_oa(
    test_items: list[tuple],
    y_pred: np.ndarray,
    cities_dir: Path | None,
    method: str,
    run_dir: Path,
) -> None:
    if cities_dir is None:
        return

    pid_to_idx: dict[str, int] = {}
    for idx, (path, _, _) in enumerate(test_items):
        stem = path.stem
        pid = stem[len("patch_"):] if stem.startswith("patch_") else stem
        pid_to_idx[pid] = idx

    rows = []
    for city_dir in sorted(cities_dir.iterdir()):
        if not city_dir.is_dir():
            continue
        city = city_dir.name
        gpkg = city_dir / f"patches_reference_{city}_split.gpkg"
        if not gpkg.exists():
            continue
        try:
            sdf = gpd.read_file(gpkg)
        except Exception as e:
            logger.warning(f"  {city}: could not read split GPKG — {e}")
            continue
        test_pids = [
            str(row["patch_id"]) for _, row in sdf.iterrows()
            if str(row.get("split", "")) == "test"
        ]
        indices = [pid_to_idx[pid] for pid in test_pids if pid in pid_to_idx]
        if not indices:
            continue
        yt = np.array([test_items[i][1] for i in indices])
        yp = y_pred[np.array(indices)]
        valid = yt != -1
        if valid.sum() == 0:
            continue
        city_oa = float(accuracy_score(yt[valid], yp[valid]))
        rows.append((city, int(valid.sum()), city_oa))

    rows.sort(key=lambda r: r[1], reverse=True)
    city_csv = run_dir / f"per_city_oa_{method}.csv"
    with city_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["city", "n_test_patches", "oa"])
        for city, n, oa in rows:
            w.writerow([city, n, f"{oa:.4f}"])
    logger.info(f"  Per-city OA ({len(rows)} cities) → {city_csv.name}")


def _append_summary(summary_csv: Path, row: dict) -> None:
    fieldnames = [
        "run_name", "date", "method", "embedding", "cities", "split_mode",
        "pooling", "class_weights", "feature_dim",
        "train_n", "val_n", "test_n",
        "val_oa", "val_f1_macro", "val_kappa",
        "test_oa", "test_f1_macro", "test_kappa",
    ]
    summary_csv.parent.mkdir(parents=True, exist_ok=True)

    # Migrate files written before the val_* columns existed (old rows get blanks)
    if summary_csv.exists():
        with summary_csv.open(newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != fieldnames:
                old_rows = list(reader)
                with summary_csv.open("w", newline="") as out:
                    w = csv.DictWriter(out, fieldnames=fieldnames, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(old_rows)
                logger.info(f"Migrated {summary_csv.name} to new column layout ({len(old_rows)} rows)")

    write_header = not summary_csv.exists()
    with summary_csv.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)
    logger.info(f"Summary appended → {summary_csv}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cosine-kNN baseline on pooled So2Sat patch embeddings."
    )

    g = parser.add_argument_group("Data")
    g.add_argument("--so2sat-dir", required=True, type=Path,
                   help="Root So2Sat directory with training/validation/testing subfolders.")
    g.add_argument("--global-split", action="store_true",
                   help="Use patches_reference_rxr.gpkg global split instead of per-city GPKGs.")
    g.add_argument("--global-gpkg", type=Path, default=None,
                   help="Path to global GPKG (default: {so2sat_dir}/patches_reference_rxr.gpkg).")
    g.add_argument("--cities-dir", required=False, default=None, type=Path,
                   help="Directory of per-city subfolders (required unless --global-split).")
    g.add_argument("--cities", nargs="+", default=None,
                   help="City names to include.")
    g.add_argument("--output-name", required=True,
                   help="Embedding subfolder name (e.g. AlphaEarth, GeoTessera).")
    g.add_argument("--year", required=True, help="Year subfolder (e.g. 2017).")
    g.add_argument("--label-col", default="LCZ_class")
    g.add_argument("--embedding-name", type=resolve_embedding_name, required=True,
                   choices=available_embeddings(),
                   help="Embedding type — controls auto-dequantization. "
                        "Deprecated and pending entries are excluded (PLAN-v3).")
    g.add_argument("--dequantize", action="store_true",
                   help="Force dequantize (auto-applied for alpha_earth_coop and seamless).")

    g = parser.add_argument_group("Features")
    g.add_argument("--pooling", choices=sorted(POOLING_RECIPES), default="gap",
                   help="Spatial pooling recipe. gap = global average; mean_std = mean+std; "
                        "center = focal pixel; quantile = per-channel p10/p50/p90; "
                        "ring = mean + centre/surround means; rich = every block.")
    g.add_argument("--nodata-mask", action="store_true",
                   help="Exclude nodata pixels from pooling (registry sentinel + NaN). "
                        "Off by default so existing caches stay valid; strongly "
                        "recommended for alpha_earth_coop and required for --pooling center.")
    g.add_argument("--pool-workers", type=int, default=1,
                   help="Processes for the pooling pass. Pooling is CPU-bound, so this "
                        "is where the wall-clock goes on the big embeddings.")
    g.add_argument("--cache-dir", type=Path, default=None,
                   help="Feature cache directory (default: {output_dir}/cache).")
    g.add_argument("--no-cache", action="store_true", help="Ignore and overwrite existing cache.")

    g = parser.add_argument_group("Classifier")
    g.add_argument("--num-classes", type=int, default=17)
    g.add_argument("--classifier", choices=["knn", "gmm"], default="knn",
                   help="knn = cosine-kNN majority vote; gmm = per-class GMM density.")
    g.add_argument("--knn-k", type=int, default=20)
    g.add_argument("--gmm-components", type=int, default=3,
                   help="Max GMM components per class (capped at n_samples//10 for rare classes).")
    g.add_argument("--gmm-covariance-type", default="diag",
                   choices=["diag", "full", "tied", "spherical"],
                   help="diag is the high-dim default; full is viable with --pca-dim.")
    g.add_argument("--gmm-reg-covar", type=float, default=1e-4)
    g.add_argument("--gmm-prior", choices=["uniform", "empirical"], default="uniform",
                   help="uniform = balanced generative classifier (favours macro-F1).")
    g.add_argument("--pca-dim", type=int, default=0,
                   help="PCA(whiten) pre-reduction fitted on train features; 0 = off.")

    g = parser.add_argument_group("Output")
    g.add_argument("--output-dir", required=True, type=Path)
    g.add_argument("--run-name", default=None)
    g.add_argument("--wandb-project", default="lcz-classification-dl")
    g.add_argument("--wandb-entity", default="phd-thesis-team")
    g.add_argument("--no-wandb", action="store_true")
    g.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Dequantize (auto-applied for coop and seamless) ───────────────────────
    dequantize_fn, in_channels_override = resolve_dequantize(
        args.embedding_name, force=args.dequantize
    )

    # ── Item lists ────────────────────────────────────────────────────────────
    all_items, city_dirs = build_so2sat_items(
        args.so2sat_dir, args.output_name, args.year,
        global_split=args.global_split,
        global_gpkg=args.global_gpkg,
        cities_dir=args.cities_dir,
        cities=args.cities,
        label_col=args.label_col,
    )
    city_names = [d.name for d in city_dirs]
    split_mode = "global" if args.global_split else "grid"

    split_counts = {s: sum(1 for it in all_items if it.split == s) for s in ("train", "val", "test")}
    logger.info(f"Total patches: {len(all_items)}  splits: {split_counts}")

    # ── Channel count ─────────────────────────────────────────────────────────
    in_channels = int(np.load(all_items[0].path, mmap_mode="r").shape[0])
    if in_channels_override is not None:
        in_channels = in_channels_override
    feature_dim = recipe_feature_dim(args.pooling, in_channels)
    logger.info(f"in_channels={in_channels}  feature_dim={feature_dim}")

    # ── Feature extraction + cache ────────────────────────────────────────────
    _run_label = "global" if args.global_split else "_".join(city_names[:3])
    cache_dir = args.cache_dir or (args.output_dir / "cache")
    cache_key = f"{_run_label}_{args.output_name}_{args.pooling}"

    feats, labels_dict, feat_mean, feat_std = extract_and_cache(
        all_items, args.pooling, dequantize_fn, cache_dir, cache_key, no_cache=args.no_cache,
        nodata_predicate=(get_nodata_predicate(args.embedding_name)
                          if args.nodata_mask else None),
        workers=args.pool_workers,
    )

    # ── Normalisation ─────────────────────────────────────────────────────────
    X_train = normalize(feats["train"], feat_mean, feat_std)
    X_val   = normalize(feats["val"],   feat_mean, feat_std)
    X_test  = normalize(feats["test"],  feat_mean, feat_std)
    y_train = labels_dict["train"]
    y_val   = labels_dict["val"]
    y_test  = labels_dict["test"]

    # ── WandB ─────────────────────────────────────────────────────────────────
    if args.classifier == "knn":
        clf_cfg = dict(knn_k=args.knn_k)
        default_name = f"knn_{args.output_name}_{_run_label}"
    else:
        clf_cfg = dict(
            gmm_components=args.gmm_components,
            covariance_type=args.gmm_covariance_type,
            reg_covar=args.gmm_reg_covar,
            prior=args.gmm_prior,
            pca_dim=args.pca_dim,
        )
        default_name = (
            f"gmm-c{args.gmm_components}-{args.gmm_covariance_type}-{args.gmm_prior}"
            f"_{args.output_name}_{_run_label}"
        )

    run_cfg = dict(
        task=args.classifier,
        embedding=args.output_name,
        embedding_name=args.embedding_name,
        cities="all_so2sat" if args.global_split else city_names,
        year=args.year,
        split_mode=split_mode,
        pooling=args.pooling,
        feature_dim=feature_dim,
        **clf_cfg,
        **{f"{s}_patches": split_counts[s] for s in ("train", "val", "test")},
    )

    run_dir = init_run(
        args.output_dir, run_cfg, args.run_name,
        default_name=default_name,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        no_wandb=args.no_wandb,
    )

    test_items = [(it.path, it.label, it.split) for it in all_items if it.split == "test"]

    # ── Classifier ────────────────────────────────────────────────────────────
    # Val predictions are reported alongside test so hyperparameter sweeps
    # (--knn-k, --gmm-*) can select on val_* metrics without touching test.
    if args.classifier == "knn":
        logger.info(f"Running kNN (k={args.knn_k}) …")
        val_preds = run_knn(X_train, y_train, X_val, k=args.knn_k) if len(X_val) else None
        preds = run_knn(X_train, y_train, X_test, k=args.knn_k)
    else:
        logger.info(
            f"Fitting per-class GMM (components={args.gmm_components},"
            f" cov={args.gmm_covariance_type}, prior={args.gmm_prior},"
            f" pca_dim={args.pca_dim}) …"
        )
        fitted = fit_gmm(
            X_train, y_train,
            num_classes=args.num_classes,
            n_components=args.gmm_components,
            covariance_type=args.gmm_covariance_type,
            reg_covar=args.gmm_reg_covar,
            prior=args.gmm_prior,
            pca_dim=args.pca_dim,
            seed=args.seed,
        )
        val_preds = None
        if len(X_val):
            val_preds, val_log_joint = predict_gmm(fitted, X_val)
            np.save(run_dir / "val_log_joint_gmm.npy", val_log_joint)
        preds, log_joint = predict_gmm(fitted, X_test)
        np.save(run_dir / "test_log_joint_gmm.npy", log_joint)
        logger.info("  Per-class log-joint matrices → {val,test}_log_joint_gmm.npy")
        if not args.no_wandb and wandb.run:
            wandb.log({"test_mean_max_log_density": float(log_joint.max(axis=1).mean())})

    val_metrics = None
    if val_preds is not None:
        val_metrics = _eval_and_save(
            y_val, val_preds, args.classifier, args.num_classes, run_dir,
            not args.no_wandb, split="val",
        )
    metrics = _eval_and_save(
        y_test, preds, args.classifier, args.num_classes, run_dir, not args.no_wandb,
    )
    _per_city_oa(test_items, preds, args.cities_dir, args.classifier, run_dir)

    # ── Summary CSV ───────────────────────────────────────────────────────────
    _append_summary(
        args.output_dir / "results" / "summary.csv",
        {
            "run_name": run_dir.name,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "method": args.classifier,
            "embedding": args.output_name,
            "cities": "all_so2sat" if args.global_split else "_".join(city_names[:5]),
            "split_mode": split_mode,
            "pooling": args.pooling,
            "class_weights": "none",
            "feature_dim": feature_dim,
            "train_n": split_counts["train"],
            "val_n": split_counts["val"],
            "test_n": split_counts["test"],
            "val_oa": f"{val_metrics['oa']:.4f}" if val_metrics else "",
            "val_f1_macro": f"{val_metrics['f1_macro']:.4f}" if val_metrics else "",
            "val_kappa": f"{val_metrics['kappa']:.4f}" if val_metrics else "",
            "test_oa": f"{metrics['oa']:.4f}",
            "test_f1_macro": f"{metrics['f1_macro']:.4f}",
            "test_kappa": f"{metrics['kappa']:.4f}",
        },
    )

    if not args.no_wandb and wandb.run:
        wandb.finish()

    logger.info(f"Run complete. Outputs in {run_dir}")


if __name__ == "__main__":
    main()
