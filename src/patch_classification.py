"""Patch-level classification on So2Sat patches.

Any classification family in the models registry can be trained
(``--family``: resnet, efficientnet, convnext, densenet, mobilenet, vit,
aspp, mlp, shallow_cnn, ...).

Three split modes:

  Per-city (default): specify --cities-dir and --cities.
    Uses patches_reference_{city}_split.gpkg (grid-based split column: train/val/test).

  Global (--global-split): uses patches_reference_rxr.gpkg directly.
    The 'dataset' column (training/validation/testing) defines the split — no
    city selection needed, every patch in the GeoPackage is included.
    --split-col reads the split from another column of that GeoPackage
    instead, which is how custom splits (leave-one-city-out, region-
    stratified, k-fold) are expressed. 'dataset' must keep its original value:
    it also names the on-disk directory, and patch_ids collide across those.

  Hybrid (--orig-test): grid-based train/val from the per-city GeoPackages,
    test set = the original So2Sat testing patches (comparable to the global
    benchmark without its training split).

Class imbalance / SSL levers: --class-weights, --sampler, --logit-adjustment,
--mixup-alpha, and --pseudo-gpkg (noisy-student pseudo-labels with per-sample
loss weights). Multiple --output-name/--embedding-name pairs fuse embeddings
by channel concatenation.

Label convention: LCZ_class 1-17 → 0-16 (class index)

Example (single city, Tessera v1.1 global):
    python src/patch_classification.py \\
        --so2sat-dir /maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4 \\
        --cities-dir /maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4/cities \\
        --cities Nairobi \\
        --output-name GeoTessera_v1.1_global --year 2017 \\
        --preset small --patch-size 32 \\
        --batch-size 64 --num-workers 4 --max-epochs 50 \\
        --embedding-name tesserav1.1_cambridge \\
        --embedding-dir /tessera/v1.1 \\
        --output-dir /maps/acz25/phd-thesis-data/output/lcz-classification/dl

Example (global split, AlphaEarthCoop):
    python src/patch_classification.py \\
        --so2sat-dir /maps/acz25/phd-thesis-data/input/So2Sat-LCZ42/v4 \\
        --global-split \\
        --output-name AlphaEarthCoop --year 2017 \\
        --preset large --patch-size 32 \\
        --batch-size 256 --num-workers 8 --max-epochs 50 \\
        --embedding-name alpha_earth_coop \\
        --embedding-dir /maps/acz25/phd-thesis-data/input/Google/AlphaEarth/coop \\
        --output-dir /maps/acz25/phd-thesis-data/output/lcz-classification/dl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import wandb
from loguru import logger

# ── src/ must be on sys.path (run from repo root) ────────────────────────────

_src = Path(__file__).parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from datasets.channel_stats import compute_channel_stats, stats_cache_path
from datasets.registry import available_embeddings, get_nodata_predicate, provenance, resolve_embedding_name
from datasets.so2sat import PatchDataModule, build_so2sat_items, manifest_sha256
from models import build_model, resolve_arch
from training import (
    LCZResNetModule,
    evaluate_classification,
    run_training_loop,
)
from utils.cli import (
    add_inference_args,
    add_logging_args,
    add_model_args,
    add_training_args,
    resolve_overlap,
)
from utils.runtime import (
    detect_in_channels,
    init_run,
    load_checkpoint_weights,
    resolve_dequantize,
    resolve_device,
    run_city_inference,
)
from utils.adapt import (
    add_adaptation_args,
    apply_freeze,
    limit_shots_per_class,
    load_init_weights,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a patch classifier on So2Sat patches. Split modes: "
                    "per-city grid (default), --global-split (original So2Sat "
                    "split), or --orig-test (grid train/val + original test set)."
    )

    # ── Data ──────────────────────────────────────────────────────────────────
    g = parser.add_argument_group("Data")
    g.add_argument("--so2sat-dir", required=True, type=Path,
                   help="Root So2Sat directory that contains the "
                        "training/validation/testing subfolders with patch npy files.")
    g.add_argument("--global-split", action="store_true",
                   help="Use the global patches_reference_rxr.gpkg with its original "
                        "training/validation/testing split instead of per-city split GeoPackages.")
    g.add_argument("--global-gpkg", type=Path, default=None,
                   help="Path to global patches GPKG "
                        "(default: {so2sat_dir}/patches_reference_rxr.gpkg). "
                        "Only used with --global-split.")
    g.add_argument("--split-col", default=None,
                   help="Read the train/val/test assignment from this column of "
                        "the global GPKG instead of 'dataset' (--global-split "
                        "only). Values may be training/validation/testing or "
                        "train/val/test. Use this for custom splits (LOCO, "
                        "region-stratified, k-fold): 'dataset' must keep its "
                        "original value because it also names the on-disk "
                        "directory, and patch_ids collide across those dirs.")
    g.add_argument("--orig-test", action="store_true",
                   help="Hybrid split: train/val come from the per-city grid split "
                        "(grid-test-cell patches fold into train) but the test set is "
                        "the original So2Sat testing patches. Trains on ALL cities; "
                        "--cities selects inference cities only. Mutually exclusive "
                        "with --global-split.")
    g.add_argument("--cities-dir", required=False, default=None, type=Path,
                   help="Directory containing one subfolder per city "
                        "(each must have patches_reference_{city}_split.gpkg). "
                        "Required unless --global-split is set.")
    g.add_argument("--cities", nargs="+", default=None,
                   help="City names to include. In per-city mode: selects cities for training. "
                        "In global-split mode: selects cities for post-training inference only.")
    g.add_argument("--output-name", required=True, nargs="+",
                   help="Embedding name(s) used as subfolder in the So2Sat patch dirs "
                        "(e.g. AlphaEarth or GeoTessera). Multiple names fuse the "
                        "embeddings by channel concatenation (must pair 1:1 with "
                        "--embedding-name).")
    g.add_argument("--year", required=True,
                   help="Year subfolder (e.g. 2017).")
    g.add_argument("--label-col", default="LCZ_class",
                   help="Column name for LCZ class in the split GDF (default: LCZ_class).")

    # ── Model ─────────────────────────────────────────────────────────────────
    g = add_model_args(parser, "classification", default_family="resnet")
    g.add_argument("--arch", default=None,
                   help="Override: any timm model name.")
    g.add_argument("--patch-size", type=int, default=32,
                   help="Resize patches to this square size before feeding the model (default: 32).")
    g.add_argument("--sub-patch-size", type=int, default=None,
                   help="If set, sample sub-patches of this size (pixels) from each parent patch "
                        "instead of using the full patch. Sub-patches inherit the parent label.")
    g.add_argument("--sub-patch-stride", type=int, default=None,
                   help="Stride (pixels) for sub-patch sampling (default: sub-patch-size, "
                        "i.e. non-overlapping).")
    g.add_argument("--head-dropout", type=float, default=0.0,
                   help="Dropout before the final FC layer (default: 0.0).")
    g.add_argument("--normalize", choices=["none", "channel"], default="channel",
                   help="Per-channel input standardisation using train-split "
                        "statistics over valid pixels (default: channel). 'none' "
                        "reproduces the pre-Phase-1 unnormalised path.")
    g.add_argument("--stats-sample", type=int, default=20000,
                   help="Patches sampled to estimate channel statistics (default: 20000).")
    g.add_argument("--packed-dir", type=Path, default=None,
                   help="Read patches from memory-mapped shards written by "
                        "src/pack_patches.py instead of one file per patch. "
                        "Falls back to the per-file path for any patch not in "
                        "the pack.")
    g.add_argument("--recompute-stats", action="store_true",
                   help="Ignore any cached channel statistics and recompute them.")
    g.add_argument("--nodata-mode", choices=["zero", "mask"], default="mask",
                   help="How to treat per-family nodata sentinels (see "
                        "datasets.registry.get_nodata_predicate): 'mask' emits a "
                        "'valid' channel and fills invalid pixels, 'zero' keeps the "
                        "pre-Phase-1 behaviour of passing them straight through "
                        "(default: mask).")
    g.add_argument("--max-invalid-frac", type=float, default=1.0,
                   help="Drop patches whose nodata fraction exceeds this, from "
                        "training AND evaluation. Fractions are read from the "
                        "Task 1.75.1 parquet (--invalid-frac-parquet). Default "
                        "1.0 keeps everything and is an exact no-op.")
    g.add_argument("--invalid-frac-parquet", type=Path, default=None,
                   help="Per-patch nodata fractions written by "
                        "src/diagnostics/nodata_population.py (default: "
                        "diagnostics/invalid_fraction.parquet). Only read when "
                        "--max-invalid-frac < 1.")
    g.add_argument("--min-native-frac", type=float, default=0.0,
                   help="Drop patches built from less than this fraction of "
                        "native-resolution pixels, from training AND "
                        "evaluation. Fractions are read from the "
                        "native_frac_<family> columns of --patch-manifest "
                        "(default: diagnostics/patch_manifest_v1.parquet). "
                        "Default 0.0 keeps everything and is an exact no-op; "
                        "Rev A's Arm B uses 0.5.")
    g.add_argument("--patch-manifest", type=Path, default=None,
                   help="Task 2.0 common manifest "
                        "(src/diagnostics/patch_manifest.py): restricts train, "
                        "val AND test to the patches every in-scope family "
                        "holds, so a cross-family comparison runs on one "
                        "population. Unset = each family's own native coverage.")

    # ── Training ──────────────────────────────────────────────────────────────
    g = add_training_args(parser, batch_size=64)
    g.add_argument("--class-weights", choices=["none", "inv_freq", "sqrt_inv_freq"],
                   default="none",
                   help="Per-class CE weights from train-split frequencies (default: none).")
    g.add_argument("--noise-sigma", type=float, default=0.05,
                   help="Gaussian augmentation noise, in units of the normalised "
                        "per-channel std (default: 0.05, the historical value — "
                        "untuned; 0 disables).")
    g.add_argument("--noise-prob", type=float, default=0.5,
                   help="Probability of adding augmentation noise to a sample "
                        "(default: 0.5).")
    g.add_argument("--label-smoothing", type=float, default=0.0,
                   help="CE label smoothing (default: 0.0).")
    g.add_argument("--mixup-alpha", type=float, default=0.0,
                   help="Mixup Beta(alpha, alpha) on training batches (default: 0.0 = off).")
    g.add_argument("--mixup-renorm", action="store_true",
                   help="L2-renormalise mixed pixels across channels, in raw units. "
                        "Only meaningful for AlphaEarth (unit-norm 64-d embeddings); "
                        "requires --normalize channel and --mixup-alpha > 0.")
    g.add_argument("--sampler", choices=["none", "balanced", "sqrt_balanced"],
                   default="none",
                   help="Class-balanced train sampling: per-sample weight 1/count "
                        "(balanced) or 1/sqrt(count) (sqrt_balanced) of the class "
                        "(default: none).")
    g.add_argument("--logit-adjustment", type=float, default=0.0,
                   help="Tau for logit-adjusted CE (Menon et al. 2021): training loss "
                        "sees logits + tau*log(train prior); eval uses raw logits "
                        "(default: 0 = off).")
    g.add_argument("--pseudo-gpkg", type=Path, default=None,
                   help="Pseudo-label GeoPackage (generate_pseudo_labels.py output): "
                        "its patches are appended to the train split with per-sample "
                        "loss weights.")
    g.add_argument("--pseudo-weight-scale", type=float, default=1.0,
                   help="Global multiplier on the pseudo-label sample weights (default: 1.0).")
    g.add_argument("--pseudo-holdout-km", type=float, default=0.0,
                   help="Drop pseudo-labelled patches within this many km of any "
                        "validation/testing patch of the global GPKG (default 0 = keep "
                        "all, the historical behaviour). The unlabeled pool was only "
                        "de-overlapped from So2Sat, so without this the student trains "
                        "on test-city imagery; 30 removes every culture-city patch.")
    g.add_argument("--monitor", choices=["val_f1", "val_kappa"], default="val_f1",
                   help="Validation metric for checkpointing/early stopping (default: val_f1).")
    g.add_argument("--tta", action="store_true",
                   help="Test-time augmentation: average logits over flips/90° rotations.")
    g.add_argument("--warmup-epochs", type=int, default=0,
                   help="Linear LR warmup epochs before cosine decay (0 = off).")

    # ── Logging ───────────────────────────────────────────────────────────────
    add_logging_args(parser)
    add_adaptation_args(parser)

    # ── Inference ─────────────────────────────────────────────────────────────
    g = add_inference_args(parser)
    g.add_argument("--no-inference", action="store_true",
                   help="Skip the post-training full-ROI city rasters. Training "
                        "and test evaluation still run — this only drops the map "
                        "generation. In per-city mode --cities selects the "
                        "TRAINING cities, so without this flag it is impossible "
                        "to train on all 51 cities and not also rasterise all 51.")
    g.add_argument("--embedding-name", type=resolve_embedding_name, required=True, nargs="+",
                   choices=available_embeddings(),
                   help="Embedding registry key(s), one per --output-name. "
                        "Also used for infer_roi (single-embedding runs only). "
                        "Deprecated and pending entries are excluded (PLAN-v3).")

    args = parser.parse_args()
    resolve_overlap(args)
    if len(args.output_name) != len(args.embedding_name):
        parser.error("--output-name and --embedding-name must have the same length")
    fused = len(args.output_name) > 1
    if fused and args.sub_patch_size is not None:
        parser.error("--sub-patch-size is not supported with fused embeddings")
    output_label = "+".join(args.output_name)

    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.accelerator)
    logger.info(f"Device: {device}")

    # ── Item lists + dequantize ───────────────────────────────────────────────
    all_items, city_dirs = build_so2sat_items(
        args.so2sat_dir,
        args.output_name if fused else args.output_name[0],
        args.year,
        global_split=args.global_split,
        global_gpkg=args.global_gpkg,
        split_col=args.split_col,
        cities_dir=args.cities_dir,
        cities=args.cities,
        label_col=args.label_col,
        orig_test=args.orig_test,
        max_invalid_frac=args.max_invalid_frac,
        embedding_names=args.embedding_name,
        invalid_frac_parquet=args.invalid_frac_parquet,
        patch_manifest=args.patch_manifest,
        min_native_frac=args.min_native_frac,
    )
    manifest_sha = manifest_sha256(args.patch_manifest)
    n_pseudo = 0
    if args.pseudo_gpkg is not None:
        from datasets.so2sat import (build_patch_index, build_pseudo_items,
                                     merge_patch_indexes)
        indexes = [build_patch_index(args.so2sat_dir, n, args.year)
                   for n in args.output_name]
        pseudo_index = indexes[0] if not fused else merge_patch_indexes(indexes)
        pseudo_items = build_pseudo_items(
            args.pseudo_gpkg, pseudo_index, weight_scale=args.pseudo_weight_scale,
            holdout_gpkg=(args.global_gpkg or args.so2sat_dir / "patches_reference_rxr.gpkg"),
            holdout_buffer_km=args.pseudo_holdout_km,
        )
        n_pseudo = len(pseudo_items)
        all_items = all_items + pseudo_items

    # Shot budget for the per-city / few-shot arm. Applied after every other
    # item source (including --pseudo-gpkg) so "N per class" means N of whatever
    # the run would otherwise have trained on, and before split_counts so the
    # logged and W&B-recorded totals are the ones actually used.
    all_items = limit_shots_per_class(all_items, args.shots_per_class, seed=args.seed)

    split_counts = {s: sum(1 for it in all_items if it.split == s)
                    for s in ("train", "val", "test")}
    logger.info(f"Total patches: {len(all_items)}  splits: {split_counts}"
                + (f"  (incl. {n_pseudo} pseudo-labeled)" if n_pseudo else ""))

    deq = [resolve_dequantize(e, force=args.dequantize) for e in args.embedding_name]
    if fused:
        dequantize_fn = [fn for fn, _ in deq]
        first_paths = all_items[0].path
        in_channels = sum(
            detect_in_channels(p, override)
            for p, (_, override) in zip(first_paths, deq)
        )
        logger.info(f"Fused in_channels = {in_channels} ({output_label})")
    else:
        dequantize_fn, in_channels_override = deq[0]
        in_channels = detect_in_channels(all_items[0].path, in_channels_override)

    # ── DataModule ────────────────────────────────────────────────────────────
    nodata_predicate = [get_nodata_predicate(e) for e in args.embedding_name]
    if not fused:
        nodata_predicate = nodata_predicate[0]

    if args.mixup_renorm:
        if args.mixup_alpha <= 0:
            parser.error("--mixup-renorm has no effect without --mixup-alpha > 0")
        if args.normalize != "channel":
            parser.error(
                "--mixup-renorm requires --normalize channel: the renorm is applied "
                "in raw units, which means undoing the channel statistics first."
            )
        if any(e != "alpha_earth_coop" for e in args.embedding_name):
            logger.warning(
                f"--mixup-renorm with {args.embedding_name}: projecting onto the unit "
                "sphere is only meaningful for AlphaEarth, whose embeddings are "
                "unit-norm 64-d vectors. For other families this distorts the inputs."
            )

    if args.class_weights != "none" and args.logit_adjustment > 0:
        parser.error(
            "--class-weights and --logit-adjustment are mutually exclusive: both "
            "reweight the same class imbalance, one in the loss and one in the "
            "logits, so combining them double-corrects it. Pick one."
        )

    if args.class_weights != "none" and args.sampler != "none":
        logger.warning(
            f"--class-weights {args.class_weights} with --sampler {args.sampler}: "
            "both correct the same class imbalance (one in the loss, one in the "
            "draw), so together they over-correct towards rare classes. Fine as a "
            "deliberate ablation, not as a recipe."
        )

    if args.normalize == "none" and args.noise_sigma > 0:
        logger.warning(
            f"--normalize none with --noise-sigma {args.noise_sigma} reintroduces "
            "the Phase 0 confound: absolute noise on unnormalised inputs means a "
            "different relative perturbation per embedding family (0.05 was 4.4% "
            "of a channel std for Tessera but 47.4% for AlphaEarth). Fine as a "
            "deliberate ablation, wrong for a cross-family comparison."
        )

    _split_source = ("grid_orig_test" if args.orig_test
                     else "global_so2sat" if args.global_split else "grid")
    if args.split_col:
        # Part of the channel-stats cache key, not just a label. A custom split
        # changes which patches are in train, so the normalizer must not be
        # shared with the culture-10 run: stats_cache_path's digest only
        # fingerprints len(items) and the first 64 paths, which two same-sized
        # folds can match. Naming the column in the key rules that out. It does
        # NOT cover editing the values inside one column between runs -- use
        # --recompute-stats for that.
        _split_source = f"{_split_source}_{args.split_col}"
    channel_mean = channel_std = None
    if args.normalize == "channel":
        train_items = [it for it in all_items if it.split == "train"]
        cache_path = stats_cache_path(
            output_label, args.year, _split_source,
            embedding_name=args.embedding_name, items=train_items,
            n_sample=args.stats_sample, seed=args.seed,
            patch_size=args.patch_size, nodata_mode=args.nodata_mode,
        )
        channel_mean, channel_std = compute_channel_stats(
            train_items, dequantize_fn, nodata_predicate,
            patch_size=args.patch_size, n_sample=args.stats_sample,
            seed=args.seed, nodata_mode=args.nodata_mode,
            cache_path=cache_path, recompute=args.recompute_stats,
        )


    # ── Model ─────────────────────────────────────────────────────────────────
    arch = resolve_arch(args.family, args.preset, args.arch)
    model = build_model(
        args.family, args.preset, args.arch,
        in_channels=in_channels,
        num_classes=args.num_classes,
        head_dropout=args.head_dropout,
        img_size=args.patch_size,   # stem adaptation + ViT tokens both need it
    )
    class_weights = None
    class_priors = None
    if args.class_weights != "none" or args.logit_adjustment > 0:
        counts = np.bincount(
            [it.label for it in all_items if it.split == "train"],
            minlength=args.num_classes,
        ).astype(np.float64)
    if args.class_weights != "none":
        weights = 1.0 / np.maximum(counts, 1)
        if args.class_weights == "sqrt_inv_freq":
            weights = np.sqrt(weights)
        weights /= weights.mean()
        class_weights = torch.tensor(weights, dtype=torch.float32)
        logger.info(f"Class weights ({args.class_weights}): {np.round(weights, 3)}")
    if args.logit_adjustment > 0:
        priors = np.maximum(counts, 1) / counts.sum()
        class_priors = torch.tensor(priors, dtype=torch.float32)
        logger.info(f"Logit adjustment tau={args.logit_adjustment}, "
                    f"priors: {np.round(priors, 4)}")

    # Adaptation: warm-start from a So2Sat checkpoint, then optionally freeze.
    # Order matters — loading after freezing would not undo requires_grad, but
    # freezing before the weights exist makes the log meaningless.
    init_report = None
    if args.init_checkpoint is not None:
        init_report = load_init_weights(model, args.init_checkpoint, device)
    freeze_report = apply_freeze(model, args.freeze, args.num_classes)

    task = LCZResNetModule(
        model=model,
        num_classes=args.num_classes,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        noise_sigma=args.noise_sigma,
        noise_prob=args.noise_prob,
        mixup_renorm=args.mixup_renorm,
        channel_mean=channel_mean,
        channel_std=channel_std,
        monitor=args.monitor,
        logit_adjustment_tau=args.logit_adjustment,
        class_priors=class_priors,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"'{args.family}/{args.preset}' ({arch}): params={n_params:,}")

    datamodule = PatchDataModule(
        all_items, args.patch_size, args.batch_size, args.num_workers,
        sub_patch_size=args.sub_patch_size,
        sub_patch_stride=args.sub_patch_stride,
        dequantize_fn=dequantize_fn,
        sampler=args.sampler,
        nodata_mode=args.nodata_mode,
        nodata_predicate=nodata_predicate,
        normalize=args.normalize,
        channel_mean=channel_mean,
        channel_std=channel_std,
        noise_sigma=args.noise_sigma,
        noise_prob=args.noise_prob,
        packed_dir=args.packed_dir,
    )

    # ── WandB ─────────────────────────────────────────────────────────────────
    city_names = [d.name for d in city_dirs]
    _global_like = args.global_split or args.orig_test
    run_cfg = dict(
        task="patch_classification",
        embedding=output_label,
        # Provenance on every run (Task 1.5.3, guard 3) so the RESULTS.md table
        # can be rebuilt from W&B alone with no row ambiguous about which
        # Tessera it used.
        **provenance(args.embedding_name),
        cities="all_so2sat" if _global_like else city_names,
        year=args.year,
        family=args.family,
        preset=args.preset,
        arch=arch,
        in_channels=in_channels,
        num_classes=args.num_classes,
        patch_size=args.patch_size,
        sub_patch_size=args.sub_patch_size,
        sub_patch_stride=args.sub_patch_stride,
        nodata_mode=args.nodata_mode,
        max_invalid_frac=args.max_invalid_frac,
        min_native_frac=args.min_native_frac,
        # Which population the run used (Task 2.0). Arm A and Arm B are
        # otherwise indistinguishable in W&B, and the hash catches a manifest
        # rebuilt with different thresholds under the same filename.
        patch_manifest=str(args.patch_manifest) if args.patch_manifest else None,
        patch_manifest_sha256=manifest_sha,
        normalize=args.normalize,
        noise_sigma=args.noise_sigma,
        noise_prob=args.noise_prob,
        stats_sample=args.stats_sample if args.normalize == 'channel' else None,
        packed_dir=str(args.packed_dir) if args.packed_dir else None,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        class_weights=args.class_weights,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        mixup_renorm=args.mixup_renorm,
        sampler=args.sampler,
        logit_adjustment=args.logit_adjustment,
        pseudo_gpkg=str(args.pseudo_gpkg) if args.pseudo_gpkg else None,
        pseudo_patches=n_pseudo,
        pseudo_weight_scale=args.pseudo_weight_scale,
        pseudo_holdout_km=args.pseudo_holdout_km,
        monitor=args.monitor,
        tta=args.tta,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.max_epochs,
        early_stopping_patience=args.early_stopping_patience,
        min_epochs=args.min_epochs,
        seed=args.seed,
        n_params=n_params,
        init_checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None,
        init_loaded_tensors=(init_report or {}).get("loaded"),
        freeze=args.freeze,
        trainable_params=freeze_report["trainable"],
        shots_per_class=args.shots_per_class,
        data_source="so2sat_patches",
        split_source=_split_source,
        **{f"{s}_patches": split_counts[s] for s in ("train", "val", "test")},
    )

    _run_label = "global" if _global_like else "_".join(city_names[:3])
    run_dir = init_run(
        args.output_dir, run_cfg, args.run_name,
        default_name=f"{args.family}_{args.preset}_{_run_label}",
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        no_wandb=args.no_wandb,
    )
    model_name = f"{args.family}_{args.preset}_{output_label}_{_run_label}"

    # ── Train (or load checkpoint) ────────────────────────────────────────────
    if args.checkpoint is not None:
        ckpt_path = load_checkpoint_weights(
            task, args.checkpoint, device, embedding_name=args.embedding_name,
            channel_mean=channel_mean, channel_std=channel_std,
        )
    else:
        task, ckpt_path = run_training_loop(
            task_module=task,
            datamodule=datamodule,
            device=device,
            max_epochs=args.max_epochs,
            early_stopping_patience=args.early_stopping_patience,
            min_epochs=args.min_epochs,
            run_dir=run_dir,
            model_name=model_name,
            warmup_epochs=args.warmup_epochs,
            norm_meta={
                "normalize": args.normalize,
                "channel_mean": channel_mean,
                "channel_std": channel_std,
                # Provenance travels with the weights (Task 1.5.3, guard 2), so
                # infer_roi can refuse a checkpoint pointed at another product.
                **provenance(args.embedding_name),
                "year": args.year,
                # Which population the weights were fitted on (Task 1.75.1 and
                # Task 2.0) — a filtered run and an unfiltered one are different
                # experiments and their checkpoints are otherwise
                # indistinguishable.
                "max_invalid_frac": args.max_invalid_frac,
                "min_native_frac": args.min_native_frac,
                "patch_manifest_sha256": manifest_sha,
                # The input size the stem adaptation was calibrated for. A
                # rebuild at another size loads without error but is a
                # different network (strides/pooling differ, not shapes), so
                # infer_roi reads this instead of trusting its own default.
                "patch_size": args.patch_size,
                "nodata_mode": args.nodata_mode,
            },
        )
    logger.info(f"Best checkpoint: {ckpt_path}")

    # ── Test evaluation ───────────────────────────────────────────────────────
    datamodule.setup()
    evaluate_classification(
        task, datamodule.test_dataloader(), device, args.num_classes,
        run_dir, _run_label, use_wandb=not args.no_wandb, tta=args.tta,
    )

    if not args.no_wandb and wandb.run:
        wandb.finish()

    # ── Per-city inference raster + map ───────────────────────────────────────
    if fused:
        logger.warning("Fused-embedding run: full-ROI inference from raw tiles "
                       "is not supported yet — skipping.")
        logger.info(f"Run complete. Outputs in {run_dir}")
        return

    if args.no_inference:
        logger.info(f"--no-inference: skipping city rasters. Outputs in {run_dir}")
        return

    logger.info("Running full-ROI inference …")
    run_city_inference(
        task.model, args.family, "classification", args.preset,
        city_dirs, run_dir, device, dequantize_fn,
        normalize=(channel_mean, channel_std) if args.normalize == "channel" else None,
        embedding_name=args.embedding_name[0],
        embedding_dir=args.embedding_dir,
        num_classes=args.num_classes,
        patch_size=args.patch_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        year=args.year,
        margin_m=args.margin_m,
        target_res_m=args.target_res,
        aggregate=args.aggregate,
        write_native=args.write_native,
    )

    logger.info(f"Run complete. Outputs in {run_dir}")


if __name__ == "__main__":
    main()
