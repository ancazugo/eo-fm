#!/usr/bin/env bash
# Same-year benchmark at 2017: re-score the stored Tessera v2 and AlphaEarth models
# (no training), and cache per-patch probabilities for every classification model.
#
# Pre-registered in RESULTS.md, "Pre-registration: same-year benchmark at 2017 with
# Tessera v1.1 dClimate" (2026-12-17), bullet "No training", with the implementation
# notes added 2026-12-20 before this script ran.
#
# 1. Classification. src/ensemble_eval.py runs each checkpoint over every So2Sat test
#    patch its input holds, with the checkpoint's OWN channel statistics and nodata
#    handling (utils.runtime.eval_dataset_kwargs), and saves the probabilities.
#    `patch_classification.py --checkpoint` is not used: with the common list it
#    recomputes the statistics from that list's training patches, which differ from
#    the stored runs', and refuses to score. The runs trained on the common list
#    (Tessera v1.1, Sentinel-1/2, control C1) are passed through the same step, so
#    every number in the table comes from one evaluator. One ensemble_eval call per
#    input: models of one call are aligned on the patches all of them hold.
# 2. Segmentation. src/semantic_segmentation.py --checkpoint on the eight stored
#    held-out-city runs (FCN-8 and U-Net, nano and small, Tessera v2 and AlphaEarth),
#    with the current code: corrected test-time augmentation (2026-10-06) and the
#    full patch pass (--full-patch-eval), which saves probs_patch_exact.npz. Same
#    output root as the stored runs, so their cached channel statistics are reused,
#    and load_checkpoint_weights refuses any checkpoint whose statistics differ.
#    --nodata-mode zero: these runs (September 2026) predate segmentation nodata
#    masking (commit 9cdf559, 2026-10-07) and were trained on raw sentinel pixels;
#    the current default (mask) would feed them inputs they never saw. This matches
#    utils.runtime.eval_dataset_kwargs, which treats pre-October seg checkpoints as zero.
# 3. Scoring: scripts/model_matrix/run_bench2017_score.sh.
#
# Safe to re-run: finished steps are skipped.

set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source ./scripts/lib/run_phase2_gpu_gate.sh
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export SQLITE_USE_OGR_VFS=YES OGR_SQLITE_JOURNAL=OFF NUMPY_MADVISE_HUGEPAGE=0

D=${DATA_DIR:-/maps/acz25/phd-thesis-data}
S=$D/input/So2Sat-LCZ42/v4
CLS=$D/output/lcz-classification/dl
SC=/scratch/acz25/eo_fm/output
SEG=$SC/seg                                   # stored seg runs and their stats cache
RS=$SC/bench2017_rescore                      # classification probabilities
LOGS=$RS/_logs
mkdir -p "$LOGS"

# ── 1. classification ───────────────────────────────────────────────────────
# Model spec for ensemble_eval: OUTPUT_NAME,EMBEDDING_NAME,CHECKPOINT,FAMILY,PRESET
V2_STORED=(
  "GeoTessera_v2,tesserav2,$SC/gap-v2-cultural-linear_probe-nano/linear_probe_nano_GeoTessera_v2_global-best.pt,linear_probe,nano"
  "GeoTessera_v2,tesserav2,$CLS/v2-cultural-shallow_cnn-nano/shallow_cnn_nano_GeoTessera_v2_global-best.pt,shallow_cnn,nano"
  "GeoTessera_v2,tesserav2,$CLS/v2-cultural-shallow_cnn-small/shallow_cnn_small_GeoTessera_v2_global-best.pt,shallow_cnn,small"
  "GeoTessera_v2,tesserav2,$CLS/v2-cultural-mobilenet-nano/mobilenet_nano_GeoTessera_v2_global-best.pt,mobilenet,nano"
  "GeoTessera_v2,tesserav2,$CLS/v2-cultural-mobilenet-small/mobilenet_small_GeoTessera_v2_global-best.pt,mobilenet,small"
  "GeoTessera_v2,tesserav2,$CLS/v2-cultural-resnet-nano/resnet_nano_GeoTessera_v2_global-best.pt,resnet,nano"
  "GeoTessera_v2,tesserav2,$CLS/v2-cultural-resnet-small/resnet_small_GeoTessera_v2_global-best.pt,resnet,small"
)
# The second seed-0 ResNet small run under the same name (W&B logged 0.613 and 0.591);
# its own call because ensemble_eval keys models by family-preset-output name.
V2_RESNET_SMALL_B=("GeoTessera_v2,tesserav2,$SC/v2-cultural-resnet-small/resnet_small_GeoTessera_v2_global-best.pt,resnet,small")
AEF_STORED=(
  "AlphaEarthCoop,alpha_earth_coop,$CLS/gap-coop-cultural-linear_probe-nano/linear_probe_nano_AlphaEarthCoop_global-best.pt,linear_probe,nano"
  "AlphaEarthCoop,alpha_earth_coop,$CLS/newarch-cls-shallow-cnn-nano-coop/shallow_cnn_nano_AlphaEarthCoop_global-best.pt,shallow_cnn,nano"
  "AlphaEarthCoop,alpha_earth_coop,$CLS/newarch-cls-shallow-cnn-small-coop/shallow_cnn_small_AlphaEarthCoop_global-best.pt,shallow_cnn,small"
  "AlphaEarthCoop,alpha_earth_coop,$CLS/stemfix-cls-mobilenet-nano-coop/mobilenet_nano_AlphaEarthCoop_global-best.pt,mobilenet,nano"
  "AlphaEarthCoop,alpha_earth_coop,$CLS/stemfix-cls-mobilenet-small-coop/mobilenet_small_AlphaEarthCoop_global-best.pt,mobilenet,small"
  "AlphaEarthCoop,alpha_earth_coop,$SC/coop-cultural-resnet-nano/resnet_nano_AlphaEarthCoop_global-best.pt,resnet,nano"
  "AlphaEarthCoop,alpha_earth_coop,$SC/coop-cultural-resnet-small/resnet_small_AlphaEarthCoop_global-best.pt,resnet,small"
)
trained_on_L () {   # $1 run prefix, $2 OUTPUT_NAME, $3 EMBEDDING_NAME, $4 checkpoint label
  local fp
  for fp in "linear_probe nano" "shallow_cnn nano" "shallow_cnn small" "mobilenet nano" \
            "mobilenet small" "resnet nano" "resnet small"; do
    set -- "$1" "$2" "$3" "$4" $fp
    echo "$2,$3,$CLS/$1-$5-$6/$5_$6_$4_global-best.pt,$5,$6"
  done
}
mapfile -t DCLIM_L < <(trained_on_L bench2017-dclim GeoTessera_v1.1_dClimate tesserav1.1_dclimate GeoTessera_v1.1_dClimate)
mapfile -t SEN_L   < <(trained_on_L bench2017-sen12 Sentinel12 sentinel12 Sentinel12)
C1=("GeoTessera_v2,tesserav2,$CLS/bench2017-v2-commonlist-mobilenet-small/mobilenet_small_GeoTessera_v2_global-best.pt,mobilenet,small")

RAN=0
cls_group () {   # $1 group name, rest: model specs
  local group=$1; shift
  local out=$RS/$group log=$LOGS/cls-$group.log args=() spec
  if [[ -f $out/ensemble_$#models_test/probs.npz ]]; then
    echo "=== $(date -Is) skipping cls $group (probabilities cached) ==="; return 0
  fi
  for spec in "$@"; do
    local ck; ck=$(cut -d, -f3 <<< "$spec")
    [[ -f $ck ]] || { echo "=== $(date -Is) FATAL: missing checkpoint $ck ==="; exit 1; }
    args+=(--model "$spec")
  done
  GPU_NEED_MIB=3000 wait_for_gpu "cls-$group"
  have_disk "$RS" || { echo "=== $(date -Is) ABORT: under ${DISK_NEED_MIB} MiB free on $RS ==="; exit 1; }
  RAN=$((RAN+1))
  echo "=== $(date -Is) starting cls $group ($# models) ==="
  python src/ensemble_eval.py --so2sat-dir "$S" --year 2017 \
    --global-gpkg "$S/patches_reference_rxr.gpkg" --split test --tta \
    --batch-size 512 --num-workers 8 --output-dir "$out" "${args[@]}" > "$log" 2>&1
  local rc=$?
  echo "=== $(date -Is) finished cls $group (exit $rc) ==="
  if (( rc != 0 )); then
    tail -15 "$log"
    (( RAN == 1 )) && { echo "=== ABORT: first step failed, a setup error ==="; exit 1; }
  fi
  return 0
}

cls_group tesserav2         "${V2_STORED[@]}"
cls_group tesserav2_resnet_small_b "${V2_RESNET_SMALL_B[@]}"
cls_group alphaearth        "${AEF_STORED[@]}"
cls_group tesserav11_dclim  "${DCLIM_L[@]}"
cls_group sentinel12        "${SEN_L[@]}"
cls_group tesserav2_c1      "${C1[@]}"
echo "=== $(date -Is) classification probabilities done ==="

# ── 2. segmentation: the stored runs, re-scored ─────────────────────────────
SEG_COMMON=(
  --cities-dir "$S/cities" --cities all
  --year 2017 --label-source gpkg
  --normalize channel --dice-weight 0.0 --monitor val_kappa --tta
  --lr 5e-4 --warmup-epochs 3 --weight-decay 1e-3
  --label-smoothing 0.1 --class-weights sqrt_inv_freq
  --max-epochs 50 --early-stopping-patience 10
  --batch-size 16 --num-workers 4
  --seed 0
  --split-mode global --val-inner-cities 6 --buffer-km 1.3
  --full-patch-eval
  --no-inference --no-wandb
  --nodata-mode zero
  --output-dir "$SEG"
)
V2=(--output-name GeoTessera_v2 --embedding-name tesserav2 --embedding-dir /tessera/v2/large_student)
# alpha_earth_coop is deprecated (tiles deleted 2026-10-26), so the CLIs refuse it unless
# EO_FM_ALLOW_DEPRECATED names it; the extractions it reads are kept. --embedding-dir is only
# read for city maps, which --no-inference skips, so the deleted tile folder is never opened.
export EO_FM_ALLOW_DEPRECATED=alpha_earth_coop
COOP=(--output-name AlphaEarthCoop --embedding-name alpha_earth_coop --embedding-dir "$D/input/Google/AlphaEarth/coop")

seg_rescore () {   # $1 stored run name, $2 family, $3 preset, rest: embedding args
  local src=$1 fam=$2 pre=$3; shift 3
  local name=bench2017-rescore-$src log=$SEG/_experiment_logs/bench2017-rescore-$src.log ck
  if already_complete "$log"; then
    echo "=== $(date -Is) skipping $name (already finished) ==="; return 0
  fi
  ck=$(ls "$SEG/$src"/*-best.pt 2>/dev/null | head -1)
  [[ -n $ck ]] || { echo "=== $(date -Is) FATAL: no checkpoint in $SEG/$src ==="; exit 1; }
  GPU_NEED_MIB=6000 wait_for_gpu "$name"
  have_disk "$SEG" || { echo "=== $(date -Is) ABORT: under ${DISK_NEED_MIB} MiB free on $SEG ==="; exit 1; }
  RAN=$((RAN+1))
  echo "=== $(date -Is) starting $name ($fam/$pre, checkpoint $ck) ==="
  python src/semantic_segmentation.py "${SEG_COMMON[@]}" "$@" \
    --family "$fam" --preset "$pre" --checkpoint "$ck" --run-name "$name" > "$log" 2>&1
  local rc=$?
  echo "=== $(date -Is) finished $name (exit $rc) ==="
  (( rc != 0 )) && tail -15 "$log"
  return 0
}
mkdir -p "$SEG/_experiment_logs"
for spec in "fcn8 nano" "unet nano" "fcn8 small" "unet small"; do
  set -- $spec
  seg_rescore "seg-v2-global-$1-$2"   "$1" "$2" "${V2[@]}"
  seg_rescore "seg-coop-global-$1-$2" "$1" "$2" "${COOP[@]}"
done
echo "=== $(date -Is) segmentation re-scores done ==="

# ── 3. scoring ──────────────────────────────────────────────────────────────
bash scripts/model_matrix/run_bench2017_score.sh
echo "=== $(date -Is) bench2017 re-score complete ==="
