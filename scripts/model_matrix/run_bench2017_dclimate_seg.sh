#!/usr/bin/env bash
# Same-year benchmark at 2017, segmentation part: train Tessera v1.1 (dClimate run).
#
# Pre-registered in RESULTS.md, "Pre-registration: same-year benchmark at 2017 with
# Tessera v1.1 dClimate" (2026-12-17): FCN-8 nano and small, U-Net nano and small,
# seed 0, held-out-city split, --full-patch-eval, run names
# bench2017-dclim-<family>-<preset>.
#
# The recipe is that of the stored Tessera v2 and AlphaEarth segmentation runs
# (scripts/segmentation/run_seg_global_matrix.sh, block A), with only the embedding
# changed. The input is the 2017 city grids written by extract_grid_embeddings.py
# --only-valid (18,523 tiles in 51 cities, 2026-12-18). The segmentation pipeline
# takes no patch manifest, so restriction to the common patch list happens at
# scoring (run_bench2017_score.sh), from probs_patch_exact.npz.
#
# Missing pixels: NODATA_MODE (default zero). The stored runs were trained before
# segmentation nodata masking existed (commit 9cdf559, 2026-10-07), i.e. on raw
# sentinel pixels, which is what --nodata-mode zero reproduces; "recipe unchanged"
# in the pre-registration therefore means zero. NODATA_MODE=mask (the pipeline's
# current default) is the alternative, a second factor, and only with the author's
# decision. The 2017 dClimate run has far more missing pixels than Tessera v2 or
# AlphaEarth, so this choice can matter more here than it did for them.
# NODATA_MODE=mask was approved by the author on 2026-12-20 as a separate comparison,
# queued after the zero runs; its runs are named bench2017-dclim-mask-<family>-<preset>
# so neither set is mistaken for, or skipped as, the other. The gaps are NaN in the
# grids; mask mode flags them (registry nodata predicate), sets them to the channel
# mean after normalisation and drops their labels from the loss.
#
# Ordered by parameter count (fcn8/nano 17,295 < unet/nano 38,769 < fcn8/small
# 131,597 < unet/small 1,963,537), so a late failure leaves the cheap cells done.
# Output on /scratch beside the stored runs: no /maps quota is spent.
#
# Safe to re-run: finished runs are skipped.

set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source ./scripts/lib/run_phase2_gpu_gate.sh
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export SQLITE_USE_OGR_VFS=YES OGR_SQLITE_JOURNAL=OFF NUMPY_MADVISE_HUGEPAGE=0

D=${DATA_DIR:-/maps/acz25/phd-thesis-data}
OUT=${OUT_ROOT:-/scratch/acz25/eo_fm/output/seg}
LOGS=$OUT/_experiment_logs
mkdir -p "$LOGS"
GPU_NEED_MIB=${GPU_NEED_MIB:-6000}
DISK_NEED_MIB=${DISK_NEED_MIB:-4096}

n_grids=$(ls -d "$D"/input/So2Sat-LCZ42/v4/cities/*/GeoTessera_v1.1_dClimate/2017 2>/dev/null | wc -l)
(( n_grids == 51 )) || { echo "FATAL: 2017 dClimate grids found for $n_grids of 51 cities"; exit 1; }

COMMON=(
  --cities-dir "$D/input/So2Sat-LCZ42/v4/cities" --cities all
  --year 2017 --label-source gpkg
  --normalize channel --dice-weight 0.0 --monitor val_kappa --tta
  --lr 5e-4 --warmup-epochs 3 --weight-decay 1e-3
  --label-smoothing 0.1 --class-weights sqrt_inv_freq
  --max-epochs 50 --early-stopping-patience 10
  --batch-size 16 --num-workers 4
  --seed 0
  --split-mode global --val-inner-cities 6 --buffer-km 1.3
  --full-patch-eval
  --no-inference
  --nodata-mode "${NODATA_MODE:-zero}"
  --output-dir "$OUT"
)
DCLIM=(--output-name GeoTessera_v1.1_dClimate --embedding-name tesserav1.1_dclimate
       --embedding-dir "$D/input/GeoTessera/v1.1-dclimate_cache")

case "${NODATA_MODE:-zero}" in
  zero) TAG=bench2017-dclim ;;
  mask) TAG=bench2017-dclim-mask ;;
  *) echo "FATAL: NODATA_MODE must be zero or mask"; exit 1 ;;
esac

RAN=0
FAILED=0
run () {
  local name=$1 family=$2 preset=$3
  if already_complete "$LOGS/$name.log"; then
    echo "=== $(date -Is) skipping $name (already finished) ==="; return 0
  fi
  wait_for_gpu "$name"
  if ! have_disk "$OUT"; then
    echo "=== $(date -Is) ABORT $name: under ${DISK_NEED_MIB} MiB free on $OUT ==="; exit 1
  fi
  RAN=$((RAN+1))
  echo "=== $(date -Is) starting $name ($family/$preset) ==="
  python src/semantic_segmentation.py "${COMMON[@]}" "${DCLIM[@]}" \
    --family "$family" --preset "$preset" --run-name "$name" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "=== $(date -Is) finished $name (exit $rc) ==="
  if (( rc != 0 )); then
    tail -15 "$LOGS/$name.log"
    FAILED=$((FAILED+1))
    if (( RAN == 1 )); then
      echo "=== $(date -Is) ABORT: the first run failed, which points at the setup, not the data ==="
      exit 1
    fi
  fi
  return 0
}

for spec in "fcn8 nano" "unet nano" "fcn8 small" "unet small"; do
  set -- $spec
  run "$TAG-$1-$2" "$1" "$2"
done
echo "=== $(date -Is) dClimate segmentation runs (${NODATA_MODE:-zero}) complete ($RAN ran, $FAILED failed) ==="

bash scripts/model_matrix/run_bench2017_score.sh
