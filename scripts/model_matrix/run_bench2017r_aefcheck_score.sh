#!/usr/bin/env bash
# AlphaEarth check (RESULTS.md, "Pre-registration: AlphaEarth from the current mosaic",
# 2026-12-24): score the headline models trained on the current AlphaEarth mosaic beside the
# same models on the old source.coop copy and on Tessera v1.1, seed 0, one recipe.
#
# Called by run_bench2017_replicate.sh after every AlphaEarth seed-0 job; safe to run by hand
# (CPU only). Rows whose file is not there yet are left out. Output: diagnostics/bench2017r_aefcheck/
# (bench2017_scores.csv, bench2017_pairs.csv with paired city-bootstrap intervals).
#
# Products
#   "AlphaEarth, current mosaic"         aef_mosaic, trained on list L        (new)
#   "AlphaEarth, old copy"               alpha_earth_coop, trained on list L  (new, same recipe)
#   "AlphaEarth, old copy, saved models" alpha_earth_coop, the saved models of the single-seed
#                                        benchmark (classifiers trained on the larger list)
#   "Tessera v1.1"                       the seed-0 models of the benchmark
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
export SQLITE_USE_OGR_VFS=YES OGR_SQLITE_JOURNAL=OFF NUMPY_MADVISE_HUGEPAGE=0
SC=/scratch/acz25/eo_fm/output
RS=$SC/bench2017_rescore
RSR=$SC/bench2017r_rescore
SEG=$SC/seg
RUNS=(); missing=0
add () {   # product pipeline arch npz [key]
  if [[ -f $4 ]]; then RUNS+=(--run "$1|$2|$3|$4${5:+|$5}"); else missing=$((missing+1)); fi
}
for fp in "linear_probe nano" "mobilenet nano" "mobilenet small"; do
  set -- $fp
  add "AlphaEarth, current mosaic" classification "$1-$2" \
      "$RSR/bench2017r-aefm-$1-$2-s0/ensemble_1models_test/probs.npz" "$1-$2-AEF_Mosaic"
  add "AlphaEarth, old copy" classification "$1-$2" \
      "$RSR/bench2017r-aef-$1-$2-s0/ensemble_1models_test/probs.npz" "$1-$2-AlphaEarthCoop"
  add "AlphaEarth, old copy, saved models" classification "$1-$2" \
      "$RS/alphaearth/ensemble_7models_test/probs.npz" "$1-$2-AlphaEarthCoop"
  add "Tessera v1.1" classification "$1-$2" \
      "$RS/tesserav11_dclim/ensemble_7models_test/probs.npz" "$1-$2-GeoTessera_v1.1_dClimate"
done
add "AlphaEarth, current mosaic" segmentation unet-small "$SEG/bench2017r-aefm-mask-unet-small-s0/probs_patch_exact.npz"
add "AlphaEarth, old copy" segmentation unet-small "$SEG/bench2017r-aef-mask-unet-small-s0/probs_patch_exact.npz"
add "AlphaEarth, old copy, saved models" segmentation unet-small "$SEG/bench2017-rescore-seg-coop-global-unet-small/probs_patch_exact.npz"
add "Tessera v1.1" segmentation unet-small "$SEG/bench2017-dclim-mask-unet-small/probs_patch_exact.npz"

echo "=== $(date -Is) scoring $(( ${#RUNS[@]} / 2 )) runs ($missing not there yet) ==="
python -W ignore src/diagnostics/bench2017_score.py "${RUNS[@]}" \
  --base-manifest diagnostics/patch_manifest_v1.parquet \
  --common-manifest diagnostics/patch_manifest_v1_dclimate2017.parquet \
  --output-dir diagnostics/bench2017r_aefcheck
