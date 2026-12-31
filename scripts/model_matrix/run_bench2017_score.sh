#!/usr/bin/env bash
# Same-year benchmark at 2017: score every cached probability file that exists.
#
# Called at the end of run_bench2017_rescore.sh and run_bench2017_dclimate_seg.sh;
# safe to run by hand at any time (CPU only, a few minutes). Rows whose file is not
# there yet are listed and left out, so the table fills in as runs finish.
# Output: diagnostics/bench2017/ (bench2017_scores.csv/.md, bench2017_per_city.csv,
# bench2017_pairs.csv); see src/diagnostics/bench2017_score.py for the populations.

set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
export SQLITE_USE_OGR_VFS=YES OGR_SQLITE_JOURNAL=OFF NUMPY_MADVISE_HUGEPAGE=0

SC=/scratch/acz25/eo_fm/output
RS=$SC/bench2017_rescore
SEG=$SC/seg
ARCHS=("linear_probe nano" "shallow_cnn nano" "shallow_cnn small" "mobilenet nano"
       "mobilenet small" "resnet nano" "resnet small")

RUNS=()
missing=0
add () {   # product pipeline arch npz [key]
  if [[ -f $4 ]]; then
    RUNS+=(--run "$1|$2|$3|$4${5:+|$5}")
  else
    echo "not yet: $1 $2 $3 ($4)"; missing=$((missing+1))
  fi
}

# classification: one ensemble_eval output per input (src/ensemble_eval.py keys
# each model "<family>-<preset>-<OUTPUT_NAME>")
cls_input () {   # product group output_name
  local fp
  for fp in "${ARCHS[@]}"; do
    set -- "$1" "$2" "$3" $fp
    add "$1" classification "$4-$5" "$RS/$2/ensemble_7models_test/probs.npz" "$4-$5-$3"
  done
}
cls_input "Tessera v1.1" tesserav11_dclim GeoTessera_v1.1_dClimate
cls_input "Tessera v2"   tesserav2        GeoTessera_v2
cls_input "AlphaEarth"   alphaearth       AlphaEarthCoop
cls_input "Sentinel-1/2" sentinel12       Sentinel12
add "Tessera v2, 2nd run"     classification resnet-small \
    "$RS/tesserav2_resnet_small_b/ensemble_1models_test/probs.npz" resnet-small-GeoTessera_v2
add "Tessera v2, trained on L" classification mobilenet-small \
    "$RS/tesserav2_c1/ensemble_1models_test/probs.npz" mobilenet-small-GeoTessera_v2

# segmentation: probs_patch_exact.npz of the full patch pass, one model per file
for spec in "fcn8 nano" "unet nano" "fcn8 small" "unet small"; do
  set -- $spec
  add "Tessera v1.1" segmentation "$1-$2" "$SEG/bench2017-dclim-$1-$2/probs_patch_exact.npz"
  add "Tessera v2"   segmentation "$1-$2" "$SEG/bench2017-rescore-seg-v2-global-$1-$2/probs_patch_exact.npz"
  add "AlphaEarth"   segmentation "$1-$2" "$SEG/bench2017-rescore-seg-coop-global-$1-$2/probs_patch_exact.npz"
  # second factor (author, 2026-12-20): the same Tessera v1.1 runs with the 2017 gaps masked
  add "Tessera v1.1, gaps masked" segmentation "$1-$2" "$SEG/bench2017-dclim-mask-$1-$2/probs_patch_exact.npz"
done

(( ${#RUNS[@]} )) || { echo "nothing to score yet"; exit 0; }
echo "=== $(date -Is) scoring $(( ${#RUNS[@]} / 2 )) runs ($missing not there yet) ==="
python -W ignore src/diagnostics/bench2017_score.py "${RUNS[@]}" \
  --base-manifest diagnostics/patch_manifest_v1.parquet \
  --common-manifest diagnostics/patch_manifest_v1_dclimate2017.parquet \
  --output-dir diagnostics/bench2017
