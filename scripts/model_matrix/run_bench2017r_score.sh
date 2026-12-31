#!/usr/bin/env bash
# Three-seed replication of the 2017 benchmark: score every probability file that exists.
#
# Pre-registered in RESULTS.md, "Pre-registration: replication of the 2017 benchmark over
# three seeds, one recipe for every input" (2026-12-22). Called by run_bench2017_replicate.sh
# after every finished job; safe to run by hand (CPU only). Rows whose file is not there yet
# are counted and left out, so the tables fill in as runs finish.
#
# Output: diagnostics/bench2017r/ -- the single-seed files of bench2017_score.py, plus
# bench2017_seed_means.csv and bench2017_seed_pairs.csv (seed means; paired differences of
# seed means with a two-level bootstrap over cities and seeds). The single-seed scores of the
# earlier recipe stay in diagnostics/bench2017/, untouched.
#
# Products (one recipe): "Tessera v1.1", "Tessera v2", "AlphaEarth", "Sentinel-1/2"; the gap
# check is "Tessera v1.1, gaps as zeros" (segmentation only).
#
# Which AlphaEarth (RESULTS.md, "Pre-registration: AlphaEarth in the paper is the current
# mosaic", 2026-12-29, the author's decision):
#   default                       the old source.coop copy (bench2017r-aef-*), all nine scored
#                                 cities -> diagnostics/bench2017r/. The stop rule reads this one.
#   BENCH2017R_ALPHAEARTH=mosaic  the current mosaic (bench2017r-aefm-*), the copy the paper
#                                 reports -> diagnostics/bench2017r_mosaic/. The mosaic has no
#                                 2017 data for Santiago, so the shared populations (common,
#                                 common_seg) cover eight cities for every product.
# Seed-0 cells reused from the single-seed benchmark (same recipe, trained once already):
#   classification  Tessera v1.1 and Sentinel-1/2 (bench2017-dclim-*, bench2017-sen12-*),
#                   Tessera v2 MobileNet small (control C1, bench2017-v2-commonlist-*)
#   segmentation    Tessera v1.1 masked (bench2017-dclim-mask-*) and with gaps as zeros
#                   (bench2017-dclim-*)

set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
export SQLITE_USE_OGR_VFS=YES OGR_SQLITE_JOURNAL=OFF NUMPY_MADVISE_HUGEPAGE=0

SC=/scratch/acz25/eo_fm/output
RS=$SC/bench2017_rescore          # single-seed classification probabilities
RSR=$SC/bench2017r_rescore        # replication classification probabilities
SEG=$SC/seg
case ${BENCH2017R_ALPHAEARTH:-coop} in
  coop)   AE_KEY=aef;  AE_OUT=AlphaEarthCoop; OUT=diagnostics/bench2017r ;;
  mosaic) AE_KEY=aefm; AE_OUT=AEF_Mosaic;     OUT=diagnostics/bench2017r_mosaic ;;
  *) echo "BENCH2017R_ALPHAEARTH must be coop or mosaic" >&2; exit 1 ;;
esac
ARCHS=("linear_probe nano" "shallow_cnn nano" "shallow_cnn small" "mobilenet nano"
       "mobilenet small" "resnet nano" "resnet small")
SEGS=("fcn8 nano" "unet nano" "fcn8 small" "unet small")

RUNS=()
missing=0
add () {   # product pipeline arch npz key seed
  if [[ -f $4 ]]; then RUNS+=(--run "$1|$2|$3|$4|$5|$6")
  else missing=$((missing+1)); fi
}

# classification
cls () {   # product input_key output_name seed0_group
  local fp s
  for fp in "${ARCHS[@]}"; do
    set -- "$1" "$2" "$3" "$4" $fp
    local f=$5 p=$6 key="$5-$6-$3"
    for s in 0 1 2; do
      if (( s == 0 )) && [[ -n $4 ]]; then
        add "$1" classification "$f-$p" "$RS/$4/ensemble_7models_test/probs.npz" "$key" 0
      elif (( s == 0 )) && [[ $2 == v2 && $f == mobilenet && $p == small ]]; then
        add "$1" classification "$f-$p" "$RS/tesserav2_c1/ensemble_1models_test/probs.npz" "$key" 0
      else
        add "$1" classification "$f-$p" "$RSR/bench2017r-$2-$f-$p-s$s/ensemble_1models_test/probs.npz" "$key" "$s"
      fi
    done
  done
}
cls "Tessera v1.1" dclim GeoTessera_v1.1_dClimate tesserav11_dclim
cls "Tessera v2"   v2    GeoTessera_v2            ""
cls "AlphaEarth"   "$AE_KEY" "$AE_OUT"            ""
cls "Sentinel-1/2" sen12 Sentinel12               sentinel12

# segmentation
for spec in "${SEGS[@]}"; do
  set -- $spec
  for s in 0 1 2; do
    if (( s == 0 )); then
      add "Tessera v1.1" segmentation "$1-$2" "$SEG/bench2017-dclim-mask-$1-$2/probs_patch_exact.npz" "" 0
      add "Tessera v1.1, gaps as zeros" segmentation "$1-$2" "$SEG/bench2017-dclim-$1-$2/probs_patch_exact.npz" "" 0
    else
      add "Tessera v1.1" segmentation "$1-$2" "$SEG/bench2017r-dclim-mask-$1-$2-s$s/probs_patch_exact.npz" "" "$s"
      add "Tessera v1.1, gaps as zeros" segmentation "$1-$2" "$SEG/bench2017r-dclim-zero-$1-$2-s$s/probs_patch_exact.npz" "" "$s"
    fi
    add "Tessera v2" segmentation "$1-$2" "$SEG/bench2017r-v2-mask-$1-$2-s$s/probs_patch_exact.npz" "" "$s"
    add "AlphaEarth" segmentation "$1-$2" "$SEG/bench2017r-$AE_KEY-mask-$1-$2-s$s/probs_patch_exact.npz" "" "$s"
  done
done

(( ${#RUNS[@]} )) || { echo "nothing to score yet"; exit 0; }
echo "=== $(date -Is) scoring $(( ${#RUNS[@]} / 2 )) of $(( ${#RUNS[@]} / 2 + missing )) runs (AlphaEarth: ${BENCH2017R_ALPHAEARTH:-coop}) -> $OUT ==="
python -W ignore src/diagnostics/bench2017_score.py "${RUNS[@]}" \
  --base-manifest diagnostics/patch_manifest_v1.parquet \
  --common-manifest diagnostics/patch_manifest_v1_dclimate2017.parquet \
  --output-dir "$OUT"
