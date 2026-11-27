#!/usr/bin/env bash
# PLAN-multitemporal S1.3: the stage-1 segmentation ladder, in the pre-registered order
# (docs/multitemporal_stage1_gates.md, "S1.3 - segmentation ladder: pre-registration").
#
#   1. LR sweep        done (s13-lr*); lr 1e-3, kept by Amendment 1
#   2. R1              U-Net small, So2Sat only, 3 seeds
#   3. mix sweep       FCN8 small, R2, So2Sat/WUDAPT {.30/.70, .45/.55, .60/.40}, seed 0
#   4. R2              U-Net small, 3 seeds; U-Net medium, 1 seed
#   5. A1              R2 with every training crop at 2024, U-Net small, 3 seeds
#   6. R5 choice       FCN8 small on R2: eps {.05, .1} (R5a), lambda {.1, .3} (R5b), seed 0
#      R5              the winner on U-Net small, 3 seeds
#
# Amendment 1 (2026-10-27): every run drops the class weights (REC), and sweeps pick by
# the mean of val_tta_kappa_w (WUDAPT val blocks) and val_A_kappa_w (So2Sat validation
# patches); never test. Runs are named s13b-*. A run whose metrics.json exists is
# skipped, so the chain resumes where it stopped.
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export NUMPY_MADVISE_HUGEPAGE=0

OUT=${OUT:-$DATA_DIR/output/lcz_multitemporal/seg_runs}
mkdir -p "$OUT"

run() {   # run <name> <args...>
  local name=$1; shift
  if [ -f "$OUT/$name/metrics.json" ]; then echo "== skip $name (done)"; return 0; fi
  echo "== $(date -Is) start $name"
  python src/train_multisource_seg.py --output-dir "$OUT" --run-name "$name" "$@"
  echo "== $(date -Is) end $name rc=$?"
}

pick() {  # pick <metric> <name>... -> the name with the highest metric
  python - "$OUT" "$@" <<'PY'
import json, sys
from pathlib import Path
out, metrics, names = Path(sys.argv[1]), sys.argv[2].split("+"), sys.argv[3:]
def score(n):
    m = json.loads((out / n / "metrics.json").read_text())
    return sum(m.get(k, float("-inf")) for k in metrics) / len(metrics)
scores = {n: score(n) for n in names if (out / n / "metrics.json").exists()}
print(max(scores, key=scores.get))
PY
}

val() {   # val <name> <metric>[+<metric>...] -> the mean of the metrics
  python -c "import json; m=json.load(open('$OUT/$1/metrics.json')); k='$2'.split('+'); print(sum(m[x] for x in k)/len(k))"
}

SEL=val_tta_kappa_w+val_A_kappa_w
REC="--class-weight-power 0"
LR=1e-3

# 1. LR sweep: done under the registered recipe (s13-lr*), lr 1e-3 kept by Amendment 1
echo "== LR: $LR"

# 2. R1
for s in 0 1 2; do
  run "s13b-r1-unet-small-s$s" --family unet --preset small --sources so2sat --source-mix 1 --lr "$LR" $REC --seed "$s"
done

# 3. source-mix sweep
for mix in "0.30 0.70" "0.45 0.55" "0.60 0.40"; do
  tag=${mix// /-}
  run "s13b-mix${tag}-fcn8-small-r2-s0" --family fcn8 --preset small --sources so2sat wudapt --source-mix $mix --lr "$LR" $REC --seed 0
done
best=$(pick $SEL s13b-mix0.30-0.70-fcn8-small-r2-s0 s13b-mix0.45-0.55-fcn8-small-r2-s0 s13b-mix0.60-0.40-fcn8-small-r2-s0)
MIX=${best#s13b-mix}; MIX=${MIX%%-fcn8*}; MIX=${MIX//-/ }
echo "== source mix chosen: $MIX (from $best)"
R2="--sources so2sat wudapt --source-mix $MIX --lr $LR $REC"

# 4. R2
for s in 0 1 2; do
  run "s13b-r2-unet-small-s$s" --family unet --preset small $R2 --seed "$s"
done
run "s13b-r2-unet-medium-s0" --family unet --preset medium $R2 --seed 0

# 5. A1 (needs the 2024 windows of extract_label_windows.py --out-root ..._a1)
A1_LOG=${A1_LOG:-/maps/acz25/logs/multitemporal/fetch_a1.log}
until grep -q "== refetch a1 rc" "$A1_LOG" 2>/dev/null; do echo "== waiting for the A1 download"; sleep 600; done
for s in 0 1 2; do
  run "s13b-a1-unet-small-s$s" --family unet --preset small $R2 --train-year 2024 --seed "$s"
done

# 6. R5
REF=$best
for opt in "eps0.05 --smoothing-eps 0.05" "eps0.1 --smoothing-eps 0.1" "lam0.1 --cost-lambda 0.1" "lam0.3 --cost-lambda 0.3"; do
  set -- $opt
  tag=$1; shift
  run "s13b-r5${tag}-fcn8-small-r2-s0" --family fcn8 --preset small $R2 "$@" --seed 0
done
ref_k=$(val "$REF" val_tta_kappa+val_A_kappa)
cands=""
for tag in eps0.05 eps0.1 lam0.1 lam0.3; do
  k=$(val "s13b-r5${tag}-fcn8-small-r2-s0" val_tta_kappa+val_A_kappa)
  if python -c "import sys; sys.exit(0 if $k >= $ref_k - 0.01 else 1)"; then cands="$cands s13b-r5${tag}-fcn8-small-r2-s0"; fi
done
if [ -z "$cands" ]; then echo "== R5: no setting keeps val kappa within 0.01 of $REF; R5 not run"; exit 0; fi
best=$(pick $SEL $cands)
W=${best#s13b-r5}; W=${W%%-fcn8*}
case $W in eps*) R5="--smoothing-eps ${W#eps}";; lam*) R5="--cost-lambda ${W#lam}";; esac
echo "== R5 chosen: $W (from $best)"
for s in 0 1 2; do
  run "s13b-r5-unet-small-s$s" --family unet --preset small $R2 $R5 --seed "$s"
done
echo "== ladder done"
