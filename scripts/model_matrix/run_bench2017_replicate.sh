#!/usr/bin/env bash
# Three-seed replication of the 2017 benchmark, one recipe for every input.
#
# Pre-registered in RESULTS.md, "Pre-registration: replication of the 2017 benchmark over
# three seeds, one recipe for every input" (2026-12-22, the author's decisions): 109 runs,
# named bench2017r-<input>-<family>-<preset>-s<seed>.
#   classification  every input on list L (diagnostics/patch_manifest_v1_dclimate2017.parquet),
#                   missing pixels masked (the classification recipe of the single-seed runs)
#   segmentation    every input with missing pixels masked; plus Tessera v1.1 with gaps as
#                   zeros (the gap check)
# Seed-0 cells already trained under this recipe are reused, not retrained (listed in
# run_bench2017r_score.sh): Tessera v1.1 and Sentinel-1/2 classification, the Tessera v2
# MobileNet small control C1, and both Tessera v1.1 segmentation sets.
#
# SCOPE REDUCED 2026-12-24 (the author's decision; DECISIONS.md and RESULTS.md, "Scope of the
# replication reduced"). The paper needs the benchmark for three choices behind the maps, so
# three seeds go only to the headline models: the linear probe, MobileNet nano and small
# (classification) and U-Net small (segmentation, gaps masked). The other models keep one seed.
# The default queue is this reduced one (51 jobs); BENCH2017R_SCOPE=full lists the 109 registered
# jobs again, so the cut ones can still be run if a reviewer asks.
#   AlphaEarth check   the same headline models at seed 0 on the current AlphaEarth mosaic
#                      (input key aefm = aef_mosaic / AEF_Mosaic), beside the old source.coop copy
#                      (aef). Mosaic jobs wait for $Q/ready_aefm_cls / ready_aefm_seg, written by
#                      run_bench2017r_aefm_extract.sh. Scored by run_bench2017r_aefcheck_score.sh
#                      (complete 2026-12-28; run by hand to redo it).
#   AlphaEarth = mosaic  2026-12-29, the author's decision after the check (RESULTS.md,
#                      "Pre-registration: AlphaEarth in the paper is the current mosaic"): the
#                      paper reports the mosaic, so the 12 runs held for the check are queued on
#                      it (seeds 1 and 2 of the headline models, seed 0 of shallow CNN and ResNet).
#                      `list held [aef|aefm]` still prints that set for either copy.
#                      Later the same day the author asked for the three segmentation models the
#                      mosaic still lacked (FCN-8 nano and small, U-Net nano, seed 0), so that no
#                      AlphaEarth number in the paper comes from the old copy (RESULTS.md,
#                      "Pre-registration: the three remaining segmentation models ...").
#   Tessera v2 FCN-8 small   2026-12-31, the author's decision: the one model the one-recipe
#                      table still lacked (seed 0, gaps masked; one of the jobs cut on 2026-12-24).
#
# Usage
#   bash scripts/model_matrix/run_bench2017_replicate.sh list        # the queue, in order
#   bash scripts/model_matrix/run_bench2017_replicate.sh list for seg     # the order a worker takes jobs (cls|seg first)
#   bash scripts/model_matrix/run_bench2017_replicate.sh list held aefm   # the 12 AlphaEarth runs added 2026-12-29
#   bash scripts/model_matrix/run_bench2017_replicate.sh status      # done / running / failed / waiting
#   bash scripts/model_matrix/run_bench2017_replicate.sh worker <i>  # claim and run jobs until none are left
#
# Two workers share the queue (tmux windows bench2017r_w0* and bench2017r_w1*). An even worker
# takes segmentation jobs first and an odd one classification jobs first, each falling back to
# the other kind, so the usual load is one of each (the pairing the throughput check covered).
# The two jobs the stop rule can still stop (LAST_JOBS) are taken only when nothing else is
# left to claim, so a stop strands nothing behind them.
# A worker claims
# a job by creating $Q/claims/<job> (mkdir is atomic), so no job runs twice; a claim whose
# worker died is released when a worker next starts. A job is done when its probability file
# exists, so a restart redoes only unfinished jobs; a classification run whose training
# finished but whose scoring pass did not is only scored again.
#
# Control files in $Q:
#   STOP              no worker claims another job (set by the stop rule, by 3 failures, or by hand)
#   stop_worker_<i>   worker <i> claims no more jobs (the throughput check: if two runs at once
#                     slow each other by 1.5x or more, worker 1 is stopped this way)
# Running jobs always finish; nothing here kills a process.
#
# After every finished job the replication is scored twice (run_bench2017r_score.sh, one at a
# time under a lock): with the old AlphaEarth copy on all nine cities (diagnostics/bench2017r/)
# and with the mosaic on the eight cities it covers (diagnostics/bench2017r_mosaic/, the paper's
# AlphaEarth). After a seed-0 Tessera v2 or old-copy AlphaEarth job the pre-registered stop rule
# is checked (src/diagnostics/bench2017r_guard.py): a classifier more than 0.04 kappa from the
# saved model of the same input and model sets STOP for the author's decision. Since 2026-12-28
# segmentation cells over the limit are reported in guard.log and no longer stop the queue.

set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root: this file lives in scripts/<group>/
source ./scripts/lib/run_phase2_gpu_gate.sh
source /maps/acz25/envs/eo_fm-env/bin/activate
source .env
export SQLITE_USE_OGR_VFS=YES OGR_SQLITE_JOURNAL=OFF NUMPY_MADVISE_HUGEPAGE=0
export EO_FM_STATS_CACHE_DIR=${EO_FM_STATS_CACHE_DIR:-/maps/acz25/cache/channel_stats}
# alpha_earth_coop is deprecated (tiles deleted 2026-10-26); its So2Sat extractions and city
# grids are kept, and the CLIs accept it only when named here. --embedding-dir is read only for
# city maps, which --no-inference skips.
export EO_FM_ALLOW_DEPRECATED=alpha_earth_coop

D=${DATA_DIR:-/maps/acz25/phd-thesis-data}
S=$D/input/So2Sat-LCZ42/v4
CLS=$D/output/lcz-classification/dl                 # classification runs (as the single-seed ones)
SC=/scratch/acz25/eo_fm/output
SEG=$SC/seg                                         # segmentation runs (as the single-seed ones)
RSR=$SC/bench2017r_rescore                          # classification probabilities, one dir per run
Q=$SC/bench2017r_queue
CLS_LOGS=$CLS/_experiment_logs
SEG_LOGS=$SEG/_experiment_logs
MANIFEST=diagnostics/patch_manifest_v1_dclimate2017.parquet
mkdir -p "$Q/claims" "$Q/failed" "$RSR/_logs" "$CLS_LOGS" "$SEG_LOGS" "$EO_FM_STATS_CACHE_DIR"

CLS_COMMON=(
  --so2sat-dir "$S" --cities-dir "$S/cities"
  --year 2017 --patch-size 32 --num-workers 8 --batch-size 256
  --lr 5e-4 --warmup-epochs 3 --weight-decay 1e-3 --mixup-alpha 0.4
  --label-smoothing 0.1 --class-weights sqrt_inv_freq --monitor val_kappa --tta
  --max-epochs 50 --early-stopping-patience 10
  --patch-manifest "$MANIFEST"
  --global-split --global-gpkg "$S/patches_reference_rxr.gpkg"
  --output-dir "$CLS"
  --no-inference
)
SEG_COMMON=(
  --cities-dir "$S/cities" --cities all
  --year 2017 --label-source gpkg
  --normalize channel --dice-weight 0.0 --monitor val_kappa --tta
  --lr 5e-4 --warmup-epochs 3 --weight-decay 1e-3
  --label-smoothing 0.1 --class-weights sqrt_inv_freq
  --max-epochs 50 --early-stopping-patience 10
  --batch-size 16 --num-workers 4
  --split-mode global --val-inner-cities 6 --buffer-km 1.3
  --full-patch-eval
  --no-inference
  --output-dir "$SEG"
)

input_args () {   # $1 input key -> embedding arguments
  case $1 in
    dclim) echo "--output-name GeoTessera_v1.1_dClimate --embedding-name tesserav1.1_dclimate --embedding-dir $D/input/GeoTessera/v1.1-dclimate_cache" ;;
    v2)    echo "--output-name GeoTessera_v2 --embedding-name tesserav2 --embedding-dir /tessera/v2/large_student" ;;
    aef)   echo "--output-name AlphaEarthCoop --embedding-name alpha_earth_coop --embedding-dir $D/input/Google/AlphaEarth/coop" ;;
    aefm)  echo "--output-name AEF_Mosaic --embedding-name aef_mosaic --embedding-dir $D/input/Google/AlphaEarth/aef_mosaic_cache" ;;
    sen12) echo "--output-name Sentinel12 --embedding-name sentinel12 --embedding-dir $S" ;;
    *) echo "unknown input $1" >&2; return 1 ;;
  esac
}
outname () { case $1 in dclim) echo GeoTessera_v1.1_dClimate;; v2) echo GeoTessera_v2;;
                        aef) echo AlphaEarthCoop;; aefm) echo AEF_Mosaic;; sen12) echo Sentinel12;; esac; }

# ── the queue ───────────────────────────────────────────────────────────────
# One line per job: name kind input family preset seed gpu_need_mib [nodata]
CLS_LADDER=("shallow_cnn nano 2000" "shallow_cnn small 2000" "mobilenet nano 2500"
            "mobilenet small 3000" "linear_probe nano 1500" "resnet nano 3000" "resnet small 4000")
SEG_LADDER=("fcn8 nano" "unet nano" "fcn8 small" "unet small")

cls_jobs () {   # $1 input $2 seed
  local row f p need
  for row in "${CLS_LADDER[@]}"; do
    read -r f p need <<< "$row"
    # seed 0 of Tessera v2 MobileNet small is control C1, already trained on L
    [[ $1 == v2 && $2 == 0 && $f == mobilenet && $p == small ]] && continue
    echo "bench2017r-$1-$f-$p-s$2 cls $1 $f $p $2 $need"
  done
}
seg_jobs () {   # $1 input $2 nodata (mask|zero) $3 seed
  local row f p tag=$1-$2
  for row in "${SEG_LADDER[@]}"; do
    read -r f p <<< "$row"
    echo "bench2017r-$tag-$f-$p-s$3 seg $1 $f $p $3 6000 $2"
  done
}
interleave () {   # alternate the lines of two job lists (classification / segmentation)
  local -a a b; mapfile -t a < <(eval "$1"); mapfile -t b < <(eval "$2")
  local i n=$(( ${#a[@]} > ${#b[@]} ? ${#a[@]} : ${#b[@]} ))
  for (( i = 0; i < n; i++ )); do
    [[ -n ${a[i]:-} ]] && echo "${a[i]}"
    [[ -n ${b[i]:-} ]] && echo "${b[i]}"
  done
}
queue_full () {   # the 109 jobs registered on 2026-12-22
  # Seed 0 of the cells the new recipe changes: the one-recipe table is complete first.
  interleave "cls_jobs v2 0; cls_jobs aef 0" "seg_jobs v2 mask 0; seg_jobs aef mask 0"
  local s
  for s in 1 2; do
    interleave "cls_jobs dclim $s; cls_jobs v2 $s; cls_jobs aef $s; cls_jobs sen12 $s" \
               "seg_jobs dclim mask $s; seg_jobs v2 mask $s; seg_jobs aef mask $s; seg_jobs dclim zero $s"
  done
}

# The reduced scope of 2026-12-24: headline models only.
HEAD_CLS=("linear_probe nano 1500" "mobilenet nano 2500" "mobilenet small 3000")
head_cls () {   # $1 input $2 seed -> the three headline classifiers
  local row f p need
  for row in "${HEAD_CLS[@]}"; do
    read -r f p need <<< "$row"
    [[ $1 == v2 && $2 == 0 && $f == mobilenet && $p == small ]] && continue   # control C1
    echo "bench2017r-$1-$f-$p-s$2 cls $1 $f $p $2 $need"
  done
}
head_seg () {   # $1 input $2 seed -> U-Net small, gaps masked
  echo "bench2017r-$1-mask-unet-small-s$2 seg $1 unet small $2 6000 mask"
}
queue_core () {
  # 1. The AlphaEarth check, seed 0: the old copy and the current mosaic. The mosaic's
  #    segmentation run comes first because the old copy has a saved U-Net small to read against.
  head_cls aef 0; head_cls aefm 0
  head_seg aefm 0; head_seg aef 0
  # 2. Tessera v2, seed 0: the rest of the one-recipe table.
  head_cls v2 0; head_seg v2 0
  # 3. Seeds 1 and 2 of the headline models. AlphaEarth is the mosaic (aefm) since 2026-12-29;
  #    its runs follow each seed's other inputs.
  local s i row f p need
  for s in 1 2; do
    for i in dclim v2 sen12 aefm; do head_cls "$i" "$s"; done
    for i in dclim v2 aefm; do head_seg "$i" "$s"; done
  done
  #    The mosaic's remaining seed-0 models, for the one-seed table. No stop rule applies to
  #    them: there is no saved mosaic model to read against.
  for row in "shallow_cnn nano 2000" "shallow_cnn small 2000" "resnet nano 3000" "resnet small 4000"; do
    read -r f p need <<< "$row"
    echo "bench2017r-aefm-$f-$p-s0 cls aefm $f $p 0 $need"
  done
  #    ... and its three remaining segmentation models (added 2026-12-29, the author's decision),
  #    so the paper's AlphaEarth column comes from one copy. U-Net small is the check's run above.
  for row in "fcn8 nano" "unet nano" "fcn8 small"; do
    read -r f p <<< "$row"
    echo "bench2017r-aefm-mask-$f-$p-s0 seg aefm $f $p 0 6000 mask"
  done
  #    Tessera v2 FCN-8 small (added 2026-12-31, the author's decision): the last empty cell of
  #    the one-seed table. Segmentation, so the stop rule only reports it.
  echo "bench2017r-v2-mask-fcn8-small-s0 seg v2 fcn8 small 0 6000 mask"
  # 4. Last (moved here 2026-12-28): Tessera v2 ResNet at seed 0, for the one-seed table. They are
  #    the only jobs left that the stop rule can still stop, so a stop strands nothing behind them
  #    (queue_for keeps them last for a worker of either preference: LAST_JOBS).
  echo "bench2017r-v2-resnet-nano-s0 cls v2 resnet nano 0 3000"
  echo "bench2017r-v2-resnet-small-s0 cls v2 resnet small 0 4000"
}
queue_held () {   # the 12 AlphaEarth runs held for the check; ${1:-aef} is the copy (aefm is queued above)
  local c=${1:-aef} s row f p need
  for s in 1 2; do head_cls "$c" "$s"; head_seg "$c" "$s"; done
  for row in "shallow_cnn nano 2000" "shallow_cnn small 2000" "resnet nano 3000" "resnet small 4000"; do
    read -r f p need <<< "$row"
    echo "bench2017r-$c-$f-$p-s0 cls $c $f $p 0 $need"
  done
}
queue () {
  case ${BENCH2017R_SCOPE:-core} in
    core) queue_core ;;
    full) queue_full ;;
    *) echo "BENCH2017R_SCOPE must be core or full" >&2; return 1 ;;
  esac
}
# Reduced scope only: the jobs the stop rule can still stop. A worker takes them when nothing
# else is left to claim. Without this a worker that prefers classification reached them before
# the segmentation jobs it falls back to, and a stop would have stranded those.
LAST_JOBS='^bench2017r-v2-resnet-(nano|small)-s0 '
queue_for () {   # $1 preferred kind (cls|seg): its jobs first, in queue order, then the others, then LAST_JOBS
  if [[ ${BENCH2017R_SCOPE:-core} == core ]]; then
    queue | grep -Ev "$LAST_JOBS" | awk -v k="$1" '$2 == k'
    queue | grep -Ev "$LAST_JOBS" | awk -v k="$1" '$2 != k'
    queue | grep -E "$LAST_JOBS"
  else
    queue | awk -v k="$1" '$2 == k'
    queue | awk -v k="$1" '$2 != k'
  fi
}
gated () {   # $1 job line -> true while the job's input is not extracted yet
  local name kind input
  read -r name kind input _ <<< "$1"
  [[ $input == aefm && ! -f $Q/ready_aefm_$kind ]]
}

probs_of () {   # $1 job line -> the file whose existence means the job is done
  local name kind input f p seed
  read -r name kind input f p seed _ <<< "$1"
  if [[ $kind == cls ]]; then echo "$RSR/$name/ensemble_1models_test/probs.npz"
  else echo "$SEG/$name/probs_patch_exact.npz"; fi
}

# ── one job ─────────────────────────────────────────────────────────────────
run_job () {   # $1 job line; returns the exit status of the first failing step
  local name kind input f p seed need nodata
  read -r name kind input f p seed need nodata <<< "$1"
  local emb; emb=$(input_args "$input") || return 1
  local on; on=$(outname "$input")
  GPU_NEED_MIB=$need wait_for_gpu "$name"
  if [[ $kind == cls ]]; then
    local log=$CLS_LOGS/$name.log ck=$CLS/$name/${f}_${p}_${on}_global-best.pt rc=0
    have_disk "$CLS_LOGS" || { echo "=== $(date -Is) under ${DISK_NEED_MIB} MiB free on $CLS_LOGS ==="; return 1; }
    if ! { already_complete "$log" && [[ -f $ck ]]; }; then
      echo "=== $(date -Is) [w$W] starting $name (train) ==="
      # shellcheck disable=SC2086
      python src/patch_classification.py "${CLS_COMMON[@]}" $emb \
        --family "$f" --preset "$p" --seed "$seed" --run-name "$name" > "$log" 2>&1 || rc=$?
      (( rc == 0 )) || { tail -15 "$log"; return $rc; }
    fi
    [[ -f $ck ]] || { echo "=== no checkpoint $ck after training ==="; return 1; }
    echo "=== $(date -Is) [w$W] scoring pass $name ==="
    local elog=$RSR/_logs/$name.log
    local ename; ename=$(sed -n 's/.*--embedding-name \([^ ]*\).*/\1/p' <<< "$emb")
    python src/ensemble_eval.py --so2sat-dir "$S" --year 2017 \
      --global-gpkg "$S/patches_reference_rxr.gpkg" --split test --tta \
      --batch-size 512 --num-workers 8 --output-dir "$RSR/$name" \
      --model "$on,$ename,$ck,$f,$p" > "$elog" 2>&1 || { rc=$?; tail -15 "$elog"; return $rc; }
  else
    local log=$SEG_LOGS/$name.log rc=0
    have_disk "$SEG" || { echo "=== $(date -Is) under ${DISK_NEED_MIB} MiB free on $SEG ==="; return 1; }
    echo "=== $(date -Is) [w$W] starting $name (train, nodata $nodata) ==="
    # shellcheck disable=SC2086
    python src/semantic_segmentation.py "${SEG_COMMON[@]}" $emb --nodata-mode "$nodata" \
      --family "$f" --preset "$p" --seed "$seed" --run-name "$name" > "$log" 2>&1 || rc=$?
    (( rc == 0 )) || { tail -15 "$log"; return $rc; }
  fi
  [[ -f $(probs_of "$1") ]] || { echo "=== $name exited 0 but wrote no probabilities ==="; return 1; }
  return 0
}

after_job () {   # $1 job line: score, then the stop rule for seed-0 Tessera v2 / AlphaEarth
  local name kind input f p seed
  read -r name kind input f p seed _ <<< "$1"
  (
    flock 9
    bash scripts/model_matrix/run_bench2017r_score.sh > "$Q/score.log" 2>&1 \
      || echo "=== $(date -Is) scoring failed, see $Q/score.log ==="
    BENCH2017R_ALPHAEARTH=mosaic bash scripts/model_matrix/run_bench2017r_score.sh > "$Q/score_mosaic.log" 2>&1 \
      || echo "=== $(date -Is) scoring with the mosaic failed, see $Q/score_mosaic.log ==="
    if [[ $seed == 0 && ( $input == v2 || $input == aef ) ]]; then
      python src/diagnostics/bench2017r_guard.py \
        --new diagnostics/bench2017r/bench2017_scores.csv \
        --saved diagnostics/bench2017/bench2017_scores.csv \
        --accepted diagnostics/bench2017r/guard_accepted.txt \
        --stop-pipelines classification | tee -a "$Q/guard.log"
      if (( PIPESTATUS[0] == 3 )); then
        echo "stop rule broken after $name ($(date -Is)); see $Q/guard.log" > "$Q/STOP"
        echo "=== $(date -Is) STOP: pre-registered stop rule broken after $name ==="
      fi
    fi
  ) 9> "$Q/score.lock"
}

release_stale_claims () {
  local c pid
  for c in "$Q"/claims/*/; do
    [[ -d $c ]] || continue
    pid=$(cat "$c/pid" 2>/dev/null || echo "")
    if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then continue; fi
    echo "=== $(date -Is) releasing stale claim $(basename "$c") (pid ${pid:-none}) ==="
    rm -rf "$c"
  done
}

worker () {
  W=$1
  echo "=== $(date -Is) worker $W starting (pid $$) ==="
  release_stale_claims
  local pref=seg; (( W % 2 )) && pref=cls
  echo "=== $(date -Is) worker $W takes $pref jobs first (scope ${BENCH2017R_SCOPE:-core}) ==="
  local ran=0 line name
  while :; do
    [[ -f $Q/STOP ]] && { echo "=== $(date -Is) [w$W] STOP present: $(cat "$Q/STOP") ==="; break; }
    [[ -f $Q/stop_worker_$W ]] && { echo "=== $(date -Is) [w$W] stop_worker_$W present ==="; break; }
    local claimed=""
    while read -r line; do
      name=${line%% *}
      [[ -f $(probs_of "$line") ]] && continue
      [[ -f $Q/failed/$name ]] && continue
      gated "$line" && continue
      if mkdir "$Q/claims/$name" 2>/dev/null; then
        echo $$ > "$Q/claims/$name/pid"; echo "$W" > "$Q/claims/$name/worker"
        claimed=$line; break
      fi
    done < <(queue_for "$pref")
    [[ -n $claimed ]] || { echo "=== $(date -Is) [w$W] nothing left to claim ==="; break; }
    name=${claimed%% *}
    ran=$((ran+1))
    local rc=0
    run_job "$claimed" || rc=$?
    echo "=== $(date -Is) [w$W] finished $name (exit $rc) ==="
    rm -rf "$Q/claims/$name"
    if (( rc != 0 )); then
      echo "exit $rc $(date -Is) worker $W" > "$Q/failed/$name"
      if (( ran == 1 )); then
        echo "=== $(date -Is) [w$W] the first job failed, which points at the setup: worker stops ==="
        break
      fi
      if (( $(ls "$Q/failed" | wc -l) >= 3 )); then
        echo "3 failed jobs ($(date -Is)); see $Q/failed" > "$Q/STOP"
      fi
      continue
    fi
    after_job "$claimed"
  done
  echo "=== $(date -Is) worker $W done ($ran jobs claimed) ==="
}

status () {
  local line name done=0 run=0 fail=0 wait=0 gate=0
  while read -r line; do
    name=${line%% *}
    if [[ -f $(probs_of "$line") ]]; then done=$((done+1))
    elif [[ -d $Q/claims/$name ]]; then run=$((run+1)); echo "running: $name (worker $(cat "$Q/claims/$name/worker" 2>/dev/null))"
    elif [[ -f $Q/failed/$name ]]; then fail=$((fail+1)); echo "failed:  $name ($(cat "$Q/failed/$name"))"
    elif gated "$line"; then gate=$((gate+1))
    else wait=$((wait+1)); fi
  done < <(queue)
  echo "done $done, running $run, failed $fail, waiting $wait, waiting for the mosaic extraction $gate, total $((done+run+fail+wait+gate)) (scope ${BENCH2017R_SCOPE:-core})"
  [[ -f $Q/STOP ]] && echo "STOP: $(cat "$Q/STOP")"
  ls "$Q"/stop_worker_* 2>/dev/null
  return 0
}

case ${1:-} in
  list)   if [[ ${2:-} == held ]]; then queue_held "${3:-aef}"
          elif [[ ${2:-} == for ]]; then
            [[ ${3:-} == cls || ${3:-} == seg ]] || { echo "usage: $0 list for cls|seg"; exit 1; }
            queue_for "$3"
          else queue; fi ;;
  status) status ;;
  worker) [[ -n ${2:-} ]] || { echo "usage: $0 worker <i>"; exit 1; }; worker "$2" ;;
  *) echo "usage: $0 list [for cls|seg | held [aef|aefm]]|status|worker <i>"; exit 1 ;;
esac
