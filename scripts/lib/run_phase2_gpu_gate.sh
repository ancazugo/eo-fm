#!/usr/bin/env bash
# Shared GPU admission gate for the Phase 2 chains.
#
# The machine has ONE Tesla T4 (15,360 MiB) and it is shared. A patch_classification
# run at --preset small / --batch-size 256 peaks at 3,681 MiB and holds the SMs at
# ~93% (measured: W&B system metrics for the anchor run p3x6xm0v), so a chain that
# launches into a busy card either OOMs at startup or crawls.
#
# Sourced by the chain scripts. wait_for_gpu blocks until the card has room, which
# is also what lets a second chain start early if the card frees up — concurrency
# when it is actually available, rather than assumed.

GPU_NEED_MIB=${GPU_NEED_MIB:-5000}     # 3,681 measured + ~1.3 GB headroom
GPU_POLL_SECONDS=${GPU_POLL_SECONDS:-120}

# Free GPU memory in MiB, or nothing if it cannot be read. nvidia-smi first; when it gives
# no number, ask torch. On 2026-12-17 nvidia-smi failed with "Driver/library version
# mismatch" (printed on stdout, so the old emptiness test did not catch it) while CUDA
# itself still worked.
gpu_free_mib () {
  local free
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [[ ! $free =~ ^[0-9]+$ ]]; then
    free=$(python -c "import torch; print(torch.cuda.mem_get_info()[0] // 2**20)" 2>/dev/null | tail -1)
  fi
  [[ $free =~ ^[0-9]+$ ]] && echo "$free"
}

wait_for_gpu () {
  local label=$1 waited=0 free
  while true; do
    free=$(gpu_free_mib)
    if [[ -z "$free" ]]; then
      echo "$(date -Is) [$label] neither nvidia-smi nor torch gave a reading — proceeding anyway"
      return 0
    fi
    if (( free >= GPU_NEED_MIB )); then
      echo "$(date -Is) [$label] GPU has ${free} MiB free (need ${GPU_NEED_MIB}) — starting after ${waited}s of waiting"
      return 0
    fi
    if (( waited % 1800 == 0 )); then
      echo "$(date -Is) [$label] waiting for GPU: ${free} MiB free, need ${GPU_NEED_MIB} (${waited}s so far)"
    fi
    sleep "$GPU_POLL_SECONDS"
    waited=$(( waited + GPU_POLL_SECONDS ))
  done
}

# Whether a run already finished, so a paused chain can resume without redoing
# work. Keyed on the completion marker rather than on the log file existing: a
# run that crashed or was interrupted leaves a log behind too, and skipping it
# would silently drop a seed from the band it belongs to.
#
# TWO markers, because semantic_segmentation.py has two exits: the normal one
# logs "Run complete. Outputs in ...", but under --no-inference it logs
# "--no-inference: skipping city rasters. Outputs in ..." and returns before
# reaching it. Matching only the first made this predicate permanently false for
# every --no-inference seg run -- which is every row in run_seg_ladder.sh, so its
# resume logic never fired and a re-run would have re-trained finished rows from
# scratch (~10 GPU-hours for rows 4-5). It also made any waiter built on this
# helper report a healthy run as crashed.
already_complete () {
  local log=$1
  [[ -f $log ]] && grep -qE \
    "Run complete\. Outputs in|--no-inference: skipping city rasters\. Outputs in" "$log"
}

# Free space required on the OUTPUT filesystem before a run may start.
#
# On 2026-09-09 /maps hit 126T/126T with zero bytes free. The chains failed in
# the worst possible way: `python ... > "$log"` TRUNCATES the log before the
# write is attempted, and truncation needs no free blocks -- so two in-flight
# runs' full epoch histories were destroyed and replaced with 0-byte files,
# while the chain raced through every remaining row logging "finished (exit 0)".
# Checking first means a full disk stops the chain loudly instead of quietly
# eating the evidence.
DISK_NEED_MIB=${DISK_NEED_MIB:-2048}

have_disk () {
  local dir=$1 avail="" q="" used="" d
  # On CephFS the binding limit is a directory quota (e.g. 8 TiB on /maps/acz25), which df does
  # not show: df reports the whole shared filesystem. Use the nearest ancestor's quota if any.
  d=$(readlink -f "$dir")
  while [[ -n "$d" && "$d" != "/" ]]; do
    q=$(getfattr --only-values -n ceph.quota.max_bytes "$d" 2>/dev/null)
    if [[ "$q" =~ ^[0-9]+$ ]] && (( q > 0 )); then
      used=$(getfattr --only-values -n ceph.dir.rbytes "$d" 2>/dev/null)
      [[ "$used" =~ ^[0-9]+$ ]] && { avail=$(( (q - used) / 1048576 )); break; }
    fi
    d=$(dirname "$d")
  done
  [[ -z "$avail" ]] && avail=$(df -Pm "$dir" 2>/dev/null | awk 'NR==2 {print $4}')
  [[ -z "$avail" ]] && return 0        # unreadable: do not block on it
  (( avail >= DISK_NEED_MIB ))
}
