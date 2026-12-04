#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export GMMD_DATA_DIR=${GMMD_DATA_DIR:-/home/juntingwu/.gmmd/data}
export PYTHONPATH=${PYTHONPATH:-.}
export PYTHONUNBUFFERED=1

CFG=exp10_pixel_late400_k1_full_noval
OUT=outputs/exp10_pixel_late400_k1_full_noval
M="python -m gmmd.exp10.run --config $CFG"
G0=${G0:-0}; G1=${G1:-3}
[[ "$G0" =~ ^[0-3]$ && "$G1" =~ ^[0-3]$ && "$G0" != "$G1" ]] || {
  echo "Set G0 and G1 to two distinct GPU indices (0–3)." >&2
  exit 2
}
mkdir -p "$OUT/logs"
exec 9>"$OUT/runner.flock"
flock -n 9 || { echo "Full-run runner already active." >&2; exit 1; }

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
record() { printf '%s %s\n' "$(stamp)" "$*" | tee -a "$OUT/RUNLOG"; }
cleanup() {
  local pids
  pids=$(jobs -pr || true)
  if [[ -n "$pids" ]]; then kill $pids 2>/dev/null || true; fi
}
trap cleanup EXIT

record "full no-validation run start; GPUs $G0 $G1; pilot and gate intentionally skipped"
python -m pytest -q tests/test_exp10.py | tee "$OUT/logs/tests.log"
$M prepare-full | tee "$OUT/logs/prepare.log"

record "reconstructing missing train anchors only"
CUDA_VISIBLE_DEVICES=$G0 $M anchors --main --split train --ids $(seq 0 63) \
  2>&1 | tee "$OUT/logs/anchors_train.log"
record "all 64 train anchor trajectories available"

worker() {
  local gpu=$1 first=$2 last=$3 shard=$4
  local ids
  ids=$(seq "$first" "$last")
  echo "[$(stamp)] shard $shard GPU $gpu banks parents $first..$last"
  CUDA_VISIBLE_DEVICES=$gpu $M banks --main --split train --ids $ids
  echo "[$(stamp)] shard $shard GPU $gpu stats parents $first..$last"
  CUDA_VISIBLE_DEVICES=$gpu $M stats --main --split train --ids $ids
  echo "[$(stamp)] shard $shard complete"
}

record "starting two resumable bank/stat shards"
worker "$G0" 0 31 0 >> "$OUT/logs/two_gpu_shard0.log" 2>&1 & p0=$!
worker "$G1" 32 63 1 >> "$OUT/logs/two_gpu_shard1.log" 2>&1 & p1=$!
status=0
for p in $p0 $p1; do wait "$p" || status=1; done
if [[ $status -ne 0 ]]; then
  record "one or more data shards failed; rerun resumes from per-bank checkpoints"
  exit 1
fi
record "all 640 training banks and sufficient statistics complete"

$M audit-full | tee "$OUT/logs/data_audit.log"
record "data audit passed; starting fixed 6000-update alpha=0 training without validation"
CUDA_VISIBLE_DEVICES=$G0 $M train-full-noval 2>&1 | tee "$OUT/logs/train_full_noval.log"
record "training complete; finalizing report"
$M finalize-full | tee "$OUT/logs/finalize.log"
record "full no-validation run complete"
