#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export GMMD_DATA_DIR=${GMMD_DATA_DIR:-/home/juntingwu/.gmmd/data}
export PYTHONUNBUFFERED=1
OUT=outputs/exp10_pixel_late400_k1
mkdir -p "$OUT/logs"
G0=${G0:-0}; G1=${G1:-3}
M="python -m gmmd.exp10.run"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
record() { printf '%s %s\n' "$(stamp)" "$*" | tee -a "$OUT/RUNLOG"; }

record "pilot start: GPUs $G0 $G1 (validation and test serialize on $G1)"
python -m pytest -q tests/test_exp10.py | tee "$OUT/logs/tests.log"
CUDA_VISIBLE_DEVICES=$G0 $M inventory | tee "$OUT/logs/inventory.log"

CUDA_VISIBLE_DEVICES=$G0 $M anchors --split train --ids 0 1 2 3 4 5 6 7 > "$OUT/logs/anchors_train.log" 2>&1 & p0=$!
CUDA_VISIBLE_DEVICES=$G1 $M anchors --split val --ids 0 1 2 3 > "$OUT/logs/anchors_val.log" 2>&1 & p1=$!
wait $p1
CUDA_VISIBLE_DEVICES=$G1 $M anchors --split test --ids 0 1 2 3 > "$OUT/logs/anchors_test.log" 2>&1
wait $p0
record "pilot anchors complete"

CUDA_VISIBLE_DEVICES=$G0 $M banks --split train --ids 0 1 2 3 4 5 6 7 --intervals 4 9 > "$OUT/logs/banks_train.log" 2>&1 & p0=$!
CUDA_VISIBLE_DEVICES=$G1 $M banks --split val --ids 0 1 2 3 --intervals 4 9 > "$OUT/logs/banks_val.log" 2>&1 & p1=$!
wait $p1
CUDA_VISIBLE_DEVICES=$G1 $M banks --split test --ids 0 1 2 3 --intervals 4 9 > "$OUT/logs/banks_test.log" 2>&1
wait $p0
record "pilot 64-branch banks complete"

CUDA_VISIBLE_DEVICES=$G0 $M stats --split train --ids 0 1 2 3 4 5 6 7 --intervals 4 9 > "$OUT/logs/stats_train.log" 2>&1 & p0=$!
CUDA_VISIBLE_DEVICES=$G1 $M stats --split val --ids 0 1 2 3 --intervals 4 9 > "$OUT/logs/stats_val.log" 2>&1 & p1=$!
wait $p1
CUDA_VISIBLE_DEVICES=$G1 $M stats --split test --ids 0 1 2 3 --intervals 4 9 > "$OUT/logs/stats_test.log" 2>&1
wait $p0
record "pilot sufficient statistics complete"

CUDA_VISIBLE_DEVICES=$G0 $M train --alpha 0.0 > "$OUT/logs/train_a0.log" 2>&1 & p0=$!
CUDA_VISIBLE_DEVICES=$G1 $M train --alpha 0.1 > "$OUT/logs/train_a0p1.log" 2>&1 & p1=$!
wait $p0; wait $p1
record "pilot loss arms trained"

CUDA_VISIBLE_DEVICES=$G0 $M evaluate --tag pilot_a0p0 > "$OUT/logs/eval_a0.log" 2>&1 & p0=$!
CUDA_VISIBLE_DEVICES=$G1 $M evaluate --tag pilot_a0p1 > "$OUT/logs/eval_a0p1.log" 2>&1 & p1=$!
wait $p0; wait $p1
CUDA_VISIBLE_DEVICES=$G0 $M gate | tee "$OUT/logs/gate.log"
record "pilot finished"
