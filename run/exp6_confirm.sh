#!/usr/bin/env bash
# exp6 Stage-1 confirmation + initialisation sensitivity for the C configuration SELECTED on val by
# the preregistered rule (outputs/exp6_dct_fisher/pilot/report_val.json -> selection.selected).
#
#   SEL_V=dct_h0p5 SEL_IT=25 tmux new-session -d -s exp6-confirm 'bash run/exp6_confirm.sh'
#
# confirmation : test trajectories 4-7 (40 conditions): fits of the selected C up to SEL_IT iterations,
#                evaluations of A (cached exp5 IBW), the selected C and D; report_test.json
# replicate    : the selected C on val with exp5's frozen_r1 seed streams (variant <SEL_V>_r1)
# then the preregistered gate check (pilot/gates.json).  Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
: "${SEL_V:?set SEL_V (selected C variant)}" "${SEL_IT:?set SEL_IT (selected iterations)}"
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
R="python -m gmmd.exp6.run"
OUT=outputs/exp6_dct_fisher
LOG=run/logs/exp6_confirm.log
status() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/RUNLOG"; }
SPECS_T=(ibw:frozen@25 "fisher:$SEL_V@$SEL_IT" mle:dct_k8 mle:dct_k1 mle:iso_k1)
status "confirmation started: $SEL_V @ $SEL_IT"
$R fit --variant "$SEL_V" --split test --trajs 4 5 6 7 --iterations "$SEL_IT" >> $LOG 2>&1 \
  && status "fit test(4-7)/$SEL_V done" || { status "fit test/$SEL_V FAILED"; exit 1; }
$R eval --split test --trajs 4 5 6 7 --specs "${SPECS_T[@]}" >> $LOG 2>&1 \
  && status "eval test(4-7) done" || status "eval test FAILED"
$R fit --variant "${SEL_V}_r1" --split val --iterations "$SEL_IT" >> $LOG 2>&1 \
  && status "fit val/${SEL_V}_r1 done" || status "fit val/${SEL_V}_r1 FAILED"
$R eval --split val --specs "fisher:${SEL_V}_r1@$SEL_IT" >> $LOG 2>&1 \
  && status "eval val/${SEL_V}_r1 done" || status "eval val/${SEL_V}_r1 FAILED"
$R report --split test --specs "${SPECS_T[@]}" >> $LOG 2>&1 && status "report_test written" || status "report_test FAILED"
$R gates --specs "fisher:$SEL_V@$SEL_IT" >> $LOG 2>&1 && status "gates written (pilot/gates.json)" || status "gates FAILED"
status "confirmation finished"
