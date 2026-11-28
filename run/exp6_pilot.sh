#!/usr/bin/env bash
# exp6 Stage-1 pilot on the selection split (val 0-3), as preregistered in
# outputs/exp6_dct_fisher/preregistration.md.  Two workers on ONE GPU:
#   fits   : C (dct_h0p5, dct_h0p25) and B (iso_h0p5), 40 fits each, 200 iterations
#   evals  : A's cached IBW curve and D first, then each Fisher variant once its fits are done
# Resumable: every stage skips finished units (rerun the script after an interruption).
#
#   tmux new-session -d -s exp6-pilot 'bash run/exp6_pilot.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
R="python -m gmmd.exp6.run"
OUT=outputs/exp6_dct_fisher
LOG=run/logs
status() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/RUNLOG"; }
VARIANTS=(dct_h0p5 dct_h0p25 iso_h0p5)
SNAPS=(10 25 50 100 200)
specs_of() { for s in "${SNAPS[@]}"; do printf 'fisher:%s@%s ' "$1" "$s"; done; }

fits() {
  for v in "${VARIANTS[@]}"; do
    $R fit --variant "$v" --split val >> $LOG/exp6_pilot_fit.log 2>&1 \
      && status "fit val/$v done" || { status "fit val/$v FAILED"; return 1; }
  done
}

evals() {
  $R eval --split val --specs ibw:frozen@25 ibw:prior_free@50 ibw:prior_free@100 ibw:prior_free@200 \
      ibw:prior_free@300 ibw:prior_free_fine@10 ibw:frozen_r1@25 mle:dct_k8 mle:dct_k1 mle:iso_k1 \
      >> $LOG/exp6_pilot_eval.log 2>&1 && status "eval val A/D done" || status "eval val A/D FAILED"
  for v in "${VARIANTS[@]}"; do
    until grep -q "fit val/$v done" "$OUT/RUNLOG"; do
      grep -q "fit val/$v FAILED" "$OUT/RUNLOG" && { status "eval val/$v skipped (fit failed)"; return 1; }
      sleep 60
    done
    $R eval --split val --specs $(specs_of "$v") >> $LOG/exp6_pilot_eval.log 2>&1 \
      && status "eval val/$v done" || status "eval val/$v FAILED"
  done
}

status "pilot (val) started"
fits & pf=$!
evals & pe=$!
wait $pf; wait $pe
$R report --split val >> $LOG/exp6_pilot_eval.log 2>&1 && status "pilot report (val) written" || status "pilot report FAILED"
status "pilot (val) finished"
