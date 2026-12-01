#!/usr/bin/env bash
# exp6 addendum B (preregistration.md): learned-weight DCT student with (lw_den) and without (lw) the content-space
# likelihood at j0-j3; 1,024 images each, FID with exp5's protocol, chain-diversity diagnostic.  Resumable steps.
#   tmux new-session -d -s exp6-den 'bash run/exp6_den.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=outputs/exp6_dct_fisher
LOG=run/logs/exp6_den.log
status() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/RUNLOG"; }
S="python -m gmmd.exp6.sampler"
status "addendum B started"
for spec in "lw 0" "lw_den 1"; do
  set -- $spec
  [ -f $OUT/student/$1/ckpt_final.pt ] || python -m gmmd.exp6.finetune_den train --tag $1 --alpha $2 >> $LOG 2>&1 \
    || { status "finetune $1 FAILED"; exit 1; }
  status "finetune $1 done"
  $S generate --ckpt-tag $1 --n 1024 >> $LOG 2>&1 && status "generate $1 done" || { status "generate $1 FAILED"; exit 1; }
done
$S fid --tag n1024_den --n 1024 --methods teacher exp6:student_lw_den exp6:student_lw exp6:student_dct_endpoints \
    exp5:student:ablation_endpoints exp5:coarse:ancestral:20 >> $LOG 2>&1 && status "FID n1024_den done" || { status "FID FAILED"; exit 1; }
python - <<'PY' >> $LOG 2>&1
import json
d = json.load(open("outputs/exp6_dct_fisher/fid_n1024_den.json"))
ci = d["pairwise_diff_ci95"]["exp6:student_lw_den - exp6:student_lw"]
pt = d["methods"]["exp6:student_lw_den"]["fid"] - d["methods"]["exp6:student_lw"]["fid"]
need = (ci[0] <= 0 <= ci[1]) or abs(pt) < 5
open("outputs/exp6_dct_fisher/den_extension_needed", "w").write("yes" if need else "no")
print("primary B", pt, ci, "inconclusive" if need else "conclusive")
PY
if [[ "$(cat $OUT/den_extension_needed)" == yes ]]; then
  status "addendum B primary inconclusive -> 5,120-image extension (preregistered)"
  $S generate --ckpt-tag lw --n 5120 >> $LOG 2>&1 && $S generate --ckpt-tag lw_den --n 5120 >> $LOG 2>&1 && \
  $S fid --tag n5120_den --n 5120 --methods exp6:student_lw_den exp6:student_lw >> $LOG 2>&1 \
    && status "FID n5120_den done" || status "extension FAILED"
fi
python -m gmmd.exp6.diag_diversity --students dct:lw dct:lw_den --tag den >> $LOG 2>&1 && status "chain diversity (lw, lw_den) done" \
  || status "chain diversity FAILED"
status "addendum B finished"
