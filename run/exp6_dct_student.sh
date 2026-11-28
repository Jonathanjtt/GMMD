#!/usr/bin/env bash
# exp6 addendum A (preregistration.md): the teacher-endpoint DCT student, end to end, on ONE GPU.
#   1. train student/dct_endpoints (12,000 steps, exp5's settings; resumable)
#   2. local held-out evaluation at test 4-7 (primary) and test 0-3 (development) of the DCT student and of
#      exp5's isotropic endpoint student (ablation_endpoints) and main student
#   3. 1,024 images (exp5's x_T and draw seeds), instrumented; FID n = 1,024 with exp5's protocol
#   4. if inconclusive (CI of FID(dct) - FID(ablation) contains 0, or |point| < 5): both students at 5,120 images
#
#   tmux new-session -d -s exp6-student 'bash run/exp6_dct_student.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=outputs/exp6_dct_fisher
LOG=run/logs/exp6_dct_student.log
status() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/RUNLOG"; }
S="python -m gmmd.exp6.sampler"
status "dct student (addendum A) started"
python -m gmmd.exp6.train --tag dct_endpoints >> $LOG 2>&1 && status "train dct_endpoints done" \
  || { status "train dct_endpoints FAILED"; exit 1; }
for t in "4 5 6 7" "0 1 2 3"; do
  python -m gmmd.exp6.run eval --split test --trajs $t --specs student:dct_endpoints student5:ablation_endpoints \
      student5:main >> $LOG 2>&1 && status "local eval test ($t) done" || status "local eval test ($t) FAILED"
done
$S generate --ckpt-tag dct_endpoints --n 1024 >> $LOG 2>&1 && status "generate 1,024 done" \
  || { status "generate FAILED"; exit 1; }
$S fid --tag n1024_dct_student --n 1024 --methods teacher exp6:student_dct_endpoints exp5:student:ablation_endpoints \
    exp5:student:main exp5:student:init_main exp5:coarse:ancestral:10 exp5:coarse:ancestral:20 exp5:coarse:ancestral:50 \
    >> $LOG 2>&1 && status "FID n1024_dct_student done" || { status "FID FAILED"; exit 1; }
python - <<'EOF' >> $LOG 2>&1
import json
d = json.load(open("outputs/exp6_dct_fisher/fid_n1024_dct_student.json"))
P = d["pairwise_diff_ci95"]
k = "exp6:student_dct_endpoints - exp5:student:ablation_endpoints"
ci = P[k]
pt = d["methods"]["exp6:student_dct_endpoints"]["fid"] - d["methods"]["exp5:student:ablation_endpoints"]["fid"]
inconclusive = (ci[0] <= 0 <= ci[1]) or abs(pt) < 5
open("outputs/exp6_dct_fisher/student_extension_needed", "w").write("yes" if inconclusive else "no")
print("primary", pt, ci, "inconclusive" if inconclusive else "conclusive")
EOF
if [[ "$(cat $OUT/student_extension_needed 2>/dev/null)" == yes ]]; then
  status "primary inconclusive at n = 1,024 -> 5,120-image extension (preregistered)"
  $S generate --ckpt-tag dct_endpoints --n 5120 >> $LOG 2>&1 && \
  $S generate --exp5-tag ablation_endpoints --n 5120 >> $LOG 2>&1 && \
  $S fid --tag n5120_students --n 5120 --methods exp6:student_dct_endpoints exp6:exp5_student_ablation_endpoints \
      >> $LOG 2>&1 && status "FID n5120_students done" || status "extension FAILED"
else
  status "primary conclusive at n = 1,024 (no extension)"
fi
python -m gmmd.exp6.run report --split test --trajs 4 5 6 7 --tag students --specs ibw:frozen@25 fisher:dct_h0p25@25 \
    mle:dct_k1 student:dct_endpoints student5:ablation_endpoints student5:main >> $LOG 2>&1 \
  && status "local report (test 4-7, students) written" || status "local report FAILED"
status "dct student (addendum A) finished"
