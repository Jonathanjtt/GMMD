#!/usr/bin/env bash
# exp6 post-hoc C (student_report.md): hybrid samplers lw_den x exp5 isotropic endpoint student; 1,024 images each,
# FID with exp5's protocol, final-image spectrum.  Resumable (finished image chunks are skipped).
#   tmux new-session -d -s exp6-hybrid 'bash run/exp6_hybrid.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=outputs/exp6_dct_fisher
LOG=run/logs/exp6_hybrid.log
status() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/RUNLOG"; }
MASKS="0000001111 1111110000 1111000000 0000000001"
H=""; for m in $MASKS; do H="$H exp6:hybrid_lw_den_iso$m"; done
status "post-hoc C (hybrids) started"
python -m gmmd.exp6.diag_hybrid generate --masks $MASKS >> $LOG 2>&1 && status "hybrid generation done" \
  || { status "hybrid generation FAILED"; exit 1; }
python -m gmmd.exp6.sampler fid --tag n1024_hybrid --n 1024 --methods exp5:student:ablation_endpoints \
    exp6:student_lw_den $H >> $LOG 2>&1 && status "FID n1024_hybrid done" || { status "FID FAILED"; exit 1; }
python -m gmmd.exp6.diag_hybrid spectrum --methods exp5:student:ablation_endpoints exp6:student_lw_den $H \
    exp6:student_dct_endpoints exp5:coarse:ancestral:20 >> $LOG 2>&1 && status "spectrum done" || status "spectrum FAILED"
status "post-hoc C finished"
