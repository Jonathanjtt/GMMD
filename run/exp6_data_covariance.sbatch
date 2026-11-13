#!/usr/bin/env bash
#SBATCH --job-name=gmmd-data-cov
#SBATCH --account=torch_pr_1164_courant
#SBATCH --partition=l40s_courant
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/jt4994/GMMD/run/logs/%x-%j.out
#SBATCH --error=/scratch/jt4994/GMMD/run/logs/%x-%j.err
set -euo pipefail
REPO=/scratch/jt4994/GMMD
cd "$REPO"
export PYTHONPATH="$REPO/.runtime/vae-deps:$REPO"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="$REPO/.torch-cache" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR="$REPO/.runtime/matplotlib-exp6-scale"
mkdir -p "$MPLCONFIGDIR"
module_name="$1"
shift
"$REPO/.venv/bin/python" -m "$module_name" "$@"
