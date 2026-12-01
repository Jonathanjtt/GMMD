#!/usr/bin/env bash
#SBATCH --job-name=gmmd-moment-eval
#SBATCH --account=torch_pr_1164_courant
#SBATCH --partition=l40s_courant,l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/jt4994/GMMD/run/logs/%x-%j.out
#SBATCH --error=/scratch/jt4994/GMMD/run/logs/%x-%j.err
set -euo pipefail
REPO=/scratch/jt4994/GMMD
cd "$REPO"
export PYTHONPATH="$REPO/.runtime/vae-deps:$REPO"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TORCH_HOME="$REPO/.torch-cache" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR="$REPO/.runtime/matplotlib-exp8"
mkdir -p "$MPLCONFIGDIR"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
"$REPO/.venv/bin/python" -m gmmd.experiments.moment_matched_capacity evaluate "$@"
