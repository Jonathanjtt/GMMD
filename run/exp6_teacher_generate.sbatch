#!/usr/bin/env bash
#SBATCH --job-name=gmmd-teacher
#SBATCH --account=torch_pr_1164_courant
#SBATCH --partition=h200_courant
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/jt4994/GMMD/run/logs/%x-%j.out
#SBATCH --error=/scratch/jt4994/GMMD/run/logs/%x-%j.err
set -euo pipefail
REPO=/scratch/jt4994/GMMD
cd "$REPO"
export PYTHONPATH="$REPO/.runtime/vae-deps:$REPO"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
"$REPO/.venv/bin/python" -m gmmd.experiments.teacher_expansion generate --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
