#!/usr/bin/env bash
#SBATCH --job-name=gmmd-teacher-merge
#SBATCH --account=torch_pr_1164_courant
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/jt4994/GMMD/run/logs/%x-%j.out
#SBATCH --error=/scratch/jt4994/GMMD/run/logs/%x-%j.err
set -euo pipefail
REPO=/scratch/jt4994/GMMD
cd "$REPO"
export PYTHONPATH="$REPO/.runtime/vae-deps:$REPO"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
"$REPO/.venv/bin/python" -m gmmd.experiments.teacher_expansion finalize "$@"
