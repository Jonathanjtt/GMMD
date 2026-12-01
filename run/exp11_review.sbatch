#!/usr/bin/env bash
#SBATCH --job-name=gmmd-exp11-review
#SBATCH --account=torch_pr_1164_courant
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/jt4994/GMMD/run/logs/%x-%j.out
#SBATCH --error=/scratch/jt4994/GMMD/run/logs/%x-%j.err
set -euo pipefail
cd /scratch/jt4994/GMMD
export PYTHONPATH="$PWD/.runtime/vae-deps:$PWD"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python run/review_exp11.py
