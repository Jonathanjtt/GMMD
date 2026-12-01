#!/usr/bin/env bash
#SBATCH --job-name=gmmd-exp15-report
#SBATCH --account=torch_pr_1164_courant
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/jt4994/GMMD/run/logs/%x-%j.out
#SBATCH --error=/scratch/jt4994/GMMD/run/logs/%x-%j.err
set -euo pipefail
cd /scratch/jt4994/GMMD
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR=/scratch/jt4994/GMMD/.runtime/matplotlib-exp11
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python run/report_exp15.py
