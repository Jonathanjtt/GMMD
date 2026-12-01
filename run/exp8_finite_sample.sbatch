#!/usr/bin/env bash
#SBATCH --job-name=gmmd-finite-N-control
#SBATCH --account=torch_pr_1164_courant
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/scratch/jt4994/GMMD/run/logs/%x-%j.out
#SBATCH --error=/scratch/jt4994/GMMD/run/logs/%x-%j.err
set -euo pipefail
cd /scratch/jt4994/GMMD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python run/exp8_finite_sample_control.py
