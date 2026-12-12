#!/bin/bash
#SBATCH -J bicg-p3b
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 05:00:00
#SBATCH -o results/raw/phase3b_%j.log
# Phase 3b: CPU sequential + OMP-16, 5 runs per N (Table 7 CPU col, Figs 3/4/9). Run index outermost.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is
SIZES="1000000 2000000 4000000 8000000 16000000 32000000 64000000"
OUT=results/raw/p3_cpu5.csv
echo "run,N,threads,seq_iter,seq_err,seq_ms,omp_iter,omp_err,omp_ms,check" > $OUT
for r in 1 2 3 4 5; do for N in $SIZES; do echo "$r,$(./bin/omp $N 16)" | tee -a $OUT; done; done
echo "### DONE"; date -Is
