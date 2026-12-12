#!/bin/bash
#SBATCH -J bicg-p3c
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 08:00:00
#SBATCH -o results/raw/phase3c_%j.log
# Phase 3c: OpenMP thread sweep (Fig 4), SKIP_SEQ=1 (patch 03), 5 runs. 16 threads come from 3b.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is
SIZES="1000000 2000000 4000000 8000000 16000000 32000000 64000000"
export SKIP_SEQ=1
OUT=results/raw/p3_threads.csv
echo "run,N,threads,seq_iter,seq_err,seq_ms,omp_iter,omp_err,omp_ms,check" > $OUT
for r in 1 2 3 4 5; do for t in 1 2 4 8 10 20 32; do for N in $SIZES; do
  echo "$r,$(./bin/omp $N $t)" | tee -a $OUT
done; done; done
echo "### DONE"; date -Is
