#!/bin/bash
#SBATCH -J bicg-cpu
#SBATCH -p A4500
#SBATCH -w jrcai15
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 06:00:00
#SBATCH -o results/raw/sweep_cpu_%j.log
# ARCHIVED: job 35338 ran this on jrcai15 (AMD, excluded); job 35342 re-ran it with `sbatch -w jrcai16 -J bicg-cpu-i9`
# (results/raw/sweep_cpu_35342.*). Superseded by scripts/phase3b_cpu5.sbatch (5 runs) and scripts/sweep_all.sbatch.
# CPU sweep 1M..64M: sequential + OpenMP-16 per call (Table 7 CPU col, Figs 3/9).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
OUT=results/raw/sweep_cpu_${SLURM_JOB_ID}.csv
hostname; lscpu | grep -E "Model name|^CPU\(s\)"; md5sum bin/omp
echo "N,threads,seq_iter,seq_err,seq_ms,omp_iter,omp_err,omp_ms,check" > $OUT
for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do
  line=$(./bin/omp $N 16) || line="$N,16,FAIL"
  echo "$line" | tee -a $OUT
done
echo "### DONE"
