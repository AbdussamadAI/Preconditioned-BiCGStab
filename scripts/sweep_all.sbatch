#!/bin/bash
#SBATCH -J bicg-all
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 = paper's Table 6. Do NOT change (jrcai15 is AMD).
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 08:00:00
#SBATCH -o results/raw/sweep_all_%j.log
# Single-node sweep: GPU (no-streams, streams) then CPU (seq + OMP-16), N = 1M..64M, same node & job.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
RUNS=${RUNS:-5}
SIZES="1000000 2000000 4000000 8000000 16000000 32000000 64000000"
GPU=results/raw/sweep_all_${SLURM_JOB_ID}_gpu.csv
CPU=results/raw/sweep_all_${SLURM_JOB_ID}_cpu.csv

echo "### ENV"; hostname; date -Is
lscpu | grep -E "Model name|^CPU\(s\)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
if ! lscpu | grep -q "i9-10900X"; then echo "ABORT: not the i9-10900X node"; exit 1; fi
md5sum bin/gpu_*_s10 bin/omp

echo "### GPU"; echo "N,variant,run,iter,err,ms" > $GPU
for N in $SIZES; do
  ./bin/gpu_streams_s10 $N >/dev/null   # warm-up, discarded
  for b in gpu_nostreams_s10 gpu_streams_s10; do
    for r in $(seq 1 $RUNS); do
      line=$(./bin/$b $N) || line="FAIL,FAIL,FAIL"
      echo "$N,$b,$r,$line" | tee -a $GPU
    done
  done
done

echo "### CPU"; echo "N,threads,seq_iter,seq_err,seq_ms,omp_iter,omp_err,omp_ms,check" > $CPU
for N in $SIZES; do
  line=$(./bin/omp $N 16) || line="$N,16,FAIL"
  echo "$line" | tee -a $CPU
done
echo "### DONE"; date -Is
