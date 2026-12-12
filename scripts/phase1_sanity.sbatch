#!/bin/bash
#SBATCH -J bicg-p1
#SBATCH -p A4500
#SBATCH -w jrcai16
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH -o results/raw/phase1_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
N=1000000

echo "### ENV"; hostname; date -Is
nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm --format=csv
/usr/local/cuda/bin/nvcc --version | tail -1; gcc --version | head -1
lscpu | grep -E "Model name|^CPU\(s\)"

echo "### BUILD"; bash scripts/build.sh

echo "### GPU  (fmt: iter,err,ms)"
for b in upstream_gpu_streams gpu_streams gpu_nostreams; do
  for r in 1 2 3; do echo -n "$b,run$r,"; ./bin/$b $N; done
done

echo "### GPU+SEQ  (fmt: N,cpu_iter,cpu_err,cpu_ms,gpu_iter,gpu_err,gpu_ms,check)"
for b in gpu_nostreams_seq gpu_streams_seq; do echo -n "$b,"; ./bin/$b $N; done

echo "### OMP  (fmt: N,threads,seq_iter,seq_err,seq_ms,omp_iter,omp_err,omp_ms,check)"
for t in 1 10 16; do ./bin/omp $N $t; done
echo "### DONE"; date -Is
