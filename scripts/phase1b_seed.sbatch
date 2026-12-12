#!/bin/bash
#SBATCH -J bicg-p1b
#SBATCH -p A4500
#SBATCH -w jrcai16
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH -o results/raw/phase1b_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
echo "### BUILD"; WITH_SEED10=1 bash scripts/build.sh >/dev/null && echo ok
echo "### GPU seed10 (fmt: N,bin,run,iter,err,ms)"
for N in 1000000 2000000 4000000; do
  for b in gpu_nostreams_s10 gpu_streams_s10; do
    for r in 1 2 3; do echo -n "$N,$b,run$r,"; ./bin/$b $N; done
  done
  echo -n "$N,gpu_streams_seq_s10,"; ./bin/gpu_streams_seq_s10 $N
done
echo "### GPU seed1 for comparison"
for N in 2000000 4000000; do echo -n "$N,gpu_streams,"; ./bin/gpu_streams $N; done
echo "### OMP 10T (fmt: N,threads,seq_iter,seq_err,seq_ms,omp_iter,omp_err,omp_ms,check)"
for N in 2000000 4000000; do ./bin/omp $N 10; done
echo "### DONE"
