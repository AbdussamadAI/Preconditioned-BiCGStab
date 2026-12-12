#!/bin/bash
#SBATCH -J bicg-p3d
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -o results/raw/phase3d_%j.log
# Phase 3d: does eager module loading explain Table 8's ~1.1 s constant offset in cuBLAS/overall?
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is; nvidia-smi --query-gpu=persistence_mode --format=csv
R=results/raw/p3_eager; mkdir -p $R
echo "### nsys (fmt below: program output then nsys)"
for mode in LAZY EAGER; do for N in 1000000 2000000 4000000 8000000; do
  o=$R/gpu_nostreams_s10_${mode}_$((N/1000000))M
  echo -n "$mode,$N,"; CUDA_MODULE_LOADING=$mode nsys profile -t cuda,nvtx --force-overwrite true -o $o ./bin/gpu_nostreams_s10 $N 2>/dev/null | grep -E '^[0-9]+,'
  nsys export --type sqlite --force-overwrite true -o $o.sqlite $o.nsys-rep >/dev/null 2>&1; rm -f $o.nsys-rep
done; done
echo "### event-timer runs x3 (fmt: mode,N,variant,run,iter,err,ms)"
for mode in LAZY EAGER; do for N in 1000000 8000000; do for b in gpu_nostreams_s10 gpu_streams_s10; do for r in 1 2 3; do
  echo "$mode,$N,$b,$r,$(CUDA_MODULE_LOADING=$mode ./bin/$b $N)"
done; done; done; done | tee $R/eager_timer.csv
echo "### DONE"; date -Is
