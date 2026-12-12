#!/bin/bash
#SBATCH -J bicg-gpu
#SBATCH -p A4500
#SBATCH -w jrcai16
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 03:00:00
#SBATCH -o results/raw/sweep_gpu_%j.log
# ARCHIVED: produced job 35337 (results/raw/sweep_gpu_35337.*). Superseded by scripts/sweep_all.sbatch (same GPU loop).
# Full GPU sweep 1M..64M (Table 7, Figs 5/8/9). Seed-10 binaries from build.sh (WITH_SEED10=1).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
OUT=results/raw/sweep_gpu_${SLURM_JOB_ID}.csv
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; md5sum bin/gpu_*_s10
echo "N,variant,run,iter,err,ms" > $OUT
for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do
  ./bin/gpu_streams_s10 $N >/dev/null   # warm-up, discarded
  for b in gpu_nostreams_s10 gpu_streams_s10; do
    for r in 1 2 3 4 5; do
      line=$(./bin/$b $N) || line="FAIL,FAIL,FAIL"
      echo "$N,$b,$r,$line" | tee -a $OUT
    done
  done
done
echo "### DONE"
