#!/bin/bash
#SBATCH -J bicg-p3a
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 03:00:00
#SBATCH -o results/raw/phase3a_%j.log
# Phase 3a: rebuild (patch 03), NVTX profiles for Table 8 / Fig 5 SpMV speedup.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is
SIZES="1000000 2000000 4000000 8000000 16000000 32000000 64000000"
R=results/raw/p3_profiles; mkdir -p $R
echo "### BUILD"; WITH_SEED10=1 bash scripts/build.sh >/dev/null && echo ok; md5sum bin/omp bin/*_s10
prof() { o=$R/$1_$(($2/1000000))M; nsys profile -t cuda,nvtx --force-overwrite true -o $o ./bin/$1 $2 | tail -1
         nsys export --type sqlite --force-overwrite true -o $o.sqlite $o.nsys-rep >/dev/null; rm -f $o.nsys-rep; }
echo "### Table 8: GPU NVTX breakdown, 1..10M + 16/32/64M"
for N in 1000000 2000000 3000000 4000000 5000000 6000000 7000000 8000000 9000000 10000000 16000000 32000000 64000000; do
  for b in gpu_nostreams_s10 gpu_streams_s10; do echo -n "$N,$b,"; prof $b $N; done
done
echo "### Fig 5: CPU vs GPU SpMV (seq-enabled no-streams build), 1..64M"
for N in $SIZES; do echo -n "$N,gpu_nostreams_seq_s10,"; prof gpu_nostreams_seq_s10 $N; done
echo "### DONE"; date -Is
