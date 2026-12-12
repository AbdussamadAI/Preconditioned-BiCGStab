#!/bin/bash
#SBATCH -J bicg-nsys
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper's Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -o results/raw/nsys_viz_%j.log
# Nsight Systems reports (.nsys-rep) kept for viewing in the Nsight Systems GUI:
# the paper's streams vs no-streams solver (1M, 16M), the prefetch-fixed builds,
# the no-prefetch build with managed-memory fault tracing, and the Phase 5 async solver
# as a positive control that shows cross-stream overlap once serialization is removed.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
J=${SLURM_JOB_ID}; R=results/raw/nsys_viz_$J; mkdir -p $R
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; nsys --version

echo "### BUILD"
WITH_SEED10=1 WITH_FIX=1 bash scripts/build.sh >/dev/null && echo ok
nvcc -arch=sm_86 -O3 src/bicgstab_async.cu -o bin/bicgstab_async -lcublas -lnvToolsExt || exit 1
md5sum bin/gpu_*streams_s10 bin/gpu_*streams_fix_s10 bin/gpu_nostreams_nopf_s10 bin/bicgstab_async

T="-t cuda,nvtx,cublas,osrt --cuda-um-gpu-page-faults=true --cuda-um-cpu-page-faults=true --force-overwrite true"
prof() {  # prof <outname> <cmd...>
  local o=$R/$1; shift
  echo "--- $(basename $o): $*"
  nsys profile $T -o $o "$@"
  nsys export --type sqlite --force-overwrite true -o $o.sqlite $o.nsys-rep >/dev/null 2>&1
}

echo "### PAPER SOLVER: streams vs no-streams (fmt: iter,err,ms)"
for N in 1000000 16000000; do
  for b in gpu_streams_s10 gpu_nostreams_s10; do prof ${b}_$((N/1000000))M ./bin/$b $N; done
done

echo "### PREFETCH FIX (1M)"
for b in gpu_streams_fix_s10 gpu_nostreams_fix_s10; do prof ${b}_1M ./bin/$b 1000000; done

echo "### NO-PREFETCH, page faults (1M)"
prof gpu_nostreams_nopf_s10_1M ./bin/gpu_nostreams_nopf_s10 1000000

echo "### POSITIVE CONTROL: Phase 5 async on 3 streams (1M)"
prof async_3streams_1M ./bin/bicgstab_async 1000000 async 1

echo "### OVERLAP ANALYSIS"
python3 scripts/nsys_overlap.py $R/*.sqlite
ls -la $R; echo "### DONE"; date -Is
