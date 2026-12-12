#!/bin/bash
#SBATCH -J bicg-p6
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 03:00:00
#SBATCH -o results/raw/phase6_%j.log
# Phase 6: kernel fusion + gather SpMV + CUDA Graphs (bicgstab_fused.cu) vs the paper's solvers and Phase 5's async.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is
R=results/raw/p6; mkdir -p $R/nsys
echo "### BUILD"
nvcc -arch=sm_86 -O3 src/bicgstab_fused.cu -o bin/bicgstab_fused -lnvToolsExt || { echo "BUILD FAILED"; exit 1; }
[[ -x bin/bicgstab_async ]] || nvcc -arch=sm_86 -O3 src/bicgstab_async.cu -o bin/bicgstab_async -lcublas -lnvToolsExt
F=./bin/bicgstab_fused; A=./bin/bicgstab_async
# config = binary:mode:K
CONFIGS="A:nostreams:1 A:async:1 F:fused:1 F:fused:10 F:graph:1 F:graph:10 F:graph:50"
runc() { local b=${1%%:*} rest=${1#*:}; local m=${rest%%:*} k=${rest#*:}; [[ $b == A ]] && $A $2 $m $k || $F $2 $m $k; }

echo "### 1. correctness (iterations / error vs the paper's code)"
for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do for c in $CONFIGS; do runc $c $N; done; done | tee $R/correctness.csv

echo "### 2. compute-sanitizer, N=50000"
for m in "fused 1" "graph 10"; do for tool in memcheck racecheck synccheck; do
  echo "--- $m $tool"; compute-sanitizer --tool $tool --print-limit 10 $F 50000 $m 2>&1 | tail -3
done; done

echo "### 3. nsys traces (1M, 16M)"
for N in 1000000 16000000; do for c in "fused 1" "graph 10"; do
  set -- $c; o=$R/nsys/${1}_K${2}_$((N/1000000))M
  nsys profile -t cuda,nvtx --force-overwrite true -o $o $F $N $1 $2 >/dev/null 2>&1
  nsys export --type sqlite --force-overwrite true -o $o.sqlite $o.nsys-rep >/dev/null 2>&1; rm -f $o.nsys-rep
done; done; ls $R/nsys

echo "### 4. timings: 1 warm-up + 5 runs, 1M..64M"
echo "run,N,mode,K,iter,err,ms,extra" > $R/timings.csv
for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do
  $F $N fused 1 >/dev/null
  for r in 1 2 3 4 5; do for c in $CONFIGS; do echo "$r,$(runc $c $N)" | tee -a $R/timings.csv; done; done
done
echo "### DONE"; date -Is
