#!/bin/bash
#SBATCH -J bicg-p5
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 03:00:00
#SBATCH -o results/raw/phase5_%j.log
# Phase 5 steps 1-3: remove device-wide syncs (events) and host-blocking dots (device pointer mode).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is
R=results/raw/p5; mkdir -p $R/nsys
echo "### BUILD"
nvcc -arch=sm_86 -O3 src/bicgstab_async.cu -o bin/bicgstab_async -lcublas -lnvToolsExt || { echo "BUILD FAILED"; exit 1; }
B=./bin/bicgstab_async
CONFIGS="nostreams:1 streams:1 events:1 async1:1 async:1 async1:10 async:10"

echo "### 1. correctness: iterations and error must match the paper's code (K=1); K=10 reports convergence iter"
for N in 1000000 2000000 4000000 8000000; do for c in $CONFIGS; do $B $N ${c%:*} ${c#*:}; done; done | tee $R/correctness.csv

echo "### 2. compute-sanitizer memcheck + synccheck, N=50000"
for m in events async1 async; do for tool in memcheck synccheck; do
  echo "--- $m $tool"; compute-sanitizer --tool $tool --print-limit 10 $B 50000 $m 1 2>&1 | tail -3
done; done

echo "### 3. nsys traces (1M, 16M)"
for N in 1000000 16000000; do for m in streams events async1 async; do
  o=$R/nsys/${m}_$((N/1000000))M
  nsys profile -t cuda,nvtx --force-overwrite true -o $o $B $N $m 1 >/dev/null 2>&1
  nsys export --type sqlite --force-overwrite true -o $o.sqlite $o.nsys-rep >/dev/null 2>&1; rm -f $o.nsys-rep
done; done; ls $R/nsys

echo "### 4. timings: 1 warm-up + 5 runs, 1M..64M (fmt: run,N,mode,K,iter,err,ms,executed)"
echo "run,N,mode,K,iter,err,ms,executed" > $R/timings.csv
for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do
  $B $N streams 1 >/dev/null
  for r in 1 2 3 4 5; do for c in $CONFIGS; do
    echo "$r,$($B $N ${c%:*} ${c#*:})" | tee -a $R/timings.csv
  done; done
done
echo "### DONE"; date -Is
