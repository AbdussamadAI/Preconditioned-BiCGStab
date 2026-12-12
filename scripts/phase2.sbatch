#!/bin/bash
#SBATCH -J bicg-p2
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper's Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -o results/raw/phase2_%j.log
# Phase 2: correctness, determinism, profiling, and the "no-streams baseline" hypothesis.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
J=${SLURM_JOB_ID}; R=results/raw/p2_$J; mkdir -p $R/nsys
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is

echo "### BUILD"; WITH_SEED10=1 bash scripts/build.sh >/dev/null && echo ok; md5sum bin/*_s10

echo "### E: compute-sanitizer (N=50000, streams + no-streams)"
for b in gpu_streams_s10 gpu_nostreams_s10; do
  for tool in memcheck racecheck synccheck; do
    echo "--- $b $tool"
    timeout 1200 compute-sanitizer --tool $tool --print-limit 20 ./bin/$b 50000 2>&1 | tail -6
  done
done

echo "### D: nsys (1M and 16M, streams + no-streams)"
for N in 1000000 16000000; do
  for b in gpu_streams_s10 gpu_nostreams_s10; do
    o=$R/nsys/${b}_$((N/1000000))M
    nsys profile -t cuda,nvtx --force-overwrite true -o $o ./bin/$b $N
    nsys export --type sqlite --force-overwrite true -o $o.sqlite $o.nsys-rep >/dev/null
  done
done

echo "### C1: GPU determinism, 10 runs (fmt: N,variant,run,iter,err,ms)"
for N in 1000000 16000000; do
  for b in gpu_streams_s10 gpu_nostreams_s10; do
    for r in $(seq 1 10); do echo "$N,$b,$r,$(./bin/$b $N)"; done
  done
done | tee $R/determinism_gpu.csv

echo "### B2: no-prefetch variants, 1M..64M x3 (fmt: N,variant,run,iter,err,ms)"
for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do
  for b in gpu_nostreams_nopf_s10 gpu_streams_nopf_s10; do
    for r in 1 2 3; do echo "$N,$b,$r,$(./bin/$b $N)"; done
  done
done | tee $R/nopf.csv

echo "### B1: seq-enabled builds, 1M..16M x3 (fmt: N,variant,run,N,cpu_iter,cpu_err,cpu_ms,gpu_iter,gpu_err,gpu_ms,check)"
for N in 1000000 2000000 4000000 8000000 16000000; do
  for b in gpu_nostreams_seq_s10 gpu_streams_seq_s10; do
    for r in 1 2 3; do echo "$N,$b,$r,$(./bin/$b $N)"; done
  done
done | tee $R/seqbuild.csv

echo "### C2: OMP determinism at 16M (fmt: N,threads,seq_iter,seq_err,seq_ms,omp_iter,omp_err,omp_ms,check)"
for t in 16 16 16 10 1; do ./bin/omp 16000000 $t; done | tee $R/determinism_omp.csv
echo "### DONE"; date -Is
