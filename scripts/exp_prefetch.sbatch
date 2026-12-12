#!/bin/bash
#SBATCH -J bicg-pf
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -o results/raw/exp_prefetch_%j.log
# Separate experiment: does the streams result change once page migration is removed from the timed region?
# Builds: def (prefetch at start-up, upstream default), seq (CPU solver runs first), nopf (no prefetch)
#   x fix: orig (as published) | fix (patch 04: re-prefetch + sync right before the timed solve)
#   x variant: nostreams | streams
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is
echo "### BUILD"; WITH_SEED10=1 WITH_FIX=1 bash scripts/build.sh >/dev/null && echo ok
R=results/raw/exp_prefetch; mkdir -p $R/nsys
OUT=$R/timings.csv; echo "N,build,fix,variant,run,iter,err,ms" > $OUT

bin_of() {  # build fix variant -> binary
  local b=$1 f=$2 v=$3
  local name="gpu_${v}"
  [[ $b != def ]] && name+="_$b"
  [[ $f == fix ]] && name+="_fix"
  echo "bin/${name}_s10"
}
run() {     # N build fix variant run
  local out; out=$($(bin_of $2 $3 $4) $1) || out="FAIL"
  if [[ $2 == seq ]]; then out=$(echo "$out" | cut -d, -f5-7); fi   # keep GPU iter,err,ms
  echo "$1,$2,$3,$4,$5,$out" | tee -a $OUT
}

echo "### A: managed-memory page faults during the solve (nsys, 1M, no-streams)"
for b in def seq nopf; do for f in orig fix; do
  o=$R/nsys/pf_${b}_${f}_1M
  nsys profile -t cuda,nvtx --cuda-um-gpu-page-faults=true --cuda-um-cpu-page-faults=true \
       --force-overwrite true -o $o $(bin_of $b $f nostreams) 1000000 >/dev/null 2>&1
  nsys export --type sqlite --force-overwrite true -o $o.sqlite $o.nsys-rep >/dev/null 2>&1; rm -f $o.nsys-rep
  echo "$b,$f done"
done; done

echo "### B: timings, def + nopf, 1M..64M, 5 runs"
for r in 1 2 3 4 5; do for N in 1000000 2000000 4000000 8000000 16000000 32000000 64000000; do
  for b in def nopf; do for f in orig fix; do for v in nostreams streams; do run $N $b $f $v $r; done; done; done
done; done
echo "### C: timings, seq-enabled builds, 1M..16M, 3 runs (each run also executes the ~5-150 s CPU solver)"
for r in 1 2 3; do for N in 1000000 2000000 4000000 8000000 16000000; do
  for f in orig fix; do for v in nostreams streams; do run $N seq $f $v $r; done; done
done; done
echo "### DONE"; date -Is
