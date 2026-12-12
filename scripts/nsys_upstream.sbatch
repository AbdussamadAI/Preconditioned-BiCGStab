#!/bin/bash
#SBATCH -J bicg-nsys-up
#SBATCH -p A4500
#SBATCH -w jrcai16              # i9-10900X + RTX A4500 (paper's Table 6). Do NOT change.
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -o results/raw/nsys_upstream_%j.log
# Nsight Systems reports of the authors' code ONLY (bicgstab, commit b3b3d56), none of our patches.
#   streams   : bicgstab_clean.cu exactly as shipped, built with the upstream makefile flags
#   nostreams : identical, except line 11 "#define CUDA_STREAMS" commented out (the paper's own toggle)
# Paper's Table 7 sizes. nsys invocation follows the upstream makefile's "profile" target.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PATH=/usr/local/cuda/bin:$PATH
J=${SLURM_JOB_ID}; R=results/raw/nsys_upstream_$J; mkdir -p $R
lscpu | grep -q "i9-10900X" || { echo "ABORT: not the i9 node"; exit 1; }
hostname; date -Is; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; nsys --version

UP=bicgstab/code
echo "### UPSTREAM: $(git -C bicgstab log --oneline -1); local changes: $(git -C bicgstab status --short | wc -l)"
B=$(mktemp -d)
cp $UP/bicgstab_clean.cu $B/streams.cu
sed '11s|^#define CUDA_STREAMS|//#define CUDA_STREAMS|' $UP/bicgstab_clean.cu > $B/nostreams.cu
echo "### diff streams vs nostreams source:"; diff $B/streams.cu $B/nostreams.cu
FLAGS="-arch=sm_86 -O3 -lcublas -lcurand -lnvToolsExt"   # upstream makefile NVCC_FLAGS
for v in streams nostreams; do nvcc $FLAGS $B/$v.cu -o $R/paper_$v || exit 1; done
md5sum $UP/bicgstab_clean.cu $B/*.cu $R/paper_*

echo "### PROFILES (output: iter,err,ms)"
for N in 1000000 2000000 4000000 8000000 16000000; do
  for v in streams nostreams; do
    o=$R/paper_${v}_$((N/1000000))M
    echo "--- $(basename $o)"
    nsys profile --force-overwrite=true -o $o $R/paper_$v $N 2>&1 | grep -v "^\[\|^Generat\|^Collect\|^Process\|nsys-rep$"
    nsys export --type sqlite --force-overwrite true -o $o.sqlite $o.nsys-rep >/dev/null 2>&1
  done
done

echo "### OVERLAP ANALYSIS"
python3 scripts/nsys_overlap.py $R/*.sqlite
rm -f $R/paper_streams $R/paper_nostreams; rm -rf $B
ls -la $R; echo "### DONE"; date -Is
