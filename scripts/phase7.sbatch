#!/bin/bash
#SBATCH -J p7_paper
#SBATCH -p A4500
#SBATCH -w jrcai16
#SBATCH --exclusive
#SBATCH --gres=gpu:2
#SBATCH -t 04:00:00
#SBATCH -o results/raw/phase7_%j.log
# Phase 7: CUDA Graph execution modes and multi-GPU (2x RTX A4500, NVLink) on the paper's system:
# seed-10 hepta-diagonal matrix, N = 1, 2, 4, 8, 16, 32, 64 million, the paper's stopping rule.
#   E1  graph modes, 1 GPU            E2  graph modes, 2 GPUs (P2P and NCCL)
#   E3  iterations per graph launch (K), 1M, 1 and 2 GPUs
#   E4  2-GPU time split: computation / halo exchange / all-reduce (fixed 300 iterations)
#   E5  Nsight Systems traces at 1M
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=cores
scripts/build_mgpu.sh 2>&1 | grep -v -i warning
B=bin/bicgstab_mgpu
O=results/raw/p7; mkdir -p $O/nsys
nvidia-smi --query-gpu=index,name,clocks.max.sm,clocks.max.mem --format=csv > $O/gpus.txt
nvidia-smi topo -m >> $O/gpus.txt
H=$($B --header)
NS="1000000 2000000 4000000 8000000 16000000 32000000 64000000"
ALL="host,stream:1,stream:10,graph:1,graph:10,while:1,while:10"

echo "== E1 1 GPU $(date)"
echo $H > $O/e1_1gpu.csv
for n in $NS; do
  reps=5; [ $n -ge 64000000 ] && reps=3
  $B --tag E1 --n $n --gpus 1 --modes $ALL --reps $reps >> $O/e1_1gpu.csv
done

echo "== E2 2 GPUs $(date)"
echo $H > $O/e2_2gpu.csv
for n in $NS; do
  reps=5; [ $n -ge 64000000 ] && reps=3
  $B --tag E2 --n $n --gpus 2 --comm p2p  --modes $ALL --reps $reps >> $O/e2_2gpu.csv
  $B --tag E2 --n $n --gpus 2 --comm nccl --modes $ALL --reps $reps >> $O/e2_2gpu.csv 2>> $O/e2_nccl_stderr.txt
done

echo "== E3 K sweep $(date)"
echo $H > $O/e3_k.csv
M=""; for K in 1 2 5 10 20 50; do M="$M,stream:$K,graph:$K,while:$K"; done
$B --tag E3 --n 1000000 --gpus 1 --modes ${M#,} --reps 7 >> $O/e3_k.csv
$B --tag E3 --n 1000000 --gpus 2 --comm p2p --modes ${M#,} --reps 7 >> $O/e3_k.csv

echo "== E4 2-GPU time split $(date)"
echo $H > $O/e4_split.csv
for n in $NS; do
  $B --tag E4 --n $n --gpus 1 --fixed 300 --noverify --modes stream:1,while:1 --reps 3 >> $O/e4_split.csv
  for fl in "" "--nohalo" "--noar" "--nohalo --noar"; do
    $B --tag E4 --n $n --gpus 2 --comm p2p --fixed 300 --noverify $fl --modes stream:1,while:1 --reps 3 >> $O/e4_split.csv
  done
done

echo "== E5 nsys $(date)"
for m in host stream:1 graph:1 graph:10 while:1; do
  for g in 1 2; do
    nm=$(echo $m | tr ':' 'K'); tr=node; [ $m = while:1 ] && tr=graph
    nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=$tr -f true -o $O/nsys/n1M_${nm}_g$g \
      $B --tag E5 --n 1000000 --gpus $g --comm p2p --fixed 100 --noverify --modes $m --reps 1 --warm 1 > /dev/null 2>&1
    nsys export -t sqlite -f true -o $O/nsys/n1M_${nm}_g$g.sqlite $O/nsys/n1M_${nm}_g$g.nsys-rep > /dev/null 2>&1
  done
done
rm -f $O/nsys/*.qdstrm
ls -la $O $O/nsys
echo "done $(date)"
