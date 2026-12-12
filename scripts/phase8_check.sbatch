#!/bin/bash
#SBATCH -J p8_check
#SBATCH -p A4500
#SBATCH -w jrcai16
#SBATCH --exclusive
#SBATCH --gres=gpu:2
#SBATCH -t 01:30:00
#SBATCH -o results/raw/phase8_check_%j.log
# Phase 8 validation (PRECONDITIONER_EVALUATION_PLAN.md §8 steps 1-3, tasks 1-7 acceptance), N = 1M unless noted:
#   G0  regression gate: --prec none with the phase-7 E1/E2 commands at 1M and 4M -> compared with results/raw/p7
#   C1  every preconditioner, exactly 2 and 5 (checked) and 20 (info) standard iterations, 1 and 2 GPUs, vs the host prototype
#   C2  full solves under rule R in host/stream/graph/while modes -> determinism (D4) and WHILE capture (D5)
#   C3  apply-only microbenchmarks (--fixed, --apply-only)
#   C4  ilu0 at 64M on one GPU: memory, setup time, correctness
# Check: python3 scripts/check_p8.py results/raw/p8_check
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=cores
scripts/build_mgpu.sh 2>&1 | grep -v -i warning
B=bin/bicgstab_mgpu
O=results/raw/p8_check; mkdir -p $O
free -g > $O/node.txt; nvidia-smi --query-gpu=index,name,memory.total --format=csv >> $O/node.txt
H=$($B --header)
ALL="host,stream:1,stream:10,graph:1,graph:10,while:1,while:10"
M4="host,stream:1,graph:10,while:10"

echo "== G0 $(date)"
echo $H > $O/g0.csv
for n in 1000000 4000000; do
  $B --tag E1 --n $n --gpus 1 --modes $ALL --reps 2 >> $O/g0.csv
  $B --tag E2 --n $n --gpus 2 --comm p2p  --modes $ALL --reps 2 >> $O/g0.csv
  $B --tag E2 --n $n --gpus 2 --comm nccl --modes $ALL --reps 2 >> $O/g0.csv 2>> $O/nccl_stderr.txt
done

echo "== C1 $(date)"
echo $H > $O/c1_fixed20.csv
for P in 1 2; do
  for pc in none jacobi jacobi-nf bjs:2 poly:2 isai ilu0 ilu0-seq; do
    $B --tag C1 --n 1000000 --gpus $P --comm p2p --noaccumulate --fixed 20 --prec $pc --modes stream:1 --reps 1 >> $O/c1_fixed20.csv
  done
done

echo $H > $O/c1_short.csv                                     # the checked comparison (k = 2, 5)
for P in 1 2; do
  for pc in none jacobi jacobi-nf bjs:2 poly:2 isai ilu0 ilu0-seq; do
    for k in 2 5; do
      $B --tag C1s --n 1000000 --gpus $P --comm p2p --noaccumulate --fixed $k --prec $pc --modes stream:1 --reps 1 >> $O/c1_short.csv
    done
  done
done

echo "== C2 $(date)"
echo $H > $O/c2_solve.csv
for pc in ilu0 ilu0-seq; do
  $B --tag C2 --n 1000000 --gpus 1 --noaccumulate --stop R --prec $pc --modes $M4 --reps 2 >> $O/c2_solve.csv
  $B --tag C2 --n 1000000 --gpus 2 --comm p2p --noaccumulate --stop R --prec $pc --modes $M4 --reps 2 >> $O/c2_solve.csv
  $B --tag C2 --n 1000000 --gpus 2 --comm nccl --noaccumulate --stop R --prec $pc --modes host,stream:1,graph:10,while:10 --reps 2 >> $O/c2_solve.csv 2>> $O/nccl_stderr.txt
done
for pc in none jacobi jacobi-nf bjs:2 poly:2 isai; do        # prototype: none of these converges in 1000 iterations
  $B --tag C2 --n 1000000 --gpus 1 --noaccumulate --stop R --prec $pc --modes stream:1,while:10 --reps 1 >> $O/c2_solve.csv
done
for pc in jacobi bjs:2 poly:2 isai; do                        # 2 GPUs: in-apply halos (poly) and fused halos (jacobi)
  $B --tag C2 --n 1000000 --gpus 2 --comm p2p --noaccumulate --stop R --maxit 100 --prec $pc --modes stream:1,graph:10,while:10 --reps 1 >> $O/c2_solve.csv
done

echo "== C3 $(date)"
echo $H > $O/c3_apply.csv
for pc in jacobi-nf bjs:2 poly:2 isai ilu0; do
  $B --tag C3 --n 1000000 --gpus 1 --fixed 200 --apply-only --noverify --prec $pc --modes stream:1,graph:10 --reps 3 >> $O/c3_apply.csv
done
$B --tag C3 --n 1000000 --gpus 1 --fixed 10 --apply-only --noverify --prec ilu0-seq --modes stream:1 --reps 2 >> $O/c3_apply.csv
$B --tag C3 --n 1000000 --gpus 1 --fixed 200 --noverify --prec none --modes stream:1,graph:10 --reps 3 >> $O/c3_apply.csv

echo "== C4 $(date)"
echo $H > $O/c4_64M.csv
$B --tag C4 --n 64000000 --gpus 1 --noaccumulate --stop R --prec ilu0 --modes stream:1,while:1 --reps 1 >> $O/c4_64M.csv
$B --tag C4 --n 64000000 --gpus 2 --comm p2p --noaccumulate --stop R --prec ilu0 --modes stream:1,while:1 --reps 1 >> $O/c4_64M.csv
echo "done $(date)"
