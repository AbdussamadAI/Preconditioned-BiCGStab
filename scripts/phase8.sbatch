#!/bin/bash
#SBATCH -J p8_prec
#SBATCH -p A4500
#SBATCH -w jrcai16
#SBATCH --exclusive
#SBATCH --gres=gpu:2
#SBATCH -t 08:00:00
#SBATCH -o results/raw/phase8_%j.log
# Phase 8: right-preconditioned BiCGStab on the paper's system (seed-10 hepta-diagonal matrix, N = 1..64M),
# standard SpMV (--noaccumulate), 1 and 2 GPUs, P2P (NCCL for the comparison rows). PRECONDITIONER_EVALUATION_PLAN.md.
#   F1  full solves, stopping rule R (kP recorded alongside)                 -> T-2, T-4, T-7, T-8
#   F2  fixed 200 iterations (100 from 16M) per preconditioner and mode      -> t_iter, T-3, T-5, T-6 (graph gain)
#   F3  apply-only microbenchmarks                                            -> t_apply, T-3
#   F4  2-GPU communication split (--nohalo / --noar), fixed iterations      -> H3 refinement
#   F5  accumulating-SpMV cross-check (the paper's variant, rule P) at 1M, 4M -> deviation D2
#   F6  Nsight Systems traces at 1M (ilu0 graph:10 = the "many short kernels" case, vs none)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=cores
scripts/build_mgpu.sh 2>&1 | grep -v -i warning
B=bin/bicgstab_mgpu
O=results/raw/p8; mkdir -p $O/nsys
nvidia-smi --query-gpu=index,name,clocks.max.sm,clocks.max.mem,memory.total --format=csv > $O/gpus.txt
nvidia-smi topo -m >> $O/gpus.txt; free -g >> $O/gpus.txt
H=$($B --header)
NS="1000000 2000000 4000000 8000000 16000000 32000000 64000000"
PREC_PAR="jacobi jacobi-nf bjs:2 bjs:4 poly:2 poly:4 poly:8 isai"   # fully parallel (H1 candidates)
MODES="stream:1,graph:10,while:10"
reps_for() { [ $1 -ge 64000000 ] && echo 3 || echo 5; }

echo "== F1 solves, rule R $(date)"
echo $H > $O/f1_solve.csv
for n in $NS; do
  r=$(reps_for $n)
  for g in 1 2; do
    C="--n $n --gpus $g --comm p2p --noaccumulate --stop R"
    $B --tag F1 $C --prec ilu0 --modes $MODES --reps $r >> $O/f1_solve.csv
    $B --tag F1 $C --prec ilu0-seq --modes stream:1 --reps 1 >> $O/f1_solve.csv
    for pc in none $PREC_PAR; do          # host prototype: none of these converges; one solve to maxit records it
      $B --tag F1 $C --prec $pc --modes stream:1 --reps 1 --warm 0 >> $O/f1_solve.csv
    done
    [ $g = 2 ] && $B --tag F1 $C --comm nccl --prec ilu0 --modes stream:1,graph:10,while:10 --reps $r >> $O/f1_solve.csv 2>> $O/nccl_stderr.txt
  done
done

echo "== F2 fixed iterations, all modes $(date)"
echo $H > $O/f2_fixed.csv
for n in $NS; do
  F=200; [ $n -ge 16000000 ] && F=100
  r=$(reps_for $n)
  for g in 1 2; do
    for pc in none $PREC_PAR ilu0; do
      $B --tag F2 --n $n --gpus $g --comm p2p --noaccumulate --fixed $F --noverify --prec $pc --modes $MODES --reps $r >> $O/f2_fixed.csv
    done
  done
done

echo "== F3 apply-only $(date)"
echo $H > $O/f3_apply.csv
for n in $NS; do
  F=200; [ $n -ge 16000000 ] && F=100
  for g in 1 2; do
    for pc in jacobi-nf bjs:2 bjs:4 poly:2 poly:4 poly:8 isai ilu0; do
      $B --tag F3 --n $n --gpus $g --comm p2p --fixed $F --apply-only --noverify --prec $pc --modes stream:1,graph:10 --reps 3 >> $O/f3_apply.csv
    done
    $B --tag F3 --n $n --gpus $g --comm p2p --fixed 2 --apply-only --noverify --prec ilu0-seq --modes stream:1 --reps 1 >> $O/f3_apply.csv
  done
done

echo "== F4 2-GPU communication split $(date)"
echo $H > $O/f4_split.csv
for n in 1000000 4000000 16000000 64000000; do
  F=200; [ $n -ge 16000000 ] && F=100
  for pc in none poly:2 poly:8 ilu0; do
    for fl in "" "--nohalo" "--noar" "--nohalo --noar"; do
      $B --tag F4 --n $n --gpus 2 --comm p2p --noaccumulate --fixed $F --noverify $fl --prec $pc --modes stream:1,while:10 --reps 3 >> $O/f4_split.csv
    done
  done
done

echo "== F5 accumulating SpMV (paper's variant), rule P $(date)"
echo $H > $O/f5_accum.csv
for n in 1000000 4000000; do
  for g in 1 2; do
    for pc in none jacobi bjs:2 poly:2 isai ilu0; do
      $B --tag F5 --n $n --gpus $g --comm p2p --accumulate --stop P --prec $pc --modes stream:1 --reps 1 --warm 0 >> $O/f5_accum.csv
    done
  done
done

echo "== F6 nsys $(date)"
for g in 1 2; do
  for pc in none ilu0 jacobi-nf; do
    for m in stream:1 graph:10; do
      nm=$(echo $pc-$m | tr ':' 'K')
      nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=node -f true -o $O/nsys/n1M_${nm}_g$g \
        $B --tag F6 --n 1000000 --gpus $g --comm p2p --noaccumulate --fixed 50 --noverify --prec $pc --modes $m --reps 1 --warm 1 > /dev/null 2>&1
      nsys export -t sqlite -f true -o $O/nsys/n1M_${nm}_g$g.sqlite $O/nsys/n1M_${nm}_g$g.nsys-rep > /dev/null 2>&1
    done
  done
done
rm -f $O/nsys/*.qdstrm
ls -la $O $O/nsys
echo "done $(date)"
