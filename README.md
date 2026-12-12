# Preconditioned BiCGStab on Multi-GPU Systems with CUDA Graphs

Code, job scripts and measured data for the paper

> A. Ali and A. Ali, *Preconditioned BiCGStab on Multi-GPU Systems with Graph-Resident Execution Using CUDA Graphs*, King Fahd University of Petroleum and Minerals, 2026. Manuscript: [`paper/final_report.pdf`](paper/final_report.pdf). Slides: [`presentation/`](presentation/).

The work starts from the GPU BiCGStab study of Khan [1] and its public code ([Research-Resources/bicgstab](https://github.com/Research-Resources/bicgstab), included here as the submodule `bicgstab/`, pinned to commit `b3b3d56`). We reproduce that study on its own hardware and then extend it in the three directions it lists as future work: CUDA Graphs, multiple GPUs and preconditioning.

## Main results

| Question | Answer (RTX A4500, 1–64 M unknowns) |
|---|---|
| Does the baseline study reproduce? | Iteration counts match exactly (seed 10), and CPU and GPU times are within a few percent. The reported 4–17 % gain from CUDA streams does **not** reproduce: it comes from page migration in the baseline measurement. |
| What do CUDA Graphs save? | About 1.5–2 µs per kernel launch. That is 2.9 % of solve time at 1 M on one GPU and nothing measurable from 8 M up. A whole solve fits in one graph through a device-side WHILE node. |
| How well do two GPUs scale? | 1.5× per iteration at 1 M, rising to 1.98× at 64 M (NVLink P2P; the halo exchange costs more than the all-reduce). Best configuration: about 3× faster than the published GPU code. |
| Does the baseline solver solve its system? | **No.** It stops by its own rule with relative residual 1.6–1.8 at every size; textbook BiCGStab breaks down. |
| Which preconditioners help? | Jacobi, block-Jacobi, polynomial and ISAI do not converge. ILU(0), which is exact on this banded matrix, solves the system in one iteration (residual 1e-13 to 1e-11). Its GPU-parallel triangular solves are 270–730× faster than sequential ones. |

## Repository layout

```
src/
  bicgstab_mgpu.cu     main solver of the paper: execution modes host | stream:K | graph:K | while:K,
                       1 or 2 GPUs, --comm p2p | nccl,
                       --prec none|jacobi|jacobi-nf|bjs:m|poly:d|isai|ilu0|ilu0-seq
  bicgstab_clean.cu    baseline GPU code [1] with opt-in patches 01, 02 (seed), 04 (prefetch fix)
  bicgstab_openmp.c    baseline CPU/OpenMP code [1] with opt-in patch 03
  bicgstab_async.cu    baseline without host synchronisation inside the solve
  bicgstab_fused.cu    8-kernel fused iteration with atomic-free SpMV
patches/               our changes to the baseline files, as diffs against bicgstab/ (commit b3b3d56)
scripts/               build scripts, Slurm jobs (*.sbatch), Nsight analysis, plotting, checks
  p8_proto/            NumPy/SciPy host prototype of every preconditioner (reference values)
results/
  raw/                 every measurement (CSV + job logs), one folder per experiment phase
  ref/                 host-prototype reference values used by scripts/check_p8.py
  plots/               all figures (fig3 ... fig24)
  *_tables.md          summary tables derived from raw/
paper/                 LaTeX source, figures and PDF of the manuscript
presentation/          slides of the final presentation (.pptx)
docs/                  detailed per-phase reports, experiment plans and a walkthrough notebook
bicgstab/              upstream code of [1] (git submodule, unmodified)
```

## Requirements

| Component | Version used | Needed for |
|---|---|---|
| NVIDIA GPU | 2× RTX A4500 (Ampere, sm_86, 20 GB) with NVLink | everything; the 2-GPU runs need P2P access between the GPUs |
| CUDA toolkit | 12.4.1 (driver 550.90.07) | `bicgstab_mgpu.cu` needs **≥ 12.4** (WHILE conditional graph nodes); the baseline codes build with ≥ 11 |
| NCCL | 2.21.5 | optional, only for `--comm nccl` |
| GCC with OpenMP | 11 | host code, CPU baseline |
| Nsight Systems | 2023.1 | optional, only for the trace experiments |
| Python | ≥ 3.9 with `requirements.txt` | plots, tables, checks, host prototype |
| Slurm | — | optional; the `*.sbatch` files are the exact jobs we ran |

All measurements ran on one node with an Intel i9-10900X and two RTX A4500, the same CPU/GPU configuration as Table 6 of [1].

## Getting the code

```bash
git clone --recurse-submodules https://github.com/AbdussamadAI/Preconditioned-BiCGStab.git
cd Preconditioned-BiCGStab
pip install -r requirements.txt
```

## Dataset

No external data is needed. The test matrix is the hepta-diagonal system of [1]. Its matrix and right-hand side are generated in the program with `srand(10)` and glibc `rand()`, in the same order as the paper's code, for N = 1–64 M unknowns (`--n`). Because the generator is glibc's, the system is reproduced exactly only on Linux/glibc. The program prints a hash of the solution (`xhash`) so runs can be compared bit for bit.

## Quick start (one machine, no Slurm)

```bash
scripts/build_mgpu.sh                          # -> bin/bicgstab_mgpu
# optional: CUDA_HOME=/path/to/cuda-12.4 NCCL_HOME=/path/to/nccl CUDA_ARCH=sm_80 USE_NCCL=0 scripts/build_mgpu.sh

bin/bicgstab_mgpu --header                     # CSV column names

# 1) The baseline algorithm of [1] (accumulating SpMV, its stopping rule), every execution mode, 1 GPU
bin/bicgstab_mgpu --n 1000000 --gpus 1 --modes host,stream:1,graph:10,while:1 --reps 3

# 2) The same on two GPUs over NVLink/PCIe peer access
bin/bicgstab_mgpu --n 1000000 --gpus 2 --comm p2p --modes stream:1,graph:10,while:1 --reps 3

# 3) Standard BiCGStab with ILU(0), true-residual stopping rule, whole solve in one graph
bin/bicgstab_mgpu --n 1000000 --gpus 1 --noaccumulate --stop R --prec ilu0 --modes stream:1,while:10 --reps 3
```

Expected output at N = 1 M (columns `iters`, `xnorm`, `relres_true`; see `results/raw/p7/e1_1gpu.csv` and `results/raw/p8/f1_solve.csv`):

| Run | iters | xnorm | relres_true |
|---|---|---|---|
| 1, 2 (every mode, 1 or 2 GPUs) | 172 | 774.110537 | 1.787 (does not solve the system) |
| 3 (ILU(0), 1 GPU) | 0 (converged after the first preconditioned step) | 1875438.407929 | 4.7e-13 |

Times depend on the GPU. On one RTX A4500, run 1 takes 97–106 ms and run 3 about 5 ms, excluding the 116 ms ILU(0) setup.

## Reproducing every result in the paper

The Slurm jobs below are the ones we ran. Before submitting, edit their `#SBATCH -p/-w` lines (partition and node) to match your cluster. Each job builds what it needs on the compute node and writes to `results/raw/`.

```bash
# Reproduction of [1]  (Sec. III, Table I)
WITH_SEED10=1 WITH_FIX=1 scripts/build.sh     # baseline variants; uses the bicgstab/ submodule
sbatch scripts/archive/sweep_gpu.sbatch        # GPU sweep 1-64M        (job 35337)
sbatch scripts/archive/sweep_cpu.sbatch        # CPU / OpenMP sweep     (job 35342)
sbatch scripts/phase2.sbatch                   # streams overlap, Nsight (job 35348)
sbatch scripts/exp_prefetch.sbatch             # page-migration test    (jobs 35535/35537)
sbatch scripts/phase5_async.sbatch             # host-sync-free solver  (job 35538)
sbatch scripts/phase6_fused.sbatch             # fused solver           (job 35546)

# CUDA Graphs and two GPUs  (Sec. VI-A, VI-B, Tables III-IV, Figs. 3-4)
sbatch scripts/phase7.sbatch                   # E1-E5, ~35 min          (job 42313)

# Preconditioning  (Sec. VI-C to VI-G, Tables V-VII, Figs. 5-8)
sbatch scripts/phase8_check.sbatch             # correctness, ~10 min    (job 47083)
python3 scripts/check_p8.py results/raw/p8_check   # must report 0 failures
sbatch scripts/phase8.sbatch                   # F1-F6, ~4.2 h           (job 47093)

# Figures and tables
python3 scripts/plot.py       # figs 3-12  + results/summary_tables.md
python3 scripts/plot_p7.py    # figs 13-18 + results/p7_tables.md
python3 scripts/plot_p8.py    # figs 19-24 + results/p8_tables.md
```

The host prototype in `scripts/p8_proto/` (`python3 scripts/p8_proto/proto.py`) emulates glibc `rand()` in Python. It runs every preconditioner on the CPU at 1 M without a GPU and produced the reference values in `results/ref/`.

### Nsight Systems traces

The `.sqlite` traces read by the timeline and breakdown figures (fig6_7, fig11, fig12, fig18, fig24) are too large for the repository (~100 MB). They are attached to the [`traces-v1` release](https://github.com/AbdussamadAI/Preconditioned-BiCGStab/releases/tag/traces-v1). Unpack the archive at the repository root and the files land in `results/raw/`. `plot_p7.py` runs without them (it skips the Nsight panel). `plot.py` and `plot_p8.py` read them directly, so unpack the archive before running those two. The figures themselves are already in `results/plots/`.

## Paper item → code and data

| Paper item | Code | Job / script | Data |
|---|---|---|---|
| Sec. III, Table I: reproduction, streams, page migration | `src/bicgstab_clean.cu`, `src/bicgstab_openmp.c`, `patches/` | `archive/sweep_*.sbatch`, `phase2.sbatch`, `exp_prefetch*.sbatch`, `nsys_overlap.py` | `results/raw/sweep_*`, `p2_35348/`, `exp_prefetch/`, `results/summary_tables.md` |
| Sec. III: memory-bound, fused solver 1.43–1.71× | `src/bicgstab_async.cu`, `src/bicgstab_fused.cu` | `phase5_async.sbatch`, `phase6_fused.sbatch` | `results/raw/p5/`, `p6/` |
| Sec. IV–V, Figs. 1–2, Table II: solver design, preconditioners | `src/bicgstab_mgpu.cu` (`setup_prec`, `block_lu`, `k_tr_*`) | `build_mgpu.sh` | — |
| Sec. VI-A, Table III, Fig. 3: CUDA Graphs on one GPU | `src/bicgstab_mgpu.cu` | `phase7.sbatch` E1, E5 | `results/raw/p7/e1_1gpu.csv` |
| Sec. VI-B, Table IV, Fig. 4: two GPUs, halo vs all-reduce | same | `phase7.sbatch` E2, E4; `plot_p7.py` | `results/raw/p7/e2_2gpu.csv`, `e4_split.csv` |
| Correctness with preconditioners (0 failed checks) | same, `scripts/p8_proto/` | `phase8_check.sbatch`; `check_p8.py` | `results/raw/p8_check/`, `results/ref/` |
| Fig. 5, Table V: convergence per preconditioner | same | `phase8.sbatch` F1; `plot_p8.py` | `results/raw/p8/f1_solve.csv` |
| Table VI: cost per iteration | same (`--fixed`, `--apply-only`) | `phase8.sbatch` F2, F3 | `f2_fixed.csv`, `f3_apply.csv` |
| Fig. 6, Table VII: time to solution | same | `phase8.sbatch` F1 | `f1_solve.csv`, `results/raw/p7/` |
| Fig. 7: ILU(0) apply breakdown | same | `phase8.sbatch` F3, F6 | `f3_apply.csv`, traces (release) |
| Fig. 8: graph gain with preconditioners, two-GPU scaling | same (`--nohalo`, `--noar`) | `phase8.sbatch` F2, F4 | `f2_fixed.csv`, `f4_split.csv` |

All derived numbers are in `results/summary_tables.md`, `results/p7_tables.md` and `results/p8_tables.md`.

## Notes on the baseline code

`patches/` contains our changes to the baseline files. Every patch is opt-in: with no `-D` flags, `src/bicgstab_clean.cu` behaves exactly like the upstream file.

- **01:** `#ifndef` guards so build variants can be selected with `-D`.
- **02:** `-DSEED=10`. The upstream GPU file calls no `srand`, but the paper's GPU runs used seed 10, the same matrix as its OpenMP code.
- **03:** option to skip the sequential CPU run in the OpenMP code.
- **04:** `-DFIX_PREFETCH`. Prefetches A, b and x to the GPU before the timed solve. This removes the page-migration artifact behind the reported streams gain.

`docs/REPRODUCTION_PLAN.md` lists the issues we audited in the baseline code (seeding, accumulating SpMV, stopping rule, races).

## License and citation

MIT (see `LICENSE`). `src/bicgstab_clean.cu` and `src/bicgstab_openmp.c` are modified copies of MIT-licensed files from [1]'s repository. If you use this code, please cite the paper above and [1].

[1] A. H. Khan, "Intra-GPU Concurrency in BiCGStab Solvers: Leveraging CUDA Streams for Kernel-Level Parallelism," *Computation*, vol. 14, no. 5, p. 110, 2026.
