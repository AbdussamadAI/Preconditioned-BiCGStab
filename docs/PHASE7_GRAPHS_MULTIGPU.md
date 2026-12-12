# Phase 7 — BiCGStab with CUDA Graphs and two GPUs on the paper's system

This is the Markdown version of [`report/phase7_report.pdf`](report/phase7_report.pdf) (9 pages). All numbers come from job **42313** on `jrcai16`: 2× RTX A4500 connected by NVLink, CUDA 12.4.1 and NCCL 2.21.5. The full tables are in [`results/p7_tables.md`](results/p7_tables.md).

## 1. What was built — `src/bicgstab_mgpu.cu`

**The computation is exactly the paper's:**
- the same seed-10 hepta-diagonal matrix (`srand(10)`, `rand()` in the same order);
- the same sizes: N = 1, 2, 4, 8, 16, 32 and 64 million;
- the same start: x₀ = 0 and r̂₀ = r₀ = b;
- the same stopping rule: stop when |‖x_k‖ − ‖x_{k−1}‖| < 1e-6, or after at most 1000 iterations;
- the same matrix–vector product, which *adds* into its output (`v ← v + A·p`), as the paper's code does (audit item A2 in our reproduction).

All scalars stay on the GPU. One iteration is 8 kernels.

**Execution modes:**

| Mode | What the host does |
|---|---|
| `host` | launches the 8 kernels and waits after each of the 3 reductions (the paper's structure) |
| `stream:K` | launches the 8 kernels and checks for convergence every K iterations |
| `graph:K` | K iterations recorded once as a CUDA Graph: one graph launch per K iterations |
| `while:K` | **the whole solve is one graph launch**: a WHILE node repeats the iterations until the GPU itself signals convergence |

**Two GPUs.** Each GPU owns half of the rows, and two ways of communicating were implemented:
- **P2P (direct over NVLink).** The kernels write the 3 boundary values (the halo) and the partial sums straight into the other GPU's memory. No extra kernels are needed, so the whole two-GPU solve fits in one WHILE graph.
- **NCCL.** It works in `graph:K`, but it cannot be placed inside a WHILE node with CUDA 12.4 / NCCL 2.21, because NCCL adds event nodes that WHILE nodes do not allow.

## 2. Correctness

| N | 1M | 2M | 4M | 8M | 16M | 32M | 64M |
|---|---|---|---|---|---|---|---|
| Paper's iterations | 172 | 197 | 223 | 291 | 325 | 294 | 318 |
| Ours, every mode, 1 and 2 GPUs, P2P and NCCL | 172 | 197 | 223 | 291 | 325 | 294 | 318 |
| ‖x‖ (same as our reproduction) | 774.110537 | 1050.268823 | 1453.548051 | 1942.744449 | 2874.915269 | 4212.706116 | 6050.447169 |

- On one GPU, all modes are bit-for-bit identical.
- Two GPUs change ‖x‖ only in the 6th decimal, and only at 16M.
- Graphs and the second GPU change *how* the work runs, not *what* is computed.

## 3. CUDA Graphs on one GPU (Fig. 13, Fig. 14)

Time per iteration in µs, with the change relative to `stream:1`:

| N | host | stream:1 | graph:10 | while:1 | while:10 |
|---|---|---|---|---|---|
| 1M | 597 (−3.0%) | 579 | 563 (+2.9%) | 567 (+2.1%) | 563 (+2.9%) |
| 2M | 1078 (−1.5%) | 1062 | 1046 (+1.5%) | 1051 (+1.1%) | 1046 (+1.5%) |
| 4M | 2160 (−0.7%) | 2145 | 2130 (+0.7%) | 2139 (+0.3%) | 2135 (+0.5%) |
| 8M–64M | | | differences ≤ 0.2% | | |

From 8M up, the differences are within run-to-run variation.

- **What graphs save.** Graphs remove a *fixed* host cost per iteration: 8 kernel launches (about 23 µs of CPU time) plus the GPU idle time after host waits. That saves about **11–17 µs per iteration**.
- **Why that is small here.** One iteration of the paper's problem takes 0.6 ms (1M) to 34 ms (64M), so the gain is only 2–3% at 1M and ≤ 1.5% above. This matches Phase 6.
- **Iterations per graph launch.** The best batch is K ≈ 10–20 (Fig. 14). The WHILE graph is close to that optimum without any tuning.
- **Graph construction** takes 0.1–1.3 ms, once per matrix.

## 4. Two GPUs (Fig. 15, Fig. 17)

| N | 1M | 2M | 4M | 8M | 16M | 32M | 64M |
|---|---|---|---|---|---|---|---|
| 2-GPU speedup per iteration (stream:1, P2P) | 1.49× | 1.66× | 1.89× | 1.90× | 1.93× | 1.97× | 1.98× |
| Best combination vs 1 GPU stream:1 (whole solve) | 1.60× | 1.70× | 1.93× | 1.92× | 1.94× | 1.98× | 1.98× |

- **Two GPUs nearly halve the time.** Each iteration is limited by memory traffic, and two GPUs have twice the memory bandwidth.
- **Graphs gain more on two GPUs.** Each GPU's kernels are half as long, so the same fixed saving is a larger share. At 1M the gain is 4.6% on two GPUs against 2.9% on one; at 2M it is 2.7% against 1.5%.
- **P2P vs NCCL.** They are within a few percent of each other. Only P2P can run the whole two-GPU solve as one WHILE graph.
- **Twice the problem on two GPUs** (Fig. 17). Comparing one GPU at N with two GPUs at 2N, the time per iteration grows by 10–12% at 1M → 2M, and by only 1–2% at 32M → 64M.

## 5. Where the two-GPU time goes (Fig. 16)

Communication costs about **51–65 µs per iteration** at 1M–8M:
- **halo exchange: 37–51 µs** (2 per iteration);
- **all-reduce: 14–17 µs** (3 per iteration).

That is 17% of the two-GPU time at 1M, 9% at 2M, under 5% at 4M and under 3% from 8M up. The halo exchange costs more even though it moves only 3 values. It is where each GPU first waits for the other, so it also absorbs any difference in speed between the two GPUs. This contradicts hypothesis H3.

## 6. Nsight Systems at 1M (Fig. 18)

| | host | stream:1 | graph:10 | WHILE |
|---|---|---|---|---|
| GPU busy, 1 GPU | 93% | 97% | 99% | 99% |
| GPU busy, 2 GPUs | 89% | 95% | 97% | 98% |
| CPU launch calls | 8 per iteration | 8 per iteration | 0.12 per iteration | **3 for the whole solve** |

The installed Nsight 2023.1 cannot read WHILE graphs. For that mode the solve time was measured directly, and the kernel time was taken from the `graph:10` trace.

## 7. Impact, in short

- **CUDA Graphs** remove a fixed ~11–17 µs host cost per iteration. On the paper's problem that is worth 2–3% at 1M and nothing measurable from 8M up. The WHILE graph is the cleanest form: one launch per solve, nothing to tune, and the CPU is free.
- **Two GPUs** are the effective improvement at the paper's sizes: **1.5–1.98×**, with identical iterations and results.
- **Together**, the second GPU shortens each kernel, which roughly doubles the relative benefit of graphs. Running the whole two-GPU solve in one graph needs GPU-to-GPU communication done by the kernels themselves (P2P).
- **What remains** is memory bandwidth and the number of iterations, which is the next phase (preconditioning).

## 8. Reproduce
```bash
sbatch scripts/phase7.sbatch     # builds (scripts/build_mgpu.sh) and runs all experiments (~35 min, jrcai16)
python3 scripts/plot_p7.py       # fig13–fig18 + results/p7_tables.md
bin/bicgstab_mgpu --n 4000000 --gpus 2 --comm p2p --modes stream:1,graph:10,while:1 --reps 5
```
