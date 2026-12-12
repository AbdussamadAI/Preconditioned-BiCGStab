# Phase 8 — Preconditioned BiCGStab on the paper's system, on one and two GPUs

This is the Markdown version of [`report/phase8_report.pdf`](report/phase8_report.pdf) (14 pages). Validation: job **47083** (26 Nov.); all measurements: job **47093** (28 Nov., 4.2 h). Both ran on `jrcai16`: 2× RTX A4500 connected by NVLink, CUDA 12.4.1 and NCCL 2.21.5. The full tables are in [`results/p8_tables.md`](results/p8_tables.md). The plan is in [`../PRECONDITIONER_EVALUATION_PLAN.md`](../PRECONDITIONER_EVALUATION_PLAN.md).

## 1. What was built — `src/bicgstab_mgpu.cu --prec ...`

**Right-preconditioned BiCGStab.** It solves A M⁻¹ y = b with x = M⁻¹ y, so r is always the residual of the original system. Each iteration applies M⁻¹ twice (to p and to s).

**Two changes from Phase 7, both needed for meaningful results:**
- **Standard matrix–vector product** (`--noaccumulate`, v ← A p̂). The paper's product adds into its output, so the stored r is no longer b − Ax (§7 measures what that does).
- **Residual stopping rule** (`--stop R`): stop when ‖r‖/‖b‖ < 1e-6. The paper's rule (‖x‖ stops changing, rule P) is still recorded in every run. Every result also reports the true residual ‖b − Ax‖/‖b‖, recomputed on the host.

With `--prec none` the solver takes Phase 7's unchanged 8-kernel path.

| `--prec` | What M⁻¹ is | Kernels / iteration | Extra communication on 2 GPUs |
|---|---|---|---|
| `none` | — | 8 | — |
| `jacobi` | 1/diag(A), folded into the p and s kernels | 8 | none |
| `jacobi-nf` | the same, as a separate kernel | 10 | none |
| `bjs:m` | m Jacobi sweeps (Neumann series) on each GPU's own diagonal block | 8 + 2(m+1) | none |
| `poly:d` | the same Neumann series of degree d on the whole matrix | 8 + 2(d+1) | 1 halo exchange per term |
| `isai` | sparse approximate inverses of the ILU(0) factors, multiplied into one 7-diagonal matrix | 10 | none |
| `ilu0` | ILU(0) of each GPU's block, with parallel triangular solves | 20 | none |
| `ilu0-seq` | the same factors, one GPU thread per triangular solve (baseline) | 12 | none |

- **ILU(0) is exact on this matrix.** The matrix has 7 diagonals, and the exact LU factors of a banded matrix keep the same bands, so ILU(0) drops nothing: L U = A. On 1 GPU, M = A and the solve must finish in 1 iteration (a hard correctness check). On 2 GPUs each GPU factors only its own half, so M is block-diagonal and iterations are needed.
- **Parallel triangular solves.** Each solve is a 3-term recurrence. The rows are split into ~16 000 chunks; each chunk's effect on the 3-value state passed to the next chunk is a 3×3 matrix precomputed at setup. An apply is 3 kernels: (1) all chunks solve from a zero start, (2) one block scans the chunks in order to get each chunk's true start, (3) all chunks correct their values.
- Every apply is a plain kernel launch, so **every preconditioner can be captured in graphs, including the single WHILE graph**.

## 2. Validation — `scripts/check_p8.py`: 0 failed checks

- **Phase 7 unchanged.** With `--prec none` and the paper's product, all 42 Phase 7 configurations give the paper's iterations and ‖x‖.
- **Matches an independent host implementation.** A NumPy prototype (`scripts/p8_proto/`, exact copy of glibc `rand()`) agrees with the GPU after 2 and 5 iterations for every preconditioner, on 1 and 2 GPUs (30 runs), to 1e-6…1e-11. The larger differences occur only where the iteration does not converge, which amplifies rounding (a 1e-15 change in b becomes 1e-7 after 5 iterations).
- **The true solution.** ILU(0) at 1M gives ‖x‖ = 1 875 438.4079, the same as the prototype's direct solve to 11 digits.
- **Every mode, the same answer.** Every preconditioner gives bit-identical x in host, stream, graph and WHILE modes. As in Phase 7, a WHILE graph cannot be built with NCCL; with P2P it works for every preconditioner.

## 3. Which preconditioners solve the paper's system? (Fig. 19)

True relative residual at exit (at most 1000 iterations; iterations executed):

| | GPUs | 1M | 4M | 16M | 64M |
|---|---|---|---|---|---|
| paper's solver (its product and rule) | 1 | stops at 173, **1.79** | stops at 224, **1.67** | stops at 326, **1.65** | stops at 319, **1.74** |
| none (standard BiCGStab) | 1 | breakdown at 124, 6.3 | breakdown at 171, 441 | breakdown at 354, 221 | breakdown at 191, 52 |
| Jacobi | 1 | 1000, 56 | 1000, 2.2 | 1000, 3.4 | 1000, 7.0 |
| block-Jacobi / polynomial, 2 | 1 | 1000, 23 | 1000, 46 | 1000, 223 | breakdown at 43, 2618 |
| polynomial, degree 8 | 1 | 1000, 223 | 1000, 362 | 1000, 638 | 1000, 1398 |
| ISAI | 1 | breakdown at 505, 3709 | 1000, 3.6e6 | 1000, 3946 | 1000, 7.7e4 |
| **ILU(0)** | 1 | **1, 4.7e-13** | **1, 8.7e-13** | **1, 1.8e-11** | **1, 4.9e-12** |
| **ILU(0)** | 2 | **8, 2.6e-10** | **8, 1.2e-7** | **9, 3.8e-7** | **8, 8.7e-12** |

- **The paper's solver does not solve the paper's system.** It stops, by its own rule, with ‖b − Ax‖/‖b‖ = 1.6–1.8 at every size, i.e. worse than x = 0. At 1M it returns ‖x‖ = 774.1; the true solution has ‖x‖ = 1 875 438. The matrix is far from diagonally dominant (diagonal entries random in [0, 1], off-diagonal row sums ≈ 3).
- **Standard BiCGStab breaks down** at every size (after 69–354 iterations).
- **The cheap preconditioners do not help.** Jacobi, block-Jacobi sweeps, polynomials of degree 2–8 and ISAI fail at every size, on 1 and 2 GPUs. The Neumann series only works when D⁻¹A is close to the identity, which it is not here.
- **ILU(0) solves it:** 1 iteration on 1 GPU (residual 1e-13…1e-11) and 5–9 iterations on 2 GPUs (residual 1e-12…1e-6).

## 4. What one iteration costs (Fig. 20)

1M, 1 GPU, stream:1. "Rest" = iteration minus the two applies; it should equal the unpreconditioned iteration (557 µs).

| | kernels | iteration (µs) | 2 applies (µs) | rest (µs) | extra | predicted (plan §5) |
|---|---|---|---|---|---|---|
| none | 8 | 557 | – | – | – | – |
| Jacobi | 8 | 643 | fused | – | +15% | +12% |
| Jacobi, separate | 10 | 675 | 110 | 565 | +21% | +18% |
| ISAI | 10 | 843 | 274 | 569 | +51% | +25% |
| block-Jacobi, 2 sweeps | 14 | 1300 | 733 | 566 | +133% | +18% |
| polynomial, degree 2 | 14 | 1300 | 732 | 568 | +133% | +84% |
| polynomial, degree 8 | 26 | 3168 | 2596 | 572 | +469% | +252% |
| ILU(0) | 20 | 4507 | 3943 | 564 | +709% | – |

- The measurements are consistent: "rest" is 564–572 µs for every preconditioner, and the ratios are the same at every size (all memory-bandwidth bound).
- Jacobi matches the cost model. **Sweeps, polynomials and ISAI cost 1.6–7× more than predicted:** the model assumed merged passes over the matrix that this implementation does not do. Since none of them converges, this changes no conclusion; it is a correction to the model.

## 5. Time to solution (Fig. 21)

ILU(0), best mode, in ms. "Setup reused" divides the setup over 100 solves with the same matrix. Ratio = paper's solver time / ILU(0) one-solve time.

| N | GPUs | paper's solver (does not solve) | ILU(0) iterations | setup | solve | one solve | setup reused | ratio |
|---|---|---|---|---|---|---|---|---|
| 1M | 1 | 100 | 1 | 116 | 4.9 | 121 | 6.1 | 0.83 |
| 4M | 1 | 480 | 1 | 459 | 13.2 | 472 | 17.8 | 1.02 |
| 8M | 1 | 1242 | 1 | 906 | 24.5 | 931 | 33.6 | 1.33 |
| 16M | 1 | 2771 | 1 | 1797 | 47.3 | 1844 | 65.2 | 1.50 |
| 64M | 1 | 10973 | 1 | 7272 | 184.6 | 7456 | 257.3 | 1.47 |
| 1M | 2 | 67 | 8 | 80 | 26.2 | 106 | 27.0 | 0.63 |
| 16M | 2 | 1439 | 9 | 976 | 212.9 | 1189 | 222.6 | 1.21 |
| 64M | 2 | 5543 | 8 | 3964 | 718.3 | 4682 | 757.9 | 1.18 |

- **The setup dominates:** ~114 ns per unknown of single-threaded host code (7.3 s at 64M); the GPU solve is 2.5% of that. The setup was not optimized and is the obvious next target.
- **Counting the setup, ILU(0) on 1 GPU** is 12–21% slower than the paper's solver at 1–2M, equal at 4M and **1.3–1.5× faster from 8M up**, and it is the only method here that actually solves the system.
- **With the setup reused, ILU(0) is 16–43× faster** (6 ms at 1M, 257 ms at 64M). The solve alone is 20–59× shorter.
- **Two GPUs make ILU(0) slower:** 5–9 iterations instead of 1 (718 ms vs 185 ms at 64M). Only the setup benefits (1.8× faster, in parallel).

## 6. ILU(0) triangular solves (Fig. 24)

- **The chunked solves are 270–730× faster** than one thread per solve (two applies at 64M: 143 ms instead of 105 s).
- **The scan over chunk starts is the bottleneck at small sizes:** 567 µs per triangular solve at 1M, 58% of the apply. One block scans ~16 000 chunks regardless of N, which is also why the 2-GPU apply is only 1.3× faster at 1M (1.98× at 64M). A multi-level scan would remove most of it.
- The GPU is busy 96–100% of the time in every Nsight trace.

## 7. CUDA Graphs with preconditioners (Fig. 22)

Gain of graph:10 over stream:1 per iteration (while:10 is within 1 point):

| N | GPUs | none | Jacobi | ISAI | poly 2 | poly 8 | ILU(0) |
|---|---|---|---|---|---|---|---|
| 1M | 1 | 2.9% | 2.3% | 2.3% | 1.9% | 1.3% | 0.7% |
| 1M | 2 | 4–10%* | 4.2% | 3.6% | 1.9% | 0.4% | 1.0% |
| 16M | 1 | 0.4% | 0.2% | 0.1% | 0.1% | 0.1% | 0.1% |
| 64M | 1, 2 | | | −0.3% … +0.1% (noise) | | | |

\* median 9.6%, but the stream:1 baseline varied from 370 to 394 µs between repetitions at this point (Phase 7 measured 4.6% with the paper's product).

- **A graph saves a fixed 1.5–2 µs per kernel launch:** 15 µs per iteration with 8 kernels, 30 µs with ILU(0)'s 20, 41 µs with the degree-8 polynomial's 26.
- **The relative gain falls as kernels are added,** because the added kernels are long: ILU(0) gains 0.7%. The plan expected ILU(0)'s "many short kernels" to gain most; on this GPU even its triangular-solve kernels take hundreds of microseconds.
- On two GPUs the polynomials gain less: their extra halo exchanges are waits, which a graph does not remove.

## 8. Two GPUs (Fig. 23)

- **Per iteration, two GPUs give 1.35–1.76× at 1M, 1.85–1.96× at 8M, 1.98–2.01× at 64M** for every preconditioner. Block-Jacobi scales best at small N (its applies need no communication); ILU(0) worst (the serial scan).
- **The polynomial pays for halo exchanges:** 2 + 2(d+1) per iteration instead of 2. At 1M they cost 45 µs (none), 200 µs (degree 2) and 612 µs (degree 8), about 22–31 µs each and 27% of the degree-8 iteration. At 16M, 2%.
- **The all-reduces stay small** (4–38 µs per iteration), confirming Phase 7: the halo exchange is the main communication cost.
- ILU(0) and block-Jacobi spend under 1% communicating; their price is extra iterations instead.
- P2P and NCCL give the same ILU(0) solve times within 2%.

## 9. The paper's product with a preconditioner (T-8)

| 1M | GPUs | paper's product and rule | standard product, rule R |
|---|---|---|---|
| none | 1, 2 | stops at 173, residual 1.79 | breakdown |
| block-Jacobi / polynomial, 2 | 1, 2 | stops at 50, residual 163 | 1000 iterations, residual 23 |
| ISAI | 1, 2 | stops at 397, residual 361 | breakdown |
| ILU(0) | 2 | stops at 54, residual 0.012 | **8 iterations, 2.6e-10** |

The paper's rule "converges" for preconditioners that leave residuals of 163–361, and two-GPU ILU(0) needs 54 iterations to reach only 1e-2 with the paper's product, against 8 iterations to 1e-10 with the standard one. In the main runs, the degree-8 polynomial met the paper's rule at iteration 986 (1M, 2 GPUs) with a residual above 200. **The paper's stopping rule cannot tell a solved system from an unsolved one.**

## 10. Hypotheses

| | Evidence | Verdict |
|---|---|---|
| **H1** Fully parallel preconditioners beat ILU(0) in time to solution | none of them solves the paper's system; ILU(0) does (1 iteration on 1 GPU) | **Not supported** on the paper's matrix |
| **H2** Graph benefit grows as work per GPU shrinks, and is significant for many short kernels | first part holds again; second does not: more kernels → more µs saved but a smaller % (ILU(0) 0.7%) | **Partly supported** |
| **H3** All-reduce is the main multi-GPU cost | halo exchange dominates; the polynomial's extra halos make it 27% at 1M | **Not supported** (as in Phase 7) |

H1 can only be decided on a matrix where both kinds of preconditioner converge. The plan's second family of test matrices was not run, following the decision to keep every experiment on the paper's matrix.

## 11. Limitations

- One matrix. Its band structure is what makes ILU(0) exact.
- ILU(0)/ISAI setup is single-threaded host code and dominates the ILU(0) time to solution.
- The cost model's merged passes for sweeps/polynomials were not implemented (no effect on conclusions).
- ParILU (lowest priority in the plan) was not implemented.
- Fixed-iteration timings of 1-GPU ILU(0) continue after the exact solve (scalars become 0/0); the GPU executes the same instructions, and the full solves are timed separately.
- Nsight Systems 2023.1 cannot read WHILE graphs, so the profiles use stream:1 and graph:10.

## 12. In short

- **The paper's system is not solved by the paper's solver** (residual 1.6–1.8 at every size); its stopping rule hides this.
- **Cheap preconditioners fail; ILU(0) works** — exact on this banded matrix, and with GPU-parallel triangular solves it solves 1M in 5 ms and 64M in 185 ms. With the setup it beats the paper's (non-converging) solver from 4M up; with the setup reused, by 16–43×.
- **One GPU beats two for ILU(0)**, because the split factorization needs 5–9 iterations instead of 1.
- **CUDA Graphs save a fixed ~1.5–2 µs per kernel**, so preconditioners lower the relative gain (≤ 2.9% on 1 GPU at 1M; nothing from 16M up).
- **Everything is deterministic and graph-capturable**, including one WHILE graph on two GPUs.

## 13. Reproduce
```bash
sbatch scripts/phase8_check.sbatch                 # validation (~10 min, jrcai16)
python3 scripts/check_p8.py results/raw/p8_check   # 0 failed checks
sbatch scripts/phase8.sbatch                       # all measurements (~4.2 h, jrcai16)
python3 scripts/plot_p8.py                         # fig19–fig24 + results/p8_tables.md
bin/bicgstab_mgpu --n 4000000 --gpus 1 --noaccumulate --stop R --prec ilu0 --modes stream:1,while:10 --reps 3
```
