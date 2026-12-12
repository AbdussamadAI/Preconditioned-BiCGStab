# Reproduction Plan — Khan (2026), "Intra-GPU Concurrency in BiCGStab Solvers: Leveraging CUDA Streams for Kernel-Level Parallelism", *Computation* 14, 110

**Goal:** reproduce the paper's CPU / OpenMP / GPU / GPU+streams results with the authors' code. The result is a trusted baseline for the term-project proposal (adaptive streams + CUDA Graphs + kernel fusion).

**Code:** `https://github.com/Research-Resources/bicgstab` → cloned to `PROJECT/bicgstab/` (5 commits, CodeOcean export, MIT license).


> **Status (2026-10-22): plan complete.** All phases below are done, plus the prefetch experiment and two optimisation phases (5: removing the serialization; 6: kernel fusion and CUDA Graphs). Final deliverables:
> - entry point: `repro/README.md`
> - formal report: `repro/report/reproduction_report.pdf`
> - presentation notebook: `repro/notebook/BiCGStab_Reproduction.ipynb`
> - Markdown explanation: `repro/REPORT.md`
>
> The sections below are the original plan plus the running log of results.

---

## 1. What is in the repo

| File | Purpose |
|---|---|
| `code/bicgstab_clean.cu` (624 lines) | Sequential CPU solver, GPU solver (cuBLAS + custom SpMV), GPU+5-stream solver. Variant chosen at **compile time** by hard-coded `#define`s. |
| `code/bicgstab_openmp.c` (549 lines) | Sequential + OpenMP solver; `./bicgstab_openmp N THREADS` |
| `code/makefile` | `nvcc -arch=sm_86 -O3 -lcublas -lcurand -lnvToolsExt`; `make profile` runs `nsys` |
| `code/bicgstab_benchmarking.sh` | GPU sweep N = 1M, 2M, 4M … 64M |
| `code/benchmark_openmp_NT` | OpenMP sweep, NT=64 threads, 10 repetitions |
| `environment/Dockerfile` | CodeOcean image: Ubuntu 20.04, CUDA 11.7 base + apt `nvidia-cuda-toolkit 10.1` |

There are no plotting scripts, no raw result CSVs, and no Nsight reports, so every figure has to be regenerated from scratch.

## 2. Paper targets (what "reproduced" means)

**Hardware in the paper:** Intel i9-10900X (10C/20T, 94 GB/s), NVIDIA RTX A4500 (Ampere, sm_86, 56 SMs, 20 GB, 640 GB/s), Ubuntu 22.04, CUDA 12.4, driver 550.90, NVHPC 24.9 `nvc -O3`. Each result is the mean of 5 runs.

**Table 7 (primary target):**

| N | Iter | CPU (s) | GPU no-streams (s) | GPU streams (s) | Streams gain* | GPU-streams vs CPU* |
|---|---|---|---|---|---|---|
| 1M | 172 | 4.960 | 0.202 | 0.168 | 16.8 % | 29.5× |
| 2M | 197 | 11.585 | 0.404 | 0.357 | 11.6 % | 32.5× |
| 4M | 223 | 26.459 | 0.841 | 0.774 | 8.0 % | 34.2× |
| 8M | 291 | 68.235 | 2.094 | 1.974 | 5.7 % | 34.6× |
| 16M | 325 | 152.892 | 4.543 | 4.361 | 4.0 % | 35.1× |

\* computed by me from the table.

**Other targets:** Fig 3 (CPU time + iterations, 1–64M), Fig 4 (OpenMP speedup, peak ≈6× at 16 threads), Fig 5 (BiCGStab/SpMV speedup, up to 35×), Table 8 (NVTX time breakdown, N = 1…10M), Figs 6–7 (Nsight timelines), Fig 8 (streams vs no-streams, 1–64M), Fig 9 (per-iteration time, OMP-16 vs GPU-streams; GPU < 0.06 s/iter at 64M).

**Acceptance criteria:**
- **Iteration counts:** exact match, or ±1–2 iterations because `atomicAdd` makes floating-point summation order nondeterministic. This requires the same RNG, i.e. Linux glibc `rand()` (see A1).
- **Absolute times:** not expected to match unless we get an RTX A4500. We compare *ratios* instead: streams gain, GPU/CPU speedup, OMP scaling shape, and per-iteration scaling with N.
- **Trend claims to check:** "10–20 % gain from streams" and "stream benefit grows with N". **The paper's own Table 7 contradicts the second claim:** the gain falls from 16.8 % to 4.0 % as N grows. This matters for the proposal (Section 7).

## 3. Code audit: reproducibility hazards found

I read both sources fully and ran a smoke test of the OpenMP code on this Mac.

| # | Issue | Where | Impact on reproduction |
|---|---|---|---|
| A1 | **RNG-dependent test matrix.** A and b are filled with `rand()/RAND_MAX`, and the matrix is not diagonally dominant, so convergence depends on the exact random values. The `.cu` file never calls `srand` (seed 1). `bicgstab_openmp.c` uses `srand(10)`. **So the CPU/OMP runs and the GPU runs solve different systems.** | `init()` in both files | Must run on Linux/glibc. **Verified on the Mac:** with macOS `rand()`, N=2M diverges (1000 iterations, ‖x‖≈7.9e7) where the paper reports 197. N=1M converges in 159 vs the paper's 172. |
| A2 | **SpMV accumulates into its output instead of overwriting it.** `y[k] += …` is applied to `v` and `t`, which are never zeroed, so the code computes `v ← v + A·p` rather than textbook BiCGStab. Every variant does the same thing, so they agree with each other. | `mat_vec_hepta*` | Reproduce as-is. Fix only in the "clean baseline" (Phase 5). |
| A3 | **The stopping rule is not a residual test.** It checks `|‖x_k‖ − ‖x_{k−1}‖| < 1e-6`. | Step 16 | Keep it for reproduction, and also log the true relative residual ‖b−Ax‖/‖b‖ at the end. |
| A4 | **OpenMP SpMV race.** The scatter-form `y[k] +=` runs under `omp for` with no atomic, so rows on either side of a chunk boundary write the same `y[k]`. | `mat_vec_hepta_openmp` | Seen on the Mac at 2M: OMP gives a different ‖x‖ than sequential and `check_result` fails. OMP iteration counts may vary between runs. |
| A5 | **Missing cross-stream dependencies in the streams variant.** T7 (copy on s4) → T8 (axpy on s2); T14 (copy on s5) → T16 (axpy on s2); T27 (s4) → next iteration's T3 (s1). None of these has an event wait. | `bicgstab_hepta_cudastreams` | Possible nondeterminism. Run `compute-sanitizer --tool racecheck` and compare x against the no-streams result. |
| A6 | **Hidden serialization.** `mat_vec_hepta_cuda` calls `cudaDeviceSynchronize()` every time. `cublasDdot` in host-pointer mode blocks the host. | `.cu` | Explains why the overlap is small. Do not change it for reproduction; it is an optimization target for the proposal. |
| A7 | **Variants are hard-coded `#define`s** (`CUDA_STREAMS`, `NO_SEQUENTIAL`, `PREFETCHING`), so `-D`/`-U` on the command line cannot switch them. | top of `.cu` | Minimal patch: wrap them in `#ifndef` and build three binaries (`gpu`, `gpu_streams`, `gpu_with_seq`). The benchmark script's CSV header assumes all three print at once, which they don't. |
| A8 | **Timing scope.** The CUDA-event timer covers `cudaMalloc`, `cublasCreate` and stream creation, but the paper says setup is excluded. | `main` | Report both numbers: the as-is timer, and an added timer around only the iteration loop. |
| A9 | **The shipped toolchain cannot build the code.** The Dockerfile installs CUDA 10.1 nvcc, but `cublasGetStatusString` needs CUDA ≥ 11.4. The OpenMP build links `-lnvToolsExt` even though NVTX is disabled. Newer CUDA (12.9+/13) drops `libnvToolsExt`, so use header-only `<nvtx3/nvToolsExt.h>` there. | Dockerfile, makefile, `compile_openmp` | Use CUDA 12.4 to match the paper. If a newer CUDA is all we have, apply the NVTX3 one-line change. |
| A10 | **Internal inconsistencies in the paper.** Table 8's "Overall BiCGStab" at 1M is 1.704 s but Table 7 gives 0.202 s (Table 8 is probably nsys-instrumented or aggregated). Table 7 stops at 16M while the figures go to 64M. The abstract says 30× and Fig 5 says 35×. The paper says 5 runs; the OMP script does 10. | paper | Treat Table 7 as the primary target and note the differences in the report. |

## 4. Environment

This Mac (Apple M3, no NVIDIA GPU, no `nvcc`) is used only for editing and plotting.

**Cluster:** KFUPM Slurm, reached with `ssh slurm` (login01, user `slurm_g202215160`, account `grp_ayazkhan`). The **`A4500` partition matches the paper's Table 6 exactly**, verified on `jrcai16` (2026-10-21):

| | Paper (Table 6) | `A4500` node |
|---|---|---|
| GPU | RTX A4500, 20 GB, sm_86 | RTX A4500, 20470 MiB, cc 8.6 ✅ |
| Driver / CUDA | 550.90.07 / 12.4 | 550.90.07 / nvcc 12.4.99 ✅ |
| CPU | i9-10900X, 10C/20T | i9-10900X @ 3.70 GHz, 10 cores, 20 CPUs ✅ |
| OS / compiler | Ubuntu 22.04, NVHPC 24.9 `nvc` | Ubuntu 22.04, gcc 11.4 (check `/opt/nvidia` for an NVHPC `nvc`) |

- **Nodes:** `jrcai15` and `jrcai16` are idle; `jrcai14` is drained and `jrcai21` is down. 2 GPUs per node, 2-day time limit; the `interactive` partition is capped at 2 h.
- **Tools on the compute nodes:** `/usr/local/cuda` → 12.4 with `libnvToolsExt.so` and the `nvtx3` headers, `nsys`, `ncu`, `compute-sanitizer`. The login node has no CUDA, so **build inside a job**. The original makefile and NVTX linking work unchanged.
- **Benchmark discipline:** run **all CPU and GPU measurements on one node, `jrcai16`**, with `--exclusive`. The A4500 nodes are heterogeneous: `jrcai15` has an AMD Threadripper 3955WX. `scripts/sweep_all.sbatch` runs GPU then CPU in one job and aborts if the CPU isn't the i9-10900X. AMD data from job 35338 is kept apart in `results/raw/excluded_jrcai15_amd/`.
- **Storage:** `/SLURM/home/slurm_g202215160` (NFS, 83 TB free). Work in `~/coe509/bicgstab`.
- **Other partitions,** useful for the proposal's "newer architectures" extension: A100, A5000, A6000, RTX3090.

Because this is the same hardware, the acceptance criterion tightens: **absolute times should land within ~5–10 % of Table 7**, not just the ratios.

## 5. Phased plan

### Phase 0 — Setup (½ day)
- [x] Clone repo; read paper and code; audit (Section 3).
- [ ] Get access to the GPU node; install CUDA 12.4 and nsys.
- [ ] Create a `repro/` workspace that leaves the original `code/` untouched: `patches/`, `scripts/`, `results/raw/`, `results/plots/`, `env.txt`.
- [ ] Record the environment: `nvidia-smi`, `nvcc --version`, `lscpu`, `gcc --version`, git commit `b3b3d56`.

### Phase 1 — Build as-is (½ day)
- [ ] OMP: `gcc -O3 -fopenmp bicgstab_openmp.c -lnvToolsExt -lm` (or the NVTX3 header variant).
- [ ] GPU: apply the minimal `#ifndef` patch (A7) and build three binaries:
  - `bicgstab_gpu`: `-UCUDA_STREAMS`
  - `bicgstab_gpu_streams`: the default build
  - `bicgstab_gpu_seq`: no `NO_SEQUENTIAL`, so it also runs the CPU solver and `check_result` on the same matrix
- [ ] Sanity check at N=1M: iteration counts for the CPU, GPU and streams variants, and whether `check_result` prints "Correct!".

### Phase 2 — Correctness and determinism checks (½ day)
- [ ] Run each variant 5× at 1M and 4M and record iterations and ‖x‖ to detect nondeterminism (A4, A5).
- [ ] Run `compute-sanitizer --tool racecheck` and `--tool memcheck` on the streams binary at a small N.
- [ ] Add an instrumentation-only patch, `-DREPRO_DIAG`, so default behavior is unchanged. It prints the final true relative residual and a timer around only the iteration loop (A3, A8).

### Phase 3 — Performance experiments (2–3 days, mostly unattended)
5 runs each; record mean and standard deviation (the paper reports ≤1 % variance).

| Exp | What | Configs | Reproduces |
|---|---|---|---|
| E1 | CPU sequential | N = 1, 2, 4, 8, 16, 32, 64M | Table 7 CPU column, Fig 3 |
| E2 | OpenMP thread sweep | threads ∈ {1, 2, 4, 8, 10, 16, 20, 32} × same N | Fig 4 (peak ≈6× at 16T) |
| E3 | GPU vs GPU+streams | N = 1…64M doubling | Table 7, Fig 8, Fig 5 |
| E4 | Per-iteration comparison | OMP-16 vs GPU-streams | Fig 9 |
| E5 | NVTX breakdown | `nsys profile --stats=true`, N = 1…10M step 1M | Table 8 |
| E6 | Timelines | nsys GUI screenshots of overlapping `axpy_kernel_val` / `copy_kernel` | Figs 6–7 |

**Cost note:** the OMP binary always runs the sequential solver first. At 64M that alone takes ~10+ minutes per invocation, so a full thread sweep is ~14 h. To avoid this, add a `--skip-seq` flag (or run sequential only in E1) and run the sweep in the background with `nohup`.

### Phase 4 — Analysis and report (1 day)
- [ ] `scripts/plot.py`: regenerate Figs 3, 4, 5, 8 and 9 and Tables 7 and 8 from the CSVs.
- [ ] Comparison table: paper vs ours for every number, with the hardware-normalized ratio.
- [ ] Short reproduction report covering what matched, what didn't and why (A1–A10), and the hardware differences.

### Phase 5 — Clean baseline for the proposal (1–2 days, bridges to proposal Phase 2)
Kept as a **separate** codebase so reproduction numbers stay pristine:
- Correct SpMV: zero the output, or use gather form `y[i] = Σ_j A[i,j]·x[j]` with no atomics (also faster).
- Stopping rule ‖r‖/‖b‖ < ε. Optionally make A diagonally dominant so every N converges reliably.
- Fix the stream-dependency races (A5). Use a single seed and the same matrix for every solver.
- One binary with a runtime `--mode {cpu, omp, gpu, streams, graphs, fused, adaptive}` and `--streams K`. NVTX ranges per task T1–T32. Timers that exclude setup.
- This becomes the fixed-strategy baseline that the adaptive controller must beat.

## 5b. Phase 1 results (2026-10-21, `jrcai16`, jobs 35333 and 35335)

- **Builds:** all binaries build with CUDA 12.4. The upstream makefile build behaves the same as the patched default build.
- **A1 resolved.** The paper's GPU runs used **seed 10**, the same as the OMP code. The shipped `.cu` file has no `srand`, which gives 146 iterations at 1M. With `-DSEED=10` (patch 02) the GPU iteration counts match the paper exactly: **172 / 197 / 223** at 1M / 2M / 4M. The CPU and GPU solutions agree (`Correct!`).
- **Timings vs Table 7** (GPU: mean of 3 runs; CPU: one sequential run from the `gpu_streams_seq_s10` binary):

| N | CPU seq: paper → ours | GPU no-streams: paper → ours | GPU streams: paper → ours | Streams gain: paper → ours |
|---|---|---|---|---|
| 1M | 4.960 → 4.830 (−3 %) | 0.202 → 0.202 (0 %) | 0.168 → 0.191 | 16.8 % → 5.6 % |
| 2M | 11.585 → 11.314 (−2 %) | 0.404 → 0.387 (−4 %) | 0.357 → 0.389 | 11.6 % → −0.5 % |
| 4M | 26.459 → 26.095 (−1 %) | 0.841 → 0.797 (−5 %) | 0.774 → 0.798 | 8.0 % → −0.1 % |

- **OMP at 10 threads:** 6.2× / 6.0× / 5.9× speedup (paper: ≈6×).
- **Open question for Phases 2–3:** CPU and GPU-without-streams numbers match the paper within 0–5 %, but the **streams gain does not reproduce** with the published code. Next steps: run 5+ repetitions with a warm-up, take nsys timelines to see whether any overlap happens, and check A5/A6.

## 5c. Full sweep 1M–64M (2026-10-21, all on `jrcai16`; GPU job 35337: mean of 5 runs after a warm-up; CPU job 35342: 1 run)

| N | Iter | Seq CPU: paper → ours (s) | OMP-16 (s) | OMP speedup | GPU no-str (s) | GPU str (s) | Streams gain (paper) | GPU vs seq | GPU vs OMP-16 | s/iter: OMP-16 / GPU |
|---|---|---|---|---|---|---|---|---|---|---|
| 1M | 172 | 4.960 → 4.893 | 0.776 | 6.3× | 0.188 | 0.194 | −3.2 % (16.8 %) | 25.3× | 4.0× | 0.0045 / 0.0011 |
| 2M | 197 | 11.585 → 11.507 | 1.911 | 6.0× | 0.383 | 0.384 | −0.3 % (11.6 %) | 30.0× | 5.0× | 0.0097 / 0.0019 |
| 4M | 223 | 26.459 → 26.405 | 4.440 | 5.9× | 0.801 | 0.796 | +0.7 % (8.0 %) | 33.2× | 5.6× | 0.0199 / 0.0036 |
| 8M | 291 | 68.235 → 69.181 | 11.867 | 5.8× | 1.999 | 1.996 | +0.1 % (5.7 %) | 34.7× | 5.9× | 0.0408 / 0.0069 |
| 16M | 325 | 152.892 → 154.431 | 26.540 | 5.8× | 4.376 | 4.371 | +0.1 % (4.0 %) | 35.3× | 6.1× | 0.0817 / 0.0134 |
| 32M | 294 | — → 281.104 | 48.353 | 5.8× | 7.856 | 7.853 | 0.0 % | 35.8× | 6.2× | 0.1645 / 0.0267 |
| 64M | 318 | — → 617.937 | 104.605 | 5.9× | 16.912 | 16.912 | 0.0 % | 36.5× | 6.2× | 0.3289 / 0.0532 |

"GPU" in the speedup and per-iteration columns means the streams variant.

**Paper claim → verdict:**
- **Iterations 172/197/223/291/325, and the drop after 16M:** ✅ exact. The OMP and sequential counts are identical to the GPU counts.
- **Sequential CPU (Table 7):** ✅ within ±1.5 %.
- **OMP ≈6× at 16 threads (Fig 4):** ✅ 5.8–6.3×. The thread sweep is still to be done in Phase 3.
- **GPU up to 30× vs single-thread (abstract), 35× (Fig 5):** ✅ 25–36.5×, growing with N.
- **GPU up to 5× vs best OpenMP (abstract):** ✅ 4.0–6.2×.
- **Fig 9 (64M): OMP > 0.3 s/iter, GPU < 0.06 s/iter:** ✅ 0.329 / 0.053.
- **Streams +10–20 % (Table 7, Fig 8):** ❌ **not reproduced** with the published code; we measure 0 ± 3 %. Our no-streams times are 4–7 % *faster* than the paper's no-streams column and about equal to its streams column.
- **New observation:** OMP `check_result` fails at 16M (|Δx| ≈ 1e-6, against an absolute tolerance of 1e-6). It happens on both the i9 and the AMD node. Likely causes are a different reduction order or race A4; Phase 2 will tell which.

## 5d. Phase 2 findings (job 35348, `jrcai16`)

**E. compute-sanitizer** (N=50k, both variants): memcheck, racecheck and synccheck all report **0 errors**. racecheck only covers shared memory, so it cannot see cross-stream races in global memory. The nsys traces below cover those.

**D. nsys traces** (`scripts/nsys_overlap.py`, solver iteration window). Stream ids 14–18 correspond to s1–s5.

| | 1M streams | 1M no-streams | 16M streams | 16M no-streams |
|---|---|---|---|---|
| Kernel time that overlaps across streams | **1.84 %** (2.8 ms of 154 ms) | 0 | **0.26 %** (11 ms of 4322 ms) | 0 |
| GPU idle within the window | 13.3 % | 13.7 % | 1.1 % | 1.0 % |
| `cudaDeviceSynchronize` (host-blocked) | 95.7 ms | 99.2 ms | 2922 ms | 2930 ms |

- **Why streams give no gain:** the upper bound on the gain is the overlapped time (≤1.8 %). The SpMV wrapper's `cudaDeviceSynchronize` (A6) and the host-blocking dot products leave only copy/axpy pairs free to overlap.
- **The overlapping pairs found:**
  - `axpy@s2 ‖ copy@s4`, 2 per iteration. These are T6 ‖ T7 (benign) and **T8 ‖ T7 (the race: T8 reads `tmp` while T7 is still writing it)**.
  - `axpy@s2 ‖ copy@s5`, 1 per iteration: **T16 ‖ T14 (the race on `s`)**.
  - `axpy@s4 ‖ dot@s3`, 1 per iteration: T27 ‖ T30 (benign; this is the paper's example).
  - T27→T3 was never observed overlapping.
- **The races are real but don't change results in practice.** Both copy and axpy walk the vectors in block order, and the copy starts first. See C1.
- **Launch overhead at small N:** 13 % idle at 1M versus 1 % at 16M. This is where CUDA Graphs and kernel fusion can help (proposal).

**C1. Determinism** (10 runs): the iteration counts never change. At 1M ‖x‖ is bit-stable to 6 digits. At 16M the last digit varies (±2e-6) **equally in both variants**, which points to `atomicAdd` summation order, not the stream races.

**B. Why the paper's no-streams column is 4–7 % slower than ours.** Two configurations that add managed-memory page-migration cost to the GPU run both reproduce it:

| N | Paper no-streams | No-prefetch build (no-str / str) | CPU-solver-enabled `_seq` build (no-str / str) | Our prefetched build (no-str / str) | Paper streams |
|---|---|---|---|---|---|
| 1M | 0.202 | 0.204 / 0.203 | 0.201 / 0.200 | 0.188 / 0.194 | 0.168 |
| 2M | 0.404 | 0.409 / 0.407 | 0.404 / 0.402 | 0.383 / 0.384 | 0.357 |
| 4M | 0.841 | 0.858 / 0.855 | 0.847 / 0.842 | 0.801 / 0.796 | 0.774 |
| 8M | 2.094 | 2.093 / 2.097 | 2.091 / 2.088 | 1.999 / 1.996 | 1.974 |
| 16M | 4.543 | 4.561 / 4.557 | 4.551 / 4.549 | 4.376 / 4.371 | 4.361 |

All times are in seconds.

- **Conclusion (strongly supported):** the paper's "no streams" times are consistent with runs that paid page-migration cost. That happens when the binary was built with the CPU solver enabled (which migrates A/b/x back to the host) or without `PREFETCHING`. The "streams" times are consistent with the prefetched, `NO_SEQUENTIAL` build, which is the repo's shipped default.
- **Within any one configuration, streams change the time by ≤ ±1 %.** So the reported 4–17 % "streams gain" is a **build/measurement artifact, not kernel overlap.**
- **Not fully explained:** the paper's streams times at 1M and 2M (0.168 / 0.357 s) are 7–13 % below anything we measure. At ≥4M they match within 0.3–3 %.
- **16M `check_result` mismatch:** it also occurs GPU-vs-CPU (`x[7563]`, |Δ| = 1e-6). It comes from the absolute 1e-6 tolerance against accumulated rounding, so it is not an OpenMP-specific bug.

**C2. OpenMP determinism at 16M:**
- **1 thread:** identical to sequential (`Correct!`, ‖x‖ = 2874.915596).
- **10 or 16 threads:** ‖x‖ changes **on every run** (2874.915301 / .915279 / .915144), and the mismatching index moves (x[175250], x[101974], x[130]).
- The spread is up to 1.6e-4. That is ~100× the GPU's atomic-order jitter (2e-6), so a different summation order alone is unlikely to explain it. It is **consistent with lost updates from the unsynchronized SpMV scatter (A4)**.
- Iteration counts and OMP timing (26.5 s) are unaffected, so the paper's OMP *performance* numbers still stand. The OMP *solution* is nondeterministic, though, and the Phase 5 baseline needs a race-free SpMV (gather form, or atomics).

## 5e. Phase 3 results so far

**3a: Table 8 / Fig 5** (job 35355; `results/raw/p3_table8.csv`; `scripts/nvtx_breakdown.py`)

- **Iterations across Table 8's 1–10M range (seed 10).** 3M = 199, 5M = 216, 7M = 304, 9M = 312. Two sizes misbehave:
  - **6M ≈ 889 (no-streams) / 762 (streams).** The solver is near stagnation, so the order of atomic summation decides where it stops.
  - **10M = 999 (MAX_ITER, not converged).**
  
  The paper's Table 8 grows smoothly through 6M and 10M, so it was likely produced with a different matrix or setup.
- **SpMV ("Matrix Vector Multiple") reproduces within about 15 %:** 0.064 / 0.143 / 0.319 / 0.828 s at 1/2/4/8M, against the paper's 0.074 / 0.152 / 0.376 / 0.747 s.
- **cuBLAS and Overall are lower than the paper by a roughly constant ~1.0–1.3 s.** A likely cause is a one-time cuBLAS/CUDA library-load cost: our `cublasCreate` takes 12 ms with CUDA 12's lazy module loading. Job 3d (35359) tests `CUDA_MODULE_LOADING=EAGER`.
- **Caveat on "Overall":** the loop `break` skips one `nvtxRangePop`, so the outer range stays open until process exit and includes teardown.
- **Fig 5 SpMV speedup (CPU-sequential vs GPU SpMV, same process):**

| N | 1M | 2M | 4M | 8M | 16M | 32M | 64M |
|---|---|---|---|---|---|---|---|
| SpMV speedup | 28.8× | 30.5× | 32.7× | 34.2× | 34.7× | 34.6× | 34.9× |
| BiCGStab speedup (§5c) | 25.3× | 30.0× | 33.2× | 34.7× | 35.3× | 35.8× | 36.5× |

  This matches the paper's description: SpMV is roughly flat at about 35×, and BiCGStab rises gradually to about 35×.

**3b: CPU, 5 runs** (job 35356, `results/raw/p3_cpu5.csv`). CV is the coefficient of variation.

| N | Iter | Seq mean ± sd (s) | CV | vs paper | OMP-16 mean ± sd (s) | CV | OMP speedup | OMP-16 s/iter | `check` |
|---|---|---|---|---|---|---|---|---|---|
| 1M | 172 | 4.870 ± 0.025 | 0.51 % | −1.8 % | 0.786 ± 0.002 | 0.30 % | 6.20× | 0.0046 | 5/5 |
| 2M | 197 | 11.433 ± 0.021 | 0.18 % | −1.3 % | 1.917 ± 0.003 | 0.14 % | 5.97× | 0.0097 | 5/5 |
| 4M | 223 | 26.198 ± 0.139 | 0.53 % | −1.0 % | 4.454 ± 0.004 | 0.08 % | 5.88× | 0.0200 | 5/5 |
| 8M | 291 | 68.515 ± 0.186 | 0.27 % | +0.4 % | 11.848 ± 0.014 | 0.12 % | 5.78× | 0.0407 | 5/5 |
| 16M | 325 | 154.427 ± 0.108 | 0.07 % | +1.0 % | 26.630 ± 0.003 | 0.01 % | 5.80× | 0.0819 | **0/5** |
| 32M | 294 | 280.345 ± 1.535 | 0.55 % | — | 48.521 ± 0.015 | 0.03 % | 5.78× | 0.1650 | 5/5 |
| 64M | 318 | 616.995 ± 1.193 | 0.19 % | — | 105.052 ± 0.043 | 0.04 % | 5.87× | 0.3304 | 5/5 |

- **Sequential CPU:** within ±2 % of Table 7.
- **Run-to-run variance:** CV ≤ 0.55 %, confirming the paper's "≤1 %".
- **OpenMP:** 16 threads give 5.8–6.2×.
- **16M `check`:** fails on every run, because of the A4 race plus the absolute 1e-6 tolerance (Phase 2, C2).

**3c: Fig 4 OpenMP thread sweep** (job 35357; `results/raw/p3_threads.csv` and `p3_fig4_speedup.csv`; 5 runs per cell; the 16-thread row comes from 3b; max CV 1.8 %). Speedup is relative to OMP with 1 thread.

| Threads | 1M | 2M | 4M | 8M | 16M | 32M | 64M |
|---|---|---|---|---|---|---|---|
| 2 | 1.85× | 1.87× | 1.87× | 1.88× | 1.86× | 1.83× | 1.85× |
| 4 | 3.38× | 3.41× | 3.43× | 3.46× | 3.44× | 3.34× | 3.34× |
| 8 | 5.61× | 5.52× | 5.44× | 5.39× | 5.40× | 5.43× | 5.43× |
| 10 | 6.20× | 5.96× | 5.87× | 5.80× | 5.77× | 5.78× | 5.80× |
| 16 | 6.34× | 6.09× | 5.97× | 5.84× | 5.77× | 5.78× | 5.79× |
| 20 | 6.59× | 6.28× | 6.16× | 6.05× | 5.99× | 6.02× | 6.03× |
| 32 | 5.45× | 5.58× | 5.62× | 5.72× | 5.76× | 5.83× | 5.89× |

- **Matches the paper:** speedup is sub-linear, stable across N, plateaus at about 6× from 10–16 threads, and declines at 32 threads (oversubscription on 20 hardware threads).
- **Minor difference:** our maximum is at 20 threads, about 3 % above 16. The paper says the peak is at 16.
- **Why it plateaus:** most of the gain arrives by 10 threads (one per physical core), which is consistent with a memory-bandwidth-bound kernel.

**3d: Table 8 offset explained** (job 35359; `results/raw/p3_eager_table8.csv`). With `CUDA_MODULE_LOADING=EAGER`, `cublasCreate` costs 0.77–1.07 s (12–35 ms when lazy), and the breakdown lands close to Table 8:

| N | cuBLAS: lazy / **eager** / paper | SpMV: ours / paper | Overall: lazy / **eager** / paper |
|---|---|---|---|
| 1M | 0.156 / **1.183** / 1.294 | 0.064 / 0.074 | 0.405 / **1.652** / 1.704 |
| 2M | 0.253 / **0.997** / 1.362 | 0.143 / 0.152 | 0.813 / **1.560** / 1.797 |
| 4M | 0.483 / **1.240** / 1.651 | 0.319 / 0.376 | 1.012 / **1.800** / 2.383 |
| 8M | 1.183 / **1.967** / 2.057 | 0.828 / 0.747 | 2.345 / **3.116** / 3.336 |

- **Conclusion:** Table 8 was most likely captured with eager or cold module loading, i.e. one-time cuBLAS initialization counted inside the "cuBlas Calls" and "Overall" ranges. The residual 0.1–0.6 s gap at 2–4M is not explained.
- **Table 7 was not affected:** eager loading would make 1M take about 0.81 s (event timer), not 0.202 s, so Table 7 used lazy loading.
- **Persistence mode:** enabled on the node.

## 5f. Phase 4 — done (2026-10-22)
Figures in `repro/results/plots/` (Figs 3, 4, 5, 6/7, 8, 9) via `repro/scripts/plot.py`; all numbers as tables in `repro/results/summary_tables.md`; full write-up in **`repro/REPORT.md`**. Next: Phase 5 (clean baseline) = proposal Phase 2.

## 6. Proposed repo layout

```
PROJECT/
├── computation-14-00110.pdf
├── REPRODUCTION_PLAN.md          ← this file
├── bicgstab/                      ← upstream clone (original code/ untouched)
└── repro/
    ├── patches/   01-ifndef-variants.patch, 02-diag-timers.patch, 03-nvtx3.patch
    ├── scripts/   build.sh, run_cpu.sh, run_omp_sweep.sh, run_gpu.sh, profile.sh, plot.py
    ├── results/   raw/*.csv, nsys/*.nsys-rep, plots/*.png
    └── REPORT.md
```

## 7. Early insights relevant to the proposal

- **Streams gain shrinks with N** (16.8 % → 4.0 %, Table 7). The gain likely comes mostly from hiding launch and sync latency at small N; at large N, memory-bandwidth-bound kernels saturate the GPU. This supports **H2** (benefit depends on size, not monotonic). It also suggests **CUDA Graphs should help most at small to medium N**, which is a natural first rule for the adaptive controller.
- Each iteration issues ~16 cuBLAS calls and 2 SpMVs, with 5 host-blocking dot products and 2 device syncs. That is a lot of launches and syncs, so **kernel fusion** (e.g. T6–T9 → one `p = r + β(p − ωv)` kernel; T23–T27 → one fused x/r update; dot products fused with the preceding axpy) and **device-pointer-mode dots** are easy, measurable wins.
- The `cudaDeviceSynchronize()` inside SpMV (A6) currently prevents most cross-stream overlap. Removing it is required before a stream-count sweep (1…32 streams) is meaningful.

## 8. Immediate next steps
1. ~~Find a GPU node~~ → Slurm `A4500` partition (same hardware as the paper).
2. Copy the repo to `~/coe509/bicgstab` on the cluster. Write `patches/01-ifndef-variants.patch` and the sbatch scripts (`build.sbatch`, `sanity.sbatch`).
3. Run the N=1M sanity check (all variants) on `jrcai16`. Compare iteration counts against the paper's 172 and times against 4.960 / 0.202 / 0.168 s.
