# Reproduction and Extension Report (Markdown version)

> The formal, typeset version is [`report/reproduction_report.pdf`](report/reproduction_report.pdf). The presentable walkthrough is [`notebook/BiCGStab_Reproduction.ipynb`](notebook/BiCGStab_Reproduction.ipynb). This file carries the same content in plain text. File and job provenance: [`README.md`](README.md).

**Paper:** A. H. Khan, "Intra-GPU Concurrency in BiCGStab Solvers: Leveraging CUDA Streams for Kernel-Level Parallelism," *Computation* 14 (2026) 110.
**Code:** https://github.com/Research-Resources/bicgstab (commit `b3b3d56`), unmodified in `../bicgstab/`.
**Hardware:** KFUPM Slurm node `jrcai16`, identical to the paper's Table 6:
- NVIDIA RTX A4500 (20 GB, sm_86), driver 550.90.07, CUDA 12.4;
- Intel i9-10900X (10C/20T), Ubuntu 22.04, GCC 11.4 (the paper used NVHPC `nvc`).

---

## 1. Summary

| Paper claim | Paper | Ours | Verdict |
|---|---|---|---|
| Iterations 1–16M (Table 7) | 172 / 197 / 223 / 291 / 325 | identical (needs seed 10) | ✅ |
| Iterations fall after 16M (Fig 3) | qualitative | 294 (32M), 318 (64M) | ✅ |
| Sequential CPU time (Table 7) | 4.96–152.9 s | within ±2 % | ✅ |
| Run-to-run variance | ≤ 1 % | CV ≤ 0.55 % | ✅ |
| OpenMP ≈6× at 16 threads (Fig 4) | ≈6× | 5.8–6.3×; peak 6.0–6.6× at 20 threads | ✅ |
| GPU vs 1 CPU thread (abstract, Fig 5) | up to 30–35× | 25–36.5× | ✅ |
| GPU vs best OpenMP (abstract) | up to 5× | 4.0–6.2× | ✅ |
| Fig 9 at 64M (s per iteration) | OMP > 0.3, GPU < 0.06 | 0.330 / 0.053 | ✅ |
| GPU time without streams (Table 7) | 0.202–4.543 s | 4–7 % lower | ⚠️ explained by page migration (§4) |
| **CUDA streams +10–20 % (Table 7, Fig 8)** | 4.0–16.8 % | **−3.2 … +0.7 %** | ❌ |
| Streams gain grows with N (§5.5) | stated | the paper's own Table 7 shows it falling | ❌ |
| Table 8 breakdown | — | SpMV ±15 %; cuBLAS/overall offset explained (§5) | ⚠️ |

**Beyond the paper:**
- **Phase 5:** removing the serialization cuts GPU idle time at 1M from 14.3 % to 3.6 %, but saves only ≤5 % of time.
- **Phase 6:** kernel fusion with an atomic-free SpMV gives **1.43–1.71×** over the paper's GPU solver, with identical results.

## 2. Setup and protocol

- **Single node.** All CPU and GPU runs used `jrcai16` with `--exclusive`. The A4500 partition is heterogeneous (`jrcai15` has an AMD Threadripper), so one accidental `jrcai15` run was excluded.
- **Upstream untouched.** Changes are opt-in patches, and the default build behaves identically to upstream:
  - 01: variant flags;
  - 02: `-DSEED=10`;
  - 03: `SKIP_SEQ=1`;
  - 04: `-DFIX_PREFETCH`.
- **Timing.** GPU: 1 warm-up plus 5 timed runs, using the code's CUDA-event timer. CPU: 5 runs, using the code's `gettimeofday` timer. Sizes are N = 1, 2, 4, 8, 16, 32, 64 million.
- **Tools.** Nsight Systems (traces exported to sqlite and analysed with `scripts/nsys_overlap.py` and `scripts/nvtx_breakdown.py`) and compute-sanitizer.

## 3. Reproduction results

### CPU (5 runs; Table 7 CPU column, Figs 3–4)

| N | Iter | Seq: paper → ours (s) | OMP-16 (s) | OMP speedup |
|---|---|---|---|---|
| 1M | 172 | 4.960 → 4.870 | 0.786 | 6.20× |
| 2M | 197 | 11.585 → 11.433 | 1.917 | 5.97× |
| 4M | 223 | 26.459 → 26.198 | 4.454 | 5.88× |
| 8M | 291 | 68.235 → 68.515 | 11.848 | 5.78× |
| 16M | 325 | 152.892 → 154.427 | 26.630 | 5.80× |
| 32M | 294 | — → 280.345 | 48.521 | 5.78× |
| 64M | 318 | — → 616.995 | 105.052 | 5.87× |

**OpenMP thread sweep (Fig 4):** speedup is sub-linear, plateaus near 6× from 10 to 20 threads, and drops at 32 threads (the node has 20 hardware threads). Most of the gain arrives by 10 threads, one per physical core, which fits a memory-bound kernel.

### GPU (5 runs; Table 7, Figs 5, 8, 9)

| N | Iter | No streams: paper → ours (s) | Streams: paper → ours (s) | Streams gain: paper → ours | GPU vs seq | GPU vs OMP-16 |
|---|---|---|---|---|---|---|
| 1M | 172 | 0.202 → 0.188 | 0.168 → 0.194 | 16.8 % → −3.2 % | 25.2× | 4.0× |
| 2M | 197 | 0.404 → 0.383 | 0.357 → 0.384 | 11.6 % → −0.3 % | 29.8× | 5.0× |
| 4M | 223 | 0.841 → 0.801 | 0.774 → 0.796 | 8.0 % → +0.7 % | 32.9× | 5.6× |
| 8M | 291 | 2.094 → 1.999 | 1.974 → 1.996 | 5.7 % → +0.1 % | 34.3× | 5.9× |
| 16M | 325 | 4.543 → 4.376 | 4.361 → 4.371 | 4.0 % → +0.1 % | 35.3× | 6.1× |
| 32M | 294 | — → 7.856 | — → 7.853 | — → 0.0 % | 35.7× | 6.2× |
| 64M | 318 | — → 16.912 | — → 16.912 | — → 0.0 % | 36.5× | 6.2× |

**SpMV speedup over the sequential CPU (Fig 5):** 28.8× at 1M, rising to about 35× at 16M–64M.

## 4. The CUDA-streams result and the prefetch experiment

**Why streams cannot help in this code.** Nsight traces show that only **1.84 %** (1M) and **0.26 %** (16M) of kernel time overlaps across streams. That is the upper bound on any streams gain. Two things block overlap:
- a `cudaDeviceSynchronize()` after every SpMV launch;
- five `cublasDdot` calls per iteration that return their result to the host and so block it.

Together they serialize each iteration at seven points; only short copy and axpy kernels ever overlap. Two of those overlapping pairs are data races (T8 reads `tmp` while T7 writes it; T16 updates `s` while T14 writes it), but they do not change results in practice.

**Where the paper's 4–17 % comes from.** A, b and x are CUDA managed memory. The published code prefetches them once at start-up, asynchronously and without a sync. Two configurations leave data on the host when the timed GPU solve starts:
- `seq`: the sequential CPU solver is compiled in, runs first, and pulls the data back to the host;
- `nopf`: built without `PREFETCHING`.

Patch 04 (`-DFIX_PREFETCH`) prefetches and synchronizes right before the timer. Results (no-streams GPU time in seconds; def/nopf 5 runs, seq 3 runs):

| N | def orig | seq orig | nopf orig | def fix | seq fix | nopf fix | paper |
|---|---|---|---|---|---|---|---|
| 1M | 0.193 | 0.201 | 0.203 | 0.183 | 0.190 | 0.183 | 0.202 |
| 2M | 0.385 | 0.402 | 0.409 | 0.372 | 0.372 | 0.374 | 0.404 |
| 4M | 0.799 | 0.846 | 0.851 | 0.789 | 0.788 | 0.789 | 0.841 |
| 8M | 1.997 | 2.095 | 2.093 | 1.992 | 1.992 | 1.992 | 2.094 |
| 16M | 4.377 | 4.552 | 4.564 | 4.373 | 4.376 | 4.373 | 4.543 |
| 64M | 16.915 | — | 17.604 | 16.921 | — | 16.921 | — |
| **GPU pages faulted (1M)** | 0 | **491** | **518** | 0 | 0 | 0 | |

- The original `seq` and `nopf` builds page-fault on the GPU and reproduce the paper's no-streams column.
- With the fix, every build has zero faults and the same time.
- The streams gain stays within ±1.5 % in every build. The one exception is a single 3-run 1M point at +3.8 % (about 7 ms), which can be run-to-run noise.

**Conclusion (established):** the paper's streams gain is the page-migration cost in its no-streams measurement, not kernel concurrency.

## 5. Table 8

- **SpMV** matches within about 15 %.
- **cuBLAS and overall** are higher in the paper by a near-constant ~1.1 s. With `CUDA_MODULE_LOADING=EAGER`, `cublasCreate` costs 0.8–1.1 s (12–35 ms when lazy) and the breakdown approaches Table 8. For example, at 1M cuBLAS is 1.183 s against the paper's 1.294 s, and overall is 1.652 s against 1.704 s. So Table 8 most likely counts one-time cuBLAS initialization.
- **Not reproducible:** the 6M row (760–890 iterations) and the 10M row (no convergence within 1000 iterations). The seed-10 matrices are ill-conditioned at those sizes.
- **Instrumentation caveat:** the loop's `break` skips one `nvtxRangePop`, so the "overall" range runs until process exit.

## 6. Where and why the exact results could not be replicated

| Deviation | Cause | Evidence |
|---|---|---|
| GPU iterations with the shipped code (146 vs 172 at 1M) | The GPU program never seeds `rand()`; the paper used seed 10 | Established |
| Streams gain (4–17 % vs ≈0 %) | Page migration in the paper's no-streams runs; stream overlap capped at 1.8 % | Established (§4) |
| No-streams GPU times 4–7 % lower than the paper | Same cause | Established |
| Streams times at 1M/2M (7–13 % lower in the paper) | Partly the unsynchronized start-up prefetch (fix: 0.183/0.372 s); 4–9 % remains | Unexplained |
| Table 8 cuBLAS/overall (≈1.1 s higher in the paper) | One-time cuBLAS initialization counted (eager loading) | Strongly supported |
| Table 8 residual 0.1–0.6 s at 2–4M | Not identified | Unexplained |
| Table 8 rows 6M and 10M | The seed-10 matrices do not converge reliably | Established |
| CPU times ±2 %; OpenMP peak at 20 vs 16 threads | Compiler (GCC vs `nvc`), OpenMP runtime, thread placement | Probable |
| 32M/64M values; Figs 6–7 | Only plots or screenshots published | Not checkable |
| OpenMP solution at 16M varies between runs | Race in the OpenMP SpMV scatter (no atomics) | Established |

**Other code issues:**
- The SpMV accumulates (`y += A·x`) and `v`/`t` are never zeroed, so this is not textbook BiCGStab (but it is consistent across variants).
- The stopping test compares successive ‖x‖, not the residual.
- `check_result` uses an absolute 1e-6 tolerance, so it reports false failures at 16M.
- The shipped Dockerfile installs CUDA 10.1, which cannot compile the code.

## 7. Phase 5: removing the serialization (`src/bicgstab_async.cu`, job 35538)

| Mode | Change | Host waits per iteration |
|---|---|---|
| `nostreams`, `streams` | The paper's solvers, verbatim | 7 |
| `events` | No device sync after SpMV; dependencies and the 3 races handled with events | 5 |
| `async1` | cuBLAS device pointer mode; β/α/ω/err computed on the GPU; convergence checked every K iterations | 1/K |
| `async` | `async1` on 3 streams with an explicit dependency graph | 1/K |

- **Correctness:** iterations and ‖x‖ are identical in every mode, in all 245 runs. compute-sanitizer reports 0 errors.
- **GPU idle time at 1M:** 14.3 % → 10.6 % → 4.3 % → **3.6 %**. Device syncs fell from 351 to 14 and stream syncs from 1728 to 173.
- **Time vs the paper's no-streams solver:** −5.2 % at 1M, −2.1 % at 4M, −0.6 % at 16M, −0.2 % at 64M.
- **Why so little:** kernels were already 87 % of the published solver's time at 1M and 99 % at 16M, so the solver is memory-bound. Three streams beat one stream by only 0.1–1.2 points, and K = 10 is worse than K = 1 because of the iterations run past convergence.

## 8. Phase 6: fusion, atomic-free SpMV, CUDA Graphs (`src/bicgstab_fused.cu`, job 35546)

**Eight kernels per iteration:**

| Kernel | Work |
|---|---|
| F1 | `p = r + β(p − ωv)` |
| F2 | `v += A·p` (gather) + partial `r0·v` |
| R2 | α |
| F3 | `s = r − αv` |
| F4 | `t += A·s` (gather) + partial `t·s`, `t·t` |
| R4 | ω |
| F5 | `x += αp + ωs`, `r = s − ωt` + partial `r0·r`, `x·x` |
| R5 | err, convergence, next ρ and β |

**Design:**
- The gather SpMV adds its 7 terms in the CPU loop's order, without atomics, so it is deterministic and the dot product can be fused into it.
- A device-side `done` flag makes iterations launched past convergence do nothing.
- The iteration counter lives on the device, so K iterations can be captured once as a CUDA Graph.

**Results:**

| N | async | fused | graph K=10 |
|---|---|---|---|
| 1M | 1.07× | **1.67×** | 1.71× |
| 4M | 1.02× | **1.50×** | 1.51× |
| 16M | 1.01× | **1.44×** | 1.44× |
| 64M | 1.00× | **1.43×** | 1.43× |

(speedup over the paper's GPU solver, 5 runs)

- **Correctness:** iterations and ‖x‖ (6 decimals) are identical to the paper at every N for every configuration. compute-sanitizer reports 0 errors, and racecheck reports 0 hazards.
- **Where the saving comes from (16M kernel time):**
  - vector operations: 1.90 s → 1.15 s;
  - reductions: 0.58 s → 0.04 s;
  - SpMV: unchanged at about 1.8 s. Atomics were not the bottleneck; streaming the 7 diagonals is.
- **Bandwidth:** F1 runs at about 585 GB/s, which is 91 % of the 640 GB/s peak.
- **Graphs and streams:** CUDA Graphs add ≤1 %, because GPU idle after fusion is 3 % at 1M and 0.2 % at 16M. Streams add nothing.

## 9. Conclusions

1. **On the paper's own hardware,** everything reproduces except the streams gain, which is explained by managed-memory page migration.
2. **Scheduling is not the bottleneck.** Removing all serialization saves ≤5 %. Reducing memory traffic saves 30–42 %, a 1.43–1.71× speedup, with identical results.
3. **For the proposal's adaptive controller,** on this GPU: fusion should always be on, graphs matter only at small N, and streams never help. The remaining open directions are algorithmic changes (e.g. pipelined BiCGStab that merges reductions) and other GPUs, where bandwidth and launch overhead differ. These are proposed next steps; neither has been run.
