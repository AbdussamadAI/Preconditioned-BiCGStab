# Preconditioner Evaluation Plan — Phase 3 of the COE-509 Term Project

Companion to `REPRODUCTION_PLAN.md` and `Progress_Report/progress_report.tex`.
Working tree: `repro/` (solver: `repro/src/bicgstab_mgpu.cu`). Cluster: `jrcai16`,
2× RTX A4500 (NVLink) + i9-10900X, CUDA 12.4.1, NCCL 2.21.5.

This document decides *what* to measure, *how* to measure it, and *what to do when
the answers are unfavourable*, before any code is written. It covers the remaining
objective of the proposal (preconditioning, proposal phase 3 / report Table I) and
the combined evaluation that follows it (phases 6 repeat + 7).

---

## 1. Why this phase needs a plan

Everything so far measured one thing: the *same* algorithm (unpreconditioned
BiCGStab, paper's variant) under different *launch* strategies. Preconditioning
changes the algorithm, and it changes three things at once:

1. **The iteration count** $k$ — usually down.
2. **The cost per iteration** $t_{\text{iter}}$ — always up (two $M^{-1}$ applications).
3. **The kernel structure** — which is what CUDA Graphs and the WHILE graph capture.

Time-to-solution is $T = T_{\text{setup}} + k \cdot t_{\text{iter}}$. A preconditioner
"wins" only if the drop in $k$ outweighs the rise in $t_{\text{iter}}$ and the setup
cost. The progress report already established that the solver is **memory-bandwidth
bound** and that graphs save a **fixed** 11–17 µs per iteration. Both facts make the
outcome of this phase genuinely non-obvious, which is why the measurement protocol
matters more than the implementation.

There is a second, sharper problem. On the paper's matrix the unpreconditioned
solver already converges in 172–325 iterations and is nowhere near breakdown. Any
preconditioner that costs extra work per iteration will *lose* there, and a study
run only on that matrix can only conclude "preconditioning is unnecessary" — a
true but weak result. The proposal already anticipated this: *"the unpreconditioned
solver barely converges, or fails to converge, for some random test matrices of
6–10 million unknowns. This is a direct argument for preconditioning."* Section 6
turns that into a second, harder problem set, so H1 can be tested where
preconditioning has something to do.

---

## 2. Locked context (do not re-litigate)

| Item | Value | Source |
|---|---|---|
| Solver | `repro/src/bicgstab_mgpu.cu`, 8 kernels: `k_p`, `k_spmv`, `k_reduce`, `k_s`, `k_spmv`, `k_reduce`, `k_xr`, `k_reduce`/`k_apply`, `k_apply` (per iteration) | `progress_report.tex` §III-C |
| Vectors held | `x, r, rh, pe, se, v, t` (`pe`=$p$, `se`=$s$, `rh`=$\hat r_0$) | `k_init` |
| Scalars | all device-resident in `Sc` (`rho, alpha, omega, beta, xn, k, done, fixed, maxit`) | `Sc` struct |
| Sizes | $N = 1, 2, 4, 8, 16, 32, 64$ million | paper's Table 7 |
| Repetitions | 1 warm-up + 5 timed (3 at 64M), report **median** | §III-A |
| Communication | `--comm p2p` (WHILE-compatible) primary, `nccl` secondary | §III-C |
| Timing switches | `--fixed F`, `--nohalo`, `--noar` | existing |
| Determinism claim | bit-identical iterates across modes for a given GPU count | must be preserved |

**Regression gate:** with `--prec none`, the modified solver must reproduce the
existing `code/data/p7/*.csv` values bit-for-bit. Nothing else in this plan is
allowed to change the unpreconditioned code path.

---

## 3. Algorithmic decisions

These are the choices that everything downstream depends on. Each is decided here
with a rationale; if a later result forces a change, it is recorded in §11, not
silently absorbed.

### D1 — Right preconditioning, with $\hat p$ and $\hat s$ stored

Use Algorithm 1 of the report (right-preconditioned form). The eight-kernel
iteration becomes **ten kernels**:

| # | Kernel | Work | New? |
|---|---|---|---|
| 1 | `k_p` | $p \gets r + \beta(p - \omega v)$ | — |
| 2 | `k_mp` | $\hat p \gets M^{-1} p$ | **yes** |
| 3 | `k_spmv` | $v \mathrel{+}= A\hat p$ (+ partials of $\hat r_0, v$) | uses $\hat p$ |
| 4 | `k_reduce` | $\alpha = \rho/(\hat r_0, v)$ | — |
| 5 | `k_s` | $s \gets r - \alpha v$ | — |
| 6 | `k_ms` | $\hat s \gets M^{-1} s$ | **yes** |
| 7 | `k_spmv` | $t \mathrel{+}= A\hat s$ (+ partials of $t,s$ and $t,t$) | uses $\hat s$ |
| 8 | `k_reduce` | $\omega = (t,s)/(t,t)$ | — |
| 9 | `k_xr` | $x \mathrel{+}= \alpha\hat p + \omega\hat s$; $r \gets s - \omega t$ (+ partials) | uses $\hat p,\hat s$ |
| 10 | `k_reduce` | stopping test, $\rho$, $\beta$ | — |

The $p$-recurrence must use the **unpreconditioned** $p$, so $p$ and $\hat p$ are
distinct vectors and both must be held. New device vectors: `ph`, `sh`
($+2N$ doubles). At $N=64$M with one GPU this is $+1$ GB — verify against the
A4500's 20 GB budget *before* the 64M runs (currently $A$ + 7 vectors + overhead;
the check is a 5-minute `--n 64000000 --gpus 1 --modes while:1 --reps 1` dry run).

For **Jacobi only**, `k_mp`/`k_ms` can be fused into `k_p`/`k_s` (each writes both
$p$ and $\hat p = D^{-1}p$). Keep the fused and unfused forms behind one flag and
measure both: the unfused form is the honest "extra kernel" cost, the fused form is
the best achievable Jacobi. This is itself a data point for H2 (a two-kernel
preconditioner vs a zero-kernel one).

### D2 — The accumulating SpMV is a problem for this phase

The paper's code does $v \mathrel{+}= A\hat p$ rather than $v = A\hat p$; that quirk
is what produces the paper's iteration counts (172, 197, …). With it, the identity
$r_i = s - \omega t$ no longer equals the true residual $b - Ax_i$, so neither the
iteration count nor the residual means what a reader will assume.

**Decision:** implement a `--accumulate` / `--noaccumulate` switch.

- `--accumulate` (default): current behaviour, kept so all phase-7 results remain
  comparable and reproducible.
- `--noaccumulate`: standard BiCGStab SpMV. **All preconditioning results are
  reported in this mode**, because a preconditioning study that cannot state its
  residual is not publishable. The accumulating variant is run as a cross-check at
  $N=1$M and 4M only.

Report this as a deviation from the paper in §VII of the final paper, in the same
list as the seed and streams findings. It is a *result*, not a footnote: the
paper's iteration counts are an artefact of a non-standard SpMV.

### D3 — Two stopping rules, always both

| Rule | Definition | Why keep it |
|---|---|---|
| **P** (paper) | $\bigl|\|x_k\|-\|x_{k-1}\|\bigr| < 10^{-6}$, max 1000 | comparability with every table produced so far |
| **R** (residual) | $\|b-Ax\|_2/\|b\|_2 < 10^{-6}$ | scientific validity |

With `--noaccumulate` and right preconditioning, $r$ **is** the true residual, so
rule R is available on-device at no extra cost (`k_xr` already forms the partials of
$(r,r)$). Expose `relres` as a CSV column in every row. Also record the residual
actually reached when rule P fires — this is the number that will show whether the
paper's stopping test is meaningful.

Every table in the final paper reports $k$ under **both** rules. A preconditioner
that "reduces iterations" under P but not under R is a stopping-rule artefact and
must be labelled as such.

### D4 — Determinism must survive the preconditioner

Every preconditioner apply uses fixed launch geometry and fixed summation order
(same rule as the existing reductions). Acceptance: for a fixed preconditioner and
GPU count, `--modes host,stream:1,graph:10,while:10` produce bit-identical $x$.
Any preconditioner that cannot meet this is flagged `nondeterministic` in the
results and excluded from the WHILE-graph claims.

### D5 — WHILE-graph compatibility is a measured property, not an assumption

A preconditioner runs inside the whole-solve graph only if every operation it needs
is capturable with no host decisions. Record for each preconditioner × mode:

| Status | Meaning |
|---|---|
| `while-ok` | runs inside the WHILE graph |
| `graph-ok` | capturable in `graph:K`, not inside WHILE |
| `host-only` | must be launched from the host |

Expected: Jacobi, block-Jacobi, fixed-degree polynomial, ISAI = `while-ok`.
cuSPARSE `csrilu0` + triangular solve = likely `graph-ok` only (library handles and
analysis passes are usually not capturable; NCCL already fails this way inside
WHILE). **Verify empirically** — if ILU(0) turns out to be `while-ok`, that is a
positive finding in its own right.

---

## 4. Preconditioner candidates

H1 names three classes of "fully parallel" preconditioner — **Jacobi, polynomial,
approximate-inverse** — against **ILU(0)** as the strong-but-sequential comparator.
Priority follows that structure; anything below P1 is optional.

| Pri | Preconditioner | $M^{-1}$ apply | Kernels | Multi-GPU | Expected status | Role |
|---|---|---|---|---|---|---|
| P0 | **Jacobi** (diagonal) | one elementwise scale | 0 fused / 2 unfused | no extra comm | `while-ok` | cheapest possible $M$; floor of the cost model |
| P0 | **Block-Jacobi** (one block per GPU) | triangular solve on the local diagonal block | several | no extra comm | `while-ok` if written in-house | the *natural* multi-GPU preconditioner |
| P0 | **Polynomial** (Neumann + Chebyshev, $d = 2, 4, 8$) | $d$ SpMVs + axpys | $d$–$2d$ | $d$ halo exchanges, no extra all-reduce | `while-ok` | the "fully parallel" workhorse for H1 |
| P0 | **ILU(0)** (cuSPARSE, per GPU block) | 2 sparse triangular solves | many small | no extra comm | `graph-ok`? | the H1 comparator; also the "many short kernels" case for H2 |
| P1 | **ISAI** (incomplete sparse approximate inverse) | 1–2 SpMVs with explicit $M^{-1}$ | 1–2 | one halo exchange per apply | `while-ok` | the "approximate inverse" leg of H1 |
| P2 | **ParILU + $m$ Jacobi sweeps** ($m = 2, 4$) | $m$ SpMV-like sweeps | $m$ | no extra comm | `while-ok` | only if time permits after P1 |

AmgX is **out of scope** (setup cost and coarse-level latency would dominate; the
proposal listed it as a reference point only).

### 4.1 Notes that change how each one must be measured

**Jacobi.** Zero algorithmic interest, maximum diagnostic value. It bounds how much
a "free" preconditioner can help on this matrix and calibrates the fused-vs-unfused
kernel question. If Jacobi already cuts $k$ by 30 %, the matrix is more
diagonally dominant than assumed and H1 will be easy. If it cuts $k$ by 2 %, the
paper's matrix is the wrong place to look for iteration reductions.

**Block-Jacobi.** *Caution:* for the paper's hepta-diagonal $A$, the diagonal block
is itself banded of bandwidth 7, so an exact block solve is a **sequential
recurrence** — the same objection that applies to ILU(0). Implement it two ways and
measure both:
- **BJ-exact**: banded triangular solve on the block (sequential; expect `graph-ok`).
- **BJ-sweep**: $m$ Jacobi/Neumann sweeps on the block (fully parallel, `while-ok`).

This is not scope creep: it is the cleanest possible test of H1's core claim, at
fixed matrix and fixed block size, changing *only* the parallelism of the solve.

**Polynomial.** $M^{-1} = q_d(A)$ with $q_d$ from a Neumann series
$M = I - (I - A)$ or a Chebyshev iteration on a spectral-interval estimate.
The interval estimate must come from a short Lanczos/Gershgorin run in setup and be
recorded (it is part of the setup cost). Degree $d \in \{2,4,8\}$.
**Fusion opportunity:** $\hat p = q_d(A)p$ followed by $v = A\hat p$ is
$v = A\,q_d(A)\,p$; the Krylov vectors $Ap, A^2p, \dots$ are shared, so the apply
plus its SpMV is $d+1$ SpMVs total rather than $d+1$ separate ones with extra
round-trips through $\hat p$. Implement the fused Horner form and report it as the
polynomial's real cost.

**ILU(0).** Two facts dominate and must be stated up front in the final paper:

1. **On the paper's matrix ILU(0) is exact.** $A$ is banded with bandwidth 7 and
   ILU(0) admits no fill beyond $A$'s pattern; the exact LU factors of a banded
   matrix have the same bandwidth. So ILU(0) $\Rightarrow M = A$, and
   right-preconditioned BiCGStab converges in **one iteration**. This is a
   degenerate but extremely useful case: it gives ILU(0) the best possible $k$, so
   if it still loses on time-to-solution, H1 is supported *decisively*. Treat the
   1-GPU full-$A$ ILU(0) run as an upper-bound sanity check, not as the headline.
2. **The practical ILU(0) is the block version** (each GPU factors only its own
   diagonal block), where $M = \mathrm{blockdiag} \ne A$ and $k$ is genuinely
   reduced but not trivial. This is the multi-GPU configuration and the one that
   goes in the main table.

Apply cost is expected to be brutal: a bandwidth-7 triangular solve level-schedules
into $\sim N/7$ levels. If cuSPARSE cannot complete a solve at large $N$ in
reasonable wall-clock time, **do not drop it** — microbenchmark the apply
(`--prec-apply-only`) at the sizes that do complete and extrapolate $t_{\text{apply}}$
linearly in $N$, marking extrapolated rows clearly. "ILU(0) is not viable at this
$N$" is a legitimate and quotable outcome of H1.

**ISAI.** Builds explicit sparse approximations of $L^{-1}, U^{-1}$ (or $A^{-1}$)
in setup; the apply is an SpMV, hence `while-ok`. Setup is expensive (small dense
solves per row) but one-time. This is the third leg of H1 and should be done before
ParILU.

**ParILU.** Chow–Patel asynchronous sweeps to build $L,U$, then $m$ Jacobi sweeps
per apply. Fully parallel, fixed kernel count, `while-ok`. P2.

---

## 5. Cost model and the break-even rule

The solver is memory-bandwidth bound (progress report §III-B: vector kernels at
~91 % of peak). Approximate bytes moved per unpreconditioned iteration at one GPU
($N$ doubles, hepta-diagonal $A$ in the current layout):

| Kernel | Bytes (≈) | Share |
|---|---|---|
| `k_p` | $32N$ | 12 % |
| `k_spmv` ×2 | $2 \times 74N = 148N$ | 55 % |
| `k_s` | $24N$ | 9 % |
| `k_xr` | $64N$ | 24 % |
| reductions | $\ll N$ | – |
| **total** | $\approx 268N$ | 100 % |

So $t_{\text{iter}} \approx \dfrac{268N\ \text{bytes}}{B_{\text{eff}}}$ with
$B_{\text{eff}} \approx 475$ GB/s at $N=1$M (563 µs measured). Any added work
scales with added bytes.

**Relative per-iteration cost of one preconditioner:**

| Preconditioner | Added bytes | $\Delta t_{\text{iter}}$ | Needs $k$ to drop by |
|---|---|---|---|
| Jacobi (fused) | $+32N$ | $+12\,\%$ | $>11\,\%$ |
| Jacobi (unfused) | $+48N$ | $+18\,\%$ | $>15\,\%$ |
| Block-Jacobi ($m$ sweeps) | $+m \cdot 24N$ | $+9m\,\%$ | $>8m\,\%$ |
| Polynomial $d$ (fused Horner) | $+(d\!+\!1)\cdot 74N$ | $+28(d\!+\!1)\,\%$ | $d\!=\!2$: $>84\,\%$; $d\!=\!4$: $>140\,\%$; $d\!=\!8$: $>250\,\%$ |
| ISAI | $+2\cdot 34N$ | $+25\,\%$ | $>20\,\%$ |
| ILU(0) apply | measured (likely $\gg 100\,\%$) | measured | measured |

**Break-even rule (use this in every table):**

$$k_{\text{prec}} \;<\; k_0 \cdot \frac{t_{\text{iter},0}}{t_{\text{iter},\text{prec}}} \;-\; \frac{T_{\text{setup}}}{t_{\text{iter},\text{prec}}}$$

Report, for every preconditioner and $N$:
`k_0`, `k_prec`, `t_iter_0`, `t_iter_prec`, `T_setup`, `T = T_setup + k·t_iter`,
and a boolean **`wins`** column. The paper's H1 table is exactly this, sorted.

Two reporting scenarios, both required:
- **one-shot** — $T_{\text{setup}}$ counted in full (a single solve).
- **amortized** — $T_{\text{setup}}$ divided over 100 solves with the same $A$
  (the realistic simulation case). State both; do not pick the flattering one.

The polynomial rows in the table above predict that $d \ge 4$ cannot win unless
$k$ drops by more than 2.4×. **That prediction is the point of the cost model** —
if the measurements contradict it, the cost model is wrong and the paper must say
so rather than quietly revising the expectation.

---

## 6. Problem sets

### Set A — the paper's matrix (comparability)

Random hepta-diagonal, offsets $-3\ldots+3$, `srand(10)`, $N = 1\ldots 64$M,
$x_0 = 0$, $b$ as in the paper. Everything in `progress_report.tex` uses this.
Set A is where every new code path is validated against the existing CSVs.

Expected outcome: **small or no iteration reduction.** That is a result, and it is
reported as such ("preconditioning is unnecessary on this problem"), but it cannot
be the only result.

### Set B — harder non-symmetric problems (where H1 is actually tested)

Two generators, both producing non-symmetric $A$ with real fill-in under LU, so
that ILU(0) is a genuine approximation and not an exact solve:

1. **2D convection–diffusion**, 5-point upwind/skew stencil on a $k \times k$ grid
   ($N = k^2$, so $k = 1024, 2048, \dots$). Grid Péclet number as a difficulty knob:
   $Pe \in \{1, 10, 100\}$. High $Pe$ = advection-dominated = ill-conditioned and
   non-symmetric.
2. **Random banded, weakly/non diagonally dominant** — same generator family as
   Set A but with off-diagonal scales raised until the unpreconditioned solver
   stagnates. Cheap to build, stays in the existing code's comfort zone, but
   ILU(0) is again exact here (bandwidth 7), so use it only for Jacobi/polynomial
   and label it clearly.

**Set B1 (convection–diffusion) is the primary evidence for H1.** Set B2 is a
cheap secondary check. If time is short, do Set B1 at $N \approx 1, 4, 16$M and
one $Pe$, not all combinations.

Also record, for every matrix: whether the unpreconditioned solver converged under
rule R, and the residual it reached. The proposal's motivating observation
("barely converges or fails to converge on some random matrices of 6–10M") must be
reproduced *as a table*, not asserted in prose.

---

## 7. Metrics and how each is measured

| Metric | Definition | How |
|---|---|---|
| $k_P$ | iterations under rule P | existing `k` column |
| $k_R$ | iterations under rule R | new; device-side $\|r\|/\|b\|$ |
| `relres` | $\|b-Ax\|_2/\|b\|_2$ at exit | new CSV column; host-side check in `--verify` as well |
| $T_{\text{setup}}$ | factorization / polynomial coefficient / ISAI build | timed once before the warm-up, reported separately |
| $t_{\text{iter}}$ | median time / iterations executed | existing |
| $t_{\text{apply}}$ | cost of the two $M^{-1}$ applications alone | `--prec-apply-only` microbenchmark at `--fixed 200` |
| $t_{\text{base}}$ | $t_{\text{iter}} - t_{\text{apply}}$ | derived; must match the `--prec none` value within noise |
| $T_{\text{solve}}$ | $T_{\text{setup}} + k \cdot t_{\text{iter}}$ | derived, both scenarios (one-shot / amortized) |
| graph gain | $t_{\text{iter}}(\texttt{stream:1}) - t_{\text{iter}}(\texttt{graph:10})$ | existing |
| comm split | halo vs all-reduce | existing `--nohalo` / `--noar` |
| memory | peak device allocation | `cudaMemGetInfo` before/after setup |
| status | `while-ok` / `graph-ok` / `host-only` | capture attempt per mode |
| robustness | converged? under which rule? | `converged` column |

**Ablations to keep and extend.** The `--fixed F` + `--nohalo`/`--noar` pattern
that produced the phase-7 communication split generalises cleanly:

- `--fixed 200 --prec X --prec-apply-only` → pure apply cost.
- `--fixed 200 --prec X --nohalo/--noar` → communication share with a
  preconditioner that needs extra halo exchanges (polynomial, ISAI).
- `--fixed 200 --prec none` vs `--fixed 200 --prec X` → base vs preconditioned
  $t_{\text{iter}}$ with the iteration count removed from the comparison.

**Nsight Systems** on: (a) best preconditioned `while:10` at $N=1$M and 16M, 1 and
2 GPUs; (b) ILU(0) `graph:10` — this is the H2 "many short kernels" case; (c) the
unpreconditioned baseline for comparison. NVTX ranges around setup, each apply, and
each solve (the existing `nvtx_breakdown.py` script is reused).

---

## 8. Experimental matrix

The full Cartesian product is too large; the table below is the **required** set,
marked `●`. Everything else is optional (`○`).

| Axis | Values |
|---|---|
| Matrix | Set A: paper matrix `●`; Set B1: conv-diff $Pe{=}10$ `●`; Set B1 $Pe{=}1,100$ `○`; Set B2 `○` |
| $N$ | 1M, 4M, 16M `●`; 2M, 8M, 32M, 64M `○` (64M only if memory allows) |
| Preconditioner | none `●`, jacobi `●`, bjacobi-sweep `●`, poly-2 `●`, poly-4 `●`, poly-8 `○`, ilu0-block `●`, isai `○`, parilu `○` |
| GPUs | 1 `●`, 2 `●` |
| Mode | `stream:1` `●`, `graph:10` `●`, `while:10` `●`, `host` `○` |
| Comm | `p2p` `●`, `nccl` `○` (2 GPUs only) |
| Rule | report both `●` (single run, both recorded) |

Rough count at the `●` level: 3 matrices × 3 sizes × 7 preconditioners × 2 GPU
counts × 3 modes ≈ 380 configurations × 6 solves. At ~1–35 s per solve this is
**3–6 hours of exclusive-node wall-clock**, plus the microbenchmarks and Nsight
traces. Budget one `phase8.sbatch` job of ~6 h and one of ~2 h for profiling —
same pattern as `phase7.sbatch` (job 42313).

Order of runs (matters for debugging, not for statistics):

1. Set A, $N=1$M, 1 GPU, `--prec none` → regression gate against `data/p7/e1_1gpu.csv`.
2. Set A, $N=1$M, 1 GPU, jacobi + poly-2, `stream:1` only → cost model sanity.
3. Same, all modes → determinism gate (D4) and WHILE-capture gate (D5).
4. Set A, all `●` sizes, 1 GPU.
5. Set A, 2 GPUs, `p2p`.
6. Set B1, repeat 2–5 at $N=1$M and 4M first, then the rest.
7. ILU(0) at the smallest sizes first; expand only if wall-clock permits.
8. Nsight traces last.

---

## 9. Hypothesis test protocol

**H1 — fully parallel preconditioners beat ILU(0) in time-to-solution.**

*Test:* for each (matrix, $N$, GPU count), compare the minimum
$T_{\text{solve}}$ over {jacobi, bjacobi-sweep, poly-2/4/8, isai} against
ILU(0)-block. Declare H1 supported at a configuration if the parallel winner is
faster *and* the comparison is at equal accuracy (both reached `relres` below the
same threshold). Report the crossover $N$ and the margin.

*Must state in the paper:* on Set A with 1 GPU and full-$A$ ILU(0), $k = 1$ by
construction (§4.1) — that configuration tests the cost model, not H1. H1 is
decided on Set B1 and on block-ILU(0).

*Failure mode:* if no preconditioner reduces $k$ enough on any matrix to beat
`none`, H1 is **vacuous**, not refuted — say so, and reframe the contribution
around H2 plus the reproduction findings. Gate G1 below covers this.

**H2 — graph benefit grows as work per GPU shrinks, and is significant for
preconditioners with many short kernels.**

*Test:* (a) graph gain vs $N$ and GPU count, unchanged from phase 7 but now
repeated per preconditioner; (b) graph gain for ILU(0)/ISAI-style many-kernel
applies vs Jacobi's near-zero-kernel apply, at fixed $N$ and GPU count.
Prediction from the cost model: the *relative* gain rises as $t_{\text{iter}}$
shrinks, and ILU(0) inside `graph:10` should show a much larger relative gain
than Jacobi, because its iteration is a long chain of short kernels.

**H3 — already decided (not supported on Set A).** Re-run the halo/all-reduce
split for the polynomial and ISAI applies, which need extra halo exchanges
($d$ per iteration). If the extra halo exchanges move the balance, that is an
interesting refinement of the H3 result and belongs in the same section.

**Supporting questions (i)–(v) from the proposal** map to: (i) §5 break-even table;
(ii) §8 modes; (iii) §8 GPU counts + comm split; (iv) P2P-in-WHILE vs NCCL-in-graph
(already answered in phase 7; re-state with preconditioners); (v) §7 correctness
columns.

---

## 10. Implementation plan

All work in `repro/src/bicgstab_mgpu.cu` and `repro/scripts/`. Do **not** edit
`bicgstab/` (upstream) or `Progress_Report/code/` (frozen snapshot).

### Task 1 — Residual and rule R (small, do first)
- Add `relres` to the CSV header and rows.
- Device-side $\|r\|_2/\|b\|_2$ in `k_xr`/`k_reduce` partials; host-side
  recomputation stays in `--verify` as an independent check.
- Acceptance: `--prec none` rows gain columns but change no existing values.

### Task 2 — `--accumulate` / `--noaccumulate`
- Switch `k_spmv` between $y \mathrel{+}= Ax$ and $y = Ax$.
- Acceptance: `--accumulate` reproduces phase 7 CSVs exactly; `--noaccumulate`
  converges to the same $x$ as a host-side reference BiCGStab to $10^{-10}$.

### Task 3 — Right-preconditioned skeleton
- Add vectors `ph`, `sh`; split `k_p` → `k_p` + `k_mp`, `k_s` → `k_s` + `k_ms`;
  change `k_xr` and `k_spmv` to consume `ph`/`sh`.
- New flag `--prec {none,jacobi,bjacobi,polyD,ilu0,isai,parilu}`; `--prec none`
  takes the old 8-kernel path (do not run the extra kernels "disabled" — keep
  the fast path intact).
- Acceptance: `--prec none --accumulate` = bit-identical to phase 7.

### Task 4 — Jacobi (fused and unfused)
- `diag(A)` extracted once at setup into a device vector.
- Acceptance: iterates match a reference; fused ≤ unfused time; both `while-ok`.

### Task 5 — Polynomial
- Setup: spectral-interval estimate (Lanczos 20 steps or Gershgorin), Neumann and
  Chebyshev coefficients for $d \in \{2,4,8\}$.
- Apply: fused Horner, $d+1$ SpMVs producing $\hat p$ and $v$ together.
- Acceptance: $\|I - A\,q_d(A)\|$ behaviour matches the theory at $N=1$M;
  `while-ok`; measured $\Delta t_{\text{iter}}$ within 15 % of the §5 model.

### Task 6 — Block-Jacobi (both variants)
- Extract the local diagonal block (it is banded, bandwidth 7) at setup.
- `BJ-sweep`: $m$ Neumann/Jacobi sweeps. `BJ-exact`: banded triangular solve.
- Acceptance: `BJ-sweep` `while-ok`; `BJ-exact` status recorded honestly.

### Task 7 — ILU(0) (cuSPARSE, per GPU block)
- `cusparseSpSV` / `csrilu0` on the local block; wrap apply in `k_mp`/`k_ms`
  as library calls outside the kernel stream if needed.
- Record `while-ok` / `graph-ok` from an actual capture attempt.
- Acceptance: if $M = A$ (1 GPU, full $A$, Set A), $k = 1$ — this is a hard
  correctness check on the whole implementation. If $k \ne 1$, the preconditioner
  is wrong.

### Task 8 — ISAI (P1) and ParILU (P2)
- Only after Task 7 is measured. ISAI before ParILU (it completes H1's three legs).

### Task 9 — Experiment harness
- `repro/scripts/phase8.sbatch`: the §8 `●` matrix, CSV output compatible with
  `plot_p7.py` conventions.
- `repro/scripts/phase8_prec.sbatch`: microbenchmarks (`--prec-apply-only`,
  `--fixed` ablations) and Nsight traces.
- `repro/scripts/plot_p8.py`: the tables and figures of §12.
- Acceptance: one job reproduces every table in §12 with no manual steps.

---

## 11. Risks and decision gates

| # | Trigger | Action |
|---|---|---|
| **G0** | `--prec none` path drifts from phase-7 CSVs | stop; the regression gate failed; nothing else ships |
| **G1** | No preconditioner cuts $k$ by ≥ 20 % on *any* matrix | Reframe: the contribution is the reproduction + graphs + multi-GPU + a *negative* preconditioning result with a cost model that explains it. Set B stays, but the paper's claim becomes "preconditioning does not pay on this class of problems at these sizes", which is defensible and quotable. Do **not** invent a matrix where preconditioning wins. |
| **G2** | ILU(0) cannot run at useful $N$ (too slow / OOM / not capturable) | Microbenchmark `t_apply` where it runs, extrapolate linearly in $N$, mark extrapolated rows. Report `host-only` / `graph-ok` status. "Not viable" is a finding. |
| **G3** | `--noaccumulate` + preconditioning behaves oddly (non-convergence, $\omega \to 0$) | Keep `--accumulate` as the primary for that configuration, report both, and say plainly that the paper's variant is non-standard. Do not silently switch. |
| **G4** | Polynomial $d \ge 4$ costs more than the cost model predicts | Re-check the fused Horner implementation before revising the model. If the model is wrong, say so in §VII — that is an honest and useful correction. |
| **G5** | Memory pressure at 64M with `ph`/`sh` | Drop 64M for preconditioned runs (keep it for `--prec none`), or use 2 GPUs where each holds half. Record the reason in the final paper. |
| **G6** | ISAI/ParILU not finished by end of week 13 | Ship H1 with Jacobi / block-Jacobi / polynomial / ILU(0) and state that the approximate-inverse leg of H1 is untested. Do not fake it with polynomial and call it ISAI. |
| **G7** | Set B1 generator produces a matrix the solver cannot solve at all | Reduce $Pe$ or $N$ until it is solvable by *some* preconditioner; a matrix no method solves is not evidence for anything. |

**Standing rule:** a negative result is reported as measured, with the cost model
that predicted (or failed to predict) it. No matrix, size or flag is dropped
because it is unflattering.

---

## 12. Deliverables for the final paper

**Tables**

| ID | Content |
|---|---|
| T-1 | Setup cost and memory per preconditioner vs $N$ (Set A and B1) |
| T-2 | $k_P$ and $k_R$ per preconditioner vs $N$, both rules side by side |
| T-3 | $t_{\text{iter}}$ split: base / apply / communication per preconditioner |
| T-4 | **Time-to-solution** (one-shot and amortized) + `wins` column — the H1 table |
| T-5 | 2-GPU scaling per preconditioner: speedup, efficiency, halo vs all-reduce |
| T-6 | Mode comparison per preconditioner (`stream:1` / `graph:10` / `while:10`) — the H2 table |
| T-7 | Status matrix (`while-ok` / `graph-ok` / `host-only`) and convergence/robustness |
| T-8 | Set B difficulty table: does the unpreconditioned solver converge? at what residual? |

**Figures**

| ID | Content |
|---|---|
| F-1 | Stacked time-to-solution (setup + $k \cdot t_{\text{iter}}$) per preconditioner, grouped by $N$ |
| F-2 | $k$ vs $t_{\text{iter}}$ scatter with iso-time contours — shows *why* each preconditioner wins or loses |
| F-3 | Nsight timeline: preconditioned `while:10` vs `--prec none` at $N=1$M |
| F-4 | Graph gain vs preconditioner kernel count (H2) |
| F-5 | Break-even surface: $k_{\text{prec}}/k_0$ needed vs $t_{\text{apply}}/t_{\text{iter},0}$ |

**Paper sections it feeds:** §V (preconditioning) is new; §VI (results) absorbs
T-4/T-5/T-6; §VII (deviations) gains D2 (accumulating SpMV), the ILU(0)-is-exact
observation, and any gate that fired.

---

## 13. Schedule (weeks 12–16)

Aligned with `progress_report.tex` Table IV, expanded into tasks.

| Week | Deliverable | Tasks | Exit criterion |
|---|---|---|---|
| **12** | Right-preconditioned iteration working; Jacobi and block-Jacobi measured on Set A | 1, 2, 3, 4, 6 | G0 regression gate green; T-1/T-2 rows for `none`, `jacobi`, `bjacobi` at $N=1$M |
| **13** | Polynomial and ILU(0) implemented and measured; Set B1 generator done | 5, 7, (8) | T-2/T-3 rows for `poly2/4`, `ilu0` at $N=1$M and 4M; ILU(0) $k=1$ check passes |
| **14** | Full `●` sweep on 1 and 2 GPUs in all modes; Nsight | 9 | `phase8.sbatch` green; T-4/T-5/T-6 complete |
| **15** | Analysis, gates adjudicated, paper draft | — | Every gate in §11 has a written disposition; F-1…F-5 rendered |
| **16** | Final paper and presentation | — | Submitted |

Buffer: week 13 is the risky one (ILU(0) + Set B1). If it overruns, ISAI moves to
week 14 and the `●` sweep drops to $N = 1$M and 4M only.

---

## 14. Open questions (resolve before week 13 ends)

1. **Set B1 grid size vs. existing hepta-diagonal storage.** The current SpMV
   layout is tuned for a 7-point band; a 2D 5-point stencil needs a CSR or ELL
   path. Decide: reuse the band code with an off-diagonal map, or add a second
   SpMV kernel. This is the single largest unknown in the schedule.
2. **Does `--verify` (host-side residual) survive at $N=64$M?** It gathers $x$ to
   the host and recomputes $b-Ax$; if that is too slow it becomes 1-GPU-only.
3. **Should the paper's rule P be retired in the final paper's headline table?**
   My recommendation: lead with rule R, put rule P in a comparability appendix.
   This is a presentation decision for week 15, but the data must support either.
4. **Is one node / two GPUs enough for the multi-GPU preconditioner story?**
   Block-Jacobi's value is exactly that it adds no communication — with only two
   GPUs that claim is weakly supported. If a 4-GPU allocation appears, run T-5 at
   4 GPUs; if not, state the limit explicitly (already the plan in the progress
   report's deviations).

---

## Appendix A — quick reference: flags this phase adds

```
--prec {none,jacobi,bjacobi,bjacobi-exact,poly2,poly4,poly8,ilu0,isai,parilu}
--prec-apply-only          microbenchmark the two M^{-1} applications
--accumulate | --noaccumulate     SpMV form (default: --accumulate)
--tol 1e-6                 rule R tolerance (rule P stays hard-coded at 1e-6)
--sweeps m                 Jacobi/ParILU sweeps inside block-Jacobi / ParILU
```

Existing flags (`--modes`, `--gpus`, `--comm`, `--reps`, `--warm`, `--fixed`,
`--nohalo`, `--noar`, `--noverify`, `--maxit`, `--tag`) are unchanged.

## Appendix B — one-paragraph summary for the final paper's §VI

> We evaluated four families of GPU preconditioners for right-preconditioned
> BiCGStab — Jacobi, block-Jacobi, polynomial, and ILU(0) — inside a solver that
> runs as a single CUDA Graph per GPU. Time-to-solution is decided by a
> bandwidth cost model: a preconditioner must reduce the iteration count by more
> than the fraction of bytes it adds. On the motivating paper's matrix we find
> [RESULT]; on harder convection–diffusion problems we find [RESULT]. ILU(0) is
> exact on the banded test matrix and therefore converges in one iteration, yet
> [RESULT]. Graph capture of the preconditioner apply [RESULT].
