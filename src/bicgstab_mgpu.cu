// bicgstab_mgpu.cu — Phase 7: the paper's BiCGStab with CUDA Graph execution modes and multi-GPU execution
// (row blocks, halo exchange, all-reduce), one host thread per GPU.
//
// Problem: exactly the paper's (Khan 2026) system — hepta-diagonal A (offsets -3..+3) and b generated with
// srand(10) and rand() in the same order as the paper's code, x0 = 0, r_hat = r0 = b. Stopping rule as in the
// paper: | ||x_k|| - ||x_{k-1}|| | < 1e-6, at most 1000 iterations; the reported iteration count is the paper's
// (0-based index of the converging iteration).
//
// Usage:
//   ./bicgstab_mgpu --n 1000000 --gpus 2 --comm p2p --modes host,stream:1,stream:10,graph:1,graph:10,while:1
//                   [--reps 5] [--warm 1] [--maxit 1000] [--fixed 0] [--nohalo] [--noar] [--noverify] [--tag T]
//                   [--accumulate | --noaccumulate]
//   --comm p2p    : device-initiated communication over NVLink/PCIe peer access. Halo values are stored
//                   straight into the neighbour's ghost cells by the kernel that computes them, and the
//                   all-reduce is done inside the reduction kernel (each GPU writes its partial into every
//                   peer's slot, then sums the P slots in rank order). No extra kernels, no host involvement.
//          nccl   : NCCL send/recv for halos and ncclAllReduce for the global sums (extra launches).
//   --modes       : comma list of MODE:K
//          host   : kernels launched one by one; host synchronises after each of the 3 reductions per
//                   iteration (the host-scalar structure of the paper's code)
//          stream:K : kernels launched one by one, scalars stay on the device; host checks convergence
//                   every K iterations (1 sync per K iterations)
//          graph:K  : K iterations captured once as a CUDA Graph; one graph launch + sync per K iterations
//          while:K  : the whole solve is ONE graph launch: a WHILE conditional node repeats a body of K
//                   iterations until the device sets the condition to 0 (no host involvement)
//   --fixed F     : run exactly F iterations (no convergence test) — used for the communication breakdown
//                   (--nohalo / --noar make the result wrong on purpose)
//   --accumulate  : DEFAULT, the paper's SpMV, which ADDS into its output (v <- v + A p, t <- t + A s; v and t
//                   are never reset). This is what produces the paper's iteration counts (172, 197, 223, ...
//                   at 1M, 2M, 4M, ...), but it is not standard BiCGStab: because v and t carry history from
//                   earlier iterations, the stored r is NOT b - A x, and the device residual below is then the
//                   residual of that non-standard recursion rather than the true one.
//   --noaccumulate: standard SpMV (v <- A p, t <- A s). One iteration is then exactly the M=I case of
//                   Algorithm 1 (right-preconditioned BiCGStab), so r = s - omega t IS b - A x and
//                   ||r||/||b|| is the true relative residual, available on the device for free.
//
// As in the paper's code, the SpMV adds into its output (v <- v + A p, t <- t + A s); this is what produces
// the paper's iteration counts (172, 197, 223, ... at 1M, 2M, 4M, ...).
// Per iteration, 8 kernels:  P: p = r + beta(p - omega v) [+halo send]
//                            V: v += A p, partial (rh,v) [halo wait]        RA: alpha = rho/(rh,v)
//                            S: s = r - alpha v [+halo send]
//                            T: t += A s, partials (t,s),(t,t) [halo wait]  RO: omega = (t,s)/(t,t)
//                            X: x += alpha p + omega s; r = s - omega t; partials (rh,r),(r,r),(x,x)
//                            RC: ||x|| stopping test, rho, beta [WHILE condition]
// All reductions are deterministic (fixed launch geometry, fixed summation order), so every execution mode
// produces bit-identical iterates for a given GPU count. Iterations past convergence (K > 1) are no-ops.
// After each mode the host gathers x and reports ||x|| and the true relative residual ||b - A x||/||b||.
//
// Two residuals are reported per row:
//   relres_rec  ||r||_2/||b||_2 of the recursion, from the (r,r) and (b,b) partials the iteration already
//               computes — no extra kernel, present in every row even with --noverify. Exact under
//               --noaccumulate; only an internal quantity under --accumulate.
//   relres_true ||b - A x||_2/||b||_2, recomputed on the host from the gathered x (--verify, default on).
// Under --noaccumulate the two columns must agree to round-off; a visible gap means the solver is running
// the paper's non-standard SpMV (or something is wrong).
//
// Phase 8 — right preconditioning (Algorithm 1 of the report; PRECONDITIONER_EVALUATION_PLAN.md):
//   --prec none      : DEFAULT, the 8-kernel iteration above, unchanged (regression gate against phase 7)
//          jacobi    : M = diag(A); the scaling is fused into the p and s kernels (no extra kernels)
//          jacobi-nf : the same M applied by separate kernels (the "extra kernel" cost of a Jacobi apply)
//          bjs:m     : block-Jacobi sweeps: M^-1 = sum_{j=0..m} (I - D^-1 A_loc)^j D^-1 on this GPU's diagonal
//                      block A_loc (no communication inside the apply); m+1 kernels per apply
//          poly:d    : the same Neumann polynomial of degree d on the global A (one halo exchange per term)
//          isai      : incomplete sparse approximate inverse of the ILU(0) factors of A_loc, M^-1 = M_U M_L
//                      (pattern of U and L), multiplied out to one 7-diagonal matrix: the apply is one local SpMV
//          ilu0      : ILU(0) of A_loc. A is banded (offsets -3..+3), so ILU(0) has no dropped fill: L U = A_loc
//                      exactly (1 GPU: M = A; 2 GPUs: block-Jacobi with exact block solves). The triangular
//                      solves are 3-term linear recurrences, solved in parallel by chunks: every chunk's 3x3
//                      transfer map is precomputed at setup, so an apply is particular solutions per chunk,
//                      a scan of chunk start states, and a final pass (3 kernels per triangular solve)
//          ilu0-seq  : the same factors, each triangular solve run by one GPU thread (the sequential baseline)
//   Per preconditioned iteration: P (p only) | apply p->ph | V: v = A ph | RA | S (s only) | apply s->sh |
//   T: t = A sh, (t,s), (t,t) | RO | X: x += alpha ph + omega sh, r = s - omega t | RC. Every apply kernel is
//   a plain kernel launch with fixed geometry, so all of them are capturable in graph:K and in the WHILE graph.
//   --stop P|R     : stopping rule. P (default) = the paper's | ||x_k|| - ||x_{k-1}|| | < 1e-6. R = relative
//                    residual of the recursion ||r||/||b|| < --tol (default 1e-6); with --noaccumulate this is the
//                    true residual. Both are monitored in every run: kP / kR are the first iterations at which
//                    each rule holds (-1 = never during the run), whichever rule stops the solve.
//   --apply-only   : with --fixed F: each iteration only applies M^-1 twice (to r) — the pure apply cost
//   --chunk L      : ilu0 chunk length (default: nloc/16384, at least 16)
//
// Output (CSV, one row per repetition), see HEADER below.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <string>
#include <chrono>
#include <omp.h>
#include <cuda_runtime.h>
#include <nvToolsExt.h>
#ifdef USE_NCCL
#include <nccl.h>
#endif

#define TPB 256
#define RTPB 256
#define MAXP 8
typedef unsigned long long ULL;

static void cudaCheck(cudaError_t e, const char *f, int line) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA failure %s:%d: %s\n", f, line, cudaGetErrorString(e)); exit(1); }
}
#define CK(x) cudaCheck((x), __FILE__, __LINE__)
#ifdef USE_NCCL
#define NK(x) do { ncclResult_t r_ = (x); if (r_ != ncclSuccess) { fprintf(stderr, "NCCL failure %s:%d: %s\n", __FILE__, __LINE__, ncclGetErrorString(r_)); exit(1); } } while (0)
#endif

// ---------------------------------------------------------------- problem definition (the paper's)
#define SEED 10
#define TOL_X 1e-6
struct Problem {
    long N;
    int off[7];         // diagonal offsets -3..+3
    long H;             // halo width = 3
};
static double *g_Ap, *g_b;   // the paper's arrays: A_hepta[i*7+j] (column i, row i+3-j) and b

// the paper's data generation (bicgstab_clean.cu / bicgstab_fused.cu init()), unchanged
static void paper_init(long n) {
    g_Ap = (double *) calloc((size_t) n * 7, sizeof(double));
    g_b = (double *) malloc((size_t) n * sizeof(double));
    srand(SEED);
    for (long i = 0; i < n; i++) g_b[i] = rand() / (double) RAND_MAX;
    for (long i = 0; i < n; i++)
        for (int j = 0; j < 7; j++) {
            long hi = i + 3 - j;
            if (hi < 0 || hi >= n) continue;
            g_Ap[i * 7 + j] = rand() / (double) RAND_MAX;
        }
}
// coefficient of row g on diagonal d (column g + d - 3), 0 outside the matrix
static inline double coef(long g, int d, long n) {
    long col = g + d - 3;
    return (col < 0 || col >= n) ? 0.0 : g_Ap[col * 7 + d];
}

// ---------------------------------------------------------------- device state
struct Sc {
    double rho, alpha, omega, beta, bb, rr, xn;
    int k, nit, done, fixed, maxit, acc;   // k: paper's iteration count; nit: iterations executed;
                                           // acc: 1 = paper's accumulating SpMV, 0 = standard SpMV
    ULL rseq, xc;       // monotonically increasing all-reduce / halo-exchange counters (never reset)
    int stop, kP, kR;   // stop: 0 = rule P, 1 = rule R; kP/kR: first iteration at which each rule held (-1: never)
    double tol2;        // rule R: (r,r) <= tol^2 (b,b)
};

struct Halo {           // device-initiated halo exchange (p2p)
    int on;
    double *dL, *dR;    // neighbour ghost regions to write (left neighbour's right ghost, right's left ghost)
    ULL *sigL, *sigR;   // neighbour flags to bump after writing
    ULL *myL, *myR;     // my flags (written by neighbours)
    unsigned *cnt;      // last-block counter
};
struct AR {             // all-reduce configuration
    int mode;           // 0: local only (P=1 or --noar), 1: p2p all-reduce in kernel, 2: write red[] for NCCL
    int P, rank;
    double *val[MAXP];  // each rank's slot array: [2 parity][MAXP src][4]
    ULL *seq[MAXP];     //                          [2 parity][MAXP src]
    double *red;        // NCCL staging buffer (4 doubles)
};
struct Off { int o[7]; };

__device__ __forceinline__ double warp_sum(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
// deterministic block reduction of NV values; result valid in thread 0
template <int NV> __device__ __forceinline__ void block_sum(double (&v)[NV]) {
    __shared__ double sh[NV][32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int j = 0; j < NV; j++) { double s = warp_sum(v[j]); if (lane == 0) sh[j][w] = s; }
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int j = 0; j < NV; j++) { double s = lane < nw ? sh[j][lane] : 0.0; v[j] = warp_sum(s); }
    }
    __syncthreads();
}
template <int NV> __device__ __forceinline__ void write_part(double (&v)[NV], double *part, int nb) {
    block_sum<NV>(v);
    if (threadIdx.x == 0)
#pragma unroll
        for (int j = 0; j < NV; j++) part[j * nb + blockIdx.x] = v[j];
}

__device__ __forceinline__ ULL vload(const ULL *p) { return *(volatile const ULL *) p; }

// halo: the thread owning row i also stores it into the neighbour's ghost cells;
// the last block to finish bumps the neighbours' flags (after a system-wide fence).
__device__ __forceinline__ void halo_store(const Halo &h, long i, long nloc, long H, double val, double *dL, double *dR) {
    if (dL && i < H) dL[i] = val;
    if (dR && i >= nloc - H) dR[i - (nloc - H)] = val;
}
__device__ __forceinline__ void halo_signal(Sc *c, const Halo &h) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned old = atomicInc(h.cnt, gridDim.x - 1);
        if (old == gridDim.x - 1) {           // last block: all halo stores of this kernel are fenced
            __threadfence_system();
            ULL x = c->xc + 1;
            c->xc = x;
            if (h.sigL) *(volatile ULL *) h.sigL = x;
            if (h.sigR) *(volatile ULL *) h.sigR = x;
        }
    }
}
__device__ __forceinline__ void halo_wait(const Sc *c, const Halo &h) {
    if (threadIdx.x == 0) {
        ULL x = c->xc;
        if (h.myL) while (vload(h.myL) < x) { }
        if (h.myR) while (vload(h.myR) < x) { }
        __threadfence_system();
    }
    __syncthreads();
}

// ---------------------------------------------------------------- iteration kernels (grid-stride, fixed geometry)
__global__ void k_init(double *x, double *r, double *rh, double *pe, double *se, double *v, double *t, const double *b,
                       double *part, long nloc, long H) {
    double v1[1] = {0.0};
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double bi = b[i];
        x[i] = 0.0; r[i] = bi; rh[i] = bi; v[i] = 0.0; t[i] = 0.0; pe[H + i] = 0.0; se[H + i] = 0.0;
        v1[0] += bi * bi;
    }
    write_part<1>(v1, part, gridDim.x);
}

__global__ void k_p(const Sc *c, double *pe, const double *r, const double *v, long nloc, long H, Halo h) {
    if (c->done) return;
    double beta = c->beta, omega = c->omega;
    double *dL = h.on ? h.dL : nullptr, *dR = h.on ? h.dR : nullptr;
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double pi = fma(beta, fma(-omega, v[i], pe[H + i]), r[i]);
        pe[H + i] = pi;
        halo_store(h, i, nloc, H, pi, dL, dR);
    }
    if (h.on) halo_signal((Sc *) c, h);
}

// y = A*xe (xe ghosted). NV=1: partial (rh,y). NV=2: partials (y,dt),(y,y) — dt is xe's owned part (t,s)
// without preconditioning and s (not s_hat = M^-1 s) with it.
// c->acc selects the paper's accumulating SpMV (y <- y + A x) or the standard one (y <- A x).
template <int NV>
__global__ void k_spmv(const Sc *c, const double *A, const double *xe, double *y, const double *rh, const double *dt,
                       double *part, long nloc, long H, Off off, Halo h) {
    if (c->done) return;
    if (h.on) halo_wait(c, h);
    int add_out = c->acc;
    double acc[NV];
#pragma unroll
    for (int j = 0; j < NV; j++) acc[j] = 0.0;
    const double *xo = xe + H;
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        // --accumulate: the paper's SpMV ADDS A*x to its output (v += A p, t += A s; v and t are never reset),
        // with the 7 terms added in the paper's (CPU loop) order and without FMA contraction, as in
        // bicgstab_fused.cu. --noaccumulate: yi starts at 0 and y holds the standard A*x. The partials below
        // always use the stored y, so they are (rh,v), (t,s) and (t,t) of whatever v/t actually are.
        double yi = add_out ? y[i] : 0.0;
#pragma unroll
        for (int d = 0; d < 7; d++) yi = __dadd_rn(yi, __dmul_rn(A[d * nloc + i], xo[i + off.o[d]]));
        y[i] = yi;
        if (NV == 1) acc[0] += rh[i] * yi;
        else { acc[0] += yi * dt[i]; acc[NV - 1] += yi * yi; }
    }
    write_part<NV>(acc, part, gridDim.x);
}

__global__ void k_s(const Sc *c, double *se, const double *r, const double *v, long nloc, long H, Halo h) {
    if (c->done) return;
    double alpha = c->alpha;
    double *dL = h.on ? h.dL : nullptr, *dR = h.on ? h.dR : nullptr;
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double si = fma(-alpha, v[i], r[i]);
        se[H + i] = si;
        halo_store(h, i, nloc, H, si, dL, dR);
    }
    if (h.on) halo_signal((Sc *) c, h);
}

__global__ void k_xr(const Sc *c, double *x, double *r, const double *pe, const double *se, const double *t,
                     const double *rh, double *part, long nloc, long H) {
    if (c->done) return;
    double alpha = c->alpha, omega = c->omega;
    double a[3] = {0.0, 0.0, 0.0};
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double si = se[H + i];
        double xi = fma(omega, si, fma(alpha, pe[H + i], x[i]));
        x[i] = xi;
        double ri = fma(-omega, t[i], si);
        r[i] = ri;
        a[0] += rh[i] * ri;
        a[1] += ri * ri;
        a[2] += xi * xi;
    }
    write_part<3>(a, part, gridDim.x);
}

// ---------------------------------------------------------------- preconditioned iteration (phase 8)
// With M != I the SpMV is applied to ph = M^-1 p and sh = M^-1 s, so p and s need no halo; the kernel that
// produces ph / sh sends their halo instead. Fused Jacobi (dinv != nullptr) also writes ph = D^-1 p here.
__global__ void k_p_pc(const Sc *c, double *pe, const double *r, const double *v, const double *dinv, double *ph,
                       long nloc, long H, Halo h) {
    if (c->done) return;
    double beta = c->beta, omega = c->omega;
    double *dL = h.on ? h.dL : nullptr, *dR = h.on ? h.dR : nullptr;
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double pi = fma(beta, fma(-omega, v[i], pe[H + i]), r[i]);
        pe[H + i] = pi;
        if (dinv) { double q = dinv[i] * pi; ph[H + i] = q; halo_store(h, i, nloc, H, q, dL, dR); }
    }
    if (dinv && h.on) halo_signal((Sc *) c, h);
}

__global__ void k_s_pc(const Sc *c, double *se, const double *r, const double *v, const double *dinv, double *sh,
                       long nloc, long H, Halo h) {
    if (c->done) return;
    double alpha = c->alpha;
    double *dL = h.on ? h.dL : nullptr, *dR = h.on ? h.dR : nullptr;
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double si = fma(-alpha, v[i], r[i]);
        se[H + i] = si;
        if (dinv) { double q = dinv[i] * si; sh[H + i] = q; halo_store(h, i, nloc, H, q, dL, dR); }
    }
    if (dinv && h.on) halo_signal((Sc *) c, h);
}

// x += alpha ph + omega sh; r = s - omega t; partials (rh,r),(r,r),(x,x)   (all owned pointers)
__global__ void k_xr_pc(const Sc *c, double *x, double *r, const double *ph, const double *sh, const double *s,
                        const double *t, const double *rh, double *part, long nloc) {
    if (c->done) return;
    double alpha = c->alpha, omega = c->omega;
    double a[3] = {0.0, 0.0, 0.0};
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double xi = fma(omega, sh[i], fma(alpha, ph[i], x[i]));
        x[i] = xi;
        double ri = fma(-omega, t[i], s[i]);
        r[i] = ri;
        a[0] += rh[i] * ri;
        a[1] += ri * ri;
        a[2] += xi * xi;
    }
    write_part<3>(a, part, gridDim.x);
}

// ---------------------------------------------------------------- M^-1 applies. z: owned input; ye: ghosted output
__global__ void k_scale(const Sc *c, const double *dinv, const double *z, double *ye, long nloc, long H, Halo h) {
    if (c->done) return;
    double *dL = h.on ? h.dL : nullptr, *dR = h.on ? h.dR : nullptr;
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double q = dinv[i] * z[i];
        ye[H + i] = q;
        halo_store(h, i, nloc, H, q, dL, dR);
    }
    if (h.on) halo_signal((Sc *) c, h);
}

// one Neumann / Jacobi sweep  yo = yi + D^-1 (z - A yi)  (first sweep: yo = D^-1 z).
// local = 1: A restricted to this GPU's diagonal block (block-Jacobi, no communication); local = 0: global A,
// yi's ghost cells come from the neighbours (hw: wait for them). hs: send yo's halo.
__global__ void k_sweep(const Sc *c, const double *A, const double *dinv, const double *z, const double *yie,
                        double *yoe, long nloc, long H, Off off, int first, int local, Halo hw, Halo hs) {
    if (c->done) return;
    if (hw.on) halo_wait(c, hw);
    double *dL = hs.on ? hs.dL : nullptr, *dR = hs.on ? hs.dR : nullptr;
    const double *yi = yie + H;
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double q;
        if (first) q = dinv[i] * z[i];
        else {
            double ax = 0.0;
#pragma unroll
            for (int d = 0; d < 7; d++) {
                long j = i + off.o[d];
                if (local && (j < 0 || j >= nloc)) continue;
                ax = fma(A[d * nloc + i], yi[j], ax);
            }
            q = fma(dinv[i], z[i] - ax, yi[i]);
        }
        yoe[H + i] = q;
        halo_store(hs, i, nloc, H, q, dL, dR);
    }
    if (hs.on) halo_signal((Sc *) c, hs);
}

// ISAI apply: ye = G z with G = M_U M_L stored by diagonal, restricted to this GPU's block
__global__ void k_band7(const Sc *c, const double *G, const double *z, double *ye, long nloc, long H, Off off, Halo h) {
    if (c->done) return;
    double *dL = h.on ? h.dL : nullptr, *dR = h.on ? h.dR : nullptr;
    for (long i = (long) blockIdx.x * TPB + threadIdx.x; i < nloc; i += (long) gridDim.x * TPB) {
        double q = 0.0;
#pragma unroll
        for (int d = 0; d < 7; d++) {
            long j = i + off.o[d];
            if (j < 0 || j >= nloc) continue;
            q = fma(G[d * nloc + i], z[j], q);
        }
        ye[H + i] = q;
        halo_store(h, i, nloc, H, q, dL, dR);
    }
    if (h.on) halo_signal((Sc *) c, h);
}

// ILU(0) triangular solves as the linear recurrence  o_i = sc_i in_i - a1_i o_{i-1} - a2_i o_{i-2} - a3_i o_{i-3}
// (o_{<0} = 0) in "recurrence order" i = 0..n-1, rc[4i..4i+3] = {sc, a1, a2, a3}.
//   forward  (L, unit lower):  vector index i,       sc = 1,        a_d = L(i, i-d)
//   backward (U):              vector index n-1-i,   sc = 1/U(j,j), a_d = U(j, j+d)/U(j,j)   (j = n-1-i)
// The state before row i is (o_{i-1}, o_{i-2}, o_{i-3}); its critical path is one FMA per row.
__device__ __forceinline__ void rec_step(const double *rc, long i, double in, double &s0, double &s1, double &s2) {
    double2 q0 = *(const double2 *) (rc + 4 * i), q1 = *(const double2 *) (rc + 4 * i + 2);
    double t = fma(-q1.y, s2, fma(-q1.x, s1, q0.x * in));
    double o = fma(-q0.y, s0, t);
    s2 = s1; s1 = s0; s0 = o;
}
// x <- M x + f for a 3x3 map M (row-major) and offset f
__device__ __forceinline__ void amap(const double *M, const double *f, double &x0, double &x1, double &x2) {
    double y0 = fma(M[2], x2, fma(M[1], x1, fma(M[0], x0, f[0])));
    double y1 = fma(M[5], x2, fma(M[4], x1, fma(M[3], x0, f[1])));
    double y2 = fma(M[8], x2, fma(M[7], x1, fma(M[6], x0, f[2])));
    x0 = y0; x1 = y1; x2 = y2;
}

// sequential baseline: one thread runs the whole recurrence (launch <<<1, 1>>>)
__global__ void k_tr_seq(const Sc *c, const double *rc, const double *in, double *out, long n, int rev, long H, Halo h) {
    if (c->done) return;
    double *dL = h.on ? h.dL : nullptr, *dR = h.on ? h.dR : nullptr;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (long i = 0; i < n; i++) {
        long vi = rev ? n - 1 - i : i;
        rec_step(rc, i, in[vi], s0, s1, s2);
        out[vi] = s0;
        halo_store(h, vi, n, H, s0, dL, dR);
    }
    if (h.on) halo_signal((Sc *) c, h);
}

// chunked parallel solve, step 1: each chunk's end state starting from a zero state (the particular solution)
__global__ void k_tr_part(const Sc *c, const double *rc, const double *in, long n, int rev, long Lc, int nch, double *phi) {
    if (c->done) return;
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= nch) return;
    long a = (long) ch * Lc, e = a + Lc < n ? a + Lc : n;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (long i = a; i < e; i++) rec_step(rc, i, in[rev ? n - 1 - i : i], s0, s1, s2);
    phi[3 * ch] = s0; phi[3 * ch + 1] = s1; phi[3 * ch + 2] = s2;
}

// step 2 (one block of SCAN_T threads): start state of every chunk. Chunk ch maps its start state s to
// Phi_ch s + phi_ch; Phi (per chunk) and Psi (product over a group of Gp chunks) depend only on the matrix and
// are precomputed at setup. Thread g folds its group's offsets, thread 0 scans the ngr groups in order, and
// every thread then rolls its group's chunk start states forward. Fixed order -> deterministic.
#define SCAN_T 256
__global__ void k_tr_scan(const Sc *c, const double *Phi, const double *Psi, const double *phi, double *st,
                          int nch, int Gp, int ngr) {
    if (c->done) return;
    __shared__ double F[3 * SCAN_T], S[3 * SCAN_T];
    int g = threadIdx.x;
    long a = (long) g * Gp, e = a + Gp < nch ? a + Gp : nch;
    double x0 = 0.0, x1 = 0.0, x2 = 0.0;
    if (g < ngr) for (long ch = a; ch < e; ch++) amap(Phi + 9 * ch, phi + 3 * ch, x0, x1, x2);
    F[3 * g] = x0; F[3 * g + 1] = x1; F[3 * g + 2] = x2;
    __syncthreads();
    if (g == 0) {
        double y0 = 0.0, y1 = 0.0, y2 = 0.0;
        for (int q = 0; q < ngr; q++) {
            S[3 * q] = y0; S[3 * q + 1] = y1; S[3 * q + 2] = y2;
            amap(Psi + 9 * q, F + 3 * q, y0, y1, y2);
        }
    }
    __syncthreads();
    if (g < ngr) {
        x0 = S[3 * g]; x1 = S[3 * g + 1]; x2 = S[3 * g + 2];
        for (long ch = a; ch < e; ch++) {
            st[3 * ch] = x0; st[3 * ch + 1] = x1; st[3 * ch + 2] = x2;
            amap(Phi + 9 * ch, phi + 3 * ch, x0, x1, x2);
        }
    }
}

// step 3: rerun every chunk from its true start state and write the solution (+ halo of the final output)
__global__ void k_tr_fin(const Sc *c, const double *rc, const double *in, double *out, long n, int rev, long Lc,
                         int nch, const double *st, long H, Halo h) {
    if (c->done) return;
    double *dL = h.on ? h.dL : nullptr, *dR = h.on ? h.dR : nullptr;
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch < nch) {
        long a = (long) ch * Lc, e = a + Lc < n ? a + Lc : n;
        double s0 = st[3 * ch], s1 = st[3 * ch + 1], s2 = st[3 * ch + 2];
        for (long i = a; i < e; i++) {
            long vi = rev ? n - 1 - i : i;
            rec_step(rc, i, in[vi], s0, s1, s2);
            out[vi] = s0;
            halo_store(h, vi, n, H, s0, dL, dR);
        }
    }
    if (h.on) halo_signal((Sc *) c, h);       // reached by every thread (contains __syncthreads)
}

// ---------------------------------------------------------------- reductions + scalar updates (one block)
enum { R_INIT = 0, R_ALPHA = 1, R_OMEGA = 2, R_CONV = 3 };

__device__ void apply(Sc *c, int which, const double *s, cudaGraphConditionalHandle hc) {
    switch (which) {
        case R_INIT:                                         // paper: rho_prev = alpha = omega = 1, ||x_{-1}|| = 0
            c->bb = s[0]; c->rr = s[0]; c->rho = s[0];
            c->alpha = 1.0; c->omega = 1.0; c->beta = 0.0; c->xn = 0.0;
            c->k = 0; c->nit = 0; c->done = (s[0] == 0.0);
            c->kP = -1; c->kR = -1;
            break;
        case R_ALPHA:
            if (s[0] == 0.0) { c->done = 2; break; }           // breakdown
            c->alpha = c->rho / s[0];
            break;
        case R_OMEGA:
            c->omega = (s[1] != 0.0) ? s[0] / s[1] : 0.0;
            break;
        case R_CONV: {                                       // s = {(rh,r), (r,r), (x,x)}
            c->rr = s[1];
            c->nit += 1;
            double rho_new = s[0], xn = sqrt(s[2]);
            bool cP = fabs(xn - c->xn) < TOL_X;                  // rule P: the paper's
            bool cR = s[1] <= c->tol2 * c->bb;                   // rule R: ||r||/||b|| < tol
            if (cP && c->kP < 0) c->kP = c->k;
            if (cR && c->kR < 0) c->kR = c->k;
            bool conv = !c->fixed && (c->stop ? cR : cP);
            c->xn = xn;
            if (conv) c->done = 1;                           // k stays = index of the converging iteration
            else {
                c->k += 1;
                if (c->fixed) { if (c->k >= c->fixed) c->done = 1; }
                else if (c->k >= c->maxit) c->done = 1;
                else if (rho_new == 0.0 || c->omega == 0.0) c->done = 2;   // breakdown
            }
            if (!c->done) { c->beta = (rho_new / c->rho) * (c->alpha / c->omega); c->rho = rho_new; }
            if (hc) cudaGraphSetConditional(hc, c->done ? 0 : 1);
            break;
        }
    }
}

template <int NV>
__global__ void k_reduce(Sc *c, int which, const double *part, int nb, AR ar, cudaGraphConditionalHandle hc) {
    if (which != R_INIT && c->done) { if (hc && threadIdx.x == 0) cudaGraphSetConditional(hc, 0); return; }
    double v[NV];
#pragma unroll
    for (int j = 0; j < NV; j++) {
        double s = 0.0;
        for (int i = threadIdx.x; i < nb; i += RTPB) s += part[j * nb + i];
        v[j] = s;
    }
    block_sum<NV>(v);
    if (threadIdx.x != 0) return;
    double tot[4] = {0, 0, 0, 0};
    if (ar.mode == 0) {
        for (int j = 0; j < NV; j++) tot[j] = v[j];
    } else if (ar.mode == 2) {                       // stage for NCCL; scalars applied by k_apply
        for (int j = 0; j < NV; j++) ar.red[j] = v[j];
        return;
    } else {                                         // p2p all-reduce: write my partial into every rank's slot
        ULL sq = c->rseq + 1;
        c->rseq = sq;
        int par = (int) (sq & 1);
        for (int q = 0; q < ar.P; q++) {
            double *dst = ar.val[q] + ((size_t) par * MAXP + ar.rank) * 4;
            for (int j = 0; j < NV; j++) dst[j] = v[j];
        }
        __threadfence_system();
        for (int q = 0; q < ar.P; q++) *(volatile ULL *) (ar.seq[q] + par * MAXP + ar.rank) = sq;
        const ULL *myseq = ar.seq[ar.rank];
        const volatile double *myval = ar.val[ar.rank];
        for (int q = 0; q < ar.P; q++) while (vload(myseq + par * MAXP + q) < sq) { }
        __threadfence_system();
        for (int q = 0; q < ar.P; q++)               // same order on every rank -> identical scalars everywhere
            for (int j = 0; j < NV; j++) tot[j] += myval[((size_t) par * MAXP + q) * 4 + j];
    }
    apply(c, which, tot, hc);
}

__global__ void k_apply(Sc *c, int which, const double *red, cudaGraphConditionalHandle hc) {   // NCCL stage 2
    if (which != R_INIT && c->done) { if (hc) cudaGraphSetConditional(hc, 0); return; }
    double tot[4] = {red[0], red[1], red[2], red[3]};
    apply(c, which, tot, hc);
}

// ---------------------------------------------------------------- per-GPU context
struct Opt {
    std::string comm = "p2p", modes = "stream:1";
    long n = 1000000;
    int gpus = 1, reps = 5, maxit = 1000, fixed = 0, warm = 1, verify = 1, accumulate = 1;
    bool nohalo = false, noar = false;
    std::string tag = "";
    std::string prec = "none";
    int stop = 0;                        // 0 = rule P (paper), 1 = rule R (residual)
    double tol = 1e-6;
    int apply_only = 0;
    long chunk = 0;                      // ilu0 chunk length (0 = automatic)
};

enum { PC_NONE, PC_JAC, PC_JACNF, PC_BJS, PC_POLY, PC_ISAI, PC_ILU, PC_ILUSEQ };
struct PcSpec { int kind = PC_NONE; int deg = 0; };
static PcSpec g_pc;

struct Ctx {
    int rank, P, nb;
    long lo, nloc, H;
    cudaStream_t st, cs;                 // main stream, NCCL halo side stream
    cudaEvent_t ev0, ev1;
    double *A, *b, *x, *r, *rh, *pe, *se, *v, *t, *part, *red;
    double *slotval; ULL *slotseq;       // my all-reduce slots
    ULL *flags;                          // [0] from left neighbour, [1] from right neighbour
    unsigned *cnt;
    Sc *c, *hc;
    Halo hp, hs, hwait, hnone;
    AR ar;
    Off off;
    // phase 8 preconditioner state (all nullptr / 0 with --prec none)
    double *ph, *sh, *w;                 // ghosted: M^-1 p, M^-1 s, apply work vector
    double *dinv, *G;                    // D^-1 (jacobi, bjs, poly); ISAI matrix by diagonal (isai)
    double *rc[2], *Phi[2], *Psi[2];     // ilu0: recurrence coefficients, chunk / group maps (fwd, bwd)
    double *phi, *stt;                   // ilu0: per-apply chunk particular states, chunk start states
    long Lc; int nch, Gp, ngr;           // ilu0 chunking
    Halo hph, hsh, hw;                   // halo sends of ph, sh, w
    double pc_bytes;                     // device memory owned by the preconditioner
#ifdef USE_NCCL
    ncclComm_t nc;
#endif
    long launches, syncs;
};

static Problem g_pb;
static Opt g_opt;
static Ctx g_ctx[MAXP];
static bool g_nccl = false;

static void enqueue_reduce(Ctx &C, int which, int nv, cudaGraphConditionalHandle hc) {
    // partials for NV values live at part[j*nb + blk]
    bool staged = (C.ar.mode == 2);                 // NCCL: reduce -> ncclAllReduce -> apply
    cudaGraphConditionalHandle h1 = staged ? 0 : hc;
    switch (nv) {
        case 1: k_reduce<1><<<1, RTPB, 0, C.st>>>(C.c, which, C.part, C.nb, C.ar, h1); break;
        case 2: k_reduce<2><<<1, RTPB, 0, C.st>>>(C.c, which, C.part, C.nb, C.ar, h1); break;
        default: k_reduce<3><<<1, RTPB, 0, C.st>>>(C.c, which, C.part, C.nb, C.ar, h1); break;
    }
    C.launches++;
#ifdef USE_NCCL
    if (staged) {
        NK(ncclAllReduce(C.red, C.red, nv, ncclDouble, ncclSum, C.nc, C.st)); C.launches++;
        k_apply<<<1, 1, 0, C.st>>>(C.c, which, C.red, hc); C.launches++;
    }
#endif
}

#ifdef USE_NCCL
static void nccl_halo(Ctx &C, double *ve) {          // exchange H boundary values with both neighbours
    if (g_opt.nohalo) return;
    CK(cudaEventRecord(C.ev0, C.st));
    CK(cudaStreamWaitEvent(C.cs, C.ev0, 0));
    NK(ncclGroupStart());
    if (C.rank > 0) {
        NK(ncclSend(ve + C.H, C.H, ncclDouble, C.rank - 1, C.nc, C.cs));
        NK(ncclRecv(ve, C.H, ncclDouble, C.rank - 1, C.nc, C.cs));
    }
    if (C.rank < C.P - 1) {
        NK(ncclSend(ve + C.nloc, C.H, ncclDouble, C.rank + 1, C.nc, C.cs));
        NK(ncclRecv(ve + C.H + C.nloc, C.H, ncclDouble, C.rank + 1, C.nc, C.cs));
    }
    NK(ncclGroupEnd());
    CK(cudaEventRecord(C.ev1, C.cs));
    CK(cudaStreamWaitEvent(C.st, C.ev1, 0));
    C.launches++;
}
#endif

static void nccl_halo_if(Ctx &C, double *ve) {
#ifdef USE_NCCL
    if (g_nccl && C.P > 1) nccl_halo(C, ve);
#endif
}

static void host_sync(Ctx &C) {
    CK(cudaMemcpyAsync(C.hc, C.c, sizeof(Sc), cudaMemcpyDeviceToHost, C.st));
    CK(cudaStreamSynchronize(C.st));
    C.syncs++;
}

// ytilde = M^-1 z (z: owned input, dst: ghosted output whose halo is sent through hdst)
static void enqueue_apply(Ctx &C, const double *z, double *dst, const Halo &hdst) {
    int nb = C.nb;
    long n = C.nloc, H = C.H;
    switch (g_pc.kind) {
        case PC_JAC: case PC_JACNF:
            k_scale<<<nb, TPB, 0, C.st>>>(C.c, C.dinv, z, dst, n, H, hdst); C.launches++;
            nccl_halo_if(C, dst);
            break;
        case PC_BJS: case PC_POLY: {
            int m = g_pc.deg, local = g_pc.kind == PC_BJS;
            for (int j = 0; j <= m; j++) {               // y_j alternates between w and dst; y_m lands in dst
                bool todst = (m - j) % 2 == 0, last = j == m;
                double *out = todst ? dst : C.w, *in = todst ? C.w : dst;
                Halo hs = (local && !last) ? C.hnone : (todst ? hdst : C.hw);
                Halo hw = (local || j == 0) ? C.hnone : C.hwait;
                k_sweep<<<nb, TPB, 0, C.st>>>(C.c, C.A, C.dinv, z, in, out, n, H, C.off, j == 0, local, hw, hs);
                C.launches++;
                if (!local || last) nccl_halo_if(C, out);
            }
            break;
        }
        case PC_ISAI:
            k_band7<<<nb, TPB, 0, C.st>>>(C.c, C.G, z, dst, n, H, C.off, hdst); C.launches++;
            nccl_halo_if(C, dst);
            break;
        case PC_ILUSEQ:
            k_tr_seq<<<1, 1, 0, C.st>>>(C.c, C.rc[0], z, C.w + H, n, 0, H, C.hnone); C.launches++;
            k_tr_seq<<<1, 1, 0, C.st>>>(C.c, C.rc[1], C.w + H, dst + H, n, 1, H, hdst); C.launches++;
            nccl_halo_if(C, dst);
            break;
        case PC_ILU: {
            int tb = 128, gb = (C.nch + tb - 1) / tb;
            for (int k = 0; k < 2; k++) {                // k = 0: L (z -> w), k = 1: U (w -> dst)
                const double *in = k ? C.w + H : z;
                double *out = k ? dst + H : C.w + H;
                k_tr_part<<<gb, tb, 0, C.st>>>(C.c, C.rc[k], in, n, k, C.Lc, C.nch, C.phi); C.launches++;
                k_tr_scan<<<1, SCAN_T, 0, C.st>>>(C.c, C.Phi[k], C.Psi[k], C.phi, C.stt, C.nch, C.Gp, C.ngr); C.launches++;
                k_tr_fin<<<gb, tb, 0, C.st>>>(C.c, C.rc[k], in, out, n, k, C.Lc, C.nch, C.stt, H, k ? hdst : C.hnone);
                C.launches++;
            }
            nccl_halo_if(C, dst);
            break;
        }
    }
}

// one right-preconditioned BiCGStab iteration (Algorithm 1); --apply-only: just the two applies
static void enqueue_iteration_pc(Ctx &C, bool sync_each, cudaGraphConditionalHandle hc) {
    int nb = C.nb;
    long n = C.nloc, H = C.H;
    if (g_opt.apply_only) {
        enqueue_apply(C, C.r, C.ph, C.hph);
        enqueue_apply(C, C.r, C.sh, C.hsh);
        enqueue_reduce(C, R_CONV, 3, hc);
        return;
    }
    bool fused = g_pc.kind == PC_JAC;
    k_p_pc<<<nb, TPB, 0, C.st>>>(C.c, C.pe, C.r, C.v, fused ? C.dinv : nullptr, C.ph, n, H, fused ? C.hph : C.hnone);
    C.launches++;
    if (fused) nccl_halo_if(C, C.ph); else enqueue_apply(C, C.pe + H, C.ph, C.hph);
    k_spmv<1><<<nb, TPB, 0, C.st>>>(C.c, C.A, C.ph, C.v, C.rh, nullptr, C.part, n, H, C.off, C.hwait); C.launches++;
    enqueue_reduce(C, R_ALPHA, 1, 0);
    if (sync_each) host_sync(C);
    k_s_pc<<<nb, TPB, 0, C.st>>>(C.c, C.se, C.r, C.v, fused ? C.dinv : nullptr, C.sh, n, H, fused ? C.hsh : C.hnone);
    C.launches++;
    if (fused) nccl_halo_if(C, C.sh); else enqueue_apply(C, C.se + H, C.sh, C.hsh);
    k_spmv<2><<<nb, TPB, 0, C.st>>>(C.c, C.A, C.sh, C.t, nullptr, C.se + H, C.part, n, H, C.off, C.hwait); C.launches++;
    enqueue_reduce(C, R_OMEGA, 2, 0);
    if (sync_each) host_sync(C);
    k_xr_pc<<<nb, TPB, 0, C.st>>>(C.c, C.x, C.r, C.ph + H, C.sh + H, C.se + H, C.t, C.rh, C.part, n); C.launches++;
    enqueue_reduce(C, R_CONV, 3, hc);
}

// one BiCGStab iteration; sync_each = host mode (host waits for every reduction)
static void enqueue_iteration(Ctx &C, bool sync_each, cudaGraphConditionalHandle hc) {
    if (g_pc.kind != PC_NONE) { enqueue_iteration_pc(C, sync_each, hc); return; }
    int nb = C.nb;
    k_p<<<nb, TPB, 0, C.st>>>(C.c, C.pe, C.r, C.v, C.nloc, C.H, C.hp); C.launches++;
#ifdef USE_NCCL
    if (g_nccl && C.P > 1) nccl_halo(C, C.pe);
#endif
    k_spmv<1><<<nb, TPB, 0, C.st>>>(C.c, C.A, C.pe, C.v, C.rh, nullptr, C.part, C.nloc, C.H, C.off, C.hwait); C.launches++;
    enqueue_reduce(C, R_ALPHA, 1, 0);
    if (sync_each) host_sync(C);
    k_s<<<nb, TPB, 0, C.st>>>(C.c, C.se, C.r, C.v, C.nloc, C.H, C.hs); C.launches++;
#ifdef USE_NCCL
    if (g_nccl && C.P > 1) nccl_halo(C, C.se);
#endif
    k_spmv<2><<<nb, TPB, 0, C.st>>>(C.c, C.A, C.se, C.t, nullptr, C.se + C.H, C.part, C.nloc, C.H, C.off, C.hwait); C.launches++;
    enqueue_reduce(C, R_OMEGA, 2, 0);
    if (sync_each) host_sync(C);
    k_xr<<<nb, TPB, 0, C.st>>>(C.c, C.x, C.r, C.pe, C.se, C.t, C.rh, C.part, C.nloc, C.H); C.launches++;
    enqueue_reduce(C, R_CONV, 3, hc);
}

// ---------------------------------------------------------------- execution modes
struct Mode { std::string name; int K; };
struct Graphs { cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr; double build_ms = 0; };

static Graphs build_graph(Ctx &C, const Mode &m) {
    Graphs G;
    auto t0 = std::chrono::steady_clock::now();
    if (m.name == "graph") {
        CK(cudaStreamBeginCapture(C.st, cudaStreamCaptureModeThreadLocal));
        for (int j = 0; j < m.K; j++) enqueue_iteration(C, false, 0);
        CK(cudaStreamEndCapture(C.st, &G.g));
    } else if (m.name == "while") {
        CK(cudaGraphCreate(&G.g, 0));
        cudaGraphConditionalHandle h;
        CK(cudaGraphConditionalHandleCreate(&h, G.g, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams cp = {};
        cp.type = cudaGraphNodeTypeConditional;
        cp.conditional.handle = h;
        cp.conditional.type = cudaGraphCondTypeWhile;
        cp.conditional.size = 1;
        cudaGraphNode_t node;
        CK(cudaGraphAddNode(&node, G.g, nullptr, 0, &cp));
        cudaGraph_t body = cp.conditional.phGraph_out[0];
        CK(cudaStreamBeginCaptureToGraph(C.st, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        for (int j = 0; j < m.K; j++) enqueue_iteration(C, false, j == m.K - 1 ? h : 0);
        cudaGraph_t tmp;
        CK(cudaStreamEndCapture(C.st, &tmp));
        size_t nn = 0;
        CK(cudaGraphGetNodes(body, nullptr, &nn));
        std::vector<cudaGraphNode_t> nodes(nn);
        CK(cudaGraphGetNodes(body, nodes.data(), &nn));
        int cnt[32] = {0};
        for (auto nd : nodes) { cudaGraphNodeType ty; CK(cudaGraphNodeGetType(nd, &ty)); cnt[(int) ty & 31]++; }
        if (C.rank == 0) {
            fprintf(stderr, "[while K=%d] body nodes=%zu:", m.K, nn);
            for (int i = 0; i < 32; i++) if (cnt[i]) fprintf(stderr, " type%d=%d", i, cnt[i]);
            fprintf(stderr, "  (0=kernel 1=memcpy 2=memset 3=host 4=child 5=empty 6=waitEvent 7=eventRecord 13=conditional)\n");
        }
    }
    cudaError_t ie = cudaGraphInstantiate(&G.ge, G.g, 0ULL);
    if (ie != cudaSuccess) {
        if (C.rank == 0) fprintf(stderr, "graph instantiate failed for %s:%d: %s\n", m.name.c_str(), m.K, cudaGetErrorString(ie));
        cudaGetLastError();
        CK(cudaGraphDestroy(G.g)); G.g = nullptr; G.ge = nullptr;
        return G;
    }
    CK(cudaGraphUpload(G.ge, C.st));
    CK(cudaStreamSynchronize(C.st));
    G.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return G;
}

static void solve(Ctx &C, const Mode &m, Graphs &G) {
    k_init<<<C.nb, TPB, 0, C.st>>>(C.x, C.r, C.rh, C.pe, C.se, C.v, C.t, C.b, C.part, C.nloc, C.H); C.launches++;
    enqueue_reduce(C, R_INIT, 1, 0);
    long cap = (long) g_opt.maxit + 2;
    if (m.name == "host") {
        for (long it = 0; it < cap; it++) { enqueue_iteration(C, true, 0); host_sync(C); if (C.hc->done) break; }
    } else if (m.name == "stream") {
        for (long it = 0; it < cap; it += m.K) {
            for (int j = 0; j < m.K; j++) enqueue_iteration(C, false, 0);
            host_sync(C); if (C.hc->done) break;
        }
    } else if (m.name == "graph") {
        for (long it = 0; it < cap; it += m.K) {
            CK(cudaGraphLaunch(G.ge, C.st)); C.launches++;
            host_sync(C); if (C.hc->done) break;
        }
    } else {   // while
        CK(cudaGraphLaunch(G.ge, C.st)); C.launches++;
        host_sync(C);
    }
}

// ---------------------------------------------------------------- setup / teardown
static void setup(Ctx &C, int rank) {
    const Problem &pb = g_pb;
    int P = g_opt.gpus;
    C.rank = rank; C.P = P;
    C.lo = pb.N * rank / P;
    C.nloc = pb.N * (rank + 1) / P - C.lo;
    C.H = pb.H;
    if (P > 1 && C.nloc < C.H) { fprintf(stderr, "nloc < halo width\n"); exit(1); }
    CK(cudaSetDevice(rank));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, rank));
    long nbmax = (long) prop.multiProcessorCount * 8;            // fixed geometry -> deterministic sums
    long need = (C.nloc + TPB - 1) / TPB;
    C.nb = (int) (need < nbmax ? need : nbmax);
    CK(cudaStreamCreateWithFlags(&C.st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&C.cs, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&C.ev0, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&C.ev1, cudaEventDisableTiming));
    size_t n = C.nloc, ne = C.nloc + 2 * C.H;
    CK(cudaMalloc(&C.A, 7 * n * sizeof(double)));
    double **vecs[] = {&C.b, &C.x, &C.r, &C.rh, &C.v, &C.t};
    for (double **q : vecs) CK(cudaMalloc(q, n * sizeof(double)));
    CK(cudaMalloc(&C.pe, ne * sizeof(double))); CK(cudaMemset(C.pe, 0, ne * sizeof(double)));
    CK(cudaMalloc(&C.se, ne * sizeof(double))); CK(cudaMemset(C.se, 0, ne * sizeof(double)));
    C.pc_bytes = 0;
    if (g_pc.kind != PC_NONE) {          // ghosted ph, sh, w (allocated here so that wire() can point at peers')
        for (double **q : {&C.ph, &C.sh, &C.w}) { CK(cudaMalloc(q, ne * sizeof(double))); CK(cudaMemset(*q, 0, ne * sizeof(double))); }
        C.pc_bytes += 3.0 * ne * sizeof(double);
    }
    CK(cudaMalloc(&C.part, 4 * (size_t) C.nb * sizeof(double)));
    CK(cudaMalloc(&C.red, 4 * sizeof(double)));
    CK(cudaMalloc(&C.slotval, 2 * MAXP * 4 * sizeof(double))); CK(cudaMemset(C.slotval, 0, 2 * MAXP * 4 * sizeof(double)));
    CK(cudaMalloc(&C.slotseq, 2 * MAXP * sizeof(ULL))); CK(cudaMemset(C.slotseq, 0, 2 * MAXP * sizeof(ULL)));
    CK(cudaMalloc(&C.flags, 2 * sizeof(ULL))); CK(cudaMemset(C.flags, 0, 2 * sizeof(ULL)));
    CK(cudaMalloc(&C.cnt, sizeof(unsigned))); CK(cudaMemset(C.cnt, 0, sizeof(unsigned)));
    CK(cudaMalloc(&C.c, sizeof(Sc)));
    CK(cudaMallocHost(&C.hc, sizeof(Sc)));
    Sc s0 = {}; s0.fixed = g_opt.fixed; s0.maxit = g_opt.maxit; s0.acc = g_opt.accumulate;
    s0.stop = g_opt.stop; s0.tol2 = g_opt.tol * g_opt.tol;
    CK(cudaMemcpy(C.c, &s0, sizeof(Sc), cudaMemcpyHostToDevice));
    for (int d = 0; d < 7; d++) C.off.o[d] = pb.off[d];
    {   // my rows of the paper's matrix, stored by diagonal (A[d*nloc + i] = coefficient of row lo+i, column lo+i+d-3)
        std::vector<double> Ad(7 * n);
        for (int d = 0; d < 7; d++)
            for (long i = 0; i < C.nloc; i++) Ad[d * n + i] = coef(C.lo + i, d, pb.N);
        CK(cudaMemcpy(C.A, Ad.data(), 7 * n * sizeof(double), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(C.b, g_b + C.lo, n * sizeof(double), cudaMemcpyHostToDevice));
    }
    if (P > 1) for (int q = 0; q < P; q++) if (q != rank) {
        int ok; CK(cudaDeviceCanAccessPeer(&ok, rank, q));
        if (!ok) { fprintf(stderr, "no peer access %d->%d\n", rank, q); exit(1); }
        cudaError_t e = cudaDeviceEnablePeerAccess(q, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
        cudaGetLastError();
    }
    C.launches = C.syncs = 0;
}

static void wire(Ctx &C) {           // after every rank has allocated: build peer pointers
    int P = C.P, rk = C.rank;
    bool p2p = !g_nccl && P > 1;
    Halo none = {}; C.hnone = none;
    C.hp = C.hs = C.hwait = none;
    C.hph = C.hsh = C.hw = none;
    if (p2p && !g_opt.nohalo) {
        Ctx *L = rk > 0 ? &g_ctx[rk - 1] : nullptr, *R = rk < P - 1 ? &g_ctx[rk + 1] : nullptr;
        Halo h = {}; h.on = 1; h.cnt = C.cnt;
        h.sigL = L ? L->flags + 1 : nullptr;          // I am my left neighbour's right neighbour
        h.sigR = R ? R->flags + 0 : nullptr;
        h.myL = L ? C.flags + 0 : nullptr;
        h.myR = R ? C.flags + 1 : nullptr;
        C.hp = h; C.hs = h; C.hwait = h;
        C.hp.dL = L ? L->pe + L->H + L->nloc : nullptr;   // left neighbour's right ghost
        C.hp.dR = R ? R->pe : nullptr;                     // right neighbour's left ghost
        C.hs.dL = L ? L->se + L->H + L->nloc : nullptr;
        C.hs.dR = R ? R->se : nullptr;
        if (g_pc.kind != PC_NONE) {
            auto mk = [&](double *Ctx::*vec) {
                Halo q = h;
                q.dL = L ? L->*vec + L->H + L->nloc : nullptr;
                q.dR = R ? R->*vec : nullptr;
                return q;
            };
            C.hph = mk(&Ctx::ph); C.hsh = mk(&Ctx::sh); C.hw = mk(&Ctx::w);
        }
    }
    AR ar = {}; ar.P = P; ar.rank = rk; ar.red = C.red;
    if (P == 1 || g_opt.noar) ar.mode = 0;
    else if (g_nccl) ar.mode = 2;
    else ar.mode = 1;
    for (int q = 0; q < P; q++) { ar.val[q] = g_ctx[q].slotval; ar.seq[q] = g_ctx[q].slotseq; }
    C.ar = ar;
}

// ---------------------------------------------------------------- preconditioner setup (host, timed as T_setup)
static double *to_dev(Ctx &C, const std::vector<double> &h) {
    double *d; CK(cudaMalloc(&d, h.size() * sizeof(double)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice));
    C.pc_bytes += (double) h.size() * sizeof(double);
    return d;
}

// exact LU (no pivoting) of this GPU's diagonal block A_loc, which is banded with offsets -3..+3, so L and U
// keep the band: this is ILU(0) of A_loc with nothing dropped. Lb[(d-1)n + i] = L(i,i-d), Ub[d n + i] = U(i,i+d).
static void block_lu(const Ctx &C, std::vector<double> &Lb, std::vector<double> &Ub) {
    long n = C.nloc, lo = C.lo, N = g_pb.N;
    Lb.assign(3 * n, 0.0); Ub.assign(4 * n, 0.0);
    auto a = [&](long i, long j) { return (j < 0 || j >= n || labs(j - i) > 3) ? 0.0 : coef(lo + i, (int) (j - i + 3), N); };
    auto L = [&](long i, long k) -> double & { return Lb[(i - k - 1) * n + i]; };
    auto U = [&](long i, long j) -> double & { return Ub[(j - i) * n + i]; };
    for (long i = 0; i < n; i++) {
        for (long k = std::max(0L, i - 3); k < i; k++) {
            double s = a(i, k);
            for (long m = std::max(0L, i - 3); m < k; m++) if (k - m <= 3) s -= L(i, m) * U(m, k);
            L(i, k) = s / U(k, k);
        }
        for (long j = i; j <= std::min(n - 1, i + 3); j++) {
            double s = a(i, j);
            for (long m = std::max(0L, j - 3); m < i; m++) s -= L(i, m) * U(m, j);
            U(i, j) = s;
        }
    }
}

static void setup_prec(Ctx &C) {
    CK(cudaSetDevice(C.rank));
    long n = C.nloc, lo = C.lo, N = g_pb.N;
    int k = g_pc.kind;
    if (k == PC_JAC || k == PC_JACNF || k == PC_BJS || k == PC_POLY) {
        std::vector<double> d(n);
        for (long i = 0; i < n; i++) d[i] = 1.0 / coef(lo + i, 3, N);
        C.dinv = to_dev(C, d);
        return;
    }
    std::vector<double> Lb, Ub;
    block_lu(C, Lb, Ub);
    auto L = [&](long i, long q) { return Lb[(i - q - 1) * n + i]; };   // L(i, q), i-3 <= q < i
    auto U = [&](long i, long j) { return Ub[(j - i) * n + i]; };       // U(i, j), i <= j <= i+3
    if (k == PC_ISAI) {
        // M_L ~ L^-1 on L's pattern: (M_L L)(i,j) = delta_ij for j = i-3..i; M_U ~ U^-1 on U's pattern likewise
        std::vector<double> ML(4 * n, 0.0), MU(4 * n, 0.0);           // ML[q n + i] = M_L(i,i-q), MU[q n + i] = M_U(i,i+q)
        for (long i = 0; i < n; i++) {
            ML[i] = 1.0;
            for (int q = 1; q <= 3; q++) {
                long j = i - q; if (j < 0) continue;
                double s = 0.0;
                for (long kk = j + 1; kk <= i; kk++) s += ML[(i - kk) * n + i] * L(kk, j);
                ML[q * n + i] = -s;
            }
            for (int q = 0; q <= 3; q++) {
                long j = i + q; if (j >= n) continue;
                double s = q == 0 ? 1.0 : 0.0;
                for (long kk = i; kk < j; kk++) s -= MU[(kk - i) * n + i] * U(kk, j);
                MU[q * n + i] = s / U(j, j);
            }
        }
        std::vector<double> G(7 * n, 0.0);                            // G = M_U M_L, G[d n + i] = G(i, i+d-3)
        for (long i = 0; i < n; i++)
            for (int d = 0; d < 7; d++) {
                long j = i + d - 3; if (j < 0 || j >= n) continue;
                double s = 0.0;
                for (long kk = std::max(i, j); kk <= std::min(std::min(i + 3, j + 3), n - 1); kk++)
                    s += MU[(kk - i) * n + i] * ML[(kk - j) * n + kk];
                G[d * n + i] = s;
            }
        C.G = to_dev(C, G);
        return;
    }
    // ilu0 / ilu0-seq: recurrence coefficients in recurrence order (see rec_step)
    std::vector<double> rc[2];
    rc[0].assign(4 * n, 0.0); rc[1].assign(4 * n, 0.0);
    for (long i = 0; i < n; i++) {
        rc[0][4 * i] = 1.0;
        for (int d = 1; d <= 3; d++) rc[0][4 * i + d] = i - d >= 0 ? L(i, i - d) : 0.0;
    }
    for (long r = 0; r < n; r++) {
        long i = n - 1 - r; double u = U(i, i);
        rc[1][4 * r] = 1.0 / u;
        for (int d = 1; d <= 3; d++) rc[1][4 * r + d] = i + d < n ? U(i, i + d) / u : 0.0;
    }
    Lb.clear(); Lb.shrink_to_fit(); Ub.clear(); Ub.shrink_to_fit();
    long Lc = g_opt.chunk > 0 ? g_opt.chunk : std::max(16L, (n + 16383) / 16384);
    C.Lc = Lc; C.nch = (int) ((n + Lc - 1) / Lc);
    C.Gp = (C.nch + SCAN_T - 1) / SCAN_T; C.ngr = (C.nch + C.Gp - 1) / C.Gp;
    for (int t = 0; t < 2; t++) {
        if (k == PC_ILU) {
            // chunk transfer maps: column j = end state from unit start state e_j with zero input
            std::vector<double> Phi(9 * (size_t) C.nch), Psi(9 * (size_t) C.ngr);
            const double *q = rc[t].data();
            for (long ch = 0; ch < C.nch; ch++) {
                long a = ch * Lc, e = std::min(n, a + Lc);
                for (int j = 0; j < 3; j++) {
                    double s[3] = {0, 0, 0}; s[j] = 1.0;
                    for (long i = a; i < e; i++) {                    // same arithmetic as rec_step with in = 0
                        double tt = fma(-q[4 * i + 3], s[2], fma(-q[4 * i + 2], s[1], q[4 * i] * 0.0));
                        double o = fma(-q[4 * i + 1], s[0], tt);
                        s[2] = s[1]; s[1] = s[0]; s[0] = o;
                    }
                    for (int r = 0; r < 3; r++) Phi[9 * ch + 3 * r + j] = s[r];
                }
            }
            for (long g = 0; g < C.ngr; g++) {                        // Psi_g = Phi_last ... Phi_first
                double P[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                for (long ch = g * C.Gp; ch < std::min((long) C.nch, (g + 1) * C.Gp); ch++) {
                    const double *M = &Phi[9 * ch]; double Q[9];
                    for (int r = 0; r < 3; r++)
                        for (int cc = 0; cc < 3; cc++)
                            Q[3 * r + cc] = M[3 * r] * P[cc] + M[3 * r + 1] * P[3 + cc] + M[3 * r + 2] * P[6 + cc];
                    memcpy(P, Q, sizeof P);
                }
                memcpy(&Psi[9 * g], P, sizeof P);
            }
            C.Phi[t] = to_dev(C, Phi); C.Psi[t] = to_dev(C, Psi);
        }
        C.rc[t] = to_dev(C, rc[t]);
    }
    if (k == PC_ILU) {
        CK(cudaMalloc(&C.phi, 3 * (size_t) C.nch * sizeof(double)));
        CK(cudaMalloc(&C.stt, 3 * (size_t) C.nch * sizeof(double)));
        C.pc_bytes += 6.0 * C.nch * sizeof(double);
    }
}

static void teardown(Ctx &C) {
    CK(cudaSetDevice(C.rank));
    double *fr[] = {C.A, C.b, C.x, C.r, C.rh, C.v, C.t, C.pe, C.se, C.part, C.red, C.slotval,
                    C.ph, C.sh, C.w, C.dinv, C.G, C.rc[0], C.rc[1], C.Phi[0], C.Phi[1], C.Psi[0], C.Psi[1], C.phi, C.stt};
    for (double *q : fr) CK(cudaFree(q));
    CK(cudaFree(C.slotseq)); CK(cudaFree(C.flags)); CK(cudaFree(C.cnt)); CK(cudaFree(C.c)); CK(cudaFreeHost(C.hc));
    CK(cudaStreamDestroy(C.st)); CK(cudaStreamDestroy(C.cs));
}

// host-side verification: ||x|| (compare with the paper) and the true relative residual ||b - A x||/||b||
static void verify(const std::vector<double> &x, double &relres, double &xnorm) {
    long n = g_pb.N;
    double rr = 0, bb = 0, xx = 0;
#pragma omp parallel for reduction(+:rr,bb,xx) schedule(static)
    for (long g = 0; g < n; g++) {
        double ax = 0;
        for (int d = 0; d < 7; d++) { long col = g + d - 3; if (col >= 0 && col < n) ax += coef(g, d, n) * x[col]; }
        rr += (g_b[g] - ax) * (g_b[g] - ax); bb += g_b[g] * g_b[g]; xx += x[g] * x[g];
    }
    relres = sqrt(rr / bb); xnorm = sqrt(xx);
}

static std::vector<Mode> parse_modes(const std::string &s) {
    std::vector<Mode> v; size_t a = 0;
    while (a < s.size()) {
        size_t b = s.find(',', a); if (b == std::string::npos) b = s.size();
        std::string tok = s.substr(a, b - a);
        size_t c = tok.find(':');
        Mode m; m.name = tok.substr(0, c); m.K = c == std::string::npos ? 1 : atoi(tok.c_str() + c + 1);
        if (m.K < 1) m.K = 1;
        if (m.name != "host" && m.name != "stream" && m.name != "graph" && m.name != "while") { fprintf(stderr, "bad mode %s\n", tok.c_str()); exit(1); }
        v.push_back(m); a = b + 1;
    }
    return v;
}

static PcSpec parse_prec(const std::string &s) {
    PcSpec p;
    size_t c = s.find(':');
    std::string nm = s.substr(0, c);
    int arg = c == std::string::npos ? -1 : atoi(s.c_str() + c + 1);
    if (nm == "none") p.kind = PC_NONE;
    else if (nm == "jacobi") p.kind = PC_JAC;
    else if (nm == "jacobi-nf") p.kind = PC_JACNF;
    else if (nm == "bjs") { p.kind = PC_BJS; p.deg = arg; }
    else if (nm == "poly") { p.kind = PC_POLY; p.deg = arg; }
    else if (nm == "isai") p.kind = PC_ISAI;
    else if (nm == "ilu0") p.kind = PC_ILU;
    else if (nm == "ilu0-seq") p.kind = PC_ILUSEQ;
    else { fprintf(stderr, "bad --prec %s\n", s.c_str()); exit(1); }
    if ((p.kind == PC_BJS || p.kind == PC_POLY) && p.deg < 1) { fprintf(stderr, "--prec %s needs a degree >= 1\n", s.c_str()); exit(1); }
    return p;
}

// FNV-1a over the bits of x: equal hashes <=> bit-identical iterates (determinism gate D4)
static ULL hash_x(const std::vector<double> &x) {
    ULL h = 1469598103934665603ULL;
    const unsigned char *p = (const unsigned char *) x.data();
    for (size_t i = 0; i < x.size() * sizeof(double); i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

// phase 8 appends prec..xhash; the first 21 columns are phase 7's (+accum, relres_rec)
static const char *HEADER = "tag,N,gpus,comm,halo,ar,accum,mode,K,rep,iters,executed,time_ms,us_per_iter,"
                           "build_ms,launches,syncs,xnorm,relres_rec,relres_true,status,"
                           "prec,stop,kP,kR,setup_ms,pmem_mb,xhash";

int main(int argc, char **argv) {
    Opt &o = g_opt;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nxt = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
        if (a == "--n") o.n = atol(nxt().c_str());
        else if (a == "--gpus") o.gpus = atoi(nxt().c_str());
        else if (a == "--comm") o.comm = nxt();
        else if (a == "--modes") o.modes = nxt();
        else if (a == "--reps") o.reps = atoi(nxt().c_str());
        else if (a == "--warm") o.warm = atoi(nxt().c_str());
        else if (a == "--maxit") o.maxit = atoi(nxt().c_str());
        else if (a == "--fixed") o.fixed = atoi(nxt().c_str());
        else if (a == "--accumulate") o.accumulate = 1;
        else if (a == "--noaccumulate") o.accumulate = 0;
        else if (a == "--nohalo") o.nohalo = true;
        else if (a == "--noar") o.noar = true;
        else if (a == "--noverify") o.verify = 0;
        else if (a == "--tag") o.tag = nxt();
        else if (a == "--prec") o.prec = nxt();
        else if (a == "--stop") { std::string v = nxt(); if (v == "P") o.stop = 0; else if (v == "R") o.stop = 1; else { fprintf(stderr, "--stop P|R\n"); return 1; } }
        else if (a == "--tol") o.tol = atof(nxt().c_str());
        else if (a == "--apply-only") o.apply_only = 1;
        else if (a == "--chunk") o.chunk = atol(nxt().c_str());
        else if (a == "--header") { printf("%s\n", HEADER); return 0; }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    Problem &pb = g_pb;
    pb.N = o.n; pb.H = 3;
    for (int d = 0; d < 7; d++) pb.off[d] = d - 3;
    paper_init(pb.N);
    if (o.fixed) o.maxit = o.fixed;
    int ndev; CK(cudaGetDeviceCount(&ndev));
    if (o.gpus < 1 || o.gpus > ndev || o.gpus > MAXP) { fprintf(stderr, "need %d GPUs, have %d\n", o.gpus, ndev); return 1; }
    g_nccl = (o.comm == "nccl");
#ifndef USE_NCCL
    if (g_nccl) { fprintf(stderr, "built without NCCL\n"); return 1; }
#endif
    std::vector<Mode> modes = parse_modes(o.modes);
    g_pc = parse_prec(o.prec);
    if (o.apply_only && (g_pc.kind == PC_NONE || !o.fixed)) { fprintf(stderr, "--apply-only needs --prec X and --fixed F\n"); return 1; }
    int P = o.gpus;
    for (int r = 0; r < P; r++) setup(g_ctx[r], r);
    for (int r = 0; r < P; r++) wire(g_ctx[r]);
    double setup_ms = 0, pmem_mb = 0;    // T_setup: wall-clock of all GPUs' preconditioner setups (run in parallel)
    if (g_pc.kind != PC_NONE) {
        auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(P)
        setup_prec(g_ctx[omp_get_thread_num()]);
        setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (int r = 0; r < P; r++) pmem_mb = std::max(pmem_mb, g_ctx[r].pc_bytes / 1048576.0);
        if (g_pc.kind == PC_ILU)
            fprintf(stderr, "[ilu0] nloc=%ld chunk=%ld chunks=%d groups=%d x %d\n", g_ctx[0].nloc, g_ctx[0].Lc,
                    g_ctx[0].nch, g_ctx[0].ngr, g_ctx[0].Gp);
    }
    const char *stopname = o.stop ? "R" : "P";
#ifdef USE_NCCL
    if (g_nccl) {
        std::vector<ncclComm_t> comms(P); std::vector<int> devs(P);
        for (int r = 0; r < P; r++) devs[r] = r;
        NK(ncclCommInitAll(comms.data(), P, devs.data()));
        for (int r = 0; r < P; r++) g_ctx[r].nc = comms[r];
    }
#endif
    std::vector<double> xh(pb.N);

    for (const Mode &m : modes) {
        std::vector<Graphs> G(P);
        double build_ms = 0;
        std::string status = "ok";
        double times[256]; int iters = 0, executed = 0, kP = -1, kR = -1;
        long launches = 0, syncs = 0;
        int total = o.warm + o.reps;
#pragma omp parallel num_threads(P)
        {
            int rk = omp_get_thread_num();
            Ctx &C = g_ctx[rk];
            CK(cudaSetDevice(rk));
            if (m.name == "graph" || m.name == "while") {
#pragma omp barrier
                G[rk] = build_graph(C, m);
#pragma omp barrier
#pragma omp critical
                if (G[rk].build_ms > build_ms) build_ms = G[rk].build_ms;
            }
            bool unsup = false;
            if (m.name == "graph" || m.name == "while") {
#pragma omp barrier
                for (int q = 0; q < P; q++) if (!G[q].ge) unsup = true;
            }
            if (unsup) { if (rk == 0) status = "unsupported"; }
            else for (int rep = 0; rep < total; rep++) {
                C.launches = C.syncs = 0;
                CK(cudaStreamSynchronize(C.st));
#pragma omp barrier
                auto t0 = std::chrono::steady_clock::now();
                nvtxRangePushA(m.name.c_str());
                solve(C, m, G[rk]);
                CK(cudaStreamSynchronize(C.st));
                nvtxRangePop();
#pragma omp barrier
                auto t1 = std::chrono::steady_clock::now();
                if (rk == 0) {
                    times[rep] = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    iters = C.hc->k; executed = C.hc->nit; kP = C.hc->kP; kR = C.hc->kR;
                    launches = C.launches; syncs = C.syncs;
                    if (C.hc->done == 2) status = "breakdown";
                    else if (!o.fixed && C.hc->k >= o.maxit) status = "maxit";   // the paper also stops here
                }
#pragma omp barrier
            }
            if (G[rk].ge) { CK(cudaGraphExecDestroy(G[rk].ge)); CK(cudaGraphDestroy(G[rk].g)); }
            if (o.verify) CK(cudaMemcpy(xh.data() + C.lo, C.x, C.nloc * sizeof(double), cudaMemcpyDeviceToHost));
        }
        // all ranks must agree on the iteration count (identical scalars)
        if (status == "unsupported") {
            printf("%s,%ld,%d,%s,%d,%d,%d,%s,%d,0,,,,,,,,,,,unsupported,%s,%s,,,%.3f,%.1f,\n", o.tag.c_str(),
                   pb.N, P, P > 1 ? o.comm.c_str() : "none", !o.nohalo, !o.noar, o.accumulate, m.name.c_str(), m.K,
                   o.prec.c_str(), stopname, setup_ms, pmem_mb);
            fflush(stdout);
            continue;
        }
        for (int r = 1; r < P; r++) if (g_ctx[r].hc->k != iters) status = "rank_mismatch";
        // device-side residual of the recursion, ||r||/||b||, from the (r,r) and (b,b) partials the iteration
        // already reduces — no extra kernel. Exact under --noaccumulate; see the file header.
        double relres_rec = -1;
        if (g_ctx[0].hc->bb > 0.0) relres_rec = sqrt(g_ctx[0].hc->rr / g_ctx[0].hc->bb);
        double relres = -1, xnorm = -1;
        char xhash[20] = "";
        if (o.verify) { verify(xh, relres, xnorm); snprintf(xhash, sizeof xhash, "%016llx", hash_x(xh)); }
        for (int rep = o.warm; rep < total; rep++)
            printf("%s,%ld,%d,%s,%d,%d,%d,%s,%d,%d,%d,%d,%.4f,%.4f,%.3f,%ld,%ld,%.6f,%.3e,%.3e,%s,%s,%s,%d,%d,%.3f,%.1f,%s\n",
                   o.tag.c_str(), pb.N, P, P > 1 ? o.comm.c_str() : "none",
                   !o.nohalo, !o.noar, o.accumulate, m.name.c_str(), m.K, rep - o.warm, iters, executed, times[rep],
                   1000.0 * times[rep] / (executed ? executed : 1), build_ms, launches, syncs, xnorm,
                   relres_rec, relres, status.c_str(), o.prec.c_str(), stopname, kP, kR, setup_ms, pmem_mb, xhash);
        fflush(stdout);
    }
#ifdef USE_NCCL
    if (g_nccl) for (int r = 0; r < P; r++) ncclCommDestroy(g_ctx[r].nc);
#endif
    for (int r = 0; r < P; r++) teardown(g_ctx[r]);
    return 0;
}
