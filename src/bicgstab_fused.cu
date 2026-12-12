// bicgstab_fused.cu — Phase 6: kernel fusion, atomic-free (gather) SpMV, and CUDA Graphs.
//
// Usage: ./bicgstab_fused N MODE [K]
//   MODE fused  : 8 kernels per iteration (below), launched on one stream; host checks convergence every K iterations
//        graph  : the same 8 kernels, K iterations captured once into a CUDA Graph and replayed
//   K    iterations between host convergence checks (default 1)
//
// Per iteration (same algorithm and operation order as the paper's solver):
//   F1  p = r + beta*(p - omega*v)                       (paper T6-T9)
//   F2  v += A*p   (gather) + block partials of r0.v     (T10, T12)
//   R2  alpha = rho / sum(r0.v)                          (T13, T15)
//   F3  s = r - alpha*v                                  (T14, T16)
//   F4  t += A*s   (gather) + partials of t.s, t.t       (T17, T19, T21)
//   R4  omega = sum(t.s) / sum(t.t)                      (T22, T25)
//   F5  x += alpha*p + omega*s ; r = s - omega*t + partials of r0.r, x.x   (T23-T27, T30, next T3)
//   R5  err, convergence test, rho_prev/rho/beta for the next iteration   (T28-T32, T1, T4)
// The SpMV keeps the paper's semantics (it accumulates into its output) but is computed in gather form:
// thread k sums its 7 terms in the same order as the sequential CPU loop, with no atomics, so it is
// deterministic and the owning thread holds the final value needed by the fused dot product.
// Reductions are deterministic (block partials + one reduce kernel). Their summation order differs from
// cuBLAS, so iteration counts can differ slightly from the paper's code.
// Every kernel returns immediately once the device-side `done` flag is set, so iterations launched past
// convergence (K > 1) do not change the solution. The iteration counter lives in device memory, which
// makes all iterations identical and lets K of them be captured once as a CUDA Graph.
// Data are prefetched to the GPU before the timer (patch 04 behaviour); the timer spans the same region
// as the paper's (allocation, initialisation, solve, free).
//
// Output (CSV): N,mode,K,iter,err,ms,launches
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <nvToolsExt.h>

#define MAX_ITER 1000
#define TOL_CUDA 1e-6
#ifndef SEED
#define SEED 10
#endif
#define TPB 256

static void cudaCheck(cudaError_t e, int line) {
    if (e != cudaSuccess) { printf("CUDA failure line %d: %s\n", line, cudaGetErrorString(e)); exit(1); }
}
#define CK(x) cudaCheck((x), __LINE__)

struct Scalars {
    double rho, rho_prev, alpha, omega, beta;
    double err, err_prev, err_conv;
    int k, done, kconv;
};

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ double block_sum(double v) {           // deterministic block reduction (TPB threads)
    __shared__ double sh[TPB];
    __syncthreads();                       // a previous call's result (sh[0]) may still be being read
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    return sh[0];
}

// y[k] += sum_j A[i*7+j]*x[i], i = k-3+j : the paper's scatter SpMV rewritten as a gather.
// Terms are added to y[k] one by one in j order (= the CPU loop's order), without FMA contraction.
__device__ __forceinline__ double spmv_row(const double *A, const double *x, double yk, int k, int n) {
    double acc = yk;
#pragma unroll
    for (int j = 0; j < 7; j++) {
        int i = k - 3 + j;
        if (i >= 0 && i < n) acc = __dadd_rn(acc, __dmul_rn(A[i * 7 + j], x[i]));
    }
    return acc;
}

__device__ __forceinline__ double grid_reduce_all(const double *part, int nb) {   // one block sums all partials
    double v = 0.0;
    for (int i = threadIdx.x; i < nb; i += TPB) v += part[i];
    return block_sum(v);
}

// ---------------------------------------------------------------- fused kernels
__global__ void f1_p(const Scalars *c, double *p, const double *r, const double *v, int n) {
    if (c->done) return;
    int i = blockIdx.x * TPB + threadIdx.x;
    if (i < n) p[i] = fma(c->beta, fma(-c->omega, v[i], p[i]), r[i]);
}

__global__ void f2_spmv_dot(const Scalars *c, const double *A, const double *p, double *v, const double *r0,
                            double *part, int n) {
    if (c->done) return;
    int k = blockIdx.x * TPB + threadIdx.x;
    double d = 0.0;
    if (k < n) {
        double vk = spmv_row(A, p, v[k], k, n);
        v[k] = vk;
        d = r0[k] * vk;
    }
    double s = block_sum(d);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}

__global__ void r2_alpha(Scalars *c, const double *part, int nb) {
    if (c->done) return;
    double aden = grid_reduce_all(part, nb);
    if (threadIdx.x == 0) c->alpha = c->rho / aden;
}

__global__ void f3_s(const Scalars *c, double *s, const double *r, const double *v, int n) {
    if (c->done) return;
    int i = blockIdx.x * TPB + threadIdx.x;
    if (i < n) s[i] = fma(-c->alpha, v[i], r[i]);
}

__global__ void f4_spmv_dots(const Scalars *c, const double *A, const double *s, double *t, double *part, int n, int nb) {
    if (c->done) return;
    int k = blockIdx.x * TPB + threadIdx.x;
    double ts = 0.0, tt = 0.0;
    if (k < n) {
        double tk = spmv_row(A, s, t[k], k, n);
        t[k] = tk;
        ts = tk * s[k];
        tt = tk * tk;
    }
    double a = block_sum(ts);
    double b = block_sum(tt);
    if (threadIdx.x == 0) { part[blockIdx.x] = a; part[nb + blockIdx.x] = b; }
}

__global__ void r4_omega(Scalars *c, const double *part, int nb) {
    if (c->done) return;
    double ts = grid_reduce_all(part, nb);
    double tt = grid_reduce_all(part + nb, nb);
    if (threadIdx.x == 0) c->omega = ts / tt;
}

__global__ void f5_xr_dots(const Scalars *c, double *x, double *r, const double *p, const double *s, const double *t,
                           const double *r0, double *part, int n, int nb) {
    if (c->done) return;
    int i = blockIdx.x * TPB + threadIdx.x;
    double rr = 0.0, xx = 0.0;
    if (i < n) {
        double xi = fma(c->omega, s[i], fma(c->alpha, p[i], x[i]));
        double ri = fma(-c->omega, t[i], s[i]);
        x[i] = xi; r[i] = ri;
        rr = r0[i] * ri;
        xx = xi * xi;
    }
    double a = block_sum(rr);
    double b = block_sum(xx);
    if (threadIdx.x == 0) { part[blockIdx.x] = a; part[nb + blockIdx.x] = b; }
}

__global__ void r5_converge(Scalars *c, const double *part, int nb) {
    if (c->done) return;
    double rr = grid_reduce_all(part, nb);
    double xx = grid_reduce_all(part + nb, nb);
    if (threadIdx.x == 0) {
        c->err_prev = c->err;
        c->err = sqrt(xx);
        if (fabs(c->err - c->err_prev) < TOL_CUDA) { c->done = 1; c->kconv = c->k; c->err_conv = c->err; return; }
        c->k += 1;
        if (c->k >= MAX_ITER) { c->done = 1; c->kconv = MAX_ITER; c->err_conv = c->err; return; }
        c->rho_prev = c->rho;
        c->rho = rr;
        c->beta = (c->rho / c->rho_prev) * (c->alpha / c->omega);
    }
}

// set-up: rho = r0.r for iteration 0 (paper: rho_prev = alpha = omega = 1)
__global__ void f0_dot(const double *a, const double *b, double *part, int n) {
    int i = blockIdx.x * TPB + threadIdx.x;
    double d = (i < n) ? a[i] * b[i] : 0.0;
    double s = block_sum(d);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}
__global__ void r0_init(Scalars *c, const double *part, int nb) {
    double rr = grid_reduce_all(part, nb);
    if (threadIdx.x == 0) {
        c->rho_prev = 1.0; c->alpha = 1.0; c->omega = 1.0;
        c->rho = rr;
        c->beta = (c->rho / c->rho_prev) * (c->alpha / c->omega);
        c->err = 0.0; c->k = 0; c->done = 0;
    }
}

__global__ void cuda_init(double *x, double *r, double *r0, double *p, double *s, double *t, double *v, const double *b, int n) {
    int i = blockIdx.x * TPB + threadIdx.x;
    if (i < n) {
        x[i] = p[i] = s[i] = t[i] = v[i] = 0.0;
        r[i] = r0[i] = b[i];
    }
}

// ---------------------------------------------------------------- solver
struct Res { int iter; double err; long launches; };

static void enqueue_iteration(cudaStream_t st, Scalars *c, double *A, double *x, double *r, double *r0, double *p,
                              double *s, double *t, double *v, double *part, int n, int nb) {
    f1_p<<<nb, TPB, 0, st>>>(c, p, r, v, n);
    f2_spmv_dot<<<nb, TPB, 0, st>>>(c, A, p, v, r0, part, n);
    r2_alpha<<<1, TPB, 0, st>>>(c, part, nb);
    f3_s<<<nb, TPB, 0, st>>>(c, s, r, v, n);
    f4_spmv_dots<<<nb, TPB, 0, st>>>(c, A, s, t, part, n, nb);
    r4_omega<<<1, TPB, 0, st>>>(c, part, nb);
    f5_xr_dots<<<nb, TPB, 0, st>>>(c, x, r, p, s, t, r0, part, n, nb);
    r5_converge<<<1, TPB, 0, st>>>(c, part, nb);
}

static Res solve(double *A, double *b, double *x, int n, int K, bool use_graph) {
    int nb = (n + TPB - 1) / TPB;
    double *r, *r0, *p, *s, *t, *v, *part;
    double **all[] = {&r, &r0, &p, &s, &t, &v};
    for (double **q : all) CK(cudaMalloc(q, (size_t) n * sizeof(double)));
    CK(cudaMalloc(&part, 2 * (size_t) nb * sizeof(double)));
    Scalars *c, *hc;
    CK(cudaMalloc(&c, sizeof(Scalars)));
    CK(cudaMallocHost(&hc, sizeof(Scalars)));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    cuda_init<<<nb, TPB, 0, st>>>(x, r, r0, p, s, t, v, b, n);
    f0_dot<<<nb, TPB, 0, st>>>(r0, r, part, n);
    r0_init<<<1, TPB, 0, st>>>(c, part, nb);

    long launches = 0;
    cudaGraph_t g; cudaGraphExec_t ge;
    if (use_graph) {
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int j = 0; j < K; j++) enqueue_iteration(st, c, A, x, r, r0, p, s, t, v, part, n, nb);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0ULL));
    }
    for (int it = 0; it <= MAX_ITER; it += K) {
        if (use_graph) { CK(cudaGraphLaunch(ge, st)); launches += 1; }
        else { for (int j = 0; j < K; j++) enqueue_iteration(st, c, A, x, r, r0, p, s, t, v, part, n, nb); launches += 8L * K; }
        CK(cudaMemcpyAsync(hc, c, sizeof(Scalars), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (hc->done) break;
    }
    if (use_graph) { CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); }
    CK(cudaStreamSynchronize(st));
    Res res = {hc->kconv, hc->err_conv, launches};
    CK(cudaStreamDestroy(st));
    double *fr[] = {r, r0, p, s, t, v, part};
    for (double *q : fr) CK(cudaFree(q));
    CK(cudaFree(c)); CK(cudaFreeHost(hc));
    return res;
}

// ---------------------------------------------------------------- main (same data generation as the paper's code)
static void init(double *A_hepta, double *b, double *x, int n) {
    srand(SEED);
    for (int i = 0; i < n; i++) {
        b[i] = rand() / (double) RAND_MAX;
        x[i] = 0.0;
        for (int j = 0; j < 7; j++) A_hepta[i * 7 + j] = 0.0;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 7; j++) {
            int hi = i + 3 - j;
            if (hi < 0 || hi >= n) continue;
            A_hepta[i * 7 + j] = rand() / (double) RAND_MAX;
        }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s N MODE(fused|graph) [K]\n", argv[0]); return 1; }
    int n = atoi(argv[1]);
    const char *mode = argv[2];
    int K = argc > 3 ? atoi(argv[3]) : 1;
    if (K < 1) K = 1;
    bool use_graph;
    if (!strcmp(mode, "fused")) use_graph = false;
    else if (!strcmp(mode, "graph")) use_graph = true;
    else { fprintf(stderr, "unknown mode %s\n", mode); return 1; }

    double *A, *b, *x;
    CK(cudaMallocManaged(&A, (size_t) n * 7 * sizeof(double)));
    CK(cudaMallocManaged(&b, (size_t) n * sizeof(double)));
    CK(cudaMallocManaged(&x, (size_t) n * sizeof(double)));
    init(A, b, x, n);
    int dev; CK(cudaGetDevice(&dev));
    CK(cudaMemPrefetchAsync(A, (size_t) n * 7 * sizeof(double), dev));
    CK(cudaMemPrefetchAsync(b, (size_t) n * sizeof(double), dev));
    CK(cudaMemPrefetchAsync(x, (size_t) n * sizeof(double), dev));
    CK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    nvtxRangePushA(mode);
    CK(cudaEventRecord(t0));
    Res r = solve(A, b, x, n, K, use_graph);
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
    nvtxRangePop();
    float ms; cudaEventElapsedTime(&ms, t0, t1);
    printf("%d,%s,%d,%d,%.6f,%.6f,%ld\n", n, mode, K, r.iter, r.err, ms, r.launches);
    cudaFree(A); cudaFree(b); cudaFree(x);
    return 0;
}
