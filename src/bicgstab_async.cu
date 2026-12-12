// bicgstab_async.cu — Phase 5, steps 1-3: removing the host/device serialization from the paper's solver.
//
// Usage: ./bicgstab_async N MODE [K]
//   MODE nostreams : the paper's GPU solver, verbatim (reference)
//        streams   : the paper's 5-stream solver, verbatim (reference)
//        events    : step 1 — paper's stream mapping, but no cudaDeviceSynchronize() after SpMV;
//                    cross-stream dependencies (incl. the 3 races T7->T8, T14->T16, T27->T3/T14)
//                    expressed with events. Dot products still return to the host (blocking).
//        async1    : step 2 — cuBLAS device pointer mode: dot results and the scalar updates
//                    (beta, alpha, omega, err) stay on the GPU; the host checks convergence every
//                    K iterations. Single stream.
//        async     : step 3 — as async1, on 3 streams with an explicit dependency graph.
//   K  convergence-check interval for async1/async (default 1 = check every iteration).
//
// Arithmetic is identical to the paper's code in every mode (same kernels, same operation order,
// same SpMV that accumulates into its output), so iteration counts are comparable. With K > 1 the
// solver may run up to K-1 iterations past convergence; it reports the convergence iteration and
// error (as the paper's code does) and, separately, the number of iterations executed.
// A, b, x are prefetched to the GPU before the timer starts (patch 04 behaviour) in every mode.
//
// Output (CSV): N,mode,K,iter,err,ms,executed
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <utility>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nvToolsExt.h>

#define MAX_ITER 1000
#define TOL_CUDA 1e-6
#ifndef SEED
#define SEED 10
#endif

static void cublasCheck(cublasStatus_t e, int line) {
    if (e != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS failure line %d: %s\n", line, cublasGetStatusString(e)); exit(1); }
}
static void cudaCheck(cudaError_t e, int line) {
    if (e != cudaSuccess) { printf("CUDA failure line %d: %s\n", line, cudaGetErrorString(e)); exit(1); }
}
#define CB(x) cublasCheck((x), __LINE__)
#define CK(x) cudaCheck((x), __LINE__)

// ---------------------------------------------------------------- kernels shared by all modes (as in the paper)
__global__ void mat_vec_hepta_cuda_kernel(double *A, double *x, double *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        for (int j = 0; j < 7; j++) {
            int k = i + 3 - j;
            if (k < 0 || k >= n) continue;
            atomicAdd(&y[k], A[i * 7 + j] * x[i]);
        }
    }
}

__global__ void cuda_init(double *x, double *r, double *r0, double *p, double *s, double *t, double *v, double *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = p[i] = s[i] = t[i] = v[i] = 0.0;
        r[i] = r0[i] = b[i];
    }
}

static inline int blocks_for(int n) { return (n + 255) / 256; }

// The paper's SpMV wrapper: launch, then wait for the WHOLE device.
static void spmv_paper(double *A, double *x, double *y, int n, cudaStream_t st = NULL) {
    if (st != NULL) mat_vec_hepta_cuda_kernel<<<blocks_for(n), 256, 0, st>>>(A, x, y, n);
    else            mat_vec_hepta_cuda_kernel<<<blocks_for(n), 256>>>(A, x, y, n);
    CK(cudaDeviceSynchronize());
}

// Steps 1-3: launch only; ordering comes from the stream (and events).
static void spmv_async(double *A, double *x, double *y, int n, cudaStream_t st) {
    mat_vec_hepta_cuda_kernel<<<blocks_for(n), 256, 0, st>>>(A, x, y, n);
}

struct Vecs { double *r, *r0, *p, *s, *t, *v, *tmp; };

static Vecs alloc_and_init(double *b, double *x, int n) {
    Vecs w;
    double **all[] = {&w.r, &w.r0, &w.p, &w.s, &w.t, &w.v, &w.tmp};
    for (double **q : all) CK(cudaMalloc(q, n * sizeof(double)));
    cuda_init<<<blocks_for(n), 256>>>(x, w.r, w.r0, w.p, w.s, w.t, w.v, b, n);
    CK(cudaDeviceSynchronize());
    return w;
}
static void free_vecs(Vecs &w) {
    double *all[] = {w.r, w.r0, w.p, w.s, w.t, w.v, w.tmp};
    for (double *q : all) CK(cudaFree(q));
}

struct Result { int iter; double err; int executed; };

// ================================================================ reference 1: the paper's GPU solver (no streams)
static Result solve_paper_nostreams(double *A, double *b, double *x, int n) {
    Vecs w = alloc_and_init(b, x, n);
    double alpha = 1.0, omega = 1.0, rho = 1.0, rho_prev, beta, err = 0.0, err_prev;
    cublasHandle_t h; CB(cublasCreate(&h));
    int k;
    for (k = 0; k < MAX_ITER; k++) {
        rho_prev = rho; rho = 0.0;
        CB(cublasDdot(h, n, w.r0, 1, w.r, 1, &rho));
        beta = (rho / rho_prev) * (alpha / omega);
        double nomega = -omega;
        CB(cublasDaxpy(h, n, &nomega, w.v, 1, w.p, 1));
        CB(cublasDcopy(h, n, w.r, 1, w.tmp, 1));
        CB(cublasDaxpy(h, n, &beta, w.p, 1, w.tmp, 1));
        CB(cublasDcopy(h, n, w.tmp, 1, w.p, 1));
        CK(cudaDeviceSynchronize());
        spmv_paper(A, w.p, w.v, n);
        alpha = 0.0;
        CB(cublasDdot(h, n, w.r0, 1, w.v, 1, &alpha));
        alpha = rho / alpha;
        CB(cublasDcopy(h, n, w.r, 1, w.s, 1));
        double nalpha = -alpha;
        CB(cublasDaxpy(h, n, &nalpha, w.v, 1, w.s, 1));
        CK(cudaDeviceSynchronize());
        spmv_paper(A, w.s, w.t, n);
        omega = 0.0;
        CB(cublasDdot(h, n, w.t, 1, w.s, 1, &omega));
        double temp = 0.0;
        CB(cublasDdot(h, n, w.t, 1, w.t, 1, &temp));
        omega = omega / temp;
        CB(cublasDaxpy(h, n, &alpha, w.p, 1, x, 1));
        CB(cublasDaxpy(h, n, &omega, w.s, 1, x, 1));
        nomega = -omega;
        CB(cublasDcopy(h, n, w.s, 1, w.r, 1));
        CB(cublasDaxpy(h, n, &nomega, w.t, 1, w.r, 1));
        err_prev = err; err = 0.0;
        CB(cublasDdot(h, n, x, 1, x, 1, &err));
        err = sqrt(err);
        if (fabs(err - err_prev) < TOL_CUDA) break;
    }
    CB(cublasDestroy(h)); free_vecs(w);
    return {k, err, k + 1};
}

// ================================================================ reference 2: the paper's 5-stream solver (verbatim logic)
static Result solve_paper_streams(double *A, double *b, double *x, int n) {
    Vecs w = alloc_and_init(b, x, n);
    double alpha = 1.0, omega = 1.0, rho = 1.0, rho_prev, beta, err = 0.0, err_prev;
    cublasHandle_t h; CB(cublasCreate(&h));
    cudaStream_t s1, s2, s3, s4, s5; cudaEvent_t es16, es17;
    for (cudaStream_t *q : {&s1, &s2, &s3, &s4, &s5}) CK(cudaStreamCreate(q));
    CK(cudaEventCreate(&es16)); CK(cudaEventCreate(&es17));
    int k;
    for (k = 0; k < MAX_ITER; k++) {
        rho_prev = rho; rho = 0.0;
        CB(cublasSetStream(h, s1)); CB(cublasDdot(h, n, w.r0, 1, w.r, 1, &rho)); CK(cudaStreamSynchronize(s1));      // T3
        beta = (rho / rho_prev) * (alpha / omega);                                                                   // T4
        double nomega = -omega;                                                                                      // T5
        CB(cublasSetStream(h, s2)); CB(cublasDaxpy(h, n, &nomega, w.v, 1, w.p, 1));                                  // T6
        CB(cublasSetStream(h, s4)); CB(cublasDcopy(h, n, w.r, 1, w.tmp, 1));                                         // T7
        CB(cublasSetStream(h, s2)); CB(cublasDaxpy(h, n, &beta, w.p, 1, w.tmp, 1));                                  // T8 (races T7)
        CB(cublasDcopy(h, n, w.tmp, 1, w.p, 1));                                                                     // T9
        spmv_paper(A, w.p, w.v, n, s2);                                                                              // T10
        alpha = 0.0;
        CB(cublasDdot(h, n, w.r0, 1, w.v, 1, &alpha)); CK(cudaStreamSynchronize(s2));                                // T12
        alpha = rho / alpha;                                                                                         // T13
        CB(cublasSetStream(h, s5)); CB(cublasDcopy(h, n, w.r, 1, w.s, 1));                                           // T14
        double nalpha = -alpha;                                                                                      // T15
        CB(cublasSetStream(h, s2)); CB(cublasDaxpy(h, n, &nalpha, w.v, 1, w.s, 1)); CK(cudaEventRecord(es16, s2));   // T16 (races T14)
        spmv_paper(A, w.s, w.t, n, s2); CK(cudaEventRecord(es17, s2));                                               // T17
        omega = 0.0;
        CB(cublasDdot(h, n, w.t, 1, w.s, 1, &omega));                                                                // T19
        double temp = 0.0;
        CB(cublasSetStream(h, s3)); CK(cudaStreamWaitEvent(s3, es17));
        CB(cublasDdot(h, n, w.t, 1, w.t, 1, &temp)); CK(cudaStreamSynchronize(s3));                                  // T21
        omega = omega / temp;                                                                                        // T22
        CB(cublasDaxpy(h, n, &alpha, w.p, 1, x, 1));                                                                 // T23
        CB(cublasDaxpy(h, n, &omega, w.s, 1, x, 1));                                                                 // T24
        nomega = -omega;                                                                                             // T25
        CK(cudaStreamWaitEvent(s3, es16)); CB(cublasDcopy(h, n, w.s, 1, w.r, 1)); CK(cudaStreamSynchronize(s3));     // T26
        CB(cublasSetStream(h, s4)); CB(cublasDaxpy(h, n, &nomega, w.t, 1, w.r, 1));                                  // T27
        err_prev = err; err = 0.0;
        CB(cublasSetStream(h, s3)); CB(cublasDdot(h, n, x, 1, x, 1, &err)); CK(cudaStreamSynchronize(s3));          // T30
        err = sqrt(err);
        if (fabs(err - err_prev) < TOL_CUDA) break;
    }
    CK(cudaDeviceSynchronize());
    for (cudaStream_t q : {s1, s2, s3, s4, s5}) CK(cudaStreamDestroy(q));
    CK(cudaEventDestroy(es16)); CK(cudaEventDestroy(es17));
    CB(cublasDestroy(h)); free_vecs(w);
    return {k, err, k + 1};
}

// ================================================================ step 1: same stream mapping, events instead of device syncs
static Result solve_events(double *A, double *b, double *x, int n) {
    Vecs w = alloc_and_init(b, x, n);
    double alpha = 1.0, omega = 1.0, rho = 1.0, rho_prev, beta, err = 0.0, err_prev;
    cublasHandle_t h; CB(cublasCreate(&h));
    cudaStream_t s1, s2, s3, s4, s5;
    cudaEvent_t e7, e14, e16, e17, e27;
    for (cudaStream_t *q : {&s1, &s2, &s3, &s4, &s5}) CK(cudaStreamCreateWithFlags(q, cudaStreamNonBlocking));
    for (cudaEvent_t *q : {&e7, &e14, &e16, &e17, &e27}) CK(cudaEventCreateWithFlags(q, cudaEventDisableTiming));
    CK(cudaEventRecord(e27, s4));                                         // "r is final" (initially true)
    int k;
    for (k = 0; k < MAX_ITER; k++) {
        rho_prev = rho; rho = 0.0;
        CK(cudaStreamWaitEvent(s1, e27));                                 // race fix: T3 reads r written by T27
        CB(cublasSetStream(h, s1)); CB(cublasDdot(h, n, w.r0, 1, w.r, 1, &rho));                 // T3 (blocks host on s1)
        beta = (rho / rho_prev) * (alpha / omega);
        double nomega = -omega;
        CB(cublasSetStream(h, s2)); CB(cublasDaxpy(h, n, &nomega, w.v, 1, w.p, 1));              // T6
        CB(cublasSetStream(h, s4)); CB(cublasDcopy(h, n, w.r, 1, w.tmp, 1)); CK(cudaEventRecord(e7, s4));  // T7
        CK(cudaStreamWaitEvent(s2, e7));                                  // race fix: T8 reads tmp
        CB(cublasSetStream(h, s2)); CB(cublasDaxpy(h, n, &beta, w.p, 1, w.tmp, 1));              // T8
        CB(cublasDcopy(h, n, w.tmp, 1, w.p, 1));                                                  // T9
        spmv_async(A, w.p, w.v, n, s2);                                                           // T10 (no device sync)
        alpha = 0.0;
        CB(cublasDdot(h, n, w.r0, 1, w.v, 1, &alpha));                                            // T12 (blocks host on s2)
        alpha = rho / alpha;
        CK(cudaStreamWaitEvent(s5, e27));                                 // race fix: T14 reads r
        CB(cublasSetStream(h, s5)); CB(cublasDcopy(h, n, w.r, 1, w.s, 1)); CK(cudaEventRecord(e14, s5));   // T14
        double nalpha = -alpha;
        CK(cudaStreamWaitEvent(s2, e14));                                 // race fix: T16 updates s
        CB(cublasSetStream(h, s2)); CB(cublasDaxpy(h, n, &nalpha, w.v, 1, w.s, 1)); CK(cudaEventRecord(e16, s2));  // T16
        spmv_async(A, w.s, w.t, n, s2); CK(cudaEventRecord(e17, s2));                            // T17
        omega = 0.0;
        CB(cublasDdot(h, n, w.t, 1, w.s, 1, &omega));                                             // T19 (blocks host on s2)
        double temp = 0.0;
        CK(cudaStreamWaitEvent(s3, e17));
        CB(cublasSetStream(h, s3)); CB(cublasDdot(h, n, w.t, 1, w.t, 1, &temp));                 // T21 (blocks host on s3)
        omega = omega / temp;
        CB(cublasDaxpy(h, n, &alpha, w.p, 1, x, 1));                                              // T23 (s3; p final: s2 drained by T19)
        CB(cublasDaxpy(h, n, &omega, w.s, 1, x, 1));                                              // T24
        nomega = -omega;
        CK(cudaStreamWaitEvent(s4, e16));                                 // r = s needs final s; s4 orders T26 before T27
        CB(cublasSetStream(h, s4)); CB(cublasDcopy(h, n, w.s, 1, w.r, 1));                       // T26
        CB(cublasDaxpy(h, n, &nomega, w.t, 1, w.r, 1)); CK(cudaEventRecord(e27, s4));            // T27 (t final: s2 drained)
        err_prev = err; err = 0.0;
        CB(cublasSetStream(h, s3)); CB(cublasDdot(h, n, x, 1, x, 1, &err));                     // T30 (blocks host on s3)
        err = sqrt(err);
        if (fabs(err - err_prev) < TOL_CUDA) break;
    }
    CK(cudaDeviceSynchronize());
    for (cudaStream_t q : {s1, s2, s3, s4, s5}) CK(cudaStreamDestroy(q));
    for (cudaEvent_t q : {e7, e14, e16, e17, e27}) CK(cudaEventDestroy(q));
    CB(cublasDestroy(h)); free_vecs(w);
    return {k, err, k + 1};
}

// ================================================================ steps 2-3: scalars stay on the GPU
struct Scalars {
    double rho, rho_prev, alpha, omega, beta, nomega, nalpha;   // solver scalars
    double aden, onum, temp, errsq;                             // dot-product outputs
    double err, err_prev, err_conv;                             // convergence
    int done, kconv;
};

// One thread each: the paper's CPU-side scalar tasks (T4/T5, T13/T15, T22/T25, T28-T32), same arithmetic.
__global__ void k_beta(Scalars *c)  { c->beta = (c->rho / c->rho_prev) * (c->alpha / c->omega); c->nomega = -c->omega; }
__global__ void k_alpha(Scalars *c) { c->alpha = c->rho / c->aden; c->nalpha = -c->alpha; }
__global__ void k_omega(Scalars *c) { c->omega = c->onum / c->temp; c->nomega = -c->omega; }
__global__ void k_err(Scalars *c, int k) {
    c->err_prev = c->err;
    c->err = sqrt(c->errsq);
    c->rho_prev = c->rho;                                       // T1 of the next iteration
    if (!c->done && fabs(c->err - c->err_prev) < TOL_CUDA) { c->done = 1; c->kconv = k; c->err_conv = c->err; }
}

static Result solve_async(double *A, double *b, double *x, int n, int K, bool multi) {
    Vecs w = alloc_and_init(b, x, n);
    Scalars *c, *hc;
    CK(cudaMalloc(&c, sizeof(Scalars)));
    CK(cudaMallocHost(&hc, sizeof(Scalars)));
    Scalars init = {};
    init.rho = init.rho_prev = init.alpha = init.omega = 1.0;
    CK(cudaMemcpy(c, &init, sizeof(Scalars), cudaMemcpyHostToDevice));

    // M carries the critical path; A and B take the independent work (aliases of M in single-stream mode).
    cudaStream_t sM, sA, sB;
    CK(cudaStreamCreateWithFlags(&sM, cudaStreamNonBlocking));
    if (multi) { CK(cudaStreamCreateWithFlags(&sA, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&sB, cudaStreamNonBlocking)); }
    else { sA = sB = sM; }
    cublasHandle_t hM, hA, hB;                                  // one handle per stream (no shared workspace)
    for (auto pr : {std::make_pair(&hM, sM), std::make_pair(&hA, sA), std::make_pair(&hB, sB)}) {
        CB(cublasCreate(pr.first));
        CB(cublasSetStream(*pr.first, pr.second));
        CB(cublasSetPointerMode(*pr.first, CUBLAS_POINTER_MODE_DEVICE));
    }
    cudaEvent_t evStart, ev7, ev14, evAlpha, ev17, ev21, evOmega, evX;
    for (cudaEvent_t *q : {&evStart, &ev7, &ev14, &evAlpha, &ev17, &ev21, &evOmega, &evX})
        CK(cudaEventCreateWithFlags(q, cudaEventDisableTiming));

    int k = 0;
    while (k < MAX_ITER) {
        int batch = (MAX_ITER - k < K) ? MAX_ITER - k : K;
        for (int j = 0; j < batch; j++, k++) {
            CK(cudaEventRecord(evStart, sM));                   // everything from the previous iteration is joined on M
            CK(cudaStreamWaitEvent(sA, evStart));
            CK(cudaStreamWaitEvent(sB, evStart));
            CB(cublasDdot(hM, n, w.r0, 1, w.r, 1, &c->rho));                      // T3
            k_beta<<<1, 1, 0, sM>>>(c);                                           // T4-T5
            CB(cublasDcopy(hA, n, w.r, 1, w.tmp, 1)); CK(cudaEventRecord(ev7, sA));   // T7   (A, overlaps T3-T6)
            CB(cublasDaxpy(hM, n, &c->nomega, w.v, 1, w.p, 1));                   // T6
            CK(cudaStreamWaitEvent(sM, ev7));
            CB(cublasDaxpy(hM, n, &c->beta, w.p, 1, w.tmp, 1));                   // T8
            CB(cublasDcopy(hM, n, w.tmp, 1, w.p, 1));                             // T9
            CB(cublasDcopy(hA, n, w.r, 1, w.s, 1)); CK(cudaEventRecord(ev14, sA));    // T14  (A, overlaps T6-T13)
            spmv_async(A, w.p, w.v, n, sM);                                       // T10
            CB(cublasDdot(hM, n, w.r0, 1, w.v, 1, &c->aden));                     // T12
            k_alpha<<<1, 1, 0, sM>>>(c); CK(cudaEventRecord(evAlpha, sM));        // T13, T15
            CK(cudaStreamWaitEvent(sB, evAlpha));
            CB(cublasDaxpy(hB, n, &c->alpha, w.p, 1, x, 1));                      // T23  (B, overlaps T16-T17)
            CK(cudaStreamWaitEvent(sM, ev14));
            CB(cublasDaxpy(hM, n, &c->nalpha, w.v, 1, w.s, 1));                   // T16
            spmv_async(A, w.s, w.t, n, sM); CK(cudaEventRecord(ev17, sM));        // T17
            CK(cudaStreamWaitEvent(sB, ev17));
            CB(cublasDdot(hB, n, w.t, 1, w.t, 1, &c->temp)); CK(cudaEventRecord(ev21, sB));   // T21 (B, overlaps T19)
            CB(cublasDdot(hM, n, w.t, 1, w.s, 1, &c->onum));                      // T19
            CK(cudaStreamWaitEvent(sM, ev21));
            k_omega<<<1, 1, 0, sM>>>(c); CK(cudaEventRecord(evOmega, sM));        // T22, T25
            CK(cudaStreamWaitEvent(sB, evOmega));
            CB(cublasDaxpy(hB, n, &c->omega, w.s, 1, x, 1));                      // T24  (B, overlaps T26-T27)
            CB(cublasDdot(hB, n, x, 1, x, 1, &c->errsq)); CK(cudaEventRecord(evX, sB));       // T30
            CB(cublasDcopy(hM, n, w.s, 1, w.r, 1));                               // T26
            CB(cublasDaxpy(hM, n, &c->nomega, w.t, 1, w.r, 1));                   // T27
            CK(cudaStreamWaitEvent(sM, evX));
            k_err<<<1, 1, 0, sM>>>(c, k);                                         // T28-T32 (+T1)
        }
        CK(cudaMemcpyAsync(hc, c, sizeof(Scalars), cudaMemcpyDeviceToHost, sM));   // the only host wait: once per K iterations
        CK(cudaStreamSynchronize(sM));
        if (hc->done) break;
    }
    CK(cudaDeviceSynchronize());
    Result res = hc->done ? Result{hc->kconv, hc->err_conv, k} : Result{k - 1, hc->err, k};

    for (cudaEvent_t q : {evStart, ev7, ev14, evAlpha, ev17, ev21, evOmega, evX}) CK(cudaEventDestroy(q));
    for (cublasHandle_t q : {hM, hA, hB}) CB(cublasDestroy(q));
    CK(cudaStreamDestroy(sM));
    if (multi) { CK(cudaStreamDestroy(sA)); CK(cudaStreamDestroy(sB)); }
    CK(cudaFree(c)); CK(cudaFreeHost(hc)); free_vecs(w);
    return res;
}

// ================================================================ main (same data generation as the paper's code)
static void init(double *A_hepta, double *b, double *x, int n) {
    srand(SEED);                                                // the paper's OpenMP code uses srand(10)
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
    if (argc < 3) { fprintf(stderr, "usage: %s N MODE(nostreams|streams|events|async1|async) [K]\n", argv[0]); return 1; }
    int n = atoi(argv[1]);
    const char *mode = argv[2];
    int K = argc > 3 ? atoi(argv[3]) : 1;
    if (K < 1) K = 1;

    double *A, *b, *x;
    CK(cudaMallocManaged(&A, (size_t) n * 7 * sizeof(double)));
    CK(cudaMallocManaged(&b, (size_t) n * sizeof(double)));
    CK(cudaMallocManaged(&x, (size_t) n * sizeof(double)));
    init(A, b, x, n);

    int dev; CK(cudaGetDevice(&dev));                           // data on the GPU before the timer (patch 04)
    CK(cudaMemPrefetchAsync(A, (size_t) n * 7 * sizeof(double), dev));
    CK(cudaMemPrefetchAsync(b, (size_t) n * sizeof(double), dev));
    CK(cudaMemPrefetchAsync(x, (size_t) n * sizeof(double), dev));
    CK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    nvtxRangePushA(mode);
    CK(cudaEventRecord(t0));
    Result r;
    if      (!strcmp(mode, "nostreams")) r = solve_paper_nostreams(A, b, x, n);
    else if (!strcmp(mode, "streams"))   r = solve_paper_streams(A, b, x, n);
    else if (!strcmp(mode, "events"))    r = solve_events(A, b, x, n);
    else if (!strcmp(mode, "async1"))    r = solve_async(A, b, x, n, K, false);
    else if (!strcmp(mode, "async"))     r = solve_async(A, b, x, n, K, true);
    else { fprintf(stderr, "unknown mode %s\n", mode); return 1; }
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
    nvtxRangePop();
    float ms; cudaEventElapsedTime(&ms, t0, t1);

    printf("%d,%s,%d,%d,%.6f,%.6f,%d\n", n, mode, K, r.iter, r.err, ms, r.executed);
    cudaFree(A); cudaFree(b); cudaFree(x);
    return 0;
}
