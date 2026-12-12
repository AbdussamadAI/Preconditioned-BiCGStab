#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <nvToolsExt.h>
#include <sys/time.h>

// repro patch 01: same defaults as upstream; opt out with -DDISABLE_PREFETCHING,
// -DDISABLE_CUDA_STREAMS (GPU w/o streams) or -DWITH_SEQUENTIAL (also run CPU + check)
#ifndef DISABLE_PREFETCHING
#define PREFETCHING
#endif
#ifndef DISABLE_CUDA_STREAMS
#define CUDA_STREAMS
#endif
#ifndef WITH_SEQUENTIAL
#define NO_SEQUENTIAL
#endif

#define ITER 10
#define MAX_ITER 1000
#define TOL 1e-6
#define TOL_CUDA 1e-6

#define TYPE double
//#define FLOAT
#define DOUBLE

//Initialization Constants
#define GPU_INIT 0
#define CPU_INIT 1
#define BOTH_INIT 2

void mat_vec_hepta(TYPE *A, TYPE *x, TYPE *y, int n){
    int i,j,k;
    for(i=0; i<n; i++){
        for(j=0; j<7; j++){
            k = i+3-j;
            if(k<0 || k>=n) continue;
            y[k] += A[i*7+j] * x[i];
        }
    }
}

void bicgstab_hepta(TYPE *A, TYPE *b, TYPE *x, int n) {
    TYPE *r, *r0, *p, *s, *t, *v;
    TYPE alpha, beta, omega, rho, rho_prev, err=0.0, err_prev;
    int i, k;

    r = (TYPE*) malloc(n * sizeof(TYPE));
    r0 = (TYPE*) malloc(n * sizeof(TYPE));
    p = (TYPE*) malloc(n * sizeof(TYPE));
    s = (TYPE*) malloc(n * sizeof(TYPE));
    t = (TYPE*) malloc(n * sizeof(TYPE));
    v = (TYPE*) malloc(n * sizeof(TYPE));

    for (i = 0; i < n; i++) {
        x[i] = 0.0; // x initial guess, Step 1
        r[i] = b[i]; // Step 2
        r0[i] = b[i]; // Step 3
        // Step 5
        p[i] = 0.0;
        s[i] = 0.0;
        t[i] = 0.0;
        v[i] = 0.0;
    }

    // Step 4
    rho = 1.0;
    alpha = 1.0;
    omega = 1.0;

    for (k = 0; k < MAX_ITER; k++) { // Step 6
        rho_prev = rho;
        rho = 0.0;

        // Step 7
        for(i=0; i<n; i++){
            rho += r0[i] * r[i];
        }

        beta = (rho / rho_prev) * (alpha / omega); // Step 8, B CURRENT ISSUE IS HERE

        // Step 9
        for (i = 0; i < n; i++) {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }

        nvtxRangePushA("mat_vec_hepta");
        // Step 10
        mat_vec_hepta(A, p, v, n);
        nvtxRangePop();

        // Step 11
        alpha = 0.0;
        for(i=0; i<n; i++){
            alpha += r0[i] * v[i];
        }
        alpha = rho / alpha;

        // Step 12
        for(i=0; i<n; i++){
            s[i] = r[i] - alpha * v[i];
        }

        nvtxRangePushA("mat_vec_hepta");
        // Step 13
        mat_vec_hepta(A, s, t, n);
        nvtxRangePop();

        // Step 14
        omega = 0.0;
        for(i=0; i<n; i++){
            omega += t[i] * s[i];
        }
        TYPE temp = 0.0;
        for(i=0; i<n; i++){
            temp += t[i] * t[i];
        }
        omega = omega / temp;

        // Step 15
        for(i=0; i<n; i++){
            x[i] += alpha * p[i] + omega * s[i];
            r[i] = s[i] - omega * t[i];
        }

        // Step 16
        err_prev = err;
        err = 0.0;
        for(i=0; i<n; i++){
            err += x[i] * x[i];
        }
        err = sqrt(err);
        if (fabs(err-err_prev) < TOL) {
            break;
        }
    }

    printf("%d,%d,%.6f,", n, k, err);

    free(r);
    free(r0);
    free(p);
    free(s);
    free(t);
    free(v);
}

void cublasCheck(cublasStatus_t e, int line=__LINE__) {
    if (e != CUBLAS_STATUS_SUCCESS) {
        printf("cuBLAS failure %s:%d: '%d': %s\n", __FILE__, line, e, cublasGetStatusString(e));
        exit(0);
    }
}

void cudaCheck(cudaError_t e, int line=__LINE__) {
    if (e != cudaSuccess) {
        printf("CUDA failure %s:%d: '%s'\n", __FILE__, line, cudaGetErrorString(e));
        exit(0);
    }
}
__global__ void mat_vec_hepta_cuda_kernel(TYPE *A, TYPE *x, TYPE *y, int n){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j, k;
    if(i<n){
        for(j=0; j<7; j++){
            k = i+3-j;
            if(k<0 || k>=n) continue;
            atomicAdd(&y[k], A[i*7+j] * x[i]);
        }
    }
}

void mat_vec_hepta_cuda(TYPE *A, TYPE *x, TYPE *y, int n, cudaStream_t st=NULL){
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    if (st != NULL) {
        mat_vec_hepta_cuda_kernel<<<blocksPerGrid, threadsPerBlock, 0, st>>>(A, x, y, n);
    } else {
        mat_vec_hepta_cuda_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, x, y, n);
    }
    cudaCheck(cudaDeviceSynchronize());

}

#ifdef DOUBLE
__global__ void cuda_init(double *x, double *r, double *r0, double *p, double *s, double *t, double *v, double *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = p[i] = s[i] = t[i] = v[i] = 0.0;
        r[i] = r0[i] = b[i];
    }
}

void bicgstab_hepta_cuda(double *A, double *b, double *x, int n, int iter=MAX_ITER) {
    double *r, *r0, *p, *s, *t, *v, *tmp;
    double alpha, beta, omega, rho, rho_prev, err=0.0, err_prev;

    nvtxRangePushA("cuda memory allocation and deallocation");
    cudaCheck(cudaMalloc(&r, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&r0, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&p, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&s, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&t, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&v, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&tmp, n * sizeof(double)), __LINE__);
    nvtxRangePop();

    nvtxRangePushA("cuda init");

    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    cuda_init<<<blocksPerGrid, threadsPerBlock>>>(x, r, r0, p, s, t, v, b, n);
    cudaCheck(cudaDeviceSynchronize());
    nvtxRangePop();

    // Step 4
    rho = 1.0;
    alpha = 1.0;
    omega = 1.0;

    nvtxRangePushA("cublas");
    cublasHandle_t handle;
    cublasCheck(cublasCreate(&handle), __LINE__);
    nvtxRangePop();

    int k;
    for (k = 0; k < iter; k++) {
        rho_prev = rho;
        rho = 0.0;

        nvtxRangePushA("cublas");

        // Step 7
        cublasCheck(cublasDdot(handle, n, r0, 1, r, 1, &rho), __LINE__); //rho = r0 * r, A

        beta = (rho / rho_prev) * (alpha / omega); // Step 8

        // Step 9
        double nomega = -omega;
        cublasCheck(cublasDaxpy(handle, n, &nomega, v, 1, p, 1), __LINE__); // p = p - omega * v, B
        cublasCheck(cublasDcopy(handle, n, r, 1, tmp, 1), __LINE__); // tmp = r, C

        cublasCheck(cublasDaxpy(handle, n, &beta, p, 1, tmp, 1), __LINE__); // tmp = tmp + beta * p, D
        cublasCheck(cublasDcopy(handle, n, tmp, 1, p, 1), __LINE__); // p = tmp
        cudaCheck(cudaDeviceSynchronize());
        nvtxRangePop();

        nvtxRangePushA("mat_vec_hepta_cuda");
        // Step 10
        mat_vec_hepta_cuda(A, p, v, n); // v = A * p
        nvtxRangePop();

        nvtxRangePushA("cublas");
        // Step 11
        alpha = 0.0;
        cublasCheck(cublasDdot(handle, n, r0, 1, v, 1, &alpha), __LINE__); // alpha = r0 * v
        alpha = rho / alpha;

        // Step 12
        cublasCheck(cublasDcopy(handle, n, r, 1, s, 1), __LINE__); // s = r
        double nalpha = -alpha;
        cublasCheck(cublasDaxpy(handle, n, &nalpha, v, 1, s, 1), __LINE__); // s = s - alpha * v
        cudaCheck(cudaDeviceSynchronize()); 
        nvtxRangePop(); 

        nvtxRangePushA("mat_vec_hepta_cuda");
        // Step 13
        mat_vec_hepta_cuda(A, s, t, n); // t = A * s
        nvtxRangePop();

        nvtxRangePushA("cublas");
        // Step 14
        omega = 0.0;
        cublasCheck(cublasDdot(handle, n, t, 1, s, 1, &omega), __LINE__); // omega = t * s
        double temp = 0.0;
        cublasCheck(cublasDdot(handle, n, t, 1, t, 1, &temp), __LINE__); // temp = t * t
        omega = omega / temp;

        // Step 15
        cublasCheck(cublasDaxpy(handle, n, &alpha, p, 1, x, 1), __LINE__); // x = x + alpha * p
        cublasCheck(cublasDaxpy(handle, n, &omega, s, 1, x, 1), __LINE__); // x = x + omega * s
        nomega = -omega;
        cublasCheck(cublasDcopy(handle, n, s, 1, r, 1), __LINE__); // r = s
        cublasCheck(cublasDaxpy(handle, n, &nomega, t, 1, r, 1), __LINE__); // r = r - omega * t

        // Step 16
        err_prev = err;
        err = 0.0;
        cublasCheck(cublasDdot(handle, n, x, 1, x, 1, &err), __LINE__); // err = x * x
        err = sqrt(err);
        if (fabs(err - err_prev) < TOL_CUDA) {
            break;
        }
        nvtxRangePop();
        
    }

    printf("%d,%.6f,", k, err);

    nvtxRangePushA("cuda memory allocation and deallocation");
    cudaCheck(cudaFree(r));
    cudaCheck(cudaFree(r0));
    cudaCheck(cudaFree(p));
    cudaCheck(cudaFree(s));
    cudaCheck(cudaFree(t));
    cudaCheck(cudaFree(v));
    cudaCheck(cudaFree(tmp));
    nvtxRangePop();

    cublasCheck(cublasDestroy(handle), __LINE__);
}

void bicgstab_hepta_cudastreams(double *A, double *b, double *x, int n) {
    double *r, *r0, *p, *s, *t, *v, *tmp;
    double alpha, beta, omega, rho, rho_prev, err=0.0, err_prev;

    nvtxRangePushA("cudastreams: cuda memory allocation and deallocation");
    cudaCheck(cudaMalloc(&r, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&r0, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&p, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&s, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&t, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&v, n * sizeof(double)), __LINE__);
    cudaCheck(cudaMalloc(&tmp, n * sizeof(double)), __LINE__);
    nvtxRangePop();

    nvtxRangePushA("cudastreams: cuda init");

    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    cuda_init<<<blocksPerGrid, threadsPerBlock>>>(x, r, r0, p, s, t, v, b, n);
    cudaCheck(cudaDeviceSynchronize());
    nvtxRangePop();

    // Step 4
    rho = 1.0;
    alpha = 1.0;
    omega = 1.0;

    nvtxRangePushA("cudastreams: cublas");
    cublasHandle_t handle;
    cudaStream_t s1, s2, s3, s4, s5;
    cudaEvent_t es17, es16;
    cublasCheck(cublasCreate(&handle), __LINE__);
    cudaCheck(cudaStreamCreate(&s1), __LINE__);
    cudaCheck(cudaStreamCreate(&s2), __LINE__);
    cudaCheck(cudaStreamCreate(&s3), __LINE__);
    cudaCheck(cudaStreamCreate(&s4), __LINE__);
    cudaCheck(cudaStreamCreate(&s5), __LINE__);
    cudaCheck(cudaEventCreate(&es17), __LINE__);
    cudaCheck(cudaEventCreate(&es16), __LINE__);
    nvtxRangePop();

    int k;
    for (k = 0; k < MAX_ITER; k++) {
//T1:
        rho_prev = rho;
//T2:
        rho = 0.0;

        nvtxRangePushA("cudastreams: cublas");
//T3:
        cublasCheck(cublasSetStream(handle, s1), __LINE__);
        cublasCheck(cublasDdot(handle, n, r0, 1, r, 1, &rho), __LINE__); //rho = r0 * r, A
        cudaCheck(cudaStreamSynchronize(s1));

//T4:
        beta = (rho / rho_prev) * (alpha / omega);
//T5:
        double nomega = -omega; // A
//T6:
        cublasCheck(cublasSetStream(handle, s2), __LINE__);
        cublasCheck(cublasDaxpy(handle, n, &nomega, v, 1, p, 1), __LINE__); // p = p - omega * v, B

//T7:
        cublasCheck(cublasSetStream(handle, s4), __LINE__);
        cublasCheck(cublasDcopy(handle, n, r, 1, tmp, 1), __LINE__); // tmp = r, A

//T8:
        cublasCheck(cublasSetStream(handle, s2), __LINE__);
        cublasCheck(cublasDaxpy(handle, n, &beta, p, 1, tmp, 1), __LINE__); // tmp = tmp + beta * p, C

//T9:
        cublasCheck(cublasDcopy(handle, n, tmp, 1, p, 1), __LINE__); // p = tmp, D

        nvtxRangePop();

        nvtxRangePushA("cudastreams: mat_vec_hepta_cuda");
//T10:
        mat_vec_hepta_cuda(A, p, v, n, s2); // v = A * p, E

        nvtxRangePop();

        nvtxRangePushA("cudastreams: cublas");
//T11:
        alpha = 0.0; // C
//T12:
        cublasCheck(cublasDdot(handle, n, r0, 1, v, 1, &alpha), __LINE__); // alpha = r0 * v, F
        cudaCheck(cudaStreamSynchronize(s2));

//T13:
        alpha = rho / alpha; // G

//T14:
        cublasCheck(cublasSetStream(handle, s5), __LINE__);
        cublasCheck(cublasDcopy(handle, n, r, 1, s, 1), __LINE__); // s = r, A

//T15:
        double nalpha = -alpha; // H
//T16:
         cublasCheck(cublasSetStream(handle, s2), __LINE__);
       cublasCheck(cublasDaxpy(handle, n, &nalpha, v, 1, s, 1), __LINE__); // s = s - alpha * v, I
       cudaCheck(cudaEventRecord(es16, s2));

        nvtxRangePop(); 

        nvtxRangePushA("cudastreams: mat_vec_hepta_cuda");
//T17:
        mat_vec_hepta_cuda(A, s, t, n, s2); // t = A * s, J
        cudaCheck(cudaEventRecord(es17, s2));

        nvtxRangePop();

        nvtxRangePushA("cudastreams: cublas");
//T18:
        omega = 0.0; // B
//T19:
        cublasCheck(cublasDdot(handle, n, t, 1, s, 1, &omega), __LINE__); // omega = t * s, K

//T20:
        double temp = 0.0; // A
//T21:
        cublasCheck(cublasSetStream(handle, s3), __LINE__);
        cudaCheck(cudaStreamWaitEvent(s3, es17));
        cublasCheck(cublasDdot(handle, n, t, 1, t, 1, &temp), __LINE__); // temp = t * t, K
        cudaCheck(cudaStreamSynchronize(s3));

//T22:
        omega = omega / temp; // L

//T23:
        cublasCheck(cublasDaxpy(handle, n, &alpha, p, 1, x, 1), __LINE__); // x = x + alpha * p, H

//T24:
        cublasCheck(cublasDaxpy(handle, n, &omega, s, 1, x, 1), __LINE__); // x = x + omega * s, M

//T25:
        nomega = -omega; // M
//T26:
        cudaCheck(cudaStreamWaitEvent(s3, es16));
        cublasCheck(cublasDcopy(handle, n, s, 1, r, 1), __LINE__); // r = s, J

        cudaCheck(cudaStreamSynchronize(s3));

//T27:
        cublasCheck(cublasSetStream(handle, s4), __LINE__);
        cublasCheck(cublasDaxpy(handle, n, &nomega, t, 1, r, 1), __LINE__); // r = r - omega * t, N

//T28:
        err_prev = err; // A
//T29:
        err = 0.0; // B
//T30:
        cublasCheck(cublasSetStream(handle, s3), __LINE__);
        cublasCheck(cublasDdot(handle, n, x, 1, x, 1, &err), __LINE__); // err = x * x, N
        cudaCheck(cudaStreamSynchronize(s3));

//T31:
        err = sqrt(err); // O
//T32:
        if (fabs(err - err_prev) < TOL_CUDA) { // P
            break;
        }
        nvtxRangePop();
    }

    cudaCheck(cudaEventDestroy(es17));
    cudaCheck(cudaEventDestroy(es16));
    cudaCheck(cudaStreamDestroy(s1));
    cudaCheck(cudaStreamDestroy(s2));
    cudaCheck(cudaStreamDestroy(s3));
    cudaCheck(cudaStreamDestroy(s4));
    cudaCheck(cudaStreamDestroy(s5));
    
    printf("%d,%.6f,", k, err);

    nvtxRangePushA("cudastreams: cuda memory allocation and deallocation");
    cudaCheck(cudaFree(r));
    cudaCheck(cudaFree(r0));
    cudaCheck(cudaFree(p));
    cudaCheck(cudaFree(s));
    cudaCheck(cudaFree(t));
    cudaCheck(cudaFree(v));
    cudaCheck(cudaFree(tmp));
    nvtxRangePop();

    cublasCheck(cublasDestroy(handle), __LINE__);
}
#endif

void check_result(TYPE *x, TYPE *y, int n){
    int i;
    for(i=0; i<n; i++){
        if(fabs(x[i]-y[i]) > TOL){
            printf("x[%d] = %.6f, y[%d] = %.6f\n", i, x[i], i, y[i]);
            return;
        }
    }
    printf("Correct!\n");
}

void init(TYPE *A_hepta, TYPE *b, TYPE *x_hepta, TYPE *x_hepta_cuda, int n, int device_init = BOTH_INIT) {
    int i, j, hi;
#ifdef SEED
    srand(SEED); // repro patch 02: opt-in seed; bicgstab_openmp.c uses srand(10)
#endif
    for (i = 0; i < n; i++) {
        b[i] = rand() / (TYPE) RAND_MAX;
        if (device_init == GPU_INIT) {
            x_hepta_cuda[i] = 0.0;
        } else if (device_init == CPU_INIT) {
            x_hepta[i] = 0.0;
        } else {
            x_hepta[i] = 0.0;
            x_hepta_cuda[i] = 0.0;
        }
        for (j = 0; j < 7; j++) {
            A_hepta[i*7+j] = 0.0;
        }
    }

    for (i = 0; i < n; i++) {
        for (j = 0; j < 7; j++) {
            hi = i + 3 - j;
            if (hi < 0 || hi >= n) continue;
            A_hepta[i*7+j] = rand() / (TYPE) RAND_MAX;
        }
    }
}


int main(int argc, char *argv[]) {

    int n = 1000000;
    if(argc > 1){
        n = atoi(argv[1]);
    }

    TYPE *b, *A_hepta, *x_hepta, *x_hepta_cuda;

    cudaCheck(cudaMallocManaged(&A_hepta, n * 7 * sizeof(TYPE)), __LINE__);
    cudaCheck(cudaMallocManaged(&b, n * sizeof(TYPE)), __LINE__);
    x_hepta = (TYPE*) malloc(n * sizeof(TYPE));
    cudaCheck(cudaMallocManaged(&x_hepta_cuda, n * sizeof(TYPE)), __LINE__);

    init(A_hepta, b, x_hepta, x_hepta_cuda, n);

    int deviceID;
    cudaGetDevice(&deviceID);

#ifdef PREFETCHING
    cudaCheck(cudaMemPrefetchAsync(A_hepta, n * 7 * sizeof(TYPE), deviceID));
    cudaCheck(cudaMemPrefetchAsync(b, n * sizeof(TYPE), deviceID));
    cudaCheck(cudaMemPrefetchAsync(x_hepta_cuda, n * sizeof(TYPE), deviceID));
#endif

#ifndef NO_SEQUENTIAL
    struct timeval start, end;

    nvtxRangePushA("bicgstab_hepta");
    gettimeofday(&start, NULL);
    bicgstab_hepta(A_hepta, b, x_hepta, n);
    gettimeofday(&end, NULL);
    double elapsedTime = (end.tv_sec - start.tv_sec) * 1000.0; // sec to ms
    elapsedTime += (end.tv_usec - start.tv_usec) / 1000.0; // us to ms
    nvtxRangePop();
    printf("%.6f,", elapsedTime);
#endif
    cudaEvent_t cuda_start, cuda_stop;
    cudaEventCreate(&cuda_start);
    cudaEventCreate(&cuda_stop);
    float milliseconds = 0;

#ifdef FIX_PREFETCH
    // repro patch 04: make A, b, x device-resident right before the timed GPU solve, whatever ran
    // before it (no prefetch at start-up, or the sequential CPU solver pulling pages back to the host),
    // so no managed-memory page migration falls inside the timed region.
    cudaCheck(cudaMemPrefetchAsync(A_hepta, n * 7 * sizeof(TYPE), deviceID), __LINE__);
    cudaCheck(cudaMemPrefetchAsync(b, n * sizeof(TYPE), deviceID), __LINE__);
    cudaCheck(cudaMemPrefetchAsync(x_hepta_cuda, n * sizeof(TYPE), deviceID), __LINE__);
    cudaCheck(cudaDeviceSynchronize(), __LINE__);
#endif

#ifndef CUDA_STREAMS

    nvtxRangePushA("bicgstab_hepta_cuda");
    cudaEventRecord(cuda_start);
    bicgstab_hepta_cuda(A_hepta, b, x_hepta_cuda, n);
    cudaCheck(cudaDeviceSynchronize(), __LINE__);
    cudaEventRecord(cuda_stop);
    cudaEventSynchronize(cuda_stop);
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, cuda_start, cuda_stop);
    nvtxRangePop();

#ifdef NO_SEQUENTIAL
    printf("%.6f\n", milliseconds);
#else
    printf("%.6f,", milliseconds);
    check_result(x_hepta, x_hepta_cuda, n);
#endif
#else
    // cudaCheck(cudaMemset(x_hepta_cuda, 0, n * sizeof(TYPE)), __LINE__);

    nvtxRangePushA("bicgstab_hepta_cudastreams");
    cudaEventRecord(cuda_start);
    bicgstab_hepta_cudastreams(A_hepta, b, x_hepta_cuda, n);
    cudaCheck(cudaDeviceSynchronize(), __LINE__);
    cudaEventRecord(cuda_stop);
    cudaEventSynchronize(cuda_stop);
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, cuda_start, cuda_stop);
    nvtxRangePop();
#ifdef NO_SEQUENTIAL
    printf("%.6f\n", milliseconds);
#else
    printf("%.6f,", milliseconds);
    check_result(x_hepta, x_hepta_cuda, n);
#endif
#endif
    cudaEventDestroy(cuda_start);
    cudaEventDestroy(cuda_stop);


    free(x_hepta);
    cudaFree(A_hepta);
    cudaFree(b);
    cudaFree(x_hepta_cuda);

    return 0;
}
