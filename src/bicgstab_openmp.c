#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <nvToolsExt.h>
#include <sys/time.h>
#include <omp.h>

int NUM_THREADS = 8;

//#define ENABLE_NVTX

#define MAX_ITER 1000
#define TOL 1e-6
#define TOL_CUDA 1e-6

#define TYPE double
//#define FLOAT
#define DOUBLE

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

void mat_vec_hepta_openmp(TYPE *A, TYPE *x, TYPE *y, int n){
    int i,j,k;
    // #pragma omp parallel for private(i,j,k) num_threads(NUM_THREADS)
    #pragma omp for schedule(static)
    for(i=0; i<n; i++){
        for(j=0; j<7; j++){
            k = i+3-j;
            if(k<0 || k>=n) continue;
//            #pragma omp critical
//            TYPE temp = A[i*7+j] * x[i];
//            #pragma omp atomic
//            y[k] += temp;
            y[k] += A[i*7+j] * x[i];
        }
    }
}

void mat_vec_hepta_openmp_nowait(TYPE *A, TYPE *x, TYPE *y, int n){
    int i,j,k;
    // #pragma omp parallel for private(i,j,k) num_threads(NUM_THREADS)
    #pragma omp for schedule(static) nowait
    for(i=0; i<n; i++){
        for(j=0; j<7; j++){
            k = i+3-j;
            if(k<0 || k>=n) continue;
            #pragma omp critical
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

        // printf("Iteration %d\n", k);
        // printf("rho = %.6f, alpha = %.6f, omega = %.6f\n", rho, alpha, omega);

        // Step 7
        for(i=0; i<n; i++){
            rho += r0[i] * r[i];
        }

        // printf("After Step 7: rho = %.6f\n", rho);

        beta = (rho / rho_prev) * (alpha / omega); // Step 8

        // Step 9
        for (i = 0; i < n; i++) {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }

        // printf("After Step 9: p[0] = %.6f, p[1] = %.6f, p[2] = %.6f\n", p[0], p[1], p[2]);
#ifdef ENABLE_NVTX
        nvtxRangePushA("mat_vec_hepta");
#endif
        // Step 10
        mat_vec_hepta(A, p, v, n);
#ifdef ENABLE_NVTX
        nvtxRangePop();
#endif

        // printf("After Step 10: v[0] = %.6f, v[1] = %.6f, v[2] = %.6f\n", v[0], v[1], v[2]);

        // Step 11
        alpha = 0.0;
        for(i=0; i<n; i++){
            alpha += r0[i] * v[i];
        }
        alpha = rho / alpha;

        // printf("After Step 11: alpha = %.6f\n", alpha);

        // Step 12
        for(i=0; i<n; i++){
            s[i] = r[i] - alpha * v[i];
        }

        // printf("After Step 12: s[0] = %.6f, s[1] = %.6f, s[2] = %.6f\n", s[0], s[1], s[2]);

#ifdef ENABLE_NVTX
        nvtxRangePushA("mat_vec_hepta");
#endif
        // Step 13
        mat_vec_hepta(A, s, t, n);
#ifdef ENABLE_NVTX
        nvtxRangePop();
#endif

        // printf("After Step 13: t[0] = %.6f, t[1] = %.6f, t[2] = %.6f\n", t[0], t[1], t[2]);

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

        // printf("After Step 14: omega = %.6f\n", omega);

        // Step 15
        for(i=0; i<n; i++){
            x[i] += alpha * p[i] + omega * s[i];
            r[i] = s[i] - omega * t[i];
        }

        // printf("After Step 15: x[0] = %.6f, x[1] = %.6f, x[2] = %.6f\n", x[0], x[1], x[2]);
        // printf("After Step 15: r[0] = %.6f, r[1] = %.6f, r[2] = %.6f\n", r[0], r[1], r[2]);

        // Step 16
        err_prev = err;
        err = 0.0;
        for(i=0; i<n; i++){
            err += x[i] * x[i];
        }
        err = sqrt(err);
        // printf("prev err = %.6f, err = %.6f\n", err_prev, err);
        // printf("After Step 16: err = %.6f\n", err);
        if (fabs(err-err_prev) < TOL) {
            break;
        }
    }

//    printf("hepta iterations = %d, err = %.6f\n", k, err);
    printf("%d, %.6f,", k, err);
    // printf("alpha = %.6f, beta = %.6f, omega = %.6f\n", alpha, beta, omega);
    // printf("rho = %.6f, rho_prev = %.6f\n", rho, rho_prev);

    free(r);
    free(r0);
    free(p);
    free(s);
    free(t);
    free(v);
}

void bicgstab_hepta_openmp(TYPE *A, TYPE *b, TYPE *x, int n) {
    TYPE *r, *r0, *p, *s, *t, *v;
    TYPE alpha, beta, omega, rho, rho_prev, err=0.0, err_prev, temp;
    int i, k;

    r = (TYPE*) malloc(n * sizeof(TYPE));
    r0 = (TYPE*) malloc(n * sizeof(TYPE));
    p = (TYPE*) malloc(n * sizeof(TYPE));
    s = (TYPE*) malloc(n * sizeof(TYPE));
    t = (TYPE*) malloc(n * sizeof(TYPE));
    v = (TYPE*) malloc(n * sizeof(TYPE));

    #pragma omp parallel for num_threads(NUM_THREADS) private(i)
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
//T1
        rho_prev = rho;
//T2
        rho = 0.0;

        // printf("Iteration %d\n", k);
        // printf("rho = %.6f, alpha = %.6f, omega = %.6f\n", rho, alpha, omega);

//T3
        // Step 7
#ifdef ENABLE_NVTX
        nvtxRangePushA("openmp_step7");
#endif
        #pragma omp parallel for num_threads(NUM_THREADS) reduction(+:rho) private(i)
        for(i=0; i<n; i++){
            rho += r0[i] * r[i];
        }
#ifdef ENABLE_NVTX
        nvtxRangePop();
#endif

        // printf("After Step 7: rho = %.6f\n", rho);

//T4
        beta = (rho / rho_prev) * (alpha / omega); // Step 8

        // printf("After Step 8: beta = %.6f\n", beta);

//POSSIBLE MERGE OF T9-T12

//T5-T9
        // Step 9
#ifdef ENABLE_NVTX
        nvtxRangePushA("openmp_step_9_12");
#endif
        alpha = 0.0;
        #pragma omp parallel num_threads(NUM_THREADS) private(i)
        {
            #pragma omp for schedule(static)
            for (i = 0; i < n; i++) {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }

            // printf("thread: %d, i Iterations: %d\n", omp_get_thread_num(), i);

            // Step 10
            mat_vec_hepta_openmp(A, p, v, n);
            // printf("thread: %d, i Iterations: %d\n", omp_get_thread_num(), i);

            // Step 11
            #pragma omp for schedule(static) reduction(+:alpha)
            for(i=0; i<n; i++){
                alpha += r0[i] * v[i];
            }
            // printf("thread: %d, i Iterations: %d\n", omp_get_thread_num(), i);
        }
#ifdef ENABLE_NVTX
        nvtxRangePop();
#endif

        // printf("After Step 9: p[0] = %.6f, p[1] = %.6f, p[2] = %.6f\n", p[0], p[1], p[2]);
        // printf("After Step 9: v[0] = %.6f, v[1] = %.6f, v[2] = %.6f\n", v[0], v[1], v[2]);

//         // #pragma omp parallel for num_threads(NUM_THREADS) private(i)
//         for (i = 0; i < n; i++) {
//             p[i] = r[i] + beta * (p[i] - omega * v[i]);
//         }

// //T10
//         // Step 10
//         mat_vec_hepta_openmp(A, p, v, n);

//         // Step 11
// //T11
//         alpha = 0.0;
// //T12
//         // #pragma omp parallel for reduction(+:alpha) num_threads(NUM_THREADS) private(i)
//         for(i=0; i<n; i++){
//             alpha += r0[i] * v[i];
//         }

//T13
        alpha = rho / alpha;
        // printf("After Step 9: alpha = %.6f\n", alpha);

//POSSIBLE MERGE OF T14-T20

//T14-T16
        // Step 12
#ifdef ENABLE_NVTX
        nvtxRangePushA("openmp_step_14_20");
#endif
        omega = 0.0;
        temp = 0.0;
        #pragma omp parallel num_threads(NUM_THREADS) private(i)
        {
            #pragma omp for schedule(static) nowait
            for(i=0; i<n; i++){
                s[i] = r[i] - alpha * v[i];
            }

            // Step 13
            mat_vec_hepta_openmp(A, s, t, n);

            // Step 14
            #pragma omp for schedule(static) reduction(+:omega) reduction(+:temp)
            for(i=0; i<n; i++){
                omega += t[i] * s[i];
                temp += t[i] * t[i];
            }
        }
#ifdef ENABLE_NVTX
        nvtxRangePop();
#endif

        // printf("After Step 12: s[0] = %.6f, s[1] = %.6f, s[2] = %.6f\n", s[0], s[1], s[2]);
        // printf("After Step 13: t[0] = %.6f, t[1] = %.6f, t[2] = %.6f\n", t[0], t[1], t[2]);

//         #pragma omp parallel for num_threads(NUM_THREADS) private(i)
//         for(i=0; i<n; i++){
//             s[i] = r[i] - alpha * v[i];
//         }

// //T17
//         // Step 13
//         mat_vec_hepta_openmp(A, s, t, n);

//         // Step 14
// //T18
//         omega = 0.0;
// //T20
//         temp = 0.0;
//         #pragma omp parallel for reduction(+:omega) reduction(+:temp) num_threads(NUM_THREADS) private(i)
//         for(i=0; i<n; i++){
//             omega += t[i] * s[i];
//             temp += t[i] * t[i];
//         }

// //T21
//         #pragma omp parallel for reduction(+:temp) num_threads(NUM_THREADS)
//         for(i=0; i<n; i++){
//             temp += t[i] * t[i];
//         }

//T22
        omega = omega / temp;
        // printf("After Step 14: omega = %.6f\n", omega);

//POSSIBLE MERGE OF T23-T30

//T23-T27
        // Step 15
#ifdef ENABLE_NVTX
        nvtxRangePushA("openmp_step_23-30");
#endif
        err_prev = err;
        err = 0.0;
        #pragma omp parallel num_threads(NUM_THREADS) private(i)
        {
            #pragma omp for schedule(static) nowait
            for(i=0; i<n; i++){
                x[i] += alpha * p[i] + omega * s[i];
                r[i] = s[i] - omega * t[i];
            }

            // Step 16
            #pragma omp for schedule(static) reduction(+:err)
            for(i=0; i<n; i++){
                err += x[i] * x[i];
            }
        }
#ifdef ENABLE_NVTX
        nvtxRangePop();
#endif

        // printf("After Step 15: x[0] = %.6f, x[1] = %.6f, x[2] = %.6f\n", x[0], x[1], x[2]);
        // printf("After Step 15: r[0] = %.6f, r[1] = %.6f, r[2] = %.6f\n", r[0], r[1], r[2]);

//         #pragma omp parallel for num_threads(NUM_THREADS) private(i)
//         for(i=0; i<n; i++){
//             x[i] += alpha * p[i] + omega * s[i];
//             r[i] = s[i] - omega * t[i];
//         }

//         // Step 16
// //T28
//         err_prev = err;
// //T29
//         err = 0.0;
// //T30
//         #pragma omp parallel for reduction(+:err) num_threads(NUM_THREADS) private(i)
//         for(i=0; i<n; i++){
//             err += x[i] * x[i];
//         }

//T31
        err = sqrt(err);
        // printf("After Step 16: err = %.6f\n", err);
//T32
        if (fabs(err-err_prev) < TOL) {
            break;
        }
    }
//    printf("hepta openmp iterations = %d, err = %.6f\n", k, err);
    printf("%d, %.6f,", k, err);
    // printf("alpha = %.6f, beta = %.6f, omega = %.6f\n", alpha, beta, omega);
    // printf("rho = %.6f, rho_prev = %.6f\n", rho, rho_prev);

    free(r);
    free(r0);
    free(p);
    free(s);
    free(t);
    free(v);
}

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

void init(TYPE *A_hepta, TYPE *b, TYPE *x_hepta, TYPE *x_hepta_openmp, int n){
    srand(10);
    int i, j, hi;
    for (i = 0; i < n; i++) {
        b[i] = rand() / (TYPE) RAND_MAX;
        x_hepta[i] = 0.0;
        x_hepta_openmp[i] = 0.0;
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
    switch(argc){
        case 1:
            break;
        case 2:
            n = atoi(argv[1]);
            break;
        case 3:
            n = atoi(argv[1]);
            NUM_THREADS = atoi(argv[2]);
            break;
        default:
            printf("Usage: %s <size> [threads]\n", argv[0]);
            return 1;
    }

    printf("%d,%d,", n, NUM_THREADS);

    TYPE *b, *A_hepta, *x_hepta, *x_hepta_openmp;

    A_hepta = (TYPE*) malloc(n * 7 * sizeof(TYPE));
    b = (TYPE*) malloc(n * sizeof(TYPE));
    x_hepta = (TYPE*) malloc(n * sizeof(TYPE));
    x_hepta_openmp = (TYPE*) malloc(n * sizeof(TYPE));

    init(A_hepta, b, x_hepta, x_hepta_openmp, n);

// STARTS OF SEQUENTIAL EXECUTION
    struct timeval start, end;
    double elapsedTime;
    // repro patch 03: SKIP_SEQ=1 skips the sequential solver + check (placeholders keep the CSV columns)
    int skip_seq = getenv("SKIP_SEQ") && atoi(getenv("SKIP_SEQ"));
    if (skip_seq) {
        printf("-1, 0.000000,0.000000,");
    } else {

#ifdef ENABLE_NVTX
    nvtxRangePushA("bicgstab_hepta");
#endif
    gettimeofday(&start, NULL);
    bicgstab_hepta(A_hepta, b, x_hepta, n);
    gettimeofday(&end, NULL);
    elapsedTime = (end.tv_sec - start.tv_sec) * 1000.0; // sec to ms
    elapsedTime += (end.tv_usec - start.tv_usec) / 1000.0; // us to ms
#ifdef ENABLE_NVTX
    nvtxRangePop();
#endif
//    printf("CPU Execution time: %.6f ms\n", elapsedTime);
    printf("%.6f,", elapsedTime);
    }
// END OF SEQUENTIAL EXECUTION

// STARTS OF OPENMP EXECUTION
#ifdef ENABLE_NVTX
    nvtxRangePushA("bicgstab_hepta_openmp");
#endif
    gettimeofday(&start, NULL);
    bicgstab_hepta_openmp(A_hepta, b, x_hepta_openmp, n);
    gettimeofday(&end, NULL);
    elapsedTime = (end.tv_sec - start.tv_sec) * 1000.0; // sec to ms
    elapsedTime += (end.tv_usec - start.tv_usec) / 1000.0; // us to ms
#ifdef ENABLE_NVTX
    nvtxRangePop();
#endif
//    printf("CPU OpenMP Execution time: %.6f ms\n", elapsedTime);
    printf("%.6f,", elapsedTime);
// END OF OPENMP EXECUTION

    if (skip_seq) printf("skipped\n");
    else check_result(x_hepta, x_hepta_openmp, n);
    
    free(x_hepta);
    free(A_hepta);
    free(b);
    free(x_hepta_openmp);

    return 0;
}
