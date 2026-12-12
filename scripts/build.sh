#!/bin/bash
# Build all reproduction binaries. Must run on a GPU compute node (login node has no nvcc).
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA/bin:$PATH

NVCC_FLAGS="-arch=${CUDA_ARCH:-sm_86} -O3"
LIBS="-lcublas -lcurand -lnvToolsExt"
mkdir -p bin

# Upstream code, built exactly as its makefile does (control: must behave like gpu_streams)
make -s -C bicgstab/code clean all >/dev/null && mv bicgstab/code/bicgstab bin/upstream_gpu_streams && rm -f bicgstab/code/*.o

# Patched variants (patch 01 only adds #ifndef guards; defaults are unchanged)
nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_streams                                    $LIBS
nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_nostreams     -DDISABLE_CUDA_STREAMS       $LIBS
nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_streams_seq   -DWITH_SEQUENTIAL            $LIBS
nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_nostreams_seq -DDISABLE_CUDA_STREAMS -DWITH_SEQUENTIAL $LIBS

# OpenMP (upstream compile_openmp, plus CUDA include/lib paths for the NVTX header/lib)
gcc -O3 -fopenmp src/bicgstab_openmp.c -o bin/omp -I$CUDA/include -L$CUDA/lib64 -lnvToolsExt -lm

ls -la bin

# Seed-10 variants (patch 02): same matrix as bicgstab_openmp.c / the paper
if [[ "${WITH_SEED10:-0}" == 1 ]]; then
  S="-DSEED=10"
  nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_streams_s10                                                  $S $LIBS
  nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_nostreams_s10              -DDISABLE_CUDA_STREAMS            $S $LIBS
  nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_streams_seq_s10            -DWITH_SEQUENTIAL                 $S $LIBS
  nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_nostreams_seq_s10          -DDISABLE_CUDA_STREAMS -DWITH_SEQUENTIAL $S $LIBS
  nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_streams_nopf_s10           -DDISABLE_PREFETCHING             $S $LIBS
  nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_nostreams_nopf_s10         -DDISABLE_CUDA_STREAMS -DDISABLE_PREFETCHING $S $LIBS
  ls -la bin/*_s10
fi

# Prefetch-fixed variants (patch 04): A/b/x prefetched + synced right before the timed GPU solve
if [[ "${WITH_FIX:-0}" == 1 ]]; then
  S="-DSEED=10 -DFIX_PREFETCH"
  for V in streams nostreams; do
    VF=""; [[ $V == nostreams ]] && VF="-DDISABLE_CUDA_STREAMS"
    nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_${V}_fix_s10      $VF                       $S $LIBS
    nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_${V}_seq_fix_s10  $VF -DWITH_SEQUENTIAL     $S $LIBS
    nvcc $NVCC_FLAGS src/bicgstab_clean.cu -o bin/gpu_${V}_nopf_fix_s10 $VF -DDISABLE_PREFETCHING $S $LIBS
  done
  ls -la bin/*_fix_s10
fi
