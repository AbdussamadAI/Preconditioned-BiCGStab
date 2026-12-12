#!/bin/bash
# Build the main solver (src/bicgstab_mgpu.cu). Needs CUDA >= 12.4 (WHILE conditional graph nodes) and,
# for --comm nccl, NCCL >= 2.18. Must run on a machine with nvcc (on Slurm clusters: a GPU compute node).
#
# Environment (all optional):
#   CUDA_HOME   CUDA toolkit >= 12.4      default: $HOME/coe509/cuda124 if present (our cluster), else /usr/local/cuda
#   NCCL_HOME   NCCL install (include/, lib/)  default: $HOME/coe509/tk124/nvidia/nccl if present, else $CUDA_HOME
#   CUDA_ARCH   target architecture       default: sm_86 (RTX A4500)
#   USE_NCCL=0  build without NCCL (only --comm p2p is then available)
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${CUDA_HOME:-}" ]; then
  if [ -d "$HOME/coe509/cuda124" ]; then CUDA_HOME=$HOME/coe509/cuda124; else CUDA_HOME=/usr/local/cuda; fi
fi
if [ -z "${NCCL_HOME:-}" ]; then
  if [ -d "$HOME/coe509/tk124/nvidia/nccl" ]; then NCCL_HOME=$HOME/coe509/tk124/nvidia/nccl; else NCCL_HOME=$CUDA_HOME; fi
fi
ARCH=${CUDA_ARCH:-sm_86}
export PATH=$CUDA_HOME/bin:$PATH
mkdir -p bin
LIB=$CUDA_HOME/lib64; [ -d "$LIB" ] || LIB=$CUDA_HOME/lib
NCCL_FLAGS=()
if [ "${USE_NCCL:-1}" = 1 ]; then
  # the NCCL pip wheel ships only libnccl.so.2; add the unversioned name the linker looks for
  [ -e "$NCCL_HOME/lib/libnccl.so" ] || [ ! -e "$NCCL_HOME/lib/libnccl.so.2" ] || ln -s libnccl.so.2 "$NCCL_HOME/lib/libnccl.so"
  NCCL_FLAGS=(-DUSE_NCCL -I"$NCCL_HOME/include" -L"$NCCL_HOME/lib" -lnccl -Xlinker -rpath,"$NCCL_HOME/lib")
fi
nvcc -arch="$ARCH" -O3 -std=c++17 -cudart shared -Xcompiler -fopenmp \
     -I"$CUDA_HOME/include" src/bicgstab_mgpu.cu -o bin/bicgstab_mgpu \
     -L"$LIB" "${NCCL_FLAGS[@]}" -lnvToolsExt -Xlinker -rpath,"$LIB"
echo "built bin/bicgstab_mgpu (CUDA_HOME=$CUDA_HOME, arch=$ARCH, NCCL=${USE_NCCL:-1})"
