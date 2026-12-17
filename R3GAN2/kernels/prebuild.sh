#!/bin/bash
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# Standalone kernel prebuild (no GPU needed): configures the CUDA/PyTorch toolchain env and runs prebuild.py.
#   bash R3GAN2/kernels/prebuild.sh --arch sm100      (see prebuild.py --help; --list shows the extensions)
# Run from the same Python/conda environment and with the same CUDA_HOME / CUTLASS_DIR as training;
# the build cache is content-addressed on the toolchain.
set -eo pipefail

export CUTLASS_DIR="${CUTLASS_DIR:-$HOME/cutlass-main}"

if [ -z "${CUDA_HOME:-}" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/nvcc" ]; then
        export CUDA_HOME="$CONDA_PREFIX"
    elif command -v nvcc >/dev/null 2>&1; then
        export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
    fi
fi

if [ -n "${CUDA_HOME:-}" ]; then
    export CUDACXX="${CUDACXX:-$CUDA_HOME/bin/nvcc}"
    if [ -d "$CUDA_HOME/targets/x86_64-linux/include" ]; then
        export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
        export CPLUS_INCLUDE_PATH="$CUDA_HOME/targets/x86_64-linux/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    fi
fi

TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
export LD_LIBRARY_PATH="$TORCH_LIB${CUDA_HOME:+:$CUDA_HOME/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCHDYNAMO_DISABLE=1
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"

cd "$(dirname "$0")/../.."
exec python -u R3GAN2/kernels/prebuild.py "$@"
