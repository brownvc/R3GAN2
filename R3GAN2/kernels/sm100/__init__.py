# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels/sm100: the B200 (cc 10.0, sm_100a) implementation of the fused block.
#   gemm_forward.FFNForward      L1 / L1N / L3 fused 1x1 GEMMs (CUTLASS EVT epilogues); config_for(variant, M, N, K)
#   gemm_backward.FFNBackward    dx GEMM (residual / slope epilogues); tile_for(M)
#   grouped_conv                 dense L2 grouped 3x3: fused lrelu (act), dgrad + slope, conv + slope; in_scope(N, C, H, W)
#   grouped_wgrad                L2 grouped 3x3 wgrad; wgrad_config(N, C, H, W)
# Imports are lazy (each module JIT-compiles on first import / warm); ``load(device)`` is what api.preflight calls.
from __future__ import annotations

ARCH = "sm100"
CC = (10, 0)
EXT_ARCH = "100a"           # nvcc target of every extension of this package (build/runtime.ext_arch agrees)
DGRAD_STATS = False         # the db / ds reductions run in ops/dbds_reduce (no fused stats epilogue on sm100)


def load(device):
    """Build / import every extension of this architecture for ``device`` (which must be cc 10.0: the modules
    refuse anything else) and return the ArchOps handles.  Nothing is launched."""
    from R3GAN2.kernels.contract import ArchOps
    from R3GAN2.kernels.sm100 import gemm_backward, gemm_forward, grouped_conv, grouped_wgrad
    gemm_forward._load()
    gemm_backward._load_ext()
    grouped_conv.warm(device)
    grouped_wgrad.warm(device)
    return ArchOps(arch=ARCH, gemm_fwd=gemm_forward.FFNForward(), gemm_bwd=gemm_backward.FFNBackward(),
                   gconv=grouped_conv, wgrad=grouped_wgrad, config_for=gemm_forward.config_for,
                   tile_for=gemm_backward.tile_for, dgrad_stats=DGRAD_STATS)
