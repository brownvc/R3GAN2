# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels/sm89: the Ada (cc 8.9 EXACTLY, sm_89: L40S / L40 / RTX 6000 Ada) implementation of the fused block
# and the SHARED implementation of the sm8x family: sm86 / sm80 build these sources for their
# own targets and bind the classes below to their own rules (target.Target parameterizes everything).
#   gemm_forward.FFNForward      L1 / L1N / L3 fused 1x1 GEMMs (CUTLASS 2.x + Sm80 EVT); config_for(variant, M, N, K)
#   gemm_backward.FFNBackward    dx GEMM (residual / slope epilogues, the SAME extension); tile_for(M, epilogue)
#   grouped_conv                 grouped 3x3: gconv32_act, gconv32_dgrad_slope, gconv32_conv_slope; in_scope(N, C, H, W)
#   grouped_wgrad                grouped 3x3 wgrad (the same extension as grouped_conv); wgrad_config(N, C, H, W)
# Imports are lazy (each module builds its extension on first use / warm); ``load(device)`` is what api.preflight calls.
from __future__ import annotations

from R3GAN2.kernels.sm89.target import GA10X_MAX_THREADS_SM, GA10X_SMEM_BLOCK_KB, GA10X_SMEM_SM_KB, Target

ARCH = "sm89"
CC = (8, 9)
EXT_ARCH = "89"             # nvcc target of both extensions of this package (build/runtime.ext_arch agrees)
DGRAD_STATS = False         # the db / ds reductions run in ops/dbds_reduce (no fused stats epilogue on sm8x)
HARDWARE_VERIFIED = True    # built, conformance- and precision-certified and trained on one L40S

TARGET = Target(arch=ARCH, cc=CC, ext_arch=EXT_ARCH, smem_sm_kb=GA10X_SMEM_SM_KB, smem_block_kb=GA10X_SMEM_BLOCK_KB,
                max_threads_sm=GA10X_MAX_THREADS_SM, hardware_verified=HARDWARE_VERIFIED)


def load(device):
    """Build / import both extensions of this architecture for ``device`` (which must be cc 8.9: the modules
    refuse anything else) and return the ArchOps handles.  Nothing is launched."""
    from R3GAN2.kernels.contract import ArchOps
    from R3GAN2.kernels.sm89 import gemm_backward, gemm_forward, grouped_conv, grouped_wgrad
    gemm_forward._load()
    gemm_backward._load_ext()
    grouped_conv.warm(device)
    grouped_wgrad.warm(device)
    return ArchOps(arch=ARCH, gemm_fwd=gemm_forward.FFNForward(), gemm_bwd=gemm_backward.FFNBackward(),
                   gconv=grouped_conv, wgrad=grouped_wgrad, config_for=gemm_forward.config_for,
                   tile_for=gemm_backward.tile_for, dgrad_stats=DGRAD_STATS)
