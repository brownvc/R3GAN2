# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels/sm86: the GA102-class Ampere (cc 8.6 EXACTLY, sm_86: RTX A6000 / A40 / RTX 3090) implementation of
# the fused block.  A THIN package: the kernel sources and the operation classes are the sm89
# package's (the same Ampere-class ISA: mma.sync m16n8k16 bf16, ldmatrix, cp.async, 99 KB smem per block), built
# for sm_86 through this package's Target (its own extension names gemm_ffn_sm86 / gconv_sm86, its own content
# keys) and bound to the sm86-MEASURED selection rules of the modules below (RTX A6000: 84 SMs, 6 MB L2, 768 GB/s).
#   gemm_forward.FFNForward      L1 / L1N / L3; config_for(variant, M, N, K)      -> tb128x128_s3_sw8 (the A6000 winner)
#   gemm_backward.FFNBackward    dx (residual / slope); tile_for(M, epilogue)    -> tb128x128_s3_sw8
#   grouped_conv                 gconv32_act / dgrad_slope / conv_slope; in_scope -> gc_g2w8_s2 (the A6000 winner)
#   grouped_wgrad                gconv_wgrad; wgrad_config(N, C, H, W)            -> wg_w6_s3 / wg_w6_s4 by pixels
# ``load(device)`` is what api.preflight calls; nothing is process-global (one process may also hold an sm89 device).
from __future__ import annotations

from R3GAN2.kernels.sm89.target import GA10X_MAX_THREADS_SM, GA10X_SMEM_BLOCK_KB, GA10X_SMEM_SM_KB, Target

ARCH = "sm86"
CC = (8, 6)
EXT_ARCH = "86"             # nvcc target of both extensions of this package (build/runtime.ext_arch agrees)
DGRAD_STATS = False         # the db / ds reductions run in ops/dbds_reduce (no fused stats epilogue on sm8x)
HARDWARE_VERIFIED = True    # built, conformance- and precision-certified and trained on one RTX A6000

TARGET = Target(arch=ARCH, cc=CC, ext_arch=EXT_ARCH, smem_sm_kb=GA10X_SMEM_SM_KB, smem_block_kb=GA10X_SMEM_BLOCK_KB,
                max_threads_sm=GA10X_MAX_THREADS_SM, hardware_verified=HARDWARE_VERIFIED)


def load(device):
    """Build / import both extensions of this architecture for ``device`` (which must be cc 8.6: the modules
    refuse anything else) and return the ArchOps handles.  Nothing is launched."""
    from R3GAN2.kernels.contract import ArchOps
    from R3GAN2.kernels.sm86 import gemm_backward, gemm_forward, grouped_conv, grouped_wgrad
    gemm_forward._load()
    gemm_backward._load_ext()
    grouped_conv.warm(device)
    grouped_wgrad.warm(device)
    return ArchOps(arch=ARCH, gemm_fwd=gemm_forward.FFNForward(), gemm_bwd=gemm_backward.FFNBackward(),
                   gconv=grouped_conv, wgrad=grouped_wgrad, config_for=gemm_forward.config_for,
                   tile_for=gemm_backward.tile_for, dgrad_stats=DGRAD_STATS)
