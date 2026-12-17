# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels/sm120: the RTX PRO 6000 Blackwell (cc 12.0 EXACTLY, sm_120a) implementation of the fused block
# restored from the retired sm120 backend under strict rules: no fallback, no decline, no autotune, no environment
# switch, deterministic selection rules seeded by the Max-Q measurements.
#   gemm_forward.FFNForward      L1 / L1N / L3 fused 1x1 GEMMs (CUTLASS 2.x GemmUniversal + Sm80 EVT); config_for(variant, M, N, K)
#   gemm_backward.FFNBackward    dx GEMM (residual / slope epilogues, the SAME gemm_ffn_sm120 extension); tile_for(M[, epilogue])
#   grouped_conv                 the TMA-halo + mma.sync grouped 3x3: gconv32_act, gconv32_dgrad_slope, gconv32_conv_slope;
#                                in_scope(N, C, H, W); gconv_config(route, N, C, H, W)
#   grouped_wgrad                the persistent register split-K wgrad (the same grouped_conv_sm120 extension); wgrad_config(N, C, H, W)
# Imports are lazy (each module builds its extension on first use / warm); ``load(device)`` is what api.preflight calls.
from __future__ import annotations

ARCH = "sm120"
CC = (12, 0)
EXT_ARCH = "120a"           # nvcc target of both extensions of this package (build/runtime.ext_arch agrees)
DGRAD_STATS = False         # the db / ds reductions run in ops/dbds_reduce (no fused stats epilogue on sm120)
HARDWARE_VERIFIED = True    # the retired backend was built, conformance-tested and trained on one RTX PRO 6000
                            # Blackwell Max-Q; the RESTORED package's binaries await the hardware gate


def load(device):
    """Build / import both extensions of this architecture for ``device`` (which must be cc 12.0: the modules
    refuse anything else) and return the ArchOps handles.  Nothing is launched."""
    from R3GAN2.kernels.contract import ArchOps
    from R3GAN2.kernels.sm120 import gemm_backward, gemm_forward, grouped_conv, grouped_wgrad
    gemm_forward._load()
    gemm_backward._load_ext()
    grouped_conv.warm(device)
    grouped_wgrad.warm(device)
    return ArchOps(arch=ARCH, gemm_fwd=gemm_forward.FFNForward(), gemm_bwd=gemm_backward.FFNBackward(),
                   gconv=grouped_conv, wgrad=grouped_wgrad, config_for=gemm_forward.config_for,
                   tile_for=gemm_backward.tile_for, dgrad_stats=DGRAD_STATS)
