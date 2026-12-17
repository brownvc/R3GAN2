# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels/sm80: the GA100 (cc 8.0 EXACTLY, sm_80: A100 / A30) implementation of the fused block
# -- BUILT BLIND: no A100 has ever run these binaries (contract.HARDWARE_UNVERIFIED names this
# package; api.kernel_readiness reports hardware_verified False).  A THIN package: the kernel sources and the
# operation classes are the sm89 package's (the same Ampere-class ISA), built for sm_80 with GA100's resource
# limits (164 KB smem per SM, 163 KB per block, 2048 threads per SM: the Target below -> the GC_* macros of the
# kernel TU, which feed __launch_bounds__ and every can(); the 112-160 KB grouped-conv configurations, the
# 102-123 KB wgrad stages and the 120-147 KB GEMM tiles are instantiated for this target only) and bound to
# DOCUMENTED DEFAULT rules -- no cell was ever measured on GA100:
#   gemm_forward.FFNForward      L1 / L1N / L3; config_for  -> tb128x256_s3_sw8 (CUTLASS's own Sm80 bf16 default tile)
#   gemm_backward.FFNBackward    dx; tile_for                -> tb128x256_s3_sw8
#   grouped_conv                 gconv32_*; in_scope         -> gc_g2w8_s2 (the winner on BOTH measured GA10x parts)
#   grouped_wgrad                gconv_wgrad; wgrad_config   -> wg_w6_s4 (the L40S winner at every batch-1024 cell)
from __future__ import annotations

from R3GAN2.kernels.sm89.target import GA100_MAX_THREADS_SM, GA100_SMEM_BLOCK_KB, GA100_SMEM_SM_KB, Target

ARCH = "sm80"
CC = (8, 0)
EXT_ARCH = "80"             # nvcc target of both extensions of this package (build/runtime.ext_arch agrees)
DGRAD_STATS = False         # the db / ds reductions run in ops/dbds_reduce (no fused stats epilogue on sm8x)
HARDWARE_VERIFIED = False   # BUILT BLIND (cross-compiled, ptxas-checked); never run on an A100

TARGET = Target(arch=ARCH, cc=CC, ext_arch=EXT_ARCH, smem_sm_kb=GA100_SMEM_SM_KB, smem_block_kb=GA100_SMEM_BLOCK_KB,
                max_threads_sm=GA100_MAX_THREADS_SM, hardware_verified=HARDWARE_VERIFIED)


def load(device):
    """Build / import both extensions of this architecture for ``device`` (which must be cc 8.0: the modules
    refuse anything else) and return the ArchOps handles.  Nothing is launched."""
    from R3GAN2.kernels.contract import ArchOps
    from R3GAN2.kernels.sm80 import gemm_backward, gemm_forward, grouped_conv, grouped_wgrad
    gemm_forward._load()
    gemm_backward._load_ext()
    grouped_conv.warm(device)
    grouped_wgrad.warm(device)
    return ArchOps(arch=ARCH, gemm_fwd=gemm_forward.FFNForward(), gemm_bwd=gemm_backward.FFNBackward(),
                   gconv=grouped_conv, wgrad=grouped_wgrad, config_for=gemm_forward.config_for,
                   tile_for=gemm_backward.tile_for, dgrad_stats=DGRAD_STATS)
