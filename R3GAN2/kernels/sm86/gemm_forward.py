# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm86 (GA102, cc 8.6) fused FFN forward GEMMs -- L1 / L1N / L3 -- on the sm89 implementation built for sm_86,
with the sm86-MEASURED deterministic configuration rule.  Operands, precision, the admissible
domain and the error behaviour are sm89/gemm_forward.py's.

sm86 seed (RTX A6000: the 10-tile sweep at batch 1024 x
res 8 / 16 / 32, i.e. M = 65536 / 262144 / 1048576, at the 1x widths): the 128x128x32 3-stage tile (48 KB, 4 warps,
2 CTAs/SM) beats every 8-warp 128x256 / 256x128 tile by 25-30 % at EVERY op and EVERY M (r8 l1: 555 vs 720+ us);
84 SMs and a 6 MB L2 favour more, smaller CTAs.  The 2026-09-09 batch-256 sustained re-sweep put tb128x256_s3_sw8
ahead for l3 / dxr at M = 262144 by 2.2 / 0.8 % per op, but the interleaved in-training A/B LOST 1-1.7 % with those
pins, so the rule is ONE tile:
    L1 / L1N / L3 (and DXR / DXS in gemm_backward): tb128x128_s3_sw8 at every M
"""
from __future__ import annotations

from R3GAN2.kernels.sm86 import TARGET
from R3GAN2.kernels.sm89 import gemm_forward as _impl

__all__ = ["FFNForward", "config_for", "RULE", "TILES_USED", "TILE"]

TILE = "tb128x128_s3_sw8"      # 128x128x32 tile, 4 warps of 64x64, 3 stages, swizzle 8   (48 KB, 2 CTAs/SM)
RULE = {
    "L1":  ((None, TILE),),
    "L1N": ((None, TILE),),
    "L3":  ((None, TILE),),
}
TILES_USED = _impl.tiles_of(RULE)
config_for = _impl.make_config_for(RULE, "sm86.gemm_forward")


def _load():
    """The production loader of this package's GEMM extension (prebuild.py: memoized, no arguments)."""
    from R3GAN2.kernels.sm86 import gemm_backward
    return _impl.load_for(TARGET, RULE, gemm_backward.RULE)


class FFNForward(_impl.FFNForward):
    """sm89.gemm_forward.FFNForward bound to the sm86 target and rules."""

    def __init__(self):
        from R3GAN2.kernels.sm86 import gemm_backward
        super().__init__(TARGET, RULE, gemm_backward.RULE)
