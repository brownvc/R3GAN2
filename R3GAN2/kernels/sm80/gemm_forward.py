# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm80 (GA100, cc 8.0) fused FFN forward GEMMs -- L1 / L1N / L3 -- on the sm89 implementation built for sm_80,
with a DOCUMENTED DEFAULT deterministic configuration rule.  UNMEASURED: no GEMM of this package has
run on an A100.  Operands, precision, the admissible domain and the error behaviour are sm89/gemm_forward.py's.

Default rule and why: tb128x256_s3_sw8 at every op and every M -- CUTLASS's own Sm80 bf16 tensor-op default
configuration (DefaultGemmConfiguration<OpClassTensorOp, Sm80, bf16>: threadblock 128x256x32, warp 64x64x32,
mma 16x8x16, 3 stages), the shape the library tuned for the A100's 108 SMs and HBM; it is in the certified 10-tile
sweep set (55 KB shared storage, so it also runs on the 99 KB parts) and was within the measured envelope on both
GA10x parts.  The L40S / A6000 winners were deliberately NOT reused: the A100's balance (1.5-2 TB/s HBM against
312 TF, 2x the shared memory) differs from the GDDR6 parts.  The GA100-only tiles (tb128x256k64_s3_sw8 147 KB,
tb256x128_s5_sw8 120 KB, tb128x256_s6_sw8 144 KB) are research-only and absent from production.
"""
from __future__ import annotations

from R3GAN2.kernels.sm80 import TARGET
from R3GAN2.kernels.sm89 import gemm_forward as _impl

__all__ = ["FFNForward", "config_for", "RULE", "TILES_USED", "TILE"]

TILE = "tb128x256_s3_sw8"      # 128x256x32 tile, 8 warps of 64x64, 3 stages, swizzle 8   (55 KB) -- CUTLASS Sm80 default
RULE = {
    "L1":  ((None, TILE),),
    "L1N": ((None, TILE),),
    "L3":  ((None, TILE),),
}
TILES_USED = _impl.tiles_of(RULE)
config_for = _impl.make_config_for(RULE, "sm80.gemm_forward")


def _load():
    """The production loader of this package's GEMM extension (prebuild.py: memoized, no arguments)."""
    from R3GAN2.kernels.sm80 import gemm_backward
    return _impl.load_for(TARGET, RULE, gemm_backward.RULE)


class FFNForward(_impl.FFNForward):
    """sm89.gemm_forward.FFNForward bound to the sm80 target and rules."""

    def __init__(self):
        from R3GAN2.kernels.sm80 import gemm_backward
        super().__init__(TARGET, RULE, gemm_backward.RULE)
