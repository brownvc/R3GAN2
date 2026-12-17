# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm86 (GA102, cc 8.6) FFN 1x1 backward GEMM -- dx with the residual / slope epilogue -- on the sm89
implementation built for sm_86, with the sm86-MEASURED deterministic tile rule.  Operands,
precision, the compile-time slope, the domain and the error behaviour are sm89/gemm_backward.py's.

sm86 seed (RTX A6000; sm86/gemm_forward.py has the measurement facts): tb128x128_s3_sw8 won dxr and dxs at every
measured M (65536 / 262144 / 1048576), so
    DXR / DXS: tb128x128_s3_sw8 at every M
"""
from __future__ import annotations

from R3GAN2.kernels.sm86 import TARGET
from R3GAN2.kernels.sm86.gemm_forward import TILE
from R3GAN2.kernels.sm89 import gemm_backward as _impl

__all__ = ["FFNBackward", "tile_for", "RULE"]

RULE = {
    "DXR": ((None, TILE),),
    "DXS": ((None, TILE),),
}
tile_for = _impl.make_tile_for(RULE, "sm86.gemm_backward")


def _load_ext():
    """The production loader (prebuild.py): the one GEMM extension of the package, verified against both rules."""
    from R3GAN2.kernels.sm86 import gemm_forward
    return _impl.load_for(TARGET, gemm_forward.RULE, RULE)


class FFNBackward(_impl.FFNBackward):
    """sm89.gemm_backward.FFNBackward bound to the sm86 target and rules."""

    def __init__(self):
        from R3GAN2.kernels.sm86 import gemm_forward
        super().__init__(TARGET, gemm_forward.RULE, RULE)
