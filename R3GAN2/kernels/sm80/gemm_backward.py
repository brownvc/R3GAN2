# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm80 (GA100, cc 8.0) FFN 1x1 backward GEMM -- dx with the residual / slope epilogue -- on the sm89
implementation built for sm_80, with the DOCUMENTED DEFAULT tile rule of sm80/gemm_forward.py.
UNMEASURED on an A100.  Operands, precision, the compile-time slope, the domain and the error behaviour are
sm89/gemm_backward.py's.
    DXR / DXS: tb128x256_s3_sw8 at every M (CUTLASS's Sm80 bf16 default tile; RowMajor B for dx)
"""
from __future__ import annotations

from R3GAN2.kernels.sm80 import TARGET
from R3GAN2.kernels.sm80.gemm_forward import TILE
from R3GAN2.kernels.sm89 import gemm_backward as _impl

__all__ = ["FFNBackward", "tile_for", "RULE"]

RULE = {
    "DXR": ((None, TILE),),
    "DXS": ((None, TILE),),
}
tile_for = _impl.make_tile_for(RULE, "sm80.gemm_backward")


def _load_ext():
    """The production loader (prebuild.py): the one GEMM extension of the package, verified against both rules."""
    from R3GAN2.kernels.sm80 import gemm_forward
    return _impl.load_for(TARGET, gemm_forward.RULE, RULE)


class FFNBackward(_impl.FFNBackward):
    """sm89.gemm_backward.FFNBackward bound to the sm80 target and rules."""

    def __init__(self):
        from R3GAN2.kernels.sm80 import gemm_forward
        super().__init__(TARGET, gemm_forward.RULE, RULE)
