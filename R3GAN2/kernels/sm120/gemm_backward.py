# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm120 (RTX PRO 6000 Blackwell, cc 12.0) FFN 1x1 backward GEMM -- dx with the fused residual / slope epilogue --
with a DETERMINISTIC tile rule.

    from R3GAN2.kernels.sm120.gemm_backward import FFNBackward, tile_for
    bwd = FFNBackward()                       # the SAME gemm_ffn_sm120 extension as gemm_forward (one build)
    dx  = bwd.dx(dY, W, residual=r)           # dY @ W + r          (the "dxr" epilogue)
    dx  = bwd.dx(dY, W, act=a)                # (dY @ W) * slope(a) (the "dxs" epilogue)

dY NHWC bf16 4-D contiguous [N, H, W, Cout] (M = N * H * W rows, K = Cout), W bf16 2-D contiguous [Cout, Cin] = the
FORWARD orientation consumed as RowMajor B [K, N] (product dY @ W; output channels = W.shape[1]; a caller needing
the transposed product materializes W.t().contiguous()), residual / act bf16 NHWC contiguous of
the OUTPUT's shape [N, H, W, Cin]; output NHWC bf16.  Exactly one of residual / act is given: the block's two dx
calls are the L3 dgrad with the L2 slope (act = a2) and the L1 dgrad with the residual cotangent; there is no
plain dx entry (no production caller; the retired backend's torch.mm branch is gone) -- both given, or neither,
raises.

The slope is the sign-bit rule at the COMPILE-TIME slope DX_LEAKY_SLOPE = 0.2 = contract.FIXED_ALPHA
(the binding refuses any other alpha: a block with another slope has no implementation here).  fp32 accumulation,
the epilogue in fp32, ONE bf16 rounding at the store.

Tile selection (``tile_for(M, epilogue="slope") -> str``) is the deterministic band rule of gemm_forward applied
to the two backward ops.  The architecture interface fixes ``tile_for(M)``: called with M alone it answers for the
slope epilogue (the K = hidden GEMM, the larger of the two); ``epilogue="residual"`` answers for the residual
one.  Both share the domain rule of gemm_forward.check_domain (M >= 1, N and K multiples of 8, int32 extents /
element counts).

sm120 seed (the retired backend's WINNERS map; gemm_forward's docstring has the measurement facts):
    DXR : SW4 at M = 65536 / 262144 / 1048576              -> SW4 everywhere
    DXS : SW4 at M = 65536 / 262144 / 1048576              -> SW4 everywhere
(the Max-Q re-validation of 2026-09-07 noted that the r8 dx cells at batch 512 would gain 2-5 % from a
128x128_s3_sw8 tile that the certified table does not contain; the rule names only measured tiles.)
"""
from __future__ import annotations

from typing import Optional

import torch

from R3GAN2.kernels.contract import FIXED_ALPHA
from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.sm120 import ARCH
from R3GAN2.kernels.sm120 import build as _build
from R3GAN2.kernels.sm120.gemm_forward import (
    SW4, VARIANT_OPS, check_activation, check_domain, check_weight, load_verified, rule_config, run_entry, tiles_of,
)

__all__ = ["FFNBackward", "tile_for", "RULE", "TILES_USED", "EPILOGUE_VARIANTS"]

_INT32_MAX = 2 ** 31 - 1
EPILOGUE_VARIANTS = {"slope": "DXS", "residual": "DXR"}

# op -> bands ((M upper bound or None, tile), ...) -- gemm_forward.rule_config
RULE = {
    "DXR": ((None, SW4),),
    "DXS": ((None, SW4),),
}
TILES_USED = tiles_of(RULE)


def tile_for(M: int, epilogue: str = "slope") -> str:
    """The DETERMINISTIC dx tile at M rows for the slope (default) or residual epilogue by the band rule of the
    module; raises UnsupportedOperation outside the domain."""
    variant = EPILOGUE_VARIANTS.get(str(epilogue))
    if variant is None:
        raise UnsupportedOperation(f"{ARCH}.gemm_backward: unknown dx epilogue {epilogue!r} (slope / residual)")
    M = int(M)
    if M < 1:
        raise UnsupportedOperation(f"{ARCH}.gemm_backward: M = {M} rows; M >= 1 required")
    if M > _INT32_MAX:
        raise UnsupportedOperation(f"{ARCH}.gemm_backward: M = {M} must fit int32 (the GEMM problem size)")
    return rule_config(RULE, variant, M)


tile_for.rule = RULE


def _load_ext():
    """The production loader (prebuild.py): the one GEMM extension of the package, verified against both rules."""
    from R3GAN2.kernels.sm120 import gemm_forward
    return load_verified(gemm_forward.RULE, RULE)


class FFNBackward:
    """The dx GEMM.  Validates the ORIGINAL operands before the output is allocated; the
    binding re-checks natively (alignment, the compile-time slope) and raises; a kernel failure propagates."""

    def __init__(self):
        from R3GAN2.kernels.sm120 import gemm_forward
        self.rule = RULE
        self.ext = load_verified(gemm_forward.RULE, RULE)
        self._index = {n: i for i, n in enumerate(self.ext.names())}

    @property
    def cfgs(self) -> tuple:
        """Every tile name of the extension's dx entries (the measurement tool's candidate set)."""
        return tuple(sorted({n.split("_", 1)[1] for n in self._index if n.startswith("dxs_")}))

    def dx(self, dY: torch.Tensor, W: torch.Tensor, residual: Optional[torch.Tensor] = None,
           act: Optional[torch.Tensor] = None) -> torch.Tensor:
        """dY @ W + residual (residual given) or (dY @ W) * slope(act) (act given): exactly one of the two."""
        what = f"{ARCH}.gemm_backward.dx"
        if (residual is None) == (act is None):
            raise UnsupportedOperation(f"{what}: exactly one of residual / act must be given (the block's two dx calls "
                                       f"are dgrad + residual and dgrad * slope; there is no plain dx route)")
        M, K = check_activation(dY, "dY", what)
        Kw, N = check_weight(W, dY, what)
        if Kw != K:
            raise UnsupportedOperation(f"{what}: W is [{Kw}, {N}] but dY has {K} channels (W must be the forward [Cout, Cin])")
        aux_name, aux = ("act", act) if act is not None else ("residual", residual)
        Ma, Ca = check_activation(aux, aux_name, what)
        if aux.device != dY.device:
            raise UnsupportedOperation(f"{what}: {aux_name} on {aux.device}, dY on {dY.device}")
        if tuple(aux.shape[:3]) != tuple(dY.shape[:3]) or Ca != N:
            raise UnsupportedOperation(f"{what}: {aux_name} must be [N, H, W, Cin] = {tuple(dY.shape[:3]) + (N,)}, got "
                                       f"{tuple(aux.shape)}")
        _build.check_device(dY.device, what)
        M, N, K = check_domain(what, M, N, K)
        variant = "DXS" if act is not None else "DXR"
        return run_entry(self.ext, self._index, VARIANT_OPS[variant], rule_config(self.rule, variant, M), what,
                         dY, W, M, N, K, aux=aux.view(Ma, Ca), alpha=float(FIXED_ALPHA))   # the binding checks it against DX_LEAKY_SLOPE

    def symbols(self) -> list:
        return [n for n in self.ext.names() if n.startswith("dx")]
