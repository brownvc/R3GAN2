# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels/sm100/gemm_backward.py
"""SM100 FFN 1x1 backward GEMM: dx with the fused residual / slope epilogue.

The CUDA config file (gemm_backward_configs.cu) exports
    dx_256x128_2x1, dx_256x256_2x1, dx_256x256_2x2
via gemm_backward_binding.cu; this wrapper makes them Python-callable and picks a tile per M (a fixed
function of M, no autotuning).  The dW GEMMs are cuBLAS, bf16 in / fp32 out (ffn_bundle._mm_wgrad).

Inputs are logical NHWC contiguous tensors, matching gemm_forward.py and
grouped_conv.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.packed_state import SignState

_THIS_DIR = Path(__file__).resolve().parent
try:                                   # standalone use without PYTHONPATH
    from R3GAN2.kernels.common import load_kernel_extension
except ImportError:
    import sys
    sys.path.insert(0, str(_THIS_DIR.parents[2]))   # repo root
    from R3GAN2.kernels.common import load_kernel_extension
_EXT = None


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT

    header = _THIS_DIR / "gemm_backward_kernel.cuh"
    bind = _THIS_DIR / "gemm_backward_binding.cu"
    inst = _THIS_DIR / "gemm_backward_configs.cu"
    packed_header = _THIS_DIR / "packed_slope_evt.cuh"
    for f in (header, packed_header, bind, inst):
        if not f.exists():
            raise FileNotFoundError(f"Missing {f}. Copy it into R3GAN2/kernels/sm100/.")

    _EXT = load_kernel_extension(
        "gemm_backward_sm100", [bind, inst], arch="100a",
        extra_cuda_cflags=["-DGEMM_BF16"],
        extra_ldflags=["-Xlinker", "--allow-shlib-undefined"],
        extra_include_paths=[_THIS_DIR],
        gate_headers=[header, packed_header],
        tag="gemm_backward")
    return _EXT


def _check_nhwc(x: torch.Tensor, name: str) -> None:
    if not (x.is_cuda and x.dtype is torch.bfloat16 and x.ndim == 4 and x.is_contiguous()):
        raise UnsupportedOperation(f"{name} must be CUDA bf16 contiguous NHWC, got "
                         f"shape={tuple(x.shape)} dtype={x.dtype} stride={tuple(x.stride())}")


def _check_w2d(w: torch.Tensor, name: str) -> None:
    if not (w.is_cuda and w.dtype is torch.bfloat16 and w.ndim == 2 and w.is_contiguous()):
        raise UnsupportedOperation(f"{name} must be CUDA bf16 contiguous 2D [Cout,Cin], got "
                         f"shape={tuple(w.shape)} dtype={w.dtype} stride={tuple(w.stride())}")


def tile_for(M: int) -> str:
    """The dx tile of an M = N * H * W (measured: the 256x128 tile below ~16k rows, 256x256 above; the 2x2
    cluster variant of the earlier sweep only won above 1M rows, outside the workload, and is not built)."""
    if M < 1:
        raise UnsupportedOperation(f"tile_for: M must be positive, got {M}")
    return "dx_256x128_2x1" if M < 16_384 else "dx_256x256_2x1"


class FFNBackward:
    def __init__(self):
        self._binding = _load_ext()

    def _pick_dx(self, M: int):
        return getattr(self._binding, tile_for(M))

    def dx(self, dY: torch.Tensor, W: torch.Tensor,
           residual: Optional[torch.Tensor] = None,
           act: Optional[torch.Tensor | SignState] = None,
           raster: int = 0,
           swizzle: int = 0) -> torch.Tensor:
        _check_nhwc(dY, "dY")
        _check_w2d(W, "W")
        if isinstance(act, SignState):
            if residual is not None:
                raise UnsupportedOperation("packed dx: residual and slope are mutually exclusive")
            shape = (int(dY.shape[0]), int(W.shape[1]), int(dY.shape[1]), int(dY.shape[2]))
            bits = act.use(shape, dY.device)
            return self._binding.dx_packed(dY, W, bits, act.kind, int(raster), int(swizzle))
        if residual is not None:
            _check_nhwc(residual, "residual")
        if act is not None:
            _check_nhwc(act, "act")
        M = int(dY.shape[0] * dY.shape[1] * dY.shape[2])
        fn = self._pick_dx(M)
        return fn(dY, W, residual, act, int(raster), int(swizzle))

    def symbols(self) -> list[str]:
        return [x for x in dir(self._binding) if x.startswith("dx_") and x != "dx_packed"]

