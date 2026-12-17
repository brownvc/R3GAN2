# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Dense grouped 3x3 weight gradients for the fused block's L2 on B200.

One dense M128N96K16 tcgen05 kernel template, with two geometry configurations:
    exactly 8x8                         -> wgD_r8, four pipeline stages
    H % 16 == 0 and W % 16 == 0         -> wgD_t16, two pipeline stages
Both use one input halo per tile and two CTA grid waves. There is no sparse
metadata, pruning, im2col, fallback, or shape-specific tuning table. The 16x16
configuration handles any tile count, including one tile and rectangles.

Inputs are bf16 channels_last [N,C,H,W] on one cc 10.0 device. Output is contiguous
fp32 [C,32,3,3]. Fixed-order split-K reduction is bitwise repeatable. N >= 1
(including odd batches at 8x8), C % 128 == 0, every extent <= INT32_MAX,
C * 288 <= INT32_MAX, and H * W * C * 2 < 2^40 bytes remain required.
Other spatial geometries require a separately validated kernel; forward support
alone does not imply support for its weight gradient.

For S=C/32 groups and items=N*(H/tile)*(W/tile), the workspace is
36,864*S*peers bytes, where peers=min(items,max(1,2*SMs//S)). It is allocated
per call from the caching allocator. Invalid requests raise UnsupportedOperation
before launch; the extension independently validates all tensor operands.

The implementation and its noinline MMA issue helper were validated with CUDA
12.9 on B200.

Public surface: build_extension(), warm(device=None), CONFIGS,
wgrad_config(N,C,H,W), and gconv_wgrad(a1,dz2).
"""
from __future__ import annotations

from pathlib import Path as _Path

import torch

from R3GAN2.kernels.build.runtime import cached_device_cc as _cached_device_cc, cuda_host_compiler_flags as _host_cxx_flags
from R3GAN2.kernels.common import load_kernel_extension as _load_kernel_extension
from R3GAN2.kernels.errors import UnsupportedOperation

_HERE = _Path(__file__).resolve().parent

__all__ = ["build_extension", "warm", "CONFIGS", "WgradSm100", "wgrad_config", "gconv_wgrad"]

CONFIGS = ("wgD_r8", "wgD_t16")
_CC = (10, 0)
_INT32_MAX = 2 ** 31 - 1
_TMA_STRIDE_LIMIT = 2 ** 40          # bytes: cuTensorMapEncodeTiled's bound on every global stride
_TILE = 16


def build_extension(verbose: bool | None = None):
    """The wgrad extension (one build; the loader's content-addressed cache and rank gate apply)."""
    return _load_kernel_extension(
        "wgrad_sm100a",
        [_HERE / "grouped_wgrad_kernel.cu",
         _HERE / "grouped_wgrad_binding.cpp"],
        arch="100a", verbose=verbose,
        extra_cuda_cflags=[*_host_cxx_flags(), "-lineinfo"],   # -ccbin: the one CUDA host-compiler choice (build/runtime)
        tag="grouped_wgrad")


class WgradSm100:
    """Name-based wrapper over the extension: names(), can(name, N, C, H, W), run(name, a1, dz2, dw) with dw fp32
    [C, 288] in the final (ci, ky, kx) order (= view(C, 32, 3, 3)).  The binding re-checks every operand natively."""

    def __init__(self, verbose: bool | None = None):
        self._ext = build_extension(verbose=verbose)
        self._names = list(self._ext.wgrad_names())
        if tuple(self._names) != CONFIGS:
            raise RuntimeError(f"grouped_wgrad: the extension's configuration table {self._names} is not the "
                               f"production table {CONFIGS}")

    def names(self):
        return list(self._names)

    def can(self, name: str, N, C, H, W) -> bool:
        return bool(self._ext.can_wgrad(self._names.index(name), int(N), int(C), int(H), int(W)))

    def run(self, name: str, a1, dz2, dw):
        self._ext.run_wgrad(self._names.index(name), a1, dz2, dw)
        return dw


_wk: WgradSm100 | None = None


def _kernels() -> WgradSm100:
    global _wk
    if _wk is None:
        _wk = WgradSm100()
    return _wk


def warm(device=None) -> None:
    """Build (or load from the cache) the extension now so the first backward compiles nothing.  ``device`` None =
    the current CUDA device when one exists (a GPU-less prebuild only loads the binary).  A device that is not
    cc 10.0 raises."""
    _kernels()
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", torch.cuda.current_device())
    device = torch.device(device)
    if device.type != "cuda":
        raise UnsupportedOperation(f"gconv_wgrad: warm needs a CUDA device, got {device}")
    _check_cc(device)


# ------------------------------------------------------------------------------------------------ admissibility
def _check_cc(device) -> None:
    if _cached_device_cc(device) != _CC:
        raise UnsupportedOperation(f"gconv_wgrad: device {device} is cc {_cached_device_cc(device)}; the training "
                                   f"contract runs on cc {_CC} only")


def _designate(N: int, C: int, H: int, W: int):
    """(configuration name, None) for an admissible geometry, (None, the violated rule) otherwise: the general
    rule of the module docstring as pure arithmetic (no extension load, no device)."""
    if N < 1 or C < 1 or H < 1 or W < 1:
        return None, "every extent must be >= 1"
    if max(N, C, H, W) > _INT32_MAX:
        return None, "every extent must fit int32 (kernel arguments / TMA coordinates)"
    if C % 128:
        return None, "C % 128 == 0 required (groups of 32 channels)"
    if C * 288 > _INT32_MAX:
        return None, "C * 288 <= 2^31 - 1 required (the split-K reduce indexes dW with an int)"
    if H * W * C * 2 >= _TMA_STRIDE_LIMIT:
        return None, "H * W * C * 2 < 2^40 required (the TMA tensor map's image-stride limit, bytes)"
    if (H, W) == (8, 8):
        return "wgD_r8", None
    if H % _TILE == 0 and W % _TILE == 0:
        return "wgD_t16", None
    return None, ("8x8 (wgD_r8) or H % 16 == 0 and W % 16 == 0 (wgD_t16's 16x16 tiles) required; "
                  "no configuration serves this geometry")


def wgrad_config(N: int, C: int, H: int, W: int) -> str:
    """Select wgD_r8 at 8x8, otherwise wgD_t16 for H and W divisible by 16.

    The geometry and resource limits above apply to both. The extension's can()
    must agree; rejection raises UnsupportedOperation without trying another path.
    """
    N, C, H, W = int(N), int(C), int(H), int(W)
    cfg, why = _designate(N, C, H, W)
    if cfg is None:
        raise UnsupportedOperation(f"gconv_wgrad: shape [N={N}, C={C}, {H}x{W}] has no configuration: {why}")
    if not _kernels().can(cfg, N, C, H, W):
        raise UnsupportedOperation(f"gconv_wgrad: shape [N={N}, C={C}, {H}x{W}] is rejected by the extension's "
                                   f"{cfg}.can() (its geometry / resource rule disagrees with this module's; no other "
                                   f"configuration is tried)")
    return cfg


def _check_operand(t, name: str) -> tuple:
    if not isinstance(t, torch.Tensor) or not t.is_cuda:
        raise UnsupportedOperation(f"gconv_wgrad: {name} must be a CUDA tensor, got {type(t).__name__}"
                                   f"{'' if not isinstance(t, torch.Tensor) else ' on ' + str(t.device)}")
    if t.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"gconv_wgrad: {name} must be bf16, got {t.dtype}")
    if t.dim() != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"gconv_wgrad: {name} must be a 4-D channels_last (NHWC) tensor, got shape "
                                   f"{tuple(t.shape)} strides {tuple(t.stride())}")
    return tuple(int(v) for v in t.shape)


# ------------------------------------------------------------------------------------------------ the op
def gconv_wgrad(a1: torch.Tensor, dz2: torch.Tensor) -> torch.Tensor:
    """dW fp32 [C, 32, 3, 3] contiguous = grouped 3x3 wgrad(a1, dz2), groups = C / 32, padding 1.

    a1 = the block's post-activation-1 tensor, dz2 = the gradient wrt the L2 pre-activation; both bf16
    channels_last [N, C, H, W] on one cc 10.0 device with a geometry wgrad_config admits (8x8, 16x16, or
    H % 16 == 0 and W % 16 == 0; C % 128 == 0; N >= 1).  Deterministic (fixed-order split-K reduce).  Raises
    UnsupportedOperation before any launch on any inadmissible operand."""
    N, C, H, W = _check_operand(a1, "a1")
    shape2 = _check_operand(dz2, "dz2")
    if shape2 != (N, C, H, W):
        raise UnsupportedOperation(f"gconv_wgrad: dz2 shape {shape2} must equal a1 shape {(N, C, H, W)}")
    if dz2.device != a1.device:
        raise UnsupportedOperation(f"gconv_wgrad: a1 on {a1.device} and dz2 on {dz2.device} must share one device")
    _check_cc(a1.device)
    cfg = wgrad_config(N, C, H, W)
    wk = _kernels()
    dw = torch.empty(C, 288, device=a1.device, dtype=torch.float32)
    wk.run(cfg, a1, dz2, dw)
    return dw.view(C, 32, 3, 3)              # the reduce writes the (ci, ky, kx) order: contiguous, no unpack copy
