# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""R3GAN2/kernels/sm90/grouped_wgrad.py -- the grouped 3x3 weight gradient of the fused block on Hopper (L2 dW).

The persistent split-K WGMMA wgrad of grouped_conv_kernel.cu (the SAME extension as grouped_conv: one binary holds
the conv and the wgrad kernels; ``build_extension`` returns that handle): a1 (the halo image, MN-major A) and dz2
(the 16x8 tile, MN-major B) straight from their TMA tiles, 9 taps as 5 m64 wgmma tiles, the 288x32 fp32
accumulator persistent in registers across the CTA's items, one fp32 partial per CTA reduced in a fixed peer order
(deterministic, no atomics).  Two configurations, selected by a GENERAL rule on the geometry (no list
of resolutions; nothing is tried after the designated configuration rejects; no cuDNN / widened / TF32 route:
the kernel serves every cell of its domain):

    wgrad_config(N, C, H, W):
        (8, 8), N even                       -> "wgw_s3_o3"   3-stage ring, 3-CTA/SM register hint
        H % 16 == 0 and W % 8 == 0:
            H * W <= 256 and C >= 2048       -> "wgw_s3_o3"
            otherwise                        -> "wgw_s2"      2-stage ring, 2-CTA/SM hint
        anything else                        -> UnsupportedOperation naming the rule
    with C % 128 == 0 (the block contract; the wgrad slab is one group of 32 channels), N >= 1, the kernel TU's
    resource limits (every extent <= 2^31 - 1, H * W * C * 2 < 2^40 B for the two TMA tensor maps) and
    C * 288 <= 2^31 - 1 (the split-K reduce indexes dW with an int).
    Seeds: the H100 SXM measurement of 2026-09 (N = 512 = the
    production per-call batch): 8x8 C 1024 / 3072 -> wgw_s3_o3 (82 / 208 us); 16x16 C 1024 -> wgw_s2 (237 us),
    C 3072 -> wgw_s3_o3 (907 us); 32x32 both widths -> wgw_s2 (933 / 3818 us); the N = 1024 cells agree.
    Unmeasured geometries (48x48, 16x32, 32x8, ...) run the same binary over more or fewer 16x8 tiles.

Real limits that remain, and what extending each one needs (a new kernel variant certified on hardware):
    * the geometry is the forward kernel's (the wgrad shares its halo loader): H % 16 != 0 and not 8x8, W % 8 != 0,
      N odd at 8x8 (the pair path's TMA box carries two images), C % 128 != 0 -- see grouped_conv.py.
    * resources: the split-K workspace is S * peers * 36,864 B with S = C / 32 and peers <= #SMs * occupancy / S,
      allocated per call from the caching allocator; the reduce's int index bounds C at 7,456,540.

Contract: a1 / dz2 bf16 channels_last [N, C, H, W] on one cc 9.0 device, dW fp32
[C, 32, 3, 3] contiguous from bf16 operands, fp32 split-K partials reduced in a fixed peer order (bitwise
run-to-run).  There is no ``None`` return: an inadmissible request raises errors.UnsupportedOperation (a
RuntimeError) BEFORE any launch, naming the operand and the rule.

Public surface (nothing else is public):
    build_extension() ; warm(device=None)
    CONFIGS = ("wgw_s2", "wgw_s3_o3")
    wgrad_config(N, C, H, W) -> str           the designated configuration of a geometry (raises otherwise)
    gconv_wgrad(a1, dz2) -> dW fp32 [C, 32, 3, 3] contiguous
"""
from __future__ import annotations

import torch

from R3GAN2.kernels.build.runtime import cached_device_cc as _cached_device_cc
from R3GAN2.kernels.common import unpack_gconv_wgrad as _unpack_gconv_wgrad
from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.sm90 import grouped_conv as _gc

__all__ = ["build_extension", "warm", "CONFIGS", "wgrad_config", "gconv_wgrad"]

CONFIGS = _gc.WGRAD_CONFIGS          # ("wgw_s2", "wgw_s3_o3"): the extension's table order, verified at load
_CC = (9, 0)
_INT32_MAX = 2 ** 31 - 1
_WIDE_C = 2048                       # the width class boundary (C 1024 vs 3072 measured)


def build_extension(verbose: bool | None = None):
    """The extension holding the wgrad kernels: the grouped-conv extension (one build, one handle; the loader's
    content-addressed cache and rank gate apply)."""
    return _gc.ext()


def warm(device=None) -> None:
    """Build (or load from the cache) the extension now so the first backward compiles nothing.  ``device`` None =
    the current CUDA device when one exists (a GPU-less prebuild only loads the binary).  A device that is not
    cc 9.0 raises."""
    build_extension()
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", torch.cuda.current_device())
    device = torch.device(device)
    if device.type != "cuda":
        raise UnsupportedOperation(f"gconv_wgrad_sm90: warm needs a CUDA device, got {device}")
    _check_cc(device)


# ------------------------------------------------------------------------------------------------ admissibility
def _check_cc(device) -> None:
    if _cached_device_cc(device) != _CC:
        raise UnsupportedOperation(f"gconv_wgrad_sm90: device {device} is cc {_cached_device_cc(device)}; this "
                                   f"package serves cc {_CC} (sm_90a) only")


def _designate(N: int, C: int, H: int, W: int):
    """(configuration name, None) for an admissible geometry, (None, the violated rule) otherwise: the general
    rule of the module docstring as pure arithmetic (no extension load, no device)."""
    why = _gc._scope_violation(N, C, H, W)          # the forward kernel's geometry: the wgrad shares its loader
    if why is not None:
        return None, why
    if C * 288 > _INT32_MAX:
        return None, "C * 288 <= 2^31 - 1 required (the split-K reduce indexes dW with an int)"
    if H == 8 and W == 8:
        return "wgw_s3_o3", None
    if H * W <= 256 and C >= _WIDE_C:
        return "wgw_s3_o3", None
    return "wgw_s2", None


def wgrad_config(N: int, C: int, H: int, W: int) -> str:
    """The designated configuration of the geometry [N, C, H, W] (module docstring).  The extension's own can()
    of that configuration must agree (it encodes the same geometry rule and the device's shared-memory budget);
    a disagreement raises rather than trying another configuration.  Any other geometry raises
    UnsupportedOperation naming the shape and the violated rule."""
    N, C, H, W = int(N), int(C), int(H), int(W)
    cfg, why = _designate(N, C, H, W)
    if cfg is None:
        raise UnsupportedOperation(f"gconv_wgrad_sm90: shape [N={N}, C={C}, {H}x{W}] has no configuration: {why}")
    if not build_extension().can_wgrad(CONFIGS.index(cfg), N, C, H, W):
        raise UnsupportedOperation(f"gconv_wgrad_sm90: shape [N={N}, C={C}, {H}x{W}] is rejected by the extension's "
                                   f"{cfg}.can() (its geometry / resource rule disagrees with this module's; no other "
                                   f"configuration is tried)")
    return cfg


def _check_operand(t, name: str) -> tuple:
    if not isinstance(t, torch.Tensor) or not t.is_cuda:
        raise UnsupportedOperation(f"gconv_wgrad_sm90: {name} must be a CUDA tensor, got {type(t).__name__}"
                                   f"{'' if not isinstance(t, torch.Tensor) else ' on ' + str(t.device)}")
    if t.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"gconv_wgrad_sm90: {name} must be bf16, got {t.dtype}")
    if t.dim() != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"gconv_wgrad_sm90: {name} must be a 4-D channels_last (NHWC) tensor, got shape "
                                   f"{tuple(t.shape)} strides {tuple(t.stride())}")
    return tuple(int(v) for v in t.shape)


# ------------------------------------------------------------------------------------------------ the op
def gconv_wgrad(a1: torch.Tensor, dz2: torch.Tensor) -> torch.Tensor:
    """dW fp32 [C, 32, 3, 3] contiguous = grouped 3x3 wgrad(a1, dz2), groups = C / 32, padding 1.

    a1 = the block's post-activation-1 tensor, dz2 = the gradient wrt the L2 pre-activation; both bf16
    channels_last [N, C, H, W] on one cc 9.0 device with a geometry wgrad_config admits.  Deterministic
    (fixed-order split-K reduce).  Raises UnsupportedOperation before any launch on any inadmissible operand."""
    N, C, H, W = _check_operand(a1, "a1")
    shape2 = _check_operand(dz2, "dz2")
    if shape2 != (N, C, H, W):
        raise UnsupportedOperation(f"gconv_wgrad_sm90: dz2 shape {shape2} must equal a1 shape {(N, C, H, W)}")
    if dz2.device != a1.device:
        raise UnsupportedOperation(f"gconv_wgrad_sm90: a1 on {a1.device} and dz2 on {dz2.device} must share one device")
    _check_cc(a1.device)
    cfg = wgrad_config(N, C, H, W)
    dw = build_extension().run_wgrad(CONFIGS.index(cfg), a1, dz2)      # fp32 [C, 288], k = ci + 32*kx + 96*ky
    return _unpack_gconv_wgrad(dw).contiguous()
