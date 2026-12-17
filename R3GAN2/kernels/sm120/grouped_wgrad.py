# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""R3GAN2/kernels/sm120/grouped_wgrad.py -- the grouped 3x3 weight gradient of the fused block on the RTX PRO 6000
Blackwell (cc 12.0, L2 dW).

The persistent register split-K wgrad of grouped_conv_kernel.cu (the SAME extension as grouped_conv: one binary
holds the conv and the wgrad kernels; ``build_extension`` returns that handle): one CTA = (32-channel group, peer);
a1 = the SAME zero-filled TMA halo image the forward loads (padding contributes exactly zero to dW, no edge
masking anywhere), dz2 = the 16x8 output tile (the 8x8 pair path interleaves two images) -- both channel-contiguous
while the contraction runs over pixels, so both load through transposed ldmatrix; the 288x32 fp32 accumulator lives
in registers across the CTA's persistent tile loop (6 warps, 48 regs / lane); each CTA writes ONE partial to a
split-K workspace (allocated per call by the binding) reduced in fixed peer order by gconv_wgrad_reduce --
deterministic, no atomics, bitwise run-to-run.  ONE configuration, selected by a GENERAL rule on the geometry
(no list of resolutions; nothing is tried after the designated configuration rejects; no cuDNN /
widened / TF32 route: the kernel serves every cell of its domain):

    wgrad_config(N, C, H, W) -> "wg_w6_s2"    for every admissible geometry (6 warps, 2-stage TMA ring, 42 KB,
                                              2 CTAs/SM): the winner at EVERY measured cell of the retired backend
                                              (8x8 / 16x16 / 32x32 / 64x64 x C 1024 / 2048, batch 128 and 1024,
                                              "0.52-0.60x best-cuDNN"; the 3-stage variant lost everywhere and is
                                              not instantiated)
    anything else                          -> UnsupportedOperation naming the rule

Admissible domain (the kernel's own requirements; ``wgrad_config`` raises UnsupportedOperation naming the rule):
    N >= 1, C % 128 == 0 (the binding's slab rule), and
        (H == 8 and W == 8 and N % 2 == 0)     the image-pair path (two images per tile: N even)
     or (H % 16 == 0 and W % 8 == 0)           the 16x8-tile path
    every extent <= 2^31 - 1 (int kernel arguments / TMA coordinates); 16 * W * C <= 2^31 - 1 and
    H * W * C * 2 < 2^40 (the forward kernel's limits: the wgrad shares its halo loader and TMA maps);
    C * 288 <= 2^31 - 1 (the fixed-order reduce indexes dW with an int).
    The geometry is exactly grouped_conv.in_scope's (W % 8, not 16: the wgrad tile is TW = 8 wide), so every
    geometry the forward admits trains its weight gradient.  N odd at 8x8 is refused on BOTH paths here (unlike
    sm100's wgD_r8): the pair path's TMA box carries two images.
Resources: the split-K workspace is S * peers * 36,864 B with S = C / 32 and peers = min(items, #SMs * 2 / S)
(at most max(S, 2 * #SMs) * 36,864 B: 13.9 MB on 188 SMs), allocated per call from the caching allocator by the
binding.

Contract: a1 / dz2 bf16 channels_last [N, C, H, W] on one cc 12.0 device, dW fp32 [C, 32, 3, 3]
contiguous from bf16 operands, fp32 split-K partials reduced in a fixed peer order.  There is no ``None`` return:
an inadmissible request raises errors.UnsupportedOperation (a RuntimeError) BEFORE any launch, naming the operand
and the rule.

Public surface (nothing else is public):
    build_extension() ; warm(device=None)
    CONFIGS = ("wg_w6_s2",)
    wgrad_config(N, C, H, W) -> str           the designated configuration of a geometry (raises otherwise)
    gconv_wgrad(a1, dz2) -> dW fp32 [C, 32, 3, 3] contiguous
"""
from __future__ import annotations

import torch

from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.sm120 import ARCH
from R3GAN2.kernels.sm120 import build as _build
from R3GAN2.kernels.sm120 import grouped_conv as _gc
from R3GAN2.kernels.tensor import unpack_gconv_wgrad as _unpack_gconv_wgrad

__all__ = ["build_extension", "warm", "CONFIGS", "CONFIGS_USED", "RULE", "wgrad_config", "gconv_wgrad", "designate",
           "violation"]

_WHAT = f"gconv_wgrad_{ARCH}"
CONFIGS = _gc.WGRAD_CONFIGS          # ("wg_w6_s2",): the extension's table order, verified at load
CONFIGS_USED = CONFIGS
_INT32_MAX = 2 ** 31 - 1


def build_extension(verbose: bool | None = None):
    """The extension holding the wgrad kernels: the grouped-conv extension (one build, one handle; the loader's
    content-addressed cache and rank gate apply)."""
    return _gc.ext()


def warm(device=None) -> None:
    """Build (or load from the cache) the extension now so the first backward compiles nothing.  ``device`` None =
    the current CUDA device when one exists (a GPU-less prebuild only loads the binary).  A device that is not
    cc 12.0 raises."""
    build_extension()
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", torch.cuda.current_device())
    device = torch.device(device)
    if device.type != "cuda":
        raise UnsupportedOperation(f"{_WHAT}: warm needs a CUDA device, got {device}")
    _build.check_device(device, f"{_WHAT}.warm")


# ------------------------------------------------------------------------------------------------ admissibility
def violation(N: int, C: int, H: int, W: int):
    """None when [N, C, H, W] is admissible for the wgrad, else the violated rule (pure arithmetic)."""
    why = _gc.scope_violation(N, C, H, W)          # the forward kernel's geometry: the wgrad shares its loader
    if why is not None:
        return why
    if C * 288 > _INT32_MAX:
        return "C * 288 <= 2^31 - 1 required (the split-K reduce indexes dW with an int)"
    return                                  # admissible: no violation


def _rule_sm120(N: int, C: int, H: int, W: int) -> str:
    """The one configuration of every admissible geometry (module docstring)."""
    return "wg_w6_s2"


RULE = _rule_sm120


def designate(rule, N: int, C: int, H: int, W: int):
    """(configuration name, None) for an admissible geometry, (None, the violated rule) otherwise: the general
    rule of the module docstring as pure arithmetic (no extension load, no device)."""
    why = violation(N, C, H, W)
    if why is not None:
        return None, why
    return rule(N, C, H, W), None


def wgrad_config(N: int, C: int, H: int, W: int) -> str:
    """The designated configuration of the geometry [N, C, H, W] (module docstring).  The extension's own can()
    of that configuration must agree (it encodes the same geometry rule and the configuration's shared-memory
    budget); a disagreement raises rather than trying another configuration.  Any other geometry raises
    UnsupportedOperation naming the shape and the violated rule."""
    N, C, H, W = int(N), int(C), int(H), int(W)
    cfg, why = designate(RULE, N, C, H, W)
    if cfg is None:
        raise UnsupportedOperation(f"{_WHAT}: shape [N={N}, C={C}, {H}x{W}] has no configuration: {why}")
    if not build_extension().can_wgrad(CONFIGS.index(cfg), N, C, H, W):
        raise UnsupportedOperation(f"{_WHAT}: shape [N={N}, C={C}, {H}x{W}] is rejected by the extension's "
                                   f"{cfg}.can() (its geometry / resource rule disagrees with this module's; no other "
                                   f"configuration is tried)")
    return cfg


def _check_operand(t, name: str) -> tuple:
    if not isinstance(t, torch.Tensor) or not t.is_cuda:
        raise UnsupportedOperation(f"{_WHAT}: {name} must be a CUDA tensor, got {type(t).__name__}"
                                   f"{'' if not isinstance(t, torch.Tensor) else ' on ' + str(t.device)}")
    if t.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"{_WHAT}: {name} must be bf16, got {t.dtype}")
    if t.dim() != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"{_WHAT}: {name} must be a 4-D channels_last (NHWC) tensor, got shape "
                                   f"{tuple(t.shape)} strides {tuple(t.stride())}")
    return tuple(int(v) for v in t.shape)


# ------------------------------------------------------------------------------------------------ the op
def gconv_wgrad(a1: torch.Tensor, dz2: torch.Tensor) -> torch.Tensor:
    """dW fp32 [C, 32, 3, 3] contiguous = grouped 3x3 wgrad(a1, dz2), groups = C / 32, padding 1.

    a1 = the block's post-activation-1 tensor, dz2 = the gradient wrt the L2 pre-activation; both bf16
    channels_last [N, C, H, W] on one cc 12.0 device with a geometry wgrad_config admits.  Deterministic
    (fixed-order split-K reduce).  Raises UnsupportedOperation before any launch on any inadmissible operand."""
    N, C, H, W = _check_operand(a1, "a1")
    shape2 = _check_operand(dz2, "dz2")
    if shape2 != (N, C, H, W):
        raise UnsupportedOperation(f"{_WHAT}: dz2 shape {shape2} must equal a1 shape {(N, C, H, W)}")
    if dz2.device != a1.device:
        raise UnsupportedOperation(f"{_WHAT}: a1 on {a1.device} and dz2 on {dz2.device} must share one device")
    _build.check_device(a1.device, _WHAT)
    cfg = wgrad_config(N, C, H, W)
    dw = torch.empty(C, 288, device=a1.device, dtype=torch.float32)      # k = ci + 32*kx + 96*ky
    build_extension().run_wgrad(CONFIGS.index(cfg), a1, dz2, dw)
    return _unpack_gconv_wgrad(dw).contiguous()
