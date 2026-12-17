# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm89 (Ada, cc 8.9) grouped 3x3 weight gradient of the fused block (L2 dW): the persistent register split-K
mma.sync kernel of gconv_kernel.cu (the wgrad table of the SAME extension as grouped_conv), with a DETERMINISTIC
configuration rule.  The shared implementation of the sm8x family: ``GroupedWgrad`` binds one
target + one rule; sm86 / sm80 instantiate it with theirs.

Kernel: one CTA = (32-channel group, peer); the 288x32 fp32 accumulator lives in registers across the CTA's
persistent tile loop (6 warps), each CTA writes ONE partial to a split-K workspace (allocated per call by the
binding), reduced in fixed peer order by gconv_wgrad_reduce -- deterministic, no atomics, bitwise run-to-run.
a1 is the SAME zero-filled halo image the forward loads (padding contributes exactly zero to dW), dz2 the 16x8
output tile (the 8x8 pair path interleaves two images); both operands bf16 channels_last, dW fp32.

    wgrad_config(N, C, H, W) -> "wg_w6_sK"   the designated configuration (6 warps, K pipeline stages)
    gconv_wgrad(a1, dz2)     -> dW fp32 [C, 32, 3, 3] contiguous

Admissible domain (the kernel's own requirements; ``wgrad_config`` raises UnsupportedOperation naming the rule):
    N >= 1, C % 128 == 0 (the binding's slab rule), and
        (H == 8 and W == 8 and N % 2 == 0)     the image-pair path (two images per tile: N even)
     or (H % 16 == 0 and W % 8 == 0)           the 16x8-tile path
    every extent <= 2^31 - 1 (int kernel arguments); C * 288 <= 2^31 - 1 (the fixed-order reduce indexes dW with an
    int); (16 * W + 9) * C <= 2^31 - 1 (the loaders' int32 per-chunk offsets from the tile origin).
    The 8x8 pair path is the designated implementation at 8x8; W % 8 (not 16) is enough for the generic path
    (the wgrad tile is TW = 8 wide), so every geometry grouped_conv.in_scope admits trains its weight gradient.
    The configuration's shared storage must fit the target's per-block limit (a resource rule checked at load;
    wg_w6_s5 / wg_w6_s6 at 102.5 / 123 KB exist in the sm80 build only).
Resources: the split-K workspace is S * peers * 36,864 B with S = C / 32 and peers = min(items, #SMs * occupancy / S)
(at most max(S, #SMs * occ) * 36,864 B: 10.5 MB on 142 SMs at occupancy 2), allocated per call from the caching
allocator by the binding.

sm89 seed (L40S; batch 1024 pins and the batch-256 SUSTAINED re-sweep of 2026-09-09):
    pair path (8x8)  : N <= 512: wg_w6_s2 ;  N > 512: wg_w6_s4
    generic (16x16, 32x32): wg_w6_s4 at both batches   -> wg_w6_s4 everywhere
(the batch band is the log-midpoint 512 between the measured batches 256 and 1024; channels other than 1024 take
the band of their path).

Contract: a1 / dz2 bf16 channels_last [N, C, H, W] on one device of the package's capability, dW
fp32 [C, 32, 3, 3] contiguous from bf16 operands, fp32 split-K partials reduced in a fixed peer order.  There is
no ``None`` return and no cuDNN / widened / TF32 route: an inadmissible request raises errors.UnsupportedOperation
BEFORE any launch, naming the operand and the rule.

Public surface (nothing else is public):
    build_extension() ; warm(device=None)
    wgrad_config(N, C, H, W) -> str           the designated configuration of a geometry (raises otherwise)
    gconv_wgrad(a1, dz2) -> dW fp32 [C, 32, 3, 3] contiguous
"""
from __future__ import annotations

import torch

from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.sm89 import TARGET
from R3GAN2.kernels.sm89 import build as _build
from R3GAN2.kernels.sm89.target import Target
from R3GAN2.kernels.tensor import unpack_gconv_wgrad as _unpack_gconv_wgrad

__all__ = ["GroupedWgrad", "build_extension", "warm", "wgrad_config", "gconv_wgrad", "designate", "RULE", "CONFIGS_USED"]

_INT32_MAX = 2 ** 31 - 1


# ------------------------------------------------------------------------------------------------ admissibility
def violation(N: int, C: int, H: int, W: int):
    """None when [N, C, H, W] is admissible for the wgrad kernel, else the violated rule (pure arithmetic)."""
    if N < 1 or C < 1 or H < 1 or W < 1:
        return "every extent must be >= 1"
    if max(N, C, H, W) > _INT32_MAX:
        return "every extent must fit int32 (kernel arguments)"
    if C % 128:
        return "C % 128 == 0 required (the binding's slab rule)"
    if C * 288 > _INT32_MAX:
        return "C * 288 <= 2^31 - 1 required (the fixed-order split-K reduce indexes dW with an int)"
    if H == 8 and W == 8:
        if N % 2:
            return "N must be even at 8x8 (the image-pair path carries two images per tile)"
    elif H % 16 or W % 8:
        return "8x8 with N even (the image-pair path) or H % 16 == 0 and W % 8 == 0 (the 16x8-tile path) required"
    if (16 * W + 9) * C > _INT32_MAX:
        return "(16 * W + 9) * C <= 2^31 - 1 required (the loaders' int32 per-chunk offsets from the tile origin)"
    return None


# ------------------------------------------------------------------------------------------------ the sm89 rule
def _rule_sm89(N: int, C: int, H: int, W: int) -> str:
    if H == 8 and W == 8:
        return "wg_w6_s2" if N <= 512 else "wg_w6_s4"
    return "wg_w6_s4"


RULE = _rule_sm89
CONFIGS_USED = ("wg_w6_s2", "wg_w6_s4")


def designate(rule, N: int, C: int, H: int, W: int):
    """(configuration name, None) for an admissible geometry, (None, the violated rule) otherwise."""
    why = violation(N, C, H, W)
    if why is not None:
        return None, why
    return rule(N, C, H, W), None


# ------------------------------------------------------------------------------------------------ the surface
class GroupedWgrad:
    """The grouped-wgrad surface of one sm8x target: ``rule(N, C, H, W) -> configuration name`` over the admissible
    domain, ``configs_used`` = every name the rule can return (verified at load)."""

    def __init__(self, target: Target, rule, configs_used: tuple, what: str):
        self.target = target
        self.rule = rule
        self.configs_used = tuple(configs_used)
        self.what = what
        self._ext = None
        self._names: list = []

    def build_extension(self, verbose: bool | None = None):
        """The extension (the grouped-conv binary of the target: one build; its wgrad table verified once)."""
        if self._ext is None:
            ext = _build.gconv_extension(self.target, verbose=verbose)
            names = list(ext.wgrad_names())
            if set(names) != set(self.configs_used) or len(names) != len(self.configs_used):
                raise RuntimeError(f"{self.what}: production exports {names} != reachable {self.configs_used}")
            for name in self.configs_used:
                if name not in names:
                    raise RuntimeError(f"{self.what}: the selection rule names {name}, which the gconv_sm{self.target.ext_arch} "
                                       f"extension's wgrad table does not define ({names})")
            self._names = names
            self._ext = ext
        return self._ext

    def warm(self, device=None) -> None:
        """Build (or load from the cache) the extension now so the first backward compiles nothing.  ``device``
        None = the current CUDA device when one exists (a GPU-less prebuild only loads the binary); a device of
        another capability raises."""
        self.build_extension()
        if device is None:
            if not torch.cuda.is_available():
                return
            device = torch.device("cuda", torch.cuda.current_device())
        device = torch.device(device)
        if device.type != "cuda":
            raise UnsupportedOperation(f"{self.what}: warm needs a CUDA device, got {device}")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        _build.check_device(self.target, device, f"{self.what}.warm")

    def wgrad_config(self, N: int, C: int, H: int, W: int) -> str:
        """The designated configuration of the geometry [N, C, H, W] (module docstring).  The extension's own
        can() of that configuration must agree (it encodes the same geometry rule and the smem budget); a
        disagreement raises rather than trying another configuration.  Any other geometry raises
        UnsupportedOperation naming the shape and the violated rule."""
        N, C, H, W = int(N), int(C), int(H), int(W)
        cfg, why = designate(self.rule, N, C, H, W)
        if cfg is None:
            raise UnsupportedOperation(f"{self.what}: shape [N={N}, C={C}, {H}x{W}] has no configuration: {why}")
        ext = self.build_extension()
        if cfg not in self.configs_used:
            raise RuntimeError(f"{self.what}: the selection rule returned {cfg!r}, which is not one of its declared "
                               f"configurations {self.configs_used}")
        if not bool(ext.can_wgrad(self._names.index(cfg), N, C, H, W)):
            raise UnsupportedOperation(f"{self.what}: shape [N={N}, C={C}, {H}x{W}] is rejected by the extension's "
                                       f"{cfg}.can() (its geometry / resource rule disagrees with this module's; no other "
                                       f"configuration is tried)")
        return cfg

    def _check_operand(self, t, name: str) -> tuple:
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            raise UnsupportedOperation(f"{self.what}: {name} must be a CUDA tensor, got {type(t).__name__}"
                                       f"{'' if not isinstance(t, torch.Tensor) else ' on ' + str(t.device)}")
        if t.dtype is not torch.bfloat16:
            raise UnsupportedOperation(f"{self.what}: {name} must be bf16, got {t.dtype}")
        if t.dim() != 4 or not t.is_contiguous(memory_format=torch.channels_last):
            raise UnsupportedOperation(f"{self.what}: {name} must be a 4-D channels_last (NHWC) tensor, got shape "
                                       f"{tuple(t.shape)} strides {tuple(t.stride())}")
        return tuple(int(v) for v in t.shape)

    def gconv_wgrad(self, a1: torch.Tensor, dz2: torch.Tensor) -> torch.Tensor:
        """dW fp32 [C, 32, 3, 3] contiguous = grouped 3x3 wgrad(a1, dz2), groups = C / 32, padding 1.  a1 = the
        block's post-activation-1 tensor, dz2 = the gradient wrt the L2 pre-activation; both bf16 channels_last
        [N, C, H, W] on one device of the package's capability with a geometry wgrad_config admits.  Deterministic
        (fixed-order split-K reduce).  Raises UnsupportedOperation before any launch on any inadmissible operand."""
        N, C, H, W = self._check_operand(a1, "a1")
        shape2 = self._check_operand(dz2, "dz2")
        if shape2 != (N, C, H, W):
            raise UnsupportedOperation(f"{self.what}: dz2 shape {shape2} must equal a1 shape {(N, C, H, W)}")
        if dz2.device != a1.device:
            raise UnsupportedOperation(f"{self.what}: a1 on {a1.device} and dz2 on {dz2.device} must share one device")
        _build.check_device(self.target, a1.device, self.what)
        cfg = self.wgrad_config(N, C, H, W)
        ext = self.build_extension()
        dw = torch.empty(C, 288, device=a1.device, dtype=torch.float32)
        ext.run_wgrad(self._names.index(cfg), a1, dz2, dw)
        return _unpack_gconv_wgrad(dw).contiguous()


# ------------------------------------------------------------------------------------------------ the sm89 instance
SURFACE = GroupedWgrad(TARGET, RULE, CONFIGS_USED, "sm89.gconv_wgrad")
build_extension = SURFACE.build_extension
warm = SURFACE.warm
wgrad_config = SURFACE.wgrad_config
gconv_wgrad = SURFACE.gconv_wgrad
