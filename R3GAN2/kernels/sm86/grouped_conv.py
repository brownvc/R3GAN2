# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm86 (GA102, cc 8.6) grouped 3x3 convolution surface (gconv32_act / gconv32_dgrad_slope / gconv32_conv_slope)
on the sm89 kernel built for sm_86 (gconv_sm86), with the sm86-MEASURED deterministic configuration rule.
The kernel, the admissibility rule ``in_scope`` (the same tile geometry and int32 limits), the
operand checks, the pack caches and the error behaviour are sm89/grouped_conv.py's; this module owns its own
GroupedConv instance (its own caches, its own extension handle).

sm86 seed (RTX A6000, with the slope loads hoisted ahead of
the K-loop (GC_SLOPE_HOIST, -19 % dgrad-slope there): the 1x cells C = 1024 at batch 1024, res 8 / 16 / 32):
gc_g2w8_s2 (2 groups per slab, 8 warps, 2 stages, 87 KB, 1 CTA/SM) won plain / act / slope at EVERY cell.  The
2026-09-09 batch-256 sustained re-sweep preferred per-op 4-warp configs, but the interleaved in-training A/B on
the A6000 LOST 1-1.7 % with them, so the rule is ONE configuration:
    act / slope, every path and batch: gc_g2w8_s2
"""
from __future__ import annotations

from R3GAN2.kernels.sm86 import TARGET
from R3GAN2.kernels.sm89.grouped_conv import GroupedConv, ROUTES, in_scope, scope_violation   # noqa: F401  (re-exported)

__all__ = ["ext", "warm", "in_scope", "gconv_config", "gconv32_act", "gconv32_dgrad_slope", "gconv32_conv_slope",
           "invalidate_caches", "scope_violation", "RULE", "CONFIGS_USED", "ROUTES", "SURFACE"]


def _rule_sm86(route: str, N: int, C: int, H: int, W: int) -> str:
    return "gc_g2w8_s2"


RULE = _rule_sm86
CONFIGS_USED = ("gc_g2w8_s2",)

SURFACE = GroupedConv(TARGET, RULE, CONFIGS_USED, "sm86.gconv32")
ext = SURFACE.ext
warm = SURFACE.warm
gconv_config = SURFACE.gconv_config
gconv32_act = SURFACE.gconv32_act
gconv32_dgrad_slope = SURFACE.gconv32_dgrad_slope
gconv32_conv_slope = SURFACE.gconv32_conv_slope
invalidate_caches = SURFACE.invalidate_caches
