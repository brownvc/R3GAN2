# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm80 (GA100, cc 8.0) grouped 3x3 convolution surface (gconv32_act / gconv32_dgrad_slope / gconv32_conv_slope)
on the sm89 kernel built for sm_80 (gconv_sm80, GA100 resource macros), with a DOCUMENTED DEFAULT deterministic
configuration rule.  UNMEASURED: no configuration has run on an A100.  The kernel, the admissibility
rule ``in_scope``, the operand checks, the pack caches and the error behaviour are sm89/grouped_conv.py's; this
module owns its own GroupedConv instance.

Default rule and why: gc_g2w8_s2 (2 groups per slab, 8 warps, 2 stages, 87 KB: 1 CTA/SM on GA100 too) at every
route, path and batch -- the configuration that won every batch-1024 cell on BOTH measured GA10x parts (L40S and
RTX A6000) and is therefore the best-supported prior for a third part of the same ISA.  The GA100-only
configurations (gc_g2w8_s3 112 KB, gc_tw16_g2w8_s2 119 KB, gc_g2w8_s4 137 KB, gc_tw16_g2w8_s3 160 KB: more
stages / the 16-wide tile, which HBM may reward) are research-only and absent from production.
"""
from __future__ import annotations

from R3GAN2.kernels.sm80 import TARGET
from R3GAN2.kernels.sm89.grouped_conv import GroupedConv, ROUTES, in_scope, scope_violation   # noqa: F401  (re-exported)

__all__ = ["ext", "warm", "in_scope", "gconv_config", "gconv32_act", "gconv32_dgrad_slope", "gconv32_conv_slope",
           "invalidate_caches", "scope_violation", "RULE", "CONFIGS_USED", "ROUTES", "SURFACE"]


def _rule_sm80(route: str, N: int, C: int, H: int, W: int) -> str:
    return "gc_g2w8_s2"


RULE = _rule_sm80
CONFIGS_USED = ("gc_g2w8_s2",)

SURFACE = GroupedConv(TARGET, RULE, CONFIGS_USED, "sm80.gconv32")
ext = SURFACE.ext
warm = SURFACE.warm
gconv_config = SURFACE.gconv_config
gconv32_act = SURFACE.gconv32_act
gconv32_dgrad_slope = SURFACE.gconv32_dgrad_slope
gconv32_conv_slope = SURFACE.gconv32_conv_slope
invalidate_caches = SURFACE.invalidate_caches
