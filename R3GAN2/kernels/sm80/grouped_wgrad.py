# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm80 (GA100, cc 8.0) grouped 3x3 weight gradient on the sm89 kernel built for sm_80 (the wgrad table of
gconv_sm80), with a DOCUMENTED DEFAULT deterministic configuration rule.  UNMEASURED on an A100.
The kernel, the admissible domain, the operand checks and the error behaviour are sm89/grouped_wgrad.py's.

Default rule and why: wg_w6_s4 (6 warps, 4 stages, 82 KB) at every geometry -- the L40S winner at every
batch-1024 cell and the A6000 winner at 32x32; the deepest pipeline certified on both 99 KB parts.  The GA100-only
stages wg_w6_s5 (102.5 KB) / wg_w6_s6 (123 KB) are research-only and absent from production.
"""
from __future__ import annotations

from R3GAN2.kernels.sm80 import TARGET
from R3GAN2.kernels.sm89.grouped_wgrad import GroupedWgrad, designate, violation   # noqa: F401  (re-exported)

__all__ = ["build_extension", "warm", "wgrad_config", "gconv_wgrad", "designate", "violation", "RULE", "CONFIGS_USED", "SURFACE"]


def _rule_sm80(N: int, C: int, H: int, W: int) -> str:
    return "wg_w6_s4"


RULE = _rule_sm80
CONFIGS_USED = ("wg_w6_s4",)

SURFACE = GroupedWgrad(TARGET, RULE, CONFIGS_USED, "sm80.gconv_wgrad")
build_extension = SURFACE.build_extension
warm = SURFACE.warm
wgrad_config = SURFACE.wgrad_config
gconv_wgrad = SURFACE.gconv_wgrad
