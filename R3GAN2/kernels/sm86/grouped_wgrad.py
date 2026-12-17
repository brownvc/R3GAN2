# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm86 (GA102, cc 8.6) grouped 3x3 weight gradient on the sm89 kernel built for sm_86 (the wgrad table of
gconv_sm86), with the sm86-MEASURED deterministic configuration rule.  The kernel, the admissible
domain, the operand checks and the error behaviour are sm89/grouped_wgrad.py's.

sm86 seed (RTX A6000: the 1x cells C = 1024 at batch
1024): wg_w6_s3 at 8x8 and 16x16, wg_w6_s4 at 32x32 (the wgrad reads 1.74x its halo operand on the 6 MB L2 and
is DRAM-bound at 89 %; the deeper pipeline pays at the larger tile count).  The 2026-09-09 batch-256 re-sweep
preferred wg_w6_s2 (r16) / wg_w6_s3 (r32) per op but LOST the interleaved in-training A/B by 1-1.7 %, so the
batch-1024 pins are the rule, extended by the pixel band (log-midpoint 512 between the measured 256 and 1024
pixels per image):
    8x8 (pair path) and H * W <= 512 : wg_w6_s3
    H * W > 512                      : wg_w6_s4
"""
from __future__ import annotations

from R3GAN2.kernels.sm86 import TARGET
from R3GAN2.kernels.sm89.grouped_wgrad import GroupedWgrad, designate, violation   # noqa: F401  (re-exported)

__all__ = ["build_extension", "warm", "wgrad_config", "gconv_wgrad", "designate", "violation", "RULE", "CONFIGS_USED", "SURFACE"]


def _rule_sm86(N: int, C: int, H: int, W: int) -> str:
    return "wg_w6_s3" if H * W <= 512 else "wg_w6_s4"


RULE = _rule_sm86
CONFIGS_USED = ("wg_w6_s3", "wg_w6_s4")

SURFACE = GroupedWgrad(TARGET, RULE, CONFIGS_USED, "sm86.gconv_wgrad")
build_extension = SURFACE.build_extension
warm = SURFACE.warm
wgrad_config = SURFACE.wgrad_config
gconv_wgrad = SURFACE.gconv_wgrad
