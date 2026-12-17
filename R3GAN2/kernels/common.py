# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Public helpers of the kernels package.

The implementation lives in ``build/`` (loader, coordination, cache, runtime) and ``tensor.py``; this module is the
stable import path for the names below and nothing else.
"""
from __future__ import annotations

from R3GAN2.kernels.build.cache import kernel_cache_dir, kernel_cache_root
from R3GAN2.kernels.build.coordination import KernelBuildFailure, build_gate, is_lead_rank
from R3GAN2.kernels.build.loader import load_kernel_extension
from R3GAN2.kernels.build.runtime import env_flag, env_int, kernel_verbose, log
from R3GAN2.kernels.tensor import pack_gconv, pack_gconv_dgrad, unpack_gconv_wgrad

__all__ = [
    "KernelBuildFailure", "build_gate", "env_flag", "env_int", "is_lead_rank",
    "kernel_cache_dir", "kernel_cache_root", "kernel_verbose", "load_kernel_extension", "log",
    "pack_gconv", "pack_gconv_dgrad", "unpack_gconv_wgrad",
]
