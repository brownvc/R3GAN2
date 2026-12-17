# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Production db / ds channel reductions of the FFN L1 backward: the SWEEP tree only.

For dz [M, C] bf16 (the zero-copy NHWC view of the channels-last dz1) and noise [M] fp32 (the exact noise column of
the L1 forward):
    db[c] = sum_m dz[m, c]            ds[c] = sum_m noise[m] * dz[m, c]
in fp32 (fmaf at the leaf for ds; the noise is never quantized), fp32 outputs.  ONE association, the S-017 SWEEP
tree (dbds_reduce_kernel.cu): G = 1024 partials of 16-row blocks in a grid-wide address-ordered sweep, fold 32, then
32 -> 1; shape-deterministic (constants only) and hardware-independent, so a replay is bitwise.  ``reduce_dbds`` (the
noise blocks) and ``reduce_db`` (the noise-free blocks: the same partial kernel without the ds leaf) share the tree,
so reduce_db(dz) == reduce_dbds(dz, noise)[0] bitwise.

Admissibility (both entries): dz a CUDA bf16 contiguous 2-D tensor with M > 0 and C % 4 == 0; noise (reduce_dbds) a
CUDA fp32 contiguous 1-D tensor of M entries on dz's device.  A violation raises UnsupportedOperation (a
RuntimeError) HERE, naming the operand and the rule, before the extension is called; the binding repeats every rule
as a TORCH_CHECK (plus the 8-byte storage alignment of dz) before any launch.  There is no other route: nothing is
cast, copied, padded or reshaped into admissibility, no torch.sum, no reference tree, and no environment variable
changes what runs, including the former R3GAN2_DBDS_SWEEP / R3GAN2_DBDS_T2 / R3GAN2_DBDS_VEC knobs.

The extension is plain CUDA, built per compute capability of the shared-op deployment list (cc 8.6 / 8.9 / 10.0,
the _ARCH_FOR table below); any other capability raises in _arch_for before a build
is attempted, never a sibling build of the same major.  ``warm(device)`` builds / imports it for one device.
"""
from __future__ import annotations

import os

import torch

from R3GAN2.kernels.errors import UnsupportedOperation

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXT: dict = {}      # nvcc arch string of the target device -> extension

# nvcc arch per compute capability: the shared-op build list (training on 10.0, the
# evaluator's forward-only shared ops on 8.6 / 8.9).  Anything else raises; a sibling capability of the same major is
# never mapped.
_ARCH_FOR = {(8, 0): "80", (8, 6): "86", (8, 9): "89", (9, 0): "90", (10, 0): "100", (12, 0): "120"}


def _arch_for(cap) -> str:
    major, minor = int(cap[0]), int(cap[1])
    arch = _ARCH_FOR.get((major, minor))
    if arch is None:
        known = ", ".join(f"{a}.{b}" for a, b in sorted(_ARCH_FOR))
        raise RuntimeError(f"dbds_reduce: no kernel build target for compute capability {major}.{minor}: the "
                           f"reduction is built for cc {known} only")
    return arch


def _ext(device=None):
    """The extension built for ``device`` (None: the current device; R3GAN2_KERNEL_ARCH: GPU-less prebuild)."""
    from R3GAN2.kernels.build.runtime import cached_device_cc
    arch = _arch_for(cached_device_cc(device))
    hit = _EXT.get(arch)
    if hit is None:
        from R3GAN2.kernels.common import load_kernel_extension
        hit = _EXT[arch] = load_kernel_extension(
            f"r3gan2_dbds_reduce_sm{arch}",
            [os.path.join(_HERE, "dbds_reduce_kernel.cu"), os.path.join(_HERE, "dbds_reduce_binding.cpp")],
            arch=arch, tag="dbds_reduce")
    return hit


def warm(device=None) -> None:
    """Build / import the extension for ``device`` (None: the current device)."""
    _ext(device)


def _check_dz(dz) -> None:
    """The dz rules: a CUDA bf16 contiguous 2-D [M, C] tensor, M > 0, C % 4 == 0.  Raises before the binding."""
    if not torch.is_tensor(dz):
        raise UnsupportedOperation(f"dbds_reduce: dz must be a tensor, got {type(dz).__name__}")
    if not dz.is_cuda:
        raise UnsupportedOperation(f"dbds_reduce: dz must be a CUDA tensor, got device {dz.device}")
    if dz.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"dbds_reduce: dz must be bf16, got {dz.dtype} (the reduction never casts)")
    if dz.dim() != 2:
        raise UnsupportedOperation(f"dbds_reduce: dz must be 2-D [M, C], got {dz.dim()} dimensions {tuple(dz.shape)}")
    if not dz.is_contiguous():
        raise UnsupportedOperation(f"dbds_reduce: dz must be contiguous [M, C] (row-major), got strides "
                                   f"{tuple(dz.stride())} (the reduction never copies)")
    M, C = int(dz.shape[0]), int(dz.shape[1])
    if M < 1:
        raise UnsupportedOperation(f"dbds_reduce: dz must have M > 0 rows, got M = {M}")
    if C < 4 or C % 4 != 0:
        raise UnsupportedOperation(f"dbds_reduce: dz must have C % 4 == 0 channels (the sweep reads 4 bf16 per lane), "
                                   f"got C = {C}")


def _check_noise(noise, dz) -> None:
    """The noise rules: a CUDA fp32 contiguous 1-D tensor of dz's row count on dz's device.  Raises before the binding."""
    if not torch.is_tensor(noise):
        raise UnsupportedOperation(f"dbds_reduce: noise must be a tensor, got {type(noise).__name__}")
    if not noise.is_cuda or noise.device != dz.device:
        raise UnsupportedOperation(f"dbds_reduce: noise must be on dz's device {dz.device}, got {noise.device}")
    if noise.dtype is not torch.float32:
        raise UnsupportedOperation(f"dbds_reduce: noise must be fp32, got {noise.dtype} (the noise is never quantized)")
    if noise.dim() != 1:
        raise UnsupportedOperation(f"dbds_reduce: noise must be 1-D [M], got {noise.dim()} dimensions {tuple(noise.shape)}")
    if not noise.is_contiguous():
        raise UnsupportedOperation(f"dbds_reduce: noise must be contiguous [M], got strides {tuple(noise.stride())}")
    if int(noise.shape[0]) != int(dz.shape[0]):
        raise UnsupportedOperation(f"dbds_reduce: noise must have M = {int(dz.shape[0])} entries (dz's row count), "
                                   f"got {int(noise.shape[0])}")


def reduce_db(dz2d: torch.Tensor) -> torch.Tensor:
    """db [C] fp32 = column sums of dz2d (bf16 contiguous [M, C], M > 0, C % 4 == 0) through the SWEEP tree.
    Raises UnsupportedOperation for any other dz2d before the extension is called."""
    _check_dz(dz2d)
    return _ext(dz2d.device).reduce_db(dz2d)


def reduce_dbds(dz2d: torch.Tensor, noise_col: torch.Tensor) -> torch.Tensor:
    """[2, C] fp32 = (db, ds) of dz2d (bf16 contiguous [M, C], M > 0, C % 4 == 0) and noise_col (fp32 contiguous
    [M] on dz2d's device) through the SWEEP tree; row 0 is bitwise reduce_db(dz2d).  Raises UnsupportedOperation
    for any other operand before the extension is called."""
    _check_dz(dz2d)
    _check_noise(noise_col, dz2d)
    return _ext(dz2d.device).reduce_dbds(dz2d, noise_col)
