# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The extension builders of the sm8x family, memoized PER TARGET.

Two extensions per target, both built from the sources in this directory through the one loader
(common.load_kernel_extension: content-addressed cache, rank gate):

    gconv_sm<cc>      gconv_kernel.cu + gconv_binding.cpp       grouped 3x3 conv (act / slope epilogues) + wgrad
    gemm_ffn_sm<cc>   gemm_ffn_kernel.cu + gemm_ffn_binding.cpp the FFN 1x1 GEMMs (l1 / l1n / l3 / dxr / dxs)

The extension NAME carries the nvcc target and the build flags carry the target's resource macros
(target.Target.cuda_flags), so the content key of an sm86 build never collides with an sm89 one and a binary
built for one target is never loaded for another.  The handles live in dictionaries keyed by the target's exact
compute capability: there is no process-global binding (the former build_ext.bind_arch / _BOUND singleton is
gone), so one process may drive two 8.x generations at once, each through its own package.

The recipe is the one the L40S / A6000 certifications used: no ``-ccbin`` (nvcc runs the host compiler torch
hands it, ``$CC`` of the environment), ``-DNDEBUG``, the target's GC_* macros.  Research build flags
(the former R3GAN2_SM89_NVCC_FLAGS) do not exist: every extension has exactly one recipe.
"""
from __future__ import annotations

from pathlib import Path

from R3GAN2.kernels.common import load_kernel_extension
from R3GAN2.kernels.sm89.target import Target

_HERE = Path(__file__).resolve().parent

_GCONV: dict = {}      # (major, minor) -> the grouped-conv / wgrad extension of that target
_GEMM: dict = {}       # (major, minor) -> the FFN GEMM extension of that target


def gconv_extension(target: Target, verbose: bool | None = None):
    """The grouped-conv + wgrad extension of ``target`` (built or imported from the cache on first use; the
    same object afterwards).  Nothing is launched."""
    hit = _GCONV.get(target.cc)
    if hit is None:
        hit = _GCONV[target.cc] = load_kernel_extension(
            f"gconv_sm{target.ext_arch}",
            [_HERE / "gconv_kernel.cu", _HERE / "gconv_binding.cpp"],
            arch=target.ext_arch, verbose=verbose,
            extra_cuda_cflags=target.cuda_flags(),
            tag=f"gconv_{target.arch}")
    return hit


def gemm_extension(target: Target, verbose: bool | None = None):
    """The FFN GEMM extension of ``target`` (l1 / l1n / l3 forward and dxr / dxs backward in ONE binary; the
    gemm_forward and gemm_backward modules of the package share it)."""
    hit = _GEMM.get(target.cc)
    if hit is None:
        hit = _GEMM[target.cc] = load_kernel_extension(
            f"gemm_ffn_sm{target.ext_arch}",
            [_HERE / "gemm_ffn_kernel.cu", _HERE / "gemm_ffn_binding.cpp"],
            arch=target.ext_arch, verbose=verbose,
            extra_cuda_cflags=target.cuda_flags(),
            tag=f"gemm_ffn_{target.arch}")
    return hit


def check_device(target: Target, device, what: str) -> None:
    """Refuse a device whose compute capability is not the target's (the package serves exactly one; a sibling
    8.x capability has its own package and its own binaries)."""
    from R3GAN2.kernels.build.runtime import cached_device_cc
    from R3GAN2.kernels.errors import UnsupportedOperation
    cc = tuple(cached_device_cc(device))
    if cc != tuple(target.cc):
        raise UnsupportedOperation(f"{what}: device {device} is cc {cc[0]}.{cc[1]}; the {target.arch} package serves cc "
                                   f"{target.cc[0]}.{target.cc[1]} only (contract.ARCHS names the package of every "
                                   f"capability)")
