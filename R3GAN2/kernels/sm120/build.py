# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The extension builders of the sm120 package, memoized per compute capability.

Two extensions, both built from the sources in this directory through the one loader
(common.load_kernel_extension: content-addressed cache, rank gate):

    grouped_conv_sm120   grouped_conv_kernel.cu + grouped_conv_binding.cpp   grouped 3x3 conv (act / slope) + wgrad
    gemm_ffn_sm120       gemm_ffn_kernel.cu + gemm_ffn_binding.cpp           the FFN 1x1 GEMMs (l1 / l1n / l3 / dxr / dxs)

Both are sm_120a builds: they run on compute capability 12.0 ONLY (an architecture-specific target; 12.1 or any
other sibling is refused by contract.arch_of before this package is imported, and by ``check_device`` at every
call).  The handles live in dictionaries keyed by the exact capability (there is no process-global binding, no
``bind_arch`` / ``_BOUND`` singleton: a process holding a cc 12.0 device next to another architecture drives each
through its own package), the extension NAME carries the target and the build identity keys on the nvcc target
and every flag.  The recipe is the one the Max-Q certification used (the loader's default flag set, no ``-ccbin``,
no extra macro): every extension has exactly one recipe; the former R3GAN2_SM120_* research knobs do not exist.
"""
from __future__ import annotations

from pathlib import Path

from R3GAN2.kernels.common import load_kernel_extension
from R3GAN2.kernels.sm120 import ARCH, CC, EXT_ARCH

_HERE = Path(__file__).resolve().parent

_GCONV: dict = {}      # (major, minor) -> the grouped-conv + wgrad extension
_GEMM: dict = {}       # (major, minor) -> the FFN GEMM extension


def gconv_extension(verbose: bool | None = None):
    """The grouped-conv + wgrad extension (built or imported from the cache on first use; the same object
    afterwards).  Nothing is launched."""
    hit = _GCONV.get(CC)
    if hit is None:
        hit = _GCONV[CC] = load_kernel_extension(
            f"grouped_conv_{ARCH}",
            # two-TU split: the kernel TU has ZERO torch headers (torch/extension.h in a kernel TU made ptxas spill)
            [_HERE / "grouped_conv_kernel.cu", _HERE / "grouped_conv_binding.cpp"],
            arch=EXT_ARCH, verbose=verbose,
            tag=f"gconv32_{ARCH}")
    return hit


def gemm_extension(verbose: bool | None = None):
    """The FFN GEMM extension (l1 / l1n / l3 forward and dxr / dxs backward in ONE binary; the gemm_forward and
    gemm_backward modules share it)."""
    hit = _GEMM.get(CC)
    if hit is None:
        hit = _GEMM[CC] = load_kernel_extension(
            f"gemm_ffn_{ARCH}",
            [_HERE / "gemm_ffn_kernel.cu", _HERE / "gemm_ffn_binding.cpp"],
            arch=EXT_ARCH, verbose=verbose,
            tag=f"gemm_ffn_{ARCH}")
    return hit


def check_device(device, what: str) -> None:
    """Refuse a device whose compute capability is not 12.0 (the sm_120a binaries run on that one capability)."""
    from R3GAN2.kernels.build.runtime import cached_device_cc
    from R3GAN2.kernels.errors import UnsupportedOperation
    cc = tuple(cached_device_cc(device))
    if cc != CC:
        raise UnsupportedOperation(f"{what}: device {device} is cc {cc[0]}.{cc[1]}; the {ARCH} package serves cc "
                                   f"{CC[0]}.{CC[1]} (sm_{EXT_ARCH}) only (contract.ARCHS names the package of every "
                                   f"capability)")
