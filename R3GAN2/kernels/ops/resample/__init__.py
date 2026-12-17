# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""NHWC bf16 / fp32 ratio-1 2x resampler (upfirdn2d with the fixed 4x4 filter) -- extension loader (the op surface
is ops/resample/api.py, which serves ratio 1 on this extension and ratio 2 / 4 on ops/resample/poly.py's).

`run(x, f, gain, upx, upy, downx, downy, padx0, padx1, pady0, pady1, flip, gain_s, gain_mode, other)` mirrors the
v6.3 strict plugin's `resample_r3gan_modern_debug` / `..._outgain_both` semantics bitwise for the two factor sets the
kernel instantiates (up (2, 2, 1, 1) and down (1, 1, 2, 2); same fma tap order, fp32 gain boundaries, RNE bf16
store); dgain is a deterministic fixed-order fp32 reduction instead of smem atomics.  The binding raises
(TORCH_CHECK) for any other factor set, dtype, layout, channel count or alignment: there is no other kernel.
The extension is built per compute capability of the deployment list (build/runtime.ext_arch: cc 8.6 / 8.9 / 10.0).
"""
import os

_EXT: dict = {}              # (major, minor) of the target device -> extension
_HERE = os.path.dirname(os.path.abspath(__file__))


def ext(device=None):
    """The extension built for ``device`` (None: the current device; R3GAN2_KERNEL_ARCH: prebuild without a GPU)."""
    from R3GAN2.kernels.build.runtime import cached_device_cc, ext_arch
    cap = cached_device_cc(device)
    hit = _EXT.get(cap)
    if hit is None:
        from R3GAN2.kernels.common import load_kernel_extension
        hit = _EXT[cap] = load_kernel_extension(
            f"resample_sm{cap[0]}{cap[1]}",
            [os.path.join(_HERE, "resample_kernel.cu"), os.path.join(_HERE, "resample_binding.cpp")],
            arch=ext_arch(cap), extra_cuda_cflags=["-O3"], tag="resample")
    return hit


def warm(device=None):
    """Build / import the extension for ``device`` (None: the current device) NOW and return it, so no compile
    happens inside a training step.  No silent skip: a machine without that device raises here."""
    return ext(device)
