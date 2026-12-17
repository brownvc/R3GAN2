# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""NHWC bf16 / fp32 POLYPHASE (channel-changing) 2x resampler (ratio 2 / 4, the 3x3 in-place filter) -- extension
loader (the op surface is ops/resample/api.py, which serves every ratio).

`run(x, f, gain, channel_ratio, forward_up, transpose, gain_side, other, write_y)` (resample_poly_binding.cpp)
launches the low->high or high->low family kernel of resample_poly_kernel.cu: forward apply (gain on the input
channels), the transposed apply (gain on the output channels), the dgain-only launch (`other` at the output
shape, `write_y=False`) and the fused transposed apply + dgain.  Numerics: the v6.3 strict polyphase plugin's
(fp32 fma chains in its tap order, ONE RNE bf16 rounding at a bf16 output, fp32 gain boundaries, a deterministic
fixed-order fp32 dgain reduction).  The binding raises (TORCH_CHECK) for every inadmissible operand and for every
kernel combination the launcher does not instantiate: there is no other kernel and no fallback.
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
            f"resample_poly_sm{cap[0]}{cap[1]}",
            [os.path.join(_HERE, "resample_poly_kernel.cu"), os.path.join(_HERE, "resample_poly_binding.cpp")],
            arch=ext_arch(cap), extra_cuda_cflags=["-O3"], tag="resample_poly")
    return hit


def warm(device=None):
    """Build / import the extension for ``device`` (None: the current device) NOW and return it, so no compile
    happens inside a training step.  No silent skip: a machine without that device raises here."""
    return ext(device)
