# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Fused magnitude-preserving weight normalization (single weight and batched).

eff = scale * (x - mean_row(x) if centered) / (eps + ||x_c||_row/sqrt(K)), cast to out dtype (rows -> RMS 1): the
formula of ffn_reference.effective_weight_ref, in fp32, with one cast at the end.  One launch forward, one launch
backward per call; `effective_weights([...])` normalizes a whole list in ONE launch.  Association-class vs torch's
cascade-sum vector_norm (certified by tests/test_normweight.py + a training gate).  Built per compute capability of
all six supported architectures through build/runtime.ext_arch (contract.ARCHS);
any other capability raises there before a build is attempted, and nothing is substituted.  ``warm(device)`` builds /
imports the extension for one device (api.preflight calls it before step 1).
"""
import math
import os
import torch
from R3GAN2.kernels.errors import UnsupportedOperation, first_order_only

_EXT: dict = {}              # (major, minor) of the target device -> extension
_HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 1e-4


def _ext(device=None):
    """The extension built for ``device`` (None: the current device)."""
    from R3GAN2.kernels.build.runtime import cached_device_cc, ext_arch
    cap = cached_device_cc(device)
    hit = _EXT.get(cap)
    if hit is None:
        from R3GAN2.kernels.common import load_kernel_extension
        hit = _EXT[cap] = load_kernel_extension(
            f"normweight_sm{cap[0]}{cap[1]}",
            [os.path.join(_HERE, "normweight_kernel.cu"), os.path.join(_HERE, "normweight_binding.cpp")],
            arch=ext_arch(cap), extra_cuda_cflags=["-O3"], tag="normweight")
    return hit


def warm(device=None) -> None:
    """Build / import the extension for ``device`` (None: the current device)."""
    _ext(device)


class _FusedNormalize(torch.autograd.Function):
    """Batched: xs (fp32 2-D contiguous views) -> effs (out dtype). Gradients flow to every x."""

    @staticmethod
    def forward(ctx, centered, scales, out_bf16, *xs):
        outs, stats = _ext(xs[0].device).fwd(list(xs), list(centered), list(scales), bool(out_bf16), EPS)
        ctx.centered, ctx.scales, ctx.out_bf16 = list(centered), list(scales), bool(out_bf16)
        ctx.save_for_backward(*xs, *stats)
        return tuple(outs)

    @staticmethod
    def backward(ctx, *gs):
        first_order_only("normalization backward")
        n = len(ctx.centered)
        saved = ctx.saved_tensors
        xs, stats = list(saved[:n]), list(saved[n:])
        want = torch.bfloat16 if ctx.out_bf16 else torch.float32
        gl = [(g if g is not None else torch.zeros_like(xs[i], dtype=want)).to(want).contiguous() for i, g in enumerate(gs)]
        gxs = _ext(xs[0].device).bwd(xs, stats, gl, ctx.centered, ctx.scales, ctx.out_bf16, EPS)
        return (None, None, None, *gxs)


def validate_weight(x, *, device=None):
    """Metadata-only contract of the scalar-load native normalizer, before views or extension loading."""
    if not (torch.is_tensor(x) and x.is_cuda and x.dtype is torch.float32):
        raise UnsupportedOperation("effective_weight: the raw weight must be an fp32 CUDA tensor")
    if device is not None and x.device != device:
        raise UnsupportedOperation(f"effective_weight: all weights must be on device {device}")
    if x.dim() < 2 or min(x.shape) < 1:
        raise UnsupportedOperation("effective_weight: a positive, at least 2-D weight (rows = dim 0) is required")
    if not x.is_contiguous():
        raise UnsupportedOperation("effective_weight: the original raw weight must be contiguous; no layout repair is supported")
    if x.data_ptr() % 4:
        raise UnsupportedOperation("effective_weight: fp32 storage must be 4-byte aligned")
    # stats use 3*r int32 indexing; the row descriptor and thread-strided K loop use int32.
    if 3 * x.shape[0] > 2**31 - 1 or x.numel() // x.shape[0] > 2**31 - 256:
        raise UnsupportedOperation("effective_weight: row statistics or thread-strided row width exceed int32 indexing")


def effective_weights(xs, centered, scales, out_dtype):
    """Contiguous fp32 CUDA weights, rank >= 2, rows = dim 0. All originals are checked before any view.

    The native normalizer scalar-loads fp32, so natural 4-byte storage alignment suffices. Gradients are first-order;
    supported R1 traverses this forward and one ordinary backward, not a differentiable normalization backward.
    """
    xs, centered, scales = tuple(xs), tuple(centered), tuple(scales)
    if not xs or len(xs) != len(centered) or len(xs) != len(scales):
        raise UnsupportedOperation("effective_weights: a nonempty list with one centered flag and scale per weight is required")
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise UnsupportedOperation("effective_weights: output dtype must be fp32 or bf16")
    validate_weight(xs[0])
    for x in xs[1:]:
        validate_weight(x, device=xs[0].device)
    if sum(x.shape[0] for x in xs) > (2**31 - 1) // 3:
        raise UnsupportedOperation("effective_weights: aggregate row statistics exceed int32 indexing")
    if any(torch.is_tensor(s) for s in scales):
        raise UnsupportedOperation("effective_weights: scales must be plain finite scalars")
    scales = tuple(float(s) for s in scales)
    if not all(math.isfinite(s) for s in scales):
        raise UnsupportedOperation("effective_weights: scales must be finite")
    flat = [x.view(x.shape[0], -1) for x in xs]
    outs = _FusedNormalize.apply([int(c) for c in centered], scales, out_dtype == torch.bfloat16, *flat)
    return [o.view(x.shape) for o, x in zip(outs, xs)]


def effective_weight(x, centered, scale, out_dtype):
    return effective_weights([x], [centered], [scale], out_dtype)[0]
