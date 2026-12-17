# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The cuBLAS bf16-in / fp32-out GEMM routes of the fused block: the 1x1 weight gradients and the
two mixed-precision boundary GEMMs.  bf16 operands, fp32 accumulation, fp32 result: with an fp32 output every
reduction scheme of a bf16 GEMM reduces in fp32 (the process's bf16-reduced-precision flag cannot lower it; the
policy check of contract.check_precision keeps it off anyway).  These are designated production implementations,
not fallbacks."""
from __future__ import annotations

import torch

from R3GAN2.kernels.tensor import nchw_cl_to_nhwc, nhwc_to_nchw_cl, require_nchw_cl
from R3GAN2.kernels.errors import UnsupportedOperation, first_order_only, guard_parameter_derivative


def mm_wgrad(a_nchw: torch.Tensor, b_nchw: torch.Tensor) -> torch.Tensor:
    """a^T @ b over pixels: [Ca, Cb] fp32 from two channels_last bf16 activations (permute() is a zero-copy NHWC
    view; the transpose is a cuBLAS operand transform)."""
    a2 = a_nchw.permute(0, 2, 3, 1).reshape(-1, a_nchw.shape[1])
    b2 = b_nchw.permute(0, 2, 3, 1).reshape(-1, b_nchw.shape[1])
    return torch.mm(a2.t(), b2, out_dtype=torch.float32)


def mm_fprop_1x1_fp32(x_nchw: torch.Tensor, w2d: torch.Tensor) -> torch.Tensor:
    """1x1 forward GEMM with bf16 operands and an fp32 output: the boundary blocks' L3."""
    x_nchw = require_nchw_cl(x_nchw, "mm_fprop_fp32.x")
    n, cin, h, w = x_nchw.shape
    if x_nchw.dtype is not torch.bfloat16 or w2d.dtype is not torch.bfloat16:
        raise RuntimeError("mm_fprop_fp32 requires BF16 activation/weight operands")
    x2 = x_nchw.permute(0, 2, 3, 1).reshape(-1, cin)
    y2 = torch.mm(x2, w2d.t(), out_dtype=torch.float32)
    return nhwc_to_nchw_cl(y2.reshape(n, h, w, w2d.shape[0]), (n, w2d.shape[0], h, w), "mm_fprop_fp32.y")


def mm_dgrad_1x1_fp32(dy_nchw: torch.Tensor, w2d: torch.Tensor) -> torch.Tensor:
    """1x1 input-gradient GEMM with bf16 operands and an fp32 output: the boundary blocks' L1 dgrad."""
    dy_nchw = require_nchw_cl(dy_nchw, "mm_dgrad_fp32.dy")
    n, cout, h, w = dy_nchw.shape
    if dy_nchw.dtype is not torch.bfloat16 or w2d.dtype is not torch.bfloat16:
        raise RuntimeError("mm_dgrad_fp32 requires BF16 cotangent/weight operands")
    if int(w2d.shape[0]) != int(cout):
        raise RuntimeError(f"mm_dgrad_fp32 channel mismatch: dy={cout}, weight={tuple(w2d.shape)}")
    dy2 = dy_nchw.permute(0, 2, 3, 1).reshape(-1, cout)
    dx2 = torch.mm(dy2, w2d, out_dtype=torch.float32)
    return nhwc_to_nchw_cl(dx2.reshape(n, h, w, w2d.shape[1]), (n, w2d.shape[1], h, w), "mm_dgrad_fp32.dx")


class _ImageInputVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, weight, extraction):
        wk = weight[:, :, 0, 0].to(torch.bfloat16).contiguous()
        vk = v.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
        out = mm_dgrad_1x1_fp32(vk, wk)
        ctx.save_for_backward(v, weight, wk)
        ctx.extraction = extraction
        return out if extraction else out.to(torch.bfloat16)

    @staticmethod
    def backward(ctx, g):
        first_order_only("image input-VJP backward")
        v, weight, wk = ctx.saved_tensors
        gk = g.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
        vk = v.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
        dv = mm_fprop_1x1_fp32(gk, wk).to(v.dtype) if ctx.needs_input_grad[0] else None
        dw = mm_wgrad(vk, gk).view(weight.shape) if ctx.needs_input_grad[1] else None
        return dv, dw, None


class _ImageProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, extraction):
        xk = x.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
        wk = weight[:, :, 0, 0].to(torch.bfloat16).contiguous()
        # The same tensor-core operands at both image boundaries. The extraction
        # stores bf16; aggregation keeps the fp32 accumulator as the image.
        out = mm_fprop_1x1_fp32(xk, wk)
        ctx.save_for_backward(x, weight, xk, wk)
        ctx.extraction = extraction
        return out.to(torch.bfloat16) if extraction else out

    @staticmethod
    def backward(ctx, g):
        x, weight, xk, wk = ctx.saved_tensors
        g = g.contiguous(memory_format=torch.channels_last)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            if torch.is_grad_enabled():
                dx = _ImageInputVJP.apply(g, weight, ctx.extraction)
            else:
                dx = mm_dgrad_1x1_fp32(g.to(torch.bfloat16), wk).to(x.dtype)
        if ctx.needs_input_grad[1]:
            with torch.no_grad():
                dw = mm_wgrad(g.to(torch.bfloat16), xk).view(weight.shape)
            dw = guard_parameter_derivative(dw, x, weight, g)
        return dx, dw, None


def validate_image_input(x, *, extraction):
    """Validate original image metadata before effective-weight preparation."""
    dtype = torch.float32 if extraction else torch.bfloat16
    if not (torch.is_tensor(x) and x.is_cuda and x.dtype is dtype and x.ndim == 4 and min(x.shape) > 0):
        raise UnsupportedOperation(f"image projection: positive CUDA {dtype} NCHW input required")
    if not (x.is_contiguous(memory_format=torch.channels_last) or (extraction and x.is_contiguous())):
        raise UnsupportedOperation("image projection: unsupported original input layout")
    if x.data_ptr() % (4 if extraction else 16):
        raise UnsupportedOperation("image projection: misaligned original input")


def image_projection(x, weight, *, extraction):
    """Strict image boundary: fp32 image -> bf16 trunk, or bf16 trunk -> fp32 image."""
    from R3GAN2.kernels.contract import check_precision
    check_precision()
    validate_image_input(x, extraction=extraction)
    if not (torch.is_tensor(weight) and weight.device == x.device and weight.dtype is torch.float32
            and weight.ndim == 4 and tuple(weight.shape[2:]) == (1, 1)
            and weight.shape[1] == x.shape[1] and weight.is_contiguous()):
        raise UnsupportedOperation("image projection: contiguous fp32 [Cout, Cin, 1, 1] weight required")
    if x.data_ptr() % (4 if extraction else 16) or weight.data_ptr() % 4:
        raise UnsupportedOperation("image projection: misaligned original operand")
    return _ImageProjection.apply(x, weight, bool(extraction))


def image_input_vjp(v, weight, *, extraction):
    """Explicit entry to the same differentiable VJP used by image_projection."""
    from R3GAN2.kernels.contract import check_precision
    check_precision()
    validate_image_input(v, extraction=not extraction)
    if not (torch.is_tensor(weight) and weight.device == v.device and weight.dtype is torch.float32
            and weight.ndim == 4 and tuple(weight.shape[2:]) == (1, 1)
            and weight.shape[0] == v.shape[1] and weight.is_contiguous()):
        raise UnsupportedOperation("image VJP: contiguous fp32 [Cout, Cin, 1, 1] weight required")
    if weight.data_ptr() % 4:
        raise UnsupportedOperation("image VJP: misaligned original weight")
    return _ImageInputVJP.apply(v, weight, bool(extraction))
