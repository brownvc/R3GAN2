# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Resampler API on the fast NHWC kernels -- every width transition of the model constructor: the
ratio-1 interpolative 2x up / down (`resample_kernel.cu`, the fixed fp32 4x4 filter) and the ratio-2 / ratio-4
polyphase channel-changing transitions (`resample_poly_kernel.cu`, the fixed fp32 3x3 in-place filter), each the
DESIGNATED implementation of its ratio.  The package installer binds these on the model's resampler instances
(`R3GAN2/kernels/install.py` -> `api.resample` / `api.resample_explicit_vjp` -> here).

    resample(x, f, channel_gain, ratio, up) -> y                          y = A(g * x)
    explicit_vjp(v, f, input_shape, channel_gain, ratio, up) -> v_in      v_in = g * A^T v   (the transpose, gain included)

Geometry of A on x [N, C, H, W]:
    ratio 1, up:   [N, C, 2H, 2W]   zero-insert by 2, pad (2, 1) per axis, convolve with f, x 4 (v6.3 interpolative up)
    ratio 1, down: [N, C, H/2, W/2] pad (1, 1), convolve with f, stride 2
    ratio r, up:   [N, C/r, 2H, 2W] phase expand (r = 2) / pixel shuffle, depthwise 3x3 f   (v6.3 polyphase up)
    ratio r, down: [N, rC, H/2, W/2] depthwise 3x3 f, pixel unshuffle, phase-pair average (r = 2)
`channel_gain` (fp32 [C], the INPUT channels of A; for the VJP the output side of A^T, the same boundary) is optional
for ratio 1 and REQUIRED for ratio 2 / 4 (the model's transitions always carry the accumulated-variance gain).

Admissibility is GENERAL -- rules on the actual dimensions, never a list of shapes -- and every failure raises
`UnsupportedOperation` (a RuntimeError) on the host BEFORE any launch:
  * ratio in {1, 2, 4}; x / v a CUDA bf16 or fp32 rank-4 channels_last-contiguous tensor with 16-byte-aligned
    storage (offset views are refused), positive dimensions, batch <= 65535 (the kernels' grid.z);
  * ratio 1: C % 64 == 0 (bf16) / C % 32 == 0 (fp32) -- one CTA owns 8 channel vectors of 16 bytes; f a fixed (no
    grad) contiguous fp32 4x4 tensor on the input device; channel_gain None or a contiguous fp32 [C] tensor there;
  * ratio 2 / 4: the NARROW channel side (the high-resolution side: C/r for up, C for down) % 8 == 0 (bf16) / % 4 == 0
    (fp32) -- one 16-byte channel vector; for up C % r == 0; f a fixed contiguous fp32 3x3 tensor on the input
    device; channel_gain a contiguous fp32 [C] tensor there (required; a scalar gain is unsupported);
  * down (either ratio): even input H and W;
  * explicit_vjp: `input_shape` rank 4 positive, v exactly the forward output shape of `input_shape` under the same
    (ratio, up) (the transpose's own rules -- the narrow side, even extents -- follow from that), channel_gain of
    input_shape[1] values.
The binding's TORCH_CHECKs repeat the operand checks natively; the polyphase binding also raises for any kernel
combination the launcher does not instantiate (never a substitute).  A channel-changing transition is never served
by a ratio-1 operation.  Real limits that remain: batch <= 65535 (grid.z; the trainer's per-call batch), the
channel multiples above (the 16-byte channel-vector loads of both kernels), int32 extents.

Numerics are the kernels' own and match the v6.3 strict plugins bitwise: fp32 filter / gain / accumulation (fma
chains in the plugins' tap order), ONE bf16 rounding at a bf16 output (none for fp32), dgain a deterministic
fixed-order fp32 reduction.  Autograd: the ordinary backward of `resample` is the transposed
launch (dx bitwise `explicit_vjp(dy)` when no gain gradient is needed; with one, the fused dx + dgain launch of the
same association); `explicit_vjp` is itself differentiable once (its backward is the forward launch: ratio 1 with the
gain on the output side, v6.3's commuting arithmetic; ratio 2 / 4 with the gain on the input side, since a gain
cannot commute through a channel-changing operator; plus dgain = sum v * A(u) / sum u * A^T v), which the R1
penalty's backward uses.  Ordinary input backward uses the differentiable VJP when create_graph=True.
Differentiating the VJP backward or ordinary gain gradient again raises.  The autograd cotangent handed to a backward is
materialized channels_last (autograd chooses its strides); that is the only layout copy in this module and it never
touches a caller's operand.
Batteries: tests/test_resample_api.py (generated cells of every ratio vs the fp64 oracles, identities, rejections
with a launch spy), tests/test_resample.py (ratio 1 vs the fp64 reference), tests/test_resample_poly.py (ratio 2 / 4
vs the fp64 polyphase reference).
"""
import operator

import torch

from R3GAN2.kernels.errors import UnsupportedOperation, guard_parameter_derivative
from . import ext as _ext_ratio1
from .poly import ext as _ext_poly

RATIOS = (1, 2, 4)                                   # 1 = interpolative (ratio-1 kernel), 2 / 4 = polyphase kernel
FILTER_TAPS = {1: 4, 2: 3, 4: 3}                    # the fixed filter of each ratio (CreateLowpassKernel(Inplace=ratio != 1))
BATCH_MAX = 65535                                    # the kernels' grid.z
CHANNEL_MULTIPLE = {                                 # the channel multiple of the kernel's channel axis per dtype
    1: {torch.bfloat16: 64, torch.float32: 32},      # ratio 1: one CTA = 8 channel vectors of 16 B, no partial block
    2: {torch.bfloat16: 8, torch.float32: 4},        # polyphase: the NARROW side in whole 16-B channel vectors
    4: {torch.bfloat16: 8, torch.float32: 4},
}


# ------------------------------------------------------------------------------------------- host admissibility
def _describe(t):
    if not isinstance(t, torch.Tensor):
        return type(t).__name__
    return f"{str(t.dtype)[6:]} {tuple(t.shape)} on {t.device}{' requires_grad' if t.requires_grad else ''}"


def _ratio(ratio):
    """The channel ratio as one of RATIOS (an integer; a bool or anything else is refused)."""
    r = None
    if not isinstance(ratio, bool):
        try:
            r = operator.index(ratio)
        except TypeError:
            r = None
    if r not in RATIOS:
        raise UnsupportedOperation(f"channel ratio must be 1 (the interpolative resampler), 2 or 4 (the polyphase transitions), "
                                   f"got {ratio!r}")
    return r


def _shape4(shape, what):
    """``shape`` as a 4-tuple of positive ints."""
    try:
        shape = tuple(operator.index(s) for s in shape)
    except TypeError:
        raise UnsupportedOperation(f"{what} must be a rank-4 shape [N, C, H, W], got {shape!r}") from None
    if len(shape) != 4:
        raise UnsupportedOperation(f"{what} must be rank 4 [N, C, H, W], got {shape}")
    if min(shape) <= 0:
        raise UnsupportedOperation(f"{what} must have positive dimensions, got {shape}")
    return shape


def _output_shape(shape, ratio, low_to_high, what):
    """The shape A maps ``shape`` to in the data direction ``low_to_high`` (the forward's ``up``; ``not up`` for
    the transpose): up divides the channels by the ratio and doubles the extents, down multiplies the channels and
    halves the (even) extents."""
    n, c, h, w = _shape4(shape, what)
    if low_to_high:
        if c % ratio:
            raise UnsupportedOperation(f"{what}: {c} input channels are not divisible by the channel ratio {ratio} "
                                       f"(a ratio-{ratio} upsampler maps C -> C / {ratio} channels)")
        return n, c // ratio, 2 * h, 2 * w
    if h % 2 or w % 2:
        raise UnsupportedOperation(f"{what}: downsampling requires an even input height and width, got {h}x{w}")
    return n, c * ratio, h // 2, w // 2


def output_shape(input_shape, ratio, up):
    """The forward output shape of ``resample`` on an input of ``input_shape`` (the VJP's cotangent shape); raises
    UnsupportedOperation for an inadmissible geometry."""
    return _output_shape(input_shape, _ratio(ratio), bool(up), "resampler input_shape")


def _check_tensor(x, what):
    """The kernels' operand contract for an activation: CUDA, bf16 / fp32, rank 4, channels_last contiguous,
    16-byte-aligned storage, positive dims, batch <= 65535."""
    if not isinstance(x, torch.Tensor):
        raise UnsupportedOperation(f"{what} must be a tensor, got {type(x).__name__}")
    if not x.is_cuda:
        raise UnsupportedOperation(f"{what} must be a CUDA tensor, got device {x.device}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise UnsupportedOperation(f"{what} must be bf16 or fp32, got {x.dtype}")
    if x.ndim != 4:
        raise UnsupportedOperation(f"{what} must be rank 4 [N, C, H, W], got shape {tuple(x.shape)}")
    if min(x.shape) <= 0:
        raise UnsupportedOperation(f"{what} must have positive dimensions, got {tuple(x.shape)}")
    if not x.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"{what} must be channels_last contiguous (NHWC storage), got strides {tuple(x.stride())} "
                                   f"for shape {tuple(x.shape)}")
    if x.data_ptr() % 16:
        raise UnsupportedOperation(f"{what} must have a 16-byte-aligned data pointer (channel-vector loads); offset views are unsupported")
    if x.shape[0] > BATCH_MAX:
        raise UnsupportedOperation(f"{what}: batch {x.shape[0]} exceeds the kernels' grid limit {BATCH_MAX}")


def _check_filter(f, x, ratio):
    k = FILTER_TAPS[ratio]
    if not (isinstance(f, torch.Tensor) and f.is_cuda and f.device == x.device and f.dtype == torch.float32
            and tuple(f.shape) == (k, k) and f.is_contiguous() and not f.requires_grad):
        raise UnsupportedOperation(f"filter must be a fixed (no grad) contiguous fp32 {k}x{k} tensor on the input device {x.device} "
                                   f"(the {'4x4 interpolative' if ratio == 1 else '3x3 in-place polyphase'} lowpass of ratio {ratio}), "
                                   f"got {_describe(f)}")


def _check(x, f, ratio, low_to_high, what):
    """Every host check of one launch on ``x`` in the data direction ``low_to_high``; returns the output shape."""
    _check_tensor(x, what)
    out = _output_shape(x.shape, ratio, low_to_high, what)
    _check_filter(f, x, ratio)
    multiple = CHANNEL_MULTIPLE[ratio][x.dtype]
    narrow = out[1] if low_to_high else int(x.shape[1])          # the high-resolution side's channels (== C for ratio 1)
    if narrow % multiple:
        if ratio == 1:
            raise UnsupportedOperation(f"Unsupported channel count {narrow} for {what}: the {str(x.dtype)[6:]} ratio-1 kernel "
                                       f"requires a multiple of {multiple} (8 channel vectors of 16 bytes per CTA)")
        raise UnsupportedOperation(f"Unsupported channel count for {what}: the {str(x.dtype)[6:]} ratio-{ratio} polyphase kernel "
                                   f"requires the narrow side ({narrow} channels: {tuple(x.shape)} -> {out}) to be a multiple of "
                                   f"{multiple} (one 16-byte channel vector)")
    return out


def _gain(gain, x, channels, ratio):
    """None (ratio 1 only), or the fp32 [C] gain as a flat VIEW (no copy: gradients reach the caller's tensor)."""
    if gain is None:
        if ratio != 1:
            raise UnsupportedOperation(f"channel_gain is required for the polyphase ratio-{ratio} transition (a contiguous fp32 "
                                       f"tensor of {channels} values on the input device {x.device}); None was given")
        return None
    if not (isinstance(gain, torch.Tensor) and gain.is_cuda and gain.device == x.device and gain.dtype == torch.float32
            and gain.numel() == channels and gain.is_contiguous()):
        raise UnsupportedOperation(f"channel_gain must be {'None or ' if ratio == 1 else ''}a contiguous fp32 tensor of {channels} values "
                                   f"on the input device {x.device} (a scalar gain is unsupported), got {_describe(gain)}")
    return gain.view(-1)


def _first_order_only():
    if torch.is_grad_enabled():
        raise UnsupportedOperation("differentiating an ordinary resampler backward (or a VJP backward) again is unsupported; "
                                   "use explicit_vjp() for R1")


# ------------------------------------------------------------------------------------------- the launches
def _run(x, f, gain, ratio, forward_up, transpose, gain_side, other=None, write_y=True):
    """One launch: the forward operator of direction ``forward_up`` on x (transpose=False) or its transpose
    (transpose=True: the kernel of the other data direction with the flipped filter).  ``gain_side`` 0 = none,
    1 = input channels, 2 = output channels; ``other`` (a tensor at the output's shape) asks for
    dgain = sum other * (A x) as well; ``write_y=False`` (polyphase only) skips the output.  Returns (y, dgain)."""
    cg = gain if gain is not None else x.new_empty((0,), dtype=torch.float32)
    if ratio == 1:
        if forward_up != transpose:                 # low -> high resolution
            ux, dx, pad = 2, 1, (2, 1, 2, 1)
        else:                                       # high -> low
            ux, dx, pad = 1, 2, (1, 1, 1, 1)
        # Legacy CUDA flip=True reads taps AS STORED: forward is correlation.
        # Its adjoint reads reversed taps; all derivative launches share this adapter.
        out = _ext_ratio1(x.device).run(x, f, cg, ux, ux, dx, dx, *pad, not bool(transpose), 4.0 if forward_up else 1.0, gain_side, other)
        return out[0], (out[1] if other is not None else None)
    out = _ext_poly(x.device).run(x, f, cg, ratio, bool(forward_up), bool(transpose), gain_side, other, bool(write_y))
    return (out[0] if write_y else None), (out[1] if other is not None else None)


class _Resample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, f, gain, ratio, up):
        y, _ = _run(x, f, gain, ratio, up, False, 1 if gain is not None else 0)
        ctx.save_for_backward(x, f, gain)
        ctx.ratio, ctx.up = ratio, up
        return y

    @staticmethod
    def backward(ctx, dy):
        if torch.is_grad_enabled():
            x, f, gain = ctx.saved_tensors
            need_x = bool(ctx.needs_input_grad[0])
            need_gain = gain is not None and bool(ctx.needs_input_grad[2])
            if not (need_x or need_gain):
                return None, None, None, None, None
            dy = dy.contiguous(memory_format=torch.channels_last)
            ordinary = _Resample._ordinary_backward(ctx, dy) if need_gain else (None,) * 5
            dx = _ExplicitVJP.apply(dy, f, gain, ctx.ratio, ctx.up) if need_x else None
            dg = guard_parameter_derivative(ordinary[2], x, dy, gain) if need_gain else None
            return dx, None, dg, None, None
        return _Resample._ordinary_backward(ctx, dy)

    @staticmethod
    @torch.no_grad()
    def _ordinary_backward(ctx, dy):
        x, f, gain = ctx.saved_tensors
        dy = dy.contiguous(memory_format=torch.channels_last)        # autograd's cotangent (its strides are not ours)
        need_x, _, need_g, _, _ = ctx.needs_input_grad
        need_g = need_g and gain is not None
        dx = dg = None
        if need_g and (need_x or ctx.ratio == 1):
            # the fused launch: dx = g * A^T dy and dgain = sum x * (A^T dy) from the same fp32 accumulators
            # (ratio 1 without an x gradient reuses it and discards dx: dx never enters dgain)
            dx, dg = _run(dy, f, gain, ctx.ratio, ctx.up, True, 2, other=x)
        else:
            if need_x:
                dx, _ = _run(dy, f, gain, ctx.ratio, ctx.up, True, 2 if gain is not None else 0)
            if need_g:
                _, dg = _run(dy, f, None, ctx.ratio, ctx.up, True, 0, other=x, write_y=False)
        return (dx if need_x else None), None, dg, None, None


class _ExplicitVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, f, gain, ratio, up):
        out, _ = _run(v, f, gain, ratio, up, True, 2 if gain is not None else 0)
        ctx.save_for_backward(v, f, gain)
        ctx.ratio, ctx.up = ratio, up
        return out

    @staticmethod
    def backward(ctx, grad_vin):
        _first_order_only()
        v, f, gain = ctx.saved_tensors
        u = grad_vin.contiguous(memory_format=torch.channels_last)   # autograd's cotangent
        need_v, _, need_g, _, _ = ctx.needs_input_grad
        need_g = need_g and gain is not None
        dv = dg = None
        if ctx.ratio == 1:
            if need_g:
                # v6.3's commuting output-gain arithmetic: dv = cast(A(u)_fp32 * g); dg = sum v * A(u)_fp32
                dv, dg = _run(u, f, gain, 1, ctx.up, False, 2, other=v)
            elif need_v:
                dv, _ = _run(u, f, gain, 1, ctx.up, False, 2 if gain is not None else 0)
        else:
            if need_v:
                dv, _ = _run(u, f, gain, ctx.ratio, ctx.up, False, 1)             # a gain cannot commute through a channel change
            if need_g:
                _, dg = _run(v, f, None, ctx.ratio, ctx.up, True, 0, other=u, write_y=False)   # dgain_c = sum u_c (A^T v)_c
        return (dv if need_v else None), None, dg, None, None


# ------------------------------------------------------------------------------------------- public entries
def resample(x, f, channel_gain, ratio, up):
    """y = A(channel_gain * x): the 2x up (``up=True``) or down resampling of the CUDA bf16 / fp32 channels_last
    input ``x`` [N, C, H, W] at channel ``ratio`` 1 (interpolative, the fixed fp32 4x4 filter ``f``, gain None or
    fp32 [C]) or 2 / 4 (polyphase, the fixed fp32 3x3 filter, gain fp32 [C] required).  Differentiable in x and the
    gain (first order).  Raises UnsupportedOperation before any launch otherwise (module docstring)."""
    ratio = _ratio(ratio)
    up = bool(up)
    _check(x, f, ratio, up, "resampler input")
    gain = _gain(channel_gain, x, int(x.shape[1]), ratio)
    return _Resample.apply(x, f, gain, ratio, up)


def explicit_vjp(v, f, input_shape, channel_gain, ratio, up):
    """v_in = channel_gain * A^T v: the transpose of ``resample(x, f, channel_gain, ratio, up)`` for an x of
    ``input_shape`` applied to the cotangent ``v`` (CUDA bf16 / fp32 channels_last at the forward's output shape, the
    same dtype as x was).  Differentiable once in v and the gain (the R1 penalty's backward).  Raises
    UnsupportedOperation before any launch otherwise (module docstring)."""
    ratio = _ratio(ratio)
    up = bool(up)
    in_shape = _shape4(input_shape, "VJP input_shape")
    expected_v = _output_shape(in_shape, ratio, up, "VJP input_shape")
    _check_tensor(v, "VJP cotangent")
    if tuple(v.shape) != expected_v:
        raise UnsupportedOperation(f"VJP shape mismatch: cotangent {tuple(v.shape)} is not the forward output of input_shape "
                                   f"{in_shape} at ratio {ratio} {'up' if up else 'down'} (expected {expected_v})")
    _check(v, f, ratio, not up, "VJP cotangent")         # A^T runs in the other data direction on v
    gain = _gain(channel_gain, v, in_shape[1], ratio)
    return _ExplicitVJP.apply(v, f, gain, ratio, up)
