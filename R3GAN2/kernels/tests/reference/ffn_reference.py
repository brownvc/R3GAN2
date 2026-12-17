# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Package-owned reference mathematics of the feed-forward block.

Everything the kernels compute is defined HERE in plain torch, from raw parameters and explicit metadata, so that the
package needs nothing from the application's model classes and the tests have an independent oracle:

    effective weight   eff = scale * (W - mean_row(W) if centered) / (EPS + ||.||_row / sqrt(K)),   K = W[0].numel()
    biased 1x1 (L1)    f = eff(W1, 1/sqrt(K1)); b = f[:, -1]; s = f[:, -2] (noise); w1 = f[:, :-1|-2] * input_gain
    block              y1 = conv1x1(x, w1) + b1 [+ noise * s1];  a1 = lrelu(y1)
                       y2 = gconv_kxk(a1, eff(W2, act_gain/sqrt(K2)));  a2 = lrelu(y2)
                       out = conv1x1(a2, eff(W3, 1/sqrt(K3)) * act_gain * residual_gain) + x
    lrelu              y -> y (sign bit clear, +0 included) | alpha * y (sign bit set, -0 included)
    slope (VJP)        1 (sign bit clear) | alpha (sign bit set), read from the block's own activations
    explicit VJP       v_x = v + W1^T ( slope(y1) * W2^T ( slope(y2) * W3^T v ) )   (transposed 1x1 / grouped conv)

The reference runs at the precision of its inputs (fp64 tensors give an fp64 oracle; fp32 gives the plain-torch
fp32 chain); it forces IEEE fp32 (no TF32) for its convolutions so that it never depends on the process flags.
"""
from __future__ import annotations

import contextlib
import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

EPS = 1e-4          # the normalization epsilon (ops/normweight.EPS)


@contextlib.contextmanager
def ieee_fp32():
    """Run the enclosed torch ops without TF32 (the reference must not depend on the process flags)."""
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def effective_weight_ref(W: torch.Tensor, centered: bool, scale, dtype=None) -> torch.Tensor:
    """scale * Normalize(center(W)) cast to ``dtype`` (None: fp32, or W's own dtype when it is fp64).  ``scale`` may
    be a float or a broadcastable tensor.  Differentiable wrt W (and a tensor scale)."""
    w = W if W.dtype == torch.float64 else W.to(torch.float32)
    dims = list(range(1, w.ndim))
    if centered:
        w = w - w.mean(dim=dims, keepdim=True)
    k = w[0].numel()
    norm = torch.linalg.vector_norm(w, dim=dims, keepdim=True, dtype=w.dtype)
    norm = EPS + norm * math.sqrt(1.0 / k)
    w = (w / norm) * scale
    return w if dtype is None else w.to(dtype)


def split_pointwise(f: torch.Tensor, gain, noise: bool) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """(w [Cout, Cin, 1, 1] * gain, b [Cout], s [Cout] | None) from the normalized biased-1x1 weight ``f``
    [Cout, Cin + 1 (+1), 1, 1] whose last input column is the bias and (noise) second-to-last the noise scale."""
    b = f[:, -1, :, :].reshape(-1)
    if noise:
        s = f[:, -2, :, :].reshape(-1)
        w = f[:, :-2, :, :] * gain
    else:
        s = None
        w = f[:, :-1, :, :] * gain
    return w, b, s


def lrelu(y: torch.Tensor, alpha: float) -> torch.Tensor:
    """Sign-bit leaky ReLU: -0 takes the negative branch (the kernels' convention, CONTRACTS section 3)."""
    return torch.where(torch.signbit(y), y * alpha, y)


def slope(y: torch.Tensor, alpha: float) -> torch.Tensor:
    return torch.where(torch.signbit(y), torch.full((), alpha, dtype=y.dtype, device=y.device),
                       torch.ones((), dtype=y.dtype, device=y.device))


def ffn_effective_tensors_ref(params, input_gain: torch.Tensor, residual_gain: torch.Tensor):
    """(w1 [H, Cin, 1, 1], b1 [H], s1 [H] | None, w2 [H, cpg, k, k], w3 [Cin, H, 1, 1]) at the precision of the raw
    parameters (fp64 in, fp64 out)."""
    W1, W2, W3 = params.W1, params.W2, params.W3
    c1, c2, c3 = params.centered
    f1 = effective_weight_ref(W1, c1, 1.0 / math.sqrt(W1[0].numel()))
    w1, b1, s1 = split_pointwise(f1, input_gain.reshape(1, -1, 1, 1).to(f1.dtype), params.noise)
    w2 = effective_weight_ref(W2, c2, params.act_gain / math.sqrt(W2[0].numel()))
    w3 = effective_weight_ref(W3, c3, 1.0 / math.sqrt(W3[0].numel())) * (params.act_gain * residual_gain.reshape(-1, 1, 1, 1).to(f1.dtype))
    return w1, b1, s1, w2, w3


def ffn_forward_with_cache_ref(x: torch.Tensor, params, input_gain: torch.Tensor, residual_gain: torch.Tensor,
                               noise: Optional[torch.Tensor] = None):
    """The block at the precision of ``x`` (cast the operands to fp64 for an oracle).  ``noise``: the per-pixel
    fp32 noise [N, 1, H, W] the L1 layer injects (None: no noise term even when params.noise).  Returns
    (out, cache) with cache = dict(y1=a1, y2=a2 (post-activation, as the model keeps them), w1, w2, w3, x)."""
    dt = x.dtype
    w1, b1, s1, w2, w3 = ffn_effective_tensors_ref(params, input_gain, residual_gain)
    w1, b1, w2, w3 = w1.to(dt), b1.to(dt), w2.to(dt), w3.to(dt)
    k = w2.shape[-1]
    with ieee_fp32():
        y1 = F.conv2d(x, w1, b1)
        if s1 is not None and noise is not None:
            y1 = y1 + noise.to(dt) * s1.to(dt).reshape(1, -1, 1, 1)
        a1 = lrelu(y1, params.alpha)
        y2 = F.conv2d(a1, w2, padding=k // 2, groups=int(params.groups))
        a2 = lrelu(y2, params.alpha)
        y3 = F.conv2d(a2, w3)
    out = y3 + x
    return out, dict(y1=a1, y2=a2, w1=w1, w2=w2, w3=w3, x=x)


def ffn_forward_ref(x, params, input_gain, residual_gain, noise=None):
    return ffn_forward_with_cache_ref(x, params, input_gain, residual_gain, noise)[0]


def ffn_explicit_vjp_ref(v_out: torch.Tensor, cache: dict, params, keep_input_dependency: bool = False) -> torch.Tensor:
    """v_x = J_forward(x)^T v_out with the slopes read from the cached post-activations (sign bit)."""
    w1, w2, w3 = cache["w1"], cache["w2"], cache["w3"]
    dt = v_out.dtype
    k = w2.shape[-1]
    with ieee_fp32():
        v = F.conv_transpose2d(v_out, w3.to(dt))
        v = v * slope(cache["y2"], params.alpha).to(dt)
        v = F.conv_transpose2d(v, w2.to(dt), padding=k // 2, groups=int(params.groups))
        v = v * slope(cache["y1"], params.alpha).to(dt)
        v = F.conv_transpose2d(v, w1.to(dt))
    v_x = v_out + v
    if keep_input_dependency and "x" in cache:
        v_x = v_x + cache["x"] * 0
    return v_x
