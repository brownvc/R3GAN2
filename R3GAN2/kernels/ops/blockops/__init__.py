# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""FFN block operand pack (no fixed shapes): one launch for every
derived kernel operand of a block, one launch pair for its backward.

Forward (``pack_fwd``): from the raw fp32 weights W1 [R1, K1] / W2 [R2, K2] / W3 [R3, K3] (contiguous 2-D views of
the parameters) and the gains, ONE kernel writes
    w1k [R1, cin] bf16 = bf16(f1[:, :cin] * ig)      b1 [R1] fp32 = f1[:, K1-1]      s1 [R1] fp32 = f1[:, K1-2] (noise)
    w2k [R2, K2]  bf16 = bf16(f2)                    w3k [R3, K3] bf16 = bf16(f3 * (gain2 * rg)[:, None])
with f_i = scales[i] * Normalize(center_i(W_i)) computed by the normweight kernel's own row mathematics (same
per-thread partial order, same reduction tree, same multiply / rounding order), so every output is BITWISE the chain
    ops.normweight.effective_weights((W1, W2, W3), centered, scales, fp32) -> column split -> gain multiplies -> bf16 casts
and ``stats`` [R1+R2+R3, 3] fp32 (mean, n, norm per row) is what the backward consumes.
Backward (``pack_bwd``): the normweight backward on the gain-scaled fp32 cotangents -> gW1 / gW2 / gW3 fp32, BITWISE
autograd through that chain; the gain gradients d ig = sum_r g_w1k * f1[:, :cin] and d rg = gain2 * sum_k g_w3k * f3
are fp32 sums in a FIXED order (deterministic, grid-independent) that differs from torch's reduce kernels:
association class (tests/test_blockops.py: rel L2 <= 1e-5 vs autograd).  A None cotangent is a zero cotangent.

Admissibility is a GENERAL rule on the actual dimensions, never a list of shapes:
  * the weights are 2-D contiguous fp32 CUDA tensors [R, K] with R >= 1 and ``rows_supported(K)`` (every
    1 <= K <= 2**31 - 1: the extent is a 32-bit descriptor field), at most 2**31 - 1 elements each, on one device;
    K1 == cin + (2 if has_noise else 1) with cin >= 1; ig [cin] / rg [R3] contiguous fp32 when given; the backward's
    stats [R1+R2+R3, 3] fp32 with 3 * (R1+R2+R3) <= 2**31 - 1, and cotangents of the forward outputs' shapes.  The
    binding enforces all of it with TORCH_CHECKs (RuntimeError) before any launch.
  * THIS module refuses, before the binding, a cotangent that is not fp32, not contiguous or of the wrong element
    count (UnsupportedOperation), and a weight on a non-CUDA device (the loader's RuntimeError).
There is NO row-length limit.  ``REGISTER_ROW_CAPACITY`` (= ext.kmax() = 3072, verified at load) is the boundary of
the kernel's two row paths: a section whose K <= 3072 keeps each row in registers (one read per element), a wider
section takes the generic thread-strided row of the normweight kernel -- inside the SAME launch, chosen per section
by K, bitwise the same values (``row_path(K)`` names the path, informational).  There is no other route: nothing is
cast, copied, padded or reshaped into admissibility, and no environment variable changes what runs.

The extension is keyed per compute capability (build/runtime.cached_device_cc); ``warm(device)`` builds / imports
it for one device.
"""
from __future__ import annotations

import os

import torch

from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.ops.normweight import EPS

REGISTER_ROW_CAPACITY = 3072   # == ext.kmax() (ITEMS_PER_THREAD * NT of blockops_kernel.cu): the register / generic path boundary, verified at load
_INT32_MAX = 2 ** 31 - 1       # the descriptor's 32-bit extents: the representable row length / element count
_EXT: dict = {}     # (major, minor) of the target device -> extension
_HERE = os.path.dirname(os.path.abspath(__file__))


def rows_supported(K) -> bool:
    """The row rule (this module's statement of the binding's own): a weight row of ``K`` elements is served for every
    1 <= K <= 2**31 - 1.  No other condition on K exists; the register / generic path choice is not a rule."""
    K = int(K)
    return 1 <= K <= _INT32_MAX


def row_path(K) -> str:
    """Informational: which row path of the ONE kernel a section of row length ``K`` takes -- "register" for
    1 <= K <= REGISTER_ROW_CAPACITY, "generic" beyond (same launch, same values)."""
    K = int(K)
    if not rows_supported(K):
        raise UnsupportedOperation(f"blockops: rows of {K} elements are outside the row rule 1 <= K <= {_INT32_MAX}")
    return "register" if K <= REGISTER_ROW_CAPACITY else "generic"


def _ext(device=None):
    """The extension built for ``device`` (None: the current device); its register capacity must equal
    REGISTER_ROW_CAPACITY and its row rule must agree with ``rows_supported`` (probed at the rule's edges)."""
    from R3GAN2.kernels.build.runtime import cached_device_cc, ext_arch
    cap = cached_device_cc(device)
    hit = _EXT.get(cap)
    if hit is None:
        from R3GAN2.kernels.common import load_kernel_extension
        hit = load_kernel_extension(
            f"blockops_sm{cap[0]}{cap[1]}",
            [os.path.join(_HERE, "blockops_kernel.cu"), os.path.join(_HERE, "blockops_binding.cpp")],
            arch=ext_arch(cap), extra_cuda_cflags=["-O3"], tag="blockops",
            gate_headers=[os.path.join(_HERE, "blockops.h")])   # included by both TUs: a header edit must re-key
        kmax = int(hit.kmax())
        if kmax != REGISTER_ROW_CAPACITY:
            raise RuntimeError(f"blockops: the extension's register row capacity kmax() = {kmax} differs from "
                               f"REGISTER_ROW_CAPACITY = {REGISTER_ROW_CAPACITY}: ops/blockops/__init__.py and "
                               f"blockops_kernel.cu disagree")
        for K in (0, 1, 2, kmax - 1, kmax, kmax + 1, 1 << 20, _INT32_MAX, _INT32_MAX + 1):
            if bool(hit.rows_supported(K)) != rows_supported(K):
                raise RuntimeError(f"blockops: the binding's rows_supported({K}) = {bool(hit.rows_supported(K))} "
                                   f"disagrees with the module's rule ({rows_supported(K)})")
        _EXT[cap] = hit
    return hit


def warm(device=None) -> None:
    """Build / import the extension for ``device`` (None: the current device)."""
    _ext(device)


def _cotangent(name: str, g, shape: tuple, like: torch.Tensor):
    """A cotangent as the binding takes it: None -> fp32 zeros of ``shape``; a tensor must be fp32, contiguous and
    of ``shape``'s element count, and is handed over as a VIEW of ``shape`` (never cast, never copied)."""
    if g is None:
        return torch.zeros(shape, dtype=torch.float32, device=like.device)
    if not torch.is_tensor(g):
        raise UnsupportedOperation(f"blockops: {name} must be an fp32 tensor or None, got {type(g).__name__}")
    if g.dtype is not torch.float32:
        raise UnsupportedOperation(f"blockops: {name} must be an fp32 cotangent, got {g.dtype} (the pack never casts)")
    if not g.is_contiguous():
        raise UnsupportedOperation(f"blockops: {name} must be contiguous, got strides {tuple(g.stride())} (the pack never copies)")
    want = 1
    for s in shape:
        want *= int(s)
    if g.numel() != want:
        raise UnsupportedOperation(f"blockops: {name} has {g.numel()} elements, the cotangent of a {tuple(shape)} operand "
                                   f"needs {want}")
    return g.view(shape)


def pack_fwd(W1f, W2f, W3f, ig, rg, *, cin, has_noise, centered, scales, gain2):
    """(w1k [R1, cin] bf16, b1 [R1] fp32, s1 [R1] fp32 | empty, w2k [R2, K2] bf16, w3k [R3, K3] bf16,
    stats [R1+R2+R3, 3] fp32) from the contiguous fp32 2-D weight views (any row length the row rule admits), ig fp32
    [cin] | None (= gain 1), rg fp32 [R3] | None; ``centered`` 3 ints, ``scales`` 3 floats, ``gain2`` float.  No
    autograd: the raw Functions above call it.  The binding raises RuntimeError for every out-of-contract operand
    before launching; a weight on a non-CUDA device raises in the loader."""
    return tuple(_ext(W1f.device).fwd(W1f, W2f, W3f, int(cin), bool(has_noise), [int(c) for c in centered],
                                      [float(s) for s in scales], float(gain2), EPS, ig, rg))


def pack_bwd(W1f, W2f, W3f, stats, ig, rg, g_w1k, g_b1, g_s1, g_w2k, g_w3k, *, cin, has_noise, centered, scales, gain2,
             want_dig, want_drg):
    """(gW1 [R1, K1], gW2 [R2, K2], gW3 [R3, K3] fp32, dig [cin] | empty, drg [R3] | empty) from the same weights,
    gains and constants as the forward, its ``stats``, and the fp32 cotangents of the forward outputs: g_w1k
    [R1, cin], g_b1 [R1], g_s1 [R1] (noise blocks only), g_w2k with W2's element count (its 4-D parameter shape is
    viewed as [R2, K2]), g_w3k [R3, K3]; None = zero.  ``want_dig`` / ``want_drg`` False return empty gain gradients
    (nothing is computed for them).  Raises UnsupportedOperation here for a cotangent that is not fp32 / contiguous /
    of the right element count; otherwise like pack_fwd."""
    R1 = int(W1f.shape[0])
    g1 = _cotangent("g_w1k", g_w1k, (R1, int(cin)), W1f)
    g2 = _cotangent("g_w2k", g_w2k, tuple(W2f.shape), W2f)
    g3 = _cotangent("g_w3k", g_w3k, tuple(W3f.shape), W3f)
    gb1 = _cotangent("g_b1", g_b1, (R1,), W1f) if g_b1 is not None else None
    if g_s1 is not None and torch.is_tensor(g_s1) and g_s1.numel() == 0 and not has_noise:
        g_s1 = None                       # the empty cotangent of a no-noise block's empty s1 output
    gs1 = _cotangent("g_s1", g_s1, (R1,), W1f) if g_s1 is not None else None
    return tuple(_ext(W1f.device).bwd(W1f, W2f, W3f, stats, int(cin), bool(has_noise), [int(c) for c in centered],
                                      [float(s) for s in scales], float(gain2), EPS, ig, rg, g1, gb1, gs1, g2, g3,
                                      bool(want_dig), bool(want_drg)))
