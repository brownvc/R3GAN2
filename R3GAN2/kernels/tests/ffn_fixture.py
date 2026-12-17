# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Model-free fixture for the feed-forward block batteries.

Everything a battery needs to exercise `R3GAN2.kernels.api` without the application's model modules:

  make_params(cin, hidden, groups=hidden // 32, k=3, noise=True, centered=(True, True, True), alpha=0.2,
              act_gain=None, boundary="normal", device="cuda", dtype=fp32, seed=0) -> api.FFNParams
      whose W1 / W2 / W3 are nn.Parameters (initialised like the application's raw weights: N(0, 1));
  make_gains(cin, device, seed, per_channel=True, requires_grad=False) -> (input_gain [cin], residual_gain [cin] | [1]);
  group_gains(alphas, block) -> the gains a residual group hands its block (rsqrt(1 + sum of the earlier alphas^2),
      bound * tanh(alpha / bound)), plain torch mathematics;
  cache_key(*tensors) -> the application's cache_key convention ((data_ptr, _version) of every gain source);
  ReferenceBlock(params, dtype=fp64): forward / forward_with_cache / explicit_vjp implemented ONLY through
      the independent reference (reference/ffn_reference.py; fp64 -> the oracle; fp32 / bf16 ->
      the plain-torch chain at that precision, the "native" arm);
  cell_of(x, params) -> contract.FFNSpec; configure_cells(*specs) / declare((x_or_shape, params), ...) -> api.preflight
      of every descriptor declared so far (the batteries' Readiness); ready() -> the current device's Readiness
      (its handles are the launch spies' targets);
  NoiseCapture: pins / records the L1 noise column (torch.randn of exactly N*H*W elements) so the fused block and
      the reference see the same noise;
  activation_gain(alpha) -- the leaky-ReLU variance-preserving gain, cl(...) / bw(...) / rel_l2(...) helpers.

`pytest_*` batteries import it as a module; the GPU scripts (test_*.py) too.  No import of the application's
model modules anywhere here.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import replace
from typing import Optional, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
import torch.nn as nn

from R3GAN2.kernels import api as K
_REFERENCE = os.path.join(_HERE, "reference")
if _REFERENCE not in sys.path:
    sys.path.insert(0, _REFERENCE)
import ffn_reference as R          # the independent reference mathematics in tests/reference


# ---------------------------------------------------------------------------------------------- constants / helpers
def activation_gain(alpha: float = 0.2) -> float:
    """The variance-preserving gain of a leaky ReLU with slope ``alpha`` on a unit Gaussian input
    (1 / sqrt(((1 + a^2) - (1 - a)^2 / pi) / 2)); the value the application folds into the L2 / L3 weights."""
    return 1.0 / math.sqrt(((1 + alpha ** 2) - (1 - alpha) ** 2 / math.pi) / 2)


def cl(n, c, h, w, seed=0, device="cuda", dtype=torch.bfloat16, scale=1.0):
    """A channels_last NCHW activation of ``dtype`` from a seeded generator."""
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(int(seed))
    t = torch.randn(n, c, h, w, generator=g, device=dev) * scale
    return t.to(dtype).contiguous(memory_format=torch.channels_last)


def bw(a, b) -> int:
    """Differing words (bf16 / fp32 / fp64 / int), any layout; a shape / dtype mismatch counts as everything
    differing; None == None."""
    if a is None or b is None:
        return 0 if (a is None and b is None) else 1 << 30
    if a.shape != b.shape or a.dtype != b.dtype:
        return 1 << 30
    v = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float64: torch.int64}.get(a.dtype, torch.int32)
    return int((a.contiguous().view(v) != b.contiguous().view(v)).sum())


def rel_l2(a, b) -> float:
    """||a - b||_2 / ||b||_2 in fp64 (NaN when either side is non-finite: the gates treat NaN as a failure)."""
    a = a.detach().double(); b = b.detach().double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


# ---------------------------------------------------------------------------------------------- parameters / gains
def make_params(cin: int, hidden: int, groups: Optional[int] = None, k: int = 3, noise: bool = True,
                centered=(True, True, True), alpha: float = 0.2, act_gain: Optional[float] = None,
                boundary: str = "normal", device="cuda", dtype=torch.float32, seed: int = 0,
                requires_grad: bool = True) -> K.FFNParams:
    """An api.FFNParams with fresh nn.Parameter raw weights: W1 [hidden, cin + 1 (+1 noise), 1, 1],
    W2 [hidden, hidden // groups, k, k], W3 [cin, hidden, 1, 1], all ~N(0, 1) (the application's initialisation)."""
    groups = hidden // 32 if groups is None else int(groups)
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(int(seed))

    def w(*shape):
        return nn.Parameter(torch.randn(*shape, generator=g, device=dev, dtype=dtype), requires_grad=requires_grad)
    W1 = w(hidden, cin + (2 if noise else 1), 1, 1)
    W2 = w(hidden, hidden // groups, k, k)
    W3 = w(cin, hidden, 1, 1)
    return K.FFNParams(W1, W2, W3, centered=tuple(bool(c) for c in centered), groups=groups, alpha=float(alpha),
                       act_gain=float(activation_gain(alpha) if act_gain is None else act_gain), noise=bool(noise),
                       boundary=boundary)


def with_boundary(params: K.FFNParams, boundary: str) -> K.FFNParams:
    """The same block (same tensors) under another precision boundary."""
    return replace(params, boundary=boundary)


def make_gains(cin: int, device="cuda", seed: int = 0, per_channel: bool = True, requires_grad: bool = False):
    """(input_gain [cin], residual_gain [cin] or [1]) fp32 in (0.5, 1.5) / (0.25, 0.75), seeded."""
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(1000 + int(seed))
    ig = torch.rand(cin, generator=g, device=dev) + 0.5
    rg = torch.rand(cin if per_channel else 1, generator=g, device=dev) * 0.5 + 0.25
    return ig.requires_grad_(requires_grad), rg.requires_grad_(requires_grad)


def group_gains(alphas: Sequence[torch.Tensor], block: int, bound: float = 1.0):
    """The gains a residual group hands its ``block``-th block from its bounded alphas (plain torch): input_gain =
    rsqrt(1 + sum_{j < block} a_j^2) (per channel), residual_gain = a_block, with a_j = bound * tanh(alpha_j / bound)."""
    acc = torch.ones_like(alphas[0])          # per channel from block 0 on (the application does the same)
    a = [bound * torch.tanh(v / bound) for v in alphas]
    for j in range(block):
        acc = acc + a[j] * a[j]
    return torch.rsqrt(acc), a[block]


def cache_key(*sources: torch.Tensor):
    """The application's cache_key convention: (data_ptr, _version) of every tensor the gains derive from."""
    return tuple((t.data_ptr(), t._version) for t in sources)


# ---------------------------------------------------------------------------------------------- the reference block
class ReferenceBlock:
    """The block through ffn_reference only.  ``dtype`` fp64: the oracle (raw weights, gains, activations all
    promoted to fp64; the raw weights are fresh fp64 leaves with requires_grad so autograd through the reference
    gives fp64 parameter gradients); fp32 / bf16: the plain torch chain at that precision (bf16 = the "native"
    bf16 chain the fused kernels must dominate, CONTRACTS section 7)."""

    def __init__(self, params: K.FFNParams, dtype=torch.float64, requires_grad: bool = True):
        self.dtype = dtype
        self.src = params
        wdt = torch.float64 if dtype is torch.float64 else torch.float32     # the raw weights stay fp32 below fp64
        self.W1 = params.W1.detach().to(wdt).requires_grad_(requires_grad)
        self.W2 = params.W2.detach().to(wdt).requires_grad_(requires_grad)
        self.W3 = params.W3.detach().to(wdt).requires_grad_(requires_grad)
        self.params = replace(params, W1=self.W1, W2=self.W2, W3=self.W3)

    @property
    def raw(self):
        return (self.W1, self.W2, self.W3)

    def _cast(self, t):
        return t.to(self.dtype)

    def _gains(self, ig, rg):
        gdt = torch.float64 if self.dtype is torch.float64 else torch.float32
        return ig.to(gdt), rg.to(gdt)

    def effective(self, ig, rg):
        """(w1, b1, s1, w2, w3) at the raw weights' precision (ffn_reference.ffn_effective_tensors_ref)."""
        ig, rg = self._gains(ig, rg)
        return R.ffn_effective_tensors_ref(self.params, ig, rg)

    def forward_with_cache(self, x, ig, rg, noise=None):
        """(out, cache) at ``dtype``: x promoted (the fp32_in boundary's fp32 x is exact in fp64 anyway); ``noise``
        the fp32 [N*H*W] noise column the fused block drew (NoiseCapture) or None."""
        ig, rg = self._gains(ig, rg)
        n = None if noise is None else noise.reshape(x.shape[0], 1, x.shape[2], x.shape[3]).to(self.dtype)
        out, cache = R.ffn_forward_with_cache_ref(self._cast(x), self.params, ig, rg, n)
        return out, cache

    def forward(self, x, ig, rg, noise=None):
        return self.forward_with_cache(x, ig, rg, noise)[0]

    def explicit_vjp(self, v_out, cache, keep_input_dependency: bool = False):
        return R.ffn_explicit_vjp_ref(self._cast(v_out), cache, self.params, keep_input_dependency)

    def out_dtype(self):
        """The dtype the fused block returns for this boundary (what a comparison casts the reference to)."""
        return torch.float32 if self.src.boundary == "fp32_out" else torch.bfloat16

    def in_dtype(self):
        return torch.float32 if self.src.boundary == "fp32_in" else torch.bfloat16


class NoiseCapture:
    """Monkeypatch torch.randn around a fused forward: capture the L1 noise column (the one call that draws exactly
    ``numel`` elements) or replay a fixed one bitwise (``fixed=``).  ``seen`` holds every captured column."""

    def __init__(self, numel: int, fixed: Optional[torch.Tensor] = None):
        self.numel, self.fixed, self.seen = int(numel), fixed, []

    def __enter__(self):
        self._orig = torch.randn
        torch.randn = self._randn
        return self

    def __exit__(self, *exc):
        torch.randn = self._orig
        return False

    def _randn(self, *args, **kw):
        shape = (tuple(args[0]) if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)) else tuple(args))
        n = 1
        for s in shape:
            n *= int(s)
        if n == self.numel and len(shape) == 1:
            if self.fixed is not None:
                t = self.fixed.to(kw.get("device", self.fixed.device), kw.get("dtype", torch.float32)).clone()
            else:
                t = self._orig(*args, **kw)
            self.seen.append(t.detach().clone())
            return t
        return self._orig(*args, **kw)

    @property
    def last(self):
        return self.seen[-1] if self.seen else None


def frozen(params: K.FFNParams, f: bool = True) -> K.FFNParams:
    """requires_grad off (f=True) / on (f=False) on the raw weights; returns params for chaining."""
    for t in (params.W1, params.W2, params.W3):
        t.requires_grad_(not f)
    return params


def zero_grads(params: K.FFNParams, *extra):
    for t in (params.W1, params.W2, params.W3, *extra):
        t.grad = None


def grads_of(params: K.FFNParams, *extra):
    return [None if t.grad is None else t.grad.detach().clone() for t in (params.W1, params.W2, params.W3, *extra)]


# ---------------------------------------------------------------------------------------------- process policy
def set_precision_policy() -> None:
    """The trainer's precision flags (training_loop.py; contract.check_precision requires them in every entry)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


# ---------------------------------------------------------------------------------------------- descriptor helpers
_DECLARED: list = []        # every descriptor the batteries of this process declared so far (preflight takes the union)


def cell_of(x_or_shape, params: K.FFNParams) -> K.FFNSpec:
    """The contract.FFNSpec of a block call: ``x_or_shape`` a 4-D tensor or an (N, C, H, W) shape."""
    if torch.is_tensor(x_or_shape):
        n, _, h, w = x_or_shape.shape
    else:
        n, _, h, w = x_or_shape
    return params.spec(int(n), int(h))


spec_of = cell_of


def configure_cells(*cells, resample=(), heads=(), device=None) -> K.Readiness:
    """Declare these descriptors (accumulated with every earlier declaration of the process) and run api.preflight
    on ``device`` (None: the current CUDA device).  Returns the Readiness.  A preflight replaces the device's
    readiness, so a pending forward_with_cache -> explicit_vjp pair must not straddle a declaration."""
    set_precision_policy()
    for c in list(cells) + list(resample) + list(heads):
        if c not in _DECLARED:
            _DECLARED.append(c)
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    return K.preflight(dev, tuple(_DECLARED), training=True)


def declare(*pairs, resample=(), heads=(), device=None) -> K.Readiness:
    """configure_cells over (x_or_shape, params) pairs."""
    return configure_cells(*[cell_of(x, p) for x, p in pairs], resample=resample, heads=heads, device=device)


def ready(device=None) -> K.Readiness:
    """The device's readiness (preflight must have run: configure_cells / declare)."""
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    return K.ready(dev)


def clone_params(params: K.FFNParams, dtype=None, requires_grad: bool = True) -> K.FFNParams:
    """The same block over FRESH nn.Parameter copies of the raw weights (cast to ``dtype`` when given): an fp64 copy
    is the raw-parameter side of an fp64 oracle that trains (ffn_reference at the precision of its inputs)."""
    def cp(t):
        v = t.detach().clone()
        return nn.Parameter(v.to(dtype) if dtype is not None else v, requires_grad=requires_grad)
    return replace(params, W1=cp(params.W1), W2=cp(params.W2), W3=cp(params.W3))


def native_forward(x, params: K.FFNParams, ig, rg, noise=None):
    """The plain-torch chain (ffn_reference) at the precision of ``x`` on the raw parameters THEMSELVES, so autograd
    reaches params.W1 / W2 / W3 and the gains: bf16 x on fp32 raw weights = the native bf16 chain, fp32 x = the fp32
    chain, fp64 x on fp64 raw weights (clone_params(dtype=float64)) = the fp64 oracle."""
    gdt = torch.float64 if params.W1.dtype is torch.float64 else torch.float32
    return R.ffn_forward_ref(x, params, ig.to(gdt), rg.to(gdt), noise)


def lowpass_filter(device="cuda", weights=(1, 2, 1), inplace: bool = False) -> torch.Tensor:
    """The resamplers' fp32 low-pass filter exactly as R3GAN2/Resamplers.py builds it (numpy outer product of the
    three-tap filter, convolved with [1, 1] unless ``inplace``, normalised by its sum): the 4x4 kernel of the
    ratio-1 2x resampler (``inplace=False``) or the 3x3 kernel of the polyphase transitions (``inplace=True``)."""
    import numpy as np
    w = np.asarray(weights, dtype=np.float64)
    row = w.reshape(1, -1) if inplace else np.convolve(w, [1, 1]).reshape(1, -1)
    k = torch.tensor(row.T @ row, dtype=torch.float32)
    return (k / k.sum()).contiguous().to(torch.device(device))


# Packed-cache tests observe the actual producer outputs, without replaying forward.
from contextlib import contextmanager
from unittest.mock import patch
from R3GAN2.kernels.packed_state import SignState


def slope_tensor(state):
    return state.bits if isinstance(state, SignState) else state


def clone_slope(state):
    return replace(state, bits=state.bits.clone()) if isinstance(state, SignState) else state.clone()


def reference_sign_mask(a):
    n, c, h, w = a.shape
    signs = torch.signbit(a.permute(0, 2, 3, 1)).reshape(n*h*w, c//64, 2, 4, 8).to(torch.int64)
    j = torch.arange(4, device=a.device)[:, None]
    b = torch.arange(8, device=a.device)[None, :]
    shifts = 4*(2*(b & 3)+(b >> 2))+j
    return (signs << shifts).sum((-1, -2)).permute(1, 0, 2).contiguous().to(torch.int32).view(torch.uint8).flatten()


@contextmanager
def capture_activations():
    from R3GAN2.kernels import ffn
    conv = ready().gconv
    l1, act = ffn._l1, conv.gconv32_act
    captured = {}
    def first(*args, **kwargs):
        captured['y1'] = l1(*args, **kwargs)
        return captured['y1']
    def second(*args, **kwargs):
        captured['y2'] = act(*args, **kwargs)
        return captured['y2']
    with patch.object(ffn, '_l1', first), patch.object(conv, 'gconv32_act', second):
        yield captured


def assert_cache_signs(cache, captured):
    for name in ('y1', 'y2'):
        state = getattr(cache, name)
        if isinstance(state, SignState):
            assert torch.equal(state.bits.flatten(), reference_sign_mask(captured[name])), name
        else:
            assert bw(state, captured[name]) == 0, name
