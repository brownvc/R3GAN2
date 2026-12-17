# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The fused feed-forward block: the forward coordinator, the two autograd Functions and the explicit
VJP, on the raw weights + gains with the operand pack fused in.

  forward / forward_with_cache   ONE shared numerical path (the cached form additionally returns the FFNCache)
  explicit_vjp                   v_x = J_forward(x)^T v_out on a cache, differentiable wrt the raw parameters and the
                                 gains (the R1 path) through _FusedFFNVjp's own backward
  _FusedFFN / _FusedFFNVjp       the ordinary backward and the VJP backward are DIFFERENT derivatives and stay two
                                 Functions. Ordinary input backward supports create_graph through the VJP.
                                 VJP backward and ordinary parameter-gradient differentiation reject
                                 unsupported higher derivatives at their boundary

Every entry receives the block's descriptor (contract.FFNSpec) and the device's readiness (the loaded handles,
api.preflight). The backend capability selects packed slope state at forward creation;
backend failures still propagate.  A pending backward / VJP keeps the readiness object its forward used (``ctx.ready`` / ``cache.ready``).
The frozen-operand cache and the pack live in operands.py; the cuBLAS 1x1 routes in ops/cublas_1x1.py.
"""
from __future__ import annotations

import os
from typing import Any, Optional

import torch

from R3GAN2.kernels.packed_state import SignState, selection as _slope_selection
from R3GAN2.kernels import operands as _fo
from R3GAN2.kernels import tensor as _T
from R3GAN2.kernels.contract import (
    FFNCache, FFNParams, FFNSpec, Readiness, _BOUNDARY_FP32_IN, _BOUNDARY_FP32_OUT, _BOUNDARY_NORMAL, boundary_mode,
)
from R3GAN2.kernels.errors import UnsupportedOperation, first_order_only as _first_order_only, guard_parameter_derivative
from R3GAN2.kernels.operands import pack_kwargs as _pk
from R3GAN2.kernels.ops import blockops as _bo
from R3GAN2.kernels.ops.cublas_1x1 import mm_dgrad_1x1_fp32, mm_fprop_1x1_fp32, mm_wgrad
from R3GAN2.kernels.ops.dbds_reduce import reduce_db as _reduce_db, reduce_dbds as _reduce_dbds
from R3GAN2.kernels.tensor import nchw_cl_to_nhwc, nhwc_to_nchw_cl, require_nchw_cl

try:                                   # optional NVTX ranges when an R3GAN2.nvtx module is present
    from R3GAN2.nvtx import rf as _rf_real
except ImportError:
    from torch.autograd.profiler import record_function as _rf_real


class _NoRange:
    __slots__ = ()

    def __init__(self, name):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_rf = _rf_real if ((os.environ.get("R3GAN2_NVTX", "0").strip() == "1"
                    and os.environ.get("R3GAN2_FFN_RANGES", "1").strip() != "0")
                   or os.environ.get("R3GAN2_FFN_RANGES", "0").strip() == "1") else _NoRange


def _cl(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous(memory_format=torch.channels_last) else t.contiguous(memory_format=torch.channels_last)


# ================================================================================================= the kernel calls
def _l1(r: Readiness, xk, w1k, b1, noise_col, s1, *, sidecar=None):
    x = nchw_cl_to_nhwc(xk, "l1.x")
    n, _, h, w = xk.shape
    extra = {"sidecar": sidecar} if sidecar is not None else {}
    y = r.gemm_fwd.l1n(x, w1k, b1, noise_col, s1, **extra) if noise_col is not None else r.gemm_fwd.l1(x, w1k, b1, **extra)
    return nhwc_to_nchw_cl(y, (n, int(w1k.shape[0]), h, w), "l1.y")


def _l3(r: Readiness, a2, w3k, residual):
    y = r.gemm_fwd.l3(nchw_cl_to_nhwc(a2, "l3.a2"), w3k, nchw_cl_to_nhwc(residual, "l3.residual"))
    return nhwc_to_nchw_cl(y, tuple(residual.shape), "l3.y")


def _dx(r: Readiness, dy, w, residual=None, act=None):
    y = r.gemm_bwd.dx(nchw_cl_to_nhwc(dy, "dx.dy"), w,
                      nchw_cl_to_nhwc(residual, "dx.residual") if residual is not None else None,
                      act if isinstance(act, SignState) else (nchw_cl_to_nhwc(act, "dx.act") if act is not None else None))
    n, _, h, ww = dy.shape
    return nhwc_to_nchw_cl(y, (n, int(w.shape[1]), h, ww), "dx.y")


def _conv_slope(r, x, w, src, alpha, key, *, dgrad):
    op = r.gconv.gconv32_dgrad_slope if dgrad else r.gconv.gconv32_conv_slope
    return op(x, w, src, alpha, key)


# ================================================================================================= the Functions
class _FusedFFN(torch.autograd.Function):
    """out = x + L3(lrelu(L2(lrelu(L1(x))))) and its ordinary backward.  ``frozen``: None for a trainable block
    (the pack runs here and its backward in backward()), or the (w1k, b1, s1, w2k, w3k) of the frozen-operand
    cache (the SAME pack launch's outputs; only dx is produced then)."""

    @staticmethod
    def forward(ctx: Any, x, W1f, W2f, W3f, ig, rg, meta: dict, l2_key, ready: Readiness, frozen: Optional[tuple]):
        mode = int(meta["mode"])
        alpha, groups, has_noise = float(meta["alpha"]), int(meta["groups"]), bool(meta["has_noise"])
        x = require_nchw_cl(x, "ffn.x")
        if mode == _BOUNDARY_FP32_IN:
            xk = x.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)   # the branch's bf16 operand, once
        else:
            xk = x
        if frozen is None:
            w1k, b1, s1, w2k, w3k, stats = _bo.pack_fwd(W1f, W2f, W3f, ig, rg, **_pk(meta))
            w2k = w2k.view(meta["w2_shape"])
        else:
            w1k, b1, s1, w2k, w3k = frozen
            stats = None
        n, _, h, w = xk.shape
        if has_noise:
            noise_col = torch.randn((n * h * w,), device=xk.device, dtype=torch.float32)
        else:
            noise_col = torch.empty((0,), device=xk.device, dtype=torch.float32)
        direct = bool(meta.get("packed_slopes"))
        masks = [torch.empty(n*h*w*int(w1k.shape[0])//8, dtype=torch.uint8, device=xk.device) for _ in range(2)] if direct else None
        with _rf('ffn/fwd.L1'):
            a1 = _l1(ready, xk, w1k, b1, noise_col if has_noise else None, s1 if has_noise else None, sidecar=masks[0] if direct else None)
        with _rf('ffn/fwd.L2conv+act'):
            a2 = ready.gconv.gconv32_act(a1, w2k, alpha, l2_key, sign_out=masks[1]) if direct else ready.gconv.gconv32_act(a1, w2k, alpha, l2_key)
        with _rf('ffn/fwd.L3+res'):
            if mode == _BOUNDARY_NORMAL:
                out = _l3(ready, a2, w3k, xk)
            else:
                out = mm_fprop_1x1_fp32(a2, w3k)
                out.add_(x)                                  # fp32 accumulator + fp32 (G) / bf16 (D) residual
                if mode == _BOUNDARY_FP32_IN:
                    out = out.to(torch.bfloat16)
        ctx.meta, ctx.l2_key, ctx.ready, ctx.frozen = meta, l2_key, ready, frozen is not None
        result1, result2 = a1, a2
        ctx.slope_states = ()
        if meta.get("packed_slopes"):
            shape = tuple(a1.shape)
            publication = _T.StreamReady(a1.device)
            states = (SignState(masks[0], shape, 0, publication), SignState(masks[1], shape, 0, publication))
            ctx.slope_states = states
            meta["sign_states"] = states
            result1, result2 = states[0].bits, states[1].bits
            if not any(ctx.needs_input_grad[1:6]):
                a1 = a2 = None
        ctx.save_for_backward(xk, w1k, b1, s1, noise_col, a1, w2k, a2, w3k, W1f, W2f, W3f, stats, ig, rg)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(result1, result2)
        return out, result1, result2

    @staticmethod
    def backward(ctx: Any, grad_out: Optional[torch.Tensor], _ga1=None, _ga2=None):
        # The original R1 caller asks autograd for a differentiable input VJP.
        # Its mixed parameter derivative is implemented by _FusedFFNVjp; the
        # ordinary parameter backward remains first order only.
        if torch.is_grad_enabled() and grad_out is not None:
            saved = ctx.saved_tensors  # version checks precede copies or launches
            _validate_meta(ctx.meta)
            xk, w1, b1, s1, noise, a1, w2, a2, w3, W1, W2, W3, stats, ig, rg = saved
            grads = list(_FusedFFN._ordinary_backward(ctx, grad_out, want_dx=False))
            if ctx.needs_input_grad[0]:
                v = _cl(grad_out)
                meta = dict(ctx.meta, original_cotangent=_versioned_state("cotangent", grad_out))
                grads[0] = _FusedFFNVjp.apply(v, W1, W2, W3, ig, rg, *(ctx.slope_states or (a1, a2)),
                                            meta, ctx.l2_key, ctx.ready, (w1, w2, w3, stats))
            for i in range(1, 6):
                grads[i] = guard_parameter_derivative(grads[i], grad_out, W1, W2, W3, ig, rg, xk)
            return tuple(grads)
        return _FusedFFN._ordinary_backward(ctx, grad_out)

    @staticmethod
    @torch.no_grad()
    def _ordinary_backward(ctx, grad_out, want_dx=True):
        if grad_out is None:
            return (None,) * 10
        xk, w1, b1, s1, noise_col, a1, w2, a2, w3, W1f, W2f, W3f, stats, ig, rg = ctx.saved_tensors
        meta, r = ctx.meta, ctx.ready
        _validate_meta(meta)
        if ctx.slope_states:
            for state in ctx.slope_states:
                state.validate()
        mode = int(meta["mode"])
        alpha, groups, has_noise = float(meta["alpha"]), int(meta["groups"]), bool(meta["has_noise"])
        if grad_out.dim() != 4:
            raise RuntimeError(f"ffn.grad_out: expected a 4-D gradient, got shape={tuple(grad_out.shape)}")
        if mode == _BOUNDARY_FP32_OUT:
            if grad_out.dtype is not torch.float32:
                raise RuntimeError(f"FP32-output boundary expects float32 grad_out, got {grad_out.dtype}")
            grad_out = _cl(grad_out)
            grad_branch = grad_out.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
        else:
            if grad_out.dtype is not torch.bfloat16:
                raise RuntimeError(f"normal/FP32-input boundary expects bfloat16 grad_out, got {grad_out.dtype}")
            grad_out = _cl(grad_out)          # e.g. the expanded grad of .sum(): autograd's own cotangent, documented
            grad_branch = grad_out
        need = ctx.needs_input_grad            # (x, W1f, W2f, W3f, ig, rg, meta, l2_key, ready, frozen)
        need_dx = bool(need[0]) and want_dx
        nW1, nW2, nW3, nig, nrg = (bool(b) for b in need[1:6])
        if (nW1 or nW2 or nW3 or nig or nrg) and ctx.frozen:
            raise RuntimeError("ffn: a block served from the frozen-operand cache requested parameter gradients")
        need_dw1, need_db1, need_ds1, need_dw2, need_dw3 = nW1 or nig, nW1, nW1 and has_noise, nW2, nW3 or nrg

        # Retain magnitudes for dw2/dw3; slope-only operations use the masks.
        if (need_dw2 and a1 is None) or (need_dw3 and a2 is None):
            raise RuntimeError("ffn is missing a weight-gradient activation")
        slope1, slope2 = ctx.slope_states or (a1, a2)
        dw3 = None
        if need_dw3:
            with _rf('ffn/bwd.dw3'):
                dw3 = mm_wgrad(grad_branch, a2).contiguous()
        dz2 = None
        if need_dw2 or need_dx or need_dw1 or need_db1 or need_ds1:
            with _rf('ffn/bwd.L3dx*slope2'):
                dz2 = _dx(r, grad_branch, w3, act=slope2)
        dw2 = None
        if need_dw2:
            with _rf('ffn/bwd.L2wgrad'):
                dw2 = r.wgrad.gconv_wgrad(a1, dz2).contiguous()
        dz1 = None
        db1 = ds1 = None
        if (need_db1 or need_ds1) and r.dgrad_stats:
            # the architecture fuses the db / ds channel reductions into the dgrad-slope epilogue (sm90: the stored
            # bf16 dz1 leaves, fp32 accumulation, fixed order): dz1 is not re-read for them
            with _rf('ffn/bwd.L2dgrad*slope1+db/ds'):
                dz1, sdb, sds = r.gconv.gconv32_dgrad_slope_stats(dz2, w2, a1, alpha, noise_col if has_noise else None,
                                                                 need_db1, need_ds1 and has_noise, ctx.l2_key)
            if need_db1:
                db1 = sdb.to(torch.float32)
            if need_ds1:
                ds1 = sds.to(torch.float32) if has_noise else torch.zeros_like(s1)
        elif need_dx or need_dw1 or need_db1 or need_ds1:
            with _rf('ffn/bwd.L2dgrad*slope1'):
                dz1 = _conv_slope(r, dz2, w2, slope1, alpha, ctx.l2_key, dgrad=True)
        if (need_db1 or need_ds1) and not r.dgrad_stats:
            n, _, h, w = xk.shape
            dz1_2d = nchw_cl_to_nhwc(dz1, "dz1.for_db_ds").reshape(n * h * w, -1)
            if has_noise:
                with _rf('ffn/bwd.db+ds.fp32'):
                    both = _reduce_dbds(dz1_2d, noise_col)
                db1, ds1 = both[0], both[1]
            else:
                with _rf('ffn/bwd.db'):
                    db1 = _reduce_db(dz1_2d)
        dx = None
        if need_dx:
            with _rf('ffn/bwd.L1dx+res'):
                if mode == _BOUNDARY_NORMAL:
                    dx = _dx(r, dz1, w1, residual=grad_branch)
                else:
                    dx = mm_dgrad_1x1_fp32(dz1, w1)
                    dx.add_(grad_out)
                    if mode == _BOUNDARY_FP32_OUT:
                        dx = dx.to(torch.bfloat16)
        dw1 = None
        if need_dw1:
            with _rf('ffn/bwd.dw1'):
                dw1 = mm_wgrad(dz1, xk).contiguous()
        gW1 = gW2 = gW3 = dig = drg = None
        if nW1 or nW2 or nW3 or nig or nrg:
            with _rf('ffn/bwd.pack'):
                gW1, gW2, gW3, dig, drg = _bo.pack_bwd(W1f, W2f, W3f, stats, ig, rg, dw1, db1, ds1, dw2, dw3,
                                                       **_pk(meta), want_dig=nig, want_drg=nrg)
        return (dx, gW1 if nW1 else None, gW2 if nW2 else None, gW3 if nW3 else None,
                dig if nig else None, drg if nrg else None, None, None, None, None)


def _vjp_intermediates(vk, w2, w3, y1, y2, meta, l2_key, ready, *, need_t1=True):
    """The identical deterministic operations for VJP construction and replay."""
    with _rf('ffn/vjp.u2'):
        u2 = _dx(ready, vk, w3, act=y2)
    t1 = None
    if need_t1:
        with _rf('ffn/vjp.t1'):
            t1 = _conv_slope(ready, u2, w2, y1, float(meta["alpha"]), l2_key, dgrad=True)
    return u2, t1


class _FusedFFNVjp(torch.autograd.Function):
    """v_x = J_forward(x)^T v_out (the R1 path), differentiable wrt the raw weights and the gains through its own
    backward.  Normal blocks bf16 -> bf16; the G-first boundary maps a bf16 v to an fp32 v_x; the D-last boundary
    an fp32 v to bf16.  Branch GEMM operands are bf16 in every case."""

    @staticmethod
    def forward(ctx: Any, v, W1f, W2f, W3f, ig, rg, y1, y2, meta: dict, l2_key, ready: Readiness, packed=None):
        mode = int(meta["mode"])
        alpha, groups = float(meta["alpha"]), int(meta["groups"])
        v = require_nchw_cl(v, "vjp.v")
        vk = v.to(torch.bfloat16).contiguous(memory_format=torch.channels_last) if mode == _BOUNDARY_FP32_OUT else v
        _validate_meta(meta)
        if packed is None:
            w1k, b1, s1, w2k, w3k, stats = _bo.pack_fwd(W1f, W2f, W3f, ig, rg, **_pk(meta))
            w2k = w2k.view(meta["w2_shape"])
        else:
            w1k, w2k, w3k, stats = packed
        u2, t1 = _vjp_intermediates(vk, w2k, w3k, y1, y2, meta, l2_key, ready)
        with _rf('ffn/vjpF.out'):
            if mode == _BOUNDARY_NORMAL:
                out = _dx(ready, t1, w1k, residual=vk)
            else:
                out = mm_dgrad_1x1_fp32(t1, w1k)
                out.add_(v)
                if mode == _BOUNDARY_FP32_OUT:
                    out = out.to(torch.bfloat16)
        ctx.meta, ctx.l2_key, ctx.ready = meta, l2_key, ready
        ctx.vjp_recompute = bool(meta.get("vjp_recompute", False))
        ctx.slope_states = (y1, y2) if isinstance(y1, SignState) else ()
        saved1, saved2 = (y1.bits, y2.bits) if ctx.slope_states else (y1, y2)
        # Every owner (saved slots, meta/cache/version records) now refers to masks.
        ctx.save_for_backward(v, None if ctx.vjp_recompute else u2, None if ctx.vjp_recompute else t1,
                              saved1, saved2, w1k, w2k, w3k, W1f, W2f, W3f, stats, ig, rg)
        return out

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor):
        _first_order_only("ffn explicit-VJP backward")
        v, u2, t1, y1, y2, w1, w2, w3, W1f, W2f, W3f, stats, ig, rg = ctx.saved_tensors
        if ctx.slope_states:
            y1, y2 = ctx.slope_states
            y1.validate(); y2.validate()
        meta, r = ctx.meta, ctx.ready
        _validate_meta(meta)
        _validate_state((meta["original_cotangent"],) if "original_cotangent" in meta else ())
        if "cache" in meta:
            validate_cache(v, meta["cache"])
        mode = int(meta["mode"])
        alpha, groups = float(meta["alpha"]), int(meta["groups"])
        if mode == _BOUNDARY_FP32_IN:
            if g.dtype is not torch.float32:
                raise RuntimeError(f"G-first VJP backward expects float32 g, got {g.dtype}")
            g = _cl(g)
            gk = g.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
        else:
            if g.dtype is not torch.bfloat16:
                raise RuntimeError(f"normal/D-last VJP backward expects bfloat16 g, got {g.dtype}")
            g = _cl(g)
            gk = g
        vk = v.to(torch.bfloat16).contiguous(memory_format=torch.channels_last) if v.dtype is torch.float32 else v
        need = ctx.needs_input_grad             # (v, W1f, W2f, W3f, ig, rg, y1, y2, meta, l2_key, ready)
        nv, nW1, nW2, nW3, nig, nrg = (bool(b) for b in need[:6])
        need_dw1, need_dw3 = nW1 or nig, nW3 or nrg
        if ctx.vjp_recompute and (need_dw1 or nW2):
            u2, t1 = _vjp_intermediates(vk, w2, w3, y1, y2, meta, ctx.l2_key, r, need_t1=need_dw1)
        # the derivative of the linear map the forward computed with FIXED masks: every slope op reads y1 / y2 by
        # the sign bit exactly as t1 / u2 did
        with _rf('ffn/vjpB.p'):
            p = _dx(r, gk, w1.t().contiguous(), act=y1)
        with _rf('ffn/vjpB.dw1'):
            dw1 = mm_wgrad(t1, gk).contiguous() if need_dw1 else None
        with _rf('ffn/vjpB.dw2'):
            dw2 = r.wgrad.gconv_wgrad(p, u2).contiguous() if nW2 else None
        with _rf('ffn/vjpB.q'):
            q = _conv_slope(r, p, w2, y2, alpha, ctx.l2_key, dgrad=False)
        with _rf('ffn/vjpB.dw3'):
            dw3 = mm_wgrad(vk, q).contiguous() if need_dw3 else None
        dv = None
        if nv:
            with _rf('ffn/vjpB.dv'):
                if mode == _BOUNDARY_NORMAL:
                    dv = _dx(r, q, w3.t().contiguous(), residual=gk)
                else:
                    dv = mm_dgrad_1x1_fp32(q, w3.t().contiguous())
                    dv.add_(g)
                    if mode == _BOUNDARY_FP32_IN:
                        dv = dv.to(torch.bfloat16)
        gW1 = gW2 = gW3 = dig = drg = None
        if nW1 or nW2 or nW3 or nig or nrg:
            with _rf('ffn/vjpB.pack'):
                gW1, gW2, gW3, dig, drg = _bo.pack_bwd(W1f, W2f, W3f, stats, ig, rg, dw1, None, None, dw2, dw3,
                                                       **_pk(meta), want_dig=nig, want_drg=nrg)
        return (dv, gW1 if nW1 else None, gW2 if nW2 else None, gW3 if nW3 else None,
                dig if nig else None, drg if nrg else None, None, None, None, None, None, None)


# ================================================================================================= the coordinator
def _prepare(params: FFNParams, spec: FFNSpec, input_gain, residual_gain):
    W1f, W2f, W3f, ig, rg, meta = _fo.block_meta(params, input_gain, residual_gain)
    meta = dict(meta, mode=boundary_mode(spec.boundary))
    return W1f, W2f, W3f, ig, rg, meta


def _needs_backward(x, params, input_gain, residual_gain):
    return torch.is_grad_enabled() and any(t.requires_grad for t in (
        x, params.W1, params.W2, params.W3, input_gain, residual_gain))


def _run(x, params, spec, input_gain, residual_gain, ready: Readiness, cache_key, vjp_recompute=False, _validate_original=None, *, _cached=False):
    W1f, W2f, W3f, ig, rg, meta = _prepare(params, spec, input_gain, residual_gain)
    if type(vjp_recompute) is not bool:
        raise UnsupportedOperation("vjp_recompute must be a Boolean")
    meta["vjp_recompute"] = vjp_recompute
    meta["validate_original"] = _validate_original
    n, _, h, w = map(int, x.shape)
    shape = (n, int(params.W1.shape[0]), h, w)
    meta["packed_slopes"] = _slope_selection(
        ready, shape, cached=_cached, needs_backward=_needs_backward(x, params, input_gain, residual_gain),
        needs_parameters=torch.is_grad_enabled() and any(t.requires_grad for t in (params.W1, params.W2, params.W3, input_gain, residual_gain)))
    if _needs_backward(x, params, input_gain, residual_gain):
        meta["original_state"] = tuple(_versioned_state(name, t) for name, t in (
            ("x", x), ("W1", params.W1), ("W2", params.W2), ("W3", params.W3),
            ("input_gain", input_gain), ("residual_gain", residual_gain)))
    key = _fo.frozen_key(params, input_gain, residual_gain, cache_key)
    frozen = _fo.frozen_operands(params, input_gain, residual_gain, key) if key is not None else None
    out, s1, s2 = _FusedFFN.apply(x, W1f, W2f, W3f, ig, rg, meta, _fo.l2_key(params), ready, frozen)
    if meta["packed_slopes"]:
        s1, s2 = meta["sign_states"]
    return out, s1, s2


def forward(x: torch.Tensor, params: FFNParams, spec: FFNSpec, input_gain, residual_gain, ready: Readiness, *,
            cache_key=None, vjp_recompute: bool = False, _validate_original=None) -> torch.Tensor:
    """The block forward (validated by the caller: contract.validate_ffn_call)."""
    out, _, _ = _run(x, params, spec, input_gain, residual_gain, ready, cache_key, vjp_recompute, _validate_original)
    return out


def forward_with_cache(x: torch.Tensor, params: FFNParams, spec: FFNSpec, input_gain, residual_gain, ready: Readiness, *,
                       cache_key=None, keep_input: bool = False, vjp_recompute: bool = False, _validate_original=None):
    """The SAME forward plus the cache explicit_vjp consumes."""
    # A versionless cache cannot prove which values its masks represent. Refuse it before packing or RNG work;
    # ordinary forward remains available under inference_mode.
    if torch.is_inference_mode_enabled():
        raise UnsupportedOperation("ffn_forward_with_cache: inference_mode has no mutation tracking; use ordinary forward")
    for name, t in (("W1", params.W1), ("W2", params.W2), ("W3", params.W3),
                    ("input_gain", input_gain), ("residual_gain", residual_gain), *((("x", x),) if keep_input else ())):
        _versioned_state(name, t)
    out, a1, a2 = _run(x, params, spec, input_gain, residual_gain, ready, cache_key, vjp_recompute, _validate_original, _cached=True)
    cache = FFNCache(params=params, spec=spec, y1=a1, y2=a2, input_gain=input_gain, residual_gain=residual_gain,
                     ready=ready, x=x if keep_input else None, vjp_recompute=vjp_recompute, _validate_original=_validate_original)
    cache._forward_state = (params, spec, ready)
    cache._mask_state = (a1, a2) if isinstance(a1, SignState) else ()
    cache._versions = tuple(_versioned_state(name, t) for name, t in _cache_tensors(cache))
    return out, cache


def _cache_tensors(cache):
    return (("W1", cache.params.W1), ("W2", cache.params.W2), ("W3", cache.params.W3),
            ("input_gain", cache.input_gain), ("residual_gain", cache.residual_gain),
            ("y1", cache.y1.bits if isinstance(cache.y1, SignState) else cache.y1), ("y2", cache.y2.bits if isinstance(cache.y2, SignState) else cache.y2)) + ((("x", cache.x),) if cache.x is not None else ())


def _versioned_state(name, t):
    if not torch.is_tensor(t) or _T.tensor_version(t) is None:
        raise UnsupportedOperation(f"ffn cache: {name} must have a mutation version; inference tensors are unsupported")
    return (name, t, _T.tensor_version(t), t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def _validate_meta(meta):
    if meta.get("validate_original") is not None:
        meta["validate_original"]()
    _validate_state(meta.get("original_state", ()))


def _validate_state(states):
    for saved in states:
        name, t = saved[:2]
        if _versioned_state(name, t)[2:] != saved[2:]:
            raise UnsupportedOperation(f"ffn: stale {name}; tensor mutated or storage replaced since graph creation")


def validate_cache(v: torch.Tensor, cache: FFNCache) -> None:
    """The cache-side checks of explicit_vjp (the cotangent itself was validated against the descriptor by the
    caller): provenance, the readiness object, the cached activations' layout / shape / device."""
    if not isinstance(cache, FFNCache) or not isinstance(cache.ready, Readiness) or not isinstance(cache.spec, FFNSpec) or not isinstance(cache.params, FFNParams):
        raise UnsupportedOperation("ffn_explicit_vjp: the cache did not come from ffn_forward_with_cache")
    if cache._validate_original is not None:
        cache._validate_original()
    spec = cache.spec
    if cache._mask_state and (len(cache._mask_state) != 2 or cache.y1 is not cache._mask_state[0] or cache.y2 is not cache._mask_state[1]):
        raise UnsupportedOperation("ffn_explicit_vjp: stale cache mask objects replaced")
    for name, t in (("y1", cache.y1), ("y2", cache.y2)):
        if isinstance(t, SignState):
            if not cache._mask_state:
                raise UnsupportedOperation("ffn_explicit_vjp: missing sign-state provenance")
            t.validate((spec.batch, spec.hidden, spec.res, spec.res), v.device)
            continue
        if not (torch.is_tensor(t) and t.is_cuda and t.device == v.device and t.dtype is torch.bfloat16
                and tuple(t.shape) == (spec.batch, spec.hidden, spec.res, spec.res)
                and t.is_contiguous(memory_format=torch.channels_last)):
            raise UnsupportedOperation(f"ffn_explicit_vjp: cached activation {name} must be bf16 channels_last "
                                       f"[{spec.batch}, {spec.hidden}, {spec.res}, {spec.res}] on {v.device}, got "
                                       f"{tuple(t.shape) if torch.is_tensor(t) else type(t).__name__} {getattr(t, 'dtype', '')}")
    if cache.ready.device != v.device:
        raise UnsupportedOperation(f"ffn_explicit_vjp: the cache was produced on {cache.ready.device}, the cotangent is on {v.device}")
    if len(cache._forward_state) != 3 or any(old is not new for old, new in
                                           zip(cache._forward_state, (cache.params, cache.spec, cache.ready))):
        raise UnsupportedOperation("ffn_explicit_vjp: stale cache metadata; parameters, descriptor or readiness replaced")
    current = _cache_tensors(cache)
    if len(cache._versions) != len(current):
        raise UnsupportedOperation("ffn_explicit_vjp: stale cache tensor set (including the retained input)")
    for saved, (name, t) in zip(cache._versions, current):
        state = _versioned_state(name, t)
        if saved[0] != name or saved[1] is not t or saved[2:] != state[2:]:
            raise UnsupportedOperation(f"ffn_explicit_vjp: stale cache {name}; tensor replaced or mutated since forward")


def explicit_vjp(v: torch.Tensor, cache: FFNCache, *, keep_input_dependency: bool = False) -> torch.Tensor:
    """v_x = J_forward(x)^T v for the block that produced ``cache``; runs on the readiness the forward recorded.
    ``v`` is validated (contract.validate_ffn_call with cotangent=True) and the cache checked BEFORE anything is
    packed or launched; no copy of v happens before that."""
    validate_cache(v, cache)
    W1f, W2f, W3f, ig, rg, meta = _prepare(cache.params, cache.spec, cache.input_gain, cache.residual_gain)
    meta.update(vjp_recompute=cache.vjp_recompute, original_state=cache._versions, cache=cache,
                validate_original=cache._validate_original,
                original_cotangent=_versioned_state("cotangent", v))
    v_x = _FusedFFNVjp.apply(v, W1f, W2f, W3f, ig, rg, cache.y1, cache.y2, meta, _fo.l2_key(cache.params), cache.ready, None)
    if keep_input_dependency and cache.x is not None:
        v_x = v_x + cache.x * 0
    return v_x


# ================================================================================================= invalidation
def invalidate_caches(params: Optional[FFNParams] = None, ready: Optional[Readiness] = None) -> None:
    """Drop the derived-operand caches of one block (``params``) or of every block (None): the frozen operands
    and pack constants (operands.py) and, through the invalidation epoch, the grouped-conv weight packs keyed on the
    block's L2 key.  ``ready``: the device readiness whose grouped-conv surface drops its entries (None: epoch only)."""
    _fo.invalidate_caches(params)
    if params is None:
        target = None
        _T.invalidate(None)
    else:
        target = _fo._L2_KEYS.get(params.W2)
        if target is None:
            return
        _T.invalidate(target)
    if ready is not None and ready.gconv is not None:
        ready.gconv.invalidate_caches(target)
