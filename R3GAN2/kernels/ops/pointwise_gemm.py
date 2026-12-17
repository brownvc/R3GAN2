# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""fp32 head-island convolutions as cuBLAS GEMMs: exactly two routes and their transposes, defined by
GENERAL layout / divisibility rules on the actual operands -- never by a shape list or a pixel cap (the former
``1 < H*W <= 64`` predicate was a performance threshold of the old 4x4 head and is gone).

  * pointwise: ``conv2d(x, w[, bias])`` with a 1x1 weight as ONE SGEMM over the (n, pixel) rows
    (torch.mm / torch.addmm) for ANY pixel count P*Q >= 1; ``conv_transpose2d(v, w)`` as the transposed SGEMM.
      x     CUDA fp32 [N, C, P, Q] NCHW-contiguous -- the route VIEWS x as [N, C, P*Q] (a view needs the contiguous
            strides) and forms the (n, p)-row matrix by its own transpose copy (a 1x1 field is a plain 2-D GEMM,
            zero-copy); the transpose's v [N, O, P, Q] likewise;
      w     fp32 [O, C, 1, 1] on x's device, row-major: unit stride along C and a leading dimension >= C (cuBLAS reads
            the [O, C] matrix in place with that leading dimension -- the D head's biased weight is the column slice
            ``f[:, :-1]`` of the normalized [O, C + 1] weight); its transposes are cuBLAS operand transforms;
      bias  None or a contiguous fp32 [O] tensor on x's device (the addmm broadcast); a transpose takes no bias;
      groups 1 (one dense GEMM), padding 0 (a padded 1x1 is a different operator: zero borders are not a GEMM).
  * full-field: ``conv2d(x, w, groups=g, enable_padding=False)`` when the kernel covers the whole input, as g dense
    GEMMs (one torch.bmm) -> [N, O, 1, 1]; reductions longer than 512 terms are partitioned into 256-term
    fp32 products in that same batched call, then summed in fp32. This bounds each cuBLAS accumulation chain
    without changing precision. ``conv_transpose2d(v, w, groups=g)`` with v [N, O, 1, 1] as the transpose of
    the GEMM that ran (dX_g = dY_g @ W_g).
      x     CUDA fp32 [N, C, P, Q] contiguous -- viewed as [N, g, K] with K = (C/g)*P*Q: the grouped GEMM's reduction
            index is exactly (channel within the group, p, q) in NCHW order, which is why the layout must be the
            contiguous one; the transpose's v [N, O, 1, 1] contiguous;
      w     fp32 [O, C/g, P, Q] contiguous on x's device (viewed as [g, O/g, K]); C % g == 0 with C/g == w's second
            dimension, O % g == 0 (each group owns O/g outputs), g >= 1;
      no bias, padding 0 (the kernel covers the field: padding would extend it and the operator would no longer be
      one GEMM per group), ``enable_padding=False`` (the layer was built without padding).
    When both predicates hold (a 1x1 kernel on a 1x1 field with groups 1) the pointwise SGEMM is the designated
    route (checked first); the full-field transpose serves any kernel size, so a grouped 1x1 full-field forward has
    its transpose.

Everything else raises ``UnsupportedOperation`` naming the operands BEFORE any GEMM: there is no torch convolution,
no ``.contiguous()`` of a non-contiguous operand, no cast, no module flag and no environment switch.  The one
convolution outside both routes is a grouped (g > 1) 1x1 on a field larger than 1x1: it is g GEMMs on channel slices
of the NCHW view (one [N*P*Q, C/g] transpose copy per group or a strided bmm), which no layer of the model
constructor produces and which this round does not implement.  IEEE fp32 in / accumulate / out (TF32 only if the
PROCESS enables it for fp32 matmuls; the training process does not; this module never touches the flag).  Autograd
is torch's own through mm / addmm / bmm (dx, dw, db as the transposed GEMMs); the transpose entries are
differentiable for the R1 double use.  ``pointwise_admissible`` / ``fullfield_admissible`` are pure shape predicates
(the core's preflight declares the cells without a direction, so with ``transpose=None`` they accept either reading
of ``x_shape``).
Batteries: tests/test_head_gemm.py (pointwise), tests/test_fullfield_gemm.py (full-field, the composed D head).
"""
from __future__ import annotations

import torch

from R3GAN2.kernels.errors import UnsupportedOperation


# ----------------------------------------------------------------------------------------------- shape predicates
def _zero_padding(padding) -> bool:
    seq = padding if isinstance(padding, (tuple, list)) else (padding,)
    return all(p == 0 for p in seq)


def _shape4(shape):
    """A 4-tuple of ints or None (a shape of another rank is never admissible)."""
    try:
        t = tuple(int(s) for s in shape)
    except TypeError:
        return None
    return t if len(t) == 4 else None


def pointwise_admissible(x_shape, w_shape, groups, padding, bias, *, transpose=None) -> bool:
    """Whether a 1x1 head convolution has the pointwise SGEMM route (shapes only; dtype / layout / device are the
    entries' business): w [O, C, 1, 1], groups 1, zero padding, positive dims, ANY pixel count P*Q >= 1.
    ``x_shape``: the forward input (``transpose=False``: its channels are w's C), the cotangent (``transpose=True``:
    its channels are w's O) or either (``None``: the core's preflight).  ``bias``: None / False, True, or a tensor
    (which must be [O]); a transpose takes no bias."""
    xs, ws = _shape4(x_shape), _shape4(w_shape)
    if xs is None or ws is None or int(groups) != 1 or not _zero_padding(padding):
        return False
    n, c, h, w = xs
    cout, cin, kh, kw = ws
    if (kh, kw) != (1, 1) or min(n, c, h, w, cout, cin) < 1:
        return False
    if isinstance(bias, torch.Tensor) and tuple(bias.shape) != (cout,):
        return False
    if transpose is None:
        return c == cin or c == cout
    if transpose:
        return c == cout and not (bias is not None and bias is not False)
    return c == cin


def fullfield_admissible(x_shape, w_shape, groups, padding, enable_padding, *, transpose=None) -> bool:
    """Whether a grouped convolution built WITHOUT padding (``enable_padding=False``) has the full-field GEMM route:
    zero padding, g >= 1, O % g == 0, C % g == 0, positive dims, and the forward reading of ``x_shape`` ([N, C, P, Q]
    with w [O, C/g, P, Q]: the kernel covers the whole input) or the transpose reading (the cotangent [N, O, 1, 1],
    any kernel size).  ``transpose=None`` (the core's preflight) accepts either reading."""
    xs, ws = _shape4(x_shape), _shape4(w_shape)
    if enable_padding or xs is None or ws is None or not _zero_padding(padding):
        return False
    g = int(groups)
    n, c, h, w = xs
    cout, ci, kh, kw = ws
    if g < 1 or cout % g or c % g or min(n, c, h, w, cout, ci, kh, kw) < 1:
        return False
    fwd = (h, w) == (kh, kw) and c == ci * g
    bwd = (h, w) == (1, 1) and c == cout
    if transpose is None:
        return fwd or bwd
    return bwd if transpose else fwd


# ----------------------------------------------------------------------------------------------- operand checks
def _describe(t) -> str:
    if not isinstance(t, torch.Tensor):
        return type(t).__name__
    return f"{str(t.dtype)[6:]} {tuple(t.shape)} strides {tuple(t.stride())} on {t.device}"


def _tensors(entry, x, xname, w):
    for t, nm in ((x, xname), (w, "w")):
        if not isinstance(t, torch.Tensor):
            raise UnsupportedOperation(f"{entry}: {nm} must be a tensor, got {type(t).__name__}")
    return tuple(x.shape), tuple(w.shape)


def _require(entry, t, name, x, *, contiguous=True, rows=None):
    """CUDA fp32 on x's device; contiguous, or (``rows``: the 2-D matrix view) row-major with a leading dimension
    >= its row length."""
    if not t.is_cuda:
        raise UnsupportedOperation(f"{entry}: {name} must be a CUDA tensor, got {_describe(t)}")
    if t.dtype is not torch.float32:
        raise UnsupportedOperation(f"{entry}: {name} must be fp32 (the head islands run IEEE fp32), got {_describe(t)}")
    if t.device != x.device:
        raise UnsupportedOperation(f"{entry}: {name} must be on the input's device {x.device}, got {_describe(t)}")
    if rows is not None:
        r, c = rows
        if not (t.stride(1) == 1 and t.stride(0) >= max(1, c)):
            raise UnsupportedOperation(f"{entry}: {name} must be a row-major [{r}, {c}] weight (unit stride along the input "
                                       f"channels, leading dimension >= {c}); the route never copies an operand into place, "
                                       f"got {_describe(t)}")
    elif contiguous and not t.is_contiguous():
        raise UnsupportedOperation(f"{entry}: {name} must be contiguous (NCHW); the route never copies an operand into place, "
                                   f"got {_describe(t)}")


def _check_pointwise(entry, x, xname, w, bias):
    _require(entry, x, xname, x)
    _require(entry, w, "w", x, rows=(int(w.shape[0]), int(w.shape[1])))
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise UnsupportedOperation(f"{entry}: bias must be None or an fp32 [Cout] tensor, got {type(bias).__name__}")
        _require(entry, bias, "bias", x)


def _check_fullfield(entry, x, xname, w):
    _require(entry, x, xname, x)
    _require(entry, w, "w", x)


# ----------------------------------------------------------------------------------------------- the GEMMs
def _pointwise(x, w, b):
    """conv2d(x, w[, b]) for a 1x1 weight: y[n, co, p] = sum_ci x[n, ci, p] w[co, ci] (+ b[co]) as one SGEMM over
    the (n, p) rows; the NCHW <-> (n, p) transposes are the route's own copies (none for a 1x1 field)."""
    n, cin, h, wd = x.shape
    cout = w.shape[0]
    xm = x.view(n, cin, h * wd).transpose(1, 2).reshape(n * h * wd, cin)
    wm = w.view(cout, cin)
    y = torch.addmm(b, xm, wm.t()) if b is not None else torch.mm(xm, wm.t())
    return y.view(n, h * wd, cout).transpose(1, 2).reshape(n, cout, h, wd).contiguous()


def _pointwise_t(v, w):
    """conv_transpose2d(v, w) for a 1x1 weight [Cout, Cin, 1, 1]: out[n, ci, p] = sum_co v[n, co, p] w[co, ci]."""
    n, cout, h, wd = v.shape
    cin = w.shape[1]
    vm = v.view(n, cout, h * wd).transpose(1, 2).reshape(n * h * wd, cout)
    y = torch.mm(vm, w.view(cout, cin))
    return y.view(n, h * wd, cin).transpose(1, 2).reshape(n, cin, h, wd).contiguous()


def _fullfield(x, w, groups):
    """conv2d(x, w, groups) when the kernel covers the whole input: G dense GEMMs.  x [N, Cin, H, W],
    w [Cout, Cin/G, H, W] -> y [N, Cout, 1, 1]."""
    n, cin, h, wd = x.shape
    cout = w.shape[0]
    k = (cin // groups) * h * wd
    xg = x.view(n, groups, k).transpose(0, 1)                   # [G, N, K]   (view)
    wg = w.view(groups, cout // groups, k)                       # [G, Co, K]  (view)
    # Long, narrow fp32 products can use a serial cuBLAS accumulation that
    # loses the accuracy gate. Bound its length on every architecture with
    # one batched split-K product and an fp32 reduction of the partials.
    # The <=512 path keeps the production basis's original GEMM and needs no input copies.
    if k <= 512:
        y = torch.bmm(xg, wg.transpose(1, 2)).transpose(1, 2)    # [G, Co, N]
    else:
        chunk = 256
        splits = (k + chunk - 1) // chunk
        tail = splits * chunk - k
        # These are lowering copies of already-validated operands, not repairs
        # of an unsupported caller layout. Zero padding contributes no terms.
        xp = torch.nn.functional.pad(xg, (0, tail)) if tail else xg
        wp = torch.nn.functional.pad(wg, (0, tail)) if tail else wg
        xs = xp.reshape(groups, n, splits, chunk).permute(0, 2, 1, 3).reshape(groups * splits, n, chunk)
        ws = wp.reshape(groups, cout // groups, splits, chunk).permute(0, 2, 1, 3).reshape(groups * splits, cout // groups, chunk)
        partials = torch.bmm(ws, xs.transpose(1, 2))
        y = partials.view(groups, splits, cout // groups, n).sum(dim=1)
    return y.permute(2, 0, 1).contiguous().view(n, cout, 1, 1)


def _fullfield_t(v, w, groups):
    """The input cotangent of _fullfield, i.e. the transpose of the GEMM that ran (dXg = dYg @ Wg): v [N, Cout, 1, 1],
    w [Cout, Cin/G, H, W] -> [N, Cin, H, W].  Differentiable, so autograd still yields dW = dYg.T @ Xg through it."""
    n = v.shape[0]
    cout, ci, kh, kw = w.shape
    k = ci * kh * kw
    vg = v.view(n, groups, cout // groups).transpose(0, 1)       # [G, N, Co]  (view)
    wg = w.view(groups, cout // groups, k)                       # [G, Co, K]  (view)
    dx = torch.bmm(vg, wg)                                       # [G, N, K]
    return dx.transpose(0, 1).contiguous().view(n, groups * ci, kh, kw)   # NCHW-contiguous output (the GEMM's own output)


# ----------------------------------------------------------------------------------------------- the entries
def conv2d(x, w, bias=None, *, padding=0, groups=1, enable_padding: bool = True):
    """The head convolution ``conv2d(x, w, bias, stride 1, padding, dilation 1, groups)`` on one of the two GEMM
    routes above (``enable_padding=False`` marks a layer built without padding: the basis convolutions, the only
    ones eligible for the full-field GEMM).  Anything else raises UnsupportedOperation before any GEMM."""
    xs, ws = _tensors("conv2d", x, "x", w)
    if pointwise_admissible(xs, ws, groups, padding, bias, transpose=False):
        _check_pointwise("conv2d", x, "x", w, bias)
        return _pointwise(x, w, bias)
    if bias is None and fullfield_admissible(xs, ws, groups, padding, enable_padding, transpose=False):
        _check_fullfield("conv2d", x, "x", w)
        return _fullfield(x, w, int(groups))
    raise UnsupportedOperation(
        f"conv2d: no head GEMM route for x {xs} w {ws} groups {groups} padding {padding} "
        f"bias {'none' if bias is None else _describe(bias)} enable_padding {bool(enable_padding)}: the routes are the "
        f"pointwise SGEMM (w [Cout, Cin, 1, 1], groups 1, padding 0, any pixel count) and the full-field batched GEMM "
        f"(enable_padding False, padding 0, no bias, w [Cout, Cin/G, H, W] covering x, Cin and Cout divisible by G) "
        f"(ops/pointwise_gemm rules)")


def conv_transpose2d(v, w, *, padding=0, groups=1):
    """The transposed head convolution ``conv_transpose2d(v, w, stride 1, padding, groups)`` of the explicit-VJP
    call sites: the pointwise transpose (v [N, Cout, H, W], any pixel count, groups 1) or the full-field transpose
    (v [N, Cout, 1, 1], any kernel size, Cin and Cout divisible by G).  No bias.  Anything else raises
    UnsupportedOperation."""
    vs, ws = _tensors("conv_transpose2d", v, "v", w)
    if pointwise_admissible(vs, ws, groups, padding, None, transpose=True):
        _check_pointwise("conv_transpose2d", v, "v", w, None)
        return _pointwise_t(v, w)
    if fullfield_admissible(vs, ws, groups, padding, False, transpose=True):
        _check_fullfield("conv_transpose2d", v, "v", w)
        return _fullfield_t(v, w, int(groups))
    raise UnsupportedOperation(
        f"conv_transpose2d: no head GEMM route for v {vs} w {ws} groups {groups} padding {padding}: the routes are the "
        f"pointwise transpose (w [Cout, Cin, 1, 1], groups 1, padding 0, any pixel count) and the "
        f"full-field transpose (v [N, Cout, 1, 1], padding 0, Cin and Cout divisible by groups) "
        f"(ops/pointwise_gemm rules)")
