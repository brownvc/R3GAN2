#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The head's fp32 1x1 convolutions as SGEMMs (ops/pointwise_gemm: the pointwise route serves ANY pixel
count P*Q >= 1, with no pixel cap):
api.conv2d / api.conv_transpose2d on the production cells -- G head L3 (x [512, 3072, 4, 4], w [1536, 3072, 1, 1],
no bias), D head L1 (x [512, 1536, 4, 4], w [3072, 1536, 1, 1], b [3072]) and the D head's pointwise transpose
(v [512, 3072, 4, 4], w [3072, 1536, 1, 1]) -- and on GENERATED cells (pixel counts 1, 16, 64, 65, 100, 1024; widths
C, O seeded from {64, 200, 1536, 3072}; bias on / off; examples of the rule, not its definition) vs fp64 (relL2 <=
1e-5: forward, dx, dw, db; the transpose with its own backward = the R1 double use); the route observed (a spy on
torch.mm / torch.addmm / torch.bmm counts exactly the one GEMM of the route); the D head's sliced weight
(pointwise_effective's f[:, :-1], leading dimension Cin + 1) accepted in place; replays bitwise; the shape
predicates; and the rejections -- padding 1 / (1,), a bias with the full-field route, C not divisible by the
groups, groups 2 with a 1x1 on a multi-pixel field (forward and transpose), a bf16 x, a non-contiguous (transposed)
x, a channels_last x, a CPU w, a bias of the wrong length / dtype, a column-major w, a 3x3 w, a padded 4x4 w on a 4x4
input, a 2-D w, a CPU x, a transpose with a bias-shaped extra argument (TypeError), a transpose whose v channels are
w's Cin -- each raises UnsupportedOperation and the spy counts 0 GEMMs.  Model modules blocked.
Timing vs torch's conv is printed for information only.
"""
import os, sys, statistics, random
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker, blocked_imported   # noqa: E402
install_blocker()
from _gates import Gates, within                                           # noqa: E402
import torch, torch.nn.functional as F                                     # noqa: E402
from R3GAN2.kernels import api as K                                         # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation                      # noqa: E402
from R3GAN2.kernels.ops import pointwise_gemm as PW                         # noqa: E402
from ffn_fixture import bw, rel_l2                                         # noqa: E402

torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False     # the trainer's setting
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
if hasattr(torch.backends.cuda.matmul, "fp32_precision"):                  # the core's precision policy (contract.check_precision)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
if hasattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision"):
    torch.backends.cudnn.conv.fp32_precision = "ieee"
G = Gates("test_head_gemm", tag="head_gemm", verbose=True)
gate = G.gate
dev = torch.device("cuda", torch.cuda.current_device())
N = 512
TOL = 1e-5
SEED = int(os.environ.get("R3GAN2_HEADGEMM_SEED", "20260918"))


def _shared_readiness(device):
    """The core's readiness for the shared ops (head GEMMs, effective weights, resamplers): every api entry requires
    a successful api.preflight on the device; the evaluator's shared-op readiness suffices here
    (no fused-block build).  The fallback covers a core whose preflight takes the device only."""
    try:
        return K.preflight(device, (), training=False)
    except TypeError:
        return K.preflight(device)


_shared_readiness(dev)


class GemmSpy:
    """Counts the calls of torch.mm / torch.addmm / torch.bmm for the duration (the routes call them through the
    torch module, so the wrappers see every GEMM the production module issues; a request refused before the GEMM
    counts nothing)."""
    NAMES = ("mm", "addmm", "bmm")

    def __enter__(self):
        self.calls = {n: 0 for n in self.NAMES}
        self.orig = {n: getattr(torch, n) for n in self.NAMES}
        for n in self.NAMES:
            def wrapper(*a, _n=n, **k):
                self.calls[_n] += 1
                return self.orig[_n](*a, **k)
            setattr(torch, n, wrapper)
        return self

    def __exit__(self, *e):
        for n in self.NAMES:
            setattr(torch, n, self.orig[n])
        return False

    @property
    def total(self):
        return sum(self.calls.values())


def bench(fn, iters=15):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1e3)
    return statistics.median(ts)


ORIG = {n: getattr(torch, n) for n in GemmSpy.NAMES}
print(f"[head_gemm] {torch.cuda.get_device_name(0)} torch {torch.__version__} seed {SEED}", flush=True)


def pointwise_cell(name, n, cin, cout, h, w, bias, seed, timing=False):
    """One pointwise cell: conv2d (+ bias) vs fp64 (forward, dx, dw, db), the route observed, replay, the predicate;
    then the transpose on the same weight (v [n, cout, h, w]) vs fp64 with its backward, route, replay, predicate."""
    torch.manual_seed(seed)
    x = torch.randn(n, cin, h, w, device=dev, requires_grad=True)
    wt = (torch.randn(cout, cin, 1, 1, device=dev) * cin ** -0.5).requires_grad_(True)
    b = torch.randn(cout, device=dev, requires_grad=True) if bias else None
    dy = torch.randn(n, cout, h, w, device=dev)
    ref = F.conv2d(x.double(), wt.double(), b.double() if bias else None)
    with GemmSpy() as sp:
        y1 = K.conv2d(x, wt, b)
    gate(f"{name}.route", sp.calls == {"mm": 0 if bias else 1, "addmm": 1 if bias else 0, "bmm": 0},
         f"GEMM calls {sp.calls} (one {'addmm' if bias else 'mm'} expected)")
    r1 = rel_l2(y1, ref)
    gate(f"{name}.fwd_vs_fp64", within(r1, TOL) and y1.shape == ref.shape and y1.is_contiguous() and y1.dtype is torch.float32,
         f"relL2 {r1:.1e}, shape {tuple(y1.shape)}")
    leaves = [x, wt] + ([b] if bias else [])
    g1 = torch.autograd.grad((y1 * dy).sum(), leaves); gr = torch.autograd.grad((ref * dy.double()).sum(), leaves)
    rs = [rel_l2(a, c) for a, c in zip(g1, gr)]
    gate(f"{name}.bwd_vs_fp64", all(within(r, TOL) for r in rs), "dx dw" + (" db" if bias else "") + ": " + " ".join(f"{r:.1e}" for r in rs))
    gate(f"{name}.replay", bw(K.conv2d(x, wt, b), y1) == 0, "second forward bitwise")
    gate(f"{name}.admissible", PW.pointwise_admissible(x.shape, wt.shape, 1, 0, b, transpose=False)
         and PW.pointwise_admissible(x.shape, wt.shape, 1, (0,), bias) and (PW.pointwise_admissible(x.shape, wt.shape, 1, 0, b, transpose=True) == (cin == cout and not bias)),
         "pointwise_admissible: forward True (padding 0 / (0,), bias tensor / bool); transpose reading iff Cin == Cout without a bias")
    # the transpose: v [n, cout, h, w] -> [n, cin, h, w]
    v = torch.randn(n, cout, h, w, device=dev, requires_grad=True)
    dv = torch.randn(n, cin, h, w, device=dev)
    reft = F.conv_transpose2d(v.double(), wt.double())
    with GemmSpy() as sp:
        t1 = K.conv_transpose2d(v, wt)
    gate(f"{name}.t_route", sp.calls == {"mm": 1, "addmm": 0, "bmm": 0}, f"GEMM calls {sp.calls} (one mm expected)")
    rt = rel_l2(t1, reft)
    gate(f"{name}.t_fwd_vs_fp64", within(rt, TOL) and t1.shape == reft.shape and t1.is_contiguous(), f"relL2 {rt:.1e}")
    gx1, gw1 = torch.autograd.grad((t1 * dv).sum(), [v, wt]); gxr, gwr = torch.autograd.grad((reft * dv.double()).sum(), [v, wt])
    gate(f"{name}.t_bwd_vs_fp64", within(rel_l2(gx1, gxr), TOL) and within(rel_l2(gw1, gwr), TOL), f"dv {rel_l2(gx1, gxr):.1e} dw {rel_l2(gw1, gwr):.1e}")
    gate(f"{name}.t_replay", bw(K.conv_transpose2d(v, wt), t1) == 0, "second call bitwise")
    gate(f"{name}.t_admissible", PW.pointwise_admissible(v.shape, wt.shape, 1, 0, None, transpose=True) and PW.pointwise_admissible(v.shape, wt.shape, 1, 0, False)
         and not PW.pointwise_admissible(v.shape, wt.shape, 1, 0, torch.zeros(cout, device=dev), transpose=True),
         "pointwise_admissible: transpose True, either True, a transpose with a bias False")
    if timing:
        tf0 = bench(lambda: F.conv2d(x, wt, b)); tf1 = bench(lambda: K.conv2d(x, wt, b))
        tb0 = bench(lambda: torch.autograd.grad((F.conv2d(x, wt, b) * dy).sum(), [x, wt]))
        tb1 = bench(lambda: torch.autograd.grad((K.conv2d(x, wt, b) * dy).sum(), [x, wt]))
        print(f"   {name} timing fwd conv {tf0:.0f} us -> gemm {tf1:.0f} us; fwd+bwd conv {tb0:.0f} -> gemm {tb1:.0f} us", flush=True)


# ---- the production 1x1s (4x4 field) and their transposes
pointwise_cell("G_head_L3", N, 3072, 1536, 4, 4, False, seed=3072, timing=True)
pointwise_cell("D_head_L1", N, 1536, 3072, 4, 4, True, seed=1536, timing=True)

# ---- generated cells: pixel counts 1, 16, 64, 65, 100, 1024 (the cap is gone) x seeded widths from {64, 200, 1536, 3072}
rng = random.Random(SEED)
WIDTHS = (64, 200, 1536, 3072)
FIELDS = ((1, 1), (4, 4), (8, 8), (5, 13), (10, 10), (32, 32))
cells = []
for (h, w) in FIELDS:
    for bias in (False, True):
        cin, cout = rng.choice(WIDTHS), rng.choice(WIDTHS)
        n = max(1, min(64, (1 << 22) // (max(cin, cout) * h * w)))          # bound the activation at ~4M elements
        cells.append((n, cin, cout, h, w, bias))
cells += [(1, 200, 64, 1, 1, True), (3, 64, 64, 1, 1, False), (7, 3072, 200, 2, 3, False)]     # batch 1 / square width / tiny fields
G.route("cells", [f"N{n} {cin}->{cout} {h}x{w} bias{int(b)}" for (n, cin, cout, h, w, b) in cells])
for i, (n, cin, cout, h, w, bias) in enumerate(cells):
    pointwise_cell(f"gen.N{n}_{cin}to{cout}_{h}x{w}_b{int(bias)}", n, cin, cout, h, w, bias, seed=SEED + i)
torch.cuda.empty_cache()

# ---- the D head's biased 1x1 with the sliced weight of pointwise_effective (f[:, :-1]: unit stride, leading
#      dimension Cin + 1): accepted in place, same numerics as the contiguous weight
torch.manual_seed(5)
f = torch.randn(3072, 1537, 1, 1, device=dev) * 1536 ** -0.5
w_s, b_s = f[:, :-1, :, :], f[:, -1, 0, 0].contiguous()      # the bias as api.pointwise_effective delivers it (contiguous)
x = torch.randn(N, 1536, 4, 4, device=dev)
ref = F.conv2d(x.double(), w_s.double(), b_s.double())
with GemmSpy() as sp:
    y_s = K.conv2d(x, w_s, b_s)
gate("D_head_L1.sliced_weight_accepted", not w_s.is_contiguous() and w_s.stride(0) == 1537 and sp.calls == {"mm": 0, "addmm": 1, "bmm": 0}
     and within(rel_l2(y_s, ref), TOL), f"w strides {tuple(w_s.stride())}, GEMM calls {sp.calls}, relL2 vs fp64 {rel_l2(y_s, ref):.1e}")
y_c = K.conv2d(x, w_s.contiguous(), b_s)
gate("D_head_L1.sliced_vs_contiguous", within(rel_l2(y_s, y_c), TOL), f"relL2 {rel_l2(y_s, y_c):.1e} ({bw(y_s, y_c)} differing words)")
v = torch.randn(N, 3072, 4, 4, device=dev)
with GemmSpy() as sp:
    y_ts = K.conv_transpose2d(v, w_s)                       # the sliced weight on the transpose too
gate("D_head_VJP.sliced_weight_accepted", sp.calls == {"mm": 1, "addmm": 0, "bmm": 0}
     and within(rel_l2(y_ts, F.conv_transpose2d(v.double(), w_s.double())), TOL), f"GEMM calls {sp.calls}")
tf0 = bench(lambda: F.conv_transpose2d(v, w_s)); tf1 = bench(lambda: K.conv_transpose2d(v, w_s))
print(f"   D_head_VJP timing convT conv {tf0:.0f} us -> gemm {tf1:.0f} us", flush=True)


# ---- rejections: each raises UnsupportedOperation before any GEMM
def raises(fn):
    try:
        fn()
    except Exception as ex:      # noqa: BLE001 -- the gate inspects the type
        torch.cuda.synchronize()
        return ex
    torch.cuda.synchronize()
    return None


def rejected(name, fn, *words, exc_type=UnsupportedOperation):
    with GemmSpy() as sp:
        ex = raises(fn)
    msg = str(ex) if ex is not None else "no exception"
    gate(f"R.{name}.raises", isinstance(ex, exc_type) and all(wd in msg for wd in words),
         f"{type(ex).__name__ if ex is not None else 'nothing raised'}: {msg[:150]!r} (expected {exc_type.__name__} naming {words})")
    gate(f"R.{name}.gemms", sp.total == 0, f"GEMM calls {sp.calls} (0 expected)")


x4 = torch.randn(64, 512, 4, 4, device=dev); w4 = torch.randn(1024, 512, 1, 1, device=dev); b4 = torch.randn(1024, device=dev)
v4 = torch.randn(64, 1024, 4, 4, device=dev)
rejected("padding1", lambda: K.conv2d(x4, w4, padding=1), "conv2d", "padding 1")
rejected("padding_tuple", lambda: K.conv2d(x4, w4, padding=(1,)), "conv2d")
wff = torch.randn(32, 8, 4, 4, device=dev); xff = torch.randn(2, 32, 4, 4, device=dev)
rejected("bias_fullfield", lambda: K.conv2d(xff, wff, torch.randn(32, device=dev), groups=4, enable_padding=False), "conv2d", "bias")
rejected("cin_not_divisible_by_groups", lambda: K.conv2d(torch.randn(2, 30, 4, 4, device=dev), wff, groups=4, enable_padding=False), "conv2d", "(2, 30, 4, 4)", "groups 4")
rejected("groups2_pointwise", lambda: K.conv2d(x4, torch.randn(1024, 256, 1, 1, device=dev), groups=2), "conv2d", "groups 2")
rejected("groups2_pointwise_hw1", lambda: K.conv2d(torch.randn(64, 512, 1, 1, device=dev), torch.randn(1024, 256, 1, 1, device=dev), groups=2, enable_padding=True), "conv2d", "groups 2")
rejected("bf16_x", lambda: K.conv2d(x4.to(torch.bfloat16), w4.to(torch.bfloat16)), "x", "fp32")
rejected("noncontig_x", lambda: K.conv2d(torch.randn(512, 64, 4, 4, device=dev).transpose(0, 1), w4), "x", "contiguous")
rejected("channels_last_x", lambda: K.conv2d(x4.contiguous(memory_format=torch.channels_last), w4), "x", "contiguous")
rejected("cpu_w", lambda: K.conv2d(x4, w4.cpu()), "w", "CUDA")
rejected("bias_length", lambda: K.conv2d(x4, w4, b4[:-1]), "conv2d")
rejected("bias_bf16", lambda: K.conv2d(x4, w4, b4.to(torch.bfloat16)), "bias", "fp32")
rejected("bias_noncontig", lambda: K.conv2d(x4, w4, torch.randn(2048, device=dev)[::2]), "bias", "contiguous")
rejected("colmajor_w", lambda: K.conv2d(x4, w4.view(1024, 512).t().contiguous().t().view(1024, 512, 1, 1)), "w", "row-major")
rejected("w_3x3", lambda: K.conv2d(x4, torch.randn(1024, 512, 3, 3, device=dev)), "conv2d")
rejected("w_4x4_padded_layer", lambda: K.conv2d(x4, torch.randn(1024, 512, 4, 4, device=dev), enable_padding=True), "conv2d", "enable_padding True")
rejected("w_2d", lambda: K.conv2d(x4, w4.view(1024, 512)), "conv2d", "(1024, 512)")
rejected("x_cpu", lambda: K.conv2d(x4.cpu(), w4), "x", "CUDA")
rejected("x_3d", lambda: K.conv2d(x4[0], w4), "conv2d", "(512, 4, 4)")
rejected("t_padding", lambda: K.conv_transpose2d(v4, w4, padding=1), "conv_transpose2d", "padding 1")
rejected("t_groups", lambda: K.conv_transpose2d(v4, torch.randn(1024, 256, 1, 1, device=dev), groups=2), "conv_transpose2d")
rejected("t_wrong_channels", lambda: K.conv_transpose2d(x4, w4), "conv_transpose2d", "(64, 512, 4, 4)")
rejected("t_bf16_v", lambda: K.conv_transpose2d(v4.to(torch.bfloat16), w4), "v", "fp32")
rejected("t_noncontig_v", lambda: K.conv_transpose2d(v4.contiguous(memory_format=torch.channels_last), w4), "v", "contiguous")
rejected("t_bias_kw", lambda: K.conv_transpose2d(v4, w4, bias=b4), exc_type=TypeError)        # no bias parameter exists
rejected("t_stride_kw", lambda: K.conv2d(x4, w4, stride=2), exc_type=TypeError)                  # no stride parameter exists
gate("R.spies_restored", all(getattr(torch, n) is ORIG[n] for n in GemmSpy.NAMES), "torch.mm / addmm / bmm restored")
gate("R.valid_after_rejections", within(rel_l2(K.conv2d(x4, w4, b4), F.conv2d(x4.double(), w4.double(), b4.double())), TOL),
     "a valid call after the rejections still runs the SGEMM")
gate("R.predicates_no_pixel_cap", PW.pointwise_admissible((8, 512, 5, 13), (1024, 512, 1, 1), 1, 0, None) and PW.pointwise_admissible((64, 512, 1, 1), (1024, 512, 1, 1), 1, 0, None)
     and PW.pointwise_admissible((2, 64, 32, 32), (64, 64, 1, 1), 1, 0, True, transpose=False) and not PW.pointwise_admissible((2, 64, 0, 4), (64, 64, 1, 1), 1, 0, None)
     and not PW.pointwise_admissible((2, 64, 4, 4), (64, 64, 1, 1), 2, 0, None) and not PW.pointwise_admissible((2, 64, 4, 4), (64, 64, 1, 1), 1, 1, None)
     and not hasattr(PW, "POINTWISE_MAX_PIXELS"),
     "65 / 1 / 1024 pixels admissible; a zero extent, groups 2, padding 1 not; no POINTWISE_MAX_PIXELS constant")
gate("model modules absent", not blocked_imported(), str(blocked_imported()))
G.route("device", torch.cuda.get_device_name(0))
sys.exit(G.finish())
