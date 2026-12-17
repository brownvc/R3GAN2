#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Gates for the full-field grouped-convolution GEMM route of api.conv2d / api.conv_transpose2d (ops/pointwise_gemm:
the D head's basis and its explicit-VJP transpose; GENERAL rules -- w [O, C/g, P, Q] covering x, C and O
divisible by g, padding 0, no bias, any pixel count; the transpose for any kernel size), model-free: every "layer" below is
composed from the API (api.effective_weight / pointwise_effective -> api.conv2d / conv_transpose2d, the ratio-1
resampler) and the independent reference (tests/reference/ffn_reference: sign-bit leaky ReLU and its
slope), never from the model classes (BLOCKED in this process).  CUDA, fp32, TF32 off (the trainer's
setting).  Tolerances are fp32-reassociation level: the GEMM is the same fp32 math as the convolution in another
summation order, so bitwise equality with cuDNN is not expected; equality with the fp64 reference must be as good as
cuDNN's (dominance).  The "native arm" is torch's F.conv2d / F.conv_transpose2d on the same operands (a test
reference only: the package has no such route).

  G1 forward   api.conv2d(enable_padding=False) vs the native arm and vs fp64: the production basis (512 x 3072 x
               4x4, G 96) + pathological shapes (groups 1, Cin/G != Cout/G, non-square, batch 1, odd batch, a 1x1
               kernel on a 1x1 input) + GENERATED cells (pixel counts 1, 16, 64, 100, 1024; widths C, O seeded from
               {64, 200, 1536, 3072}; groups in {1, 4, 96} with C, O divisible by g; examples, not the definition);
               shape / dtype; the route observed (exactly one torch.bmm); replays.
  G2 autograd  a weight-normalized full-field convolution built from the API (api.effective_weight, centered ->
               api.conv2d): y / dx / d(raw parameter) vs the native arm on the same effective weight and vs fp64
               (dominance); the basis view [N, C].
  G3 VJP       api.conv_transpose2d (v [N, Cout, 1, 1]) vs autograd of the forward, vs F.conv_transpose2d, vs fp64
               (dominance); the route observed; the R1-style weight gradient THROUGH the explicit VJP.  Then the
               whole discriminator head (resampler -> biased 1x1 -> lrelu -> basis -> lrelu -> linear) built from
               the API at the production widths (1536 -> 3072, G 96): its explicit VJP (api.conv_transpose2d
               transposes, slopes read from the head's own activations) vs autograd.grad of its forward, on the API
               arm and on the native arm, and the two arms against each other (y3, VJP, the R1 basis gradient).
  G4 rejections, nothing launched (a spy on torch.mm / addmm / bmm counts 0): a padded 3x3, a kernel smaller than
               the input with enable_padding=False, a padded kernel == input, a 2-D weight, a channel mismatch, a
               padded 1x1 layer on a 1x1 input, a bias with the full-field route, a bf16 x, a strided x, a
               channels_last x, a non-contiguous w, a CPU w, Cout % G != 0, Cin % G != 0, groups 0, a grouped 1x1 on
               a multi-pixel field (no route), a transpose with a non-contiguous v, a transpose with the wrong
               channel count, a transpose with a bf16 w; the predicates on the same cases.  A 1x1 transpose on a 1x1
               cotangent with groups 1 is now the pointwise transpose (one mm) and a grouped one the full-field
               transpose (one bmm): both are checked as served.
  G5 replay    same inputs twice -> bitwise.
  G6 production combination: the fused effective weight (api.effective_weight) vs the reference chain
               (ffn_reference.effective_weight_ref) feeding the GEMM: y / dx / dparam under both vs the native arm
               and against each other (association class); the head under the reference-chain weights.
Usage: python test_fullfield_gemm.py            (exit 1 on any failed gate)
"""
import os, sys, math
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker, blocked_imported   # noqa: E402
install_blocker()
from _gates import Gates, within                                           # noqa: E402
import numpy as np                                                         # noqa: E402
import torch                                                               # noqa: E402
import torch.nn.functional as F                                            # noqa: E402
from R3GAN2.kernels import api as K                                         # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation                      # noqa: E402
from R3GAN2.kernels.ops import pointwise_gemm as PW                         # noqa: E402
from R3GAN2.kernels.ops.resample import api as RS                           # noqa: E402
from ffn_fixture import activation_gain                                    # noqa: E402  (puts tests/reference on sys.path)
import ffn_reference as R                                                  # noqa: E402  (the independent reference mathematics)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False   # as training_loop.py
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
if hasattr(torch.backends.cuda.matmul, "fp32_precision"):                  # the core's precision policy (contract.check_precision)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
if hasattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision"):
    torch.backends.cudnn.conv.fp32_precision = "ieee"
dev = torch.device("cuda", torch.cuda.current_device())
torch.manual_seed(0)
G = Gates("test_fullfield_gemm", tag="ffg", verbose=True)


def _shared_readiness(device):
    """The core's readiness for the shared ops (head GEMMs, effective weights, resamplers): every api entry requires
    a successful api.preflight on the device; the evaluator's shared-op readiness suffices here
    (no fused-block build).  The fallback covers a core whose preflight takes the device only."""
    try:
        return K.preflight(device, (), training=False)
    except TypeError:
        return K.preflight(device)


_shared_readiness(dev)
TOL = 2e-5          # fp32 reassociation (max |a-b| / max |ref|); K up to 512 terms, |x|,|w| ~ 1
ULP8 = 8 * 2 ** -23  # dominance floor: both arms sit at 1-3 ulp of the max, and which one lands lower
                     # depends on the reference backend's blocking (cuDNN algo); a ratio test needs an
                     # absolute floor of a few ulps to be a property of the code.
ALPHA = 0.2
AGAIN = activation_gain(ALPHA)      # the leaky-ReLU gain the head's activation carries


def gate(name, ok, detail=""):
    return G.gate(name, ok, detail)


def rel(a, b):
    b = b.double()
    return ((a.double() - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


class GemmSpy:
    """Counts the calls of torch.mm / torch.addmm / torch.bmm for the duration (the routes call them through the
    torch module; a request refused before the GEMM counts nothing)."""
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


ORIG = {n: getattr(torch, n) for n in GemmSpy.NAMES}


def eff_fused(W, centered, scale):
    """api.effective_weight: the fused normweight kernel."""
    return K.effective_weight(W, centered=centered, scale=scale)


def eff_ref(W, centered, scale):
    """The independent plain-torch fp32 chain (tests/reference)."""
    return R.effective_weight_ref(W, centered, scale)


def lowpass4():
    """The application's CreateLowpassKernel([1, 2, 1]): numpy convolve / outer product, fp32."""
    row = np.convolve(np.asarray([1, 2, 1], dtype=np.float64), [1, 1]).reshape(1, -1)
    k = torch.tensor(row.T @ row, dtype=torch.float32)
    return (k / k.sum()).to(dev)


SHAPES = [  # (N, Cin, Cout, G, H, W)
    (512, 3072, 3072, 96, 4, 4),     # production D head basis (ImageNet-3x, batch 512)
    (7, 24, 40, 4, 3, 5),            # Cin/G=6 != Cout/G=10, non-square kernel, odd batch
    (1, 16, 16, 1, 4, 4),            # groups=1, batch 1
    (5, 8, 24, 8, 2, 2),             # depthwise-like: Cin/G=1, Cout/G=3
    (3, 64, 32, 2, 1, 1),            # grouped 1x1 kernel on a 1x1 input (groups 2: the full-field route, not the pointwise one)
]
# generated cells: pixel counts 1, 16, 64, 100, 1024 x seeded widths from {64, 200, 1536, 3072} x groups {1, 4, 96}
# with C, O divisible by g; sizes bounded (x and w at <= 2^23 elements)
import random                                                              # noqa: E402
SEED = int(os.environ.get("R3GAN2_FFG_SEED", "20260918"))
_rng = random.Random(SEED)
_WIDTHS = (64, 200, 1536, 3072)
for (H, W) in ((1, 1), (4, 4), (8, 8), (10, 10), (32, 32)):
    for Gr in (1, 4, 96):
        pool = [c for c in _WIDTHS if c % Gr == 0]
        Cin, Cout = _rng.choice(pool), _rng.choice(pool)
        k = (Cin // Gr) * H * W
        if Cout * k > (1 << 23):
            Cin = min(pool); k = (Cin // Gr) * H * W
            Cout = min(pool)
        if Cout * k > (1 << 23):
            continue
        N_ = max(1, min(64, (1 << 23) // (Cin * H * W)))
        SHAPES.append((N_, Cin, Cout, Gr, H, W))

# Long reductions exercise fp32 split-K, including a tail and its backward.
# The first cell exposed a failure even after transposing the unsplit GEMM.
PRECISION_SHAPES = [(42, 3072, 3072, 96, 8, 8), (7, 24, 40, 4, 17, 19), (4, 32, 48, 4, 1, 65),
                    (3, 4, 8, 4, 1, 511), (3, 4, 8, 4, 1, 512), (3, 4, 8, 4, 1, 513)]
SHAPES.extend(PRECISION_SHAPES)

print(f"device {torch.cuda.get_device_name(0)}  torch {torch.__version__}  model modules blocked: {not blocked_imported()}  seed {SEED}")
G.route("shapes", [f"N{n} {ci}->{co} G{g} {h}x{w}" for (n, ci, co, g, h, w) in SHAPES])
print("G1 forward")
for (N, Cin, Cout, Gr, H, W) in SHAPES:
    x = torch.randn(N, Cin, H, W, device=dev)
    w = torch.randn(Cout, Cin // Gr, H, W, device=dev) / math.sqrt(Cin // Gr * H * W)
    pointwise_first = (H, W) == (1, 1) and Gr == 1             # a 1x1 kernel on a 1x1 field with groups 1: the pointwise SGEMM is designated
    gate(f"G1.pred {N}x{Cin}x{H}x{W} G{Gr}", PW.fullfield_admissible(x.shape, w.shape, Gr, 0, False) and PW.fullfield_admissible(x.shape, w.shape, Gr, (0,), False, transpose=False)
         and not PW.fullfield_admissible(x.shape, w.shape, Gr, 0, True)
         and PW.fullfield_admissible(x.shape, w.shape, Gr, 0, False, transpose=True) == ((H, W) == (1, 1) and Cin == Cout)
         and PW.pointwise_admissible(x.shape, w.shape, Gr, 0, None) == pointwise_first,
         "fullfield_admissible forward True / enable_padding False; the transpose reading iff x is [N, Cout, 1, 1]; pointwise iff a 1x1 on a 1x1 field with groups 1")
    with GemmSpy() as sp:
        y_g = K.conv2d(x, w, groups=Gr, enable_padding=False)
    gate("G1.route", sp.calls == ({"mm": 1, "addmm": 0, "bmm": 0} if pointwise_first else {"mm": 0, "addmm": 0, "bmm": 1}),
         f"GEMM calls {sp.calls} (one {'mm (pointwise)' if pointwise_first else 'bmm'} expected)")
    y_c = F.conv2d(x, w, groups=Gr)
    y_r = F.conv2d(x.double(), w.double(), groups=Gr)
    e_g, e_c = rel(y_g, y_r), rel(y_c, y_r)
    gate("G1.shape/dtype", tuple(y_g.shape) == (N, Cout, 1, 1) and y_g.dtype == x.dtype and y_g.is_contiguous(), f"{tuple(y_g.shape)} {y_g.dtype}")
    gate("G1.vs_native", within(rel(y_g, y_c), TOL), f"rel {rel(y_g, y_c):.2e}")
    gate("G1.vs_fp64 dominance", within(e_g, 2 * e_c + ULP8), f"gemm {e_g:.2e} conv {e_c:.2e}")
    gate("G1.replay", torch.equal(K.conv2d(x, w, groups=Gr, enable_padding=False), y_g))

print("G2 autograd through a weight-normalized full-field convolution built from the API (centered)")
for (N, Cin, Cout, Gr, H, W) in SHAPES[:3] + PRECISION_SHAPES:
    x = torch.randn(N, Cin, H, W, device=dev)
    gy = torch.randn(N, Cout, 1, 1, device=dev)
    Wraw = torch.randn(Cout, Cin // Gr, H, W, device=dev).requires_grad_(True)       # the raw parameter
    kk = Wraw[0].numel()
    res = {}
    for native in (False, True):
        xr = x.clone().requires_grad_(True)
        Wraw.grad = None
        w_eff = eff_fused(Wraw, True, 1.0 / math.sqrt(kk))
        y = F.conv2d(xr, w_eff, groups=Gr) if native else K.conv2d(xr, w_eff, groups=Gr, enable_padding=False)
        y.backward(gy)
        res[native] = (y.detach(), xr.grad.detach().clone(), Wraw.grad.detach().clone())
    # fp64 reference: the SAME fp32-evaluated effective weight (the normalization is fp32 by contract), fp64
    # convolution for y / dx / d(effective weight), and the parameter gradient obtained by pushing the fp64 weight
    # gradient through the fp32 normalization Jacobian both arms share.
    w_eff = eff_fused(Wraw, True, 1.0 / math.sqrt(kk))
    x64 = x.double().requires_grad_(True); w64 = w_eff.detach().double().requires_grad_(True)
    y64 = F.conv2d(x64, w64, groups=Gr); y64.backward(gy.double())
    dparam64, = torch.autograd.grad(w_eff, Wraw, grad_outputs=w64.grad.float())
    ref = (y64.detach(), x64.grad, dparam64)
    for i, nm in enumerate(("y", "dx", "dparam")):
        e_api, e_nat = rel(res[False][i], ref[i]), rel(res[True][i], ref[i])
        gate(f"G2.{nm} {N}x{Cin}x{H}x{W} G{Gr} api-vs-native", within(rel(res[False][i], res[True][i]), TOL), f"rel {rel(res[False][i], res[True][i]):.2e}")
        gate(f"G2.{nm} vs_fp64 dominance", within(e_api, 2 * e_nat + ULP8), f"api {e_api:.2e} native {e_nat:.2e}")
# the basis wrapper (view to [N, C])
Wb = torch.randn(3072, 32, 4, 4, device=dev)
wb = eff_fused(Wb, True, 1.0 / math.sqrt(512))
x = torch.randn(64, 3072, 4, 4, device=dev)
y_api = K.conv2d(x, wb, groups=96, enable_padding=False).view(x.shape[0], -1)
y_nat = F.conv2d(x, wb, groups=96).view(x.shape[0], -1)
gate("G2.basis view [N, C] api-vs-native", tuple(y_api.shape) == (64, 3072) and within(rel(y_api, y_nat), TOL), f"rel {rel(y_api, y_nat):.2e}")

print("G3 explicit VJP")
for (N, Cin, Cout, Gr, H, W) in dict.fromkeys(SHAPES[:5] + SHAPES[5::3] + PRECISION_SHAPES):
    x = torch.randn(N, Cin, H, W, device=dev, requires_grad=True)
    w = torch.randn(Cout, Cin // Gr, H, W, device=dev, requires_grad=True)
    v = torch.randn(N, Cout, 1, 1, device=dev)
    y = K.conv2d(x, w, groups=Gr, enable_padding=False)
    dx_auto, dw_auto = torch.autograd.grad(y, (x, w), v)
    with GemmSpy() as sp:
        dx_exp = K.conv_transpose2d(v, w, groups=Gr)
    dx_ct = F.conv_transpose2d(v, w, groups=Gr)
    dx_64 = F.conv_transpose2d(v.double(), w.double(), groups=Gr)
    pointwise_first = (H, W) == (1, 1) and Gr == 1             # a 1x1 on a 1x1 field with groups 1: the pointwise transpose (one mm)
    gate(f"G3.inputVJP shape {N}x{Cin}x{H}x{W} G{Gr}", tuple(dx_exp.shape) == (N, Cin, H, W) and dx_exp.is_contiguous())
    gate("G3.route", sp.calls == ({"mm": 1, "addmm": 0, "bmm": 0} if pointwise_first else {"mm": 0, "addmm": 0, "bmm": 1}),
         f"GEMM calls {sp.calls} (one {'mm (pointwise transpose)' if pointwise_first else 'bmm'} expected)")
    gate("G3.inputVJP vs autograd", within(rel(dx_exp, dx_auto), TOL), f"rel {rel(dx_exp, dx_auto):.2e} bitwise={torch.equal(dx_exp, dx_auto)}")
    gate("G3.inputVJP vs conv_transpose2d", within(rel(dx_exp, dx_ct), TOL), f"rel {rel(dx_exp, dx_ct):.2e}")
    gate("G3.inputVJP vs fp64 dominance", within(rel(dx_exp, dx_64), 2 * rel(dx_ct, dx_64) + ULP8), f"gemm {rel(dx_exp, dx_64):.2e} ct {rel(dx_ct, dx_64):.2e}")
    gate("G3.pred", PW.fullfield_admissible(v.shape, w.shape, Gr, 0, False, transpose=True) and PW.fullfield_admissible(v.shape, w.shape, Gr, 0, False)
         and (PW.fullfield_admissible(v.shape, w.shape, Gr, 0, False, transpose=False) == ((H, W) == (1, 1) and Cin == Cout)),
         "fullfield_admissible: the transpose reading holds for every kernel size (the transpose of the GEMM that ran)")
    # weight gradient THROUGH the explicit input VJP (R1-style second use of w): d/dw <dx_exp, u>
    u = torch.randn_like(dx_exp)
    dw_via_exp, = torch.autograd.grad((dx_exp * u).sum(), w)
    dw_via_ct, = torch.autograd.grad((F.conv_transpose2d(v, w, groups=Gr) * u).sum(), w)
    # fp64 reference for the weight grad through the VJP: dW[g,o,k] = sum_n v[n,g,o] u[n,g,k]
    dw_ref = torch.einsum('ngo,ngk->gok', v.double().reshape(N, Gr, Cout // Gr), u.double().reshape(N, Gr, -1)).reshape(w.shape)
    gate("G3.dW-through-VJP vs conv_transpose path", within(rel(dw_via_exp, dw_via_ct), TOL), f"rel {rel(dw_via_exp, dw_via_ct):.2e}")
    gate("G3.dW-through-VJP vs fp64 dominance", within(rel(dw_via_exp, dw_ref), 2 * rel(dw_via_ct, dw_ref) + ULP8), f"gemm {rel(dw_via_exp, dw_ref):.2e} ct {rel(dw_via_ct, dw_ref):.2e}")


# ---- the discriminator head built from the API at the production widths: x_cl [N, 1536, 8, 8] -> resampler(gain,
# 8->4) -> NCHW -> biased 1x1 (centered) -> lrelu -> basis 4x4 grouped full-field (centered) -> lrelu -> linear
NH, CIN_H, HID_H, GH = 16, 1536, 3072, 96
K4 = lowpass4()


def head_raw(seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    W1 = torch.randn(HID_H, CIN_H + 1, 1, 1, generator=g, device=dev).requires_grad_(True)      # biased 1x1 (bias = last column)
    W2 = torch.randn(HID_H, HID_H // GH, 4, 4, generator=g, device=dev).requires_grad_(True)  # the basis
    W3 = torch.randn(1, HID_H, generator=g, device=dev).requires_grad_(True)                  # the linear layer (2-D weight)
    return W1, W2, W3


def head_effective(W1, W2, W3, eff):
    if eff is eff_fused:
        w1, b1 = K.pointwise_effective(W1, centered=True, gain=1.0)          # w1 = f[:, :-1]: the sliced weight
    else:
        w1, b1, _ = R.split_pointwise(eff_ref(W1, True, 1.0 / math.sqrt(W1[0].numel())), 1.0, False)
    w2 = eff(W2, True, 1.0 / math.sqrt(W2[0].numel()))
    w3 = eff(W3, True, 1.0 / math.sqrt(W3[0].numel()))
    return w1, b1, w2, w3


def head_forward_with_cache(x_cl, gain, w1, b1, w2, w3, native):
    r = RS.resample(x_cl, K4, gain, 1, False).contiguous()                       # channels_last 8x8 -> NCHW 4x4 (ratio 1)
    y1 = F.conv2d(r, w1, b1) if native else K.conv2d(r, w1, b1.contiguous())      # the pointwise route (H*W = 16; the bias as pointwise_effective delivers it)
    a1 = AGAIN * R.lrelu(y1, ALPHA)
    y2 = (F.conv2d(a1, w2, groups=GH) if native else K.conv2d(a1, w2, groups=GH, enable_padding=False)).view(x_cl.shape[0], -1)
    a2 = AGAIN * R.lrelu(y2, ALPHA)
    y3 = a2 @ w3.t()
    return y3, dict(x_shape=tuple(x_cl.shape), gain=gain, y1=y1, y2=y2)


def head_explicit_vjp(v, cache, w1, w2, w3, native):
    v = v @ w3
    v = v * AGAIN
    v = torch.where(torch.signbit(cache["y2"]), v * ALPHA, v)
    v = v.view(v.shape[0], w2.shape[0], 1, 1)
    v = F.conv_transpose2d(v, w2, groups=GH) if native else K.conv_transpose2d(v, w2, groups=GH)     # the full-field transpose
    v = v * AGAIN
    v = torch.where(torch.signbit(cache["y1"]), v * ALPHA, v)
    v = F.conv_transpose2d(v, w1) if native else K.conv_transpose2d(v, w1)                             # the pointwise transpose
    v = v.contiguous(memory_format=torch.channels_last)
    return RS.explicit_vjp(v, K4, cache["x_shape"], cache["gain"], 1, False)


def run_head(eff, seed, tagp):
    """The head under `eff` weights: explicit VJP vs autograd on the API arm and on the native arm, the two arms
    against each other (y3, VJP, the R1 basis gradient)."""
    W1, W2, W3 = head_raw(seed)
    gsrc = torch.Generator(device=dev).manual_seed(seed + 100)     # the same inputs for every arm of the head
    xh = torch.randn(NH, CIN_H, 8, 8, generator=gsrc, device=dev).contiguous(memory_format=torch.channels_last)
    vh = torch.randn(NH, 1, generator=gsrc, device=dev)
    gain = torch.rsqrt(torch.rand(CIN_H, generator=gsrc, device=dev) + 0.5).contiguous()      # per-channel head gain, as the trunk supplies it
    out = {}
    for native in (False, True):
        w1, b1, w2, w3 = head_effective(W1, W2, W3, eff)
        xr = xh.clone().requires_grad_(True)
        y3, cache = head_forward_with_cache(xr, gain, w1, b1, w2, w3, native)
        g_auto, = torch.autograd.grad(y3, xr, vh, retain_graph=True)
        g_exp = head_explicit_vjp(vh, cache, w1, w2, w3, native)
        r1 = (g_exp.float() ** 2).sum()
        dW_r1, = torch.autograd.grad(r1, W2)
        out[native] = (y3.detach(), g_auto.detach(), g_exp.detach(), dW_r1.detach())
        gate(f"{tagp}.head explicit_vjp vs autograd {'native' if native else 'api'}", within(rel(g_exp, g_auto), TOL), f"rel {rel(g_exp, g_auto):.2e}")
    gate(f"{tagp}.head y3 api-vs-native", within(rel(out[False][0], out[True][0]), TOL), f"rel {rel(out[False][0], out[True][0]):.2e}")
    gate(f"{tagp}.head explicit_vjp api-vs-native", within(rel(out[False][2], out[True][2]), TOL), f"rel {rel(out[False][2], out[True][2]):.2e}")
    gate(f"{tagp}.head R1 dW(basis) api-vs-native", within(rel(out[False][3], out[True][3]), TOL), f"rel {rel(out[False][3], out[True][3]):.2e}")
    return out


head_fused = run_head(eff_fused, 11, "G3")

print("G4 rejections (nothing launched)")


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
    gate(f"G4.{name}.raises", isinstance(ex, exc_type) and all(wd in msg for wd in words),
         f"{type(ex).__name__ if ex is not None else 'nothing raised'}: {msg[:150]!r} (expected {exc_type.__name__} naming {words})")
    gate(f"G4.{name}.gemms", sp.total == 0, f"GEMM calls {sp.calls} (0 expected)")


x8 = torch.randn(2, 32, 8, 8, device=dev)
w33 = eff_fused(torch.randn(32, 8, 3, 3, device=dev), True, 1.0 / math.sqrt(72))        # padded 3x3 layer
rejected("padded_3x3", lambda: K.conv2d(x8, w33, padding=(1,), groups=4, enable_padding=True), "conv2d", "(32, 8, 3, 3)")
w44 = eff_fused(torch.randn(32, 8, 4, 4, device=dev), True, 1.0 / math.sqrt(128))       # 4x4 kernel, 8x8 input
rejected("kernel_smaller_than_input", lambda: K.conv2d(x8, w44, groups=4, enable_padding=False), "conv2d", "(2, 32, 8, 8)")
w88 = eff_fused(torch.randn(32, 8, 8, 8, device=dev), True, 1.0 / math.sqrt(512))       # full-field weight
rejected("padded_kernel_eq_input", lambda: K.conv2d(x8, w88, padding=(4,), groups=4, enable_padding=False), "conv2d", "padding")
rejected("2d_weight", lambda: K.conv2d(torch.randn(2, 32, device=dev), torch.randn(16, 32, device=dev)), "conv2d", "(16, 32)")
rejected("channel_mismatch", lambda: K.conv2d(x8, torch.randn(32, 4, 8, 8, device=dev), groups=4, enable_padding=False), "conv2d", "(32, 4, 8, 8)")
w11 = eff_fused(torch.randn(8, 16, 1, 1, device=dev), False, 1.0 / 4.0)                   # a 1x1 layer on a 1x1 field
x1 = torch.randn(2, 16, 1, 1, device=dev)
with GemmSpy() as sp11:                                                                   # no pixel cap -> the pointwise SGEMM
    y11 = K.conv2d(x1, w11, padding=(0,), enable_padding=True)
ref11 = torch.nn.functional.conv2d(x1.double(), w11.double()).float()
G.gate("G4.1x1_on_1x1_field.pointwise", tuple(y11.shape) == (2, 8, 1, 1) and sp11.calls.get("mm", 0) + sp11.calls.get("addmm", 0) == 1
       and sp11.calls.get("bmm", 0) == 0 and within(rel(y11, ref11), TOL), f"GEMM calls {sp11.calls} rel {rel(y11, ref11):.2e}")
rejected("bias_fullfield", lambda: K.conv2d(x8, w88, torch.randn(32, device=dev), groups=4, enable_padding=False), "conv2d", "bias")
rejected("bf16_x", lambda: K.conv2d(x8.to(torch.bfloat16), w88.to(torch.bfloat16), groups=4, enable_padding=False), "x", "fp32")
rejected("strided_x", lambda: K.conv2d(torch.randn(2, 32, 8, 16, device=dev)[:, :, :, ::2], w88, groups=4, enable_padding=False), "x", "contiguous")
rejected("channels_last_x", lambda: K.conv2d(x8.contiguous(memory_format=torch.channels_last), w88, groups=4, enable_padding=False), "x", "contiguous")
rejected("noncontig_w", lambda: K.conv2d(x8, w88.permute(1, 0, 2, 3).contiguous().permute(1, 0, 2, 3), groups=4, enable_padding=False), "w", "contiguous")
rejected("cpu_w", lambda: K.conv2d(x8, w88.cpu(), groups=4, enable_padding=False), "w", "CUDA")
rejected("cout_mod_groups", lambda: K.conv2d(x8, torch.randn(30, 8, 8, 8, device=dev), groups=4, enable_padding=False), "conv2d", "(30, 8, 8, 8)")
rejected("cin_mod_groups", lambda: K.conv2d(torch.randn(2, 30, 8, 8, device=dev), w88, groups=4, enable_padding=False), "conv2d", "(2, 30, 8, 8)", "groups 4")
rejected("groups_zero", lambda: K.conv2d(x8, w88, groups=0, enable_padding=False), "conv2d", "groups 0")
rejected("grouped_1x1_multipixel", lambda: K.conv2d(torch.randn(2, 32, 4, 4, device=dev), torch.randn(32, 8, 1, 1, device=dev), groups=4, enable_padding=False), "conv2d", "groups 4")
rejected("t_grouped_1x1_multipixel", lambda: K.conv_transpose2d(torch.randn(2, 32, 4, 4, device=dev), torch.randn(32, 8, 1, 1, device=dev), groups=4), "conv_transpose2d", "groups 4")
vt = torch.randn(2, 32, 1, 1, device=dev)
# a 1x1 transpose on a 1x1 cotangent is SERVED: groups 1 by the pointwise transpose, groups > 1 by the full-field transpose
with GemmSpy() as sp:
    t11 = K.conv_transpose2d(torch.randn(2, 8, 1, 1, device=dev), w11)
gate("G4.t_1x1_on_1x1_pointwise_served", sp.calls == {"mm": 1, "addmm": 0, "bmm": 0} and tuple(t11.shape) == (2, 16, 1, 1), f"GEMM calls {sp.calls} shape {tuple(t11.shape)}")
w11g = torch.randn(32, 8, 1, 1, device=dev); v11g = torch.randn(3, 32, 1, 1, device=dev)
with GemmSpy() as sp:
    t11g = K.conv_transpose2d(v11g, w11g, groups=4)
gate("G4.t_grouped_1x1_on_1x1_fullfield_served", sp.calls == {"mm": 0, "addmm": 0, "bmm": 1} and tuple(t11g.shape) == (3, 32, 1, 1)
     and within(rel(t11g, F.conv_transpose2d(v11g.double(), w11g.double(), groups=4)), TOL), f"GEMM calls {sp.calls} shape {tuple(t11g.shape)}")
rejected("t_noncontig_v", lambda: K.conv_transpose2d(torch.randn(2, 32, 1, 2, device=dev)[..., :1], w88, groups=4), "v", "contiguous")
rejected("t_wrong_channels", lambda: K.conv_transpose2d(torch.randn(2, 16, 1, 1, device=dev), w88, groups=4), "conv_transpose2d", "(2, 16, 1, 1)")
rejected("t_bf16_w", lambda: K.conv_transpose2d(vt, w88.to(torch.bfloat16), groups=4), "w", "fp32")
rejected("t_padded", lambda: K.conv_transpose2d(vt, w88, padding=1, groups=4), "conv_transpose2d", "padding 1")
rejected("t_cout_mod_groups", lambda: K.conv_transpose2d(torch.randn(2, 30, 1, 1, device=dev), torch.randn(30, 8, 8, 8, device=dev), groups=4), "conv_transpose2d")
gate("G4.predicates", not PW.fullfield_admissible((2, 32), (16, 32), 1, 0, False) and not PW.fullfield_admissible((2, 32, 8, 8), (32, 4, 8, 8), 4, 0, False)
     and not PW.fullfield_admissible((2, 32, 8, 8), (32, 8, 8, 8), 4, (4,), False) and not PW.fullfield_admissible((2, 32, 8, 8), (32, 8, 8, 8), 4, 0, True)
     and PW.fullfield_admissible((2, 32, 8, 8), (32, 8, 8, 8), 4, 0, False) and PW.fullfield_admissible((2, 32, 1, 1), (32, 8, 8, 8), 4, 0, False)
     and PW.fullfield_admissible((2, 8, 1, 1), (8, 16, 1, 1), 1, 0, False, transpose=True) and not PW.fullfield_admissible((2, 32, 8, 8), (30, 8, 8, 8), 4, 0, False)
     and not PW.fullfield_admissible((2, 30, 8, 8), (32, 8, 8, 8), 4, 0, False) and not PW.fullfield_admissible((2, 30, 8, 8), (32, 7, 8, 8), 4, 0, False)
     and PW.fullfield_admissible((5, 200, 10, 10), (64, 50, 10, 10), 4, 0, False) and PW.fullfield_admissible((5, 3072, 1, 1), (3072, 16, 32, 32), 96, 0, False, transpose=True)
     and not PW.fullfield_admissible((2, 32, 4, 4), (32, 8, 1, 1), 4, 0, False),
     "fullfield_admissible: 2-D / channel mismatch / padded / enable_padding True / Cout % G / Cin % G / grouped 1x1 on a field rejected; forward and transpose readings (any kernel) accepted")
gate("G4.spies_restored", all(getattr(torch, n) is ORIG[n] for n in GemmSpy.NAMES), "torch.mm / addmm / bmm restored")

print("G5 replay")
x = torch.randn(512, 3072, 4, 4, device=dev); w = torch.randn(3072, 32, 4, 4, device=dev)
gate("G5.forward bitwise replay", torch.equal(K.conv2d(x, w, groups=96, enable_padding=False), K.conv2d(x, w, groups=96, enable_padding=False)))
v = torch.randn(512, 3072, 1, 1, device=dev)
gate("G5.inputVJP bitwise replay", torch.equal(K.conv_transpose2d(v, w, groups=96), K.conv_transpose2d(v, w, groups=96)))

print("G6 production combination: the fused effective weight (api.effective_weight) vs the reference chain feeding the GEMM")
from R3GAN2.kernels.ops.normweight import effective_weight as fused_one   # noqa: E402
Wraw = torch.randn(3072, 32, 4, 4, device=dev).requires_grad_(True)
x = torch.randn(512, 3072, 4, 4, device=dev); gy = torch.randn(512, 3072, 1, 1, device=dev)
res = {}
for arm, eff in (("fused", eff_fused), ("reference", eff_ref)):
    for native in (False, True):
        xr = x.clone().requires_grad_(True); Wraw.grad = None
        w_eff = eff(Wraw, True, 1.0 / math.sqrt(512))
        if not native:
            w_kernel = fused_one(Wraw.detach(), True, 1.0 / math.sqrt(512), torch.float32)     # the kernel op itself
            if arm == "fused":
                gate("G6.fused weights == the normweight kernel bitwise", torch.equal(w_eff.detach(), w_kernel))
            else:
                gate("G6.reference-chain weights: another association of the same formula",
                     not torch.equal(w_eff.detach(), w_kernel) and within(rel(w_eff, w_kernel), 1e-5), f"rel {rel(w_eff, w_kernel):.2e}")
        y = F.conv2d(xr, w_eff, groups=96) if native else K.conv2d(xr, w_eff, groups=96, enable_padding=False)
        y.backward(gy)
        res[(arm, native)] = (y.detach(), xr.grad.detach().clone(), Wraw.grad.detach().clone())
for i, nm in enumerate(("y", "dx", "dparam")):
    e_f = rel(res[("fused", False)][i], res[("fused", True)][i])            # fused weights: GEMM vs native conv
    e_r = rel(res[("reference", False)][i], res[("reference", True)][i])    # reference-chain weights: GEMM vs native conv
    gate(f"G6.{nm} fused-weight GEMM-vs-native", within(e_f, TOL), f"rel {e_f:.2e}")
    gate(f"G6.{nm} reference-weight GEMM-vs-native", within(e_r, TOL), f"rel {e_r:.2e}")
    e_a = rel(res[("fused", False)][i], res[("reference", False)][i])       # the two normalizations, both on the GEMM
    gate(f"G6.{nm} fused vs reference-chain weights (GEMM)", within(e_a, TOL), f"rel {e_a:.2e} (association class)")
head_ref = run_head(eff_ref, 11, "G6.reference-chain")
gate("G6.head explicit_vjp fused vs reference-chain weights", within(rel(head_fused[False][2], head_ref[False][2]), TOL),
     f"rel {rel(head_fused[False][2], head_ref[False][2]):.2e}")

gate("model modules absent", not blocked_imported(), str(blocked_imported()))
G.route("device", torch.cuda.get_device_name(0))
sys.exit(G.finish())
