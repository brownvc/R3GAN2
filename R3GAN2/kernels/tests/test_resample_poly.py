#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Polyphase resampler battery (kernels/ops/resample/resample_poly_kernel.cu through ops/resample/api at ratio 2 / 4
-- the entry the application installer binds on PolyphaseUpsampler / PolyphaseDownsampler; the
DESIGNATED implementation of the channel-changing width transitions, no fallback) vs an fp64 reference of the v6.3
polyphase math embedded here (index-expand / pixel-shuffle / depthwise 3x3 filter / pixel-unshuffle / pair-average).
The application's model modules are BLOCKED in this process.  The dimensions are examples of the
GENERAL rule (narrow side % 8 bf16 / % 4 fp32, C % ratio for up, even extents for down, N <= 65535), not a list.
  R1 apply      api.resample ratio 2 / 4, up / down, bf16 / fp32, two 3x3 filters (an asymmetric one exercises the
                tap order), tile-unaligned sizes, per-channel gain: within tolerance of the fp64 reference (bf16
                2e-2, fp32 2e-4), two runs bitwise
  R2 grads      autograd dx and dgain vs autograd of the fp64 reference (dgain fp32 1e-4)
  R3 vjp        api.explicit_vjp vs the reference's transpose (autograd of the reference forward), and its backward
  R4 transitions the application's filter (CreateLowpassKernel([1, 2, 1], Inplace=True), built here the same way) at
                model-like transition widths (24 -> 48, 96 -> 24, 40 -> 160, 1536 -> 768, 768 -> 3072), up / down,
                ratio 2 / 4: forward / dx / dgain / explicit_vjp
  R5 generated  seeded valid (N, narrow, H, W, dtype, ratio, up) cells vs the reference
  R6 contract   the documented rejections raise UnsupportedOperation before any launch (a spy on the polyphase
                extension's `run`): ratio 3, missing gain, scalar gain, 5x5 / 4x4 filter, fp16, a channel tail
                (12 -> 3), narrow side 20, C not divisible by the ratio, odd extents for down, batch 65536
Exit 0 iff every gate passes.
"""
import os, sys, random
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker, blocked_imported   # noqa: E402
install_blocker()
from _gates import Gates, within, finite                                   # noqa: E402
import numpy as np                                                         # noqa: E402
import torch                                                               # noqa: E402
import torch.nn.functional as F                                            # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation                      # noqa: E402
from R3GAN2.kernels.ops.resample import api                                 # noqa: E402
from R3GAN2.kernels.ops.resample import poly                                # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")
torch.manual_seed(0)
G = Gates("test_resample_poly", tag="rpoly", verbose=True)
SEED = int(os.environ.get("R3GAN2_RPOLY_SEED", "20260918"))


def gate(name, ok, detail=""):
    return G.gate(name, ok, detail)


# ================================================================================================ fp64 reference
def _expand_index(output_channels, device):
    idx = []
    for c in range(int(output_channels)):
        a, b = 2 * c, 2 * c + 1
        idx.extend([a, b, a, b] if c % 2 == 0 else [a, a, b, b])
    return torch.tensor(idx, dtype=torch.long, device=device)


def _reduce_indices(input_channels, device):
    idx0, idx1 = [], []
    for c in range(int(input_channels)):
        tl, tr, bl, br = 4 * c, 4 * c + 1, 4 * c + 2, 4 * c + 3
        if c % 2 == 0:
            idx0.extend([tl, tr]); idx1.extend([bl, br])
        else:
            idx0.extend([tl, bl]); idx1.extend([tr, br])
    return torch.tensor(idx0, dtype=torch.long, device=device), torch.tensor(idx1, dtype=torch.long, device=device)


def ref_poly(x, f, r, up, gain):
    """The v6.3 polyphase resampler in fp64: gain on the input side; up = (r == 2: channel expand) ->
    pixel_shuffle(2) -> depthwise 3x3; down = depthwise 3x3 -> pixel_unshuffle(2) -> (r == 2: average the two phase
    pairs).  Differentiable in x and gain (both promoted to fp64)."""
    z = x.double() * gain.double().reshape(1, -1, 1, 1)
    k = f.double(); kh, kw = k.shape

    def depthwise(t):
        n, c, h, w = t.shape
        return F.conv2d(t.reshape(n * c, 1, h, w), k.reshape(1, 1, kh, kw), padding=(kh // 2, kw // 2)).reshape(n, c, h, w)
    if up:
        if r == 2:
            z = z.index_select(1, _expand_index(z.shape[1] // 2, z.device))
        z = depthwise(F.pixel_shuffle(z, 2))
    else:
        z = F.pixel_unshuffle(depthwise(z), 2)
        if r == 2:
            i0, i1 = _reduce_indices(x.shape[1], x.device)
            z = 0.5 * (z.index_select(1, i0) + z.index_select(1, i1))
    return z


def ref_transpose(v, f, r, up, gain, in_shape):
    """A^T v of the reference (gain included), via autograd of the reference forward at zeros."""
    z = torch.zeros(in_shape, device=v.device, dtype=torch.float64, requires_grad=True)
    with torch.enable_grad():
        y = ref_poly(z, f, r, up, gain)
        out, = torch.autograd.grad(y, z, v.double())
    return out


def relL2(a, b):
    a, b = a.double(), b.double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def cl(t):
    return t.contiguous(memory_format=torch.channels_last)


def lowpass3(weights=(1, 2, 1)):
    """The application's CreateLowpassKernel(Weights, Inplace=True): outer product of the 3-tap row, fp32 cast,
    fp32 sum / divide (the polyphase resamplers' filter)."""
    row = np.asarray(weights, dtype=np.float64).reshape(1, -1)
    k = torch.tensor(row.T @ row, dtype=torch.float32)
    return (k / k.sum()).to(dev).contiguous()


def case(tag, x, f, r, up, gain, tol, gtol):
    """One (x, filter, ratio, direction, gain) cell: R1 apply + replay, R2 grads, R3 explicit VJP + its backward."""
    xi = x.clone().requires_grad_(True); gi = gain.clone().requires_grad_(True)
    y = api.resample(xi, f, gi, r, up)
    y2 = api.resample(x, f, gain, r, up)
    xr = x.clone().double().requires_grad_(True); gr = gain.clone().double().requires_grad_(True)
    yr = ref_poly(xr, f, r, up, gr)
    fin = finite(y)
    gate(f"R1.{tag} forward", fin and y.shape == yr.shape and y.dtype == x.dtype and y.is_contiguous(memory_format=torch.channels_last)
         and within(relL2(y, yr), tol), f"relL2 {relL2(y, yr):.2e} shape {tuple(y.shape)}")
    gate(f"R1.{tag} replay bitwise", torch.equal(y.detach(), y2))
    dy = cl(torch.randn_like(y))
    y.backward(dy); yr.backward(dy.double())
    gate(f"R2.{tag} dx", finite(xi.grad) and within(relL2(xi.grad, xr.grad), tol), f"relL2 {relL2(xi.grad, xr.grad):.2e}")
    gate(f"R2.{tag} dgain", finite(gi.grad) and gi.grad.dtype == torch.float32 and within(relL2(gi.grad, gr.grad), gtol), f"relL2 {relL2(gi.grad, gr.grad):.2e}")
    # explicit VJP = the transpose (gain included), and its own backward w.r.t. v is the forward
    v = cl(torch.randn_like(y)).requires_grad_(True); gv = gain.clone().requires_grad_(True)
    ev = api.explicit_vjp(v, f, tuple(x.shape), gv, r, up)
    evr = ref_transpose(v.detach(), f, r, up, gain, tuple(x.shape))
    gate(f"R3.{tag} explicit_vjp", finite(ev) and ev.shape == x.shape and within(relL2(ev, evr), tol), f"relL2 {relL2(ev, evr):.2e}")
    u = cl(torch.randn_like(x))
    ddv, dgv = torch.autograd.grad(ev, (v, gv), u)
    ddv_ref = ref_poly(u, f, r, up, gain)
    gate(f"R3.{tag} vjp-backward ddv", within(relL2(ddv, ddv_ref), tol), f"relL2 {relL2(ddv, ddv_ref):.2e}")
    gate(f"R3.{tag} vjp-backward ddv == forward launch bitwise", torch.equal(ddv, api.resample(u, f, gain, r, up)))
    # dgain of the VJP backward: d<g A^T v, u>/dg_c = sum_c u_c (A^T v)_c, vs the reference
    zr = torch.zeros_like(x, dtype=torch.float64, requires_grad=True); gr2 = gain.clone().double().requires_grad_(True)
    with torch.enable_grad():
        yv = ref_poly(zr, f, r, up, gr2)
        vin_ref, = torch.autograd.grad(yv, zr, v.detach().double(), create_graph=True)
        dg_ref, = torch.autograd.grad((vin_ref * u.double()).sum(), gr2)
    gate(f"R3.{tag} vjp-backward dgain", finite(dgv) and within(relL2(dgv, dg_ref), gtol), f"relL2 {relL2(dgv, dg_ref):.2e}")


class Spy:
    """Counts the calls that reach the polyphase extension's `run` (api._run looks it up per call)."""
    def __init__(self):
        self.ext = poly.ext(dev)

    def __enter__(self):
        self.calls = 0; self.orig = self.ext.run

        def wrapper(*a, **k):
            self.calls += 1
            return self.orig(*a, **k)
        self.ext.run = wrapper
        return self

    def __exit__(self, *e):
        self.ext.run = self.orig
        return False


def main():
    poly.warm(dev)
    print(f"device {torch.cuda.get_device_name(0)}  torch {torch.__version__}  oracle: fp64 reference of the v6.3 polyphase math (model modules blocked: {not blocked_imported()}) seed {SEED}", flush=True)
    F3 = torch.tensor([[1.0, 2.0, 0.5], [3.0, 5.0, 1.5], [0.25, 4.0, 2.5]]); F3 /= F3.sum()
    FILTERS = {"asym": F3.to(dev).contiguous(), "121": lowpass3()}
    print("R1-R3 api.resample / autograd / explicit_vjp vs the fp64 reference")
    for dtype in (torch.bfloat16, torch.float32):
        tol = 2e-2 if dtype is torch.bfloat16 else 2e-4
        gtol = 2e-2 if dtype is torch.bfloat16 else 1e-4
        for r in (2, 4):
            for fname, f in FILTERS.items():
                for up in (True, False):
                    for (cbase, h, w) in ((8, 7, 9), (24, 16, 16), (64, 5, 33)):
                        shp = (2, r * cbase, h, w) if up else (2, cbase, 2 * h, 2 * w)
                        x = cl(torch.randn(shp, device=dev, dtype=dtype)); gain = (torch.rand(shp[1], device=dev) + 0.5).float()
                        tag = f"{'up' if up else 'dn'} r{r} {fname} {str(dtype)[6:]} C{shp[1]} {shp[2]}x{shp[3]}"
                        case(tag, x, f, r, up, gain, tol, gtol)
    print("R4 the application's filter ([1, 2, 1], Inplace) at model-like transition widths vs the fp64 reference")
    f121 = lowpass3()
    for (cin, r, up) in ((24, 2, False), (96, 4, True), (40, 4, False), (1536, 2, True), (768, 4, False)):
        n = 2 if cin >= 768 else 4
        shp = (n, cin, 8, 8) if up else (n, cin, 16, 16)
        x = cl(torch.randn(shp, device=dev, dtype=torch.bfloat16)).requires_grad_(True); g = (torch.rand(shp[1], device=dev) + 0.5).requires_grad_(True)
        y = api.resample(x, f121, g, r, up)
        xr = x.detach().clone().double().requires_grad_(True); gr = g.detach().clone().double().requires_grad_(True)
        yr = ref_poly(xr, f121, r, up, gr)
        tag = f"{'up' if up else 'dn'} r{r} C{cin}->{y.shape[1]}"
        gate(f"R4.{tag} forward", finite(y) and within(relL2(y, yr), 2e-2), f"relL2 {relL2(y, yr):.2e} shape {tuple(y.shape)}")
        v = cl(torch.randn_like(y)); y.backward(v); yr.backward(v.double())
        gate(f"R4.{tag} dx", finite(x.grad) and within(relL2(x.grad, xr.grad), 2e-2), f"relL2 {relL2(x.grad, xr.grad):.2e}")
        gate(f"R4.{tag} dgain", finite(g.grad) and within(relL2(g.grad, gr.grad), 2e-2), f"relL2 {relL2(g.grad, gr.grad):.2e}")
        ev = api.explicit_vjp(v, f121, tuple(x.shape), g.detach(), r, up)
        evr = ref_transpose(v, f121, r, up, g.detach(), tuple(x.shape))
        gate(f"R4.{tag} explicit_vjp", finite(ev) and within(relL2(ev, evr), 2e-2), f"relL2 {relL2(ev, evr):.2e}")
    print("R5 generated valid cells (seeded) vs the fp64 reference")
    rng = random.Random(SEED)
    for i in range(12):
        dtype = rng.choice((torch.bfloat16, torch.float32)); vec = 8 if dtype is torch.bfloat16 else 4
        r = rng.choice((2, 4)); up = rng.choice((True, False))
        narrow = vec * rng.choice((1, 2, 3, 5, 7, 9, 16))
        n = rng.randint(1, 3)
        h = rng.randint(1, 20) if up else 2 * rng.randint(1, 12)
        w = rng.randint(1, 36) if up else 2 * rng.randint(1, 18)
        shp = (n, narrow * r, h, w) if up else (n, narrow, h, w)
        x = cl(torch.randn(shp, device=dev, dtype=dtype)); gain = (torch.rand(shp[1], device=dev) + 0.5).float()
        tol = 2e-2 if dtype is torch.bfloat16 else 2e-4
        gtol = 2e-2 if dtype is torch.bfloat16 else 1e-4
        case(f"gen{i} {'up' if up else 'dn'} r{r} {str(dtype)[6:]} N{n} C{shp[1]} {h}x{w}", x, f121, r, up, gain, tol, gtol)
    print("R6 documented rejections (nothing launched)")
    f = FILTERS["121"]; x = cl(torch.randn(2, 64, 8, 8, device=dev, dtype=torch.bfloat16)); gain = torch.ones(64, device=dev)

    def rejects(name, fn, *words):
        with Spy() as sp:
            try:
                fn()
                gate(f"R6.{name}", False, "did not raise"); return
            except UnsupportedOperation as ex:
                msg = str(ex)
        gate(f"R6.{name}", all(w in msg for w in words) and sp.calls == 0, f"{msg[:100]!r} (launches {sp.calls})")
    rejects("ratio 3", lambda: api.resample(x, f, gain, 3, True), "channel ratio")
    rejects("missing gain", lambda: api.resample(x, f, None, 4, True), "channel_gain", "required")
    rejects("scalar gain", lambda: api.resample(x, f, torch.ones(1, device=dev), 4, True), "channel_gain")
    F5 = torch.rand(5, 5, device=dev); F5 /= F5.sum()
    rejects("5x5 filter", lambda: api.resample(x, F5, gain, 4, True), "filter", "3x3")
    F4 = torch.rand(4, 4, device=dev); F4 /= F4.sum()
    rejects("4x4 filter", lambda: api.resample(x, F4, gain, 2, True), "filter", "3x3")
    rejects("fp16 input", lambda: api.resample(x.half(), f, gain, 4, True), "bf16 or fp32")
    xt = cl(torch.randn(2, 12, 8, 8, device=dev, dtype=torch.bfloat16))
    rejects("channel tail (12 -> 3)", lambda: api.resample(xt, f, torch.ones(12, device=dev), 4, True), "Unsupported channel count", "narrow side")
    rejects("narrow side 20 (40 -> 20)", lambda: api.resample(cl(torch.randn(2, 40, 8, 8, device=dev, dtype=torch.bfloat16)), f, torch.ones(40, device=dev), 2, True), "narrow side", "20")
    rejects("C 50 not divisible by 4", lambda: api.resample(cl(torch.randn(2, 50, 8, 8, device=dev, dtype=torch.bfloat16)), f, torch.ones(50, device=dev), 4, True), "50", "not divisible")
    rejects("odd extent for down", lambda: api.resample(cl(torch.randn(2, 8, 7, 8, device=dev, dtype=torch.bfloat16)), f, torch.ones(8, device=dev), 2, False), "even")
    rejects("batch 65536", lambda: api.resample(cl(torch.empty(65536, 8, 2, 2, device=dev, dtype=torch.bfloat16)), f, torch.ones(8, device=dev), 2, False), "65535")
    rejects("nchw input", lambda: api.resample(x.contiguous(), f, gain, 2, True), "channels_last")
    rejects("vjp shape mismatch", lambda: api.explicit_vjp(x, f, (2, 64, 8, 8), gain, 2, True), "VJP shape mismatch")
    gate("R6.valid call after the rejections", torch.equal(api.resample(x, f, gain, 2, True), api.resample(x, f, gain, 2, True)))
    gate("model modules absent", not blocked_imported(), str(blocked_imported()))
    G.route("device", torch.cuda.get_device_name(0)); G.route("seed", SEED)


main()
sys.exit(G.finish())
