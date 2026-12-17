#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Ratio-1 resampler kernel battery: ops/resample/api (`resample` / `explicit_vjp` at ratio 1 -- the interpolative
2x up / down the application installer binds on InterpolativeUpsampler / InterpolativeDownsampler) vs an fp64
reference of the v6.3 interpolative resampler in its CORRELATION form (up = conv_transpose2d with 4x the reversed 4x4 lowpass,
stride 2, pad 1; down = conv2d with the lowpass, stride 2, pad 1; per-channel gain on the input side; the lowpass
built exactly like the application's CreateLowpassKernel) -- a second formulation next to test_resample_api's
upfirdn2d oracle.  The application's model modules are BLOCKED in this process.
Per case: forward / dx / dgain within tolerance of the fp64 reference (bf16 4e-3; fp32 2e-5 / dgain 1e-4),
explicit_vjp == the reference transpose (gain included) within the same tolerance, two runs bitwise (y, dx, dgain,
VJP).  Widths are GENERATED under the rule (bf16 C % 64, fp32 C % 32: 64, 192, 320, 1536 and 32, 96, 480 --
examples, not the definition), resolutions 8 <-> 16 <-> 32 plus the head paths (bf16 up without gain, fp32 up 4->8
without gain, fp32 down 8->4 with gain); the neighbouring invalid widths (48 bf16, 1500 bf16, 1520 fp32) are
REJECTED with the documented message and no launch (a spy on the extension's `run`).  Exit 0 iff every gate passes.
"""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker, blocked_imported   # noqa: E402
install_blocker()
from _gates import Gates, within, finite                                   # noqa: E402
import numpy as np                                                         # noqa: E402
import torch                                                               # noqa: E402
import torch.nn.functional as F                                            # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation                      # noqa: E402
from R3GAN2.kernels.ops import resample as RSX                              # noqa: E402
from R3GAN2.kernels.ops.resample import api as RS                           # noqa: E402
from ffn_fixture import bw, rel_l2                                         # noqa: E402

G = Gates("test_resample", tag="resample", verbose=True)
dev = torch.device("cuda")
RSX.warm(dev)
EXT = RSX.ext(dev)


def lowpass4(weights=(1, 2, 1)):
    """The application's CreateLowpassKernel(Weights): numpy convolve with [1, 1], outer product, fp32 cast, fp32
    sum / divide."""
    row = np.convolve(np.asarray(weights, dtype=np.float64), [1, 1]).reshape(1, -1)
    k = torch.tensor(row.T @ row, dtype=torch.float32)
    return (k / k.sum()).to(dev)


KER = lowpass4()


def run_kernel(x, gain, up, dy):
    xi = x.detach().clone().requires_grad_(True)
    gi = gain.detach().clone().requires_grad_(True) if gain is not None else None
    y = RS.resample(xi, KER, gi, 1, up)
    y.backward(dy)
    torch.cuda.synchronize()
    return y.detach(), xi.grad.detach(), (gi.grad.detach() if gain is not None else None)


def run_reference(x, gain, up, dy):
    """The v6.3 interpolative resampler in fp64: gain on the input side, up = conv_transpose2d(4*flip(k), stride 2, pad 1),
    down = conv2d(k, stride 2, pad 1); autograd gives dx and dgain."""
    k = KER.double().view(1, 1, 4, 4)
    xi = x.detach().double().clone().requires_grad_(True)
    gi = gain.detach().double().clone().requires_grad_(True) if gain is not None else None
    xr = xi * gi.view(1, -1, 1, 1) if gi is not None else xi
    n, c, h, w = xr.shape
    if up:
        y = F.conv_transpose2d(xr.reshape(n * c, 1, h, w), 4 * k.flip(-2, -1), stride=2, padding=1)
    else:
        y = F.conv2d(xr.reshape(n * c, 1, h, w), k, stride=2, padding=1)
    y = y.reshape(n, c, y.shape[2], y.shape[3])
    y.backward(dy.double())
    return y.detach(), xi.grad.detach(), (gi.grad.detach() if gi is not None else None)


def reference_transpose(v, gain, up, in_shape):
    """A^T v of the reference (gain included) via autograd of the reference forward at zeros."""
    k = KER.double().view(1, 1, 4, 4)
    z = torch.zeros(in_shape, device=dev, dtype=torch.float64, requires_grad=True)
    zr = z * gain.double().view(1, -1, 1, 1) if gain is not None else z
    n, c, h, w = zr.shape
    if up:
        y = F.conv_transpose2d(zr.reshape(n * c, 1, h, w), 4 * k.flip(-2, -1), stride=2, padding=1)
    else:
        y = F.conv2d(zr.reshape(n * c, 1, h, w), k, stride=2, padding=1)
    y = y.reshape(n, c, y.shape[2], y.shape[3])
    out, = torch.autograd.grad(y, z, v.double())
    return out


def compare(name, x, gain, up, tol_y, tol_dg, seed):
    """Kernel vs the fp64 oracle on one case (+ a bitwise replay of every kernel arm)."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    n, c, h, w = x.shape
    out_shape = (n, c, 2 * h, 2 * w) if up else (n, c, h // 2, w // 2)
    dy = torch.randn(out_shape, generator=gen, device=dev).to(x.dtype).contiguous(memory_format=torch.channels_last)
    y1, dx1, dg1 = run_kernel(x, gain, up, dy)
    y0, dx0, dg0 = run_reference(x, gain, up, dy)
    y2, dx2, dg2 = run_kernel(x, gain, up, dy)
    fin = finite(y1, dx1) and (gain is None or finite(dg1))
    G.gate(f"{name} forward vs fp64 reference", fin and y1.shape == y0.shape and y1.dtype == x.dtype
           and y1.is_contiguous(memory_format=torch.channels_last) and within(rel_l2(y1, y0), tol_y), f"relL2 {rel_l2(y1, y0):.2e}")
    G.gate(f"{name} dx vs fp64 reference", fin and within(rel_l2(dx1, dx0), tol_y), f"relL2 {rel_l2(dx1, dx0):.2e}")
    if gain is not None:
        G.gate(f"{name} dgain vs fp64 reference", fin and dg1.dtype == torch.float32 and within(rel_l2(dg1, dg0), tol_dg), f"relL2 {rel_l2(dg1, dg0):.2e}")
    # explicit VJP = the transpose of the forward (gain included); its own backward is the forward
    v = torch.randn(out_shape, generator=gen, device=dev).to(x.dtype).contiguous(memory_format=torch.channels_last)
    e1 = RS.explicit_vjp(v, KER, tuple(x.shape), gain, 1, up)
    e2 = RS.explicit_vjp(v, KER, tuple(x.shape), gain, 1, up)
    e0 = reference_transpose(v, gain, up, tuple(x.shape))
    G.gate(f"{name} explicit_vjp vs fp64 transpose", finite(e1) and e1.shape == x.shape and within(rel_l2(e1, e0), tol_y), f"relL2 {rel_l2(e1, e0):.2e}")
    G.gate(f"{name} replay bitwise", bw(y1, y2) == 0 and bw(dx1, dx2) == 0 and (gain is None or bw(dg1, dg2) == 0) and bw(e1, e2) == 0)


def cl(n, c, h, w, dtype, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    return torch.randn(n, c, h, w, generator=g, device=dev).to(dtype).contiguous(memory_format=torch.channels_last)


def gain_of(c, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    return (torch.rand(c, generator=g, device=dev) + 0.5).float().contiguous()


torch.manual_seed(0)
N = 32
print(f"[resample] device {torch.cuda.get_device_name(0)} torch {torch.__version__}: ops/resample/api ratio 1 vs the fp64 reference", flush=True)
# bf16 transition widths (multiples of 64, examples of the rule) at the transition resolutions, with a gain
for ci, C in enumerate((64, 192, 320, 1536)):
    for i, (name, up, Rs) in enumerate((("up 8->16", True, 8), ("up 16->32", True, 16), ("down 16->8", False, 16), ("down 32->16", False, 32))):
        n = N if C <= 320 else 8
        compare(f"bf16 C{C} {name}", cl(n, C, Rs, Rs, torch.bfloat16, 100 + 10 * ci + i), gain_of(C, 200 + 10 * ci + i), up, 4e-3, 4e-3, seed=10 + 10 * ci + i)
# fp32 widths (multiples of 32 that are not multiples of 64 included)
for ci, C in enumerate((32, 96, 480)):
    compare(f"fp32 C{C} up 8->16", cl(N, C, 8, 8, torch.float32, 300 + ci), gain_of(C, 310 + ci), True, 2e-5, 1e-4, seed=30 + ci)
    compare(f"fp32 C{C} down 16->8", cl(N, C, 16, 16, torch.float32, 320 + ci), gain_of(C, 330 + ci), False, 2e-5, 1e-4, seed=40 + ci)
# no-gain head path (the G head upsampler on bf16)
compare("bf16 C512 up no-gain", cl(N, 512, 8, 8, torch.bfloat16, 400), None, True, 4e-3, 0, seed=20)
# fp32 head paths: G head upsample 4->8 (no gain), D head downsample 8->4 (gain), at odd extents too
compare("fp32 C512 up 4->8 no-gain (G head)", cl(N, 512, 4, 4, torch.float32, 401), None, True, 2e-5, 0, seed=21)
compare("fp32 C1536 down 8->4 gain (D head)", cl(N, 1536, 8, 8, torch.float32, 402), gain_of(1536, 403), False, 2e-5, 1e-4, seed=22)
compare("bf16 C64 up 3x5 -> 6x10 gain", cl(3, 64, 3, 5, torch.bfloat16, 404), gain_of(64, 405), True, 4e-3, 4e-3, seed=23)
compare("bf16 C128 down 6x10 -> 3x5 gain", cl(3, 128, 6, 10, torch.bfloat16, 406), gain_of(128, 407), False, 4e-3, 4e-3, seed=24)


# the neighbouring invalid widths: the API rejects them explicitly before any launch (no fallback exists)
class Spy:
    def __enter__(self):
        self.calls = 0; self.orig = EXT.run

        def wrapper(*a, **k):
            self.calls += 1
            return self.orig(*a, **k)
        EXT.run = wrapper
        return self

    def __exit__(self, *e):
        EXT.run = self.orig
        return False


for (C, dtype, mult) in ((48, torch.bfloat16, "64"), (1500, torch.bfloat16, "64"), (1520, torch.float32, "32")):
    xo = cl(4, C, 8, 8, dtype, 500 + C)
    with Spy() as sp:
        try:
            RS.resample(xo, KER, None, 1, True)
            ok, msg = False, "did not raise"
        except UnsupportedOperation as ex:
            ok, msg = "Unsupported channel count" in str(ex) and str(C) in str(ex) and mult in str(ex), str(ex)[:100]
    G.gate(f"C={C} {str(dtype)[6:]} rejected with the documented message, no launch", ok and sp.calls == 0, f"{msg} (launches {sp.calls})")
G.gate("model modules absent", not blocked_imported(), str(blocked_imported()))
G.route("device", torch.cuda.get_device_name(0))
sys.exit(G.finish())
