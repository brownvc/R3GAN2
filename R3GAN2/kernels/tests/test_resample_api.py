#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Battery for ops/resample/api.py (every width transition of the model constructor -- ratio 1
interpolative, ratio 2 / 4 polyphase -- under GENERAL admissibility rules): the autograd / explicit-VJP wrapper the
application installer binds on the model's resampler instances, model-free (the model modules are blocked in this
process; the application's Resamplers module is NOT imported: its filters are rebuilt here from the same arithmetic).
The dimensions below are GENERATED from a seed plus representative widths and boundary cases; they are examples of
the rules, never the definition of support.
  C  generated cells (N, C, H, W, dtype, ratio, up, gain): ratio 1 at C in {64, 192, 1536, 2048} (bf16 % 64, fp32 % 32),
     ratio 2 / 4 at narrow sides like 24 -> 48, 48 -> 24, 96 -> 24, 40 -> 160 and seeded multiples of 8 (bf16) / 4
     (fp32), tile-unaligned extents, N in 1..4.  Per cell, vs the fp64 oracles written here (upfirdn2d with the 4x4
     filter for ratio 1; the v6.3 polyphase math -- phase expand / pixel shuffle / depthwise 3x3 / pixel unshuffle /
     pair average -- for ratio 2 / 4): forward, autograd dx / dgain, explicit_vjp (the oracle's transpose by autograd)
     and its backward (dv, dgain); the identities: adjoint <A x, v> == <x, A^T v>, autograd dx == explicit_vjp(dy)
     (bitwise without a gain gradient; with one, the fused launch: bitwise for the polyphase kernel, association-class
     for ratio 1), dgain linearity on one-hot gains, the VJP backward == the forward launch (bitwise where the same
     launch runs); per-image determinism (image i of a batch == the batch of one); 3 poisoned replays bitwise.
  B  boundaries: N = 1, 1x1 inputs for up, 2x2 for down, N = 65535 (grid.z) by per-image consistency.
  R  rejections, nothing launched (a spy on BOTH extensions' `run` counts 0): C = 1500 (bf16, ratio 1), 1520 (fp32),
     narrow side 20 (ratio 2 bf16, up and down), 18 (fp32 ratio 4), C = 50 not divisible by ratio 4, odd H for down
     (both families), ratio 3 / 0 / True / "2" / 2.0, a scalar gain (both families), polyphase without a gain, a gain
     of the wrong length / dtype / stride / device, a 3x3 filter for ratio 1 and a 4x4 for ratio 2, a filter with
     grad / on the CPU / fp64, an fp16 / NCHW / offset-view / CPU / rank-3 x, batch 65536 (both families), VJP shape
     mismatches and bad input_shapes, a second-order backward (one launch, then the refusal); a valid call after the
     rejections is bitwise the one before.
  A  the fixed filters (4x4 = outer(conv([1,2,1],[1,1])) / 64; 3x3 = outer([1,2,1]) / 16) and the model modules absent.
Structured result through tests/_gates.py; ends with "[rapi] ALL GATES PASS" / "[rapi] FAIL".
"""
import os, sys, random
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker, blocked_imported   # noqa: E402
install_blocker()                                                          # the model modules are unimportable from here on
import torch                                                               # noqa: E402
import torch.nn.functional as F                                            # noqa: E402
from _gates import Gates, within, finite                                   # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation                      # noqa: E402
from R3GAN2.kernels.ops import resample as RS                               # noqa: E402
from R3GAN2.kernels.ops.resample import poly as RP                          # noqa: E402
from R3GAN2.kernels.ops.resample import api                                 # noqa: E402
import numpy as _np                                                        # noqa: E402

G = Gates("test_resample_api", tag="rapi", verbose=True)
gate = G.gate
dev = torch.device("cuda", torch.cuda.current_device())
RS.warm(dev); RP.warm(dev)
EXT1, EXTP = RS.ext(dev), RP.ext(dev)
def _lowpass(weights, inplace):
    """The application's fixed filters, rebuilt HERE from the same arithmetic (Resamplers.CreateLowpassKernel: numpy fp64
    convolution / outer product, fp32 cast, fp32 sum / divide) -- the package batteries run with the model modules absent."""
    w = _np.asarray(weights, dtype=_np.float64)
    row = (w if inplace else _np.convolve(w, [1, 1])).reshape(1, -1)
    k = torch.tensor(row.T @ row, dtype=torch.float32)
    return k / k.sum()


KER4 = _lowpass([1, 2, 1], False).to(dev)                                  # the fixed fp32 4x4 filter (ratio 1)
KER3 = _lowpass([1, 2, 1], True).to(dev)                                   # the fixed fp32 3x3 in-place filter (ratio 2 / 4)
FILT = {1: KER4, 2: KER3, 4: KER3}
TOL = {(1, torch.bfloat16): 4e-3, (1, torch.float32): 2e-5,              # bf16: one output rounding; fp32: fma chains
       (2, torch.bfloat16): 6e-3, (2, torch.float32): 5e-5,              # polyphase: the same rounding structure, 1.5x margin
       (4, torch.bfloat16): 6e-3, (4, torch.float32): 5e-5}
DG_TOL = {torch.bfloat16: 4e-3, torch.float32: 1e-4}                     # dgain: fp32 reductions of many products
SEED = int(os.environ.get("R3GAN2_RAPI_SEED", "20260918"))
G.route("device", torch.cuda.get_device_name(dev)); G.route("seed", SEED)
print(f"[rapi] {torch.cuda.get_device_name(dev)} cc {torch.cuda.get_device_capability(dev)} torch {torch.__version__} seed {SEED}", flush=True)


# ---------------------------------------------------------------------------------------------- helpers
def bw(a, b) -> int:
    """Differing words, any layout; a shape / dtype mismatch counts as everything differing."""
    if a is None or b is None:
        return 0 if (a is None and b is None) else 1 << 30
    if a.shape != b.shape or a.dtype != b.dtype:
        return 1 << 30
    v = torch.int16 if a.dtype is torch.bfloat16 else torch.int32
    if a.dim() == 4:
        a, b = a.contiguous(memory_format=torch.channels_last), b.contiguous(memory_format=torch.channels_last)
    else:
        a, b = a.contiguous(), b.contiguous()
    return int((a.view(v) != b.view(v)).sum())


def rel(a, b) -> float:
    """||a - b||_2 / ||b||_2 in fp64 (NaN when either side is non-finite: the gates treat NaN as a failure)."""
    a = a.detach().double(); b = b.detach().double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def cl(n, c, h, w, dtype, seed):
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return torch.randn(n, c, h, w, generator=g, device=dev).to(dtype).contiguous(memory_format=torch.channels_last)


def gain_of(c, seed):
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return (torch.rand(c, generator=g, device=dev) + 0.5).float().contiguous()


def out_shape(shape, ratio, up):
    return api.output_shape(tuple(shape), ratio, up)


# ---------------------------------------------------------------------------------------------- fp64 oracles
def oracle_r1(z, up):
    """upfirdn2d in fp64 on [N, C, H, W] with the 4x4 filter: up = zero-insert by 2, pad (2 before, 1 after) per
    axis, correlate with the stored filter, x 4 (the v6.3 interpolative upsampler); down =
    pad (1, 1), correlate, stride 2."""
    n, c, h, w = z.shape
    k = KER4.double().view(1, 1, 4, 4)
    if up:
        zi = torch.zeros(n, c, 2 * h, 2 * w, dtype=torch.float64, device=z.device)
        zi[:, :, ::2, ::2] = z
        zp = F.pad(zi, (2, 1, 2, 1))
        y = F.conv2d(zp.reshape(n * c, 1, 2 * h + 3, 2 * w + 3), k) * 4.0
    else:
        zp = F.pad(z, (1, 1, 1, 1))
        y = F.conv2d(zp.reshape(n * c, 1, h + 2, w + 2), k, stride=2)
    return y.reshape(n, c, y.shape[-2], y.shape[-1])


def _expand_index(output_channels):
    idx = []
    for c in range(int(output_channels)):
        a, b = 2 * c, 2 * c + 1
        idx.extend([a, b, a, b] if c % 2 == 0 else [a, a, b, b])
    return torch.tensor(idx, dtype=torch.long, device=dev)


def _reduce_indices(input_channels):
    idx0, idx1 = [], []
    for c in range(int(input_channels)):
        tl, tr, bl, br = 4 * c, 4 * c + 1, 4 * c + 2, 4 * c + 3
        if c % 2 == 0:
            idx0.extend([tl, tr]); idx1.extend([bl, br])
        else:
            idx0.extend([tl, bl]); idx1.extend([tr, br])
    return torch.tensor(idx0, dtype=torch.long, device=dev), torch.tensor(idx1, dtype=torch.long, device=dev)


def oracle_poly(z, r, up):
    """The v6.3 polyphase resampler in fp64 with the 3x3 filter: up = (r == 2: channel expand) -> pixel_shuffle(2)
    -> depthwise 3x3 (correlation, pad 1); down = depthwise 3x3 -> pixel_unshuffle(2) -> (r == 2: average the two
    phase pairs)."""
    k = KER3.double().view(1, 1, 3, 3)

    def depthwise(t):
        n, c, h, w = t.shape
        return F.conv2d(t.reshape(n * c, 1, h, w), k, padding=1).reshape(n, c, h, w)
    if up:
        if r == 2:
            z = z.index_select(1, _expand_index(z.shape[1] // 2))
        return depthwise(F.pixel_shuffle(z, 2))
    z = F.pixel_unshuffle(depthwise(z), 2)
    if r == 2:
        i0, i1 = _reduce_indices(z.shape[1] // 4)
        z = 0.5 * (z.index_select(1, i0) + z.index_select(1, i1))
    return z


def oracle(x64, gain64, ratio, up):
    """A(g x) in fp64, differentiable in x and the gain."""
    z = x64 * gain64.view(1, -1, 1, 1) if gain64 is not None else x64
    return oracle_r1(z, up) if ratio == 1 else oracle_poly(z, ratio, up)


def oracle_transpose(v64, gain64, ratio, up, in_shape):
    """A^T v of the oracle (gain included) by autograd of the oracle forward at zeros."""
    z = torch.zeros(in_shape, device=dev, dtype=torch.float64, requires_grad=True)
    with torch.enable_grad():
        y = oracle(z, gain64, ratio, up)
        out, = torch.autograd.grad(y, z, v64)
    return out


# ---------------------------------------------------------------------------------------------- C: generated cells
def cell(tag, n, c, h, w, dtype, ratio, up, with_gain, seed):
    """One (N, C, H, W, dtype, ratio, up, gain) cell: the kernel vs the fp64 oracle, the identities, replays."""
    tol, dg_tol = TOL[(ratio, dtype)], DG_TOL[dtype]
    f = FILT[ratio]
    x = cl(n, c, h, w, dtype, seed=seed)
    gain = gain_of(c, seed + 1) if with_gain else None
    want = out_shape(x.shape, ratio, up)
    dy = cl(*want, dtype, seed=seed + 2)
    # the kernel: forward + autograd dx / dgain
    xa = x.clone().requires_grad_(True); ga = gain.clone().requires_grad_(True) if with_gain else None
    y = api.resample(xa, f, ga, ratio, up)
    gate(f"{tag}.shape", tuple(y.shape) == want and y.dtype is dtype and y.is_contiguous(memory_format=torch.channels_last) and finite(y),
         f"{tuple(y.shape)} {y.dtype} (expected {want} {dtype})")
    y.backward(dy)
    # the oracle
    x64 = x.double().requires_grad_(True); g64 = gain.double().requires_grad_(True) if with_gain else None
    y0 = oracle(x64, g64, ratio, up); y0.backward(dy.double())
    gate(f"{tag}.forward", within(rel(y, y0), tol), f"relL2 {rel(y, y0):.2e} vs the fp64 oracle")
    gate(f"{tag}.dx", finite(xa.grad) and within(rel(xa.grad, x64.grad), tol), f"relL2 {rel(xa.grad, x64.grad):.2e}")
    if with_gain:
        gate(f"{tag}.dgain", finite(ga.grad) and ga.grad.dtype is torch.float32 and within(rel(ga.grad, g64.grad), dg_tol),
             f"relL2 {rel(ga.grad, g64.grad):.2e}")
    y = y.detach()
    # adjoint identity: <A x, v> == <x, A^T v>
    v = cl(*want, dtype, seed=seed + 3)
    vx = api.explicit_vjp(v, f, tuple(x.shape), gain, ratio, up)
    lhs = float((y.double() * v.double()).sum()); rhs = float((x.double() * vx.double()).sum())
    scale = float(y.double().norm() * v.double().norm())
    gate(f"{tag}.adjoint", abs(lhs - rhs) <= tol * scale and tuple(vx.shape) == tuple(x.shape) and finite(vx),
         f"|<Ax,v> - <x,A^T v>| / scale {abs(lhs - rhs) / max(scale, 1e-300):.2e}")
    # explicit_vjp vs the oracle's transpose
    e0 = oracle_transpose(v.double(), gain.double() if with_gain else None, ratio, up, tuple(x.shape))
    gate(f"{tag}.explicit_vjp", vx.dtype is dtype and within(rel(vx, e0), tol), f"relL2 {rel(vx, e0):.2e} vs the oracle's transpose")
    # autograd dx (no gain gradient) == explicit_vjp(dy) bitwise: the same launch
    xb = x.clone().requires_grad_(True)
    api.resample(xb, f, gain, ratio, up).backward(dy)
    vjp_dy = api.explicit_vjp(dy, f, tuple(x.shape), gain, ratio, up)
    gate(f"{tag}.dx_bitwise_vjp", bw(xb.grad, vjp_dy) == 0, f"{bw(xb.grad, vjp_dy)} differing words")
    if with_gain:
        # with a gain gradient the fused dx + dgain launch runs: bitwise for the polyphase kernel (the same chain and
        # gain product), association-class for ratio 1
        if ratio == 1:
            gate(f"{tag}.dx_with_gain_grad", within(rel(xa.grad, vjp_dy), tol),
                 f"relL2 {rel(xa.grad, vjp_dy):.2e} vs explicit_vjp(dy) ({bw(xa.grad, vjp_dy)} differing words)")
        else:
            gate(f"{tag}.dx_with_gain_grad", bw(xa.grad, vjp_dy) == 0, f"{bw(xa.grad, vjp_dy)} differing words (fused launch bitwise)")
        # linearity in the gain on one-hot directions: dgain_c == <dy, A(e_c x)>
        rng = random.Random(seed)
        picks = sorted(rng.sample(range(c), min(4, c)))
        worst = 0.0
        for ch in picks:
            e = torch.zeros(c, device=dev, dtype=torch.float32); e[ch] = 1.0
            ae = api.resample(x, f, e, ratio, up).double()
            ref = float((dy.double() * ae).sum())
            sc = float(dy.double().norm() * ae.norm())
            worst = max(worst, abs(float(ga.grad[ch]) - ref) / max(sc, 1e-300))
        gate(f"{tag}.dgain_linearity", worst <= 4 * tol, f"max |dgain_c - <dy, A(e_c x)>| / scale {worst:.2e} over channels {picks}")
    # the VJP's own backward: d<A^T v, u>/dv == A(g u) (the R1 flow), and its dgain
    va = v.clone().requires_grad_(True); gv = gain.clone().requires_grad_(True) if with_gain else None
    o = api.explicit_vjp(va, f, tuple(x.shape), gv, ratio, up)
    u = cl(*x.shape, dtype, seed=seed + 4)
    (o.float() * u.float()).sum().backward()
    au = api.resample(u, f, gain, ratio, up)
    if ratio == 1 and with_gain:
        gate(f"{tag}.vjp_backward_dv", within(rel(va.grad, au), tol), f"relL2 {rel(va.grad, au):.2e} (output-side gain association)")
    else:
        gate(f"{tag}.vjp_backward_dv", bw(va.grad, au) == 0, f"{bw(va.grad, au)} differing words (bitwise: the same launch)")
    u64 = u.double().requires_grad_(True); gu = gain.double().requires_grad_(True) if with_gain else None
    au0 = oracle(u64, gu, ratio, up); (au0 * v.double()).sum().backward()
    gate(f"{tag}.vjp_backward_dv_vs_oracle", within(rel(va.grad, au0), tol), f"relL2 {rel(va.grad, au0):.2e}")
    if with_gain:
        gate(f"{tag}.vjp_backward_dgain", finite(gv.grad) and within(rel(gv.grad, gu.grad), dg_tol), f"relL2 {rel(gv.grad, gu.grad):.2e}")
    # per-image determinism: image i of the batch == the batch of that one image (the grid.z / image indexing)
    i = n - 1
    yi = api.resample(x[i:i + 1].contiguous(memory_format=torch.channels_last), f, gain, ratio, up)
    gate(f"{tag}.per_image", bw(yi, y[i:i + 1].contiguous(memory_format=torch.channels_last)) == 0, f"image {i} of {n}")
    # poisoned replays
    bad = 0
    for _ in range(3):
        y2 = api.resample(x, f, gain, ratio, up); y2.fill_(float("nan"))
        y3 = api.resample(x, f, gain, ratio, up); torch.cuda.synchronize()
        bad += bw(y3, y)
    gate(f"{tag}.poisoned_replays", bad == 0, f"{bad} differing words over 3 replays")


def generated_cells(seed):
    """The battery's cells: representative widths plus seeded valid dimensions (examples of the rules, not their
    definition)."""
    rng = random.Random(seed)
    cells = []
    # ratio 1: the representative widths, both dtypes, both directions, with and without a gain
    for c in (64, 192, 1536, 2048):
        for dtype in (torch.bfloat16, torch.float32):
            for up in (True, False):
                n = rng.randint(1, 4)
                h = rng.choice((1, 3, 5, 8, 16)) if up else rng.choice((2, 6, 8, 16, 32))
                w = rng.choice((1, 4, 7, 8, 16)) if up else rng.choice((2, 4, 10, 16, 32))
                cells.append((n, c, h, w, dtype, 1, up, True))
    cells.append((2, 64, 4, 4, torch.float32, 1, True, False))          # the G head's gain-less fp32 up
    cells.append((3, 192, 8, 8, torch.bfloat16, 1, True, False))
    cells.append((2, 96, 8, 8, torch.float32, 1, False, False))          # fp32 % 32 but not % 64
    # ratio 2 / 4: the representative transitions (input channels -> output channels)
    for (cin, ratio, up) in ((24, 2, False), (48, 2, True), (96, 4, True), (40, 4, False)):
        for dtype in (torch.bfloat16, torch.float32):
            n = rng.randint(1, 3)
            h = rng.choice((1, 5, 7, 9, 16)) if up else rng.choice((2, 6, 10, 16, 18))
            w = rng.choice((1, 3, 8, 9, 33)) if up else rng.choice((2, 4, 8, 16, 34))
            cells.append((n, cin, h, w, dtype, ratio, up, True))
    # seeded narrow sides: whole 16-B vectors (8 bf16 / 4 fp32), including odd multiples
    for dtype in (torch.bfloat16, torch.float32):
        vec = 8 if dtype is torch.bfloat16 else 4
        for ratio in (2, 4):
            for up in (True, False):
                narrow = vec * rng.choice((1, 3, 5, 7, 12))
                cin = narrow * ratio if up else narrow
                n = rng.randint(1, 3)
                h = rng.randint(1, 12) if up else 2 * rng.randint(1, 9)
                w = rng.randint(1, 20) if up else 2 * rng.randint(1, 11)
                cells.append((n, cin, h, w, dtype, ratio, up, True))
    return cells


CELLS = generated_cells(SEED)
G.route("cells", [f"N{n} C{c} {h}x{w} {str(dt)[6:]} r{r} {'up' if up else 'down'} g{int(g)}" for (n, c, h, w, dt, r, up, g) in CELLS])
for i, (n, c, h, w, dtype, ratio, up, with_gain) in enumerate(CELLS):
    tag = f"C.r{ratio}.{'up' if up else 'down'}.{str(dtype)[6:]}.N{n}C{c}_{h}x{w}.g{int(with_gain)}"
    cell(tag, n, c, h, w, dtype, ratio, up, with_gain, seed=SEED + 10 * i)
torch.cuda.empty_cache()

# ---------------------------------------------------------------------------------------------- B: boundaries
cell("B.r1.up.bf16.N1C64_1x1.g1", 1, 64, 1, 1, torch.bfloat16, 1, True, True, seed=7001)
cell("B.r4.up.fp32.N1C16_1x1.g1", 1, 16, 1, 1, torch.float32, 4, True, True, seed=7002)
cell("B.r2.down.bf16.N1C8_2x2.g1", 1, 8, 2, 2, torch.bfloat16, 2, False, True, seed=7003)
cell("B.r1.down.fp32.N1C32_2x2.g1", 1, 32, 2, 2, torch.float32, 1, False, True, seed=7004)
cell("B.r4.down.bf16.N2C8_2x34.g1", 2, 8, 2, 34, torch.bfloat16, 4, False, True, seed=7005)
for (ratio, c, up, dtype) in ((1, 64, True, torch.bfloat16), (2, 16, False, torch.bfloat16), (4, 4, False, torch.float32)):
    # N = 65535: the grid.z limit, checked by per-image consistency (the fp64 oracle at that batch is pointless)
    n = api.BATCH_MAX
    x = cl(n, c, 2, 2, dtype, seed=7100 + ratio)
    g = gain_of(c, 7200 + ratio)
    with torch.no_grad():
        y = api.resample(x, FILT[ratio], g, ratio, up)
        ok = tuple(y.shape) == out_shape(x.shape, ratio, up) and finite(y)
        for i in (0, n // 2, n - 1):
            yi = api.resample(x[i:i + 1].contiguous(memory_format=torch.channels_last), FILT[ratio], g, ratio, up)
            ok = ok and bw(yi, y[i:i + 1].contiguous(memory_format=torch.channels_last)) == 0
    gate(f"B.batch_max.r{ratio}", ok, f"N = {n} images 0 / {n // 2} / {n - 1} bitwise the single-image launch")
    del x, y
torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------- R: rejections
class Spy:
    """Replaces BOTH extensions' `run` for the duration and counts the calls that reach them (api._run looks the
    attribute up per call, so a request refused in Python never increments it)."""
    def __enter__(self):
        self.calls = 0
        self.orig = {e: e.run for e in (EXT1, EXTP)}
        for e in (EXT1, EXTP):
            def wrapper(*a, _orig=e.run, **k):
                self.calls += 1
                return _orig(*a, **k)
            e.run = wrapper
        return self

    def __exit__(self, *e):
        for ext, orig in self.orig.items():
            ext.run = orig
        return False


def raises(fn):
    try:
        fn()
    except Exception as ex:      # noqa: BLE001 -- the gate inspects the type
        torch.cuda.synchronize()
        return ex
    torch.cuda.synchronize()
    return None


def rejected(name, fn, expect_calls, *words, exc_type=UnsupportedOperation):
    """``fn`` raises ``exc_type`` whose message carries every word, and the extensions' `run` saw exactly
    ``expect_calls`` calls (0 = refused on the host before any launch)."""
    with Spy() as sp:
        ex = raises(fn)
    msg = str(ex) if ex is not None else "no exception"
    gate(f"R.{name}.raises", isinstance(ex, exc_type) and all(w in msg for w in words),
         f"{type(ex).__name__ if ex is not None else 'nothing raised'}: {msg[:160]!r} (expected {exc_type.__name__} naming {words})")
    gate(f"R.{name}.launches", sp.calls == expect_calls, f"ext.run reached {sp.calls} times ({expect_calls} expected)")


ORIG_RUN = (EXT1.run, EXTP.run)
x1 = cl(2, 128, 16, 16, torch.bfloat16, seed=1); g1 = gain_of(128, 2)
x2 = cl(2, 48, 8, 8, torch.bfloat16, seed=3); g2 = gain_of(48, 4)            # ratio-2 up: 48 -> 24
with torch.no_grad():
    ref1 = api.resample(x1, KER4, g1, 1, True)
    ref2 = api.resample(x2, KER3, g2, 2, True)
# channel rules
rejected("c1500_bf16_r1", lambda: api.resample(cl(2, 1500, 8, 8, torch.bfloat16, 3), KER4, None, 1, True), 0, "Unsupported channel count", "1500", "64")
rejected("c1520_fp32_r1", lambda: api.resample(cl(2, 1520, 8, 8, torch.float32, 3), KER4, None, 1, True), 0, "Unsupported channel count", "1520", "32")
rejected("c48_fp32_r1", lambda: api.resample(cl(2, 48, 8, 8, torch.float32, 3), KER4, None, 1, True), 0, "Unsupported channel count", "48", "32")
rejected("narrow20_r2_up", lambda: api.resample(cl(2, 40, 8, 8, torch.bfloat16, 3), KER3, gain_of(40, 5), 2, True), 0, "narrow side", "20", "8")
rejected("narrow20_r2_down", lambda: api.resample(cl(2, 20, 8, 8, torch.bfloat16, 3), KER3, gain_of(20, 5), 2, False), 0, "narrow side", "20", "8")
rejected("narrow18_r4_fp32", lambda: api.resample(cl(2, 72, 8, 8, torch.float32, 3), KER3, gain_of(72, 5), 4, True), 0, "narrow side", "18", "4")
rejected("c50_not_divisible_r4", lambda: api.resample(cl(2, 50, 8, 8, torch.bfloat16, 3), KER3, gain_of(50, 5), 4, True), 0, "50", "not divisible", "4")
rejected("c1500_r2_up_is_not_r1", lambda: api.resample(cl(2, 1500, 8, 8, torch.bfloat16, 3), KER3, gain_of(1500, 5), 2, True), 0, "narrow side", "750")
# ratio
rejected("ratio3", lambda: api.resample(x2, KER3, g2, 3, True), 0, "channel ratio", "3")
rejected("ratio0", lambda: api.resample(x1, KER4, g1, 0, True), 0, "channel ratio")
rejected("ratio_bool", lambda: api.resample(x1, KER4, g1, True, True), 0, "channel ratio")
rejected("ratio_str", lambda: api.resample(x2, KER3, g2, "2", True), 0, "channel ratio")
rejected("ratio_float", lambda: api.resample(x2, KER3, g2, 2.0, True), 0, "channel ratio")
# gains
rejected("gain_scalar_r1", lambda: api.resample(x1, KER4, torch.ones(1, device=dev), 1, True), 0, "channel_gain", "128")
rejected("gain_scalar_r2", lambda: api.resample(x2, KER3, torch.ones(1, device=dev), 2, True), 0, "channel_gain", "48")
rejected("poly_without_gain", lambda: api.resample(x2, KER3, None, 2, True), 0, "channel_gain", "required", "polyphase")
rejected("poly_without_gain_r4_down", lambda: api.resample(cl(2, 8, 8, 8, torch.bfloat16, 6), KER3, None, 4, False), 0, "channel_gain", "required")
rejected("gain_length_r1", lambda: api.resample(x1, KER4, g1[:-1].contiguous(), 1, True), 0, "channel_gain", "128")
rejected("gain_length_r2_out", lambda: api.resample(x2, KER3, gain_of(24, 7), 2, True), 0, "channel_gain", "48")     # the OUTPUT width is wrong
rejected("gain_bf16", lambda: api.resample(x1, KER4, g1.to(torch.bfloat16), 1, True), 0, "channel_gain")
rejected("gain_noncontig", lambda: api.resample(x2, KER3, gain_of(96, 8)[::2], 2, True), 0, "channel_gain")
rejected("gain_cpu", lambda: api.resample(x2, KER3, g2.cpu(), 2, True), 0, "channel_gain")
# filters
rejected("filter_3x3_for_r1", lambda: api.resample(x1, KER3, None, 1, True), 0, "filter", "4x4")
rejected("filter_4x4_for_r2", lambda: api.resample(x2, KER4, g2, 2, True), 0, "filter", "3x3")
rejected("filter_grad", lambda: api.resample(x1, KER4.clone().requires_grad_(True), None, 1, True), 0, "filter")
rejected("filter_cpu", lambda: api.resample(x2, KER3.cpu(), g2, 2, True), 0, "filter")
rejected("filter_fp64", lambda: api.resample(x1, KER4.double(), None, 1, True), 0, "filter")
rejected("filter_noncontig", lambda: api.resample(x2, KER3.t(), g2, 2, True), 0, "filter")
# x layout / device / dtype / rank / batch
rejected("fp16_x", lambda: api.resample(x1.half(), KER4, None, 1, True), 0, "bf16 or fp32")
rejected("nchw_x_r1", lambda: api.resample(x1.contiguous(), KER4, None, 1, True), 0, "channels_last")
rejected("nchw_x_r2", lambda: api.resample(x2.contiguous(), KER3, g2, 2, True), 0, "channels_last")
off = torch.empty(2 * 128 * 16 * 16 + 1, dtype=torch.bfloat16, device=dev)[1:].view(2, 16, 16, 128).permute(0, 3, 1, 2)
rejected("offset_view_r1", lambda: api.resample(off, KER4, None, 1, True), 0, "16-byte")
off2 = torch.empty(2 * 48 * 8 * 8 + 1, dtype=torch.bfloat16, device=dev)[1:].view(2, 8, 8, 48).permute(0, 3, 1, 2)
rejected("offset_view_r2", lambda: api.resample(off2, KER3, g2, 2, True), 0, "16-byte")
rejected("cpu_x", lambda: api.resample(x1.cpu(), KER4, None, 1, True), 0, "CUDA")
rejected("rank3_x", lambda: api.resample(x1[0], KER4, None, 1, True), 0, "rank 4")
rejected("odd_down_r1", lambda: api.resample(cl(2, 128, 7, 8, torch.bfloat16, 6), KER4, None, 1, False), 0, "even")
rejected("odd_down_r2", lambda: api.resample(cl(2, 24, 8, 7, torch.bfloat16, 6), KER3, gain_of(24, 9), 2, False), 0, "even")
rejected("batch_limit_r1", lambda: api.resample(torch.empty(65536, 64, 2, 2, dtype=torch.bfloat16, device=dev).contiguous(memory_format=torch.channels_last), KER4, None, 1, True), 0, "65535")
rejected("batch_limit_r2", lambda: api.resample(torch.empty(65536, 8, 2, 2, dtype=torch.bfloat16, device=dev).contiguous(memory_format=torch.channels_last), KER3, gain_of(8, 1), 2, False), 0, "65535")
# the VJP's shape rules
rejected("vjp_shape_mismatch_r1", lambda: api.explicit_vjp(x1, KER4, (2, 128, 16, 16), None, 1, True), 0, "VJP shape mismatch", "(2, 128, 32, 32)")
rejected("vjp_shape_mismatch_r2", lambda: api.explicit_vjp(x2, KER3, (2, 48, 8, 8), g2, 2, True), 0, "VJP shape mismatch", "(2, 24, 16, 16)")
rejected("vjp_wrong_ratio", lambda: api.explicit_vjp(cl(2, 24, 16, 16, torch.bfloat16, 5), KER3, (2, 48, 8, 8), g2, 4, True), 0, "12")   # 48 / 4 = 12 channels expected
rejected("vjp_gain_length_r2", lambda: api.explicit_vjp(cl(2, 24, 16, 16, torch.bfloat16, 5), KER3, (2, 48, 8, 8), gain_of(24, 7), 2, True), 0, "channel_gain", "48")
rejected("vjp_without_gain_r2", lambda: api.explicit_vjp(cl(2, 24, 16, 16, torch.bfloat16, 5), KER3, (2, 48, 8, 8), None, 2, True), 0, "channel_gain", "required")
rejected("vjp_input_rank", lambda: api.explicit_vjp(x1, KER4, (2, 128, 16), None, 1, True), 0, "rank 4")
rejected("vjp_input_nonpositive", lambda: api.explicit_vjp(x1, KER4, (2, 128, 0, 16), None, 1, True), 0, "positive")
rejected("vjp_input_odd_down", lambda: api.explicit_vjp(cl(2, 48, 4, 4, torch.bfloat16, 5), KER3, (2, 24, 7, 8), gain_of(24, 7), 2, False), 0, "even")
rejected("vjp_input_not_divisible", lambda: api.explicit_vjp(cl(2, 25, 16, 16, torch.bfloat16, 5), KER3, (2, 50, 8, 8), gain_of(50, 7), 4, True), 0, "50", "not divisible", "4")
rejected("vjp_narrow_r4", lambda: api.explicit_vjp(cl(2, 20, 16, 16, torch.bfloat16, 5), KER3, (2, 80, 8, 8), gain_of(80, 7), 4, True), 0, "narrow side", "20")


def input_vjp_r1(x, f, gain, ratio):
    xa = x.clone().requires_grad_(True)
    ga = None if gain is None else gain.clone().requires_grad_(True)
    y = api.resample(xa, f, ga, ratio, True)
    v = torch.ones_like(y).requires_grad_(True)
    dx, = torch.autograd.grad(y, xa, v, create_graph=True)
    explicit = api.explicit_vjp(v, f, xa.shape, ga, ratio, True)
    targets = [v] + ([] if ga is None else [ga])
    one = torch.autograd.grad(dx.float().square().sum(), targets)
    two = torch.autograd.grad(explicit.float().square().sum(), targets)
    return bw(dx, explicit) == 0 and all(bw(a,b)==0 for a,b in zip(one,two))
gate("second_order_r1", input_vjp_r1(x1,KER4,None,1), "ordinary input VJP and R1 backward equal the explicit route")
gate("second_order_r2", input_vjp_r1(x2,KER3,g2,2), "ordinary input VJP and R1 backward equal the explicit route")
gate("R.spy_restored", (EXT1.run, EXTP.run) == ORIG_RUN, "both extensions' run entries are restored")
with torch.no_grad():
    again1 = api.resample(x1, KER4, g1, 1, True); again2 = api.resample(x2, KER3, g2, 2, True)
gate("R.valid_after_rejections", bw(again1, ref1) == 0 and bw(again2, ref2) == 0, "valid calls after the rejections are bitwise the ones before")

# Differentiable backward dispatch: count actual numerical launches, not timings.
from unittest.mock import patch
from types import SimpleNamespace
for ratio in (1, 2, 4):
    for up in (False, True):
        for dtype in (torch.float32, torch.bfloat16):
            for gain_kind in (('missing', 'constant', 'trainable') if ratio == 1 else ('constant', 'trainable')):
                for need_x in (False, True):
                    need_gain = gain_kind == 'trainable'
                    tag = f'backward.r{ratio}.up{up}.{dtype}.{gain_kind}.x{need_x}'
                    x = cl(2, 64, 4, 4, dtype, 901).requires_grad_(need_x)
                    gain = None if gain_kind == 'missing' else gain_of(64, 902).requires_grad_(need_gain)
                    dy = cl(*out_shape(x.shape, ratio, up), dtype, 903).requires_grad_()
                    ctx = SimpleNamespace(saved_tensors=(x, FILT[ratio], gain), ratio=ratio, up=up,
                                          needs_input_grad=(need_x, False, need_gain, False, False))
                    # Direct context also covers 'neither', which autograd normally elides.
                    with patch.object(api._Resample, '_ordinary_backward', wraps=api._Resample._ordinary_backward) as ordinary, \
                         patch.object(api._ExplicitVJP, 'apply', wraps=api._ExplicitVJP.apply) as explicit, \
                         patch.object(api, '_run', wraps=api._run) as launches:
                        with torch.enable_grad():
                            result = api._Resample.backward(ctx, dy)
                        gate(tag + '.counts', ordinary.call_count == int(need_gain) and
                             explicit.call_count == int(need_x) and launches.call_count == int(need_gain)+int(need_x),
                             f'ordinary={ordinary.call_count} VJP={explicit.call_count} launches={launches.call_count}')
                    with torch.no_grad():
                        reference = api._Resample.backward(ctx, dy)
                    gate(tag + '.ordinary_values',
                         (result[0] is None if not need_x else within(rel(result[0], reference[0]), TOL[(ratio,dtype)])) and
                         (result[2] is None if not need_gain else bw(result[2],reference[2]) == 0),
                         'gain arithmetic bitwise unchanged; input uses existing VJP association')
                    if need_x or need_gain:
                        # Exercise the real autograd context as well as the focused dispatch probe.
                        targets = ([x] if need_x else []) + ([gain] if need_gain else [])
                        y = api.resample(x, FILT[ratio], gain, ratio, up)
                        real = torch.autograd.grad(y, targets, dy, create_graph=True)
                        expected = ([result[0]] if need_x else []) + ([result[2]] if need_gain else [])
                        gate(tag + '.autograd', all(bw(a,b)==0 for a,b in zip(real,expected)))
                        x64 = x.detach().double().requires_grad_()
                        g64 = None if gain is None else gain.detach().double().requires_grad_()
                        targets64 = ([x64] if need_x else []) + ([g64] if need_gain else [])
                        oracle_grads = torch.autograd.grad(oracle(x64,g64,ratio,up),targets64,dy.double())
                        limits = ([TOL[(ratio,dtype)]] if need_x else []) + ([DG_TOL[dtype]] if need_gain else [])
                        gate(tag + '.oracle', all(within(rel(a,b),tol) for a,b,tol in zip(real,oracle_grads,limits)))
                    if need_x:
                        explicit_dx = api.explicit_vjp(dy,FILT[ratio],x.shape,gain,ratio,up)
                        targets = [dy] + ([gain] if need_gain else [])
                        a = torch.autograd.grad(result[0].float().square().sum(), targets)
                        b = torch.autograd.grad(explicit_dx.float().square().sum(), targets)
                        gate(tag + '.R1', all(bw(aa,bb)==0 for aa,bb in zip(a,b)))
                    if need_gain:
                        try:
                            torch.autograd.grad(result[2].sum(), dy, create_graph=True)
                        except UnsupportedOperation:
                            gate(tag + '.higher_derivative_rejected', True)
                        else:
                            gate(tag + '.higher_derivative_rejected', False)
                    if need_x or need_gain:
                        with patch.object(api, '_run', side_effect=RuntimeError('injected kernel failure')) as failed:
                            try:
                                api._Resample.backward(ctx,dy)
                            except RuntimeError as error:
                                gate(tag + '.failure_propagates', str(error)=='injected kernel failure' and failed.call_count==1)
                            else: gate(tag + '.failure_propagates',False)

# ---------------------------------------------------------------------------------------------- A: the filters (package side)
gate("A.filters", abs(float(KER4.sum()) - 1) < 1e-6 and abs(float(KER3.sum()) - 1) < 1e-6
     and torch.allclose(KER3.cpu(), torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16)
     and torch.allclose(KER4.cpu(), torch.tensor(_np.outer([1., 3., 3., 1.], [1., 3., 3., 1.]) / 64, dtype=torch.float32)),
     f"4x4 = outer(conv([1,2,1],[1,1])) / 64 sum {float(KER4.sum()):.7f}, 3x3 = outer([1,2,1]) / 16 sum {float(KER3.sum()):.7f}")
gate("A.model_modules_absent", not blocked_imported(), str(blocked_imported()))
torch.cuda.synchronize()
sys.exit(G.finish())
