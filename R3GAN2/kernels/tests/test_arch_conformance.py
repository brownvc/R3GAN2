#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Architecture conformance battery ("retain all previous SM implementations"): ONE battery certifies
the four operation handles of EVERY architecture package on whatever device is present.

The device's compute capability selects the package (contract.arch_of); the battery declares its block descriptors
through tests/ffn_fixture.configure_cells (api.preflight), takes the handles from api.ready(dev) and gates them
directly against fp64 oracles written HERE in plain torch (never the kernels, never a recomputed fp32 forward for a
slope mask).  The same grids, oracles and tolerances apply on every architecture, so a
package is certified by the same evidence as the B200 reference.  Model-free (the model modules are blocked).

Sections and gates (the expected executed counts are printed by ``--plan [--arch sm89]`` without a GPU):
  preflight  the readiness accepts the three declared block descriptors                                 1
  spy        positive control: three admissible gconv / wgrad calls register launches on the spy           1
  gemm       M in {512, 2048, 8192, 32768} x (N, K) in {(3072, 1536), (1536, 3072), (2048, 1024),
             (1024, 2048), (1280, 640)} (--quick: M {512, 8192} x 3 pairs): per cell the rules
             (config_for L1 / L1N / L3 and tile_for deterministic, non-empty strings) and l1 / l1n / l3 /
             dx + residual / dx * slope(act) vs fp64 on the bf16-VALUED operands: relL2 <= REL_BF16 = 1e-2 (the bf16
             class: ONE bf16 rounding at the store is ~2^-9 relL2, the fp32 accumulation order below that),
             max |err| <= 2^-7 max |ref|, finite; the sign-bit slope proven on PLANTED -0 / +0 sites of the
             activation (alpha at -0, 1 at +0)                                                 6 per cell
             + 4 global refusals (config_for with N % 8 != 0, K % 8 != 0, an unknown variant; tile_for(0))
  gconv      res {8, 16, 32, 48, 64} x C {128, 384, 1024, 3072} x N {1, 2, 3, 8} (--quick: res {8, 16, 64} x
             C {128, 3072} x N {2, 3}): per cell ONE scope gate -- in_scope's verdict (deterministic) must
             match the kernel's acceptance: an in-scope cell runs gconv32_act / gconv32_dgrad_slope /
             gconv32_conv_slope (launches counted), an out-of-scope cell raises UnsupportedOperation from all
             three with ZERO calls into the extension -- plus, for in-scope cells, three numerics gates vs fp64
             grouped conv / conv_transpose (relL2 <= REL_BF16, max |err| <= 2^-7 max |ref|, the slope from the
             kernel's OWN bf16 activation by its sign bit, planted -0 / +0 sites) and, when the package declares
             DGRAD_STATS, two stats gates (db / ds of gconv32_dgrad_slope_stats vs fp64 sums of the STORED bf16
             dz1: relL2 <= REL_STATS = 1e-4; dz1 itself vs the oracle)               1 + 3 [+ 2] per cell
  wgrad      the same cells: per cell the rule gate (wgrad_config deterministic: the same string twice, or
             UnsupportedOperation twice) and the op gate (gconv_wgrad vs the fp64 conv2d weight-gradient oracle:
             relL2 <= REL_WGRAD = 1e-3, fp32 [C, 32, 3, 3] contiguous, finite; or, for a refused geometry, raises
             with ZERO extension calls)                                                          2 per cell
  keyed      the module-keyed weight-pack cache: keyed calls (the block's operands.l2_key) == unkeyed bitwise,
             before and after invalidate_caches(key) / invalidate_caches()                                1
  block      three whole blocks (1536 -> 3072 -> 1536, 96 groups, N = 4): (r16, noise, normal), (r8, no noise,
             fp32_out), (r32, noise, fp32_in) through api.ffn_forward_with_cache / backward / ffn_explicit_vjp
             + its backward vs tests/ffn_fixture.ReferenceBlock at fp64 with the same noise, with DOMINANCE over
             the native bf16 chain (relL2 <= 1.2 x native + 1e-4 and <= 2e-2 forward / 6e-2
             gradients): out, y1, y2, dx, dW1, dW2, dW3, d input_gain, d residual_gain, v_x, dv, the VJP's dW1 /
             dW2 / dW3 / gain grads, and ffn_forward == ffn_forward_with_cache bitwise           17 per cell
Expected executed counts (--plan): sm100 full 634 / quick 160; sm89 / sm86 / sm80 / sm120 (the same in_scope
rule, no stats) 634 / 160; sm90 (DGRAD_STATS) 778 / 180.  Every count is a pure function of the grid, the
package's in_scope rule and its DGRAD_STATS flag.  The routes record arch, cc, the device name, hardware_verified
(api.kernel_readiness) and the measured error maxima.
Structured result through tests/_gates.py; ends with "[ARCH] ALL GATES PASS" / "[ARCH] FAIL".
Usage (repo root, PYTHONPATH=.):  python R3GAN2/kernels/tests/test_arch_conformance.py [--quick] [--plan [--arch sm89]]
"""
import contextlib
import importlib
import math
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
_ARGS = sys.argv[1:] if __name__ == "__main__" else []
QUICK = "--quick" in _ARGS
PLAN = "--plan" in _ARGS


def _opt(flag, default):
    if flag in _ARGS:
        i = _ARGS.index(flag)
        if i + 1 < len(_ARGS):
            return _ARGS[i + 1]
    return default


ALPHA = 0.2
REL_BF16 = 1e-2            # bf16-class outputs vs fp64 on the bf16-valued operands (documented above)
REL_WGRAD = 1e-3           # the fp32 grouped weight gradient vs the fp64 oracle
REL_STATS = 1e-4           # fp32 db / ds sums of the stored bf16 dz1 vs fp64 sums of the same leaves
MAXERR_ULP = 2.0 ** -7     # max |err| <= 2^-7 max |ref| (bf16 half-ulp is 2^-9 relative)
ABS_CEIL, GRAD_CEIL = 2e-2, 6e-2          # certification ceilings (forward / gradients)
CHUNK = 2                  # images per fp64 oracle chunk (bounds the fp64 working set)
CIN, HID, CPG = 1536, 3072, 32
SEED = 20260918

M_FULL, M_QUICK = (512, 2048, 8192, 32768), (512, 8192)
NK_FULL = ((3072, 1536), (1536, 3072), (2048, 1024), (1024, 2048), (1280, 640))
NK_QUICK = ((3072, 1536), (1024, 2048), (1280, 640))
RES_FULL, RES_QUICK = (8, 16, 32, 48, 64), (8, 16, 64)
C_FULL, C_QUICK = (128, 384, 1024, 3072), (128, 3072)
N_FULL, N_QUICK = (1, 2, 3, 8), (2, 3)
BLOCK_CELLS = ((4, 16, True, "normal"), (4, 8, False, "fp32_out"), (4, 32, True, "fp32_in"))   # (N, res, noise, boundary)

GEMM_CELLS = [(M, N, K) for M in (M_QUICK if QUICK else M_FULL) for N, K in (NK_QUICK if QUICK else NK_FULL)]
GCONV_CELLS = [(n, c, r) for r in (RES_QUICK if QUICK else RES_FULL) for c in (C_QUICK if QUICK else C_FULL)
               for n in (N_QUICK if QUICK else N_FULL)]


def plan_counts(in_scope, dgrad_stats: bool) -> dict:
    """The expected number of executed checks: a pure function of the grids, in_scope and DGRAD_STATS."""
    n_in = sum(1 for n, c, r in GCONV_CELLS if in_scope(n, c, r, r))
    d = dict(preflight=1, spy=1, gemm=6 * len(GEMM_CELLS) + 4,
             gconv=len(GCONV_CELLS) + 3 * n_in + (2 * n_in if dgrad_stats else 0),
             wgrad=2 * len(GCONV_CELLS), keyed=1, block=17 * len(BLOCK_CELLS))
    d["total"] = sum(d.values())
    d["gconv_cells"], d["gconv_in_scope"], d["gemm_cells"] = len(GCONV_CELLS), n_in, len(GEMM_CELLS)
    return d


if PLAN:
    arch = _opt("--arch", "sm100")
    pkg = importlib.import_module(f"R3GAN2.kernels.{arch}")
    gc = importlib.import_module(f"R3GAN2.kernels.{arch}.grouped_conv")
    counts = plan_counts(gc.in_scope, bool(pkg.DGRAD_STATS))
    print(f"[ARCH plan] arch {arch} quick={QUICK} DGRAD_STATS={bool(pkg.DGRAD_STATS)}: " +
          ", ".join(f"{k} {v}" for k, v in counts.items()))
    sys.exit(0)

from pytest_model_independence import install_blocker   # noqa: E402
install_blocker()                                        # the model modules are unimportable from here on
import torch                                             # noqa: E402
import torch.nn.functional as F                          # noqa: E402  (the ORACLES only; never the package)
from torch.nn.grad import conv2d_weight                  # noqa: E402
from _gates import Gates, finite, within                 # noqa: E402
from ffn_fixture import (make_params, make_gains, cl as _cl, bw, rel_l2 as rel, zero_grads, grads_of,   # noqa: E402
                         ReferenceBlock, NoiseCapture, cell_of, configure_cells)
from ffn_fixture import capture_activations, assert_cache_signs, slope_tensor
from R3GAN2.kernels import api as K                       # noqa: E402
from R3GAN2.kernels import contract as C                  # noqa: E402
from R3GAN2.kernels import operands as _fo                # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation as U   # noqa: E402

dev = torch.device("cuda", torch.cuda.current_device())
CC = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
ARCH = C.arch_of(CC)
GATES = Gates("test_arch_conformance", tag="ARCH", verbose=True)
gate = GATES.gate
ERRMAX: dict = {}


def cl(n, c, h, w, seed=0, dtype=torch.bfloat16, scale=1.0):
    return _cl(n, c, h, w, seed=seed, device=dev, dtype=dtype, scale=scale)


def note_err(kind: str, value: float) -> None:
    ERRMAX[kind] = max(ERRMAX.get(kind, 0.0), float(value))


def raises_u(fn):
    """(raised UnsupportedOperation, message)"""
    try:
        fn()
    except U as ex:
        return True, str(ex)
    except Exception as ex:                                            # noqa: BLE001
        return False, f"raised {type(ex).__name__}: {str(ex)[:120]}"
    return False, "did not raise"


def maxabs_ok(got64: torch.Tensor, ref64: torch.Tensor) -> tuple:
    err = float((got64 - ref64).abs().max())
    bound = MAXERR_ULP * float(ref64.abs().max())
    return err <= bound + 1e-12, err, bound


def slope64(src: torch.Tensor) -> torch.Tensor:
    """The sign-bit slope of a bf16 source in fp64: alpha where the sign bit is set (-0 included), else 1."""
    return torch.where(torch.signbit(src), torch.full((), ALPHA, dtype=torch.float64, device=src.device),
                       torch.ones((), dtype=torch.float64, device=src.device))


def lrelu64(y: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.signbit(y), y * ALPHA, y)


def storage_flat(t: torch.Tensor, channels_last: bool) -> torch.Tensor:
    """The flat STORAGE-order view of a tensor: the NHWC order of a channels_last NCHW tensor (its permute is
    contiguous, so this is a view that writes through), or the plain flat view of a contiguous tensor."""
    return t.permute(0, 2, 3, 1).view(-1) if channels_last else t.view(-1)


def plant_zeros(t: torch.Tensor, seed: int, channels_last: bool, count: int = 64) -> tuple:
    """Write ``count`` -0.0 and ``count`` +0.0 sites into a bf16 tensor in place through its storage-order view;
    returns the two index tensors (into storage_flat(t, channels_last))."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(t.numel(), generator=g)[: 2 * count]
    neg, pos = idx[:count].to(t.device), idx[count:].to(t.device)
    flat = storage_flat(t, channels_last)
    flat[neg] = torch.tensor(-0.0, dtype=t.dtype, device=t.device)
    flat[pos] = torch.tensor(0.0, dtype=t.dtype, device=t.device)
    return neg, pos


def planted_ok(got_flat: torch.Tensor, ref_flat: torch.Tensor, sites: torch.Tensor) -> bool:
    """At the planted sites (indices into the SAME storage order for both flats) the kernel's value must be within
    2^-6 |ref| + 1e-3 max|ref| of the sign-bit reference (a wrong slope convention is off by a factor 5 there)."""
    g = got_flat.double()[sites]
    r = ref_flat[sites]
    return bool(((g - r).abs() <= 2.0 ** -6 * r.abs() + 1e-3 * float(ref_flat.abs().max())).all())


class LaunchSpy:
    """Counts EVERY call into the extension modules behind the gconv / wgrad handles (every public callable of the
    module objects api.ready(dev).gconv.ext() / .wgrad.build_extension() return, queries included): an out-of-scope
    request must raise before any of them; an admissible one must reach at least one."""
    def __init__(self, *modules):
        self.mods = []
        for m in modules:
            if all(m is not x for x in self.mods):
                self.mods.append(m)
        self.count = 0
        self._saved = []

    def __enter__(self):
        self.count = 0
        for m in self.mods:
            for name in dir(m):
                if name.startswith("_"):
                    continue
                orig = getattr(m, name)
                if not callable(orig) or isinstance(orig, type):
                    continue

                def wrapped(*a, _orig=orig, **k):
                    self.count += 1
                    return _orig(*a, **k)
                self._saved.append((m, name, orig))
                setattr(m, name, wrapped)
        return self

    def __exit__(self, *exc):
        for m, name, orig in reversed(self._saved):
            setattr(m, name, orig)
        self._saved.clear()
        return False


# ============================================================================================== preflight
BLOCK_PARAMS = [make_params(CIN, HID, groups=HID // CPG, noise=nz, device=dev, seed=100 + i, boundary=bd)
                for i, (n, r, nz, bd) in enumerate(BLOCK_CELLS)]
BLOCK_SPECS = [cell_of((n, CIN, r, r), p) for (n, r, nz, bd), p in zip(BLOCK_CELLS, BLOCK_PARAMS)]
R = configure_cells(*BLOCK_SPECS)
status = K.kernel_readiness(dev)
GATES.route("arch", ARCH); GATES.route("cc", CC); GATES.route("device", torch.cuda.get_device_name(dev))
GATES.route("hardware_verified", bool(status.get("hardware_verified"))); GATES.route("quick", QUICK)
GATES.route("dgrad_stats", bool(R.dgrad_stats))
print(f"[ARCH] {ARCH} cc {CC} {torch.cuda.get_device_name(dev)} hardware_verified={status.get('hardware_verified')} "
      f"dgrad_stats={R.dgrad_stats} quick={QUICK}", flush=True)
gate("preflight.accepts_the_declared_blocks", R.training and R.arch == ARCH and all(s in R.specs for s in BLOCK_SPECS),
     f"arch {R.arch} training {R.training} specs {len(R.specs)}")
GC, GW = R.gconv, R.wgrad


def _wgrad_modules(gw) -> list:
    """The extension module object(s) the wgrad handle launches through.  Every package memoizes its handle, but
    the loader returns a FRESH module object per call and sm100's build_extension() is not memoized: there the
    WgradSm100 wrapper (grouped_wgrad._kernels()) owns the module its run() calls, so that object is wrapped too
    (a spy on the wrong object counts nothing; the positive control below proves each handle registers)."""
    mods = [gw.build_extension()]
    k = getattr(gw, "_kernels", None)
    if callable(k):
        owned = getattr(k(), "_ext", None)
        if owned is not None:
            mods.append(owned)
    return mods


EXT_MODULES = (GC.ext(), *_wgrad_modules(GW))
EXPECTED = plan_counts(GC.in_scope, bool(R.dgrad_stats))
GATES.route("expected_executed", EXPECTED["total"])

# ============================================================================================== spy positive control
def weight(C, seed):
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return (torch.randn(C, 32, 3, 3, generator=g, device=dev) / math.sqrt(288.0)).to(torch.bfloat16)


xs, ws = cl(4, 128, 16, 16, seed=1), weight(128, 2)
with LaunchSpy(*EXT_MODULES) as spy:
    a_s = GC.gconv32_act(xs, ws, ALPHA)
    n_act = spy.count
    GC.gconv32_dgrad_slope(xs, ws, a_s, ALPHA)
    n_dgrad = spy.count - n_act
    GW.gconv_wgrad(xs, xs)
    n_wgrad = spy.count - n_act - n_dgrad
    torch.cuda.synchronize()
gate("spy.positive_control", n_act >= 1 and n_dgrad >= 1 and n_wgrad >= 1,
     f"extension calls: act {n_act}, dgrad_slope {n_dgrad}, wgrad {n_wgrad} (each handle must register >= 1; "
     f"a zero means the spy wraps a module object the handle does not launch through)")
del xs, ws, a_s

# ============================================================================================== gemm
def nhwc(M, K, seed, dtype=torch.bfloat16):
    """An NHWC bf16 [M / 64, 8, 8, K] contiguous activation (every M of the grid is a multiple of 64)."""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return torch.randn(M // 64, 8, 8, K, generator=g, device=dev).to(dtype).contiguous()


def vec(n, seed, scale=1.0):
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return (torch.randn(n, generator=g, device=dev) * scale).contiguous()


def gemm_gate(name, out, ref64, expect_shape, sites=None):
    ok_shape = tuple(out.shape) == tuple(expect_shape) and out.dtype is torch.bfloat16 and out.is_contiguous()
    o64 = out.double().reshape(ref64.shape)
    r = rel(o64, ref64)
    okm, err, bound = maxabs_ok(o64, ref64)
    okp = True if sites is None else planted_ok(out.reshape(-1), ref64.reshape(-1), sites)   # both NHWC / [M, N] flat
    note_err(name.split(".")[0], r)
    gate(name, ok_shape and finite(out) and within(r, REL_BF16) and okm and okp,
         f"relL2 {r:.3e} maxerr {err:.3e} (bound {bound:.3e}) shape_ok {ok_shape} planted_ok {okp}")


for ci, (M, N, Kd) in enumerate(GEMM_CELLS):
    n_img = M // 64
    # the rules: deterministic strings for the three forward variants and the dx tile
    picks = {}
    for v in ("L1", "L1N", "L3"):
        picks[v] = (R.config_for(v, M, N, Kd), R.config_for(v, M, N, Kd))
    picks["DX"] = (R.tile_for(M), R.tile_for(M))
    gate(f"gemm.rules.M{M}.N{N}.K{Kd}",
         all(isinstance(a, str) and a and a == b for a, b in picks.values()),
         " ".join(f"{k}={a!r}" for k, (a, b) in picks.items()))
    if ci == 0:
        GATES.route("gemm_configs_first_cell", {k: a for k, (a, b) in picks.items()})
    # operands (bf16-valued; the oracle promotes the SAME values to fp64)
    x = nhwc(M, Kd, seed=SEED + ci)
    w = (vec(N * Kd, seed=SEED + 10 + ci) / math.sqrt(Kd)).to(torch.bfloat16).reshape(N, Kd).contiguous()
    bias, scale, noise = vec(N, SEED + 20 + ci), vec(N, SEED + 30 + ci, 0.5), vec(M, SEED + 40 + ci)
    resid = nhwc(M, N, seed=SEED + 50 + ci)
    x64, w64 = x.double().reshape(M, Kd), w.double()
    acc = x64 @ w64.t()
    # l1
    out = R.gemm_fwd.l1(x, w, bias)
    gemm_gate(f"gemm.l1.M{M}.N{N}.K{Kd}", out, lrelu64(acc + bias.double()), (n_img, 8, 8, N))
    # l1n
    out = R.gemm_fwd.l1n(x, w, bias, noise, scale)
    gemm_gate(f"gemm.l1n.M{M}.N{N}.K{Kd}", out, lrelu64(acc + bias.double() + noise.double()[:, None] * scale.double()[None, :]), (n_img, 8, 8, N))
    # l3
    out = R.gemm_fwd.l3(x, w, resid)
    gemm_gate(f"gemm.l3.M{M}.N{N}.K{Kd}", out, acc + resid.double().reshape(M, N), (n_img, 8, 8, N))
    del acc, x64
    # dx: dY [M, K] @ W [K, N] (W in the forward orientation [Cout = K, Cin = N], RowMajor B)
    dY = nhwc(M, Kd, seed=SEED + 60 + ci)
    Wb = (vec(Kd * N, seed=SEED + 70 + ci) / math.sqrt(Kd)).to(torch.bfloat16).reshape(Kd, N).contiguous()
    acc = dY.double().reshape(M, Kd) @ Wb.double()
    out = R.gemm_bwd.dx(dY, Wb, residual=resid)
    gemm_gate(f"gemm.dxr.M{M}.N{N}.K{Kd}", out, acc + resid.double().reshape(M, N), (n_img, 8, 8, N))
    act = nhwc(M, N, seed=SEED + 80 + ci)
    neg, pos = plant_zeros(act, seed=SEED + 90 + ci, channels_last=False)
    out = R.gemm_bwd.dx(dY, Wb, act=act)
    gemm_gate(f"gemm.dxs.M{M}.N{N}.K{Kd}", out, acc * slope64(act.reshape(M, N)), (n_img, 8, 8, N), sites=torch.cat([neg, pos]))
    del x, w, resid, dY, Wb, act, acc, out
torch.cuda.empty_cache()

# global refusals of the GEMM rules
ok1, m1 = raises_u(lambda: R.config_for("L1", 512, 3076, 1536))
gate("gemm.rules.refuse_N_not_multiple_of_8", ok1, m1[:100])
ok2, m2 = raises_u(lambda: R.config_for("L1N", 512, 3072, 1540))
gate("gemm.rules.refuse_K_not_multiple_of_8", ok2, m2[:100])
ok3, m3 = raises_u(lambda: R.config_for("L2", 512, 3072, 1536))
gate("gemm.rules.refuse_unknown_variant", ok3, m3[:100])
try:
    R.tile_for(0)
    ok4, m4 = False, "did not raise"
except Exception as ex:                                            # noqa: BLE001
    ok4, m4 = isinstance(ex, (U, ValueError)), f"{type(ex).__name__}: {str(ex)[:80]}"
gate("gemm.rules.refuse_tile_for_M0", ok4, m4)

# ============================================================================================== gconv / wgrad
G64 = {}


def conv64(x: torch.Tensor, w: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """fp64 grouped 3x3 conv (or its transpose) of a bf16 channels_last activation, chunked over images; NCHW fp64."""
    C = x.shape[1]
    w64 = w.double().contiguous()
    outs = []
    for i in range(0, x.shape[0], CHUNK):
        xi = x[i:i + CHUNK].double().contiguous()
        if transpose:
            outs.append(F.conv_transpose2d(xi, w64, padding=1, groups=C // 32))
        else:
            outs.append(F.conv2d(xi, w64, padding=1, groups=C // 32))
    return torch.cat(outs, 0)


def wgrad64(a1: torch.Tensor, dz2: torch.Tensor) -> torch.Tensor:
    """fp64 grouped 3x3 weight gradient, accumulated over image chunks in fp64; [C, 32, 3, 3]."""
    C = a1.shape[1]
    dw = torch.zeros(C, 32, 3, 3, dtype=torch.float64, device=dev)
    for i in range(0, a1.shape[0], CHUNK):
        dw += conv2d_weight(a1[i:i + CHUNK].double().contiguous(), (C, 32, 3, 3), dz2[i:i + CHUNK].double().contiguous(),
                            padding=1, groups=C // 32)
    return dw


def gconv_gate(name, out, ref64, like, sites=None, rel_tol=REL_BF16):
    ok_shape = (tuple(out.shape) == tuple(like.shape) and out.dtype is torch.bfloat16
                and out.is_contiguous(memory_format=torch.channels_last))
    o64 = out.double()
    r = rel(o64, ref64)
    okm, err, bound = maxabs_ok(o64, ref64)
    okp = True if sites is None else planted_ok(out.permute(0, 2, 3, 1).reshape(-1), ref64.permute(0, 2, 3, 1).reshape(-1), sites)
    note_err(name.split(".")[1], r)
    gate(name, ok_shape and finite(out) and within(r, rel_tol) and okm and okp,
         f"relL2 {r:.3e} maxerr {err:.3e} (bound {bound:.3e}) shape_ok {ok_shape} planted_ok {okp}")


for ci, (n, Cc, r) in enumerate(GCONV_CELLS):
    tag = f"N{n}.C{Cc}.r{r}"
    x = cl(n, Cc, r, r, seed=SEED + 200 + ci)
    w = weight(Cc, seed=SEED + 300 + ci)
    dz2 = cl(n, Cc, r, r, seed=SEED + 400 + ci)
    src = cl(n, Cc, r, r, seed=SEED + 500 + ci)
    verdict = GC.in_scope(n, Cc, r, r)
    same = GC.in_scope(n, Cc, r, r) == verdict
    if verdict:
        with LaunchSpy(*EXT_MODULES) as spy:
            a1 = GC.gconv32_act(x, w, ALPHA)
            c1 = spy.count
            a1s = a1.clone(memory_format=torch.channels_last)
            neg1, pos1 = plant_zeros(a1s, seed=SEED + 600 + ci, channels_last=True)
            dz1 = GC.gconv32_dgrad_slope(dz2, w, a1s, ALPHA)
            c2 = spy.count
            neg2, pos2 = plant_zeros(src, seed=SEED + 700 + ci, channels_last=True)
            q = GC.gconv32_conv_slope(x, w, src, ALPHA)
            c3 = spy.count
            torch.cuda.synchronize()
        gate(f"gconv.scope.{tag}", same and c1 >= 1 and c2 > c1 and c3 > c2,
             f"in_scope True (deterministic {same}); extension calls act {c1} dgrad {c2 - c1} conv_slope {c3 - c2}")
        # numerics vs fp64 on the bf16-valued operands
        ref_act = lrelu64(conv64(x, w))
        gconv_gate(f"gconv.act.{tag}", a1, ref_act, x)
        del ref_act
        ref_dz1 = conv64(dz2, w, transpose=True) * slope64(a1s.contiguous())
        gconv_gate(f"gconv.dgrad_slope.{tag}", dz1, ref_dz1, x, sites=torch.cat([neg1, pos1]))
        ref_q = conv64(x, w) * slope64(src.contiguous())
        gconv_gate(f"gconv.conv_slope.{tag}", q, ref_q, x, sites=torch.cat([neg2, pos2]))
        del ref_q, q
        if R.dgrad_stats:
            noise = vec(n * r * r, SEED + 800 + ci)
            dz1s, db, ds = GC.gconv32_dgrad_slope_stats(dz2, w, a1s, ALPHA, noise, True, True, None)
            dz1n, dbn, dsn = GC.gconv32_dgrad_slope_stats(dz2, w, a1s, ALPHA, None, True, False, None)
            leaves = dz1s.double().sum(dim=(0, 2, 3))
            leaves_n = dz1n.double().sum(dim=(0, 2, 3))
            rdz = rel(dz1s.double(), ref_dz1)
            rdb, rdbn = rel(db.double(), leaves), rel(dbn.double(), leaves_n)
            note_err("stats", max(rdb, rdbn))
            gate(f"gconv.stats_db.{tag}",
                 finite(dz1s, db, dz1n, dbn) and within(rdz, REL_BF16) and within(rdb, REL_STATS) and within(rdbn, REL_STATS)
                 and tuple(db.shape) == (Cc,) and tuple(dbn.shape) == (Cc,),
                 f"dz1 relL2 {rdz:.3e} db relL2 {rdb:.3e} (no-noise form {rdbn:.3e}); dz1 stats-vs-plain differing words {bw(dz1s, dz1)}")
            noise4 = noise.double().reshape(n, 1, r, r)
            ds_ref = (dz1s.double() * noise4).sum(dim=(0, 2, 3))
            rds = rel(ds.double(), ds_ref)
            note_err("stats", rds)
            gate(f"gconv.stats_ds.{tag}", finite(ds) and within(rds, REL_STATS) and tuple(ds.shape) == (Cc,),
                 f"ds relL2 {rds:.3e}; the want_ds=False form returned ds as {type(dsn).__name__} (recorded, not gated)")
            del dz1s, db, ds, dz1n, dbn, noise
        del ref_dz1, a1, a1s, dz1
    else:
        with LaunchSpy(*EXT_MODULES) as spy:
            r1, m1 = raises_u(lambda x=x, w=w: GC.gconv32_act(x, w, ALPHA))
            r2, m2 = raises_u(lambda dz2=dz2, w=w, src=src: GC.gconv32_dgrad_slope(dz2, w, src, ALPHA))
            r3, m3 = raises_u(lambda x=x, w=w, src=src: GC.gconv32_conv_slope(x, w, src, ALPHA))
        gate(f"gconv.scope.{tag}", same and r1 and r2 and r3 and spy.count == 0,
             f"in_scope False (deterministic {same}); raised {r1}/{r2}/{r3}; extension calls {spy.count}; {m1[:90]}")
    # wgrad: rule + op
    v1, v2 = raises_u(lambda: GW.wgrad_config(n, Cc, r, r)), raises_u(lambda: GW.wgrad_config(n, Cc, r, r))
    if not v1[0]:
        cfg1, cfg2 = GW.wgrad_config(n, Cc, r, r), GW.wgrad_config(n, Cc, r, r)
        gate(f"wgrad.rule.{tag}", isinstance(cfg1, str) and cfg1 and cfg1 == cfg2 and not v2[0], f"{cfg1!r} / {cfg2!r}")
        with LaunchSpy(*EXT_MODULES) as spy:
            dw = GW.gconv_wgrad(x, dz2)
            torch.cuda.synchronize()
        ref = wgrad64(x, dz2)
        rw = rel(dw.double(), ref)
        note_err("wgrad", rw)
        gate(f"wgrad.op.{tag}", spy.count >= 1 and finite(dw) and within(rw, REL_WGRAD) and tuple(dw.shape) == (Cc, 32, 3, 3)
             and dw.dtype is torch.float32 and dw.is_contiguous(),
             f"{cfg1} relL2 {rw:.3e} extension calls {spy.count} shape {tuple(dw.shape)} {dw.dtype}")
        del dw, ref
    else:
        gate(f"wgrad.rule.{tag}", v1[0] and v2[0] and v1[1] == v2[1], f"refused twice: {v1[1][:90]}")
        with LaunchSpy(*EXT_MODULES) as spy:
            rr, mm = raises_u(lambda x=x, dz2=dz2: GW.gconv_wgrad(x, dz2))
        gate(f"wgrad.op.{tag}", rr and spy.count == 0, f"raised {rr} extension calls {spy.count}; {mm[:90]}")
    del x, w, dz2, src
    torch.cuda.empty_cache()

# ============================================================================================== keyed pack cache
pk = make_params(8, 128, device=dev, seed=SEED + 900)
keyk = _fo.l2_key(pk)                                    # exactly what the block hands the L2 ops: (L2Key, config)
xk = cl(4, 128, 16, 16, seed=SEED + 901)
wk = (pk.W2.detach() / math.sqrt(288.0)).to(torch.bfloat16)
refk = GC.gconv32_act(xk, wk, ALPHA)
k1 = GC.gconv32_act(xk, wk, ALPHA, key=keyk)
k2 = GC.gconv32_act(xk, wk, ALPHA, key=keyk)
d1 = GC.gconv32_dgrad_slope(xk, wk, refk, ALPHA, key=keyk)
d0 = GC.gconv32_dgrad_slope(xk, wk, refk, ALPHA)
GC.invalidate_caches(keyk)
k3 = GC.gconv32_act(xk, wk, ALPHA, key=keyk)
GC.invalidate_caches()
k4 = GC.gconv32_act(xk, wk, ALPHA, key=keyk)
gate("keyed.pack_cache_bitwise", bw(k1, refk) == 0 and bw(k2, refk) == 0 and bw(k3, refk) == 0 and bw(k4, refk) == 0 and bw(d1, d0) == 0,
     f"differing words {bw(k1, refk)}/{bw(k2, refk)}/{bw(k3, refk)}/{bw(k4, refk)} dgrad {bw(d1, d0)}")
del pk, xk, wk, refk, k1, k2, k3, k4, d1, d0
torch.cuda.empty_cache()

# ============================================================================================== whole blocks
def dominated(err_fused, err_native, ceil):
    return within(err_fused, ceil) and math.isfinite(err_native) and err_fused <= 1.2 * err_native + 1e-4


def ref_arm(p, dtype, x, ig, rg, noise_col):
    ref = ReferenceBlock(p, dtype, requires_grad=True)
    gdt = torch.float64 if dtype is torch.float64 else torch.float32
    xr = x.detach().to(dtype).clone().requires_grad_(True)
    igr = ig.detach().to(gdt).clone().requires_grad_(True)
    rgr = rg.detach().to(gdt).clone().requires_grad_(True)
    out, cache = ref.forward_with_cache(xr, igr, rgr, noise_col)
    return ref, xr, igr, rgr, out, cache


def dom_gate(name, got, ref64, nat, ceil):
    e_f, e_n = rel(got, ref64), rel(nat, ref64)
    note_err("block", e_f)
    gate(name, dominated(e_f, e_n, ceil), f"fused {e_f:.3e} native {e_n:.3e} ceil {ceil:g}")


for bi, ((n, r, noise, boundary), p) in enumerate(zip(BLOCK_CELLS, BLOCK_PARAMS)):
    tag = f"r{r}.{'noise' if noise else 'nonoise'}.{boundary}"
    ig, rg = make_gains(CIN, dev, seed=bi, per_channel=True)
    xdt = torch.float32 if boundary == "fp32_in" else torch.bfloat16
    odt = torch.float32 if boundary == "fp32_out" else torch.bfloat16
    x = cl(n, CIN, r, r, seed=SEED + 1000 + bi, dtype=xdt)
    numel = n * r * r
    # --- fused forward + ordinary backward
    xk = x.clone().requires_grad_(True); igk = ig.clone().requires_grad_(True); rgk = rg.clone().requires_grad_(True)
    zero_grads(p)
    with NoiseCapture(numel) as nc, capture_activations() as acts:
        out_k, cache_k = K.ffn_forward_with_cache(xk, p, igk, rgk)
        assert_cache_signs(cache_k, acts)
    noise_col = nc.last if noise else None
    with (NoiseCapture(numel, fixed=noise_col) if noise else contextlib.nullcontext()):
        out_plain = K.ffn_forward(x, p, ig, rg)
    gate(f"block.forward_eq_forward_with_cache.{tag}", bw(out_plain, out_k.detach()) == 0, f"{bw(out_plain, out_k.detach())} differing words")
    g = cl(n, CIN, r, r, seed=SEED + 1100 + bi, dtype=odt)
    out_k.backward(g)
    gk = [xk.grad.detach().clone(), igk.grad.detach().clone(), rgk.grad.detach().clone()] + grads_of(p)
    # --- the fp64 oracle and the native bf16 chain, same noise
    o, xr, igr, rgr, out_r, cache_r = ref_arm(p, torch.float64, x, ig, rg, noise_col)
    out_r.backward(g.double(), retain_graph=True)          # the reference caches' y1 / y2 are graph nodes the VJP backward re-traverses
    gr = [xr.grad, igr.grad, rgr.grad, o.W1.grad, o.W2.grad, o.W3.grad]
    nat, xn, ign, rgn, out_n, cache_n = ref_arm(p, torch.bfloat16, x, ig, rg, noise_col)
    out_n.backward(g.to(torch.bfloat16), retain_graph=True)
    gn = [xn.grad, ign.grad, rgn.grad, nat.W1.grad, nat.W2.grad, nat.W3.grad]
    dom_gate(f"block.fwd.out.{tag}", out_k.detach(), out_r.detach(), out_n.detach(), ABS_CEIL)
    dom_gate(f"block.fwd.y1.{tag}", acts['y1'], cache_r["y1"].detach(), cache_n["y1"].detach(), ABS_CEIL)
    dom_gate(f"block.fwd.y2.{tag}", acts['y2'], cache_r["y2"].detach(), cache_n["y2"].detach(), ABS_CEIL)
    for name, a, b, c in zip(("dx", "dig", "drg", "dW1", "dW2", "dW3"), gk, gr, gn):
        dom_gate(f"block.bwd.{name}.{tag}", a, b.detach(), c.detach(), GRAD_CEIL)
    # --- the explicit VJP and its backward on the SAME caches
    v = cl(n, CIN, r, r, seed=SEED + 1200 + bi, dtype=odt)
    vdt = torch.float32 if boundary == "fp32_in" else torch.bfloat16          # v_x dtype
    gv = cl(n, CIN, r, r, seed=SEED + 1300 + bi, dtype=vdt)
    zero_grads(p); igk.grad = None; rgk.grad = None
    vk = v.clone().requires_grad_(True)
    vx_k = K.ffn_explicit_vjp(vk, cache_k)
    vx_k.backward(gv)
    vg_k = [vk.grad.detach().clone(), igk.grad.detach().clone(), rgk.grad.detach().clone()] + grads_of(p)
    for t in (o.W1, o.W2, o.W3, igr, rgr, nat.W1, nat.W2, nat.W3, ign, rgn):
        t.grad = None
    vr = v.double().requires_grad_(True)
    vx_r = o.explicit_vjp(vr, cache_r)
    vx_r.backward(gv.double())
    vg_r = [vr.grad, igr.grad, rgr.grad, o.W1.grad, o.W2.grad, o.W3.grad]
    vn = v.to(torch.bfloat16).requires_grad_(True)
    vx_n = nat.explicit_vjp(vn, cache_n)
    vx_n.backward(gv.to(torch.bfloat16))
    vg_n = [vn.grad, ign.grad, rgn.grad, nat.W1.grad, nat.W2.grad, nat.W3.grad]
    dom_gate(f"block.vjp.v_x.{tag}", vx_k.detach(), vx_r.detach(), vx_n.detach(), GRAD_CEIL)
    for name, a, b, c in zip(("dv", "dig", "drg", "dW1", "dW2", "dW3"), vg_k, vg_r, vg_n):
        dom_gate(f"block.vjpB.{name}.{tag}", a, b.detach(), c.detach(), GRAD_CEIL)
    del out_k, cache_k, out_r, cache_r, out_n, cache_n, vx_k, vx_r, vx_n, gk, gr, gn, vg_k, vg_r, vg_n
    torch.cuda.empty_cache()

# ============================================================================================== finish
for k, v in sorted(ERRMAX.items()):
    GATES.route(f"max_relL2_{k}", v)
gate_count_ok = GATES.executed == EXPECTED["total"]
if not gate_count_ok:
    print(f"[ARCH] WARNING executed {GATES.executed} checks, the plan expected {EXPECTED['total']}: {EXPECTED}", flush=True)
sys.exit(GATES.finish(dict(expected_executed=EXPECTED["total"], plan=EXPECTED)))
