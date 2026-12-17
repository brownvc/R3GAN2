#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm100 grouped 3x3 conv + wgrad battery: the strict, no-fallback L2 surface (sm100/grouped_conv.py,
sm100/grouped_wgrad.py) under the GENERAL admissibility rule:

    gconv (act / dgrad_slope / conv_slope):  C % 128 == 0, N >= 1, and (8x8 with N even) or (H % 16 == 0 and
                                             W % 8 == 0), within the int32 / TMA limits of the kernel TU
    wgrad:  8x8 -> wgD_r8, H % 16 == 0 and W % 16 == 0 -> wgD_t16; C % 128 == 0, N >= 1

The dimensions exercised here are SAMPLES of that rule (representative, seeded-random, boundary), never its
definition: a geometry that satisfies the published rule must work without appearing in this file.

Plan (``--plan`` prints it with the expected number of executed checks and needs no GPU):
  numerics cells   square R in {8, 16, 32, 48, 64, 96} x C in {128, 384, 3072} (N = 4, or 2 at R >= 48);
                   non-square 16x24 / 32x8 / 48x16; three seeded-random generic geometries (H = 16a, W = 8b,
                   C = 128c, N in 1..5); the boundary cells N = 1 at 16x16, one image pair at 8x8, the
                   single-tile 16x8, N odd at 16x16; without --quick also the production cell (512, 3072, 8x8)
  wgrad cells      8x8, 16x16, 32x32, 48x48 and the non-square 16x32 at C in {128, 3072}; one seeded wgD_t16
                   geometry; N = 1 and N odd at 8x8 (admissible for the wgrad, not for the pair forward); the
                   K = 65,536 chain (64, 3072, 32x32); without --quick also (512, 3072, 8x8)
Gates (fp64 oracles on the bf16-VALUED operands):
  G0  surface: exactly the production entries; no RESOLUTIONS tuple / resolution table; the wgrad table is
      (wgD_r8, wgD_t16); in_scope and wgrad_config agree with the published rule on boundary points
      (including the int32 / TMA resource limits, pure arithmetic) and on 300 seeded random points
  G1  gconv32_act vs fp64 conv + sign-bit lrelu + ONE bf16 rounding: relL2 <= 2e-3 (also vs unrounded fp64),
      EXACT sign agreement of every element whose fp64 pre-activation is not within one bf16 ulp (at the
      reference's RMS scale) of zero, bitwise run-to-run
  G2  gconv32_dgrad_slope vs fp64 conv_transpose2d * slope, the slope from the KERNEL'S OWN bf16 activation (G1's
      output) by its sign bit -- never a recomputed fp32 forward; planted -0 / +0 sites prove the sign-bit rule
      (alpha at -0, 1 at +0); relL2 <= 2e-3, max|err| <= 2^-7 max|ref|, bitwise run-to-run
  G3  gconv32_conv_slope vs fp64 conv * slope(kernel activation): same gates
  G4  gconv_wgrad vs fp64 conv2d_weight (accumulated over image chunks in fp64): relL2 <= 1e-4, finite,
      [C, 32, 3, 3] fp32 contiguous, bitwise run-to-run (fixed-order split-K), the designated configuration name
  G5  keyed pack cache: key hits reuse one pack, invalidate_caches(key) drops it, outputs bitwise vs key = None
  G6  invalid neighbours under a launch spy (the extension entries are wrapped and counted): R = 12 / 20 / 4,
      W = 12 at H = 16, 8x16, C = 3008 / 64, N = 3 at 8x8, fp16 x, NCHW x, fp32 w, wrong w shape / rows,
      alpha 1.5 / NaN / negative, 3-D x, slope sources of another shape / layout / dtype; wgrad at 4x4 / 12x12 /
      32x8 / 16x24 / 8x16, non-channels_last / fp16 / mismatched operands, C = 3008 / 64: each raises
      errors.UnsupportedOperation from the Python layer and the launch count stays 0; a positive control proves
      the spy counts real launches
Structured result through tests/_gates.py; ends with "[GC100] ALL GATES PASS" / "[GC100] FAIL".
Usage (from the repo root, PYTHONPATH=.):  python R3GAN2/kernels/tests/test_gconv_sm100.py [--quick] [--plan]
--quick drops the N = 512 production cells.  Needs one cc 10.0 GPU (except --plan)."""
import math
import os
import random
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
_ARGS = sys.argv[1:] if __name__ == "__main__" else []
QUICK = "--quick" in _ARGS
PLAN = "--plan" in _ARGS

import torch                                   # noqa: E402
import torch.nn.functional as F                # noqa: E402
from torch.nn.grad import conv2d_weight        # noqa: E402
from _gates import Gates, finite, within       # noqa: E402
from R3GAN2.kernels.sm100 import grouped_conv as GC, grouped_wgrad as GW   # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation                      # noqa: E402

ALPHA = 0.2
CHUNK = 16                                     # images per fp64 oracle chunk (bounds the fp64 working set)
REL_ACT = 2e-3
REL_SLOPE = 2e-3
REL_WGRAD = 1e-4
SEED = 20260918
INT32_MAX = 2 ** 31 - 1


# ---------------------------------------------------------------------------------------------- the published rule
def published_in_scope(N, C, H, W) -> bool:
    """The general rule of grouped_conv.py's docstring, restated independently (pure arithmetic)."""
    if min(N, C, H, W) < 1 or max(N, C, H, W) > INT32_MAX or C % 128:
        return False
    geo = (N % 2 == 0) if (H == 8 and W == 8) else (H % 16 == 0 and W % 8 == 0)
    return geo and 16 * W * C <= INT32_MAX and H * W * C * 2 < 2 ** 40


def published_wgrad(N, C, H, W):
    """The general rule of grouped_wgrad.py's docstring: the designated configuration name, or None."""
    if min(N, C, H, W) < 1 or max(N, C, H, W) > INT32_MAX or C % 128 or C * 288 > INT32_MAX or H * W * C * 2 >= 2 ** 40:
        return None
    if (H, W) == (8, 8):
        return "wgD_r8"
    return "wgD_t16" if (H % 16 == 0 and W % 16 == 0) else None


# ---------------------------------------------------------------------------------------------- the plan (seeded)
rng = random.Random(SEED)


def gen_generic():
    """A seeded admissible generic-kernel geometry: H = 16 a, W = 8 b, C = 128 c, small N (odd N allowed)."""
    return (rng.randint(1, 5), 128 * rng.choice((1, 2, 3, 6, 12, 24)), 16 * rng.randint(1, 5), 8 * rng.randint(1, 10))


def gen_tiled_wgrad():
    """A seeded admissible wgD_t16 geometry (both extents multiples of 16, not the fixed 16x16)."""
    while True:
        g = (rng.randint(1, 4), 128 * rng.choice((1, 3, 24)), 16 * rng.randint(1, 4), 16 * rng.randint(1, 4))
        if (g[2], g[3]) != (16, 16):
            return g


def gen_point():
    """A seeded (N, C, H, W) near the rule's boundaries: about half admissible, the rest its neighbours."""
    N = rng.choice((0, 1, 2, 3, 4, 63, 64, 512))
    C = rng.choice((64, 128, 256, 384, 1536, 3008, 3072, 3200))
    H = rng.choice((4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128))
    W = rng.choice((4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128))
    return N, C, H, W


SQUARE_R = (8, 16, 32, 48, 64, 96)
WIDTHS = (128, 384, 3072)
CELLS = [("square", (4 if R <= 32 else 2, C, R, R)) for R in SQUARE_R for C in WIDTHS]
CELLS += [("nonsquare", g) for g in ((4, 384, 16, 24), (4, 384, 32, 8), (2, 3072, 48, 16))]
CELLS += [("generated", gen_generic()) for _ in range(3)]
CELLS += [("boundary", g) for g in ((1, 128, 16, 16), (2, 128, 8, 8), (1, 128, 16, 8), (3, 128, 16, 16))]
if not QUICK:
    CELLS += [("production", (512, 3072, 8, 8))]
WCELLS = [(n, C, R, R) for (R, n) in ((8, 4), (16, 4), (32, 2), (48, 2)) for C in (128, 3072)]
WCELLS += [(4, 128, 16, 32), (2, 3072, 16, 32), gen_tiled_wgrad(), (1, 128, 8, 8), (3, 3072, 8, 8), (64, 3072, 32, 32)]
# Exercise stage reuse, uneven split-K item counts, and both rectangle orientations.
WCELLS += [(129, 384, 8, 8), (33, 1152, 8, 8), (13, 3072, 16, 16),
           (5, 256, 16, 128), (5, 256, 128, 16)]
if not QUICK:
    WCELLS += [(512, 3072, 8, 8)]
RANDOM_POINTS = [gen_point() for _ in range(300)]

# in_scope boundary points (expected verdicts from the PUBLISHED rule; the two int32 / TMA points are arithmetic only)
BOUNDARY = [
    (64, 3072, 8, 8), (63, 3072, 8, 8), (2, 128, 8, 8), (1, 128, 8, 8), (1, 3072, 16, 16), (3, 3072, 16, 16),
    (1, 128, 16, 8), (4, 384, 16, 24), (4, 384, 32, 8), (2, 3072, 48, 16), (2, 3072, 48, 48), (2, 3072, 64, 64),
    (2, 3072, 96, 96), (1, 3072, 160, 8), (8, 3072, 12, 12), (8, 3072, 20, 20), (8, 3072, 4, 4), (8, 3072, 16, 12),
    (8, 3072, 8, 16), (8, 3072, 24, 16), (8, 3008, 16, 16), (8, 64, 16, 16), (8, 3072, 16, 0), (0, 3072, 16, 16),
    (1, 3072, 16, 43680), (1, 3072, 16, 43696),            # 16 * W * C just below / above 2^31 - 1
    (1, 128, 4096, 1048568), (1, 128, 4112, 1048568),      # H * W * C * 2 just below / above 2^40 B
]
WBOUNDARY = [
    (INT32_MAX, 128, 16, 32),  # total tiled items exceed int32; the dense kernel uses a 64-bit counter
    (4, 128, 8, 8), (1, 3072, 8, 8), (3, 3072, 8, 8), (4, 3072, 16, 16), (2, 3072, 32, 32), (2, 3072, 48, 48),
    (2, 128, 16, 32), (2, 128, 32, 16), (2, 128, 64, 64), (2, 128, 4, 4), (2, 128, 12, 12), (2, 128, 32, 8),
    (2, 128, 16, 24), (2, 128, 8, 16), (2, 3008, 16, 16), (0, 128, 16, 16), (2, 64, 8, 8),
    (1, 7456512, 16, 16), (1, 7456640, 16, 16),            # C * 288 just below / above 2^31 - 1
]
CASE_NAMES = [
    "act.r12", "act.r20", "act.r4", "act.W12_H16", "act.8x16", "act.C3008", "act.C64", "act.N3_r8", "act.fp16_x",
    "act.nchw_x", "act.fp32_w", "act.w_shape", "act.w_rows", "act.alpha_1.5", "act.alpha_nan", "act.alpha_negative",
    "act.x_3d", "dgrad.r12", "dgrad.slope_other_shape", "dgrad.slope_nchw", "dgrad.slope_fp32", "dgrad.fp32_w",
    "dgrad.alpha_1.5", "conv_slope.r20", "conv_slope.slope_other_shape", "wgrad.r4", "wgrad.r12", "wgrad.32x8",
    "wgrad.16x24", "wgrad.8x16", "wgrad.nchw_a1", "wgrad.nchw_dz2", "wgrad.fp16", "wgrad.shape_mismatch",
    "wgrad.C3008", "wgrad.C64",
]
PER_CELL, PER_WCELL, G0_FIXED, G5_CHECKS = 21, 5, 8, 7
EXPECTED_CHECKS = (G0_FIXED + len(BOUNDARY) + len(WBOUNDARY) + PER_CELL * len(CELLS) + PER_WCELL * len(WCELLS)
                   + G5_CHECKS + 2 + 2 * len(CASE_NAMES))

if PLAN:
    print(f"[GC100 plan] quick={QUICK} seed={SEED}")
    for kind, (n, c, h, w) in CELLS:
        print(f"[GC100 plan] gconv cell {kind:10s} N={n:<4d} C={c:<5d} {h}x{w}")
    for (n, c, h, w) in WCELLS:
        print(f"[GC100 plan] wgrad cell {published_wgrad(n, c, h, w):8s} N={n:<4d} C={c:<5d} {h}x{w}")
    print(f"[GC100 plan] {len(CELLS)} gconv cells x {PER_CELL} + {len(WCELLS)} wgrad cells x {PER_WCELL} + G0 "
          f"{G0_FIXED + len(BOUNDARY) + len(WBOUNDARY)} + G5 {G5_CHECKS} + G6 {2 + 2 * len(CASE_NAMES)} = "
          f"{EXPECTED_CHECKS} planned checks (+ 1 self-count gate = {EXPECTED_CHECKS + 1} executed)")
    sys.exit(0)

G = Gates("test_gconv_sm100", tag="GC100", verbose=True)
gate = G.gate
dev = torch.device("cuda", torch.cuda.current_device())
GC.warm(dev); GW.warm(dev)
G.route("cells", [f"{k}:N{n}_C{c}_{h}x{w}" for k, (n, c, h, w) in CELLS]); G.route("quick", QUICK); G.route("seed", SEED)
G.route("wgrad_cells", [f"N{n}_C{c}_{h}x{w}" for (n, c, h, w) in WCELLS])
print(f"[GC100] device {torch.cuda.get_device_name(dev)} cc {torch.cuda.get_device_capability(dev)} "
      f"{len(CELLS)} gconv cells, {len(WCELLS)} wgrad cells, {EXPECTED_CHECKS} checks expected", flush=True)


# ---------------------------------------------------------------------------------------------- helpers
def cl(n, c, h, w, seed, dtype=torch.bfloat16, scale=1.0):
    """A channels_last NCHW activation of ``dtype`` from a seeded generator."""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    t = torch.randn(n, c, h, w, generator=g, device=dev) * scale
    return t.to(dtype).contiguous(memory_format=torch.channels_last)


def weight(c, seed):
    """A bf16 [c, 32, 3, 3] weight scaled like an effective L2 weight (unit fan-in variance)."""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return (torch.randn(c, 32, 3, 3, generator=g, device=dev) / math.sqrt(288.0)).to(torch.bfloat16).contiguous()


def bw(a, b) -> int:
    """Differing words (bf16 / fp32 / fp64 / int) in logical order; a shape / dtype mismatch counts as everything."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return 1 << 30
    v = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float64: torch.int64}.get(a.dtype, torch.int32)
    return int((a.contiguous().view(v) != b.contiguous().view(v)).sum())


def rel(a, b) -> float:
    """||a - b||_2 / ||b||_2 in fp64 (NaN when either side is non-finite: the gates treat NaN as a failure)."""
    a = a.detach().double(); b = b.detach().double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def chunked(fn, *tensors):
    """fn over image chunks of the (NCHW-logical) tensors, concatenated along N (fp64 working set bounded)."""
    n = tensors[0].shape[0]
    return torch.cat([fn(*(t[i:i + CHUNK] for t in tensors)) for i in range(0, n, CHUNK)], 0)


def conv64(x, w, groups):
    """fp64 grouped 3x3 conv (pad 1) of the bf16-valued operands, NCHW contiguous fp64 out."""
    return chunked(lambda xc: F.conv2d(xc.double().contiguous(), w.double(), padding=1, groups=groups), x)


def convT64(dz, w, groups):
    """fp64 grouped transposed 3x3 conv (pad 1): the dgrad of conv64 wrt its input."""
    return chunked(lambda dc: F.conv_transpose2d(dc.double().contiguous(), w.double(), padding=1, groups=groups), dz)


def wgrad64(a1, dz2, groups):
    """fp64 grouped wgrad accumulated over image chunks in fp64: [C, 32, 3, 3]."""
    C = a1.shape[1]
    acc = torch.zeros(C, 32, 3, 3, dtype=torch.float64, device=dev)
    for i in range(0, a1.shape[0], CHUNK):
        acc += conv2d_weight(a1[i:i + CHUNK].double().contiguous(), (C, 32, 3, 3),
                             dz2[i:i + CHUNK].double().contiguous(), padding=1, groups=groups)
    return acc


def slope_of(src, alpha):
    """The package's slope rule on a bf16 source: alpha where the SIGN BIT is set (-0 -> alpha), else 1 (fp64)."""
    return torch.where(torch.signbit(src), torch.full((), alpha, dtype=torch.float64, device=dev),
                       torch.ones((), dtype=torch.float64, device=dev))


def bf16_ulp_at_rms(ref64) -> float:
    """One bf16 ulp at the scale of the reference's RMS magnitude (bf16: 8 significand bits)."""
    rms = float(ref64.double().pow(2).mean().sqrt())
    return 2.0 ** (math.floor(math.log2(rms)) - 7) if rms > 0 else 0.0


def sign_mismatches(out, ref_bf16, ref64, thr):
    """Sign disagreements (kernel vs oracle) among the elements whose fp64 reference magnitude exceeds thr."""
    keep = ref64.abs() > thr
    bad = (torch.signbit(out) != torch.signbit(ref_bf16)) & keep
    return int(bad.sum()), int(keep.sum()), int((~keep).sum())


def raises(fn):
    """The RuntimeError fn raised (None when it returned)."""
    try:
        fn()
    except RuntimeError as e:          # UnsupportedOperation is a RuntimeError; the native TORCH_CHECK is one too
        return e
    return None


def config_or_none(n, c, h, w):
    """GW.wgrad_config's verdict as a value: the name, or None when it raised UnsupportedOperation."""
    try:
        return GW.wgrad_config(n, c, h, w)
    except UnsupportedOperation:
        return None


class LaunchSpy:
    """Counts every call into the extension entries -- the only launch sites of the two modules (grouped_conv
    calls ext().fprop_act / fprop_slope; WgradSm100.run calls its module's run_wgrad).  Attribute lookups happen
    at call time, so wrapping the module attributes intercepts every production call."""
    def __init__(self):
        self.count = 0
        self._saved = []

    def __enter__(self):
        self.count = 0
        for owner, name in ((GC.ext(), "fprop_act"), (GC.ext(), "fprop_slope"), (GW._kernels()._ext, "run_wgrad")):
            orig = getattr(owner, name)

            def wrapped(*a, _orig=orig, **k):
                self.count += 1
                return _orig(*a, **k)
            self._saved.append((owner, name, orig))
            setattr(owner, name, wrapped)
        return self

    def __exit__(self, *exc):
        for owner, name, orig in reversed(self._saved):
            setattr(owner, name, orig)
        self._saved.clear()
        return False


# ---------------------------------------------------------------------------------------------- G0: surface + rule
ext = GC.ext()
gate("G0.ext.entries", sorted(n for n in dir(ext) if not n.startswith("_")) == ["fprop_act", "fprop_slope", "fprop_slope_mask", "pack_order"],
     f"extension entries {sorted(n for n in dir(ext) if not n.startswith('_'))} (fprop_act, fprop_slope, fprop_slope_mask, pack_order expected)")
gate("G0.no_plain_fprop", not hasattr(ext, "fprop") and not hasattr(GC, "gconv32"), "no plain-fprop entry / autograd wrapper")
gate("G0.no_maybe_or_pair", not any(hasattr(GW, n) for n in ("gconv_wgrad_maybe", "gconv_wgrad_pair_maybe", "_WGRAD_PAIR_CFG", "_WGS_CFGS")),
     "no *_maybe / pair entries on the wgrad surface")
gate("G0.no_routing_knobs", not any(hasattr(GC, n) for n in ("_ACT_ROUTE", "_FWD_ROUTE", "_slope_variant")), "no (gs, variant) routing tables")
gate("G0.no_resolution_list", not hasattr(GC, "RESOLUTIONS") and not hasattr(GW, "_BY_RESOLUTION"),
     "support is a general rule: no RESOLUTIONS tuple, no resolution -> configuration table")
names = GW._kernels().names()
gate("G0.wgrad.table", tuple(names) == ("wgD_r8", "wgD_t16") == GW.CONFIGS, f"wgrad table {names}")
for (n, c, h, w) in BOUNDARY:
    exp = published_in_scope(n, c, h, w)
    gate(f"G0.in_scope.N{n}_C{c}_{h}x{w}", GC.in_scope(n, c, h, w) is exp, f"expected {exp} (published rule)")
bad = [p for p in RANDOM_POINTS if GC.in_scope(*p) is not published_in_scope(*p)]
gate("G0.in_scope.random_300", not bad, f"{len(bad)} of {len(RANDOM_POINTS)} seeded points disagree with the published rule: {bad[:5]}")
for (n, c, h, w) in WBOUNDARY:
    exp = published_wgrad(n, c, h, w)
    got = config_or_none(n, c, h, w)
    gate(f"G0.wgrad_config.N{n}_C{c}_{h}x{w}", got == exp, f"got {got}, expected {exp} (published rule)")
bad = [p for p in RANDOM_POINTS if config_or_none(*p) != published_wgrad(*p)]
gate("G0.wgrad_config.random_300", not bad, f"{len(bad)} of {len(RANDOM_POINTS)} seeded points disagree with the published rule: {bad[:5]}")

# ---------------------------------------------------------------------------------------------- G1-G3: numerics
for kind, (N, C, H, W) in CELLS:
    groups = C // 32
    tag = f"{kind}.N{N}_C{C}_{H}x{W}"
    x = cl(N, C, H, W, seed=100 + H + 7 * W + C)
    w = weight(C, seed=7 + H + W)
    # ---- G1: activation route --------------------------------------------------------------------------------
    a2 = GC.gconv32_act(x, w, ALPHA)
    a2b = GC.gconv32_act(x, w, ALPHA)
    torch.cuda.synchronize()
    gate(f"G1.{tag}.layout", a2.dtype is torch.bfloat16 and a2.shape == x.shape and a2.is_contiguous(memory_format=torch.channels_last),
         f"dtype {a2.dtype} shape {tuple(a2.shape)} channels_last {a2.is_contiguous(memory_format=torch.channels_last)}")
    gate(f"G1.{tag}.finite", finite(a2))
    gate(f"G1.{tag}.deterministic", bw(a2, a2b) == 0, f"{bw(a2, a2b)} differing words between two runs (bitwise expected)")
    y64 = conv64(x, w, groups)
    a64 = torch.where(torch.signbit(y64), y64 * ALPHA, y64)          # sign-bit lrelu in fp64
    a_ref = a64.to(torch.bfloat16)                                     # ONE bf16 rounding
    r_b = rel(a2, a_ref); r_64 = rel(a2, a64)
    gate(f"G1.{tag}.relL2_vs_bf16_oracle", within(r_b, REL_ACT), f"relL2 {r_b:.3e} (<= {REL_ACT:.0e}) vs the bf16-rounded fp64 oracle")
    gate(f"G1.{tag}.relL2_vs_fp64", within(r_64, 2 * REL_ACT), f"relL2 {r_64:.3e} vs the unrounded fp64 value (bf16 store rounding included)")
    thr = bf16_ulp_at_rms(y64)
    nbad, kept, dropped = sign_mismatches(a2, a_ref, y64, thr)
    gate(f"G1.{tag}.sign_exact", nbad == 0, f"{nbad} sign disagreements among {kept} elements (|y64| > {thr:.3e}; {dropped} within one bf16 ulp of zero excluded)")
    del y64, a64, a_ref, a2b
    # ---- G2: dgrad_slope (slope from the KERNEL'S OWN activation, planted -0 / +0 sites) ---------------------------
    dz2 = cl(N, C, H, W, seed=200 + H + 7 * W + C)
    a1 = a2.clone()                                                    # the kernel's own bf16 activation ...
    a1[:, :, 0, 0] = -0.0                                              # ... with planted -0 (slope alpha) ...
    a1[:, :, 0, 1] = 0.0                                               # ... and +0 (slope 1) sites
    gate(f"G2.{tag}.planted", bool(torch.signbit(a1[:, :, 0, 0]).all()) and not bool(torch.signbit(a1[:, :, 0, 1]).any())
         and a1.is_contiguous(memory_format=torch.channels_last), "planted -0 sites carry the sign bit, +0 sites do not, layout kept")
    dz1 = GC.gconv32_dgrad_slope(dz2, w, a1, ALPHA)
    dz1b = GC.gconv32_dgrad_slope(dz2, w, a1, ALPHA)
    torch.cuda.synchronize()
    gate(f"G2.{tag}.layout", dz1.dtype is torch.bfloat16 and dz1.shape == dz2.shape and dz1.is_contiguous(memory_format=torch.channels_last))
    gate(f"G2.{tag}.finite", finite(dz1))
    gate(f"G2.{tag}.deterministic", bw(dz1, dz1b) == 0, f"{bw(dz1, dz1b)} differing words between two runs")
    d64 = convT64(dz2, w, groups)
    ref64 = d64 * slope_of(a1, ALPHA)
    ref = ref64.to(torch.bfloat16)
    r_b = rel(dz1, ref)
    gate(f"G2.{tag}.relL2", within(r_b, REL_SLOPE), f"relL2 {r_b:.3e} (<= {REL_SLOPE:.0e}) vs fp64 convT * slope(signbit(a1)), bf16-rounded")
    mx = float((dz1.double() - ref64).abs().max()); mref = float(ref64.abs().max())
    gate(f"G2.{tag}.maxabs", within(mx, 2.0 ** -7 * mref), f"max|err| {mx:.3e} <= 2^-7 max|ref| {2.0 ** -7 * mref:.3e}")
    # the planted sites: alpha at -0, 1 at +0 -- and the two rules differ there (the check discriminates)
    k_m0 = dz1[:, :, 0, 0].double(); d_m0 = d64[:, :, 0, 0]
    k_p0 = dz1[:, :, 0, 1].double(); d_p0 = d64[:, :, 0, 1]
    r_m0 = rel(k_m0, (d_m0 * ALPHA).to(torch.bfloat16)); r_p0 = rel(k_p0, d_p0.to(torch.bfloat16))
    r_wrong = rel((d_m0 * ALPHA).to(torch.bfloat16), d_m0.to(torch.bfloat16))
    gate(f"G2.{tag}.signbit_rule.minus_zero", within(r_m0, REL_SLOPE), f"relL2 {r_m0:.3e} vs alpha * convT at the -0 sites (the >= 0 rule would be {r_wrong:.2f} away)")
    gate(f"G2.{tag}.signbit_rule.plus_zero", within(r_p0, REL_SLOPE), f"relL2 {r_p0:.3e} vs convT at the +0 sites")
    gate(f"G2.{tag}.signbit_rule.discriminates", r_wrong > 0.5, f"alpha-scaled vs unscaled reference differ by relL2 {r_wrong:.2f} at the planted sites")
    del d64, ref64, ref, dz1b, dz1
    # ---- G3: conv_slope (slope from the kernel's own activation) ------------------------------------------------
    src = a2
    q = GC.gconv32_conv_slope(dz2, w, src, ALPHA)
    qb = GC.gconv32_conv_slope(dz2, w, src, ALPHA)
    torch.cuda.synchronize()
    gate(f"G3.{tag}.layout", q.dtype is torch.bfloat16 and q.shape == dz2.shape and q.is_contiguous(memory_format=torch.channels_last))
    gate(f"G3.{tag}.finite", finite(q))
    gate(f"G3.{tag}.deterministic", bw(q, qb) == 0, f"{bw(q, qb)} differing words between two runs")
    c64 = conv64(dz2, w, groups)
    ref64 = c64 * slope_of(src, ALPHA)
    ref = ref64.to(torch.bfloat16)
    r_b = rel(q, ref)
    gate(f"G3.{tag}.relL2", within(r_b, REL_SLOPE), f"relL2 {r_b:.3e} (<= {REL_SLOPE:.0e}) vs fp64 conv * slope(signbit(a2)), bf16-rounded")
    mx = float((q.double() - ref64).abs().max()); mref = float(ref64.abs().max())
    gate(f"G3.{tag}.maxabs", within(mx, 2.0 ** -7 * mref), f"max|err| {mx:.3e} <= 2^-7 max|ref| {2.0 ** -7 * mref:.3e}")
    # the slope multiply is not a no-op: the reference without the slope is far from the kernel output
    r_noslope = rel(q, c64.to(torch.bfloat16))
    gate(f"G3.{tag}.slope_applied", r_noslope > 0.1, f"relL2 vs the un-sloped conv {r_noslope:.2f} (> 0.1 expected: about half the sites carry alpha)")
    del c64, ref64, ref, qb, q, dz2, a1, a2, x, w
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------------------------------- G4: wgrad
for (N, C, H, W) in WCELLS:
    groups = C // 32
    tag = f"N{N}_C{C}_{H}x{W}"
    a1 = cl(N, C, H, W, seed=300 + H + 7 * W + C)
    dz2 = cl(N, C, H, W, seed=400 + H + 7 * W + C)
    cfg = GW.wgrad_config(N, C, H, W)
    gate(f"G4.{tag}.config", cfg == published_wgrad(N, C, H, W), f"designated {cfg}, the published rule says {published_wgrad(N, C, H, W)}")
    dw = GW.gconv_wgrad(a1, dz2)
    dwb = GW.gconv_wgrad(a1, dz2)
    torch.cuda.synchronize()
    gate(f"G4.{tag}.layout", dw.dtype is torch.float32 and tuple(dw.shape) == (C, 32, 3, 3) and dw.is_contiguous(),
         f"dtype {dw.dtype} shape {tuple(dw.shape)} contiguous {dw.is_contiguous()}")
    gate(f"G4.{tag}.finite", finite(dw))
    gate(f"G4.{tag}.deterministic", bw(dw, dwb) == 0, f"{bw(dw, dwb)} differing fp32 words between two runs (fixed-order split-K: bitwise expected)")
    dw64 = wgrad64(a1, dz2, groups)
    r_w = rel(dw, dw64)
    gate(f"G4.{tag}.relL2", within(r_w, REL_WGRAD), f"relL2 {r_w:.3e} (<= {REL_WGRAD:.0e}) vs fp64 conv2d_weight, config {cfg}, K = {N * H * W}")
    G.route(f"wgrad.{tag}", cfg)
    del dw64, dwb, dw, dz2, a1
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------------------------------- G5: keyed pack cache
C5 = 3072


class _Key(torch.nn.Module):
    """A key object (parameters() / buffers() + version counters) standing in for the block's L2 key."""
    def __init__(self, w):
        super().__init__()
        self.w = torch.nn.Parameter(w.detach().clone().float(), requires_grad=False)


x5 = cl(8, C5, 16, 16, seed=501); w5 = weight(C5, seed=502)
km = _Key(w5)
key5 = (km, ("cfg", 1.0))
ref5 = GC.gconv32_act(x5, w5, ALPHA)
k1 = GC.gconv32_act(x5, w5, ALPHA, key=key5)
ent1 = GC._MODULE_PACKS.get(km)
sig1, pack1 = (ent1[0], ent1[1][0]) if ent1 is not None and ent1[1] is not None else (None, None)
k2 = GC.gconv32_act(x5, w5, ALPHA, key=key5)
ent2 = GC._MODULE_PACKS.get(km)
gate("G5.keyed.bitwise_vs_unkeyed", bw(k1, ref5) == 0 and bw(k2, ref5) == 0, f"{bw(k1, ref5)} / {bw(k2, ref5)} differing words")
gate("G5.keyed.hit_reuses_entry", ent1 is not None and ent2 is ent1 and ent2[1][0] is pack1,
     "the second keyed call must hit the first call's entry and reuse its pack tensor")
d1 = GC.gconv32_dgrad_slope(x5, w5, ref5, ALPHA, key=key5)
ent = GC._MODULE_PACKS.get(km)
gate("G5.keyed.dgrad_slot", ent is ent1 and ent[2] is not None and ent[1] is not None,
     "the key entry holds both the forward and the dgrad pack")
with torch.no_grad():
    km.w.mul_(1.0)                                                    # an in-place update bumps the version -> new signature
k3 = GC.gconv32_act(x5, w5, ALPHA, key=key5)
ent3 = GC._MODULE_PACKS.get(km)
gate("G5.keyed.version_bump_renews_entry", ent3 is not None and ent3 is not ent1 and ent3[0] != sig1 and ent3[2] is None and bw(k3, ref5) == 0,
     "a parameter version bump must replace the entry (new signature, dgrad slot empty again), same values")
GC.invalidate_caches(km)
gate("G5.keyed.invalidate_drops", GC._MODULE_PACKS.get(km) is None, "invalidate_caches(key) drops the key's entry")
k4 = GC.gconv32_act(x5, w5, ALPHA, key=key5)
gate("G5.keyed.after_invalidate", bw(k4, ref5) == 0 and GC._MODULE_PACKS.get(km) is not None, "the call after invalidation rebuilds the entry, same values")
GC.invalidate_caches()
gate("G5.invalidate_all", len(GC._MODULE_PACKS) == 0 and len(GC._pack_cache) == 0 and len(GC._dgrad_cache) == 0, "invalidate_caches() clears every pack cache")
del x5, ref5, k1, k2, k3, k4, d1

# ---------------------------------------------------------------------------------------------- G6: rejections + launch spy
C6 = 3072
x16 = cl(8, C6, 16, 16, seed=601); w16 = weight(C6, seed=602); x8 = cl(8, C6, 8, 8, seed=603)
spy = LaunchSpy()
with spy:
    GC.gconv32_act(x16, w16, ALPHA); GC.gconv32_dgrad_slope(x16, w16, x16, ALPHA); GW.gconv_wgrad(x16, x16)
    torch.cuda.synchronize()
gate("G6.spy.positive_control", spy.count == 3, f"the spy counted {spy.count} launches for three valid calls (3 expected)")

CASES = {
    "act.r12":                  lambda: GC.gconv32_act(cl(8, C6, 12, 12, seed=1), w16, ALPHA),
    "act.r20":                  lambda: GC.gconv32_act(cl(8, C6, 20, 20, seed=2), w16, ALPHA),
    "act.r4":                   lambda: GC.gconv32_act(cl(8, C6, 4, 4, seed=3), w16, ALPHA),
    "act.W12_H16":              lambda: GC.gconv32_act(cl(8, C6, 16, 12, seed=4), w16, ALPHA),
    "act.8x16":                 lambda: GC.gconv32_act(cl(8, C6, 8, 16, seed=5), w16, ALPHA),
    "act.C3008":                lambda: GC.gconv32_act(cl(8, 3008, 16, 16, seed=6), weight(3008, seed=7), ALPHA),
    "act.C64":                  lambda: GC.gconv32_act(cl(8, 64, 16, 16, seed=8), weight(64, seed=9), ALPHA),
    "act.N3_r8":                lambda: GC.gconv32_act(cl(3, C6, 8, 8, seed=10), w16, ALPHA),
    "act.fp16_x":               lambda: GC.gconv32_act(x16.half(), w16, ALPHA),
    "act.nchw_x":               lambda: GC.gconv32_act(x16.contiguous(), w16, ALPHA),
    "act.fp32_w":               lambda: GC.gconv32_act(x16, w16.float(), ALPHA),
    "act.w_shape":              lambda: GC.gconv32_act(x16, w16[:, :, :, :2].contiguous(), ALPHA),
    "act.w_rows":               lambda: GC.gconv32_act(x16, w16[:C6 - 128].contiguous(), ALPHA),
    "act.alpha_1.5":            lambda: GC.gconv32_act(x16, w16, 1.5),
    "act.alpha_nan":            lambda: GC.gconv32_act(x16, w16, float("nan")),
    "act.alpha_negative":       lambda: GC.gconv32_act(x16, w16, -0.2),
    "act.x_3d":                 lambda: GC.gconv32_act(x16[0], w16, ALPHA),
    "dgrad.r12":                lambda: GC.gconv32_dgrad_slope(cl(8, C6, 12, 12, seed=11), w16, cl(8, C6, 12, 12, seed=12), ALPHA),
    "dgrad.slope_other_shape":  lambda: GC.gconv32_dgrad_slope(x16, w16, x8, ALPHA),
    "dgrad.slope_nchw":         lambda: GC.gconv32_dgrad_slope(x16, w16, x16.contiguous(), ALPHA),
    "dgrad.slope_fp32":         lambda: GC.gconv32_dgrad_slope(x16, w16, x16.float(), ALPHA),
    "dgrad.fp32_w":             lambda: GC.gconv32_dgrad_slope(x16, w16.float(), x16, ALPHA),
    "dgrad.alpha_1.5":          lambda: GC.gconv32_dgrad_slope(x16, w16, x16, 1.5),
    "conv_slope.r20":           lambda: GC.gconv32_conv_slope(cl(8, C6, 20, 20, seed=13), w16, cl(8, C6, 20, 20, seed=14), ALPHA),
    "conv_slope.slope_other_shape": lambda: GC.gconv32_conv_slope(x16, w16, x8, ALPHA),
    "wgrad.r4":                 lambda: GW.gconv_wgrad(cl(8, C6, 4, 4, seed=15), cl(8, C6, 4, 4, seed=16)),
    "wgrad.r12":                lambda: GW.gconv_wgrad(cl(8, C6, 12, 12, seed=17), cl(8, C6, 12, 12, seed=18)),
    "wgrad.32x8":               lambda: GW.gconv_wgrad(cl(4, C6, 32, 8, seed=19), cl(4, C6, 32, 8, seed=20)),
    "wgrad.16x24":              lambda: GW.gconv_wgrad(cl(4, C6, 16, 24, seed=21), cl(4, C6, 16, 24, seed=22)),
    "wgrad.8x16":               lambda: GW.gconv_wgrad(cl(4, C6, 8, 16, seed=23), cl(4, C6, 8, 16, seed=24)),
    "wgrad.nchw_a1":            lambda: GW.gconv_wgrad(x16.contiguous(), x16),
    "wgrad.nchw_dz2":           lambda: GW.gconv_wgrad(x16, x16.contiguous()),
    "wgrad.fp16":               lambda: GW.gconv_wgrad(x16.half(), x16),
    "wgrad.shape_mismatch":     lambda: GW.gconv_wgrad(x16, x8),
    "wgrad.C3008":              lambda: GW.gconv_wgrad(cl(8, 3008, 16, 16, seed=25), cl(8, 3008, 16, 16, seed=26)),
    "wgrad.C64":                lambda: GW.gconv_wgrad(cl(8, 64, 16, 16, seed=27), cl(8, 64, 16, 16, seed=28)),
}
assert list(CASES) == CASE_NAMES, "the rejection plan and the cases disagree"
for name, fn in CASES.items():
    with spy:
        e = raises(fn)
        torch.cuda.synchronize()
    kind = type(e).__name__ if e is not None else "no exception"
    gate(f"G6.{name}.raises", e is not None, f"{kind}: {str(e).splitlines()[0][:110] if e else ''}")
    gate(f"G6.{name}.no_launch", spy.count == 0, f"{spy.count} launches during the rejected call (0 expected)")
    if e is not None:
        G.decline(f"G6.{name}", f"{kind}: {str(e).splitlines()[0][:110]}")
gate("G6.python_level_rejections", all(isinstance(raises(fn), UnsupportedOperation) for fn in CASES.values()),
     "every rejection above comes from the Python admissibility layer (errors.UnsupportedOperation), before the binding")

gate("G0.check_count", G.executed == EXPECTED_CHECKS, f"executed {G.executed} checks, the plan expected {EXPECTED_CHECKS} (before this one)")
sys.exit(G.finish())
