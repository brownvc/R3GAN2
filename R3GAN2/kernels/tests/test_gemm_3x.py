#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Step-2 3x forward-GEMM battery: every SM100 forward-GEMM configuration of gemm_forward_configs.cu
is correct at the 3x GEMM dimensions when forced through FFNForward._call, and the deterministic configuration RULE
(sm100/gemm_forward.config_for: L1 c4 / c4e32 / c4ve64 by M, L1N c4e32 / c4 / c2 by M, L3 c4e32; N, K % 8) is what
the public entries run -- no autotuning, no table that can miss, no "first admissible config" fallback.
SM100-SPECIFIC (its configurations and the rule's exact values are the sm100 package's): on any other architecture
of contract.ARCHS the battery records ONE declared skip (Gates.skip) and exits 0 with zero executed checks -- the
manifest flags it sm100-only; the architecture-agnostic GEMM certification is tests/test_arch_conformance.py.
Tag G3X.  argv: --quick keeps only the small geometries.  Structured result through tests/_gates.py; exit 0 iff
every gate passes.  Sections:
  sweep    every config x variant x geometry forced through FFNForward._call with a NaN-poisoned out=; vs the fp32
           reference (tolerance gates below), no NaN/Inf, shape/dtype/contiguity/out-identity, and a second launch into
           a 0xCD-poisoned buffer bitwise equal to the first (unwritten tiles show under either poison).  Configs the
           binding rejects are recorded per geometry; c1/c2/c4 must run everywhere.  Geometries: the contract's
           M = 512 x res^2 for res 8 / 16 / 32 (32768 / 131072 / 524288; the full form) plus the small ones the quick
           form uses (M = 64 / 512 / 16384); N / K = 3072 / 1536 (L1, L1N) and 1536 / 3072 (L3).
  iso      epilogue isolation per variant and config at (2,16,16): zero weight + bias == lrelu(bias) bitwise; zero weight +
           zero bias + noise*scale == lrelu(noise*scale) bitwise; zero weight + residual == residual bitwise; activation
           boundary (pre-activations exactly -1, -0, +0, +1 through the bias row and through the noise column); slope 0.3
           honoured (bitwise vs lrelu(., 0.3) AND different from the 0.2 result); a -0.0-accumulator probe (report only).
           Measured convention (B200, 2026-09-14): the L1N epilogue evaluates (acc + bias) + noise*scale as ONE fp32 FMA
           (nvcc contracts the EVT multiply + add): with bias and noise*scale both nonzero ~20 of 1.5M words differ from
           a separate-rounding torch reference and all of them equal the FMA reference, so that gate accepts either.
  binding  the binding contract: K = 1536 + 2 (the raw Cin of a noise block's W1) is rejected (Cin % 8), an
           epilogue-free call and a bias-without-slope call are rejected.
  rule     the deterministic configuration rule: config_for returns the sm100 rule's EXACT value for the 9 workload
           keys of the 3x training run (N = 512 at res 8 / 16 / 32, the three variants) and at the 10 band edges of
           the rule (M = 1, 16384 / 16385, 262144 / 262145 for L1; 65536 / 65537, 262144 / 262145 for L1N; 1 for L3),
           deterministically (the same string twice) and without touching the extension (spy on every extension
           entry); every configuration the rule names is built; an out-of-rule key (N % 8, K % 8, an unknown
           variant, M = 0, M = -1) raises UnsupportedOperation WITHOUT touching the extension, through config_for and
           through l1 / l1n / l3 on such operands; VALID UNLISTED geometries are served (l1 at M = 999, l1n at the
           1x width 512 -> 1024: the rule's configuration, once, correct vs the fp32 reference); l1 / l1n / l3 on a
           workload key call EXACTLY the rule's configuration, once (spy on getattr(mod, cfg)), their output is
           bitwise the forced _call of that configuration and correct vs the fp32 reference.
Expected executed checks (no launch rejected): 201 full / 147 quick.

Code under test: sm100/gemm_forward.py (_RULE / config_for; _scan_configs: config order = definition order of
gemm_forward_configs.cu; _call: one forced config: L1 -> fn(x, w, bias, None, None, slope, None, out); L1N adds
noise + scale; L3 -> fn(x, w, None, None, None, None, resid, out); l1 / l1n / l3: config_for(variant, M, N, K) then
_call), sm100/gemm_forward_configs.cu (c2 256x128x64 cluster 2x1; c4 256x256x64 cluster
2x1; c4e32 = c4 + explicit 128x32 epilogue subtile; c4ve64 = c4 + 128x64 subtile + void C -- both "bitwise vs c4",
S-001), sm100/gemm_forward_kernel.cuh (AlignIO = 8; Trees: AccBias = acc + bias, NScale = noise * scale, PreActN =
AccBias + NScale (all fp32), L1 = LReLU(AccBias), L1N = LReLU(PreActN), L3 = acc + residual, LRelu / PlusO computing
in fp32 and rounding to bf16 RN; run_gemm: NHWC dim-4 contiguous bf16 input, out= contract, Cin/Cout % 8, bias/scale
fp32 [Cout] and noise fp32 [M], residual = output shape/dtype, epilogue selection residual -> L3, bias+noise+scale+
slope -> L1N, bias+slope -> L1, anything else "unsupported epilogue").  CUTLASS LeakyReLU(v) = v > 0 ? v : v * alpha
in fp32 -- a zero pre-activation takes the slope branch and keeps its sign (-0 -> -0, +0 -> +0), the same convention
as torch.nn.functional.leaky_relu.

Reference and tolerances.  Oracle = torch.matmul in fp32 (TF32 off) on the bf16-valued operands, then the kernel's
epilogue in fp32 in the kernel's association, then RN to bf16.  The oracle is itself gated against fp64 on the same
operands (pre-cast relL2 <= 1e-5 on the first 16384 rows -- the accumulation error is per row: fp32 accumulation over
K = 1536 / 3072 exact bf16 products has rms error ~sqrt(K) * 2^-24 ~ 3e-6).  Kernel vs oracle: the two fp32
accumulations differ only by summation order (~1e-6 relative), so after RN to bf16 only the elements whose fp32 values
straddle a bf16 rounding boundary differ, by exactly one bf16 ulp; the expected fraction is ~1e-6 / 2^-8 ~ 3e-4 of the
elements, i.e. relL2 ~ sqrt(3e-4) * 2^-8 ~ 7e-5.  Gates: relL2 <= 2e-3 (>20x headroom), and per element
|out - ref| <= 2^-6 |ref| + 1e-3 max|ref|: two bf16 ulps of the element's own magnitude (ulp <= 2^-7 |x| for a normal
bf16, the bound test_normweight.py uses for its 1-ulp gate) plus an absolute floor for pre-activations within
accumulation error of zero, whose LeakyReLU branch may legitimately differ between the two accumulations (the flip
changes the output by 0.8 |v| with |v| ~ 1e-6 max|ref|, far below 1e-3 max|ref|).  Bitwise gates are used where the
arithmetic is exact: zero weight makes the accumulator +0.0, so bias / noise*scale / residual pass through the fp32
epilogue unchanged and both sides round the same fp32 value to bf16.
"""
import os
import sys
import time

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
import torch
import torch.nn.functional as F
from _gates import Gates
from R3GAN2.kernels import contract as C
from R3GAN2.kernels.errors import UnsupportedOperation as U

TAG = "G3X"
QUICK = "--quick" in sys.argv
T0 = time.time()
GATES = Gates("test_gemm_3x", tag=TAG, verbose=True)
gate = GATES.gate
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
dev = torch.device("cuda", torch.cuda.current_device())
CC = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
try:
    ARCH = C.arch_of(CC)
except U:
    ARCH = f"unsupported cc {CC[0]}.{CC[1]}"
GATES.route("arch", ARCH); GATES.route("cc", CC); GATES.route("device", torch.cuda.get_device_name(dev)); GATES.route("quick", QUICK)
if ARCH != "sm100":
    # a DECLARED skip: this battery certifies the sm100 package's configurations and the exact values of its rule
    GATES.skip("sm100 forward-GEMM configurations", f"sm100-specific battery; the device {torch.cuda.get_device_name(dev)} "
               f"(cc {CC[0]}.{CC[1]}) is served by {ARCH} -- its GEMMs are certified by test_arch_conformance.py")
    sys.exit(GATES.finish(dict(expected_executed=0)))
from R3GAN2.kernels.sm100 import gemm_forward as GF                      # noqa: E402  (sm100 only, after the skip)
from R3GAN2.kernels.sm100.gemm_forward import FFNForward                 # noqa: E402
BF = torch.bfloat16
NAN = float("nan")
POISON_CD = -12851                      # int16 view of the 0xCDCD bf16 word (the second poison)
SLOPE = 0.2
CIN, HID = 1536, 3072
NPROD = 512                                                   # the contract's per-call batch
SMALL = [(1, 8, 8), (2, 16, 16), (16, 32, 32)]                # M = 64 / 512 / 16384 (the quick form)
CONTRACT = [(NPROD, 8, 8), (NPROD, 16, 16), (NPROD, 32, 32)]  # M = 32768 / 131072 / 524288
GEOMS = SMALL if QUICK else SMALL + CONTRACT
ISO = (2, 16, 16)                                             # isolation-case geometry (M = 512)
ORACLE_ROWS = 16384                                           # rows of the fp64 oracle check (per-row error; bounds memory)
# (variant, K = Cin, N = Cout): L1 / L1N 1536 -> 3072, L3 3072 -> 1536 (the contract's widths)
VARIANTS = [("L1", CIN, HID), ("L1N", CIN, HID), ("L3", HID, CIN)]
EXPECTED_CFGS = ("c2", "c4", "c4e32", "c4ve64")
CORE_CFGS = ("c2", "c4")
SUBTILE_CFGS = ("c4e32", "c4ve64")      # gemm_forward_configs.cu S-001: explicit-epilogue-subtile variants of c4, "bitwise vs c4"
WORKLOAD_KEYS = [(v, NPROD * r * r, N, K) for r in (8, 16, 32) for (v, K, N) in VARIANTS]   # the 9 keys of 3.1


def bw(a, b):
    """Differing bf16 words between two same-shape tensors (1 << 30 when the shapes / dtypes differ)."""
    if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
        return 1 << 30
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


def rel(a, b):
    a, b = a.double(), b.double()
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-30))


def finite(t):
    return bool(torch.isfinite(t.float()).all())


def hexw(t):
    """bf16 word of a 0-d tensor as 0xXXXX."""
    return f"0x{int(t.reshape(1).view(torch.int16).item()) & 0xFFFF:04x}"


class Spy:
    """Counts calls of the named attributes (wrapped and restored); the extension's entries are module attributes."""
    def __init__(self, *targets):
        self.targets, self.counts, self._saved = targets, {}, []

    def __enter__(self):
        for obj, name in self.targets:
            orig = getattr(obj, name)
            self.counts[name] = 0

            def wrapped(*a, _o=orig, _n=name, **kw):
                self.counts[_n] += 1
                return _o(*a, **kw)
            setattr(obj, name, wrapped)
            self._saved.append((obj, name, orig))
        return self

    def __exit__(self, *exc):
        for obj, name, orig in reversed(self._saved):
            setattr(obj, name, orig)
        return False

    @property
    def total(self):
        return sum(self.counts.values())


def raises(fn):
    """(raised UnsupportedOperation, message)"""
    try:
        fn()
    except U as ex:
        return True, str(ex)
    except Exception as ex:                                            # noqa: BLE001
        return False, f"raised {type(ex).__name__}: {ex}"
    return False, "did not raise"


def make(variant, K, N, nhw, seed):
    """Random bf16-valued operands: x NHWC [n,h,w,K], weight [N,K] scaled K^-1/2 (acc ~ N(0,1)), bias/noise/scale fp32,
    residual bf16 [n,h,w,N].  Only the tensors the variant reads are made."""
    g = torch.Generator(device=dev).manual_seed(seed)
    n, h, w = nhw
    M = n * h * w
    r = lambda *s: torch.randn(*s, generator=g, device=dev)
    x = r(n, h, w, K).to(BF)
    wt = (r(N, K) * K ** -0.5).to(BF)
    bias = noise = scale = resid = None
    if variant == "L3":
        resid = r(n, h, w, N).to(BF)
    else:
        bias = r(N)
        if variant == "L1N":
            noise, scale = r(M), r(N) * 0.5
    return x, wt, bias, noise, scale, resid


def reference(variant, x, wt, bias, noise, scale, resid, slope, dt=torch.float32, rows=None):
    """The kernel's epilogue in dt on the bf16-valued operands, in the kernel's association (Trees<>): L1 = LReLU(acc +
    bias), L1N = LReLU((acc + bias) + noise * scale), L3 = acc + residual.  Returns the pre-cast [rows, N] value
    (``rows`` None: every row)."""
    M = x.shape[0] * x.shape[1] * x.shape[2]
    rows = M if rows is None else min(int(rows), M)
    acc = x.reshape(M, -1)[:rows].to(dt) @ wt.to(dt).t()
    if variant == "L3":
        return acc + resid.reshape(M, -1)[:rows].to(dt)
    pre = acc + bias.to(dt)
    if variant == "L1N":
        pre = pre + noise[:rows].to(dt)[:, None] * scale.to(dt)[None, :]
    return F.leaky_relu(pre, slope)


def compare(out, ref_bf, shape, ret=None):
    """Kernel output (bf16, poisoned before the launch) vs a bf16 reference [M, N]: relL2, per-element tolerance
    (2 bf16 ulps of |ref| + 1e-3 max|ref|), non-finite count, differing words, max ulp distance, shape/dtype/contiguity
    and (when ret is given) that the binding returned the very buffer it was handed."""
    o2 = out.reshape(ref_bf.shape)
    of, rf = o2.float(), ref_bf.float()
    nf = int((~torch.isfinite(of)).sum())
    d = (of - rf).abs()
    rmax = float(rf.abs().max())
    rl = float(torch.linalg.vector_norm(d.double()) / torch.linalg.vector_norm(rf.double()).clamp_min(1e-30))
    tol = (2.0 ** -6) * rf.abs() + 1e-3 * rmax
    bad = int((d > tol).sum()) + nf                      # NaN compares False against tol: count it explicitly
    nd = int((o2.view(torch.int16) != ref_bf.view(torch.int16)).sum())
    ud = (ulp_key(o2) - ulp_key(ref_bf)).abs()             # bf16 ulp distance (sign-monotone key)
    ulp = int(ud.max())
    gt2 = ud > 2
    n_gt2 = int(gt2.sum())
    ref_gt2 = float(rf.abs()[gt2].max()) if n_gt2 else 0.0    # elements beyond 2 ulps must sit near the LeakyReLU knee
    shape_ok = (tuple(out.shape) == tuple(shape) and out.dtype == BF and out.is_contiguous()
                and (ret is None or (ret.data_ptr() == out.data_ptr() and ret.shape == out.shape)))
    return dict(ok=(nf == 0 and bad == 0 and rl <= 2e-3 and shape_ok), rl=rl, nf=nf, bad=bad, nd=nd, ulp=ulp,
                n_gt2=n_gt2, ref_gt2=ref_gt2, shape_ok=shape_ok, rmax=rmax)


def ulp_key(t):
    """bf16 words -> integers monotone in value (negative words mirrored), so differences count bf16 ulps."""
    b = t.contiguous().view(torch.int16).int()
    return torch.where(b < 0, -(b & 0x7FFF), b)


def fmt(st):
    return (f"relL2_fp32={st['rl']:.2e} maxulp={st['ulp']} n_gt2ulp={st['n_gt2']} (max|ref| there {st['ref_gt2']:.2e}) "
            f"diffwords={st['nd']} outoftol={st['bad']} nonfinite={st['nf']} shape_ok={st['shape_ok']} maxref={st['rmax']:.3g}")


print(f"[{TAG}] device {torch.cuda.get_device_name(dev)} cc {tuple(torch.cuda.get_device_capability(dev))} "
      f"quick={QUICK} geoms={GEOMS}", flush=True)
ffn = FFNForward()                      # the production instance: the rule for the public entries, _call for forced launches
gate("config list == c2,c4,c4e32,c4ve64 (definition order of gemm_forward_configs.cu)",
     tuple(ffn.cfgs) == EXPECTED_CFGS, f"cfgs={ffn.cfgs}")
GATES.route("device", torch.cuda.get_device_name(dev)); GATES.route("quick", QUICK); GATES.route("cfgs", list(ffn.cfgs))


def launch(cfg, variant, x, wt, bias, noise, scale, resid, slope, N, poison="nan"):
    """One forced launch into a freshly poisoned out= buffer; returns (out, ret)."""
    n, h, w = x.shape[:3]
    if poison == "nan":
        out = torch.full((n, h, w, N), NAN, dtype=BF, device=dev)
    else:
        out = torch.empty((n, h, w, N), dtype=BF, device=dev)
        out.view(torch.int16).fill_(POISON_CD)
    ret = ffn._call(cfg, variant, x, wt, bias, noise, scale, resid, slope, out)
    torch.cuda.synchronize()
    return out, ret


# ============================================================================ sweep: every config x variant x geometry
rejected = {}                           # (cfg, variant, K, nhw) -> error text
ran = set()
for vi, (variant, K, N) in enumerate(VARIANTS):
    for gi, nhw in enumerate(GEOMS):
        n, h, w = nhw
        M = n * h * w
        rows = min(M, ORACLE_ROWS)
        x, wt, bias, noise, scale, resid = make(variant, K, N, nhw, seed=100 * vi + gi)
        ref32 = reference(variant, x, wt, bias, noise, scale, resid, SLOPE)
        ref64 = reference(variant, x, wt, bias, noise, scale, resid, SLOPE, dt=torch.float64, rows=rows)
        rl_orc = rel(ref32[:rows], ref64)
        gate(f"oracle {variant} K{K} N{N} M{M} fp32 reference vs fp64 (pre-cast, {rows} rows) relL2 <= 1e-5", rl_orc <= 1e-5,
             f"variant={variant} M={M} N={N} K={K} nhw={nhw} relL2={rl_orc:.2e}")
        ref_bf, ref64_bf = ref32.to(BF), ref64.to(BF)
        del ref32, ref64
        outs = {}
        for cfg in ffn.cfgs:
            try:
                out, ret = launch(cfg, variant, x, wt, bias, noise, scale, resid, SLOPE, N, "nan")
            except Exception as ex:                                        # noqa: BLE001
                rejected[(cfg, variant, K, nhw)] = repr(ex)
                print(f"[{TAG} reject] cfg={cfg} variant={variant} M={M} N={N} K={K} nhw={nhw}: {ex!r}"[:600], flush=True)
                continue
            ran.add((cfg, variant, K, nhw))
            st = compare(out, ref_bf, (n, h, w, N), ret)
            rl64 = rel(out.reshape(M, N)[:rows].float(), ref64_bf.float())
            out2, _ = launch(cfg, variant, x, wt, bias, noise, scale, resid, SLOPE, N, "cd")
            rep = bw(out, out2)
            gate(f"sweep {variant} K{K} N{N} M{M} {cfg}", st["ok"] and rep == 0,
                 f"cfg={cfg} variant={variant} M={M} N={N} K={K} nhw={nhw} {fmt(st)} relL2_fp64({rows} rows)={rl64:.2e} "
                 f"elems={M * N} replay_0xCD_diffwords={rep}")
            outs[cfg] = out
            del out2, ret
        if "c4" in outs:
            # gemm_forward_configs.cu (S-001): c4e32 and c4ve64 are "bitwise vs c4"; c1 / c2 share the 64-wide K tile
            # (same accumulation order) so their agreement is reported, not claimed.
            xd = {c: bw(o, outs["c4"]) for c, o in outs.items() if c != "c4"}
            claimed = {c: xd[c] for c in SUBTILE_CFGS if c in xd}
            gate(f"sweep {variant} K{K} N{N} M{M} c4e32/c4ve64 bitwise vs c4 (configs.cu S-001 claim)",
                 claimed and all(v == 0 for v in claimed.values()),
                 f"variant={variant} M={M} N={N} K={K} nhw={nhw} diffwords_vs_c4={xd}")
        del outs, x, wt, bias, noise, scale, resid, ref_bf, ref64_bf
        torch.cuda.empty_cache()

for cfg in CORE_CFGS:
    missing = sorted((k[1], k[2], k[3]) for k in rejected if k[0] == cfg)
    gate(f"core config {cfg} runs on every 3x geometry",
         not missing and any(k[0] == cfg for k in ran), f"cfg={cfg} rejected_at={missing}")
print(f"[{TAG}] rejected (cfg, variant, K, nhw): {len(rejected)} of {len(rejected) + len(ran)} launches"
      + ("".join(f"\n[{TAG}]   {k}: {v}"[:400] for k, v in sorted(rejected.items())) if rejected else " -- none"), flush=True)

# ============================================================================ iso: epilogue isolation per variant x config
n, h, w = ISO
M = n * h * w
g = torch.Generator(device=dev).manual_seed(777)
rnd = lambda *s: torch.randn(*s, generator=g, device=dev)
PATTERN = [-1.0, -0.0, 0.0, 1.0, -2.0, 0.5, -0.5, 2.0]          # pre-activation boundary values (8 | N and 8 | M)
zeros_MN = lambda N: torch.zeros(M, N, device=dev)


def iso_launch(cfg, variant, x, wt, bias, noise, scale, resid, slope, N, name):
    """Forced launch for an isolation case; a config the sweep already recorded as rejected at ISO is omitted."""
    K = x.shape[3]
    if (cfg, variant, K, ISO) in rejected:
        print(f"[{TAG} iso omitted] {name}: cfg={cfg} rejected at {ISO} in the sweep", flush=True)
        return None
    try:
        return launch(cfg, variant, x, wt, bias, noise, scale, resid, slope, N, "nan")[0].reshape(M, N)
    except Exception as ex:                                                # noqa: BLE001
        gate(name, False, f"cfg={cfg} variant={variant} M={M} N={N} K={K} raised {ex!r}"[:600])
        return None


for cfg in ffn.cfgs:
    # ---- L1 / L1N: zero weight + nonzero bias == lrelu(bias) (bitwise)
    K, N = CIN, HID
    x = rnd(n, h, w, K).to(BF)
    w0 = torch.zeros(N, K, dtype=BF, device=dev)
    bias = rnd(N)
    exp02 = F.leaky_relu(zeros_MN(N) + bias, SLOPE).to(BF)
    exp03 = F.leaky_relu(zeros_MN(N) + bias, 0.3).to(BF)
    name = f"iso L1 {cfg} zero-weight + bias == lrelu(bias) broadcast (bitwise vs torch)"
    o = iso_launch(cfg, "L1", x, w0, bias, None, None, None, SLOPE, N, name)
    if o is not None:
        gate(name, bw(o, exp02) == 0 and finite(o),
             f"cfg={cfg} M={M} N={N} K={K} diffwords={bw(o, exp02)} finite={finite(o)} negbias={int((bias < 0).sum())}")
    name = f"iso L1 {cfg} slope 0.3 honoured (bitwise vs lrelu(bias, 0.3), != slope-0.2 result)"
    o = iso_launch(cfg, "L1", x, w0, bias, None, None, None, 0.3, N, name)
    if o is not None:
        gate(name, bw(o, exp03) == 0 and bw(o, exp02) > 0 and finite(o),
             f"cfg={cfg} M={M} N={N} K={K} diffwords_vs_0.3={bw(o, exp03)} diffwords_vs_0.2={bw(o, exp02)} "
             f"(0.3 vs 0.2 references differ in {bw(exp03, exp02)} words)")
    s_noise = rnd(M)
    s_scale = rnd(N) * 0.5
    name = f"iso L1N {cfg} zero-weight + bias (scale 0) == lrelu(bias) (bitwise vs torch)"
    o = iso_launch(cfg, "L1N", x, w0, bias, s_noise, torch.zeros(N, device=dev), None, SLOPE, N, name)
    if o is not None:
        gate(name, bw(o, exp02) == 0 and finite(o), f"cfg={cfg} M={M} N={N} K={K} diffwords={bw(o, exp02)} finite={finite(o)}")
    # ---- L1N: zero weight + zero bias + noise*scale == lrelu(noise*scale) (bitwise: fp32 product, +0 + 0 + p = p)
    expn = F.leaky_relu((zeros_MN(N) + 0.0) + s_noise[:, None] * s_scale[None, :], SLOPE).to(BF)
    name = f"iso L1N {cfg} zero-weight + zero-bias + noise*scale == lrelu(noise*scale) (bitwise vs torch)"
    o = iso_launch(cfg, "L1N", x, w0, torch.zeros(N, device=dev), s_noise, s_scale, None, SLOPE, N, name)
    if o is not None:
        gate(name, bw(o, expn) == 0 and finite(o),
             f"cfg={cfg} M={M} N={N} K={K} diffwords={bw(o, expn)} finite={finite(o)} neg_preact={int((s_noise[:, None] * s_scale[None, :] < 0).sum())}")
    # With bias AND noise*scale both nonzero the pre-activation (acc + bias) + noise*scale has two fp32 roundings in
    # torch (product, then sum) but nvcc may contract the EVT's multiply and add into one FMA (one rounding): both are
    # legitimate fp32 epilogues, so every word must equal one of the two references; which one is reported.
    pre_sep = (zeros_MN(N) + bias) + s_noise[:, None] * s_scale[None, :]
    pre_fma = ((zeros_MN(N) + bias).double() + s_noise.double()[:, None] * s_scale.double()[None, :]).float()
    expn3, expn3f = F.leaky_relu(pre_sep, 0.3).to(BF), F.leaky_relu(pre_fma, 0.3).to(BF)
    expn2, expn2f = F.leaky_relu(pre_sep, SLOPE).to(BF), F.leaky_relu(pre_fma, SLOPE).to(BF)
    name = f"iso L1N {cfg} slope 0.3 honoured with bias + noise*scale (bitwise vs separate-rounding OR fma reference, != 0.2)"
    o = iso_launch(cfg, "L1N", x, w0, bias, s_noise, s_scale, None, 0.3, N, name)
    if o is not None:
        eq_s = o.view(torch.int16) == expn3.view(torch.int16)
        eq_f = o.view(torch.int16) == expn3f.view(torch.int16)
        gate(name, bool((eq_s | eq_f).all()) and bw(o, expn2) > 0 and bw(o, expn2f) > 0 and finite(o),
             f"cfg={cfg} M={M} N={N} K={K} words: equal-both={int((eq_s & eq_f).sum())} fma-only={int((eq_f & ~eq_s).sum())} "
             f"separate-only={int((eq_s & ~eq_f).sum())} neither={int((~eq_s & ~eq_f).sum())} "
             f"(separate vs fma references differ in {bw(expn3, expn3f)} words) diffwords_vs_0.2={bw(o, expn2)}")
    # ---- activation boundary through the bias row (L1) and the noise column (L1N): x = +1 so every product is +0.0 and
    #      the accumulator is +0.0 unambiguously; +0.0 + (-0.0) = +0.0 in fp32 RN, so the -0.0 lane's pre-activation is
    #      +0.0 on both sides.  Bitwise vs torch on the identical fp32 arithmetic; the -0.0 handling is reported.
    x1 = torch.ones(n, h, w, K, dtype=BF, device=dev)
    pat_b = torch.tensor(PATTERN, device=dev).repeat(N // len(PATTERN))
    expb = F.leaky_relu(zeros_MN(N) + pat_b, SLOPE).to(BF)
    name = f"iso L1 {cfg} activation boundary via bias (-1,-0,+0,+1,-2,.5,-.5,2 pre-activations; bitwise vs torch)"
    o = iso_launch(cfg, "L1", x1, w0, pat_b, None, None, None, SLOPE, N, name)
    if o is not None:
        idx = {v: PATTERN.index(v) for v in (-1.0, 1.0, -2.0)}
        negz = o[:, 1::len(PATTERN)]                                # channels whose bias is -0.0
        posz = o[:, 2::len(PATTERN)]
        gate(name, bw(o, expb) == 0 and finite(o),
             f"cfg={cfg} M={M} N={N} K={K} diffwords={bw(o, expb)} out(-1)={hexw(o[0, idx[-1.0]])}={float(o[0, idx[-1.0]]):.6g} "
             f"out(+1)={hexw(o[0, idx[1.0]])} out(-2)={float(o[0, idx[-2.0]]):.6g} "
             f"bias=-0.0 lanes: zero={bool((negz.float() == 0).all())} signbit_set={int(torch.signbit(negz.float()).sum())}/{negz.numel()} "
             f"bias=+0.0 lanes: zero={bool((posz.float() == 0).all())} signbit_set={int(torch.signbit(posz.float()).sum())}/{posz.numel()} "
             f"(convention: +0.0 accumulator + (-0.0) bias = +0.0 pre-activation -> +0.0 output)")
    pat_m = torch.tensor(PATTERN, device=dev).repeat(M // len(PATTERN))
    expm = F.leaky_relu((zeros_MN(N) + 0.0) + pat_m[:, None] * torch.ones(1, N, device=dev), SLOPE).to(BF)
    name = f"iso L1N {cfg} activation boundary via noise column (scale 1, zero bias; bitwise vs torch)"
    o = iso_launch(cfg, "L1N", x1, w0, torch.zeros(N, device=dev), pat_m, torch.ones(N, device=dev), None, SLOPE, N, name)
    if o is not None:
        negz = o[1::len(PATTERN), :]
        gate(name, bw(o, expm) == 0 and finite(o),
             f"cfg={cfg} M={M} N={N} K={K} diffwords={bw(o, expm)} out(-1 row)={hexw(o[0, 0])} out(+1 row)={hexw(o[3, 0])} "
             f"noise=-0.0 rows: zero={bool((negz.float() == 0).all())} signbit_set={int(torch.signbit(negz.float()).sum())}/{negz.numel()}")
    # ---- -0.0 accumulator probe (report only): x = -1, w = +0 -> every product is -0.0; bias -0.0.  IEEE gives a -0.0 sum,
    #      but the tensor-core reduction's sign-of-zero is hardware-defined, so the gate is only "all zeros, finite".
    xm = torch.full((n, h, w, K), -1.0, dtype=BF, device=dev)
    bneg0 = torch.full((N,), -0.0, device=dev)
    name = f"iso L1 {cfg} -0.0 accumulator probe (x=-1, w=+0, bias=-0.0): output all zero and finite"
    o = iso_launch(cfg, "L1", xm, w0, bneg0, None, None, None, SLOPE, N, name)
    if o is not None:
        tref = xm.reshape(M, K).float() @ w0.float().t() + bneg0
        gate(name, bool((o.float() == 0).all()) and finite(o),
             f"cfg={cfg} M={M} N={N} K={K} kernel signbit_set={int(torch.signbit(o.float()).sum())}/{o.numel()} "
             f"(torch fp32 matmul + bias: signbit_set={int(torch.signbit(tref).sum())}/{tref.numel()}); LeakyReLU keeps the sign "
             f"of a zero pre-activation (v > 0 ? v : v*alpha)")
    # ---- L3: zero weight + residual == residual (bitwise); planted +-0.0 residuals reported
    K3, N3 = HID, CIN
    x3 = rnd(n, h, w, K3).to(BF)
    w03 = torch.zeros(N3, K3, dtype=BF, device=dev)
    res = rnd(n, h, w, N3).to(BF)
    name = f"iso L3 {cfg} zero-weight + residual == residual (bitwise)"
    o = iso_launch(cfg, "L3", x3, w03, None, None, None, res, 0.0, N3, name)
    if o is not None:
        gate(name, bw(o, res.reshape(M, N3)) == 0 and finite(o),
             f"cfg={cfg} M={M} N={N3} K={K3} diffwords={bw(o, res.reshape(M, N3))} finite={finite(o)}")
    res2 = res.clone()
    res2.view(-1)[::97] = -0.0
    res2.view(-1)[1::97] = 0.0
    x31 = torch.ones(n, h, w, K3, dtype=BF, device=dev)             # +0.0 products -> +0.0 accumulator
    exp3 = (zeros_MN(N3) + res2.reshape(M, N3).float()).to(BF)
    name = f"iso L3 {cfg} zero-weight + residual with planted -0.0/+0.0 (bitwise vs torch fp32 add)"
    o = iso_launch(cfg, "L3", x31, w03, None, None, None, res2, 0.0, N3, name)
    if o is not None:
        negz = o.reshape(-1)[::97]
        gate(name, bw(o, exp3) == 0 and finite(o),
             f"cfg={cfg} M={M} N={N3} K={K3} diffwords={bw(o, exp3)} planted_-0.0={negz.numel()} "
             f"out_signbit_set={int(torch.signbit(negz.float()).sum())} out_zero={bool((negz.float() == 0).all())} "
             f"(convention: -0.0 residual + +0.0 accumulator -> +0.0 output)")
    del x, w0, x1, xm, x3, w03, res, res2, x31, exp02, exp03, expn, expn2, expn3, expb, expm, exp3
torch.cuda.empty_cache()

# ---- random operands at slope 0.3 vs the fp32 reference (the slope also reaches the tolerance path)
for variant, K, N in (("L1", CIN, HID), ("L1N", CIN, HID)):
    x, wt, bias, noise, scale, resid = make(variant, K, N, ISO, seed=4242)
    ref_bf = reference(variant, x, wt, bias, noise, scale, resid, 0.3).to(BF)
    for cfg in ffn.cfgs:
        if (cfg, variant, K, ISO) in rejected:
            continue
        out, ret = launch(cfg, variant, x, wt, bias, noise, scale, resid, 0.3, N, "nan")
        st = compare(out, ref_bf, (n, h, w, N), ret)
        gate(f"iso {variant} {cfg} random operands slope 0.3 vs fp32 reference", st["ok"],
             f"cfg={cfg} variant={variant} M={M} N={N} K={K} slope=0.3 {fmt(st)}")
    del x, wt, bias, noise, scale, resid, ref_bf

# ============================================================================ binding contract
fn0 = getattr(ffn.mod, ffn.cfgs[0])


def expect_reject(name, needle, *args):
    try:
        fn0(*args)
        torch.cuda.synchronize()
    except RuntimeError as ex:
        gate(name, needle in str(ex), f"needle={needle!r} error={str(ex).splitlines()[0][:200]!r}")
    else:
        gate(name, False, f"binding accepted the call (expected {needle!r})")


xb = torch.randn(n, h, w, CIN, device=dev).to(BF)
wb = torch.randn(HID, CIN, device=dev).to(BF)
bb = torch.randn(HID, device=dev)
ob = torch.full((n, h, w, HID), NAN, dtype=BF, device=dev)
x2 = torch.randn(n, h, w, CIN + 2, device=dev).to(BF)
w2 = torch.randn(HID, CIN + 2, device=dev).to(BF)
expect_reject(f"binding rejects K = {CIN + 2} (the raw Cin of a noise block's W1; Cin % 8 == 0 required)", "multiples of 8",
              x2, w2, bb, None, None, SLOPE, None, None)
expect_reject("binding rejects weight Cin != input Cin", "Cin must match", xb, w2, bb, None, None, SLOPE, None, None)
expect_reject("binding rejects an epilogue-free call (no bias/slope/residual)", "unsupported epilogue",
              xb, wb, None, None, None, None, None, ob)
expect_reject("binding rejects bias without slope", "unsupported epilogue", xb, wb, bb, None, None, None, None, ob)
expect_reject("binding rejects noise+scale+slope without bias", "unsupported epilogue",
              xb, wb, None, torch.randn(M, device=dev), torch.randn(HID, device=dev), SLOPE, None, ob)
gate("epilogue-free rejection leaves the NaN-poisoned out= untouched", bool(torch.isnan(ob.float()).all()), "")
del xb, wb, bb, ob, x2, w2

# ============================================================================ rule: the deterministic configuration rule (sm100 exact values)


def cfg_spy():
    """A spy on every extension entry (the module attributes _call resolves with getattr)."""
    return Spy(*[(ffn.mod, c) for c in ffn.cfgs])


def public(inst, variant, x, wt, bias, noise, scale, resid, out=None):
    if variant == "L1":
        return inst.l1(x, wt, bias, SLOPE, out=out)
    if variant == "L1N":
        return inst.l1n(x, wt, bias, noise, scale, SLOPE, out=out)
    return inst.l3(x, wt, resid, out=out)


# the sm100 rule (sm100/gemm_forward._RULE, B200 measurement of 2026-09-18): the workload keys and the band edges
RULE_EXPECT = {("L1", 32768): "c4e32", ("L1", 131072): "c4e32", ("L1", 524288): "c4ve64",
               ("L1N", 32768): "c4e32", ("L1N", 131072): "c4", ("L1N", 524288): "c2",
               ("L3", 32768): "c4e32", ("L3", 131072): "c4e32", ("L3", 524288): "c4e32"}
EDGE_EXPECT = [("L1", 1, "c4"), ("L1", 16384, "c4"), ("L1", 16385, "c4e32"), ("L1", 262144, "c4e32"), ("L1", 262145, "c4ve64"),
               ("L1N", 65536, "c4e32"), ("L1N", 65537, "c4"), ("L1N", 262144, "c4"), ("L1N", 262145, "c2"), ("L3", 1, "c4e32")]
RULE_KEYS = [(v, M, N, K, RULE_EXPECT[(v, M)]) for (v, M, N, K) in WORKLOAD_KEYS] + \
            [(v, M, HID if v != "L3" else CIN, CIN if v != "L3" else HID, cfg) for v, M, cfg in EDGE_EXPECT]
for v, M, Nn, Kk, want in RULE_KEYS:
    key = (v, M, Nn, Kk)
    with cfg_spy() as sp:
        try:
            got1, got2 = GF.config_for(*key), GF.config_for(*key)
        except Exception as ex:                                            # noqa: BLE001
            got1 = got2 = f"raised {ex!r}"
    gate(f"rule config_for{key} == {want} (sm100 rule, deterministic), a built configuration, no extension call",
         got1 == want and got2 == want and got1 in ffn.cfgs and sp.total == 0, f"got={got1}/{got2} spy={sp.total}")
rule_cfgs = {cfg for rule in GF._RULE.values() for _, cfg in rule}
gate("rule: every configuration the rule names is built, and the rule covers L1 / L1N / L3",
     rule_cfgs <= set(ffn.cfgs) and set(GF._RULE) == {"L1", "L1N", "L3"} and set(GF.CONFIG_NAMES) == set(ffn.cfgs),
     f"rule configurations {sorted(rule_cfgs)}; built {list(ffn.cfgs)}")
OUT_OF_RULE = [("L1", 512, 1004, CIN), ("L1N", 512, HID, 1540), ("L2", 512, HID, CIN), ("L3", 0, CIN, HID), ("L1", -1, HID, CIN)]
for key in OUT_OF_RULE:
    with cfg_spy() as sp:
        ok, msg = raises(lambda: GF.config_for(*key))
    gate(f"rule: out-of-rule key {key} raises UnsupportedOperation, extension untouched", ok and sp.total == 0, f"{msg[:100]} spy={sp.total}")
# the public entries on operands outside the rule: rejected before any launch
x1540 = torch.randn(1, 8, 8, 1540, device=dev).to(BF)                       # K = 1540 (K % 8 != 0)
w1540 = torch.randn(HID, 1540, device=dev).to(BF); b1540 = torch.randn(HID, device=dev)
with cfg_spy() as sp:
    ok, msg = raises(lambda: ffn.l1(x1540, w1540, b1540, SLOPE))
gate("rule: l1 at K = 1540 (K % 8 != 0) raises UnsupportedOperation before any launch", ok and sp.total == 0, f"{msg[:100]} spy={sp.total}")
x1004 = torch.randn(2, 16, 16, 512, device=dev).to(BF)                       # N = 1004 (N % 8 != 0)
w1004 = torch.randn(1004, 512, device=dev).to(BF); b1004 = torch.randn(1004, device=dev)
with cfg_spy() as sp:
    ok, msg = raises(lambda: ffn.l1n(x1004, w1004, b1004, torch.randn(512, device=dev), torch.randn(1004, device=dev), SLOPE))
gate("rule: l1n at N = 1004 (N % 8 != 0) raises UnsupportedOperation before any launch", ok and sp.total == 0, f"{msg[:100]} spy={sp.total}")
x1004 = torch.randn(2, 16, 16, 1004, device=dev).to(BF); w1004 = torch.randn(512, 1004, device=dev).to(BF)
with cfg_spy() as sp:
    ok, msg = raises(lambda: ffn.l3(x1004, w1004, torch.randn(2, 16, 16, 512, device=dev).to(BF)))
gate("rule: l3 at K = 1004 (K % 8 != 0) raises UnsupportedOperation before any launch", ok and sp.total == 0, f"{msg[:100]} spy={sp.total}")
x1540 = w1540 = b1540 = x1000 = w1000 = b1000 = x1004 = w1004 = None      # (a del would read as undefined to pyflakes' deferred lambda analysis)
# valid UNLISTED geometries are served by the rule's configuration (no table entry exists for them)
for variant, K, Nn, nhw, label in (("L1", 512, 1024, (1, 27, 37), "M = 999 at the 1x width"), ("L1N", 512, 1024, (2, 16, 16), "the 1x width (512 -> 1024)")):
    x, wt, bias, noise, scale, resid = make(variant, K, Nn, nhw, seed=9500 + len(label))
    Mu = nhw[0] * nhw[1] * nhw[2]
    want = GF.config_for(variant, Mu, Nn, K)
    ref_bf = reference(variant, x, wt, bias, noise, scale, resid, SLOPE).to(BF)
    with cfg_spy() as sp:
        y = public(ffn, variant, x, wt, bias, noise, scale, resid)
        torch.cuda.synchronize()
    st = compare(y, ref_bf, (*nhw, Nn))
    others = {c: v for c, v in sp.counts.items() if c != want}
    gate(f"rule: {variant} on the unlisted geometry {label} (M = {Mu}) runs the rule's {want} once and is correct vs the fp32 reference",
         sp.counts.get(want) == 1 and all(v == 0 for v in others.values()) and st["ok"], f"calls={sp.counts} {fmt(st)}")
    del x, wt, bias, noise, scale, resid, ref_bf, y
# l1 / l1n / l3 on a workload key run exactly the rule's configuration, once, bitwise the forced _call of it
nhw = (NPROD, 8, 8)
Mt = NPROD * 64
for vi, (variant, K, N) in enumerate(VARIANTS):
    key = (variant, Mt, N, K)
    want = GF.config_for(*key)
    x, wt, bias, noise, scale, resid = make(variant, K, N, nhw, seed=9000 + vi)
    ref_bf = reference(variant, x, wt, bias, noise, scale, resid, SLOPE).to(BF)
    with cfg_spy() as sp:
        y = public(ffn, variant, x, wt, bias, noise, scale, resid)
        torch.cuda.synchronize()
    st = compare(y, ref_bf, (NPROD, 8, 8, N))
    others = {c: v for c, v in sp.counts.items() if c != want}
    gate(f"rule: {variant} on the workload key {key} runs exactly {want} (== the rule's {RULE_EXPECT[(variant, Mt)]}) once and is correct vs the fp32 reference",
         want == RULE_EXPECT[(variant, Mt)] and sp.counts.get(want) == 1 and all(v == 0 for v in others.values()) and st["ok"],
         f"calls={sp.counts} {fmt(st)}")
    forced, ret = launch(want, variant, x, wt, bias, noise, scale, resid, SLOPE, N, "nan")
    gate(f"rule: {variant} public output bitwise == forced _call({want})", bw(y, forced) == 0 and ret.data_ptr() == forced.data_ptr(),
         f"diffwords={bw(y, forced)}")
    del x, wt, bias, noise, scale, resid, ref_bf, y, forced, ret
    torch.cuda.empty_cache()

GATES.route("rejected_launches", len(rejected)); GATES.route("rule", {v: [(b, c) for b, c in rule] for v, rule in GF._RULE.items()})
print(f"[{TAG}] rejected_launches {len(rejected)} runtime_s {time.time() - T0:.1f}", flush=True)
sys.exit(GATES.finish())
