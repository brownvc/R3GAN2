#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Fused effective-weight (normweight) BOUNDARY battery.

The forward's register-resident fast path covers rows K <= NW_KMAX = 8*NT = 2048 (normweight_kernel.cu: NT, NW_KMAX,
nw_fwd_row_fast guards k < K), selected by the row length alone (normweight_run: max_k over a batch; normweight_run1:
the single weight's K); longer rows take the generic row loop nw_fwd_row, which the kernel claims is bitwise-identical;
the backward has ONE path nw_bwd_row.  The R3GAN2_NW_FAST switch is gone: the fast / generic split is a fixed function
of K, so the path of every configuration is reported from K and never forced.  The generic-vs-fast equivalence is
proven through the kernel itself by the mixed-K batches (one K <= 2048 member next to one K > 2048 member: the whole
batch takes the generic path and must be BITWISE the per-weight single calls, which take the fast path for the short
member) and by the boundary configurations K = 2047 / 2048 / 2049 against the fp64 oracle.
Oracle: torch fp64 on the same fp32 operands by the documented formula eff = scale * xc / (EPS + ||xc||_row / sqrt(K)),
xc = x - mean_row(x) if centered, EPS = 1e-4 (ffn_reference.effective_weight_ref, the package's own definition in
reference, imported through tests/ffn_fixture as R; the application's model modules are BLOCKED
in this process); grads vs fp64 autograd of that formula.  The kernel is exercised through the
ops-level entries ops.normweight.effective_weight / effective_weights (the batched form is the oracle chain of
test_blockops; the API's effective_weight is the single form, certified in test_normweight).
Gates: fp32 out, well-scaled classes: relL2 <= 1e-5 and maxabs <= 1e-5*max|ref| (fp32 accumulation error is
  ~1e-7..1e-6; a row truncated at the fast-path limit shifts every K=2049 output by ~2.4e-4, i.e. > 20x the gate;
  a certified mutant section shows the gates separate the correct formula from tail-dropping mutants);
  bf16 out: every element within half a bf16 ulp (2^-8 rel) of the fp64 value + fp32 noise (4e-6 rel + 1e-6 max)
  and <= 1% words differing from the rounded oracle (classes with per-element distinct values); grads relL2 <= 1e-5
  and maxabs <= 1e-5*max|ref| vs fp64 autograd (bf16 outputs: the bf16-valued upstream grad is upcast exactly by both
  sides); zero rows and dyadic-constant centered rows: exactly 0 (finite); non-dyadic constant centered rows are
  EPS-DOMINATED: the fp32 row mean is off by ~1 ulp, so eff = scale*delta/(EPS+|delta|) -> gated by the bound
  scale*Delta/EPS with Delta = 2*(ceil(K/NT)+10)*2^-24*|c|, and grads by relL2 <= 1e-5 + 2*Delta/EPS (a = s/n with
  n = EPS+|delta| instead of EPS); 1e30 rows: sum of squares overflows fp32 in the kernel AND in the PyTorch chain
  (both give 0) -> gated finite and equal to the fp32 chain, the fp64 relL2 is reported (contract limitation);
  mixed-K batch (one K <= 2048, one K > 2048 -> generic for the whole batch) == per-weight single calls BITWISE fwd
  and bwd (the generic-vs-fast claim, through the kernel); 10 poisoned replays bitwise.  Outputs are allocated by the
  binding, so they are poisoned through the caching allocator: NaN-filled blocks of the exact sizes are freed right
  before the launch and the data_ptr is checked to prove the hit.
Notes: scale is a Python float and centered a flag (binding: std::vector<double> / std::vector<int64_t>); the
  autograd Function returns (None, None, None, *gxs) -> x is the only differentiable operand.
argv: --quick (shorter sweep).  Structured result through tests/_gates.py; exit 0 iff every gate passes.  GPU (B200).
"""
import os, sys, math
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker, blocked_imported   # noqa: E402  (puts the tree root on sys.path)
install_blocker()                                                          # the application's model modules are absent from here on
from _gates import Gates                                                   # noqa: E402
import torch                                                               # noqa: E402
_ARGS = sys.argv[1:] if __name__ == "__main__" else []
from R3GAN2.kernels.ops.normweight import effective_weights, effective_weight, EPS   # noqa: E402
from ffn_fixture import R                                                  # noqa: E402  (the reference mathematics of tests/reference)

TAG = "NWB"; dev = "cuda"
G = Gates("test_normweight_boundary", tag=TAG, verbose=True)
NT, NW_KMAX = 256, 8 * 256            # normweight_kernel.cu: NT, NW_KMAX
U32 = 2.0 ** -24                       # fp32 unit roundoff
QUICK = "--quick" in _ARGS
def path_of(max_k): return "fast" if max_k <= NW_KMAX else "generic"     # fixed by the row length (no switch)

_N = {"gates": 0, "fails": 0, "hit": 0, "miss": 0}
def gate(name, cond, detail=""):
    cond = G.gate(name, cond, detail); _N["gates"] += 1; _N["fails"] += (0 if cond else 1)
    return cond
def rl(a, b):
    a = a.double(); b = b.double(); return float(((a - b).norm() / b.norm().clamp_min(1e-30)).item())
def bits(a, b):
    it = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return int((a.contiguous().view(it) != b.contiguous().view(it)).sum())
def finite(t): return bool(torch.isfinite(t.float()).all())
def poison(sizes):
    """Allocate NaN-filled tensors of the exact (numel, dtype) the binding will allocate next and free them, so the
    caching allocator hands the poisoned blocks back (lowest-address best fit); returns their data_ptrs."""
    ts = [torch.full((n,), float("nan"), device=dev, dtype=dt) for n, dt in sizes]
    ptrs = [t.data_ptr() for t in ts]; del ts; return ptrs
def note_hit(t, ptrs):
    hit = t.data_ptr() in ptrs; _N["hit" if hit else "miss"] += 1; return hit

# ----------------------------------------------------------------------------------------------- value classes
CLASSES = ["zeros", "const_dyadic", "const_generic", "tiny", "large", "alternating", "heavy_round", "extreme_one",
           "randn", "rand", "mixed_rows", "huge1e30"]
CONST_DYADIC = [1.0, -0.75, 3.0, 0.5]
CONST_GENERIC = [0.1, -0.3, 0.785398, 1e-3]
WORD_GATE_CLASSES = {"randn", "rand", "extreme_one", "tiny", "large", "heavy_round", "mixed_rows"}   # per-element distinct values
def make_x(cls, R, K, gen):
    """fp32 [R, K] on the device (generated on the host with `gen` -> identical in the child process)."""
    r = torch.arange(R, dtype=torch.float32).view(R, 1); k = torch.arange(K, dtype=torch.float32).view(1, K)
    if cls == "zeros": x = torch.zeros(R, K)
    elif cls == "const_dyadic": x = torch.tensor(CONST_DYADIC)[torch.arange(R) % 4].view(R, 1).expand(R, K).clone()
    elif cls == "const_generic": x = torch.tensor(CONST_GENERIC)[torch.arange(R) % 4].view(R, 1).expand(R, K).clone()
    elif cls == "tiny": x = torch.randn(R, K, generator=gen) * 1e-30
    elif cls == "large": x = torch.randn(R, K, generator=gen) * 1e16          # bf16-safe AND sum-of-squares fp32-safe
    elif cls == "huge1e30": x = torch.randn(R, K, generator=gen) * 1e30       # bf16-safe, sum of squares overflows fp32
    elif cls == "alternating": x = (1.0 - 2.0 * (k % 2)) * (1.0 + r / R)
    elif cls == "heavy_round": x = 1.0 + (k + r) * 2.0 ** -9
    elif cls == "extreme_one":
        x = torch.randn(R, K, generator=gen) * 1e-3; x[torch.arange(R), (torch.arange(R) * 97) % K] = 1e3
    elif cls == "randn": x = torch.randn(R, K, generator=gen)
    elif cls == "rand": x = torch.rand(R, K, generator=gen)
    elif cls == "mixed_rows":
        x = torch.randn(R, K, generator=gen); x[0] = 0.0; x[1] = 1.0
        x[2] = (1.0 - 2.0 * (k[0] % 2)); x[3] = torch.randn(K, generator=gen) * 1e-3; x[3, 7 % K] = 1e3
    else: raise ValueError(cls)
    return x.float().contiguous().to(dev)
def tol_class(cls, centered):
    if cls == "zeros" or (cls == "const_dyadic" and centered): return "exact_zero"
    if cls == "const_generic" and centered: return "eps_dominated"
    if cls == "huge1e30": return "overflow"
    return "well_scaled"

# ----------------------------------------------------------------------------------------------- references
def ref64(x64, centered, scale, K):      # the package's definition in fp64 (fp64 in -> fp64 out)
    return R.effective_weight_ref(x64, bool(centered), scale)
def chain32(x, centered, scale, dt):     # the same definition as the plain-torch fp32 chain (only used for the overflow class)
    return R.effective_weight_ref(x.float(), bool(centered), scale, dt)
def mutant64(x64, centered, scale, K, keep):
    """The row as if only its first `keep` elements were summed / written but divided by the full K: the fast path
    applied to a too-long row (keep = 2048), a generic loop dropping the ragged tail (keep = K - K % NT), off-by-one."""
    xs = x64[:, :keep]
    mean = xs.sum(dim=1, keepdim=True) / K if centered else 0.0
    xc = xs - mean; norm = (xc * xc).sum(dim=1, keepdim=True).sqrt()
    return scale * xc / (EPS + norm / math.sqrt(K))
def bf16_words_differ(a, b64):      # words of bf16 tensor `a` differing from the rounded fp64 tensor
    return bits(a.contiguous(), b64.to(torch.bfloat16).contiguous())

# ----------------------------------------------------------------------------------------------- one config
def run_config(K, R, shape, cls, centered, out_dtype, scale, gen, noncontig=False):
    dtn = "bf16" if out_dtype == torch.bfloat16 else "f32"
    cfg = (f"K={K} R={R} shape={tuple(shape)} cls={cls} centered={int(centered)} out={dtn} path={path_of(K)} "
           f"scale={scale:.4e}")
    name = f"K={K},R={R},{cls},c{int(centered)},{dtn}" + (",noncontig" if noncontig else "")
    x = make_x(cls, R, K, gen)
    if noncontig:            # reject original transposed storage; caller may explicitly materialize supported storage
        base = x.t().contiguous().clone().requires_grad_(True); xa = base.t()
        from unittest.mock import patch
        from R3GAN2.kernels.errors import UnsupportedOperation
        from R3GAN2.kernels.ops import normweight
        reached = []
        def no_native(*args, **kwargs):
            reached.append(True)
            raise AssertionError("noncontiguous input reached native normalization")
        refused = False
        with patch.object(normweight, "_ext", no_native):
            try:
                effective_weight(xa, centered, scale, out_dtype)
            except UnsupportedOperation as error:
                refused = "contiguous" in str(error)
        gate(f"reject-original-layout[{name}]", refused and not reached, "before native preparation")
        xa = xa.contiguous()   # explicit caller materialization, with its gradient back to base retained
        name += ",caller-materialized"
    else:
        base = xa = x.view(shape).clone().requires_grad_(True)
    x64 = x.double().requires_grad_(True)
    e64g = ref64(x64, centered, scale, K); e64 = e64g.detach()
    # ---- forward (poisoned: out [R*K] out dtype, stats [R*3] fp32 -- allocated by the binding in this order)
    ptrs = poison([(R * K, out_dtype), (R * 3, torch.float32)])
    eff = effective_weight(xa, centered, scale, out_dtype)
    hit = note_hit(eff, ptrs)
    out = eff.detach().reshape(R, K)
    meta_ok = (tuple(eff.shape) == tuple(xa.shape)) and eff.dtype == out_dtype and eff.is_contiguous()
    fin = finite(out)
    tc = tol_class(cls, centered)
    o64 = out.double(); err = (o64 - e64).abs(); maxref = float(e64.abs().max()); maxabs = float(err.max())
    r2 = rl(o64, e64); ratio = maxabs / maxref if maxref > 0 else float("inf")
    if tc == "exact_zero":
        ok = fin and float(out.float().abs().max()) == 0.0
        det = f"[exact_zero] max|out|={float(out.float().abs().max()):.3e} (must be 0) max|ref|={maxref:.3e}"
    elif tc == "eps_dominated":
        c = x[:, :1].abs().double(); delta = 2.0 * (math.ceil(K / NT) + 10) * U32 * c; bound = scale * delta / EPS
        worst = float((o64.abs() / bound).max())
        ok = fin and worst <= 1.0
        det = f"[eps_dominated] max|out|={float(o64.abs().max()):.3e} max(|out|/bound)={worst:.3f} (bound=scale*Delta/EPS, ref=0)"
    elif tc == "overflow":
        ch = chain32(x, centered, scale, out_dtype); rc = rl(out.float(), ch.float())
        ok = fin and rc <= 2e-6
        det = f"[overflow] relL2-vs-fp32-chain={rc:.3e} chain-finite={finite(ch)} max|out|={float(out.float().abs().max()):.3e} relL2-vs-fp64={r2:.3e} (fp64 NOT matched: fp32 sum of squares overflows in kernel and chain)"
    else:
        if out_dtype == torch.float32:
            ok = fin and r2 <= 1e-5 and maxabs <= 1e-5 * maxref
            det = f"relL2={r2:.3e} (<=1e-5) maxabs/maxref={ratio:.3e} (<=1e-5)"
        else:
            tol = (2.0 ** -8 + 4e-6) * e64.abs() + 1e-6 * maxref
            elem_ok = bool((err <= tol).all())
            # words-differ gate only where values are per-element distinct: a row of equal magnitudes (alternating,
            # constant rows, mixed_rows rows 0-3) sitting within fp32 noise of a bf16 tie legitimately flips whole.
            r0 = 4 if cls == "mixed_rows" else 0
            nd = bf16_words_differ(out[r0:], e64[r0:]); frac = nd / max(out[r0:].numel(), 1)
            word_gate = cls in WORD_GATE_CLASSES
            ok = fin and elem_ok and (frac <= 0.01 or not word_gate)
            det = f"relL2={r2:.3e} bf16 elem-within-half-ulp={elem_ok} words-differ={nd} ({frac*100:.3f}% {'<=1%' if word_gate else 'reported, equal-magnitude rows'}) maxabs/maxref={ratio:.3e}"
        if cls == "mixed_rows":
            z0 = float(out[0].float().abs().max()); z1 = float(out[1].float().abs().max()) if centered else 0.0
            rr = rl(o64[4:], e64[4:]); rows_ok = z0 == 0.0 and z1 == 0.0 and rr <= (1e-5 if out_dtype == torch.float32 else 4e-3)
            ok = ok and rows_ok; det += f" | zero-row max {z0:.1e} const-row max {z1:.1e} rows[4:] relL2 {rr:.3e}"
    gate(f"fwd[{name}]", ok and meta_ok, f"{cfg} | {det} | shape/dtype/contig={meta_ok} finite={fin} poison_hit={hit}")
    # ---- backward (poisoned: gx [R*K] fp32)
    g = torch.randn(R, K, generator=gen).to(out_dtype).to(dev)
    ptr2 = poison([(R * K, torch.float32)])
    eff.backward(g.view(eff.shape))
    gx = base.grad
    hit2 = note_hit(gx, ptr2) if not noncontig else False
    gx2 = gx.t().reshape(R, K) if noncontig else gx.reshape(R, K)
    g64 = g.double()
    gx64 = torch.autograd.grad(e64g, x64, g64)[0]
    finb = finite(gx2); rb = rl(gx2, gx64); maxg = float(gx64.abs().max()); mab = float((gx2.double() - gx64).abs().max())
    ratio_b = mab / maxg if maxg > 0 else float("inf")
    if tc == "eps_dominated":
        c = x[:, :1].abs().double(); delta = 2.0 * (math.ceil(K / NT) + 10) * U32 * c
        row_rl = ((gx2.double() - gx64).norm(dim=1) / gx64.norm(dim=1).clamp_min(1e-30)).view(R, 1)
        row_tol = 1e-5 + 2.0 * delta / EPS; worst = float((row_rl / row_tol).max())
        okb = finb and worst <= 1.0
        detb = f"[eps_dominated] relL2={rb:.3e} max(row relL2 / (1e-5+2*Delta/EPS))={worst:.3f}"
    elif tc == "overflow":
        xb = x.clone().requires_grad_(True); chain32(xb, centered, scale, out_dtype).backward(g); rc = rl(gx2, xb.grad)
        okb = finb and rc <= 1e-5
        detb = f"[overflow] relL2-vs-fp32-chain-grad={rc:.3e} max|gx|={float(gx2.abs().max()):.3e} relL2-vs-fp64={rb:.3e}"
    else:
        okb = finb and rb <= 1e-5 and mab <= 1e-5 * maxg
        detb = f"relL2={rb:.3e} (<=1e-5) maxabs/maxref={ratio_b:.3e} (<=1e-5)"
    metab = tuple(gx.shape) == tuple(base.shape) and gx.dtype == torch.float32
    gate(f"bwd[{name}]", okb and metab, f"{cfg} | {detb} | grad shape/dtype={metab} finite={finb} poison_hit={hit2} (bwd path=single nw_bwd_row)")
    del x, xa, base, x64, e64g, e64, eff, out, g, gx, gx64

# ----------------------------------------------------------------------------------------------- batches
def run_batch(name, specs, gen, replays=10):
    """specs: [(K, R, shape, cls, centered, scale)] -> batched effective_weights == per-weight singles BITWISE (fwd +
    bwd) and `replays` poisoned replays bitwise (both routes)."""
    max_k = max(s[0] for s in specs)
    for out_dtype in (torch.float32, torch.bfloat16):
        dtn = "bf16" if out_dtype == torch.bfloat16 else "f32"
        xs = [make_x(cls, R, K, gen).view(shape) for (K, R, shape, cls, c, s) in specs]
        cents = [c for (_, _, _, _, c, _) in specs]; scales = [s for (_, _, _, _, _, s) in specs]
        gs = [torch.randn(x.numel(), generator=gen).to(out_dtype).to(dev).view(x.shape) for x in xs]
        sizes = [(x.numel(), out_dtype) for x in xs] + [(x.shape[0] * 3, torch.float32) for x in xs]
        def batched():
            xa = [x.clone().requires_grad_(True) for x in xs]
            pf = poison(sizes); effs = effective_weights(xa, cents, scales, out_dtype); hf = [note_hit(e, pf) for e in effs]
            pb = poison([(x.numel(), torch.float32) for x in xs]); torch.autograd.backward(effs, gs)
            hb = [note_hit(x.grad, pb) for x in xa]
            return [e.detach() for e in effs], [x.grad for x in xa], hf, hb
        def singles():
            xa = [x.clone().requires_grad_(True) for x in xs]; effs = []; hf = []; hb = []
            for x, c, s in zip(xa, cents, scales):
                pf = poison([(x.numel(), out_dtype), (x.shape[0] * 3, torch.float32)])
                e = effective_weight(x, c, s, out_dtype); hf.append(note_hit(e, pf)); effs.append(e)
            for x, e, g in zip(xa, effs, gs):
                pb = poison([(x.numel(), torch.float32)]); e.backward(g); hb.append(note_hit(x.grad, pb))
            return [e.detach() for e in effs], [x.grad for x in xa], hf, hb
        eb, gb, hfb, hbb = batched(); es, gsg, hfs, hbs = singles()
        fd = [bits(a, b) for a, b in zip(eb, es)]; bd = [bits(a, b) for a, b in zip(gb, gsg)]
        paths = f"batch path={path_of(max_k)} (max_k={max_k}) singles paths={[path_of(K) for (K, *_r) in specs]} K={[K for (K, *_r) in specs]}"
        gate(f"batch[{name},{dtn}]_fwd_bitwise_vs_singles", sum(fd) == 0 and all(finite(e) for e in eb),
             f"{paths} | fwd diff words per tensor {fd} finite={[finite(e) for e in eb]} poison_hit batch={hfb} singles={hfs}")
        gate(f"batch[{name},{dtn}]_bwd_bitwise_vs_singles", sum(bd) == 0 and all(finite(g) for g in gb),
             f"{paths} | bwd diff words per tensor {bd} finite={[finite(g) for g in gb]} poison_hit batch={hbb} singles={hbs}")
        repf = repb = 0; miss = 0
        for _ in range(replays):
            e2, g2, hf2, hb2 = batched(); repf += sum(bits(a, b) for a, b in zip(e2, eb)); repb += sum(bits(a, b) for a, b in zip(g2, gb))
            miss += sum(1 for h in hf2 + hb2 if not h)
        gate(f"batch[{name},{dtn}]_replays{replays}_bitwise", repf == 0 and repb == 0,
             f"{paths} | replay diff words fwd {repf} bwd {repb} | poison misses {miss}/{replays * 2 * len(specs)}")
        del xs, gs, eb, gb, es, gsg

def run_single_replays(K, R, cls, centered, gen, replays=10):
    for out_dtype in (torch.float32, torch.bfloat16):
        dtn = "bf16" if out_dtype == torch.bfloat16 else "f32"; scale = 0.9 / math.sqrt(K)
        x = make_x(cls, R, K, gen); g = torch.randn(R, K, generator=gen).to(out_dtype).to(dev)
        def once():
            xa = x.clone().requires_grad_(True); pf = poison([(R * K, out_dtype), (R * 3, torch.float32)])
            e = effective_weight(xa, centered, scale, out_dtype); hf = note_hit(e, pf)
            pb = poison([(R * K, torch.float32)]); e.backward(g); hb = note_hit(xa.grad, pb)
            return e.detach(), xa.grad, hf, hb
        e0, g0, _, _ = once(); rf = rb = 0; miss = 0
        for _ in range(replays):
            e1, g1, hf, hb = once(); rf += bits(e1, e0); rb += bits(g1, g0); miss += (not hf) + (not hb)
        gate(f"replays{replays}[K={K},R={R},{cls},c{int(centered)},{dtn}]_bitwise", rf == 0 and rb == 0 and finite(e0) and finite(g0),
             f"K={K} R={R} path={path_of(K)} | replay diff words fwd {rf} bwd {rb} finite={finite(e0) and finite(g0)} poison misses {miss}/{2 * replays}")

# ----------------------------------------------------------------------------------------------- mutants
def run_mutants(gen):
    """The gates must separate the correct formula from tail-dropping mutants at the boundary (fp32 tolerance 1e-5;
    bf16 words-differ 1%).  Computed from the fp64 oracle; the kernel is also checked to be distinguishable from
    every mutant.  Unwritten tail elements are caught separately by the NaN poison (finite gate)."""
    for K in (2047, 2048, 2049, 3071, 3072, 3073, 4096):
        for centered in (1, 0):
            R = 64; scale = 0.9 / math.sqrt(K); x = make_x("randn", R, K, gen); x64 = x.double()
            e64 = ref64(x64, centered, scale, K); out = effective_weight(x, centered, scale, torch.float32).detach()
            r_ok = rl(out, e64)
            muts = [("last_elem_drop", K - 1)]
            if K > NW_KMAX: muts.append(("fast_path_on_long_row", NW_KMAX))
            if K % NT: muts.append(("ragged_tail_drop", K - K % NT))
            for mname, keep in muts:
                m = mutant64(x64, centered, scale, K, keep)
                r_mut = rl(m, e64[:, :keep]); r_ker = rl(out[:, :keep], m)
                wf = bf16_words_differ(m.to(torch.bfloat16), e64[:, :keep]) / m.numel()
                gate(f"mutant[K={K},c{centered},{mname},keep={keep}]_detectable", r_mut > 1e-5 and r_ker > 1e-5 and wf > 0.01 and r_ok <= 1e-5,
                     f"K={K} path={path_of(K)} | relL2(mutant,ref)={r_mut:.3e} (>1e-5) relL2(kernel,mutant)={r_ker:.3e} (>1e-5) "
                     f"bf16 words-differ(mutant,ref)={wf*100:.2f}% (>1%) | kernel relL2={r_ok:.3e} (<=1e-5) unwritten tail -> NaN poison")

# ----------------------------------------------------------------------------------------------- main
def main():
    gen = torch.Generator().manual_seed(1234)
    K_R = [(1024, 64), (2047, 97), (2048, 128), (2049, 131), (3071, 160), (3072, 192), (3073, 203), (4096, 256)]
    classes = list(CLASSES)
    if QUICK:
        K_R = [(1024, 64), (2048, 128), (2049, 131), (3073, 203)]
        classes = ["zeros", "const_generic", "extreme_one", "randn", "mixed_rows", "huge1e30"]
    print(f"[{TAG}] device={torch.cuda.get_device_name(0)} SMs={torch.cuda.get_device_properties(0).multi_processor_count} "
          f"torch={torch.__version__} NW_KMAX={NW_KMAX} (fast path K <= NW_KMAX, generic above: fixed by K) quick={QUICK}", flush=True)
    i = 0
    for K, R in K_R:
        for cls in classes:
            for centered in (1, 0):
                for out_dtype in (torch.float32, torch.bfloat16):
                    run_config(K, R, (R, K), cls, centered, out_dtype, (0.7 + 0.1 * (i % 5)) / math.sqrt(K), gen); i += 1
    # rows beyond per_sm*SMs (grid-stride + the fast kernel's prefetch loop), tiny row counts, production 4-D shapes
    extra = [(2047, 1201, "randn"), (2048, 1300, "rand"), (2049, 700, "randn"), (2048, 1, "randn"), (2049, 1, "randn"), (2049, 5, "mixed_rows")]
    for K, R, cls in extra:
        for centered in (1, 0):
            for out_dtype in (torch.float32, torch.bfloat16):
                run_config(K, R, (R, K), cls, centered, out_dtype, 0.9 / math.sqrt(K), gen)
    prod = [((3072, 1537), 1.0 / math.sqrt(1537)), ((3072, 32, 3, 3), 1.3 / math.sqrt(288)), ((1536, 3072), 1.0 / math.sqrt(3072))]
    pclasses = ["randn", "rand", "extreme_one", "mixed_rows", "zeros"] if not QUICK else ["randn", "mixed_rows"]
    for shape, scale in prod:
        R = shape[0]; K = 1
        for s in shape[1:]: K *= s
        for cls in pclasses:
            for centered in (1, 0):
                for out_dtype in (torch.float32, torch.bfloat16):
                    run_config(K, R, shape, cls, centered, out_dtype, scale, gen)
    run_config(3072, 96, (96, 3072), "randn", 1, torch.float32, 1.0 / math.sqrt(3072), gen, noncontig=True)
    run_config(2048, 96, (96, 2048), "randn", 0, torch.bfloat16, 1.0 / math.sqrt(2048), gen, noncontig=True)
    # batches: mixed row lengths force the generic path for the whole batch (== the fast-path singles bitwise: the
    # generic-vs-fast claim, through the kernel); all-short batches take nw_fwd_fast
    run_batch("mixed_1024_3072", [(1024, 64, (64, 1024), "randn", 1, 0.9 / 32.0), (3072, 96, (96, 3072), "randn", 0, 0.8 / math.sqrt(3072))], gen)
    run_batch("mixed_2048_2049", [(2048, 128, (128, 2048), "randn", 1, 0.7 / math.sqrt(2048)), (2049, 131, (131, 2049), "rand", 0, 1.1 / math.sqrt(2049))], gen)
    run_batch("mixed_2047_4096_extreme", [(2047, 97, (97, 2047), "extreme_one", 1, 0.9 / math.sqrt(2047)), (4096, 64, (64, 4096), "mixed_rows", 1, 0.9 / 64.0)], gen)
    run_batch("prod3_1537_288_3072", [(1537, 3072, (3072, 1537), "randn", 1, 1.0 / math.sqrt(1537)), (288, 3072, (3072, 32, 3, 3), "randn", 1, 1.3 / math.sqrt(288)),
                                      (3072, 1536, (1536, 3072), "randn", 0, 1.0 / math.sqrt(3072))], gen)
    run_batch("fast_two_prefetch_1024_2047", [(1024, 700, (700, 1024), "randn", 1, 0.9 / 32.0), (2047, 600, (600, 2047), "rand", 0, 0.8 / math.sqrt(2047))], gen)
    run_single_replays(2048, 128, "randn", 1, gen); run_single_replays(2049, 131, "randn", 1, gen); run_single_replays(3073, 64, "mixed_rows", 0, gen)
    run_mutants(gen)
    gate("model_modules_absent", not blocked_imported(), str(blocked_imported()))
    print(f"[{TAG}] gates={_N['gates']} failed={_N['fails']} poison_hits={_N['hit']} poison_misses={_N['miss']}", flush=True)
    G.route("device", torch.cuda.get_device_name(0)); G.route("quick", QUICK); G.route("NW_KMAX", NW_KMAX)
    sys.exit(G.finish(dict(poison_hits=_N["hit"], poison_misses=_N["miss"])))

if __name__ == "__main__":
    main()
