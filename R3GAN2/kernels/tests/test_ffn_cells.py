#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The feed-forward block on declared cells of SEVERAL geometries (every architecture of contract.ARCHS):
numerics vs the independent fp64 oracle, dominance over the native bf16 chain, bitwise contracts, cache behaviour, a
two-step training loop and gradient accumulation.  Model-free: api.FFNParams from tests/ffn_fixture, the oracle and
the native arm from reference/ffn_reference.py, the application's model modules blocked.
ARCHITECTURE-AGNOSTIC: the device's capability selects the package (contract.arch_of); nothing here names one.

Geometries (the supported geometries are a set of RULES, not a list; every cell below is declared through
ffn_fixture.configure_cells -> api.preflight before anything runs):
  3x        1536 -> 3072 -> 1536, 96 groups, at r8 / r16 / r32, the production batch N = 512 (--quick: 64; --batch=N changes only this fixture size) for the
            forward / backward / VJP sections and small declared batches for the cache / training / accumulation sections
  unlisted  1024 -> 2048 (64 groups) at r16 N4;  640 -> 1280 (40 groups) at r8 N2 (the image-pair kernel with an even
            batch);  2560 -> 5120 (160 groups) at r16 N2 -- its W3 rows (5120) exceed the pack's register capacity
            (3072), so the pack's GENERIC row path is exercised
  kinds     (noise, boundary) in (True, fp32_in), (True, normal), (False, normal), (False, fp32_out); --quick runs the
            unlisted geometries at (True, normal) and (False, fp32_out) only
Sections (argv selects; default all):
  fwd     forward vs the fp64 oracle with identical noise: output, a1, a2 (dominance over native bf16); forward ==
          forward_with_cache bitwise (same noise)                                                   2 per fwd cell
  frozen  the frozen-cache hit == miss == the cache-off route bitwise; an input gradient through a cached block
          (3x at r16 / r8 / r32, the wide geometry at r16, the 640 geometry at r8)                 2 per frozen cell
  bwd     ordinary backward vs the oracle: dx, dW1 / dW2 / dW3 (fp32 raw parameters), input / residual gain grads
                                                                                                    2 per fwd cell
  vjp     R1 flow: forward_with_cache + explicit_vjp vs the oracle, and the VJP's own backward (dW, gain grads)
                                                                                                    1 per fwd cell
  cache   cache mutations under the application's cache_key (in place, replacement, .data, alpha-only edits) ==
          fresh, bitwise; a .data write without invalidation is served from the cache until invalidate_caches
          (the 3x width and the wide geometry: 7 each; the alpha-only residual group: 1)                          15
  train2  two SGD+momentum steps of a 2-block residual group + EMA vs the fp64 oracle (dominance over native bf16);
          save / reload mid-run == uninterrupted bitwise; freeze -> EMA -> cached inference -> unfreeze -> train   3
  accum   gradient accumulation (2 x N/2) vs one batch: kernels vs the oracle (dominance) and kernels-accum vs
          kernels-batch within the oracle's own accumulation delta                                                3
Expected executed counts (``--plan`` prints them without a GPU): full 152, --quick 122 (1 preflight gate + the
sections above).  Exit 0 iff every gate passes (structured result through tests/_gates.py).
"""
import copy, os, sys
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
_ARGS = sys.argv[1:] if __name__ == "__main__" else []
QUICK = "--quick" in _ARGS
PLAN = "--plan" in _ARGS
ONLY = {a for a in _ARGS if not a.startswith("--")}
CIN, HID, CPG = 1536, 3072, 32
# A fixture-size override keeps the entire non-quick cell grid and every
# threshold, while fitting the simultaneous fp64 oracle tensors on smaller GPUs.
# The default full release workload remains 512. Record N_prod in every result.
_batches = [a for a in _ARGS if a.startswith("--batch=")]
if len(_batches) > 1:
    raise SystemExit("specify --batch=N at most once")
NPROD = int(_batches[0].split("=", 1)[1]) if _batches else (64 if QUICK else 512)
if NPROD < 2 or NPROD % 2:
    raise SystemExit("--batch=N requires a positive even fixture batch")
NSMALL = 8

# (label, cin, hidden, res, N): the fwd / bwd / vjp cells; the 3x width at the production batch, the unlisted ones small
GEOMS_3X = [("3x", CIN, HID, res, NPROD) for res in (32, 16, 8)]
GEOMS_UNLISTED = [("1024->2048", 1024, 2048, 16, 4), ("640->1280", 640, 1280, 8, 2), ("2560->5120", 2560, 5120, 16, 2)]
KINDS = [(True, "fp32_in"), (True, "normal"), (False, "normal"), (False, "fp32_out")]      # (noise, boundary)
KINDS_UNLISTED = KINDS if not QUICK else [(True, "normal"), (False, "fp32_out")]
FWD_CELLS = [(g, k) for g in GEOMS_3X for k in KINDS] + [(g, k) for g in GEOMS_UNLISTED for k in KINDS_UNLISTED]
# (label, cin, hidden, res, N, noise, boundary)
FROZEN_CELLS = [("3x", CIN, HID, 16, NSMALL, True, "normal"), ("3x", CIN, HID, 8, NSMALL, False, "fp32_out"),
                ("3x", CIN, HID, 32, NSMALL, False, "normal"), ("2560->5120", 2560, 5120, 16, 2, True, "normal"),
                ("640->1280", 640, 1280, 8, 2, False, "fp32_out")]
CACHE_GEOMS = [("3x", CIN, HID, 16, NSMALL), ("2560->5120", 2560, 5120, 16, 2)]           # no-noise normal blocks
SECTION_PLAN = dict(preflight=1, fwd=2 * len(FWD_CELLS), frozen=2 * len(FROZEN_CELLS), bwd=2 * len(FWD_CELLS),
                    vjp=len(FWD_CELLS), cache=7 * len(CACHE_GEOMS) + 1, train2=3, accum=3)
if PLAN:
    print(f"[CELLS plan] quick={QUICK} fwd_cells {len(FWD_CELLS)} " + ", ".join(f"{k} {v}" for k, v in SECTION_PLAN.items())
          + f", total {sum(SECTION_PLAN.values())}")
    sys.exit(0)

from pytest_model_independence import install_blocker   # noqa: E402
install_blocker()                                        # the model modules are unimportable from here on
import torch                                             # noqa: E402
import torch.nn as nn                                    # noqa: E402
from _gates import Gates                                 # noqa: E402
from ffn_fixture import (make_params, make_gains, cl as _cl, bw, rel_l2 as rel, frozen, zero_grads, grads_of,   # noqa: E402
                         ReferenceBlock, NoiseCapture, group_gains, cache_key, activation_gain,
                         configure_cells, R)
from ffn_fixture import capture_activations, assert_cache_signs, slope_tensor
from R3GAN2.kernels import api as K                       # noqa: E402
from R3GAN2.kernels import contract as C                  # noqa: E402
from R3GAN2.kernels import operands as FO                 # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation    # noqa: E402

dev = torch.device("cuda", torch.cuda.current_device())
CC = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
ARCH = C.arch_of(CC)
GATES = Gates("test_ffn_cells", tag="CELLS", verbose=True)
gate = GATES.gate


def block(cin=CIN, hid=HID, noise=False, seed=0, boundary="normal"):
    return make_params(cin, hid, groups=hid // CPG, k=3, noise=noise, device=dev, seed=seed, boundary=boundary)


def gains(cin=CIN, seed=0):
    return make_gains(cin, dev, seed, per_channel=True)


def cl(n, c, h, w, seed=0, dtype=torch.bfloat16):
    return _cl(n, c, h, w, seed=seed, device=dev, dtype=dtype)


def finite(*ts):
    return all(t is None or bool(torch.isfinite(t).all()) for t in ts)


def gdt_of(dtype):
    return torch.float64 if dtype is torch.float64 else torch.float32


def spec(n, cin, hid, res, noise, boundary):
    return K.FFNSpec(batch=n, cin=cin, hidden=hid, groups=hid // CPG, res=res, noise=noise, boundary=boundary, alpha=0.2,
                     act_gain=activation_gain(0.2), centered=(True, True, True))


# The descriptors this battery declares: every (N, cin, hidden, res, noise, boundary) any section runs.
CELLS = []
for n in sorted({NPROD, NSMALL, 4, 16}):                          # the 3x width: every batch of every section
    for res in (8, 16, 32):
        for noise in (False, True):
            for boundary in ("normal", "fp32_in", "fp32_out"):
                CELLS.append(spec(n, CIN, HID, res, noise, boundary))
for _, cin, hid, res, n in GEOMS_UNLISTED:                        # the unlisted geometries at their batch, every kind
    for noise, boundary in KINDS:
        CELLS.append(spec(n, cin, hid, res, noise, boundary))
try:
    RDY = configure_cells(*CELLS)
except UnsupportedOperation as ex:
    # a refused declaration is a FAILED GATE, not a crash (the mutation harness counts only intended assertions:
    # m13 smuggles a finite-list restriction into the rule, and every unlisted width above must then be refused)
    gate("preflight accepts every declared cell", False, f"preflight refused a declared descriptor: {str(ex)[:160]}")
    sys.exit(GATES.finish())
status = K.kernel_readiness(dev)
print(f"[CELLS] {ARCH} cc {CC} {torch.cuda.get_device_name(dev)} hardware_verified={status.get('hardware_verified')} "
      f"N_prod={NPROD} quick={QUICK} preflight {len(RDY.specs)} descriptors", flush=True)
GATES.route("arch", ARCH); GATES.route("cc", CC); GATES.route("device", torch.cuda.get_device_name(dev))
GATES.route("hardware_verified", bool(status.get("hardware_verified"))); GATES.route("N_prod", NPROD); GATES.route("quick", QUICK)
GATES.route("geometries", [f"{g[0]} r{g[3]} N{g[4]}" for g in GEOMS_3X + GEOMS_UNLISTED])
GATES.route("expected_executed", sum(SECTION_PLAN.values()))
gate("preflight accepts every declared cell", RDY.training and RDY.arch == ARCH and all(c in RDY.specs for c in CELLS),
     f"{len(RDY.specs)} / {len(CELLS)} arch {RDY.arch}")

# Reference methodology (CONTRACTS section 7): the fp64 oracle is ffn_reference at fp64; the kernels must be at
# least as close to it as the native bf16 chain (same noise) and within an absolute ceiling.
ABS_CEIL = 2e-2
GRAD_CEIL = 6e-2


def dominated(err_fused, err_native, ceil=ABS_CEIL):
    return err_fused <= ceil and err_fused <= 1.2 * err_native + 1e-4


def ref_arm(p, dtype, x, ig, rg, noise_col=None, requires_grad=True):
    ref = ReferenceBlock(p, dtype, requires_grad=requires_grad)
    gdt = gdt_of(dtype)
    xr = x.detach().to(dtype).clone().requires_grad_(requires_grad)
    igr = ig.detach().to(gdt).clone().requires_grad_(requires_grad)
    rgr = rg.detach().to(gdt).clone().requires_grad_(requires_grad)
    out, cache = ref.forward_with_cache(xr, igr, rgr, noise_col)
    return ref, xr, igr, rgr, out, cache


def cin_of(p):
    return int(p.W3.shape[0])


def x_for(p, n, res, seed):
    return cl(n, cin_of(p), res, res, seed=seed, dtype=torch.float32 if p.boundary == "fp32_in" else torch.bfloat16)


def out_dtype(p):
    return torch.float32 if p.boundary == "fp32_out" else torch.bfloat16


# ============================================================================================== fwd / bwd vs the oracle
def sec_fwd_bwd(do_bwd):
    for (label, cin, hid, res, n), (noise, boundary) in FWD_CELLS:
        p = block(cin, hid, noise=noise, seed=res + (1 if noise else 0) + hid, boundary=boundary)
        x = x_for(p, n, res, seed=n * 7 + res + cin); ig, rg = gains(cin, seed=res)
        numel = n * res * res
        xk = x.clone().requires_grad_(do_bwd); igk = ig.clone().requires_grad_(do_bwd); rgk = rg.clone().requires_grad_(do_bwd)
        zero_grads(p)
        with NoiseCapture(numel) as nc, capture_activations() as acts:
            out_k, cache_k = K.ffn_forward_with_cache(xk, p, igk, rgk)
            assert_cache_signs(cache_k, acts)
        noise_col = nc.last
        y1k, y2k = acts['y1'], acts['y2']
        g = gk = None
        tag = f"{'fwd' if not do_bwd else 'bwd'} {label} r{res} N{n} {boundary} noise={int(noise)}"
        if do_bwd:
            g = cl(n, cin, res, res, seed=99 + n, dtype=out_dtype(p))
            out_k.backward(g)
            gk = [xk.grad.clone(), igk.grad.clone(), rgk.grad.clone()] + grads_of(p)
            zero_grads(p)
        else:
            # forward == forward_with_cache bitwise under the same noise
            with NoiseCapture(numel, fixed=noise_col) if noise_col is not None else NoiseCapture(numel):
                out_2 = K.ffn_forward(x, p, ig, rg)
            gate(f"{tag}: ffn_forward == ffn_forward_with_cache (bitwise)", bw(out_k, out_2) == 0, f"{bw(out_k, out_2)} differing words")
            del out_2

        def run_ref(dtype):
            ref, xr, igr, rgr, out_r, cache_r = ref_arm(p, dtype, x, ig, rg, noise_col, requires_grad=do_bwd)
            gr = None
            if do_bwd:
                out_r.backward(g.to(dtype))
                gr = [xr.grad.clone(), igr.grad.clone(), rgr.grad.clone(), ref.W1.grad.clone(), ref.W2.grad.clone(), ref.W3.grad.clone()]
            return ref, out_r.detach(), cache_r, gr
        ref64, out_o, cache_o, go = run_ref(torch.float64)
        _refbf, out_n, cache_n, gn = run_ref(torch.bfloat16)
        torch.cuda.synchronize()
        r_out, r_a1, r_a2 = rel(out_k, out_o), rel(y1k, cache_o["y1"]), rel(y2k, cache_o["y2"])
        n_out = rel(out_n, out_o)
        fin = finite(out_k, y1k, y2k)
        gate(f"{tag} forward vs fp64 oracle (dominance over native-bf16)", fin and dominated(r_out, n_out)
             and r_a1 <= ABS_CEIL and r_a2 <= ABS_CEIL and tuple(out_k.shape) == tuple(out_n.shape)
             and out_k.dtype is out_dtype(p),
             f"rel out {r_out:.2e} (native-bf16 {n_out:.2e}) a1 {r_a1:.2e} a2 {r_a2:.2e} dtype {out_k.dtype}")
        if do_bwd:
            names = ["dx", "dInputGain", "dResidualGain", "dW1", "dW2", "dW3"]
            rs = [rel(a, b) for a, b in zip(gk, go)]
            ns = [rel(a, b) for a, b in zip(gn, go)]
            gate(f"{tag} gradients vs fp64 oracle (dominance over native-bf16)", finite(*gk)
                 and all(dominated(r, m, GRAD_CEIL) for r, m in zip(rs, ns)),
                 " ".join(f"{k} {r:.2e}/{m:.2e}" for k, r, m in zip(names, rs, ns)))
        K.invalidate_caches(p)
        p = x = out_k = out_n = out_o = cache_k = cache_o = None    # free the cell before the next one
        del cache_n, ref64, _refbf
        torch.cuda.empty_cache()


def sec_frozen():
    """The frozen-operand cache: a hit is bitwise the cache-off route (same pack launch); the pack backward is never
    requested for a frozen block (dx only)."""
    for label, cin, hid, res, n, noise, boundary in FROZEN_CELLS:
        p = frozen(block(cin, hid, noise=noise, seed=300 + res + hid, boundary=boundary))
        x = x_for(p, n, res, seed=301 + res); ig, rg = gains(cin, seed=5)
        key = cache_key(ig, rg)
        numel = n * res * res
        K.invalidate_caches()
        with torch.no_grad(), NoiseCapture(numel) as nc:
            a = K.ffn_forward(x, p, ig, rg, cache_key=key)                 # miss: pack + cache
        fixed = nc.last
        with torch.no_grad(), (NoiseCapture(numel, fixed=fixed) if fixed is not None else NoiseCapture(numel)):
            b = K.ffn_forward(x, p, ig, rg, cache_key=key)                 # hit
        with torch.no_grad(), (NoiseCapture(numel, fixed=fixed) if fixed is not None else NoiseCapture(numel)):
            c = K.ffn_forward(x, p, ig, rg, cache_key=None)                # cache off: the pack in the Function
        gate(f"frozen {label} r{res} N{n} {boundary} noise={int(noise)}: hit == miss == cache-off (bitwise)",
             bw(a, b) == 0 and bw(a, c) == 0 and (p.W2 in FO._EFF_CACHE), f"{bw(a, b)} / {bw(a, c)} differing words")
        # frozen with an input that requires grad (the D forward in the G phase): dx only
        xg = x.clone().requires_grad_(True)
        with NoiseCapture(numel, fixed=fixed) if fixed is not None else NoiseCapture(numel):
            out = K.ffn_forward(xg, p, ig, rg, cache_key=key)
        out.float().sum().backward()
        gate(f"frozen {label} r{res} N{n} {boundary} noise={int(noise)}: input grad through a cached block",
             xg.grad is not None and finite(xg.grad) and p.W1.grad is None, "")
        frozen(p, False)
        K.invalidate_caches(p)
        del p, x, a, b, c, out, xg
        torch.cuda.empty_cache()


# ============================================================================================== R1 / VJP
def sec_vjp():
    for (label, cin, hid, res, n), (noise, boundary) in FWD_CELLS:
        if label == "3x" and QUICK and res != 8:
            n = NSMALL                                    # the declared small batch keeps the quick form short
        p = block(cin, hid, noise=noise, seed=40 + res + hid, boundary=boundary)
        x = x_for(p, n, res, seed=41 + res + cin); ig, rg = gains(cin, seed=2)
        v = cl(n, cin, res, res, seed=42 + res, dtype=out_dtype(p))
        gv = cl(n, cin, res, res, seed=43 + res, dtype=torch.float32 if p.boundary == "fp32_in" else torch.bfloat16)
        zero_grads(p)
        igr, rgr = ig.clone().requires_grad_(True), rg.clone().requires_grad_(True)
        numel = n * res * res
        with NoiseCapture(numel) as nc, capture_activations() as acts:
            out_k, cache_k = K.ffn_forward_with_cache(x, p, igr, rgr)
            assert_cache_signs(cache_k, acts)
        noise_col = nc.last
        vx_k = K.ffn_explicit_vjp(v, cache_k)
        (vx_k.float() * gv.float()).sum().backward()
        torch.cuda.synchronize()
        g_k = grads_of(p) + [igr.grad.clone(), rgr.grad.clone()]
        zero_grads(p)

        def run_ref(dtype):
            ref, _xr, igr_, rgr_, out_r, cache_r = ref_arm(p, dtype, x, ig, rg, noise_col)
            vx_r = ref.explicit_vjp(v, cache_r)
            acc = torch.float64 if dtype is torch.float64 else torch.float32
            (vx_r.to(acc) * gv.to(acc)).sum().backward()
            torch.cuda.synchronize()
            return out_r.detach(), vx_r.detach(), [ref.W1.grad.clone(), ref.W2.grad.clone(), ref.W3.grad.clone(), igr_.grad.clone(), rgr_.grad.clone()]
        out_o, vx_o, g_o = run_ref(torch.float64)
        out_n, vx_n, g_n = run_ref(torch.bfloat16)
        rs = [rel(a, b) for a, b in zip(g_k, g_o)]
        ns = [rel(a, b) for a, b in zip(g_n, g_o)]
        want_dt = torch.float32 if p.boundary == "fp32_in" else torch.bfloat16
        gate(f"vjp {label} r{res} N{n} {boundary} noise={int(noise)} vs fp64 oracle (dominance over native-bf16)",
             vx_k.dtype is want_dt and finite(vx_k, *g_k) and dominated(rel(out_k, out_o), rel(out_n, out_o))
             and dominated(rel(vx_k, vx_o), rel(vx_n, vx_o), GRAD_CEIL) and all(dominated(r, m, GRAD_CEIL) for r, m in zip(rs, ns)),
             f"out {rel(out_k, out_o):.2e}/{rel(out_n, out_o):.2e} vjp {rel(vx_k, vx_o):.2e}/{rel(vx_n, vx_o):.2e} grads "
             + " ".join(f"{r:.2e}/{m:.2e}" for r, m in zip(rs, ns)))
        K.invalidate_caches(p)
        p = x = out_k = out_n = out_o = cache_k = None
        torch.cuda.empty_cache()


# ============================================================================================== cache mutations
def sec_cache_block(label, cin, hid, res, n):
    state = dict(p=frozen(block(cin, hid, noise=False, seed=51 + hid)))
    x = cl(n, cin, res, res, seed=52); ig, rg = gains(cin, seed=3)
    key = cache_key(ig, rg)

    def fresh():
        K.invalidate_caches()
        with torch.no_grad():
            return K.ffn_forward(x, state["p"], ig, rg, cache_key=key)

    def cached():
        with torch.no_grad():
            return K.ffn_forward(x, state["p"], ig, rg, cache_key=key)
    ref = fresh(); a = cached()
    gate(f"cache {label} frozen miss/hit", bw(ref, a) == 0 and state["p"].W2 in FO._EFF_CACHE, f"{bw(ref, a)} differing words")

    def check(name, mutate):
        mutate()
        got = cached(); want = fresh()
        gate(f"cache {label} {name}", bw(got, want) == 0, f"{bw(got, want)} differing words")

    def new_weight(t):
        g = torch.Generator(device=dev).manual_seed(int(t.numel()) % 9973)
        return nn.Parameter(torch.randn(t.shape, generator=g, device=dev), requires_grad=False)

    def replace_weight(name):
        from dataclasses import replace
        state["p"] = replace(state["p"], **{name: new_weight(getattr(state["p"], name))})
    with torch.no_grad():
        check("W1 in-place", lambda: state["p"].W1.add_(0.01))
        check("W2 in-place", lambda: state["p"].W2.mul_(1.1))
        check("W3 in-place", lambda: state["p"].W3.add_(torch.randn_like(state["p"].W3) * 0.01))
    check("raw-weight replacement (W2: a new FFNParams over a new nn.Parameter)", lambda: replace_weight("W2"))
    check("raw-weight replacement (W3)", lambda: replace_weight("W3"))
    # a .data write that keeps the storage (no version bump, same pointer) is invisible to the key until invalidated
    cached()
    with torch.no_grad():
        state["p"].W1.data.add_(0.5)
    stale = cached()
    K.invalidate_caches(state["p"])
    after = cached(); want = fresh()
    gate(f"cache {label} .data in-place write: stale until invalidate_caches(params), fresh after",
         bw(stale, want) != 0 and bw(after, want) == 0, f"stale {bw(stale, want)} after {bw(after, want)}")
    K.invalidate_caches()
    state = None


def sec_cache():
    for label, cin, hid, res, n in CACHE_GEOMS:
        sec_cache_block(label, cin, hid, res, n)
    # alpha-only edits through residual-group gains: the application's cache_key is the alphas' (data_ptr, _version)
    res = 16
    blocks = [frozen(block(noise=False, seed=53 + i)) for i in range(2)]
    alphas = [torch.randn(CIN, device=dev, generator=torch.Generator(device=dev).manual_seed(55 + i)) * 0.3 for i in range(2)]
    xg = cl(4, CIN, res, res, seed=54)

    def grun():
        with torch.no_grad():
            k = cache_key(*alphas)
            h = xg
            for i, pb in enumerate(blocks):
                ig_, rg_ = group_gains(alphas, i)
                h = K.ffn_forward(h, pb, ig_, rg_, cache_key=k)
            return h

    def gfresh():
        K.invalidate_caches()
        return grun()
    r0 = gfresh(); grun()
    with torch.no_grad():
        alphas[0].fill_(0.4)
    got = grun(); want = gfresh()
    gate("cache alpha-only edit (residual-group gains)", bw(got, want) == 0 and bw(want, r0) != 0, f"{bw(got, want)} differing words")
    K.invalidate_caches()
    blocks = None


# ============================================================================================== two-step training
class _Mini(nn.Module):
    """A 2-block residual group (bounded alphas -> gains through group_gains) + a linear head, on the 3x width.
    mode: "kernels" (api.ffn_forward with the application's cache_key), "native" (the bf16 chain of the reference on
    the fp32 raw weights), "oracle" (an fp64 copy of every parameter and fp64 activations through the reference)."""
    def __init__(self, seed, mode="kernels"):
        super().__init__()
        self.mode = mode
        g = torch.Generator(device=dev).manual_seed(seed)
        self.blocks = nn.ModuleList()
        for i in range(2):
            m = nn.Module()
            p = block(noise=False, seed=seed + i)
            m.W1, m.W2, m.W3 = p.W1, p.W2, p.W3
            m.alpha = nn.Parameter(torch.randn(CIN, generator=g, device=dev) * 0.3)
            self.blocks.append(m)
        torch.manual_seed(seed)
        self.head = nn.Linear(CIN, 1).to(dev)
        self.meta = dict(centered=(True, True, True), groups=HID // CPG, alpha=0.2, act_gain=activation_gain(0.2), noise=False)

    def params(self, i):
        m = self.blocks[i]
        return K.FFNParams(m.W1, m.W2, m.W3, **self.meta)

    def forward(self, x):
        alphas = [m.alpha for m in self.blocks]
        key = cache_key(*alphas)
        h = x.double() if self.mode == "oracle" else x
        gdt = torch.float64 if self.mode == "oracle" else torch.float32
        for i in range(2):
            ig, rg = group_gains(alphas, i)
            p = self.params(i)
            if self.mode == "kernels":
                h = K.ffn_forward(h, p, ig, rg, cache_key=key)
            else:
                h = R.ffn_forward_ref(h, p, ig.to(gdt), rg.to(gdt))
        return self.head(h.to(self.head.weight.dtype).mean((2, 3))).squeeze(1)


def _flat(m):
    return torch.cat([q.detach().double().reshape(-1) for q in m.parameters()])


def _freeze(m, f=True):
    for q in m.parameters():
        q.requires_grad_(not f)
    return m


def _train(m, xs, ys, steps, lr=1e-2, ema=None, opt=None):
    opt = opt or torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    losses, grads = [], []
    for x, y in zip(xs[:steps], ys[:steps]):
        opt.zero_grad(set_to_none=True)
        loss = ((m(x) - y) ** 2).mean(); loss.backward()
        grads.append(torch.cat([q.grad.double().reshape(-1) for q in m.parameters()]))
        opt.step(); losses.append(float(loss.detach()))
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_([q for q in ema.parameters()], [q.detach() for q in m.parameters()], 0.1)
    torch.cuda.synchronize()
    return losses, grads, opt


def _arm(base, mode):
    m = copy.deepcopy(base); m.mode = mode
    if mode == "oracle":
        m.double()
    return m


def sec_train2():
    res, n = 16, NSMALL
    base = _Mini(61)
    xs = [cl(n, CIN, res, res, seed=62 + i) for i in range(3)]
    ys = [torch.randn(n, device=dev, generator=torch.Generator(device=dev).manual_seed(70 + i)) for i in range(3)]

    def run(mode):
        m, ema = _arm(base, mode), _arm(base, mode)
        l, g, opt = _train(m, xs, ys, 2, ema=ema)
        mom = torch.cat([opt.state[q]["momentum_buffer"].double().reshape(-1) for q in m.parameters()])
        return m, ema, l, g, mom
    m_o, e_o, l_o, g_o, mom_o = run("oracle")
    m_n, e_n, l_n, g_n, mom_n = run("native")
    m_k, e_k, l_k, g_k, mom_k = run("kernels")
    p0 = _flat(base)

    def errs(m, e, l, g, mom):
        return (rel(_flat(m) - p0, _flat(m_o) - p0), rel(_flat(e) - p0, _flat(e_o) - p0), rel(mom, mom_o),
                max(rel(a, b) for a, b in zip(g, g_o)), max(abs(a - b) / max(abs(b), 1e-6) for a, b in zip(l, l_o)))
    ek, en = errs(m_k, e_k, l_k, g_k, mom_k), errs(m_n, e_n, l_n, g_n, mom_n)
    gate("train2 kernels vs fp64 oracle (2 SGD+momentum steps, EMA; dominance over native-bf16)",
         all(dominated(a, b, GRAD_CEIL) for a, b in zip(ek, en)),
         "param-delta {:.2e}/{:.2e} ema-delta {:.2e}/{:.2e} momentum {:.2e}/{:.2e} grads {:.2e}/{:.2e} loss {:.2e}/{:.2e}".format(
             *[v for pair in zip(ek, en) for v in pair]))
    m1 = copy.deepcopy(base); l1, g1, opt1 = _train(m1, xs, ys, 1)
    sd, osd = copy.deepcopy(m1.state_dict()), copy.deepcopy(opt1.state_dict())
    del m1, opt1; K.invalidate_caches()
    m2 = _Mini(999); m2.load_state_dict(sd)
    opt2 = torch.optim.SGD(m2.parameters(), lr=1e-2, momentum=0.9); opt2.load_state_dict(osd)
    l2, g2, _ = _train(m2, xs[1:], ys[1:], 1, opt=opt2)
    m3 = copy.deepcopy(base); l3, g3, _ = _train(m3, xs, ys, 2)
    gate("train2 save/reload == uninterrupted (bitwise)", bw(_flat(m2), _flat(m3)) == 0 and bw(g2[0], g3[1]) == 0,
         f"param diffs {bw(_flat(m2), _flat(m3))} step-2 grad diffs {bw(g2[0], g3[1])}")
    m4 = copy.deepcopy(base); _train(m4, xs, ys, 1)
    _freeze(m4)
    src = copy.deepcopy(base)
    with torch.no_grad():
        torch._foreach_lerp_([q for q in m4.parameters()], [q for q in src.parameters()], 0.5)
        inf = m4(xs[2]); inf2 = m4(xs[2])
    _freeze(m4, False)
    l4, g4, _ = _train(m4, xs[2:], ys[2:], 1)
    m5 = copy.deepcopy(base); _train(m5, xs, ys, 1); _freeze(m5)
    with torch.no_grad():
        torch._foreach_lerp_([q for q in m5.parameters()], [q for q in src.parameters()], 0.5)
    _freeze(m5, False); K.invalidate_caches()
    with torch.no_grad():
        inf_ref = m5(xs[2])
    l5, g5, _ = _train(m5, xs[2:], ys[2:], 1)
    gate("train2 freeze -> EMA -> inference -> unfreeze -> train (bitwise vs fresh)",
         bw(inf, inf_ref) == 0 and bw(inf2, inf_ref) == 0 and bw(g4[0], g5[0]) == 0 and bw(_flat(m4), _flat(m5)) == 0,
         f"inference diffs {bw(inf, inf_ref)}/{bw(inf2, inf_ref)} grad diffs {bw(g4[0], g5[0])} param diffs {bw(_flat(m4), _flat(m5))}")
    K.invalidate_caches()


# ============================================================================================== gradient accumulation
def sec_accum():
    res, n = 16, 16
    base = _Mini(81)
    x = cl(n, CIN, res, res, seed=82); y = torch.randn(n, device=dev, generator=torch.Generator(device=dev).manual_seed(83))

    def grads(m, accum):
        for q in m.parameters(): q.grad = None
        if accum:
            for i in range(2):
                xs_, ys_ = x[i * n // 2:(i + 1) * n // 2].contiguous(memory_format=torch.channels_last), y[i * n // 2:(i + 1) * n // 2]
                (((m(xs_) - ys_) ** 2).mean() / 2).backward()
        else:
            ((m(x) - y) ** 2).mean().backward()
        torch.cuda.synchronize()
        return torch.cat([q.grad.double().reshape(-1) for q in m.parameters()])
    m_n = _arm(base, "native")
    gn_b, gn_a = grads(m_n, False), grads(m_n, True)
    m_o = _arm(base, "oracle")
    go_b, go_a = grads(m_o, False), grads(m_o, True)
    m_k = _arm(base, "kernels")
    gk_b, gk_a = grads(m_k, False), grads(m_k, True)
    native_delta = rel(gn_a, gn_b)
    gate("accum: kernels batch vs fp64 oracle (dominance over native-bf16)", dominated(rel(gk_b, go_b), rel(gn_b, go_b), GRAD_CEIL),
         f"{rel(gk_b, go_b):.2e}/{rel(gn_b, go_b):.2e}")
    gate("accum: kernels accumulated vs fp64 oracle (dominance)", dominated(rel(gk_a, go_a), rel(gn_a, go_a), GRAD_CEIL),
         f"{rel(gk_a, go_a):.2e}/{rel(gn_a, go_a):.2e}")
    gate("accum: kernels accumulated vs kernels batch (within the oracle's own accumulation delta + ceiling)",
         rel(gk_a, gk_b) <= max(3 * rel(go_a, go_b), 3 * native_delta, 2e-3),
         f"kernels {rel(gk_a, gk_b):.2e} fp64 {rel(go_a, go_b):.2e} native-bf16 {native_delta:.2e}")


if __name__ == "__main__":
    secs = [("fwd", lambda: sec_fwd_bwd(False)), ("frozen", sec_frozen), ("bwd", lambda: sec_fwd_bwd(True)), ("vjp", sec_vjp),
            ("cache", sec_cache), ("train2", sec_train2), ("accum", sec_accum)]
    for name, fn in secs:
        if ONLY and name not in ONLY:
            continue
        try:
            fn()
        except Exception as ex:                                            # noqa: BLE001
            import traceback; traceback.print_exc()
            gate(f"{name} crashed", False, repr(ex))
    expected = sum(v for k, v in SECTION_PLAN.items() if not ONLY or k == "preflight" or k in ONLY)
    if GATES.executed != expected:
        print(f"[CELLS] WARNING executed {GATES.executed} checks, the plan expected {expected}: {SECTION_PLAN}", flush=True)
    sys.exit(GATES.finish(dict(expected_executed=expected, plan=SECTION_PLAN)))
