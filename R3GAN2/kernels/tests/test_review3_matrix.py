#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""2026-09-14 review matrix (GPU battery; every architecture of contract.ARCHS), model-free: every path
goes through R3GAN2.kernels.api on api.FFNParams built by tests/ffn_fixture, on the 3x cells (1536 -> 3072 -> 1536, 96
groups, alpha 0.2, the normal boundary) at r8 / r16 / r32 with N = 8.  Every cell is declared with configure_cells
(api.preflight over the descriptors -> the device's Readiness, whose handles the block runs on) and checked against
the kernels' RULES before anything runs; the device's capability selects the package (nothing here names one).
  R2  needs_input_grad matrix: all 64 subsets of (x, W1, W2, W3, InputGain, ResidualGain) through api.ffn_forward +
      backward (G-style noise blocks at r16 and r8, the L1 noise column fixed through NoiseCapture) and all 64
      subsets of (v, W1, W2, W3, InputGain, ResidualGain) through ffn_forward_with_cache + ffn_explicit_vjp +
      backward (D-style blocks at r16 and r8): the output bitwise and every produced gradient bitwise == the all-on
      run, no gradient where none was asked; one gate per subset.
  R3  cache certification (the frozen-operand cache, cache_key = the gains' (data_ptr, _version)): after each of an
      optimizer-like in-place update, copy_, lerp_ (EMA), a state-dict-like copy, raw-weight replacement (a new
      FFNParams over a new nn.Parameter), .data reassignment + invalidate_caches, a .data in-place write +
      invalidate_caches, a new FFNParams object over the same tensors (a hit, no new entry), freeze -> unfreeze+step
      -> freeze, inference_mode, block deletion + gc + allocator reuse, a cross-stream hit and a changed gain source
      (the cache_key changes): the cached forward is bitwise the cache-cleared forward (r16 and r32); a frozen
      residual group of two blocks whose gains derive from bounded alphas (group_gains): every alpha edit (in place,
      .data reassignment, copy_, a replaced tensor) is seen through the application's cache_key, bitwise vs fresh.
  R4  concurrency: two streams interleaving forward+backward of the same block on different inputs, bitwise ==
      sequential (r32 / r16 / r8); two host threads each driving an r8 block on their own stream for four steps,
      results bitwise == sequential.
Not here because other batteries carry them: the former R1 route assertions (the pair / dense layouts are gone) and
its rejections (the cpg 64 / 16 and 5x5 geometries, the NCHW-contiguous / fp32 inputs are contract rejections in
test_contract_api) and the former R5 two-step integration (test_ffn_cells train2 / accum).
Exit 0 iff every gate passes (structured result through tests/_gates.py).  Env: R3_QUICK=1 shrinks R2 to 16 subsets
per cell.  argv selects sections (R2 R3 R4; default all).  Expected executed checks: 1 + R2 4 x 64 (R3_QUICK: 4 x 16)
+ R3 2 x 14 + 7 + R4 3 + 1 = 296 (quick 104).
"""
import gc, os, sys, threading
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker   # noqa: E402
install_blocker()
from dataclasses import replace                          # noqa: E402
import torch                                             # noqa: E402
import torch.nn as nn                                    # noqa: E402
from _gates import Gates                                 # noqa: E402
from ffn_fixture import (make_params, make_gains, cl as _cl, bw as _bw, cache_key, frozen, zero_grads, grads_of,
                         NoiseCapture, group_gains, activation_gain, configure_cells)   # noqa: E402
from R3GAN2.kernels import api as K                       # noqa: E402
from R3GAN2.kernels import contract as C                  # noqa: E402
from R3GAN2.kernels import operands as FO                 # noqa: E402

dev = torch.device("cuda", torch.cuda.current_device())
CC = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
ARCH = C.arch_of(CC)
CIN, HID, CPG = 1536, 3072, 32
NB = {8: 8, 16: 8, 32: 8}          # N = 8 per resolution (declared below; the rules admit any batch >= 1, even at 8x8)
QUICK = os.environ.get("R3_QUICK", "0") == "1"
GATES = Gates("test_review3_matrix", tag="R3", verbose=True)
gate = GATES.gate
CELLS = [K.FFNSpec(batch=NB[r], cin=CIN, hidden=HID, groups=HID // CPG, res=r, noise=nz, boundary="normal", alpha=0.2,
                   act_gain=activation_gain(0.2), centered=(True, True, True)) for r in (8, 16, 32) for nz in (False, True)]
RDY = configure_cells(*CELLS)                                # the device's Readiness (api.preflight over the declared descriptors)
status = K.kernel_readiness(dev)
print(f"[R3] {ARCH} cc {CC} {torch.cuda.get_device_name(dev)} hardware_verified={status.get('hardware_verified')} quick={QUICK} "
      f"preflight {len(RDY.specs)} descriptors batches {NB}", flush=True)
gate("preflight accepts every declared descriptor", all(c in RDY.specs for c in CELLS) and RDY.training and RDY.arch == ARCH,
     f"{len(RDY.specs)} / {len(CELLS)} arch {RDY.arch}")
GATES.route("arch", ARCH); GATES.route("cc", CC); GATES.route("device", torch.cuda.get_device_name(dev))
GATES.route("hardware_verified", bool(status.get("hardware_verified"))); GATES.route("quick", QUICK); GATES.route("batches", NB)
GATES.route("expected_executed", 1 + 4 * (16 if QUICK else 64) + 2 * 14 + 7 + 3 + 1)


def bw(a, b):
    """differing words (bf16 / fp32 / int), any layout; None == None"""
    if a is None or b is None:
        return 0 if (a is None and b is None) else 1
    return _bw(a, b)


def cl_(n, c, h, w, seed=0, dtype=torch.bfloat16):
    return _cl(n, c, h, w, seed=seed, device=dev, dtype=dtype)


def block(noise=False, seed=0):
    return make_params(CIN, HID, groups=HID // CPG, k=3, noise=noise, device=dev, seed=seed)


def gains(seed=0):
    return make_gains(CIN, dev, seed, per_channel=True)


def clear_caches():
    K.invalidate_caches()


# =============================================================================================== R2: needs_input_grad matrix
LEAVES = ("x", "W1", "W2", "W3", "InputGain", "ResidualGain")
VLEAVES = ("v", "W1", "W2", "W3", "InputGain", "ResidualGain")
QUICK_MASKS = [0, 1, 2, 4, 8, 16, 32, 3, 5, 9, 17, 33, 62, 61, 47, 31]


def subset_name(mask, names):
    return "+".join(n for i, n in enumerate(names) if mask & (1 << i)) or "none"


def grad_report(mask, grads, ref_g, names):
    """(missing, unexpected, differing) gradient names of one subset vs the all-on run."""
    missing, extra, diff = [], [], []
    for i, (gr, rg_) in enumerate(zip(grads, ref_g)):
        if mask & (1 << i):
            if gr is None:
                missing.append(names[i])
            elif bw(gr, rg_):
                diff.append(names[i])
        elif gr is not None:
            extra.append(names[i])
    return missing, extra, diff


def r2_block_matrix(res):
    n = NB[res]
    p = block(noise=True, seed=7 + res)                   # a G-style block: the L1 noise column is fixed below
    x0 = cl_(n, CIN, res, res, seed=7)
    ig0, rg0 = gains(seed=1)
    g = cl_(n, CIN, res, res, seed=8)
    params = [p.W1, p.W2, p.W3]
    numel = n * res * res
    fixed = torch.randn(numel, generator=torch.Generator(device=dev).manual_seed(5), device=dev)

    def run(mask):
        zero_grads(p)
        x = x0.clone().requires_grad_(bool(mask & 1))
        for i, t in enumerate(params):
            t.requires_grad_(bool(mask & (2 << i)))
        ig = ig0.clone().requires_grad_(bool(mask & 16)); rg = rg0.clone().requires_grad_(bool(mask & 32))
        with NoiseCapture(numel, fixed=fixed):
            out = K.ffn_forward(x, p, ig, rg)
        if mask:
            out.backward(g)
        torch.cuda.synchronize()
        return out.detach(), [x.grad] + [t.grad for t in params] + [ig.grad, rg.grad]
    ref_out, ref_g = run(63)
    masks = range(64) if not QUICK else QUICK_MASKS
    for mask in masks:
        out, grads = run(mask)
        d = bw(out, ref_out)
        missing, extra, diff = grad_report(mask, grads, ref_g, LEAVES)
        gate(f"R2.block r{res} N{n} subset {mask:02d} ({subset_name(mask, LEAVES)})", d == 0 and not missing and not extra and not diff,
             f"out diffwords {d} missing {missing} unexpected {extra} differing {diff}")
    frozen(p, False)


def r2_vjp_matrix(res):
    n = NB[res]
    p = block(noise=False, seed=3 + res)                  # a D-style block: the R1 flow
    x = cl_(n, CIN, res, res, seed=9)
    ig0, rg0 = gains(seed=2)
    v0 = cl_(n, CIN, res, res, seed=10)
    gv = cl_(n, CIN, res, res, seed=12)
    params = [p.W1, p.W2, p.W3]

    def run(mask):
        zero_grads(p)
        for i, t in enumerate(params):
            t.requires_grad_(bool(mask & (2 << i)))
        v = v0.clone().requires_grad_(bool(mask & 1))
        ig = ig0.clone().requires_grad_(bool(mask & 16)); rg = rg0.clone().requires_grad_(bool(mask & 32))
        out, cache = K.ffn_forward_with_cache(x, p, ig, rg)
        vx = K.ffn_explicit_vjp(v, cache)
        if mask:
            (vx.float() * gv.float()).sum().backward()
        torch.cuda.synchronize()
        return vx.detach(), [v.grad] + [t.grad for t in params] + [ig.grad, rg.grad]
    ref_vx, ref_g = run(63)
    masks = range(64) if not QUICK else QUICK_MASKS
    for mask in masks:
        vx, grads = run(mask)
        d = bw(vx, ref_vx)
        missing, extra, diff = grad_report(mask, grads, ref_g, VLEAVES)
        gate(f"R2.vjp r{res} N{n} subset {mask:02d} ({subset_name(mask, VLEAVES)})", d == 0 and not missing and not extra and not diff,
             f"v_x diffwords {d} missing {missing} unexpected {extra} differing {diff}")
    frozen(p, False)


def r2():
    r2_block_matrix(16)
    r2_block_matrix(8)
    r2_vjp_matrix(16)
    r2_vjp_matrix(8)


# =============================================================================================== R3: cache certification
def r3_block(res):
    n = NB[res]
    holder = [frozen(block(noise=False, seed=21 + res))]        # the live FFNParams (replaced by some mutations)
    x = cl_(n, CIN, res, res, seed=22)
    ig, rg = gains(seed=3)
    keyh = [cache_key(ig, rg)]

    def fresh():
        clear_caches()
        with torch.no_grad():
            return K.ffn_forward(x, holder[0], ig, rg, cache_key=keyh[0])

    def cached():
        with torch.no_grad():
            return K.ffn_forward(x, holder[0], ig, rg, cache_key=keyh[0])
    ref = fresh(); a = cached(); b = cached()
    gate(f"R3.r{res} frozen miss/hit", bw(ref, a) == 0 and bw(a, b) == 0 and holder[0].W2 in FO._EFF_CACHE,
         f"{bw(ref, a)} / {bw(a, b)} differing words")

    def check(name, mutate):
        mutate()
        got = cached(); want = fresh()
        gate(f"R3.r{res} {name}", bw(got, want) == 0, f"{bw(got, want)} differing words")

    def raw():
        return (holder[0].W1, holder[0].W2, holder[0].W3)
    with torch.no_grad():
        other = [t + 0.01 * torch.randn_like(t) for t in raw()]
    check("in-place add_ (optimizer-like)", lambda: [t.add_(0.01) for t in raw()])
    check("copy_", lambda: [t.copy_(o) for t, o in zip(raw(), other)])
    check("lerp_ (EMA)", lambda: [t.lerp_(o * 2, 0.5) for t, o in zip(raw(), other)])
    check("state-dict-like copy", lambda: [t.copy_(o * 1.5) for t, o in zip(raw(), other)])
    check("raw-weight replacement (new FFNParams over a new Parameter)", lambda: holder.__setitem__(0, replace(
        holder[0], W2=nn.Parameter(torch.randn_like(holder[0].W2), requires_grad=False))))

    def data_reassign_then_invalidate():
        setattr(holder[0].W3, "data", torch.randn_like(holder[0].W3))
        K.invalidate_caches(holder[0])
    check(".data reassignment + invalidate_caches", data_reassign_then_invalidate)

    def data_inplace_then_invalidate():
        with torch.no_grad():
            for t in raw():
                t.data.add_(0.01)                                  # bypasses the version counter (documented):
        K.invalidate_caches(holder[0])                             # the caller must invalidate
    check(".data in-place write + invalidate_caches (documented limitation)", data_inplace_then_invalidate)
    # a new FFNParams OBJECT over the same tensors and metadata: the same block -> a hit (same key, same entry)
    cached()
    n_before = len(FO._EFF_CACHE)
    holder[0] = replace(holder[0])
    got = cached()
    gate(f"R3.r{res} new FFNParams over the same tensors == hit (no new entry)", bw(got, fresh()) == 0 and len(FO._EFF_CACHE) == n_before,
         f"entries {n_before} -> {len(FO._EFF_CACHE)}")

    def unfreeze_train_refreeze():
        frozen(holder[0], False)
        with torch.enable_grad():
            out = K.ffn_forward(x, holder[0], ig, rg); out.float().sum().backward()
        with torch.no_grad():                                      # an optimizer step: in-place on the Parameter
            for t in raw():
                t.add_(1e-3 * t.grad.sign()); t.grad = None
        frozen(holder[0])
    check("freeze -> unfreeze+step -> freeze", unfreeze_train_refreeze)
    with torch.inference_mode():
        got = K.ffn_forward(x, holder[0], ig, rg, cache_key=keyh[0])
    gate(f"R3.r{res} inference_mode == fresh", bw(got, fresh()) == 0, f"{bw(got, fresh())} differing words")
    # a changed gain source: the application's cache_key changes -> a miss that re-derives bitwise
    with torch.no_grad():
        ig.mul_(1.05)
    keyh[0] = cache_key(ig, rg)
    got = cached(); want = fresh()
    gate(f"R3.r{res} changed gain source (new cache_key) == fresh", bw(got, want) == 0 and keyh[0] != cache_key(ig * 1.0, rg),
         f"{bw(got, want)} differing words")
    # cross-stream hit
    s = torch.cuda.Stream(device=dev)
    ref = fresh()
    with torch.cuda.stream(s):
        got = cached()
    torch.cuda.synchronize()
    gate(f"R3.r{res} cross-stream hit", bw(got, ref) == 0, f"{bw(got, ref)} differing words")
    # block deletion + gc + allocator reuse: a new block with the same shapes must not hit the dead block's entry
    ptrs = [t.data_ptr() for t in raw()]
    holder.clear(); gc.collect()
    p2 = frozen(block(noise=False, seed=23 + res))
    reused = any(t.data_ptr() in ptrs for t in (p2.W1, p2.W2, p2.W3))
    with torch.no_grad():
        got = K.ffn_forward(x, p2, ig, rg, cache_key=keyh[0])
    clear_caches()
    with torch.no_grad():
        want = K.ffn_forward(x, p2, ig, rg, cache_key=keyh[0])
    gate(f"R3.r{res} dead block + allocator reuse", bw(got, want) == 0, f"ptr reuse={reused} {bw(got, want)} differing words")
    frozen(p2, False); clear_caches()


def r3_group():
    """A frozen residual group of two blocks whose gains come from bounded alphas (group_gains): alpha-only edits
    change the application's cache_key (the alphas' (data_ptr, _version)), so every edit misses and re-derives."""
    res, n = 16, NB[16]
    blocks = [frozen(block(noise=False, seed=31 + i)) for i in range(2)]
    alphas = [torch.randn(CIN, device=dev, generator=torch.Generator(device=dev).manual_seed(35 + i)) * 0.3 for i in range(2)]
    x = cl_(n, CIN, res, res, seed=32)

    def run():
        with torch.no_grad():
            key = cache_key(*alphas)
            h = x
            for i, p in enumerate(blocks):
                ig, rg = group_gains(alphas, i)
                h = K.ffn_forward(h, p, ig, rg, cache_key=key)
            return h

    def fresh():
        clear_caches()
        return run()
    ref = fresh(); a = run()
    gate("R3.group frozen miss/hit", bw(ref, a) == 0 and all(p.W2 in FO._EFF_CACHE for p in blocks), f"{bw(ref, a)} differing words")

    def check(name, mutate):
        mutate()
        got = run(); want = fresh()
        gate(f"R3.group {name}", bw(got, want) == 0, f"{bw(got, want)} differing words")
    check("in-place alpha edit (block 0)", lambda: alphas[0].fill_(0.35))
    check("in-place alpha edit (block 1)", lambda: alphas[1].mul_(-1.0))
    check("alpha .data reassignment", lambda: setattr(alphas[0], "data", torch.full_like(alphas[0], 0.05)))
    check("alpha load (copy_)", lambda: alphas[1].copy_(alphas[1] * 0.5 + 0.1))
    check("replaced alpha tensor", lambda: alphas.__setitem__(1, torch.full((CIN,), 0.6, device=dev)))
    check("second call after the edits (hit)", lambda: None)
    for p in blocks:
        frozen(p, False)
    clear_caches()


def r3():
    for res in (32, 16):
        r3_block(res)
    r3_group()


# =============================================================================================== R4: concurrency
def r4_streams(res):
    n = NB[res]
    p = block(noise=False, seed=41 + res)
    ig, rg = gains(seed=4)
    xs = [cl_(n, CIN, res, res, seed=42 + i) for i in range(2)]
    gs = [cl_(n, CIN, res, res, seed=52 + i) for i in range(2)]

    def step(p, x, g):
        zero_grads(p)
        xi = x.clone().requires_grad_(True)
        out = K.ffn_forward(xi, p, ig, rg); out.backward(g)
        return out.detach(), xi.grad, grads_of(p)
    seq = [step(p, x, g) for x, g in zip(xs, gs)]
    torch.cuda.synchronize()
    streams = [torch.cuda.Stream(device=dev) for _ in range(2)]
    # interleave: fwd on s0, fwd on s1, bwd on s0, bwd on s1 (separate blocks so the .grad accumulation is per stream)
    ps = [p, replace(p, W1=nn.Parameter(p.W1.detach().clone()), W2=nn.Parameter(p.W2.detach().clone()), W3=nn.Parameter(p.W3.detach().clone()))]
    for b in ps:
        zero_grads(b)
    outs, xis = [], []
    for i in range(2):
        with torch.cuda.stream(streams[i]):
            xi = xs[i].clone().requires_grad_(True)
            outs.append(K.ffn_forward(xi, ps[i], ig, rg)); xis.append(xi)
    for i in range(2):
        with torch.cuda.stream(streams[i]):
            outs[i].backward(gs[i])
    torch.cuda.synchronize()
    bad = 0
    for i in range(2):
        bad += bw(outs[i].detach(), seq[i][0]) + bw(xis[i].grad, seq[i][1])
        bad += sum(bw(a, q) for a, q in zip(grads_of(ps[i]), seq[i][2]))
    gate(f"R4.streams r{res} N{n} interleaved fwd/bwd == sequential", bad == 0, f"{bad} differing words")
    K.invalidate_caches()


def r4_threads(res=8):
    n = NB[res]
    ig, rg = gains(seed=6)
    xs = [cl_(n, CIN, res, res, seed=62 + i) for i in range(2)]
    gs = [cl_(n, CIN, res, res, seed=72 + i) for i in range(2)]
    ps = [block(noise=False, seed=61) for _ in range(2)]

    def step(b, x, g):
        zero_grads(b)
        xi = x.clone().requires_grad_(True)
        out = K.ffn_forward(xi, b, ig, rg); out.backward(g)
        return out.detach(), xi.grad, grads_of(b)
    seq = [step(ps[i], xs[i], gs[i]) for i in range(2)]
    torch.cuda.synchronize()
    results, errors = [None, None], []
    start = threading.Barrier(2)

    def worker(i):
        try:
            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                start.wait()
                for _ in range(4):
                    r = step(ps[i], xs[i], gs[i])
                torch.cuda.synchronize()
            results[i] = r
        except Exception as ex:                                     # noqa: BLE001
            errors.append(repr(ex))
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in ts: t.start()
    for t in ts: t.join()
    bad = sum(bw(results[i][0], seq[i][0]) + bw(results[i][1], seq[i][1])
              + sum(bw(a, q) for a, q in zip(results[i][2], seq[i][2])) for i in range(2)) if not errors else 1 << 30
    gate(f"R4.threads r{res} N{n} two host threads == sequential", bad == 0 and not errors,
         f"{bad} differing words, errors {errors[:1]}")
    K.invalidate_caches()


def r4():
    for res in (32, 16, 8):
        r4_streams(res)
    r4_threads(8)


if __name__ == "__main__":
    only = {a for a in sys.argv[1:] if not a.startswith("--")}
    for name, fn in (("R2", r2), ("R3", r3), ("R4", r4)):
        if only and name not in only:
            continue
        try:
            fn()
        except Exception as ex:                                     # noqa: BLE001
            import traceback; traceback.print_exc()
            gate(f"{name} crashed", False, repr(ex))
    sys.exit(GATES.finish())
