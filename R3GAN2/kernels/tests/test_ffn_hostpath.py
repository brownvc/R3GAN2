#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Host-path battery (S-007/S-010): the fused block through the explicit API (api.ffn_forward on
api.FFNParams) must be bitwise replayable with and without the frozen-operand cache, on every architecture of
contract.ARCHS (the device's capability selects the package; nothing here names one).

Cells: G-style (noise) and D-style (no noise) blocks of the 3x width (1536 -> 3072 -> 1536, 96 groups, alpha 0.2)
at r16 and r8 with N = 8, plus one UNLISTED geometry (1024 -> 2048, 64 groups, noise, r16, N = 8: the geometry
rules admit it without any table entry), every cell declared with the fixture (configure_cells ->
api.preflight over the descriptors, which returns the device's Readiness) before anything runs.  Gates per cell:
  replay   a training-step replay (the L1 noise column fixed through NoiseCapture): out / dx / every raw-weight and
           gain gradient bitwise
  frozen   the frozen block (requires_grad False on the raw weights) forward with the cache off (cache_key=None) vs on
           (the application's cache_key) twice: all three bitwise, and bitwise the trainable forward's output; the
           cache-off route leaves no entry, the first cached call packs once and the second is a hit that packs
           nothing (spy on ops.blockops.pack_fwd)
No settings, no switches: the cache is selected by the call (cache_key) alone.  Model-free (tests/ffn_fixture; the
application's model modules blocked).  Expected executed checks: 1 + 3 x 5 cells = 16.  Structured result through
tests/_gates.py; exit 0 iff every gate passes.
"""
import os, sys
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker   # noqa: E402
install_blocker()
import torch                                             # noqa: E402
from _gates import Gates                                 # noqa: E402
from ffn_fixture import (make_params, make_gains, cl as _cl, bw, cache_key, frozen, zero_grads, grads_of, NoiseCapture,
                         cell_of, configure_cells)       # noqa: E402
from R3GAN2.kernels import api as K                       # noqa: E402
from R3GAN2.kernels import contract as C                  # noqa: E402
from R3GAN2.kernels import operands as FO                 # noqa: E402
from R3GAN2.kernels.ops import blockops as BO             # noqa: E402

dev = torch.device("cuda", torch.cuda.current_device())
CC = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
ARCH = C.arch_of(CC)
NB = 8
GATES = Gates("test_ffn_hostpath", tag="hostpath", verbose=True)
gate = GATES.gate


class Spy:
    """Counts calls of one module attribute (wrapped and restored)."""
    def __init__(self, obj, name):
        self.obj, self.name, self.count = obj, name, 0

    def __enter__(self):
        self._orig = getattr(self.obj, self.name)

        def wrapped(*a, **kw):
            self.count += 1
            return self._orig(*a, **kw)
        setattr(self.obj, self.name, wrapped)
        return self

    def __exit__(self, *exc):
        setattr(self.obj, self.name, self._orig)
        return False


# (label, cin, hidden, res, noise)
CELLS = [("3x", 1536, 3072, 16, True), ("3x", 1536, 3072, 16, False), ("3x", 1536, 3072, 8, True), ("3x", 1536, 3072, 8, False),
         ("1024->2048", 1024, 2048, 16, True)]
blocks = {c: make_params(c[1], c[2], groups=c[2] // 32, noise=c[4], device=dev, seed=c[3] * 10 + int(c[4]) + c[2]) for c in CELLS}
xs = {c: _cl(NB, c[1], c[3], c[3], seed=c[3] + c[1], device=dev) for c in CELLS}
specs = [cell_of(xs[c], blocks[c]) for c in CELLS]
pf = configure_cells(*specs)                                   # the device's Readiness (api.preflight over the declared descriptors)
status = K.kernel_readiness(dev)
gate("preflight accepts the declared descriptors", all(sp in pf.specs for sp in specs) and pf.training and pf.arch == ARCH,
     f"{len(pf.specs)} / {len(CELLS)} arch {pf.arch}")
GATES.route("arch", ARCH); GATES.route("cc", CC); GATES.route("device", torch.cuda.get_device_name(dev))
GATES.route("hardware_verified", bool(status.get("hardware_verified")))
GATES.route("cells", [f"{lb} r{r} noise={int(z)} N={NB}" for lb, _, _, r, z in CELLS])
GATES.route("expected_executed", 1 + 3 * len(CELLS))


def run(p, x, ig, rg, noise_col, seed):
    """One trainable forward + backward: (out, dx, [dW1, dW2, dW3, dig, drg], the L1 noise column that was drawn)."""
    zero_grads(p, ig, rg)
    xi = x.detach().clone().requires_grad_(True)
    numel = x.shape[0] * x.shape[2] * x.shape[3]
    with NoiseCapture(numel, fixed=noise_col) as nc:
        out = K.ffn_forward(xi, p, ig, rg)
    gout = _cl(*out.shape, seed=seed, device=dev, dtype=out.dtype)
    out.backward(gout); torch.cuda.synchronize()
    return out.detach(), xi.grad.detach(), grads_of(p, ig, rg), nc.last


for c in CELLS:
    label, cin, hid, res, noise = c
    p, x = blocks[c], xs[c]
    n = x.shape[0]
    tag = f"{label} r{res} N{n} noise={int(noise)}"
    ig, rg = make_gains(cin, dev, res + int(noise), requires_grad=True)
    ref = run(p, x, ig, rg, None, 7)
    got = run(p, x, ig, rg, ref[3], 7)
    d_out, d_dx = bw(ref[0], got[0]), bw(ref[1], got[1]); d_g = sum(bw(a, b) for a, b in zip(ref[2], got[2]))
    gate(f"{tag} training-step replay: out/dx/grads bitwise",
         d_out == 0 and d_dx == 0 and d_g == 0 and all(g is not None for g in ref[2]), f"diffs {d_out}/{d_dx}/{d_g}")
    # frozen path: no grads anywhere; forward with the cache off vs on (two calls, the second a cache hit)
    frozen(p, True); igf, rgf = ig.detach(), rg.detach(); key = cache_key(igf, rgf)
    fixed, numel = ref[3], n * res * res
    K.invalidate_caches()

    def fwd(ck):
        with torch.no_grad(), NoiseCapture(numel, fixed=fixed):
            return K.ffn_forward(x, p, igf, rgf, cache_key=ck)
    off = fwd(None); off_entry = p.W2 in FO._EFF_CACHE
    with Spy(BO, "pack_fwd") as s1:
        on1 = fwd(key)
    hit_entry = p.W2 in FO._EFF_CACHE
    with Spy(BO, "pack_fwd") as s2:
        on2 = fwd(key)
    torch.cuda.synchronize()
    gate(f"{tag} frozen cache: off == on (miss) == on (hit) == trainable forward, bitwise",
         bw(off, on1) == 0 and bw(on1, on2) == 0 and bw(off, ref[0]) == 0,
         f"diffs off/on {bw(off, on1)} miss/hit {bw(on1, on2)} frozen/trainable {bw(off, ref[0])}")
    gate(f"{tag} frozen cache: cache-off leaves no entry, the miss packs once, the hit packs nothing",
         not off_entry and hit_entry and s1.count == 1 and s2.count == 0,
         f"entry after cache-off {off_entry}, after cache-on {hit_entry}; pack_fwd calls miss {s1.count} hit {s2.count}")
    frozen(p, False); K.invalidate_caches(p)

sys.exit(GATES.finish(dict(expected_executed=1 + 3 * len(CELLS))))
