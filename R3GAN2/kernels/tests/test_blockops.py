#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""FFN block operand pack (kernels/ops/blockops) vs the normweight-kernel chain it replaces (no
fixed-shape whitelist, support = the GENERAL row / count rule), model-free: the raw fp32 weights are made
here and the application's model modules are blocked in this process (pytest_model_independence).

The rule under test (ops/blockops/__init__.py, blockops_binding.cpp): 2-D contiguous fp32 CUDA weights [R, K] with
R >= 1 and rows_supported(K) (every 1 <= K <= 2**31 - 1), at most 2**31 - 1 elements per tensor, K1 == cin +
(2 if noise else 1); every admissible K runs the ONE pack kernel, which keeps a section's rows in registers for
K <= REGISTER_ROW_CAPACITY (= ext.kmax() = 3072) and takes the generic thread-strided row of the normweight kernel
beyond.  The dimensions exercised here are COVERAGE of that rule (representative, generated, boundary and the
neighbouring invalid values); they are not its definition.

Oracle = the fused normweight kernel, ops.normweight.effective_weights((W1, W2, W3), centered, scales, fp32) -> the
bias / noise column split -> the gain multiplies -> the bf16 casts (the chain the runtime used to run per block).
  F  forward: w1k / b1 / s1 / w2k / w3k BITWISE the chain; shapes / dtypes as documented, stats finite; a replay bitwise
     (outputs are NaN-poisoned through the caching allocator before every launch so an unwritten element is seen)
  B  backward: gW1 / gW2 / gW3 BITWISE torch.autograd through the chain (its backward is the same normweight backward
     kernel on the gain-scaled fp32 cotangents); d ig / d rg association class: rel L2 <= 1e-5 vs autograd AND vs the
     fp64 sum of the same fp32 products; None cotangents == zero cotangents bitwise; want_dig / want_drg False ->
     empty with the weight gradients unchanged; a replay bitwise
  P  the row path of every section (from K and ext.kmax()) is what the module reports; over the whole cell set every
     section (W1 / W2 / W3) ran BOTH paths and saw K = 3071 / 3072 / 3073
  N  the gain-less form (ig = rg = None) on register, generic and boundary cells: bitwise the chain without the gains
  R  rejections with a spy on ext.fwd / ext.bwd: a cotangent that is bf16 / wrong-sized / non-contiguous, a g_b1 of
     the wrong length and a CPU weight raise in Python (0 extension calls); the wrong W1 column count (narrow and
     wide), cin = 0, a bf16 W1, an ig / rg of the wrong length, a bf16 ig, a non-contiguous W2, a 4-D W3, a
     0-column W3 / W2 (the neighbour of K = 1), a 0-row W1, a W3 of 2**31 elements (the neighbour of the count rule;
     allocation only, run when >= 10 GiB are free), a wrong-shaped / bf16 stats and a g_s1 on a no-noise block raise
     in the binding (1 call, RuntimeError naming the operand, nothing launched); rows_supported agrees between the
     binding and the module at the rule's edges; kmax() == REGISTER_ROW_CAPACITY == 3072; a valid call after the
     rejections is still bitwise
Cells (cin, hidden; W1 [hidden, cin + 1 | 2], W2 [hidden, k2 = 288], W3 [cin, hidden], R3 = cin), noise x gains:
  representative (1536, 3072) [the 3x regression case: K3 == 3072 on the register path, K1 = 1537 / 1538],
  (512, 1024), (128, 256); beyond the register capacity (3100, 4096), (2048, 6144), (4000, 8192) [generic W1 and /
  or W3 rows]; boundary K3 in {3071, 3072, 3073} (cin 64); boundary K1 in {3071, 3072, 3073} through cin and the
  noise column; boundary K2 in {3071, 3072, 3073} (any K2 the row rule admits; the FFN's 288 is one value of it);
  generated valid (cin, hidden, noise, k2) from random.Random(20260918); the gain-less form on four of them.
argv: --big adds the near-INT32_MAX acceptance arm (a W3 of 2**31 - 4096 elements, forward only, ~32 GiB; run
when >= 40 GiB are free).  Structured result through tests/_gates.py; ends with "[blockops] ALL GATES PASS" /
"[blockops] FAIL".  GPU (B200)."""
import os, sys, math, random
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker      # noqa: E402
install_blocker()                                           # the model modules are unimportable from here on
import torch                                                # noqa: E402
from _gates import Gates, within, finite                    # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation       # noqa: E402
from R3GAN2.kernels.ops import blockops as BO                # noqa: E402
from R3GAN2.kernels.ops.normweight import effective_weights  # noqa: E402

_ARGS = sys.argv[1:] if __name__ == "__main__" else []
G = Gates("test_blockops", tag="blockops", verbose=True)
gate = G.gate
dev = torch.device("cuda", torch.cuda.current_device())
BO.warm(dev)
EXT = BO._ext(dev)
KREG = int(BO.REGISTER_ROW_CAPACITY)      # the register / generic path boundary (== EXT.kmax(), gated in R)
INT32_MAX = 2 ** 31 - 1
ALPHA = 0.2
GAIN2 = 1.0 / math.sqrt(((1 + ALPHA ** 2) - (1 - ALPHA) ** 2 / math.pi) / 2)   # the workload's act_gain, 1.5465...
CENTERED = (1, 1, 1)
GiB = 1 << 30


def cell(cin, hid, noise, *, gains=True, k2=288, why=""):
    return dict(cin=int(cin), hid=int(hid), noise=bool(noise), gains=bool(gains), k2=int(k2), why=why)


CELLS = []
for cin, hid in ((1536, 3072), (512, 1024), (128, 256)):                 # representative; (1536, 3072) = the regression case
    for noise in (True, False):
        CELLS.append(cell(cin, hid, noise, why="representative"))
for cin, hid in ((3100, 4096), (2048, 6144), (4000, 8192)):              # beyond the register capacity
    for noise in (True, False):
        CELLS.append(cell(cin, hid, noise, why="wide"))
for hid in (KREG - 1, KREG, KREG + 1):                                    # boundary K3 = hidden
    for noise in (True, False):
        CELLS.append(cell(64, hid, noise, why="boundary.W3"))
for cin, noise in ((KREG - 3, True), (KREG - 2, True), (KREG - 1, True),  # boundary K1 = cin + 2 -> 3071 / 3072 / 3073
                   (KREG - 2, False), (KREG - 1, False), (KREG, False)):  # boundary K1 = cin + 1 -> 3071 / 3072 / 3073
    CELLS.append(cell(cin, 256, noise, why="boundary.W1"))
for k2 in (KREG - 1, KREG, KREG + 1):                                     # boundary K2 (W2 rows)
    CELLS.append(cell(64, 128, k2 % 2 == 0, k2=k2, why="boundary.W2"))
_RNG = random.Random(20260918)                                            # generated valid dimensions (seeded)
for _ in range(3):
    CELLS.append(cell(_RNG.randint(8, 4200), _RNG.randint(8, 8600), _RNG.random() < 0.5, why="generated"))
CELLS.append(cell(_RNG.randint(8, 1024), _RNG.randint(8, 2048), True, k2=_RNG.randint(1, 5000), why="generated.k2"))
CELLS.append(cell(512, 1024, True, gains=False, why="nogain"))           # N: the gain-less form
CELLS.append(cell(128, 256, False, gains=False, why="nogain"))
CELLS.append(cell(3100, 4096, False, gains=False, why="nogain.wide"))
CELLS.append(cell(64, KREG + 1, True, gains=False, why="nogain.boundary"))

G.route("device", str(dev)); G.route("kmax", int(EXT.kmax())); G.route("register_row_capacity", KREG)
G.route("cells", [(c["cin"], c["hid"], c["noise"], c["gains"], c["k2"], c["why"]) for c in CELLS])
print(f"[blockops] {torch.cuda.get_device_name(dev)} cc {torch.cuda.get_device_capability(dev)} "
      f"kmax {int(EXT.kmax())} REGISTER_ROW_CAPACITY {KREG} {len(CELLS)} cells", flush=True)


# ---------------------------------------------------------------------------------------------- helpers
def bw(a, b) -> int:
    """Differing words (bf16 / fp32), any layout; a shape / dtype mismatch counts as everything differing."""
    if a is None or b is None:
        return 0 if (a is None and b is None) else 1 << 30
    if a.shape != b.shape or a.dtype != b.dtype:
        return 1 << 30
    v = torch.int16 if a.dtype is torch.bfloat16 else torch.int32
    return int((a.contiguous().view(v) != b.contiguous().view(v)).sum())


def rel(a, b) -> float:
    """||a - b||_2 / ||b||_2 in fp64 (NaN when either side is non-finite: the gates treat NaN as a failure)."""
    a = a.detach().double(); b = b.detach().double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def randn(*shape, seed):
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return torch.randn(*shape, generator=g, device=dev, dtype=torch.float32)


def raw_weights(cin, hid, noise, seed, k2=288):
    """The contiguous fp32 2-D views the pack sees of a cin -> hid -> cin block's raw parameters (W1 [hid, cin + 1
    (+1 noise), 1, 1], W2 [hid, 32, 3, 3] (k2 = 288; any other k2 is a plain [hid, k2] matrix), W3 [cin, hid, 1, 1]):
    N(0, 1) with a row-wise scale so every normalization row is distinct."""
    W1 = randn(hid, cin + (2 if noise else 1), seed=seed)
    W2 = randn(hid, k2, seed=seed + 1)
    W3 = randn(cin, hid, seed=seed + 2)
    for i, t in enumerate((W1, W2, W3)):
        t.mul_(1.0 + 0.3 * randn(t.shape[0], 1, seed=seed + 10 + i))
    return W1.contiguous(), W2.contiguous(), W3.contiguous()


def scales_of(W1, W2, W3):
    """(1/sqrt(K1), act_gain/sqrt(K2), 1/sqrt(K3)): the per-layer normalization scales of the block."""
    return (1.0 / math.sqrt(W1.shape[1]), GAIN2 / math.sqrt(W2.shape[1]), 1.0 / math.sqrt(W3.shape[1]))


def chain(W1, W2, W3, ig, rg, noise, scales):
    """The chain in fp32, differentiable wrt everything: (w1 [R1, cin], b1 [R1], s1 [R1] | None, f2 [R2, K2],
    w3 [R3, K3], f1s [R1, cin] pre-gain, f3 [R3, K3] pre-gain) BEFORE the bf16 casts -- the normweight kernel, the
    column split and the gain multiplies in exactly the arithmetic the runtime's chain used (f1[:, :cin] * ig,
    f3 * (gain2 * rg)[:, None]).  ig / rg None: no multiply (gain 1)."""
    f1, f2, f3 = effective_weights([W1, W2, W3], list(CENTERED), list(scales), torch.float32)
    b1 = f1[:, -1]
    s1 = f1[:, -2] if noise else None
    f1s = f1[:, :-2] if noise else f1[:, :-1]
    w1 = f1s * ig if ig is not None else f1s
    w3 = f3 * (GAIN2 * rg)[:, None] if rg is not None else f3 * GAIN2
    return w1, b1, s1, f2, w3, f1s, f3


def chain_packed(w1, b1, s1, f2, w3, *_):
    """The chain's kernel operands: the bf16 casts and the contiguous copies of the fp32 columns."""
    return (w1.to(torch.bfloat16).contiguous(), b1.float().contiguous(),
            s1.float().contiguous() if s1 is not None else torch.empty(0, device=dev),
            f2.to(torch.bfloat16).contiguous(), w3.to(torch.bfloat16).contiguous())


def zeros(*shape):
    return torch.zeros(*shape, device=dev, dtype=torch.float32)


def poison(*specs):
    """NaN-fill and free blocks of the exact (shape, dtype) the next binding call allocates, so a kernel that leaves an
    output element unwritten is seen by the bitwise gates (the caching allocator's reuse of a just-freed block of the
    same rounded size is likely, not guaranteed, so nothing gates on it)."""
    blocks = [torch.full(tuple(shape), float("nan"), device=dev, dtype=dt) for shape, dt in specs]
    del blocks


def poison_fwd(R1, cin, noise, R2, K2, R3, K3):
    bf, f = torch.bfloat16, torch.float32
    poison(((R1, cin), bf), ((R1,), f), ((R1,), f) if noise else ((0,), f), ((R2, K2), bf), ((R3, K3), bf), ((R1 + R2 + R3, 3), f))


def poison_bwd(R1, K1, cin, R2, K2, R3, K3):
    f = torch.float32
    poison(((R1, K1), f), ((R2, K2), f), ((R3, K3), f), ((R1, cin), f), ((cin,), f), ((R3,), f))


PATHS_SEEN: set = set()          # (section, path) pairs the cells ran
K_SEEN: dict = {"W1": set(), "W2": set(), "W3": set()}


# ---------------------------------------------------------------------------------------------- F / B / P / N: one cell
def run_cell(cin, hid, noise, seed, gains=True, k2=288):
    tag = f"c{cin}h{hid}k{k2}.{'noise' if noise else 'nonoise'}{'' if gains else '.nogain'}"
    W1, W2, W3 = raw_weights(cin, hid, noise, seed, k2=k2)
    R1, K1 = W1.shape; R2, K2 = W2.shape; R3, K3 = W3.shape
    scales = scales_of(W1, W2, W3)
    ig = (1.0 + 0.1 * randn(cin, seed=seed + 20)).contiguous() if gains else None
    rg = (1.0 + 0.1 * randn(R3, seed=seed + 21)).contiguous() if gains else None
    kw = dict(cin=cin, has_noise=noise, centered=CENTERED, scales=scales, gain2=GAIN2)
    # -- P: the row path of every section is a function of K alone
    paths = {nm: BO.row_path(K) for nm, K in (("W1", K1), ("W2", K2), ("W3", K3))}
    expect = {nm: ("register" if K <= int(EXT.kmax()) else "generic") for nm, K in (("W1", K1), ("W2", K2), ("W3", K3))}
    gate(f"P.{tag}.paths", paths == expect, f"K1 {K1} K2 {K2} K3 {K3}: {paths} (expected {expect} from ext.kmax() = {int(EXT.kmax())})")
    PATHS_SEEN.update(paths.items())
    for nm, K in (("W1", K1), ("W2", K2), ("W3", K3)):
        K_SEEN[nm].add(int(K))
    # -- F: the forward vs the chain
    with torch.no_grad():
        poison_fwd(R1, cin, noise, R2, K2, R3, K3)
        pf = BO.pack_fwd(W1, W2, W3, ig, rg, **kw)
        poison_fwd(R1, cin, noise, R2, K2, R3, K3)
        pf2 = BO.pack_fwd(W1, W2, W3, ig, rg, **kw)
    w1k, b1, s1, w2k, w3k, stats = pf
    W1l, W2l, W3l = (t.clone().requires_grad_(True) for t in (W1, W2, W3))
    igl = ig.clone().requires_grad_(True) if gains else None
    rgl = rg.clone().requires_grad_(True) if gains else None
    c = chain(W1l, W2l, W3l, igl, rgl, noise, scales)
    ck = chain_packed(*c)
    for nm, a, b in zip(("w1k", "b1", "s1", "w2k", "w3k"), pf[:5], ck):
        if nm == "s1" and not noise:
            gate(f"F.{tag}.s1", a.numel() == 0 and a.dtype is torch.float32,
                 f"empty fp32 s1 expected for a no-noise block, got {tuple(a.shape)} {a.dtype}")
            continue
        d = bw(a, b)
        sec = {"w1k": "W1", "b1": "W1", "s1": "W1", "w2k": "W2", "w3k": "W3"}[nm]
        gate(f"F.{tag}.{nm}", d == 0, f"{d} differing words, shape {tuple(a.shape)}, {sec} on the {paths[sec]} path "
             f"(bitwise the normweight chain expected)")
    gate(f"F.{tag}.shapes",
         tuple(w1k.shape) == (R1, cin) and w1k.dtype is torch.bfloat16 and tuple(b1.shape) == (R1,) and b1.dtype is torch.float32
         and (not noise or (tuple(s1.shape) == (R1,) and s1.dtype is torch.float32))
         and tuple(w2k.shape) == (R2, K2) and w2k.dtype is torch.bfloat16 and tuple(w3k.shape) == (R3, K3) and w3k.dtype is torch.bfloat16
         and tuple(stats.shape) == (R1 + R2 + R3, 3) and stats.dtype is torch.float32 and finite(stats),
         f"w1k {tuple(w1k.shape)} {w1k.dtype}, b1 {tuple(b1.shape)}, s1 {tuple(s1.shape)}, w2k {tuple(w2k.shape)}, "
         f"w3k {tuple(w3k.shape)}, stats {tuple(stats.shape)} {stats.dtype}")
    gate(f"F.{tag}.replay", all(bw(a, b) == 0 for a, b in zip(pf, pf2)), "second forward bitwise the first")
    # -- B: the backward vs autograd through the chain
    g_w1k = randn(R1, cin, seed=seed + 30); g_b1 = randn(R1, seed=seed + 31)
    g_s1 = randn(R1, seed=seed + 32) if noise else None
    g_w2k = randn(R2, 32, 3, 3, seed=seed + 33) if k2 == 288 else randn(R2, k2, seed=seed + 33)   # the wgrad's 4-D parameter shape: viewed as [R2, K2]
    g_w3k = randn(R3, K3, seed=seed + 34)
    with torch.no_grad():
        poison_bwd(R1, K1, cin, R2, K2, R3, K3)
        pb = BO.pack_bwd(W1, W2, W3, stats, ig, rg, g_w1k, g_b1, g_s1, g_w2k, g_w3k, want_dig=True, want_drg=True, **kw)
        poison_bwd(R1, K1, cin, R2, K2, R3, K3)
        pb2 = BO.pack_bwd(W1, W2, W3, stats, ig, rg, g_w1k, g_b1, g_s1, g_w2k, g_w3k, want_dig=True, want_drg=True, **kw)
    gW1, gW2, gW3, dig, drg = pb
    w1, b1c, s1c, f2, w3, f1s, f3 = c
    loss = (w1 * g_w1k).sum() + (b1c * g_b1).sum() + (f2 * g_w2k.view(R2, K2)).sum() + (w3 * g_w3k).sum()
    if noise:
        loss = loss + (s1c * g_s1).sum()
    leaves = [W1l, W2l, W3l] + ([igl, rgl] if gains else [])
    gc = torch.autograd.grad(loss, leaves)
    for nm, a, b in zip(("gW1", "gW2", "gW3"), pb[:3], gc[:3]):
        d = bw(a, b)
        gate(f"B.{tag}.{nm}", d == 0, f"{d} differing fp32 words (bitwise the normweight backward expected); relL2 {rel(a, b):.1e}")
    # the gain gradients: two fp32 association classes of the same fp32 products; the fp64 sum of those products is
    # the exact reference of both (a product of two fp32 values is exact in fp64)
    dig64 = (g_w1k.double() * f1s.detach().double()).sum(0)
    drg64 = (g_w3k.double() * f3.detach().double()).sum(1) * GAIN2
    if gains:
        r_ig, r_rg = rel(dig, gc[3]), rel(drg, gc[4])
        gate(f"B.{tag}.dig", within(r_ig, 1e-5), f"relL2 vs autograd {r_ig:.1e} (autograd vs fp64 {rel(gc[3], dig64):.1e}; association class)")
        gate(f"B.{tag}.drg", within(r_rg, 1e-5), f"relL2 vs autograd {r_rg:.1e} (autograd vs fp64 {rel(gc[4], drg64):.1e}; association class)")
    gate(f"B.{tag}.dig_fp64", within(rel(dig, dig64), 1e-5), f"relL2 vs the fp64 sum of the fp32 products {rel(dig, dig64):.1e}")
    gate(f"B.{tag}.drg_fp64", within(rel(drg, drg64), 1e-5), f"relL2 vs the fp64 sum of the fp32 products {rel(drg, drg64):.1e}")
    gate(f"B.{tag}.shapes",
         tuple(gW1.shape) == (R1, K1) and tuple(gW2.shape) == (R2, K2) and tuple(gW3.shape) == (R3, K3)
         and tuple(dig.shape) == (cin,) and tuple(drg.shape) == (R3,)
         and all(t.dtype is torch.float32 for t in pb) and finite(*pb),
         f"gW1 {tuple(gW1.shape)}, gW2 {tuple(gW2.shape)}, gW3 {tuple(gW3.shape)}, dig {tuple(dig.shape)}, drg {tuple(drg.shape)}")
    gate(f"B.{tag}.replay", all(bw(a, b) == 0 for a, b in zip(pb, pb2)), "second backward bitwise the first")
    with torch.no_grad():
        pz = BO.pack_bwd(W1, W2, W3, stats, ig, rg, None, None, None, None, g_w3k, want_dig=True, want_drg=True, **kw)
        pz0 = BO.pack_bwd(W1, W2, W3, stats, ig, rg, zeros(R1, cin), zeros(R1), zeros(R1) if noise else None,
                          zeros(R2, K2), g_w3k, want_dig=True, want_drg=True, **kw)
        pw = BO.pack_bwd(W1, W2, W3, stats, ig, rg, g_w1k, g_b1, g_s1, g_w2k, g_w3k, want_dig=False, want_drg=False, **kw)
    gate(f"B.{tag}.none_is_zero", all(bw(a, b) == 0 for a, b in zip(pz, pz0)), "None cotangents bitwise explicit zeros")
    gate(f"B.{tag}.want_flags", pw[3].numel() == 0 and pw[4].numel() == 0 and all(bw(a, b) == 0 for a, b in zip(pw[:3], pb[:3])),
         f"want_dig / want_drg False: dig {tuple(pw[3].shape)} drg {tuple(pw[4].shape)} (empty expected), weight grads unchanged")
    torch.cuda.synchronize()


for i, c in enumerate(CELLS):
    run_cell(c["cin"], c["hid"], c["noise"], seed=100 * (i + 1) + int(c["noise"]), gains=c["gains"], k2=c["k2"])
    torch.cuda.empty_cache()

# -- P: coverage of the rule's two paths and its boundary by the cell set (coverage, not the definition of support)
want_paths = {(nm, p) for nm in ("W1", "W2", "W3") for p in ("register", "generic")}
gate("P.coverage.paths", PATHS_SEEN == want_paths, f"(section, path) pairs run: {sorted(PATHS_SEEN)} (every pair of {sorted(want_paths)} expected)")
for nm in ("W1", "W2", "W3"):
    gate(f"P.coverage.boundary.{nm}", {KREG - 1, KREG, KREG + 1} <= K_SEEN[nm],
         f"K values run for {nm} around the register capacity: {sorted(k for k in K_SEEN[nm] if abs(k - KREG) <= 1)} (3071 / 3072 / 3073 expected)")
G.route("paths_seen", sorted(PATHS_SEEN))
G.route("k_seen", {nm: sorted(v) for nm, v in K_SEEN.items()})


# ---------------------------------------------------------------------------------------------- big: near-INT32_MAX (opt-in)
if "--big" in _ARGS:
    free = torch.cuda.mem_get_info(dev)[0]
    if free < 40 * GiB:
        G.skip("BIG.w3_near_int32max", f"{free / GiB:.1f} GiB free, 40 GiB needed")
    else:
        R3b, K3b = 4096, 524287                       # 2**31 - 4096 elements: the top of the count rule, generic rows
        with torch.no_grad():
            W1b, W2b, _ = raw_weights(16, 8, False, seed=5000)
            W3b = randn(R3b, K3b, seed=5001)
            kwb = dict(cin=16, has_noise=False, centered=CENTERED, scales=scales_of(W1b, W2b, W3b), gain2=GAIN2)
            ok = BO.pack_fwd(W1b, W2b, W3b, None, None, **kwb)
            f3b = effective_weights([W3b], [1], [kwb["scales"][2]], torch.float32)[0]
            ref3 = (f3b * GAIN2).to(torch.bfloat16); del f3b
            d = bw(ok[4], ref3)
        gate("BIG.w3_near_int32max", d == 0 and tuple(ok[4].shape) == (R3b, K3b) and finite(ok[5]),
             f"W3 [{R3b}, {K3b}] = {R3b * K3b} elements: {d} differing words vs the chain (bitwise expected)")
        del W1b, W2b, W3b, ok, ref3
        torch.cuda.empty_cache()
else:
    G.route("big_arm", "not requested (--big)")


# ---------------------------------------------------------------------------------------------- R: rejections
class Spy:
    """Replaces ext.<name> for the duration and counts the calls that reach the extension's entry (pack_fwd /
    pack_bwd look the attribute up per call, so a call refused in Python never increments it)."""
    def __init__(self, name):
        self.name, self.calls = name, 0

    def __enter__(self):
        self.orig = getattr(EXT, self.name)

        def wrapper(*a, **k):
            self.calls += 1
            return self.orig(*a, **k)
        setattr(EXT, self.name, wrapper)
        return self

    def __exit__(self, *e):
        setattr(EXT, self.name, self.orig)
        return False


def raises(fn):
    """The exception ``fn`` raises (None when it returns); a device sync afterwards so a launch error cannot hide."""
    try:
        fn()
    except Exception as ex:      # noqa: BLE001 -- the gate inspects the type
        torch.cuda.synchronize()
        return ex
    torch.cuda.synchronize()
    return None


def rejected(name, fn, entry, expect_calls, exc_type, *words):
    """One rejection: ``fn`` raises ``exc_type`` whose message carries every word, and ext.<entry> saw exactly
    ``expect_calls`` calls (0 = refused in Python before the extension, 1 = refused by the binding's checks, which
    precede its launch)."""
    with Spy(entry) as sp:
        ex = raises(fn)
    msg = str(ex) if ex is not None else "no exception"
    gate(f"R.{name}.raises", isinstance(ex, exc_type) and all(w in msg for w in words),
         f"{type(ex).__name__ if ex is not None else 'nothing raised'}: {msg[:160]!r} (expected {exc_type.__name__} naming {words})")
    gate(f"R.{name}.ext_calls", sp.calls == expect_calls,
         f"ext.{entry} reached {sp.calls} times ({expect_calls} expected: {'refused in Python' if expect_calls == 0 else 'refused by the binding'})")


ORIG_FWD, ORIG_BWD = EXT.fwd, EXT.bwd
gate("R.kmax", int(EXT.kmax()) == KREG == 3072, f"ext.kmax() {int(EXT.kmax())}, REGISTER_ROW_CAPACITY {KREG} (3072 expected)")
for K, want in ((-1, False), (0, False), (1, True), (2, True), (288, True), (KREG - 1, True), (KREG, True), (KREG + 1, True),
                (10 ** 6, True), (INT32_MAX, True), (INT32_MAX + 1, False)):
    gate(f"R.rows_supported.{K}", bool(EXT.rows_supported(K)) == want and BO.rows_supported(K) == want,
         f"binding {bool(EXT.rows_supported(K))}, module {BO.rows_supported(K)} ({want} expected)")
gate("R.row_path", BO.row_path(1) == "register" and BO.row_path(KREG) == "register" and BO.row_path(KREG + 1) == "generic"
     and isinstance(raises(lambda: BO.row_path(0)), UnsupportedOperation),
     f"row_path(1) {BO.row_path(1)}, row_path({KREG}) {BO.row_path(KREG)}, row_path({KREG + 1}) {BO.row_path(KREG + 1)}, row_path(0) raises")
W1, W2, W3 = raw_weights(256, 512, True, seed=77)
ig = (1.0 + 0.1 * randn(256, seed=78)).contiguous(); rg = (1.0 + 0.1 * randn(256, seed=79)).contiguous()
kw = dict(cin=256, has_noise=True, centered=CENTERED, scales=scales_of(W1, W2, W3), gain2=GAIN2)
with torch.no_grad():
    ref = BO.pack_fwd(W1, W2, W3, ig, rg, **kw)
stats = ref[5]
gz = (zeros(512, 256), zeros(512), zeros(512), zeros(512, 288), zeros(256, 512))     # valid zero cotangents


def bwd_with(**over):
    """pack_bwd on the valid cell with some arguments replaced."""
    args = dict(W1f=W1, W2f=W2, W3f=W3, stats=stats, ig=ig, rg=rg, g_w1k=gz[0], g_b1=gz[1], g_s1=gz[2], g_w2k=gz[3], g_w3k=gz[4])
    args.update(over)
    k = dict(kw); k.update({n: over.pop(n) for n in list(over) if n in kw})
    return lambda: BO.pack_bwd(args["W1f"], args["W2f"], args["W3f"], args["stats"], args["ig"], args["rg"], args["g_w1k"],
                               args["g_b1"], args["g_s1"], args["g_w2k"], args["g_w3k"], want_dig=True, want_drg=True, **k)


# Python refusals (the extension is never reached)
rejected("python.cot_bf16", bwd_with(g_w2k=gz[3].to(torch.bfloat16)), "bwd", 0, UnsupportedOperation, "g_w2k", "fp32")
rejected("python.cot_wrong_size", bwd_with(g_w1k=zeros(512, 255)), "bwd", 0, UnsupportedOperation, "g_w1k")
rejected("python.cot_noncontig", bwd_with(g_w3k=zeros(512, 256).t()), "bwd", 0, UnsupportedOperation, "g_w3k", "contiguous")
rejected("python.gb1_length", bwd_with(g_b1=zeros(511)), "bwd", 0, UnsupportedOperation, "g_b1")
rejected("python.cpu_weight", lambda: BO.pack_fwd(W1.cpu(), W2, W3, ig, rg, **kw), "fwd", 0, RuntimeError)
# binding refusals (the extension is reached once, raises in its checks, launches nothing)
rejected("binding.w1_columns", lambda: BO.pack_fwd(W1, W2, W3, ig[:-1].contiguous(), rg, **dict(kw, cin=255)), "fwd", 1, RuntimeError, "W1")
W1w = randn(256, KREG + 128, seed=83)                       # a generic-path W1 (3200 columns): the column rule holds on every path
kw_w = dict(kw, cin=KREG + 126, scales=scales_of(W1w, W2, W3))
with torch.no_grad():
    okw = BO.pack_fwd(W1w, W2, W3, None, rg, **kw_w)
gate("R.w1_wide_valid", tuple(okw[0].shape) == (256, KREG + 126) and finite(okw[5]), f"W1 [256, {KREG + 128}] with cin {KREG + 126} + 2 is served: w1k {tuple(okw[0].shape)}")
rejected("binding.w1_columns_wide", lambda: BO.pack_fwd(W1w, W2, W3, None, rg, **dict(kw_w, cin=KREG + 125)), "fwd", 1, RuntimeError, "W1", str(KREG + 128))
rejected("binding.cin_zero", lambda: BO.pack_fwd(randn(512, 1, seed=84), W2, W3, None, rg, **dict(kw, cin=0, has_noise=False)), "fwd", 1, RuntimeError, "cin")
rejected("binding.w1_bf16", lambda: BO.pack_fwd(W1.to(torch.bfloat16), W2, W3, ig, rg, **kw), "fwd", 1, RuntimeError, "W1")
rejected("binding.ig_length", lambda: BO.pack_fwd(W1, W2, W3, ig[:-1].contiguous(), rg, **kw), "fwd", 1, RuntimeError, "ig")
rejected("binding.rg_length", lambda: BO.pack_fwd(W1, W2, W3, ig, torch.cat([rg, rg[:1]]), **kw), "fwd", 1, RuntimeError, "rg")
rejected("binding.ig_bf16", lambda: BO.pack_fwd(W1, W2, W3, ig.to(torch.bfloat16), rg, **kw), "fwd", 1, RuntimeError, "ig")
rejected("binding.w2_noncontig", lambda: BO.pack_fwd(W1, W2.t().contiguous().t(), W3, ig, rg, **kw), "fwd", 1, RuntimeError, "W2")
rejected("binding.w3_4d", lambda: BO.pack_fwd(W1, W2, W3.view(256, 512, 1, 1), ig, rg, **kw), "fwd", 1, RuntimeError, "W3")
# the neighbours of the row rule (K = 0) and of the row count (R = 0): 2-D, fp32, contiguous, CUDA -- only the extent is wrong
rejected("binding.w3_zero_columns", lambda: BO.pack_fwd(W1, W2, torch.empty(256, 0, device=dev), ig, rg, **kw), "fwd", 1, RuntimeError, "W3", "rows of 0")
rejected("binding.w2_zero_columns", lambda: BO.pack_fwd(W1, torch.empty(512, 0, device=dev), W3, ig, rg, **kw), "fwd", 1, RuntimeError, "W2", "rows of 0")
rejected("binding.w1_zero_rows", lambda: BO.pack_fwd(torch.empty(0, 258, device=dev), W2, W3, ig, rg, **kw), "fwd", 1, RuntimeError, "W1", "row")
# the neighbour of the element-count rule: 2**31 elements (allocation only: the binding refuses before any launch)
free = torch.cuda.mem_get_info(dev)[0]
if free < 10 * GiB:
    G.skip("R.binding.count_over_int32", f"{free / GiB:.1f} GiB free, 10 GiB needed for the 8 GiB probe tensor")
else:
    W3huge = torch.empty(2, 2 ** 30, device=dev, dtype=torch.float32)        # 2**31 elements, K = 2**30 admissible by the row rule
    rejected("binding.count_over_int32", lambda: BO.pack_fwd(W1, W2, W3huge, ig, None, **kw), "fwd", 1, RuntimeError, "W3", str(2 ** 31), "INT32_MAX")
    del W3huge
    torch.cuda.empty_cache()
rejected("binding.stats_shape", bwd_with(stats=stats[:-1].contiguous()), "bwd", 1, RuntimeError, "stats")
rejected("binding.stats_bf16", bwd_with(stats=stats.to(torch.bfloat16)), "bwd", 1, RuntimeError, "stats")
W1n, W2n, W3n = raw_weights(256, 512, False, seed=82)
kw_n = dict(kw, has_noise=False, scales=scales_of(W1n, W2n, W3n))
with torch.no_grad():
    stats_n = BO.pack_fwd(W1n, W2n, W3n, ig, rg, **kw_n)[5]
rejected("binding.gs1_on_nonoise",
         lambda: BO.pack_bwd(W1n, W2n, W3n, stats_n, ig, rg, gz[0], gz[1], zeros(512), gz[3], gz[4], want_dig=True, want_drg=True, **kw_n),
         "bwd", 1, RuntimeError, "g_s1")
with torch.no_grad():
    ok_n = BO.pack_bwd(W1n, W2n, W3n, stats_n, ig, rg, gz[0], gz[1], torch.empty(0, device=dev), gz[3], gz[4], want_dig=True, want_drg=True, **kw_n)
gate("R.nonoise_empty_gs1_accepted", all(finite(t) for t in ok_n) and ok_n[0].shape == W1n.shape,
     "the empty cotangent of a no-noise block's empty s1 output is accepted (as absent)")
# after the rejections: the spies are gone and a valid call is still the same computation
gate("R.spies_restored", EXT.fwd is ORIG_FWD and EXT.bwd is ORIG_BWD, "ext.fwd / ext.bwd restored")
with torch.no_grad():
    again = BO.pack_fwd(W1, W2, W3, ig, rg, **kw)
gate("R.valid_after_rejections", all(bw(a, b) == 0 for a, b in zip(again, ref)), "a valid forward after the rejections is bitwise the one before")
torch.cuda.synchronize()

sys.exit(G.finish())
