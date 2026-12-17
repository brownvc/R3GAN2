#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""db / ds SWEEP reduction battery (kernels/ops/dbds_reduce), model-free: the
application's model modules are blocked in this process (pytest_model_independence).

Oracle = fp64 torch: dz widened to fp64, db = sum over M, ds = sum of noise * dz in fp64 (row-chunked, so the
production cell M = 524288 x C = 3072 -- 3.2 GB of bf16 -- never materializes a 12.9 GB fp64 copy; the fp64 chunk sums
carry ~1e-12 relative error, far below the fp32 gates).
  A  accuracy on every cell, db and ds: relL2 <= 1e-6 and max |err| <= 8 ulp of the fp32 result magnitude (the fp32
     spacing at max |ref|).  dz = bf16(0.1 N(0, 1) + 0.05), noise = N(0, 1) + 1.0 fp32, so both sums keep one sign and
     "ulp of the result" is a meaningful yardstick: an fp32 chain's error is a few ulp of its running magnitude, which
     stays below the result's (the tree's expected error is ~1.2 ulp rms of the result, max over 3072 channels ~4.5
     ulp); a zero-mean sum would cancel to a result far smaller than its running magnitudes and the ulp gate would
     measure the data, not the kernel
  D  determinism: two calls bitwise; a call after a different shape bitwise the first
  E  reduce_db(dz) == reduce_dbds(dz, noise)[0] bitwise; [2, C] / [C] fp32 on dz's device, finite
  R  rejections with a launch spy on ext.reduce_dbds / ext.reduce_db: C = 3070, C = 3, fp16 dz, fp32 dz, a transposed
     (non-contiguous) dz, a 3-D dz, M = 0, a CPU dz, noise of length M - 1, noise fp64, noise 2-D, non-contiguous
     noise, noise on another device (cuda:1 when two GPUs exist, else the CPU: never a skip) -> each raises a
     RuntimeError (UnsupportedOperation) in Python naming the operand and the rule, and the spy counts 0; a contiguous
     but 4-byte-misaligned dz passes the Python rules, reaches the binding once and is refused there; the binding's
     own TORCH_CHECKs are exercised directly (C % 4, fp16, 3-D, M = 0, non-contiguous, noise length / dtype / device);
     a valid call after the rejections is bitwise the one before
  S  surface: the extension exposes exactly reduce_dbds / reduce_db; _arch_for maps the six capabilities of contract.ARCHS and raises for a sibling capability
     naming the capability for everything else; warm(dev) keys the extension per device; the module reads no
     environment variable and the retired knobs (R3GAN2_DBDS_SWEEP / _VEC / _T2, R3GAN2_KERNEL_RESEARCH) change nothing
Cells: the production (M, C) in {(32768, 3072), (131072, 3072), (524288, 3072)} (r8 / r16 / r32 at N = 512, H = 3072)
plus M in {1, 7, 1000, 1023, 4096} x C in {4, 36, 128, 1024} (ragged tails, one-thread CTAs, a single window).
Structured result through tests/_gates.py; ends with "[dbds] ALL GATES PASS" / "[dbds] FAIL".
Usage (GPU node, from the repo root): PYTHONPATH=. python R3GAN2/kernels/tests/test_dbds_sweep.py
"""
import os, sys, math, time
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker      # noqa: E402
install_blocker()                                           # the model modules are unimportable from here on
import torch                                                # noqa: E402
from _gates import Gates, within, finite                    # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation       # noqa: E402
from R3GAN2.kernels.ops import dbds_reduce as DR             # noqa: E402

G = Gates("test_dbds_sweep", tag="dbds", verbose=True)
gate = G.gate
dev = torch.device("cuda", torch.cuda.current_device())
DR.warm(dev)
EXT = DR._ext(dev)
PRODUCTION = ((32768, 3072), (131072, 3072), (524288, 3072))
SMALL = tuple((M, C) for M in (1, 7, 1000, 1023, 4096) for C in (4, 36, 128, 1024))
CELLS = PRODUCTION + SMALL
CHUNK = 65536                     # rows per fp64 oracle / generator chunk (65536 x 3072 fp64 = 1.6 GB)
G.route("device", str(dev)); G.route("cells", CELLS)
print(f"[dbds] {torch.cuda.get_device_name(dev)} cc {torch.cuda.get_device_capability(dev)} cells {len(CELLS)}", flush=True)


# ---------------------------------------------------------------------------------------------- helpers
def bw(a, b) -> int:
    """Differing fp32 words; a shape / dtype mismatch counts as everything differing."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return 1 << 30
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum())


def rel(a, b) -> float:
    """||a - b||_2 / ||b||_2 in fp64 (NaN when either side is non-finite: the gates treat NaN as a failure)."""
    a = a.detach().double(); b = b.detach().double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def max_abs(a, b) -> float:
    a = a.detach().double(); b = b.detach().double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return float((a - b).abs().max())


def ulp_at(x: float) -> float:
    """The fp32 spacing at magnitude |x| (x in [2^e, 2^(e+1)) -> 2^(e-23)); the smallest normal spacing at 0."""
    x = abs(float(x))
    if not math.isfinite(x) or x == 0.0:
        return math.ldexp(1.0, -149)
    return math.ldexp(1.0, math.frexp(x)[1] - 24)


def make(M, C, seed):
    """dz [M, C] bf16 = bf16(0.1 N(0,1) + 0.05), noise [M] fp32 = N(0,1) + 1.0, generated row-chunked from one seed."""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    dz = torch.empty(M, C, device=dev, dtype=torch.bfloat16)
    for r0 in range(0, M, CHUNK):
        r1 = min(M, r0 + CHUNK)
        dz[r0:r1] = (torch.randn(r1 - r0, C, generator=g, device=dev) * 0.1 + 0.05).to(torch.bfloat16)
    noise = (torch.randn(M, generator=g, device=dev) + 1.0).contiguous()
    return dz, noise


def oracle(dz, noise):
    """(db, ds) in fp64: dz widened to fp64, summed over M in row chunks (each chunk's sum is an fp64 reduction of
    exactly representable bf16 values; the products noise * dz are exact in fp64)."""
    M, C = dz.shape
    db = torch.zeros(C, device=dev, dtype=torch.float64)
    ds = torch.zeros(C, device=dev, dtype=torch.float64)
    for r0 in range(0, M, CHUNK):
        r1 = min(M, r0 + CHUNK)
        z = dz[r0:r1].double()
        db += z.sum(0)
        ds += (z * noise[r0:r1].double()[:, None]).sum(0)
    return db, ds


def accuracy(tag, got, ref):
    r = rel(got, ref)
    gate(f"A.{tag}.rel", within(r, 1e-6), f"relL2 vs fp64 {r:.2e} (<= 1e-6)")
    e = max_abs(got, ref)
    u = ulp_at(float(ref.abs().max()))
    gate(f"A.{tag}.ulp", within(e, 8.0 * u),
         f"max|err| {e:.2e} = {e / u:.2f} ulp of max|ref| {float(ref.abs().max()):.4g} (<= 8 ulp = {8 * u:.2e})")


# ---------------------------------------------------------------------------------------------- A / D / E: one cell
OTHER = {}      # the "different shape" run between two calls of a cell (never the cell itself)


def run_cell(M, C, seed):
    tag = f"M{M}.C{C}"
    dz, noise = make(M, C, seed)
    both = DR.reduce_dbds(dz, noise)
    db = DR.reduce_db(dz)
    torch.cuda.synchronize()
    gate(f"E.{tag}.shapes",
         tuple(both.shape) == (2, C) and both.dtype is torch.float32 and both.device == dev
         and tuple(db.shape) == (C,) and db.dtype is torch.float32 and db.device == dev and finite(both, db),
         f"reduce_dbds {tuple(both.shape)} {both.dtype} {both.device}, reduce_db {tuple(db.shape)} {db.dtype} {db.device}")
    ref_db, ref_ds = oracle(dz, noise)
    accuracy(f"{tag}.db", both[0], ref_db)
    accuracy(f"{tag}.ds", both[1], ref_ds)
    gate(f"E.{tag}.db_is_dbds0", bw(db, both[0]) == 0, f"{bw(db, both[0])} differing words (reduce_db == reduce_dbds[0] bitwise expected)")
    both2 = DR.reduce_dbds(dz, noise); db2 = DR.reduce_db(dz)
    gate(f"D.{tag}.replay", bw(both, both2) == 0 and bw(db, db2) == 0, "second call bitwise the first")
    odz, onoise = OTHER["b" if (M, C) == OTHER["a_shape"] else "a"]
    DR.reduce_dbds(odz, onoise); DR.reduce_db(odz)          # a different shape in between
    both3 = DR.reduce_dbds(dz, noise); db3 = DR.reduce_db(dz)
    gate(f"D.{tag}.after_other_shape", bw(both, both3) == 0 and bw(db, db3) == 0,
         f"a call after {tuple(odz.shape)} bitwise the first")
    del dz, noise, both, both2, both3, db, db2, db3, ref_db, ref_ds
    torch.cuda.synchronize()


OTHER["a_shape"] = (1000, 128)
OTHER["a"] = make(1000, 128, seed=11)
OTHER["b"] = make(7, 36, seed=12)
t0 = time.time()
for i, (M, C) in enumerate(CELLS):
    run_cell(M, C, seed=1000 + 7919 * M + C)
print(f"[dbds] {len(CELLS)} cells in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------- R: rejections
class Spy:
    """Replaces ext.<name> for the duration and counts the calls that reach the extension's entry (reduce_db /
    reduce_dbds look the attribute up per call, so a call refused in Python never increments it)."""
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
    ``expect_calls`` calls (0 = refused in Python before the extension, 1 = refused by the binding)."""
    with Spy(entry) as sp:
        ex = raises(fn)
    msg = str(ex) if ex is not None else "no exception"
    gate(f"R.{name}.raises", isinstance(ex, exc_type) and all(w in msg for w in words),
         f"{type(ex).__name__ if ex is not None else 'nothing raised'}: {msg[:160]!r} (expected {exc_type.__name__} naming {words})")
    gate(f"R.{name}.ext_calls", sp.calls == expect_calls,
         f"ext.{entry} reached {sp.calls} times ({expect_calls} expected: {'refused in Python' if expect_calls == 0 else 'refused by the binding'})")


ORIG_DBDS, ORIG_DB = EXT.reduce_dbds, EXT.reduce_db
M0, C0 = 4096, 1024
dz, noise = make(M0, C0, seed=77)
ref_both = DR.reduce_dbds(dz, noise); ref_db = DR.reduce_db(dz)
torch.cuda.synchronize()
other_dev = torch.device("cuda", 1) if torch.cuda.device_count() >= 2 else torch.device("cpu")
G.route("other_device", str(other_dev))
dz3070 = torch.cat([dz, dz, dz], 1)[:, :3070].contiguous()                       # [M0, 3070]: C % 4 == 2
dz3 = dz[:, :3].contiguous()
dzT = torch.randn(C0, M0, device=dev).to(torch.bfloat16).t()                     # [M0, C0], strides (1, M0)
noise_nc = torch.stack([noise, noise], 1)[:, 0]                                   # [M0], stride 2
big = torch.empty(M0 * C0 + 2, device=dev, dtype=torch.bfloat16)
dz_mis = big[2:].view(M0, C0); dz_mis.copy_(dz)                                  # contiguous, storage offset 4 bytes
gate("R.fixtures", tuple(dz3070.shape) == (M0, 3070) and dz3070.is_contiguous() and tuple(dzT.shape) == (M0, C0)
     and not dzT.is_contiguous() and not noise_nc.is_contiguous() and dz_mis.is_contiguous()
     and (dz_mis.data_ptr() & 7) == 4 and (dz.data_ptr() & 7) == 0,
     f"dz3070 {tuple(dz3070.shape)}, dzT strides {tuple(dzT.stride())}, noise_nc stride {tuple(noise_nc.stride())}, "
     f"dz_mis offset mod 8 = {dz_mis.data_ptr() & 7}")

# Python refusals (the extension is never reached): dz rules
rejected("python.c3070.dbds", lambda: DR.reduce_dbds(dz3070, noise), "reduce_dbds", 0, RuntimeError, "dz", "C % 4", "3070")
rejected("python.c3070.db", lambda: DR.reduce_db(dz3070), "reduce_db", 0, RuntimeError, "dz", "C % 4", "3070")
rejected("python.c3.dbds", lambda: DR.reduce_dbds(dz3, noise), "reduce_dbds", 0, RuntimeError, "dz", "C % 4", "3")
rejected("python.c3.db", lambda: DR.reduce_db(dz3), "reduce_db", 0, RuntimeError, "dz", "C % 4", "3")
rejected("python.fp16.dbds", lambda: DR.reduce_dbds(dz.half(), noise), "reduce_dbds", 0, RuntimeError, "dz", "bf16", "float16")
rejected("python.fp16.db", lambda: DR.reduce_db(dz.half()), "reduce_db", 0, RuntimeError, "dz", "bf16", "float16")
rejected("python.fp32.dbds", lambda: DR.reduce_dbds(dz.float(), noise), "reduce_dbds", 0, RuntimeError, "dz", "bf16", "float32")
rejected("python.fp32.db", lambda: DR.reduce_db(dz.float()), "reduce_db", 0, RuntimeError, "dz", "bf16", "float32")
rejected("python.noncontig.dbds", lambda: DR.reduce_dbds(dzT, noise), "reduce_dbds", 0, RuntimeError, "dz", "contiguous")
rejected("python.noncontig.db", lambda: DR.reduce_db(dzT), "reduce_db", 0, RuntimeError, "dz", "contiguous")
rejected("python.3d.dbds", lambda: DR.reduce_dbds(dz.view(M0, 32, 32), noise), "reduce_dbds", 0, RuntimeError, "dz", "2-D")
rejected("python.3d.db", lambda: DR.reduce_db(dz.view(M0, 32, 32)), "reduce_db", 0, RuntimeError, "dz", "2-D")
rejected("python.m0.dbds", lambda: DR.reduce_dbds(dz[:0], noise[:0]), "reduce_dbds", 0, RuntimeError, "dz", "M > 0")
rejected("python.m0.db", lambda: DR.reduce_db(dz[:0]), "reduce_db", 0, RuntimeError, "dz", "M > 0")
rejected("python.cpu.dbds", lambda: DR.reduce_dbds(dz.cpu(), noise), "reduce_dbds", 0, RuntimeError, "dz", "CUDA")
rejected("python.cpu.db", lambda: DR.reduce_db(dz.cpu()), "reduce_db", 0, RuntimeError, "dz", "CUDA")
rejected("python.not_a_tensor.db", lambda: DR.reduce_db([[1.0, 2.0, 3.0, 4.0]]), "reduce_db", 0, RuntimeError, "dz", "tensor")
# Python refusals: noise rules
rejected("python.noise_short", lambda: DR.reduce_dbds(dz, noise[:-1]), "reduce_dbds", 0, RuntimeError, "noise", str(M0), str(M0 - 1))
rejected("python.noise_long", lambda: DR.reduce_dbds(dz, torch.cat([noise, noise[:1]])), "reduce_dbds", 0, RuntimeError, "noise", str(M0), str(M0 + 1))
rejected("python.noise_fp64", lambda: DR.reduce_dbds(dz, noise.double()), "reduce_dbds", 0, RuntimeError, "noise", "fp32", "float64")
rejected("python.noise_bf16", lambda: DR.reduce_dbds(dz, noise.to(torch.bfloat16)), "reduce_dbds", 0, RuntimeError, "noise", "fp32")
rejected("python.noise_2d", lambda: DR.reduce_dbds(dz, noise.view(M0, 1)), "reduce_dbds", 0, RuntimeError, "noise", "1-D")
rejected("python.noise_noncontig", lambda: DR.reduce_dbds(dz, noise_nc), "reduce_dbds", 0, RuntimeError, "noise", "contiguous")
rejected("python.noise_other_device", lambda: DR.reduce_dbds(dz, noise.to(other_dev)), "reduce_dbds", 0, RuntimeError, "noise", "device")
rejected("python.noise_not_a_tensor", lambda: DR.reduce_dbds(dz, None), "reduce_dbds", 0, RuntimeError, "noise", "tensor")
# the binding's alignment rule (not a Python rule): reached once, refused there, nothing launched
rejected("binding.misaligned.dbds", lambda: DR.reduce_dbds(dz_mis, noise), "reduce_dbds", 1, RuntimeError, "dz", "aligned")
rejected("binding.misaligned.db", lambda: DR.reduce_db(dz_mis), "reduce_db", 1, RuntimeError, "dz", "aligned")


def binding_rejects(name, fn, *words):
    """The binding's own TORCH_CHECKs, called directly on the extension (the last line of defense)."""
    ex = raises(fn)
    msg = str(ex) if ex is not None else "no exception"
    gate(f"R.binding.{name}", isinstance(ex, RuntimeError) and all(w in msg for w in words),
         f"{type(ex).__name__ if ex is not None else 'nothing raised'}: {msg[:160]!r} (expected RuntimeError naming {words})")


binding_rejects("c3070.dbds", lambda: EXT.reduce_dbds(dz3070, noise), "dz", "C % 4", "3070")
binding_rejects("c3070.db", lambda: EXT.reduce_db(dz3070), "dz", "C % 4", "3070")
binding_rejects("fp16", lambda: EXT.reduce_dbds(dz.half(), noise), "dz", "bf16")
binding_rejects("fp32.db", lambda: EXT.reduce_db(dz.float()), "dz", "bf16")
binding_rejects("noncontig", lambda: EXT.reduce_dbds(dzT, noise), "dz", "contiguous")
binding_rejects("3d", lambda: EXT.reduce_dbds(dz.view(M0, 32, 32), noise), "dz", "2-D")
binding_rejects("m0", lambda: EXT.reduce_db(dz[:0]), "dz", "M > 0")
binding_rejects("cpu", lambda: EXT.reduce_db(dz.cpu()), "dz", "CUDA")
binding_rejects("noise_short", lambda: EXT.reduce_dbds(dz, noise[:-1]), "noise", str(M0 - 1))
binding_rejects("noise_fp64", lambda: EXT.reduce_dbds(dz, noise.double()), "noise", "fp32")
binding_rejects("noise_2d", lambda: EXT.reduce_dbds(dz, noise.view(M0, 1)), "noise", "1-D")
binding_rejects("noise_noncontig", lambda: EXT.reduce_dbds(dz, noise_nc), "noise", "contiguous")
binding_rejects("noise_other_device", lambda: EXT.reduce_dbds(dz, noise.to(other_dev)), "noise", "device")

gate("R.spies_restored", EXT.reduce_dbds is ORIG_DBDS and EXT.reduce_db is ORIG_DB, "ext.reduce_dbds / ext.reduce_db restored")
again_both = DR.reduce_dbds(dz, noise); again_db = DR.reduce_db(dz)
torch.cuda.synchronize()
gate("R.valid_after_rejections", bw(again_both, ref_both) == 0 and bw(again_db, ref_db) == 0,
     "a valid call after the rejections is bitwise the one before")


# ---------------------------------------------------------------------------------------------- S: surface
public = sorted(n for n in dir(EXT) if not n.startswith("_"))
gate("S.exports", public == ["reduce_db", "reduce_dbds"], f"extension exports {public} (exactly reduce_db, reduce_dbds expected)")
ALL_CCS = {(8, 0): "80", (8, 6): "86", (8, 9): "89", (9, 0): "90", (10, 0): "100", (12, 0): "120"}
gate("S.arch_table", dict(DR._ARCH_FOR) == ALL_CCS and all(DR._arch_for(c) == a for c, a in ALL_CCS.items()),
     f"_ARCH_FOR {DR._ARCH_FOR}")
for cap in [(10, 3), (9, 1), (12, 1), (8, 7), (7, 5)]:
    ex = raises(lambda: DR._arch_for(cap))
    gate(f"S.arch_for.{cap[0]}.{cap[1]}", isinstance(ex, RuntimeError) and f"{cap[0]}.{cap[1]}" in str(ex),
         f"nothing raised: {ex!r}" if not isinstance(ex, Exception) else str(ex)[:80])
gate("S.warm_keyed", DR._ext(dev) is EXT and DR._ext() is EXT and DR._ext(dev.index) is EXT
     and DR._EXT.get(DR._arch_for(torch.cuda.get_device_capability(dev))) is EXT,
     "warm(dev) / _ext(dev) / _ext() / _ext(index) return the one extension keyed by the device's arch")
import inspect                                              # noqa: E402
src = inspect.getsource(DR)
gate("S.no_env_reads", "os.environ" not in src and "research_env" not in src and "getenv" not in src and ".sum(" not in src,
     "the module reads no environment variable and has no torch.sum route")
knobs = {"R3GAN2_DBDS_SWEEP": "0", "R3GAN2_DBDS_VEC": "16", "R3GAN2_DBDS_T2": "1", "R3GAN2_KERNEL_RESEARCH": "1"}
saved = {k: os.environ.get(k) for k in knobs}
try:
    os.environ.update(knobs)
    k_both = DR.reduce_dbds(dz, noise); k_db = DR.reduce_db(dz)
    torch.cuda.synchronize()
finally:
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
gate("S.retired_knobs_inert", bw(k_both, ref_both) == 0 and bw(k_db, ref_db) == 0,
     f"{sorted(knobs)} set: results bitwise the unset run")


# ---------------------------------------------------------------------------------------------- timing (informational)
def timeit(fn, it=20):
    fn(); torch.cuda.synchronize(); ts = []
    for _ in range(it):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) * 1e3)
    ts.sort(); return ts[len(ts) // 2]


for M, C in PRODUCTION:
    pdz, pnoise = make(M, C, seed=5)
    t_both = timeit(lambda: DR.reduce_dbds(pdz, pnoise)); t_db = timeit(lambda: DR.reduce_db(pdz))
    gb = M * C * 2 / 1e9
    print(f"[dbds] timing M={M} C={C}: reduce_dbds {t_both:.0f} us ({gb / (t_both * 1e-6) / 1e3:.2f} TB/s) | "
          f"reduce_db {t_db:.0f} us ({gb / (t_db * 1e-6) / 1e3:.2f} TB/s)", flush=True)
    del pdz, pnoise
torch.cuda.synchronize()

sys.exit(G.finish())
