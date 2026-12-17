#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The strict contract of R3GAN2.kernels.api (every architecture of contract.ARCHS): every unsupported
request raises UnsupportedOperation BEFORE any kernel launches (and before any copy of the caller's operand), a
forced kernel failure propagates without a substitute computation, and a supported request -- declared at preflight
or not -- runs exactly its designated kernels.  Launch spies sit at the computational boundary: the handles of the
device's Readiness (api.ready(dev): gemm_fwd.l1 / l1n / l3, gemm_bwd.dx, gconv.gconv32_act / gconv32_dgrad_slope
[/ gconv32_dgrad_slope_stats] / gconv32_conv_slope, wgrad.gconv_wgrad), the operand pack (ops.blockops.pack_fwd /
pack_bwd) and the torch convolutions / GEMMs a fallback would use (F.conv2d, F.conv_transpose2d, torch.nn.grad,
torch.mm / addmm / bmm).  ARCHITECTURE-AGNOSTIC: the arch is contract.arch_of(the device's capability); nothing here
names a package, a capability or a device; the routes record arch / device / hardware_verified.  Model-free
(tests/ffn_fixture; the application's model modules blocked).  The mutation harness targets this battery with
m11_descriptor_bypass (an undeclared out-of-rule descriptor must raise with ZERO launches) and
m14_copy_before_validation (an NCHW x must be refused with ZERO launches and ZERO copies).
Sections (every gate is straight-line: the executed-check count is the static PLAN below, printed by --plan without
a GPU and asserted by the last gate):
  readiness   no preflight -> every entry raises UnsupportedOperation naming preflight; a preflight over an
              out-of-rule descriptor raises and leaves the device NOT ready; the preflight over the declared
              descriptors returns the Readiness (specs, arch, cc, device, handles); api.ready(dev) is that object;
              kernel_readiness reports ready / cc / arch / training / hardware_verified; the spies' positive control
  reject      an NCHW x / cotangent is refused with zero launches and zero copies (x untouched, no substitute);
              every undeclared out-of-rule descriptor (hidden 1000, cin 1540, res 12 / 24, odd batch at 8x8, batch 0,
              alpha 0.3, act_gain 0, groups 48), every operand / boundary / dtype / shape / device mismatch, every
              malformed cache and every effective-weight / head / resampler misuse raises with zero launches;
              a VALID UNDECLARED descriptor (1024 -> 2048, 64 groups, r16 N4; 384 -> 1152, 36 groups, r8 N2) RUNS
              its designated kernels, matches the fp64 oracle (dominance over native bf16) and trains; the block
              entries refuse the evaluation readiness; a cache from an earlier readiness is refused after a new
              preflight ('another readiness'); a fresh forward_with_cache / explicit_vjp pair works again
  precision   torch.backends.cuda.matmul.allow_tf32 = True makes every entry (and preflight) raise 'precision
              policy' with zero launches; a reduced-precision reduction flag likewise; restoring the policy makes
              them work again
  inject      a handle replaced by a raiser (gconv32_act, gconv_wgrad, gconv32_dgrad_slope, l1, l1n, l3, dx,
              gconv32_conv_slope, pack_fwd, pack_fwd on a frozen block) -> the call raises THAT error and no torch
              conv substitute ran
  higher-order a create_graph traversal of ffn_forward's backward (wrt a weight, wrt x) raises mentioning
              create_graph; the explicit VJP's backward is differentiable once and refuses a second traversal
  positive    the designated kernels and only them run for a normal / fp32_in / fp32_out block: exact counts per
              kernel for the forward, the backward, forward_with_cache + explicit_vjp and the VJP's backward; the
              extra dx with x / v requiring grad; the shared-op entries (effective weights, the pointwise head GEMM,
              the ratio-1 resampler)
Exit 0 iff every gate passes (structured result through tests/_gates.py).
Usage (repo root):  python R3GAN2/kernels/tests/test_contract_api.py [--plan]
"""
import os, sys
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
_ARGS = sys.argv[1:] if __name__ == "__main__" else []
PLAN_ONLY = "--plan" in _ARGS

from dataclasses import replace                          # noqa: E402
from types import SimpleNamespace                        # noqa: E402

CIN, HID = 1536, 3072
N = 8
ABS_CEIL, GRAD_CEIL = 1e-2, 6e-2      # the "valid undeclared" cells vs the fp64 oracle (forward / gradients)


# ================================================================================================= the static plan
def reject_cases(E: SimpleNamespace) -> list:
    """The table of (name, thunk, needle) rejections; every thunk is LAZY (it reads the environment ``E`` only when
    called), so the table is built without a GPU for --plan.  Each case is one gate: the thunk raises
    UnsupportedOperation whose message contains ``needle`` and the launch spies count zero kernels and zero
    substitutes."""
    import torch
    from ffn_fixture import slope_tensor
    from R3GAN2.kernels import api as K
    from ffn_fixture import cl as _cl, make_params, make_gains
    bf16, fp32, fp16 = torch.bfloat16, torch.float32, torch.float16

    def cl(n, c, h, w, seed=0, dtype=bf16):
        return _cl(n, c, h, w, seed=seed, device=E.dev, dtype=dtype)

    def randn(*shape):
        return torch.randn(*shape, device=E.dev)
    cases = [
        # --- undeclared descriptors outside the rules (derived from x and the parameters; checked at the call)
        ("undeclared out-of-rule: hidden 1000 (hidden % 128 != 0, 1000 / 32 groups invalid)",
         lambda: K.ffn_forward(E.xA, make_params(CIN, 1000, groups=31, device=E.dev, seed=90), E.igA, E.rgA), "multiple of 128"),
        ("undeclared out-of-rule: cin 1540 (cin % 8 != 0)",
         lambda: K.ffn_forward(cl(N, 1540, 16, 16, seed=91), make_params(1540, HID, device=E.dev, seed=91),
                               *make_gains(1540, E.dev, 91)), "multiple of 8"),
        ("undeclared out-of-rule: resolution 12", lambda: K.ffn_forward(cl(N, CIN, 12, 12, seed=92), E.pA, E.igA, E.rgA), "resolution 12"),
        ("undeclared out-of-rule: resolution 24 (not a multiple of 16)", lambda: K.ffn_forward(cl(N, CIN, 24, 24, seed=93), E.pA, E.igA, E.rgA), "resolution 24"),
        ("undeclared out-of-rule: odd batch at 8x8 (N=3)",
         lambda: K.ffn_forward(cl(3, CIN, 8, 8, seed=94, dtype=fp32), E.pC, E.igA, E.rgA), "even batch"),
        ("undeclared out-of-rule: batch 0", lambda: K.ffn_forward(cl(0, CIN, 16, 16, seed=95), E.pA, E.igA, E.rgA), "batch must be >= 1"),
        ("undeclared out-of-rule: alpha 0.3", lambda: K.ffn_forward(E.xA, replace(E.pA, alpha=0.3), E.igA, E.rgA), "slope"),
        ("undeclared out-of-rule: act_gain 0", lambda: K.ffn_forward(E.xA, replace(E.pA, act_gain=0.0), E.igA, E.rgA), "act_gain"),
        ("undeclared out-of-rule: groups 48 (not 32 channels per group)", lambda: K.ffn_forward(E.xA, replace(E.pA, groups=48), E.igA, E.rgA), "32 channels per group"),
        # --- an explicit descriptor that disagrees with the call
        ("explicit descriptor of another batch (spec N=4, x N=8)", lambda: K.ffn_forward(E.xA, E.pA, E.igA, E.rgA, E.pA.spec(4, 16)), "batch policy"),
        ("explicit descriptor of another resolution (spec r8, x r16)", lambda: K.ffn_forward(E.xA, E.pA, E.igA, E.rgA, E.pA.spec(N, 8)), "resolution"),
        ("explicit descriptor that is not an FFNSpec", lambda: K.ffn_forward(E.xA, E.pA, E.igA, E.rgA, "spec"), "FFNSpec"),
        ("params that are not an FFNParams", lambda: K.ffn_forward(E.xA, (E.pA.W1, E.pA.W2, E.pA.W3), E.igA, E.rgA), "FFNParams"),
        # --- boundary / dtype / layout / shape / device of x
        ("boundary / dtype: fp32 x on a normal block", lambda: K.ffn_forward(E.xA.float(), E.pA, E.igA, E.rgA), "boundary"),
        ("boundary / dtype: bf16 x on the fp32_in block", lambda: K.ffn_forward(E.xC.to(bf16), E.pC, E.igA, E.rgA), "boundary"),
        ("boundary / dtype: fp16 x", lambda: K.ffn_forward(E.xA.to(fp16), E.pA, E.igA, E.rgA), "boundary"),
        ("x 3-D", lambda: K.ffn_forward(E.xA[0], E.pA, E.igA, E.rgA), "4-D"),
        ("non-square x (16x8)", lambda: K.ffn_forward(cl(N, CIN, 16, 8, seed=96), E.pA, E.igA, E.rgA), "square"),
        ("non-square x with an explicit descriptor", lambda: K.ffn_forward(cl(N, CIN, 16, 8, seed=96), E.pA, E.igA, E.rgA, E.specA), "descriptor"),
        ("x with the wrong channel count (1024)", lambda: K.ffn_forward(cl(N, 1024, 16, 16, seed=97), E.pA, E.igA, E.rgA), "descriptor"),
        ("x on the CPU", lambda: K.ffn_forward(E.xA.cpu(), E.pA, E.igA, E.rgA), "CUDA"),
        # --- the raw weights
        ("W1 with the wrong column count (Cin + 3)", lambda: K.ffn_forward(E.xA, replace(E.pA, W1=randn(HID, CIN + 3, 1, 1)), E.igA, E.rgA), "W1 must have"),
        ("W2 of another geometry (64 channels per group)", lambda: K.ffn_forward(E.xA, replace(E.pA, W2=randn(HID, 64, 3, 3)), E.igA, E.rgA), "W2 must have"),
        ("W2 5x5", lambda: K.ffn_forward(E.xA, replace(E.pA, W2=randn(HID, 32, 5, 5)), E.igA, E.rgA), "W2 must have"),
        ("W3 of another width (2048)", lambda: K.ffn_forward(E.xA, replace(E.pA, W3=randn(CIN, 2048, 1, 1)), E.igA, E.rgA), "W3 must have"),
        ("W2 bf16 raw weight", lambda: K.ffn_forward(E.xA, replace(E.pA, W2=E.pA.W2.detach().to(bf16)), E.igA, E.rgA), "fp32"),
        ("W1 fp16 raw weight", lambda: K.ffn_forward(E.xA, replace(E.pA, W1=E.pA.W1.detach().to(fp16)), E.igA, E.rgA), "fp32"),
        ("W1 on the CPU", lambda: K.ffn_forward(E.xA, replace(E.pA, W1=E.pA.W1.detach().cpu()), E.igA, E.rgA), "CUDA"),
        # --- the gains
        ("input_gain bf16", lambda: K.ffn_forward(E.xA, E.pA, E.igA.to(bf16), E.rgA), "fp32"),
        ("strided input_gain", lambda: K.ffn_forward(E.xA, E.pA, torch.ones(2*CIN, device=E.dev)[::2], E.rgA), "contiguous"),
        ("residual_gain of length cin + 1", lambda: K.ffn_forward(E.xA, E.pA, E.igA, torch.ones(CIN + 1, device=E.dev)), "channel values or one scalar"),
        ("gains on the CPU", lambda: K.ffn_forward(E.xA, E.pA, E.igA.cpu(), E.rgA.cpu()), "device"),
        # --- forward_with_cache: the same validation
        ("forward_with_cache: undeclared out-of-rule (resolution 12)", lambda: K.ffn_forward_with_cache(cl(N, CIN, 12, 12, seed=92), E.pA, E.igA, E.rgA), "resolution 12"),
        ("forward_with_cache: fp16 x", lambda: K.ffn_forward_with_cache(E.xA.to(fp16), E.pA, E.igA, E.rgA), "boundary"),
        ("forward_with_cache: x on the CPU", lambda: K.ffn_forward_with_cache(E.xA.cpu(), E.pA, E.igA, E.rgA), "CUDA"),
        # --- the explicit VJP's cache and cotangent
        ("explicit_vjp: a dict is not an FFNCache", lambda: K.ffn_explicit_vjp(E.vA, {"y1": E.cacheA.y1}), "did not come from"),
        ("explicit_vjp: cache boundary disagrees with its params",
         lambda: K.ffn_explicit_vjp(E.vA, replace(E.cacheA, params=replace(E.pA, boundary="fp32_out"))), "disagree"),
        ("explicit_vjp: cotangent dtype (fp32 v on a normal block)", lambda: K.ffn_explicit_vjp(E.vA.float(), E.cacheA), "boundary"),
        ("explicit_vjp: cotangent dtype (bf16 v on the fp32_out block)", lambda: K.ffn_explicit_vjp(E.vB.to(bf16), E.cacheB), "boundary"),
        ("explicit_vjp: cotangent of another resolution", lambda: K.ffn_explicit_vjp(cl(N, CIN, 8, 8, seed=98), E.cacheA), "descriptor"),
        ("explicit_vjp: cotangent of another batch", lambda: K.ffn_explicit_vjp(cl(4, CIN, 16, 16, seed=98), E.cacheA), "descriptor"),
        ("explicit_vjp: cotangent on the CPU", lambda: K.ffn_explicit_vjp(E.vA.cpu(), E.cacheA), "CUDA"),
        ("explicit_vjp: cached activations of another shape",
         lambda: K.ffn_explicit_vjp(E.vA, replace(E.cacheA, y1=slope_tensor(E.cacheA.y1).flatten()[:8])), "cache"),
        ("explicit_vjp: cached activation fp32",
         lambda: K.ffn_explicit_vjp(E.vA, replace(E.cacheA, y2=slope_tensor(E.cacheA.y2).float())), "cache"),
        ("explicit_vjp: cache without a readiness", lambda: K.ffn_explicit_vjp(E.vA, replace(E.cacheA, ready=None)), "readiness"),
        # --- effective weights
        ("effective_weight: a tensor scale", lambda: K.effective_weight(E.W, centered=True, scale=torch.ones(64, 1, 1, 1, device=E.dev)), "scalar"),
        ("effective_weight: a bf16 raw weight", lambda: K.effective_weight(E.W.to(bf16), centered=True, scale=1.0), "fp32"),
        ("effective_weight: an fp16 raw weight", lambda: K.effective_weight(E.W.to(fp16), centered=True, scale=1.0), "fp32"),
        ("effective_weight: a CPU raw weight", lambda: K.effective_weight(E.W.cpu(), centered=True, scale=1.0), "CUDA"),
        ("effective_weight: a 1-D raw weight", lambda: K.effective_weight(E.W.reshape(-1), centered=True, scale=1.0), "2-D"),
        ("effective_weight: a NaN scale", lambda: K.effective_weight(E.W, centered=True, scale=float("nan")), "finite"),
        ("effective_weight: fp16 output", lambda: K.effective_weight(E.W, centered=True, scale=1.0, dtype=fp16), "fp32 or bf16"),
        ("pointwise_effective: a 2-D raw weight", lambda: K.pointwise_effective(E.W[:, :, 0, 0], centered=True), "raw weight"),
        ("pointwise_effective: a tensor gain", lambda: K.pointwise_effective(E.W, centered=True, gain=torch.ones(1, device=E.dev)), "scalar"),
        ("normalize_weight_: a bf16 weight", lambda: K.normalize_weight_(E.W.to(bf16), centered=True), "fp32"),
        ("normalize_weight_: a CPU weight", lambda: K.normalize_weight_(E.W.cpu(), centered=True), "CUDA"),
        # --- head convolutions / resamplers outside their rules
        ("conv2d: a padded 3x3 head convolution has no GEMM route",
         lambda: K.conv2d(randn(2, 16, 8, 8), randn(32, 16, 3, 3), padding=1), "no head GEMM route"),
        ("conv2d: x on the CPU", lambda: K.conv2d(torch.randn(2, 16, 4, 4), torch.randn(32, 16, 1, 1)), "CUDA"),
        ("conv_transpose2d: v on the CPU", lambda: K.conv_transpose2d(torch.randn(2, 32, 4, 4), torch.randn(32, 16, 1, 1)), "CUDA"),
        ("resample: channel ratio 3", lambda: K.resample(cl(2, 128, 8, 8, seed=99), E.filt4, None, 3, True), "channel ratio"),
        ("resample: x on the CPU", lambda: K.resample(torch.randn(2, 128, 8, 8), E.filt4, None, 1, True), "CUDA"),
        ("resample_explicit_vjp: v on the CPU", lambda: K.resample_explicit_vjp(torch.randn(2, 128, 16, 16), E.filt4, (2, 128, 8, 8), None, 1, True), "CUDA"),
    ]
    return cases


N_REJECT_TABLE = len(reject_cases(SimpleNamespace())) if PLAN_ONLY else None
PLAN = dict(readiness=18, nchw=3, reject=None, accept=6, readiness_change=4, precision=13, inject=10, higher_order=5,
            positive=20, plan=1)


def plan_total(n_reject: int) -> int:
    d = dict(PLAN, reject=int(n_reject))
    return sum(d.values())


if PLAN_ONLY:
    d = dict(PLAN, reject=N_REJECT_TABLE)
    print("[CONTRACT plan] " + ", ".join(f"{k} {v}" for k, v in d.items()) + f", total {plan_total(N_REJECT_TABLE)}")
    sys.exit(0)

# ================================================================================================= the battery
from pytest_model_independence import install_blocker   # noqa: E402
install_blocker()
import torch                                             # noqa: E402
import torch.nn.functional as F                          # noqa: E402
from _gates import Gates, finite                         # noqa: E402
from ffn_fixture import (make_params, make_gains, cl as _cl, rel_l2 as rel, frozen, zero_grads, grads_of,   # noqa: E402
                         ReferenceBlock, NoiseCapture, cell_of, configure_cells, cache_key, set_precision_policy,
                         lowpass_filter)
from ffn_fixture import capture_activations, assert_cache_signs
from R3GAN2.kernels import api as K                       # noqa: E402
from R3GAN2.kernels import contract as C                  # noqa: E402
from R3GAN2.kernels.ops import blockops as BO             # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation as U   # noqa: E402

dev = torch.device("cuda", torch.cuda.current_device())
CC = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
ARCH = C.arch_of(CC)
GATES = Gates("test_contract_api", tag="CONTRACT", verbose=True)
gate = GATES.gate
set_precision_policy()                                   # the process policy (contract.check_precision) before anything


def cl(n, c, h, w, seed=0, dtype=torch.bfloat16):
    return _cl(n, c, h, w, seed=seed, device=dev, dtype=dtype)


def RD() -> K.Readiness:
    """The CURRENT readiness of the device (a preflight replaces it, and with it the handles the spies wrap)."""
    return K.ready(dev)


class Spy:
    """Counts calls of the named attributes of objects / modules (wrapped and restored); ``key`` names the counter."""
    def __init__(self, *targets):
        self.targets = targets            # (obj, attr, key)
        self.counts = {}
        self._saved = []

    def __enter__(self):
        for obj, name, key in self.targets:
            orig = getattr(obj, name)
            self.counts[key] = 0

            def wrapped(*a, _o=orig, _k=key, **kw):
                self.counts[_k] += 1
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

    def dgrad(self):
        """gconv32_dgrad_slope + gconv32_dgrad_slope_stats (the architecture's dgrad-slope launch, either form)."""
        return self.counts.get("gconv.dgrad_slope", 0) + self.counts.get("gconv.dgrad_slope_stats", 0)


def kernel_spies():
    """The launch spies on the CURRENT readiness' handles and the operand pack."""
    r = RD()
    targets = [(r.gemm_fwd, "l1", "gemm_fwd.l1"), (r.gemm_fwd, "l1n", "gemm_fwd.l1n"), (r.gemm_fwd, "l3", "gemm_fwd.l3"),
               (r.gemm_bwd, "dx", "gemm_bwd.dx"), (r.gconv, "gconv32_act", "gconv.act"),
               (r.gconv, "gconv32_dgrad_slope", "gconv.dgrad_slope"), (r.gconv, "gconv32_conv_slope", "gconv.conv_slope"),
               (r.wgrad, "gconv_wgrad", "wgrad.gconv_wgrad"), (BO, "pack_fwd", "blockops.pack_fwd"), (BO, "pack_bwd", "blockops.pack_bwd")]
    if r.dgrad_stats and callable(getattr(r.gconv, "gconv32_dgrad_slope_stats", None)):
        targets.append((r.gconv, "gconv32_dgrad_slope_stats", "gconv.dgrad_slope_stats"))
    return Spy(*targets)


def substitute_spies():
    import torch.nn.grad as G
    return Spy((F, "conv2d", "F.conv2d"), (F, "conv_transpose2d", "F.conv_transpose2d"), (G, "conv2d_weight", "grad.conv2d_weight"),
               (G, "conv2d_input", "grad.conv2d_input"), (torch, "mm", "torch.mm"), (torch, "addmm", "torch.addmm"), (torch, "bmm", "torch.bmm"))


def raises(fn, exc=U):
    """(raised, message)"""
    try:
        fn()
    except exc as ex:
        return True, str(ex)
    except Exception as ex:                                            # noqa: BLE001
        return False, f"raised {type(ex).__name__}: {ex}"
    return False, "did not raise"


def conv_substitutes(ss):
    return sum(v for k, v in ss.counts.items() if "conv" in k)


# ---------------------------------------------------------------------------------------------- setup (no kernel entry yet)
pA = make_params(CIN, HID, noise=True, device=dev, seed=1)                        # a G-style normal block
pB = make_params(CIN, HID, noise=False, device=dev, seed=2, boundary="fp32_out")  # the D-last block
pC = make_params(CIN, HID, noise=True, device=dev, seed=3, boundary="fp32_in")    # the G-first block
pD = make_params(CIN, HID, noise=False, device=dev, seed=4)                       # a no-noise normal block (l1 path)
xA = cl(N, CIN, 16, 16, seed=10); xB = cl(N, CIN, 8, 8, seed=11); xC = cl(N, CIN, 8, 8, seed=12, dtype=torch.float32)
xD = cl(N, CIN, 16, 16, seed=13)
igA, rgA = make_gains(CIN, dev, 1)
specA, specB, specC, specD = cell_of(xA, pA), cell_of(xB, pB), cell_of(xC, pC), cell_of(xD, pD)
cells = (specA, specB, specC, specD)
vA = cl(N, CIN, 16, 16, seed=20); vB = cl(N, CIN, 8, 8, seed=21, dtype=torch.float32)
W = torch.randn(64, 48, 1, 1, device=dev)
filt4 = lowpass_filter(dev)
E = SimpleNamespace(dev=dev, pA=pA, pB=pB, pC=pC, xA=xA, xB=xB, xC=xC, igA=igA, rgA=rgA, specA=specA, vA=vA, vB=vB, W=W,
                    filt4=filt4, cacheA=None, cacheB=None)

# ============================================================================================== readiness
def fake_cache():
    return K.FFNCache(params=pA, spec=specA, y1=xA, y2=xA, input_gain=igA, residual_gain=rgA, ready=None)


NOT_READY = [
    ("ffn_forward", lambda: K.ffn_forward(xA, pA, igA, rgA)),
    ("ffn_forward_with_cache", lambda: K.ffn_forward_with_cache(xA, pA, igA, rgA)),
    ("ffn_explicit_vjp", lambda: K.ffn_explicit_vjp(vA, fake_cache())),
    ("effective_weight", lambda: K.effective_weight(W, centered=True, scale=1.0)),
    ("pointwise_effective", lambda: K.pointwise_effective(W, centered=True)),
    ("normalize_weight_", lambda: K.normalize_weight_(W.clone(), centered=True)),
    ("conv2d", lambda: K.conv2d(torch.randn(2, 16, 4, 4, device=dev), torch.randn(32, 16, 1, 1, device=dev))),
    ("conv_transpose2d", lambda: K.conv_transpose2d(torch.randn(2, 32, 4, 4, device=dev), torch.randn(32, 16, 1, 1, device=dev))),
    ("resample", lambda: K.resample(cl(2, 128, 8, 8, seed=30), filt4, None, 1, True)),
    ("resample_explicit_vjp", lambda: K.resample_explicit_vjp(cl(2, 128, 16, 16, seed=31), filt4, (2, 128, 8, 8), None, 1, True)),
]                                                                                                   # 10 gates
assert len(NOT_READY) == 10
assert K.readiness(dev) is None, "this battery must start in a fresh process (no preflight yet)"
for name, fn in NOT_READY:
    ok, msg = raises(fn)
    gate(f"readiness: no preflight -> {name} raises UnsupportedOperation naming preflight", ok and "preflight" in msg, msg[:120])
gate("readiness: kernel_readiness before preflight reports ready False", K.kernel_readiness(dev).get("ready") is False, str(K.kernel_readiness(dev))[:100])
ok, msg = raises(lambda: K.ready(dev))
gate("readiness: api.ready(dev) raises before preflight; readiness(dev) is None", ok and K.readiness(dev) is None, msg[:100])
# a preflight over an out-of-rule descriptor raises and leaves the device NOT ready (no configure_cells: the fixture
# accumulates declarations and must never hold this one)
bad_spec = replace(specA, hidden=1000, groups=31)
with substitute_spies() as ss:
    ok, msg = raises(lambda: K.preflight(dev, (specA, bad_spec)))
ok2, _ = raises(lambda: K.ffn_forward(xA, pA, igA, rgA))
gate("readiness: preflight over an out-of-rule descriptor (hidden 1000) raises and leaves the device NOT ready",
     ok and "multiple of 128" in msg and K.readiness(dev) is None and ok2 and ss.total == 0, msg[:120])
R0 = configure_cells(*cells)
status = K.kernel_readiness(dev)
GATES.route("arch", ARCH); GATES.route("cc", CC); GATES.route("device", torch.cuda.get_device_name(dev))
GATES.route("hardware_verified", bool(status.get("hardware_verified"))); GATES.route("dgrad_stats", bool(R0.dgrad_stats))
print(f"[CONTRACT] {ARCH} cc {CC} {torch.cuda.get_device_name(dev)} hardware_verified={status.get('hardware_verified')} "
      f"dgrad_stats={R0.dgrad_stats} declared {len(R0.specs)}", flush=True)
gate("readiness: preflight over the declared descriptors returns a training Readiness holding them (arch / cc / device)",
     isinstance(R0, K.Readiness) and R0.training and all(s in R0.specs for s in cells) and R0.arch == ARCH and tuple(R0.cc) == CC
     and R0.device == dev, f"arch {R0.arch} cc {R0.cc} training {R0.training} specs {len(R0.specs)}")
gate("readiness: api.ready(dev) / api.readiness(dev) are that object", K.ready(dev) is R0 and K.readiness(dev) is R0, "")
gate("readiness: kernel_readiness reports ready / cc / arch / training / hardware_verified / the declared specs",
     status.get("ready") is True and tuple(status.get("cc", ())) == CC and status.get("arch") == ARCH and status.get("training") is True
     and status.get("hardware_verified") == (ARCH not in C.HARDWARE_UNVERIFIED) and len(status.get("specs", [])) == len(R0.specs),
     str({k: status[k] for k in ("ready", "cc", "arch", "training", "hardware_verified")}))
handles_ok = (all(callable(getattr(R0.gemm_fwd, m, None)) for m in ("l1", "l1n", "l3")) and callable(getattr(R0.gemm_bwd, "dx", None))
              and all(callable(getattr(R0.gconv, m, None)) for m in ("gconv32_act", "gconv32_dgrad_slope", "gconv32_conv_slope", "in_scope", "invalidate_caches"))
              and all(callable(getattr(R0.wgrad, m, None)) for m in ("gconv_wgrad", "wgrad_config"))
              and all(callable(getattr(R0.blockops, m, None)) for m in ("pack_fwd", "pack_bwd"))
              and all(callable(getattr(R0.resample, m, None)) for m in ("resample", "explicit_vjp"))
              and callable(R0.config_for) and callable(R0.tile_for) and R0.normweight is not None and R0.dbds is not None)
gate("readiness: the Readiness carries the four operation handles, the pack, the reductions, the effective weights and the resamplers",
     handles_ok, f"gemm_fwd {type(R0.gemm_fwd).__name__} gconv {getattr(R0.gconv, '__name__', '?')} wgrad {getattr(R0.wgrad, '__name__', '?')}")
# the spies' positive control: a declared forward registers on the handles the block launches through
with kernel_spies() as ks, substitute_spies() as ss:
    out0 = K.ffn_forward(xA, pA, igA, rgA)
    torch.cuda.synchronize()
c = ks.counts
gate("readiness: spy positive control (a declared forward registers pack_fwd, l1n, gconv32_act, l3 once; no substitute)",
     c["blockops.pack_fwd"] == 1 and c["gemm_fwd.l1n"] == 1 and c["gconv.act"] == 1 and c["gemm_fwd.l3"] == 1 and ss.total == 0
     and finite(out0) and out0.dtype is torch.bfloat16, f"{c} substitutes {ss.total}")
del out0
# 10 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 = 18 gates in this section

# ============================================================================================== reject
def reject(name, fn, needle=None):
    with kernel_spies() as ks, substitute_spies() as ss:
        ok, msg = raises(fn)
    detail = f"{msg[:110]} | kernels {ks.total} substitutes {ss.total}"
    gate(f"reject: {name}", ok and ks.total == 0 and ss.total == 0 and (needle is None or needle in msg), detail)


# --- an NCHW (not channels_last) operand: refused with ZERO launches and ZERO copies (m14 makes a repair copy first)
def nchw_gate(name, x, fn, needle="channels_last"):
    ptr, ver, strides = x.data_ptr(), x._version, tuple(x.stride())
    with kernel_spies() as ks, substitute_spies() as ss:
        ok, msg = raises(fn)
    untouched = (x.data_ptr() == ptr and x._version == ver and tuple(x.stride()) == strides and x.is_contiguous()
                 and not x.is_contiguous(memory_format=torch.channels_last))
    gate(f"reject: {name} refused with zero launches, zero substitutes and the operand untouched (no repair copy)",
         ok and needle in msg and ks.total == 0 and ss.total == 0 and untouched,
         f"{msg[:100]} | kernels {ks.total} substitutes {ss.total} untouched {untouched}")


x_nchw = xA.contiguous()                                  # NCHW-contiguous, the declared shape / dtype otherwise
nchw_gate("x NCHW-contiguous in ffn_forward", x_nchw, lambda: K.ffn_forward(x_nchw, pA, igA, rgA))
nchw_gate("x NCHW-contiguous in ffn_forward_with_cache", x_nchw, lambda: K.ffn_forward_with_cache(x_nchw, pA, igA, rgA))
out, cacheA = K.ffn_forward_with_cache(xA, pA, igA, rgA)
outB, cacheB = K.ffn_forward_with_cache(xB, pB, igA, rgA)
E.cacheA, E.cacheB = cacheA, cacheB
v_nchw = vA.contiguous()
nchw_gate("cotangent NCHW-contiguous in ffn_explicit_vjp", v_nchw, lambda: K.ffn_explicit_vjp(v_nchw, cacheA))
out = outB = None
# --- the rejection table (undeclared out-of-rule descriptors, operands, caches, effective weights, heads, resamplers)
REJECT_TABLE = reject_cases(E)
for name, fn, needle in REJECT_TABLE:
    reject(name, fn, needle)
GATES.route("reject_table", len(REJECT_TABLE))
K.invalidate_caches()


# --- a VALID UNDECLARED descriptor runs its designated kernels and matches the fp64 oracle (dominance over native bf16)
def dominated(err_fused, err_native, ceil):
    return err_fused <= ceil and err_fused <= 1.2 * err_native + 1e-4


def accept(label, p, x, ig, rg):
    spec = cell_of(x, p)
    n, res = int(x.shape[0]), int(x.shape[2])
    numel = n * res * res
    undeclared = spec not in RD().specs
    zero_grads(p)
    xk = x.clone().requires_grad_(True)
    with kernel_spies() as ks, substitute_spies() as ss:
        with NoiseCapture(numel) as nc, capture_activations() as acts:
            out_k, cache_k = K.ffn_forward_with_cache(xk, p, ig, rg)
            assert_cache_signs(cache_k, acts)
        torch.cuda.synchronize()
    noise_col = nc.last if p.noise else None
    c = ks.counts
    l1_expected = "gemm_fwd.l1n" if p.noise else "gemm_fwd.l1"
    gate(f"accept: valid undeclared {label} forward runs pack_fwd, {l1_expected.split('.')[1]}, gconv32_act, l3 once and nothing else",
         undeclared and c["blockops.pack_fwd"] == 1 and c[l1_expected] == 1 and c["gconv.act"] == 1 and c["gemm_fwd.l3"] == 1
         and c["gemm_bwd.dx"] == 0 and c["wgrad.gconv_wgrad"] == 0 and ss.total == 0 and finite(out_k) and out_k.dtype is torch.bfloat16,
         f"undeclared {undeclared} {c} substitutes {ss.total}")
    g = cl(n, int(x.shape[1]), res, res, seed=77, dtype=torch.bfloat16)
    with kernel_spies() as ks, substitute_spies() as ss:
        out_k.backward(g)
        torch.cuda.synchronize()
    c = ks.counts
    gk = [xk.grad.detach().clone()] + grads_of(p)
    gate(f"accept: valid undeclared {label} backward runs dx twice, the dgrad-slope, gconv_wgrad and pack_bwd once; gradients finite",
         c["gemm_bwd.dx"] == 2 and ks.dgrad() == 1 and c["wgrad.gconv_wgrad"] == 1 and c["blockops.pack_bwd"] == 1
         and ss.counts["torch.mm"] == 2 and conv_substitutes(ss) == 0 and all(t is not None for t in gk) and finite(*gk),
         f"{c} {ss.counts}")

    def ref_arm(dtype):
        ref = ReferenceBlock(p, dtype, requires_grad=True)
        gdt = torch.float64 if dtype is torch.float64 else torch.float32
        xr = x.detach().to(dtype).clone().requires_grad_(True)
        out_r, cache_r = ref.forward_with_cache(xr, ig.to(gdt), rg.to(gdt), noise_col)
        out_r.backward(g.to(dtype))
        return out_r.detach(), cache_r, [xr.grad, ref.W1.grad, ref.W2.grad, ref.W3.grad]
    out_o, cache_o, go = ref_arm(torch.float64)
    out_n, cache_n, gn = ref_arm(torch.bfloat16)
    torch.cuda.synchronize()
    r_out, n_out = rel(out_k, out_o), rel(out_n, out_o)
    r_a1, r_a2 = rel(acts['y1'], cache_o["y1"]), rel(acts['y2'], cache_o["y2"])
    rs = [rel(a, b) for a, b in zip(gk, go)]
    ns = [rel(a, b) for a, b in zip(gn, go)]
    gate(f"accept: valid undeclared {label} matches the fp64 oracle within {ABS_CEIL:g} (out / y1 / y2) and the gradients within "
         f"{GRAD_CEIL:g}, dominating the native bf16 chain",
         dominated(r_out, n_out, ABS_CEIL) and r_a1 <= ABS_CEIL and r_a2 <= ABS_CEIL and all(dominated(r, m, GRAD_CEIL) for r, m in zip(rs, ns)),
         f"out {r_out:.2e}/{n_out:.2e} y1 {r_a1:.2e} y2 {r_a2:.2e} grads " + " ".join(f"{r:.2e}/{m:.2e}" for r, m in zip(rs, ns)))
    zero_grads(p)
    K.invalidate_caches(p)
    del out_k, cache_k, out_o, cache_o, out_n, cache_n
    torch.cuda.empty_cache()


pU1 = make_params(1024, 2048, groups=64, noise=True, device=dev, seed=41)
igU1, rgU1 = make_gains(1024, dev, 41)
accept("1024 -> 2048 (64 groups) r16 N4 noise normal", pU1, cl(4, 1024, 16, 16, seed=42), igU1, rgU1)
pU2 = make_params(384, 1152, groups=36, noise=False, device=dev, seed=43)
igU2, rgU2 = make_gains(384, dev, 43)
accept("384 -> 1152 (36 groups) r8 N2 no-noise normal", pU2, cl(2, 384, 8, 8, seed=44), igU2, rgU2)
del pU1, pU2

# Existing graph/cache handles survive a later readiness publication.
out, cache_old = K.ffn_forward_with_cache(xA, pA, igA, rgA)
R_eval = K.preflight(dev, (), training=False)
with Spy((BO, "pack_fwd", "blockops.pack_fwd"), (BO, "pack_bwd", "blockops.pack_bwd")) as ks, substitute_spies() as ss:
    ok1, m1 = raises(lambda: K.ffn_forward(xA, pA, igA, rgA))
gate("reject: new FFN calls require training readiness", ok1 and "evaluation readiness" in m1 and ks.total == 0 and ss.total == 0)
with substitute_spies() as ss:
    old_vx = K.ffn_explicit_vjp(vA, cache_old)
gate("captured training cache survives evaluation publication", finite(old_vx) and old_vx.grad_fn.ready is cache_old.ready and ss.total == 0)
R1 = configure_cells()
with kernel_spies() as ks, substitute_spies() as ss:
    again_vx = K.ffn_explicit_vjp(vA, cache_old)
gate("captured cache survives new training preflight", torch.equal(old_vx, again_vx) and R1 is not R0 and cache_old.ready is R0 and K.ready(dev) is R1 and ss.total == 0)
with kernel_spies() as ks, substitute_spies() as ss:
    out2, cache_new = K.ffn_forward_with_cache(xA, pA, igA, rgA)
    vx = K.ffn_explicit_vjp(vA, cache_new)
    torch.cuda.synchronize()
gate("reject: after the new preflight a fresh forward_with_cache + explicit_vjp pair runs on the new handles",
     cache_new.ready is R1 and finite(out2, vx) and ks.counts["gemm_bwd.dx"] == 2 and ks.dgrad() == 1 and ks.counts["gconv.act"] == 1
     and ss.total == 0, f"{ks.counts}")
out = out2 = cache_old = cache_new = vx = cacheA = cacheB = None
E.cacheA = E.cacheB = None
K.invalidate_caches()
# 3 (nchw) + len(REJECT_TABLE) + 6 (accept) + 4 (readiness change) gates in this section

# ============================================================================================== precision
def precision_case(name, fn):
    with kernel_spies() as ks, substitute_spies() as ss:
        ok, msg = raises(fn)
    gate(f"precision: allow_tf32 -> {name} raises 'precision policy' before any launch",
         ok and "precision policy" in msg and ks.total == 0 and ss.total == 0, f"{msg[:110]} | kernels {ks.total} substitutes {ss.total}")


_o, cacheP = K.ffn_forward_with_cache(xA, pA, igA, rgA)
PRECISION_CASES = [
    ("ffn_forward", lambda: K.ffn_forward(xA, pA, igA, rgA)),
    ("ffn_forward_with_cache", lambda: K.ffn_forward_with_cache(xA, pA, igA, rgA)),
    ("ffn_explicit_vjp", lambda: K.ffn_explicit_vjp(vA, cacheP)),
    ("effective_weight", lambda: K.effective_weight(W, centered=True, scale=1.0)),
    ("pointwise_effective", lambda: K.pointwise_effective(W, centered=True)),
    ("normalize_weight_", lambda: K.normalize_weight_(W.clone(), centered=True)),
    ("conv2d", lambda: K.conv2d(torch.randn(2, 16, 4, 4, device=dev), torch.randn(32, 16, 1, 1, device=dev))),
    ("conv_transpose2d", lambda: K.conv_transpose2d(torch.randn(2, 32, 4, 4, device=dev), torch.randn(32, 16, 1, 1, device=dev))),
    ("resample", lambda: K.resample(cl(2, 128, 8, 8, seed=30), filt4, None, 1, True)),
    ("resample_explicit_vjp", lambda: K.resample_explicit_vjp(cl(2, 128, 16, 16, seed=31), filt4, (2, 128, 8, 8), None, 1, True)),
]                                                                                                   # 10 gates
assert len(PRECISION_CASES) == 10
precision_ready = K.readiness(dev)
torch.backends.cuda.matmul.allow_tf32 = True
try:
    for name, fn in PRECISION_CASES:
        precision_case(name, fn)
    ok, msg = raises(lambda: K.preflight(dev, cells))
    gate("precision: allow_tf32 -> preflight raises 'precision policy' and preserves readiness",
         ok and "precision policy" in msg and K.readiness(dev) is precision_ready, msg[:110])
finally:
    set_precision_policy()
R2 = configure_cells()
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
try:
    with kernel_spies() as ks:
        ok, msg = raises(lambda: K.ffn_forward(xA, pA, igA, rgA))
    gate("precision: allow_bf16_reduced_precision_reduction -> ffn_forward raises 'precision policy' before any launch",
         ok and "precision policy" in msg and "reduced_precision" in msg and ks.total == 0, msg[:110])
finally:
    set_precision_policy()
with kernel_spies() as ks:
    outP = K.ffn_forward(xA, pA, igA, rgA)
    torch.cuda.synchronize()
gate("precision: the restored policy makes the entries work again on the readiness", finite(outP) and K.ready(dev) is R2 and ks.counts["gconv.act"] == 1, str(ks.counts))
_o = cacheP = outP = None
K.invalidate_caches()
# 10 + 1 + 1 + 1 = 13 gates in this section

# ============================================================================================== inject
def inject(name, obj_of, attr, fn):
    """Replace one kernel entry (attr of obj_of(): a handle of the CURRENT readiness or the pack module) by a raiser;
    the call must raise THAT error and no torch conv substitute may run."""
    obj = obj_of()
    orig = getattr(obj, attr)

    def boom(*a, **k):
        raise RuntimeError(f"injected failure of {attr}")
    setattr(obj, attr, boom)
    try:
        with substitute_spies() as ss:
            ok, msg = raises(fn, exc=RuntimeError)
    finally:
        setattr(obj, attr, orig)
    convs = conv_substitutes(ss)
    gate(f"inject: {name}", ok and "injected" in msg and convs == 0, f"{msg[:100]} | conv substitutes {convs}")


def fwd_bwd(p=pA, x=xA):
    zero_grads(p)
    out = K.ffn_forward(x, p, igA, rgA)
    out.float().sum().backward()
    zero_grads(p)


def vjp_bwd():
    o, c = K.ffn_forward_with_cache(xA, pA, igA, rgA)
    vx = K.ffn_explicit_vjp(vA, c)
    vx.float().sum().backward()
    zero_grads(pA)


inject("gconv32_act raises -> the block forward raises, no torch conv substitute", lambda: RD().gconv, "gconv32_act", fwd_bwd)
inject("gconv_wgrad raises -> the backward raises, no cuDNN / widened wgrad substitute", lambda: RD().wgrad, "gconv_wgrad", fwd_bwd)
inject("gconv32_dgrad_slope raises -> the backward raises, no transposed-conv substitute", lambda: RD().gconv,
       "gconv32_dgrad_slope_stats" if RD().dgrad_stats else "gconv32_dgrad_slope", fwd_bwd)
inject("gemm_fwd.l1 raises -> a no-noise block forward raises, no cuBLAS substitute", lambda: RD().gemm_fwd, "l1", lambda: fwd_bwd(pD, xD))
inject("gemm_fwd.l1n raises -> a noise block forward raises, no substitute", lambda: RD().gemm_fwd, "l1n", fwd_bwd)
inject("gemm_fwd.l3 raises -> a normal block forward raises, no substitute", lambda: RD().gemm_fwd, "l3", fwd_bwd)
inject("gemm_bwd.dx raises -> the explicit VJP raises, no substitute", lambda: RD().gemm_bwd, "dx", vjp_bwd)
inject("gconv32_conv_slope raises -> the VJP backward raises, no substitute", lambda: RD().gconv, "gconv32_conv_slope", vjp_bwd)
inject("pack_fwd raises -> the forward raises before any GEMM", lambda: BO, "pack_fwd", fwd_bwd)
K.invalidate_caches()
inject("pack_fwd raises on a frozen block (cache_key) -> the forward raises (no chain)", lambda: BO, "pack_fwd",
       lambda: K.ffn_forward(xA, frozen(pA), igA, rgA, cache_key=cache_key(igA, rgA)))
frozen(pA, False)
K.invalidate_caches()
# 10 gates in this section

# ============================================================================================== higher-order
zero_grads(pA)
out = K.ffn_forward(xA, pA, igA, rgA)
with substitute_spies() as ss:
    gw, = torch.autograd.grad(out.float().sum(), [pA.W1], create_graph=True)
    ok, msg = raises(lambda: torch.autograd.grad(gw.sum(), [pA.W1]))
gate("higher-order: ordinary parameter-gradient second derivatives reject explicitly",
     ok and "ordinary parameter gradients" in msg and conv_substitutes(ss) == 0, msg[:110])
xg = xA.clone().requires_grad_(True)
out = K.ffn_forward(xg, pA, igA, rgA)
gx, = torch.autograd.grad(out.float().sum(), [xg], create_graph=True)
r1_grads = torch.autograd.grad(gx.float().square().sum(), [pA.W1,pA.W2,pA.W3])
gate("higher-order: original autograd input VJP supports R1 parameter gradients", finite(gx,*r1_grads))
zero_grads(pA)
igr, rgr = igA.clone().requires_grad_(True), rgA.clone().requires_grad_(True)
o, c = K.ffn_forward_with_cache(xA, pA, igr, rgr)
vx = K.ffn_explicit_vjp(vA, c)
vx.float().sum().backward()
g1 = grads_of(pA, igr, rgr)
gate("higher-order: the explicit VJP's backward is differentiable once (raw-weight and gain gradients present, finite)",
     all(t is not None for t in g1) and finite(*g1), "")
zero_grads(pA, igr, rgr)
vx = K.ffn_explicit_vjp(vA, c)
ok, msg = raises(lambda: torch.autograd.grad(vx.float().sum(), [pA.W2], create_graph=True))
gate("higher-order: create_graph through the explicit VJP's backward (wrt W2) raises mentioning create_graph", ok and "create_graph" in msg, msg[:110])
vg = vA.clone().requires_grad_(True)
vx = K.ffn_explicit_vjp(vg, c)
ok, msg = raises(lambda: torch.autograd.grad(vx.float().sum(), [vg], create_graph=True))
gate("higher-order: create_graph through the explicit VJP's backward (wrt v) raises mentioning create_graph", ok and "create_graph" in msg, msg[:110])
zero_grads(pA)
out = o = c = vx = xg = vg = igr = rgr = g1 = None
K.invalidate_caches()
# 5 gates in this section

# ============================================================================================== positive
def counts_gate(name, ks, ss, **want):
    """Exact counts: every named kernel counter and torch.mm; the conv substitutes zero."""
    c = dict(ks.counts); c["dgrad"] = ks.dgrad(); c["torch.mm"] = ss.counts["torch.mm"]
    got = {k: c.get(k, 0) for k in want}
    ok = got == dict(want) and conv_substitutes(ss) == 0 and ss.counts["torch.addmm"] == 0 and ss.counts["torch.bmm"] == 0
    gate(f"positive: {name}", ok, f"got {got} want {dict(want)} substitutes {ss.counts}")


BLOCKS = [("normal (noise)", pA, xA, vA, "gemm_fwd.l1n"), ("fp32_in (noise)", pC, xC, cl(N, CIN, 8, 8, seed=22), "gemm_fwd.l1n"),
          ("fp32_out (no noise)", pB, xB, vB, "gemm_fwd.l1")]
for label, p, x, v, l1_key in BLOCKS:
    normal = p.boundary == "normal"
    zero_grads(p)
    with kernel_spies() as ks, substitute_spies() as ss:
        out = K.ffn_forward(x, p, igA, rgA)
        torch.cuda.synchronize()
    counts_gate(f"{label} forward: pack_fwd, {l1_key.split('.')[1]}, gconv32_act once; l3 once (normal) or the cuBLAS fp32-out 1x1 (boundary)",
                ks, ss, **{"blockops.pack_fwd": 1, l1_key: 1, "gconv.act": 1, "gemm_fwd.l3": 1 if normal else 0, "torch.mm": 0 if normal else 1,
                           "gemm_bwd.dx": 0, "wgrad.gconv_wgrad": 0, "dgrad": 0})
    with kernel_spies() as ks, substitute_spies() as ss:
        out.float().sum().backward()
        torch.cuda.synchronize()
    counts_gate(f"{label} backward (x without grad): dx once (dz2), the dgrad-slope, gconv_wgrad and pack_bwd once, the two 1x1 dW on cuBLAS",
                ks, ss, **{"gemm_bwd.dx": 1, "dgrad": 1, "wgrad.gconv_wgrad": 1, "blockops.pack_bwd": 1, "torch.mm": 2, "gconv.conv_slope": 0})
    gate(f"positive: {label} raw-weight gradients present and finite", all(t is not None for t in grads_of(p)) and finite(*grads_of(p)), "")
    zero_grads(p)
    with kernel_spies() as ks, substitute_spies() as ss:
        o, cc_ = K.ffn_forward_with_cache(x, p, igA, rgA)
        vx = K.ffn_explicit_vjp(v, cc_)
        torch.cuda.synchronize()
    counts_gate(f"{label} forward_with_cache + explicit VJP: the pack twice, dx {'twice (u2, out)' if normal else 'once (u2) + the cuBLAS fp32-out 1x1'}, the dgrad-slope once",
                ks, ss, **{"blockops.pack_fwd": 2, "gconv.act": 1, "gemm_bwd.dx": 2 if normal else 1, "gconv.dgrad_slope": 1,
                           "torch.mm": 0 if normal else 2, "gconv.conv_slope": 0})
    want_dt = torch.float32 if p.boundary == "fp32_in" else torch.bfloat16
    with kernel_spies() as ks, substitute_spies() as ss:
        vx.float().sum().backward()
        torch.cuda.synchronize()
    counts_gate(f"{label} VJP backward (v without grad): dx once (p), gconv_wgrad, gconv32_conv_slope and pack_bwd once, the two dW on cuBLAS; v_x {want_dt}",
                ks, ss, **{"gemm_bwd.dx": 1, "wgrad.gconv_wgrad": 1, "gconv.conv_slope": 1, "blockops.pack_bwd": 1, "torch.mm": 2, "dgrad": 0})
    zero_grads(p)
    out = o = cc_ = vx = None
# 3 x 5 = 15 gates so far
xg = xA.clone().requires_grad_(True)
with kernel_spies() as ks, substitute_spies() as ss:
    K.ffn_forward(xg, pA, igA, rgA).float().sum().backward()
    torch.cuda.synchronize()
counts_gate("normal block with x requiring grad: the backward runs dx twice (dz2 and the L1 dgrad + residual)", ks, ss,
            **{"gemm_bwd.dx": 2, "dgrad": 1, "wgrad.gconv_wgrad": 1, "torch.mm": 2})
zero_grads(pA)
vg = vB.clone().requires_grad_(True)
with kernel_spies() as ks, substitute_spies() as ss:
    o2, cc2 = K.ffn_forward_with_cache(xB, pB, igA, rgA)
    K.ffn_explicit_vjp(vg, cc2).float().sum().backward()
    torch.cuda.synchronize()
counts_gate("fp32_out block with v requiring grad: forward_with_cache + VJP + backward run dx twice (u2, p); the L3 fprop, the VJP's L1 dgrad, "
            "dw1 / dw3 and dv are the five cuBLAS 1x1 GEMMs", ks, ss,
            **{"gemm_bwd.dx": 2, "gconv.conv_slope": 1, "gconv.dgrad_slope": 1, "gconv.act": 1, "torch.mm": 5})
zero_grads(pB)
xg = vg = o2 = cc2 = None
# the shared-op entries on supported requests
w = K.effective_weight(W, centered=True, scale=0.5, dtype=torch.bfloat16)
w2, b2 = K.pointwise_effective(W, centered=True, gain=2.0)
Wc = W.clone(); K.normalize_weight_(Wc, centered=True)
gate("positive: effective_weight / pointwise_effective / normalize_weight_ run and keep their contracts",
     w.dtype is torch.bfloat16 and tuple(w.shape) == tuple(W.shape) and tuple(w2.shape) == (64, 47, 1, 1) and b2.shape == (64,)
     and finite(w, w2, b2, Wc) and abs(float(Wc.reshape(64, -1).square().mean(1).sqrt().mean()) - 1) < 5e-3, "")
xh = torch.randn(2, 16, 4, 4, device=dev); wh = torch.randn(32, 16, 1, 1, device=dev); bh = torch.randn(32, device=dev)
with substitute_spies() as ss:
    yh = K.conv2d(xh, wh, bh)
    torch.cuda.synchronize()
ref_h = torch.einsum("nchw,oc->nohw", xh.double(), wh.double()[:, :, 0, 0]) + bh.double().reshape(1, -1, 1, 1)
gate("positive: conv2d on a 1x1 head island runs the pointwise GEMM route (no torch conv substitute) and is correct",
     tuple(yh.shape) == (2, 32, 4, 4) and yh.dtype is torch.float32 and rel(yh, ref_h) <= 1e-5 and conv_substitutes(ss) == 0,
     f"relL2 {rel(yh, ref_h):.2e} substitutes {ss.counts}")
xr = cl(2, 128, 8, 8, seed=50)
with substitute_spies() as ss:
    yr = K.resample(xr, filt4, None, 1, True)
    vr = K.resample_explicit_vjp(yr, filt4, tuple(xr.shape), None, 1, True)
    torch.cuda.synchronize()
gate("positive: the ratio-1 resampler and its explicit VJP run on the resample handle (no torch conv substitute)",
     tuple(yr.shape) == (2, 128, 16, 16) and tuple(vr.shape) == tuple(xr.shape) and finite(yr, vr) and conv_substitutes(ss) == 0,
     f"{tuple(yr.shape)} {tuple(vr.shape)} substitutes {ss.counts}")
# 3 blocks x 5 + 2 (x / v requiring grad) + 3 shared-op entries = 20 gates in this section

# ============================================================================================== finish
PLAN_TOTAL = plan_total(len(REJECT_TABLE))
GATES.route("plan", dict(PLAN, reject=len(REJECT_TABLE), total=PLAN_TOTAL))
gate("plan: the executed-check count is the static plan", GATES.executed + 1 == PLAN_TOTAL,
     f"executed {GATES.executed + 1} planned {PLAN_TOTAL} ({dict(PLAN, reject=len(REJECT_TABLE))})")
sys.exit(GATES.finish(dict(expected_executed=PLAN_TOTAL)))
