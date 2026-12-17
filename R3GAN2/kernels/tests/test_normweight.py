#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Fused effective-weight battery (M006): api.effective_weight -- the fused normweight
kernel on CUDA, the ONLY route of the entry -- vs the package's own definition ffn_reference.effective_weight_ref
evaluated in fp64 (forward and backward), the ops-level batched form (ops.normweight.effective_weights, the oracle
chain of test_blockops) vs the API's single form bitwise, 20 replays bitwise, api.pointwise_effective vs the
reference split, and the contract of the API entry (rejections before any launch).

The application's model modules are BLOCKED in this process: the oracle is the reference formula of
reference/ffn_reference.py (imported through tests/ffn_fixture as R), never the model's layers.
Gates (tolerances unchanged from the model-referenced battery):
  fwd   fp32 out: relL2 <= 2e-6 vs the fp64 oracle;  bf16 out: every element within 1 bf16 ulp (2^-7 relative) of the
        fp64 value + 1e-6 * max|ref|, and <= 1% of the words differing from the rounded oracle
  grad  relL2 <= 1e-5 vs fp64 autograd of the formula (the bf16-valued upstream grad is upcast exactly by both sides)
  batched(ops) == single(api) bitwise (both are the one kernel); 20 replays bitwise (fwd + bwd)
  pointwise_effective  (w, b) == the reference split (ffn_reference.split_pointwise) of the fused effective weight at
        1/sqrt(K) times the scalar gain, bitwise, and w / b at the association class vs the fp64 oracle (fp32 / bf16)
  dispatch  api.effective_weight on CUDA is the fused op bitwise (ops/normweight); dtype=None is fp32 and dtype is
        honoured; a CPU tensor and a tensor-valued scale are REJECTED (UnsupportedOperation) BEFORE any launch: the
        fused op is never entered (spy on ops.normweight), there is no reference route, the operand keeps its
        requires_grad and no gradient appears
Timing (informational): one network-like batch of 8 weights fwd+bwd, the per-weight fused entry vs the reference chain.
Structured result through tests/_gates.py; exit 0 iff every gate passes.  GPU battery (B200).
"""
import os, sys, math
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker, blocked_imported   # noqa: E402  (puts the tree root on sys.path)
install_blocker()                                                          # the application's model modules are absent from here on
from _gates import Gates, within                                           # noqa: E402
import torch                                                               # noqa: E402
from R3GAN2.kernels import api as K                                         # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation as U                 # noqa: E402
import R3GAN2.kernels.ops.normweight as NW                                  # noqa: E402
from R3GAN2.kernels.ops.normweight import effective_weight as fused_one, effective_weights as fused_batch   # noqa: E402
from ffn_fixture import bw, rel_l2, R                                      # noqa: E402

G = Gates("test_normweight", tag="M006", verbose=True)
dev = torch.device("cuda", torch.cuda.current_device())
from ffn_fixture import set_precision_policy; set_precision_policy()
from R3GAN2.kernels import api as _K; _K.preflight(dev, (), training=False)     # the shared-op readiness of this device


def dtn(dt):
    return str(dt)[6:]


class Spy:
    """Counts calls of the named module attributes (wrapped and restored)."""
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
    except Exception as ex:                                                # noqa: BLE001
        return False, f"raised {type(ex).__name__}: {ex}"
    return False, "did not raise"


# the workload's normalized-weight shapes (3x: W1 [3072, 1537 | 1538], W2 [3072, 32, 3, 3], W3 [1536, 3072], the D
# basis, the embedders) and small odd ones
shapes = [((3072, 1536 + 1, 1, 1), False), ((3072, 32, 3, 3), True), ((1536, 3072, 1, 1), True), ((3072, 1536 + 2, 1, 1), False),
          ((1000, 256), True), ((256, 64, 4, 4), True), ((768, 768), True), ((3, 8, 1, 1), False)]
torch.manual_seed(0)
xs = [torch.randn(s, device=dev, dtype=torch.float32) * (1.0 + 0.5 * i) for i, (s, _) in enumerate(shapes)]
cents = [c for _, c in shapes]
scales = [1.0 / math.sqrt(x[0].numel()) * (0.7 + 0.1 * i) for i, x in enumerate(xs)]


def oracle(x, c, s):
    """The fp64 oracle of the same fp32 operand (differentiable fp64 leaf)."""
    x64 = x.detach().double().requires_grad_(True)
    return x64, R.effective_weight_ref(x64, c, s)          # dtype None + fp64 input -> fp64 output


effs_by_dt = {}
for dt in (torch.float32, torch.bfloat16):
    xs_a = [x.clone().requires_grad_(True) for x in xs]
    effs = [K.effective_weight(x, centered=c, scale=s, dtype=dt) for x, c, s in zip(xs_a, cents, scales)]   # the API: one launch per weight
    x64s, refs = zip(*[oracle(x, c, s) for x, c, s in zip(xs, cents, scales)])
    g = [torch.randn_like(e) for e in effs]
    torch.autograd.backward(effs, g)
    torch.autograd.backward(list(refs), [gi.double() for gi in g])
    for i, (e, r) in enumerate(zip(effs, refs)):
        shape, c = tuple(e.shape), int(cents[i])
        meta = e.dtype == dt and tuple(e.shape) == tuple(xs[i].shape) and e.is_contiguous()
        fr = rel_l2(e, r)
        gr = rel_l2(xs_a[i].grad, x64s[i].grad)
        if dt == torch.bfloat16:
            r16 = r.to(torch.bfloat16)
            nd = bw(e, r16); frac = nd / e.numel()
            ulp = int((e.view(torch.int16).int() - r16.view(torch.int16).int()).abs().max().item())
            # 1 bf16 ulp of its own magnitude (2^-7 relative at worst) plus 1e-6 of the tensor max (elements near
            # zero after centering have finer absolute bf16 resolution than the fp32-level error)
            tol = (2.0 ** -7) * r.abs() + 1e-6 * r.abs().max()
            pf = frac <= 0.01 and bool(((e.double() - r).abs() <= tol).all())
            det = f"relL2 {fr:.2e} diffwords {nd} ({frac * 100:.2f}%) maxulp {ulp}"
        else:
            pf = within(fr, 2e-6)
            det = f"relL2 {fr:.2e} (<= 2e-6)"
        G.gate(f"fwd {dtn(dt)} {shape} c={c}", pf and meta and bool(torch.isfinite(e).all()), f"{det} shape/dtype/contig={meta}")
        G.gate(f"grad {dtn(dt)} {shape} c={c}", within(gr, 1e-5) and xs_a[i].grad.dtype == torch.float32,
               f"relL2 {gr:.2e} (<= 1e-5) vs fp64 autograd")
    # the ops-level batched form (one launch for the list: the oracle chain of test_blockops) == the API's singles
    batched = fused_batch([x.detach() for x in xs], cents, scales, dt)
    bd = sum(bw(a, b) for a, b in zip(effs, batched))
    G.gate(f"batched(ops)-vs-single(api) {dtn(dt)}", bd == 0, f"diff words {bd}")
    rep = 0
    for _ in range(20):
        e2 = [K.effective_weight(x.detach(), centered=c, scale=s, dtype=dt) for x, c, s in zip(xs, cents, scales)]
        rep += sum(bw(a, b) for a, b in zip(e2, effs))
    G.gate(f"replays20 {dtn(dt)}", rep == 0, f"diff words {rep}")
    effs_by_dt[dt] = [e.detach() for e in effs]

# ---- pointwise_effective: the D head's biased 1x1 (bias = the last input column), scalar gain, both dtypes
Wp = xs[0]                                                  # [3072, 1537, 1, 1]: a biased 1x1 raw weight
Kp = Wp[0].numel(); gp = 1.7
for dt in (torch.float32, torch.bfloat16):
    w, b = K.pointwise_effective(Wp, centered=False, gain=gp, dtype=dt)
    f = K.effective_weight(Wp, centered=False, scale=1.0 / math.sqrt(Kp))
    w_ref, b_ref, _ = R.split_pointwise(f, gp, False)
    x64, f64 = oracle(Wp, False, 1.0 / math.sqrt(Kp))
    w64, b64, _ = R.split_pointwise(f64.detach(), gp, False)
    G.gate(f"pointwise_effective {dtn(dt)} == reference split of the fused effective weight (bitwise)",
           bw(w, w_ref.to(dt)) == 0 and bw(b, b_ref.to(dt)) == 0 and tuple(w.shape) == (3072, 1536, 1, 1) and b.shape == (3072,)
           and w.dtype is dt and b.dtype is dt, f"w diffs {bw(w, w_ref.to(dt))} b diffs {bw(b, b_ref.to(dt))}")
    rw, rb = rel_l2(w, w64), rel_l2(b, b64)
    tol = 2e-6 if dt is torch.float32 else 2.0 ** -8
    G.gate(f"pointwise_effective {dtn(dt)} w / b vs fp64 oracle", within(rw, tol) and within(rb, tol), f"relL2 w {rw:.2e} b {rb:.2e} (<= {tol:.1e})")

# ---- the dispatch of the API entry
x, c, s = xs[4], cents[4], scales[4]                       # (1000, 256) centered
cuda_api = K.effective_weight(x, centered=c, scale=s)
G.gate("dispatch cuda == fused op bitwise", bw(cuda_api, fused_one(x, c, s, torch.float32)) == 0 and cuda_api.dtype == torch.float32,
       f"dtype {cuda_api.dtype} (dtype=None -> fp32)")
d16 = K.effective_weight(x, centered=c, scale=s, dtype=torch.bfloat16)
G.gate("dispatch dtype honoured", d16.dtype == torch.bfloat16 and bw(d16, fused_one(x, c, s, torch.bfloat16)) == 0)
# a CPU tensor: no reference route in the package -> rejected before any launch, the operand untouched
xc = x.cpu().clone().requires_grad_(True)
with Spy((NW, "effective_weight"), (NW, "effective_weights"), (NW, "_ext")) as sp:
    ok, msg = raises(lambda: K.effective_weight(xc, centered=c, scale=s))
G.gate("dispatch cpu tensor REJECTED before any launch (no reference route)", ok and sp.total == 0 and xc.grad is None
       and xc.requires_grad and bw(xc.detach(), x.cpu()) == 0, f"{msg[:100]} | fused calls {sp.total}")
# a tensor-valued scale: the application applies a per-channel gain AFTER the call -> rejected before any launch
st = torch.tensor(s, device=dev, requires_grad=True)
xt = x.clone().requires_grad_(True)
with Spy((NW, "effective_weight"), (NW, "effective_weights"), (NW, "_ext")) as sp:
    ok, msg = raises(lambda: K.effective_weight(xt, centered=c, scale=st))
G.gate("dispatch tensor scale REJECTED before any launch", ok and sp.total == 0 and xt.grad is None and st.grad is None
       and "scalar" in msg, f"{msg[:100]} | fused calls {sp.total}")
with Spy((NW, "effective_weight"), (NW, "effective_weights"), (NW, "_ext")) as sp:
    ok, msg = raises(lambda: K.pointwise_effective(Wp, centered=False, gain=torch.ones(1, device=dev)))
G.gate("pointwise_effective tensor gain REJECTED before any launch", ok and sp.total == 0, f"{msg[:100]} | fused calls {sp.total}")
G.gate("model modules absent", not blocked_imported(), str(blocked_imported()))
G.route("device", torch.cuda.get_device_name(dev)); G.route("shapes", len(shapes))


# ---- timing: one network-like batch (all 8 weights) per-weight fused vs the torch reference chain (bf16 out)
def med_us(fn, rounds=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(rounds):
        s0 = torch.cuda.Event(True); e0 = torch.cuda.Event(True); s0.record(); fn(); e0.record(); torch.cuda.synchronize()
        ts.append(s0.elapsed_time(e0) * 1000)
    ts.sort(); return ts[len(ts) // 2]


xg = [x.clone().requires_grad_(True) for x in xs]


def fused():
    effs = [K.effective_weight(x, centered=c, scale=s, dtype=torch.bfloat16) for x, c, s in zip(xg, cents, scales)]
    torch.autograd.backward(effs, [torch.ones_like(e) for e in effs])


def refc():
    refs = [R.effective_weight_ref(x, c, s, torch.bfloat16) for x, c, s in zip(xg, cents, scales)]
    torch.autograd.backward(refs, [torch.ones_like(e) for e in refs])


tf, tr = med_us(fused), med_us(refc)
print(f"[M006 timing 8 weights fwd+bwd] fused per-weight {tf:.0f} us  reference chain {tr:.0f} us  ratio {tf / tr:.3f}", flush=True)
sys.exit(G.finish())
