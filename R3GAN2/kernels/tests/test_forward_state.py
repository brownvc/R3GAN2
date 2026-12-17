#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Real CUDA regressions for original operands, cached forward state, and normalization differentiation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
import torch
from _gates import Gates, finite
from ffn_fixture import make_params, make_gains, cl, set_precision_policy
from ffn_fixture import slope_tensor, clone_slope
from R3GAN2.kernels import api as K, ffn, operands
from R3GAN2.kernels.ops import blockops, normweight
from R3GAN2.kernels.errors import UnsupportedOperation as U

G = Gates("test_forward_state", verbose=True)
set_precision_policy()
dev = torch.device("cuda", torch.cuda.current_device())
p = make_params(128, 256, noise=True, device=dev, seed=7)
spec = p.spec(2, 8)
K.preflight(dev, [spec])
x = cl(2, 128, 8, 8, device=dev, seed=8)
v = cl(2, 128, 8, 8, device=dev, seed=9)
ig, rg = make_gains(128, dev, 10)
G.route("arch", K.ready(dev).arch)


def rejected(name, fn, needle, *, prep=True):
    calls = []
    def forbidden(*a, **kw):
        calls.append("work")
        raise AssertionError("rejected input reached preparation/native work")
    with ExitStack() as stack:
        if prep:
            for obj, attr in [(ffn, "_prepare"), (blockops, "pack_fwd"), (blockops, "pack_bwd"),
                              (torch, "randn"), (normweight, "_ext")]:
                stack.enter_context(patch.object(obj, attr, forbidden))
        for attr in ("contiguous", "clone", "reshape", "to"):
            stack.enter_context(patch.object(torch.Tensor, attr, forbidden))
        stack.enter_context(patch.object(torch, "zeros_like", forbidden))
        try:
            fn()
        except U as e:
            ok, detail = needle in str(e), str(e)
        except Exception as e:
            ok, detail = False, repr(e)
        else:
            ok, detail = False, "did not reject"
    G.gate(name, ok and not calls, detail)


# Channels-last contiguous, valid shape, deliberately shifted by one bf16 element.
buf = torch.empty(x.numel()+1, device=dev, dtype=x.dtype)
badx = buf[1:].view(2, 8, 8, 128).permute(0, 3, 1, 2)
badx.copy_(x)
G.gate("misaligned fixture", badx.is_contiguous(memory_format=torch.channels_last) and badx.data_ptr() % 16 != 0)
rejected("activation alignment before work", lambda: K.ffn_forward(badx, p, ig, rg, spec), "aligned")
rejected("cached forward alignment before work", lambda: K.ffn_forward_with_cache(badx, p, ig, rg, spec), "aligned")
for name in ("W1", "W2", "W3"):
    w = getattr(p, name)
    backing = torch.empty((*w.shape, 2), device=dev)
    bad = backing[..., 0]
    bad.copy_(w)
    pp = replace(p, **{name: bad})
    rejected(name+" layout before public work", lambda: K.ffn_forward(x, pp, ig, rg, spec), "contiguous")
    rejected(name+" layout before block_meta views", lambda: operands.block_meta(pp, ig, rg), "contiguous")
scalar_weight = torch.ones((), device=dev)
malformed_params = replace(p, W1=scalar_weight)
rejected("malformed raw shape before descriptor inference", lambda: K.ffn_forward(x, malformed_params, ig, rg), "4-D")
badgain = torch.ones(256, device=dev)[::2]
rejected("strided input gain", lambda: K.ffn_forward(x, p, badgain, rg, spec), "contiguous")
rejected("expanded residual gain", lambda: K.ffn_forward(x, p, ig, rg[:1].expand(128), spec), "contiguous")
badw = torch.randn(8, 16, device=dev).t()
rejected("standalone normalizer original layout", lambda: K.effective_weight(badw, centered=True, scale=1), "contiguous")

with torch.no_grad():
    torch.manual_seed(31)
    scalar = K.ffn_forward(x, p, ig[:1], rg[:1], spec)
    torch.manual_seed(31)
    channel = K.ffn_forward(x, p, ig[:1].expand(128).contiguous(), rg[:1].expand(128).contiguous(), spec)
G.gate("documented scalar broadcast equals channel gains", torch.equal(scalar, channel))


def fresh():
    return K.ffn_forward_with_cache(x, p, ig, rg, spec, keep_input=True)[1]

c = fresh()
rejected("malformed cache descriptor", lambda: K.ffn_explicit_vjp(v, replace(c, spec="bad")), "FFNSpec")
a = K.ffn_explicit_vjp(v, c)
b = K.ffn_explicit_vjp(v, c)
G.gate("unchanged cache repeatable", torch.equal(a, b) and finite(a))
G.gate("identical preflight retains cache readiness", K.preflight(dev, [spec]) is c.ready)
G.gate("cache works after identical preflight", torch.equal(a, K.ffn_explicit_vjp(v, c)))
rejected("cotangent pointer alignment", lambda: K.ffn_explicit_vjp(badx, c), "aligned")
for name in ("W1", "W2", "W3", "input_gain", "residual_gain", "y1", "y2", "x"):
    c = fresh()
    t = getattr(c.params, name) if name.startswith("W") else getattr(c, name)
    with torch.no_grad():
        slope_tensor(t).add_(1)
    rejected(name+" mutation rejects before preparation", lambda: K.ffn_explicit_vjp(v, c), "stale")
c = fresh()
with torch.no_grad():
    c.params.W2.view(-1).add_(0.001)
rejected("ordinary alias mutation", lambda: K.ffn_explicit_vjp(v, c), "stale")
for name in ("y1", "y2", "input_gain", "residual_gain", "x"):
    c = fresh()
    old = getattr(c, name)
    new = clone_slope(old)
    old_tensor, new_tensor = slope_tensor(old), slope_tensor(new)
    while new_tensor._version < old_tensor._version:
        new_tensor.add_(0)
    G.gate(name+" replacement fixture matches version", new_tensor._version == old_tensor._version)
    setattr(c, name, new)
    rejected(name+" equal-version replacement", lambda: K.ffn_explicit_vjp(v, c), "stale")
c = fresh()
c.params = replace(c.params, W1=c.params.W1.detach().clone())
rejected("raw weight replacement", lambda: K.ffn_explicit_vjp(v, c), "stale")
with torch.inference_mode():
    inference_gain = ig.clone()
rejected("versionless input gain", lambda: K.ffn_forward_with_cache(x, p, inference_gain, rg, spec), "mutation version")
with torch.inference_mode():
    rejected("inference mode cached forward", lambda: K.ffn_forward_with_cache(x, p, ig, rg, spec), "inference_mode")

# Genuine autograd create_graph rejection, with preparation and native entry trapped.
w = torch.randn(16, 65, device=dev, requires_grad=True)
y = K.effective_weight(w, centered=True, scale=0.25)
gy = torch.randn_like(y)
rejected("normalization higher-order guard", lambda: torch.autograd.grad(y, w, gy, create_graph=True), "create_graph")
# Existing normweight batteries establish fp64 accuracy; this checks supported ordinary traversal here too.
y = K.effective_weight(w, centered=True, scale=0.25)
dw = torch.autograd.grad(y, w, gy)[0]
wd = w.detach().double().requires_grad_()
wc = wd - wd.mean(1, keepdim=True)
ref = 0.25 * wc / (wc.square().mean(1, keepdim=True).sqrt()+1e-4)
rdw = torch.autograd.grad(ref, wd, gy.double())[0]
G.gate("ordinary normalization backward accuracy", finite(dw) and torch.allclose(dw.double(), rdw, rtol=2e-5, atol=2e-7))
c = fresh()
vx = K.ffn_explicit_vjp(v, c)
grads = torch.autograd.grad(vx.float().square().sum(), (p.W1, p.W2, p.W3))
G.gate("explicit VJP R1 backward preserved", finite(*grads))
torch.cuda.synchronize()
sys.exit(G.finish())
