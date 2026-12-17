# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Hardware equivalence, retention, replay, and original-autograd R1 checks."""
import gc
import sys
import weakref
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from _gates import Gates
from ffn_fixture import make_params, make_gains, cl, set_precision_policy, bw
from ffn_fixture import slope_tensor, clone_slope
from R3GAN2.kernels import api as K, ffn

G = Gates("test_vjp_recompute", verbose=True)
set_precision_policy()
K.preflight("cuda")
G.route("arch", K.ready("cuda").arch)


def run_case(boundary, noise, n, c, h, res, partial):
    p = make_params(c, h, boundary=boundary, noise=noise, seed=123)
    ig, rg = make_gains(c, requires_grad=True)
    x = cl(n, c, res, res, dtype=p.spec(n, res).x_dtype).requires_grad_()
    v = cl(n, c, res, res, seed=17, dtype=p.spec(n, res).out_dtype).requires_grad_()
    u = cl(n, c, res, res, seed=18, dtype=x.dtype)
    params = [p.W1, p.W2, p.W3, ig, rg]
    if partial == "frozen":
        for t in params:
            t.requires_grad_(False)
    elif partial == "w2":
        for t in (p.W1, p.W3, ig, rg):
            t.requires_grad_(False)
    targets = [v] + [t for t in params if t.requires_grad]
    results = []
    label = f"{boundary}/{noise}/{n},{c},{h},{res}/{partial}"
    for recompute in (False, True):
        torch.manual_seed(12345)
        calls, refs = [], []
        helper = ffn._vjp_intermediates

        def watch(*args, **kw):
            a, b = helper(*args, **kw)
            calls.append(kw.get("need_t1", True))
            refs.append((weakref.ref(a), weakref.ref(b) if b is not None else lambda: None))
            return a, b

        with patch.object(ffn, "_vjp_intermediates", watch):
            out, cache = K.ffn_forward_with_cache(x, p, ig, rg, vjp_recompute=recompute)
            vx = K.ffn_explicit_vjp(v, cache)
            gc.collect()
            G.gate(label+f"/{recompute}/retention", all((r() is None) == recompute for r in refs[0]))
            G.gate(label+f"/{recompute}/saved slots", all((t is None) == recompute for t in vx.grad_fn.saved_tensors[1:3]))
            state = torch.cuda.get_rng_state().clone()
            grads = torch.autograd.grad(vx, targets, u, retain_graph=True)
            repeated = torch.autograd.grad(vx, targets, u, retain_graph=True)
            G.gate(label+f"/{recompute}/repeated backward", all(bw(a,b)==0 for a,b in zip(grads,repeated)))
            G.gate(label+f"/{recompute}/RNG unchanged", torch.equal(state, torch.cuda.get_rng_state()))
            expected_replays = 2 if recompute and partial != "frozen" else 0
            G.gate(label+f"/{recompute}/operation count", len(calls)==1+expected_replays, str(calls))
            G.gate(label+f"/{recompute}/skip unnecessary t1", partial != "w2" or not recompute or calls == [True,False,False])
        # The ordinary create_graph=True API must enter exactly the same VJP.
        avx, = torch.autograd.grad(out, x, v, create_graph=True, retain_graph=True)
        G.gate(label+f"/{recompute}/autograd VJP", bw(vx,avx)==0)
        ag = torch.autograd.grad(avx, targets, u, retain_graph=True)
        G.gate(label+f"/{recompute}/autograd R1 mixed derivatives", all(bw(a,b)==0 for a,b in zip(grads,ag)))
        results.append([out.detach(), vx.detach(), *[a.detach() for a in grads], torch.cuda.get_rng_state()])
    G.gate(label+"/modes bitwise", all(bw(a,b)==0 if a.is_cuda else torch.equal(a,b) for a,b in zip(*results)))


for boundary in ("normal", "fp32_in", "fp32_out"):
    for noise in (False, True):
        for partial in ("all", "frozen", "w2"):
            run_case(boundary, noise, 2, 128, 256, 8, partial)
for cell in ((4, 128, 256, 16), (2, 256, 512, 32), (2, 128, 384, 48)):
    run_case("normal", True, *cell, "all")

# Cross selector row bands (16384 and 65536), and the sm90 hidden-width
# class boundary. Actual arithmetic and replay run on the allocated GPU.
for n in (254,258):
    run_case("normal",False,n,128,256,8,"all")
for n in (62,66):
    run_case("normal",True,n,128,256,32,"all")
run_case("normal",False,2,512,2048,16,"all")

# Mutations and replacement of original state reject before any replay/gradient
# operation. Scalar gains exercise copies made during broadcast preparation.
for mode in (False, True):
    for name in ("W1", "W2", "W3", "input_gain", "residual_gain", "y1", "y2", "cotangent", "replace_activation", "replace_weight"):
        p = make_params(128,256,noise=True)
        ig,rg = make_gains(128,per_channel=False,requires_grad=True)
        ig = ig[:1]
        x = cl(2,128,8,8)
        v = cl(2,128,8,8,seed=1).requires_grad_()
        _,cache = K.ffn_forward_with_cache(x,p,ig,rg,vjp_recompute=mode)
        vx = K.ffn_explicit_vjp(v,cache)
        if name == "replace_activation":
            cache.y1 = clone_slope(cache.y1)
        elif name == "replace_weight":
            from dataclasses import replace
            cache.params = replace(p,W1=p.W1.detach().clone())
        else:
            tensor = (getattr(p,name) if name.startswith("W") else v if name == "cotangent" else getattr(cache,name))
            with torch.no_grad(): slope_tensor(tensor).add_(1)
        with patch.object(ffn,"_vjp_intermediates",side_effect=AssertionError("replay launched")), \
             patch.object(ffn,"_dx",side_effect=AssertionError("gradient launched")):
            try:
                vx.float().sum().backward()
            except RuntimeError as e:
                G.gate(f"{mode}/stale {name} before work", "stale" in str(e) or "modified by an inplace operation" in str(e))
            else:
                G.gate(f"{mode}/stale {name} before work",False)

p = make_params(128,256,noise=True)
ig,rg = make_gains(128,requires_grad=True)
x = cl(2,128,8,8)
v = cl(2,128,8,8,seed=1).requires_grad_()
_,cache = K.ffn_forward_with_cache(x,p,ig,rg,vjp_recompute=True)
vx = K.ffn_explicit_vjp(v,cache)
with patch.object(ffn,"_vjp_intermediates",side_effect=RuntimeError("injected recomputation failure")) as replay:
    try:
        vx.float().sum().backward()
    except RuntimeError as e:
        G.gate("failed recomputation propagates once",str(e)=="injected recomputation failure" and replay.call_count==1)
    else:
        G.gate("failed recomputation propagates once",False)
sys.exit(G.finish())
