#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The invalidation EPOCH every tensor- / key-keyed cache of the package checks, and the readiness
identity a pending backward / cache is bound to.

pytest-native (plain asserts) AND runnable as a script (`python tests/pytest_invalidation.py [test_name ...]`; the
structured record goes to $R3GAN2_GATE_RESULTS_DIR through tests/gate_results.script_main).  Model-free
(tests/ffn_fixture).  Architecture-agnostic: the GPU tests take their handles from the readiness of whatever
device is present (api.ready(dev).gconv) and record arch / device / hardware_verified in the routes.  Skips happen
only without CUDA.

Host (fake caches standing in for the grouped-conv weight packs):
  * tensor.cache_epoch() / module_epoch(key) / cache_stamp / invalidate(key=None): the global epoch, a key object's
    epoch and the epochs of the tensors it exposes through parameters() / buffers(); entries die with their key;
  * the tensor-keyed layer (the rule of the sm100 grouped_conv._pack / _pack_dgrad: the tensor + its version + its
    stamp, inference tensors never cached) and the key-object layer (the REAL sm100 grouped_conv._pack_keyed over
    stubbed tensor-keyed packs, CPU tensors): a hit; a .data write (no version bump) served STALE by construction; a
    miss after invalidate_caches(key) / tensor.invalidate(), bitwise the fresh pack afterwards;
  * operands.l2_key: the package-owned key object of a block (one per W2 tensor, dies with it, exposes W2 through
    parameters(), carries the configuration next to it) is what tensor.invalidate bumps;
  * api.invalidate_caches() with NO readiness still bumps the epochs; with a readiness it reaches that readiness'
    grouped-conv surface with the block's L2 key (or None for everything); no surface's invalidate_caches loads an
    extension;
  * a different preflight request yields a NEW Readiness object and an FFNCache produced under the old one is refused by
    ffn_explicit_vjp (identity, not equality: two equal-valued Readiness objects are two readinesses), before any
    operand validation; the evaluation readiness refuses the entry too (Readiness objects constructed directly and
    a fake-CUDA cotangent, tests/readiness_helpers).
GPU (declared blocks at N = 8): a .data mutation -> api.invalidate_caches() -> the block re-derives (bitwise a fresh
block's value), also across a new preflight (the packs live in module singletons, not in the readiness); the
grouped-conv handle used DIRECTLY with the block's l2_key re-packs after invalidate (bitwise the uncached call); a
pending autograd context that retains an older readiness completes after a new preflight with the gradients of a
fresh run, while the older readiness' cache is refused by ffn_explicit_vjp; api.invalidate_caches(params) reaches one
block only.
"""
import gc
import os
import sys
import types
import weakref

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _ROOT)          # unconditionally first: this tree's R3GAN2.kernels, whatever PYTHONPATH says
sys.path.insert(0, _HERE)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import torch
from torch.utils.weak import WeakTensorKeyDictionary
from gate_results import script_main, skip as _skip

from R3GAN2.kernels import tensor as T

CUDA = torch.cuda.is_available()
CIN, HID, N = 1536, 3072, 8
_ROUTES = {}


class _Key:
    """A backend cache key exposing the parameters() / buffers() protocol (like operands.L2Key); weakly
    referenceable."""
    def __init__(self, *ts):
        self.ts = tuple(ts)

    def parameters(self):
        return self.ts

    def buffers(self):
        return ()


class _FakeTensorPack:
    """Stand-in for grouped_conv._pack / _pack_dgrad: the SAME rule (keyed on the tensor object, its version and
    tensor.cache_stamp(w); an inference tensor is never cached) over a CPU pack, counting its builds."""
    def __init__(self, fn):
        self.fn, self.cache, self.builds = fn, WeakTensorKeyDictionary(), 0

    def __call__(self, w, ws=False):
        assert not ws, "this fixture covers the pack-order route"
        ver = T.tensor_version(w)
        hit = self.cache.get(w) if ver is not None else None
        if hit is not None and hit[0] == ver and hit[2] == T.cache_stamp(w):
            return hit[1]
        self.builds += 1
        packed = self.fn(w.to(torch.bfloat16))
        if ver is not None:
            self.cache[w] = (ver, packed, T.cache_stamp(w))
        return packed


def _mutate_without_version_bump(t: torch.Tensor) -> None:
    """The write the version-keyed caches cannot see: `.data` shares the storage but not the version counter."""
    v = t._version
    t.data.add_(1.0)
    assert t._version == v, "premise: a .data write must not bump _version (it does on this torch: the scenario is moot)"


def _bw(a, b) -> int:
    if a is None or b is None:
        return 0 if (a is None and b is None) else 1 << 30
    if a.shape != b.shape or a.dtype != b.dtype:
        return 1 << 30
    v = {torch.bfloat16: torch.int16, torch.float64: torch.int64}.get(a.dtype, torch.int32)
    return int((a.contiguous().view(v) != b.contiguous().view(v)).sum())


def _cpu_block(seed=0):
    from ffn_fixture import make_params
    return make_params(4, 64, groups=2, noise=False, device="cpu", requires_grad=False, seed=seed)


# ================================================================================================= the epoch API
def test_epoch_api_global_and_per_key():
    e0 = T.cache_epoch()
    assert T.invalidate() == e0 + 1 and T.cache_epoch() == e0 + 1
    w = torch.randn(4)
    k = _Key(w)
    assert T.module_epoch(k) == 0 and T.module_epoch(w) == 0 and T.module_epoch(None) == 0
    s0 = T.cache_stamp((k, "cfg"))                          # a (key, config) tuple means its key object
    assert s0 == (T.cache_epoch(), 0)
    assert T.invalidate((k, "cfg")) == 1 and T.module_epoch(k) == 1
    assert T.module_epoch(w) == 1, "the key's parameters() tensors are bumped with it"
    assert T.cache_stamp(k) != s0 and T.cache_stamp((k, "other")) == T.cache_stamp(k)
    assert T.invalidate(w) == 2 and T.module_epoch(w) == 2 and T.module_epoch(k) == 1     # a bare tensor key
    e1 = T.cache_epoch()
    T.invalidate()
    assert T.cache_stamp(k) == (e1 + 1, 1) and T.cache_stamp(w) == (e1 + 1, 2)

    class _Slots:                                           # not weakly referenceable: never cached, epoch 0
        __slots__ = ()
    s = _Slots()
    assert T.invalidate(s) == 0 and T.module_epoch(s) == 0
    n = len(T._KEY_EPOCH)
    del k
    gc.collect()
    assert len(T._KEY_EPOCH) == n - 1                       # the entry died with the key object (no strong refs)
    assert T.module_epoch(_Key(w)) == 0                     # a recycled id() never aliases: a new key starts at 0


def test_fake_pack_caches_miss_after_invalidate():
    """The REAL key-object layer (the sm100 grouped_conv._pack_keyed) over stubbed tensor-keyed packs, and the
    tensor-keyed rule itself, on CPU tensors: hit, stale after a .data write, miss after invalidate_caches(key) /
    the epoch.  (The sm100 module's cache layer is pure Python; this runs on any host.)"""
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    fwd, dgr = _FakeTensorPack(T.pack_gconv), _FakeTensorPack(T.pack_gconv_dgrad)
    saved = (GC._pack, GC._pack_dgrad)
    GC._pack, GC._pack_dgrad = fwd, dgr
    try:
        w = torch.randn(128, 32, 3, 3)
        key = _Key(w)
        for km in ((key, "cfg"), key):                      # the (key, config) form and the bare key object
            GC.invalidate_caches(None)
            p0 = GC._pack_keyed(w, km, False)
            n0 = fwd.builds
            assert GC._pack_keyed(w, km, False) is p0 and fwd.builds == n0            # hit (same sig, same stamp)
            d0 = GC._pack_keyed(w, km, True)
            assert GC._pack_keyed(w, km, True) is d0
            _mutate_without_version_bump(w)
            assert GC._pack_keyed(w, km, False) is p0, "premise: a .data write is invisible to the version signature"
            GC.invalidate_caches(km)                        # bumps the key's epoch (and its parameters')
            p1 = GC._pack_keyed(w, km, False)
            assert p1 is not p0 and torch.equal(p1, T.pack_gconv(w.to(torch.bfloat16))) and fwd.builds == n0 + 1
            d1 = GC._pack_keyed(w, km, True)
            assert d1 is not d0 and torch.equal(d1, T.pack_gconv_dgrad(w.to(torch.bfloat16)))
            assert GC._pack_keyed(w, km, False) is p1
            T.invalidate()                                  # the global epoch: every entry of the process misses once
            p2 = GC._pack_keyed(w, km, False)
            assert p2 is not p1 and torch.equal(p2, p1)
            assert GC._pack_keyed(w, km, False) is p2
        # the tensor-keyed rule itself: the tensor object + version + its own epoch
        q0 = fwd(w)
        assert fwd(w) is q0
        _mutate_without_version_bump(w)
        assert fwd(w) is q0                                 # stale by construction (no version bump)
        T.invalidate(w)
        q1 = fwd(w)
        assert q1 is not q0 and torch.equal(q1, T.pack_gconv(w.to(torch.bfloat16)))
        with torch.no_grad():
            w.add_(1.0)                                     # an ordinary in-place write: the version moves
        assert fwd(w) is not q1
        g0 = dgr(w)
        assert dgr(w) is g0
        T.invalidate(key)                                   # the key's parameters() include w: its tensor entries miss too
        assert dgr(w) is not g0
        # inference tensors: never cached on either layer
        with torch.inference_mode():
            wi = torch.randn(128, 32, 3, 3)
        b = fwd.builds
        a1, a2 = GC._pack_keyed(wi, (key, "cfg"), False), GC._pack_keyed(wi, (key, "cfg"), False)
        assert a1 is not a2 and fwd.builds == b + 2 and torch.equal(a1, a2)
        assert GC._module_sig(_Key(wi)) is None             # a key over inference tensors has no signature
        GC.invalidate_caches(None)
    finally:
        GC._pack, GC._pack_dgrad = saved


def test_l2_key_is_the_block_invalidation_key():
    from dataclasses import replace
    from R3GAN2.kernels import operands as FO
    p = _cpu_block()
    k1, k2 = FO.l2_key(p), FO.l2_key(replace(p))
    assert isinstance(k1, tuple) and isinstance(k1[0], FO.L2Key) and k1[0] is k2[0] and k1[1] == k2[1] == FO.config(p)
    assert k1[0].parameters() == (p.W2,) and k1[0].buffers() == () and T._key_object(k1) is k1[0]
    assert FO.l2_key(replace(p, act_gain=2.0))[0] is k1[0] and FO.l2_key(replace(p, act_gain=2.0))[1] != k1[1]
    assert FO.l2_key(replace(p, W2=torch.nn.Parameter(p.W2.detach().clone(), requires_grad=False)))[0] is not k1[0]
    e, ew = T.module_epoch(k1), T.module_epoch(p.W2)
    assert T.invalidate(k1) == e + 1 and T.module_epoch(k1[0]) == e + 1 and T.module_epoch(p.W2) == ew + 1
    assert T.cache_stamp(k1) == (T.cache_epoch(), e + 1) and T.cache_stamp(k2) == T.cache_stamp(k1)
    kobj = k1[0]
    wref = weakref.ref(p.W2)
    del p, k1, k2
    gc.collect()
    assert wref() is None and kobj.parameters() == () and "dead" in repr(kobj)   # the key outlives nothing: the tensor is gone
    kref = weakref.ref(kobj)
    del kobj
    gc.collect()
    assert kref() is None


def test_invalidation_needs_no_readiness_and_compiles_nothing():
    """With NO readiness api.invalidate_caches() still bumps the global epoch and a block's key epoch; with a
    readiness it reaches that readiness' grouped-conv surface with the block's L2 key (None for everything); the
    sm100 grouped-conv surface's invalidate_caches loads no extension."""
    from R3GAN2.kernels import api as K, contract as C, operands as FO
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    saved = dict(K._READY)
    K._READY.clear()
    p, q = _cpu_block(seed=3), _cpu_block(seed=4)
    d0 = torch.device("cuda", 0)
    try:
        e0 = T.cache_epoch()
        K.invalidate_caches()
        assert T.cache_epoch() == e0 + 1, "api.invalidate_caches() must bump the global epoch with no readiness"
        assert not K._READY                                  # nothing was prepared to invalidate
        key = FO.l2_key(p)
        e = T.module_epoch(key)
        K.invalidate_caches(p)                               # one block: its key's epoch moves, the global one does not
        assert T.module_epoch(key) == e + 1 and T.cache_epoch() == e0 + 1 and not K._READY
        K.invalidate_caches(q)                               # a block never keyed: nothing to do, no error
        assert q.W2 not in FO._L2_KEYS and T.cache_epoch() == e0 + 1
        calls = []                                           # a readiness whose grouped-conv surface records its invalidations
        stub = types.SimpleNamespace(invalidate_caches=lambda key=None: calls.append(key))
        K._READY[0] = C.Readiness(device=d0, cc=(10, 0), training=True, arch="sm100", gconv=stub)
        K.invalidate_caches()
        assert calls == [None] and T.cache_epoch() == e0 + 2
        K.invalidate_caches(p)
        assert calls[-1] is key[0] and T.module_epoch(key) == e + 2
        K.invalidate_caches(p, device=d0)                    # by device: the same surface, through the readiness
        assert calls[-1] is key[0] and len(calls) == 3 and T.module_epoch(key) == e + 3
        K.invalidate_caches(None, device=d0)
        assert calls[-1] is None and len(calls) == 4 and T.cache_epoch() == e0 + 3
        K.invalidate_caches(q, device=d0)                    # never keyed: no surface call
        assert len(calls) == 4 and q.W2 not in FO._L2_KEYS
    finally:
        K._READY.clear()
        K._READY.update(saved)

    def boom(*a, **k):
        raise AssertionError("invalidate_caches loaded an extension")
    saved_ext = GC.ext
    GC.ext = boom
    try:
        GC.invalidate_caches(None)
        GC.invalidate_caches(_Key(torch.randn(2)))
        GC.invalidate_caches(FO.l2_key(p))
        GC.invalidate_caches(FO.l2_key(p)[0])
    finally:
        GC.ext = saved_ext


def test_new_preflight_preserves_captured_cache_readiness():
    """A pending FFNCache is bound to the Readiness OBJECT its forward ran on: after the device's readiness was
    replaced (a new preflight), ffn_explicit_vjp refuses the cache BEFORE validating any operand; identity, not
    equality (two equal-valued Readiness objects are two readinesses); an evaluation readiness refuses the entry;
    no readiness at all refuses it.  Readiness objects constructed directly, a fake-CUDA cotangent."""
    from R3GAN2.kernels import api as K, contract as C
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    from ffn_fixture import make_params, set_precision_policy
    from readiness_helpers import FakeCudaTensor, raises
    d0 = torch.device("cuda", 0)
    p = make_params(64, 128, noise=False, device="cpu", requires_grad=False, seed=11)
    spec = p.spec(2, 8)
    A = C.Readiness(device=d0, cc=(10, 0), training=True, arch="sm100")
    B = C.Readiness(device=d0, cc=(10, 0), training=True, arch="sm100")
    assert A == B and A is not B                                     # equal-valued, distinct objects
    y = torch.zeros(2, 128, 8, 8, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    cache = C.FFNCache(params=p, spec=spec, y1=y, y2=y, input_gain=torch.ones(64), residual_gain=torch.ones(64), ready=A)
    v = FakeCudaTensor.wrap(torch.zeros(2, 64, 8, 8, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last))
    saved = dict(K._READY)
    try:
        set_precision_policy()
        K._READY[0] = A
        msg = raises(U, lambda: K.ffn_explicit_vjp(v, cache))
        assert "another readiness" not in msg and "4-D fp32 CUDA tensor" in msg, msg   # reached the operand validation
        K._READY[0] = B                                              # the device's readiness was replaced
        msg = raises(U, lambda: K.ffn_explicit_vjp(v, cache))
        assert "4-D fp32 CUDA tensor" in msg, msg
        cache_b = C.FFNCache(params=p, spec=spec, y1=y, y2=y, input_gain=torch.ones(64), residual_gain=torch.ones(64), ready=B)
        assert "4-D fp32 CUDA tensor" in raises(U, lambda: K.ffn_explicit_vjp(v, cache_b))   # the current one is accepted
        K._READY[0] = C.Readiness(device=d0, cc=(10, 0), training=False, arch="sm100")
        assert "4-D fp32 CUDA tensor" in raises(U, lambda: K.ffn_explicit_vjp(v, cache_b))
        from dataclasses import replace
        eval_cache = replace(cache_b, ready=K._READY[0])
        assert "evaluation readiness" in raises(U, lambda: K.ffn_explicit_vjp(v, eval_cache))
        K._READY.pop(0, None)
        assert "4-D fp32 CUDA tensor" in raises(U, lambda: K.ffn_explicit_vjp(v, cache_b))
        assert "did not come from ffn_forward_with_cache" in raises(U, lambda: K.ffn_explicit_vjp(v, {"ready": A}))
    finally:
        K._READY.clear()
        K._READY.update(saved)


# ================================================================================================= GPU
def _dev():
    return torch.device("cuda", torch.cuda.current_device())


def _declare(dev, *pairs):
    """api.preflight over the (x, params) pairs (tests/ffn_fixture.declare); returns the Readiness."""
    from ffn_fixture import declare
    from readiness_helpers import record_routes
    r = declare(*pairs)
    record_routes(_ROUTES, dev)
    return r


def _fresh_copy(p):
    """The same block on a FRESH W2 tensor object (a new L2 key, so every backend cache misses): the reference
    value after a mutation."""
    from dataclasses import replace
    from torch import nn
    W2 = nn.Parameter(p.W2.detach().clone(), requires_grad=p.W2.requires_grad)
    return replace(p, W2=W2)


def test_gpu_data_mutation_then_invalidate_gives_the_new_value():
    """W2.data mutated (no version bump: the module-keyed weight pack of the grouped-conv handle is served stale,
    bitwise the old output) -> api.invalidate_caches() -> the next forward is bitwise a fresh block's; the same
    across an identical preflight (readiness is reused; module packs require explicit invalidation)."""
    if not CUDA:
        _skip("CUDA")
    from R3GAN2.kernels import api as K
    from ffn_fixture import make_params, make_gains, cl
    dev = _dev()
    p = make_params(CIN, HID, noise=False, device=dev, seed=21, requires_grad=False)
    ig, rg = make_gains(CIN, device=dev, seed=1)
    x = cl(N, CIN, 8, 8, seed=3, device=dev)
    r1 = _declare(dev, (x, p))
    try:
        K.invalidate_caches()
        with torch.no_grad():
            out0 = K.ffn_forward(x, p, ig, rg)
        g = torch.Generator(device=dev).manual_seed(5)
        p.W2.data.add_(torch.randn(p.W2.shape, generator=g, device=dev))      # no version bump
        with torch.no_grad():
            out1 = K.ffn_forward(x, p, ig, rg)                   # same readiness: stale pack
        torch.cuda.synchronize()
        assert _bw(out1, out0) == 0, "premise: the .data write is invisible to the version-keyed pack (stale hit)"
        r2 = _declare(dev, (x, p))                               # identical request: same readiness and packs
        assert r2 is r1 and K.ready(dev) is r2
        with torch.no_grad():
            out1b = K.ffn_forward(x, p, ig, rg)
        torch.cuda.synchronize()
        assert _bw(out1b, out0) == 0, "premise: a new readiness does not drop the module-level packs (invalidation is required)"
        K.invalidate_caches()
        with torch.no_grad():
            out2 = K.ffn_forward(x, p, ig, rg)
            ref = K.ffn_forward(x, _fresh_copy(p), ig, rg)      # a fresh W2 object: every cache misses
        torch.cuda.synchronize()
        assert _bw(out2, out0) > 0, "the mutated weight must change the output"
        assert _bw(out2, ref) == 0, f"stale transformed weight recovered after invalidate ({_bw(out2, ref)} words)"
    finally:
        K.invalidate_caches()


def test_gpu_direct_grouped_conv_use_outside_the_block():
    """The grouped-conv handle of the readiness called directly with the block's l2_key: the pack and the dgrad
    pack are stale after a .data write of the raw W2, fresh after the handle's invalidate_caches(key) /
    tensor.invalidate(key), bitwise the uncached call."""
    if not CUDA:
        _skip("CUDA")
    from R3GAN2.kernels import operands as FO
    from ffn_fixture import make_params, cl
    dev = _dev()
    p = make_params(CIN, HID, noise=False, device=dev, seed=31, requires_grad=False)
    x_blk = cl(N, CIN, 16, 16, seed=6, device=dev)
    gc_ = _declare(dev, (x_blk, p)).gconv
    km = FO.l2_key(p)
    x = cl(N, HID, 16, 16, seed=7, device=dev)
    src = cl(N, HID, 16, 16, seed=8, device=dev)

    def w():
        return p.W2.detach().to(torch.bfloat16)                  # the derived weight: a FRESH tensor every call
    try:
        a0 = gc_.gconv32_act(x, w(), 0.2, km)
        d0 = gc_.gconv32_dgrad_slope(x, w(), src, 0.2, km)
        q0 = gc_.gconv32_conv_slope(x, w(), src, 0.2, km)
        p.W2.data.add_(torch.randn(p.W2.shape, device=dev))
        a1 = gc_.gconv32_act(x, w(), 0.2, km)
        d1 = gc_.gconv32_dgrad_slope(x, w(), src, 0.2, km)
        torch.cuda.synchronize()
        assert _bw(a1, a0) == 0 and _bw(d1, d0) == 0, "premise: the key-object packs are served stale after a .data write"
        gc_.invalidate_caches(km)
        a2 = gc_.gconv32_act(x, w(), 0.2, km)
        d2 = gc_.gconv32_dgrad_slope(x, w(), src, 0.2, km)
        q2 = gc_.gconv32_conv_slope(x, w(), src, 0.2, km)
        a_ref = gc_.gconv32_act(x, w(), 0.2, None)
        d_ref = gc_.gconv32_dgrad_slope(x, w(), src, 0.2, None)
        q_ref = gc_.gconv32_conv_slope(x, w(), src, 0.2, None)
        torch.cuda.synchronize()
        assert _bw(a2, a0) > 0 and _bw(a2, a_ref) == 0 and _bw(d2, d_ref) == 0 and _bw(q2, q_ref) == 0 and _bw(q2, q0) > 0
        # tensor.invalidate(key) alone (what api.invalidate_caches(params) reaches through the key) works too
        p.W2.data.add_(torch.randn(p.W2.shape, device=dev))
        a3 = gc_.gconv32_act(x, w(), 0.2, km)
        assert _bw(a3, a2) == 0                                  # stale again
        T.invalidate(km)
        a4 = gc_.gconv32_act(x, w(), 0.2, km)
        a4_ref = gc_.gconv32_act(x, w(), 0.2, None)
        torch.cuda.synchronize()
        assert _bw(a4, a4_ref) == 0 and _bw(a4, a2) > 0
    finally:
        gc_.invalidate_caches(km)


def test_gpu_pending_context_and_cache_keep_older_readiness():
    """A forward recorded under readiness A; a new preflight (readiness B) + invalidate; the pending backward
    completes on A (ctx.ready) with exactly the gradients a fresh forward / backward on B computes, and the FFNCache
    produced under A is refused by ffn_explicit_vjp while a cache produced under B is served."""
    if not CUDA:
        _skip("CUDA")
    from R3GAN2.kernels import api as K
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    from ffn_fixture import make_params, make_gains, cl, zero_grads, grads_of, NoiseCapture
    from readiness_helpers import raises
    dev = _dev()
    p = make_params(CIN, HID, noise=False, device=dev, seed=23, requires_grad=True)
    ig, rg = make_gains(CIN, device=dev, seed=3)
    x = cl(N, CIN, 8, 8, seed=9, device=dev)
    v = cl(N, CIN, 8, 8, seed=10, device=dev)
    A = _declare(dev, (x, p))
    try:
        K.invalidate_caches()
        out = K.ffn_forward(x, p, ig, rg)                        # pending context retains A
        assert getattr(out.grad_fn, "ready", None) is A
        with torch.no_grad(), NoiseCapture(N * 64):
            out_c, cache_a = K.ffn_forward_with_cache(x, p, ig, rg)
        assert cache_a.ready is A
        # A genuinely different successful request replaces readiness; repeated identical requests reuse it.
        B = K.preflight(dev, (*A.specs, p.spec(N * 2, 8)))
        K.invalidate_caches()
        assert B is not A and K.ready(dev) is B
        old_vx = K.ffn_explicit_vjp(v, cache_a)
        assert old_vx.grad_fn.ready is A
        out.float().sum().backward()                             # completes on A
        torch.cuda.synchronize()
        g_old = grads_of(p)
        assert all(g is not None and bool(torch.isfinite(g).all()) for g in g_old)
        zero_grads(p)
        out2 = K.ffn_forward(x, p, ig, rg)                       # a fresh run on B
        assert getattr(out2.grad_fn, "ready", None) is B
        out2.float().sum().backward()
        torch.cuda.synchronize()
        g_new = grads_of(p)
        assert _bw(out2.detach(), out.detach()) == 0
        assert all(_bw(a, b) == 0 for a, b in zip(g_old, g_new)), "the pending backward on the older readiness differs from a fresh run"
        with torch.no_grad():
            out_b, cache_b = K.ffn_forward_with_cache(x, p, ig, rg)
            vx = K.ffn_explicit_vjp(v, cache_b)                  # the current readiness' cache: served
        torch.cuda.synchronize()
        assert cache_b.ready is B and tuple(vx.shape) == tuple(x.shape) and bool(torch.isfinite(vx.float()).all())
        assert _bw(out_b, out_c) == 0 and _bw(old_vx, vx) == 0
    finally:
        zero_grads(p)
        K.invalidate_caches()


def test_gpu_per_block_invalidation_through_the_api_with_a_live_readiness():
    """api.invalidate_caches(params) reaches the handle caches keyed on the block's L2 key while a readiness is
    live, and the epoch makes the block's packs miss for that block only."""
    if not CUDA:
        _skip("CUDA")
    from R3GAN2.kernels import api as K, operands as FO
    from ffn_fixture import make_params, make_gains, cl
    dev = _dev()
    p = make_params(CIN, HID, noise=False, device=dev, seed=24, requires_grad=False)
    q = make_params(CIN, HID, noise=False, device=dev, seed=25, requires_grad=False)
    ig, rg = make_gains(CIN, device=dev, seed=4)
    x = cl(N, CIN, 8, 8, seed=10, device=dev)
    _declare(dev, (x, p), (x, q))
    try:
        K.invalidate_caches()
        with torch.no_grad():
            out_p = K.ffn_forward(x, p, ig, rg)
            out_q = K.ffn_forward(x, q, ig, rg)
        key_p, key_q = FO.l2_key(p)[0], FO.l2_key(q)[0]
        e_q = T.module_epoch(key_q)
        g = torch.Generator(device=dev).manual_seed(8)
        p.W2.data.add_(torch.randn(p.W2.shape, generator=g, device=dev))
        K.invalidate_caches(p)                                   # one block: its key's epoch moves, q's does not
        assert T.module_epoch(key_p) >= 1 and T.module_epoch(key_q) == e_q
        with torch.no_grad():
            out_p2 = K.ffn_forward(x, p, ig, rg)
            ref = K.ffn_forward(x, _fresh_copy(p), ig, rg)
            out_q2 = K.ffn_forward(x, q, ig, rg)
        torch.cuda.synchronize()
        assert _bw(out_p2, ref) == 0 and _bw(out_p2, out_p) > 0 and _bw(out_q2, out_q) == 0
    finally:
        K.invalidate_caches()


if __name__ == "__main__":
    sys.exit(script_main("pytest_invalidation", globals(), extra=dict(routes=_ROUTES)))
