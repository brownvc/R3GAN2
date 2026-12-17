#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Regression checks of the kernels' cache keys, slope rule and device guards.
pytest-native (plain asserts) AND runnable as a script (`python tests/pytest_review.py [test_name ...]`; the
structured record goes to $R3GAN2_GATE_RESULTS_DIR through tests/gate_results.script_main).  Model-free
(tests/ffn_fixture: api.FFNParams over raw nn.Parameters).  Architecture-agnostic: the GPU tests take their handles
from the readiness of whatever device is present (api.ready(dev).gemm_bwd / .gconv, ops.blockops) and record
arch / device / hardware_verified in the routes; the three tests of the sm100 grouped-conv module's OWN cache
internals (_pack_keyed / the binding's device guards) are sm100-specific and SKIP (declared) on another
architecture -- the manifest flags this battery skip-ok-elsewhere.  Skips happen only without CUDA / off sm100.

Host: the frozen-operand cache key (operands.frozen_key) sees a REPLACED and a .data-reassigned raw weight,
refuses inference tensors and differentiable gains, and tracks the block configuration; the L2 key and the
grouped-conv module signature see replaced Parameters and have no signature for inference tensors; the fixed-slope
rule (contract.ffn_capability on the descriptor's alpha; validate_ffn_call on a parameter / descriptor
disagreement; sm100 grouped_conv._check_alpha) refuses NaN / Inf / any other slope; the build gate ignores an
earlier launch's failure manifest and keys on the launch identity.
GPU: the pack constants (operands.pack_meta) follow act_gain / centering; the raw-pointer bindings refuse operands
on the CPU / another device (ops/blockops fwd + bwd, normweight bwd; sm100: gconv fprop_act / fprop_slope) and the
Python surfaces refuse BEFORE the binding (the readiness' grouped-conv handle on every architecture, with a spy on
its extension module); the dx GEMM epilogue uses the sign-bit slope rule; the grouped-conv pack key carries the
block configuration (sm100); invalidate_caches covers buffers (sm100) and, through api.invalidate_caches(params)
with a live readiness, reaches the packs keyed on the block's L2 key; the block backward accepts an expanded
(zero-stride) and an NCHW-contiguous gradient alike.
"""
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _ROOT)          # unconditionally first: this tree's R3GAN2.kernels, whatever PYTHONPATH says
sys.path.insert(0, _HERE)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import torch
from gate_results import script_main, skip as _skip

CUDA = torch.cuda.is_available()
_ROUTES = {}


def _arch():
    from readiness_helpers import device_arch
    return device_arch()


def _cpu_block(seed=0, **kw):
    from ffn_fixture import make_params
    return make_params(4, 64, groups=2, noise=False, device="cpu", requires_grad=False, seed=seed, **kw)


def _expect(msgs, fn, exc=RuntimeError):
    """``fn`` must raise ``exc`` whose text contains one of ``msgs``."""
    msgs = (msgs,) if isinstance(msgs, str) else tuple(msgs)
    try:
        fn()
    except exc as ex:
        assert any(m in str(ex) for m in msgs), f"expected one of {msgs!r} in: {ex}"
    else:
        raise AssertionError(f"accepted a call that should fail with one of {msgs!r}")


def _declare(dev, *pairs):
    from ffn_fixture import declare
    from readiness_helpers import record_routes
    r = declare(*pairs)
    record_routes(_ROUTES, dev)
    return r


# ---------------------------------------------------------------- frozen cache key vs Parameter replacement
def test_frozen_key_sees_replaced_parameter():
    from dataclasses import replace
    from R3GAN2.kernels import operands as FO
    p = _cpu_block()
    ig, rg = torch.ones(4), torch.ones(4)
    k0 = FO.frozen_key(p, ig, rg, "key")
    assert k0 is not None and FO.frozen_key(p, ig, rg, "key") == k0          # stable
    with torch.no_grad():
        p.W1.add_(1)                                                          # in-place: version bump
    k1 = FO.frozen_key(p, ig, rg, "key"); assert k1 != k0
    p2 = replace(p, W1=torch.nn.Parameter(torch.randn_like(p.W1), requires_grad=False))   # REPLACED object
    k2 = FO.frozen_key(p2, ig, rg, "key"); assert k2 != k1
    p2.W3.data = torch.randn_like(p2.W3)                                      # .data reassignment (new data_ptr)
    k3 = FO.frozen_key(p2, ig, rg, "key"); assert k3 != k2
    p2.W1.requires_grad_(True)
    with torch.enable_grad():
        assert FO.frozen_key(p2, ig, rg, "key") is None                       # trainable -> never cached
    with torch.no_grad():
        assert FO.frozen_key(p2, ig, rg, "key") is not None
    FO.invalidate_caches(p2); FO.invalidate_caches()


def test_frozen_key_rejects_differentiable_gain():
    from R3GAN2.kernels import operands as FO
    p = _cpu_block()
    ig = torch.ones(4, requires_grad=True)
    with torch.enable_grad():
        assert FO.frozen_key(p, ig, torch.ones(4), "key") is None             # a grad-requiring gain disables it
        assert FO.frozen_key(p, torch.ones(4), ig, "key") is None
    with torch.no_grad():
        assert FO.frozen_key(p, ig, torch.ones(4), "key") is not None
    assert FO.frozen_key(p, torch.ones(4), torch.ones(4), None) is None        # and no cache_key never caches
    FO.invalidate_caches(p)


def test_frozen_key_tracks_block_config():
    from dataclasses import replace
    from R3GAN2.kernels import operands as FO
    p = _cpu_block(centered=(True, False, True), act_gain=1.0)
    ig, rg = torch.ones(4), torch.ones(4)
    k0 = FO.frozen_key(p, ig, rg, "key"); assert k0 is not None and FO.frozen_key(p, ig, rg, "key") == k0
    k1 = FO.frozen_key(replace(p, act_gain=2.0), ig, rg, "key");                   assert k1 != k0
    k2 = FO.frozen_key(replace(p, centered=(True, True, True)), ig, rg, "key");     assert k2 != k0 and k2 != k1
    k3 = FO.frozen_key(replace(p, alpha=0.1), ig, rg, "key");                      assert k3 not in (k0, k1, k2)
    k4 = FO.frozen_key(replace(p, noise=True), ig, rg, "key");                     assert k4 not in (k0, k1, k2, k3)
    try:
        replace(p, act_gain=torch.ones(1)); raised = False                         # a tensor gain is not a block constant
    except RuntimeError:                                                           # UnsupportedOperation (contract.FFNParams)
        raised = True
    assert raised
    FO.invalidate_caches(p)


def test_frozen_key_sees_replaced_raw_weight():
    """A new FFNParams over a replaced raw weight (what the application does when it re-creates a layer) has a
    new key; the old block's entries die with its W2 tensor (no pinning, no aliasing of a recycled id)."""
    from dataclasses import replace
    import gc, weakref
    from R3GAN2.kernels import operands as FO
    p = _cpu_block()
    ig, rg = torch.ones(4), torch.ones(4)
    n_eff, n_keys = len(FO._EFF_CACHE), len(FO._L2_KEYS)
    k0 = FO.frozen_key(p, ig, rg, "key"); assert k0 is not None
    FO._EFF_CACHE.set(p.W2, ("entry", None, None)); FO.l2_key(p)
    assert p.W2 in FO._EFF_CACHE and p.W2 in FO._L2_KEYS
    p2 = replace(p, W2=torch.nn.Parameter(torch.randn_like(p.W2), requires_grad=False))   # replaced raw weight
    k1 = FO.frozen_key(p2, ig, rg, "key"); assert k1 != k0
    assert p2.W2 not in FO._EFF_CACHE
    p2.W2.requires_grad_(True)
    with torch.enable_grad():
        assert FO.frozen_key(p2, ig, rg, "key") is None                       # the NEW weight's trainable flag is seen
    ref = weakref.ref(p.W2)
    del p; gc.collect()
    assert ref() is None and len(FO._EFF_CACHE) == n_eff and len(FO._L2_KEYS) == n_keys   # the entries died with the tensor
    FO.invalidate_caches(p2)


# ---------------------------------------------------------------- inference mode: no version counters, no caching
def test_inference_mode_caches_bypass():
    from R3GAN2.kernels import operands as FO
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    p = _cpu_block()
    with torch.inference_mode():
        ig, rg = torch.ones(4), torch.ones(4)
        assert FO.frozen_key(p, ig, rg, "key") is None                        # inference gains: no version counter
        pi = _cpu_block(seed=1)                                               # inference-tensor weights
        assert FO.frozen_key(pi, torch.ones(4), torch.ones(4), "key") is None
        m = torch.nn.Linear(4, 4)                                             # inference-tensor parameters
        assert GC._module_sig(m) is None
        assert GC._module_sig(FO.l2_key(pi)[0]) is None                       # the block's L2 key over them: no signature
    assert FO.frozen_key(p, torch.ones(4), torch.ones(4), "key") is not None   # outside inference mode: cached
    assert GC._module_sig(FO.l2_key(p)[0]) == ((p.W2._version, p.W2.data_ptr()),)
    FO.invalidate_caches(p); FO.invalidate_caches(pi)


# ---------------------------------------------------------------- NaN never passes a fixed-alpha rule
def test_fixed_alpha_rules_reject_nan_and_other_slopes():
    """The leaky slope is compile-time (contract.FIXED_ALPHA): contract.ffn_capability accepts 0.2 (within 1e-6)
    and refuses NaN / Inf / any other value on the descriptor; validate_ffn_call refuses parameters whose alpha
    disagrees with the descriptor; the sm100 grouped-conv module's own guard refuses NaN / out-of-range / non-numbers."""
    from dataclasses import replace
    from R3GAN2.kernels import contract as C
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    from ffn_fixture import make_params
    p = make_params(64, 128, noise=False, device="cpu", requires_grad=False, seed=2)
    spec = p.spec(8, 16)
    C.ffn_capability(spec); C.ffn_capability(replace(spec, alpha=0.2 + 1e-9))
    assert C.FIXED_ALPHA == 0.2 and spec.alpha == 0.2
    for bad in (float("nan"), float("inf"), -float("inf"), 0.3, 0.0, 0.2 + 1e-5, -0.2):
        _expect("slope", lambda: C.ffn_capability(replace(spec, alpha=bad)), U)
    for bad in (float("nan"), float("inf"), 0.0, -1.0):
        _expect("act_gain", lambda: C.ffn_capability(replace(spec, act_gain=bad)), U)
    xf = torch.zeros(8, 64, 16, 16, dtype=torch.bfloat16)                    # a CPU x: refused on the device rule first,
    _expect("CUDA", lambda: C.validate_ffn_call(xf, p, torch.ones(64), torch.ones(64), spec), U)   # never on the slope
    assert GC._check_alpha(0.2) == 0.2
    for bad in (float("nan"), 2.0, -0.5, "x", None):
        _expect("alpha", lambda: GC._check_alpha(bad), U)


# ---------------------------------------------------------------- gconv module-keyed pack signature sees a replaced Parameter
def test_gconv_module_sig_sees_replaced_parameter():
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    m = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    s0 = GC._module_sig(m)
    assert GC._module_sig(m) == s0
    with torch.no_grad():
        m[0].weight.add_(1)
    s1 = GC._module_sig(m); assert s1 != s0                                   # in-place: version bump
    m[0].weight = torch.nn.Parameter(torch.randn(4, 4))                      # REPLACED object
    s2 = GC._module_sig(m); assert s2 != s1
    m[0].register_buffer("b", torch.zeros(1))                                # structural change: needs invalidation
    GC.invalidate_caches(m)
    assert len(GC._module_sig(m)) == 2
    GC.invalidate_caches()


# ---------------------------------------------------------------- build gate: an earlier attempt's failure manifest
def test_build_gate_ignores_stale_failure_manifest():
    import json, tempfile, time
    from R3GAN2.kernels.build import coordination as C
    env_keys = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    saved = {k: os.environ.get(k) for k in env_keys}

    def set_rank(r):
        for k in env_keys:
            os.environ.pop(k, None)
        os.environ["RANK"] = str(r); os.environ["WORLD_SIZE"] = "2"
    try:
        with tempfile.TemporaryDirectory() as td:
            d = C.Path(td)
            C._publish_build_failure(d, name="x", fingerprint="fp", tag="t", phase="compile", exc=RuntimeError("old attempt"))
            path = C._build_failure_path(d)
            m = json.loads(path.read_text())
            this_launch = dict(m["launch"])
            earlier = dict(this_launch, launcher_pid=this_launch["launcher_pid"] + 1)     # a previous launch on this host
            m["failed_at"] = time.time() - 3600; m["launch"] = earlier; path.write_text(json.dumps(m))
            set_rank(1)                                                       # a strict waiter, no builder in sight
            try:
                C.build_gate("x", d, [], tag="t", timeout=3, fingerprint="fp", source_mtime_check=False)
            except RuntimeError as ex:                                        # KernelBuildFailure is a RuntimeError too
                assert "gave up" in str(ex) and "old attempt" not in str(ex), \
                    f"non-lead rank died on a failure manifest from an earlier attempt: {ex}"   # kept holding for rank 0 instead
            else:
                raise AssertionError("the strict waiter returned instead of timing out")
            m["failed_at"] = time.time(); m["launch"] = this_launch; path.write_text(json.dumps(m))   # this attempt's verdict: raised
            try:
                C.build_gate("x", d, [], tag="t", timeout=3, fingerprint="fp", source_mtime_check=False)
            except C.KernelBuildFailure as ex:
                assert "old attempt" in str(ex)
            else:
                raise AssertionError("a fresh failure manifest was ignored")
            set_rank(0)                                                       # rank 0 claims and clears it
            m["failed_at"] = time.time() - 3600; m["launch"] = earlier; path.write_text(json.dumps(m))
            r = C.build_gate("x", d, [], tag="t", timeout=3, fingerprint="fp", source_mtime_check=False)
            try:
                assert r == "build" and not path.exists()
            finally:
                C._release_build_lock(d, tag="t")
    finally:
        for k in env_keys:
            os.environ.pop(k, None)
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_build_gate_launch_identity():
    from R3GAN2.kernels.build import coordination as C
    import time
    me = C._launch_identity()
    now = time.time()
    other_cluster = dict(me, cluster="slurm:1:2" if me["cluster"] != "slurm:1:2" else "slurm:3:4")
    # same launch: honored no matter how old; another cluster attempt: ignored even if fresh
    assert C._same_launch({"failed_at": now - 86400, "launch": dict(me)}, me, now, 30.0)
    assert not C._same_launch({"failed_at": now, "launch": other_cluster}, me, now, 30.0)
    # same host, another launcher PID (a relaunch inside the same step): an earlier attempt
    assert not C._same_launch({"failed_at": now, "launch": dict(me, launcher_pid=me["launcher_pid"] + 1)}, me, now, 30.0)
    # another host, same cluster-wide attempt: this launch (multi-node)
    if me["cluster"] is not None:
        assert C._same_launch({"failed_at": now - 86400, "launch": dict(me, host="elsewhere", launcher_pid=1)}, me, now, 30.0)
    # a legacy manifest without a launch record falls back to the time window
    assert C._same_launch({"failed_at": now}, me, now, 30.0) and not C._same_launch({"failed_at": now - 3600}, me, now, 30.0)


# ================================================================ GPU (every architecture)
# ---------------------------------------------------------------- the pack constants track gain / centering
def test_pack_meta_key_tracks_gain_and_centering():
    if not CUDA:
        _skip("CUDA")
    from dataclasses import replace
    from R3GAN2.kernels import operands as FO
    from ffn_fixture import make_params
    dev = torch.device("cuda", torch.cuda.current_device())
    CIN, HID = 64, 128
    p = make_params(CIN, HID, noise=False, centered=(False, False, True), act_gain=1.0, device=dev, requires_grad=False)
    m1 = FO.pack_meta(p)
    assert m1["gain2"] == 1.0 and m1["centered"] == (0, 0, 1) and m1["cin"] == CIN and m1["groups"] == 4 and m1["r3"] == CIN
    assert m1["scales"] == (1.0 / math.sqrt(CIN + 1), 1.0 / math.sqrt(32 * 9), 1.0 / math.sqrt(HID)) and m1["w2_shape"] == (HID, 32, 3, 3)
    assert FO.pack_meta(p) is m1                                              # cached per W2 tensor
    p2 = replace(p, act_gain=2.0, centered=(False, True, True))              # config change after first use
    m2 = FO.pack_meta(p2)
    assert m2 is not m1 and m2["gain2"] == 2.0 and m2["centered"] == (0, 1, 1) and m2["scales"][1] == 2.0 / math.sqrt(32 * 9)
    assert FO.pack_meta(p2) is m2 and FO.pack_meta(p) is not m2 and FO.pack_meta(p)["gain2"] == 1.0   # one entry per W2: re-derived per configuration
    FO.invalidate_caches(p); assert p.W2 not in FO._PACK_META


# ---------------------------------------------------------------- raw-pointer bindings refuse cross-device operands
def test_blockops_binding_refuses_cross_device_operands():
    if not CUDA:
        _skip("CUDA")
    from dataclasses import replace
    from R3GAN2.kernels import operands as FO
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    from R3GAN2.kernels.ops import blockops as BO
    from ffn_fixture import make_params
    dev = torch.device("cuda", torch.cuda.current_device())
    p = make_params(64, 128, noise=False, device=dev, requires_grad=False)
    W1f, W2f, W3f = (t.detach().reshape(t.shape[0], -1).contiguous() for t in (p.W1, p.W2, p.W3))
    ig, rg = torch.ones(64, device=dev), torch.ones(64, device=dev)
    ext = BO._ext(dev)
    stats = BO.pack_fwd(W1f, W2f, W3f, ig, rg, cin=64, has_noise=False, centered=(1, 1, 1), scales=(1.0, 1.0, 1.0), gain2=1.0)[5]

    def fwd(**o):
        return ext.fwd(o.get("W1", W1f), o.get("W2", W2f), o.get("W3", W3f), 64, False, [1, 1, 1], [1.0, 1.0, 1.0], 1.0, BO.EPS,
                       o.get("ig", ig), o.get("rg", rg))
    g1, g2, g3 = torch.zeros(128, 64, device=dev), torch.zeros_like(W2f), torch.zeros_like(W3f)

    def bwd(**o):
        return ext.bwd(o.get("W1", W1f), W2f, W3f, o.get("stats", stats), 64, False, [1, 1, 1], [1.0, 1.0, 1.0], 1.0, BO.EPS,
                       o.get("ig", ig), rg, o.get("g1", g1), None, None, g2, o.get("g3", g3), True, True)
    fwd(); bwd()                                                                       # the baseline launches
    _expect("W1: a CUDA tensor is required", lambda: fwd(W1=W1f.cpu()))
    _expect(("W2: a CUDA tensor", "W2: expected a tensor on"), lambda: fwd(W2=W2f.cpu()))
    _expect("ig: expected a tensor on", lambda: fwd(ig=ig.cpu()))
    _expect("rg: expected a tensor on", lambda: fwd(rg=rg.cpu()))
    _expect("stats: expected a tensor on", lambda: bwd(stats=stats.cpu()))
    _expect(("g_w1k: a CUDA tensor", "g_w1k: expected a tensor on"), lambda: bwd(g1=g1.cpu()))
    _expect(("g_w3k: a CUDA tensor", "g_w3k: expected a tensor on"), lambda: bwd(g3=g3.cpu()))
    _expect("ig: expected a tensor on", lambda: bwd(ig=ig.cpu()))
    if torch.cuda.device_count() > 1:                                                  # another GPU: the device rule, not the CUDA rule
        other = torch.device("cuda", (dev.index + 1) % torch.cuda.device_count())
        _expect("expected a tensor on", lambda: fwd(W3=W3f.to(other)))
        _expect("expected a tensor on", lambda: fwd(ig=ig.to(other)))
        _expect("expected a tensor on", lambda: bwd(stats=stats.to(other)))
    # the Python surfaces refuse BEFORE the binding: a CPU raw weight / gain never reaches the extension
    calls = []
    real = ext.fwd
    ext.fwd = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        _expect("", lambda: FO.block_meta(replace(p, W1=torch.nn.Parameter(p.W1.detach().cpu(), requires_grad=False)), ig, rg), U)
        _expect("device", lambda: FO.block_meta(p, ig.cpu(), rg), U)
        _expect("", lambda: BO.pack_fwd(W1f.cpu(), W2f.cpu(), W3f.cpu(), ig.cpu(), rg.cpu(), cin=64, has_noise=False,
                                        centered=(1, 1, 1), scales=(1.0, 1.0, 1.0), gain2=1.0), RuntimeError)
        assert not calls, "an operand on the CPU reached the raw-pointer binding"
    finally:
        ext.fwd = real


def test_normweight_binding_rejects_bad_stats():
    if not CUDA:
        _skip("CUDA")
    from R3GAN2.kernels.ops import normweight as NW
    x = torch.randn(8, 16, device="cuda")
    outs, stats = NW._ext(x.device).fwd([x], [1], [1.0], False, NW.EPS)
    g = torch.ones_like(outs[0])
    for bad_args, msg in (
        (([x], [stats[0].cpu()], [g], [1], [1.0]), ("device", "stats")),
        (([x], [stats[0][:4].contiguous()], [g], [1], [1.0]), "stats"),
        (([x], [stats[0]], [g], [1, 1], [1.0]), "one centered flag"),
    ):
        _expect(msg, lambda: NW._ext(x.device).bwd(*bad_args, False, NW.EPS))
    NW._ext(x.device).bwd([x], [stats[0]], [g], [1], [1.0], False, NW.EPS)


# ---------------------------------------------------------------- the grouped-conv handle refuses BEFORE any launch (every arch)
def test_gconv_surface_refuses_inadmissible_operands_before_any_launch():
    """The readiness' grouped-conv handle (api.ready(dev).gconv, whatever the architecture) raises
    UnsupportedOperation for a CPU / wrong-dtype / wrong-layout / wrong-shape operand, a non-finite alpha and an
    out-of-scope geometry WITHOUT any call into its extension module (a spy wraps every public callable of
    gconv.ext()); an admissible call reaches it and returns bf16 channels_last."""
    if not CUDA:
        _skip("CUDA")
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    from ffn_fixture import make_params, cl
    from readiness_helpers import LaunchSpy
    dev = torch.device("cuda", torch.cuda.current_device())
    p = make_params(64, 128, noise=False, device=dev, seed=3, requires_grad=False)
    r = _declare(dev, ((2, 64, 16, 16), p))
    GC = r.gconv
    x = cl(2, 128, 16, 16, seed=4, device=dev)
    w = (torch.randn(128, 32, 3, 3, device=dev) * 0.05).to(torch.bfloat16)
    assert GC.in_scope(2, 128, 16, 16) and not GC.in_scope(2, 128, 12, 12) and not GC.in_scope(3, 128, 8, 8)
    bad = (lambda: GC.gconv32_act(x, w.cpu(), 0.2), lambda: GC.gconv32_act(x.cpu(), w, 0.2),
           lambda: GC.gconv32_act(x, w.float(), 0.2), lambda: GC.gconv32_act(x, w, float("nan")),
           lambda: GC.gconv32_act(x.contiguous(), w, 0.2),
           lambda: GC.gconv32_act(x[:, :64].contiguous(memory_format=torch.channels_last), w[:64], 0.2),
           lambda: GC.gconv32_act(cl(2, 128, 12, 12, seed=5, device=dev), w, 0.2),
           lambda: GC.gconv32_act(cl(3, 128, 8, 8, seed=6, device=dev), w, 0.2),
           lambda: GC.gconv32_dgrad_slope(x, w, x.cpu(), 0.2), lambda: GC.gconv32_dgrad_slope(x, w, x.float(), 0.2),
           lambda: GC.gconv32_conv_slope(x, w, x.float(), 0.2), lambda: GC.gconv32_conv_slope(x, w, x[:1], 0.2))
    with LaunchSpy(GC.ext()) as spy:
        for fn in bad:
            _expect("", fn, U)
        assert spy.count == 0, f"an inadmissible operand reached the extension ({spy.count} calls)"
    with LaunchSpy(GC.ext()) as spy:
        y = GC.gconv32_act(x, w, 0.2)
        d = GC.gconv32_dgrad_slope(x, w, x, 0.2)
        q = GC.gconv32_conv_slope(x, w, x, 0.2)
        torch.cuda.synchronize()
    assert spy.count >= 3 and all(t.dtype is torch.bfloat16 and t.is_contiguous(memory_format=torch.channels_last)
                                  and tuple(t.shape) == tuple(x.shape) for t in (y, d, q))


def test_gconv_binding_refuses_cross_device_operands():
    """sm100-specific: the sm100 grouped-conv BINDING's own device / alignment / alpha guards and the module's
    pack internals; skips (declared) on another architecture."""
    if not CUDA:
        _skip("CUDA")
    if _arch() != "sm100":
        _skip(f"sm100 GPU (sm100 grouped_conv binding internals; this device is {_arch()})")
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn(2, 128, 16, 16, device=dev).to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
    w = (torch.randn(128, 32, 3, 3, device=dev) * 0.05).to(torch.bfloat16)
    wpk = GC._pack(w)
    ext = GC.ext()
    ext.fprop_act(x, wpk, 0.2); ext.fprop_slope(x, wpk, 0.2, x)                       # the baseline launches
    _expect("CUDA tensors required", lambda: ext.fprop_act(x, wpk.cpu(), 0.2))
    _expect(("CUDA tensors required", "non-CUDA DeviceType"), lambda: ext.fprop_act(x.cpu(), wpk, 0.2))   # the device guard refuses first
    _expect("slope_src", lambda: ext.fprop_slope(x, wpk, 0.2, x.cpu()))
    if torch.cuda.device_count() > 1:
        other = torch.device("cuda", (dev.index + 1) % torch.cuda.device_count())
        _expect("different devices", lambda: ext.fprop_act(x, wpk.to(other), 0.2))
        _expect("slope_src device mismatch", lambda: ext.fprop_slope(x, wpk, 0.2, x.to(other)))
    buf = torch.empty(128 * 288 + 8, device=dev, dtype=torch.bfloat16)
    _expect("16-byte aligned", lambda: ext.fprop_act(x, buf[1:1 + 128 * 288].view(128, 288), 0.2))   # contiguous, offset 2 B
    for bad in (float("nan"), 2.0, -0.5):
        _expect("alpha", lambda: ext.fprop_act(x, wpk, bad))
    # the Python surface refuses BEFORE the binding
    calls = []
    real_act, real_slope = ext.fprop_act, ext.fprop_slope
    ext.fprop_act = lambda *a, **k: calls.append("act") or real_act(*a, **k)
    ext.fprop_slope = lambda *a, **k: calls.append("slope") or real_slope(*a, **k)
    try:
        for bad in (lambda: GC.gconv32_act(x, w.cpu(), 0.2), lambda: GC.gconv32_act(x.cpu(), w, 0.2),
                    lambda: GC.gconv32_act(x, w.float(), 0.2), lambda: GC.gconv32_act(x, w, float("nan")),
                    lambda: GC.gconv32_act(x.contiguous(), w, 0.2), lambda: GC.gconv32_act(x[:, :64].contiguous(memory_format=torch.channels_last), w[:64], 0.2),
                    lambda: GC.gconv32_dgrad_slope(x, w, x.cpu(), 0.2), lambda: GC.gconv32_conv_slope(x, w, x.float(), 0.2)):
            _expect("gconv32", bad, U)
        assert not calls, f"an inadmissible operand reached the binding ({calls})"
        y = GC.gconv32_act(x, w, 0.2)
        assert calls == ["act"] and y.dtype is torch.bfloat16 and y.is_contiguous(memory_format=torch.channels_last)
    finally:
        ext.fprop_act, ext.fprop_slope = real_act, real_slope


# ---------------------------------------------------------------- gemm dx uses the sign-bit rule too (one convention)
def test_gemm_dx_slope_uses_sign_bit():
    """The readiness' dx handle (api.ready(dev).gemm_bwd.dx, every architecture) applies the slope by the SIGN BIT
    of the activation: alpha at planted -0 sites, 1 at +0 sites."""
    if not CUDA:
        _skip("CUDA")
    from ffn_fixture import make_params
    dev = torch.device("cuda", torch.cuda.current_device())
    p = make_params(64, 128, noise=False, device=dev, seed=8, requires_grad=False)
    r = _declare(dev, ((2, 64, 8, 8), p))
    dY = torch.randn(1, 8, 8, 64, device=dev).to(torch.bfloat16)
    W = (torch.randn(64, 64, device=dev) * 0.1).to(torch.bfloat16)
    act = torch.randn(1, 8, 8, 64, device=dev).to(torch.bfloat16)
    act[0, 0, :, :16] = -0.0; act[0, 1, :, :16] = 0.0                        # planted signed zeros
    out = r.gemm_bwd.dx(dY, W, None, act)
    torch.cuda.synchronize()
    ref = (dY.reshape(64, 64).float() @ W.float()).reshape(1, 8, 8, 64) * torch.where(torch.signbit(act.float()), 0.2, 1.0)
    assert out.dtype is torch.bfloat16 and tuple(out.shape) == (1, 8, 8, 64)
    assert ((out.float() - ref).norm() / ref.norm()).item() < 2e-2
    base = (dY.reshape(64, 64).float() @ W.float()).reshape(1, 8, 8, 64)      # the planted rows: -0 -> alpha, +0 -> 1
    r_neg = (out[0, 0, :, :16].float() / base[0, 0, :, :16]).median().item()
    r_pos = (out[0, 1, :, :16].float() / base[0, 1, :, :16]).median().item()
    assert abs(r_neg - 0.2) < 2e-2 and abs(r_pos - 1.0) < 2e-2, (r_neg, r_pos)


# ---------------------------------------------------------------- packs follow the block configuration (sm100 internals)
def test_module_pack_key_carries_block_config():
    if not CUDA:
        _skip("CUDA")
    if _arch() != "sm100":
        _skip(f"sm100 GPU (sm100 grouped_conv pack internals; this device is {_arch()})")
    from dataclasses import replace
    from R3GAN2.kernels import operands as FO
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    from ffn_fixture import make_params
    p = make_params(64, 128, noise=False, centered=(False, False, False), act_gain=1.0, device="cuda", requires_grad=False)
    key1 = FO.l2_key(p); assert isinstance(key1[0], FO.L2Key) and key1[0].parameters() == (p.W2,) and key1[1] is not None
    eff1 = (p.W2 * 1.0).detach().to(torch.bfloat16)                            # "effective weight" at gain 1
    pk1 = GC._pack_keyed(eff1, key1, False)
    p2 = replace(p, act_gain=2.0)                                             # a config change, same parameter versions
    eff2 = (p.W2 * 2.0).detach().to(torch.bfloat16)
    key2 = FO.l2_key(p2); assert key2[0] is key1[0] and key2[1] != key1[1]     # same key object, another config
    pk2 = GC._pack_keyed(eff2, key2, False)
    torch.cuda.synchronize()
    assert pk2 is not pk1 and torch.equal(pk2, GC._pack(eff2))                # re-packed from the new effective weight
    assert GC._pack_keyed(eff2, FO.l2_key(p2), False) is pk2                  # and cached under the new config
    p3 = replace(p2, centered=(False, True, False))                            # centering is part of the key too:
    eff3 = (p.W2 * 2.0 + 1.0).detach().to(torch.bfloat16)                     # the block re-derives its weight and ...
    pk3 = GC._pack_keyed(eff3, FO.l2_key(p3), False); torch.cuda.synchronize()
    assert pk3 is not pk2 and torch.equal(pk3, GC._pack(eff3)) and not torch.equal(pk3, pk2)   # ... gets a fresh pack
    GC.invalidate_caches(key1[0])


# ---------------------------------------------------------------- invalidation covers buffer-backed weights (sm100 internals)
def test_invalidate_caches_covers_buffers():
    if not CUDA:
        _skip("CUDA")
    if _arch() != "sm100":
        _skip(f"sm100 GPU (sm100 grouped_conv pack internals; this device is {_arch()})")
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    m = torch.nn.Module(); m.register_buffer("w", torch.randn(128, 32, 3, 3, device="cuda").to(torch.bfloat16))
    pk1 = GC._pack_keyed(m.w, m, False)
    assert GC._pack(m.w) is pk1 or torch.equal(GC._pack(m.w), pk1)           # tensor-keyed entry populated too
    m.w.data.zero_()                                                          # bypasses the version counter
    assert GC._pack(m.w) is GC._pack(m.w)                                     # (stale, by construction)
    GC.invalidate_caches(m)                                                   # module AND its buffers' tensor entries
    fresh = GC._pack_keyed(m.w, m, False); torch.cuda.synchronize()
    assert fresh is not pk1 and fresh.float().abs().sum().item() == 0.0
    assert GC._pack(m.w).float().abs().sum().item() == 0.0


# ---------------------------------------------------------------- api.invalidate_caches(params) reaches the handle's packs
def test_invalidate_caches_reaches_module_packs():
    """The readiness' grouped-conv handle keyed with the block's l2_key serves a STALE pack after a .data write
    (documented); api.invalidate_caches(params) with the live readiness reaches that pack: the next keyed call is
    bitwise the unkeyed (fresh) one."""
    if not CUDA:
        _skip("CUDA")
    from R3GAN2.kernels import api as K, operands as FO
    from ffn_fixture import make_params, cl, bw
    dev = torch.device("cuda", torch.cuda.current_device())
    p = make_params(64, 128, noise=False, device=dev, seed=9, requires_grad=False)
    r = _declare(dev, ((2, 64, 16, 16), p))
    GC = r.gconv
    key = FO.l2_key(p)                                                       # (L2Key, config): what the L2 ops receive
    x = cl(2, 128, 16, 16, seed=10, device=dev)

    def w():
        return p.W2.detach().to(torch.bfloat16)                              # a FRESH derived weight every call
    try:
        y1 = GC.gconv32_act(x, w(), 0.2, key)
        with torch.no_grad():
            p.W2.data.zero_()                                                # bypasses the version counter
        y2 = GC.gconv32_act(x, w(), 0.2, key)
        torch.cuda.synchronize()
        assert bw(y2, y1) == 0                                               # stale by construction (documented)
        K.invalidate_caches(p)                                               # through the API, the readiness is live
        y3 = GC.gconv32_act(x, w(), 0.2, key)
        y_ref = GC.gconv32_act(x, w(), 0.2, None)
        torch.cuda.synchronize()
        assert bw(y3, y_ref) == 0 and bw(y3, y1) > 0 and y3.float().abs().sum().item() == 0.0   # a zero weight: zero output
    finally:
        K.invalidate_caches()


# ---------------------------------------------------------------- block backward accepts any gradient layout
def test_block_backward_accepts_any_grad_layout():
    if not CUDA:
        _skip("CUDA")
    from R3GAN2.kernels import api as K
    from ffn_fixture import make_params, make_gains, cl, zero_grads
    dev = torch.device("cuda", torch.cuda.current_device())
    p = make_params(1536, 3072, noise=False, device=dev, seed=77)
    ig, rg = make_gains(1536, dev, 78)
    x = cl(8, 1536, 16, 16, seed=79, device=dev).requires_grad_(True)
    _declare(dev, (x, p))
    try:
        out = K.ffn_forward(x, p, ig, rg)
        out.sum().backward()                                                     # zero-stride expanded grad: used to raise
        assert x.grad is not None and bool(torch.isfinite(x.grad.float()).all()) and all(w.grad is not None for w in (p.W1, p.W2, p.W3))
        g_ref = x.grad.clone()
        zero_grads(p)
        x2 = x.detach().clone().requires_grad_(True)
        out2 = K.ffn_forward(x2, p, ig, rg)
        (gx,) = torch.autograd.grad(out2, x2, torch.ones(out2.shape, device=dev, dtype=out2.dtype))   # NCHW-contiguous grad
        assert torch.equal(gx, g_ref)                                             # same values once the layout is normalized
    finally:
        zero_grads(p)
        K.invalidate_caches()


if __name__ == "__main__":
    sys.exit(script_main("pytest_review", globals(), extra=dict(routes=_ROUTES)))
