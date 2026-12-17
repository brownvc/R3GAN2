#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The derived-operand caches of the fused block key on exactly what the operands depend on, and the
device readiness (api.preflight) is keyed per device index and checks every descriptor on the host.

pytest-native (plain asserts) AND runnable as a script (`python tests/pytest_cache_config.py [test_name ...]`; the
structured record goes to $R3GAN2_GATE_RESULTS_DIR through tests/gate_results.script_main).  Model-free
(tests/ffn_fixture: api.FFNParams over raw nn.Parameters; make_params(device="cpu") serves the host tests -- the
frozen key reads identity / version only, never a device).  Architecture-agnostic: the GPU test takes its handles
from the readiness of whatever device is present and records arch / device / hardware_verified in the routes.

Host (no GPU needed):
  * operands.frozen_key is None whenever the frozen-operand cache must not serve: no cache_key; a raw weight or a
    gain that requires grad under grad mode (not under no_grad); an inference tensor (no version counter);
  * it changes with the caller's cache_key, an in-place update (version), a replaced or .data-reassigned weight
    (data_ptr), the block configuration (alpha / act_gain / centering / noise / groups) and the gains' geometry
    (shape / dtype); it is unchanged otherwise (the gains' values and identity, the precision boundary -- the
    operands do not depend on it, the Function applies it -- a new FFNParams over the same tensors, grad mode
    without trainable inputs);
  * operands.pack_meta refuses a CPU raw weight (UnsupportedOperation: nothing is derived on the host, nothing is
    cached) and its per-W2 entry keys on the shapes, the device index and the configuration: a seeded entry is
    served for the same block, and a configuration / shape change misses (proven by the refusal a miss runs into);
  * api.preflight with the capability mocked and the architecture package stubbed (tests/readiness_helpers): ONE
    load per preflight for THAT device, the same Readiness object on every ready() call (device object or string),
    another device index another readiness, an identical preflight of the same device REUSES its readiness, the
    evaluation readiness (training=False) loads no fused-block package and refuses the block entries, a refused
    capability (10.3) loads nothing and drops the earlier readiness, a CPU device is refused, kernel_readiness
    reports arch / hardware_verified (sm80 False);
  * api.preflight checks every descriptor on the host against the rules (contract.ffn_capability /
    resample_capability: resolution, odd batch at 8x8, hidden % 128, slope, act_gain, ratio, channel multiple, an
    unknown descriptor type) BEFORE consulting the handles, then against the handles (in_scope False -> refused
    naming the grouped conv; a wgrad_config / config_for refusal propagates); a failed preflight leaves the device
    NOT ready; valid unlisted descriptors (widths / batches nobody listed) are accepted and recorded in specs.
GPU: the frozen cache's key includes the raw weights' versions on a real declared block (N = 8, r16, no noise):
miss -> hit (no pack launch) -> in-place update -> miss; every served output is bitwise the cache-off route.
"""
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


def _cpu_block(seed=0, **kw):
    """A small api.FFNParams over CPU nn.Parameters (frozen): the key tests read identity / version only."""
    from ffn_fixture import make_params
    return make_params(4, 64, groups=2, noise=False, device="cpu", requires_grad=False, seed=seed, **kw)


def _refused(fn) -> bool:
    from R3GAN2.kernels.errors import UnsupportedOperation
    try:
        fn()
    except UnsupportedOperation:
        return True
    return False


# ---------------------------------------------------------------- HOST: the frozen-operand key
def test_frozen_key_is_none_when_the_cache_must_not_serve():
    from R3GAN2.kernels import operands as FO
    p = _cpu_block()
    ig, rg = torch.ones(4), torch.ones(4)
    assert FO.frozen_key(p, ig, rg, None) is None                              # no cache_key: the cache is off
    assert FO.frozen_key(p, ig, rg, "k") is not None
    p.W1.requires_grad_(True)
    with torch.enable_grad():
        assert FO.frozen_key(p, ig, rg, "k") is None                           # trainable: autograd must see a fresh pack
    with torch.no_grad():
        assert FO.frozen_key(p, ig, rg, "k") is not None                       # frozen for this call
    p.W1.requires_grad_(False)
    for gi, gr in ((torch.ones(4, requires_grad=True), rg), (ig, torch.ones(4, requires_grad=True))):
        with torch.enable_grad():
            assert FO.frozen_key(p, gi, gr, "k") is None                       # a differentiable gain too
        with torch.no_grad():
            assert FO.frozen_key(p, gi, gr, "k") is not None
    with torch.inference_mode():
        igi, rgi = torch.ones(4), torch.ones(4)
        pi = _cpu_block(seed=1)
        assert FO.frozen_key(p, igi, rgi, "k") is None                         # inference gains: no version counter
        assert FO.frozen_key(pi, ig, rg, "k") is None                          # inference-tensor weights
    assert FO.frozen_key(p, igi, rgi, "k") is None and FO.frozen_key(pi, ig, rg, "k") is None   # outside inference mode too
    assert FO.frozen_key(p, ig, rg, "k") is not None


def test_frozen_key_changes_with_key_versions_replacement_and_configuration():
    from dataclasses import replace
    from R3GAN2.kernels import operands as FO
    p = _cpu_block()
    ig, rg = torch.ones(4), torch.ones(4)
    seen = set()

    def fresh(k):
        assert k is not None and k not in seen, "an expected key change did not happen"
        seen.add(k)
        return k
    fresh(FO.frozen_key(p, ig, rg, "k"))
    fresh(FO.frozen_key(p, ig, rg, "k2"))                                      # the caller's key
    fresh(FO.frozen_key(p, ig, rg, ("k", 1)))
    for t in (p.W1, p.W2, p.W3):
        with torch.no_grad():
            t.add_(1.0)                                                          # in-place: version bump
        fresh(FO.frozen_key(p, ig, rg, "k"))
    p.W3.data = torch.randn_like(p.W3)                                         # .data reassignment: new data_ptr
    fresh(FO.frozen_key(p, ig, rg, "k"))
    p2 = replace(p, W1=torch.nn.Parameter(torch.randn_like(p.W1), requires_grad=False))   # a replaced raw weight
    fresh(FO.frozen_key(p2, ig, rg, "k"))
    for cfg in (dict(act_gain=2.0), dict(alpha=0.1), dict(centered=(False, True, True)), dict(centered=(True, True, False)),
                dict(noise=True), dict(groups=4)):
        fresh(FO.frozen_key(replace(p2, **cfg), ig, rg, "k"))                  # the block configuration
    fresh(FO.frozen_key(p2, torch.ones(1), rg, "k"))                           # the gains' geometry ...
    fresh(FO.frozen_key(p2, ig, torch.ones(1), "k"))
    fresh(FO.frozen_key(p2, ig.reshape(1, 4), rg, "k"))
    fresh(FO.frozen_key(p2, ig.double(), rg, "k"))                             # ... and dtype
    assert FO.frozen_key(p2, ig, rg, "k") in seen                              # the same inputs again: the same key


def test_frozen_key_unchanged_otherwise():
    from dataclasses import replace
    from R3GAN2.kernels import operands as FO
    from ffn_fixture import with_boundary
    p = _cpu_block()
    ig, rg = torch.rand(4), torch.rand(4)
    k0 = FO.frozen_key(p, ig, rg, "k")
    assert k0 is not None and FO.frozen_key(p, ig, rg, "k") == k0 and hash(k0) == hash(FO.frozen_key(p, ig, rg, "k"))
    assert isinstance(k0, tuple) and k0[0] == "k"                              # the caller's key leads
    assert FO.frozen_key(p, torch.ones(4), torch.zeros(4), "k") == k0          # the gains' values / identity: the caller's key's business
    assert FO.frozen_key(p, ig.clone(), rg.clone(), "k") == k0
    assert FO.frozen_key(with_boundary(p, "fp32_out"), ig, rg, "k") == k0      # the boundary is the Function's mode, not an operand
    assert FO.frozen_key(with_boundary(p, "fp32_in"), ig, rg, "k") == k0
    assert FO.frozen_key(replace(p), ig, rg, "k") == k0                        # a new FFNParams over the same tensors
    with torch.no_grad():
        assert FO.frozen_key(p, ig, rg, "k") == k0                             # grad mode without trainable inputs
    with torch.enable_grad():
        assert FO.frozen_key(p, ig, rg, "k") == k0
    _ = p.W1.sum() + p.W2.sum() + p.W3.sum()                                   # reads bump nothing
    assert FO.frozen_key(p, ig, rg, "k") == k0


# ---------------------------------------------------------------- HOST: the pack constants
def test_pack_meta_refuses_cpu_weights_and_keys_on_shapes_and_configuration():
    from dataclasses import replace
    from R3GAN2.kernels import operands as FO
    p = _cpu_block()
    FO.invalidate_caches(p)
    assert _refused(lambda: FO.pack_meta(p)) and p.W2 not in FO._PACK_META      # nothing derived, nothing cached on the host
    assert _refused(lambda: FO.block_meta(p, torch.ones(4), torch.ones(4)))
    # an entry seeded under the key pack_meta computes (shapes, device index, configuration) is served for the same block
    key = (tuple(p.W1.shape), tuple(p.W2.shape), tuple(p.W3.shape), p.W1.device.index, FO.config(p))
    meta = {"cin": 4, "sentinel": object()}
    FO._PACK_META.set(p.W2, (key, meta))
    assert FO.pack_meta(p) is meta and FO.pack_meta(replace(p)) is meta
    assert FO.pack_meta(replace(p, boundary="fp32_out")) is meta                # the boundary is not a pack constant
    assert FO.pack_meta(replace(p, W1=torch.nn.Parameter(torch.randn_like(p.W1), requires_grad=False))) is meta   # constants only: a same-shape W1 hits
    # a configuration or shape change misses -> re-derivation, which the CPU weights refuse; the entry survives the refusal
    for change in (dict(act_gain=2.0), dict(alpha=0.1), dict(centered=(False, False, True)), dict(noise=True), dict(groups=4),
                   dict(W3=torch.nn.Parameter(torch.randn(5, 64, 1, 1), requires_grad=False)),
                   dict(W1=torch.nn.Parameter(torch.randn(64, 6, 1, 1), requires_grad=False))):
        assert _refused(lambda: FO.pack_meta(replace(p, **change))), change
        assert FO.pack_meta(p) is meta
    q = replace(p, W2=torch.nn.Parameter(p.W2.detach().clone(), requires_grad=False))    # another W2 tensor: another entry
    assert _refused(lambda: FO.pack_meta(q)) and q.W2 not in FO._PACK_META and FO.pack_meta(p) is meta
    FO.invalidate_caches(p)
    assert p.W2 not in FO._PACK_META and _refused(lambda: FO.pack_meta(p))


# ---------------------------------------------------------------- HOST: the readiness is keyed per device index
def test_preflight_keys_readiness_per_device_index():
    from R3GAN2.kernels import api as K, contract as C
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    from readiness_helpers import fake_arch_preflight, raises, SHARED_OPS
    d0, d1 = torch.device("cuda", 0), torch.device("cuda", 1)     # device OBJECTS only: every device query is stubbed
    with fake_arch_preflight((10, 0)) as rec:
        K._READY.clear()
        r0 = K.preflight(d0, ())
        assert isinstance(r0, C.Readiness) and r0.device == d0 and r0.cc == (10, 0) and r0.arch == rec["arch"] == "sm100"
        assert r0.training and r0.specs == () and r0.dgrad_stats is False and r0.precision == C.precision_snapshot()
        assert K.ready(d0) is r0 and K.ready("cuda:0") is r0 and K.readiness(d0) is r0
        assert rec["load"] == [d0], rec["load"]                                          # loaded ONCE, for THAT device
        assert sorted(n for n, _ in rec["warm"]) == sorted(SHARED_OPS) and all(d == d0 for _, d in rec["warm"])
        for name in ("gemm_fwd", "gemm_bwd", "gconv", "wgrad", "blockops", "normweight", "dbds", "resample"):
            assert getattr(r0, name) is not None, name
        assert callable(r0.config_for) and callable(r0.tile_for)
        r1 = K.preflight(d1, ())
        assert r1 is not r0 and r1.device == d1 and K.ready(d0) is r0 and K.ready(d1) is r1 and rec["load"] == [d0, d1]
        r2 = K.preflight(d0, ())                                       # identical request reuses the readiness
        assert r2 is r0 and K.ready(d0) is r2 and K.ready(d1) is r1 and rec["load"] == [d0, d1]
        st = K.kernel_readiness(d0)
        assert st["ready"] is True and st["arch"] == "sm100" and st["cc"] == (10, 0) and st["hardware_verified"] is True and st["training"]
        n_load = len(rec["load"])
        re_ = K.preflight(d1, (), training=False)                      # the evaluator's readiness: no fused-block package
        assert re_.training is False and re_.gemm_fwd is None and re_.gconv is None and re_.wgrad is None and re_.blockops is None
        assert re_.normweight is not None and re_.resample is not None and len(rec["load"]) == n_load
        assert "evaluation readiness" in raises(U, lambda: re_.require_training("ffn_forward"))
        assert K.kernel_readiness(d1)["training"] is False
    with fake_arch_preflight((8, 0)) as rec:                           # sm80: built blind -> hardware_verified False
        r = K.preflight(d0, ())
        assert r.arch == "sm80" and rec["load"] == [d0] and K.kernel_readiness(d0)["hardware_verified"] is False
    with fake_arch_preflight((10, 3)) as rec:                          # a sibling capability: refused before any load
        old_ready = K._READY[0] = C.Readiness(device=d0, cc=(10, 0), training=True, arch="sm100")
        msg = raises(U, lambda: K.preflight(d0, ()))
        assert "10.3" in msg and "compute capability" in msg and rec["load"] == [] and rec["warm"] == []
        assert K.readiness(d0) is old_ready and K.kernel_readiness(d0)["ready"] is True
        assert K.ready(d0) is old_ready
    with fake_arch_preflight((10, 0)) as rec:
        assert "CUDA" in raises(U, lambda: K.preflight(torch.device("cpu"), ())) and rec["load"] == []


def test_preflight_checks_descriptors_on_the_host():
    """Every descriptor is checked at preflight: the rules first (pure arithmetic), then the loaded handles'
    admissibility; nothing is launched; a failed replacement preserves existing readiness."""
    from dataclasses import replace
    from R3GAN2.kernels import api as K, contract as C
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    from ffn_fixture import make_params
    from readiness_helpers import fake_arch_preflight, raises, stub_handles
    d0 = torch.device("cuda", 0)
    p = make_params(64, 128, noise=False, device="cpu", requires_grad=False, seed=5)
    pn = make_params(1536, 3072, noise=True, device="cpu", requires_grad=False, seed=6, boundary="fp32_in")
    good = (p.spec(8, 16), p.spec(2, 8), p.spec(512, 32), pn.spec(4, 16), replace(p, boundary="fp32_out").spec(6, 48),
            make_params(1032, 1024, noise=False, device="cpu", requires_grad=False, seed=7).spec(2, 64),   # unlisted widths
            C.ResampleSpec(batch=8, channels=64, res=16, ratio=1, up=True, dtype=torch.bfloat16, gain=False, vjp=False),
            C.ResampleSpec(batch=8, channels=64, res=16, ratio=2, up=False, dtype=torch.float32, gain=True, vjp=True))
    bad = (("resolution 12", p.spec(8, 12)), ("batch 3", p.spec(3, 8)), ("batch must be >= 1", p.spec(0, 16)),
           ("multiple of 128", make_params(64, 3040, noise=False, device="cpu", requires_grad=False, seed=8).spec(8, 16)),
           ("multiple of 8", make_params(60, 128, noise=False, device="cpu", requires_grad=False, seed=9).spec(8, 16)),
           ("slope", replace(p, alpha=0.3).spec(8, 16)), ("act_gain", replace(p, act_gain=0.0).spec(8, 16)),
           ("channel ratio 3", C.ResampleSpec(batch=8, channels=64, res=16, ratio=3, up=True, dtype=torch.bfloat16, gain=False, vjp=False)),
           ("multiple of 64", C.ResampleSpec(batch=8, channels=48, res=16, ratio=1, up=True, dtype=torch.bfloat16, gain=False, vjp=False)),
           ("even size", C.ResampleSpec(batch=8, channels=64, res=15, ratio=1, up=False, dtype=torch.bfloat16, gain=False, vjp=False)),
           ("unknown descriptor type", ("not", "a", "descriptor")))
    with fake_arch_preflight((10, 0)) as rec:
        r = K.preflight(d0, good)
        assert r.specs == tuple(good) and K.ready(d0) is r and rec["load"] == [d0]
        for what, spec in bad:
            K._READY[0] = r
            preparation_before = (len(rec["load"]), len(rec["warm"]))
            msg = raises(U, lambda: K.preflight(d0, good + (spec,)))
            assert what in msg, (what, msg)
            assert K.readiness(d0) is r and preparation_before == (len(rec["load"]), len(rec["warm"])), what                            # a failed replacement preserves existing readiness
    before_handles = K.readiness(d0)
    # the handles are consulted after the rules: an in_scope refusal names the grouped conv; a wgrad / GEMM rule refusal propagates
    h = stub_handles(); h["gconv"].in_scope = lambda N, C_, H, W: False
    with fake_arch_preflight((10, 0), handles=h):
        msg = raises(U, lambda: K.preflight(d0, (p.spec(8, 16),)))
        assert "grouped 3x3 kernels do not serve" in msg and K.readiness(d0) is before_handles
        assert "resolution 12" in raises(U, lambda: K.preflight(d0, (p.spec(8, 12),)))   # the rule speaks first
    h = stub_handles()
    h["wgrad"].wgrad_config = lambda N, C_, H, W: (_ for _ in ()).throw(U("stub wgrad refuses this geometry"))
    with fake_arch_preflight((10, 0), handles=h):
        assert "stub wgrad refuses" in raises(U, lambda: K.preflight(d0, (p.spec(8, 16),)))
    h = stub_handles(); h["config_for"] = lambda variant, M, N, K_: (_ for _ in ()).throw(U(f"stub GEMM rule refuses {variant}"))
    with fake_arch_preflight((10, 0), handles=h):
        assert "stub GEMM rule refuses L1" in raises(U, lambda: K.preflight(d0, (p.spec(8, 16),)))
        assert K.readiness(d0) is before_handles
    with fake_arch_preflight((10, 0)):
        r = K.preflight(d0, (), training=False)                            # the evaluation readiness serves no block descriptor
        assert "require training readiness" in raises(U, lambda: K.preflight(d0, (p.spec(8, 16),), training=False))
        assert K.ready(d0) is r
        assert K.preflight(d0, (good[6],), training=False).specs == (good[6],)


# ---------------------------------------------------------------- GPU: the frozen cache follows the weights' versions
def test_gpu_frozen_cache_follows_the_weights_versions():
    if not CUDA:
        _skip("CUDA")
    from R3GAN2.kernels import api as K, operands as FO
    from R3GAN2.kernels.ops import blockops as BO
    from ffn_fixture import make_params, make_gains, cl, cell_of, configure_cells, cache_key, frozen, bw
    from readiness_helpers import record_routes
    dev = torch.device("cuda", torch.cuda.current_device())
    p = frozen(make_params(1536, 3072, noise=False, device=dev, seed=5))
    x = cl(8, 1536, 16, 16, seed=6, device=dev)
    ig, rg = make_gains(1536, dev, 7)
    r = configure_cells(cell_of(x, p))
    record_routes(_ROUTES, dev)
    assert K.ready(dev) is r and cell_of(x, p) in r.specs
    key = cache_key(ig, rg)
    real = BO.pack_fwd
    n = [0]

    def counting(*a, **k):
        n[0] += 1
        return real(*a, **k)
    BO.pack_fwd = counting
    try:
        K.invalidate_caches()
        with torch.no_grad():
            k0 = FO.frozen_key(p, ig, rg, key)
            o0 = K.ffn_forward(x, p, ig, rg, cache_key=key)                     # miss: one pack launch, cached
            assert n[0] == 1 and p.W2 in FO._EFF_CACHE and FO._EFF_CACHE.get(p.W2)[0] == k0
            o1 = K.ffn_forward(x, p, ig, rg, cache_key=key)                     # hit: no pack launch
            assert n[0] == 1 and bw(o0, o1) == 0
            p.W2.mul_(1.05)                                                     # in place: the version moves
            k1 = FO.frozen_key(p, ig, rg, key)
            assert k1 != k0
            o2 = K.ffn_forward(x, p, ig, rg, cache_key=key)                     # miss again
            assert n[0] == 2 and FO._EFF_CACHE.get(p.W2)[0] == k1
            o3 = K.ffn_forward(x, p, ig, rg, cache_key=key)
            assert n[0] == 2 and bw(o2, o3) == 0
            off = K.ffn_forward(x, p, ig, rg, cache_key=None)                   # cache off: the pack inside the Function
            assert n[0] == 3
            o4 = K.ffn_forward(x, p, ig, rg, cache_key=key + (("gain-source", 1),))   # the caller's key changed: miss
            assert n[0] == 4
        torch.cuda.synchronize()
        assert bw(o2, o0) > 0, "the updated weight must change the output"
        assert bw(off, o2) == 0 and bw(o4, o2) == 0, f"served operands differ from the cache-off route ({bw(off, o2)} / {bw(o4, o2)} words)"
    finally:
        BO.pack_fwd = real
        frozen(p, False)
        K.invalidate_caches()


if __name__ == "__main__":
    sys.exit(script_main("pytest_cache_config", globals(), extra=dict(routes=_ROUTES)))
