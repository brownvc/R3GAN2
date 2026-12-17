#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Regression checks of preflight, the module and operand cache keys and the test manifest, and the
architecture table's exactness.  pytest-native (plain asserts) AND runnable as a script
(`python tests/pytest_review2.py [test_name ...]`; the structured record goes to $R3GAN2_GATE_RESULTS_DIR through
tests/gate_results.script_main).  Model-free: the import blocker of tests/pytest_model_independence.py is
installed at the top, so the application's model modules and its installer cannot be imported by anything below.
Architecture-agnostic; the one test of the sm100 grouped-conv module's own pack cache is sm100-specific and SKIPS
(declared) on another architecture (the manifest flags this battery skip-ok-elsewhere).

Covered: contract.arch_of is the EXACT capability table (the six entries; 10.3 / 10.7 / 9.1 / 12.1 / 8.7 / 7.5
raise UnsupportedOperation naming the capability) and api.preflight with the capability mocked to 10.3 refuses
BEFORE importing any architecture package (importlib.import_module fails loudly if reached, torch's extension
loader is spied, the module table is diffed) and leaves the device NOT ready -- the target of mutation m6 of
tests/mutation_check.py; api.preflight validates the architecture package's ArchOps surface at load (a missing /
non-callable member of gemm_fwd / gemm_bwd / gconv / wgrad is an UnsupportedOperation naming it, a package that
declares dgrad_stats must expose gconv32_dgrad_slope_stats, a non-ArchOps or another package's ArchOps is refused,
a load failure propagates unchanged and leaves the device NOT ready; tests/readiness_helpers stubs); every
production module imports in a fresh interpreter on its own (pkgutil walk of R3GAN2.kernels minus tests / tools --
every architecture package included); the module slot table (tensor.module_slots, behind the sm100
grouped_conv._module_sig) sees a replaced child module at any depth and pins the current children; the
frozen-operand key (operands.frozen_key) sees a replaced raw weight and follows the application's cache_key (an
alpha-only edit of a gain source is seen through the key); adding / removing a slot needs invalidate_caches;
tests/batteries.txt names every battery of this directory and run_all.sh lists every one of them (dry run, quick
and full forms, option parsing); pytest_review.py runs cleanly as a script.
"""
import os
import subprocess
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _ROOT)          # unconditionally first: this tree's R3GAN2.kernels, whatever PYTHONPATH says
sys.path.insert(0, _HERE)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
from pytest_model_independence import install_blocker, runtime_module_names   # noqa: E402
install_blocker()
import torch
from gate_results import script_main, skip as _skip

CUDA = torch.cuda.is_available()
_ROUTES = {}
EXPECTED_ARCHS = {(8, 0): "sm80", (8, 6): "sm86", (8, 9): "sm89", (9, 0): "sm90", (10, 0): "sm100", (12, 0): "sm120"}
REFUSED_CCS = ((10, 3), (10, 7), (9, 1), (12, 1), (8, 7), (7, 5), (8, 1), (11, 0))


def _raises(exc, fn):
    try:
        fn()
    except exc as ex:
        return str(ex)
    raise AssertionError(f"{getattr(fn, '__name__', 'call')} did not raise {exc.__name__}")


def _arch():
    from readiness_helpers import device_arch
    return device_arch()


# ---------------------------------------------------------------- the architecture table is EXACT (mutation m6)
def test_arch_of_is_exact_capability():
    """contract.arch_of returns the package of each of the six table entries (as any 2-sequence of numbers) and
    raises UnsupportedOperation, naming the capability, for every sibling / unknown capability -- nothing is
    inferred from the major.  api.preflight with the capability mocked to 10.3 raises BEFORE importing any
    architecture package (importlib.import_module fails loudly if reached; the extension loader is spied; the
    module table is diffed) and leaves the device NOT ready, dropping an earlier readiness."""
    from R3GAN2.kernels import api as K, contract as C
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    from readiness_helpers import fake_arch_preflight
    assert dict(C.ARCHS) == EXPECTED_ARCHS, dict(C.ARCHS)
    for cc, arch in EXPECTED_ARCHS.items():
        assert C.arch_of(cc) == arch and C.arch_of(list(cc)) == arch and C.arch_of((float(cc[0]), float(cc[1]))) == arch, cc
    for cc in REFUSED_CCS:
        msg = _raises(U, lambda: C.arch_of(cc))
        assert f"{cc[0]}.{cc[1]}" in msg and "compute capability" in msg and "sibling" in msg, (cc, msg)
    assert (10, 3) not in C.ARCHS and C.ARCHS.get((10, 3)) is None
    dev = torch.device("cuda", 0)                                       # an index: api._device consults no device for it
    for cc in ((10, 3), (10, 7), (9, 1), (12, 1), (8, 7)):
        # tests/readiness_helpers.fake_arch_preflight: the capability mocked to ``cc`` (no package: arch None), so
        # importlib.import_module fails LOUDLY for any R3GAN2.kernels.sm* name, the shared ops' warms are stubbed (a
        # preflight that wrongly accepted the capability would run on to the package import and hit the guard,
        # never a build), torch's extension loader is spied and the precision policy is set (the only possible
        # refusal is the capability's)
        with fake_arch_preflight(cc) as rec:
            assert rec["arch"] is None
            old_ready = K._READY[0] = C.Readiness(device=dev, cc=(10, 0), training=True, arch="sm100")
            before = set(sys.modules)
            msg = _raises(U, lambda: K.preflight(dev, ()))
            assert f"{cc[0]}.{cc[1]}" in msg and "compute capability" in msg, (cc, msg)
            assert rec["load"] == [] and rec["warm"] == [], (cc, rec)      # refused before any warm / load
            leaked = sorted(m for m in set(sys.modules) - before if m.startswith("R3GAN2.kernels.sm"))
            assert not leaked, f"preflight imported {leaked} before refusing {cc}"
            assert K.readiness(dev) is old_ready and K.kernel_readiness(dev)["ready"] is True, cc   # the earlier readiness is dropped


def test_preflight_validates_the_arch_ops_surface():
    """api.preflight loads the architecture package for the device and validates every operation the fused block
    calls: a complete ArchOps surface is accepted (Readiness carries its handles, dgrad_stats as declared); a
    missing / non-callable member is an UnsupportedOperation naming it; a package declaring dgrad_stats must expose
    gconv32_dgrad_slope_stats; a non-ArchOps return or another package's ArchOps is refused; a load failure
    propagates unchanged (no substitute) and leaves the device NOT ready."""
    from R3GAN2.kernels import api as K, contract as C
    from R3GAN2.kernels.errors import UnsupportedOperation as U
    from readiness_helpers import arch_ops_of, fake_arch_preflight, stub_handles
    dev = torch.device("cuda", 0)
    with fake_arch_preflight((9, 0)) as rec:
        r = K.preflight(dev, ())
        assert r.arch == "sm90" and rec["load"] == [dev] and r.dgrad_stats is False and K.ready(dev) is r
        assert r.gemm_fwd is not None and r.gemm_bwd is not None and r.gconv is not None and r.wgrad is not None
    for surface, member in (("gemm_fwd", "l1"), ("gemm_fwd", "l1n"), ("gemm_fwd", "l3"), ("gemm_bwd", "dx"),
                            ("gconv", "gconv32_act"), ("gconv", "gconv32_dgrad_slope"), ("gconv", "gconv32_conv_slope"),
                            ("gconv", "in_scope"), ("gconv", "invalidate_caches"), ("wgrad", "gconv_wgrad"), ("wgrad", "wgrad_config")):
        h = stub_handles(); delattr(h[surface], member)
        with fake_arch_preflight((10, 0), handles=h):
            msg = _raises(U, lambda: K.preflight(dev, ()))
            assert member in msg and "lacks" in msg, (surface, member, msg)
            assert K.readiness(dev) is None
        h = stub_handles(); setattr(h[surface], member, 3)                             # present but not callable
        with fake_arch_preflight((10, 0), handles=h):
            assert member in _raises(U, lambda: K.preflight(dev, ())), (surface, member)
    h = stub_handles(dgrad_stats=True)                                                 # declares the fused stats ...
    with fake_arch_preflight((9, 0), handles=h):
        assert "gconv32_dgrad_slope_stats" in _raises(U, lambda: K.preflight(dev, ()))   # ... but lacks the member
    h["gconv"].gconv32_dgrad_slope_stats = lambda *a, **k: None
    with fake_arch_preflight((9, 0), handles=h):
        assert K.preflight(dev, ()).dgrad_stats is True
    for cf, tf in (("config_for", 3), ("tile_for", None)):
        h = stub_handles(); h[cf] = tf
        with fake_arch_preflight((10, 0), handles=h):
            assert "config_for and tile_for" in _raises(U, lambda: K.preflight(dev, ()))
    with fake_arch_preflight((10, 0), load=lambda device: types.SimpleNamespace(arch="sm100")):
        assert "not the ArchOps" in _raises(U, lambda: K.preflight(dev, ())) and K.readiness(dev) is None
    with fake_arch_preflight((10, 0), load=lambda device: arch_ops_of("sm90", stub_handles())):
        assert "not the ArchOps of 'sm100'" in _raises(U, lambda: K.preflight(dev, ())) and K.readiness(dev) is None

    def boom(device):
        raise RuntimeError("boom (a build failure)")
    with fake_arch_preflight((10, 0), load=boom):
        old_ready = K._READY[0] = C.Readiness(device=dev, cc=(10, 0), training=True, arch="sm100")
        assert "boom" in _raises(RuntimeError, lambda: K.preflight(dev, ()))
        assert K.readiness(dev) is old_ready and K.kernel_readiness(dev)["ready"] is True


# ---------------------------------------------------------------- every production module imports on its own
def _fresh_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = _ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_VISIBLE_DEVICES"] = ""           # host-only: importing must touch no device and build nothing
    env["TORCHDYNAMO_DISABLE"] = "1"
    env.pop("R3GAN2_GATE_RESULTS_DIR", None)
    return env


def test_every_module_imports_alone_in_a_fresh_process():
    """Every runtime module of R3GAN2.kernels (pkgutil walk, tests / tools excluded; every architecture package
    included) imports in a fresh interpreter on its own (no import cycle, no device query, no build at import)."""
    env = _fresh_env()
    mods = runtime_module_names()
    assert len(mods) >= 50 and {"R3GAN2.kernels.api", "R3GAN2.kernels.contract", "R3GAN2.kernels.ffn", "R3GAN2.kernels.operands",
                                "R3GAN2.kernels.sm100.grouped_conv", "R3GAN2.kernels.sm89.grouped_conv",
                                "R3GAN2.kernels.sm90.gemm_forward", "R3GAN2.kernels.sm120.grouped_wgrad"} <= set(mods)
    code = "import importlib, sys; importlib.import_module(sys.argv[1]); print('imported', sys.argv[1])"
    bad = []
    for i in range(0, len(mods), 8):                                          # 8 interpreters at a time
        procs = [(m, subprocess.Popen([sys.executable, "-c", code, m], env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True)) for m in mods[i:i + 8]]
        for m, p in procs:
            out, _ = p.communicate(timeout=600)
            if p.returncode != 0 or f"imported {m}" not in out:
                bad.append(f"{m}: rc={p.returncode}\n" + "\n".join(out.strip().splitlines()[-6:]))
    assert not bad, "\n\n".join(bad)


# ---------------------------------------------------------------- module-keyed caches follow a replaced submodule
class _Leaf(torch.nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.Weight = torch.nn.Parameter(torch.randn(n))


class _Owner(torch.nn.Module):          # the Parameter lives in a CHILD module (a layer that owns a weight module)
    def __init__(self):
        super().__init__()
        self.Weight = _Leaf()


def test_gconv_module_sig_sees_replaced_child_module():
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    m = _Owner()
    s0 = GC._module_sig(m)
    assert GC._module_sig(m) == s0
    old = m.Weight
    m.Weight = _Leaf()                                                        # whole-child replacement, no invalidate
    s1 = GC._module_sig(m)
    assert s1 != s0 and s1[0][1] == m.Weight.Weight.data_ptr() and s1[0][1] != old.Weight.data_ptr()
    d, n = GC._module_slots(m)[0]
    assert d is m.Weight._parameters and n == "Weight"                      # the slot table was rebuilt
    m.Weight.Weight = torch.nn.Parameter(torch.randn(4))                     # and still sees a replaced Parameter
    assert GC._module_sig(m) != s1
    GC.invalidate_caches(m)


def test_gconv_pack_keyed_repacks_after_child_replacement():
    """sm100-specific (the sm100 grouped-conv module's own pack cache); skips (declared) elsewhere."""
    if not CUDA:
        _skip("CUDA")
    if _arch() != "sm100":
        _skip(f"sm100 GPU (sm100 grouped_conv pack internals; this device is {_arch()})")
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    from readiness_helpers import record_routes
    dev = torch.device("cuda", torch.cuda.current_device())
    record_routes(_ROUTES, dev)
    m = _Owner().to(dev)
    w_old = torch.randn(128, 32, 3, 3, device=dev).to(torch.bfloat16)
    p_old = GC._pack_keyed(w_old, m, False)
    assert GC._pack_keyed(w_old, m, False) is p_old                          # hit within the same signature
    m.Weight = _Leaf().to(dev)                                               # the derived weight changes with it
    w_new = torch.randn(128, 32, 3, 3, device=dev).to(torch.bfloat16)
    p_new = GC._pack_keyed(w_new, m, False)
    torch.cuda.synchronize()
    assert torch.equal(p_new, torch.take(w_new, GC._direct_idx(128, False, dev))) and not torch.equal(p_new, p_old)
    assert torch.equal(GC._pack_keyed(w_new, m, True), GC._pack_dgrad(w_new))
    GC.invalidate_caches(m)


def test_slot_table_and_frozen_key_see_replacements_at_any_depth():
    """Two halves of one contract.  The shared slot table (tensor.module_slots, behind every module-keyed backend
    cache) sees a replaced submodule at ANY depth: the table is rebuilt, the new leaf's tensor is keyed and the old
    one is gone.  And the API's frozen-operand key (operands.frozen_key on an api.FFNParams -- there is no module
    tree any more) sees a replaced raw weight: a new FFNParams over a new nn.Parameter is a new key, and a
    trainable replacement is not cacheable at all."""
    import weakref
    from R3GAN2.kernels.tensor import module_slots
    cache = weakref.WeakKeyDictionary()
    blk = torch.nn.Module(); blk.L = _Owner()                                # blk -> L -> Weight -> Parameter
    e0 = module_slots(blk, cache)
    assert module_slots(blk, cache) is e0
    old = blk.L.Weight.Weight
    blk.L.Weight = _Leaf()                                                    # grandchild replaced (the FFN shape)
    e1 = module_slots(blk, cache)
    slots = [d.get(n) for d, n in e1[3]]                                    # identity checks: Tensor.__eq__ is elementwise
    assert e1 is not e0 and any(t is blk.L.Weight.Weight for t in slots) and not any(t is old for t in slots)
    deep = torch.nn.Module(); deep.A = torch.nn.Module(); deep.A.L = _Owner()   # deep -> A -> L -> Weight -> Parameter
    d0 = module_slots(deep, cache)
    deep.A.L.Weight = _Leaf()
    d1 = module_slots(deep, cache)
    assert d1 is not d0 and any(t is deep.A.L.Weight.Weight for t in (d.get(n) for d, n in d1[3]))
    from dataclasses import replace
    from R3GAN2.kernels import api as K, operands as FO
    from ffn_fixture import make_params, make_gains, cache_key, frozen
    p = frozen(make_params(8, 64, noise=False, device="cpu", seed=1))
    ig, rg = make_gains(8, "cpu", 1)
    key = cache_key(ig, rg)
    k0 = FO.frozen_key(p, ig, rg, key); assert k0 is not None and FO.frozen_key(p, ig, rg, key) == k0
    p2 = replace(p, W2=torch.nn.Parameter(p.W2.detach().clone(), requires_grad=False))   # the raw L2 weight replaced
    k1 = FO.frozen_key(p2, ig, rg, key); assert k1 != k0
    p2.W2.requires_grad_(True)
    with torch.enable_grad():
        assert FO.frozen_key(p2, ig, rg, key) is None                          # the NEW leaf's trainable weight is seen
    K.invalidate_caches(p); K.invalidate_caches(p2)


def test_module_slot_table_pins_the_current_children():
    """id() reuse: a replaced submodule must not alias the cached tree when the old one was freed first."""
    from R3GAN2.kernels.tensor import module_slots
    import weakref
    cache = weakref.WeakKeyDictionary()
    m = _Owner()
    e0 = module_slots(m, cache)
    old_ref = weakref.ref(m.Weight)
    del m.Weight                                                              # old child freed if nothing pins it
    m.Weight = _Leaf()
    assert old_ref() is not None                                              # pinned by the table: no id() aliasing
    e1 = module_slots(m, cache)
    assert e1 is not e0 and e1[0][0][0] is m.Weight._parameters


# ---------------------------------------------------------------- alpha-only edits reach the frozen-operand key
def test_frozen_key_tracks_gain_source_edits_through_cache_key():
    """The application's cache_key contract: the key -- the (data_ptr, _version) of every gain SOURCE
    (the bounded alphas) -- changes on an in-place edit, a .data reassignment, a replaced tensor and a state-dict
    load (copy_), and the frozen-operand key follows it (only its cache_key part moves); settled sources keep the
    key; group_gains is bitwise the plain formula."""
    from R3GAN2.kernels import api as K, operands as FO
    from ffn_fixture import make_params, cache_key, frozen, group_gains
    p = frozen(make_params(8, 64, noise=False, device="cpu", seed=2))
    a, b = torch.tensor([0.1, -0.2, 0.3, 2.0, 0.5, 0.5, 0.5, 0.5]), torch.full((8,), 0.5)
    with torch.no_grad():
        def key():
            ig, rg = group_gains([a, b], 1)                                    # block 1: ig = rsqrt(1 + tanh(a)^2), rg = tanh(b)
            return FO.frozen_key(p, ig, rg, cache_key(a, b))
        assert torch.equal(group_gains([a, b], 1)[1], torch.tanh(b))            # bitwise the original computation
        k0 = key(); assert k0 is not None and key() == k0                      # settled: no edit, no change
        b.add_(0.25); k1 = key(); assert k1 != k0 and k1[1:] == k0[1:]          # an alpha-only in-place edit: _version moves
        a.data = torch.zeros(8); k2 = key(); assert k2 != k1 and k2[1:] == k1[1:]   # .data reassignment (new data_ptr)
        a = torch.ones(8); k3 = key(); assert k3 != k2 and k3[1:] == k2[1:]     # replaced source tensor
        b.copy_(torch.full((8,), 0.7)); k4 = key(); assert k4 != k3             # load_state_dict copies in place
        assert key() == k4                                                     # settled again
    K.invalidate_caches(p)


def test_slot_table_add_remove_needs_invalidate():
    """Adding / removing a Parameter or buffer of an EXISTING key module is the documented structural change of the
    module-keyed backend caches (the sm100 grouped_conv._module_sig): the slot table does not see it until
    invalidate_caches(); after that the new slot is keyed and a removed one is gone.  The API's frozen-operand key
    has no slot table: it is a fixed-length tuple over the three raw weights, the gains' geometry, the block
    configuration and the caller's cache_key -- another configuration (a new FFNParams over the same tensors) or
    another gain geometry is another key, and invalidate_caches(params) drops the block's derived-operand entries."""
    from R3GAN2.kernels.sm100 import grouped_conv as GC
    m = _Owner(); s0 = GC._module_sig(m)
    m.register_buffer("b", torch.zeros(1)); assert GC._module_sig(m) == s0     # structural: needs invalidation
    GC.invalidate_caches(m); assert len(GC._module_sig(m)) == 2
    m.extra = torch.nn.Parameter(torch.zeros(2), requires_grad=False)        # added Parameter: invisible until invalidated
    assert len(GC._module_sig(m)) == 2
    GC.invalidate_caches(m); assert len(GC._module_sig(m)) == 3
    del m.extra; del m.b                                                      # removed again
    GC.invalidate_caches(m); assert len(GC._module_sig(m)) == 1
    from dataclasses import replace
    from R3GAN2.kernels import api as K, operands as FO
    from ffn_fixture import make_params, make_gains, cache_key, frozen
    p = frozen(make_params(8, 64, noise=False, device="cpu", seed=3))
    ig, rg = make_gains(8, "cpu", 3)
    key = cache_key(ig, rg)
    k0 = FO.frozen_key(p, ig, rg, key); n0 = len(k0)
    kg = FO.frozen_key(replace(p, act_gain=2.0), ig, rg, key)
    assert len(kg) == n0 and kg != k0                                          # the configuration is in the key
    assert FO.frozen_key(replace(p, centered=(False, True, True)), ig, rg, key) != k0
    assert FO.frozen_key(p, ig.reshape(1, -1), rg, key) != k0                 # the gains' geometry is in the key
    assert FO.frozen_key(p, ig, rg, key + (("other", 1),)) != k0              # the caller's key is in the key
    FO._EFF_CACHE.set(p.W2, (k0, ("payload",), None)); FO._PACK_META.set(p.W2, (k0, {}))
    assert p.W2 in FO._EFF_CACHE and p.W2 in FO._PACK_META
    K.invalidate_caches(p)
    assert p.W2 not in FO._EFF_CACHE and p.W2 not in FO._PACK_META


# ---------------------------------------------------------------- test infrastructure
def test_manifest_lists_every_battery():
    """tests/batteries.txt (the one manifest of run_all.sh / the release gate / pytest_batteries.py) names every
    battery script of this directory, parses, every listed script exists, and the quick list is the manifest's."""
    import battery_manifest as BM
    items = BM.load()
    listed = {b.name for b in items}
    scripts = {f[:-3] for f in os.listdir(_HERE) if (f.startswith("test_") or f.startswith("pytest_")) and f.endswith(".py")}
    scripts.discard("pytest_batteries")                                       # the pytest bridge (runs the manifest's list)
    assert scripts <= listed, f"battery scripts the manifest does not run: {sorted(scripts - listed)}"
    assert all(b.min_full >= 1 and b.min_quick >= 1 for b in items)
    assert all(os.path.isfile(os.path.join(_HERE, b.name + ".py")) for b in items)
    assert [n for n, _ in BM.batteries(quick=True)] == [b.name for b in items if not BM.is_manual(b)]
    assert [n for n, _ in BM.batteries(quick=False)] == [n for n, _ in BM.batteries(quick=True)]
    assert BM.categories(items)[0] == "harness self-test"                    # the release gate runs the harness self-tests first
    assert {"pytest_model_independence", "pytest_arch_table", "pytest_sm8x_rules", "test_contract_api", "test_ffn_cells",
            "test_arch_conformance"} <= listed


def test_run_all_lists_every_battery_and_parses_options():
    """run_all.sh (dry run) lists every battery of the manifest exactly once, with the manifest's quick / full
    arguments, and parses LOGDIR / --quick in either order (--quick is never taken as LOGDIR)."""
    import battery_manifest as BM
    env = dict(os.environ, R3GAN2_RUN_ALL_DRY="1")

    def dry(*args):
        p = subprocess.run(["bash", os.path.join(_HERE, "run_all.sh"), *args], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=120)
        assert p.returncode == 0, p.stdout[-2000:]
        return p.stdout
    for quick in (False, True):
        out = dry(*(["--quick"] if quick else []))
        expected = BM.batteries(quick)
        for name, args in expected:
            assert f"DRY python {_HERE}/{name}.py {' '.join(args)} > " in out, (quick, name, out[-1500:])
        assert out.count("DRY python ") == len(expected) and f"QUICK={int(quick)} batteries={len(expected)}" in out
    out = dry("--quick")
    assert "LOGDIR=--quick" not in out and "kernels_artifacts/tests/logs" in out
    assert "LOGDIR=/tmp/r3gan2_logs_probe QUICK=1" in dry("/tmp/r3gan2_logs_probe", "--quick")
    assert "LOGDIR=/tmp/r3gan2_logs_probe2 QUICK=1" in dry("--quick", "/tmp/r3gan2_logs_probe2")
    p = subprocess.run(["bash", os.path.join(_HERE, "run_all.sh"), "--bogus"], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=60)
    assert p.returncode == 2 and "unknown option" in p.stdout


def test_pytest_review_runs_cleanly_as_a_script():
    """tests/run_all.sh runs the pytest-native modules as plain scripts: pytest_review.py (and one host test of this
    module) must exit 0 as a script in a CUDA-less child, its GPU tests skipping through gate_results.skip (never
    pytest's Skipped, a BaseException the script loop could not catch) and no traceback in the output."""
    if os.environ.get("R3GAN2_REVIEW_INNER") == "1":
        _skip("inner run")
    env = _fresh_env(); env["R3GAN2_REVIEW_INNER"] = "1"
    for name, args in (("pytest_review.py", []), ("pytest_review2.py", ["test_gconv_module_sig_sees_replaced_child_module"])):
        p = subprocess.run([sys.executable, os.path.join(_HERE, name), *args], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=1800)
        tail = "\n".join(p.stdout.strip().splitlines()[-8:])
        assert p.returncode == 0 and f"{name[:-3]}:" in tail and tail.endswith("PASS") and "Skipped" not in p.stdout \
            and "Traceback" not in p.stdout, f"{name}: rc={p.returncode}\n{tail}"
        assert ("skip:" in p.stdout) == (name == "pytest_review.py"), name      # the GPU tests skip cleanly WITHOUT CUDA


if __name__ == "__main__":
    sys.exit(script_main("pytest_review2", globals(), extra=dict(routes=_ROUTES)))
