# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Readiness helpers of the host-level pytest_* batteries (architecture-agnostic).

  fake_arch_preflight(cap, *, load=None, handles=None)   run api.preflight WITHOUT a GPU: the device capability is
      mocked to ``cap``, the architecture package contract.ARCHS names for it is replaced by a fake module whose
      ``load(device)`` returns an ArchOps over ``handles`` (``stub_handles()`` by default) -- or ``load`` itself when
      given -- the five shared ops' ``warm`` are stubbed and recorded, torch's extension loader is spied (a build
      attempt fails the test), the precision policy is set; api._READY is restored on exit.  Yields a record:
      warm = [(op, device)], load = [device], arch = the package name (None for a refused capability).
  stub_handles(**overrides)   a complete ArchOps surface of no-op callables whose RULES are the sm100 package's
      pure-arithmetic ones (config_for / tile_for / in_scope; wgrad_config = grouped_wgrad._designate, the rule
      without the extension's can()), so descriptor checks run on the host.
  record_routes(routes, device)   arch / cc / device name / hardware_verified (api.kernel_readiness) of a GPU test.
  LaunchSpy(*modules)   counts every call into the extension module objects behind the readiness' handles
      (api.ready(dev).gconv.ext(), ...): an inadmissible request must reach none of them.
  FakeCudaTensor   a CPU tensor whose ``is_cuda`` / ``device`` read as cuda:0, for entry checks that consult only
      those two properties before the readiness check (api.ffn_explicit_vjp's cache / readiness refusal).
  raises(exc, fn) -> message   the exception's text, or AssertionError when ``fn`` does not raise ``exc``.
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
import types

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from R3GAN2.kernels import api as K            # noqa: E402
from R3GAN2.kernels import contract as C       # noqa: E402
from R3GAN2.kernels.errors import UnsupportedOperation   # noqa: E402

SHARED_OPS = ("blockops", "dbds_reduce", "normweight", "resample", "poly")   # the warms api.preflight runs


def raises(exc, fn) -> str:
    try:
        fn()
    except exc as ex:
        return str(ex)
    raise AssertionError(f"{getattr(fn, '__name__', 'call')} did not raise {exc.__name__}")


def _noop(*a, **k):
    return None


def stub_handles(**overrides) -> dict:
    """A complete architecture surface (the architecture interface members) of no-op callables over pure host rules."""
    from R3GAN2.kernels.sm100 import gemm_backward, gemm_forward, grouped_conv, grouped_wgrad

    def wgrad_config(N, C_, H, W):
        cfg, why = grouped_wgrad._designate(int(N), int(C_), int(H), int(W))
        if cfg is None:
            raise UnsupportedOperation(f"stub gconv_wgrad: shape [N={N}, C={C_}, {H}x{W}] has no configuration: {why}")
        return cfg
    h = dict(gemm_fwd=types.SimpleNamespace(l1=_noop, l1n=_noop, l3=_noop),
             gemm_bwd=types.SimpleNamespace(dx=_noop),
             gconv=types.SimpleNamespace(gconv32_act=_noop, gconv32_dgrad_slope=_noop, gconv32_conv_slope=_noop,
                                         in_scope=grouped_conv.in_scope, invalidate_caches=_noop, warm=_noop),
             wgrad=types.SimpleNamespace(gconv_wgrad=_noop, wgrad_config=wgrad_config, warm=_noop),
             config_for=gemm_forward.config_for, tile_for=gemm_backward.tile_for, dgrad_stats=False)
    h.update(overrides)
    return h


def arch_ops_of(arch: str, handles: dict) -> C.ArchOps:
    return C.ArchOps(arch=arch, gemm_fwd=handles["gemm_fwd"], gemm_bwd=handles["gemm_bwd"], gconv=handles["gconv"],
                     wgrad=handles["wgrad"], config_for=handles["config_for"], tile_for=handles["tile_for"],
                     dgrad_stats=bool(handles.get("dgrad_stats", False)))


@contextlib.contextmanager
def loader_spy():
    """torch.utils.cpp_extension.load (the only build entry of build/loader.py) must never be reached on the host."""
    import torch.utils.cpp_extension as ce
    calls = []
    orig = ce.load

    def spy(*a, **k):
        calls.append((a, k))
        raise AssertionError("torch.utils.cpp_extension.load was called in a GPU-less host test: a rule, a refusal or "
                             "a stubbed preflight must not build or load an extension")
    ce.load = spy
    try:
        yield calls
    finally:
        ce.load = orig


@contextlib.contextmanager
def fake_arch_preflight(cap=(10, 0), *, load=None, handles=None):
    from R3GAN2.kernels.ops import blockops, dbds_reduce, normweight, resample
    from R3GAN2.kernels.ops.resample import poly
    from ffn_fixture import set_precision_policy
    cap = (int(cap[0]), int(cap[1]))
    rec = dict(warm=[], load=[], arch=None, cap=cap)
    try:
        arch = C.arch_of(cap)
    except UnsupportedOperation:
        arch = None
    rec["arch"] = arch
    hs = handles if handles is not None else stub_handles()

    def default_load(device):
        rec["load"].append(device)
        return arch_ops_of(arch, hs)
    fake_pkg = types.SimpleNamespace(ARCH=arch, load=load if load is not None else default_load)
    saved_cap = torch.cuda.get_device_capability
    saved_import = importlib.import_module
    ops = {"blockops": blockops, "dbds_reduce": dbds_reduce, "normweight": normweight, "resample": resample, "poly": poly}
    saved_warm = {n: m.warm for n, m in ops.items()}
    saved_ready = dict(K._READY)

    def guarded_import(name, *a, **k):
        if arch is not None and name == f"R3GAN2.kernels.{arch}":
            return fake_pkg
        if name.startswith("R3GAN2.kernels.sm"):
            raise AssertionError(f"api.preflight imported {name} for capability {cap} (package {arch!r})")
        return saved_import(name, *a, **k)

    def warm_stub(n):
        def warm(device=None):
            rec["warm"].append((n, device))
        return warm
    torch.cuda.get_device_capability = lambda device=None: cap
    importlib.import_module = guarded_import
    for n, m in ops.items():
        m.warm = warm_stub(n)
    set_precision_policy()
    try:
        with loader_spy():
            yield rec
    finally:
        torch.cuda.get_device_capability = saved_cap
        importlib.import_module = saved_import
        for n, m in ops.items():
            m.warm = saved_warm[n]
        K._READY.clear()
        K._READY.update(saved_ready)


def record_routes(routes: dict, device=None) -> dict:
    """arch / cc / device name / hardware_verified of the device a GPU test ran on (api.kernel_readiness)."""
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    cc = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
    st = K.kernel_readiness(dev)
    routes.update(arch=st.get("arch") or C.arch_of(cc), cc=f"{cc[0]}.{cc[1]}", device=torch.cuda.get_device_name(dev),
                  hardware_verified=bool(st.get("hardware_verified")))
    return routes


def device_arch() -> str | None:
    """The kernel package of the current CUDA device (None without CUDA or for a capability outside ARCHS)."""
    if not torch.cuda.is_available():
        return None
    try:
        return C.arch_of(torch.cuda.get_device_capability())
    except UnsupportedOperation:
        return None


class LaunchSpy:
    """Counts EVERY call into the given extension module objects (every public callable; queries included)."""
    def __init__(self, *modules):
        self.mods = []
        for m in modules:
            if all(m is not x for x in self.mods):
                self.mods.append(m)
        self.count = 0
        self._saved = []

    def __enter__(self):
        self.count = 0
        for m in self.mods:
            for name in dir(m):
                if name.startswith("_"):
                    continue
                orig = getattr(m, name)
                if not callable(orig) or isinstance(orig, type):
                    continue

                def wrapped(*a, _orig=orig, **k):
                    self.count += 1
                    return _orig(*a, **k)
                self._saved.append((m, name, orig))
                setattr(m, name, wrapped)
        return self

    def __exit__(self, *exc):
        for m, name, orig in reversed(self._saved):
            setattr(m, name, orig)
        self._saved.clear()
        return False


class FakeCudaTensor(torch.Tensor):
    """A CPU tensor that reports itself on cuda:0 (``is_cuda`` / ``device`` only; everything else is real)."""
    @property
    def is_cuda(self):
        return True

    @property
    def device(self):
        return torch.device("cuda", 0)

    @classmethod
    def wrap(cls, t: torch.Tensor) -> "FakeCudaTensor":
        return t.as_subclass(cls)
