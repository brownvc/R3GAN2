#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The architecture table and the per-package interface ("retain all previous SM implementations"):
the HOST acceptance gate the orchestrator runs after the restoration lanes finish.  No GPU, no build, no launch.

pytest-native (plain asserts) AND runnable as a script (`python tests/pytest_arch_table.py [test_name ...]`;
the structured record goes to $R3GAN2_GATE_RESULTS_DIR through tests/gate_results.script_main).  A package that is
still being restored FAILS its own ``test_package_<arch>`` / ``test_ast_<arch>`` with a message naming what is
missing -- that is the point of this battery.

Checks
  table      contract.ARCHS is EXACTLY {8.0: sm80, 8.6: sm86, 8.9: sm89, 9.0: sm90, 10.0: sm100, 12.0: sm120};
             contract.arch_of returns the package of every entry and raises UnsupportedOperation for the
             siblings 10.3 / 9.1 / 12.1 / 8.7 and for 7.5; contract.HARDWARE_UNVERIFIED names sm80 only;
             build/runtime._EXT_ARCH, ops/dbds_reduce._ARCH_FOR, prebuild._ARCH_OF_CC and prebuild.BACKENDS agree
             with ARCHS key-for-key (and BACKENDS names the four production loaders of every package)
  package    for every package named in ARCHS: the directory, __init__.py and the four modules exist on disk;
             ARCH == the name, CC == the key, EXT_ARCH == runtime.ext_arch(CC), a callable load(device), a bool
             DGRAD_STATS; the architecture interface members with their EXACT signatures
             (config_for(variant, M, N, K), tile_for(M[, ...defaults]), FFNForward.l1 / l1n / l3,
             FFNBackward.dx(dY, W, residual=None, act=None), gconv32_act(x, w, alpha=0.2, key=None),
             gconv32_dgrad_slope(dz2, w, a1, alpha=0.2, key=None), gconv32_conv_slope(x, w, src, alpha=0.2,
             key=None), in_scope(N, C, H, W), invalidate_caches(key=None), warm(device=None), gconv_wgrad(a1, dz2),
             wgrad_config(N, C, H, W), gconv32_dgrad_slope_stats when DGRAD_STATS) and the four memoized
             no-argument loaders prebuild names (gemm_forward._load, gemm_backward._load_ext, grouped_conv.ext,
             grouped_wgrad.build_extension); the pure-arithmetic rules answer on the host without loading an
             extension (in_scope on the training cells and their neighbours, config_for / tile_for deterministic
             and refusing N or K not % 8, wgrad_config refusing an inadmissible geometry BEFORE any extension
             load -- a load attempt in this GPU-less process is caught by a spy on torch's extension loader)
  ast        an AST scan of every .py of every package: no torch.nn.functional.conv2d / conv_transpose2d /
             convolution_backward / conv2d_weight, no cudnn, no torch.mm / matmul / addmm / bmm substitute, no
             `return None` / bare `return` in a gconv / wgrad / GEMM entry, no `*_maybe` function, no os.environ /
             getenv read (build knobs live in build/), no process-global bind (bind_arch / _BOUND / resolve_arch /
             require_device), no retired surface (emit_bits / bits_mode / widen_wgrad / dw_streamk / autotune), no
             bare print(), no R3GAN2_* string outside the retained environment variables (RETAINED_ENV)
  preflight  api.preflight with torch.cuda.get_device_capability mocked to (10, 3) raises UnsupportedOperation
             BEFORE importing any architecture package or shared op (importlib.import_module guarded, the module
             table diffed, torch's extension loader spied) and leaves the device NOT ready; kernel_readiness
             reports 'arch' and 'hardware_verified' (False for sm80, True otherwise)
"""
from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _ROOT)          # unconditionally first: this tree's R3GAN2.kernels, whatever PYTHONPATH says
sys.path.insert(0, _HERE)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")     # host-only: never touch a device, never build
import atexit                                         # noqa: E402
import shutil                                         # noqa: E402
import tempfile                                       # noqa: E402
_PRIVATE_CACHE = tempfile.mkdtemp(prefix="r3gan2_arch_table_")   # a rule that slips into a build can never touch the real cache
os.environ["R3GAN2_KERNEL_CACHE"] = _PRIVATE_CACHE
atexit.register(shutil.rmtree, _PRIVATE_CACHE, True)
from gate_results import script_main                  # noqa: E402

_KERNELS = os.path.dirname(_HERE)

EXPECTED_ARCHS = {(8, 0): "sm80", (8, 6): "sm86", (8, 9): "sm89", (9, 0): "sm90", (10, 0): "sm100", (12, 0): "sm120"}
REFUSED_CCS = ((10, 3), (9, 1), (12, 1), (8, 7), (7, 5))
MODULES = ("gemm_forward", "gemm_backward", "grouped_conv", "grouped_wgrad")
LOADERS = {"gemm_forward": "_load", "gemm_backward": "_load_ext", "grouped_conv": "ext", "grouped_wgrad": "build_extension"}

# The retained environment variables (build / logging only; none selects mathematics).
RETAINED_ENV = {"R3GAN2_KERNEL_CACHE", "R3GAN2_KERNEL_VERBOSE", "R3GAN2_BUILD_VERBOSE", "R3GAN2_BUILD_TIMEOUT",
                "R3GAN2_BUILD_STALE_LOCK_AFTER", "R3GAN2_BUILD_FAILURE_SLACK", "R3GAN2_CUDA_HOST_CXX", "R3GAN2_KERNEL_ARCH",
                "R3GAN2_NVTX", "R3GAN2_FFN_RANGES"}


# ================================================================================================= helpers
def _pkg_dir(arch: str) -> str:
    return os.path.join(_KERNELS, arch)


def _import(name: str):
    return importlib.import_module(name)


def _params(fn):
    """[(name, default or '<req>'), ...] of a callable (bound methods drop self)."""
    return [(p.name, p.default if p.default is not p.empty else "<req>")
            for p in inspect.signature(fn).parameters.values()]


def _positional_names(fn, n: int):
    return [name for name, _ in _params(fn)[:n]]


def _no_required_args(fn) -> bool:
    return all(d != "<req>" for _, d in _params(fn))


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


@contextlib.contextmanager
def _loader_spy():
    """Counts calls into torch.utils.cpp_extension.load (the only build entry of build/loader.py): a pure rule or
    a refusal must never reach it."""
    import torch.utils.cpp_extension as ce
    calls = []
    orig = ce.load

    def spy(*a, **k):
        calls.append((a, k))
        raise AssertionError("torch.utils.cpp_extension.load was called in a GPU-less host test: a pure rule / a "
                             "refusal must not build or load an extension")
    ce.load = spy
    try:
        yield calls
    finally:
        ce.load = orig


# ================================================================================================= table
def test_archs_table_is_exactly_the_six_capabilities():
    from R3GAN2.kernels import contract as C
    _require(dict(C.ARCHS) == EXPECTED_ARCHS,
             f"contract.ARCHS must be exactly {EXPECTED_ARCHS}, it is {dict(C.ARCHS)}")
    _require(tuple(C.HARDWARE_UNVERIFIED) == ("sm80",),
             f"contract.HARDWARE_UNVERIFIED must name sm80 only (built blind), it is {C.HARDWARE_UNVERIFIED}")
    _require(set(C.HARDWARE_UNVERIFIED) <= set(C.ARCHS.values()), "HARDWARE_UNVERIFIED names a package outside ARCHS")


def test_arch_of_returns_every_entry_and_refuses_siblings():
    from R3GAN2.kernels import contract as C
    from R3GAN2.kernels.errors import UnsupportedOperation
    for cc, arch in EXPECTED_ARCHS.items():
        got = C.arch_of(cc)
        _require(got == arch, f"arch_of({cc}) = {got!r}, expected {arch!r}")
        _require(C.arch_of([cc[0], cc[1]]) == arch and C.arch_of((float(cc[0]), float(cc[1]))) == arch,
                 f"arch_of must accept the capability as any 2-sequence of numbers ({cc})")
    for cc in REFUSED_CCS:
        try:
            got = C.arch_of(cc)
        except UnsupportedOperation as ex:
            msg = str(ex)
            _require(f"{cc[0]}.{cc[1]}" in msg and "compute capability" in msg,
                     f"arch_of({cc}) must name the refused capability and the rule; message: {msg!r}")
            continue
        raise AssertionError(f"arch_of({cc}) returned {got!r}; a sibling capability must raise UnsupportedOperation")


def test_arch_tables_agree_key_for_key():
    from R3GAN2.kernels import contract as C
    from R3GAN2.kernels import prebuild as PB
    from R3GAN2.kernels.build import runtime as RT
    from R3GAN2.kernels.ops import dbds_reduce as DB
    keys = set(C.ARCHS)
    _require(set(RT._EXT_ARCH) == keys, f"build/runtime._EXT_ARCH keys {sorted(RT._EXT_ARCH)} != ARCHS keys {sorted(keys)}")
    _require(set(DB._ARCH_FOR) == keys, f"ops/dbds_reduce._ARCH_FOR keys {sorted(DB._ARCH_FOR)} != ARCHS keys {sorted(keys)}")
    _require(dict(PB._ARCH_OF_CC) == dict(C.ARCHS), f"prebuild._ARCH_OF_CC {PB._ARCH_OF_CC} != contract.ARCHS {dict(C.ARCHS)}")
    _require(set(PB.BACKENDS) == set(C.ARCHS.values()),
             f"prebuild.BACKENDS targets {sorted(PB.BACKENDS)} != the packages of ARCHS {sorted(C.ARCHS.values())}")
    for cc, arch in C.ARCHS.items():
        _require(RT.ext_arch(cc).startswith(f"{cc[0]}{cc[1]}"),
                 f"runtime.ext_arch({cc}) = {RT.ext_arch(cc)!r} does not carry the capability digits")
        _require(RT.ext_arch_supported(cc), f"runtime.ext_arch_supported({cc}) must be True")
        cc_str, items = PB.BACKENDS[arch]
        _require(cc_str == f"{cc[0]}{cc[1]}", f"prebuild.BACKENDS[{arch}] cc string {cc_str!r} != {cc[0]}{cc[1]}")
        specs = [spec for _, spec in items[:4]]
        want = [f"R3GAN2.kernels.{arch}.{m}:{LOADERS[m]}" for m in MODULES]
        _require(specs == want, f"prebuild.BACKENDS[{arch}] must start with the four production loaders {want}, got {specs}")
        labels = [label for label, _ in items]
        _require(all(arch in lab for lab in labels[:4]), f"prebuild labels of {arch} must carry the target: {labels[:4]}")
    for cc in REFUSED_CCS:
        _require(not RT.ext_arch_supported(cc), f"runtime.ext_arch_supported({cc}) must be False")
        try:
            RT.ext_arch(cc)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"runtime.ext_arch({cc}) must raise for a capability outside the deployment list")
        try:
            DB._arch_for(cc)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"dbds_reduce._arch_for({cc}) must raise for a capability outside the deployment list")
        _require(PB._ARCH_OF_CC.get(cc) is None, f"prebuild._ARCH_OF_CC must not map the sibling {cc}")


# ================================================================================================= per package
def _check_package(arch: str, cc: tuple) -> None:
    from R3GAN2.kernels.build import runtime as RT
    from R3GAN2.kernels import prebuild as PB
    from R3GAN2.kernels.errors import UnsupportedOperation
    d = _pkg_dir(arch)
    _require(os.path.isdir(d), f"package R3GAN2/kernels/{arch} is missing on disk ({d}): the {arch} lane has not delivered it")
    for fn in ("__init__.py",) + tuple(f"{m}.py" for m in MODULES):
        _require(os.path.isfile(os.path.join(d, fn)), f"R3GAN2/kernels/{arch}/{fn} is missing: the {arch} package is incomplete")
    with _loader_spy():
        pkg = _import(f"R3GAN2.kernels.{arch}")
        _require(getattr(pkg, "ARCH", None) == arch, f"{arch}.ARCH must be {arch!r}, it is {getattr(pkg, 'ARCH', None)!r}")
        _require(tuple(getattr(pkg, "CC", ())) == cc, f"{arch}.CC must be {cc}, it is {getattr(pkg, 'CC', None)!r}")
        _require(getattr(pkg, "EXT_ARCH", None) == RT.ext_arch(cc),
                 f"{arch}.EXT_ARCH must equal runtime.ext_arch({cc}) = {RT.ext_arch(cc)!r}, it is {getattr(pkg, 'EXT_ARCH', None)!r}")
        _require(callable(getattr(pkg, "load", None)), f"{arch}.load(device) is missing or not callable")
        _require(len([p for p in inspect.signature(pkg.load).parameters.values() if p.default is p.empty]) == 1,
                 f"{arch}.load must take exactly one required argument (the device): {_params(pkg.load)}")
        _require(isinstance(getattr(pkg, "DGRAD_STATS", None), bool), f"{arch}.DGRAD_STATS must be a bool, it is {getattr(pkg, 'DGRAD_STATS', None)!r}")
        mods = {m: _import(f"R3GAN2.kernels.{arch}.{m}") for m in MODULES}
        gf, gb, gc, gw = (mods[m] for m in MODULES)
        # ---- the loaders prebuild names: memoized, no required arguments
        for m, name in LOADERS.items():
            fn = getattr(mods[m], name, None)
            _require(callable(fn), f"{arch}.{m}.{name} (the loader prebuild.py names) is missing or not callable")
            _require(_no_required_args(fn), f"{arch}.{m}.{name} must be callable with no arguments: {_params(fn)}")
            spec = f"R3GAN2.kernels.{arch}.{m}:{name}"
            _require(PB._resolve(spec) is fn, f"prebuild._resolve({spec!r}) does not resolve to {arch}.{m}.{name}")
        # ---- gemm_forward
        _require(callable(getattr(gf, "config_for", None)), f"{arch}.gemm_forward.config_for is missing")
        _require(_positional_names(gf.config_for, 4) == ["variant", "M", "N", "K"] and all(d != "<req>" for _, d in _params(gf.config_for)[4:]),
                 f"{arch}.gemm_forward.config_for must be config_for(variant, M, N, K): {_params(gf.config_for)}")
        FF = getattr(gf, "FFNForward", None)
        _require(inspect.isclass(FF), f"{arch}.gemm_forward.FFNForward class is missing")
        for name, names in (("l1", ["x", "w", "bias"]), ("l1n", ["x", "w", "bias", "noise", "scale"]), ("l3", ["x", "w", "residual"])):
            fn = getattr(FF, name, None)
            _require(callable(fn), f"{arch}.gemm_forward.FFNForward.{name} is missing")
            ps = _params(fn)[1:]                      # drop self
            _require([n for n, _ in ps[:len(names)]] == names and all(d != "<req>" for _, d in ps[len(names):]),
                     f"{arch}.FFNForward.{name} must be {name}({', '.join(names)}[, defaults]): {ps}")
        # ---- gemm_backward
        _require(callable(getattr(gb, "tile_for", None)), f"{arch}.gemm_backward.tile_for is missing")
        tp = _params(gb.tile_for)
        _require(tp and tp[0][0] == "M" and tp[0][1] == "<req>" and all(d != "<req>" for _, d in tp[1:]),
                 f"{arch}.gemm_backward.tile_for must be tile_for(M[, defaults]): {tp}")
        FB = getattr(gb, "FFNBackward", None)
        _require(inspect.isclass(FB) and callable(getattr(FB, "dx", None)), f"{arch}.gemm_backward.FFNBackward.dx is missing")
        dp = _params(FB.dx)[1:]
        _require([n for n, _ in dp[:4]] == ["dY", "W", "residual", "act"] and dp[2][1] is None and dp[3][1] is None
                 and all(d != "<req>" for _, d in dp[4:]),
                 f"{arch}.FFNBackward.dx must be dx(dY, W, residual=None, act=None[, defaults]): {dp}")
        # ---- grouped_conv
        want = {"gconv32_act": [("x", "<req>"), ("w", "<req>"), ("alpha", 0.2), ("key", None)],
                "gconv32_dgrad_slope": [("dz2", "<req>"), ("w", "<req>"), ("a1", "<req>"), ("alpha", 0.2), ("key", None)],
                "gconv32_conv_slope": [("x", "<req>"), ("w", "<req>"), ("src", "<req>"), ("alpha", 0.2), ("key", None)],
                "in_scope": [("N", "<req>"), ("C", "<req>"), ("H", "<req>"), ("W", "<req>")],
                "invalidate_caches": [("key", None)], "warm": [("device", None)]}
        if arch == "sm100":
            # SM100 emits the packed sign mask in the fprop epilogue.
            want["gconv32_act"].append(("sign_out", None))
            _require(inspect.signature(gc.gconv32_act).parameters["sign_out"].kind is inspect.Parameter.KEYWORD_ONLY,
                     "sm100.grouped_conv.gconv32_act sign_out must remain keyword-only")
        for name, sig in want.items():
            fn = getattr(gc, name, None)
            _require(callable(fn), f"{arch}.grouped_conv.{name} is missing")
            _require(_params(fn) == sig, f"{arch}.grouped_conv.{name} signature must be {sig}, it is {_params(fn)}")
        if pkg.DGRAD_STATS:
            fn = getattr(gc, "gconv32_dgrad_slope_stats", None)
            _require(callable(fn), f"{arch} declares DGRAD_STATS but grouped_conv.gconv32_dgrad_slope_stats is missing")
            _require(_positional_names(fn, 8) == ["dz2", "w", "a1", "alpha", "noise", "want_db", "want_ds", "key"],
                     f"{arch}.gconv32_dgrad_slope_stats must be (dz2, w, a1, alpha, noise, want_db, want_ds, key): {_params(fn)}")
        else:
            _require(not callable(getattr(gc, "gconv32_dgrad_slope_stats", None)),
                     f"{arch} declares DGRAD_STATS = False but exposes gconv32_dgrad_slope_stats (the declaration must match the surface)")
        for retired in ("gconv32", "gconv32_wgrad_maybe", "emit_bits", "bits_mode"):
            _require(not hasattr(gc, retired), f"{arch}.grouped_conv exposes the retired surface {retired!r}")
        # ---- grouped_wgrad
        for name, sig in (("gconv_wgrad", [("a1", "<req>"), ("dz2", "<req>")]),
                          ("wgrad_config", [("N", "<req>"), ("C", "<req>"), ("H", "<req>"), ("W", "<req>")]),
                          ("warm", [("device", None)])):
            fn = getattr(gw, name, None)
            _require(callable(fn), f"{arch}.grouped_wgrad.{name} is missing")
            _require(_params(fn) == sig, f"{arch}.grouped_wgrad.{name} signature must be {sig}, it is {_params(fn)}")
        # ---- the pure rules answer on the host (no extension load: the spy raises on any attempt)
        for cell, expect in (((2, 128, 8, 8), True), ((4, 128, 16, 16), True), ((1, 3072, 32, 32), True), ((512, 3072, 8, 8), True),
                             ((4, 1536, 64, 64), True), ((3, 128, 8, 8), False), ((4, 100, 16, 16), False),
                             ((4, 128, 12, 12), False), ((0, 128, 16, 16), False), ((4, 128, 16, 12), False)):
            got = gc.in_scope(*cell)
            _require(isinstance(got, bool) and got == expect, f"{arch}.in_scope{cell} = {got!r}, expected {expect} (the block contract's geometry)")
            _require(gc.in_scope(*cell) == got, f"{arch}.in_scope{cell} is not deterministic")
        for v, M, N, K in (("L1", 512, 3072, 1536), ("L1N", 8192, 3072, 1536), ("L3", 32768, 1536, 3072), ("L1", 1, 8, 8), ("L1", 2 ** 20, 1280, 640)):
            a, b = gf.config_for(v, M, N, K), gf.config_for(v, M, N, K)
            _require(isinstance(a, str) and a and a == b, f"{arch}.config_for({v}, {M}, {N}, {K}) must return one non-empty string twice: {a!r} / {b!r}")
        for bad in (("L1", 512, 3076, 1536), ("L1", 512, 3072, 1540), ("L1", 0, 3072, 1536), ("L2", 512, 3072, 1536), ("DXS", 512, 3072, 1536)):
            try:
                got = gf.config_for(*bad)
            except UnsupportedOperation:
                continue
            raise AssertionError(f"{arch}.config_for{bad} returned {got!r}; it must raise UnsupportedOperation (N, K % 8, M >= 1, variant)")
        for M in (512, 2048, 8192, 32768, 2 ** 20):
            a, b = gb.tile_for(M), gb.tile_for(M)
            _require(isinstance(a, str) and a and a == b, f"{arch}.tile_for({M}) must return one non-empty string twice: {a!r} / {b!r}")
        try:
            got = gb.tile_for(0)
        except Exception as ex:                                             # noqa: BLE001
            _require(isinstance(ex, (UnsupportedOperation, ValueError)), f"{arch}.tile_for(0) raised {type(ex).__name__}: {ex}")
        else:
            raise AssertionError(f"{arch}.tile_for(0) returned {got!r}; M < 1 must raise")
        # (N odd at 8x8 is NOT in this list: the sm100 wgD_r8 kernel serves it -- only the forward's pair kernel needs N even)
        for bad in ((4, 100, 16, 16), (4, 128, 12, 12), (0, 128, 16, 16), (4, 128, 16, 12), (4, 3008, 32, 32)):
            try:
                got = gw.wgrad_config(*bad)
            except UnsupportedOperation as ex:
                _require(str(ex), f"{arch}.wgrad_config{bad} must name the violated rule")
                continue
            raise AssertionError(f"{arch}.wgrad_config{bad} returned {got!r}; an inadmissible geometry must raise "
                                 f"UnsupportedOperation before any extension load")


def _make_package_test(arch: str, cc: tuple):
    def test():
        _check_package(arch, cc)
    test.__name__ = f"test_package_{arch}"
    test.__doc__ = f"R3GAN2/kernels/{arch}: exists, exposes the architecture interface, its rules answer on the host."
    return test


for _cc, _arch in sorted(EXPECTED_ARCHS.items()):
    globals()[f"test_package_{_arch}"] = _make_package_test(_arch, _cc)


# ================================================================================================= AST scan
FORBIDDEN_IDENTS = {
    "conv2d", "conv_transpose2d", "convolution_backward", "conv2d_weight", "conv2d_input", "cudnn",     # substitutes
    "mm", "matmul", "addmm", "bmm", "einsum",                                                             # substitute GEMMs
    "environ", "getenv",                                                                                 # env reads
    "bind_arch", "_BOUND", "resolve_arch", "require_device", "_device_arch",                             # process-global bind
    "emit_bits", "bits_mode", "widen_wgrad", "gconv32_wgrad_maybe", "dw_streamk", "autotune",            # retired surfaces
}
FORBIDDEN_IMPORTS = ("torch.nn.functional", "torch.backends.cudnn", "torch.nn.grad")
ENTRY_NAMES = {"gconv32_act", "gconv32_dgrad_slope", "gconv32_conv_slope", "gconv32_dgrad_slope_stats", "gconv_wgrad",
               "wgrad_config", "config_for", "tile_for", "gconv_config", "dx", "l1", "l1n", "l3"}


def _returns_none(fn: ast.FunctionDef) -> bool:
    """A `return` / `return None` anywhere in the function's own body (nested defs excluded)."""
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, ast.Return) and (node.value is None or (isinstance(node.value, ast.Constant) and node.value.value is None)):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _scan_file(arch: str, path: str) -> list:
    problems = []
    src = open(path).read()
    tree = ast.parse(src, filename=path)
    rel = os.path.relpath(path, _KERNELS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_IDENTS:
            problems.append(f"{rel}:{node.lineno}: attribute .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_IDENTS:
            problems.append(f"{rel}:{node.lineno}: name {node.id}")
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith(FORBIDDEN_IMPORTS):
                    problems.append(f"{rel}:{node.lineno}: import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.startswith(FORBIDDEN_IMPORTS):
                problems.append(f"{rel}:{node.lineno}: from {mod} import ...")
            for a in node.names:
                if a.name in FORBIDDEN_IDENTS or (mod == "torch.nn" and a.name == "functional"):
                    problems.append(f"{rel}:{node.lineno}: from {mod} import {a.name}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            problems.append(f"{rel}:{node.lineno}: bare print()")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.endswith("_maybe"):
                problems.append(f"{rel}:{node.lineno}: decline function {node.name}()")
            if node.name in ENTRY_NAMES and _returns_none(node):
                problems.append(f"{rel}:{node.lineno}: entry {node.name}() returns None (a decline)")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if s.startswith("R3GAN2_") and s.replace("_", "").isalnum() and s.isupper() and s not in RETAINED_ENV:
                problems.append(f"{rel}:{node.lineno}: environment variable literal {s!r} outside RETAINED_ENV")
    return problems


def _check_ast(arch: str) -> None:
    d = _pkg_dir(arch)
    _require(os.path.isdir(d), f"package R3GAN2/kernels/{arch} is missing on disk: the {arch} lane has not delivered it")
    files = []
    for root, dirs, names in os.walk(d):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        files.extend(os.path.join(root, n) for n in sorted(names) if n.endswith(".py"))
    _require(files, f"R3GAN2/kernels/{arch} holds no .py file")
    problems = []
    for f in files:
        problems.extend(_scan_file(arch, f))
    _require(not problems, f"{arch}: forbidden constructs in the package sources:\n  " + "\n  ".join(problems))


def _make_ast_test(arch: str):
    def test():
        _check_ast(arch)
    test.__name__ = f"test_ast_{arch}"
    test.__doc__ = f"R3GAN2/kernels/{arch}: no substitute route, decline, env read, global bind or retired surface."
    return test


for _cc, _arch in sorted(EXPECTED_ARCHS.items()):
    globals()[f"test_ast_{_arch}"] = _make_ast_test(_arch)


# ================================================================================================= preflight
def test_preflight_refuses_an_unlisted_capability_before_importing_any_package():
    import torch
    from R3GAN2.kernels import api as K
    from R3GAN2.kernels.errors import UnsupportedOperation
    dev = torch.device("cuda", 0)                       # an index: api._device consults no device for it
    before = set(sys.modules)
    saved_cap = torch.cuda.get_device_capability
    saved_import = importlib.import_module
    guarded = []

    def guard(name, *a, **k):
        if name.startswith("R3GAN2.kernels.sm") or name.startswith("R3GAN2.kernels.ops"):
            guarded.append(name)
            raise AssertionError(f"api.preflight imported {name} for a refused capability")
        return saved_import(name, *a, **k)
    torch.cuda.get_device_capability = lambda device=None: (10, 3)
    importlib.import_module = guard
    try:
        with _loader_spy():
            try:
                K.preflight(dev, ())
            except UnsupportedOperation as ex:
                msg = str(ex)
            else:
                raise AssertionError("api.preflight accepted compute capability 10.3 (a sibling of 10.0)")
    finally:
        torch.cuda.get_device_capability = saved_cap
        importlib.import_module = saved_import
    _require("10.3" in msg, f"the refusal must name the capability: {msg!r}")
    _require(not guarded, f"preflight tried to import {guarded} before refusing")
    new = {m for m in set(sys.modules) - before if m.startswith("R3GAN2.kernels.")}
    leaked = sorted(m for m in new if m.startswith("R3GAN2.kernels.sm") or m.startswith("R3GAN2.kernels.ops"))
    _require(not leaked, f"preflight imported {leaked} before refusing the capability")
    _require(K.readiness(dev) is None, "a refused preflight must leave the device NOT ready")
    _require(K.kernel_readiness(dev)["ready"] is False, "kernel_readiness must report ready False after a refused preflight")


def test_kernel_readiness_reports_arch_and_hardware_verified():
    import torch
    from R3GAN2.kernels import api as K
    from R3GAN2.kernels import contract as C
    dev = torch.device("cuda", 0)
    saved = K._READY.get(0)
    try:
        for arch, verified in (("sm80", False), ("sm89", True), ("sm100", True), ("sm90", True)):
            cc = next(k for k, v in C.ARCHS.items() if v == arch)
            K._READY[0] = C.Readiness(device=dev, cc=cc, training=True, arch=arch)
            st = K.kernel_readiness(dev)
            _require(st["ready"] is True and st["arch"] == arch and st["cc"] == cc and st["training"] is True,
                     f"kernel_readiness for an injected {arch} readiness: {st}")
            _require(st["hardware_verified"] is verified, f"kernel_readiness['hardware_verified'] for {arch} must be {verified}: {st}")
    finally:
        if saved is None:
            K._READY.pop(0, None)
        else:
            K._READY[0] = saved


if __name__ == "__main__":
    sys.exit(script_main("pytest_arch_table", globals()))
