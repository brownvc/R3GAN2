#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The kernel package works with the application's model modules AND its installer ABSENT,
and the public API serves every descriptor the general rules admit (and nothing outside them).

pytest-native (plain asserts) AND runnable as a script (`python tests/pytest_model_independence.py [test_name ...]
[inner_name ...]`; the structured record goes to $R3GAN2_GATE_RESULTS_DIR through tests/gate_results.script_main).

`test_fresh_process_with_model_modules_blocked` spawns a FRESH interpreter (`--inner`) that installs an import
blocker for R3GAN2.Networks, R3GAN2.MagnitudePreservingLayers, R3GAN2.Resamplers and R3GAN2.kernel_integration (the
application-side installer) before anything else (sys.modules entries set to None, a meta-path finder that raises
ImportError for those names, and an ImportError on `R3GAN2.<name>` attribute access), then, with the blocker active,
proves:
  imports    every runtime module of the package (pkgutil walk, tests / tools excluded) imports -- the API / contract
             / block / operand modules, the build package, every shared op and EVERY architecture package of
             contract.ARCHS with its five modules (sm80 / sm86 / sm89 / sm90 / sm100 / sm120 x {package, gemm_forward,
             gemm_backward, grouped_conv, grouped_wgrad}); no blocked module was imported; the retired names
             (R3GAN2.kernels.backend, sm100.backend, ffn_bundle, ffn_block, ffn_functions, ffn_operands, fused_ffn,
             ffn_reference, install, pair_layout, install_fused_ffn) raise ImportError; the removed API entries
             (configure, TrainingContract, kernel_status, require_supported_training_case, _reset_contract_for_tests,
             warm, FFNCell / ResampleCell / HeadConvCell) are gone and the readiness entries present; no retired file
             exists in the package; no model token in the runtime sources; NO runtime source imports
             R3GAN2.kernel_integration (AST scan of every import statement) and the installer is never imported by the
             package at run time; the only R3GAN2_* environment variables the runtime .py sources read are the retained
             ones (RETAINED_ENV; no A/B switch selects another algorithm);
  cells      four declared blocks at N = 8 (1536 -> 3072 -> 1536, 96 groups): (r32, noise, normal), (r16, no noise,
             normal), (r8, noise, fp32_in), (r8, no noise, fp32_out) vs tests/ffn_fixture.ReferenceBlock at fp64 with
             the certification tolerances (forward 1e-2; dx / v_x / dv 4e-2; dW / gains
             6e-2) AND dominance over the native bf16 chain (<= 1.5x its error, floor 1e-3): ffn_forward, the ordinary
             backward (grads of the raw weights, the gains and x), ffn_forward_with_cache + ffn_explicit_vjp, and the
             VJP's backward; bitwise: ffn_forward == ffn_forward_with_cache under the same noise (NoiseCapture), the
             frozen-cache hit == the cache-off route; the cache records the readiness the forward ran on and the
             block's descriptor;
  reject     a request OUTSIDE THE RULES (a 12x12 stage, an odd batch at 8x8, a hidden width not % 128, another
             slope, a descriptor that disagrees with x, x of the wrong dtype / device, gains on the CPU, a bf16 raw
             weight) raises UnsupportedOperation BEFORE the operand pack or any loaded kernel is called (spies on the
             readiness' gconv.gconv32_act / gemm_fwd.l1 / l1n / l3 and ops.blockops.pack_fwd); a VALID UNLISTED
             descriptor (a batch the preflight never saw) is accepted and, like a declared one, reaches exactly the
             designated kernels.
The inner process prints one `[MI name] PASS|FAIL` line per gate and `[MI route] key=value` lines (arch, device,
hardware_verified of api.kernel_readiness); the outer test relays them into the battery's structured record
(executed / failed / skipped / routes).  Architecture-agnostic: the device's capability selects the package
(contract.arch_of); nothing here names an architecture.  Skips happen only without CUDA.
"""
import ast
import math
import os
import re
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _ROOT)          # unconditionally first: this tree's R3GAN2.kernels, whatever PYTHONPATH says
sys.path.insert(0, _HERE)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
from gate_results import script_main, skip as _skip, Skipped as _Skipped   # noqa: E402

BLOCKED = ("R3GAN2.Networks", "R3GAN2.MagnitudePreservingLayers", "R3GAN2.Resamplers", "R3GAN2.kernel_integration")

# The retained environment variables.  Every other R3GAN2_* read in a runtime .py
# source would be an A/B switch, and there is none.
RETAINED_ENV = {"R3GAN2_KERNEL_CACHE", "R3GAN2_KERNEL_VERBOSE", "R3GAN2_BUILD_VERBOSE", "R3GAN2_BUILD_TIMEOUT",
                "R3GAN2_BUILD_STALE_LOCK_AFTER", "R3GAN2_BUILD_FAILURE_SLACK", "R3GAN2_CUDA_HOST_CXX", "R3GAN2_KERNEL_ARCH",
                "R3GAN2_NVTX", "R3GAN2_FFN_RANGES"}
RETIRED_FILES = ("fused_ffn.py", "ffn_reference.py", "pair_layout.py", "patches", "backend.py",
                 "sm100/backend.py", "ffn_bundle.py", "ffn_block.py", "ffn_functions.py", "ffn_operands.py")
RETIRED_MODULES = ("R3GAN2.kernels.fused_ffn", "R3GAN2.kernels.ffn_reference", "R3GAN2.kernels.pair_layout",
                   "R3GAN2.kernels.backend", "R3GAN2.kernels.sm100.backend", "R3GAN2.kernels.ffn_bundle", "R3GAN2.kernels.ffn_block",
                   "R3GAN2.kernels.ffn_functions", "R3GAN2.kernels.ffn_operands")
REMOVED_API = ("configure", "TrainingContract", "kernel_status", "require_supported_training_case", "_reset_contract_for_tests",
               "warm", "FFNCell", "ResampleCell", "HeadConvCell")
PRESENT_API = ("preflight", "ready", "readiness", "kernel_readiness", "ffn_forward", "ffn_forward_with_cache", "ffn_explicit_vjp",
               "effective_weight", "pointwise_effective", "normalize_weight_", "conv2d", "conv_transpose2d", "resample",
               "resample_explicit_vjp", "invalidate_caches", "FFNSpec", "ResampleSpec", "HeadConvSpec", "FFNParams", "FFNCache",
               "Readiness", "UnsupportedOperation")
ARCH_PACKAGES = ("sm80", "sm86", "sm89", "sm90", "sm100", "sm120")
ARCH_MODULES = ("gemm_forward", "gemm_backward", "grouped_conv", "grouped_wgrad")


# ================================================================================================= the import blocker
class _Blocker:
    """A meta-path finder that refuses the blocked modules (and sys.modules None entries do the same for the
    import statement); installed FIRST so no later finder can serve them."""
    def find_spec(self, name, path=None, target=None):
        if name in BLOCKED:
            raise ImportError(f"{name} is blocked in this process (model-independence test)")
        return None


def install_blocker():
    import importlib
    for name in BLOCKED:
        sys.modules[name] = None
    sys.meta_path.insert(0, _Blocker())
    pkg = importlib.import_module("R3GAN2")                       # the namespace package (no __init__)

    def _getattr(name, _pkg=pkg.__name__):
        if f"{_pkg}.{name}" in BLOCKED:
            raise ImportError(f"{_pkg}.{name} is blocked in this process (model-independence test)")
        raise AttributeError(f"module {_pkg!r} has no attribute {name!r}")
    pkg.__getattr__ = _getattr


def blocked_imported():
    """Blocked modules that ended up imported as real modules (None entries are the blocker itself)."""
    return [n for n in BLOCKED if isinstance(sys.modules.get(n), type(sys))]


# ================================================================================================= inner harness
_FAILS = []
_COUNT = [0]
_ROUTES = {}


def gate(name, ok, detail=""):
    if isinstance(ok, float) and math.isnan(ok):
        ok = False
    ok = bool(ok)
    _COUNT[0] += 1
    if not ok:
        _FAILS.append(f"{name} {detail}")
    print(f"[MI {name}] {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    return ok


def route(key, value):
    """A route the inner battery exercised (arch / device / hardware_verified): printed for the outer relay."""
    _ROUTES[key] = value
    print(f"[MI route] {key}={value}", flush=True)


# ================================================================================================= inner: imports
_RUNTIME_MODULES = {   # must all be reachable by the walk (the package's surface)
    "api", "contract", "ffn", "operands", "errors", "tensor", "prebuild", "common",
    "build.loader", "build.runtime", "build.cache", "build.coordination", "build.identity",
    "ops.blockops", "ops.dbds_reduce", "ops.normweight", "ops.resample", "ops.resample.api", "ops.resample.poly",
    "ops.pointwise_gemm", "ops.cublas_1x1",
} | {arch for arch in ARCH_PACKAGES} | {f"{arch}.{m}" for arch in ARCH_PACKAGES for m in ARCH_MODULES}


def runtime_module_names():
    """Every runtime module of R3GAN2.kernels (pkgutil walk; tests / tools excluded)."""
    import pkgutil
    import R3GAN2.kernels as pkg
    skip_parts = ("tests", "tools", "bench", "research")
    names = []
    for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        if m.name == "R3GAN2.kernels.install" or any(p in skip_parts for p in m.name.split(".")):
            continue
        names.append(m.name)
    return sorted(names)


def _runtime_sources(root):
    """Every runtime .py of the package (tests / tools / bench / research / __pycache__ excluded)."""
    for dp, dn, fn in os.walk(root):
        rel = os.path.relpath(dp, root).split(os.sep)
        if any(p in ("tests", "tools", "bench", "research", "__pycache__") for p in rel):
            continue
        for f in sorted(fn):
            if f.endswith(".py") and not (dp == root and f == "install.py"):
                yield os.path.join(dp, f)


def _installer_imports(path):
    """The import statements of ``path`` that name the application installer (or a model module): the package
    must not import the application side at all."""
    bad = []
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in BLOCKED or a.name.startswith("R3GAN2.kernel_integration"):
                    bad.append((node.lineno, a.name))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [a.name for a in node.names]
            if mod in BLOCKED or mod.startswith("R3GAN2.kernel_integration") \
                    or (mod == "R3GAN2" and any(f"R3GAN2.{n}" in BLOCKED for n in names)):
                bad.append((node.lineno, f"from {mod} import {', '.join(names)}"))
    return bad


def inner_imports_every_runtime_module():
    import importlib
    import R3GAN2.kernels as pkg
    assert not blocked_imported()
    names = runtime_module_names()
    failed = []
    for n in names:
        try:
            importlib.import_module(n)
        except ImportError as ex:
            if any(b in str(ex) for b in BLOCKED):
                failed.append(f"{n}: reaches a blocked module ({ex})")
            else:
                failed.append(f"{n}: {ex}")
        except Exception as ex:                                        # noqa: BLE001 -- a runtime module must import cleanly
            failed.append(f"{n}: {type(ex).__name__}: {ex}")
    missing = sorted(f"{pkg.__name__}.{m}" for m in _RUNTIME_MODULES if f"{pkg.__name__}.{m}" not in names)
    gate("imports.every_runtime_module", not failed and not missing and len(names) >= 50,
         f"{len(names)} modules; failures {failed[:4]}; missing {missing[:6]}")
    for arch in ARCH_PACKAGES:                                         # every architecture package is complete on disk
        have = [m for m in ARCH_MODULES if f"{pkg.__name__}.{arch}.{m}" in names]
        gate(f"imports.arch_package_{arch}_complete", f"{pkg.__name__}.{arch}" in names and len(have) == len(ARCH_MODULES),
             f"{arch}: {have}")
    gate("imports.no_model_module_imported", not blocked_imported(), str(blocked_imported()))
    # the retired names: ImportError, never a shim
    for mod in RETIRED_MODULES:
        try:
            importlib.import_module(mod)
            raised = False
        except ImportError:
            raised = True
        gate(f"imports.{mod.split('R3GAN2.kernels.', 1)[1].replace('.', '_')}_retired", raised and mod not in sys.modules)
    try:
        exec("from R3GAN2.kernels import install_fused_ffn")
        raised = False
    except ImportError:
        raised = True
    gate("imports.install_fused_ffn_retired", raised and not hasattr(pkg, "install_fused_ffn") and not hasattr(pkg, "fused_ffn"))
    from R3GAN2.kernels import api as K
    gone = [n for n in REMOVED_API if hasattr(K, n)]
    present = [n for n in PRESENT_API if not hasattr(K, n)]
    gate("imports.removed_api_entries_gone_and_readiness_entries_present", not gone and not present,
         f"still present {gone}; missing {present}")
    root = os.path.dirname(pkg.__file__)
    present = [f for f in RETIRED_FILES if os.path.exists(os.path.join(root, f))]
    gate("imports.no_retired_files_in_package", not present, str(present))
    gate("imports.installer_export_is_lazy", callable(pkg.install_kernels) and "R3GAN2.kernels.install" not in sys.modules)
    ref = os.path.join(root, "tests", "reference", "ffn_reference.py")
    gate("imports.reference_included_with_acceptance_tests", os.path.isfile(ref), ref)
    # source contract: no model name in the runtime modules (tests / tools excluded), no import-by-name
    bad = []
    tokens = re.compile(r"MagnitudePreservingLayers|R3GAN2\.Networks|R3GAN2\.Resamplers|LinearLayer|NonLinearity|original_method")
    env_reads = re.compile(r'(?:environ(?:\.get)?\(|environ\[|env_flag\(|env_int\(|getenv\()\s*"(R3GAN2_[A-Z0-9_]+)"')
    read = set()
    installer_imports = []
    for p in _runtime_sources(root):
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            if tokens.search(line):
                bad.append(f"{os.path.relpath(p, root)}:{i}")
            for name in env_reads.findall(line):
                read.add(name)
        for lineno, what in _installer_imports(p):
            installer_imports.append(f"{os.path.relpath(p, root)}:{lineno}: {what}")
    gate("imports.no_model_tokens_in_runtime_sources", not bad, str(bad[:6]))
    gate("imports.kernel_integration_not_imported_by_the_package",
         not installer_imports and not isinstance(sys.modules.get("R3GAN2.kernel_integration"), type(sys)),
         str(installer_imports[:6]))
    gate("imports.no_retired_env_switch_read", read <= RETAINED_ENV, f"unexpected {sorted(read - RETAINED_ENV)}")


# ================================================================================================= inner: GPU cells
_CELLS = [   # (name, res, noise, boundary): the four block kinds of the workload at N = 8
    ("r32-noise-normal", 32, True, "normal"),
    ("r16-nonoise-normal", 16, False, "normal"),
    ("r8-noise-fp32_in", 8, True, "fp32_in"),
    ("r8-nonoise-fp32_out", 8, False, "fp32_out"),
]
N, CIN, HID = 8, 1536, 3072

# Certification tolerances (relL2 vs the fp64 oracle; plus dominance <= 1.5x the native bf16 chain).
TOL = dict(fwd=1e-2, dx=4e-2, dW=6e-2, dgain=6e-2, vx=4e-2)
DOM = 1.5
DOM_FLOOR = 1e-3        # below this absolute error the dominance ratio is not meaningful


def _dom_ok(err, native, ceiling):
    return math.isfinite(err) and err <= ceiling and (err <= DOM_FLOOR or err <= DOM * native)


def _blocks(dev):
    """The four (name, res, noise, boundary, params, x) of _CELLS on ``dev`` (fresh raw nn.Parameters)."""
    import torch
    from ffn_fixture import make_params, cl
    out = []
    for ci, (name, res, noise, boundary) in enumerate(_CELLS):
        p = make_params(CIN, HID, noise=noise, boundary=boundary, device=dev, seed=10 + ci)
        x = cl(N, CIN, res, res, seed=30 + ci, device=dev,
               dtype=torch.float32 if boundary == "fp32_in" else torch.bfloat16)
        out.append((name, res, noise, boundary, p, x))
    return out


def _declare(dev, blocks):
    """api.preflight over the four cells (tests/ffn_fixture.configure_cells); returns the Readiness and records
    the architecture routes."""
    import torch
    from R3GAN2.kernels import api as K
    from R3GAN2.kernels import contract as C
    from ffn_fixture import cell_of, configure_cells
    r = configure_cells(*[cell_of(x, p) for *_, p, x in blocks])
    st = K.kernel_readiness(dev)
    route("arch", r.arch); route("cc", f"{r.cc[0]}.{r.cc[1]}"); route("device", torch.cuda.get_device_name(dev))
    route("hardware_verified", bool(st.get("hardware_verified")))
    gate("cells.readiness_names_the_device_architecture",
         st["ready"] and r.arch == C.arch_of(torch.cuda.get_device_capability(dev)) == st["arch"] and r.training
         and K.ready(dev) is r, f"arch {r.arch} cc {r.cc} status {st.get('arch')}")
    return r


def inner_gpu_cells():
    import torch
    if not torch.cuda.is_available():
        _skip("CUDA")
    from R3GAN2.kernels import api as K
    from R3GAN2.kernels import operands as FO
    from ffn_fixture import (make_gains, cl, ReferenceBlock, NoiseCapture, rel_l2, bw, cache_key, frozen, zero_grads, cell_of)
    dev = torch.device("cuda", torch.cuda.current_device())
    blocks = _blocks(dev)
    kb = _declare(dev, blocks)
    declared = {cell_of(x, p) for *_, p, x in blocks}
    gate("cells.preflight_accepts_the_four_declared_cells", declared <= set(kb.specs) and len(declared) == len(_CELLS),
         f"{len(kb.specs)} specs declared")
    try:
        for ci, (name, res, noise, boundary, p, x) in enumerate(blocks):
            out_dt = torch.float32 if boundary == "fp32_out" else torch.bfloat16     # the block's output / cotangent dtype
            vx_dt = torch.float32 if boundary == "fp32_in" else torch.bfloat16       # the explicit VJP's output dtype
            ig, rg = make_gains(CIN, dev, 20 + ci, requires_grad=True)
            g = cl(N, CIN, res, res, seed=40 + ci, device=dev, dtype=out_dt)
            v = cl(N, CIN, res, res, seed=50 + ci, device=dev, dtype=out_dt)
            gv = cl(N, CIN, res, res, seed=60 + ci, device=dev, dtype=vx_dt)
            numel = N * res * res
            # ---- forward with cache (trainable: the pack inside the Function), the noise column captured
            frozen(p, False)
            zero_grads(p, ig, rg)
            xi = x.clone().requires_grad_(True)
            with NoiseCapture(numel) as nc:
                out, cache = K.ffn_forward_with_cache(xi, p, ig, rg)
            noise_col = nc.last
            gate(f"{name}.cache_records_readiness_descriptor_and_output_dtype",
                 cache.ready is kb and cache.spec == cell_of(x, p) and cache.spec.boundary == boundary and out.dtype is out_dt
                 and tuple(out.shape) == tuple(x.shape) and (noise_col is not None) == noise,
                 f"ready-is-kb {cache.ready is kb} boundary {cache.spec.boundary} dtype {out.dtype} noise {noise_col is not None}")
            ref64 = ReferenceBlock(p, torch.float64)
            refbf = ReferenceBlock(p, torch.bfloat16)
            o64, c64 = ref64.forward_with_cache(x, ig.detach(), rg.detach(), noise_col)
            obf, cbf = refbf.forward_with_cache(x, ig.detach(), rg.detach(), noise_col)
            e_f, e_n = rel_l2(out, o64), rel_l2(obf, o64)
            gate(f"{name}.forward_vs_fp64", _dom_ok(e_f, e_n, TOL["fwd"]), f"fused {e_f:.2e} native-bf16 {e_n:.2e}")
            # ---- ordinary backward: grads of x, W1 / W2 / W3, ig, rg
            out.backward(g)
            torch.cuda.synchronize()
            ig64 = ig.detach().double().requires_grad_(True); rg64 = rg.detach().double().requires_grad_(True)
            r64b = ReferenceBlock(p, torch.float64)
            x64 = x.detach().double().requires_grad_(True)
            o64b, _ = r64b.forward_with_cache(x64, ig64, rg64, noise_col)
            o64b.backward(g.double())
            xb = x.detach().clone().requires_grad_(True)
            igb = ig.detach().clone().requires_grad_(True); rgb = rg.detach().clone().requires_grad_(True)
            rbf = ReferenceBlock(p, torch.bfloat16)
            obf2, _ = rbf.forward_with_cache(xb, igb, rgb, noise_col)
            obf2.backward(g.to(obf2.dtype))
            names = ["dx", "dW1", "dW2", "dW3", "dig", "drg"]
            refs = [x64.grad, r64b.W1.grad, r64b.W2.grad, r64b.W3.grad, ig64.grad, rg64.grad]
            nats = [xb.grad, rbf.W1.grad, rbf.W2.grad, rbf.W3.grad, igb.grad, rgb.grad]
            fused = [xi.grad, p.W1.grad, p.W2.grad, p.W3.grad, ig.grad, rg.grad]
            for nm, a, r, nat in zip(names, fused, refs, nats):
                tol = TOL["dx"] if nm == "dx" else (TOL["dgain"] if nm in ("dig", "drg") else TOL["dW"])
                e, en = rel_l2(a, r), rel_l2(nat, r)
                gate(f"{name}.backward.{nm}_vs_fp64", a is not None and _dom_ok(e, en, tol),
                     f"fused {e:.2e} native-bf16 {en:.2e} tol {tol:.0e}")
            # ---- explicit VJP on a bitwise replay of the cache + its backward (grads of the raw parameters and the gains)
            zero_grads(p, ig, rg)
            with NoiseCapture(numel, fixed=noise_col):
                out2, cache2 = K.ffn_forward_with_cache(x, p, ig, rg)
            gate(f"{name}.forward_with_cache_bitwise_replay", bw(out2.detach(), out.detach()) == 0,
                 f"{bw(out2.detach(), out.detach())} differing words")
            vv = v.clone().requires_grad_(True)
            vx = K.ffn_explicit_vjp(vv, cache2)
            vx64 = ref64.explicit_vjp(v, c64)
            vxbf = refbf.explicit_vjp(v, cbf)
            e, en = rel_l2(vx, vx64), rel_l2(vxbf, vx64)
            gate(f"{name}.vjp_vs_fp64", vx.dtype is vx_dt and _dom_ok(e, en, TOL["vx"]),
                 f"fused {e:.2e} native-bf16 {en:.2e} dtype {vx.dtype}")
            (vx.float() * gv.float()).sum().backward()
            torch.cuda.synchronize()
            ig64 = ig.detach().double().requires_grad_(True); rg64 = rg.detach().double().requires_grad_(True)
            r64 = ReferenceBlock(p, torch.float64)
            v64 = v.detach().double().requires_grad_(True)
            _, cc64 = r64.forward_with_cache(x, ig64, rg64, noise_col)
            vx64b = r64.explicit_vjp(v64, cc64)
            (vx64b * gv.double()).sum().backward()
            igb = ig.detach().clone().requires_grad_(True); rgb = rg.detach().clone().requires_grad_(True)
            rbf2 = ReferenceBlock(p, torch.bfloat16)
            vbf = v.detach().clone().requires_grad_(True)
            _, ccbf = rbf2.forward_with_cache(x, igb, rgb, noise_col)
            vxbf2 = rbf2.explicit_vjp(vbf, ccbf)
            (vxbf2.float() * gv.float()).sum().backward()
            fused = [vv.grad, p.W1.grad, p.W2.grad, p.W3.grad, ig.grad, rg.grad]
            refs = [v64.grad, r64.W1.grad, r64.W2.grad, r64.W3.grad, ig64.grad, rg64.grad]
            nats = [vbf.grad, rbf2.W1.grad, rbf2.W2.grad, rbf2.W3.grad, igb.grad, rgb.grad]
            for nm, a, r, nat in zip(["dv", "dW1", "dW2", "dW3", "dig", "drg"], fused, refs, nats):
                tol = TOL["vx"] if nm == "dv" else (TOL["dgain"] if nm in ("dig", "drg") else TOL["dW"])
                e, en = rel_l2(a, r), rel_l2(nat, r)
                gate(f"{name}.vjp_backward.{nm}_vs_fp64", a is not None and _dom_ok(e, en, tol),
                     f"fused {e:.2e} native-bf16 {en:.2e} tol {tol:.0e}")
            # ---- bitwise contracts: ffn_forward vs forward_with_cache; the frozen-cache hit vs the cache-off route
            with NoiseCapture(numel, fixed=noise_col):
                out3 = K.ffn_forward(x, p, ig, rg)
            gate(f"{name}.ffn_forward_bitwise_forward_with_cache", bw(out3.detach(), out.detach()) == 0,
                 f"{bw(out3.detach(), out.detach())} differing words")
            frozen(p, True)
            igf, rgf = ig.detach(), rg.detach()
            key = cache_key(igf, rgf)
            K.invalidate_caches(p)
            with torch.no_grad():
                with NoiseCapture(numel, fixed=noise_col):
                    o_miss = K.ffn_forward(x, p, igf, rgf, cache_key=key)
                hit0 = p.W2 in FO._EFF_CACHE
                with NoiseCapture(numel, fixed=noise_col):
                    o_hit = K.ffn_forward(x, p, igf, rgf, cache_key=key)
                with NoiseCapture(numel, fixed=noise_col):
                    o_off = K.ffn_forward(x, p, igf, rgf, cache_key=None)
            gate(f"{name}.frozen_cache_hit_bitwise_cache_off",
                 hit0 and bw(o_miss, o_hit) == 0 and bw(o_hit, o_off) == 0 and bw(o_off, out.detach()) == 0,
                 f"cached {hit0} miss/hit {bw(o_miss, o_hit)} hit/off {bw(o_hit, o_off)} off/trainable {bw(o_off, out.detach())}")
            frozen(p, False)
            K.invalidate_caches(p)
            del out, cache, cache2, out2, out3, o_miss, o_hit, o_off, ref64, refbf, r64b, rbf, r64, rbf2
            torch.cuda.empty_cache()
    finally:
        K.invalidate_caches()


# ================================================================================================= inner: rejections
class _Spy:
    """Counts calls of the named attributes: ``(obj, name, key)`` triples; module attributes and instance
    attributes alike are wrapped and restored exactly (an instance attribute that shadowed a class method is
    deleted again)."""
    def __init__(self, *targets):
        self.targets, self.counts, self._saved = targets, {}, []

    def __enter__(self):
        for obj, name, key in self.targets:
            orig = getattr(obj, name)
            self.counts[key] = 0
            owned = name in vars(obj)

            def wrapped(*a, _o=orig, _k=key, **kw):
                self.counts[_k] += 1
                return _o(*a, **kw)
            setattr(obj, name, wrapped)
            self._saved.append((obj, name, orig, owned))
        return self

    def __exit__(self, *exc):
        for obj, name, orig, owned in reversed(self._saved):
            if owned:
                setattr(obj, name, orig)
            else:
                delattr(obj, name)
        return False

    @property
    def total(self):
        return sum(self.counts.values())


def inner_rejections_before_kernels():
    """A request outside the rules raises UnsupportedOperation before the operand pack or any loaded kernel is
    called; a valid unlisted descriptor is accepted; a declared cell reaches exactly the designated kernels."""
    import torch
    if not torch.cuda.is_available():
        _skip("CUDA")
    from dataclasses import replace
    from R3GAN2.kernels import api as K
    from R3GAN2.kernels.ops import blockops as BO
    from ffn_fixture import make_gains, make_params, cl, cell_of
    dev = torch.device("cuda", torch.cuda.current_device())
    blocks = _blocks(dev)
    kb = _declare(dev, blocks)
    name, res, noise, boundary, p, x = blocks[0]                            # the r32 noise block
    ig, rg = make_gains(CIN, dev, 70)
    p_bad_hidden = make_params(CIN, 3040, noise=True, device=dev, seed=71, requires_grad=False)   # 95 groups: not % 128

    def spies():
        return _Spy((kb.gconv, "gconv32_act", "gconv.gconv32_act"), (kb.gemm_fwd, "l1", "gemm_fwd.l1"),
                    (kb.gemm_fwd, "l1n", "gemm_fwd.l1n"), (kb.gemm_fwd, "l3", "gemm_fwd.l3"), (BO, "pack_fwd", "blockops.pack_fwd"))

    def reject(label, fn):
        with spies() as s:
            try:
                fn()
                raised, msg = False, "did not raise"
            except K.UnsupportedOperation as ex:
                raised, msg = True, str(ex)
            except Exception as ex:                                        # noqa: BLE001
                raised, msg = False, f"raised {type(ex).__name__}: {ex}"
        gate(f"reject.{label}", raised and s.total == 0, f"{msg[:90]} | kernel calls {s.total}")

    reject("out_of_rule_resolution_12", lambda: K.ffn_forward(cl(N, CIN, 12, 12, seed=2, device=dev), p, ig, rg))
    reject("out_of_rule_odd_batch_at_8x8", lambda: K.ffn_forward(cl(3, CIN, 8, 8, seed=1, device=dev), p, ig, rg))
    reject("out_of_rule_hidden_not_multiple_of_128", lambda: K.ffn_forward(cl(N, CIN, 16, 16, seed=4, device=dev), p_bad_hidden, ig, rg))
    reject("out_of_rule_slope", lambda: K.ffn_forward(x, replace(p, alpha=0.3), ig, rg))
    reject("descriptor_disagrees_with_x", lambda: K.ffn_forward(x, p, ig, rg, cell_of(cl(6, CIN, res, res, seed=5, device=dev), p)))
    reject("x_dtype_disagrees_with_boundary", lambda: K.ffn_forward(x, replace(p, boundary="fp32_in"), ig, rg))
    reject("x_fp32_on_a_normal_block", lambda: K.ffn_forward(x.float(), p, ig, rg))
    reject("x_on_the_cpu", lambda: K.ffn_forward(x.cpu(), p, ig, rg))
    reject("gains_on_the_cpu", lambda: K.ffn_forward(x, p, ig.cpu(), rg.cpu()))
    reject("bf16_raw_weight", lambda: K.ffn_forward(x, replace(p, W2=p.W2.detach().to(torch.bfloat16)), ig, rg))
    reject("forward_with_cache_out_of_rule_resolution", lambda: K.ffn_forward_with_cache(cl(4, CIN, 12, 12, seed=3, device=dev), p, ig, rg))
    designated = dict(pack=1, act=1, l1n=1, l1=0, l3=1)

    def counts(c):
        return dict(pack=c["blockops.pack_fwd"], act=c["gconv.gconv32_act"], l1n=c["gemm_fwd.l1n"], l1=c["gemm_fwd.l1"], l3=c["gemm_fwd.l3"])
    with spies() as s:
        out = K.ffn_forward(x, p, ig, rg)
        torch.cuda.synchronize()
    gate("reject.declared_cell_reaches_the_designated_kernels", counts(s.counts) == designated and out.dtype is torch.bfloat16, str(s.counts))
    x6 = cl(6, CIN, res, res, seed=6, device=dev)                            # a batch the preflight never saw: valid by the rules
    assert cell_of(x6, p) not in kb.specs
    with spies() as s:
        try:
            out6 = K.ffn_forward(x6, p, ig, rg)
            torch.cuda.synchronize()
            ok, msg = tuple(out6.shape) == tuple(x6.shape) and out6.dtype is torch.bfloat16, ""
        except Exception as ex:                                            # noqa: BLE001
            ok, msg = False, f"raised {type(ex).__name__}: {ex}"
    gate("reject.valid_unlisted_descriptor_accepted_and_reaches_the_designated_kernels", ok and counts(s.counts) == designated,
         f"{msg[:90]} | {s.counts}")
    K.invalidate_caches()


# ================================================================================================= outer entry points
def _run_inner():
    """Executed in the fresh process: blocker first, then every inner_* function; exits 1 on any failure."""
    install_blocker()
    import torch
    print(f"[MI inner] python {sys.version.split()[0]} torch {torch.__version__} cuda {torch.cuda.is_available()} "
          f"blocked {BLOCKED}", flush=True)
    only = set(a for a in sys.argv[1:] if a.startswith("inner_"))
    ran = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("inner_") and callable(fn) and (not only or name in only):
            print(f"[{name}]", flush=True)
            try:
                fn(); ran += 1; print("    PASS", flush=True)
            except _Skipped:
                pass
            except Exception as ex:                                        # noqa: BLE001
                import traceback; traceback.print_exc()
                _FAILS.append(f"{name}: {type(ex).__name__}: {ex}")
                print(f"    FAIL: {type(ex).__name__}: {ex}", flush=True)
    gate("inner.no_model_module_imported_at_exit", not blocked_imported(), str(blocked_imported()))
    print(f"[MI inner] {_COUNT[0]} gates, {len(_FAILS)} failures, {ran} inner tests", flush=True)
    for f in _FAILS:
        print(f"[MI inner] FAILURE: {f}", flush=True)
    sys.exit(1 if _FAILS else 0)


_RELAY = dict(executed=0, failed=0, skipped=0, routes={})      # the inner process's gates / routes, counted into the record
_GATE_LINE = re.compile(r"^\[MI .*\] (PASS|FAIL)\b")
_ROUTE_LINE = re.compile(r"^\[MI route\] ([A-Za-z_]+)=(.*)$")


def test_blocker_blocks_import_and_attribute_access():
    """The blocker itself (in THIS process, harmless: the runtime package never imports the blocked names)."""
    import importlib
    import importlib.util
    assert not any(n in sys.modules and sys.modules[n] is not None for n in BLOCKED), \
        "a model module / the installer is imported in this process: the battery must run from a clean interpreter"
    saved = {n: sys.modules.get(n, "<absent>") for n in BLOCKED}
    saved_mp = list(sys.meta_path)
    pkg = importlib.import_module("R3GAN2")
    had = "__getattr__" in vars(pkg)
    try:
        install_blocker()
        for n in BLOCKED:
            try:
                importlib.import_module(n); raise AssertionError(f"{n} imported")
            except ImportError:
                pass
            assert importlib.util.find_spec(n) is None                 # the None entry: nothing to find
            del sys.modules[n]                                            # without it the meta-path finder refuses
            try:
                importlib.util.find_spec(n); raise AssertionError(f"find_spec({n}) served")
            except ImportError:
                pass
            finally:
                sys.modules[n] = None
            try:
                getattr(pkg, n.split(".")[-1]); raise AssertionError(f"attribute {n} served")
            except ImportError:
                pass
        import R3GAN2.kernels.api  # noqa: F401 -- the API imports under the blocker
        assert not blocked_imported()
    finally:
        sys.meta_path[:] = saved_mp
        for n, v in saved.items():
            if v == "<absent>":
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = v
        if not had:
            try:
                del pkg.__getattr__
            except AttributeError:
                pass


def test_fresh_process_with_model_modules_blocked():
    """The whole inner battery in a fresh interpreter with the blocker active from the first line; its gate lines
    are relayed and counted into this battery's structured record."""
    if os.environ.get("R3GAN2_MI_INNER") == "1":
        _skip("inner run")
    env = dict(os.environ, R3GAN2_MI_INNER="1", TORCHDYNAMO_DISABLE="1")
    env["PYTHONPATH"] = _ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("R3GAN2_GATE_RESULTS_DIR", None)                        # the record is this process's, not the child's
    only = [a for a in sys.argv[1:] if a.startswith("inner_")]
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--inner", *only], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=int(os.environ.get("R3GAN2_TEST_TIMEOUT", "5400")))
    sys.stdout.write(p.stdout)
    sys.stdout.flush()
    lines = p.stdout.splitlines()
    gates = [l for l in lines if _GATE_LINE.match(l)]
    _RELAY["executed"] += len(gates)
    _RELAY["failed"] += sum(1 for l in gates if l.split("] ", 1)[1].startswith("FAIL"))
    _RELAY["skipped"] += sum(1 for l in lines if l.strip().startswith("skip:"))
    for l in lines:
        m = _ROUTE_LINE.match(l)
        if m:
            _RELAY["routes"][m.group(1)] = m.group(2)
    n_fail = sum(1 for l in lines if l.startswith("[MI inner] FAILURE"))
    assert p.returncode == 0, f"inner process rc={p.returncode} with {n_fail} failure lines (see the relayed log above)"
    assert "[MI inner]" in p.stdout and "FAILURE" not in p.stdout and gates, "no gate line relayed"


if __name__ == "__main__":
    if "--inner" in sys.argv:
        _run_inner()
    sys.exit(script_main("pytest_model_independence", globals(), extra=_RELAY))
