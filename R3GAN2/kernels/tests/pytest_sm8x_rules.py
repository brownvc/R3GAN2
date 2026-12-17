#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Host-side (GPU-less) regression checks of the three sm8x packages (sm89 / sm86 / sm80): the
architecture interface is exposed with the exact signatures, every selection rule is
deterministic over the admissible domain and refuses outside it, no package contains a substitute route, a
decline, an environment switch or a process-global binding, and the kernel TUs carry no retired surface.
Nothing here builds or launches; the extensions are exercised by the GPU batteries on the respective hardware.

pytest-native (plain asserts) AND runnable as a script (`python tests/pytest_sm8x_rules.py [test_name ...]`; the
structured record goes to $R3GAN2_GATE_RESULTS_DIR through tests/gate_results.script_main).  The per-architecture
checks are generated as ``test_package_constants_and_interface_<arch>`` / ``test_rules_are_total_and_refuse_
outside_the_domain_<arch>`` (script mode has no parametrize).  pytest is NOT a dependency of the conda
environment: tests/run_all.sh and the release gate run this module as a script.
"""
from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _ROOT)          # unconditionally first: this tree's R3GAN2.kernels, whatever PYTHONPATH says
sys.path.insert(0, _HERE)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("R3GAN2_KERNEL_ARCH", "89")      # GPU-less: the runtime's capability query is never needed here
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")     # host-only: never touch a device, never build
from gate_results import script_main                  # noqa: E402

_KERNELS = os.path.dirname(_HERE)
ARCHS = ("sm89", "sm86", "sm80")
I32 = 2 ** 31 - 1


@contextlib.contextmanager
def _raises(exc):
    """The script-mode stand-in for pytest.raises: the block must raise ``exc``."""
    try:
        yield
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__} to be raised")


def _mods(arch):
    return {m: importlib.import_module(f"R3GAN2.kernels.{arch}.{m}")
            for m in ("gemm_forward", "gemm_backward", "grouped_conv", "grouped_wgrad")}


def _params(fn):
    return [(p.name, p.default if p.default is not p.empty else "<req>") for p in inspect.signature(fn).parameters.values()]


def _check_package_constants_and_interface(arch):
    from R3GAN2.kernels import contract as C
    from R3GAN2.kernels.build.runtime import ext_arch
    pkg = importlib.import_module(f"R3GAN2.kernels.{arch}")
    assert C.ARCHS[pkg.CC] == arch and pkg.ARCH == arch and pkg.EXT_ARCH == ext_arch(pkg.CC) == f"{pkg.CC[0]}{pkg.CC[1]}"
    assert pkg.DGRAD_STATS is False and callable(pkg.load)
    assert pkg.TARGET.cc == pkg.CC and pkg.TARGET.ext_arch == pkg.EXT_ARCH
    assert (arch in C.HARDWARE_UNVERIFIED) == (not pkg.TARGET.hardware_verified) == (not pkg.HARDWARE_VERIFIED)
    m = _mods(arch)
    gf, gb, gc, gw = m["gemm_forward"], m["gemm_backward"], m["grouped_conv"], m["grouped_wgrad"]
    assert callable(gf._load) and callable(gb._load_ext) and callable(gc.ext) and callable(gw.build_extension)
    assert _params(gf.config_for) == [("variant", "<req>"), ("M", "<req>"), ("N", "<req>"), ("K", "<req>")]
    assert _params(gb.tile_for) == [("M", "<req>"), ("epilogue", "slope")]
    assert _params(gf.FFNForward.l1)[1:] == [("x", "<req>"), ("w", "<req>"), ("bias", "<req>")]
    assert _params(gf.FFNForward.l1n)[1:] == [("x", "<req>"), ("w", "<req>"), ("bias", "<req>"), ("noise", "<req>"), ("scale", "<req>")]
    assert _params(gf.FFNForward.l3)[1:] == [("x", "<req>"), ("w", "<req>"), ("residual", "<req>")]
    assert _params(gb.FFNBackward.dx)[1:] == [("dY", "<req>"), ("W", "<req>"), ("residual", None), ("act", None)]
    assert _params(gc.gconv32_act) == [("x", "<req>"), ("w", "<req>"), ("alpha", 0.2), ("key", None)]
    assert _params(gc.gconv32_dgrad_slope) == [("dz2", "<req>"), ("w", "<req>"), ("a1", "<req>"), ("alpha", 0.2), ("key", None)]
    assert _params(gc.gconv32_conv_slope) == [("x", "<req>"), ("w", "<req>"), ("src", "<req>"), ("alpha", 0.2), ("key", None)]
    assert _params(gc.in_scope) == [("N", "<req>"), ("C", "<req>"), ("H", "<req>"), ("W", "<req>")]
    assert _params(gc.invalidate_caches) == [("key", None)] and _params(gc.warm) == [("device", None)]
    assert _params(gw.wgrad_config) == [("N", "<req>"), ("C", "<req>"), ("H", "<req>"), ("W", "<req>")]
    assert _params(gw.gconv_wgrad) == [("a1", "<req>"), ("dz2", "<req>")] and _params(gw.warm) == [("device", None)]
    assert not hasattr(gc, "gconv32") and not hasattr(gc, "gconv32_wgrad_maybe")       # retired surfaces
    # the thin packages bind the sm89 classes to their own target; the extension names carry the target
    if arch != "sm89":
        from R3GAN2.kernels.sm89 import gemm_backward as B89, gemm_forward as F89, grouped_conv as G89, grouped_wgrad as W89
        assert issubclass(gf.FFNForward, F89.FFNForward) and issubclass(gb.FFNBackward, B89.FFNBackward)
        assert isinstance(gc.SURFACE, G89.GroupedConv) and isinstance(gw.SURFACE, W89.GroupedWgrad)
        assert gc.SURFACE is not G89.SURFACE and gw.SURFACE is not W89.SURFACE and gc.SURFACE.target is pkg.TARGET


def _check_rules_are_total_and_refuse_outside_the_domain(arch):
    from R3GAN2.kernels.errors import UnsupportedOperation
    m = _mods(arch)
    gf, gb, gc, gw = m["gemm_forward"], m["gemm_backward"], m["grouped_conv"], m["grouped_wgrad"]
    for nb in (1, 2, 3, 4, 8, 16, 64, 128, 256, 512, 513, 1024, 2048):
        for H, W in ((8, 8), (16, 16), (32, 32), (48, 48), (64, 64), (16, 8), (32, 24), (48, 16), (12, 12), (8, 16), (16, 12)):
            M = nb * H * W
            for v, n_, k_ in (("L1", 3072, 1536), ("L1N", 3072, 1536), ("L3", 1536, 3072), ("L1", 1024, 512), ("L3", 512, 1024), ("L1", 8, 8)):
                if M * max(n_, k_) > I32:
                    with _raises(UnsupportedOperation):
                        gf.config_for(v, M, n_, k_)
                    continue
                tile = gf.config_for(v, M, n_, k_)
                assert isinstance(tile, str) and tile.startswith("tb") and tile in gf.TILES_USED
                assert gf.config_for(v, M, n_, k_) == tile                    # deterministic
            assert gb.tile_for(M) == gb.tile_for(M, "slope") and gb.tile_for(M, "residual").startswith("tb")
            for C_ in (128, 256, 1024, 2560, 3072):
                ok = gc.in_scope(nb, C_, H, W)
                assert ok == ((H == 8 and W == 8 and nb % 2 == 0) or (H % 16 == 0 and W % 8 == 0)), (arch, nb, C_, H, W)
                cfg, why = gw.designate(gw.RULE, nb, C_, H, W)
                assert (cfg is None) == (not ok) and (why is None) == ok
                if ok:
                    assert cfg in gw.CONFIGS_USED
                    for route in gc.ROUTES:
                        assert gc.RULE(route, nb, C_, H, W) in gc.CONFIGS_USED
    for bad in (("L1", 0, 3072, 1536), ("L1", 100, 3070, 1536), ("L1", 100, 3072, 1500), ("L1", 1, 4, 8), ("DXS", 100, 8, 8),
                ("L2", 100, 8, 8), ("L1", I32 + 1, 8, 8), ("L1", 2 ** 28, 16, 8)):
        with _raises(UnsupportedOperation):
            gf.config_for(*bad)
    for bad in ((0,), (I32 + 1,), (64, "plain")):
        with _raises(UnsupportedOperation):
            gb.tile_for(*bad)
    assert not gc.in_scope(0, 128, 16, 16) and not gc.in_scope(4, 0, 16, 16) and not gc.in_scope(4, 1000, 16, 16)
    assert not gc.in_scope(1, 2 ** 24, 16, 8192)                 # (16 W + 9) C overflow
    assert gw.violation(1, 8_000_000 // 128 * 128, 16, 16) is not None    # C * 288 overflow
    assert gw.violation(2, 128, 8, 8) is None and gw.violation(3, 128, 8, 8) is not None
    for spec_batch, cin, hid in ((512, 512, 1024), (512, 1536, 3072), (256, 1536, 3072), (2, 1536, 3072)):
        for res in (8, 16, 32):
            M = spec_batch * res * res
            gf.config_for("L1N", M, hid, cin); gf.config_for("L1", M, hid, cin); gf.config_for("L3", M, cin, hid)
            gb.tile_for(M); gb.tile_for(M, "residual")
            assert gc.in_scope(spec_batch, hid, res, res) and gw.designate(gw.RULE, spec_batch, hid, res, res)[0]


def _make(fn, arch):
    def test():
        fn(arch)
    name = f"test_{fn.__name__[len('_check_'):]}_{arch}"
    test.__name__ = test.__qualname__ = name
    test.__doc__ = f"{fn.__name__[len('_check_'):]} for {arch}"
    return test


for _arch in ARCHS:                     # the parametrized tests, one function per architecture (script mode)
    for _fn in (_check_package_constants_and_interface, _check_rules_are_total_and_refuse_outside_the_domain):
        _t = _make(_fn, _arch)
        globals()[_t.__name__] = _t


def test_seed_cells_reproduce_the_measured_winners():
    from R3GAN2.kernels.sm86 import gemm_backward as B86, gemm_forward as F86, grouped_conv as G86, grouped_wgrad as W86
    from R3GAN2.kernels.sm89 import gemm_backward as B89, gemm_forward as F89, grouped_conv as G89, grouped_wgrad as W89
    SW4, SW8 = "tb128x256_s4_sw4", "tb256x128_s3_sw8"
    for M in (65536, 262144, 1048576):
        assert F89.config_for("L1", M, 1024, 512) == SW4 and F89.config_for("L3", M, 512, 1024) == SW4 and B89.tile_for(M, "residual") == SW4
    assert [F89.config_for("L1N", M, 1024, 512) for M in (65536, 262144, 1048576)] == [SW4, SW4, SW8]
    assert [B89.tile_for(M) for M in (65536, 262144, 1048576)] == [SW4, SW8, SW8]
    assert F89.config_for("L1N", 524288, 1024, 512) == SW4 and F89.config_for("L1N", 524289, 1024, 512) == SW8
    assert B89.tile_for(131072) == SW4 and B89.tile_for(131073) == SW8
    for r in (8, 16, 32):
        assert G89.RULE("act", 1024, 1024, r, r) == G89.RULE("slope", 1024, 1024, r, r) == "gc_g2w8_s2"
        assert W89.RULE(1024, 1024, r, r) == "wg_w6_s4"
    assert [G89.RULE("act", 256, 1024, r, r) for r in (8, 16, 32)] == ["gc_g1w4_s2", "gc_g1w4_s3", "gc_g1w4_s3"]
    assert [G89.RULE("slope", 256, 1024, r, r) for r in (8, 16, 32)] == ["gc_g2w8_s2", "gc_g1w4_s3", "gc_g1w4_s3"]
    assert [W89.RULE(256, 1024, r, r) for r in (8, 16, 32)] == ["wg_w6_s2", "wg_w6_s4", "wg_w6_s4"]
    for M in (65536, 262144, 1048576):
        for v, n_, k_ in (("L1", 1024, 512), ("L1N", 1024, 512), ("L3", 512, 1024)):
            assert F86.config_for(v, M, n_, k_) == "tb128x128_s3_sw8"
        assert B86.tile_for(M) == B86.tile_for(M, "residual") == "tb128x128_s3_sw8"
    for r in (8, 16, 32):
        assert G86.RULE("act", 1024, 1024, r, r) == G86.RULE("slope", 1024, 1024, r, r) == "gc_g2w8_s2"
    assert [W86.RULE(1024, 1024, r, r) for r in (8, 16, 32)] == ["wg_w6_s3", "wg_w6_s3", "wg_w6_s4"]


def test_sm80_is_built_blind_with_documented_defaults():
    from R3GAN2.kernels import contract as C
    from R3GAN2.kernels.sm80 import TARGET, gemm_backward, gemm_forward, grouped_conv, grouped_wgrad
    assert "sm80" in C.HARDWARE_UNVERIFIED and TARGET.hardware_verified is False
    assert TARGET.cuda_flags() == ["-DNDEBUG", "-DR3GAN2_SM8X_TARGET=80", "-DGC_SMEM_SM_KB=164", "-DGC_SMEM_BLOCK_KB=163", "-DGC_MAX_THREADS_SM=2048"]
    assert gemm_forward.TILES_USED == ("tb128x256_s3_sw8",) and gemm_backward.tile_for(10 ** 6) == "tb128x256_s3_sw8"
    assert grouped_conv.CONFIGS_USED == ("gc_g2w8_s2",) and grouped_wgrad.CONFIGS_USED == ("wg_w6_s4",)
    from R3GAN2.kernels.sm89 import TARGET as T89
    from R3GAN2.kernels.sm86 import TARGET as T86
    assert T89.cuda_flags()[2:] == T86.cuda_flags()[2:] == ["-DGC_SMEM_SM_KB=100", "-DGC_SMEM_BLOCK_KB=99", "-DGC_MAX_THREADS_SM=1536"]
    assert T89.cuda_flags()[1] == "-DR3GAN2_SM8X_TARGET=89" and T86.cuda_flags()[1] == "-DR3GAN2_SM8X_TARGET=86"
    assert TARGET.smem_block_bytes > T89.smem_block_bytes == 99 * 1024


def _code_only(src: str) -> str:
    """The source without its string literals (docstrings) and comments: what the interpreter executes."""
    import io
    import tokenize
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.STRING, tokenize.COMMENT):
            continue
        out.append(tok.string if tok.type not in (tokenize.NEWLINE, tokenize.NL) else "\n")
    return " ".join(out)


def test_no_substitute_routes_env_switches_or_global_bindings():
    forbidden_attrs = {"conv2d", "conv_transpose2d", "convolution_backward", "conv2d_weight", "cudnn", "environ", "getenv"}
    forbidden_code = re.compile(r"\b(os\.environ|getenv|torch\.mm|F\.conv|torch\.nn\.functional|emit_bits|bind_arch|_BOUND|"
                                r"require_device|resolve_arch|research_env|widen_wgrad|gconv32_wgrad_maybe|autotune|R3GAN2_SM8\w*)\b")
    for arch in ARCHS:
        d = os.path.join(_KERNELS, arch)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".py"):
                continue
            src = open(os.path.join(d, fn)).read()
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    assert node.attr not in forbidden_attrs, (arch, fn, node.lineno, node.attr)
                if isinstance(node, ast.Name):
                    assert node.id not in forbidden_attrs, (arch, fn, node.lineno, node.id)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    assert node.func.id != "print", (arch, fn, node.lineno, "bare print()")
            hit = forbidden_code.search(_code_only(src))
            assert hit is None, (arch, fn, hit.group(0) if hit else None)
    # the shared kernel TUs carry no retired surface
    cu = os.path.join(_KERNELS, "sm89")
    gconv = open(os.path.join(cu, "gconv_kernel.cu")).read() + open(os.path.join(cu, "gconv_binding.cpp")).read()
    assert "run_plain" not in gconv and "has_epi" not in gconv and "mk_gW32" not in gconv and "gconv_run(" not in gconv
    assert not re.search(r"\bbits\b", gconv.replace("smem_ptr_flag_bits", "").replace("address bits", "").replace("sign bits", ""))
    gemm = open(os.path.join(cu, "gemm_ffn_kernel.cu")).read()
    assert "X(plain_" not in gemm and "#if R3GAN2_SM8X_TARGET == 80" in gemm and "#if R3GAN2_SM8X_TARGET == 80" in gconv
    assert "CFGS_LARGE" not in gemm and "CFGS_LARGE" not in gconv


def test_prebuild_table_names_the_four_loaders_of_every_sm8x_package():
    from R3GAN2.kernels import prebuild as PB
    for arch in ARCHS:
        cc, items = PB.BACKENDS[arch]
        pkg = importlib.import_module(f"R3GAN2.kernels.{arch}")
        assert cc == pkg.EXT_ARCH
        specs = [spec for _, spec in items[:4]]
        assert specs == [f"R3GAN2.kernels.{arch}.gemm_forward:_load", f"R3GAN2.kernels.{arch}.gemm_backward:_load_ext",
                         f"R3GAN2.kernels.{arch}.grouped_conv:ext", f"R3GAN2.kernels.{arch}.grouped_wgrad:build_extension"]
        for spec in specs:
            assert callable(PB._resolve(spec)), spec


if __name__ == "__main__":
    sys.exit(script_main("pytest_sm8x_rules", globals()))
