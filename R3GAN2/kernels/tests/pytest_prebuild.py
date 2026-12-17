#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""prebuild.py selection / exit-code contracts (the BACKENDS table has ONE
entry per architecture of contract.ARCHS -- sm80 / sm86 / sm89 / sm90 / sm100 / sm120, each = its four fused-block
loaders + the five shared per-op loaders (_COMMON, incl. the polyphase resampler) -- and _ARCH_OF_CC maps exactly
those six capabilities).  Host-only: no CUDA, no compile; prebuild._resolve and BACKENDS are monkeypatched to fakes
shaped like the real table.  pytest-native (plain asserts) AND runnable as a script (`python tests/pytest_prebuild.py
[test_name ...]`; structured record through tests/gate_results.script_main).

Covered -- prebuild.main: --only filters BEFORE execution (zero matches -> exit 2 with the label list, one match,
repeated filters), a partial failure -> exit 1 with the failed label, honest selected / succeeded / failed counts,
the CUTLASS root through build.runtime.cutlass_dir (a missing checkout is reported, not raised), --list and the
no-arch usage error, every architecture target runs ITS OWN four loaders plus the shared ones and forces its
capability digits into R3GAN2_KERNEL_ARCH; the REAL table: six targets whose cc strings are the capability digits,
each = the four loaders of its package (in interface order) + _COMMON, every spec resolving to a production
loader (imported, never called), no loader of another architecture in a target; _detect_arch maps the six exact
capabilities only (siblings 10.3 / 10.7 / 9.1 / 12.1 / 8.7 and 7.5 -> None, no GPU -> None).
"""
import contextlib
import io
import os
import sys
import tempfile
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _ROOT)          # unconditionally first: this tree's R3GAN2.kernels, whatever PYTHONPATH says
sys.path.insert(0, _HERE)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")     # host-only: never touch a device, never build
from gate_results import script_main

EXPECTED_ARCHS = {(8, 0): "sm80", (8, 6): "sm86", (8, 9): "sm89", (9, 0): "sm90", (10, 0): "sm100", (12, 0): "sm120"}
MODULES = ("gemm_forward", "gemm_backward", "grouped_conv", "grouped_wgrad")
LOADERS = {"gemm_forward": "_load", "gemm_backward": "_load_ext", "grouped_conv": "ext", "grouped_wgrad": "build_extension"}
COMMON_MODULES = ("blockops", "normweight", "resample", "resample.poly", "dbds_reduce")


@contextlib.contextmanager
def _env(**values):
    """Temporarily set (value) / unset (None) environment variables."""
    saved = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ================================================================ prebuild.py: --only selection and counts
class _FakeLoaders:
    """prebuild._resolve stand-in: records which specs were invoked; a spec containing 'bad' raises."""

    def __init__(self):
        self.calls = []

    def __call__(self, spec):
        def loader():
            self.calls.append(spec)
            if "bad" in spec:
                raise RuntimeError("nvcc: fake compile error")
            return type("Ext", (), {"__file__": f"/cache/{spec.split(':')[-1]}/KEY{len(self.calls)}/ext.so"})()
        return loader


_FAKE_COMMON = [("blockops (operand pack)", "fake:blockops"), ("normweight", "fake:normweight"),
                ("resample (ratio-1 2x)", "fake:resample"), ("resample_poly (ratio 2 / 4)", "fake:resample_poly"),
                ("dbds_reduce (db/ds sweep)", "fake:bad_dbds")]


def _fake_arch_items(arch):
    return [(f"gemm_forward_{arch} (l1/l1n/l3)", f"fake:{arch}_gemm_forward"),
            (f"gemm_backward_{arch} (dx)", f"fake:{arch}_gemm_backward"),
            (f"grouped_conv_{arch} (gconv32)", f"fake:{arch}_grouped_conv"),
            (f"grouped_wgrad_{arch} (wgrad)", f"fake:{arch}_grouped_wgrad")]


_FAKE_BACKENDS = {                     # the real table's shape: every arch = its four lanes + the shared ops
    "sm89": ("89", _fake_arch_items("sm89") + _FAKE_COMMON),
    "sm90": ("90", _fake_arch_items("sm90") + _FAKE_COMMON),
    "sm100": ("100", _fake_arch_items("sm100") + _FAKE_COMMON),
}


@contextlib.contextmanager
def _prebuild_fakes():
    from R3GAN2.kernels import prebuild as PB
    saved = (PB._resolve, PB.BACKENDS)
    loaders = _FakeLoaders()
    PB._resolve, PB.BACKENDS = loaders, _FAKE_BACKENDS
    tmp = tempfile.mkdtemp(prefix="r3gan2_prebuild_")
    try:
        with _env(R3GAN2_KERNEL_ARCH=None, R3GAN2_BUILD_VERBOSE=None, R3GAN2_KERNEL_CACHE=tmp, CUTLASS=None):
            yield PB, loaders
    finally:
        PB._resolve, PB.BACKENDS = saved
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def _run_main(PB, argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = PB.main(argv)
        except SystemExit as ex:                                        # argparse's own usage error (an unknown --arch)
            rc = ex.code
    return rc, out.getvalue(), err.getvalue()


def test_prebuild_only_without_match_is_a_usage_error_listing_labels():
    with _prebuild_fakes() as (PB, loaders):
        rc, out, err = _run_main(PB, ["--arch", "sm100", "--only", "NO_SUCH_EXTENSION"])
        assert rc == 2, (rc, out, err)
        assert loaders.calls == [], "no loader may run for an empty selection"
        assert "matches no extension of sm100" in err and "NO_SUCH_EXTENSION" in err
        for label, _spec in _FAKE_BACKENDS["sm100"][1]:
            assert label in err, (label, err)
        assert "ready" not in out and "succeeded" not in out          # no success summary for nothing done


def test_prebuild_only_single_match_runs_exactly_that_loader():
    with _prebuild_fakes() as (PB, loaders):
        rc, out, err = _run_main(PB, ["--arch", "sm100", "--only", "GROUPED_conv"])   # case-insensitive
        assert rc == 0, (rc, out, err)
        assert loaders.calls == ["fake:sm100_grouped_conv"]
        assert "[prebuild] ok   grouped_conv_sm100" in out
        assert "selected 1, succeeded 1, failed 0" in out, out
        assert "gemm_forward" not in out.split("selected")[0].split("\n", 1)[1]     # unselected labels not reported
        assert os.environ.get("R3GAN2_KERNEL_ARCH") == "100"           # the shared-ops arch for the loaders


def test_prebuild_repeated_only_filters_union():
    with _prebuild_fakes() as (PB, loaders):
        rc, out, err = _run_main(PB, ["--arch", "sm100", "--only", "gemm_forward", "--only", "normweight"])
        assert rc == 0, (rc, out, err)
        assert loaders.calls == ["fake:sm100_gemm_forward", "fake:normweight"]   # table order, both filters
        assert "selected 2, succeeded 2, failed 0" in out
        assert "key KEY1" in out and "key KEY2" in out


def test_prebuild_partial_failure_exits_1_and_names_the_label():
    with _prebuild_fakes() as (PB, loaders):
        rc, out, err = _run_main(PB, ["--arch", "sm100"])
        assert rc == 1, (rc, out, err)
        assert len(loaders.calls) == 9                                 # a failure never hides the later builds (4 + 5)
        assert "[prebuild] FAIL dbds_reduce (db/ds sweep)" in out and "fake compile error" in out
        assert "selected 9, succeeded 8, failed 1" in out
        assert "FAILED: ['dbds_reduce (db/ds sweep)']" in out
        # the --only form with a failing selection also exits 1 and counts only the selection
        loaders.calls.clear()
        rc, out, err = _run_main(PB, ["--arch", "sm100", "--only", "dbds"])
        assert rc == 1 and loaders.calls == ["fake:bad_dbds"] and "selected 1, succeeded 0, failed 1" in out


def test_prebuild_every_arch_target_runs_its_own_loaders():
    """Every architecture target builds ITS OWN four fused-block loaders plus the shared per-op kernels, for its
    own compute capability; another architecture's loaders are not in its selection."""
    with _prebuild_fakes() as (PB, loaders):
        for arch, cc in (("sm89", "89"), ("sm90", "90"), ("sm100", "100")):
            loaders.calls.clear()
            rc, out, err = _run_main(PB, ["--arch", arch, "--only", "normweight", "--only", "resample", "--only", "blockops"])
            assert rc == 0, (rc, out, err)
            assert loaders.calls == ["fake:blockops", "fake:normweight", "fake:resample", "fake:resample_poly"]   # table order
            assert f"backend {arch} (cc {cc})" in out and os.environ.get("R3GAN2_KERNEL_ARCH") == cc
            loaders.calls.clear()
            rc, out, err = _run_main(PB, ["--arch", arch, "--only", "gemm_forward", "--only", "wgrad"])
            assert rc == 0 and loaders.calls == [f"fake:{arch}_gemm_forward", f"fake:{arch}_grouped_wgrad"], (arch, loaders.calls)
            assert f"[prebuild] ok   gemm_forward_{arch}" in out and f"[prebuild] ok   grouped_wgrad_{arch}" in out
            other = "sm90" if arch != "sm90" else "sm89"
            rc, out, err = _run_main(PB, ["--arch", arch, "--only", f"gemm_forward_{other}"])   # another arch's lane
            assert rc == 2 and f"matches no extension of {arch}" in err


def test_prebuild_header_reports_cutlass_root_or_its_absence():
    from R3GAN2.kernels.build.runtime import cutlass_dir
    with _prebuild_fakes() as (PB, _loaders):
        missing = os.path.join(tempfile.gettempdir(), "r3gan2_no_such_cutlass_checkout")
        with _env(CUTLASS_DIR=missing):
            try:
                cutlass_dir()
            except RuntimeError as ex:
                expected = str(ex)
            else:
                raise AssertionError("cutlass_dir did not raise for a missing checkout")
            rc, out, err = _run_main(PB, ["--arch", "sm100", "--only", "normweight"])
            assert rc == 0 and "CUTLASS_DIR=MISSING (" in out and expected in out, out
            assert "~/cutlass" not in out and "CUTLASS=" not in out.replace("CUTLASS_DIR=", "")
        with tempfile.TemporaryDirectory() as fake_checkout:
            os.makedirs(os.path.join(fake_checkout, "include", "cutlass"))
            open(os.path.join(fake_checkout, "include", "cutlass", "cutlass.h"), "w").close()
            with _env(CUTLASS_DIR=fake_checkout):
                rc, out, err = _run_main(PB, ["--arch", "sm100", "--only", "normweight"])
                assert rc == 0 and f"CUTLASS_DIR={fake_checkout}" in out, out


def test_prebuild_list_and_no_arch_paths():
    with _prebuild_fakes() as (PB, loaders):
        rc, out, err = _run_main(PB, ["--list"])
        assert rc == 0 and loaders.calls == []
        for arch, (cc, items) in _FAKE_BACKENDS.items():
            assert f"{arch} (cc {cc}):" in out
            for label, spec in items:
                assert label in out and spec in out, (arch, label)
        saved = PB._detect_arch
        PB._detect_arch = lambda: None
        try:
            rc, out, err = _run_main(PB, [])
            assert rc == 2 and "--arch " + "|".join(sorted(_FAKE_BACKENDS)) in err and loaders.calls == []
        finally:
            PB._detect_arch = saved
        rc, out, err = _run_main(PB, ["--arch", "eval89"])              # not a target any more: argparse refuses it
        assert rc == 2 and loaders.calls == []
        rc, out, err = _run_main(PB, ["--arch", "sm75"])                # never a target
        assert rc == 2 and loaders.calls == []


# ================================================================ the REAL table and the capability map
def test_backends_table_matches_the_architecture_table():
    """prebuild.BACKENDS: one entry per package of contract.ARCHS, cc string = the capability digits, the four
    production loaders of the package first (the architecture interface's order), then _COMMON (the five shared per-op
    loaders incl. the polyphase resampler); every spec resolves to a callable (never called); no target lists
    another architecture's module."""
    import importlib
    from R3GAN2.kernels import contract as C
    from R3GAN2.kernels import prebuild as PB
    assert dict(C.ARCHS) == EXPECTED_ARCHS, dict(C.ARCHS)
    assert set(PB.BACKENDS) == set(EXPECTED_ARCHS.values())
    common = PB._COMMON
    assert len(common) == 5 and [spec.split(":")[0] for _, spec in common] == [f"R3GAN2.kernels.ops.{m}" for m in COMMON_MODULES]
    assert any("resample_poly" in label for label, _ in common) and any("ratio 2 / 4" in label for label, _ in common)
    for cc, arch in EXPECTED_ARCHS.items():
        cc_str, items = PB.BACKENDS[arch]
        assert cc_str == f"{cc[0]}{cc[1]}", (arch, cc_str)
        assert items[-len(common):] == common and len(items) == len(common) + 4, (arch, len(items))
        specs = [spec for _, spec in items[:4]]
        assert specs == [f"R3GAN2.kernels.{arch}.{m}:{LOADERS[m]}" for m in MODULES], (arch, specs)
        assert all(arch in label for label, _ in items[:4]), [label for label, _ in items[:4]]
        others = set(EXPECTED_ARCHS.values()) - {arch}
        for label, spec in items:                                      # every spec resolves to a production loader (never called)
            fn = PB._resolve(spec)
            assert callable(fn), (arch, label, spec)
            modname = spec.split(":")[0]
            assert not any(part in others for part in modname.split(".")), (arch, spec)
            assert importlib.import_module(modname) is not None
    assert dict(PB._ARCH_OF_CC) == EXPECTED_ARCHS


def test_detect_arch_maps_exact_capabilities_only():
    import torch
    from R3GAN2.kernels import prebuild as PB
    saved = (torch.cuda.get_device_capability, torch.cuda.is_available)
    try:
        cases = [(cc, arch) for cc, arch in EXPECTED_ARCHS.items()]
        cases += [(cc, None) for cc in ((10, 3), (10, 7), (9, 1), (12, 1), (8, 7), (8, 1), (7, 5), (11, 0))]
        for cap, want in cases:
            torch.cuda.get_device_capability = lambda device=None, _c=cap: _c
            torch.cuda.is_available = lambda: True
            assert PB._detect_arch() == want, (cap, want, PB._detect_arch())
        torch.cuda.get_device_capability = lambda device=None: (10, 0)
        torch.cuda.is_available = lambda: False
        assert PB._detect_arch() is None                                   # no GPU: no target (the caller passes --arch)
    finally:
        torch.cuda.get_device_capability, torch.cuda.is_available = saved


if __name__ == "__main__":
    sys.exit(script_main("pytest_prebuild", globals()))
