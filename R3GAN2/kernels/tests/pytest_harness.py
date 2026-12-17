#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Self-tests of the test harness: the comparison and reporting logic must FAIL on the inputs it exists to catch.

Reproduces the 2026-09-16 review's false passes as assertions (pytest-native, also runnable as a script through
tests/gate_results.script_main; host-only, no CUDA needed):
  _gates        a NaN handed to gate() is a failure; within() / finite() reject NaN and Inf; finish() writes the
                structured record with the executed / failed / skipped / declined counts
  gate_results  verdict() refuses zero executed checks, failures, skips, a nonzero exit and a count below the
                battery's minimum; parse_log() counts gate lines the way the legacy path did and a JSON record wins;
                script_main() (the pytest_* modules' runner) counts ran / failed / skipped tests plus a child's relayed
                checks into the same record and returns the exit code
  manifest      battery_manifest.load() refuses a malformed line, a duplicate name, a missing script and an empty
                manifest, and resolves the quick / full forms and the other-cc minima
  mutation      mutation_check.classify() distinguishes an intended assertion / a kernel fault from infrastructure
                failures and survival, and verify_clean() finds every anchor exactly once in the live tree
tests/mutation_check.py mutates the comparison functions (h1 / h4 / h5) and expects THIS file to notice.
"""
import contextlib
import io
import json
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import torch

from _gates import Gates, finite, within
import gate_results as GR
from gate_results import script_main


@contextlib.contextmanager
def _results_dir():
    """A temporary R3GAN2_GATE_RESULTS_DIR (the release gate's own is restored afterwards)."""
    prev = os.environ.get("R3GAN2_GATE_RESULTS_DIR")
    with tempfile.TemporaryDirectory() as d:
        os.environ["R3GAN2_GATE_RESULTS_DIR"] = d
        try:
            yield d
        finally:
            if prev is None:
                del os.environ["R3GAN2_GATE_RESULTS_DIR"]
            else:
                os.environ["R3GAN2_GATE_RESULTS_DIR"] = prev


# ---------------------------------------------------------------- _gates
def test_gates_nan_and_falsy_are_failures():
    g = Gates("t", verbose=False)
    with contextlib.redirect_stdout(io.StringIO()):          # the exercised FAIL lines must not reach the battery log
        assert g.gate("nan", float("nan")) is False and len(g.failures) == 1
        assert g.gate("inf-le", float("inf") <= 1.0) is False
        assert g.gate("ok", 1 == 1) is True
    assert g.executed == 3 and g.ok is False


def test_within_and_finite_reject_nonfinite():
    assert within(0.5, 1.0) and not within(float("nan"), 1.0) and not within(float("inf"), 1.0) and not within(2.0, 1.0)
    assert finite(torch.zeros(3)) and not finite(torch.tensor([0.0, float("nan")])) and not finite(torch.tensor([float("inf")]))


def test_gates_summary_and_json():
    with _results_dir() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            g = Gates("unit_batt", verbose=False)
            g.gate("a", True); g.gate("b", False, "why"); g.skip("c", "no hw"); g.decline("d", "documented"); g.route("r", 1)
            rc = g.finish()
        rec = json.load(open(os.path.join(d, "unit_batt.json")))
    assert rc == 1 and rec["executed"] == 2 and rec["failed"] == 1 and rec["skipped"] == 1 and rec["declined"] == 1 and rec["routes"] == {"r": 1}


# ---------------------------------------------------------------- release-gate verdicts
def test_gate_results_verdict_rules():
    ok, _ = GR.verdict(dict(executed=10, failed=0, skipped=0, declined=0), 0, 5); assert ok
    assert not GR.verdict(dict(executed=0, failed=0, skipped=0, declined=0), 0, 1)[0], "zero executed must fail"
    assert not GR.verdict(dict(executed=10, failed=1, skipped=0, declined=0), 0, 5)[0]
    assert not GR.verdict(dict(executed=10, failed=0, skipped=1, declined=0), 0, 5)[0]
    assert GR.verdict(dict(executed=10, failed=0, skipped=1, declined=0), 0, 5, allow_skips=True)[0]
    assert not GR.verdict(dict(executed=10, failed=0, skipped=0, declined=0), 1, 5)[0], "a nonzero exit must fail"
    assert not GR.verdict(dict(executed=4, failed=0, skipped=0, declined=0), 0, 5)[0], "below the minimum must fail"


def test_gate_results_parse_log_and_record_precedence():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "x.log")
        open(log, "w").write("[X a] PASS\n[X b] FAIL bad\nnoise\n    skip: no hw\n  [PASS] indented gate  detail\n[X] ALL GATES PASS\n")
        rec = GR.parse_log(log)
        assert rec == dict(executed=4, failed=1, skipped=1, declined=0, source="log"), rec
        json.dump(dict(executed=7, failed=0, skipped=0, declined=2), open(os.path.join(d, "x.json"), "w"))
        rec = GR.load_record(d, "x", log)
        assert rec["source"] == "json" and rec["executed"] == 7 and rec["declined"] == 2
        assert GR.load_record(d, "missing", None)["source"] == "none"


def test_script_main_counts_and_writes_the_structured_record():
    """The pytest_* modules' script runner: passed / failed / skipped tests, a child's relayed counts (``extra``),
    the name selection, the exit code and the JSON record the release gate reads."""
    def test_a():
        pass

    def test_b():
        raise AssertionError("bad")

    def test_c():
        GR.skip("no hw")                                                 # the script path: prints the line, raises Skipped
    ns = dict(test_a=test_a, test_b=test_b, test_c=test_c, helper=lambda: None)
    under_pytest = os.environ.pop("PYTEST_CURRENT_TEST", None)          # exercise the SCRIPT branch of skip() either way
    try:
        with _results_dir() as d, contextlib.redirect_stdout(io.StringIO()) as buf, contextlib.redirect_stderr(io.StringIO()):
            rc = GR.script_main("unit_script", ns, argv=[], extra=dict(executed=5, failed=1, skipped=2))
            rec = json.load(open(os.path.join(d, "unit_script.json")))
            rc2 = GR.script_main("unit_script2", ns, argv=["test_a", "--flag"])
            rec2 = json.load(open(os.path.join(d, "unit_script2.json")))
    finally:
        if under_pytest is not None:
            os.environ["PYTEST_CURRENT_TEST"] = under_pytest
    out = buf.getvalue()
    assert rc == 1 and (rec["executed"], rec["failed"], rec["skipped"]) == (7, 2, 3) and rec["battery"] == "unit_script"
    assert rec["failures"] == ["test_b: AssertionError: bad"]
    assert rc2 == 0 and (rec2["executed"], rec2["failed"], rec2["skipped"]) == (1, 0, 0) and rec2["argv"] == ["test_a", "--flag"]
    assert "[test_a]" in out and "    PASS" in out and "    FAIL: AssertionError: bad" in out and "    skip: no hw" in out
    assert "unit_script: 7 checks, 2 failed, 3 skipped: FAIL" in out and "unit_script2: 1 checks, 0 failed, 0 skipped: PASS" in out
    assert "[helper]" not in out and out.count("[test_b]") == 1                # only test_* functions, once each


# ---------------------------------------------------------------- the manifest parser
def test_battery_manifest_refuses_malformed_manifests():
    import battery_manifest as BM
    here = os.path.dirname(BM.MANIFEST)

    def load(text):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=here, delete=False) as f:
            f.write(text)
        try:
            return BM.load(f.name)
        finally:
            os.unlink(f.name)

    def refused(text, what):
        try:
            load(text)
        except ValueError as ex:
            assert what in str(ex), (what, str(ex))
        else:
            raise AssertionError(f"a manifest with {what!r} was accepted")
    good = "pytest_harness | harness self-test | 10 | 8 | 6 | 4 | torchrun, manual | --full a | --quick\n"
    items = load("# comment\n\n" + good + "pytest_manifest | a; b | 3 | 3 | | | | |\n")
    b0, b1 = items
    assert b0.name == "pytest_harness" and b0.categories == ["harness self-test"] and b0.flags == ["torchrun", "manual"]
    assert (b0.min_full, b0.min_quick, b0.min_full_other, b0.min_quick_other) == (10, 8, 6, 4)
    assert b0.args(False) == ["--full", "a"] and b0.args(True) == ["--quick"] and BM.is_manual(b0)
    assert b0.min_executed(quick=False, sm100=True) == 10 and b0.min_executed(True, True) == 8
    assert b0.min_executed(False, False) == 6 and b0.min_executed(True, False) == 4
    assert b1.categories == ["a", "b"] and (b1.min_full_other, b1.min_quick_other) == (3, 3) and not BM.is_manual(b1)
    assert BM.categories(items) == ["harness self-test", "a", "b"]
    refused("pytest_harness | c | 1 | 1 | | | |\n", "expected 9 columns")
    refused(good + good, "duplicate battery name")
    refused("no_such_battery_xyz | c | 1 | 1 | | | | |\n", "no such battery script")
    refused("# nothing\n", "no batteries listed")
    refused(" | c | 1 | 1 | | | | |\n", "missing or duplicate battery name")
    real = BM.load()
    assert real and all(os.path.isfile(os.path.join(here, b.name + ".py")) for b in real)


# ---------------------------------------------------------------- mutation testing: classification + anchors
def test_mutation_check_classifies_outcomes_and_anchors_exist():
    import mutation_check as MC
    assert MC.classify(0, "anything at all\nFAIL") == "survived"
    assert MC.classify(1, "[X a] PASS\n[X b] FAIL bad\n") == "assertion"
    assert MC.classify(1, "[test_x]\n    FAIL: AssertionError: nope\n") == "assertion"
    assert MC.classify(1, "pytest_x: 3 checks, 1 failed, 0 skipped: FAIL\n") == "assertion"
    assert MC.classify(1, "RuntimeError: CUDA error: an illegal memory access was encountered\n") == "fault"
    assert MC.classify(1, "[X b] FAIL\nModuleNotFoundError: No module named 'x'\n") == "infrastructure"
    assert MC.classify(1, "ninja: build stopped: subcommand failed.\n[X b] FAIL\n") == "infrastructure"
    assert MC.classify(1, "Traceback (most recent call last):\nKeyError: 'y'\n") == "unclassified"
    assert MC.verify_clean() == [], "a mutation is applied to the live tree (or an anchor moved)"
    names = [m["name"] for m in MC.MUTATIONS]
    assert len(names) == len(set(names)) and {"h1_within_accepts_nan", "h4_gate_accepts_nan_ok", "h5_gate_accepts_zero_checks"} <= set(names)
    for m in MC.MUTATIONS:                                              # every anchor exactly once; every target exists
        src = open(os.path.join(MC._K, m["file"])).read()
        for o in (m["old"] if isinstance(m["old"], list) else [m["old"]]):
            assert src.count(o) == 1, (m["name"], o[:60])
        for script, _args in m["tests"]:
            assert os.path.isfile(os.path.join(_HERE, script)), (m["name"], script)


if __name__ == "__main__":
    sys.exit(script_main("pytest_harness", globals()))
