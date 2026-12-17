#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The source manifest (tests/source_manifest.py) is deterministic, categorized and locale-independent, and
its --check detects added / removed / changed files.  pytest-native AND script-runnable (`python
tests/pytest_manifest.py`; structured record through tests/gate_results.script_main).  Host-only."""
import json, os, subprocess, sys, tempfile
_HERE = os.path.dirname(os.path.abspath(__file__))
_KERNELS = os.path.abspath(os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)
import source_manifest as SM
from gate_results import script_main


def test_manifest_is_deterministic_and_categorized():
    a = SM.build(_KERNELS); b = SM.build(_KERNELS)
    assert a["manifest_digest"] == b["manifest_digest"] and a["full_digest"] == b["full_digest"]
    paths = [e["path"] for e in a["files"]]
    assert paths == sorted(paths)                                               # code-point order
    cats = {e["path"]: e["category"] for e in a["files"]}
    assert cats["tests/run_sm100_release_gate.sh"] == "gate" and cats["tests/batteries.txt"] == "config"
    assert cats["tests/source_manifest.py"] == "tests" and cats["ffn.py"] == "runtime"
    assert all(v != "runtime" for p, v in cats.items() if p.startswith("tools/") or "/bench/" in p)
    assert not any(p.endswith((".pyc", ".orig")) or "__pycache__" in p for p in paths)


def test_manifest_digest_is_locale_independent():
    outs = []
    for loc in ("C", "en_US.UTF-8", "C.UTF-8"):
        env = dict(os.environ, LC_ALL=loc, LANG=loc)
        p = subprocess.run([sys.executable, os.path.join(_HERE, "source_manifest.py"), "--root", _KERNELS, "--digest"],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        assert p.returncode == 0, p.stdout
        outs.append(p.stdout.split()[0])
    assert len(set(outs)) == 1, outs


def test_manifest_check_detects_added_removed_changed():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "kernels"); os.makedirs(os.path.join(root, "tests"))
        open(os.path.join(root, "a.py"), "w").write("x = 1\n"); open(os.path.join(root, "tests", "batteries.txt"), "w").write("# m\n")
        saved = SM.build(root)
        open(os.path.join(root, "a.py"), "w").write("x = 2\n"); open(os.path.join(root, "b.cu"), "w").write("// b\n")
        os.remove(os.path.join(root, "tests", "batteries.txt"))
        diff = SM.compare(saved, SM.build(root))
        assert sorted(diff) == [("added", "b.cu"), ("changed", "a.py"), ("removed", "tests/batteries.txt")], diff
        assert SM.build(root)["manifest_digest"] != saved["manifest_digest"]


if __name__ == "__main__":
    sys.exit(script_main("pytest_manifest", globals()))
