# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""pytest bridge to the GPU batteries, so `pytest R3GAN2/kernels` is the FULL correctness gate on a GPU node.

tests/run_all.sh is the shell harness that runs every standalone battery script (tests/test_*.py, each a
separate process that builds its extensions, runs its gates and exits non-zero on failure) plus the pytest-native
modules.  This module runs the SAME list (tests/batteries.txt through tests/battery_manifest.py -- the one manifest
shared with run_all.sh and the release gate, so the three cannot drift) as one pytest case per battery: without CUDA every battery skips; with a GPU each runs in its own subprocess under the same timeout
(R3GAN2_TEST_TIMEOUT, default 3600 s) and fails with the tail of its log.  R3GAN2_TEST_QUICK=1 selects the short
forms (run_all.sh --quick).  `pytest -k "not battery"` keeps only the fast pytest-native checks.
"""
import os
import subprocess
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
_QUICK = os.environ.get("R3GAN2_TEST_QUICK", "0").strip() == "1"


def batteries(quick: bool = _QUICK):
    """[(name, [args...]), ...] exactly as run_all.sh runs them (the manifest's quick / full forms)."""
    sys.path.insert(0, _HERE)
    from battery_manifest import batteries as _manifest
    return _manifest(quick)


@pytest.mark.parametrize("name,args", batteries(), ids=[n for n, _ in batteries()])
def test_battery(name, args):
    if not torch.cuda.is_available():
        pytest.skip("CUDA")
    from battery_manifest import load
    battery = next(b for b in load() if b.name == name)
    if "sm100-only" in battery.flags and torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("sm100-only battery; numerical coverage is in test_arch_conformance")
    env = dict(os.environ)
    env["PYTHONPATH"] = _ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("TORCHDYNAMO_DISABLE", "1")
    if _QUICK:
        env["M005_SAN"] = "1"
        env["R3_QUICK"] = "1"
    timeout = float(env.get("R3GAN2_TEST_TIMEOUT", "3600"))
    p = subprocess.run([sys.executable, os.path.join(_HERE, name + ".py"), *args], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if p.returncode != 0:
        pytest.fail(f"{name} {' '.join(args)} exited {p.returncode}:\n" + "\n".join(p.stdout.splitlines()[-40:]))
