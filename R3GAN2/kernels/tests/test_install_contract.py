# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Standalone gates for installation mutations; shares application assertions."""
import sys
from pathlib import Path
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from _gates import Gates
from tests.test_models_gpu import (
    test_dtype_boundaries_and_install_lifecycle,
    test_install_failure_rolls_back,
)

gates = Gates('test_install_contract', verbose=True)
for check in (test_dtype_boundaries_and_install_lifecycle, test_install_failure_rolls_back):
    try:
        check()
    except Exception:
        traceback.print_exc()
        gates.gate(check.__name__, False)
    else:
        gates.gate(check.__name__, True)
sys.exit(gates.finish())
