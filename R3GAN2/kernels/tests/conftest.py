# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# The test_*.py files here are standalone GPU scripts (each one builds its extensions, runs its gates and exits
# non-zero on failure; run them with tests/run_all.sh or one at a time with python).  They execute at import,
# so pytest must not collect them; the pytest-native regression checks live in pytest_*.py (see pytest.ini).
collect_ignore_glob = ["test_*.py"]
