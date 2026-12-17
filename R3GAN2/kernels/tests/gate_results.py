#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Release-gate verdicts from structured battery results (used by tests/run_sm100_release_gate.sh).

    python tests/gate_results.py verdict RESULTS_DIR NAME RC MIN_EXECUTED [LOG]
        -> prints one line "STATUS executed=N failed=F skipped=S declined=D source=json|log" and exits 0/1
    python tests/gate_results.py summary RESULTS_DIR OUT.json NAME=STATUS ...
        -> writes the combined results.json (per battery record + environment) and exits 0

It also holds the script-mode runner of the pytest_* modules (``script_main``, with ``skip`` / ``Skipped``): run as
``python tests/pytest_<x>.py [test_name ...]`` a module executes its ``test_*`` functions, prints one block per test
and writes the SAME structured record (<R3GAN2_GATE_RESULTS_DIR>/<battery>.json: executed / failed / skipped) the
release gate reads for the tests/_gates.py batteries, so no pytest_* battery is counted from its log any more.

A battery passes ONLY when: it exited 0; its record exists (a structured JSON written through tests/_gates.py, or,
for the batteries that still print gates, a count parsed from the log); it EXECUTED at least MIN_EXECUTED checks
(zero-check runs are refused per battery, not just in the aggregate); it reports zero failures; and (unless the
gate allows skips) zero skips.  A log-parsed count is labelled source=log so the report shows which batteries have
not adopted structured results yet.
"""
from __future__ import annotations

import json
import os
import re
import sys

_GATE_LINE = re.compile(r"(\] (PASS|FAIL)\b|^\s*\[(PASS|FAIL)\]|^ *(PASS|FAIL)$|^\[M0|(PASS|FAIL) *$| OK$|FAIL$)")   # indented "[PASS] name" lines count too
_SKIP_LINE = re.compile(r"skip:")


def parse_log(path: str) -> dict:
    executed = failed = skipped = 0
    try:
        with open(path, errors="replace") as f:
            for line in f:
                if _GATE_LINE.search(line):
                    executed += 1
                    if "FAIL" in line:
                        failed += 1
                if _SKIP_LINE.search(line):
                    skipped += 1
    except OSError:
        pass
    return dict(executed=executed, failed=failed, skipped=skipped, declined=0, source="log")


def load_record(results_dir: str, name: str, log: str | None) -> dict:
    path = os.path.join(results_dir, f"{name}.json")
    try:
        with open(path) as f:
            rec = json.load(f)
        rec = dict(rec); rec["source"] = "json"
        for k in ("executed", "failed", "skipped", "declined"):
            rec[k] = int(rec.get(k, 0))
        return rec
    except (OSError, ValueError):
        return parse_log(log) if log else dict(executed=0, failed=0, skipped=0, declined=0, source="none")


def verdict(rec: dict, rc: int, min_executed: int, allow_skips: bool = False) -> tuple[bool, str]:
    reasons = []
    if rc != 0:
        reasons.append(f"exit {rc}")
    if rec["executed"] < min_executed:
        reasons.append(f"executed {rec['executed']} < required {min_executed}")
    if rec["failed"] > 0:
        reasons.append(f"{rec['failed']} failed")
    if rec["skipped"] > 0 and not allow_skips:
        reasons.append(f"{rec['skipped']} skipped")
    return (not reasons), "; ".join(reasons)


# ---------------------------------------------------------------- the script-mode runner of the pytest_* modules
class Skipped(Exception):
    """Raised by ``skip`` when a pytest_* module runs as a script: the runner counts it as a skip (pytest's own
    Skipped is a BaseException the script loop could not catch)."""


def skip(reason: str):
    """A test that cannot run here (only ever: no CUDA device).  Under pytest: pytest.skip; as a script: one
    ``    skip: <reason>`` line and Skipped.  On the B200 nothing skips -- the release gate refuses a skip."""
    if "pytest" in sys.modules and os.environ.get("PYTEST_CURRENT_TEST"):
        import pytest
        pytest.skip(reason)
    print(f"    skip: {reason}", flush=True)
    raise Skipped(reason)


def script_main(battery: str, namespace: dict, argv=None, extra: dict | None = None) -> int:
    """Run every ``test_*`` function of ``namespace`` (or only those named in ``argv``, sorted by name), print
    ``[name]`` then ``    PASS`` / ``    FAIL: ...`` / ``    skip: ...``, write the structured record
    ``<R3GAN2_GATE_RESULTS_DIR>/<battery>.json`` (executed = tests that ran + extra['executed'], failed, skipped:
    ``extra`` lets a module add the checks a child process relayed; ``extra['routes']`` the routes the module
    exercised -- arch / device / hardware_verified of its GPU tests -- for the coverage report) and return the
    exit code (1 iff a test failed)."""
    import traceback
    argv = list(sys.argv[1:] if argv is None else argv)
    only = {a for a in argv if a.startswith("test_")}
    ran = fails = skips = 0
    failures = []
    for name, fn in sorted(namespace.items()):
        if not (name.startswith("test_") and callable(fn)) or (only and name not in only):
            continue
        print(f"[{name}]", flush=True)
        try:
            fn()
            ran += 1
            print("    PASS", flush=True)
        except Skipped:
            skips += 1
        except Exception as ex:                                             # noqa: BLE001
            traceback.print_exc()
            ran += 1
            fails += 1
            failures.append(f"{name}: {type(ex).__name__}: {ex}")
            print(f"    FAIL: {type(ex).__name__}: {ex}", flush=True)
    extra = dict(extra or {})
    executed = ran + int(extra.get("executed", 0))
    failed = fails + int(extra.get("failed", 0))
    skipped = skips + int(extra.get("skipped", 0))
    print(f"{battery}: {executed} checks, {failed} failed, {skipped} skipped:", "FAIL" if failed else "PASS", flush=True)
    out = os.environ.get("R3GAN2_GATE_RESULTS_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"{battery}.json"), "w") as f:
            json.dump(dict(battery=battery, executed=executed, failed=failed, skipped=skipped, declined=0,
                           routes=dict(extra.get("routes") or {}), failures=failures, skips=int(skipped), argv=argv),
                      f, indent=1, default=str)
    return 1 if failed else 0


def main(argv):
    if not argv:
        print(__doc__); return 2
    if argv[0] == "verdict":
        results_dir, name, rc, min_executed = argv[1], argv[2], int(argv[3]), int(argv[4])
        log = argv[5] if len(argv) > 5 else None
        allow = os.environ.get("R3GAN2_GATE_ALLOW_SKIPS", "0") == "1"
        rec = load_record(results_dir, name, log)
        ok, why = verdict(rec, rc, min_executed, allow)
        rec.update(rc=rc, min_executed=min_executed, status="PASS" if ok else f"FAIL({why})")
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, f"{name}.verdict.json"), "w") as f:
            json.dump(rec, f, indent=1, default=str)
        print(f"{'PASS' if ok else 'FAIL'} executed={rec['executed']} failed={rec['failed']} skipped={rec['skipped']} "
              f"declined={rec['declined']} source={rec['source']}{(' [' + why + ']') if why else ''}")
        return 0 if ok else 1
    if argv[0] == "summary":
        results_dir, out = argv[1], argv[2]
        env = {}
        for kv in argv[3:]:
            k, _, v = kv.partition("=")
            env[k] = v
        records = {}
        for fn in sorted(os.listdir(results_dir)) if os.path.isdir(results_dir) else []:
            if fn.endswith(".verdict.json"):
                with open(os.path.join(results_dir, fn)) as f:
                    records[fn[:-len(".verdict.json")]] = json.load(f)
        summary = dict(environment=env, batteries=records,
                       totals=dict(batteries=len(records), executed=sum(r["executed"] for r in records.values()),
                                   failed=sum(r["failed"] for r in records.values()), skipped=sum(r["skipped"] for r in records.values()),
                                   structured=sum(1 for r in records.values() if r.get("source") == "json"),
                                   passed=sum(1 for r in records.values() if r.get("status") == "PASS")))
        with open(out, "w") as f:
            json.dump(summary, f, indent=1, default=str)
        print(f"summary: {summary['totals']}")
        return 0
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
