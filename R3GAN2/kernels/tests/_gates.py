# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Structured pass/fail bookkeeping shared by the GPU batteries.

A battery creates one ``Gates("name")``, records every check through ``gate()`` (and every deliberate non-check
through ``skip()`` / ``decline()``), names the routes / configurations it actually exercised with ``route()``, and
ends with ``finish()``, which prints the one-line summary, writes ``<R3GAN2_GATE_RESULTS_DIR>/<name>.json`` when the
release gate asks for it, and returns the process exit code.  The release gate (tests/run_sm100_release_gate.sh)
reads that JSON instead of counting PASS/FAIL strings in the log, and requires a minimum number of EXECUTED checks
per battery, so a battery that silently ran nothing cannot pass.

The printed line format ``[<TAG> <name>] PASS|FAIL <detail>`` is kept for humans and for the legacy log parser.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time


class Gates:
    def __init__(self, battery: str, tag: str | None = None, verbose: bool = False):
        self.battery = battery
        self.tag = tag or battery
        self.verbose = verbose
        self.executed = 0
        self.failures: list[str] = []
        self.skips: list[str] = []
        self.declines: list[str] = []
        self.routes: dict[str, object] = {}
        self.t0 = time.time()

    # -- checks ---------------------------------------------------------------------------------------------------
    def gate(self, name: str, ok, detail: str = "") -> bool:
        """One executed check.  ``ok`` must be a plain truthy/falsy value; a NaN or a non-finite metric passed by
        mistake counts as a failure (``float('nan') > tol`` is False, which is exactly how a NaN slips through)."""
        if isinstance(ok, float) and math.isnan(ok):
            ok = False
        ok = bool(ok)
        self.executed += 1
        if not ok:
            self.failures.append(f"{name} {detail}".strip())
        if not ok or self.verbose:
            print(f"[{self.tag} {name}] {'PASS' if ok else 'FAIL'} {detail}", flush=True)
        return ok

    def skip(self, name: str, why: str) -> None:
        """A check that could not run here (no hardware / no surface).  Counted, reported, never a pass."""
        self.skips.append(f"{name}: {why}")
        print(f"[{self.tag} {name}] skip: {why}", flush=True)

    def decline(self, name: str, why: str) -> None:
        """An EXPECTED rejection that was verified (the battery checked the reason).  Not a check, not a skip."""
        self.declines.append(f"{name}: {why}")
        if self.verbose:
            print(f"[{self.tag} {name}] declined: {why}", flush=True)

    def route(self, name: str, value) -> None:
        """Record a route / configuration the battery exercised (for the coverage report)."""
        self.routes[name] = value

    # -- summary ----------------------------------------------------------------------------------------------------
    @property
    def ok(self) -> bool:
        return not self.failures

    def summary(self) -> dict:
        return dict(battery=self.battery, executed=self.executed, failed=len(self.failures), skipped=len(self.skips),
                    declined=len(self.declines), routes=self.routes, failures=self.failures, skips=self.skips,
                    declines=self.declines, seconds=round(time.time() - self.t0, 1), argv=sys.argv[1:])

    def finish(self, extra: dict | None = None) -> int:
        s = self.summary()
        if extra:
            s.update(extra)
        out = os.environ.get("R3GAN2_GATE_RESULTS_DIR")
        if out:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, f"{self.battery}.json"), "w") as f:
                json.dump(s, f, indent=1, default=str)
        print(f"[{self.tag}] executed {s['executed']} checks, {s['failed']} failed, {s['skipped']} skipped, "
              f"{s['declined']} expected rejections verified", flush=True)
        for fail in self.failures[:60]:
            print(f"[{self.tag}]   FAIL {fail}", flush=True)
        print(f"[{self.tag}] ALL GATES PASS" if self.ok else f"[{self.tag}] FAIL", flush=True)
        return 0 if self.ok else 1


def finite(*tensors) -> bool:
    """True iff every tensor is entirely finite (a NaN/Inf anywhere makes a numerical comparison void)."""
    import torch
    return all(bool(torch.isfinite(t.detach()).all()) for t in tensors)


def within(value: float, tol: float) -> bool:
    """``value <= tol`` that is False for NaN/Inf (the plain comparison is False for NaN too, but the negated
    form ``not (r > tol)`` is not; use this everywhere a metric gates a result)."""
    return math.isfinite(value) and value <= tol
