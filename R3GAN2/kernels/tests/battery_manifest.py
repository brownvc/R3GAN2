#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The one parser of tests/batteries.txt.

    python tests/battery_manifest.py [--quick] [--cc 10.0|any] [--format bash|names|categories]

``bash`` (default) prints one resolved line per battery, ``|``-separated and in manifest order:
    name|categories(;)|min_executed|flags(,)|args
so run_all.sh and run_sm100_release_gate.sh iterate the SAME list with the same quick forms and minimum counts;
``names`` prints the battery names; ``categories`` prints the distinct categories in first-seen order.  Entries flagged
``manual`` are listed (the manifest names every test module) but excluded from the run lists.
pytest_batteries.py imports ``batteries()`` directly.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import List

_HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(_HERE, "batteries.txt")


@dataclass
class Battery:
    name: str
    categories: List[str]
    min_full: int
    min_quick: int
    min_full_other: int
    min_quick_other: int
    flags: List[str] = field(default_factory=list)
    full_args: List[str] = field(default_factory=list)
    quick_args: List[str] = field(default_factory=list)

    def args(self, quick: bool) -> List[str]:
        return list(self.quick_args if quick else self.full_args)

    def min_executed(self, quick: bool, sm100: bool = True) -> int:
        if sm100:
            return self.min_quick if quick else self.min_full
        return self.min_quick_other if quick else self.min_full_other


def load(path: str = MANIFEST) -> List[Battery]:
    out: List[Battery] = []
    seen = set()
    with open(path) as f:
        for ln, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            cols = [c.strip() for c in line.split("|")]
            if len(cols) != 9:
                raise ValueError(f"{path}:{ln}: expected 9 columns, got {len(cols)}: {raw.rstrip()}")
            name, cats, mf, mq, mfo, mqo, flags, fa, qa = cols
            if not name or name in seen:
                raise ValueError(f"{path}:{ln}: missing or duplicate battery name {name!r}")
            seen.add(name)
            if not os.path.isfile(os.path.join(_HERE, name + ".py")):
                raise ValueError(f"{path}:{ln}: no such battery script tests/{name}.py")
            mf_i, mq_i = int(mf), int(mq)
            out.append(Battery(
                name=name,
                categories=[c.strip() for c in cats.split(";") if c.strip()] or ["uncategorized"],
                min_full=mf_i, min_quick=mq_i,
                min_full_other=int(mfo) if mfo else mf_i, min_quick_other=int(mqo) if mqo else mq_i,
                flags=[x.strip() for x in flags.split(",") if x.strip()],
                full_args=fa.split(), quick_args=qa.split()))
    if not out:
        raise ValueError(f"{path}: no batteries listed")
    return out


def is_manual(b: Battery) -> bool:
    """Listed for completeness but never run by the harnesses (research-recipe checks: see the module docstrings)."""
    return "manual" in b.flags


def batteries(quick: bool = False):
    """[(name, [args...]), ...] in manifest order (the run_all.sh / pytest_batteries.py list; manual entries excluded)."""
    return [(b.name, b.args(quick)) for b in load() if not is_manual(b)]


def categories(items: List[Battery]) -> List[str]:
    cats: List[str] = []
    for b in items:
        for c in b.categories:
            if c not in cats:
                cats.append(c)
    return cats


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cc", default="10.0", help="the gate's compute capability ('any' or a non-10.0 value selects the other-cc minima)")
    ap.add_argument("--format", choices=("bash", "names", "categories"), default="bash")
    a = ap.parse_args(argv)
    items = load()
    sm100 = a.cc == "10.0"
    if a.format == "names":
        print("\n".join(b.name for b in items))
    elif a.format == "categories":
        print("\n".join(categories(items)))
    else:
        for b in items:
            if is_manual(b):
                continue
            print("|".join([b.name, ";".join(b.categories), str(b.min_executed(a.quick, sm100)), ",".join(b.flags),
                            " ".join(b.args(a.quick))]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
