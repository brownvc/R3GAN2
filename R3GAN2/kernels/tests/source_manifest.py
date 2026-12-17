#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Deterministic, versioned source manifest of the kernels tree.

    python tests/source_manifest.py [--root R3GAN2/kernels] [--write OUT.json] [--check OUT.json] [--digest]

Replaces the release gate's ad-hoc `find | sort | sha1sum` tree hash, whose result depended on the shell's sorting
locale (LC_ALL=C gives one value, en_US.UTF-8 another for the same bytes).  This manifest is locale-independent:
paths are POSIX-relative to the tree root, ordered by Unicode code point (Python's default str ordering), every
file's SHA-256 is recorded, and the digests are SHA-256 over the canonical "category<TAB>path<TAB>sha256<LF>" lines.

Categories (`validated` = part of `manifest_digest`, the value the release gate records as the tree identity):
  runtime  (validated)  every .py / .cu / .cuh / .cpp / .h outside tests/, tools/ and the <arch>/bench/ directories
  tests    (validated)  tests/*.py (batteries, pytest modules, helpers, this file)
  gate     (validated)  tests/*.sh and prebuild.sh (the release-gate / harness shell scripts)
  config   (validated)  tests/batteries.txt, pytest.ini
  aux      (listed)     tools/, <arch>/bench/, documentation (.md) and every other regular file
`full_digest` covers every listed file.  __pycache__, *.pyc / *.pyo / *.orig and .gitignore are ignored.
The JSON written by --write is the per-file manifest a reviewer can diff byte-wise against an archive; --check
recomputes and reports every added / removed / changed file against a saved manifest (exit 1 on any difference).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

SCHEMA = 1
_IGNORED_DIRS = {"__pycache__"}
_IGNORED_SUFFIXES = (".pyc", ".pyo", ".orig")
_IGNORED_NAMES = {".gitignore"}
_RUNTIME_EXT = (".py", ".cu", ".cuh", ".cpp", ".h")


def _category(rel: str) -> str:
    parts = rel.split("/")
    name = parts[-1]
    if parts[0] == "tests" and len(parts) == 2:
        if name.endswith(".py"):
            return "tests"
        if name.endswith(".sh"):
            return "gate"
        if name == "batteries.txt":
            return "config"
        return "aux"
    if rel == "prebuild.sh":
        return "gate"
    if rel == "pytest.ini":
        return "config"
    if parts[0] == "tools" or "bench" in parts[:-1]:
        return "aux"
    if name.endswith(_RUNTIME_EXT):
        return "runtime"
    return "aux"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(root) -> dict:
    root = Path(root).resolve()
    entries = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        for fn in filenames:
            if fn in _IGNORED_NAMES or fn.endswith(_IGNORED_SUFFIXES):
                continue
            p = Path(dirpath) / fn
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            entries.append({"path": rel, "category": _category(rel), "sha256": _sha256(p), "bytes": p.stat().st_size})
    entries.sort(key=lambda e: e["path"])          # code-point order: locale-independent
    validated = [e for e in entries if e["category"] != "aux"]

    def digest(items):
        h = hashlib.sha256()
        for e in items:
            h.update(f"{e['category']}\t{e['path']}\t{e['sha256']}\n".encode("utf-8"))
        return h.hexdigest()

    return {
        "schema": SCHEMA,
        "root": root.name,
        "ordering": "path, Unicode code point (Python str ordering), locale-independent",
        "line_format": "category<TAB>path<TAB>sha256<LF>, digests = SHA-256 over the lines in that order",
        "counts": {c: sum(1 for e in entries if e["category"] == c) for c in ("runtime", "tests", "gate", "config", "aux")},
        "manifest_digest": digest(validated),
        "full_digest": digest(entries),
        "files": entries,
    }


def compare(saved: dict, current: dict) -> list:
    a = {e["path"]: e for e in saved["files"]}
    b = {e["path"]: e for e in current["files"]}
    out = []
    for p in sorted(set(a) | set(b)):
        if p not in a:
            out.append(("added", p))
        elif p not in b:
            out.append(("removed", p))
        elif a[p]["sha256"] != b[p]["sha256"]:
            out.append(("changed", p))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--write", help="write the manifest JSON here")
    ap.add_argument("--check", help="compare the tree against this saved manifest (exit 1 on any difference)")
    ap.add_argument("--digest", action="store_true", help="print the validated manifest digest (short form first)")
    a = ap.parse_args(argv)
    m = build(a.root)
    if a.write:
        Path(a.write).parent.mkdir(parents=True, exist_ok=True)
        with open(a.write, "w") as f:
            json.dump(m, f, indent=1)
    if a.check:
        with open(a.check) as f:
            saved = json.load(f)
        diff = compare(saved, m)
        for kind, p in diff:
            print(f"{kind:8s} {p}")
        print(f"manifest check: {len(diff)} difference(s); saved digest {saved.get('manifest_digest', '?')[:12]} "
              f"current {m['manifest_digest'][:12]}")
        return 1 if diff else 0
    if a.digest or not a.write:
        print(f"{m['manifest_digest'][:12]} {m['manifest_digest']} full={m['full_digest'][:12]} "
              f"files={sum(m['counts'].values())} validated={sum(v for k, v in m['counts'].items() if k != 'aux')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
