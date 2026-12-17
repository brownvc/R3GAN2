#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Compile (warm) every kernel extension of one backend WITHOUT a GPU.

    python R3GAN2/kernels/prebuild.py --arch sm100          # B200 (the training deployment)
    python R3GAN2/kernels/prebuild.py --arch eval89 | eval86   # the evaluator's shared per-op kernels (L40S / A6000)
    python R3GAN2/kernels/prebuild.py --arch sm100 --only gemm --only normweight   # label substring filters (OR)
    python R3GAN2/kernels/prebuild.py --list

Run it from the same conda environment and with the same CUDA_HOME / CUTLASS_DIR as the training run (see
kernels/prebuild.sh, which mirrors run.sh) on any machine with nvcc: a login node or a CPU node.  The build cache is
content-addressed on (sources, flags, arch, Python/torch ABI, nvcc + host compiler versions, CUTLASS checkout), NOT on
the GPU, so the binaries produced here are exactly the ones the training process on the GPU node will import (the
same per-extension "content key" is printed here and stamped under $R3GAN2_KERNEL_CACHE/<ext>/<key>/, default
~/.cache/r3gan2/kernels).  Nothing is executed on a device; no test is run.  Each extension is built by calling the
same loader function the training path uses, so no build recipe is duplicated here.

The header line shows the CUTLASS checkout the builds resolve through build.runtime.cutlass_dir() (CUTLASS_DIR, else
~/cutlass-main); a missing checkout is reported there as MISSING(...) and then in every FAIL line, never as a crash.
The --only filters select the extensions BEFORE anything runs; the summary counts selected / succeeded / failed over
that selection only.  Exit status: 0 = every selected extension ready; 1 = at least one failed (listed);
2 = usage (no --arch and no supported GPU, or --only matched nothing: the available labels are listed).

Why: the kernels compile lazily at first use (25 s .. 6 min each); in a multi-GPU run a rank that reaches a first-use
compile while the other ranks already sit in an all-reduce can trip the NCCL watchdog (10 min default).  Warm first.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]                       # repo root (the directory that contains R3GAN2/)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# target -> (compute capability, [(label, "module:callable"), ...]).  The callables are the production loaders
# (memoized), invoked with no arguments (R3GAN2_KERNEL_ARCH fixes the target without a GPU).  One entry per
# architecture of contract.ARCHS: the fused-block package of that architecture plus the shared per-op kernels.
_COMMON = [
    ("blockops (operand pack)",        "R3GAN2.kernels.ops.blockops:_ext"),
    ("normweight",                     "R3GAN2.kernels.ops.normweight:_ext"),
    ("resample (ratio-1 2x)",          "R3GAN2.kernels.ops.resample:ext"),
    ("resample_poly (ratio 2 / 4)",    "R3GAN2.kernels.ops.resample.poly:ext"),
    ("dbds_reduce (db/ds sweep)",      "R3GAN2.kernels.ops.dbds_reduce:_ext"),
]


def _arch_items(arch: str):
    """The four fused-block extensions of one architecture package through its own loaders."""
    return [
        (f"gemm_forward_{arch} (l1/l1n/l3)",   f"R3GAN2.kernels.{arch}.gemm_forward:_load"),
        (f"gemm_backward_{arch} (dx)",         f"R3GAN2.kernels.{arch}.gemm_backward:_load_ext"),
        (f"grouped_conv_{arch} (gconv32)",     f"R3GAN2.kernels.{arch}.grouped_conv:ext"),
        (f"grouped_wgrad_{arch} (wgrad)",      f"R3GAN2.kernels.{arch}.grouped_wgrad:build_extension"),
    ]


BACKENDS = {
    "sm80": ("80", _arch_items("sm80") + _COMMON),
    "sm86": ("86", _arch_items("sm86") + _COMMON),
    "sm89": ("89", _arch_items("sm89") + _COMMON),
    "sm90": ("90", _arch_items("sm90") + _COMMON),
    "sm100": ("100", _arch_items("sm100") + _COMMON),
    "sm120": ("120", _arch_items("sm120") + _COMMON),
}


def _resolve(spec: str):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


_ARCH_OF_CC = {(8, 0): "sm80", (8, 6): "sm86", (8, 9): "sm89", (9, 0): "sm90", (10, 0): "sm100", (12, 0): "sm120"}


def _detect_arch() -> str | None:
    """The target of the GPU in this machine, or None (no GPU, or a capability outside the deployment list)."""
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return _ARCH_OF_CC.get((int(major), int(minor)))
    except Exception:
        pass
    return None


def select_items(items, only):
    """The (label, spec) entries whose label contains any of the ``only`` substrings (case-insensitive); all of
    them when ``only`` is empty.  The selection is made BEFORE anything runs, so the counts reported afterwards
    are over what was actually attempted."""
    if not only:
        return list(items)
    wanted = [o.lower() for o in only]
    return [(label, spec) for label, spec in items if any(w in label.lower() for w in wanted)]


def _cutlass_root() -> str:
    """The CUTLASS checkout the builds will use, resolved by the one resolver (build.runtime.cutlass_dir), or the
    resolver's own error text when the checkout is missing -- reported, never raised, so a missing checkout is
    visible in the header and then in each extension's FAIL line."""
    from R3GAN2.kernels.build.runtime import cutlass_dir
    try:
        return cutlass_dir()
    except RuntimeError as ex:
        return f"MISSING ({ex})"


def run(arch: str, cc: str, selected, *, verbose: bool = False) -> int:
    """Build every entry of ``selected`` through its production loader; prints one line per extension and the
    selected / succeeded / failed summary.  Returns 1 if any build failed, else 0."""
    os.environ["R3GAN2_KERNEL_ARCH"] = cc                 # shared kernels: arch without a device query
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    if verbose:
        os.environ["R3GAN2_BUILD_VERBOSE"] = "1"
    from torch.utils.cpp_extension import CUDA_HOME
    from R3GAN2.kernels.build.cache import kernel_cache_dir
    print(f"[prebuild] backend {arch} (cc {cc})  CUDA_HOME={CUDA_HOME}  CUTLASS_DIR={_cutlass_root()}"
          f"  cache={kernel_cache_dir('x').parent}", flush=True)
    failed = []
    succeeded = 0
    t_all = time.time()
    for label, spec in selected:
        t0 = time.time()
        try:
            mod = _resolve(spec)()
            handle = mod[0] if isinstance(mod, tuple) else mod
            so = getattr(handle, "__file__", None) or getattr(getattr(handle, "_ext", None), "__file__", None) or ""
            key = Path(so).parent.name if so else "?"
            succeeded += 1
            print(f"[prebuild] ok   {label:40s} {time.time()-t0:6.1f} s  key {key}", flush=True)
        except Exception as ex:                       # keep going: one failure must not hide the others
            failed.append(label)
            print(f"[prebuild] FAIL {label:40s} {time.time()-t0:6.1f} s  {type(ex).__name__}: {str(ex).splitlines()[0][:160]}", flush=True)
    print(f"[prebuild] {arch}: selected {len(selected)}, succeeded {succeeded}, failed {len(failed)}"
          f" in {time.time()-t_all:.0f} s" + (f"; FAILED: {failed}" if failed else ""), flush=True)
    return 1 if failed else 0


def main(argv=None) -> int:
    """Exit status: 0 every selected extension built; 1 at least one failed (listed); 2 usage (no backend for
    this machine without --arch, or --only matched no extension of the backend)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", choices=sorted(BACKENDS), help="backend to build (default: the GPU in this machine, if any)")
    ap.add_argument("--only", action="append", default=[], help="substring filter on the extension label (repeatable)")
    ap.add_argument("--list", action="store_true", help="list the extensions of each backend and exit")
    ap.add_argument("--verbose", action="store_true", help="show the nvcc/ninja output (R3GAN2_BUILD_VERBOSE=1)")
    args = ap.parse_args(argv)
    if args.list:
        for be, (cc, items) in BACKENDS.items():
            print(f"{be} (cc {cc}):")
            for label, spec in items:
                print(f"    {label:40s} {spec}")
        return 0
    arch = args.arch or _detect_arch()
    if arch is None:
        print("no GPU visible, or this GPU's compute capability is outside the deployment list "
              "(cc 10.0 training; 8.6 / 8.9 evaluator shared ops): pass --arch " + "|".join(sorted(BACKENDS)), file=sys.stderr)
        return 2
    cc, items = BACKENDS[arch]
    selected = select_items(items, args.only)
    if not selected:
        print(f"[prebuild] --only {args.only} matches no extension of {arch}; available labels:", file=sys.stderr)
        for label, _spec in items:
            print(f"    {label}", file=sys.stderr)
        return 2
    return run(arch, cc, selected, verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())
