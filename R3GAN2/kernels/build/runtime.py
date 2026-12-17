# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Runtime environment parsing, banners, logging, and CUTLASS resolution."""
from __future__ import annotations

import os
from pathlib import Path

from .coordination import is_lead_rank


# Console policy of the kernels package: by default the ONLY output is the pair of
# lines around an actual kernel compilation ("compiling X" / "compiled X"), printed
# by the one process that compiles (rank 0).  Cached loads, other ranks, banners,
# autotune reports and warnings are silent unless R3GAN2_KERNEL_VERBOSE=1.
def kernel_verbose() -> bool:
    return (os.environ.get("R3GAN2_KERNEL_VERBOSE") or "").strip().lower() in ("1", "true", "yes", "on")


def log(tag: str, msg: str) -> None:
    """Verbose-only, lead-rank-only informational line."""
    if kernel_verbose() and is_lead_rank():
        print(f"[{tag}] {msg}", flush=True)


def announce(msg: str) -> None:
    """One of the two lines a kernel compilation prints (lead rank only)."""
    if is_lead_rank():
        print(f"[kernels] {msg}", flush=True)


# ---------------------------------------------------------------- CUDA host compiler
_DEFAULT_CUDA_HOST_CXX = "/usr/bin/g++"


def cuda_host_compiler():
    """The host C++ compiler the sm100 production lanes hand to nvcc (``-ccbin``): a path, or None for nvcc's own
    default.  ONE choice for grouped_conv / pair_ffn / sparse_dgrad_slope instead of three literal flags.

    ``R3GAN2_CUDA_HOST_CXX`` overrides: a path selects that compiler; an EMPTY value passes no ``-ccbin`` at all, so
    nvcc uses ``$CC`` (torch.utils.cpp_extension appends ``-ccbin $CC`` when the flags carry none) or the gcc it
    finds on PATH.  Unset: ``/usr/bin/g++``, the system compiler the sm100 lanes have always pinned (inside the
    conda env, PATH / CXX point at ``x86_64-conda-linux-gnu-c++``, which is NOT what those kernels are built and
    certified with), when it exists; on a machine without it the lanes fall back to nvcc's default (a verbose-only
    warning).  Whatever is resolved here is what the build identity probes (``build/identity``: the CUDA host
    compiler is a separate probed entry next to the ordinary C++ compiler), so replacing that compiler -- not just
    the flag text -- selects a new content key."""
    v = os.environ.get("R3GAN2_CUDA_HOST_CXX")
    if v is not None:
        v = v.strip()
        return v or None
    if os.path.isfile(_DEFAULT_CUDA_HOST_CXX):
        return _DEFAULT_CUDA_HOST_CXX
    log("kernels", f"WARNING: CUDA host compiler {_DEFAULT_CUDA_HOST_CXX} not found; nvcc picks its own "
                   f"(set R3GAN2_CUDA_HOST_CXX to pin one)")
    return None


def cuda_host_compiler_flags() -> list:
    """nvcc flags selecting cuda_host_compiler(): ``['-ccbin=<path>']`` (the exact spelling the sm100 lanes have
    always used, so their content keys keep the same flag text) or ``[]`` for nvcc's default."""
    cxx = cuda_host_compiler()
    return [f"-ccbin={cxx}"] if cxx else []


def env_flag(name: str, default: bool) -> bool:
    """Boolean env knob: 1/true/yes/on vs 0/false/no/off (case-insensitive).
    Unrecognized values fall back to the default (reported under R3GAN2_KERNEL_VERBOSE)."""
    v = os.environ.get(name)
    if v is None:
        return default
    s = v.strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    log("kernels", f"WARNING: unrecognized {name}={v!r}; using default {default}")
    return default


def env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    try:
        return int(v) if v is not None else default
    except ValueError:
        log("kernels", f"WARNING: non-integer {name}={v!r}; using default {default}")
        return default


def banner(tag: str, msg: str) -> None:
    """Informational line: verbose-only, lead-rank-gated (kept for callers)."""
    log(tag, msg)


_LEGACY_CUTLASS_WARNED = False


def cutlass_dir(default: str | None = None) -> str:
    """The one CUTLASS resolver: CUTLASS_DIR env, else ~/cutlass-main.
    Validates the checkout (raise with instructions, never sys.exit). Warns
    once if the retired CUTLASS env var is set but CUTLASS_DIR is not
   ."""
    global _LEGACY_CUTLASS_WARNED
    legacy = os.environ.get("CUTLASS")
    if legacy and not os.environ.get("CUTLASS_DIR") and not _LEGACY_CUTLASS_WARNED:
        _LEGACY_CUTLASS_WARNED = True
        banner("kernels", f"WARNING: legacy CUTLASS={legacy} is IGNORED "
               f"")
    d = os.environ.get("CUTLASS_DIR") or default or os.path.expanduser("~/cutlass-main")
    if not (Path(d) / "include" / "cutlass" / "cutlass.h").is_file():
        raise RuntimeError(
            f"CUTLASS not found at {d!r} -- set CUTLASS_DIR to a checkout root")
    return d


def device_cc(device=None):
    """(major, minor) of the target GPU.  R3GAN2_KERNEL_ARCH (e.g. "100", "89", "86") overrides the
    device query so the extensions can be compiled on a machine without a GPU (kernels/prebuild.py); the content-
    addressed build cache does not depend on the device, only on this arch string and the toolchain."""
    forced = os.environ.get("R3GAN2_KERNEL_ARCH", "").strip().lower().lstrip("sm_")
    if forced:
        digits = "".join(ch for ch in forced if ch.isdigit())
        if len(digits) < 2:
            raise RuntimeError(f"R3GAN2_KERNEL_ARCH={forced!r}: expected a compute capability like 100 / 89 / 86")
        return int(digits[:-1]), int(digits[-1])
    import torch
    return tuple(torch.cuda.get_device_capability(device))


_CC_BY_DEV: dict = {}


def cached_device_cc(device=None):
    """device_cc() for ``device`` (a torch.device / index; None = the current CUDA device), cached per device index
    (get_device_capability costs ~30 us).  Extension loaders key their caches on this so a process that drives
    more than one GPU architecture loads the right build for each tensor's device.  Without a GPU (prebuild under
    R3GAN2_KERNEL_ARCH) the key is -1."""
    import torch
    if device is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
    else:
        device = torch.device(device)
        if device.type != "cuda":
            raise RuntimeError(f"kernel extensions need a CUDA device, got {device}")
        idx = device.index if device.index is not None else torch.cuda.current_device()
    cc = _CC_BY_DEV.get(idx)
    if cc is None:
        cc = _CC_BY_DEV[idx] = device_cc(None if idx < 0 else idx)
    return cc


# nvcc arch string of every extension per compute capability: the architecture table of contract.ARCHS.
# Architecture-specific targets (sm_90a / sm_100a / sm_120a) run on that one
# capability only; the sm8x targets are built per capability.  Any other capability is an error here, never a
# silent fall-through to another build (and a binary built for one target is never loaded on another: the
# extension names carry the target, build/identity keys on it).
_EXT_ARCH = {(8, 0): "80", (8, 6): "86", (8, 9): "89", (9, 0): "90a", (10, 0): "100a", (12, 0): "120a"}


def ext_arch_supported(cap) -> bool:
    """Whether the shared (per-op) extensions have a build target for this compute capability."""
    return (int(cap[0]), int(cap[1])) in _EXT_ARCH


def ext_arch(cap) -> str:
    """nvcc arch string of the shared (per-op) extensions for a compute capability (raises for one outside the
    deployment list)."""
    key = (int(cap[0]), int(cap[1]))
    arch = _EXT_ARCH.get(key)
    if arch is None:
        known = ", ".join(f"{a}.{b}" for a, b in sorted(_EXT_ARCH))
        raise RuntimeError(f"no kernel build target for compute capability {key[0]}.{key[1]}: the kernels are built for "
                           f"cc {known} only")
    return arch
