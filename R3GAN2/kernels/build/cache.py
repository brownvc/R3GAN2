# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""External cache paths and atomic generated-source writes."""
from __future__ import annotations

import os
import uuid
from pathlib import Path


_KERNEL_CACHE_ENV = "R3GAN2_KERNEL_CACHE"


def kernel_cache_root() -> Path:
    """Return the external root used for compiled kernel artifacts.

    ``R3GAN2_KERNEL_CACHE`` takes precedence. Otherwise the cache follows the
    XDG convention and falls back to ``~/.cache/r3gan2/kernels``. Build products
    must not be written into the installed source package, which may be
    read-only and may be shared by users with different Python/CUDA ABIs.
    """
    override = os.environ.get(_KERNEL_CACHE_ENV)
    if override:
        return Path(override).expanduser()

    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "r3gan2" / "kernels"


def kernel_cache_dir(component: str) -> Path:
    """Return the external cache root for one extension component."""
    if (not component or Path(component).name != component
            or component in {".", ".."}):
        raise ValueError(
            f"kernel cache component must be one path segment, got {component!r}")
    return kernel_cache_root() / component


def write_if_changed(path, content: str) -> bool:
    """Atomic write of a generated source, skipped when content is unchanged.
    Prevents per-import mtime bumps (which force ninja re-links on every
    launch) and torn reads when several ranks import concurrently: the write
    lands via os.replace of a private temp file.  The temp name carries the
    PID and a random suffix (``coordination._TEMP_FILE_RE``), so two publishers
    of one version directory (a builder that took over a verified-dead owner's
    lock next to the files that owner left, or a non-compliant second writer)
    never share a temp file, and a stray temp file names the writer whose death
    the pruner verifies on this host before removing it (single-host cache
    policy); a failed write leaves no temp behind."""
    path = Path(path)
    try:
        if path.read_text() == content:
            return False
    except OSError:
        pass
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}")
    try:
        tmp.write_text(content)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return True
