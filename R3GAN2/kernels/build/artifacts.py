# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Published extension artifact discovery, attempt-directory publication and direct import.

Layout of one content-addressed version directory (``<cache_root>/<extension>/<content_key>/``):

    <name>.so                 the PUBLISHED binary (the only file ranks import; moved here by ``_publish_attempt_binary``;
                              once it exists under the final name it is NEVER replaced)
    .build_identity.json      diagnostic identity of the publication (builder, attempt token, recovery provenance)
    .build_gate_stamp         readiness: written LAST, after the binary and the identity
    .build_failure.json       the elected builder's original exception (coordination.py)
    .build_recovery.json      bounded history of orchestration-lock takeovers of VERIFIED-dead local owners (coordination.py)
    .r3gan2_build_lock         the orchestration lock (coordination.py)
    <generated>.cu            generated compile units (identity._relocate_generated_sources)
    attempts/<token>/         ONE builder's private compile directory (torch's build_directory, so torch's FileBaton
                              ``lock``, ``build.ninja`` and the objects are private to that attempt); ``token`` is the
                              orchestration-lock token of the builder.  It carries the builder's owner record
                              (``.r3gan2_attempt_owner.json``: host, pid, process start time -- coordination.py), is
                              removed after a successful publication, kept after a failure for diagnosis and pruned
                              only once its owner is VERIFIED dead on this host (coordination._prune_stale_attempts).

SINGLE-HOST CACHE POLICY: the cache root may live on shared storage, but
every process that builds or publishes into an address runs on the SAME host as the lock owner it may replace.
No process ever writes into another process's attempt directory, nothing in this module deletes a file whose
provenance it cannot establish (a stale torch baton ``lock`` directly in the version directory, left by the layout
before 2026-09-18, is simply not consulted), and a binary under its final name is never replaced.
"""
from __future__ import annotations

import errno
import os
import shutil
from pathlib import Path


_ATTEMPTS_DIRNAME = "attempts"


# The owner record a builder writes into its own attempt directory (coordination._write_attempt_owner) so that the
# pruner can VERIFY the attempt's owner dead on this host long after the orchestration lock is gone.
_ATTEMPT_OWNER_NAME = ".r3gan2_attempt_owner.json"


class KernelBuildFailure(RuntimeError):
    """A failure of the build / publication protocol: the elected compiler process's compile / import /
    publication error, a publication that would replace a binary under its final name, or a gate that could not
    obtain a publication in time (a lock this host may not take over, a builder that never published)."""


class _FinalBinaryExists(KernelBuildFailure):
    """``_publish_attempt_binary`` found a file under the final name: it is never replaced (the loader then keeps
    or adopts what is there)."""


def _attempts_root(version_dir) -> Path:
    return Path(version_dir) / _ATTEMPTS_DIRNAME


def _attempt_dir(version_dir, token: str) -> Path:
    """The private compile directory of the builder holding the orchestration-lock ``token``."""
    if not token or Path(token).name != token or token in {".", ".."}:
        raise ValueError(f"attempt token must be one path segment, got {token!r}")
    return _attempts_root(version_dir) / token


def _extension_binary_path(build_dir: Path, name: str) -> Path:
    """Return the compiled Python-extension path produced for *name*.

    PyTorch JIT extensions use the platform's plain shared-library suffix
    (``.so`` on Linux, ``.pyd`` on Windows), while some compatible builders
    include a Python ABI suffix. Accept both without globbing unrelated files.
    """
    from importlib.machinery import EXTENSION_SUFFIXES

    build_dir = Path(build_dir)
    for suffix in EXTENSION_SUFFIXES:
        candidate = build_dir / f"{name}{suffix}"
        if candidate.is_file():
            return candidate
    expected = ", ".join(str(build_dir / f"{name}{suffix}")
                         for suffix in EXTENSION_SUFFIXES)
    raise FileNotFoundError(
        f"compiled extension {name!r} was not found; expected one of: "
        f"{expected}")


def _ext_fresh(build_dir: Path, name: str, sources) -> bool:
    """ninja-equivalent staleness: the built extension is at least as new as
    every source. A missing binary or source (for example, a not-yet-generated
    binding) counts as stale."""
    try:
        binary_mtime = _extension_binary_path(build_dir, name).stat().st_mtime
        return all(binary_mtime >= os.path.getmtime(str(s)) for s in sources)
    except OSError:
        return False


def _publication_state(version_dir, name: str, fingerprint: str) -> str:
    """What the version directory holds for this exact recipe:

        "complete"     the readiness stamp for ``fingerprint`` AND the binary under its final name (a publication
                       ranks may import: it is KEPT, never replaced)
        "binary-only"  a binary under its final name without a stamp for this fingerprint (a publication interrupted
                       after its binary landed, or a stamp removed by ``claim()`` / by hand): the binary is this
                       recipe's product by construction (nothing else ever writes that name at a content address)
                       and is never replaced; the owner of the lock completes the publication around it
        "unpublished"  no binary under the final name (a stamp without a binary counts as unpublished: the gate
                       treats it as incomplete and ``claim()`` removes it)
    """
    version_dir = Path(version_dir)
    try:
        _extension_binary_path(version_dir, name)
    except OSError:
        return "unpublished"
    try:
        stamped = (version_dir / ".build_gate_stamp").read_text() == fingerprint
    except OSError:
        stamped = False
    return "complete" if stamped else "binary-only"


def _fsync_dir(path: Path) -> None:
    """Best effort: persist a rename on filesystems that support directory fsync."""
    try:
        dir_fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _publication_error(action: str, exc: OSError, src, dst=None) -> KernelBuildFailure:
    where = f"{src}" if dst is None else f"{src} -> {dst}"
    errno_text = f"[Errno {exc.errno}] " if getattr(exc, "errno", None) is not None else ""
    return KernelBuildFailure(
        f"could not {action} the compiled extension ({where}): {errno_text}{exc.strerror or exc}. "
        f"The address stays unpublished (no readiness stamp); the attempt directory is kept for diagnosis.")


def _final_exists_error(exc: OSError, built, final) -> _FinalBinaryExists:
    errno_text = f"[Errno {exc.errno}] " if getattr(exc, "errno", None) is not None else ""
    return _FinalBinaryExists(
        f"could not publish the compiled extension ({built} -> {final}): {errno_text}{exc.strerror or exc}. "
        f"An entry already exists under the final name and is NEVER replaced (single-host cache "
        f"policy): a complete publication of this address is kept as it is; anything else under that "
        f"name must be removed by hand while no process uses it. The address stays unpublished by this attempt "
        f"(no readiness stamp from it); the attempt directory is kept for diagnosis.")


def _publish_attempt_binary(attempt_dir, version_dir, name: str, token: str) -> Path:
    """Move the binary compiled in ``attempt_dir`` into ``version_dir`` under its final name WITHOUT ever replacing
    an existing entry there.

    An existence check of the final name, then ONE ``os.replace`` of the finished file: the attempt directory
    lives inside the version directory, so this is a same-filesystem rename that MOVES the very inode this process
    imported (the compiler that produced it has exited): nothing that is open or mapped is ever unlinked -- on NFS
    an unlinked mapped file is silly-renamed (``.nfs...``) and pins its directory until process exit, which is why
    the binary is renamed out of the attempt rather than linked and unlinked.  Callers publish only while holding
    the orchestration lock, immediately after re-checking that ownership (loader.py), so the check-then-rename
    window is closed against every compliant publisher; a binary under its final name is never replaced
    (``_FinalBinaryExists``: the loader keeps a complete publication, adopts an unstamped one and refuses anything
    else).  Across filesystems (EXDEV, bind mounts) it falls back to a private temp copy next to the final name, the
    same existence check and ``os.replace``.  Every other OSError is raised as ``KernelBuildFailure`` naming the
    path and errno; a temp file never survives a failure.  Returns the published path."""
    attempt_dir = Path(attempt_dir)
    version_dir = Path(version_dir)
    try:
        built = _extension_binary_path(attempt_dir, name)
    except OSError as exc:
        raise _publication_error("locate", exc, attempt_dir / name) from exc
    final = version_dir / built.name

    def _raise_exists():
        exc = FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(final))
        raise _final_exists_error(exc, built, final) from exc      # the cause carries errno for the manifest

    if final.exists() or final.is_symlink():
        _raise_exists()
    try:
        os.replace(built, final)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise _publication_error("publish", exc, built, final) from exc
        tmp = version_dir / f".{built.name}.tmp.{os.getpid()}.{token}"
        try:
            with open(built, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            shutil.copymode(built, tmp)
        except OSError as copy_exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise _publication_error("copy", copy_exc, built, tmp) from copy_exc
        if final.exists() or final.is_symlink():
            try:
                tmp.unlink()
            except OSError:
                pass
            _raise_exists()
        try:
            os.replace(tmp, final)
        except OSError as replace_exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise _publication_error("publish", replace_exc, tmp, final) from replace_exc
    _fsync_dir(version_dir)
    return final


def _remove_attempt_dir(attempt_dir) -> str | None:
    """Remove a build attempt directory (objects, ninja files, torch's baton, the owner record; the binary has been
    published out of it, or is discarded here when a publication of the same address was kept / adopted).  Returns
    None on success, else a one-line reason: the directory is then left for the pruner (which removes it only once
    its owner -- this process -- is verified dead)."""
    attempt_dir = Path(attempt_dir)
    problems: list[str] = []

    def _onerror(fn, path, excinfo):
        exc = excinfo[1]
        problems.append(f"{getattr(fn, '__name__', fn)}({path}): {exc}")

    if attempt_dir.exists():
        shutil.rmtree(attempt_dir, onerror=_onerror)
    if problems:
        return "; ".join(problems[:3]) + (f"; +{len(problems) - 3} more" if len(problems) > 3 else "")
    try:
        attempt_dir.parent.rmdir()          # an empty attempts/ root goes too; a non-empty one (other attempts) stays
    except OSError:
        pass
    return None


def _import_compiled_extension(name: str, build_dir):
    """Import an already-published extension without entering the JIT loader.

    ``build_dir`` is the VERSION directory: the binary imported is the published
    one, never a file inside an attempt directory.  This mirrors the final
    import stage of ``torch.utils.cpp_extension.load`` but deliberately performs
    no source checks, Ninja generation, compilation, or PyTorch FileBaton
    acquisition. The build gate is responsible for making the binary visible
    only after the builder has compiled, imported and published it successfully.
    """
    from importlib import abc, util

    binary = _extension_binary_path(Path(build_dir), name)
    spec = util.spec_from_file_location(name, binary)
    if spec is None:
        raise ImportError(
            f"could not create an import specification for kernel extension "
            f"{name!r} at {binary}")
    if not isinstance(spec.loader, abc.Loader):
        raise ImportError(
            f"kernel extension {name!r} at {binary} has no usable import "
            f"loader")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
