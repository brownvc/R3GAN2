# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Single public extension-build and publication pipeline.

Flow of one ``load_kernel_extension`` call (2026-09-18, under the SINGLE-HOST CACHE POLICY of build/artifacts.py):

  1. content key -> ``<cache_root>/<content_key>/`` (the version directory, the published address)
  2. ``build_gate``: "cached" -> import the PUBLISHED binary from the version directory; "build" -> this process
     owns the orchestration lock (``.r3gan2_build_lock``).  A lock is taken over only when its owner is VERIFIED
     dead on this host (coordination.py); a foreign host's, an unreadable or a live local owner's lock is waited
     for and then reported as ``KernelBuildFailure`` naming the owner and the policy.
  3. the builder prunes attempts of verified-dead local owners (never by age alone, never another host's) and
     stray temp files, then compiles in its OWN attempt directory ``<version_dir>/attempts/<lock token>/`` (torch's
     build_directory, so torch's FileBaton ``lock``, ``build.ninja`` and the objects are private to this attempt:
     no baton is ever shared or deleted); the attempt carries this builder's owner record
     (``.r3gan2_attempt_owner.json``) so a later pruner can verify it dead.
  4. publication, serialized by the orchestration lock and atomic step by step with readiness LAST, only while
     this process still owns the lock (ownership is re-checked immediately before the binary lands):
       * a COMPLETE publication of the address (stamp + binary) found under the lock is kept and this attempt's
         binary discarded (same content key = same recipe): an inode readers may have mapped is never replaced;
       * an UNPUBLISHED address receives this attempt's binary by ONE ``os.replace`` behind an existence check of
         the final name (a binary under the final name is NEVER replaced, ``artifacts._publish_attempt_binary``),
         then ``.build_identity.json``, the failure manifest is cleared and ``.build_gate_stamp`` is written last;
       * a binary under the final name WITHOUT a stamp (a publication interrupted after its binary landed, or a
         stamp removed by ``claim()`` / by hand) is adopted as it is -- it is this recipe's product by
         construction -- and the publication is completed around it (identity records ``adopted-existing``).
     A builder whose lock was lost (only a non-compliant actor can remove a live local owner's lock) re-enters the
     gate and publishes only as the owner again, or keeps the complete publication it then finds.  Every rename /
     copy error is a ``KernelBuildFailure`` naming the path and errno; the address then stays unpublished
     by this attempt (no stamp from it) and the attempt is kept.
  5. a successful attempt directory is removed; a failed one is kept for diagnosis and named in the failure
     manifest (a failure manifest is published only by the lock owner); the lock is released.

Deployment: the 4 ranks of a training run share ONE node and one cache root; multi-host runs use separate cache
roots (R3GAN2_KERNEL_CACHE per host) or prebuilt artifacts (prebuild.py); the loader refuses to take over a foreign
host's lock by design.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path

from .artifacts import (
    KernelBuildFailure,
    _FinalBinaryExists,
    _attempt_dir,
    _extension_binary_path,
    _import_compiled_extension,
    _publication_state,
    _publish_attempt_binary,
    _remove_attempt_dir,
)
from .cache import kernel_cache_dir, write_if_changed
from .coordination import (
    _BuildLockHeartbeat,
    _build_failure_path,
    _build_lock_path,
    _clear_build_failure,
    _owned_lock_metadata,
    _owned_lock_token,
    _prune_stale_attempts,
    _publish_build_failure,
    _release_build_lock,
    _write_attempt_owner,
    build_gate,
    dist_rank,
)
from .identity import (
    _CONTENT_KEY_SCHEMA,
    _content_address_key,
    _normalized_path,
    _relocate_generated_sources,
    _runtime_build_identity,
    _versioned_extension_name,
)
from .runtime import announce, banner, cutlass_dir, env_flag, log


_CUDA_UNDEFS = [
    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_HALF2_OPERATORS__",
]


def load_kernel_extension(name: str, sources, *, arch: str,
                          build_dir=None,
                          extra_cuda_cflags=(), extra_cflags=(),
                          extra_ldflags=(), extra_include_paths=(),
                          gate_headers=(), gen_sources=None,
                          cutlass_root=None,
                          verbose: bool | None = None, tag: str | None = None):
    """THE loader. Every kernel extension in this tree builds through here.

    ``build_dir`` is a cache root, not a mutable output directory. When it is
    omitted, the cache lives outside the source package under
    ``R3GAN2_KERNEL_CACHE`` or the platform user cache directory. The loader
    hashes the ordered source/header contents, generated-source contents,
    explicit build recipe, Python/PyTorch ABI, CUDA/NVCC and host compiler
    versions (both the C++ compiler of the .cpp units and the host compiler
    nvcc runs for the .cu units, resolved from the CUDA flags' ``-ccbin`` /
    ``$CC`` / nvcc's default), and CUTLASS checkout state. It then builds into
    ``<build_dir>/<content-key>`` with a module name suffixed by that key.
    Completed addresses are immutable and different runtime/toolchain/source
    versions can coexist safely.

    One global rank-0 process enters PyTorch's JIT loader, in a private
    attempt directory of that address (see the module docstring). Other ranks
    only wait for and import the exact published address selected by the same
    ABI identity.
    """
    from torch.utils.cpp_extension import CUDA_HOME

    tag = tag or name
    original_sources = [str(s) for s in sources]
    headers = [str(h) for h in gate_headers]
    cl = str(cutlass_root) if cutlass_root is not None else cutlass_dir()
    if build_dir is None:
        cache_root = kernel_cache_dir(name)
    else:
        cache_root = Path(build_dir).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if verbose is None:
        verbose = env_flag("R3GAN2_BUILD_VERBOSE", False)
    banner(tag, f"building against CUTLASS at {cl}")

    cflags = ["-O2", "-std=c++17", *extra_cflags]
    cuda_cflags = [
        "-O3", "-std=c++17",
        "--expt-relaxed-constexpr", "--expt-extended-lambda",
        *_CUDA_UNDEFS,
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        *extra_cuda_cflags,
    ]
    ldflags = list(extra_ldflags)
    includes = [f"{cl}/include", f"{cl}/tools/util/include",
                *[str(p) for p in extra_include_paths]]
    generated = {Path(p): c for p, c in (gen_sources or {}).items()}
    runtime_identity = _runtime_build_identity(
        cutlass_root=cl,
        cuda_home=CUDA_HOME,
        cuda_cflags=cuda_cflags,      # resolves + probes the CUDA host compiler (-ccbin / $CC / nvcc default)
    )

    content_key = _content_address_key(
        name=name,
        arch=arch,
        cutlass_root=cl,
        cuda_home=CUDA_HOME,
        cflags=cflags,
        cuda_cflags=cuda_cflags,
        ldflags=ldflags,
        includes=includes,
        sources=original_sources,
        gate_headers=headers,
        generated=generated,
        runtime_identity=runtime_identity,
    )
    versioned_name = _versioned_extension_name(name, content_key)
    version_dir = cache_root / content_key
    version_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    sources, generated = _relocate_generated_sources(
        original_sources,
        generated,
        cache_root=cache_root,
        version_dir=version_dir,
    )

    # Keep the stamp human-readable while binding it to the immutable address.
    recipe_hash = hashlib.sha256(json.dumps({
        "schema": _CONTENT_KEY_SCHEMA,
        "content_key": content_key,
        "module_name": versioned_name,
        "arch": arch,
        "cutlass_root": _normalized_path(cl),
        "cuda_home": _normalized_path(CUDA_HOME) if CUDA_HOME else None,
        "runtime_identity": runtime_identity,
    }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    fingerprint = f"content-v{_CONTENT_KEY_SCHEMA}|{content_key}|{recipe_hash}"

    def _gen_current() -> bool:
        for path, content in generated.items():
            try:
                if path.read_text() != content:
                    return False
            except OSError:
                return False
        return True

    def _gate() -> str:
        return build_gate(
            name=versioned_name,
            build_dir=version_dir,
            sources=sources + headers,
            tag=tag,
            fingerprint=fingerprint,
            content_probe=_gen_current if generated else None,
            source_mtime_check=False,
        )

    role = _gate()
    if role == "cached":
        return _import_compiled_extension(versioned_name, version_dir)

    # The only default console output of the kernels package: one line when this
    # process starts compiling an extension, one when it has finished.
    import time as _time
    _t_compile = _time.time()
    announce(f"compiling {tag} for sm_{arch} (first use of this kernel on this machine) ...")
    heartbeat = None
    attempt_dir = None
    phase = "starting build heartbeat"
    try:
        from torch.utils.cpp_extension import load

        token = _owned_lock_token(_build_lock_path(version_dir))
        if token is None:
            raise RuntimeError(f"[{tag}] build_gate returned 'build' without an owned orchestration lock for "
                               f"{version_dir}")
        heartbeat = _BuildLockHeartbeat(version_dir)
        heartbeat.start()
        lock_metadata = _owned_lock_metadata(version_dir) or {}
        recovered = lock_metadata.get("recovered")

        # Bounded retention: attempts of earlier builds of THIS address whose owner is VERIFIED dead on this host
        # (and unchanged for R3GAN2_BUILD_STALE_LOCK_AFTER), and stray temp files of dead local writers.  Never raises.
        phase = "pruning stale build attempts"
        _prune_stale_attempts(version_dir, keep_token=token, tag=tag)

        phase = "publishing generated sources"
        for path, content in generated.items():
            write_if_changed(path, content)

        # The isolated attempt directory: torch's build_directory for THIS build only.  torch's FileBaton
        # ("<attempt>/lock"), build.ninja and the objects are private to it, so nothing here ever inspects or
        # deletes a baton -- not this attempt's, not a previous owner's, and not a "lock" left directly in the
        # version directory by the pre-2026-09-18 layout.  The owner record written first lets a later pruner
        # verify this builder dead before it removes the attempt.
        phase = "preparing the isolated build attempt directory"
        attempt_dir = _attempt_dir(version_dir, token)
        try:
            attempt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            _write_attempt_owner(attempt_dir, token=token, rank=dist_rank())
        except OSError as exc:
            raise KernelBuildFailure(f"[{tag}] could not create the build attempt directory {attempt_dir}: "
                                     f"[Errno {exc.errno}] {exc.strerror or exc}") from exc
        if recovered:
            log(tag, f"took over the orchestration lock of a verified-dead owner ({recovered.get('reason', '?')}); "
                     f"building in {attempt_dir}, the previous attempt "
                     f"{recovered.get('previous_attempt') or '(pre-attempt layout: the version directory)'} "
                     f"is left alone")
        phase = "compilation or extension import"
        module = load(
            name=versioned_name,
            sources=sources,
            extra_cflags=cflags,
            extra_cuda_cflags=cuda_cflags,
            extra_ldflags=ldflags or None,
            extra_include_paths=includes,
            build_directory=str(attempt_dir),
            verbose=verbose,
        )

        # Publication is serialized by the orchestration lock and happens ONLY while this process owns it.  Under
        # the single-host policy no compliant lead takes over a live local owner's lock; if it is gone anyway (a
        # non-compliant actor), this builder re-enters the gate like any other lead and publishes only as the
        # owner again, or keeps the complete publication it finds.  The binary lands first (never over an existing
        # one), then the diagnostic metadata, then the readiness stamp LAST, each step atomic, so a metadata-write
        # failure cannot advertise a partial address.
        phase = "publishing the compiled binary"
        publication = None
        while publication is None:
            if _owned_lock_metadata(version_dir) is None:
                log(tag, f"the orchestration lock of {version_dir} is no longer owned by this process; re-entering "
                         f"the build gate before publishing")
                heartbeat.stop()
                phase = "re-entering the build gate for publication"
                if _gate() == "cached":
                    published = _extension_binary_path(version_dir, versioned_name)
                    publication = "kept-existing"
                    break
                heartbeat = _BuildLockHeartbeat(version_dir)
                heartbeat.start()
                phase = "publishing the compiled binary"
            state = _publication_state(version_dir, versioned_name, fingerprint)
            if state == "complete":
                # Another builder of this address finished first (under the lock: it is complete and it stays).
                # Same content key = same recipe: keep it; a binary other processes may have mapped is never replaced.
                log(tag, f"{version_dir} holds a complete publication; keeping it and discarding this attempt's binary")
                published = _extension_binary_path(version_dir, versioned_name)
                publication = "kept-existing"
                break
            if _owned_lock_metadata(version_dir) is None:      # re-checked immediately before the binary lands
                continue
            if state == "unpublished":
                try:
                    published = _publish_attempt_binary(attempt_dir, version_dir, versioned_name, token)
                except _FinalBinaryExists:
                    if _publication_state(version_dir, versioned_name, fingerprint) == "unpublished":
                        raise                       # something that is not a binary squats the final name
                    continue                        # a binary appeared meanwhile: keep or adopt it, never replace
                publication = "published"
            else:
                # "binary-only": this recipe's binary under its final name without a stamp.  Never replaced;
                # this process compiled and imported the same recipe, and completes the publication around it.
                published = _extension_binary_path(version_dir, versioned_name)
                publication = "adopted-existing"
                log(tag, f"{published} exists without a readiness stamp; adopting it (never replaced) and "
                         f"discarding this attempt's binary")
            phase = "publishing build identity"
            rank = dist_rank()
            identity = {
                "schema": _CONTENT_KEY_SCHEMA,
                "content_key": content_key,
                "base_name": name,
                "module_name": versioned_name,
                "cache_root": _normalized_path(cache_root),
                "build_directory": _normalized_path(version_dir),
                "published_binary": _normalized_path(published),
                "publication": publication,
                "attempt": {"token": token, "directory": _normalized_path(attempt_dir)},
                "builder": {"hostname": socket.gethostname(), "pid": os.getpid(),
                            "rank": 0 if rank is None else rank},
                "recovered": recovered,
                "runtime_identity": runtime_identity,
            }
            write_if_changed(
                version_dir / ".build_identity.json",
                json.dumps(identity, indent=2, sort_keys=True) + "\n",
            )
            phase = "publishing build readiness"
            _clear_build_failure(version_dir)
            write_if_changed(version_dir / ".build_gate_stamp", fingerprint)
        announce(f"compiled {tag} for sm_{arch} in {int(_time.time() - _t_compile)}s")

        # The attempt served its purpose: its binary now lives under the published name (this process keeps
        # running that same inode), or was discarded for the publication that was kept / adopted.
        phase = "cleaning up the build attempt directory"
        problem = _remove_attempt_dir(attempt_dir)
        if problem is not None:
            log(tag, f"build attempt directory {attempt_dir} kept for now ({problem}); it is pruned at a later "
                     f"build of this address once its owner (this process) is verified dead")
        else:
            log(tag, f"{publication}: {published}; removed the build attempt directory {attempt_dir}")
        return module
    except BaseException as exc:
        try:
            if _owned_lock_metadata(version_dir) is None:
                # The lock is no longer this process's: the current owner's outcome is the address's verdict, and
                # a manifest from a non-owner would only confuse its waiters.  Keep the attempt.
                log(tag, f"build attempt {attempt_dir} failed during {phase} without owning the orchestration "
                         f"lock; not publishing a failure manifest (the current owner's verdict counts)")
            else:
                _publish_build_failure(
                    version_dir,
                    name=versioned_name,
                    fingerprint=fingerprint,
                    tag=tag,
                    phase=phase,
                    exc=exc,
                    attempt=attempt_dir,
                )
        except Exception as publish_exc:
            # The original compiler/import failure is the useful exception.
            # Do not mask it merely because shared storage also rejected the
            # failure manifest; rank 0 still releases ownership below.
            log(tag, f"WARNING: could not publish kernel build failure "
                     f"manifest {_build_failure_path(version_dir)}: {publish_exc}")
        raise
    finally:
        if heartbeat is not None:
            heartbeat.stop()
        _release_build_lock(version_dir, tag=tag)
