# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Global-rank election, build locks, readiness, failure propagation, lock takeover and attempt pruning.

SINGLE-HOST CACHE POLICY (2026-09-18).  The cache root may
live on shared storage, but every process that builds or publishes into an address runs on the SAME host as the
lock owner it may replace:

* An orchestration lock is taken over ONLY when its owner is VERIFIED dead (``_classify_lock_owner`` ->
  ``"verified"``): the recorded hostname is this host, the recorded PID is not alive here (a reused PID is told
  apart by the process start time recorded in the lock), and no live local process holds a file open inside the
  owner's attempt directory, works there or names it on its command line.  An owner on another host, an unreadable
  or missing owner record, a live local PID (whatever its heartbeat says) or a dead PID with surviving compiler
  processes is NEVER taken over: the lead waits up to R3GAN2_BUILD_TIMEOUT and then raises ``KernelBuildFailure``
  naming the owner (host, pid, heartbeat age) and this policy.  There is no "liveness unknown -> recover anyway"
  branch and no heartbeat-gap takeover.
* Stale-attempt pruning follows the same rule: an ``attempts/<token>/`` directory is removed only when the owner
  record it carries (``.r3gan2_attempt_owner.json``, written by the loader) is verified dead on this host -- never on
  age alone, never for another host's token, never without a readable record; everything else is left alone and
  named in the verbose log.  torch's build baton (``lock``) of another attempt is never consulted or deleted.
* Takeovers of verified-dead owners are recorded as provenance (``.build_recovery.json``, the new lock's
  ``recovered`` field, the identity / failure manifests).

Deployment statement: the 4 ranks of a training run share ONE node and one cache root; multi-host runs use
separate cache roots (R3GAN2_KERNEL_CACHE per host) or prebuilt artifacts (prebuild.py); the loader refuses to take
over a foreign host's lock by design.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path

from .artifacts import (
    KernelBuildFailure,          # re-exported: ``coordination.KernelBuildFailure`` is the public spelling (common.py)
    _ATTEMPT_OWNER_NAME,
    _ATTEMPTS_DIRNAME,
    _attempts_root,
    _extension_binary_path,
    _ext_fresh,
)


def _vprint(*args, **kwargs) -> None:
    """Coordination chatter (lock elections, waiting, stale locks) is verbose-only: the
    kernels package prints nothing but the two compile lines by default."""
    if (os.environ.get("R3GAN2_KERNEL_VERBOSE") or "").strip().lower() in ("1", "true", "yes", "on"):
        kwargs.setdefault("flush", True)
        print(*args, **kwargs)


_GLOBAL_RANK_ENV = (
    "RANK",                  # torchrun / torch.distributed launcher
    "SLURM_PROCID",         # Slurm
    "OMPI_COMM_WORLD_RANK", # Open MPI
    "PMI_RANK",             # PMI launchers (including many Slurm setups)
    "MV2_COMM_WORLD_RANK",  # MVAPICH2
)


_GLOBAL_WORLD_SIZE_ENV = (
    "WORLD_SIZE",
    "SLURM_NTASKS",
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "MV2_COMM_WORLD_SIZE",
)


def _env_nonnegative_int(names):
    """Return the first valid non-negative integer from *names*."""
    for name in names:
        value = os.environ.get(name)
        if value is None:
            continue
        try:
            parsed = int(value.strip())
        except (AttributeError, ValueError):
            continue
        if parsed >= 0:
            return parsed
    return None


def dist_rank():
    """Best-effort *global* rank without initializing distributed state.

    Order: initialized torch.distributed, then launcher variables that are
    globally unique. LOCAL_RANK is intentionally excluded: it repeats on each
    node and therefore cannot elect a single cluster-wide builder.
    """
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:
        pass
    return _env_nonnegative_int(_GLOBAL_RANK_ENV)


def dist_world_size():
    """Best-effort global world size, or None when genuinely unknown."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    except Exception:
        pass
    return _env_nonnegative_int(_GLOBAL_WORLD_SIZE_ENV)


def _build_rank_or_error():
    """Resolve a safe global build rank.

    Unknown rank is allowed only for a genuinely unlaunched single process.
    A declared multi-process world, or even LOCAL_RANK without a true global
    rank, is unsafe: treating that process as rank 0 could start one compiler
    per node.
    """
    rank = dist_rank()
    world_size = dist_world_size()
    local_rank_declared = os.environ.get("LOCAL_RANK") is not None

    if rank is None and ((world_size is not None and world_size > 1)
                         or local_rank_declared):
        detail = (f"global world size is {world_size}"
                  if world_size is not None else
                  "LOCAL_RANK is set but no global rank is available")
        raise RuntimeError(
            "[kernels] cannot elect a single global rank-0 compiler: "
            f"{detail}. LOCAL_RANK is node-local and must not be used as a "
            "global rank. Initialize torch.distributed or provide RANK "
            "(or a supported launcher global-rank variable).")

    if (rank is not None and world_size is not None
            and world_size > 0 and rank >= world_size):
        raise RuntimeError(
            f"[kernels] inconsistent distributed environment: global rank "
            f"{rank} is outside world size {world_size}.")
    return rank


def is_lead_rank() -> bool:
    """True for global rank 0, or for an unlaunched single process.

    This helper is used for non-critical banners and logging. Build election is
    stricter and goes through _build_rank_or_error().
    """
    r = dist_rank()
    if r is not None:
        return r == 0
    world_size = dist_world_size()
    if (world_size is not None and world_size > 1
            or os.environ.get("LOCAL_RANK") is not None):
        return False
    return True


_BUILD_LOCK_NAME = ".r3gan2_build_lock"


_BUILD_FAILURE_NAME = ".build_failure.json"


_BUILD_FAILURE_SCHEMA = 1


_BUILD_RECOVERY_NAME = ".build_recovery.json"


_BUILD_RECOVERY_SCHEMA = 1


_BUILD_RECOVERY_HISTORY = 16       # records kept in .build_recovery.json (newest last)


_BUILD_LOCK_SCHEMA = 3             # 2: + attempt, recovered; 3: + started_at (the owner's process start time)


_ATTEMPT_OWNER_SCHEMA = 1


_OWNED_BUILD_LOCKS: dict[str, str] = {}


# Temp files this package writes next to the published files (cache.write_if_changed, _atomic_write_text,
# artifacts._publish_attempt_binary): "<name>.tmp.<pid>.<hex>" / ".<name>.tmp.<pid>.<hex>".  Only these are
# eligible for pruning in a version directory (a dead writer PID on this host AND the retention age); nothing else
# there is ever deleted by the pruner.
_TEMP_FILE_RE = re.compile(r"\.tmp\.(\d+)\.[0-9a-fA-F]+$")


_POLICY_TEXT = ("single-host cache policy: a lock is taken over only when its owner is VERIFIED "
                "dead on THIS host (recorded host == this host, PID gone, no live local process in its attempt "
                "directory); an owner on another host, an unreadable owner record, a live local PID or surviving "
                "compiler processes are never taken over. Multi-host runs need separate cache roots "
                "(R3GAN2_KERNEL_CACHE per host) or prebuilt artifacts (prebuild.py)")


def _stale_lock_after(value: float | None = None) -> float:
    """R3GAN2_BUILD_STALE_LOCK_AFTER (seconds, default 1500): the heartbeat age after which the lead CHECKS whether
    a lock's owner is verified dead (the age alone never breaks a lock), and the retention grace of verified-dead
    attempt directories / stray temp files (kept that long after their last change for diagnosis)."""
    if value is not None:
        return float(value)
    try:
        return float(os.environ.get("R3GAN2_BUILD_STALE_LOCK_AFTER", "1500"))
    except ValueError:
        return 1500.0


def _build_lock_path(build_dir) -> Path:
    return Path(build_dir) / _BUILD_LOCK_NAME


def _build_failure_path(build_dir) -> Path:
    return Path(build_dir) / _BUILD_FAILURE_NAME


def _atomic_write_text(path: Path, content: str, *, mode: int = 0o600) -> None:
    """Durably replace *path* without exposing partial contents to waiters."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    fd = None
    try:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        payload = content.encode("utf-8")
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError(f"short write while publishing {path.name}")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(tmp, path)
        # Best effort: persist the rename itself on filesystems that support
        # directory fsync. Failure here must not turn a complete manifest into
        # an apparent build failure.
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        finally:
            os.close(dir_fd)
    finally:
        if fd is not None:
            os.close(fd)
        try:
            tmp.unlink()
        except OSError:
            pass


def _read_build_failure(build_dir, *, fingerprint: str | None = None,
                        name: str | None = None):
    """Return a matching published failure manifest, else ``None``."""
    path = _build_failure_path(build_dir)
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(value, dict) or value.get("schema") != _BUILD_FAILURE_SCHEMA:
        return None
    if fingerprint is not None and value.get("fingerprint") != fingerprint:
        return None
    if name is not None and value.get("module_name") != name:
        return None
    return value


def _clear_build_failure(build_dir) -> None:
    """Remove prior failure state; only the elected lock owner may call this."""
    try:
        _build_failure_path(build_dir).unlink()
    except FileNotFoundError:
        pass


def _launch_identity() -> dict:
    """What identifies THIS launch attempt: a cluster-wide launcher id when one exists (torchrun: run id +
    restart count, new per elastic restart; Slurm: job id + step id, new per srun), the host, and the launcher's
    PID (spawn / torchrun / srun ranks on one host share their parent; a relaunch gets a new one)."""
    run_id = os.environ.get("TORCHELASTIC_RUN_ID")
    if run_id:
        cluster = f"elastic:{run_id}:{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}"
    else:
        job = os.environ.get("SLURM_JOB_ID")
        cluster = f"slurm:{job}:{os.environ.get('SLURM_STEP_ID', '-')}" if job else None
    return {"cluster": cluster, "host": socket.gethostname(), "launcher_pid": os.getppid()}


def _same_launch(manifest: dict, me: dict, t0: float, slack: float) -> bool:
    """Was ``manifest`` published by this launch attempt?  Launcher ids first, then the parent PID for ranks on
    the publishing host; the publication time only when nothing better is known (an old manifest without a
    launch record, or a multi-node launch without any launcher id)."""
    m = manifest.get("launch")
    if not isinstance(m, dict):
        return float(manifest.get("failed_at", 0.0)) >= t0 - slack
    if m.get("cluster") != me["cluster"]:
        return False                        # another job / step / elastic restart: an earlier attempt
    if m.get("host") == me["host"]:
        return m.get("launcher_pid") == me["launcher_pid"]
    if me["cluster"] is not None:
        return True                         # same cluster-wide attempt, published from another node
    return float(manifest.get("failed_at", 0.0)) >= t0 - slack


def _publish_build_failure(build_dir, *, name: str,
                           fingerprint: str | None, tag: str,
                           phase: str, exc: BaseException,
                           attempt=None) -> Path:
    """Atomically publish the elected builder's original exception.  ``attempt`` names the builder's private
    compile directory (kept for diagnosis); the manifest also carries the takeover provenance of the owned lock
    when this build replaced a verified-dead owner's."""
    rank = dist_rank()
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    # Compiler diagnostics can be extremely large. Keep enough context for a
    # useful rank-to-rank error while bounding metadata size on shared storage.
    try:
        traceback_limit = int(os.environ.get(
            "R3GAN2_BUILD_FAILURE_TRACEBACK_LIMIT", str(128 * 1024)))
    except ValueError:
        traceback_limit = 128 * 1024
    traceback_limit = max(4096, traceback_limit)
    if len(text) > traceback_limit:
        text = (text[:traceback_limit]
                + "\n... traceback truncated by "
                "R3GAN2_BUILD_FAILURE_TRACEBACK_LIMIT ...\n")
    manifest = {
        "schema": _BUILD_FAILURE_SCHEMA,
        "module_name": name,
        "tag": tag,
        "fingerprint": fingerprint,
        "phase": phase,
        "exception_type": f"{type(exc).__module__}.{type(exc).__qualname__}",
        "message": str(exc),
        "traceback": text,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "rank": 0 if rank is None else rank,
        "failed_at": time.time(),
        "launch": _launch_identity(),
    }
    if attempt is not None:
        manifest["attempt"] = str(attempt)
    lock = _build_lock_path(build_dir)
    lock_metadata = _read_build_lock(lock)
    owned_token = _owned_lock_token(lock)
    if (owned_token is not None and lock_metadata
            and lock_metadata.get("token") == owned_token):
        manifest["lock_token"] = owned_token
        if lock_metadata.get("recovered"):
            manifest["recovered"] = lock_metadata["recovered"]
    path = _build_failure_path(build_dir)
    _atomic_write_text(
        path,
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    return path


def _raise_published_build_failure(manifest, *, waiting_rank, build_dir,
                                   tag: str) -> None:
    error_type = manifest.get("exception_type", "Exception")
    message = manifest.get("message", "kernel build failed")
    phase = manifest.get("phase", "unknown phase")
    host = manifest.get("hostname", "?")
    pid = manifest.get("pid", "?")
    builder_rank = manifest.get("rank", 0)
    original_traceback = manifest.get("traceback")
    detail = (
        f"[{tag}] rank {waiting_rank}: global rank {builder_rank} failed "
        f"to build the kernel during {phase}: {error_type}: {message}. "
        f"Builder host={host}, pid={pid}. Failure manifest: "
        f"{_build_failure_path(build_dir)}")
    if manifest.get("attempt"):
        detail += f". Build attempt directory (kept for diagnosis): {manifest['attempt']}"
    if original_traceback:
        detail += f"\nOriginal builder traceback:\n{original_traceback.rstrip()}"
    raise KernelBuildFailure(detail)


def _read_build_lock(lock: Path):
    """Return orchestration-lock metadata, or None for a partial/corrupt file."""
    try:
        value = json.loads(lock.read_text())
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _lock_owner_text(metadata, age: float | None = None) -> str:
    if not metadata:
        text = "owner record unavailable (missing or unreadable lock metadata)"
    else:
        host = metadata.get("hostname", "?")
        pid = metadata.get("pid", "?")
        rank = metadata.get("rank", "?")
        text = f"host={host}, pid={pid}, rank={rank}"
        if metadata.get("attempt"):
            text += f", attempt={metadata['attempt']}"
        if metadata.get("recovered"):
            text += ", took over a verified-dead owner's lock"
    if age is not None:
        text += f", heartbeat age={int(age)}s"
    return text


def _process_start_ticks(pid: int):
    """The start time (clock ticks since boot, /proc/<pid>/stat field 22) of a live local process, or None when
    it cannot be read (not Linux, no such process, another user's process on a hardened /proc)."""
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as f:
            stat = f.read().decode("ascii", "replace")
        fields = stat.rsplit(")", 1)[1].split()
        return int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _local_owner_alive(metadata):
    """True/False for a local owner PID; None when it cannot be checked.  A PID that is alive but was started at
    another time than the owner recorded (``started_at``) is a REUSED pid: the owner is dead."""
    if not metadata or metadata.get("hostname") != socket.gethostname():
        return None
    try:
        pid = int(metadata["pid"])
        if pid <= 0:
            return False
    except (KeyError, TypeError, ValueError):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass                                # alive, another user's process: the start time decides below if known
    except OSError:
        return None
    recorded = metadata.get("started_at")
    if recorded is not None:
        current = _process_start_ticks(pid)
        if current is not None and current != recorded:
            return False                    # the pid was reused by a process started at another time
    return True


def _local_attempt_writers(dirs):
    """{directory: [(pid, command), ...]} for the processes on THIS host (other than the caller) that hold a file
    open inside one of ``dirs``, have their working directory inside it or name it on their command line -- ninja
    runs with the build directory as cwd and its nvcc / cicc / ptxas / g++ / ld children inherit it and open their
    outputs there, so a compiler that outlived its Python parent is found this way.  Another user's process shows
    neither cwd nor fds (it cannot write into this user's 0o700 attempt directory either).  None when /proc cannot
    be scanned (not Linux): liveness is then unknown."""
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    me = os.getpid()
    targets = [str(Path(d).resolve(strict=False)) for d in dirs]
    found: dict[str, list] = {t: [] for t in targets}
    scanned = False
    try:
        entries = list(proc.iterdir())
    except OSError:
        return None

    def inside(path: str, t: str) -> bool:
        return path == t or path.startswith(t + os.sep)

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        paths = []
        try:
            paths.append(os.readlink(str(entry / "cwd")))
        except OSError:
            pass                            # another user's process, or it exited meanwhile
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except OSError:
            cmd = ""
        try:
            for fd in (entry / "fd").iterdir():
                try:
                    paths.append(os.readlink(str(fd)))
                except OSError:
                    continue
        except OSError:
            pass                            # fds of another user's process are invisible
        scanned = True
        for t in targets:
            if any(inside(p, t) for p in paths) or (t in cmd):
                found[t].append((pid, cmd[:200]))
    return found if scanned else None


def _lock_attempt_dir(build_dir, metadata):
    """The attempt directory recorded in a lock's / owner record's metadata (None for a lock from the pre-attempt
    layout, whose torch build directory was the version directory itself)."""
    attempt = metadata.get("attempt") if metadata else None
    if not attempt:
        return None
    candidate = Path(build_dir) / attempt
    try:
        candidate.resolve(strict=False).relative_to(Path(build_dir).resolve(strict=False))
    except ValueError:
        return None                         # never follow an attempt path outside the version directory
    return candidate


def _classify_lock_owner(metadata, *, build_dir, age: float | None) -> dict:
    """Decide what an owner record (an orchestration lock's metadata, or an attempt's owner record) proves about
    its owner.  Returns {"verdict": ..., "reason": ..., "evidence": {...}} with the verdict

      verified    the ONLY verdict that allows a takeover / a pruning: the record names THIS host, its PID is
                  not alive here (or was reused: another start time), and no live local process holds a file
                  open inside / works inside / names the owner's compile directory (its attempt directory; for a
                  pre-attempt-layout lock, the version directory itself)
      live        the owner PID is alive on this host: never taken over, whatever its heartbeat says
      foreign     the owner is on another host: its liveness cannot be established from here (never taken over)
      unreadable  no usable owner record (a partial write, a foreign lock file, an unreadable PID)
      unknown     a dead local PID whose compile directory still has live local processes, or /proc cannot be
                  scanned: not verified, never taken over
    """
    here = socket.gethostname()
    evidence: dict = {"host": here, "lock_age_s": None if age is None else round(float(age), 3)}
    if not metadata:
        return {"verdict": "unreadable", "reason": "owner record unreadable (partial write or a foreign lock file)",
                "evidence": evidence}
    owner_host = metadata.get("hostname")
    if owner_host != here:
        return {"verdict": "foreign",
                "reason": f"owner is on another host ({owner_host!r}); its liveness cannot be established from "
                          f"{here} and a foreign host's lock is never taken over",
                "evidence": evidence}
    alive = _local_owner_alive(metadata)
    evidence["owner_pid_alive"] = alive
    if alive is True:
        return {"verdict": "live", "reason": f"owner pid {metadata.get('pid')} is alive on this host",
                "evidence": evidence}
    if alive is None:
        return {"verdict": "unreadable", "reason": f"owner pid {metadata.get('pid')!r} on this host could not be "
                                                   f"checked", "evidence": evidence}
    scan_dir = _lock_attempt_dir(build_dir, metadata) or Path(build_dir)
    evidence["scanned_directory"] = str(scan_dir)
    writers = _local_attempt_writers([scan_dir])
    if writers is None:
        return {"verdict": "unknown",
                "reason": f"owner pid {metadata.get('pid')} is gone but /proc cannot be scanned for compiler "
                          f"processes still working in {scan_dir}", "evidence": evidence}
    live = writers.get(str(Path(scan_dir).resolve(strict=False)), [])
    evidence["live_writers"] = [{"pid": p, "cmd": c} for p, c in live[:8]]
    if live:
        return {"verdict": "unknown",
                "reason": f"owner pid {metadata.get('pid')} is gone but {len(live)} process(es) on this host still "
                          f"work inside {scan_dir} (pids {', '.join(str(p) for p, _ in live[:8])})",
                "evidence": evidence}
    return {"verdict": "verified",
            "reason": f"owner pid {metadata.get('pid')} is gone from this host and no process works inside "
                      f"{scan_dir}", "evidence": evidence}


def _build_recovery_path(build_dir) -> Path:
    return Path(build_dir) / _BUILD_RECOVERY_NAME


def _read_recovery_records(build_dir) -> list:
    try:
        value = json.loads(_build_recovery_path(build_dir).read_text())
    except (OSError, json.JSONDecodeError, TypeError):
        return []
    if not isinstance(value, dict) or value.get("schema") != _BUILD_RECOVERY_SCHEMA:
        return []
    records = value.get("recoveries")
    return [r for r in records if isinstance(r, dict)] if isinstance(records, list) else []


def _append_recovery_record(build_dir, record: dict) -> None:
    """Durable provenance of a taken-over lock: what was taken over, from whom, why, by whom (bounded history)."""
    records = _read_recovery_records(build_dir)
    records.append(record)
    records = records[-_BUILD_RECOVERY_HISTORY:]
    _atomic_write_text(
        _build_recovery_path(build_dir),
        json.dumps({"schema": _BUILD_RECOVERY_SCHEMA, "recoveries": records}, indent=2, sort_keys=True) + "\n",
    )


def _owner_record(rank) -> dict:
    """Who this process is, for a lock / an attempt owner record: host, pid, process start time, rank."""
    return {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_at": _process_start_ticks(os.getpid()),
        "rank": 0 if rank is None else rank,
    }


def _attempt_owner_path(attempt_dir) -> Path:
    return Path(attempt_dir) / _ATTEMPT_OWNER_NAME


def _write_attempt_owner(attempt_dir, *, token: str, rank=None) -> Path:
    """Record the owner of an attempt directory inside it (the loader writes it right after creating the
    directory, before torch's build starts): the pruner verifies THIS record dead before it removes the attempt."""
    attempt_dir = Path(attempt_dir)
    record = {
        "schema": _ATTEMPT_OWNER_SCHEMA,
        "token": token,
        "attempt": f"{_ATTEMPTS_DIRNAME}/{token}",
        "created_at": time.time(),
        "launch": _launch_identity(),
        **_owner_record(rank),
    }
    path = _attempt_owner_path(attempt_dir)
    _atomic_write_text(path, json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def _read_attempt_owner(attempt_dir):
    """The owner record of an attempt directory, or None (no record: a pre-policy attempt, or a torn write)."""
    try:
        value = json.loads(_attempt_owner_path(attempt_dir).read_text())
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(value, dict) or value.get("schema") != _ATTEMPT_OWNER_SCHEMA:
        return None
    return value


def _try_acquire_build_lock(lock: Path, rank, *, recovered: dict | None = None) -> bool:
    """Atomically claim the R3GAN2 orchestration lock.

    The metadata names the owner (host, PID, process start time, rank, launcher
    ids), an unguessable token, ``attempt`` = the owner's private compile
    directory relative to the version directory (``attempts/<token>``, where
    torch's own ``lock`` FileBaton lives for that build), and ``recovered`` =
    the provenance of the verified-dead owner's lock this one replaced, when the
    acquirer took one over.  This lock is distinct from torch's FileBaton; the
    package never deletes or manipulates a torch baton.
    """
    lock.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    metadata = {
        "schema": _BUILD_LOCK_SCHEMA,
        "token": token,
        "created_at": time.time(),
        "attempt": f"{_ATTEMPTS_DIRNAME}/{token}",
        **_owner_record(rank),
    }
    if recovered:
        metadata["recovered"] = recovered
    for env_name in ("SLURM_JOB_ID", "TORCHELASTIC_RUN_ID", "OMPI_COMM_WORLD_JOBID"):
        if os.environ.get(env_name):
            metadata[env_name.lower()] = os.environ[env_name]
    payload = (json.dumps(metadata, sort_keys=True) + "\n").encode()
    try:
        fd = os.open(str(lock), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    try:
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short write while creating orchestration lock")
            view = view[written:]
        os.fsync(fd)
    except BaseException:
        # Do not leave an ownerless partial lock if metadata publication fails.
        try:
            lock.unlink()
        except OSError:
            pass
        raise
    finally:
        os.close(fd)
    _OWNED_BUILD_LOCKS[str(lock.resolve())] = token
    return True


def _owned_lock_token(lock: Path):
    return _OWNED_BUILD_LOCKS.get(str(lock.resolve()))


def _owned_lock_metadata(build_dir):
    """The metadata of the orchestration lock THIS process owns for ``build_dir`` (token-verified), else None."""
    lock = _build_lock_path(build_dir)
    token = _owned_lock_token(lock)
    if token is None:
        return None
    metadata = _read_build_lock(lock)
    if not metadata or metadata.get("token") != token:
        return None
    return metadata


def _touch_owned_build_lock(lock: Path) -> bool:
    """Heartbeat an owned lock without touching a replacement lock's inode."""
    token = _owned_lock_token(lock)
    if token is None:
        return False
    try:
        fd = os.open(str(lock), os.O_RDONLY)
    except OSError:
        return False
    try:
        with os.fdopen(fd, "r") as stream:
            try:
                metadata = json.load(stream)
            except (json.JSONDecodeError, TypeError):
                return False
            if metadata.get("token") != token:
                return False
            # Passing the open descriptor heartbeats the inode we verified. If
            # the pathname was concurrently replaced, the new owner's lock is
            # not modified.
            os.utime(stream.fileno(), None)
            return True
    except OSError:
        return False


def _release_build_lock(build_dir, tag: str | None = None) -> bool:
    """Release only an orchestration lock owned by this process."""
    lock = _build_lock_path(build_dir)
    key = str(lock.resolve())
    token = _OWNED_BUILD_LOCKS.get(key)
    if token is None:
        return False
    try:
        metadata = _read_build_lock(lock)
        if not metadata or metadata.get("token") != token:
            # The path disappeared or belongs to a replacement owner. Forget
            # our token, but never unlink a lock we cannot prove is ours.
            _OWNED_BUILD_LOCKS.pop(key, None)
            return False
        lock.unlink()
        _OWNED_BUILD_LOCKS.pop(key, None)
        return True
    except FileNotFoundError:
        _OWNED_BUILD_LOCKS.pop(key, None)
        return False
    except OSError as exc:
        # Keep the token so a caller can retry release after a transient error.
        if tag:
            _vprint(f"[{tag}] WARNING: could not release orchestration lock "
                  f"{lock}: {exc}", flush=True)
        return False


def _newest_mtime(path: Path) -> float:
    """The newest mtime of a directory tree (the directory itself counts).  Errors count as 'now' so that a
    tree that cannot be inspected is never considered stale."""
    newest = 0.0
    try:
        newest = path.stat().st_mtime
        for root, dirs, files in os.walk(path):
            for name in dirs + files:
                try:
                    newest = max(newest, os.lstat(os.path.join(root, name)).st_mtime)
                except OSError:
                    return time.time()
    except OSError:
        return time.time()
    return newest


def _prune_stale_attempts(build_dir, *, keep_token: str | None,
                          older_than: float | None = None, tag: str | None = None) -> dict:
    """Bounded retention of build attempts and stray temp files in one version directory, under the single-host
    policy.

    Called by the elected builder (under its orchestration lock) before it compiles.  Removes an
    ``attempts/<token>/`` directory only when ALL of: it is not the caller's own (``keep_token``), it is not the
    attempt named by the current lock, its owner record (``.r3gan2_attempt_owner.json``) is readable and VERIFIED
    dead on this host (``_classify_lock_owner`` -> "verified": this host's token, PID gone, no live local process
    holding files open / working inside it), and nothing inside it changed for ``older_than`` seconds
    (R3GAN2_BUILD_STALE_LOCK_AFTER: a retention grace for diagnosis, never a removal criterion by itself).  An
    attempt without a readable record, another host's, a live owner's or one with live writers is left alone and
    named in the verbose log.  Temp files of this package (``_TEMP_FILE_RE``, which carry the writer's PID)
    directly in the version directory are removed only when that PID is not alive on this host AND the file is
    older than the grace.  Never raises: the outcome per entry is returned (and reported under
    R3GAN2_KERNEL_VERBOSE) so a pruning problem can neither fail nor delay a build."""
    build_dir = Path(build_dir)
    older_than = _stale_lock_after(older_than)
    now = time.time()
    summary: dict = {"removed": [], "kept": [], "errors": []}
    attempts = _attempts_root(build_dir)
    lock_metadata = _read_build_lock(_build_lock_path(build_dir))
    locked_attempt = _lock_attempt_dir(build_dir, lock_metadata)
    candidates = []
    try:
        if attempts.is_dir():
            candidates = [d for d in attempts.iterdir() if d.is_dir() and not d.is_symlink()]
    except OSError as exc:
        summary["errors"].append(f"{attempts}: {exc}")
        candidates = []
    for d in candidates:
        if keep_token is not None and d.name == keep_token:
            continue
        if locked_attempt is not None and d.resolve(strict=False) == locked_attempt.resolve(strict=False):
            summary["kept"].append({"path": str(d), "why": "named by the current orchestration lock"})
            continue
        owner = _read_attempt_owner(d)
        if owner is None:
            summary["kept"].append({"path": str(d), "why": "no readable owner record (a pre-policy attempt or a "
                                                          "torn write): left alone, remove it by hand if unwanted"})
            continue
        if owner.get("token") not in (None, d.name):
            summary["kept"].append({"path": str(d), "why": f"owner record names another token "
                                                          f"({owner.get('token')!r}): left alone"})
            continue
        verdict = _classify_lock_owner({**owner, "attempt": f"{_ATTEMPTS_DIRNAME}/{d.name}"},
                                       build_dir=build_dir, age=None)
        if verdict["verdict"] != "verified":
            summary["kept"].append({"path": str(d), "why": f"owner not verified dead ({verdict['verdict']}: "
                                                          f"{verdict['reason']})"})
            continue
        age = now - _newest_mtime(d)
        if age < older_than:
            summary["kept"].append({"path": str(d), "why": f"owner verified dead but changed {int(age)}s ago "
                                                          f"(kept {int(older_than)}s for diagnosis)"})
            continue
        problems: list[str] = []
        shutil.rmtree(d, onerror=lambda fn, path, excinfo: problems.append(f"{path}: {excinfo[1]}"))
        if problems:
            summary["errors"].append(f"{d}: {problems[0]}" + (f" (+{len(problems) - 1})" if len(problems) > 1 else ""))
        else:
            summary["removed"].append({"path": str(d), "why": f"owner verified dead ({verdict['reason']}); "
                                                             f"unchanged for {int(age)}s"})
    try:
        for f in build_dir.iterdir():
            if not f.is_file() or f.is_symlink():
                continue
            m = _TEMP_FILE_RE.search(f.name)
            if not m:
                continue
            try:
                age = now - f.stat().st_mtime
                if age < older_than:
                    continue
                writer = {"hostname": socket.gethostname(), "pid": int(m.group(1))}
                if _local_owner_alive(writer) is not False:
                    summary["kept"].append({"path": str(f), "why": f"stray temp file of pid {m.group(1)}, which "
                                                                  f"is alive (or uncheckable) on this host"})
                    continue
                f.unlink()
                summary["removed"].append({"path": str(f), "why": f"stray temp file of dead pid {m.group(1)}, "
                                                                 f"{int(age)}s old"})
            except OSError as exc:
                summary["errors"].append(f"{f}: {exc}")
    except OSError as exc:
        summary["errors"].append(f"{build_dir}: {exc}")
    if tag and (summary["removed"] or summary["kept"] or summary["errors"]):
        _vprint(f"[{tag}] pruned {len(summary['removed'])} stale build attempt(s) / temp file(s) in {build_dir}; "
                f"left alone: {[(k['path'], k['why']) for k in summary['kept']]}"
                + (f"; problems: {summary['errors']}" if summary["errors"] else ""))
    return summary


class _BuildLockHeartbeat:
    """Keep the orchestration lock live during long compiler invocations."""

    def __init__(self, build_dir, stale_lock_after: float | None = None):
        self.lock = _build_lock_path(build_dir)
        stale_lock_after = _stale_lock_after(stale_lock_after)
        self.interval = max(0.05, min(30.0, stale_lock_after / 3.0))
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        _touch_owned_build_lock(self.lock)
        thread = threading.Thread(
            target=self._run,
            name="r3gan2-build-lock-heartbeat",
            daemon=True,
        )
        thread.start()
        self.thread = thread
        return self

    def _run(self):
        while not self.stop_event.wait(self.interval):
            if not _touch_owned_build_lock(self.lock):
                return

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=max(1.0, self.interval * 2.0))


def build_gate(name: str, build_dir, sources, tag: str | None = None,
               timeout: float | None = None,
               stale_lock_after: float | None = None,
               fingerprint: str | None = None,
               content_probe=None,
               source_mtime_check: bool = True) -> str:
    """One process compiles, the rest hold until the binary lands.

    Returns ``'build'`` after atomically acquiring R3GAN2's orchestration lock,
    or ``'cached'`` after a completed binary is visible. The caller that
    receives ``'build'`` must retain the lock through compilation and readiness
    publication, then release it. ``load_kernel_extension`` handles that
    lifecycle, including failure publication/cleanup and a heartbeat during
    long builds. If compilation fails, rank 0 atomically publishes
    ``.build_failure.json`` so strict waiters receive the original exception
    immediately instead of waiting for the timeout.

    The orchestration lock is ``.r3gan2_build_lock`` and contains hostname, PID,
    process start time, global rank, creation time, an unguessable ownership
    token, the owner's private compile directory (``attempt`` =
    ``attempts/<token>``, where torch's own ``lock`` FileBaton lives for that
    build) and, after a takeover, the provenance of the lock it replaced.  It is
    deliberately separate from PyTorch's FileBaton; this code never deletes or
    mutates a torch baton (one left directly in the version directory by the
    pre-2026-09-18 layout is not consulted at all).

    Roles: global rank 0 claims the build as soon as no other orchestration
    owner holds it. Unknown rank is accepted only for an unlaunched single
    process; LOCAL_RANK is never used for global election. Every known nonzero
    rank is a strict waiter and never promotes itself to builder.

    The lock's mtime is a heartbeat.  SINGLE-HOST CACHE POLICY: only rank 0 may
    take over a lock, only once its heartbeat is older than
    R3GAN2_BUILD_STALE_LOCK_AFTER (default 1500 s), and only after
    ``_classify_lock_owner`` returns "verified": the owner recorded THIS host,
    its PID is gone (or reused: another start time) and no live local process
    holds files open / works inside its attempt directory.  A live local owner
    (whatever its heartbeat age), an owner on another host, an unreadable owner
    record and a dead PID with surviving compiler processes are NEVER taken
    over: the lead waits, capped by R3GAN2_BUILD_TIMEOUT (default 3600 s), then
    raises ``KernelBuildFailure`` naming the owner (host, pid, heartbeat age)
    and the policy.  A takeover is recorded in ``.build_recovery.json`` and in
    the new lock's ``recovered`` field (from where the loader copies it into
    the identity / failure manifests); the previous attempt directory is left
    alone (pruned later, once verified dead, by ``_prune_stale_attempts``).
    Waiters (nonzero ranks) that run out of R3GAN2_BUILD_TIMEOUT raise the same
    exception type.

    fingerprint: opaque string of command-line build inputs. content_probe:
    optional ()->bool; False forces stale for generated sources.
    source_mtime_check: retain legacy mtime freshness when True. Content-
    addressed callers set it False because source contents are already in the
    directory key and a mere ``touch`` must not mutate a ready version.
    DEPRECATED: the mtime mode has no caller inside
    the package (``load_kernel_extension`` always passes False); it is kept
    only for external callers of ``common.build_gate`` and will be removed
    with ``_ext_fresh``.  Pass a content ``fingerprint`` and
    ``source_mtime_check=False`` instead."""
    tag = tag or name
    if source_mtime_check:
        _vprint(f"[{tag}] WARNING: build_gate(source_mtime_check=True) is deprecated: pass a "
                "content fingerprint and source_mtime_check=False; the legacy mtime mode will be removed")
    build_dir = Path(build_dir)
    sources = [str(s) for s in sources]
    if not source_mtime_check and fingerprint is None:
        raise ValueError(
            "source_mtime_check=False requires a content fingerprint")
    if timeout is None:
        timeout = float(os.environ.get("R3GAN2_BUILD_TIMEOUT", "3600"))
    if stale_lock_after is None:
        stale_lock_after = float(
            os.environ.get("R3GAN2_BUILD_STALE_LOCK_AFTER", "1500"))
    lock = _build_lock_path(build_dir)
    stamp = build_dir / ".build_gate_stamp"

    def fresh() -> bool:
        if fingerprint is not None:
            try:
                if stamp.read_text() != fingerprint:
                    return False
            except OSError:
                return False
        if content_probe is not None and not content_probe():
            return False
        if source_mtime_check:
            return _ext_fresh(build_dir, name, sources)
        try:
            _extension_binary_path(build_dir, name)
            return True
        except OSError:
            return False

    def lock_age():
        try:
            return time.time() - lock.stat().st_mtime
        except OSError:
            return None

    holdoff = None          # the last classification of a lock this lead did NOT take over (for the logs / error)

    def take_over_verified_dead_lock(age: float):
        """Take over an expired lock whose owner is VERIFIED dead on this host.  Returns the provenance record
        (also appended to .build_recovery.json), or None when the lock was not taken over (the verdict is kept
        in ``holdoff`` for the periodic log and the timeout error)."""
        nonlocal holdoff
        metadata = _read_build_lock(lock)
        verdict = _classify_lock_owner(metadata, build_dir=build_dir, age=age)
        if verdict["verdict"] != "verified":
            holdoff = (metadata, age, verdict)
            return None

        # Verify that the lock has not changed since inspection. This protects
        # a newly acquired owner from a stale observer in the common race.
        try:
            before = lock.stat()
        except OSError:
            return None
        current = _read_build_lock(lock)
        expected_token = metadata.get("token") if metadata else None
        current_token = current.get("token") if current else None
        if expected_token != current_token:
            return None
        try:
            after = lock.stat()
            if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
                    after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size):
                return None
            lock.unlink()
        except OSError:
            return None
        previous = {k: metadata.get(k) for k in ("token", "hostname", "pid", "started_at", "rank", "created_at",
                                                  "attempt", "slurm_job_id", "torchelastic_run_id")
                    if metadata.get(k) is not None}
        record = {
            "schema": _BUILD_RECOVERY_SCHEMA,
            "recovered_at": time.time(),
            "lock_age_s": round(float(age), 3),
            "verdict": verdict["verdict"],                  # always "verified": the only verdict that is taken over
            "reason": verdict["reason"],
            "evidence": verdict["evidence"],
            "previous_owner": previous,
            "previous_attempt": str(build_dir / metadata["attempt"]) if metadata.get("attempt") else None,
            "recovered_by": {**_owner_record(rank), "launch": _launch_identity()},
            "module_name": name,
            "tag": tag,
        }
        try:
            _append_recovery_record(build_dir, record)
        except OSError as exc:
            _vprint(f"[{tag}] WARNING: could not record the lock takeover in "
                    f"{_build_recovery_path(build_dir)}: {exc}")
        _vprint(f"[{tag}] took over the orchestration lock of a verified-dead owner after {int(age)}s "
                f"({verdict['reason']}; {_lock_owner_text(metadata)}); the previous attempt's files are left alone",
                flush=True)
        holdoff = None
        return record

    def claim(rank) -> str:
        # A stamp means the extension was built *and imported* successfully for
        # this fingerprint. Invalidate any previous stamp only after ownership
        # is acquired. A previous failure belongs to an older attempt and is
        # cleared under the same ownership. The elected builder republishes
        # success or failure metadata before releasing the lock.
        _clear_build_failure(build_dir)
        if fingerprint is not None:
            try:
                stamp.unlink()
            except FileNotFoundError:
                pass
        _vprint(f"[{tag}] rank {0 if rank is None else rank}: compiling into "
              f"{build_dir} (other ranks hold until the binary lands)",
              flush=True)
        return "build"

    rank = _build_rank_or_error()
    lead = rank is None or rank == 0
    t0 = time.time()
    last_log = 0.0
    saw_lock = False        # a builder held the lock during THIS wait, so an unlocked manifest is its verdict
    recovered = None        # provenance of the verified-dead owner's lock this lead took over, carried into its lock
    # A failure manifest with a matching fingerprint can be left over from an EARLIER attempt (an OOM / quota /
    # NFS failure, then a relaunch with unchanged sources): only the lock owner clears it, in claim().  A non-lead
    # rank that reaches the gate before rank 0 has claimed must not die on it (rank 0 would then build alone and
    # the job would hang at its first collective): it honors an unlocked manifest only if a builder ran during
    # its wait or the manifest belongs to this launch attempt (_same_launch: launcher ids / parent PID, and the
    # publication time only when no better identity exists).
    stale_slack = float(os.environ.get("R3GAN2_BUILD_FAILURE_SLACK", "30"))
    me = _launch_identity()

    def current_failure(locked: bool):
        manifest = _read_build_failure(
            build_dir,
            fingerprint=fingerprint,
            name=name,
        )
        if manifest is None:
            return None
        if not locked:
            if not lead and not saw_lock and not _same_launch(manifest, me, t0, stale_slack):
                return None      # an earlier attempt's verdict: keep holding for rank 0 to claim (and clear it)
            return manifest
        # A new builder clears an older failure immediately after acquiring
        # the lock. Ignore the old manifest during that tiny handoff window.
        # Ownership tokens avoid relying on synchronized clocks across nodes.
        metadata = _read_build_lock(lock)
        lock_token = metadata.get("token") if metadata else None
        failure_token = manifest.get("lock_token")
        if lock_token is not None and failure_token != lock_token:
            return None
        return manifest

    while True:
        locked = lock.exists()
        if locked:
            saw_lock = True
        if fresh():
            if not locked:
                if time.time() - t0 > 10:
                    _vprint(f"[{tag}] rank {rank}: kernel binary ready after "
                          f"{int(time.time() - t0)}s", flush=True)
                return "cached"

        failure = current_failure(locked)
        if failure is not None and (not lead or locked):
            _raise_published_build_failure(
                failure,
                waiting_rank=rank,
                build_dir=build_dir,
                tag=tag,
            )

        if not locked and lead:
            if _try_acquire_build_lock(lock, rank, recovered=recovered):
                # Another job may have published between our freshness check
                # and atomic acquisition. Recheck under ownership before
                # invalidating a stamp or starting a compiler. Any exception
                # before returning ownership to the caller must release it.
                try:
                    if fresh():
                        _release_build_lock(build_dir, tag=tag)
                        return "cached"
                    return claim(rank)
                except BaseException:
                    _release_build_lock(build_dir, tag=tag)
                    raise
            continue

        if locked and lead:
            age = lock_age()
            if age is not None and age > stale_lock_after:
                record = take_over_verified_dead_lock(age)
                if record is not None:
                    recovered = record
                    continue

        waited = time.time() - t0
        if waited > timeout:
            metadata = _read_build_lock(lock) if lock.exists() else None
            age = lock_age() if metadata else None
            owner = f" Current lock: {_lock_owner_text(metadata, age)}." if metadata or lock.exists() else ""
            if lead:
                if holdoff is not None:
                    why = f" Not taken over: {holdoff[2]['verdict']} -- {holdoff[2]['reason']}."
                elif metadata or lock.exists():
                    why = " Not taken over: its heartbeat is younger than R3GAN2_BUILD_STALE_LOCK_AFTER."
                else:
                    why = ""
                raise KernelBuildFailure(
                    f"[{tag}] rank {rank}: gave up after {int(waited)}s waiting for the orchestration lock of "
                    f"{build_dir} (no complete publication appeared).{owner}{why} Policy: {_POLICY_TEXT}. "
                    f"If the owner is a stuck process on this host, stop it and relaunch (rank 0 then verifies it "
                    f"dead after R3GAN2_BUILD_STALE_LOCK_AFTER and builds in its own "
                    f"{build_dir / _ATTEMPTS_DIRNAME}/<token>/ directory). Never delete files inside "
                    f"{build_dir / _ATTEMPTS_DIRNAME}/ by hand while a compiler may be active. Tunables: "
                    f"R3GAN2_BUILD_TIMEOUT, R3GAN2_BUILD_STALE_LOCK_AFTER.")
            raise KernelBuildFailure(
                f"[{tag}] rank {rank}: gave up after {int(waited)}s waiting "
                f"for global rank 0 to publish the kernel build "
                f"(dir {build_dir}). Nonzero ranks are strict waiters and "
                f"will not compile. Check that rank 0 is alive and every "
                f"rank sees the same build directory.{owner} Policy: {_POLICY_TEXT}. Tunables: "
                f"R3GAN2_BUILD_TIMEOUT, R3GAN2_BUILD_STALE_LOCK_AFTER.")
        if time.time() - last_log >= 30.0:
            metadata = _read_build_lock(lock) if lock.exists() else None
            owner = f"; {_lock_owner_text(metadata, lock_age())}" if metadata else ""
            why = f"; not taken over: {holdoff[2]['reason']}" if (lead and holdoff is not None) else ""
            _vprint(f"[{tag}] rank {rank}: holding for kernel build "
                  f"({int(waited)}s{owner}{why})...", flush=True)
            last_log = time.time()
        time.sleep(2.0)
