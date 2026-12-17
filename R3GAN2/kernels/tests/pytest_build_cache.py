#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Build / cache lifecycle contracts of R3GAN2/kernels/build (pytest-native, also runnable as a script).

Covers what the loader promises (build/loader.py, identity.py, coordination.py, artifacts.py) with no compiler
involved:
  identity   a source, gate header, generated source, flag, include, arch, name or runtime/toolchain change selects
             a NEW content key; unchanged content (a touched mtime, another path spelling) reuses the SAME key;
             the CUDA host compiler (nvcc's -ccbin / $CC / nvcc's default) is resolved from the CUDA flags and
             probed SEPARATELY from the C++ compiler of the .cpp units, so a changed --version of EITHER one
             re-keys (two fake compiler scripts), and the loader records both in the
             published build identity; build/runtime.cuda_host_compiler is the one -ccbin choice of the sm100 lanes
  gate       a single process builds then reuses; a stale stamp, a changed generated source, a missing binary or a
             missing stamp (incomplete publication) all rebuild; N launched processes elect exactly ONE builder and
             the others import the published address; a nonzero rank never promotes itself; a published failure
             manifest reaches the waiters as KernelBuildFailure with the builder's message; the heartbeat keeps an
             owned lock fresh; the loader publishes a failure manifest on an import/compile error, clears it on
             success, and never leaves its lock behind
  policy     (the SINGLE-HOST CACHE POLICY) every builder compiles in its own
             <version_dir>/attempts/<lock token>/ directory (torch's build_directory: its FileBaton is private,
             never shared, never deleted) carrying its owner record; a lock is taken over ONLY when its owner is
             VERIFIED dead on this host (recorded host == this host, pid gone or reused, no live local process
             holding files open / working in its attempt) -- with provenance (.build_recovery.json, the lock's
             `recovered`, the identity manifest); a foreign host's lock, an unreadable lock, a live local owner's
             lock and a dead owner's lock with surviving writers are NEVER taken over: the lead waits and raises
             KernelBuildFailure naming host / pid / age / policy; pruning removes only attempts of verified-dead
             local owners (never by age alone, never a foreign token's, never a live one, never one without a
             record) and stray temp files of dead local writers; publication never replaces a binary under its final
             name (a complete publication that appeared meanwhile is kept, an unstamped one adopted, a squatter
             reported); a builder whose lock was lost re-enters the gate and never publishes without ownership
  cache      write_if_changed does not bump the mtime of unchanged generated sources
GPU-free: the "extension binary" is a placeholder file and torch.utils.cpp_extension.load is monkeypatched where the
loader itself is exercised.  Needs PyTorch (for CUDA_HOME / identity probes) but no CUDA device.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _ROOT)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from importlib.machinery import EXTENSION_SUFFIXES  # noqa: E402

from R3GAN2.kernels.build import artifacts as A  # noqa: E402
from R3GAN2.kernels.build import coordination as C  # noqa: E402
from R3GAN2.kernels.build import identity as I  # noqa: E402
from R3GAN2.kernels.build.cache import write_if_changed  # noqa: E402

_SUFFIX = EXTENSION_SUFFIXES[-1]          # the plain ".so" on Linux; accepted by _extension_binary_path


class _Skipped(Exception):
    pass


def _skip(reason):
    if "pytest" in sys.modules and os.environ.get("PYTEST_CURRENT_TEST"):
        import pytest
        pytest.skip(reason)
    print(f"    skip: {reason}")
    raise _Skipped(reason)


def _clean_env(**extra):
    """A subprocess environment with no launcher rank variables, then ``extra``."""
    env = {k: v for k, v in os.environ.items()
           if k not in C._GLOBAL_RANK_ENV and k not in C._GLOBAL_WORLD_SIZE_ENV and k != "LOCAL_RANK"
           and not k.startswith("TORCHELASTIC")}
    env["PYTHONPATH"] = _ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update({k: str(v) for k, v in extra.items()})
    return env


class _env:
    """Temporarily set (str) / unset (None) environment variables."""
    def __init__(self, **vars):
        self.vars = vars

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in self.vars}
        for k, v in self.vars.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return self

    def __exit__(self, *a):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def _fake_compiler(path: Path, version: str) -> Path:
    """A compiler stand-in: an executable script whose only skill is reporting ``version`` to --version."""
    path.write_text(f"#!/bin/sh\necho 'fake compiler {version}'\n")
    path.chmod(0o755)
    return path


def _publish(build_dir: Path, name: str, fingerprint: str):
    (build_dir / f"{name}{_SUFFIX}").write_bytes(b"placeholder")
    (build_dir / ".build_gate_stamp").write_text(fingerprint)


def _dead_pid() -> int:
    """The pid of a process that has exited (a reused pid is unlikely within one test)."""
    p = subprocess.Popen([sys.executable, "-c", "pass"]); p.wait()
    return p.pid


# =============================================================================================== content identity
def _key(tmp: Path, **over):
    kw = dict(name="ext", arch="100a", cutlass_root=str(tmp / "cutlass"), cuda_home=str(tmp / "cuda"),
              cflags=["-O2"], cuda_cflags=["-O3"], ldflags=[], includes=[str(tmp / "inc")],
              sources=[str(tmp / "a.cu")], gate_headers=[str(tmp / "a.cuh")],
              generated={tmp / "gen.cu": "// gen v1\n"}, runtime_identity={"nvcc": "12.9"})
    kw.update(over)
    return I._content_address_key(**kw)


def _tree(tmp: Path):
    (tmp / "a.cu").write_text("__global__ void k() {}\n")
    (tmp / "a.cuh").write_text("#pragma once\n")


def test_key_changes_with_source_and_restores():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); _tree(tmp)
        k1 = _key(tmp)
        (tmp / "a.cu").write_text("__global__ void k() { /* changed */ }\n")
        k2 = _key(tmp)
        (tmp / "a.cu").write_text("__global__ void k() {}\n")
        k3 = _key(tmp)
        assert k1 != k2 and k1 == k3


def test_key_changes_with_header_generated_flags_includes_arch_name_runtime():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); _tree(tmp)
        base = _key(tmp)
        (tmp / "a.cuh").write_text("#pragma once\n#define X 1\n")
        assert _key(tmp) != base, "gate header change must select a new key"
        (tmp / "a.cuh").write_text("#pragma once\n")
        assert _key(tmp) == base
        seen = {base}
        for over in (dict(generated={tmp / "gen.cu": "// gen v2\n"}), dict(cflags=["-O3"]), dict(cuda_cflags=["-O3", "-DX"]),
                     dict(ldflags=["-lfoo"]), dict(includes=[str(tmp / "inc2")]), dict(arch="90a"), dict(name="ext2"),
                     dict(runtime_identity={"nvcc": "13.0"}), dict(cutlass_root=str(tmp / "cutlass2")),
                     dict(sources=[str(tmp / "a.cu"), str(tmp / "a.cu")])):
            k = _key(tmp, **over)
            assert k not in seen, f"{list(over)} did not change the key"
            seen.add(k)


def test_key_ignores_mtime_and_path_spelling():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); _tree(tmp)
        k1 = _key(tmp)
        os.utime(tmp / "a.cu", (time.time() + 100, time.time() + 100))
        assert _key(tmp) == k1, "a touched mtime must not change the key"
        rel = os.path.relpath(tmp / "a.cu", os.getcwd())
        assert _key(tmp, sources=[rel]) == k1, "relative/absolute spellings of one path must hash alike"
        assert _key(tmp, sources=[str(tmp / "." / "a.cu")]) == k1


def test_versioned_name():
    key = "0123456789abcdef0123456789abcdef"
    assert I._versioned_extension_name("gemm", key) == "gemm_" + key[:20]
    try:
        I._versioned_extension_name("bad-name", key)
    except ValueError:
        pass
    else:
        raise AssertionError("an invalid identifier must be rejected")


def test_runtime_identity_has_every_toolchain_axis():
    ident = I._runtime_build_identity(cutlass_root="/nonexistent/cutlass", cuda_home=None)
    for axis in ("python", "torch", "host_compiler", "cuda_toolchain", "cutlass"):
        assert axis in ident, axis
    assert ident["cutlass"]["status"] == "missing"
    assert ident["python"]["ext_suffix"], "python ABI suffix must be part of the identity"


# =============================================================================================== CUDA host compiler
def test_cuda_host_compiler_resolution_follows_nvcc():
    """Which compiler nvcc will run for the .cu units: an explicit -ccbin / --compiler-bindir in the CUDA flags (all
    four spellings, the LAST one wins as nvcc sees it), else $CC (torch.utils.cpp_extension appends -ccbin $CC), else
    $CUDAHOSTCXX, else the gcc nvcc finds on PATH; a directory is probed through its gcc."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cuda = _fake_compiler(tmp / "cuda_cxx", "cuda 1.0")
        with _env(CC=None, CUDAHOSTCXX=None):
            for flags in (["-O3", f"-ccbin={cuda}", "-std=c++17"], ["-ccbin", str(cuda)],
                          [f"--compiler-bindir={cuda}"], ["--compiler-bindir", str(cuda)]):
                assert I._cuda_host_compiler_selection(flags) == ("cuda_cflags", str(cuda)), flags
            assert I._cuda_host_compiler_selection(["-ccbin=/a/g++", f"-ccbin={cuda}"]) == ("cuda_cflags", str(cuda))
            assert I._cuda_host_compiler_selection(["-ccbin"]) [0] != "cuda_cflags"        # a dangling -ccbin pins nothing
            with _env(CC=str(cuda)):
                assert I._cuda_host_compiler_selection(["-O3"]) == ("CC", str(cuda))
                assert I._cuda_host_compiler_selection([f"-ccbin={tmp}"]) == ("cuda_cflags", str(tmp))   # explicit beats $CC
            with _env(CUDAHOSTCXX=str(cuda)):
                assert I._cuda_host_compiler_selection([]) == ("CUDAHOSTCXX", str(cuda))
                with _env(CC="/x/cc"):
                    assert I._cuda_host_compiler_selection([]) == ("CC", "/x/cc")            # $CC before $CUDAHOSTCXX
            src, spec = I._cuda_host_compiler_selection([])
            assert (src, spec) == ("nvcc-default", "gcc") or (src == "nvcc-default" and spec in ("g++", "c++")) \
                or (src, spec) == (None, None), (src, spec)
            # identity: the explicit compiler is probed (its --version output is the identity), a directory via its gcc
            ident = I._cuda_host_compiler_identity([f"-ccbin={cuda}"])
            assert ident["source"] == "cuda_cflags" and ident["executable"] == str(cuda) and ident["status"] == "ok"
            assert "fake compiler cuda 1.0" in ident["output"]
            (tmp / "bindir").mkdir(); _fake_compiler(tmp / "bindir" / "gcc", "dir gcc 3.1")
            ident = I._cuda_host_compiler_identity(["--compiler-bindir", str(tmp / "bindir")])
            assert ident["executable"] == str(tmp / "bindir" / "gcc") and "dir gcc 3.1" in ident["output"]
            ident = I._cuda_host_compiler_identity([f"-ccbin={tmp / 'absent'}"])
            assert ident["status"] == "missing" and ident["spec"] == str(tmp / "absent")   # absent: recorded, never raises


def test_content_key_tracks_cxx_and_cuda_host_compiler_separately():
    """Two distinct fake compilers: CXX (the .cpp units) and the -ccbin one (the .cu units).  Changing the --version
    output of EITHER changes the content key, restoring it restores the key; the recipe text never changed."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); _tree(tmp)
        cxx = _fake_compiler(tmp / "cxx_fake", "cxx 1.0"); cuda = _fake_compiler(tmp / "cuda_fake", "cuda 1.0")
        flags = ["-O3", f"-ccbin={cuda}"]

        def key():
            ident = I._runtime_build_identity(cutlass_root=str(tmp / "cutlass"), cuda_home=None, cuda_cflags=flags)
            return _key(tmp, cuda_cflags=flags, runtime_identity=ident), ident
        with _env(CXX=str(cxx), CC=None, CUDAHOSTCXX=None):
            k0, ident = key()
            hc = ident["host_compiler"]
            assert ident["schema"] == I._RUNTIME_IDENTITY_SCHEMA >= 2
            assert hc["cxx"]["executable"] == str(cxx) and "fake compiler cxx 1.0" in hc["cxx"]["output"]
            assert hc["cuda_cxx"]["executable"] == str(cuda) and "fake compiler cuda 1.0" in hc["cuda_cxx"]["output"]
            assert hc["cuda_cxx"]["source"] == "cuda_cflags"
            assert key()[0] == k0                                                     # deterministic
            _fake_compiler(cxx, "cxx 2.0");  k_cxx = key()[0]
            assert k_cxx != k0, "a changed CXX --version must re-key"
            _fake_compiler(cxx, "cxx 1.0");  assert key()[0] == k0
            _fake_compiler(cuda, "cuda 2.0"); k_cuda = key()[0]
            assert k_cuda != k0 and k_cuda != k_cxx, "a changed CUDA host compiler --version must re-key"
            _fake_compiler(cuda, "cuda 1.0"); assert key()[0] == k0
            # the review's scenario: CXX points at one compiler (conda's), -ccbin at another (/usr/bin/g++): a swap of
            # the -ccbin binary behind the SAME flag text is seen
            cuda2 = _fake_compiler(tmp / "cuda_fake2", "cuda 1.0")                    # same version, other path
            flags2 = ["-O3", f"-ccbin={cuda2}"]
            ident2 = I._runtime_build_identity(cutlass_root=str(tmp / "cutlass"), cuda_home=None, cuda_cflags=flags2)
            assert ident2["host_compiler"]["cuda_cxx"]["executable"] == str(cuda2)
        # no explicit -ccbin: $CC is what torch hands to nvcc, and it is probed
        with _env(CXX=str(cxx), CC=str(cuda), CUDAHOSTCXX=None):
            ident = I._runtime_build_identity(cutlass_root=str(tmp / "cutlass"), cuda_home=None, cuda_cflags=["-O3"])
            assert ident["host_compiler"]["cuda_cxx"]["source"] == "CC" and ident["host_compiler"]["cuda_cxx"]["executable"] == str(cuda)
            k_cc = _key(tmp, cuda_cflags=["-O3"], runtime_identity=ident)
            _fake_compiler(cuda, "cuda 9.9")
            ident = I._runtime_build_identity(cutlass_root=str(tmp / "cutlass"), cuda_home=None, cuda_cflags=["-O3"])
            assert _key(tmp, cuda_cflags=["-O3"], runtime_identity=ident) != k_cc


def test_runtime_cuda_host_compiler_knob():
    """build/runtime.cuda_host_compiler(): R3GAN2_CUDA_HOST_CXX=<path> pins it, an empty value hands the choice to
    nvcc (no -ccbin), unset = /usr/bin/g++ where it exists (the sm100 lanes' historical flag text)."""
    from R3GAN2.kernels.build import runtime as R
    with _env(R3GAN2_CUDA_HOST_CXX="/opt/tc/bin/g++"):
        assert R.cuda_host_compiler() == "/opt/tc/bin/g++" and R.cuda_host_compiler_flags() == ["-ccbin=/opt/tc/bin/g++"]
    with _env(R3GAN2_CUDA_HOST_CXX=""):
        assert R.cuda_host_compiler() is None and R.cuda_host_compiler_flags() == []
    with _env(R3GAN2_CUDA_HOST_CXX="   "):
        assert R.cuda_host_compiler_flags() == []
    with _env(R3GAN2_CUDA_HOST_CXX=None):
        if os.path.isfile("/usr/bin/g++"):
            assert R.cuda_host_compiler_flags() == ["-ccbin=/usr/bin/g++"]
        else:
            assert R.cuda_host_compiler_flags() == []
    # the sm100 grouped-conv lane takes its -ccbin from here (no literal flag left behind; the pair lanes are retired)
    src_dir = Path(_ROOT) / "R3GAN2" / "kernels" / "sm100"
    for name in ("grouped_conv.py",):
        text = (src_dir / name).read_text()
        assert "-ccbin=/usr/bin/g++" not in text and "cuda_host_compiler_flags" in text, name


# =============================================================================================== attempts + policy
def _loader_tree(tmp: Path):
    """cache root, a source, a fake CUTLASS checkout for load_kernel_extension."""
    cache = tmp / "cache"; src = tmp / "k.cu"; src.write_text("// k\n")
    cutlass = tmp / "cutlass"; (cutlass / "include" / "cutlass").mkdir(parents=True)
    (cutlass / "include" / "cutlass" / "cutlass.h").write_text("")
    return cache, src, cutlass


def _pop_rank_env():
    return {k: os.environ.pop(k) for k in list(os.environ)
            if k in C._GLOBAL_RANK_ENV or k in C._GLOBAL_WORLD_SIZE_ENV or k == "LOCAL_RANK"}


def _version_dir(cache: Path) -> Path:
    vdirs = [p for p in cache.iterdir() if p.is_dir()]
    assert len(vdirs) == 1, vdirs
    return vdirs[0]


def _binaries(vdir: Path) -> list:
    return [p for p in vdir.iterdir() if p.name.endswith(_SUFFIX) and not p.name.startswith(".")]


def _unpublish(vdir: Path):
    """Turn a published address into an unpublished one (stamp + binary + identity gone; nothing else touched)."""
    for p in (vdir / ".build_gate_stamp", vdir / ".build_identity.json"):
        p.unlink(missing_ok=True)
    for so in _binaries(vdir):
        so.unlink()


def _recording_load(written: list, loads: list, *, label: str = "compiler", sleep: float = 0.0, touch=None):
    """A fake torch.utils.cpp_extension.load: records every path it writes (torch's baton, build.ninja, the
    binary) inside its build_directory, optionally lingering like a real compiler; ``touch`` runs mid-compile
    (a stand-in for whatever happens elsewhere while a real compiler runs)."""
    def fake_load(**kw):
        bd = Path(kw["build_directory"])
        loads.append(str(bd))
        assert bd.is_dir(), bd

        def w(name, data: bytes):
            p = bd / name; p.write_bytes(data); written.append(str(p))
        w("lock", b"")                                              # torch's FileBaton lives HERE, in the attempt
        w("build.ninja", b"rule cc\n")
        t_end = time.time() + sleep
        while True:
            w("k.o", str(time.time()).encode())
            if touch is not None:
                touch()
            if time.time() >= t_end:
                break
            time.sleep(0.05)
        w(kw["name"] + _SUFFIX, f"built-by:{label}".encode())
        return f"module-{label}"
    return fake_load


def _attempt_of(vdir: Path, path: str) -> str:
    """The attempt token a path written by a fake load belongs to (asserts the path is inside attempts/)."""
    rel = Path(path).relative_to(vdir)
    assert rel.parts[0] == "attempts" and len(rel.parts) in (2, 3), f"{path} is not inside an attempt directory"
    return rel.parts[1]


def _first_build(L, cpp, cache, src, cutlass, *, name: str, tag: str, label: str = "first"):
    """One successful build through the loader; returns (version_dir, the readiness stamp's text)."""
    cpp.load = _recording_load([], [], label=label)
    assert L.load_kernel_extension(name, [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag=tag) == f"module-{label}"
    vdir = _version_dir(cache)
    return vdir, (vdir / ".build_gate_stamp").read_text()


def test_loader_builds_in_isolated_attempt_and_publishes_readiness_last():
    """The builder compiles in <version_dir>/attempts/<lock token>/ (torch's build_directory), the lock names that
    attempt and records the owner's host / pid / process start time, the attempt carries the builder's owner
    record before the compiler starts, the binary is MOVED to the version directory, identity carries builder +
    attempt + publication, the stamp lands, the attempt directory is removed after publication and nothing but
    the published files remains."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        written, loads, seen_lock, seen_owner = [], [], [], []
        base = _recording_load(written, loads, label="one")

        def load_and_peek(**kw):
            bd = Path(kw["build_directory"])
            seen_lock.append(C._read_build_lock(C._build_lock_path(bd.parent.parent)))
            seen_owner.append(C._read_attempt_owner(bd))
            assert not (bd.parent.parent / "lock").exists()               # no baton in the version directory
            return base(**kw)
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            cpp.load = load_and_peek
            mod = L.load_kernel_extension("iso_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="iso")
            assert mod == "module-one" and len(loads) == 1
            vdir = _version_dir(cache)
            token = _attempt_of(vdir, loads[0])
            lock = seen_lock[0]
            assert lock["attempt"] == f"attempts/{token}" and lock["token"] == token
            assert lock["schema"] == C._BUILD_LOCK_SCHEMA and "recovered" not in lock
            assert lock["hostname"] == C.socket.gethostname() and lock["pid"] == os.getpid()
            assert lock["started_at"] == C._process_start_ticks(os.getpid()) and lock["started_at"] is not None
            owner = seen_owner[0]
            assert owner and owner["token"] == token and owner["pid"] == os.getpid() and owner["hostname"] == lock["hostname"]
            assert owner["started_at"] == lock["started_at"] and owner["attempt"] == f"attempts/{token}"
            for w in written:
                assert _attempt_of(vdir, w) == token                       # every compiler write inside its attempt
            binary = _binaries(vdir)
            assert len(binary) == 1 and binary[0].read_bytes() == b"built-by:one" and binary[0].name.startswith("iso_ext_")
            assert (vdir / ".build_gate_stamp").exists()
            ident = json.loads((vdir / ".build_identity.json").read_text())
            assert ident["attempt"]["token"] == token and ident["builder"]["pid"] == os.getpid()
            assert ident["publication"] == "published"
            assert ident["recovered"] is None and ident["published_binary"] == str(binary[0].resolve())
            assert not (vdir / "attempts" / token).exists(), "a successful attempt directory is removed"
            assert not C._build_lock_path(vdir).exists()
            leftovers = [p.name for p in vdir.iterdir() if C._TEMP_FILE_RE.search(p.name)]
            assert not leftovers, leftovers
            assert not (vdir / "lock").exists() and not (vdir / "build.ninja").exists()
        finally:
            cpp.load = orig; os.environ.update(env0)


def _dead_owner_worker(vdir: Path):
    """A builder that acquires the orchestration lock, starts its attempt (owner record, torch baton, ninja file)
    and dies."""
    code = textwrap.dedent(f"""
        import os, json
        from pathlib import Path
        from R3GAN2.kernels.build import coordination as C
        vdir = Path({str(vdir)!r})
        lock = C._build_lock_path(vdir)
        assert C._try_acquire_build_lock(lock, 0)
        meta = C._read_build_lock(lock)
        att = vdir / meta["attempt"]; att.mkdir(parents=True)
        C._write_attempt_owner(att, token=meta["token"], rank=0)
        (att / "lock").write_bytes(b""); (att / "build.ninja").write_bytes(b"half")
        print(json.dumps({{"pid": os.getpid(), "token": meta["token"], "started_at": meta["started_at"]}}), flush=True)
        os._exit(9)
    """)
    p = subprocess.Popen([sys.executable, "-c", code], env=_clean_env(), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    out, _ = p.communicate(timeout=120)
    assert p.returncode == 9, out
    return json.loads([l for l in out.splitlines() if l.startswith("{")][-1])


def _snapshot(directory: Path) -> dict:
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()}


def test_loader_takes_over_a_verified_dead_local_owner_with_provenance():
    """Lock held by a LOCAL pid that is gone, no process inside its attempt: VERIFIED dead.  The lead takes the
    lock over after the stale threshold, builds in a NEW attempt directory, and records what was taken over, from
    whom and why in .build_recovery.json, in its own lock (`recovered`) and in .build_identity.json; the dead
    owner's attempt is left exactly as it was (fresh: kept for diagnosis)."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        written, loads, seen_lock = [], [], []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, _ = _first_build(L, cpp, cache, src, cutlass, name="dead_ext", tag="dead")
            _unpublish(vdir)
            dead = _dead_owner_worker(vdir)
            lock = C._build_lock_path(vdir)
            assert lock.exists() and C._read_build_lock(lock)["pid"] == dead["pid"]
            old = time.time() - 100; os.utime(lock, (old, old))
            old_attempt = vdir / "attempts" / dead["token"]
            before = _snapshot(old_attempt)

            base = _recording_load(written, loads, label="recoverer")

            def peek(**kw):
                bd = Path(kw["build_directory"])
                seen_lock.append(C._read_build_lock(C._build_lock_path(bd.parent.parent)))
                return base(**kw)
            cpp.load = peek
            with _env(R3GAN2_BUILD_STALE_LOCK_AFTER="30", R3GAN2_BUILD_TIMEOUT="60"):
                mod = L.load_kernel_extension("dead_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="dead")
            assert mod == "module-recoverer" and len(loads) == 1
            new_token = _attempt_of(vdir, loads[0])
            assert new_token != dead["token"]
            # provenance: the recovery record, the recovering lock, the identity
            recs = C._read_recovery_records(vdir)
            assert len(recs) == 1, recs
            r = recs[0]
            assert r["verdict"] == "verified" and r["previous_owner"]["pid"] == dead["pid"] \
                and r["previous_owner"]["token"] == dead["token"] and r["previous_attempt"] == str(old_attempt) \
                and r["recovered_by"]["pid"] == os.getpid() and r["lock_age_s"] >= 99 and "gone" in r["reason"]
            assert r["previous_owner"]["started_at"] == dead["started_at"]
            assert r["evidence"]["owner_pid_alive"] is False and r["evidence"]["live_writers"] == []
            assert seen_lock[0]["recovered"]["verdict"] == "verified" and seen_lock[0]["recovered"]["previous_owner"]["pid"] == dead["pid"]
            ident = json.loads((vdir / ".build_identity.json").read_text())
            assert ident["recovered"]["verdict"] == "verified" and ident["attempt"]["token"] == new_token
            assert ident["publication"] == "published"
            # the dead owner's attempt is left exactly as it was (fresh: retained for diagnosis)
            assert old_attempt.is_dir() and _snapshot(old_attempt) == before
            assert (vdir / ".build_gate_stamp").exists() and not lock.exists()
            assert _binaries(vdir)[0].read_bytes() == b"built-by:recoverer"
        finally:
            cpp.load = orig; os.environ.update(env0)


_LOADER_WORKER = textwrap.dedent("""
    import json, os, sys, time
    from pathlib import Path
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    args = json.loads(sys.argv[1])
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import coordination as C
    from R3GAN2.kernels.build import loader as L
    suffix = args["suffix"]; written = []; loads = []; lock_seen = []

    def fake_load(**kw):
        bd = Path(kw["build_directory"]); loads.append(str(bd))
        lock_seen.append(C._read_build_lock(C._build_lock_path(bd.parent.parent)))
        def w(name, data):
            p = bd / name; p.write_bytes(data); written.append(str(p))
        w("lock", b""); w("build.ninja", b"ninja")
        if args.get("signal"):
            Path(args["signal"]).write_text(json.dumps({"pid": os.getpid(), "attempt": str(bd)}))
        if args.get("die_in_load"):
            os._exit(9)                                          # the compiler's parent dies mid-build
        t_end = time.time() + float(args.get("sleep", 0))
        while True:
            w("k.o", str(time.time()).encode())                 # a live compiler keeps writing its attempt
            if args.get("hold"):
                if Path(args["hold"]).exists() or time.time() > t_end + 60:
                    break
            elif time.time() >= t_end:
                break
            time.sleep(0.05)
        w(kw["name"] + suffix, ("built-by:" + args["label"]).encode())
        return "module-" + args["label"]
    cpp.load = fake_load
    t0 = time.time()
    try:
        mod = L.load_kernel_extension(args["name"], [args["src"]], arch="100a", build_dir=args["cache"],
                                      cutlass_root=args["cutlass"], tag=args["label"])
        print(json.dumps({"module": mod, "loads": loads, "written": written, "lock_seen": lock_seen,
                          "dt": time.time() - t0}), flush=True)
    except Exception as e:
        print(json.dumps({"error": type(e).__name__, "msg": str(e)[:1200], "loads": loads, "written": written,
                          "dt": time.time() - t0}), flush=True)
""")


def _spawn_loader(cache, src, cutlass, *, name, label, sleep=0.0, signal=None, hold=None, die_in_load=False, **env):
    args = dict(cache=str(cache), src=str(src), cutlass=str(cutlass), name=name, label=label, sleep=sleep,
                signal=signal, hold=hold, die_in_load=die_in_load, suffix=_SUFFIX)
    return subprocess.Popen([sys.executable, "-c", _LOADER_WORKER, json.dumps(args)],
                            env=_clean_env(CUDA_HOME=os.environ.get("CUDA_HOME", ""), **env),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _wait_for(path: Path, proc, what: str, limit: float = 90.0):
    t0 = time.time()
    while not path.exists():
        assert proc.poll() is None, proc.communicate()[0]
        assert time.time() - t0 < limit, f"{what} never happened"
        time.sleep(0.05)


def _expect_holdoff(L, cache, src, cutlass, *, name, tag, needles, timeout="3", stale="1"):
    """The lead waits for a lock it may not take over and raises KernelBuildFailure naming owner + policy."""
    t0 = time.time()
    try:
        with _env(R3GAN2_BUILD_STALE_LOCK_AFTER=stale, R3GAN2_BUILD_TIMEOUT=timeout):
            L.load_kernel_extension(name, [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag=tag)
    except C.KernelBuildFailure as e:
        msg = str(e)
        for needle in ("gave up", "single-host cache policy", *needles):
            assert needle in msg, (needle, msg)
        assert time.time() - t0 >= float(timeout) - 0.5, "the lead must wait out R3GAN2_BUILD_TIMEOUT"
        return msg
    raise AssertionError("a lock this host may not take over must end in KernelBuildFailure")


def test_loader_waits_for_a_live_local_owner_and_never_takes_over():
    """A lock whose LOCAL owner pid is alive (this process) with a stale heartbeat is never taken over: a second
    lead waits, gives up at R3GAN2_BUILD_TIMEOUT with KernelBuildFailure naming host / pid / heartbeat age / the
    policy, never enters the compiler and creates no attempt directory."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, _ = _first_build(L, cpp, cache, src, cutlass, name="live_ext", tag="live")
            (vdir / ".build_gate_stamp").unlink()
            lock = C._build_lock_path(vdir)
            assert C._try_acquire_build_lock(lock, 0)                   # this live process owns the lock ...
            try:
                old = time.time() - 100; os.utime(lock, (old, old))     # ... with an expired heartbeat
                my_token = C._read_build_lock(lock)["token"]
                r = _result(_spawn_loader(cache, src, cutlass, name="live_ext", label="second",
                                          R3GAN2_BUILD_TIMEOUT=3, R3GAN2_BUILD_STALE_LOCK_AFTER=1))
                assert r.get("error") == "KernelBuildFailure", r
                msg = r["msg"]
                for needle in ("gave up", "single-host cache policy", f"host={C.socket.gethostname()}", f"pid={os.getpid()}",
                               "heartbeat age=", "live", "alive on this host"):
                    assert needle in msg, (needle, msg)
                assert r["loads"] == [] and r["written"] == []
                assert not (vdir / "attempts").exists()
                assert C._read_build_lock(lock)["token"] == my_token and not C._read_recovery_records(vdir)
                assert not (vdir / ".build_gate_stamp").exists()
            finally:
                C._release_build_lock(vdir)
        finally:
            cpp.load = orig; os.environ.update(env0)


def _remote_lock(vdir: Path, *, token: str, hostname: str = "elsewhere.example", pid: int = 4242, age: float = 100.0):
    """A lock from ANOTHER host whose heartbeat is ``age`` seconds old, with the attempt it was building in (owner
    record included)."""
    lock = C._build_lock_path(vdir)
    meta = {"schema": C._BUILD_LOCK_SCHEMA, "token": token, "pid": pid, "hostname": hostname, "rank": 0,
            "started_at": 12345, "created_at": time.time() - age, "attempt": f"attempts/{token}"}
    lock.write_text(json.dumps(meta) + "\n")
    old = time.time() - age; os.utime(lock, (old, old))
    att = vdir / "attempts" / token; att.mkdir(parents=True)
    (att / C._ATTEMPT_OWNER_NAME).write_text(json.dumps({"schema": C._ATTEMPT_OWNER_SCHEMA, "token": token,
                                                        "attempt": f"attempts/{token}", "hostname": hostname,
                                                        "pid": pid, "started_at": 12345, "rank": 0}))
    (att / "lock").write_bytes(b"")                                   # torch's baton of the remote attempt
    (att / "build.ninja").write_bytes(b"remote ninja")
    (att / "partial.o").write_bytes(b"\x7fELF partial")
    return lock, att


def test_loader_never_takes_over_a_foreign_host_lock():
    """A lock from another host with an expired heartbeat: its liveness cannot be established here, so it is
    never taken over.  The lead waits, then KernelBuildFailure names the host, the pid, the age and the policy;
    the remote lock and attempt are untouched, no attempt of this lead exists, nothing was recorded or published."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        loads = []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, _ = _first_build(L, cpp, cache, src, cutlass, name="remote_ext", tag="remote")
            _unpublish(vdir)
            lock, remote_attempt = _remote_lock(vdir, token="f" * 32)
            lock_before = (lock.read_bytes(), lock.stat().st_mtime_ns); before = _snapshot(remote_attempt)
            cpp.load = _recording_load([], loads, label="never")
            msg = _expect_holdoff(L, cache, src, cutlass, name="remote_ext", tag="remote",
                                  needles=("host=elsewhere.example", "pid=4242", "another host", "heartbeat age=",
                                           "foreign", "separate cache roots"))
            assert loads == [], "the lead must never enter the compiler beside a foreign lock"
            assert (lock.read_bytes(), lock.stat().st_mtime_ns) == lock_before, "the foreign lock is untouched"
            assert _snapshot(remote_attempt) == before, "the remote attempt's files must be untouched"
            assert [p.name for p in (vdir / "attempts").iterdir()] == ["f" * 32]
            assert not C._read_recovery_records(vdir) and not (vdir / C._BUILD_RECOVERY_NAME).exists()
            assert not (vdir / ".build_gate_stamp").exists() and not _binaries(vdir)
            assert not (vdir / C._BUILD_FAILURE_NAME).exists(), "a lead that never owned the lock publishes no verdict"
            assert "elsewhere.example" in msg
        finally:
            cpp.load = orig; os.environ.update(env0)


def test_loader_never_takes_over_an_unreadable_lock():
    """A lock file whose owner record cannot be read (a torn write, a foreign lock file): never taken over; the
    lead waits and KernelBuildFailure says so."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        loads = []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, _ = _first_build(L, cpp, cache, src, cutlass, name="unread_ext", tag="unread")
            _unpublish(vdir)
            lock = C._build_lock_path(vdir); lock.write_bytes(b'{"token": "trunc')
            old = time.time() - 100; os.utime(lock, (old, old))
            cpp.load = _recording_load([], loads, label="never")
            _expect_holdoff(L, cache, src, cutlass, name="unread_ext", tag="unread",
                            needles=("unreadable", "owner record"))
            assert loads == [] and lock.read_bytes() == b'{"token": "trunc' and not (vdir / "attempts").exists()
            assert not C._read_recovery_records(vdir)
        finally:
            cpp.load = orig; os.environ.update(env0)


def _holder(path: Path, cwd: Path):
    """A local process that holds ``path`` OPEN (its cwd elsewhere, the path not on its command line): only the
    fd scan can find it."""
    return subprocess.Popen([sys.executable, "-c", "import os, time; f = open(os.environ['R3GAN2_TEST_HOLD'], 'ab'); time.sleep(120)"],
                            cwd=str(cwd), env={**_clean_env(), "R3GAN2_TEST_HOLD": str(path)})


def test_loader_never_takes_over_a_dead_owner_with_live_writers():
    """The owner pid is gone but a local process still holds a file open inside its attempt directory (a compiler
    that outlived its Python parent): not verified dead, never taken over -- the lead waits and KernelBuildFailure
    names the surviving pid.  Once that process is gone, the next lead verifies the owner dead and takes over."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        loads = []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, _ = _first_build(L, cpp, cache, src, cutlass, name="surv_ext", tag="surv")
            _unpublish(vdir)
            dead = _dead_owner_worker(vdir)
            lock = C._build_lock_path(vdir)
            old = time.time() - 100; os.utime(lock, (old, old))
            old_attempt = vdir / "attempts" / dead["token"]
            holder = _holder(old_attempt / "surv_ext.cuda.o", cwd=tmp)
            try:
                time.sleep(0.3)
                before = _snapshot(old_attempt)
                cpp.load = _recording_load([], loads, label="later")
                _expect_holdoff(L, cache, src, cutlass, name="surv_ext", tag="surv",
                                needles=(f"pid={dead['pid']}", str(holder.pid), "still", "work inside"))
                assert loads == [] and lock.exists() and _snapshot(old_attempt) == before
                assert not C._read_recovery_records(vdir)
            finally:
                holder.kill(); holder.wait()
            time.sleep(0.2)
            with _env(R3GAN2_BUILD_STALE_LOCK_AFTER="30", R3GAN2_BUILD_TIMEOUT="60"):      # the lock is 100 s old
                assert L.load_kernel_extension("surv_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="surv") == "module-later"
            assert len(loads) == 1 and _attempt_of(vdir, loads[0]) != dead["token"]
            recs = C._read_recovery_records(vdir)
            assert len(recs) == 1 and recs[0]["verdict"] == "verified" and recs[0]["previous_owner"]["pid"] == dead["pid"]
            assert (vdir / ".build_gate_stamp").exists() and not lock.exists()
            # the dead owner's attempt changed < 30 s ago: within the retention grace, kept for diagnosis
            assert old_attempt.is_dir() and (old_attempt / "surv_ext.cuda.o").exists()
        finally:
            cpp.load = orig; os.environ.update(env0)


def test_loader_dead_mid_compile_builder_is_taken_over_by_the_next_lead():
    """End to end with a real second process: a lead dies INSIDE its compile (lock held, attempt with owner record
    on disk, heartbeat stopped).  The next lead on this host verifies it dead after the stale threshold, takes
    the lock over with provenance, prunes the dead attempt (verified dead and past the grace) and publishes."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        loads = []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            signal = tmp / "a_in_load"
            pa = _spawn_loader(cache, src, cutlass, name="die_ext", label="A", signal=str(signal), die_in_load=True,
                               R3GAN2_BUILD_STALE_LOCK_AFTER=1500, R3GAN2_BUILD_TIMEOUT=120)
            _wait_for(signal, pa, "A's compile")
            pa.communicate(timeout=120)
            assert pa.returncode == 9
            a = json.loads(signal.read_text())
            vdir = _version_dir(cache)
            lock = C._build_lock_path(vdir)
            meta = C._read_build_lock(lock)
            assert meta["pid"] == a["pid"] and (vdir / meta["attempt"]).is_dir()
            owner = C._read_attempt_owner(vdir / meta["attempt"])
            assert owner["pid"] == a["pid"] and owner["token"] == meta["token"]
            cpp.load = _recording_load([], loads, label="B")
            t0 = time.time()
            with _env(R3GAN2_BUILD_STALE_LOCK_AFTER="1", R3GAN2_BUILD_TIMEOUT="60"):
                assert L.load_kernel_extension("die_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="B") == "module-B"
            assert time.time() - t0 < 30
            recs = C._read_recovery_records(vdir)
            assert len(recs) == 1 and recs[0]["verdict"] == "verified" and recs[0]["previous_owner"]["pid"] == a["pid"]
            assert recs[0]["previous_owner"]["hostname"] == C.socket.gethostname() and recs[0]["recovered_by"]["pid"] == os.getpid()
            assert _binaries(vdir)[0].read_bytes() == b"built-by:B" and (vdir / ".build_gate_stamp").exists() and not lock.exists()
            # R3GAN2_BUILD_STALE_LOCK_AFTER=1 is also the retention grace: the dead owner's attempt (verified dead,
            # unchanged for > 1 s by the time the lock aged past 1 s) was pruned by the takeover build itself
            assert not (vdir / meta["attempt"]).exists(), "a verified-dead attempt past the grace is pruned"
            assert not (vdir / "attempts").exists()
        finally:
            cpp.load = orig; os.environ.update(env0)


def test_loader_publication_failure_is_bounded():
    """Something that is not a binary squats the published name (a directory): the link onto the final name
    fails with KernelBuildFailure naming the path and errno and saying that the entry is never replaced; phase
    'publishing the compiled binary' in the failure manifest, no readiness stamp, no temp file left, the attempt
    kept for diagnosis and named in the manifest, the squatter untouched, the lock released."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        written, loads = [], []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, _ = _first_build(L, cpp, cache, src, cutlass, name="pub_ext", tag="pub")
            binary = _binaries(vdir)[0]
            (vdir / ".build_gate_stamp").unlink(); binary.unlink()
            binary.mkdir()                                              # a directory squats the final name
            cpp.load = _recording_load(written, loads, label="second")
            try:
                L.load_kernel_extension("pub_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="pub")
            except C.KernelBuildFailure as e:
                msg = str(e)
                assert str(binary) in msg and "Errno" in msg and "unpublished" in msg and "never replaced" in msg.lower(), msg
                assert isinstance(e.__cause__, OSError) and e.__cause__.errno is not None
            else:
                raise AssertionError("a failed publication must raise KernelBuildFailure")
            assert len(loads) == 1
            token = _attempt_of(vdir, loads[0])
            assert (vdir / "attempts" / token).is_dir(), "a failed attempt is kept for diagnosis"
            assert (vdir / "attempts" / token / ("pub_ext_" + vdir.name[:20] + _SUFFIX)).is_file(), "its binary stays with it"
            assert not (vdir / ".build_gate_stamp").exists()
            assert binary.is_dir(), "the squatting entry is not removed"
            manifest = json.loads((vdir / C._BUILD_FAILURE_NAME).read_text())
            assert manifest["phase"] == "publishing the compiled binary" and manifest["attempt"] == str(vdir / "attempts" / token)
            assert manifest["exception_type"].endswith("KernelBuildFailure") or manifest["exception_type"].endswith("_FinalBinaryExists")
            leftovers = [p.name for p in vdir.iterdir() if C._TEMP_FILE_RE.search(p.name)]
            assert not leftovers, leftovers
            assert not C._build_lock_path(vdir).exists()
            # the address is unpublished for the next lead: it builds again (its own attempt; the failed one is
            # this live process's and stays)
            binary.rmdir()
            cpp.load = _recording_load(written, loads, label="third")
            assert L.load_kernel_extension("pub_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="pub") == "module-third"
            assert not (vdir / C._BUILD_FAILURE_NAME).exists() and (vdir / ".build_gate_stamp").exists()
            assert (vdir / "attempts" / token).is_dir(), "a live owner's attempt is never pruned"
        finally:
            cpp.load = orig; os.environ.update(env0)


def test_loader_keeps_a_complete_publication_that_appeared_while_compiling():
    """A COMPLETE publication (binary + stamp + identity) of the address appears while this builder compiles.  It
    is kept exactly as it is: the existing binary's inode, bytes and identity are unchanged, this attempt's binary
    is discarded with its directory, and the loader returns the module it compiled."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        loads = []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, stamp_text = _first_build(L, cpp, cache, src, cutlass, name="keep_ext", tag="keep")
            binary = _binaries(vdir)[0]
            _unpublish(vdir)

            def other_publishes():
                binary.write_bytes(b"built-by:other")
                (vdir / ".build_identity.json").write_text('{"who": "other"}\n')
                (vdir / ".build_gate_stamp").write_text(stamp_text)
            cpp.load = _recording_load([], loads, label="mine", touch=other_publishes)
            assert L.load_kernel_extension("keep_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="keep") == "module-mine"
            ino = binary.stat().st_ino
            assert binary.read_bytes() == b"built-by:other" and (vdir / ".build_identity.json").read_text() == '{"who": "other"}\n'
            assert (vdir / ".build_gate_stamp").read_text() == stamp_text
            assert _binaries(vdir) == [binary]
            token = _attempt_of(vdir, loads[0])
            assert not (vdir / "attempts" / token).exists(), "this attempt (and its binary) is discarded"
            assert not C._build_lock_path(vdir).exists() and not C._read_recovery_records(vdir)
            assert not [p.name for p in vdir.iterdir() if C._TEMP_FILE_RE.search(p.name)]
            # reuse: the kept publication is what the next process imports; the inode is still the same
            calls = []
            orig_import = L._import_compiled_extension
            L._import_compiled_extension = lambda name, bd: calls.append((name, str(bd))) or "module-from-cache"
            try:
                assert L.load_kernel_extension("keep_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="keep") == "module-from-cache"
            finally:
                L._import_compiled_extension = orig_import
            assert calls == [(("keep_ext_" + vdir.name[:20]), str(vdir))] and binary.stat().st_ino == ino
        finally:
            cpp.load = orig; os.environ.update(env0)


def test_loader_adopts_an_unstamped_final_binary_without_replacing_it():
    """A binary under the final name WITHOUT a readiness stamp (a publication interrupted after its binary landed,
    or a stamp removed by hand / by claim()) is never replaced: the lock owner adopts it (same inode, same bytes)
    and completes the publication around it; the identity says so and this attempt's binary is discarded."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        loads, seen_lock = [], []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, stamp_text = _first_build(L, cpp, cache, src, cutlass, name="adopt_ext", tag="adopt")
            binary = _binaries(vdir)[0]
            _unpublish(vdir)
            binary.write_bytes(b"built-by:interrupted")                # landed, never stamped
            ino = binary.stat().st_ino
            cpp.load = _recording_load([], loads, label="mine")
            assert L.load_kernel_extension("adopt_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="adopt") == "module-mine"
            assert binary.stat().st_ino == ino and binary.read_bytes() == b"built-by:interrupted"
            assert (vdir / ".build_gate_stamp").read_text() == stamp_text
            ident = json.loads((vdir / ".build_identity.json").read_text())
            assert ident["publication"] == "adopted-existing" and ident["builder"]["pid"] == os.getpid()
            assert ident["published_binary"] == str(binary.resolve()) and ident["attempt"]["token"] == _attempt_of(vdir, loads[0])
            assert not (vdir / "attempts").exists() and not C._build_lock_path(vdir).exists()
            assert _binaries(vdir) == [binary]
            # the same, when the binary appears mid-compile without a stamp (a publisher that crashed before stamping)
            _unpublish(vdir)

            def other_lands_binary_only():
                if not binary.exists():
                    binary.write_bytes(b"built-by:crashed-publisher")
            cpp.load = _recording_load([], loads, label="mine2", touch=other_lands_binary_only)
            assert L.load_kernel_extension("adopt_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="adopt") == "module-mine2"
            assert binary.read_bytes() == b"built-by:crashed-publisher" and (vdir / ".build_gate_stamp").read_text() == stamp_text
            assert json.loads((vdir / ".build_identity.json").read_text())["publication"] == "adopted-existing"
        finally:
            cpp.load = orig; os.environ.update(env0)


def test_loader_lost_ownership_reenters_the_gate_and_never_publishes_without_it():
    """The orchestration lock disappears from under a builder while it compiles (only a non-compliant actor can
    remove a live local owner's lock).  (a) A complete publication exists by then: the builder re-enters the gate,
    finds it and keeps it -- no identity / stamp / binary of its own lands.  (b) Nothing was published: the
    builder re-enters the gate, acquires the lock AGAIN (a new token) and publishes as the owner; nothing was
    ever written while it did not own the lock."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        loads = []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, stamp_text = _first_build(L, cpp, cache, src, cutlass, name="lost_ext", tag="lost")
            binary = _binaries(vdir)[0]
            lock = C._build_lock_path(vdir)
            # (a) lock removed + a complete publication by someone else
            _unpublish(vdir)
            tokens = []

            def steal_and_publish():
                if lock.exists():
                    tokens.append(C._read_build_lock(lock)["token"]); lock.unlink()
                binary.write_bytes(b"built-by:other"); (vdir / ".build_identity.json").write_text('{"who": "other"}\n')
                (vdir / ".build_gate_stamp").write_text(stamp_text)
            cpp.load = _recording_load([], loads, label="mine", touch=steal_and_publish)
            with _env(R3GAN2_BUILD_TIMEOUT="30"):
                assert L.load_kernel_extension("lost_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="lost") == "module-mine"
            assert binary.read_bytes() == b"built-by:other" and (vdir / ".build_identity.json").read_text() == '{"who": "other"}\n'
            assert (vdir / ".build_gate_stamp").read_text() == stamp_text and _binaries(vdir) == [binary]
            assert not (vdir / "attempts").exists() and not lock.exists() and not C._read_recovery_records(vdir)
            assert not C._OWNED_BUILD_LOCKS.get(str(lock.resolve())), "the lost token is forgotten"
            # (b) lock removed, nothing published: re-acquire, then publish as the (new) owner
            _unpublish(vdir)
            seen = []

            def steal_only():
                if lock.exists():
                    seen.append(C._read_build_lock(lock)["token"]); lock.unlink()
            cpp.load = _recording_load([], loads, label="again", touch=steal_only)
            with _env(R3GAN2_BUILD_TIMEOUT="30"):
                assert L.load_kernel_extension("lost_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="lost") == "module-again"
            assert len(seen) == 1
            ident = json.loads((vdir / ".build_identity.json").read_text())
            assert ident["publication"] == "published" and ident["attempt"]["token"] == seen[0] == _attempt_of(vdir, loads[-1])
            assert binary.read_bytes() == b"built-by:again" and (vdir / ".build_gate_stamp").read_text() == stamp_text
            assert not lock.exists() and not (vdir / "attempts").exists() and not C._read_recovery_records(vdir)
        finally:
            cpp.load = orig; os.environ.update(env0)


def test_loader_lost_ownership_and_late_failure_publishes_no_manifest():
    """A builder whose lock was removed from under it and whose compiler then fails publishes NO failure manifest
    (it is not the owner: the current owner's verdict counts); its attempt is kept, the error propagates."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        loads = []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, _ = _first_build(L, cpp, cache, src, cutlass, name="late_ext", tag="late")
            _unpublish(vdir)
            lock = C._build_lock_path(vdir)
            base = _recording_load([], loads, label="doomed", touch=lambda: lock.unlink(missing_ok=True))

            def failing(**kw):
                base(**kw)
                raise RuntimeError("simulated late compiler failure")
            cpp.load = failing
            try:
                L.load_kernel_extension("late_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="late")
            except RuntimeError as e:
                assert "simulated late compiler failure" in str(e)
            else:
                raise AssertionError("the compiler failure must propagate")
            assert not (vdir / C._BUILD_FAILURE_NAME).exists(), "a non-owner must not publish a failure manifest"
            assert (vdir / "attempts" / _attempt_of(vdir, loads[0])).is_dir(), "the failed attempt is kept for diagnosis"
            assert not (vdir / ".build_gate_stamp").exists() and not _binaries(vdir) and not lock.exists()
        finally:
            cpp.load = orig; os.environ.update(env0)


def test_loader_never_consults_or_deletes_an_old_layout_torch_baton():
    """The pre-2026-09-18 layout compiled directly in the version directory and could leave torch's `lock` baton
    (and ninja files) there.  The new loader builds in an attempt directory: that baton neither blocks the build
    nor is it deleted -- it is not our file to delete."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache, src, cutlass = _loader_tree(tmp)
        written, loads = [], []
        env0 = _pop_rank_env(); orig = cpp.load
        try:
            vdir, _ = _first_build(L, cpp, cache, src, cutlass, name="old_ext", tag="old")
            _unpublish(vdir)
            old_baton = vdir / "lock"; old_baton.write_bytes(b"")
            (vdir / "build.ninja").write_bytes(b"old layout")
            old = time.time() - 5000; os.utime(old_baton, (old, old))
            seen = []
            base = _recording_load(written, loads, label="second")

            def peek(**kw):
                seen.append((Path(kw["build_directory"]) / "lock").exists())
                return base(**kw)
            cpp.load = peek
            t0 = time.time()
            with _env(R3GAN2_BUILD_STALE_LOCK_AFTER="1", R3GAN2_BUILD_TIMEOUT="60"):
                assert L.load_kernel_extension("old_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="old") == "module-second"
            assert time.time() - t0 < 30 and seen == [False]
            assert old_baton.exists() and abs(old_baton.stat().st_mtime - old) < 2, "the old baton is not ours to delete"
            assert (vdir / "build.ninja").read_bytes() == b"old layout"
            assert (vdir / ".build_gate_stamp").exists()
        finally:
            cpp.load = orig; os.environ.update(env0)


def test_stale_attempts_are_pruned_only_for_verified_dead_local_owners():
    """_prune_stale_attempts: an attempt goes only when its owner record names THIS host, that pid is dead, no local
    process holds a file open / works inside it, AND it is older than the retention grace.  Kept (and named): a
    fresh one of a dead owner, a foreign host's, a live local owner's, one without a record, one whose record
    names another token, the caller's own, the one named by the current lock, one with a process working inside
    (cwd) or holding a file open (fd).  Temp files: only this package's names, only of dead local pids, only past
    the grace.  Nothing else in the version directory is touched."""
    here = C.socket.gethostname()
    with tempfile.TemporaryDirectory() as d:
        vdir = Path(d); attempts = vdir / "attempts"
        old = time.time() - 5000
        dead = _dead_pid()

        def mk(token, *, owner=None, age=None, record_token=None):
            a = attempts / token; a.mkdir(parents=True)
            if owner is not None:
                host, pid = owner
                (a / C._ATTEMPT_OWNER_NAME).write_text(json.dumps({
                    "schema": C._ATTEMPT_OWNER_SCHEMA, "token": record_token or token, "attempt": f"attempts/{token}",
                    "hostname": host, "pid": pid, "started_at": None, "rank": 0}))
            (a / "lock").write_bytes(b""); (a / "k.o").write_bytes(b"o")
            if age is not None:
                for p in list(a.iterdir()) + [a]:
                    os.utime(p, (age, age))
            return a
        dead_old = mk("a" * 32, owner=(here, dead), age=old)
        dead_fresh = mk("b" * 32, owner=(here, dead))
        mine = mk("c" * 32, owner=(here, dead), age=old)
        locked = mk("d" * 32, owner=(here, dead), age=old)
        lock = C._build_lock_path(vdir)
        lock.write_text(json.dumps({"schema": C._BUILD_LOCK_SCHEMA, "token": "d" * 32, "pid": 1, "hostname": "x",
                                    "attempt": "attempts/" + "d" * 32}))
        busy = mk("e" * 32, owner=(here, dead), age=old)
        foreign = mk("f" * 32, owner=("elsewhere.example", dead), age=old)
        live = mk("1" * 32, owner=(here, os.getpid()), age=old)
        norecord = mk("2" * 32, age=old)
        mismatch = mk("3" * 32, owner=(here, dead), age=old, record_token="9" * 32)
        held = mk("4" * 32, owner=(here, dead), age=old)
        keep_file = vdir / "ext.so"; keep_file.write_bytes(b"bin"); os.utime(keep_file, (old, old))
        gen = vdir / "bind.cu"; gen.write_text("// gen"); os.utime(gen, (old, old))
        tmp_dead_old = vdir / f".ext.so.tmp.{dead}.deadbeef"; tmp_dead_old.write_bytes(b"t"); os.utime(tmp_dead_old, (old, old))
        tmp_live_old = vdir / f"bind.cu.tmp.{os.getpid()}.0123abcd"; tmp_live_old.write_bytes(b"t"); os.utime(tmp_live_old, (old, old))
        tmp_new = vdir / f"bind.cu.tmp.{dead}.0123abcd"; tmp_new.write_bytes(b"t")
        not_tmp = vdir / "notes.tmp.txt"; not_tmp.write_bytes(b"t"); os.utime(not_tmp, (old, old))
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=str(busy))
        holder = _holder(held / "held.o", cwd=vdir)
        try:
            time.sleep(0.3)
            summary = C._prune_stale_attempts(vdir, keep_token="c" * 32, older_than=1500)
        finally:
            child.kill(); child.wait(); holder.kill(); holder.wait()
        removed = {Path(r["path"]).name for r in summary["removed"]}
        assert removed == {"a" * 32, tmp_dead_old.name}, (summary, removed)
        assert not dead_old.exists() and not tmp_dead_old.exists()
        for p in (dead_fresh, mine, locked, busy, foreign, live, norecord, mismatch, held, keep_file, gen, tmp_live_old,
                  tmp_new, not_tmp):
            assert p.exists(), p
        assert (locked / "lock").exists() and (foreign / "lock").exists(), "another attempt's torch baton is never touched"
        kept = {Path(k["path"]).name: k["why"] for k in summary["kept"]}
        assert "c" * 32 not in kept
        assert "current orchestration lock" in kept["d" * 32], kept
        assert "diagnosis" in kept["b" * 32] and "verified dead" in kept["b" * 32], kept
        assert "unknown" in kept["e" * 32] and str(child.pid) in kept["e" * 32], kept
        assert "unknown" in kept["4" * 32] and str(holder.pid) in kept["4" * 32], kept
        assert "foreign" in kept["f" * 32] and "another host" in kept["f" * 32], kept
        assert "live" in kept["1" * 32] and str(os.getpid()) in kept["1" * 32], kept
        assert "no readable owner record" in kept["2" * 32], kept
        assert "another token" in kept["3" * 32], kept
        assert "alive" in kept[tmp_live_old.name], kept
        assert not summary["errors"], summary
        # age alone never removes: the same dead owner's attempt with a zero grace goes, a live owner's still stays
        # (the cwd / fd holders were killed above: their attempts are verified dead now)
        summary = C._prune_stale_attempts(vdir, keep_token=None, older_than=0)
        assert {Path(r["path"]).name for r in summary["removed"]} == {"b" * 32, "c" * 32, "e" * 32, "4" * 32, tmp_new.name}, summary
        assert live.exists() and foreign.exists() and norecord.exists() and mismatch.exists() and locked.exists()


def test_lock_owner_classification():
    """_classify_lock_owner: remote host -> foreign; unreadable metadata / pid -> unreadable; local live pid ->
    live (never taken over); local dead pid with nothing in its attempt -> verified (the ONLY takeover verdict);
    a reused pid (another start time) counts as dead; a dead pid with a process working in (cwd) or holding a
    file open in (fd) its attempt -> unknown."""
    with tempfile.TemporaryDirectory() as d:
        vdir = Path(d); here = C.socket.gethostname()
        v = C._classify_lock_owner(None, build_dir=vdir, age=100)
        assert v["verdict"] == "unreadable" and "unreadable" in v["reason"]
        v = C._classify_lock_owner({"hostname": "other", "pid": 1, "attempt": "attempts/x"}, build_dir=vdir, age=100)
        assert v["verdict"] == "foreign" and "another host" in v["reason"]
        v = C._classify_lock_owner({"hostname": here, "pid": os.getpid()}, build_dir=vdir, age=100)
        assert v["verdict"] == "live"
        mine = C._process_start_ticks(os.getpid())
        assert isinstance(mine, int)
        v = C._classify_lock_owner({"hostname": here, "pid": os.getpid(), "started_at": mine}, build_dir=vdir, age=100)
        assert v["verdict"] == "live"
        v = C._classify_lock_owner({"hostname": here, "pid": os.getpid(), "started_at": mine - 1}, build_dir=vdir, age=100)
        assert v["verdict"] == "verified" and v["evidence"]["owner_pid_alive"] is False, "a reused pid is a dead owner"
        v = C._classify_lock_owner({"hostname": here, "pid": "not-a-pid"}, build_dir=vdir, age=100)
        assert v["verdict"] == "unreadable"
        dead = _dead_pid()
        att = vdir / "attempts" / ("a" * 32); att.mkdir(parents=True)
        v = C._classify_lock_owner({"hostname": here, "pid": dead, "attempt": "attempts/" + "a" * 32}, build_dir=vdir, age=100)
        assert v["verdict"] == "verified" and v["evidence"]["scanned_directory"] == str(att), v
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=str(att))
        try:
            time.sleep(0.3)
            v = C._classify_lock_owner({"hostname": here, "pid": dead, "attempt": "attempts/" + "a" * 32}, build_dir=vdir, age=100)
            assert v["verdict"] == "unknown" and str(child.pid) in v["reason"], v
            assert any(w["pid"] == child.pid for w in v["evidence"]["live_writers"])
        finally:
            child.kill(); child.wait()
        holder = _holder(att / "x.o", cwd=vdir)
        try:
            time.sleep(0.3)
            v = C._classify_lock_owner({"hostname": here, "pid": dead, "attempt": "attempts/" + "a" * 32}, build_dir=vdir, age=100)
            assert v["verdict"] == "unknown" and str(holder.pid) in v["reason"], v
        finally:
            holder.kill(); holder.wait()
        time.sleep(0.2)
        v = C._classify_lock_owner({"hostname": here, "pid": dead, "attempt": "attempts/" + "a" * 32}, build_dir=vdir, age=100)
        assert v["verdict"] == "verified"
        # an attempt path outside the version directory is never followed
        v = C._classify_lock_owner({"hostname": here, "pid": dead, "attempt": "../../etc"}, build_dir=vdir, age=100)
        assert v["evidence"]["scanned_directory"] == str(vdir)


def test_publish_attempt_binary_never_replaces():
    """_publish_attempt_binary moves the attempt's binary to the final name (same inode: the builder keeps running
    the file it imported; nothing mapped is unlinked), reports a missing binary with path + errno, and NEVER
    replaces an entry under the final name (the existing bytes and inode stay; the attempt keeps its binary)."""
    with tempfile.TemporaryDirectory() as d:
        vdir = Path(d); att = vdir / "attempts" / ("a" * 32); att.mkdir(parents=True)
        try:
            A._publish_attempt_binary(att, vdir, "ext", "a" * 32)
        except A.KernelBuildFailure as e:
            assert "locate" in str(e) and str(att) in str(e) and isinstance(e.__cause__, OSError)
        else:
            raise AssertionError("a missing binary must be a KernelBuildFailure")
        built = att / ("ext" + _SUFFIX)
        built.write_bytes(b"bin"); os.chmod(built, 0o755)
        ino = built.stat().st_ino
        out = A._publish_attempt_binary(att, vdir, "ext", "a" * 32)
        assert out == vdir / ("ext" + _SUFFIX) and out.read_bytes() == b"bin" and (out.stat().st_mode & 0o111)
        assert out.stat().st_ino == ino, "publication moves the built inode (the builder keeps running it)"
        assert not built.exists()
        assert not [p for p in vdir.iterdir() if C._TEMP_FILE_RE.search(p.name)]
        # never replaced
        built.write_bytes(b"newer"); ino2 = built.stat().st_ino
        try:
            A._publish_attempt_binary(att, vdir, "ext", "a" * 32)
        except A._FinalBinaryExists as e:
            assert isinstance(e, A.KernelBuildFailure) and str(out) in str(e) and "never replaced" in str(e).lower()
        else:
            raise AssertionError("an existing final binary must never be replaced")
        assert out.read_bytes() == b"bin" and out.stat().st_ino == ino and built.read_bytes() == b"newer" and built.stat().st_ino == ino2
        assert not [p for p in vdir.iterdir() if C._TEMP_FILE_RE.search(p.name)]
        assert A._publication_state(vdir, "ext", "fp") == "binary-only"
        (vdir / ".build_gate_stamp").write_text("fp")
        assert A._publication_state(vdir, "ext", "fp") == "complete" and A._publication_state(vdir, "ext", "other") == "binary-only"
        out.unlink()
        assert A._publication_state(vdir, "ext", "fp") == "unpublished"
        assert A._remove_attempt_dir(att) is None and not att.exists() and A._remove_attempt_dir(att) is None


def test_loader_records_cuda_host_compiler_and_rekeys_on_its_version():
    """End to end through load_kernel_extension (compiler monkeypatched): the published .build_identity.json carries
    the probed CUDA host compiler next to the C++ one, and a new --version of either selects a new address."""
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache = tmp / "cache"; src = tmp / "k.cu"; src.write_text("// k\n")
        cutlass = tmp / "cutlass"; (cutlass / "include" / "cutlass").mkdir(parents=True); (cutlass / "include" / "cutlass" / "cutlass.h").write_text("")
        cxx = _fake_compiler(tmp / "cxx_fake", "cxx 1.0"); cuda = _fake_compiler(tmp / "cuda_fake", "cuda 1.0")
        seen = []; imports = []
        orig_load, orig_import = cpp.load, L._import_compiled_extension

        def ok_load(**kw):
            seen.append(kw)
            Path(kw["build_directory"], kw["name"] + _SUFFIX).write_bytes(b"placeholder")
            return "module-from-compiler"

        def fake_import(name, build_dir):             # a cached address is imported, never recompiled
            imports.append((name, str(build_dir)))
            return "module-from-cache"

        def load():
            return L.load_kernel_extension("fake_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="fake",
                                           extra_cuda_cflags=[f"-ccbin={cuda}", "--ptxas-options=-O2"])
        env0 = _pop_rank_env()
        try:
            cpp.load, L._import_compiled_extension = ok_load, fake_import
            with _env(CXX=str(cxx), CC=None, CUDAHOSTCXX=None):
                load()
                vdirs = [p for p in cache.iterdir() if p.is_dir()]
                assert len(vdirs) == 1 and len(seen) == 1
                assert f"-ccbin={cuda}" in seen[0]["extra_cuda_cflags"]                   # the flag reached the compiler
                ident = json.loads((vdirs[0] / ".build_identity.json").read_text())
                hc = ident["runtime_identity"]["host_compiler"]
                assert hc["cxx"]["executable"] == str(cxx) and "cxx 1.0" in hc["cxx"]["output"]
                assert hc["cuda_cxx"]["executable"] == str(cuda) and "cuda 1.0" in hc["cuda_cxx"]["output"]
                assert hc["cuda_cxx"]["source"] == "cuda_cflags"
                load(); assert len(seen) == 1 and len(imports) == 1                       # unchanged: cached
                _fake_compiler(cuda, "cuda 2.0"); load()
                assert len(seen) == 2 and len([p for p in cache.iterdir() if p.is_dir()]) == 2, "new CUDA host compiler version: new address"
                _fake_compiler(cxx, "cxx 2.0"); load()
                assert len(seen) == 3 and len([p for p in cache.iterdir() if p.is_dir()]) == 3, "new CXX version: new address"
                _fake_compiler(cuda, "cuda 1.0"); _fake_compiler(cxx, "cxx 1.0"); load()
                assert len(seen) == 3 and imports[-1][1] == str(vdirs[0]), "the original pair of versions must reuse the first address"
        finally:
            cpp.load, L._import_compiled_extension = orig_load, orig_import
            os.environ.update(env0)


# =============================================================================================== build gate (in-process)
def test_gate_single_process_build_then_cached_then_stale_stamp():
    with tempfile.TemporaryDirectory() as d:
        bd = Path(d); env0 = _pop_rank_env()
        try:
            role = C.build_gate("ext", bd, [], fingerprint="fp1", source_mtime_check=False)
            assert role == "build" and C._build_lock_path(bd).exists()
            _publish(bd, "ext", "fp1")
            assert C._release_build_lock(bd)
            assert C.build_gate("ext", bd, [], fingerprint="fp1", source_mtime_check=False) == "cached"
            assert not C._build_lock_path(bd).exists(), "a cached check must not leave a lock"
            # a different fingerprint (flags / toolchain) is stale even though the binary exists
            assert C.build_gate("ext", bd, [], fingerprint="fp2", source_mtime_check=False) == "build"
            assert not (bd / ".build_gate_stamp").exists(), "claiming must invalidate the old stamp"
            C._release_build_lock(bd)
            # a generated-source probe that reports drift forces a rebuild
            _publish(bd, "ext", "fp2")
            assert C.build_gate("ext", bd, [], fingerprint="fp2", content_probe=lambda: False, source_mtime_check=False) == "build"
            C._release_build_lock(bd)
        finally:
            os.environ.update(env0)


def test_gate_incomplete_publication_rebuilds():
    with tempfile.TemporaryDirectory() as d:
        bd = Path(d)
        (bd / f"ext{_SUFFIX}").write_bytes(b"placeholder")          # binary landed, stamp did not (crash in between)
        assert C.build_gate("ext", bd, [], fingerprint="fp", source_mtime_check=False) == "build"
        C._release_build_lock(bd)
        (bd / f"ext{_SUFFIX}").unlink(); (bd / ".build_gate_stamp").write_text("fp")   # stamp without binary
        assert C.build_gate("ext", bd, [], fingerprint="fp", source_mtime_check=False) == "build"
        C._release_build_lock(bd)


_WORKER = textwrap.dedent("""
    import json, os, sys, time
    from pathlib import Path
    from R3GAN2.kernels.build import coordination as C
    bd = Path(sys.argv[1]); mode = sys.argv[2]; fp = "fp"
    suffix = sys.argv[3]
    t0 = time.time()
    try:
        role = C.build_gate("ext", bd, [], fingerprint=fp, source_mtime_check=False)
        if role == "build":
            if mode == "publish":
                time.sleep(1.0)
                (bd / ("ext" + suffix)).write_bytes(b"x"); (bd / ".build_gate_stamp").write_text(fp)
                C._release_build_lock(bd)
            elif mode == "fail":
                C._publish_build_failure(bd, name="ext", fingerprint=fp, tag="ext", phase="compilation or extension import",
                                         exc=RuntimeError("nvcc exploded"))
                C._release_build_lock(bd)
            elif mode == "die":
                os._exit(9)          # no release, no manifest: the lock stays with a dead PID
        print(json.dumps({"role": role, "dt": time.time() - t0}))
    except Exception as e:
        print(json.dumps({"error": type(e).__name__, "msg": str(e)[:800], "dt": time.time() - t0}))
""")


def _spawn(bd, mode, rank, world, **env):
    return subprocess.Popen([sys.executable, "-c", _WORKER, str(bd), mode, _SUFFIX],
                            env=_clean_env(RANK=rank, WORLD_SIZE=world, R3GAN2_BUILD_TIMEOUT=60, **env),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _result(p):
    out, _ = p.communicate(timeout=120)
    line = [l for l in out.splitlines() if l.startswith("{")]
    assert line, f"worker printed no result:\n{out[-800:]}"
    return json.loads(line[-1])


def test_gate_elects_one_builder_among_launched_ranks():
    with tempfile.TemporaryDirectory() as d:
        bd = Path(d)
        procs = [_spawn(bd, "publish", r, 4) for r in range(4)]
        res = [_result(p) for p in procs]
        roles = [r.get("role") for r in res]
        assert roles[0] == "build", res
        assert roles[1:] == ["cached"] * 3, res
        assert not C._build_lock_path(bd).exists()


def test_gate_nonzero_rank_never_builds():
    with tempfile.TemporaryDirectory() as d:
        bd = Path(d)
        p = subprocess.Popen([sys.executable, "-c", _WORKER, str(bd), "publish", _SUFFIX],
                             env=_clean_env(RANK=1, WORLD_SIZE=2, R3GAN2_BUILD_TIMEOUT=3),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        r = _result(p)
        assert r.get("error") == "KernelBuildFailure" and "strict waiters" in r.get("msg", ""), r
        assert not (bd / f"ext{_SUFFIX}").exists()


def test_gate_failure_manifest_reaches_waiters():
    with tempfile.TemporaryDirectory() as d:
        bd = Path(d)
        r0 = _result(_spawn(bd, "fail", 0, 2))
        assert r0.get("role") == "build", r0
        manifest = json.loads((bd / C._BUILD_FAILURE_NAME).read_text())
        assert manifest["message"] == "nvcc exploded" and manifest["phase"] == "compilation or extension import"
        r1 = _result(_spawn(bd, "publish", 1, 2))
        assert r1.get("error") == "KernelBuildFailure" and "nvcc exploded" in r1.get("msg", ""), r1
        # the next lead claim clears the old verdict and builds again
        r0b = _result(_spawn(bd, "publish", 0, 1))
        assert r0b.get("role") == "build" and not (bd / C._BUILD_FAILURE_NAME).exists(), r0b


def test_gate_dead_builder_lock_is_taken_over_live_owner_is_not():
    with tempfile.TemporaryDirectory() as d:
        bd = Path(d)
        p = _spawn(bd, "die", 0, 1)                     # worker exits without releasing: lock with a dead PID
        p.communicate(timeout=120)
        assert p.returncode == 9, p.returncode
        lock = C._build_lock_path(bd)
        assert lock.exists(), "the dead builder must have left its lock behind"
        old = time.time() - 100
        os.utime(lock, (old, old))
        p = subprocess.Popen([sys.executable, "-c", _WORKER, str(bd), "publish", _SUFFIX],
                             env=_clean_env(RANK=0, WORLD_SIZE=1, R3GAN2_BUILD_TIMEOUT=30, R3GAN2_BUILD_STALE_LOCK_AFTER=1),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        r2 = _result(p)
        assert r2.get("role") == "build" and (bd / ".build_gate_stamp").exists(), r2
        assert C._read_recovery_records(bd)[-1]["verdict"] == "verified"
        # a live owner (this process) with an old heartbeat is NOT taken over: the lead gives up at the timeout instead
        lock.unlink(missing_ok=True); (bd / ".build_gate_stamp").unlink()
        assert C._try_acquire_build_lock(lock, 0)
        os.utime(lock, (old, old))
        try:
            p = subprocess.Popen([sys.executable, "-c", _WORKER, str(bd), "publish", _SUFFIX],
                                 env=_clean_env(RANK=0, WORLD_SIZE=1, R3GAN2_BUILD_TIMEOUT=3, R3GAN2_BUILD_STALE_LOCK_AFTER=1),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            r3 = _result(p)
            assert r3.get("error") == "KernelBuildFailure" and "gave up" in r3.get("msg", "") \
                and "single-host cache policy" in r3["msg"] and f"pid={os.getpid()}" in r3["msg"], r3
            assert lock.exists() and len(C._read_recovery_records(bd)) == 1
        finally:
            C._release_build_lock(bd)


def test_heartbeat_refreshes_owned_lock_only():
    with tempfile.TemporaryDirectory() as d:
        bd = Path(d); lock = C._build_lock_path(bd)
        assert C._try_acquire_build_lock(lock, 0)
        try:
            old = time.time() - 100
            os.utime(lock, (old, old))
            hb = C._BuildLockHeartbeat(bd, stale_lock_after=0.3).start()
            time.sleep(0.6)
            hb.stop()
            assert time.time() - lock.stat().st_mtime < 5, "heartbeat did not refresh the owned lock"
            # a replaced lock (another owner's token) is never touched
            meta = json.loads(lock.read_text()); meta["token"] = "someone-else"
            lock.write_text(json.dumps(meta)); os.utime(lock, (old, old))
            assert not C._touch_owned_build_lock(lock)
            assert abs(lock.stat().st_mtime - old) < 2
            assert not C._release_build_lock(bd), "must not unlink a lock owned by another token"
            assert lock.exists()
        finally:
            lock.unlink(missing_ok=True)
            C._OWNED_BUILD_LOCKS.pop(str(lock.resolve()), None)


def test_write_if_changed_keeps_mtime():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "gen.cu"
        assert write_if_changed(p, "a\n") is True
        m = p.stat().st_mtime_ns
        time.sleep(0.05)
        assert write_if_changed(p, "a\n") is False and p.stat().st_mtime_ns == m
        assert write_if_changed(p, "b\n") is True and p.read_text() == "b\n"


# =============================================================================================== the loader itself
def _loader_env():
    """The loader probes the toolchain and needs CUDA_HOME; skip where PyTorch has none."""
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception as e:      # noqa: BLE001
        _skip(f"torch.utils.cpp_extension unavailable: {e}")
    if not CUDA_HOME:
        _skip("no CUDA_HOME: the loader cannot compute a build identity here")


def test_loader_publishes_failure_then_success_then_reuses():
    _loader_env()
    import torch.utils.cpp_extension as cpp
    from R3GAN2.kernels.build import loader as L
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d); cache = tmp / "cache"; src = tmp / "k.cu"; src.write_text("// k\n")
        cutlass = tmp / "cutlass"; (cutlass / "include" / "cutlass").mkdir(parents=True); (cutlass / "include" / "cutlass" / "cutlass.h").write_text("")
        calls = {"load": 0, "import": 0}
        orig_load, orig_import = cpp.load, L._import_compiled_extension

        def failing_load(**kw):
            calls["load"] += 1
            raise RuntimeError("simulated nvcc failure")

        def ok_load(**kw):
            calls["load"] += 1
            Path(kw["build_directory"], kw["name"] + _SUFFIX).write_bytes(b"placeholder")
            return "module-from-compiler"

        def fake_import(name, build_dir):
            calls["import"] += 1
            return "module-from-cache"
        env0 = _pop_rank_env()
        try:
            cpp.load = failing_load
            try:
                L.load_kernel_extension("fake_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="fake")
            except RuntimeError as e:
                assert "simulated nvcc failure" in str(e)
            else:
                raise AssertionError("the compiler failure must propagate")
            vdirs = [p for p in cache.iterdir() if p.is_dir()]
            assert len(vdirs) == 1, vdirs
            vd = vdirs[0]
            manifest = json.loads((vd / C._BUILD_FAILURE_NAME).read_text())
            assert manifest["phase"] == "compilation or extension import" and "simulated nvcc failure" in manifest["message"]
            assert not C._build_lock_path(vd).exists(), "the lock must be released after a failure"
            assert not (vd / ".build_gate_stamp").exists()
            failed_attempt = vd / "attempts" / manifest["lock_token"]
            assert failed_attempt.is_dir() and C._read_attempt_owner(failed_attempt)["pid"] == os.getpid()
            # success: the failure manifest is cleared, identity + stamp published, module returned from the compiler;
            # the failed attempt of this (live) process is never pruned
            cpp.load = ok_load
            mod = L.load_kernel_extension("fake_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="fake")
            assert mod == "module-from-compiler" and calls["load"] == 2
            assert (vd / ".build_gate_stamp").exists() and not (vd / C._BUILD_FAILURE_NAME).exists()
            assert failed_attempt.is_dir()
            ident = json.loads((vd / ".build_identity.json").read_text())
            assert ident["module_name"].startswith("fake_ext_") and ident["content_key"] == vd.name
            # reuse: no compiler call, the published address is imported
            L._import_compiled_extension = fake_import
            mod2 = L.load_kernel_extension("fake_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="fake")
            assert mod2 == "module-from-cache" and calls["load"] == 2 and calls["import"] == 1
            # a source edit selects a new address (the old one is left intact)
            src.write_text("// k v2\n")
            L.load_kernel_extension("fake_ext", [src], arch="100a", build_dir=cache, cutlass_root=cutlass, tag="fake")
            assert calls["load"] == 3 and len([p for p in cache.iterdir() if p.is_dir()]) == 2
            assert (vd / ".build_gate_stamp").exists()
        finally:
            cpp.load, L._import_compiled_extension = orig_load, orig_import
            os.environ.update(env0)


if __name__ == "__main__":
    fails = 0; ran = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"[{name}]", flush=True)
            try:
                fn(); ran += 1; print("    PASS")
            except _Skipped:
                pass
            except Exception as ex:      # noqa: BLE001
                import traceback; traceback.print_exc()
                fails += 1; ran += 1; print(f"    FAIL: {type(ex).__name__}: {ex}")
    print(f"pytest_build_cache: {ran} tests, {fails} failed:", "FAIL" if fails else "PASS", flush=True)
    out = os.environ.get("R3GAN2_GATE_RESULTS_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        json.dump(dict(battery="pytest_build_cache", executed=ran, failed=fails, skipped=0, declined=0, routes={}),
                  open(os.path.join(out, "pytest_build_cache.json"), "w"))
    sys.exit(1 if fails else 0)
