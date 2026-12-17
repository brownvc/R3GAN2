# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Content-address and runtime/toolchain ABI identity."""
from __future__ import annotations

import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


_CONTENT_KEY_SCHEMA = 2


_RUNTIME_IDENTITY_SCHEMA = 2      # 2: host_compiler.cuda_cxx = the probed CUDA host compiler


_VERSION_COMMAND_TIMEOUT = 10.0


def _normalized_path(path) -> str:
    """Stable absolute spelling for build-identity inputs."""
    return str(Path(path).expanduser().resolve(strict=False))


def _capture_command(argv, *, cwd=None, timeout=_VERSION_COMMAND_TIMEOUT):
    """Run a small identity probe and return deterministic diagnostics.

    Toolchain probes must never make kernel loading fail merely because a
    version executable is absent or unusually configured. The returned error
    state is itself part of the cache identity, so a later environment where
    the probe succeeds naturally selects a different address.
    """
    argv = [str(part) for part in argv]
    import hashlib

    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError:
        return {"argv": argv, "status": "missing"}
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or b""
        if isinstance(output, str):
            output = output.encode("utf-8", errors="replace")
        return {
            "argv": argv,
            "status": "timeout",
            "output": output.decode("utf-8", errors="replace").strip(),
            "output_sha256": hashlib.sha256(output).hexdigest(),
        }
    except OSError as exc:
        return {
            "argv": argv,
            "status": "error",
            "errno": getattr(exc, "errno", None),
            "message": str(exc),
        }

    output = completed.stdout
    return {
        "argv": argv,
        "status": "ok" if completed.returncode == 0 else "nonzero",
        "returncode": completed.returncode,
        "output": output.decode("utf-8", errors="replace").strip(),
        "output_sha256": hashlib.sha256(output).hexdigest(),
    }


def _tool_version_identity(command, *, version_args=("--version",)):
    """Return the selected executable plus its reported version identity."""
    if not command:
        return {"status": "unspecified"}
    if isinstance(command, (tuple, list)):
        parts = [str(part) for part in command]
    else:
        try:
            parts = shlex.split(str(command))
        except ValueError as exc:
            return {
                "command": str(command),
                "status": "parse-error",
                "message": str(exc),
            }
    if not parts:
        return {"command": str(command), "status": "empty"}

    executable = parts[0]
    resolved = shutil.which(executable)
    if resolved is None and Path(executable).is_file():
        resolved = _normalized_path(executable)
    argv = [resolved or executable, *parts[1:], *version_args]
    identity = _capture_command(argv)
    identity.update({
        "command": str(command),
        "executable": resolved or executable,
    })
    return identity


def _python_abi_identity():
    """Python ABI fields that determine extension filename/loadability."""
    return {
        "implementation": platform.python_implementation(),
        "version": list(sys.version_info[:3]),
        "cache_tag": getattr(sys.implementation, "cache_tag", None),
        "abiflags": getattr(sys, "abiflags", ""),
        "soabi": sysconfig.get_config_var("SOABI"),
        "ext_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
        "platform": sysconfig.get_platform(),
    }


def _torch_abi_identity():
    """PyTorch binary/pybind/C++ ABI identity used by JIT extensions."""
    import torch

    torch_c = getattr(torch, "_C", None)
    version_module = getattr(torch, "version", None)
    config = getattr(torch, "__config__", None)
    try:
        config_text = config.show() if config is not None else None
    except Exception as exc:
        config_text = f"unavailable:{type(exc).__name__}:{exc}"
    if config_text:
        # torch.__config__.show() lists the CUDA runtime / NVCC flags / cuDNN / Magma lines only when a CUDA runtime is
        # present at import; the wheel is the same either way.  Drop them so a GPU-less prebuild (kernels/prebuild.py)
        # and the training process on the GPU node compute the same content key (git_version + cuda above pin the wheel).
        config_text = "\n".join(line for line in config_text.splitlines()
                                 if not line.strip().startswith(("- CUDA Runtime", "- NVCC architecture flags",
                                                                 "- CuDNN", "- Magma")))
    return {
        "version": str(getattr(torch, "__version__", "unknown")),
        "git_version": getattr(version_module, "git_version", None),
        "cuda": getattr(version_module, "cuda", None),
        "hip": getattr(version_module, "hip", None),
        "debug": getattr(version_module, "debug", None),
        "cxx11_abi": getattr(torch_c, "_GLIBCXX_USE_CXX11_ABI", None),
        "pybind11_compiler_type": getattr(
            torch_c, "_PYBIND11_COMPILER_TYPE", None),
        "pybind11_stdlib": getattr(torch_c, "_PYBIND11_STDLIB", None),
        "pybind11_build_abi": getattr(torch_c, "_PYBIND11_BUILD_ABI", None),
        "build_config": config_text,
    }


_CCBIN_FLAGS = ("-ccbin", "--compiler-bindir")


def _cuda_host_compiler_selection(cuda_cflags=()):
    """(source, spec) of the host compiler nvcc runs for the .cu translation units -- a DIFFERENT compiler from the
    one PyTorch uses for the .cpp units whenever the flags pin one (the sm100 lanes pass ``-ccbin=/usr/bin/g++``
    while CXX / PATH inside the conda env name ``x86_64-conda-linux-gnu-c++``).  Resolution, in nvcc's order:
      1. an explicit ``-ccbin`` / ``--compiler-bindir`` in the CUDA flags (``-ccbin=X``, ``-ccbin X``,
         ``--compiler-bindir=X``, ``--compiler-bindir X``; the last one is what nvcc sees)     -> "cuda_cflags"
      2. else ``$CC``: torch.utils.cpp_extension appends ``-ccbin $CC`` when the flags carry none  -> "CC"
      3. else ``$CUDAHOSTCXX`` (the CMake convention, kept for parity with the recorded env)      -> "CUDAHOSTCXX"
      4. else nvcc's own default: the ``gcc`` it finds on PATH (``nvcc -dryrun`` on Linux runs ``gcc -x c++``
         for the host passes), then g++ / c++ as fallbacks                                         -> "nvcc-default"
    ``spec`` is a path (file or directory: nvcc accepts the compiler's directory) or a bare executable name;
    (None, None) when nothing resolves (recorded as such: the identity still hashes deterministically)."""
    flags = [str(f) for f in cuda_cflags]
    spec = None
    i = 0
    while i < len(flags):
        f = flags[i]
        for opt in _CCBIN_FLAGS:
            if f == opt and i + 1 < len(flags):
                spec = flags[i + 1]; i += 1
                break
            if f.startswith(opt + "="):
                spec = f[len(opt) + 1:]
                break
        i += 1
    if spec:
        return "cuda_cflags", spec
    for source, var in (("CC", "CC"), ("CUDAHOSTCXX", "CUDAHOSTCXX")):
        v = os.environ.get(var)
        if v:
            return source, v
    for name in ("gcc", "g++", "c++"):
        if shutil.which(name):
            return "nvcc-default", name
    return None, None


def _cuda_host_compiler_identity(cuda_cflags=()):
    """Version identity of the CUDA host compiler (_cuda_host_compiler_selection), probed like the C++ one so that
    replacing the binary behind an unchanged ``-ccbin`` flag selects a new content key."""
    source, spec = _cuda_host_compiler_selection(cuda_cflags)
    identity = {"source": source, "spec": spec}
    if spec is None:
        identity["status"] = "unresolved"
        return identity
    probe = spec
    if Path(spec).is_dir():                       # -ccbin <dir>: nvcc runs its default compiler name from there
        for name in ("gcc", "g++", "c++"):
            candidate = Path(spec) / name
            if candidate.is_file():
                probe = str(candidate)
                break
    identity.update(_tool_version_identity(probe))
    return identity


def _host_compiler_identity(cuda_cflags=()):
    """Identify the C++ compiler PyTorch will use for the host translation, AND (``cuda_cxx``) the host compiler
    nvcc will use for the CUDA translation units, which the flags may pin to a different executable."""
    selected = os.environ.get("CXX")
    if not selected:
        try:
            from torch.utils.cpp_extension import get_cxx_compiler
            selected = get_cxx_compiler()
        except Exception:
            selected = "c++"
    return {
        "cxx": _tool_version_identity(selected),
        "cuda_cxx": _cuda_host_compiler_identity(cuda_cflags),
        "cc_env": os.environ.get("CC"),
        "cxx_env": os.environ.get("CXX"),
        "cuda_host_cxx_env": os.environ.get("CUDAHOSTCXX"),
    }


def _cuda_toolchain_identity(cuda_home):
    """Identify the CUDA toolkit and NVCC actually selected for compilation."""
    home = Path(cuda_home).expanduser() if cuda_home else None
    pytorch_nvcc = os.environ.get("PYTORCH_NVCC")
    nvcc = home / "bin" / "nvcc" if home is not None else None
    if pytorch_nvcc:
        selected_nvcc = pytorch_nvcc
    elif nvcc is None or not nvcc.is_file():
        selected_nvcc = shutil.which("nvcc") or "nvcc"
    else:
        selected_nvcc = str(nvcc)

    version_file = None
    if home is not None:
        for candidate in (home / "version.json", home / "version.txt"):
            try:
                version_file = {
                    "path": _normalized_path(candidate),
                    "content": candidate.read_text(errors="replace"),
                }
                break
            except OSError:
                continue
    return {
        "cuda_home": _normalized_path(home) if home is not None else None,
        "nvcc": _tool_version_identity(selected_nvcc),
        "version_file": version_file,
        "pytorch_nvcc_env": pytorch_nvcc,
        "torch_cuda_arch_list_env": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        # These flags may be injected outside the explicit loader arguments.
        "nvcc_prepend_flags": os.environ.get("NVCC_PREPEND_FLAGS"),
        "nvcc_append_flags": os.environ.get("NVCC_APPEND_FLAGS"),
    }


def _hash_tree(paths, *, root: Path):
    """Hash files/symlinks below *paths* in stable relative-path order."""
    import hashlib

    digest = hashlib.sha256()
    found = False
    files = []
    for path in paths:
        if not path.exists():
            continue
        if path.is_file() or path.is_symlink():
            files.append(path)
        else:
            files.extend(candidate for candidate in path.rglob("*")
                         if candidate.is_file() or candidate.is_symlink())
    for path in sorted(files, key=lambda value: value.as_posix()):
        found = True
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = _normalized_path(path)
        digest.update(relative.encode())
        digest.update(b"\0")
        try:
            if path.is_symlink():
                digest.update(b"symlink\0")
                digest.update(os.readlink(path).encode())
            else:
                digest.update(b"file\0")
                digest.update(path.read_bytes())
        except OSError as exc:
            digest.update(
                f"error:{getattr(exc, 'errno', None)}:{exc}".encode())
        digest.update(b"\0")
    return {"sha256": digest.hexdigest(), "files_found": found,
            "file_count": len(files)}


def _cutlass_identity(cutlass_root):
    """Return CUTLASS revision plus dirty/untracked relevant header state.

    A clean Git checkout is identified by HEAD. Staged/unstaged diffs and
    untracked files under the include trees are hashed as well. Non-Git
    checkouts fall back to a deterministic recursive content hash.
    """
    import hashlib

    root = Path(cutlass_root).expanduser().resolve(strict=False)
    relevant = [root / "include", root / "tools" / "util" / "include"]
    if not root.exists():
        return {"root": str(root), "status": "missing"}

    head = _capture_command(["git", "-C", str(root), "rev-parse", "HEAD"])
    if head.get("status") == "ok":
        diff = _capture_command([
            "git", "-C", str(root), "diff", "--binary", "--no-ext-diff",
            "HEAD", "--", "include", "tools/util/include",
        ])
        untracked = _capture_command([
            "git", "-C", str(root), "ls-files", "--others",
            "--exclude-standard", "-z", "--", "include",
            "tools/util/include",
        ])
        submodules = _capture_command([
            "git", "-C", str(root), "submodule", "status", "--recursive",
        ])
        state = hashlib.sha256()
        state.update((diff.get("output_sha256") or "").encode())
        state.update(b"\0")
        untracked_paths = [
            value for value in (untracked.get("output") or "").split("\0")
            if value
        ]
        for relative in sorted(untracked_paths):
            path = root / relative
            state.update(relative.encode())
            state.update(b"\0")
            try:
                if path.is_symlink():
                    state.update(b"symlink\0")
                    state.update(os.readlink(path).encode())
                else:
                    state.update(b"file\0")
                    state.update(path.read_bytes())
            except OSError as exc:
                state.update(
                    f"error:{getattr(exc, 'errno', None)}:{exc}".encode())
            state.update(b"\0")
        state.update((submodules.get("output") or "").encode())
        return {
            "root": str(root),
            "status": "git",
            "head": head.get("output"),
            "relevant_state_sha256": state.hexdigest(),
            "diff_status": diff.get("status"),
            "untracked_status": untracked.get("status"),
            "untracked_count": len(untracked_paths),
            "submodule_status": submodules.get("status"),
        }

    return {
        "root": str(root),
        "status": "content-hash",
        "content": _hash_tree(relevant, root=root),
        "git_probe_status": head.get("status"),
    }


def _runtime_build_identity(*, cutlass_root, cuda_home, cuda_cflags=()):
    """All runtime/toolchain inputs that can change extension compatibility.  ``cuda_cflags`` (the full nvcc flag
    list of the recipe) decides which CUDA host compiler is probed."""
    return {
        "schema": _RUNTIME_IDENTITY_SCHEMA,
        "python": _python_abi_identity(),
        "torch": _torch_abi_identity(),
        "host_compiler": _host_compiler_identity(cuda_cflags),
        "cuda_toolchain": _cuda_toolchain_identity(cuda_home),
        "cutlass": _cutlass_identity(cutlass_root),
    }


def _content_address_key(*, name: str, arch: str, cutlass_root: str,
                         cuda_home, cflags, cuda_cflags, ldflags, includes,
                         sources, gate_headers, generated,
                         runtime_identity=None) -> str:
    """Hash the full logical recipe, source contents, and runtime ABI."""
    import hashlib

    generated_by_path = {
        _normalized_path(path): content.encode("utf-8")
        for path, content in generated.items()
    }
    recipe = {
        "schema": _CONTENT_KEY_SCHEMA,
        "name": name,
        "arch": arch,
        "cutlass_root": _normalized_path(cutlass_root),
        "cuda_home": _normalized_path(cuda_home) if cuda_home else None,
        "cflags": list(cflags),
        "cuda_cflags": list(cuda_cflags),
        "ldflags": list(ldflags),
        "includes": [_normalized_path(path) for path in includes],
        # Link/source order is significant and must not be sorted.
        "sources": [_normalized_path(path) for path in sources],
        "gate_headers": [_normalized_path(path) for path in gate_headers],
        "runtime_identity": runtime_identity or {},
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode())

    def add_file(kind: str, path) -> None:
        normalized = _normalized_path(path)
        digest.update(b"\0")
        digest.update(kind.encode())
        digest.update(b"\0")
        digest.update(normalized.encode())
        digest.update(b"\0")
        if normalized in generated_by_path:
            digest.update(b"generated\0")
            digest.update(generated_by_path[normalized])
            return
        try:
            digest.update(b"file\0")
            digest.update(Path(path).read_bytes())
        except OSError as exc:
            # Preserve deterministic identity so the elected builder reports
            # the normal compiler/file error instead of failing in hashing.
            digest.update(f"missing:{getattr(exc, 'errno', None)}".encode())

    for source in sources:
        add_file("source", source)
    for header in gate_headers:
        add_file("header", header)
    # Include generated entries even when a generator output was not listed as
    # a compile unit, so template changes always select a new cache address.
    source_paths = {_normalized_path(path) for path in sources}
    for path in sorted(generated, key=_normalized_path):
        if _normalized_path(path) not in source_paths:
            add_file("generated", path)
    return digest.hexdigest()


def _versioned_extension_name(name: str, content_key: str) -> str:
    if not name.isidentifier():
        raise ValueError(
            f"kernel extension name {name!r} must be a valid Python identifier")
    return f"{name}_{content_key[:20]}"


def _relocate_generated_sources(sources, generated, *, cache_root: Path,
                                version_dir: Path):
    """Keep generated compile units inside their immutable version directory.

    Existing callers place generated bindings directly under the requested
    build directory. Preserve their relative path, but move them beneath the
    selected content address and rewrite the corresponding source argument.
    Generated paths outside the cache root are left alone for compatibility.
    """
    root = cache_root.resolve(strict=False)
    replacements = {}
    relocated = {}
    for path, content in generated.items():
        original = Path(path)
        normalized = original.resolve(strict=False)
        try:
            relative = normalized.relative_to(root)
        except ValueError:
            target = original
        else:
            target = version_dir / relative
            replacements[str(normalized)] = str(target)
        relocated[target] = content

    rewritten = [
        replacements.get(_normalized_path(path), str(path))
        for path in sources
    ]
    return rewritten, relocated
