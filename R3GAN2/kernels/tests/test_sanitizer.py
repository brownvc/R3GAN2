#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""CUDA memory / synchronization safety: tests/sanitizer_probe.py under NVIDIA Compute Sanitizer (the
retained kernels of the B200 workload only).

    python R3GAN2/kernels/tests/test_sanitizer.py [--tools memcheck,racecheck,initcheck,synccheck] [--timeout S]

Numerical comparisons and NaN-poisoned outputs cannot see an out-of-bounds read that happens to land on valid
memory, a shared-memory race that resolves benignly on today's schedule, or a barrier misuse; the sanitizer tools
can.  One gate per tool: the probe must exit 0 under the tool AND the tool must report zero errors (memcheck:
invalid global/shared/local accesses, API error reporting off -- see below; racecheck: shared-memory hazards;
initcheck: reads of uninitialized device memory; synccheck: invalid __syncthreads / barrier use).
initcheck runs with PyTorch's caching allocator OFF (PYTORCH_NO_CUDA_MEMORY_CACHING=1: every tensor is its own
cudaMalloc, so "initialized" is tracked per real allocation instead of per recycled pool block) and with the probe's
output read-back disabled (--no-consume): outputs written by TMA-store epilogues (the CUTLASS GEMMs, the sm100
grouped conv) are invisible to initcheck, so reading them back reports millions of the tool's blind spots and
nothing about the kernels; what remains under this configuration is exactly a kernel reading device memory nothing
ever wrote (a halo / padding / workspace defect).  Missing compute-sanitizer is a SKIP (the release gate refuses
skips unless told otherwise; the B200 nodes carry it).  Each tool runs the probe once PER OP (seven short processes:
gconv, wgrad, gemm, normweight, dbds, resample, blockops): the tools keep host-side shadow state per instrumented
kernel, and one process over every kernel exceeded a 64 GB job memory limit under racecheck (OOM-killed with
"0 hazards"); per-op processes bound that and attribute a report to its op, and racecheck additionally runs the
GEMM op once PER CONFIGURATION (the five forward configurations of gemm_forward_configs.cu and the two dx tiles;
its shadow state per instrumented kernel is the largest).  TOOL_LIMITS documents a tool's known limitation per
(tool, compute capability) as configurations the probe excludes under that tool; the battery VERIFIES every listed
limitation is still real (the tool must still report on the excluded configurations alone) so a stale exclusion
cannot hide a regression.  It is empty for the B200.
Exit 0 iff every gate passes (structured result through tests/_gates.py).
"""
import os, re, shutil, subprocess, sys, time
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, _HERE)
from _gates import Gates

TOOLS = ("memcheck", "racecheck", "initcheck", "synccheck")
OPS = ("gconv", "wgrad", "gemm", "normweight", "dbds", "resample", "blockops")

# Documented tool limitations, per (tool, compute capability): configs (name prefixes) the probe skips under that
# tool, with the reason.  The battery VERIFIES each entry is still real (the tool must still report on one excluded
# config) so a stale exclusion cannot silently hide a regression, and reports the exclusion in its results.
# Empty for the training deployment (cc 10.0, 2026-09-18): every retained kernel is clean under every tool.
TOOL_LIMITS = {}


def find_sanitizer():
    p = shutil.which("compute-sanitizer")
    if p:
        return p
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and os.path.isfile(os.path.join(root, "bin", "compute-sanitizer")):
            return os.path.join(root, "bin", "compute-sanitizer")
    nvcc = shutil.which("nvcc")
    if nvcc and os.path.isfile(os.path.join(os.path.dirname(nvcc), "compute-sanitizer")):
        return os.path.join(os.path.dirname(nvcc), "compute-sanitizer")
    try:
        from torch.utils.cpp_extension import CUDA_HOME
        if CUDA_HOME and os.path.isfile(os.path.join(CUDA_HOME, "bin", "compute-sanitizer")):
            return os.path.join(CUDA_HOME, "bin", "compute-sanitizer")
    except Exception:       # noqa: BLE001
        pass
    return None


def summary_errors(out: str):
    """The tool's own error count: memcheck / initcheck / synccheck print "ERROR SUMMARY: N error(s)", racecheck
    prints "RACECHECK SUMMARY: H hazards displayed (E errors, W warnings)" (errors = hazards classified as errors)."""
    m = re.search(r"^========= ERROR SUMMARY: (\d+) error", out, re.M)
    if m:
        return int(m.group(1))
    m = re.search(r"^========= RACECHECK SUMMARY: (\d+) hazards? displayed \((\d+) errors?, (\d+) warnings?\)", out, re.M)
    if m:
        return int(m.group(2))
    return None


def main(argv):
    tools = list(TOOLS)
    if "--tools" in argv:
        tools = argv[argv.index("--tools") + 1].split(",")
    timeout = float(argv[argv.index("--timeout") + 1]) if "--timeout" in argv else 2400.0
    G = Gates("test_sanitizer", tag="SAN", verbose=True)
    san = find_sanitizer()
    if san is None:
        G.skip("compute-sanitizer", "binary not found (PATH, CUDA_HOME, nvcc dir)")
        return G.finish()
    env = dict(os.environ); env["PYTHONPATH"] = ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("TORCHDYNAMO_DISABLE", "1")
    # the probe must pass on its own first, or a sanitizer verdict means nothing
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(_HERE, "sanitizer_probe.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    G.gate("probe runs clean without a tool", p.returncode == 0, f"rc {p.returncode} in {time.time() - t0:.0f}s " + ("" if p.returncode == 0 else p.stdout[-600:]))
    if p.returncode != 0:
        return G.finish()
    G.route("sanitizer", san)
    G.route("target_processes", "application-only")
    import torch
    cc = tuple(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
    lc = subprocess.run([sys.executable, os.path.join(_HERE, "sanitizer_probe.py"), "--ops", "gemm", "--list-configs"], env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    m = re.search(r"^\[probe\] configs: (.*)$", lc.stdout, re.M)
    gemm_cfgs = m.group(1).split() if m and m.group(1).strip() else []
    G.route("gemm_configs", gemm_cfgs)
    for tool in tools:
        excluded, why = TOOL_LIMITS.get((tool, cc), ([], ""))
        # Every GPU launch is inside sanitizer_probe.py itself. Its build-identity queries spawn only host
        # git/compiler processes. CUDA 12.9's default all-process tracker can segfault while following those
        # subprocesses and leave orphaned probes. Track the complete GPU application without tracking host
        # metadata children; retain every operation, configuration, error check and tool below.
        cmd = [san, "--target-processes", "application-only", "--tool", tool,
               "--error-exitcode", "9", "--print-limit", "20"]
        if tool == "memcheck":
            # Memory-access checking only.  CUDA API error reporting is off: with lazy module loading (the default
            # for a PyTorch process) the runtime's internal cuKernelGetFunction probes return INVALID_HANDLE while a
            # module is being loaded, which memcheck reports as "Program hit CUDA_ERROR_INVALID_HANDLE" although the
            # program never sees an error (a real launch failure surfaces as a launcher return code -> binding
            # exception, and the probe must exit 0 under the tool); CUDA_MODULE_LOADING=EAGER makes the sanitizer
            # itself segfault on the size of PyTorch's kernel set.
            cmd += ["--check-device-heap", "yes", "--report-api-errors", "no"]
        cmd += [sys.executable, os.path.join(_HERE, "sanitizer_probe.py")]
        tool_env = dict(env)
        if tool == "initcheck":
            cmd.append("--no-consume")
            tool_env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
        if excluded:
            # the limitation must still be real: the tool has to report on the excluded configs alone
            probe_cmd = cmd[:cmd.index(sys.executable)] + [sys.executable, os.path.join(_HERE, "sanitizer_probe.py"), "--ops", "gemm",
                                                          "--only-configs", ",".join(excluded)]
            try:
                q = subprocess.run(probe_cmd, env=tool_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
                n_q = summary_errors(q.stdout)
                still = q.returncode != 0 or (n_q or 0) > 0
            except subprocess.TimeoutExpired:
                still = True; n_q = None
            G.gate(f"{tool} documented limitation still observable ({','.join(excluded)})", still,
                   f"rc {q.returncode if still and n_q is not None else 'n/a'}, {n_q} errors on the excluded configs alone")
            G.decline(f"{tool} configs {excluded}", why)
            G.route(f"{tool}_excluded", dict(configs=excluded, reason=why))
            cmd += ["--exclude-configs", ",".join(excluded)]
        t0 = time.time()
        per_op, bad, detail = {}, False, []
        def run_unit(label, extra):
            try:
                p = subprocess.run(cmd + extra, env=tool_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                detail.append(f"{label}: timed out after {timeout:.0f}s"); return dict(rc="timeout", errors=None), True
            n_err = summary_errors(p.stdout)
            failed = p.returncode != 0 or n_err != 0
            if failed:
                errors = [l for l in p.stdout.splitlines() if l.startswith("=========") and ("Error" in l or "Hazard" in l or "Uninitialized" in l or "Barrier" in l or "terminate" in l)]
                detail.append(f"{label}: rc {p.returncode}, {n_err if n_err is not None else 'no'} errors reported\n" + "\n".join(errors[:8]) + "\n" + p.stdout[-800:])
            return dict(rc=p.returncode, errors=n_err), failed
        for op in OPS:                                  # one process per op: bounded host memory, attributable reports
            units = [(op, ["--ops", op])]
            if tool == "racecheck" and op == "gemm" and gemm_cfgs:      # racecheck: one process per GEMM configuration / dx tile
                units = [(f"gemm/{c}", ["--ops", "gemm", "--only-configs", c]) for c in gemm_cfgs if not any(c.startswith(x) for x in excluded)]
            results = {}
            for label, extra in units:
                r, failed = run_unit(label, extra); results[label] = r; bad |= failed
            if len(units) == 1:
                per_op[op] = results[op]
            else:
                errs = [r["errors"] for r in results.values()]
                per_op[op] = dict(rc=0 if all(r["rc"] == 0 for r in results.values()) else "mixed",
                                  errors=None if any(e is None for e in errs) else sum(errs), per_config=results)
        secs = time.time() - t0
        summary = " ".join(f"{op}={v['errors'] if v['errors'] is not None else v['rc']}" for op, v in per_op.items())
        G.gate(f"{tool}", not bad, f"{secs:.0f}s; per op: {summary}" + ("" if not bad else "\n" + "\n".join(detail)))
        G.route(tool, dict(per_op=per_op, seconds=round(secs)))
    return G.finish()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
