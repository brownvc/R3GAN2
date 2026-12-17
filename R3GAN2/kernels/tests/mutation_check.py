#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Mutation testing: prove the batteries FAIL when representative defects are injected -- and that the harness's own
comparison / reporting logic fails when IT is broken.

    python tests/mutation_check.py [--only m1,m3] [--harness-only] [--list] [--verify-clean]

Each mutation is applied IN PLACE to the live kernels tree (exact one-occurrence string replacement), the targeted
batteries run in fresh subprocesses (kernel-source mutations rebuild only that extension, into a new content-keyed
cache directory that is deleted afterwards), and the file is restored and sha-verified in a finally block.

Detection contract: a mutation counts as DETECTED only when a targeted battery fails through an
INTENDED assertion (a gate FAIL line / a failed test) or a confirmed kernel fault (a CUDA runtime error), never
through a build, import or missing-dependency failure -- those are reported as "infrastructure" and fail the run.
Before any mutation is applied, every targeted battery must PASS on the unmodified tree (a failing baseline makes a
"detection" meaningless).  Mutants documented as EQUIVALENT (the generic normweight path is bitwise the fast path,
so moving the fast/generic boundary is unobservable) must SURVIVE -- that is asserted too.
The h* mutations break the comparison / reporting code itself (NaN acceptance, missing-output acceptance,
unexpected-raise acceptance, zero-check acceptance); tests/pytest_harness.py must notice every one of them.
--harness-only runs just those (seconds; the release gate's quick mode).  --verify-clean checks that no mutation
is currently applied (run it first if a previous run was interrupted).  Exit 0 iff every mutation behaved as expected.
"""
import hashlib, os, re, shutil, subprocess, sys, time
_HERE = os.path.dirname(os.path.abspath(__file__))
_K = os.path.abspath(os.path.join(_HERE, ".."))
_ROOT = os.path.abspath(os.path.join(_K, "..", ".."))
sys.path.insert(0, _ROOT)

MUTATIONS = [
    dict(name="m1_normweight_fast_tail", file="ops/normweight/normweight_kernel.cu", ext="normweight_sm100",
         old="    if (k < K) { xr[i] = x[k]; nk = i + 1; } else xr[i] = 0.f;",
         new="    if (k < K - 1) { xr[i] = x[k]; nk = i + 1; } else xr[i] = 0.f;",
         tests=[("test_normweight_boundary.py", ["--quick"])], expect="detected",
         why="the register-resident (K <= 2048) forward drops the last element of every row"),
    dict(name="m2_normweight_generic_tail", file="ops/normweight/normweight_kernel.cu", ext="normweight_sm100",
         old=["    for (int k = threadIdx.x; k < K; k += NT) o[k] = __float2bfloat16((x[k] - mean) * f);",
              "    for (int k = threadIdx.x; k < K; k += NT) o[k] = (x[k] - mean) * f;"],
         new=["    for (int k = threadIdx.x; k < K - 256; k += NT) o[k] = __float2bfloat16((x[k] - mean) * f);",
              "    for (int k = threadIdx.x; k < K - 256; k += NT) o[k] = (x[k] - mean) * f;"],
         tests=[("test_normweight_boundary.py", ["--quick"])], expect="detected",
         why="the generic (K > 2048) forward leaves the last 256 elements of every row unwritten (the W3 rows of the workload)"),
    dict(name="m0_normweight_boundary_shift", file="ops/normweight/normweight_kernel.cu", ext="normweight_sm100",
         old=["  const bool use_fast = fast && !backward && max_k <= NW_KMAX;", "  const bool use_fast = fast && !backward && d.K <= NW_KMAX;"],
         new=["  const bool use_fast = fast && !backward && max_k < NW_KMAX;", "  const bool use_fast = fast && !backward && d.K < NW_KMAX;"],
         tests=[("test_normweight_boundary.py", ["--quick"])], expect="equivalent",
         why="K == 2048 takes the generic path instead of the fast one; the two are bitwise-identical by design"),
    dict(name="m3_wgrad_drop_remainder", file="sm100/grouped_wgrad_kernel.cu", ext="wgrad_sm100a",
         old="  long jmax = (items_per_slab - it0 + peers - 1) / peers;",
         new="  long jmax = (items_per_slab - it0) / peers; // MUTANT: drop each peer's remainder tile",
         tests=[("test_gconv_sm100.py", [])], expect="detected", arch=(10, 0),
         why="dense dW peers drop remainder tiles from the split-K reduction (sm100 wgrad kernel)"),
    dict(name="m4_gemm_wrong_slope", file="sm100/gemm_forward_kernel.cuh", ext="gemm_forward_sm100",
         old="  const float slope = leaky_slope ? static_cast<float>(*leaky_slope) : 0.f;",
         new="  const float slope = leaky_slope ? static_cast<float>(*leaky_slope) * 0.5f : 0.f;",
         tests=[("test_gemm_3x.py", ["--quick"])], expect="detected", arch=(10, 0),
         why="every forward GEMM configuration applies the wrong LeakyReLU slope in its epilogue (sm100 GEMM)"),
    dict(name="m5_cache_no_tree_invalidation", file="tensor.py", ext=None,
         old="    if hit is None or hit[2] != tree:",
         new="    if hit is None:",
         tests=[("pytest_review2.py", ["test_gconv_module_sig_sees_replaced_child_module"])],
         expect="detected", why="a replaced child module keeps the old slot table (the audited stale-cache defect)"),
    dict(name="m6_routing_major_only", file="contract.py", ext=None,
         old="    arch = ARCHS.get(key)\n    if arch is None:",
         new="    arch = ARCHS.get((key[0], 0)) or ARCHS.get(key)\n    if arch is None:",
         tests=[("pytest_review2.py", ["test_arch_of_is_exact_capability"])], expect="detected",
         why="a sibling capability of the same major (10.3, 9.x, 8.1, 12.1) is routed into another capability's build "
             "instead of refused (the architecture table must be exact)"),
    dict(name="m7_pack_generic_row_path_bypassed", file="ops/blockops/blockops_kernel.cu", ext="blockops_sm100",
         old="  if (K <= KMAX) {\n    float xr[ITEMS_PER_THREAD];",
         new="  if (true) {\n    float xr[ITEMS_PER_THREAD];",
         tests=[("test_blockops.py", [])], expect="detected",
         why="rows longer than the register capacity (3072) take the register path and drop their tail (the generic row "
             "path is bypassed): every wide cell's bitwise gate must fail"),
    dict(name="m9_frozen_key_ignores_versions", file="operands.py", ext=None,
         old="        key.append(t.data_ptr()); key.append(t._version)",
         new="        key.append(t.data_ptr()); key.append(0)",
         tests=[("test_ffn_cells.py", ["cache", "--quick"])], expect="detected",
         why="the frozen-operand cache serves the pre-update operands after an in-place weight update"),
    dict(name="m10_cuda_host_compiler_version_blind", file="build/identity.py", ext=None,
         old="    identity.update(_tool_version_identity(probe))\n    return identity",
         new="    identity.update({\"status\": \"ok\", \"output\": \"constant\", \"executable\": probe})\n    return identity",
         tests=[("pytest_build_cache.py", [])], expect="detected",
         why="the CUDA host compiler's version no longer reaches the content key: a replaced /usr/bin/g++ behind an unchanged -ccbin flag keeps the old address"),
    dict(name="m11_descriptor_bypass", file="api.py", ext=None,
         old="    if spec not in r.specs:\n        _check_spec(r, spec)",
         new="    if False:\n        _check_spec(r, spec)",
         tests=[("test_contract_api.py", [])], expect="detected",
         why="a descriptor the preflight did not check is served without the rules (an out-of-rule block reaches the pack "
             "/ the kernels instead of raising UnsupportedOperation with zero launches)"),
    dict(name="m13_artificial_restriction", file="contract.py", ext=None,
         old="    if spec.hidden < 128 or spec.hidden % 128:",
         new="    if spec.hidden < 128 or spec.hidden % 128 or spec.hidden != 3072:",
         tests=[("test_ffn_cells.py", ["--quick"])], expect="detected",
         why="a finite-list restriction (only the 3x hidden width) is smuggled into the general rule: every valid unlisted "
             "width must be refused by the installer's preflight and by the cells battery"),
    dict(name="m14_copy_before_validation", file="api.py", ext=None,
         old="    _require_spec(r, spec)\n    C.validate_ffn_call(x, params, input_gain, residual_gain, spec)\n    from R3GAN2.kernels import ffn\n    return ffn.forward(",
         new="    _require_spec(r, spec)\n    x = x.contiguous(memory_format=torch.channels_last)\n    C.validate_ffn_call(x, params, input_gain, residual_gain, spec)\n    from R3GAN2.kernels import ffn\n    return ffn.forward(",
         tests=[("test_contract_api.py", [])], expect="detected",
         why="a repair copy (channels_last) is made BEFORE validation: an NCHW x is silently copied and served instead of refused"),
    dict(name="m15_installed_base_fallback", file="install.py", ext=None,
         old="    params = ffn_params(self, b.data[0])\n    return K.ffn_forward(",
         new="    return NW.FeedForwardNetwork.forward(self, x, InputGain, ResidualGain)\n    return K.ffn_forward(",
         tests=[("test_install_contract.py", [])], expect="detected",
         why="an installed FFN calls the restored base implementation; strict-route spies must detect it"),
    dict(name="m16_partial_commit_kept", file="install.py", ext=None,
         old="    except BaseException:\n        tx.rollback()\n        if old_ready is None:",
         new="    except BaseException:\n        if old_ready is None:",
         tests=[("test_install_contract.py", [])], expect="detected",
         why="a failed publication keeps replacement bindings instead of restoring the working installation"),
    dict(name="m12_gconv_scope_ignored", file="sm100/grouped_conv.py", ext=None,
         old=None, new=None, tests=[("test_gconv_sm100.py", [])], expect="detected", arch=(10, 0), pattern="in_scope",
         why="placeholder: replaced at load by the first `if not in_scope(` guard of grouped_conv.py (see _resolve_pattern)"),
    dict(name="m17_incomplete_model_entry", file="install.py", ext=None,
         old="    for spec in requirements.specs:\n        K._check_spec(ready, _with_batch(spec, int(x.shape[0])))",
         new="    for spec in requirements.specs:\n        if isinstance(spec, FFNSpec):\n            K._check_spec(ready, _with_batch(spec, int(x.shape[0])))",
         tests=[("test_runtime_invocation.py", [])], expect="detected",
         why="actual runtime batch is checked only for FFNs, omitting head and resampler constraints"),
    dict(name="m18_duplicate_resample_backward", file="ops/resample/api.py", ext=None,
         old="            ordinary = _Resample._ordinary_backward(ctx, dy) if need_gain else (None,) * 5\n",
         new="            ordinary = _Resample._ordinary_backward(ctx, dy)\n",
         tests=[("test_resample_api.py", [])], expect="detected",
         why="differentiable input-only backward performs an unused ordinary input gradient before its VJP"),
    # ---- harness mutations: the comparison / reporting code itself (tests/pytest_harness.py must catch every one)
    dict(name="h1_within_accepts_nan", file="tests/_gates.py", ext=None,
         old="    return math.isfinite(value) and value <= tol",
         new="    return not (value > tol)",
         tests=[("pytest_harness.py", [])], expect="detected", why="a NaN metric passes a tolerance gate"),
    dict(name="h4_gate_accepts_nan_ok", file="tests/_gates.py", ext=None,
         old="        if isinstance(ok, float) and math.isnan(ok):\n            ok = False",
         new="        if False:\n            ok = False",
         tests=[("pytest_harness.py", [])], expect="detected", why="a NaN handed to gate() as the verdict counts as a pass (bool(nan) is True)"),
    dict(name="h5_gate_accepts_zero_checks", file="tests/gate_results.py", ext=None,
         old="    if rec[\"executed\"] < min_executed:",
         new="    if rec[\"executed\"] < 0:",
         tests=[("pytest_harness.py", [])], expect="detected", why="a battery that executed no checks passes the release gate"),
]


def _resolve_pattern(m):
    """m12: the gconv admissibility guard is written by the gconv module's owner; find the first
    `if not in_scope(...)` line at load and mutate it to `if False:` (the raise below it never fires)."""
    if m.get("old") is not None:
        return m
    path = os.path.join(_K, m["file"])
    for line in open(path):
        st = line.strip()
        if st.startswith("if not in_scope(") and st.endswith(":"):
            m["old"] = line.rstrip("\n")
            m["new"] = line[:len(line) - len(line.lstrip())] + "if False:  # MUTANT"
            return m
    raise RuntimeError(f"{m['name']}: no `if not in_scope(...)` guard found in {path}")


MUTATIONS = [_resolve_pattern(m) for m in MUTATIONS]

_ASSERTION = re.compile(r"(\] FAIL\b|^\s*FAIL: |^\[MUT|^\[FAIL\]|tests?, \d+ failed: FAIL|: FAIL$)", re.M)
_FAULT = re.compile(r"(CUDA error|illegal memory access|device-side assert|misaligned address|unspecified launch failure|CUDA_ERROR_|an illegal instruction)")
_INFRA = re.compile(r"(KernelBuildFailure|ninja: build stopped|ModuleNotFoundError|^ImportError:|No module named|nvcc fatal|error: identifier|compilation terminated|RuntimeError: Error building extension)", re.M)


def classify(rc: int, out: str) -> str:
    """survived | assertion | fault | infrastructure | unclassified (only assertion / fault count as detection)."""
    if rc == 0:
        return "survived"
    if _INFRA.search(out):
        return "infrastructure"
    if _ASSERTION.search(out) or "AssertionError: covered base implementation called" in out:
        return "assertion"
    if _FAULT.search(out):
        return "fault"
    return "unclassified"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def cache_keys(ext):
    from R3GAN2.kernels.build.cache import kernel_cache_dir
    d = kernel_cache_dir(ext)
    return {p.name for p in d.iterdir() if p.is_dir()} if d.is_dir() else set()


def run_test(script, args):
    env = dict(os.environ); env["PYTHONPATH"] = _ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("TORCHDYNAMO_DISABLE", "1")
    env.pop("R3GAN2_GATE_RESULTS_DIR", None)          # never overwrite the release gate's structured records
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(_HERE, script), *args], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=3600)
    tail = "\n".join(l for l in p.stdout.splitlines() if "FAIL" in l or "crashed" in l or "Error" in l)[-600:]
    return p.returncode, time.time() - t0, tail, p.stdout


def apply(m, forward=True):
    path = os.path.join(_K, m["file"])
    s = open(path).read()
    olds = m["old"] if isinstance(m["old"], list) else [m["old"]]
    news = m["new"] if isinstance(m["new"], list) else [m["new"]]
    for o, n in (zip(olds, news) if forward else zip(news, olds)):
        assert s.count(o) == 1, f"{m['name']}: expected exactly one occurrence of {o[:60]!r} in {m['file']}, found {s.count(o)}"
        s = s.replace(o, n)
    open(path, "w").write(s)


def verify_clean():
    bad = []
    for m in MUTATIONS:
        s = open(os.path.join(_K, m["file"])).read()
        olds = m["old"] if isinstance(m["old"], list) else [m["old"]]
        news = m["new"] if isinstance(m["new"], list) else [m["new"]]
        for o, n in zip(olds, news):
            if s.count(o) != 1 or n in s:
                bad.append(m["name"])
    return bad


def device_cc():
    try:
        import torch
        return tuple(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
    except Exception:       # noqa: BLE001
        return None


def main():
    if "--list" in sys.argv:
        for m in MUTATIONS:
            print(f"{m['name']:38s} {m['file']:40s} expect {m['expect']:10s} {m['why']}")
        return 0
    bad = verify_clean()
    if "--verify-clean" in sys.argv or bad:
        print("tree clean" if not bad else f"MUTATION STILL APPLIED (restore before running): {bad}")
        if bad:
            return 2
        if "--verify-clean" in sys.argv:
            return 0
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    if "--harness-only" in sys.argv:
        only = {m["name"] for m in MUTATIONS if m["name"].startswith("h")}
    cc = device_cc()
    selected = [m for m in MUTATIONS if (only is None or m["name"] in only)]
    selected = [m for m in selected if m.get("arch") is None or m["arch"] == cc]
    skipped_arch = [m["name"] for m in MUTATIONS if (only is None or m["name"] in only) and m.get("arch") is not None and m["arch"] != cc]
    if skipped_arch:
        print(f"[MUT] not applicable on cc {cc}: {skipped_arch}", flush=True)
    # ---- the unmodified tree must pass every targeted battery first
    baseline = {}
    ok_all = True
    for m in selected:
        for script, args in m["tests"]:
            key = (script, tuple(args))
            if key in baseline:
                continue
            rc, dt, tail, out = run_test(script, args)
            baseline[key] = (rc, classify(rc, out))
            print(f"[MUT baseline {script} {' '.join(args)}] {'PASS' if rc == 0 else 'FAIL'} rc={rc} {dt:.0f}s {tail.splitlines()[0][:100] if rc and tail else ''}", flush=True)
            ok_all &= rc == 0
    rows = []
    for m in selected:
        if any(baseline[(s, tuple(a))][0] != 0 for s, a in m["tests"]):
            rows.append((m["name"], m["expect"], "baseline-failing", True, False, "targeted battery fails on the clean tree"))
            print(f"[MUT {m['name']}] FAIL baseline failing", flush=True); ok_all = False
            continue
        path = os.path.join(_K, m["file"])
        backup = open(path, "rb").read(); h0 = sha(path)
        keys0 = cache_keys(m["ext"]) if m["ext"] else set()
        outcomes, detail = [], []
        try:
            apply(m, True)
            for script, args in m["tests"]:
                rc, dt, tail, out = run_test(script, args)
                kind = classify(rc, out)
                outcomes.append(kind)
                detail.append(f"{script} rc={rc} {kind} {dt:.0f}s" + (f": {tail.splitlines()[0][:100]}" if tail else ""))
        finally:
            open(path, "wb").write(backup)
            restored = sha(path) == h0
            if m["ext"]:
                from R3GAN2.kernels.build.cache import kernel_cache_dir
                for k in cache_keys(m["ext"]) - keys0:                       # the mutant's build: never leave it cached
                    shutil.rmtree(kernel_cache_dir(m["ext"]) / k, ignore_errors=True)
        detected = any(k in ("assertion", "fault") for k in outcomes)
        infra = any(k in ("infrastructure", "unclassified") for k in outcomes)
        outcome = "detected" if detected else ("infrastructure" if infra else "survived")
        passed = restored and not infra and (detected if m["expect"] == "detected" else not detected)
        ok_all &= passed
        rows.append((m["name"], m["expect"], outcome, restored, passed, "; ".join(detail)))
        print(f"[MUT {m['name']}] {'PASS' if passed else 'FAIL'} expect={m['expect']} -> {outcome} restored={restored} | {rows[-1][-1]}", flush=True)
    print("\nmutation                               expect      outcome           restored")
    for r in rows:
        print(f"{r[0]:38s} {r[1]:10s} {r[2]:17s} {r[3]}")
    left = verify_clean()
    print("tree clean after run" if not left else f"TREE NOT CLEAN: {left}")
    n_pass = sum(1 for r in rows if r[4])
    print(f"[MUT] {n_pass}/{len(rows)} mutations behaved as expected; baseline batteries {sum(1 for v in baseline.values() if v[0] == 0)}/{len(baseline)} passing", flush=True)
    out = os.environ.get("R3GAN2_GATE_RESULTS_DIR")
    if out:
        import json
        os.makedirs(out, exist_ok=True)
        json.dump(dict(battery="mutation_check", executed=len(rows) + len(baseline), failed=(len(rows) - n_pass) + sum(1 for v in baseline.values() if v[0] != 0) + len(left),
                       skipped=0, declined=0, routes=dict(skipped_arch=skipped_arch, rows=[r[:5] for r in rows])),
                  open(os.path.join(out, "mutation_check.json"), "w"), default=str)
    print("[MUT] ALL EXPECTED" if ok_all and not left else "[MUT] FAIL", flush=True)
    return 0 if ok_all and not left else 1


if __name__ == "__main__":
    sys.exit(main())
