#!/usr/bin/env bash
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# SM100 release gate: ONE authoritative command that runs every host, binding, kernel, 3x, cache, concurrency,
# distributed, sanitizer, trainer and full-step battery on the GPU and proves each one actually executed its checks.
#   tests/run_sm100_release_gate.sh [LOGDIR] [--quick] [--expect-cc 10.0|any] [--allow-skips] [--gpus N] [--skip-mutation]
# The battery list, categories, quick forms and minimum executed-check counts come from tests/batteries.txt (the one
# manifest shared with run_all.sh and pytest_batteries.py through tests/battery_manifest.py).
# Verdict per battery (tests/gate_results.py): exit 0 AND a structured result (tests/_gates.py JSON; a log-parsed
# count only for batteries that have not adopted it, labelled source=log) AND at least MIN[name] executed checks
# (a zero-check run is refused per battery) AND zero failures AND (without --allow-skips) zero skips.
# Mutation testing (tests/mutation_check.py) is MANDATORY for a release verdict: a full run executes it; --skip-mutation
# downgrades the verdict to INCOMPLETE (exit 4) and --quick runs only the harness self-mutations and is never a
# release verdict.  --gpus N runs the topology and DDP batteries under torchrun with N processes and REQUIRES that
# world size; with the default 1 the summary says so.  Writes LOGDIR/results.json (per-battery records + totals) and
# LOGDIR/environment.json (GPU, driver, CUDA, nvcc, torch, python, CUTLASS, kernels tree hash) for the evidence trail.
# The B200 (cc 10.0) is the reference and every battery runs there (the default --expect-cc 10.0); the
# same gate certifies another architecture of contract.ARCHS with --expect-cc any (or its exact cc): the batteries
# select the kernel package by the device's capability, the manifest's other-cc minima apply, the sm100-only
# batteries are N/A and the host batteries flagged skip-ok-elsewhere may skip their sm100-specific tests.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
LOGDIR="$HERE/../../kernels_artifacts/tests/release_gate"; QUICK=0; EXPECT_CC="10.0"; ALLOW_SKIPS=0
GPUS="${R3GAN2_GATE_GPUS:-1}"; SKIP_MUTATION=0
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1;; --allow-skips) ALLOW_SKIPS=1;; --expect-cc) EXPECT_CC="$2"; shift;;
    --gpus) GPUS="$2"; shift;; --skip-mutation) SKIP_MUTATION=1;; --with-mutation) :;;   # (--with-mutation: now the default)
    -*) echo "unknown option $1"; exit 2;; *) LOGDIR="$1";;
  esac; shift
done
mkdir -p "$LOGDIR"; RESULTS="$LOGDIR/results"; rm -rf "$RESULTS"; mkdir -p "$RESULTS"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export R3GAN2_GATE_RESULTS_DIR="$RESULTS" R3GAN2_GATE_ALLOW_SKIPS="$ALLOW_SKIPS"
[ "$QUICK" = 1 ] && export R3_QUICK=1
TIMEOUT="${R3GAN2_TEST_TIMEOUT:-3600}"

# ---------------------------------------------------------------- preflight: the GPU this gate certifies
# (never assign CC / CXX here: conda exports them as the host compilers and the build identity hashes them)
FP="$(python - <<'EOF'
import sys, torch, subprocess, platform, os
if not torch.cuda.is_available():
    print("NOCUDA"); sys.exit(0)
cc = torch.cuda.get_device_capability(0)
name = torch.cuda.get_device_name(0)
def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return "n/a"
nvcc = (run(["nvcc", "--version"]).splitlines() or ["nvcc: n/a"])[-1]
driver = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()[:1]
cut = os.environ.get("CUTLASS_DIR", "")
cut_head = run(["git", "-C", cut, "rev-parse", "--short", "HEAD"]) if cut else "n/a"
print(f"GPU={name}|CC={cc[0]}.{cc[1]}|CUDA={torch.version.cuda}|TORCH={torch.__version__}|NVCC={nvcc}|DRIVER={driver[0] if driver else 'n/a'}|PY={platform.python_version()}|CUTLASS={cut_head}|HOST={platform.node()}")
EOF
)"
if [ "$FP" = "NOCUDA" ]; then echo "SM100 release gate: FAIL (CUDA is not available in this environment)"; exit 3; fi
field() { echo "$FP" | tr '|' '\n' | sed -n "s/^$1=//p"; }
GATE_CC="$(field CC)"
if [ "$EXPECT_CC" != "any" ] && [ "$GATE_CC" != "$EXPECT_CC" ]; then
  echo "SM100 release gate: FAIL (expected compute capability $EXPECT_CC, found $GATE_CC: $FP)"; exit 3
fi
COMMIT="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo 'no git')"
if ! python "$HERE/mutation_check.py" --verify-clean > "$LOGDIR/mutation_verify_clean.log" 2>&1; then
  echo "SM100 release gate: FAIL (a mutation from tests/mutation_check.py is still applied to the tree)"; cat "$LOGDIR/mutation_verify_clean.log"; exit 3
fi
# The tree identity is the deterministic, locale-independent source manifest (tests/source_manifest.py):
# per-file SHA-256 of every runtime source / header, test source, gate script and configuration file, written to
# LOGDIR/source_manifest.json; TREE_HASH is the short form of its validated-files digest.
python "$HERE/source_manifest.py" --root "$HERE/.." --write "$LOGDIR/source_manifest.json" > /dev/null || { echo "SM100 release gate: FAIL (source manifest)"; exit 3; }
TREE_HASH="$(python "$HERE/source_manifest.py" --root "$HERE/.." --digest | cut -d' ' -f1)"

# ---------------------------------------------------------------- batteries: tests/batteries.txt through the ONE parser
# (tests/battery_manifest.py resolves the quick forms and the per-cc minimum executed-check counts; run_all.sh and
# pytest_batteries.py read the same file, so the three lists cannot drift).  Flags: sm100-only (N/A on another cc),
# torchrun (run under torchrun with --gpus N), skip-ok-elsewhere (host modules whose sm100-only functions may skip).
IS_SM100=1; [ "$GATE_CC" = "10.0" ] || IS_SM100=0
declare -a CATS=(); declare -A CAT_RUNS; declare -A MIN; declare -A ARGS; declare -A FLAGS; declare -a ALL_NAMES=()
while IFS='|' read -r name cats min flags args; do
  [ -n "$name" ] || continue
  ALL_NAMES+=("$name"); MIN[$name]="$min"; ARGS[$name]="$args"; FLAGS[$name]="$flags"
  IFS=';' read -ra clist <<< "$cats"
  for cat in "${clist[@]}"; do
    if [ -z "${CAT_RUNS[$cat]+x}" ]; then CATS+=("$cat"); CAT_RUNS[$cat]="$name"; else CAT_RUNS[$cat]="${CAT_RUNS[$cat]} $name"; fi
  done
done < <(python "$HERE/battery_manifest.py" $([ "$QUICK" = 1 ] && echo --quick) --cc "$([ "$IS_SM100" = 1 ] && echo 10.0 || echo any)")
[ "${#ALL_NAMES[@]}" -gt 0 ] || { echo "SM100 release gate: FAIL (tests/batteries.txt could not be parsed: see battery_manifest.py)"; exit 3; }
has_flag() { [[ ",${FLAGS[$1]:-}," == *",$2,"* ]]; }

declare -A RESULT; declare -A EXEC; FAILED=""; RAN=0; TOTAL_EXEC=0; SKIPS=0; STRUCTURED=0; NA=""
run_one() {   # run_one NAME  (memoized: a script listed in two categories runs once)
  local name="$1"
  [ -n "${RESULT[$name]:-}" ] && return
  local script="$HERE/$name.py" log="$LOGDIR/$name.log"
  if [ ! -f "$script" ]; then RESULT[$name]="MISSING"; FAILED="$FAILED $name"; printf '  %-26s MISSING\n' "$name"; return; fi
  if [ "$IS_SM100" = 0 ] && has_flag "$name" sm100-only; then
    RESULT[$name]="NA"; NA="$NA $name"; printf '  %-26s N/A (sm100-only battery; cc %s)\n' "$name" "$GATE_CC"; return
  fi
  local allow="$ALLOW_SKIPS"
  if [ "$IS_SM100" = 0 ] && has_flag "$name" skip-ok-elsewhere; then allow=1; fi
  if has_flag "$name" torchrun; then
    timeout "$TIMEOUT" torchrun --standalone --nproc_per_node="$GPUS" "$script" --expect-gpus "$GPUS" ${ARGS[$name]:-} > "$log" 2>&1
  else
    timeout "$TIMEOUT" python "$script" ${ARGS[$name]:-} > "$log" 2>&1
  fi
  local rc=$?
  RAN=$((RAN + 1))
  local v; v="$(R3GAN2_GATE_ALLOW_SKIPS="$allow" python "$HERE/gate_results.py" verdict "$RESULTS" "$name" "$rc" "${MIN[$name]:-1}" "$log")"
  local status="${v%% *}"
  local ex; ex="$(echo "$v" | sed 's/.*executed=\([0-9]*\).*/\1/')"; local sk; sk="$(echo "$v" | sed 's/.*skipped=\([0-9]*\).*/\1/')"
  EXEC[$name]="$ex"; TOTAL_EXEC=$((TOTAL_EXEC + ex)); [ "$allow" = 1 ] || SKIPS=$((SKIPS + sk))
  echo "$v" | grep -q "source=json" && STRUCTURED=$((STRUCTURED + 1))
  if [ "$status" = PASS ]; then RESULT[$name]="PASS"; else RESULT[$name]="FAIL"; FAILED="$FAILED $name"; fi
  printf '  %-26s %s\n' "$name" "$v"
}
for cat in "${CATS[@]}"; do
  echo "== $cat"
  for name in ${CAT_RUNS[$cat]}; do run_one "$name"; done
done

# ---------------------------------------------------------------- every battery of the manifest must have run
for name in "${ALL_NAMES[@]}"; do
  if [ -z "${RESULT[$name]:-}" ]; then echo "== (listed in batteries.txt, not categorized)"; run_one "$name"; fi
done

# ---------------------------------------------------------------- mutation sensitivity (mandatory for a release)
echo "== mutation sensitivity (fault injection)"
MUT="not run"
if [ "$QUICK" = 1 ]; then
  if timeout "$TIMEOUT" python "$HERE/mutation_check.py" --harness-only > "$LOGDIR/mutation_check.log" 2>&1; then MUT="PASS (harness mutations only: quick mode)"; else MUT="FAIL (harness mutations)"; FAILED="$FAILED mutation_check"; fi
elif [ "$SKIP_MUTATION" = 1 ]; then
  MUT="SKIPPED (--skip-mutation): verdict INCOMPLETE"
else
  if timeout "$((TIMEOUT * 2))" python "$HERE/mutation_check.py" > "$LOGDIR/mutation_check.log" 2>&1; then MUT="PASS"; else MUT="FAIL"; FAILED="$FAILED mutation_check"; fi
fi
printf '  %-26s %s\n' mutation_check "$MUT"
if ! python "$HERE/mutation_check.py" --verify-clean > "$LOGDIR/mutation_verify_clean_after.log" 2>&1; then
  FAILED="$FAILED mutation_verify_clean"; echo "  tree NOT clean after the run (see $LOGDIR/mutation_verify_clean_after.log)"
fi

# ---------------------------------------------------------------- evidence files
python - "$LOGDIR/environment.json" "$FP" "$COMMIT" "$TREE_HASH" "$GPUS" "$QUICK" <<'EOF'
import json, sys, datetime
out, fp, commit, tree, gpus, quick = sys.argv[1:7]
env = dict(kv.split("=", 1) for kv in fp.split("|"))
env.update(commit=commit, kernels_manifest_digest=tree, manifest_schema=1, manifest_file="source_manifest.json", world_size=int(gpus), quick=quick == "1", date=datetime.datetime.now().isoformat(timespec="seconds"))
json.dump(env, open(out, "w"), indent=1)
EOF
python "$HERE/gate_results.py" summary "$RESULTS" "$LOGDIR/results.json" "GPU=$(field GPU)" "CC=$GATE_CC" "CUDA=$(field CUDA)" "TORCH=$(field TORCH)" "NVCC=$(field NVCC)" "DRIVER=$(field DRIVER)" "PY=$(field PY)" "CUTLASS=$(field CUTLASS)" "HOST=$(field HOST)" "commit=$COMMIT" "tree=$TREE_HASH" "gpus=$GPUS" "quick=$QUICK" "mutation=$MUT" > /dev/null

echo
echo "kernels release gate (cc $GATE_CC)"
echo "-------------------------------"
for cat in "${CATS[@]}"; do
  v="PASS"; n_na=0; n_all=0
  for name in ${CAT_RUNS[$cat]}; do n_all=$((n_all + 1)); [ "${RESULT[$name]}" = NA ] && n_na=$((n_na + 1)); [ "${RESULT[$name]}" = PASS ] || [ "${RESULT[$name]}" = NA ] || v="FAIL"; done
  [ "$n_na" = "$n_all" ] && v="N/A (sm100-only)"
  [ "$n_na" -gt 0 ] && [ "$n_na" -lt "$n_all" ] && v="$v ($n_na sm100-only batteries N/A)"
  case "$cat" in
    "multi-GPU topology"|"distributed training")
      if [ "$GPUS" -gt 1 ]; then v="$v (world size $GPUS)"; else v="$v (world size 1: NOT a multi-GPU certification; rerun with --gpus 4 / --gpus 8)"; fi;;
  esac
  printf '%-26s %s\n' "$cat:" "$v"
done
printf '%-26s %s\n' "mutation sensitivity:" "$MUT"
echo
echo "GPU: $(field GPU)   driver $(field DRIVER)   host $(field HOST)"
echo "CC: $GATE_CC"
echo "CUDA: $(field CUDA)   $(field NVCC)"
echo "Torch: $(field TORCH)   Python: $(field PY)   CUTLASS: $(field CUTLASS)"
echo "commit: $COMMIT   kernels source manifest digest: $TREE_HASH (tests/source_manifest.py, LOGDIR/source_manifest.json)"
echo "batteries run: $RAN   checks executed: $TOTAL_EXEC   structured results: $STRUCTURED/$RAN   unexpected skips: $SKIPS   logs: $LOGDIR"
[ -z "$NA" ] || echo "not applicable on cc $GATE_CC (sm100-only):$NA"
STATUS=0
[ -z "$FAILED" ] || { echo "FAILED:$FAILED"; STATUS=1; }
[ "$TOTAL_EXEC" -gt 0 ] || { echo "FAIL: zero checks executed"; STATUS=1; }
if [ "$SKIPS" -gt 0 ] && [ "$ALLOW_SKIPS" = 0 ]; then echo "FAIL: $SKIPS test(s) skipped on the expected GPU (pass --allow-skips to accept)"; STATUS=1; fi
if [ "$STATUS" = 0 ]; then
  if [ "$QUICK" = 1 ]; then echo "RESULT: PASS (quick: NOT a release verdict -- run the full gate)"
  elif [ "$SKIP_MUTATION" = 1 ]; then echo "RESULT: INCOMPLETE (mutation testing skipped; not a release verdict)"; STATUS=4
  else echo "RESULT: PASS (release verdict for $(field GPU), cc $GATE_CC, world size $GPUS${NA:+; sm100-only batteries N/A:$NA})"; fi
else
  echo "RESULT: FAIL"
fi
exit $STATUS
