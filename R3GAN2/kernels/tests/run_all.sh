#!/usr/bin/env bash
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# Run the kernel test batteries (standalone GPU scripts) in order on the current GPU.
#   tests/run_all.sh [LOGDIR] [--quick]
# The list, the order and the quick forms come from tests/batteries.txt through tests/battery_manifest.py -- the same
# parser the release gate (run_sm100_release_gate.sh) and pytest_batteries.py use, so the three cannot drift.
# Every script exits non-zero on a failed gate; the harness records each result, keeps going, and exits non-zero if any
# battery failed (R3GAN2_TEST_TIMEOUT, default 3600 s, bounds each script).  --quick: the short forms (the --quick
# batteries).  The torchrun batteries run at world size 1 here (the release gate's --gpus N runs them under torchrun).
# R3GAN2_RUN_ALL_DRY=1 prints the commands instead of running them (the option-parsing regression test).
# Per-arch: the batteries select the kernel package by the device's compute capability (contract.ARCHS);
# test_arch_conformance certifies whatever architecture is present (sm80 / sm86 / sm89 / sm90 / sm100 / sm120) with one
# grid and one set of fp64 oracles, and the pytest_arch_table host gate checks every package's interface without a GPU.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"          # the directory that contains R3GAN2/
LOGDIR=""; QUICK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1;;
    -*) echo "run_all.sh: unknown option $1 (usage: run_all.sh [LOGDIR] [--quick])"; exit 2;;
    *) LOGDIR="$1";;
  esac; shift
done
LOGDIR="${LOGDIR:-$HERE/../../kernels_artifacts/tests/logs}"   # results live outside kernels/
DRY="${R3GAN2_RUN_ALL_DRY:-0}"
[ "$DRY" = 1 ] || mkdir -p "$LOGDIR"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
[ "$QUICK" = 1 ] && export R3_QUICK=1
TEST_DEVICE_CC=10.0
if [ "$DRY" != 1 ]; then
  TEST_DEVICE_CC="$(python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability() if torch.cuda.is_available() else "none")')"
fi
run() {   # run NAME [args...]
  local name="$1"; shift
  local log="$LOGDIR/$name.log"
  if [ "$DRY" = 1 ]; then echo "DRY python $HERE/$name.py $* > $log"; return; fi
  printf '%-28s ' "$name"
  if timeout "${R3GAN2_TEST_TIMEOUT:-3600}" python "$HERE/$name.py" "$@" > "$log" 2>&1; then echo "PASS"; else echo "FAIL  (see $log)"; FAILED="$FAILED $name"; fi
}
FAILED=""
N=0; NA=0
while IFS='|' read -r name cats min flags args; do
  [ -n "$name" ] || continue
  if [ "$TEST_DEVICE_CC" != 10.0 ] && [[ ",$flags," == *",sm100-only,"* ]]; then
    printf '%-28s N/A (sm100-only; cc %s)\n' "$name" "$TEST_DEVICE_CC"
    NA=$((NA + 1)); continue
  fi
  N=$((N + 1))
  run "$name" $args      # $args unquoted on purpose: the manifest's argument words
done < <(python "$HERE/battery_manifest.py" $([ "$QUICK" = 1 ] && echo --quick) --cc "$TEST_DEVICE_CC")
[ "$N" -gt 0 ] || { echo "run_all.sh: tests/batteries.txt lists no battery (or battery_manifest.py failed)"; exit 2; }
[ "$DRY" = 1 ] && { echo "DRY LOGDIR=$LOGDIR QUICK=$QUICK batteries=$N"; exit 0; }
if [ -n "$FAILED" ]; then echo "FAILED:$FAILED"; exit 1; fi
echo "all $N applicable batteries passed ($NA sm100-only batteries N/A)"
