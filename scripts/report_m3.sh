#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file report_m3.sh
# \brief Spec §13: produce the machine-readable verification results.
# \author Tommaso Barani

set -euo pipefail
cd "$(dirname "$0")/.."

BUILD="${1:-build}"
BIN="$BUILD/src/alouette"
RAW="$(mktemp)"; trap 'rm -f "$RAW"' EXIT
export ALOUETTE_M3_RESULTS="$RAW"

pass=0
skip=0
fail=0
declare -a ROWS=()

json_escape() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

# record_shell <test_id> <command...>
# Runs a shell check and records its status. The check's own output is kept so a
# failure is diagnosable from the report alone.
record_shell() {
  local id="$1"; shift
  local out rc=0 st
  out=$("$@" 2>&1) || rc=$?
  if [ "$rc" -eq 0 ]; then
    st=pass; pass=$((pass + 1)); ROWS+=("$id|pass|-")
  elif [ "$rc" -eq 77 ]; then
    st=untested; skip=$((skip + 1)); ROWS+=("$id|untested|$*")
  else
    st=fail; fail=$((fail + 1)); ROWS+=("$id|fail|$*")
    echo "  FAIL  $id" >&2
    echo "$out" | tail -8 >&2
  fi
  printf '{"test_id":"%s","status":"%s","note":"shell check: %s"}\n' \
    "$id" "$st" "$(json_escape "$*")" >>"$RAW"
}

# record_bin <test_id> <binary>
record_bin() {
  local id="$1" bin="$2"
  if [ ! -x "$bin" ]; then
    skip=$((skip + 1))
    ROWS+=("$id|untested|not built")
    return
  fi
  if OMP_NUM_THREADS=1 "$bin" >/dev/null 2>&1; then
    ROWS+=("$id|pass|-")
    pass=$((pass + 1))
  else
    ROWS+=("$id|fail|$bin")
    fail=$((fail + 1))
    echo "  FAIL  $id" >&2
  fi
}

echo "collecting M3 verification results into $BUILD/m3_results.json"
echo

# --- the C++ tests, which emit their own records ----------------------------
for t in test_m3_thermodynamics test_m3_grand_potential test_m3_transport \
         test_m3_interface test_m3_coupling test_m3_mms test_m3_energy \
         test_m3_varmob; do
  record_bin "m3.${t#test_m3_}" "$BUILD/tests/$t"
done

# --- the shell checks --------------------------------------------------------
record_shell m3.reference_split ./scripts/check_reference_split.sh "$BIN"
record_shell m3.io_pa           ./scripts/check_m3_io_pa.sh "$BIN"
record_shell m3.fixture         ./scripts/check_gp_fixture.sh
record_shell m3.codegen_refusals ./scripts/check_codegen_refusals.sh
record_shell m3.codegen_baseline ./scripts/check_codegen_baseline.sh
record_shell m3.initial_condition ./scripts/check_initial_condition.sh "$BIN"

echo
echo "=== M3 verification results ==="
printf '%-30s %s\n' "TEST" "STATUS"
for row in "${ROWS[@]}"; do
  IFS='|' read -r id status _ <<<"$row"
  printf '%-30s %s\n' "$id" "$status"
done
echo
printf '%d passed, %d skipped, %d failed\n' "$pass" "$skip" "$fail"

# --- PA-03, and the rank ceiling: stated, never silently omitted -------------
# SP-03 is NOT here any more: it is implemented and checked, and
# test_m3_varmob emits its own record (m3.sp03_variable_mobility) with the
# numbers it measured. A static entry would contradict it.
cat >>"$RAW" <<'EOF'
{"test_id":"m3.pa03_gpu","status":"untested","note":"spec PA-03: CPU/GPU agreement is not executed by this host M3 report script (M7 opt-in CUDA G0-G13 single-GPU qualification is recorded separately in docs/evidence/gpu_2026-12-14/RESULTS.json for ALOUETTE_WITH_GPU=ON builds). Reported untested, NOT passed, per spec section 11."}
{"test_id":"m3.weak_scaling_1024","status":"untested","note":"the >=1024-rank weak-scaling check is not executed in this workstation report, and the decomposition is capped at np <= min(Ny*Nz, Nx*Nz, Nx*Ny) by heFFTe's reshape (docs/HEFFTE_LIMITATION.md). Reported untested, NOT passed."}
EOF

# --- the artefact ------------------------------------------------------------
mkdir -p "$BUILD"
rev_subj="$(git log -1 --format=%s 2>/dev/null || echo unknown)"
{
  printf '{\n  "_meta": {\n'
  printf '    "revision": "%s",\n' "$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  printf '    "revision_subject": "%s",\n' "$(json_escape "$rev_subj")"
  printf '    "generated": "%s",\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '    "build_type": "%s",\n' \
    "$(grep -m1 CMAKE_BUILD_TYPE:STRING "$BUILD/CMakeCache.txt" 2>/dev/null | cut -d= -f2 || echo unknown)"
  printf '    "compiler": "%s",\n' "$(json_escape "$(c++ --version 2>/dev/null | head -1 || echo unknown)")"
  printf '    "cmake": "%s",\n' "$(json_escape "$(cmake --version 2>/dev/null | head -1 || echo unknown)")"
  printf '    "mpi": "%s",\n' "$(json_escape "$(mpirun --version 2>/dev/null | head -1 || echo unknown)")"
  printf '    "python": "%s",\n' "$(json_escape "$(python3 --version 2>/dev/null || echo unknown)")"
  printf '    "fft_backend": "heFFTe 2.4.1 + FFTW3 3.3.10 (r2c default; c2c opt-in)",\n'
  printf '    "integrator": "StabilizedSemiImplicit (default)",\n'
  printf '    "model_representation": "phi-c (Option A): the conserved field is the composition c and mu is recovered pointwise",\n'
  printf '    "commands": {\n'
  printf '      "build": "cmake -S . -B %s -DCMAKE_BUILD_TYPE=Release && cmake --build %s -j8",\n' "$BUILD" "$BUILD"
  printf '      "run": "%s",\n' "./scripts/report_m3.sh $BUILD"
  printf '      "single_test": "ctest --test-dir %s -R <name> -V"\n' "$BUILD"
  printf '    }\n  },\n  "results": [\n'
  awk 'NR>1{printf ",\n"} {printf "    %s", $0}' "$RAW"
  printf '\n  ]\n}\n'
} >"$BUILD/m3_results.json"

echo "wrote $BUILD/m3_results.json ($(wc -l <"$BUILD/m3_results.json") lines)"
if [ "$fail" -ne 0 ]; then
  echo "FAIL: $fail check(s) failed"
  exit 1
fi
if [ "$pass" -eq 0 ] && [ "$skip" -gt 0 ]; then
  echo "SKIP: all M3 checks were skipped ($skip skipped)"
  exit 77
fi
echo "PASS: M3 verification report generated (spec §13)"
