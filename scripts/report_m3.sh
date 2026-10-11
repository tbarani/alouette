#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file report_m3.sh
# \brief Spec §13: produce the machine-readable verification results.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/report_m3.sh [build-dir]        (default: build)
#
# Writes build/m3_results.json -- a JSON array of records in the schema §13 asks
# for -- and prints the same thing as a table. Records come from two places:
#
#   * the C++ tests emit their OWN records through tests/reference/
#     verification_report.h, with the numbers they measured. Nothing is scraped
#     from printed text, because a parser rots silently when a printf changes;
#   * the shell gates (which drive the CLI and mpirun) are recorded from their
#     exit status plus whatever they print, and are labelled as such.
#
# The metadata the specification also asks for -- revision, configuration,
# dependency versions, commands -- goes in a `_meta` object, and the record for
# each shell gate carries the exact command that produced it.
#
# STATUSES ARE HONEST. A test that did not run is `skipped` or `untested` with a
# reason, never `pass`. GPU (PA-03) is reported as `untested` for the reason the
# hardware does not exist, and the >=1024-rank weak-scaling gate likewise.
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD="${1:-build}"
BIN="$BUILD/src/alouette"
RAW="$(mktemp)"; trap 'rm -f "$RAW"' EXIT
export ALOUETTE_M3_RESULTS="$RAW"

pass=0
fail=0
declare -a ROWS=()

# record_shell <test_id> <command...>
# Runs a shell gate and records its status. The gate's own output is kept so a
# failure is diagnosable from the report alone.
record_shell() {
  local id="$1"; shift
  local out rc=0 st
  out=$("$@" 2>&1) || rc=$?
  if [ "$rc" -eq 0 ]; then
    st=pass; pass=$((pass + 1)); ROWS+=("$id|pass|-")
  else
    st=fail; fail=$((fail + 1)); ROWS+=("$id|fail|$*")
    echo "  FAIL  $id" >&2
    echo "$out" | tail -8 >&2
  fi
  printf '{"test_id":"%s","status":"%s","note":"shell gate: %s"}\n' \
    "$id" "$st" "$*" >>"$RAW"
}

# record_bin <test_id> <binary>
record_bin() {
  local id="$1" bin="$2"
  if [ ! -x "$bin" ]; then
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
         test_m3_interface test_m3_coupling test_m3_mms test_m3_energy; do
  record_bin "m3.${t#test_m3_}" "$BUILD/tests/$t"
done

# --- the shell gates --------------------------------------------------------
record_shell m3.reference_split ./scripts/check_reference_split.sh "$BIN"
record_shell m3.io_pa           ./scripts/check_m3_io_pa.sh "$BIN"
record_shell m3.fixture         ./scripts/check_gp_fixture.sh
record_shell m3.codegen_refusals ./scripts/check_codegen_refusals.sh
record_shell m3.codegen_baseline ./scripts/check_codegen_baseline.sh
record_shell m3.initial_condition ./scripts/check_initial_condition.sh

echo
echo "=== M3 verification results ==="
printf '%-30s %s\n' "TEST" "STATUS"
for row in "${ROWS[@]}"; do
  IFS='|' read -r id status _ <<<"$row"
  printf '%-30s %s\n' "$id" "$status"
done
echo
printf '%d passed, %d failed\n' "$pass" "$fail"

# --- PA-03, and the rank ceiling: stated, never silently omitted -------------
cat >>"$RAW" <<'EOF'
{"test_id":"m3.pa03_gpu","status":"untested","note":"spec PA-03: CPU/GPU agreement. There is no GPU in this environment and the GPU backend (milestone M7) is not implemented. Reported untested, NOT passed, per spec section 11."}
{"test_id":"m3.weak_scaling_1024","status":"untested","note":"the >=1024-rank weak-scaling gate. This box has 4 physical cores, and the decomposition is capped at np <= min(Ny*Nz, Nx*Nz, Nx*Ny) by heFFTe's reshape (docs/HEFFTE_LIMITATION.md). Reported untested, NOT passed."}
{"test_id":"m3.sp03_variable_mobility","status":"untested","note":"spec SP-03 variable-mobility transport. The framework emits a CONSTANT M; with M(x) the reference split is no longer exact, because -k^2 FT(M mu) = lap(M mu) != div(M grad mu). Genuinely unimplemented; tracked in docs/M3_CONFORMANCE_AUDIT.md."}
EOF

# --- the artefact ------------------------------------------------------------
{
  printf '{\n  "_meta": {\n'
  printf '    "revision": "%s",\n' "$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  printf '    "revision_subject": "%s",\n' \
    "$(git log -1 --format=%%s 2>/dev/null || echo unknown)"
  printf '    "generated": "%s",\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '    "build_type": "%s",\n' \
    "$(grep -m1 CMAKE_BUILD_TYPE:STRING "$BUILD/CMakeCache.txt" 2>/dev/null | cut -d= -f2 || echo unknown)"
  printf '    "compiler": "%s",\n' "$(c++ --version 2>/dev/null | head -1 || echo unknown)"
  printf '    "cmake": "%s",\n' "$(cmake --version 2>/dev/null | head -1 || echo unknown)"
  printf '    "mpi": "%s",\n' "$(mpirun --version 2>/dev/null | head -1 || echo unknown)"
  printf '    "python": "%s",\n' "$(python3 --version 2>/dev/null || echo unknown)"
  printf '    "fft_backend": "heFFTe 2.4.1 + FFTW3 3.3.10 (c2c)",\n'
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
  echo "FAIL: $fail gate(s) failed"
  exit 1
fi
echo "PASS: M3 verification report generated (spec §13)"
