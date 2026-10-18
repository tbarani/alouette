#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file report_m6.sh
# \brief Produce the machine-readable M6 verification results (the M3/M5 pattern).
# \author Tommaso Barani
#
# Usage:
#   ./scripts/report_m6.sh [build-dir]        (default: build)
#
# Writes <build>/m6_results.json -- a JSON object with a `_meta` block and a
# `results` array -- and prints the same thing as a table. The records come
# from the wired ctest entries (the argv modes, the fixtures and the wiring
# live in tests/CMakeLists.txt, so this script cannot drift from how the
# suite actually runs them). Works for EITHER tree (the m6 gates are
# MGIS-free: they run under ALOUETTE_WITH_MGIS=OFF and ON alike).
#
# STATUSES ARE HONEST, the M3 rule: a gate that did not run is `untested`
# with its reason, never `pass`. The not-implemented surface (docs/
# DESIGN_M6_PIPELINE.md sec 9 and the results paragraph in sec 6) is
# recorded explicitly: the voxel-centered thermal variant, the sub-voxel
# image compositing, BM4 (appendix A), the nonlinear composites, the MGIS
# property path for lambda(phi), and the multi-rank mirrors.
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD="${1:-build}"
RAW="$(mktemp)"; trap 'rm -f "$RAW"' EXIT

if [ ! -f "$BUILD/CMakeCache.txt" ]; then
  echo "no configured build tree at $BUILD (run cmake -S . -B $BUILD first)" >&2
  exit 2
fi

WITH_MGIS=OFF
if grep -q '^ALOUETTE_WITH_MGIS:BOOL=ON$' "$BUILD/CMakeCache.txt"; then
  WITH_MGIS=ON
fi

pass=0
fail=0
declare -a ROWS=()

# record_ctest <test_id> <ctest-name>
# The tree must be BUILT (this script does not build).
record_ctest() {
  local id="$1" name="$2" rc=0 st
  if OMP_NUM_THREADS=1 ctest --test-dir "$BUILD" -R "^${name}$" \
       --output-on-failure >/dev/null 2>&1; then
    st=pass; pass=$((pass + 1)); ROWS+=("$id|pass|-")
  else
    st=fail; fail=$((fail + 1)); ROWS+=("$id|fail|ctest -R $name")
    echo "  FAIL  $id" >&2
  fi
  printf '{"test_id":"%s","status":"%s","note":"wired ctest entry: %s"}\n' \
    "$id" "$st" "$name" >>"$RAW"
}

# record_static <test_id> <status> <note>
record_static() {
  local id="$1" st="$2" note="$3"
  ROWS+=("$id|$st|-")
  printf '{"test_id":"%s","status":"%s","note":"%s"}\n' \
    "$id" "$st" "$note" >>"$RAW"
}

echo "collecting M6 verification results into $BUILD/m6_results.json"
echo "  (build tree: $BUILD, ALOUETTE_WITH_MGIS=$WITH_MGIS)"
echo

# --- the M6 gates (both configurations) ------------------------------------
for name in \
    m6.laminate_rule m6.normal_spectral m6.scalar_maps \
    m6.pipeline_endtoend m6.composite_vs_threshold \
    m6.elastic_composite; do
  record_ctest "$name" "$name"
done

# --- the not-implemented surface: stated, never silently omitted -----------
# docs/DESIGN_M6_PIPELINE.md sec 9 + the sec 6 results paragraph.
record_static m6.thermal_tensor_input untested \
  "the voxel-centered thermal variant (note D5's v2): a tensor voxel has no expression in M4's face/bond network -- a NEW scheme with its own gates, not a tweak; v1's scalar rules carry the measured benefit"
record_static m6.subvoxel_image_compositing untested \
  "the DAN/Mirtich sub-voxel machinery for the binary label-image input (note sec 9): the composite rides the PHASE-FIELD input; the image path keeps its existing pure-phase semantics"
record_static m6.bm4_elastic_precipitate untested \
  "the fully-coupled elasto-chemical benchmark (note appendix A, the complete spec recorded): a milestone-sized extension beyond the plan's post-hoc M6; if taken up it is its own re-scoped milestone; the traction-free-not-periodic deviation and the 10-30 percent reference spread are the standing findings"
record_static m6.nonlinear_composites untested \
  "the nonlinear composite voxels (P7/P8/P15's per-voxel Newton): the plan's M6 is the steady linear pipeline (note sec 9)"
record_static m6.mgis_property_lambda untested \
  "the MGIS property path for lambda(phi) (the D12 shape): the optional extension; the direct scalar rules are the core (note sec 9)"
record_static m6.multirank_mirrors untested \
  "the multi-rank mpirun mirrors of the m6 gates: the 2D-first discipline; the SPMD pass is validated at the implementation level (the precompute's global band/fallback counts invariant at np=1/2/4) but no mpirun ctest entry exists yet"

# --- the report --------------------------------------------------------------
echo
echo "=== M6 verification results ==="
printf '%-30s %s\n' "TEST" "STATUS"
for row in "${ROWS[@]}"; do
  IFS='|' read -r id status _ <<<"$row"
  printf '%-30s %s\n' "$id" "$status"
done
echo
printf '%d passed, %d failed (see the untested rows in the JSON)\n' \
  "$pass" "$fail"

# --- the artefact ------------------------------------------------------------
{
  printf '{\n  "_meta": {\n'
  printf '    "revision": "%s",\n' "$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  printf '    "revision_subject": "%s",\n' \
    "$(git log -1 --format=%%s 2>/dev/null || echo unknown)"
  printf '    "generated": "%s",\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '    "build_type": "%s",\n' \
    "$(grep -m1 CMAKE_BUILD_TYPE:STRING "$BUILD/CMakeCache.txt" 2>/dev/null | cut -d= -f2 || echo unknown)"
  printf '    "alouette_with_mgis": "%s",\n' "$WITH_MGIS"
  printf '    "compiler": "%s",\n' "$(c++ --version 2>/dev/null | head -1 || echo unknown)"
  printf '    "composite_module": "homogenization/composite (the rank-one laminate + the spectral-normal precompute, note D1-D4)",\n'
  printf '    "interface_sampling": "the coexistence pair (c1,c2) + the lever rule (R1); the spectral normal, no halo (R7/D2)",\n'
  printf '    "commands": {\n'
  printf '      "build": "cmake -S . -B %s -DCMAKE_BUILD_TYPE=Release && cmake --build %s -j8",\n' "$BUILD" "$BUILD"
  printf '      "run": "%s",\n' "./scripts/report_m6.sh $BUILD"
  printf '      "single_test": "ctest --test-dir %s -R <name> -V"\n' "$BUILD"
  printf '    }\n  },\n  "results": [\n'
  awk 'NR>1{printf ",\n"} {printf "    %s", $0}' "$RAW"
  printf '\n  ]\n}\n'
} >"$BUILD/m6_results.json"

echo "wrote $BUILD/m6_results.json ($(wc -l <"$BUILD/m6_results.json") lines)"
if [ "$fail" -ne 0 ]; then
  echo "FAIL: $fail gate(s) failed"
  exit 1
fi
echo "PASS: M6 verification report generated (the M3 pattern)"
