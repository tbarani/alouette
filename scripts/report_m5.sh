#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file report_m5.sh
# \brief Produce the machine-readable M5 verification results (the M3 pattern).
# \author Tommaso Barani
#
# Usage:
#   ./scripts/report_m5.sh [build-dir]        (default: build)
#
# Writes <build>/m5_results.json -- a JSON object with a `_meta` block and a
# `results` array -- and prints the same thing as a table. The records come
# from the wired ctest entries (the argv modes, the mpirun launches and the
# behaviour-library paths live in the wiring, so this script cannot drift
# from how the suite actually runs them).
#
# STATUSES ARE HONEST, the M3 rule:
#   * a gate that did not run is `untested` (with its reason) or
#     `not_configured` (the MGIS entries under ALOUETTE_WITH_MGIS=OFF),
#     never `pass`;
#   * the not-implemented surface (TETRA2, the centred and rotated schemes,
#     PFHub BM4, the composite Newton--Krylov driver beyond D13, the
#     mixed-behaviour per-phase managers, the external cross-codes, GPU, the
#     >=1024-rank gate, anisotropic phases, the nonlinear thermal coupling)
#     is recorded explicitly, from docs/DESIGN_M5_ELASTICITY.md sec 9.
#
# The MGIS entries exist only under ALOUETTE_WITH_MGIS=ON (D10): under OFF the
# script records them `not_configured` with the reason rather than skipping
# them silently, and passes only the base gates -- so an OFF run of this
# report is itself evidence that OFF means NOTHING (the D10 contract).
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD="${1:-build}"
RAW="$(mktemp)"; trap 'rm -f "$RAW"' EXIT

if [ ! -f "$BUILD/CMakeCache.txt" ]; then
  echo "no configured build tree at $BUILD (run cmake -S . -B $BUILD first)" >&2
  exit 2
fi

# The configuration decides the MGIS entries' fate (D10).
WITH_MGIS=OFF
if grep -q '^ALOUETTE_WITH_MGIS:BOOL=ON$' "$BUILD/CMakeCache.txt"; then
  WITH_MGIS=ON
fi

pass=0
fail=0
notconf=0
declare -a ROWS=()

# record_ctest <test_id> <ctest-name>
# Runs one wired ctest entry and records its status. The wiring owns the
# argv (the mode words, the behaviour-library paths), the mpirun form and
# the working directory -- the report runs the gate exactly as the suite
# does. The tree must be BUILT (this script does not build).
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
  [ "$st" = "not_configured" ] && notconf=$((notconf + 1))
  printf '{"test_id":"%s","status":"%s","note":"%s"}\n' \
    "$id" "$st" "$note" >>"$RAW"
}

echo "collecting M5 verification results into $BUILD/m5_results.json"
echo "  (build tree: $BUILD, ALOUETTE_WITH_MGIS=$WITH_MGIS)"
echo

# --- the base gates (both configurations) ----------------------------------
for name in \
    m5.laminate_exact m5.laminate_teeth m5.antiplane_reduction \
    m5.monitor_equilibrium \
    m5.rank_invariance_1 m5.rank_invariance_2 m5.rank_invariance_4 \
    m5.eshelby m5.checkerboard \
    m5.hs_bounds m5.contrast_1e4 m5.classical_negative_control \
    m5.symmetry m5.mean_strain \
    m5.three_d m5.three_d_2; do
  record_ctest "$name" "$name"
done

# --- the MGIS entries (only under ALOUETTE_WITH_MGIS=ON, D10) ---------------
if [ "$WITH_MGIS" = "ON" ]; then
  for name in \
      mgis.adapter_contract \
      m5.mgis_elastic m5.mgis_conductivity \
      m5.nonlinear_laminate m5.newton_quadratic m5.j2_uniaxial; do
    record_ctest "$name" "$name"
  done
else
  for name in \
      mgis.adapter_contract \
      m5.mgis_elastic m5.mgis_conductivity \
      m5.nonlinear_laminate m5.newton_quadratic m5.j2_uniaxial; do
    record_static "$name" "not_configured" \
      "the ALOUETTE_WITH_MGIS=OFF build compiles no materials/, no behaviours and no MGIS-dependent ctest entry (design note D10: OFF means NOTHING); reconfigure with -DALOUETTE_WITH_MGIS=ON for this gate"
  done
fi

# --- the not-implemented surface: stated, never silently omitted -----------
# docs/DESIGN_M5_ELASTICITY.md sec 6 (the results paragraph) and sec 9.
record_static m5.tetra2 untested \
  "the TETRA2 scheme: a deferred operator kind (note D2, sec 9) -- a kind is a symbol table, not a code path; not implemented in v1"
record_static m5.centred_rotated untested \
  "the Centred and Rotated schemes: deferred kinds (note D2, sec 9); the plan's 'Willot HEX1 rotated staggered' reads as HEX1 = the staggered W scheme with rotated = the deferred G^R (note D1)"
record_static m5.pfhub_bm4 untested \
  "PFHub BM4: deferred to M6 -- a coupled phase-field/mechanics benchmark (note sec 9)"
record_static m5.mgis_composite_newton untested \
  "the MGIS nonlinear composite Newton--Krylov driver beyond D13: a spatially-varying consistent tangent makes J a field product -- the sec 3(b) convolution limit (measured 0.79 spread vs the 1e-12 floor, note D13's v1 implementability record); the v2 driver, sec 9"
record_static m5.mixed_behaviour_managers untested \
  "the mixed-behaviour per-phase managers (needed only when phases run different behaviour libraries): the recorded v2 extension with its compaction copy measured when it comes (note sec 3(g)-ii)"
record_static m5.cross_validation untested \
  "MFEM-MGIS / uSpectre / Cast3M cross-validation: no external code is run here (note sec 9); the in-repo cross-checks are the analytic references and the M4 continuation"
record_static m5.pa03_gpu untested \
  "GPU (the plan's PA-03): there is no GPU in this environment and the device backend (milestone M7) is not implemented. Reported untested, NOT passed"
record_static m5.weak_scaling_1024 untested \
  "the >=1024-rank weak-scaling gate: this box has 4 physical cores and the decomposition is capped by heFFTe's reshape (docs/HEFFTE_LIMITATION.md). Reported untested, NOT passed"
record_static m5.anisotropic_phases untested \
  "anisotropic phases: the v1 built-in law is isotropic; anisotropic C(x) rides the LocalLaw seam (the antiplane gate's test-local law proves the path) but no anisotropic MGIS behaviour is gated (note sec 9)"
record_static m5.nonlinear_thermal_coupling untested \
  "the nonlinear lambda(theta) outer iteration (the M4 note sec 11 amendment / note D12): needs the mechanics Newton machinery; the recorded follow-up, not smuggled into M4's closed surface"

# --- the report --------------------------------------------------------------
echo
echo "=== M5 verification results ==="
printf '%-30s %s\n' "TEST" "STATUS"
for row in "${ROWS[@]}"; do
  IFS='|' read -r id status _ <<<"$row"
  printf '%-30s %s\n' "$id" "$status"
done
echo
printf '%d passed, %d failed, %d not_configured (see the untested rows in the JSON)\n' \
  "$pass" "$fail" "$notconf"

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
  printf '    "cmake": "%s",\n' "$(cmake --version 2>/dev/null | head -1 || echo unknown)"
  printf '    "mpi": "%s",\n' "$(mpirun --version 2>/dev/null | head -1 || echo unknown)"
  if [ "$WITH_MGIS" = "ON" ]; then
    printf '    "mfront": "%s",\n' \
      "$(mfront --version 2>/dev/null | head -1 || echo unknown)"
  fi
  printf '    "fft_backend": "heFFTe 2.4.1 + FFTW3 3.3.10 (c2c)",\n'
  printf '    "green_operator": "WillotHEX1 (default) + Continuum (the classical negative control, the sec 3c Nyquist convention)",\n'
  printf '    "interface_sampling": "voxel-centred (note D3, sec 3(b) v3: no faces, no free entries, no halos)",\n'
  printf '    "reference_medium": "per-component midpoint of the voxel extremes (note D4)",\n'
  printf '    "commands": {\n'
  printf '      "build": "cmake -S . -B %s -DCMAKE_BUILD_TYPE=Release && cmake --build %s -j8",\n' "$BUILD" "$BUILD"
  printf '      "run": "%s",\n' "./scripts/report_m5.sh $BUILD"
  printf '      "single_test": "ctest --test-dir %s -R <name> -V"\n' "$BUILD"
  printf '    }\n  },\n  "results": [\n'
  awk 'NR>1{printf ",\n"} {printf "    %s", $0}' "$RAW"
  printf '\n  ]\n}\n'
} >"$BUILD/m5_results.json"

echo "wrote $BUILD/m5_results.json ($(wc -l <"$BUILD/m5_results.json") lines)"
if [ "$fail" -ne 0 ]; then
  echo "FAIL: $fail gate(s) failed"
  exit 1
fi
echo "PASS: M5 verification report generated (the M3 spec-section-13 pattern)"
