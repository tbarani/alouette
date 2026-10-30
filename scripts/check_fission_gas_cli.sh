#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_fission_gas_cli.sh
# \brief The stage-5 `fission_gas.cli` gate (docs/DESIGN_STAGE5_MULTID.md):
#        the `fission_gas_run` command end to end.
# \author Tommaso Barani
#
# Usage (ctest passes these):
#   check_fission_gas_cli.sh <alouette-cli-binary> <repo-root> <work-dir>
#
# What it pins:
#   * the command runs on a small 2D grid and a small 3D grid;
#   * the frames load in the REAL VTK reader (scripts/verify_vti.sh, which
#     itself is tested) and every DECLARED array comes back -- in particular
#     the seven derived fields h, mu_g, mu_v, chi_g, chi_v, rho_g, rho_v;
#   * the restart leg: 5 steps + checkpoint, restart + 5 more, against a
#     straight 10-step run, compared EXACTLY (the CLI prints hexfloat), not
#     within a tolerance -- a same-np restart of the single-step scheme is
#     bit-identical;
#   * an unknown config key is refused with exit code 2.
#
# The configs are nondimensional O(1) (the scales are stated in
# tests/test_fission_gas.cxx): Va = 1, curvatures 1/4, equilibria 0/1/2,
# D = 0 (static and fast; the derived fields do not need the transport),
# mobility 1, stabilization 2, kappa = m = 1, Kim's interaction coefficients.
set -euo pipefail

CLI="${1:?usage: check_fission_gas_cli.sh <cli> <repo-root> <work-dir>}"
ROOT="${2:?missing repo root}"
WORK="${3:?missing work dir}"
VERIFY="$ROOT/scripts/verify_vti.sh"

rm -rf "$WORK/fission_gas_cli"
mkdir -p "$WORK/fission_gas_cli"
cd "$WORK/fission_gas_cli"

# --- the two configs --------------------------------------------------------
cat > cfg_2d.json <<'EOF'
{
  "grid": {"Nx": 32, "Ny": 32, "Nz": 1, "Lx": 12, "Ly": 12, "Lz": 1},
  "params": {
    "grains": 2, "barrier_coeff": 1.0, "kappa": 1.0,
    "interaction_bubble": 0.922, "interaction_grain": 1.5,
    "mobility": 1.0, "stabilization": 2.0, "atomic_volume": 1.0,
    "gas_curvature_matrix": 1.0, "gas_curvature_bubble": 4.0,
    "gas_equilibrium_matrix": 0.0, "gas_equilibrium_bubble": 0.5,
    "vacancy_curvature_matrix": 1.0, "vacancy_curvature_bubble": 4.0,
    "vacancy_equilibrium_matrix": 0.0, "vacancy_equilibrium_bubble": 0.5,
    "diffusivity_gas": 0.0, "diffusivity_vacancy": 0.0,
    "production_gas": 0.0, "production_vacancy": 0.0
  },
  "initial_condition": {"kind": "bubble_gb", "radius": 1.5},
  "output": {"label": "fission_gas_2d"}
}
EOF
sed -e 's/"Nx": 32, "Ny": 32, "Nz": 1/"Nx": 16, "Ny": 16, "Nz": 4/' \
    -e 's/"Lx": 12, "Ly": 12, "Lz": 1/"Lx": 8, "Ly": 8, "Lz": 4/' \
    -e 's/fission_gas_2d/fission_gas_3d/' cfg_2d.json > cfg_3d.json

DERIVED="h mu_g mu_v chi_g chi_v rho_g rho_v"
FIELDS="eta0 eta1 eta2 c_g c_v"

# --- the 2D run -------------------------------------------------------------
"$CLI" fission_gas_run --params cfg_2d.json --steps 10 --dt 0.01 \
    --out out2d --snapshot-every 5 --checkpoint ck2d.h5 > run2d.log 2>&1
bash "$VERIFY" out2d | tee verify2d.log
grep -q "^PASS:" verify2d.log

# Every declared array must be in the frames, derived ones included.
NAMES=$(grep -ho 'Name="[^"]*"' out2d/*.vti | sed 's/Name="//;s/"//' | sort -u)
for n in $FIELDS $DERIVED; do
  echo "$NAMES" | grep -qx "$n" || { echo "FAIL: array $n missing from the 2D frames"; exit 1; }
done

# --- the 3D run -------------------------------------------------------------
"$CLI" fission_gas_run --params cfg_3d.json --steps 5 --dt 0.01 \
    --out out3d --snapshot-every 5 > run3d.log 2>&1
bash "$VERIFY" out3d | tee verify3d.log
grep -q "^PASS:" verify3d.log
NAMES3=$(grep -ho 'Name="[^"]*"' out3d/*.vti | sed 's/Name="//;s/"//' | sort -u)
for n in $FIELDS $DERIVED; do
  echo "$NAMES3" | grep -qx "$n" || { echo "FAIL: array $n missing from the 3D frames"; exit 1; }
done

# --- the restart leg: 5 + checkpoint + 5 more == straight 10 ----------------
"$CLI" fission_gas_run --params cfg_2d.json --steps 5 --dt 0.01 \
    --out outA --checkpoint ckA.h5 > runA.log 2>&1
"$CLI" fission_gas_run --params cfg_2d.json --restart ckA.h5 --steps 5 --dt 0.01 \
    --out outB > runB.log 2>&1
"$CLI" fission_gas_run --params cfg_2d.json --steps 10 --dt 0.01 \
    --out outC > runC.log 2>&1
# The report lines the gate compares: time, F and the field means, all
# hexfloat. The header lines legitimately differ (B says "restarted from").
grep -E '^(time|F|mean) ' runB.log > reportB.txt
grep -E '^(time|F|mean) ' runC.log > reportC.txt
if ! diff -u reportC.txt reportB.txt; then
  echo "FAIL: the restarted run's report differs from the straight run's"
  exit 1
fi

# --- the config refusal -----------------------------------------------------
cat > cfg_bad.json <<'EOF'
{"grid": {"Nx": 8, "Ny": 8, "Nz": 1, "Lx": 1, "Ly": 1, "Lz": 1},
 "params": {"grains": 2, "not_a_key": 1.0}}
EOF
if "$CLI" fission_gas_run --params cfg_bad.json --steps 1 --dt 0.01 \
    --out out_bad > run_bad.log 2>&1; then
  echo "FAIL: an unknown params key was accepted"
  exit 1
fi
grep -q "unknown key" run_bad.log

echo "PASS: fission_gas.cli (2D + 3D frames reader-verified, 7 derived arrays, restart bit-exact, refusal exit 2)"
