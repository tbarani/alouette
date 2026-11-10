#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_cli_fft_selection.sh
# \brief The `--fft c2c` selection check: both CLI front ends accept the
#        string `c2c`, and the chosen backend is discriminated through the
#        r2c rank ceiling on a 4x8 grid at np=4 (`{1,4,1}` y-split).
# \author Tommaso Barani
#
# The defect this pins (P4, 2026-11-10): after the r2c default flip, both
# front ends validated `--fft c2c` but never assigned `FftKind::C2C`, so the
# string silently ran r2c. On a 4x8 2D grid the r2c ceiling is
# min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny) = 3, while the c2c cap is
# min(Nx, Ny) = 4. At np=4 the two backends are therefore OBSERVABLE:
#   * `--fft r2c` (and the default, which is still r2c) must refuse with the
#     HeffteBackendR2C ceiling message;
#   * `--fft c2c` must construct the solver and complete.
# A pre-fix binary fails the c2c leg with the r2c refusal.
#
# The first CLI argument is the built `alouette` executable, the second the
# repo root, the third a scratch directory. The optional fourth argument is a
# pre-fix CLI for the negative control; ctest passes none, the P4 verification
# ran it with the baseline worktree's CLI.
#
# Both front ends are discriminated at np=4. The fission_gas_run leg also
# checks that at least one `mean` line is printed: its report now computes the
# per-field mean reductions on every rank and only the printing is rank-0
# guarded, so an np>1 run completes instead of deadlocking after time/F (the
# pre-fix behavior was a rank-0-only MPI_Allreduce).

set -euo pipefail

CLI="${1:?usage: check_cli_fft_selection.sh <cli> <repo-root> <work-dir> [pre-fix-cli]}"
ROOT="${2:?missing repo root}"
WORK="${3:?missing work dir}"
BASELINE="${4:-}"

MPI_LAUNCHER=${MPI_LAUNCHER:-mpirun -x OMP_NUM_THREADS=1}
# CMake passes the configured launcher list with semicolons; accept either
# separator so `mpiexec;-x;OMP_NUM_THREADS=1` and a plain shell list both work.
MPI_LAUNCHER="${MPI_LAUNCHER//;/ }"
read -ra LAUNCH <<< "$MPI_LAUNCHER"

run_mpi4() { "${LAUNCH[@]}" -np 4 "$@"; }

rm -rf "$WORK/cli_fft_selection"
mkdir -p "$WORK/cli_fft_selection"
cd "$WORK/cli_fft_selection"

# A 4x8 2D grid: r2c ceiling 3, c2c cap 4. Both front ends get a 0-step run,
# which is enough to construct the solver (the FFT plan) and print the banner.
cat > pf_4x8.json <<'EOF'
{
  "name": "spinodal_ch",
  "nonconserved": [],
  "conserved": ["phi"],
  "parameters": {"kappa": 0.125, "M": 1.0, "S": 2.0},
  "helmholtz": "(phi**2 - 1)**2 / 4",
  "gradient_coeff": {"phi": "kappa"},
  "mobility": {"phi": "M"},
  "stabilization": {"phi": "S"},
  "grid": {"Nx": 4, "Ny": 8, "Lx": 6.283185307179586,
           "Ly": 6.283185307179586}
}
EOF

cat > fg_4x8.json <<'EOF'
{
  "grid": {"Nx": 4, "Ny": 8, "Nz": 1, "Lx": 8, "Ly": 8, "Lz": 1},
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
  "output": {"label": "fft_disc"}
}
EOF

PF_ARGS=(phase_field_run --model pf_4x8.json --steps 0 --dt 0.05
         --snapshot-every 1000000 --seed 1)
FG_ARGS=(fission_gas_run --params fg_4x8.json --steps 0 --dt 0.05)
R2C_CEILING='HeffteBackendR2C: 4 ranks on a 4x8x1 grid'

# --- 1. positive controls: all three spellings work at np=1 ----------------
for fft in default r2c c2c; do
  extra=()
  [ "$fft" = default ] || extra=(--fft "$fft")
  "$CLI" "${PF_ARGS[@]}" "${extra[@]}" --out "out_pf_${fft}" \
      > "pf_${fft}.log" 2>&1
  grep -q "alouette phase_field_run: model=spinodal_ch grid=4x8" \
      "pf_${fft}.log"
done
echo "ok    phase_field_run accepts default, r2c and c2c at np=1"

for fft in default r2c c2c; do
  extra=()
  [ "$fft" = default ] || extra=(--fft "$fft")
  "$CLI" "${FG_ARGS[@]}" "${extra[@]}" --out "out_fg_${fft}" \
      > "fg_${fft}.log" 2>&1
  grep -q "alouette fission_gas_run: grid=4x8x1" "fg_${fft}.log"
done
echo "ok    fission_gas_run accepts default, r2c and c2c at np=1"

# --- 2. an unknown value is still a usage error -----------------------------
for front in pf fg; do
  if [ "$front" = pf ]; then args=("${PF_ARGS[@]}"); else args=("${FG_ARGS[@]}"); fi
  STATUS=0
  "$CLI" "${args[@]}" --fft bogus --out "out_${front}_bogus" \
      > "${front}_bogus.log" 2>&1 || STATUS=$?
  if [ "$STATUS" -eq 0 ]; then
    echo "FAIL: $front accepted --fft bogus"
    exit 1
  fi
  grep -q "unknown --fft value 'bogus' (expected c2c or r2c)" \
      "${front}_bogus.log"
done
echo "ok    both front ends refuse --fft bogus"

# --- 3. the backend discriminator at np=4 ----------------------------------
# Explicit r2c must hit the r2c ceiling.
STATUS=0
run_mpi4 "$CLI" "${PF_ARGS[@]}" --fft r2c --out out_pf_np4_r2c \
    > pf_np4_r2c.log 2>&1 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  echo "FAIL: explicit --fft r2c accepted a 4x8 grid at np=4"
  exit 1
fi
if ! grep -q 'min(Ny\*Nz, (Nx/2+1)\*Nz, (Nx/2+1)\*Ny) = 3' pf_np4_r2c.log; then
  echo "FAIL: explicit --fft r2c did not print the r2c ceiling (exit $STATUS)"
  cat pf_np4_r2c.log
  exit 1
fi
echo "ok    explicit --fft r2c is refused at np=4 (r2c ceiling = 3)"

# The DEFAULT must still be r2c: same refusal with no --fft flag.
STATUS=0
run_mpi4 "$CLI" "${PF_ARGS[@]}" --out out_pf_np4_default \
    > pf_np4_default.log 2>&1 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  echo "FAIL: the default FFT accepted a 4x8 grid at np=4 (default is not r2c)"
  exit 1
fi
if ! grep -q "$R2C_CEILING" pf_np4_default.log; then
  echo "FAIL: the default FFT did not print the r2c ceiling (exit $STATUS)"
  cat pf_np4_default.log
  exit 1
fi
echo "ok    the default FFT is still r2c (same refusal at np=4)"

# True c2c must construct and complete: c2c's cap is min(Nx, Ny) = 4.
STATUS=0
run_mpi4 "$CLI" "${PF_ARGS[@]}" --fft c2c --out out_pf_np4_c2c \
    > pf_np4_c2c.log 2>&1 || STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "FAIL: explicit --fft c2c was refused at np=4 (exit $STATUS);" \
       "the c2c string is not selecting the c2c backend"
  cat pf_np4_c2c.log
  exit 1
fi
grep -q "alouette phase_field_run: model=spinodal_ch grid=4x8" pf_np4_c2c.log
grep -q "Lyapunov F" pf_np4_c2c.log
if grep -q 'HeffteBackendR2C' pf_np4_c2c.log; then
  echo "FAIL: --fft c2c still constructed the r2c backend"
  exit 1
fi
echo "ok    explicit --fft c2c accepts np=4 (c2c cap = 4)"

# --- 4. the fission_gas_run discriminator at np=4 ---------------------------
# Explicit r2c must hit the r2c ceiling, like the phase-field leg.
STATUS=0
run_mpi4 "$CLI" "${FG_ARGS[@]}" --fft r2c --out out_fg_np4_r2c \
    > fg_np4_r2c.log 2>&1 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  echo "FAIL: fission_gas_run explicit --fft r2c accepted a 4x8 grid at np=4"
  exit 1
fi
if ! grep -q "$R2C_CEILING" fg_np4_r2c.log; then
  echo "FAIL: fission_gas_run --fft r2c did not print the r2c ceiling (exit $STATUS)"
  cat fg_np4_r2c.log
  exit 1
fi
echo "ok    fission_gas_run explicit --fft r2c is refused at np=4"

# The default must still be r2c.
STATUS=0
run_mpi4 "$CLI" "${FG_ARGS[@]}" --out out_fg_np4_default \
    > fg_np4_default.log 2>&1 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  echo "FAIL: fission_gas_run default FFT accepted np=4 (default is not r2c)"
  exit 1
fi
if ! grep -q "$R2C_CEILING" fg_np4_default.log; then
  echo "FAIL: fission_gas_run default FFT did not print the r2c ceiling (exit $STATUS)"
  cat fg_np4_default.log
  exit 1
fi
echo "ok    fission_gas_run default FFT is still r2c (same refusal at np=4)"

# True c2c must construct AND complete the np>1 report: at least one mean
# line proves the per-field reductions no longer deadlock inside rank 0.
STATUS=0
run_mpi4 "$CLI" "${FG_ARGS[@]}" --fft c2c --out out_fg_np4_c2c \
    > fg_np4_c2c.log 2>&1 || STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "FAIL: fission_gas_run --fft c2c was refused at np=4 (exit $STATUS)"
  cat fg_np4_c2c.log
  exit 1
fi
grep -q "alouette fission_gas_run: grid=4x8x1" fg_np4_c2c.log
if ! grep -q '^mean ' fg_np4_c2c.log; then
  echo "FAIL: fission_gas_run np=4 printed no mean line (report deadlock?)"
  cat fg_np4_c2c.log
  exit 1
fi
if grep -q 'HeffteBackendR2C' fg_np4_c2c.log; then
  echo "FAIL: fission_gas_run --fft c2c still constructed the r2c backend"
  exit 1
fi
echo "ok    fission_gas_run --fft c2c accepts np=4 and prints mean lines"

# --- 5. optional negative control: a pre-fix CLI must fail the c2c leg -----
if [ -n "$BASELINE" ]; then
  if [ ! -x "$BASELINE" ]; then
    echo "FAIL: the pre-fix CLI '$BASELINE' is not executable"
    exit 1
  fi
  STATUS=0
  run_mpi4 "$BASELINE" "${PF_ARGS[@]}" --fft c2c \
      --out out_pf_np4_c2c_prefix > pf_np4_c2c_prefix.log 2>&1 || STATUS=$?
  if [ "$STATUS" -eq 0 ]; then
    echo "FAIL: the pre-fix CLI accepted --fft c2c at np=4 (defect absent?)"
    exit 1
  fi
  if ! grep -q "$R2C_CEILING" pf_np4_c2c_prefix.log; then
    echo "FAIL: the pre-fix CLI did not print the r2c ceiling (exit $STATUS)"
    cat pf_np4_c2c_prefix.log
    exit 1
  fi
  echo "ok    negative control: the pre-fix CLI refuses --fft c2c at np=4"
fi

echo "PASS: cli.fft_selection (--fft c2c selects C2C in both front ends; default/r2c unchanged; unknown refused; np=4 discriminated; fission_gas_run np=4 report completes with mean lines)"
