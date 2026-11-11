#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_pore_migration_cli.sh
# \brief The M-c `pore_migration_run` command end to end
#        (docs/DESIGN_PORE_MIGRATION.md section 10).
# \author Tommaso Barani
#
# A tiny SI case (64 x 128, eps/dy = 6.4) run from a flat params JSON; the
# frames are checked with the REAL VTK reader, every declared array (derived
# ones included) must be present, and an unknown key must be refused with exit
# 2 and the key's name on stderr (the fission_gas contract).

set -euo pipefail

CLI="${1:?usage: check_pore_migration_cli.sh <cli> <repo-root> <work-dir>}"
ROOT="${2:?missing repo root}"
WORK="${3:?missing work dir}"

# Resolve the three paths BEFORE the `cd` below: the arg contract accepts
# relative paths, and a relative CLI would otherwise be re-read against the
# work directory and fail with "command not found".
CLI="$(cd "$(dirname "$CLI")" && pwd)/$(basename "$CLI")"
ROOT="$(cd "$ROOT" && pwd)"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
VERIFY="$ROOT/scripts/verify_vti.sh"

LX="2.0e-5"
LY="4.0e-5"

rm -rf "$WORK/pore_migration_cli"
mkdir -p "$WORK/pore_migration_cli"
cd "$WORK/pore_migration_cli"

# --- the config -------------------------------------------------------------
# The coefficients are pinned rather than inherited, so a default change in
# sloth_parameters() cannot silently move what this check exercises. The
# JSON's `steps`, `snapshot_every` and `out` are deliberately NOT what the run
# uses: the command line overrides them, and the two-frame assertion plus the
# reader run are what prove the flags won.
#
# THE TIME STEP IS INSIDE THE MEASURED EXPLICIT STABILITY WINDOW.
# SLOTH's reference run solves this case with an implicit Newton step at
# dt = 1e-9 s. This scheme treats the phi-rho coupling EXPLICITLY, so it needs
# its own step; dt = 1e-9 s is outside its bound and the model refuses.
#
# Measured 2026-11-10, post-fix-9 source, this 64x128 SI config, 40 steps each:
#   dt=1e-9, substeps 4/8/16/32 -> refuses at step 4/3/2/2
#   dt=3e-10, substeps 4/8      -> refuses at step 6/5
#   dt=1e-10, substeps 4/8      -> refuses at step 11/10
#   dt=3e-11, substeps 4/8      -> refuses at step 29/28
#   dt=1e-11, substeps 4/8      -> survives all 40 (substeps 4 then survives
#                                  80 and refuses at 90, t ~ 9e-10 s)
# Substepping does NOT widen the window: the growth is per unit TIME (the step
# factor tends to exp(lambda dt)), so only dt moves it. Pre-fix-9 the rho
# source double-counted the latent term and closed a growing mode at
# 8.78e8 1/s at 2000 K; the corrected source is restoring, and what remains is
# the explicit coupling's own window.
#
# dt = 1e-12 with 4 substeps is one decade inside the largest surviving value
# at THIS grid, and it is the step the example's 320x640 grid needs too
# (eps/dx = 3.2 there, a coarser interface, measured window ~1.3e-10 s), so
# the two drivers share one pin. Four steps at 1e-12 span 4e-12 s, a 200x
# margin in time against the measured 9e-10 s refusal at this grid.
cat > cfg.json <<EOF
{
  "nx": 64, "ny": 128,
  "lx": ${LX}, "ly": ${LY},
  "radius": 5.0e-6, "thickness": 2.0e-6,
  "sigma": 0.57, "mobility": 0.125,
  "temp_ref": 2000.0, "grad_temp": 1.0e5,
  "steps": 1, "dt": 1.0e-12, "substeps": 4, "snapshot_every": 1,
  "out": "out_json"
}
EOF

FIELDS="phi T rho"
DERIVED="psi mu rho_eq chi M_psi"

# The frame-zero constitutive tripwire. `init_state` lays `rho` on
# `rho_eq(phi, Theta)` (Theta = the physical temperature), so the model's own
# inversion must return psi_eq pointwise to roundoff; the CLI reports the
# global max |psi - psi_eq| as `IC departure`. A run whose rho was laid on the
# WRONG temperature (T_periodic instead of Theta: the affine-mode mistake the
# rho frame cannot show) reports a large value here, and this check fails.
check_ic_departure() {
  local log="$1"
  local label="$2"
  local value
  value=$(sed -n 's/^  IC departure *= *//p' "$log" | head -1 | cut -d' ' -f1)
  if [ -z "$value" ]; then
    echo "FAIL: the $label run did not report the IC departure"
    exit 1
  fi
  if ! awk -v v="$value" 'BEGIN { exit !(v <= 1e-12) }'; then
    echo "FAIL: the $label run's frame-zero |psi - psi_eq| = $value exceeds" \
         "roundoff (the initial rho was laid down at the wrong temperature)"
    exit 1
  fi
  echo "OK: $label IC departure = $value"
}

# --- the run ----------------------------------------------------------------
# --steps 4 wins over the JSON's 1 and --snapshot-every 2 over its 1 (the JSON
# alone would write one frame from one step), --out out over "out_json".
"$CLI" pore_migration_run --params cfg.json --steps 4 --snapshot-every 2 \
    --out out > run.log 2>&1
grep -q "^alouette pore_migration_run: grid=64x128" run.log
check_ic_departure run.log "frozen"

bash "$VERIFY" out | tee verify.log
grep -q "^PASS:" verify.log

# Every declared array must be in the frames, derived ones included.
NAMES=$(grep -ho 'Name="[^"]*"' out/*.vti | sed 's/Name="//;s/"//' | sort -u)
for n in $FIELDS $DERIVED; do
  echo "$NAMES" | grep -qx "$n" || {
    echo "FAIL: array $n missing from the frames"
    exit 1
  }
done

# steps = 4, snapshot_every = 2: exactly two frames, and both are files.
FRAMES=$(ls out/*.vti | wc -l)
if [ "$FRAMES" -ne 2 ]; then
  echo "FAIL: expected 2 frames, found $FRAMES"
  exit 1
fi

# --- the rank-0 report ------------------------------------------------------
grep -q "^  mean phi" run.log
grep -q "^  mean T" run.log
grep -q "^  mean rho" run.log
grep -q "^  pore centroid" run.log
grep -q "^  output" run.log

# The initial state is the relaxed pore, so the mean order parameter sits
# strictly inside (0, 1): a constant field would mean the IC never ran.
MEAN_PHI=$(sed -n 's/^  mean phi *= *//p' run.log)
if ! awk -v m="$MEAN_PHI" 'BEGIN { exit !(m > 0.0 && m < 1.0) }'; then
  echo "FAIL: mean phi = $MEAN_PHI is not inside (0, 1)"
  exit 1
fi

# The pore is centred on the box, and four steps cannot move it by a percent.
CENTROID=$(grep -m1 "^  pore centroid  = (" run.log || true)
if [ -z "$CENTROID" ]; then
  echo "FAIL: the pore centroid was not reported"
  exit 1
fi
CX=$(printf '%s\n' "$CENTROID" | sed -E 's/.*\(([^,]+), ([^)]+)\).*/\1/')
CY=$(printf '%s\n' "$CENTROID" | sed -E 's/.*\(([^,]+), ([^)]+)\).*/\2/')
if ! awk -v cx="$CX" -v cy="$CY" -v lx="$LX" -v ly="$LY" 'BEGIN {
      dx = cx - 0.5 * lx; if (dx < 0) dx = -dx;
      dy = cy - 0.5 * ly; if (dy < 0) dy = -dy;
      exit !(dx <= 0.01 * lx && dy <= 0.01 * ly)
    }'; then
  echo "FAIL: the pore centroid ($CX, $CY) is not the box centre"
  exit 1
fi

# --- the evolving-temperature smoke (M-d phase 1) ---------------------------
# A free-mean (imposed_gradient = 0, E = 0) conduction run on the same small SI
# grid: evolve_temperature on, 4 steps at 1e-12. The frames must pass the real
# reader and carry no non-finite value, and the run must report a positive mean
# T. (The model itself refuses a non-positive temperature or a non-finite state
# in every cell loop, so a zero exit already means the evolved state stayed
# admissible; the payload grep is the frame-level confirmation.)
cat > cfg_thermal.json <<EOF
{
  "nx": 64, "ny": 128,
  "lx": ${LX}, "ly": ${LY},
  "radius": 5.0e-6, "thickness": 2.0e-6,
  "sigma": 0.57, "mobility": 0.125,
  "temp_ref": 2000.0, "grad_temp": 1.0e5,
  "evolve_temperature": true, "imposed_gradient": 0.0,
  "steps": 4, "dt": 1.0e-12, "substeps": 4, "snapshot_every": 2,
  "out": "out_thermal"
}
EOF
"$CLI" pore_migration_run --params cfg_thermal.json > run_thermal.log 2>&1
grep -q "^alouette pore_migration_run: grid=64x128" run_thermal.log
check_ic_departure run_thermal.log "free-mean (E = 0)"
bash "$VERIFY" out_thermal | tee verify_thermal.log
grep -q "^PASS:" verify_thermal.log
if grep -Eio '(^|[^a-z])(nan|[-+]?inf)([^a-z]|$)' out_thermal/*.vti > /dev/null; then
  echo "FAIL: a non-finite value reached the evolving-temperature frames"
  exit 1
fi
MEAN_T=$(sed -n 's/^  mean T *= *//p' run_thermal.log)
if ! awk -v m="$MEAN_T" 'BEGIN { exit !(m > 0.0) }'; then
  echo "FAIL: mean T = $MEAN_T is not positive"
  exit 1
fi

# --- the coupled held-gradient (affine) smoke -------------------------------
# DESIGN section 11 item 10's hook: with evolve_temperature and a non-zero
# imposed_gradient the model forms Theta = T_periodic - G (y - Ly/2) from the
# caller-owned geometry, and the CLI supplies that geometry from the grid
# (including each rank's own local y origin). This is an O(1) coefficient set
# on a 2 pi box with live dynamics (mobility and D_v > 0), two steps at
# dt = 1e-4; the run must exit 0, print the affine banner, write a frame that
# passes the real VTK reader, and the frame must carry the derived Theta
# array (the physical temperature, added by the affine mode).
cat > cfg_affine.json <<EOF
{
  "nx": 64, "ny": 64,
  "lx": 6.283185307179586, "ly": 6.283185307179586,
  "radius": 0.7, "thickness": 0.15,
  "sigma": 1.0, "mobility": 1.0,
  "rhos": 1.0, "rhos_tilde": 1.0e-3,
  "diffusivity_vapor": 1.0, "xi": 1.0, "curvature_ratio": 1.0e4,
  "p0": 1.0, "evap_enthalpy": 1.0,
  "temp_ref": 1.0, "grad_temp": 0.05,
  "kappa_s": 2.25, "kappa_g": 0.63, "cp_s": 1.0, "cp_g": 1.0,
  "evolve_temperature": true, "imposed_gradient": 0.05,
  "steps": 2, "dt": 1.0e-4, "substeps": 1, "snapshot_every": 1,
  "out": "out_affine"
}
EOF
"$CLI" pore_migration_run --params cfg_affine.json > run_affine.log 2>&1
grep -q "^alouette pore_migration_run: grid=64x64" run_affine.log
check_ic_departure run_affine.log "affine (Theta IC)"
grep -q "^  held gradient   = E = (0, -0.05, 0)" run_affine.log
bash "$VERIFY" out_affine | tee verify_affine.log
grep -q "^PASS:" verify_affine.log
AFFINE_NAMES=$(grep -ho 'Name="[^"]*"' out_affine/*.vti | sed 's/Name="//;s/"//' | sort -u)
echo "$AFFINE_NAMES" | grep -qx "Theta" || {
  echo "FAIL: the affine frame is missing the derived Theta array"
  exit 1
}
if grep -Eio '(^|[^a-z])(nan|[-+]?inf)([^a-z]|$)' out_affine/*.vti > /dev/null; then
  echo "FAIL: a non-finite value reached the affine frames"
  exit 1
fi

# --- the unknown-key refusal ------------------------------------------------
cat > cfg_bad.json <<'EOF'
{"nx": 16, "ny": 16, "lx": 1.0e-5, "ly": 1.0e-5, "not_a_key": 1.0}
EOF
STATUS=0
"$CLI" pore_migration_run --params cfg_bad.json --steps 1 --out out_bad \
    > run_bad.log 2>&1 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  echo "FAIL: an unknown params key was accepted"
  exit 1
fi
if [ "$STATUS" -ne 2 ]; then
  echo "FAIL: the unknown-key refusal exited $STATUS, expected 2"
  exit 1
fi
grep -q "unknown key 'not_a_key'" run_bad.log

# --- the unknown-argument refusal (the shared front-end contract) -----------
STATUS=0
"$CLI" pore_migration_run --params cfg.json --not-a-real-flag \
    > run_arg.log 2>&1 || STATUS=$?
if [ "$STATUS" -ne 2 ]; then
  echo "FAIL: an unknown argument exited $STATUS, expected 2"
  exit 1
fi
grep -q "unknown argument '--not-a-real-flag'" run_arg.log
grep -q "usage: alouette pore_migration_run" run_arg.log

# --- the strict numeric parsing ---------------------------------------------
# `--steps garbage` used to parse as 0 through atol; it must exit 2 and name
# the flag (the fission_gas contract), not run a zero-step job.
STATUS=0
"$CLI" pore_migration_run --params cfg.json --steps garbage \
    > run_parse.log 2>&1 || STATUS=$?
if [ "$STATUS" -ne 2 ]; then
  echo "FAIL: --steps garbage exited $STATUS, expected 2"
  exit 1
fi
grep -q "expected an integer" run_parse.log
grep -q -- "--steps" run_parse.log

# --- the geometry refusal ----------------------------------------------------
# radius 2.5e-6 in a 1e-5 box needs the pore centred (2R = Lx/2): a centre at
# 1e-6 leaves less than one radius of collar and would wrap the pore.
cat > cfg_geom.json <<'EOF'
{"nx": 16, "ny": 16, "lx": 1.0e-5, "ly": 1.0e-5, "radius": 2.5e-6,
 "center_x": 1.0e-6, "center_y": 5.0e-6}
EOF
STATUS=0
"$CLI" pore_migration_run --params cfg_geom.json --steps 1 --out out_geom \
    > run_geom.log 2>&1 || STATUS=$?
if [ "$STATUS" -ne 2 ]; then
  echo "FAIL: the off-centre pore exited $STATUS, expected 2"
  exit 1
fi
grep -q "center_x" run_geom.log
grep -q "collar" run_geom.log

# --- the ramp-profile centre refusal ----------------------------------------
# The ramp T0 is built about Ly/2 (PoreMigration::initial_temperature has no
# centre argument), so an off-centre pore would see the collar's turnaround
# rather than the advertised 2 R grad_temp loading. The pair is a config error
# (exit 2, the reason on stderr); the centred ramp is the legal configuration
# and must still run.
cat > cfg_ramp_off.json <<EOF
{
  "nx": 64, "ny": 128,
  "lx": ${LX}, "ly": ${LY},
  "radius": 5.0e-6, "thickness": 2.0e-6,
  "center_y": 1.5e-5, "t_profile": "ramp",
  "temp_ref": 2000.0, "grad_temp": 1.0e5,
  "steps": 1, "dt": 1.0e-12, "substeps": 4, "snapshot_every": 0
}
EOF
STATUS=0
"$CLI" pore_migration_run --params cfg_ramp_off.json --out out_ramp_off \
    > run_ramp_off.log 2>&1 || STATUS=$?
if [ "$STATUS" -ne 2 ]; then
  echo "FAIL: an off-centre ramp exited $STATUS, expected 2"
  exit 1
fi
grep -q "t_profile = \"ramp\" requires center_y" run_ramp_off.log
grep -q "Ly/2" run_ramp_off.log

cat > cfg_ramp.json <<EOF
{
  "nx": 64, "ny": 128,
  "lx": ${LX}, "ly": ${LY},
  "radius": 5.0e-6, "thickness": 2.0e-6,
  "t_profile": "ramp",
  "temp_ref": 2000.0, "grad_temp": 1.0e5,
  "steps": 1, "dt": 1.0e-12, "substeps": 4, "snapshot_every": 0
}
EOF
"$CLI" pore_migration_run --params cfg_ramp.json --out out_ramp \
    > run_ramp.log 2>&1
grep -q "^alouette pore_migration_run: grid=64x128" run_ramp.log
check_ic_departure run_ramp.log "ramp"
grep -q "^  T profile       = ramp:" run_ramp.log

echo "PASS: pore_migration.cli (2 frames reader-verified, 3 fields + 5 derived arrays, centroid at the box centre, the frame-zero IC departure at roundoff in the frozen, free-mean, affine and ramp runs, the evolving-T smoke reader-verified and finite, the affine held-gradient smoke reader-verified with the derived Theta array, unknown key and unknown argument refused with exit 2, junk --steps refused with exit 2, off-centre pore refused with exit 2, off-centre ramp refused with exit 2 and a centred ramp runs)"
