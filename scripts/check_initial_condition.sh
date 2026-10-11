#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_initial_condition.sh
# \brief The CLI must honour a declaration's `initial_condition`, and REFUSE a bad one.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/check_initial_condition.sh <alouette-binary>
#
# Why this exists. The CLI's generic default fills EVERY field with noise, so a
# grand-potential run started at c ~ 0 when the physical composition is ~0.75:
# it ran, converged, and looked plausible while simulating nothing. Nothing
# failed -- the result was simply wrong. The initial condition is physics, so it
# now lives in the free-energy JSON, and this checks both halves:
#
#   * a declaration that declares one gets it (the field means match);
#   * a declaration that declares a BAD one is refused with a clear reason,
#     rather than silently falling back to noise;
#   * a declaration that declares NOTHING keeps the old behaviour, so existing
#     declarations are unaffected.
set -euo pipefail

cd "$(dirname "$0")/.."

BIN="${1:-./build/src/alouette}"
if [ ! -x "$BIN" ]; then
  echo "SKIP: $BIN not built"
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fails=0
ok()   { echo "  ok    $1"; }
bad()  { echo "  FAIL  $1"; fails=$((fails + 1)); }

# --- 1. a declared IC is honoured -------------------------------------------
# kks_two_phase declares phi = 0.5 (+noise) and c = 0.75 uniform.
out="$("$BIN" phase_field_run --model free_energies/kks_two_phase.json \
        --steps 1 --dt 0.05 --out "$tmp/a" 2>/dev/null || true)"
if printf '%s' "$out" | grep -q "field 1 mean    = 0.75"; then
  ok "a declared uniform composition is seeded (c = 0.75)"
else
  bad "the declared composition was NOT seeded"
  printf '%s\n' "$out" | sed 's/^/        /'
fi

# --- 2. a bad kind is REFUSED, not silently defaulted -----------------------
cat > "$tmp/bad.json" <<'JSON'
{
  "name": "double_well_ch",
  "nonconserved": [],
  "conserved": ["phi"],
  "parameters": {"kappa": 1.0, "M": 1.0, "S": 4.0},
  "helmholtz": "(phi**2 - 1)**2 / 4",
  "gradient_coeff": {"phi": "kappa"},
  "mobility": {"phi": "M"},
  "stabilization": {"phi": "S"},
  "initial_condition": {"phi": {"kind": "wat", "value": 1.0}}
}
JSON
if msg="$("$BIN" phase_field_run --model "$tmp/bad.json" --steps 1 --dt 0.05 \
           --out "$tmp/b" 2>&1)"; then
  bad "a bad initial_condition kind was ACCEPTED"
else
  if printf '%s' "$msg" | grep -q "unknown kind"; then
    ok "a bad initial_condition kind is refused, naming the cause"
  else
    bad "refused, but the reason does not mention the kind"
    printf '%s\n' "$msg" | sed 's/^/        /'
  fi
fi

# --- 3. a declaration with NO IC keeps the old behaviour --------------------
# spinodal_ch declares none, so it must still reproduce its anchor.
out="$("$BIN" phase_field_run --model free_energies/spinodal_ch.json \
        --steps 200 --dt 0.05 --out "$tmp/c" 2>/dev/null || true)"
if printf '%s' "$out" | grep -q "6.27723884696"; then
  ok "a declaration with no initial_condition is unchanged (F = 6.27723884696)"
else
  bad "a declaration with no initial_condition CHANGED"
fi

echo
if [ "$fails" -ne 0 ]; then
  echo "FAIL: $fails initial-condition check(s) did not hold"
  exit 1
fi
echo "PASS: initial conditions are honoured, refused when bad, and absent declarations are unchanged"
