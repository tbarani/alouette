#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file check_initial_condition.sh
# \brief The CLI must honour a declaration's `initialCondition`, and REFUSE a bad one.
# \author Tommaso Barani

set -euo pipefail

cd "$(dirname "$0")/.."

BIN="${1:-./build/src/alouette}"
if [ ! -x "$BIN" ]; then
  echo "SKIP: $BIN not built"
  exit 77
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
  "name": "spinodal_ch",
  "nonconserved": [],
  "conserved": ["phi"],
  "parameters": {"kappa": 0.125, "M": 1.0, "S": 2.0},
  "helmholtz": "(phi**2 - 1)**2 / 4",
  "gradientCoeff": {"phi": "kappa"},
  "mobility": {"phi": "M"},
  "stabilization": {"phi": "S"},
  "initialCondition": {"phi": {"kind": "wat", "value": 1.0}}
}
JSON
if msg="$("$BIN" phase_field_run --model "$tmp/bad.json" --steps 1 --dt 0.05 \
           --out "$tmp/b" 2>&1)"; then
  bad "a bad initialCondition kind was ACCEPTED"
else
  if printf '%s' "$msg" | grep -q "unknown kind"; then
    ok "a bad initialCondition kind is refused, naming the cause"
  else
    bad "refused, but the reason does not mention the kind"
    printf '%s\n' "$msg" | sed 's/^/        /'
  fi
fi

# --- 3. a declaration with NO IC keeps the old behaviour --------------------
# spinodal_ch declares none, so it must still reproduce its anchor. The anchor
# is the free energy after 200 steps; its last printed digits are backend
# roundoff (heFFTe+FFTW prints 6.27723884696, heFFTe stock prints
# 6.27723884697; measured cross-backend drift ~2e-12 relative, 2026-12-24),
# so the check is a documented relative tolerance, not a literal string match.
out="$("$BIN" phase_field_run --model free_energies/spinodal_ch.json \
        --steps 200 --dt 0.05 --out "$tmp/c" 2>/dev/null || true)"
f_val="$(printf '%s\n' "$out" | awk '/Lyapunov F/ {print $NF; exit}')"
if awk -v f="$f_val" 'BEGIN { d = f - 6.27723884696; if (d < 0) d = -d;
                              exit !(f != "" && d / 6.27723884696 <= 1e-10) }'; then
  ok "a declaration with no initialCondition is unchanged (F = $f_val, within 1e-10 rel of 6.27723884696)"
else
  bad "a declaration with no initial_condition CHANGED (F = ${f_val:-<unparsed>})"
fi

echo
if [ "$fails" -ne 0 ]; then
  echo "FAIL: $fails initial-condition check(s) did not hold"
  exit 1
fi
echo "PASS: initial conditions are honoured, refused when bad, and absent declarations are unchanged"
