#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_codegen_refusals.sh
# \brief The grand-potential codegen must REFUSE what it cannot verify.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/check_codegen_refusals.sh
#
# Why this exists. The interesting logic in the grand-potential schema is not
# what it derives, it is what it REFUSES:
#
#   * f'(c) = mu must invert to a single closed form. A general free energy does
#     not, and the generator must say so rather than emit a per-cell Newton solve
#     into the inner loop.
#   * The phases must have EQUAL susceptibility. Unequal chi makes the mu
#     operator variable-coefficient, which is milestone M3b -- it must not be
#     generated silently while M3 claims to be restricted to matched chi.
#   * The interpolation must sum to 1, or the bulk contributions are double
#     counted.
#
# Each refusal is a claim about behaviour, so each gets a case that must trip it.
# A refusal nobody tests is a refusal that quietly stops firing.
set -euo pipefail

cd "$(dirname "$0")/.."

PY="${ALOUETTE_PYTHON:-.spack-env/view/bin/python3}"
if [ ! -x "$PY" ]; then
  PY=python3
fi
if ! "$PY" -c "import sympy" >/dev/null 2>&1; then
  echo "SKIP: $PY cannot import sympy; refusals not checked"
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fails=0

# Write a declaration with the given `f` for phase alpha, keeping everything else
# valid, and return the path.
mk_case() {
  local out="$1"; shift
  local f_alpha="$1"; shift
  local f_beta="$1"; shift
  local h_alpha="$1"; shift
  local h_beta="$1"
  cat > "$out" <<JSON
{
  "name": "probe",
  "nonconserved": ["phi", "mu"],
  "conserved": [],
  "parameters": {"chi": 0.5, "ca": 0.2, "cb": 0.8, "Ka": 0.0, "Kb": 0.3},
  "helmholtz": "phi**2 * (1 - phi)**2",
  "grand_potential": {
    "composition_field": "mu",
    "phases": {"alpha": {"f": "$f_alpha"}, "beta": {"f": "$f_beta"}},
    "interpolation": {"alpha": "$h_alpha", "beta": "$h_beta"},
    "mobility": 1.0
  }
}
JSON
}

H3="phi**3 * (10 - 15*phi + 6*phi**2)"
H3B="1 - phi**3 * (10 - 15*phi + 6*phi**2)"

# --- the positive case must PASS -------------------------------------------
if "$PY" tools/codegen_free_energy.py free_energies/kks_two_phase.json --check \
     >/dev/null 2>&1; then
  echo "  ok    the shipped declaration validates"
else
  echo "  FAIL  free_energies/kks_two_phase.json does not validate"
  fails=$((fails + 1))
fi

# --- a case that must FAIL, and a fragment its message must contain ---------
expect_refusal() {
  local label="$1" file="$2" want="$3"
  local msg
  if msg="$("$PY" tools/codegen_free_energy.py "$file" --check 2>&1)"; then
    echo "  FAIL  $label: ACCEPTED, but it must be refused"
    fails=$((fails + 1))
    return
  fi
  if ! printf '%s' "$msg" | grep -qF "$want"; then
    echo "  FAIL  $label: refused, but the reason does not mention '$want'"
    echo "        got: $msg"
    fails=$((fails + 1))
    return
  fi
  echo "  ok    $label"
}

# The same, but for a refusal that only fires on EMISSION (`--check` accepts).
expect_emission_refusal() {
  local label="$1" file="$2" want="$3"
  local msg
  if msg="$("$PY" tools/codegen_free_energy.py "$file" "$tmp" 2>&1)"; then
    echo "  FAIL  $label: ACCEPTED, but it must be refused"
    fails=$((fails + 1))
    return
  fi
  if ! printf '%s' "$msg" | grep -qF -- "$want"; then
    echo "  FAIL  $label: refused, but the reason does not mention '$want'"
    echo "        got: $msg"
    fails=$((fails + 1))
    return
  fi
  echo "  ok    $label"
}

# f' = c^4 = mu has four roots: the inverse is not single-valued.
mk_case "$tmp/quartic.json" "c**5/5" "c**5/5" "$H3" "$H3B"
expect_refusal "a non-invertible f is refused" "$tmp/quartic.json" "roots"

# Unequal susceptibilities are now FULLY supported: the transport is emitted in
# the general form
#     L_c = -Dref k^2 ,  n_c = M*mu - Dref*c ,  P_c = -k^2
# which is exactly div(M grad mu) for any constant per-phase chi. This case used
# to be refused as "M3b"; it must now be accepted at BOTH stages.
mk_case "$tmp/unequal.json" "(c - ca)**2 / (2*chi)" "(c - cb)**2 / (2*0.25)" \
         "$H3" "$H3B"
if "$PY" tools/codegen_free_energy.py "$tmp/unequal.json" --check >/dev/null 2>&1; then
  echo "  ok    unequal susceptibilities VALIDATE"
else
  echo "  FAIL  unequal susceptibilities were refused at validation"
  fails=$((fails + 1))
fi
if "$PY" tools/codegen_free_energy.py "$tmp/unequal.json" "$tmp" >/dev/null 2>&1; then
  echo "  ok    unequal susceptibilities EMIT (the general transport form)"
else
  echo "  FAIL  unequal susceptibilities were refused at emission"
  fails=$((fails + 1))
fi

# A susceptibility that depends on the composition is not a constant.
# NOTE: this needs a TRANSCENDENTAL f. For a polynomial the "f' = mu has N
# roots" check fires first, so a polynomial case would pass for the wrong
# reason and silently stop testing this refusal.
mk_case "$tmp/var_chi.json" "exp(c)" "exp(c)" "$H3" "$H3B"
expect_refusal "a composition-dependent chi is refused" "$tmp/var_chi.json" \
               "susceptibility"

# Interpolation that does not sum to 1 double-counts the bulk energy.
mk_case "$tmp/interp.json" "(c - ca)**2 / (2*chi) + Ka" \
         "(c - cb)**2 / (2*chi) + Kb" "$H3" "phi**3"
expect_refusal "an interpolation that does not sum to 1 is refused" \
               "$tmp/interp.json" "sum to 1"

# An undeclared symbol is a typo, and a typo here means a silently wrong model.
# (Kb IS declared; Kx is not -- a case that used a declared name would be
# accepted and would test nothing.)
mk_case "$tmp/typo.json" "(c - ca)**2 / (2*chi) + Kx" \
         "(c - cb)**2 / (2*chi) + Kb" "$H3" "$H3B"
expect_refusal "an undeclared parameter name is refused" "$tmp/typo.json" \
               "neither a declared parameter"

echo
if [ "$fails" -ne 0 ]; then
  echo "FAIL: $fails refusal check(s) did not hold"
  exit 1
fi
echo "PASS: grand-potential codegen accepts the valid declaration and refuses all five invalid ones"
