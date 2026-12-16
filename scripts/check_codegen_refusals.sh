#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_codegen_refusals.sh
# \brief The grand-potential codegen must REFUSE what it cannot verify.
# \author Tommaso Barani

set -euo pipefail

cd "$(dirname "$0")/.."

PY="${ALOUETTE_PYTHON:-.spack-env/view/bin/python3}"
if [ ! -x "$PY" ]; then
  PY=python3
fi
if ! "$PY" -c "import sympy" >/dev/null 2>&1; then
  echo "SKIP: $PY cannot import sympy; refusals not checked"
  exit 77
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fails=0

# Write a declaration with the given `f` for phase alpha, keeping everything else
# valid, and return the path. The mobility is the optional sixth argument.
mk_case() {
  local out="$1"; shift
  local f_alpha="$1"; shift
  local f_beta="$1"; shift
  local h_alpha="$1"; shift
  local h_beta="$1"; shift
  local mobility="${1:-1.0}"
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
    "mobility": "$mobility"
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

# --- the SP-03 mobility refusals --------------------------------------------
# A mobility EXPRESSION is a new input, so it gets the same treatment as every
# other one: what it cannot verify, it refuses.

# An undeclared name inside the mobility would silently drop a factor.
mk_case "$tmp/mob_typo.json" "(c - ca)**2 / (2*chi)" "(c - cb)**2 / (2*chi)" \
         "$H3" "$H3B" "M0 * (1 - phi)"
expect_refusal "a mobility with an undeclared name is refused" \
               "$tmp/mob_typo.json" "neither the order parameter"

# A negative mobility INVERTS the transport, so it is refused rather than
# carried -- like a non-positive susceptibility.
mk_case "$tmp/mob_neg.json" "(c - ca)**2 / (2*chi)" "(c - cb)**2 / (2*chi)" \
         "$H3" "$H3B" "1 - 3*phi"
expect_refusal "a negative mobility is refused" "$tmp/mob_neg.json" \
               "a mobility must not be"

# And a phi-dependent mobility is ACCEPTED, emitting the POINTWISE path.
mk_case "$tmp/mob_var.json" "(c - ca)**2 / (2*chi)" "(c - cb)**2 / (2*chi)" \
         "$H3" "$H3B" "1 - 0.5*phi**2*(3 - 2*phi)"
if "$PY" tools/codegen_free_energy.py "$tmp/mob_var.json" "$tmp" >/dev/null 2>&1; then
  echo "  ok    a phi-dependent mobility EMITS (the pointwise path)"
else
  echo "  FAIL  a phi-dependent mobility was refused at emission"
  fails=$((fails + 1))
fi
if grep -q "needs_gradients" "$tmp/free_energy_probe.h"; then
  echo "  ok    the variable path declares needs_gradients()"
else
  echo "  FAIL  the emitted variable-mobility model lacks needs_gradients()"
  fails=$((fails + 1))
fi

# --- A07 (the 2026-11-09 audit): the STANDARD path's refusals ----------------
# `--check` used to return before the emitter, so it accepted declarations the
# build then refused, and its coefficient and field-name validation was weaker
# than the grand-potential schema's. These fixtures pin the three gaps, under
# BOTH --check and emission.

# A standard (non-grand-potential) declaration with explicit coefficient maps.
mk_standard_case() {
  local out="$1" noncon="$2" con="$3" helm="$4" grad="$5" mob="$6"
  cat > "$out" <<JSON
{
  "name": "probe_standard",
  "nonconserved": [$noncon],
  "conserved": [$con],
  "parameters": {"kappa": 1.0, "M": 1.0, "S": 2.0},
  "helmholtz": "$helm",
  "gradient_coeff": $grad,
  "mobility": $mob
}
JSON
}

# 1. A disallowed function is refused by the safe AST parser at both
#    validation and emission, and an unsupported SymPy node produced by
#    differentiation (`sign` from `Abs(phi)`) is refused by `to_c` at both.
mk_standard_case "$tmp/std_asin.json" "" '"phi"' "asin(phi)" \
                 '{"phi": "kappa"}' '{"phi": "M"}'
expect_refusal "a disallowed function is refused at validation" \
               "$tmp/std_asin.json" "Disallowed function 'asin'"
expect_emission_refusal "a disallowed function is refused at emission" \
                        "$tmp/std_asin.json" "Disallowed function 'asin'"

mk_standard_case "$tmp/std_sign.json" "" '"phi"' "Abs(phi)" \
                 '{"phi": "kappa"}' '{"phi": "M"}'
expect_refusal "an unsupported expression node is refused at validation" \
               "$tmp/std_sign.json" "unsupported expression node"
expect_emission_refusal "an unsupported expression node is refused at emission" \
                        "$tmp/std_sign.json" "unsupported expression node"

# 2. A negative kappa or mobility turns the implicit linear symbol into an
#    anti-diffusion. Both are named in the one refusal.
mk_standard_case "$tmp/std_negative.json" "" '"phi"' "(phi**2 - 1)**2 / 4" \
                 '{"phi": -1}' '{"phi": -2}'
expect_refusal "a negative kappa and mobility are refused at validation" \
               "$tmp/std_negative.json" "finite and non-negative"
expect_emission_refusal "a negative kappa and mobility are refused at emission" \
                        "$tmp/std_negative.json" "finite and non-negative"

# 3. The same field in both lists used to produce two model fields mapped to
#    one C++ expression.
mk_standard_case "$tmp/std_duplicate.json" '"phi"' '"phi"' \
                 "(phi**2 - 1)**2 / 4" '{"phi": "kappa"}' '{"phi": "M"}'
expect_refusal "a field declared twice is refused at validation" \
               "$tmp/std_duplicate.json" "declared more than once"
expect_emission_refusal "a field declared twice is refused at emission" \
                        "$tmp/std_duplicate.json" "declared more than once"

# 4. Unknown symbol in grand-potential interpolation (even when h_alpha + h_beta == 1).
mk_case "$tmp/interp_typo.json" "(c - ca)**2 / (2*chi)" "(c - cb)**2 / (2*chi)" \
         "phi**3*(10-15*phi+6*phi**2) + typo" \
         "1 - phi**3*(10-15*phi+6*phi**2) - typo"
expect_refusal "an interpolation with an unknown symbol is refused at validation" \
               "$tmp/interp_typo.json" "not declared fields"
expect_emission_refusal "an interpolation with an unknown symbol is refused at emission" \
                        "$tmp/interp_typo.json" "not declared fields"

# 5. Unknown symbol in manufactured source expression.
cat > "$tmp/std_source_typo.json" <<JSON
{
  "name": "probe_standard",
  "nonconserved": [],
  "conserved": ["phi"],
  "parameters": {"kappa": 1.0, "M": 1.0, "S": 2.0},
  "helmholtz": "(phi**2 - 1)**2 / 4",
  "gradient_coeff": {"phi": "kappa"},
  "mobility": {"phi": "M"},
  "source": {"phi": "sin(x) + bad_var"}
}
JSON
expect_refusal "a source with an unknown symbol is refused at validation" \
               "$tmp/std_source_typo.json" "not coordinate symbols"
expect_emission_refusal "a source with an unknown symbol is refused at emission" \
                        "$tmp/std_source_typo.json" "not coordinate symbols"

# 6. Boolean parameter/coefficient must be refused as non-numeric.
cat > "$tmp/std_bool_coeff.json" <<JSON
{
  "name": "probe_standard",
  "nonconserved": [],
  "conserved": ["phi"],
  "parameters": {"kappa": true, "M": 1.0, "S": 2.0},
  "helmholtz": "(phi**2 - 1)**2 / 4",
  "gradient_coeff": {"phi": "kappa"},
  "mobility": {"phi": "M"}
}
JSON
expect_refusal "a boolean coefficient is refused at validation" \
               "$tmp/std_bool_coeff.json" "must be numeric, not bool"
expect_emission_refusal "a boolean coefficient is refused at emission" \
                        "$tmp/std_bool_coeff.json" "must be numeric, not bool"

# 7. Unsafe Python expressions must be refused by the AST allowlist parser in
#    every expression slot (`helmholtz`, `grand_potential.phases.*.f`,
#    `grand_potential.interpolation.*`, `grand_potential.mobility`, `source`).
mk_standard_case "$tmp/unsafe_helm_import.json" "" '"phi"' \
                 "__import__('os').system('echo pwn')" \
                 '{"phi": "kappa"}' '{"phi": "M"}'
expect_refusal "unsafe __import__ call in helmholtz is refused at validation" \
               "$tmp/unsafe_helm_import.json" "Only direct function calls by name are allowed"
expect_emission_refusal "unsafe __import__ call in helmholtz is refused at emission" \
                        "$tmp/unsafe_helm_import.json" "Only direct function calls by name are allowed"

mk_standard_case "$tmp/unsafe_helm_attr.json" "" '"phi"' "phi.__class__" \
                 '{"phi": "kappa"}' '{"phi": "M"}'
expect_refusal "unsafe attribute access in helmholtz is refused at validation" \
               "$tmp/unsafe_helm_attr.json" "Unsupported AST node 'Attribute'"
expect_emission_refusal "unsafe attribute access in helmholtz is refused at emission" \
                        "$tmp/unsafe_helm_attr.json" "Unsupported AST node 'Attribute'"

mk_standard_case "$tmp/unsafe_helm_lambda.json" "" '"phi"' \
                 "(lambda x: x)(phi)" \
                 '{"phi": "kappa"}' '{"phi": "M"}'
expect_refusal "unsafe lambda call in helmholtz is refused at validation" \
               "$tmp/unsafe_helm_lambda.json" "Only direct function calls by name are allowed"
expect_emission_refusal "unsafe lambda call in helmholtz is refused at emission" \
                        "$tmp/unsafe_helm_lambda.json" "Only direct function calls by name are allowed"

mk_case "$tmp/unsafe_gp_phase.json" "__import__('os').system('echo pwn')" \
        "(c - cb)**2 / (2*chi)" "$H3" "$H3B"
expect_refusal "unsafe expression in grand_potential.phases.*.f is refused at validation" \
               "$tmp/unsafe_gp_phase.json" "Only direct function calls by name are allowed"
expect_emission_refusal "unsafe expression in grand_potential.phases.*.f is refused at emission" \
                        "$tmp/unsafe_gp_phase.json" "Only direct function calls by name are allowed"

mk_case "$tmp/unsafe_gp_interp.json" "(c - ca)**2 / (2*chi)" \
        "(c - cb)**2 / (2*chi)" "phi.__class__" "$H3B"
expect_refusal "unsafe expression in grand_potential.interpolation.* is refused at validation" \
               "$tmp/unsafe_gp_interp.json" "Unsupported AST node 'Attribute'"
expect_emission_refusal "unsafe expression in grand_potential.interpolation.* is refused at emission" \
                        "$tmp/unsafe_gp_interp.json" "Unsupported AST node 'Attribute'"

mk_case "$tmp/unsafe_gp_mob.json" "(c - ca)**2 / (2*chi)" \
        "(c - cb)**2 / (2*chi)" "$H3" "$H3B" "(lambda x: x)(phi)"
expect_refusal "unsafe expression in grand_potential.mobility is refused at validation" \
               "$tmp/unsafe_gp_mob.json" "Only direct function calls by name are allowed"
expect_emission_refusal "unsafe expression in grand_potential.mobility is refused at emission" \
                        "$tmp/unsafe_gp_mob.json" "Only direct function calls by name are allowed"

cat > "$tmp/unsafe_gp_barrier.json" <<JSON
{
  "name": "probe",
  "nonconserved": ["phi", "mu"],
  "conserved": [],
  "parameters": {"chi": 0.5, "ca": 0.2, "cb": 0.8},
  "helmholtz": "phi.__class__",
  "grand_potential": {
    "composition_field": "mu",
    "phases": {
      "alpha": {"f": "(c - ca)**2 / (2*chi)"},
      "beta": {"f": "(c - cb)**2 / (2*chi)"}
    },
    "interpolation": {"alpha": "$H3", "beta": "$H3B"},
    "mobility": "1.0"
  }
}
JSON
expect_refusal "unsafe expression in grand_potential barrier is refused at validation" \
               "$tmp/unsafe_gp_barrier.json" "Unsupported AST node 'Attribute'"
expect_emission_refusal "unsafe expression in grand_potential barrier is refused at emission" \
                        "$tmp/unsafe_gp_barrier.json" "Unsupported AST node 'Attribute'"

cat > "$tmp/unsafe_source.json" <<JSON
{
  "name": "probe_standard",
  "nonconserved": [],
  "conserved": ["phi"],
  "parameters": {"kappa": 1.0, "M": 1.0, "S": 2.0},
  "helmholtz": "(phi**2 - 1)**2 / 4",
  "gradient_coeff": {"phi": "kappa"},
  "mobility": {"phi": "M"},
  "source": {"phi": "__import__('os').system('echo pwn')"}
}
JSON
expect_refusal "unsafe expression in source is refused at validation" \
               "$tmp/unsafe_source.json" "Only direct function calls by name are allowed"
expect_emission_refusal "unsafe expression in source is refused at emission" \
                        "$tmp/unsafe_source.json" "Only direct function calls by name are allowed"

echo
if [ "$fails" -ne 0 ]; then
  echo "FAIL: $fails refusal check(s) did not hold"
  exit 1
fi
echo "PASS: codegen accepts the valid declarations and refuses every invalid one"
