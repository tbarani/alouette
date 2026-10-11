#!/usr/bin/env bash
# \file check_gp_fixture.sh
# \brief The specification's grand-potential fixture: valid, and refused for the right reason.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/check_gp_fixture.sh
#
# The test-suite specification's fixture uses UNEQUAL susceptibilities
# (chi_alpha = 0.8, chi_beta = 1.2) deliberately, "to expose coupling mistakes":
# with matched chi the interpolation chi(phi) = h chi_a + (1-h) chi_b is
# invisible, so a bug in it cannot show.
#
# Unequal chi makes the mu operator variable-coefficient, which is milestone M3b.
# So the fixture can be VALIDATED but not yet EMITTED, and this pins both halves:
# the declaration is valid and its pointwise thermodynamics are right, and the
# emission refuses it naming M3b rather than silently producing a model that
# solves the wrong problem.
#
# When M3b lands this test must be INVERTED: the emission should succeed, and
# this becomes the fixture the rest of the suite runs on.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${ALOUETTE_PYTHON:-.spack-env/view/bin/python3}"
if [ ! -x "$PY" ]; then PY=python3; fi
if ! "$PY" -c "import sympy" >/dev/null 2>&1; then
  echo "SKIP: $PY cannot import sympy"
  exit 0
fi

FIX="tests/fixtures/gp_fixture.json"
fails=0

# 1. It validates, and derives the specification's closed forms.
out="$("$PY" tools/codegen_free_energy.py "$FIX" --check 2>&1)" || {
  echo "FAIL: the fixture does not validate"; echo "$out"; exit 1; }
for want in "0.8*mu + 0.62" "1.2*mu + 0.08" "-0.4*mu**2 - 0.62*mu + 0.066" "-0.6*mu**2 - 0.08*mu + 0.014"; do
  if printf '%s' "$out" | grep -qF -- "$want"; then
    echo "  ok    derives $want"
  else
    echo "  FAIL  did not derive $want"; fails=$((fails+1))
  fi
done

# 2. The emission REFUSES it, naming M3b -- not silently, and not for a vague reason.
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
if msg="$("$PY" tools/codegen_free_energy.py "$FIX" "$tmp" 2>&1)"; then
  echo "  FAIL  the emission ACCEPTED an unequal-chi fixture; M3b must have landed"
  echo "        -> invert this test and run the suite on this fixture"
  fails=$((fails+1))
else
  if printf '%s' "$msg" | grep -q "M3b"; then
    echo "  ok    emission refused, naming M3b"
  else
    echo "  FAIL  refused, but without naming M3b: $msg"; fails=$((fails+1))
  fi
fi

echo
if [ "$fails" -ne 0 ]; then echo "FAIL: $fails check(s)"; exit 1; fi
echo "PASS: the specification's fixture validates and reproduces its closed forms;"
echo "      emission is blocked on M3b, by design, with a named reason"
