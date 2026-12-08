#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_gp_fixture.sh
# \brief The specification's grand-potential fixture: valid, and refused for the right reason.
# \author Tommaso Barani

set -euo pipefail
cd "$(dirname "$0")/.."

PY="${ALOUETTE_PYTHON:-.spack-env/view/bin/python3}"
if [ ! -x "$PY" ]; then PY=python3; fi
if ! "$PY" -c "import sympy" >/dev/null 2>&1; then
  echo "SKIP: $PY cannot import sympy"
  exit 77
fi

FIX="free_energies/gp_fixture.json"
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

# 2. The emission SUCCEEDS, with the reference diffusivity Dref = M/min(chi).
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
if "$PY" tools/codegen_free_energy.py "$FIX" "$tmp" >/dev/null 2>&1; then
  echo "  ok    unequal-chi fixture EMITS"
  if grep -q "kDref = 0.0625" "$tmp/free_energy_gp_fixture.cxx"; then
    echo "  ok    reference diffusivity Dref = M/min(chi) = 0.0625"
  else
    echo "  FAIL  Dref is not M/min(chi)"; fails=$((fails+1))
  fi
else
  echo "  FAIL  the emission refused an unequal-chi fixture"; fails=$((fails+1))
fi

echo
if [ "$fails" -ne 0 ]; then echo "FAIL: $fails check(s)"; exit 1; fi
echo "PASS: the specification's unequal-chi fixture validates, reproduces its"
echo "      closed forms, and EMITS with Dref = M/min(chi)"
