#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_fission_gas_baseline.sh
# \brief Prove the fission-gas generators still produce byte-identical output.
# \author Tommaso Barani

set -euo pipefail

cd "$(dirname "$0")/.."

BASELINE="tests/reference/fission_gas_baseline.txt"

# Prefer the spack env view's python: it ships py-sympy, which the codegen
# needs.
PY="${ALOUETTE_PYTHON:-.spack-env/view/bin/python3}"
if [ ! -x "$PY" ]; then
  PY=python3
fi
if ! "$PY" -c "import sympy" >/dev/null 2>&1; then
  echo "SKIP: $PY cannot import sympy; fission-gas baseline not checked"
  exit 77
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

"$PY" tools/codegen_fission_gas_thermodynamics.py \
      "$tmp/fission_gas_thermodynamics.h"
"$PY" tools/codegen_fission_gas_interpolation.py \
      "$tmp/fission_gas_interpolation.h"

cd "$tmp"
actual="$(sha256sum fission_gas_thermodynamics.h fission_gas_interpolation.h)"
cd - >/dev/null

if [ "${1:-}" = "--update" ]; then
  printf '%s\n' "$actual" > "$BASELINE"
  echo "recorded $(printf '%s\n' "$actual" | wc -l) file hashes in $BASELINE"
  exit 0
fi

if [ ! -f "$BASELINE" ]; then
  echo "FAIL: $BASELINE is missing. Record it with --update."
  exit 1
fi

if ! diff -u "$BASELINE" <(printf '%s\n' "$actual") \
     >/tmp/fission_gas_baseline.diff 2>&1; then
  echo "FAIL: the generated fission-gas headers CHANGED:"
  sed -n '1,40p' /tmp/fission_gas_baseline.diff
  echo
  echo "  If this was intended, re-record with --update and say why in the"
  echo "  commit. If it was not, the codegen is not additive and must be fixed."
  exit 1
fi

echo "PASS: the fission-gas codegen is byte-identical"
