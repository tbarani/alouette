#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_codegen_baseline.sh
# \brief Prove the free-energy codegen still produces byte-identical output.
# \author Tommaso Barani

set -euo pipefail

cd "$(dirname "$0")/.."

BASELINE="tests/reference/codegen_baseline.txt"
EXPECTED_SYMPY_VERSION="1.14.0"

# Prefer the spack env view's python: it ships py-sympy, which the codegen needs.
PY="${ALOUETTE_PYTHON:-.spack-env/view/bin/python3}"
if [ ! -x "$PY" ]; then
  PY=python3
fi
if ! "$PY" -c "import sympy" >/dev/null 2>&1; then
  echo "SKIP: $PY cannot import sympy; codegen baseline not checked"
  exit 77
fi
sympy_ver="$("$PY" -c "import sympy; print(sympy.__version__)")"
if [ "${1:-}" != "--update" ] && [ "${ALOUETTE_CODEGEN_CHECK_ANY_SYMPY:-0}" != "1" ] && [ "$sympy_ver" != "$EXPECTED_SYMPY_VERSION" ]; then
  echo "SKIP: sympy ${sympy_ver} != expected ${EXPECTED_SYMPY_VERSION} (baseline hashes depend on SymPy version; use the Spack view python3 or set ALOUETTE_CODEGEN_CHECK_ANY_SYMPY=1)"
  exit 77
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

shopt -s nullglob
prod_jsons=(free_energies/*.json)
test_jsons=(tests/free_energies/*.json)
if [ ${#prod_jsons[@]} -eq 0 ]; then
  echo "FAIL: no declarations found in free_energies/"
  exit 1
fi
if [ ${#test_jsons[@]} -eq 0 ]; then
  echo "FAIL: no declarations found in tests/free_energies/"
  exit 1
fi
jsons=("${prod_jsons[@]}" "${test_jsons[@]}")

for j in "${jsons[@]}"; do
  # A declaration the generator REFUSES produces no files. That is not a
  # baseline change: the baseline covers the declarations that emit, and a
  # declaration that STOPS emitting shows up as a missing manifest entry below.
  # (The M3 grand-potential declaration is in this state until its Model
  # emission lands.)
  if ! "$PY" tools/codegen_free_energy.py --cuda "$j" "$tmp" >/dev/null 2>&1; then
    echo "note: $(basename "$j") is not emitted by the generator (skipped)"
  fi
done
"$PY" tools/codegen_registry.py --cuda "$tmp" "${prod_jsons[@]}" >/dev/null

# Keep the existing CPU/GPU single-source hash set unchanged.
cd "$tmp"
# Sort deterministically by filename under the C locale: bash glob order is
# locale-dependent (punctuation collation, e.g. '_' vs '.', differs between
# hosts), and the baseline diff must not depend on the machine's LC_COLLATE.
actual="$(sha256sum free_energy_*.h free_energy_*.cxx |
  grep -v '  free_energy_registry\.[hc]' | LC_ALL=C sort -k2)"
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

if ! diff -u "$BASELINE" <(printf '%s\n' "$actual") >"$tmp/codegen_baseline.diff" 2>&1; then
  echo "FAIL: generated code CHANGED for existing declarations:"
  sed -n '1,40p' "$tmp/codegen_baseline.diff"
  echo
  echo "  If this was intended, re-record with --update and say why in the commit."
  echo "  If it was not, the schema change is not additive and must be fixed."
  exit 1
fi

echo "PASS: codegen is byte-identical for all ${#jsons[@]} declarations"
