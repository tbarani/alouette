#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_codegen_baseline.sh
# \brief Prove the free-energy codegen still produces byte-identical output.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/check_codegen_baseline.sh            # verify
#   ./scripts/check_codegen_baseline.sh --update   # re-record the baseline
#
# Why this exists. The M3 schema change (docs/DESIGN_M3_GRAND_POTENTIAL.md §5.1)
# adds a `grand_potential` block to the free-energy JSON. The claim that it is
# ADDITIVE -- that the nine existing declarations generate exactly the same code
# they did before -- is the kind of claim that rots: it is true when it is
# written and silently false three commits later. So it is a gate, and this is
# it.
#
# The manifest is a sha256 of every generated file. It is committed
# (tests/reference/codegen_baseline.txt) because the generated sources are not:
# they land in build/generated and are rebuilt every configure.
#
# The generator is deterministic -- verified by generating twice and diffing --
# and embeds no paths, timestamps or version strings, so hashing is stable across
# machines and build directories.
#
# When a codegen change IS intended, re-record with --update and say why in the
# commit. A baseline that gets refreshed without a reason is worse than none:
# it converts a real regression into a green run.
set -euo pipefail

cd "$(dirname "$0")/.."

BASELINE="tests/reference/codegen_baseline.txt"

# Prefer the spack env view's python: it ships py-sympy, which the codegen needs.
PY="${ALOUETTE_PYTHON:-.spack-env/view/bin/python3}"
if [ ! -x "$PY" ]; then
  PY=python3
fi
if ! "$PY" -c "import sympy" >/dev/null 2>&1; then
  echo "SKIP: $PY cannot import sympy; codegen baseline not checked"
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

shopt -s nullglob
jsons=(free_energies/*.json)
if [ ${#jsons[@]} -eq 0 ]; then
  echo "FAIL: no declarations found in free_energies/"
  exit 1
fi

for j in "${jsons[@]}"; do
  # A declaration the generator REFUSES produces no files. That is not a
  # baseline change: the baseline covers the declarations that emit, and a
  # declaration that STOPS emitting shows up as a missing manifest entry below.
  # (The M3 grand-potential declaration is in this state until its Model
  # emission lands.)
  if ! "$PY" tools/codegen_free_energy.py "$j" "$tmp" >/dev/null 2>&1; then
    echo "note: $(basename "$j") is not emitted by the generator (skipped)"
  fi
done

# Glob order is sorted, so the manifest is stable.
cd "$tmp"
actual="$(sha256sum free_energy_*.h free_energy_*.cxx)"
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

if ! diff -u "$BASELINE" <(printf '%s\n' "$actual") >/tmp/codegen_baseline.diff 2>&1; then
  echo "FAIL: generated code CHANGED for existing declarations:"
  sed -n '1,40p' /tmp/codegen_baseline.diff
  echo
  echo "  If this was intended, re-record with --update and say why in the commit."
  echo "  If it was not, the schema change is not additive and must be fixed."
  exit 1
fi

echo "PASS: codegen is byte-identical for all ${#jsons[@]} declarations"
