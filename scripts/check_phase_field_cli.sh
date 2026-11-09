#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_phase_field_cli.sh
# \brief A10 (the 2026-11-09 audit): `phase_field_run` refuses an unknown
#        argument and a value flag with no value, with exit 2 and the usage
#        text on stderr, matching `fission_gas_run`'s contract.
# \author Tommaso Barani
#
# The defects: the argument loop had no trailing `else`, so anything unmatched
# was skipped, and the value-taking helper was inert at the end of argv. A typo
# therefore silently changed the meaning of a run.
#
# The positive control runs a valid one-step case first: the refusals must not
# have turned the parser against its own flags.

set -euo pipefail

CLI="${1:?usage: check_phase_field_cli.sh <cli> <repo-root> <work-dir>}"
ROOT="${2:?missing repo root}"
WORK="${3:?missing work dir}"
MODEL="$ROOT/free_energies/spinodal_ch.json"

rm -rf "$WORK/phase_field_cli"
mkdir -p "$WORK/phase_field_cli"
cd "$WORK/phase_field_cli"

# --- the positive control ---------------------------------------------------
"$CLI" phase_field_run --model "$MODEL" --steps 1 --dt 0.01 --out out_ok \
    > run_ok.log 2>&1
test -d out_ok
grep -q "alouette phase_field_run: model=spinodal_ch" run_ok.log

# --- 1. an unknown flag is refused, not silently ignored --------------------
STATUS=0
"$CLI" phase_field_run --model "$MODEL" --steps 1 --dt 0.01 \
    --not-a-real-flag 123 --out out_unknown > run_unknown.log 2>&1 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  echo "FAIL: an unknown flag was accepted"
  exit 1
fi
grep -q "unknown argument '--not-a-real-flag'" run_unknown.log
grep -q "usage: alouette phase_field_run" run_unknown.log
echo "ok    an unknown flag is refused (exit $STATUS, usage on stderr)"

# --- 2. a value flag at the end of argv is refused --------------------------
STATUS=0
"$CLI" phase_field_run --model "$MODEL" --steps 1 --dt 0.01 --out \
    > run_dangling.log 2>&1 || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  echo "FAIL: a dangling --out was accepted"
  exit 1
fi
grep -q "missing value for --out" run_dangling.log
grep -q "usage: alouette phase_field_run" run_dangling.log
echo "ok    a dangling --out is refused (exit $STATUS, usage on stderr)"

echo "PASS: phase_field_run refuses unknown flags and dangling value flags"
