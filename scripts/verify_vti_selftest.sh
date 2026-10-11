#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file verify_vti_selftest.sh
# \brief Exercise scripts/verify_vti.sh itself, including a negative control.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/verify_vti_selftest.sh <test_io_output-binary> <mpirun> <verify-script>
#
# Why: verify_vti.sh is named as the independent VTK check by several tests and
# by AGENTS.md, but it was never itself tested -- and it turned out to use the
# single-piece reader on parallel .pvti mosaics, so every np>1 frame was
# reported as "READ ERROR" while the files were fine. A verification tool that
# is not verified is worse than no tool: it cries wolf until people ignore it.
#
# This runs the script on a single-rank .vti series and on a parallel .pvti
# mosaic, requires both to PASS, then corrupts a collector and requires the
# script to FAIL -- so the check is known to have teeth.
set -euo pipefail

BIN="${1:?usage: verify_vti_selftest.sh <test_io_output> <mpirun> <verify_vti.sh>}"
MPIRUN="${2:-mpirun}"
VERIFY="${3:?missing verify_vti.sh path}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }

# --- produce a single-rank series and a parallel mosaic ---------------------
"$BIN" "$TMP/np1" >/dev/null
OMP_NUM_THREADS=1 "$MPIRUN" -np 4 "$BIN" "$TMP/np4" >/dev/null

# NOTE: `[[ -f "$dir/"*.pvd ]]` does NOT work -- bash suppresses pathname
# expansion inside [[ ]], so -f receives the literal pattern. Use ls.
ls "$TMP/np1/"*.pvd >/dev/null 2>&1 || fail "np=1 run wrote no .pvd"
ls "$TMP/np4/"*.pvti >/dev/null 2>&1 || fail "np=4 run wrote no .pvti mosaic"

# --- both must verify -------------------------------------------------------
echo "--- single-rank .vti ---"
"$VERIFY" "$TMP/np1" || fail "verify_vti.sh rejected a valid single-rank series"

echo "--- parallel .pvti mosaic ---"
"$VERIFY" "$TMP/np4" || fail "verify_vti.sh rejected a valid parallel mosaic"

# --- negative control: a corrupted mosaic must be REJECTED ------------------
# Shrink one piece's Extent so the pieces no longer cover the WholeExtent. This
# is the failure mode that actually shipped once before (a .pvti whose pieces
# did not tile the grid), and it is exactly what the coverage check is for.
cp -r "$TMP/np4" "$TMP/bad"
PVDIR="$TMP/bad"
for f in "$PVDIR"/*.pvti; do
  sed -i -E 's/(<Piece Extent="0 )([0-9]+)( 0 [0-9]+ 0 0")/\10\3/' "$f"
done
echo "--- corrupted mosaic (must fail) ---"
if "$VERIFY" "$PVDIR" >/dev/null 2>&1; then
  fail "verify_vti.sh ACCEPTED a mosaic whose pieces do not cover the grid --
       the coverage check has no teeth"
fi

echo
echo "PASS: verify_vti.sh accepts valid .vti and .pvti output and rejects a corrupted mosaic"
