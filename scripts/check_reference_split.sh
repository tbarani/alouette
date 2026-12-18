#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_reference_split.sh
# \brief Spec TI-03: the reference-operator split is exact, so Dref must not matter.
# \author Tommaso Barani

set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${1:-./build/src/alouette}"
if [ ! -x "$BIN" ]; then echo "SKIP: $BIN not built"; exit 77; fi

fails=0
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

field() {  # binary run -> "F mean0 mean1"
  "$BIN" phase_field_run --model "$1" --steps "$2" --dt "$3" --out "$tmp/o" \
    2>/dev/null | awk '/Lyapunov/{f=$NF} /field 1 mean/{m=$(NF-1)} END{printf "%s %s", f, m}'
}

echo "TI-03  reference-operator splitting: the answer must not depend on Dref"
tmax=0.5
prev=""
for dt in 0.1 0.05 0.025 0.0125; do
  n=$(awk -v t="$tmax" -v d="$dt" 'BEGIN{printf "%d", t/d}')
  a=$(field free_energies/gp_fixture.json      "$n" "$dt")
  b=$(field free_energies/gp_fixture_dref.json "$n" "$dt")
  # format in awk: bash printf rejects awk's scientific notation under some
  # locales, and there is no reason to round-trip through two formatters.
  dF=$(awk -v a="${a%% *}" -v b="${b%% *}" \
        'BEGIN{d=(a>b?a-b:b-a); printf "%.6e", d}')
  awk -v dt="$dt" -v a="${a%% *}" -v b="${b%% *}" -v d="$dF" \
      'BEGIN{printf "  dt=%-7s  F(Dref=0.0625)=%-18s F(Dref=0.5)=%-18s |dF|=%s\n", dt, a, b, d}'
  if [ -n "$prev" ]; then
    if awk -v p="$prev" -v c="$dF" 'BEGIN{exit !(c <= p*0.75)}'; then
      echo "        |dF| shrank under refinement (${prev} -> ${dF})"
    else
      echo "        FAIL |dF| did NOT shrink (${prev} -> ${dF})"
      fails=$((fails+1))
    fi
  fi
  prev="$dF"
done

# The k = 0 mode: the composition mean must be identical and unmoved, because
# BOTH terms of the split carry a factor k^2.
a0=$("$BIN" phase_field_run --model free_energies/gp_fixture.json --steps 1 \
      --dt 0.05 --out "$tmp/p" 2>/dev/null | awk '/field 1 mean/{print $(NF-1)}')
a1=$("$BIN" phase_field_run --model free_energies/gp_fixture.json --steps 200 \
      --dt 0.05 --out "$tmp/q" 2>/dev/null | awk '/field 1 mean/{print $(NF-1)}')
if [ "$a0" = "$a1" ]; then
  echo "  ok    composition mean is EXACTLY unmoved (k = 0 untouched): $a0"
else
  echo "  FAIL  composition mean moved: $a0 -> $a1"
  fails=$((fails+1))
fi

echo
if [ "$fails" -ne 0 ]; then echo "FAIL: $fails check(s)"; exit 1; fi
echo "PASS: the reference split is exact -- Dref changes the transient and not the answer,"
echo "      and the composition zero mode is untouched"
