#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file bench_r2c.sh
# \brief Worth-it benchmark for the r2c half spectrum (docs/DESIGN_R2C.md §6):
#        wall time and peak RSS of the same runs under --fft c2c vs --fft r2c.
# \author Tommaso Barani

set -euo pipefail

BUILD_DIR=${1:?usage: bench_r2c.sh <build-dir>}
CLI="$BUILD_DIR/src/alouette"
TIME_BIN=/usr/bin/time
command -v "$TIME_BIN" >/dev/null || { echo "missing $TIME_BIN" >&2; exit 1; }
[ -x "$CLI" ] || { echo "missing CLI $CLI (build first)" >&2; exit 1; }

WORK=$(mktemp -d /tmp/opencode/alouette_bench_r2c.XXXXXX)
trap 'rm -rf "$WORK"' EXIT

# Large-grid copy of the CH model (the grid lives in the JSON, not the CLI).
python3 - "$WORK/model.json" <<'PY'
import json, sys
d = json.load(open('free_energies/spinodal_ch.json'))
d['grid'] = {"Nx": 512, "Ny": 512, "Lx": 6.283185307179586, "Ly": 6.283185307179586}
json.dump(d, open(sys.argv[1], 'w'))
PY
MODEL="$WORK/model.json"

STEPS=1000
DT=0.05
SNAP=1000000   # effectively off: this benchmark times compute, not I/O

run_case() {
  local label=$1 np=$2 fft=$3
  local out="$WORK/${label}_${np}_${fft}"
  local tfile="$WORK/${label}_${np}_${fft}.time"
  local launcher=()
  if [ "$np" -gt 1 ]; then
    launcher=(mpirun -x OMP_NUM_THREADS=1 -np "$np")
    [ "$np" -gt 4 ] && launcher+=(--oversubscribe)
  fi
  "$TIME_BIN" -v -o "$tfile" "${launcher[@]}" \
    "$CLI" phase_field_run --model "$MODEL" --steps "$STEPS" --dt "$DT" \
      --snapshot-every "$SNAP" --fft "$fft" --out "$out" >/dev/null 2>"$tfile.stderr" || {
    echo "RUN FAILED: $label np=$np fft=$fft (see $tfile.stderr)" >&2; return 1; }
  local wall rss
  wall=$(awk '/Elapsed \(wall clock\)/{print $NF}' "$tfile")
  rss=$(awk '/Maximum resident set size/{print $NF}' "$tfile")
  printf '%-10s np=%s fft=%-4s wall=%-12s max_rss_kb=%s\n' "$label" "$np" "$fft" "$wall" "$rss"
}

for fft in c2c r2c; do
  for np in 1 4; do
    run_case 2d "$np" "$fft"
  done
done

echo
echo "bar (DESIGN_R2C.md §6): r2c wall <= 0.8 x c2c wall; r2c max_rss <= 0.75 x c2c."
