#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file check_m3_io_pa.sh
# \brief Spec §11 IO-01/IO-02 and PA-01/PA-02, on the grand-potential fixture.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/check_m3_io_pa.sh [alouette-binary]
#
# IO-01  checkpoint/reload the authoritative fields and the required parameters,
#        and RECONSTRUCT THE DERIVED FIELD after the reload. The derived field
#        is the whole point for this model: it evolves the composition, so mu is
#        not stored -- it is recovered from (phi, c). If the recovery is wrong
#        after a restart, the run continues with a different chemical potential
#        than the one it stopped with, and nothing else would notice.
# IO-02  restarted versus uninterrupted evolution.
# PA-01  equivalent solution across MPI rank counts.
# PA-02  correct uneven decomposition: np = 3 on a 64x64 grid does not divide.
#
# The specification asks for numerical tolerances rather than bitwise equality
# "across different reductions/backends". Within ONE rank count the default
# single-step scheme restarts bit-for-bit (the ABM history is deliberately not
# stored), so np=1 is required to be EXACT; across rank counts the reduction
# order differs, so a tolerance is used.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${1:-./build/src/alouette}"
if [ ! -x "$BIN" ]; then echo "SKIP: $BIN not built"; exit 0; fi

MODEL=free_energies/gp_fixture.json
fails=0
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

# Run and report "F | field1 mean | derived mu mean", or fail loudly.
run() {  # np steps dt out [extra args...]
  local np="$1" steps="$2" dt="$3" out="$4"; shift 4
  local log="$tmp/log.$np.$$"
  if ! OMP_NUM_THREADS=1 mpirun --oversubscribe -np "$np" \
       "$BIN" phase_field_run --model "$MODEL" --steps "$steps" --dt "$dt" \
       --out "$out" "$@" >"$log" 2>&1; then
    echo "RUN FAILED (np=$np):"; tail -5 "$log"; exit 1
  fi
  awk '/Lyapunov/{f=$NF} /field 1 mean/{m=$(NF-1)} /derived mu/{d=$NF}
       END{printf "%s %s %s", f, m, d}' "$log"
}

# The diagnostics must appear EXACTLY ONCE, whatever the rank count: they are
# global reductions, and a duplicated report is unusable for anything parsing it.
for np in 1 2 3; do
  n=$(OMP_NUM_THREADS=1 mpirun --oversubscribe -np "$np" "$BIN" \
        phase_field_run --model "$MODEL" --steps 4 --dt 0.05 \
        --out "$tmp/dup$np" 2>/dev/null | grep -c "Lyapunov F")
  if [ "$n" = "1" ]; then
    echo "  ok    np=$np reports the diagnostics exactly once"
  else
    echo "  FAIL  np=$np reported $n times"; fails=$((fails+1))
  fi
done

echo
echo "PA-01/PA-02  equivalent solution across rank counts (np=3 is UNEVEN on 64)"
ref=""
for np in 1 2 3; do
  got=$(run "$np" 20 0.05 "$tmp/pa$np")
  printf "  np=%d  F=%s  mean(c)=%s  mean(mu)=%s\n" "$np" $got
  if [ -z "$ref" ]; then
    ref="$got"
  else
    if awk -v a="$ref" -v b="$got" 'BEGIN{
          split(a,x," "); split(b,y," ");
          d=(x[1]>y[1]?x[1]-y[1]:y[1]-x[1]);
          exit !(d <= 1e-12 * (x[1]<0?-x[1]:x[1]) + 1e-14)}'; then
      echo "        matches np=1"
    else
      echo "        FAIL  disagrees with np=1"
      fails=$((fails+1))
    fi
  fi
done

echo
echo "IO-01/IO-02  restart, including the derived field across a rank change"
whole=$(run 1 40 0.05 "$tmp/whole")
echo "  uninterrupted np=1, 40 steps : $whole"

# Checkpoint at step 20, then continue for 20 more from the reload.
run 1 20 0.05 "$tmp/half" --checkpoint "$tmp/c.h5" >/dev/null
if [ ! -s "$tmp/c.h5" ]; then
  echo "  FAIL  no checkpoint was written"; fails=$((fails+1))
else
  echo "  ok    checkpoint written ($(stat -c%s "$tmp/c.h5") bytes)"
fi

rest1=$(run 1 20 0.05 "$tmp/r1" --restart "$tmp/c.h5")
echo "  np=1 restart, 20 more steps  : $rest1"
if [ "$whole" = "$rest1" ]; then
  echo "  ok    np=1 restart is BIT-FOR-BIT identical to the uninterrupted run"
else
  echo "  FAIL  np=1 restart differs: $whole  vs  $rest1"; fails=$((fails+1))
fi

# The same checkpoint, read on a different rank count. A checkpoint written on
# one rank count must be readable on another -- that is what makes the
# hyperslab write worth having.
rest2=$(run 2 20 0.05 "$tmp/r2" --restart "$tmp/c.h5")
echo "  np=2 restart, 20 more steps  : $rest2"
if awk -v a="$whole" -v b="$rest2" 'BEGIN{
      split(a,x," "); split(b,y," ");
      d=(x[1]>y[1]?x[1]-y[1]:y[1]-x[1]);
      exit !(d <= 1e-12 * (x[1]<0?-x[1]:x[1]) + 1e-14)}'; then
  echo "  ok    a checkpoint written on 1 rank reads back on 2"
else
  echo "  FAIL  cross-rank restart differs: $whole  vs  $rest2"; fails=$((fails+1))
fi

# The derived field must be RECONSTRUCTED after the reload, not carried along.
# It is not stored, so if the recovery is broken after a restart the run
# continues from a different chemical potential -- and the test above would not
# see it, because it compares the final state only.
mu_whole=$(echo "$whole" | awk '{print $3}')
mu_rest=$(echo "$rest1" | awk '{print $3}')
if [ "$mu_whole" = "$mu_rest" ]; then
  echo "  ok    derived mu reconstructs identically after restart: $mu_rest"
else
  echo "  FAIL  derived mu differs after restart: $mu_whole vs $mu_rest"
  fails=$((fails+1))
fi

# A mismatched model must be REFUSED, not silently accepted.
if OMP_NUM_THREADS=1 mpirun --oversubscribe -np 1 "$BIN" phase_field_run \
     --model free_energies/gp_fixture_m0.json --steps 5 --dt 0.05 \
     --restart "$tmp/c.h5" --out "$tmp/bad" >"$tmp/bad.log" 2>&1; then
  echo "  FAIL  a checkpoint from a different model was accepted"
  fails=$((fails+1))
else
  echo "  ok    a checkpoint from a different model is refused"
fi

echo
if [ "$fails" -ne 0 ]; then echo "FAIL: $fails check(s)"; exit 1; fi
echo "PASS: checkpoint/restart and MPI rank equivalence (spec IO-01/02, PA-01/02)"
