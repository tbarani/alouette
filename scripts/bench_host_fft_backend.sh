#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file bench_host_fft_backend.sh
# \brief Systematic A/B performance comparison of the selectable host FFT
#        backend (ALOUETTE_HOST_FFT_BACKEND = FFTW vs POCKETFFT) on the SAME
#        commit: transform micro-benchmarks (median/IQR over repeated samples,
#        OMP_NUM_THREADS=1, warmup discarded) plus end-to-end CLI runs (wall
#        time and peak RSS, interleaved A/B repetitions).
# \author Tommaso Barani
#
# Usage:
#   scripts/bench_host_fft_backend.sh <build-dir-A> <build-dir-B> [out-dir] [samples]
#
#   build-dir-A / build-dir-B: two configured+built trees of the same commit,
#     one per backend (e.g. build/fftw and build/pocketfft).
#   out-dir:   artifact directory (default: a fresh /tmp/alouette_fft_ab.*).
#   samples:   micro-benchmark samples per case (default 25).
#
# The script only READS the two build trees; all artifacts land in out-dir.

set -euo pipefail

A=${1:?usage: bench_host_fft_backend.sh <build-dir-A> <build-dir-B> [out-dir] [samples]}
B=${2:?usage: bench_host_fft_backend.sh <build-dir-A> <build-dir-B> [out-dir] [samples]}
OUT=${3:-$(mktemp -d /tmp/alouette_fft_ab.XXXXXX)}
SAMPLES=${4:-25}
REPS=5   # interleaved end-to-end repetitions per config

mkdir -p "$OUT"
TIME_BIN=/usr/bin/time
command -v "$TIME_BIN" >/dev/null || { echo "missing $TIME_BIN" >&2; exit 1; }

for dir in "$A" "$B"; do
  [ -x "$dir/benchmarks/bench_host_fft" ] || { echo "missing $dir/benchmarks/bench_host_fft (build first)" >&2; exit 1; }
  [ -x "$dir/src/alouette" ] || { echo "missing $dir/src/alouette (build first)" >&2; exit 1; }
done

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

echo "== A/B host FFT backend benchmark =="
echo "A: $A"
echo "B: $B"
echo "artifacts: $OUT"
echo "samples per micro case: $SAMPLES, end-to-end repetitions: $REPS (interleaved)"
echo "host: $(uname -m), $(nproc) logical cores; OMP_NUM_THREADS=1 throughout"
git -C "$REPO" log --oneline -1 || true
echo

# --- 1. micro-benchmarks -----------------------------------------------------
# Rank-0 prints CSV; run the full suite at np=1, then the distributed case
# alone under mpirun at np=2 and np=4 (the plan's DistributedRealTransform
# applyInverse np = 1, 2, 4 slice).
run_micro() {
  local dir=$1 label=$2
  OMP_NUM_THREADS=1 OMP_PROC_BIND=false "$dir/benchmarks/bench_host_fft" "$SAMPLES" \
    > "$OUT/micro_${label}_np1.csv"
  for np in 2 4; do
    OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -x OMP_NUM_THREADS=1 -x OMP_PROC_BIND=false \
      -np "$np" --oversubscribe \
      "$dir/benchmarks/bench_host_fft" "$SAMPLES" --only distributed_apply_inverse \
      > "$OUT/micro_${label}_np${np}.csv" 2>"$OUT/micro_${label}_np${np}.stderr" || {
      echo "micro run FAILED: $label np=$np (see $OUT/micro_${label}_np${np}.stderr)" >&2; return 1; }
  done
}

echo "-- micro-benchmarks (this takes a few minutes) --"
run_micro "$A" A
run_micro "$B" B

# --- 2. end-to-end configs ---------------------------------------------------
# Boundary case: 512x512 mixed-boundary run whose steady_conduction problem
# solves a variable-conductivity PCG every step -- the DistributedRealTransform
# / RealLineTransform consumer. Periodic control: 512x512 spinodal_ch through
# the heFFTe path only, which BOTH configs share -- the ratio must be ~1.0 and
# validates that the methodology detects no difference where none exists.
python3 - "$REPO" "$OUT" <<'PY'
import json, sys
repo, out = sys.argv[1], sys.argv[2]

boundary = {
    "name": "fft_ab_boundary",
    "domain": {"kind": "boundary_2d", "nx": 512, "ny": 512, "lx": 1.0, "ly": 1.0},
    "fields": {
        "c": {"initialCondition": {"kind": "uniform", "value": 0.5}},
        "T": {"initialCondition": {"kind": "uniform", "value": 300.0}},
    },
    "problems": [
        {"kind": "boundary_evolution", "name": "diffusion", "field": "c",
         "diffusivity": 0.1, "mass_scale": 1.0,
         "bcs": {"x": [0.0, 1.0], "y": "insulated"}},
        {"kind": "steady_conduction", "name": "heat", "field": "T",
         "conductivity": {"field": "c", "expr": "1.0 + 0.5 * c"},
         "source": 0.0,
         "bcs": {"x": [300.0, 400.0], "y": "insulated"}},
    ],
    "coupling": {"scheme": "staggered", "dt": 0.05, "steps": 10},
    "outputs": {"dir": out + "/boundary_out"},
}
json.dump(boundary, open(out + "/boundary.json", "w"), indent=2)

model = json.load(open(repo + "/free_energies/spinodal_ch.json"))
model["grid"] = {"Nx": 512, "Ny": 512, "Lx": 6.283185307179586, "Ly": 6.283185307179586}
json.dump(model, open(out + "/periodic_model.json", "w"))
PY

# --- 3. end-to-end timed runs (interleaved A/B pairs) ------------------------
run_timed() {
  local dir=$1 label=$2 case=$3
  local tfile="$OUT/e2e_${case}_${label}_$4.time"
  case "$case" in
    boundary)
      OMP_NUM_THREADS=1 OMP_PROC_BIND=false "$TIME_BIN" -v -o "$tfile" \
        "$dir/src/alouette" run "$OUT/boundary.json" \
        > /dev/null 2>"$tfile.stderr" ;;
    periodic)
      OMP_NUM_THREADS=1 OMP_PROC_BIND=false "$TIME_BIN" -v -o "$tfile" \
        "$dir/src/alouette" phase_field_run \
        --model "$OUT/periodic_model.json" --steps 200 --dt 0.05 \
        --snapshot-every 1000000 --out "$OUT/periodic_out_${label}_$4" \
        > /dev/null 2>"$tfile.stderr" ;;
  esac
  local wall rss
  wall=$(awk '/Elapsed \(wall clock\)/{print $NF}' "$tfile")
  rss=$(awk '/Maximum resident set size/{print $NF}' "$tfile")
  echo "$case $label $4 $wall $rss" >> "$OUT/e2e_raw.txt"
}

echo "-- end-to-end runs (interleaved) --"
: > "$OUT/e2e_raw.txt"
for rep in $(seq 1 "$REPS"); do
  for case in boundary periodic; do
    run_timed "$A" A "$case" "$rep" || { echo "RUN FAILED: A $case rep=$rep" >&2; exit 1; }
    run_timed "$B" B "$case" "$rep" || { echo "RUN FAILED: B $case rep=$rep" >&2; exit 1; }
  done
  echo "  repetition $rep/$REPS done"
done

# --- 4. collate --------------------------------------------------------------
python3 - "$OUT" <<'PY'
import csv, statistics, sys

out = sys.argv[1]

def load(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["case"], r["detail"])] = {k: float(r[k]) for k in
                                                ("median_ns", "q1_ns", "q3_ns", "min_ns", "max_ns")}
    return rows

print()
print("== micro-benchmark A/B (median ns; ratio = B/A; IQR overlap) ==")
print(f"{'case':44s} {'detail':16s} {'A median':>12s} {'B median':>12s} {'B/A':>7s}  IQR overlap")
combined = {}
for np in (1, 2, 4):
    try:
        a = load(f"{out}/micro_A_np{np}.csv")
        b = load(f"{out}/micro_B_np{np}.csv")
    except FileNotFoundError:
        continue
    for key in sorted(set(a) & set(b)):
        ra, rb = a[key], b[key]
        ratio = rb["median_ns"] / ra["median_ns"] if ra["median_ns"] > 0 else float("nan")
        overlap = not (rb["q1_ns"] > ra["q3_ns"] or ra["q1_ns"] > rb["q3_ns"])
        combined[key] = ratio
        print(f"{key[0]:44s} {key[1]:16s} {ra['median_ns']:12.1f} {rb['median_ns']:12.1f} "
              f"{ratio:7.3f}  {'yes' if overlap else 'NO'}")

print()
print("== end-to-end (wall seconds, peak RSS KB; median of interleaved reps) ==")
def wall_seconds(text):
    # /usr/bin/time -v prints Elapsed (wall clock) as h:mm:ss.cc or m:ss.cc.
    parts = text.strip().split(":")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60.0 + float(part)
    return seconds

raw = {}
with open(f"{out}/e2e_raw.txt") as f:
    for line in f:
        case, label, rep, wall, rss = line.split()
        raw.setdefault((case, label), []).append((wall_seconds(wall), int(rss)))
print(f"{'case':12s} {'A wall':>10s} {'B wall':>10s} {'B/A':>7s} {'A rss':>10s} {'B rss':>10s} {'rss B/A':>8s}")
for case in ("boundary", "periodic"):
    wa = [w for w, _ in raw[(case, "A")]]
    wb = [w for w, _ in raw[(case, "B")]]
    ra = [r for _, r in raw[(case, "A")]]
    rb = [r for _, r in raw[(case, "B")]]
    ma, mb = statistics.median(wa), statistics.median(wb)
    mra, mrb = statistics.median(ra), statistics.median(rb)
    print(f"{case:12s} {ma:10.2f} {mb:10.2f} {mb/ma:7.3f} {mra:10.0f} {mrb:10.0f} {mrb/mra:8.3f}")
print()
print("interpretation: the periodic control must sit at B/A ~ 1.0 (both configs")
print("share the heFFTe path); the boundary and real_line/batched_r2c cases")
print("isolate the direct-backend change. Raw CSVs and time files are in", out)
PY

echo
echo "artifacts kept in: $OUT"
