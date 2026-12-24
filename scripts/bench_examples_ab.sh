#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file bench_examples_ab.sh
# \brief End-to-end A/B benchmark of two build trees on real example cases at
#        several grid sizes: a periodic Cahn-Hilliard phase-field run, a
#        thermal homogenization cell problem, and a mixed-boundary steady
#        conduction solve (the path that exercises the direct host backend).
#        Reports wall time, peak RSS and final-metric drift between the builds.
# \author Tommaso Barani
#
# Usage:
#   scripts/bench_examples_ab.sh <build-dir-A> <build-dir-B> [out-dir] [reps] [np-list]
#
# The script only READS the two build trees; all artifacts land in out-dir
# (default: a fresh /tmp/alouette_examples_ab.*). Runs are interleaved A/B per
# repetition so slow host drift cancels in the ratio. np-list is a space-separated
# list of MPI rank counts (default "1" = serial); each np is benchmarked in a
# separate pass with mpirun --oversubscribe. Every case goes through
# `alouette run`, so each run leaves a runManifest.json whose final_metrics are
# compared between the two builds (relative drift), plus a same-build
# determinism check (rep 1 vs rep 2 must be identical).

set -euo pipefail

A=${1:?usage: bench_examples_ab.sh <build-dir-A> <build-dir-B> [out-dir] [reps]}
B=${2:?usage: bench_examples_ab.sh <build-dir-A> <build-dir-B> [out-dir] [reps]}
OUT=${3:-$(mktemp -d /tmp/alouette_examples_ab.XXXXXX)}
REPS=${4:-3}
NPS=${5:-1}

mkdir -p "$OUT/configs" "$OUT/manifests"
TIME_BIN=/usr/bin/time
command -v "$TIME_BIN" >/dev/null || { echo "missing $TIME_BIN" >&2; exit 1; }
for dir in "$A" "$B"; do
  [ -x "$dir/src/alouette" ] || { echo "missing $dir/src/alouette (build first)" >&2; exit 1; }
done
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

echo "== examples A/B benchmark =="
echo "A: $A"
echo "B: $B"
echo "artifacts: $OUT (reps=$REPS, interleaved, np list: $NPS)"
git -C "$REPO" log --oneline -1 || true
echo

# --- configs -----------------------------------------------------------------
# phasefield N: periodic Cahn-Hilliard (spinodal_ch), 100 steps.
# homogenization N: thermal cell problem on a tanh_circle phase field.
# boundary N: mixed-boundary steady conduction, high-contrast noise
#             conductivity (spatially varying -> real PCG iteration count),
#             steps scaled down at the largest size to bound runtime.
python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]

def write(name, spec):
    json.dump(spec, open(f"{out}/configs/{name}.json", "w"), indent=1)

for n in (128, 256, 512, 1024):
    write(f"phasefield_{n}", {
        "name": f"exab_pf_{n}",
        "domain": {"kind": "periodic", "nx": n, "ny": n, "nz": 1, "lx": 16.0, "ly": 16.0},
        "fields": {"u0": {"initialCondition": {"kind": "tanh_circle", "center": [8.0, 8.0],
                                                "radius": 4.0, "width": 1.2,
                                                "inside": 0.9, "outside": -0.9}}},
        "problems": [{"kind": "spectral_evolution", "name": "ch", "model": "spinodal_ch",
                      "scheme": "StabilizedSemiImplicit"}],
        "coupling": {"scheme": "staggered", "dt": 0.001, "steps": 100},
        "outputs": {"dir": f"{out}/run_phasefield_{n}"},
    })

for n in (64, 128, 256, 512):
    write(f"homogenization_{n}", {
        "name": f"exab_hom_{n}",
        "domain": {"kind": "periodic", "nx": n, "ny": n, "nz": 1, "lx": 16.0, "ly": 16.0},
        "fields": {"u0": {"initialCondition": {"kind": "tanh_circle", "center": [8.0, 8.0],
                                                "radius": 4.0, "width": 1.2,
                                                "inside": 0.9, "outside": -0.9}}},
        "problems": [
            {"kind": "spectral_evolution", "name": "ch", "model": "spinodal_ch",
             "scheme": "StabilizedSemiImplicit"},
            {"kind": "homogenization", "name": "hom", "homogenizationKind": "thermal",
             "phaseField": "u0", "phi0": -1.0, "phi1": 1.0,
             "scalarMap": {"kind": "h_interpolation", "prop0": 1.0, "prop1": 4.0},
             "cadence": 1},
        ],
        "coupling": {"scheme": "staggered", "dt": 0.001, "steps": 2},
        "outputs": {"dir": f"{out}/run_homogenization_{n}"},
    })

for n, steps in ((256, 5), (512, 5), (1024, 2)):
    write(f"boundary_{n}", {
        "name": f"exab_bnd_{n}",
        "domain": {"kind": "boundary_2d", "nx": n, "ny": n, "lx": 1.0, "ly": 1.0},
        "fields": {
            "c": {"initialCondition": {"kind": "noise", "mean": 0.5, "amplitude": 0.5, "seed": 7}},
            "T": {"initialCondition": {"kind": "uniform", "value": 300.0}},
        },
        "problems": [
            {"kind": "steady_conduction", "name": "heat", "field": "T",
             "conductivity": {"field": "c", "expr": "1.0 + 99.0 * c"},
             "source": 0.0,
             "bcs": {"x": [300.0, 400.0], "y": "insulated"}},
        ],
        "coupling": {"scheme": "staggered", "dt": 0.05, "steps": steps},
        "outputs": {"dir": f"{out}/run_boundary_{n}"},
    })
print("configs written")
PY

# --- runs --------------------------------------------------------------------
: > "$OUT/raw.txt"
run_case() {
  local dir=$1 label=$2 family=$3 n=$4 rep=$5 np=$6
  local cfg="$OUT/configs/${family}_${n}.json"
  local tfile="$OUT/${family}_${n}_np${np}_${label}_r${rep}.time"
  local rundir="$OUT/run_${family}_${n}_np${np}_${label}_r${rep}"
  local launcher=()
  if [ "$np" -gt 1 ]; then
    launcher=(mpirun -x OMP_NUM_THREADS=1 -x OMP_PROC_BIND=false -np "$np" --oversubscribe)
  fi
  # --out overrides outputs.dir so repeated reps do not collide.
  OMP_NUM_THREADS=1 OMP_PROC_BIND=false "$TIME_BIN" -v -o "$tfile" \
    "${launcher[@]}" "$dir/src/alouette" run "$cfg" --out "$rundir" > /dev/null 2>"$tfile.stderr" || {
    echo "RUN FAILED: $family $n np=$np $label rep=$rep (see $tfile.stderr)" >&2; return 1; }
  local wall rss status
  wall=$(awk '/Elapsed \(wall clock\)/{print $NF}' "$tfile")
  rss=$(awk '/Maximum resident set size/{print $NF}' "$tfile")
  status=$(python3 -c "import json;print(json.load(open('$rundir/runManifest.json')).get('status','?'))" 2>/dev/null || echo "no-manifest")
  cp "$rundir/runManifest.json" "$OUT/manifests/${family}_${n}_np${np}_${label}_r${rep}.json" 2>/dev/null || true
  echo "$family $n $np $label $rep $wall $rss $status" >> "$OUT/raw.txt"
}

for np in $NPS; do
  echo "-- np=$np --"
  for rep in $(seq 1 "$REPS"); do
    for family in phasefield homogenization boundary; do
      case "$family" in
        phasefield)    sizes="128 256 512 1024" ;;
        homogenization) sizes="64 128 256 512" ;;
        boundary)      sizes="256 512 1024" ;;
      esac
      for n in $sizes; do
        run_case "$A" A "$family" "$n" "$rep" "$np"
        run_case "$B" B "$family" "$n" "$rep" "$np"
      done
    done
    echo "  np=$np repetition $rep/$REPS done"
  done
done

# --- collate -----------------------------------------------------------------
python3 - "$OUT" <<'PY'
import json, statistics, sys

out = sys.argv[1]

def wall_seconds(text):
    parts = text.strip().split(":")
    s = 0.0
    for p in parts:
        s = s * 60.0 + float(p)
    return s

raw = {}
with open(f"{out}/raw.txt") as f:
    for line in f:
        family, n, np_, label, rep, wall, rss, status = line.split()
        raw.setdefault((family, int(n), int(np_), label), []).append(
            (int(rep), wall_seconds(wall), int(rss), status))

def load_manifest(family, n, np_, label, rep):
    try:
        return json.load(open(f"{out}/manifests/{family}_{n}_np{np_}_{label}_r{rep}.json"))
    except FileNotFoundError:
        return None

def leaves(d, prefix=""):
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            yield from leaves(v, f"{prefix}{k}.")
        elif isinstance(v, (int, float)):
            yield f"{prefix}{k}", float(v)

print()
print("== wall time (s, median of reps) and peak RSS (KB) ==")
print(f"{'case':26s} {'A wall':>9s} {'B wall':>9s} {'B/A':>7s} {'A rss':>9s} {'B rss':>9s} {'rss B/A':>8s}")
rows = []
for (family, n, np_, label), runs in sorted(raw.items()):
    if label != "A":
        continue
    a = sorted(runs)
    b = sorted(raw[(family, n, np_, "B")])
    wa = [w for _, w, _, _ in a]; wb = [w for _, w, _, _ in b]
    ra = [r for _, _, r, _ in a]; rb = [r for _, _, r, _ in b]
    ma, mb = statistics.median(wa), statistics.median(wb)
    mra, mrb = statistics.median(ra), statistics.median(rb)
    statuses = {s for *_, s in a} | {s for *_, s in b}
    flag = "" if statuses == {"completed"} else f"  STATUS={statuses}"
    tag = f"{family}_{n}_np{np_}"
    print(f"{tag:26s} {ma:9.2f} {mb:9.2f} {mb/ma:7.3f} {mra:9.0f} {mrb:9.0f} {mrb/mra:8.3f}{flag}")
    rows.append((family, n, np_))

print()
print("== final-metric drift between builds (rep 1 manifests) ==")
print("(drift uses a mixed abs+rel measure: |a-b| / max(|a|,|b|, 1e-9), so")
print(" physically-zero quantities like k_eff_xy ~ 1e-18 are not inflated;")
print(" same-build determinism rep1 vs rep2 must be exactly 0)")
for family, n, np_ in rows:
    ma = load_manifest(family, n, np_, "A", 1)
    mb = load_manifest(family, n, np_, "B", 1)
    ma2 = load_manifest(family, n, np_, "A", 2)
    if not ma or not mb:
        print(f"{family}_{n}_np{np_}: manifest missing")
        continue
    la = dict(leaves(ma.get("final_metrics", {})))
    lb = dict(leaves(mb.get("final_metrics", {})))
    la2 = dict(leaves((ma2 or {}).get("final_metrics", {})))

    def drift(x, y):
        return abs(x - y) / max(abs(x), abs(y), 1e-9)

    d_ab = max((drift(la[k], lb[k]), k) for k in set(la) & set(lb)) if la and lb else (0.0, "")
    d_det = max((drift(la[k], la2[k]), k) for k in set(la) & set(la2)) if la and la2 else (0.0, "")
    keys = [k for k in ("ch.lyapunov", "hom.k_eff_xx", "hom.iterations",
                        "heat.iterations", "heat.balance_error") if k in la and k in lb]
    detail = " ".join(f"{k}: A={la[k]:.10g} B={lb[k]:.10g}" for k in keys)
    print(f"{family+'_'+str(n)+'_np'+str(np_):26s} maxDrift={d_ab[0]:.3e} ({d_ab[1]})  "
          f"determinism={d_det[0]:.1e}")
    print(f"{'':26s}   {detail}")

print()
print("artifacts:", out)
PY
