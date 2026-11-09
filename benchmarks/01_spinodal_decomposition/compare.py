#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""Compare alouette's benchmark 01a run against the PFHub reference curves.

\file compare.py
\brief Compare alouette's benchmark 01a run against the PFHub reference curves.
\author Tommaso Barani

This mirrors what the Marlin benchmark notebook does:

    benchmarks/01_spinodal_decomposition/notebook.ipynb
      -> plots its own F(t) and overlays the PFHub curves from
         results.1a.1.json  ("for s in j1: plt.plot(s['x'], s['y'], 'c--')")

Same logic here, without needing a notebook: read alouette's CSV, read the
reference curves, and report the agreement.

How the agreement is judged matters. The reference is 15 INDEPENDENT codes, and
they agree tightly only while the linear spinodal regime lasts; once the
morphology coarsens, the codes themselves diverge (they differ by ~5% at t=10
and by more than 30% by t=1000), because coarsening is chaotic and
resolution-dependent. So:

  * over the early window (t <= 10) the reference is tight, and alouette is
    required to match the reference median to within a few percent;
  * later, the honest question is only "is alouette inside the spread of the
    reference codes?", and that is what is reported.

Usage:
    python3 compare.py alouette_1a.csv
"""
import json
import math
import os
import sys

## Directory containing this script (so the reference data resolves).
HERE = os.path.dirname(os.path.abspath(__file__))
## PFHub Benchmark 1a reference curves: 15 independent codes.
REF = os.path.join(HERE, "reference_pfhub_1a.json")

## Sample times in the tight linear regime: the codes agree to ~0.3% here.
EARLY = [0, 1, 5]
## Sample times once coarsening has started, compared against the spread.
MID = [10, 20, 100, 200]
## Sample times in the chaotic regime, reported but not checked.
LATE = [500, 1000, 2000, 3000, 10000]

## Relative tolerance against the reference median in the early window.
EARLY_TOL = 0.01
# A curve only contributes a value at t if it has a sample within this factor
# of t; otherwise the value would be a long interpolation of sparse data and
# would pollute the spread (one shipped curve has only 9 samples).
## Nearest-sample factor, in log space, for a curve to count at a time.
LOCALITY = 2.0


def load_alouette(path):
    r"""Read alouette's (t, F) CSV output.

    \param path CSV file with a header row naming at least the F column.
    \return A (times, energies) pair of float lists.
    """
    ts, F = [], []
    with open(path) as f:
        header = f.readline()
        if "F" not in header:
            raise SystemExit("unexpected CSV header: %r" % header)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 2 or not parts[0]:
                continue
            ts.append(float(parts[0]))
            F.append(float(parts[1]))
    return ts, F


def interp_log(ts, F, t):
    r"""Interpolate F at t, linearly in log(t) (the notebook plots log-log).

    \param ts Sample times, ascending.
    \param F Energies at ts.
    \param t Time to interpolate at.
    \return The interpolated energy at time t.
    """
    if t <= ts[0]:
        return F[0]
    if t >= ts[-1]:
        return F[-1]
    for i in range(1, len(ts)):
        if ts[i] >= t:
            t0, t1 = ts[i - 1], ts[i]
            if t0 <= 0 or t1 <= 0:
                w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            else:
                w = (math.log(t) - math.log(t0)) / (math.log(t1) - math.log(t0))
            return F[i - 1] + w * (F[i] - F[i - 1])
    return F[-1]


def covering(curves, t):
    r"""Curves that can honestly give a value at t.

    Requires a sample within a factor of LOCALITY of t: a curve whose nearest
    samples straddle t by orders of magnitude would otherwise contribute a
    long extrapolation to the spread.

    \param curves Reference curves, each a dict with `t` and `F`.
    \param t Time at which a value is wanted.
    \return The subset of curves spanning time t densely enough.
    """
    out = []
    for c in curves:
        ts = c["t"]
        if not ts or t < ts[0] or t > ts[-1]:
            continue
        # nearest sample distance in log space
        if t <= 0:
            if ts[0] == 0:
                out.append(c)
            continue
        d = min(abs(math.log(tt / t)) for tt in ts if tt > 0)
        if math.exp(d) <= LOCALITY:
            out.append(c)
    return out


def main():
    r"""Compare a benchmark 01a CSV against the PFHub reference curves.

    The early window is checked at \ref EARLY_TOL against the reference median;
    the mid and late windows are only reported, because there the reference
    codes themselves diverge.

    \return 0 when the early-window check passes, 1 otherwise.
    """
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "alouette_1a.csv"
    ts, F = load_alouette(csv_path)
    doc = json.load(open(REF))
    curves = doc["curves"]

    print("alouette 1a vs PFHub Benchmark 1a reference curves")
    print("  alouette : %d samples, t=%.4g..%.4g, F=%.6g..%.6g"
          % (len(ts), ts[0], ts[-1], F[0], F[-1]))
    print("  reference: %d codes from %s" % (len(curves), doc["_source"]))
    print()

    early_fail = 0

    def report(t):
        a = interp_log(ts, F, t)
        cs = covering(curves, t)
        if not cs:
            print("  t=%-7g alouette=%-11.6g  (no reference covers this t)" % (t, a))
            return None
        vals = sorted(interp_log(c["t"], c["F"], t) for c in cs)
        lo, hi = vals[0], vals[-1]
        med = vals[len(vals) // 2]
        rel_med = abs(a - med) / abs(med) if med else float("nan")
        inside = lo <= a <= hi
        print("  t=%-7g alouette=%-11.6g  ref median=%-11.6g rel=%-9.2e  "
              "ref range=[%.5g, %.5g] %s"
              % (t, a, med, rel_med, lo, hi,
                 "inside" if inside else "OUTSIDE"))
        return rel_med, inside

    print("early window (linear regime; the codes agree, so this is checked at "
          "%.0f%%):" % (EARLY_TOL * 100))
    for t in EARLY:
        if t <= ts[-1]:
            r = report(t)
            if r and r[0] > EARLY_TOL:
                early_fail += 1

    print()
    print("mid window (coarsening has started; the codes spread out, so the "
          "test is 'inside the spread'):")
    outside = 0
    for t in MID:
        if t <= ts[-1]:
            r = report(t)
            if r and not r[1]:
                outside += 1

    print()
    if ts[-1] >= LATE[0]:
        print("late window (chaotic coarsening; the reference codes disagree "
              "by more than 30%):")
        for t in LATE:
            if t <= ts[-1]:
                report(t)
        print()

    print("early-window failures (>%.0f%% from the reference median): %d"
          % (EARLY_TOL * 100, early_fail))
    print("mid-window samples outside the reference spread: %d" % outside)
    ok = early_fail == 0
    print("VERDICT:", "PASS" if ok else "FAIL",
          "- alouette tracks the PFHub reference through the linear regime"
          if ok else "- alouette differs from the PFHub reference")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
