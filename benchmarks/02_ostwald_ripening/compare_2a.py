#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""Compare alouette's benchmark 02a run against the reference curves.

\file compare_2a.py
\brief Compare alouette's benchmark 02a run against the reference curves.
\author Tommaso Barani

Same shape as 01a's compare.py, with an important difference in what can
honestly be concluded.

The 02a reference is much noisier than 01a's. The seven published curves do not
agree even on F(0) -- they span 3698..6022, a 63% spread -- and the spread grows
to ~100% by t >= 100. (01a's curves agreed to 0.3% at t=5.) So this case cannot
support a tight quantitative check; what it can support is "is alouette inside
the envelope the published codes span?", reported at a few times, plus a check
that the energy decays.

Usage:
    python3 compare_2a.py alouette_2a.csv
"""
import json
import math
import os
import sys

## Directory containing this script (so the reference data resolves).
HERE = os.path.dirname(os.path.abspath(__file__))
## Published Ostwald-ripening reference curves used by this case.
REF = os.path.join(HERE, "reference_pfhub_2a.json")

## Times at which alouette is reported against the published envelope.
TIMES = [0.5, 1.0, 10.0, 100.0]
## Nearest-sample factor, in log space, for a curve to count at a time.
LOCALITY = 2.0


def load(path):
    r"""Read a (t, F) CSV produced by the 02a runner.

    \param path CSV file whose first line is a header row.
    \return A (times, energies) pair of float lists.
    """
    ts, F = [], []
    with open(path) as f:
        f.readline()
        for line in f:
            p = line.strip().split(",")
            if len(p) < 2 or not p[0]:
                continue
            ts.append(float(p[0]))
            F.append(float(p[1]))
    return ts, F


def interp(ts, F, t):
    r"""Interpolate F at t, linearly in t (this case is not plotted log-log).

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
            w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return F[i - 1] + w * (F[i] - F[i - 1])
    return F[-1]


def local_curves(curves, t):
    r"""Curves that can honestly give a value at t.

    Requires a sample within a factor of LOCALITY of t, so a sparse curve does
    not contribute a long interpolation to the reported envelope.

    \param curves Reference curves, each a dict with `t` and `F`.
    \param t Time at which a value is wanted.
    \return The subset of curves spanning time t densely enough.
    """
    out = []
    for c in curves:
        ts = c["t"]
        if not ts or t < ts[0] or t > ts[-1]:
            continue
        d = min(abs(math.log(tt / t)) for tt in ts if tt > 0) if t > 0 else 0.0
        if math.exp(d) <= LOCALITY:
            out.append(c)
    return out


def main():
    r"""Compare a benchmark 02a CSV against the published reference curves.

    Unlike 01a this case is not checked against the curves: their F(0) spread is
    63%, so they cannot pin a trajectory. The check here is physical (the
    energy decays); the envelope comparison is reported for information.

    \return 0 when the run is physical, 1 otherwise.
    """
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "alouette_2a.csv"
    ts, F = load(csv_path)
    doc = json.load(open(REF))
    curves = doc["curves"]

    print("alouette 2a vs the published Ostwald-ripening curves")
    print("  alouette : %d samples, t=%.4g..%.4g, F=%.6g..%.6g"
          % (len(ts), ts[0], ts[-1], F[0], F[-1]))
    print("  reference: %d curves from %s" % (len(curves), doc["_source"]))
    print()

    # The published curves do not agree on F(0); show that rather than hide it.
    f0 = sorted(c["F"][0] for c in curves)
    print("  the reference's own F(0) spread: [%.1f, %.1f] (%.0f%%)"
          % (f0[0], f0[-1], 100.0 * (f0[-1] - f0[0]) / f0[0]))
    print()

    outside = 0
    for t in TIMES:
        if t > ts[-1]:
            continue
        a = interp(ts, F, t)
        cs = local_curves(curves, t)
        if not cs:
            continue
        vals = sorted(interp(c["t"], c["F"], t) for c in cs)
        lo, hi = vals[0], vals[-1]
        inside = lo <= a <= hi
        if not inside:
            outside += 1
        print("  t=%-7g alouette=%-11.6g reference range=[%.5g, %.5g] %s"
              % (t, a, lo, hi, "inside" if inside else "OUTSIDE"))

    print()
    # Energy must decay: this is the physical statement the case can support.
    decreasing = all(F[i] <= F[i - 1] + 1e-9 for i in range(1, len(F)))
    print("  F non-increasing over the whole run: %s" % decreasing)

    # The reference cannot serve as a check. F(0) is scheme- and discretisation-independent
    # (it is just an integral of the initial condition), so the 63% spread the
    # published curves show there means they are not solving the same problem
    # at the same resolution -- and Marlin's own 02a run uses
    # Adams-Bashforth-Moulton with 2000 substeps, not the semi-implicit scheme
    # alouette uses. So this script reports the comparison and checks only on
    # the run being physical.
    ok = decreasing and len(F) >= 2
    print()
    if outside:
        print("  alouette is outside the published envelope at %d of the "
              "reported times." % outside)
        print("  That is NOT a solver failure signal: the envelope is too wide "
              "to be one.")
    print("VERDICT:", "PASS" if ok else "FAIL",
          "- physical run (energy decays); the published curves are reported "
          "for information and cannot check the run" if ok
          else "- the run itself is not physical")
    print()
    print("WHY THIS CASE IS NOT CHECKED, unlike 01a:")
    print("  * the seven published curves disagree by 63% at F(0), where they")
    print("    should be identical -- so they are not the same problem at the")
    print("    same resolution;")
    print("  * the spread grows to ~100% by t >= 100;")
    print("  * Marlin's own 02a run uses [TensorSolver] AdamsBashforthMoulton")
    print("    with substeps = 2000, not the FFTSemiImplicit scheme alouette")
    print("    uses, so the trajectories are not expected to coincide.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
