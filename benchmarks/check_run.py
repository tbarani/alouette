#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""Sanity-check a benchmark runner's CSV.

\file check_run.py
\brief Sanity-check a benchmark runner's CSV.
\author Tommaso Barani

Used by the ctest smoke entries so the benchmark drivers are covered by CI: it
runs the driver briefly and asserts the output is a usable time series with the
energy decaying. It is NOT the scientific comparison -- that is each case's
compare*.py.

Usage: check_run.py <csv> [--expect-columns time,F]
"""
import sys


def main():
    r"""Sanity-check a benchmark runner's CSV.

    \return 0 for a usable, decaying energy series, 1 for a failure, 2 for
            missing arguments.
    """
    if len(sys.argv) < 2:
        print("usage: check_run.py <csv>")
        return 2
    path = sys.argv[1]
    rows = []
    with open(path) as f:
        header = f.readline().strip()
        if not header.startswith("time"):
            print("FAIL: unexpected header %r" % header)
            return 1
        for line in f:
            p = line.strip().split(",")
            if len(p) < 2 or not p[0]:
                continue
            rows.append((float(p[0]), float(p[1])))

    if len(rows) < 2:
        print("FAIL: only %d data rows" % len(rows))
        return 1
    if any(t != t or F != F for t, F in rows):  # NaN check
        print("FAIL: NaN in the output")
        return 1
    rises = sum(1 for i in range(1, len(rows)) if rows[i][1] > rows[i - 1][1] + 1e-9)
    print("  %d rows, t=%.4g..%.4g, F=%.6g..%.6g, non-monotone steps=%d"
          % (len(rows), rows[0][0], rows[-1][0], rows[0][1], rows[-1][1], rises))
    if rises:
        print("FAIL: the energy rose on %d step(s)" % rises)
        return 1
    print("PASS: benchmark run produced a decaying energy series")
    return 0


if __name__ == "__main__":
    sys.exit(main())
