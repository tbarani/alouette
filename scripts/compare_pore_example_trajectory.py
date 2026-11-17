#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file compare_pore_example_trajectory.py
# \brief Compare example 17's morphology CSV with the probe's metrics on shared times.
# \author Tommaso Barani

"""Compare two frozen-temperature pore runs at matched times.

The C++ probe records a SOFT (whole-field) centroid in `soft_y_m`; the Python
example records the THRESHOLDed moment centroid in `centroid_y_m`. Both are
displacement diagnostics of the same pore, but they are NOT the same
functional, and the difference is a known open item (the two centre-based
diagnostics disagree). This script therefore reports the two curves and their
difference; it makes no merge claim.

Usage::

    python3 scripts/compare_pore_example_trajectory.py PROBE/metrics.csv \
        OUT/morphology.csv
"""

import csv
import sys


def read(path):
    """Read a CSV into {time_s: row}.

    :param path: CSV file to read.
    :return: Mapping from the recorded time to the row of strings.
    """
    with open(path, newline="") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            rows[float(row["time_s"])] = row
        return rows


def main(argv):
    """Print the shared-time comparison.

    :param argv: `[probe.csv, example.csv]`.
    :return: 0 always (this is a report, not a gate).
    """
    probe, example = read(argv[1]), read(argv[2])
    shared = sorted(set(probe) & set(example))
    if not shared:
        sys.stderr.write("no shared sample times\n")
        return 1
    first = shared[0]
    print("{:>10} {:>13} {:>13} {:>12}".format(
        "t [s]", "probe soft y", "example y", "delta"))
    for time in shared[::max(1, len(shared) // 12)]:
        soft = float(probe[time]["soft_y_m"]) - float(probe[first]["soft_y_m"])
        cent = float(example[time]["centroid_y_m"]) - float(example[first]["centroid_y_m"])
        print("{:10.3e} {:13.4e} {:13.4e} {:12.4e}".format(
            time, soft, cent, cent - soft))
    span = shared[-1] - first
    soft = float(probe[shared[-1]]["soft_y_m"]) - float(probe[first]["soft_y_m"])
    cent = float(example[shared[-1]]["centroid_y_m"]) - float(example[first]["centroid_y_m"])
    print("total over {0:.3e} s: probe {1:.4e} m, example {2:.4e} m, "
          "difference {3:.4e} m".format(span, soft, cent, cent - soft))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
