# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file boundary_pore_cli.py
\brief Check mixed-boundary CLI diagnostic precision and collective I/O failures.
\author Tommaso Barani
"""
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    exe, mpirun = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="alouette_bc_cli_") as scratch:
        root = Path(scratch)
        common = [
            exe, "boundary_pore_run", "--nx", "8", "--ny", "12",
            "--steps", "2", "--dt", "1e-10", "--snapshot-every", "0",
        ]
        result = subprocess.run(
            common + ["--out", str(root / "ok")],
            capture_output=True, text=True, timeout=60, check=True,
        )
        with (root / "ok" / "diagnostics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 2, result.stdout
        for row in rows:
            assert all(math.isfinite(float(v)) for v in row.values()), row
        # Both differences describe the SAME interval. Six-digit centroid
        # output loses the sub-cell motion and cannot satisfy this identity.
        dy = float(rows[1]["centroid_y"]) - float(rows[0]["centroid_y"])
        dd = float(rows[1]["displacement_y"]) - float(rows[0]["displacement_y"])
        assert abs(dd) > 1e-15, (dy, dd)
        assert abs(dy - dd) < 1e-20, (dy, dd)

        result = subprocess.run(
            common + ["--center-y-frac", str(5 / 6), "--out", str(root / "clipped")],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 2, result.stderr
        assert "pore must fit" in result.stderr, result.stderr

        # Full-pore mode: the same radius in a wider box must have about twice
        # the pore area of the right-wall half-pore, and must refuse a pore
        # that does not fit between the side walls.
        def initial_area(name, extra):
            result = subprocess.run(
                common + ["--lx", "4e-5", "--radius", "1e-5", "--out", str(root / name)]
                + extra,
                capture_output=True, text=True, timeout=60, check=True,
            )
            with (root / name / "diagnostics.csv").open() as stream:
                return float(next(csv.DictReader(stream))["pore_area"])

        half_area = initial_area("halfx", [])
        full_area = initial_area("fullx", ["--center-x-frac", "0.5"])
        assert 1.8 < full_area / half_area < 2.2, (half_area, full_area)
        result = subprocess.run(
            common + ["--lx", "4e-5", "--radius", "3e-5", "--center-x-frac", "0.5",
                      "--out", str(root / "too_wide")],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 2, result.stderr
        assert "pore must fit" in result.stderr, result.stderr

        # A directory at the CSV filename makes open fail on root only.
        # All ranks must exit, rather than letting peers enter the next step.
        blocked = root / "blocked"
        (blocked / "diagnostics.csv").mkdir(parents=True)
        result = subprocess.run(
            [mpirun, "-x", "OMP_NUM_THREADS=1", "-np", "2"]
            + common + ["--out", str(blocked)],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode != 0, result.stdout
        assert "cannot write" in result.stderr, result.stderr
    print("PASS: diagnostic precision and coordinated CSV refusal")


if __name__ == "__main__":
    main()
