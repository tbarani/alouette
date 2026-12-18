#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file cli_reproduction.py
\brief M8.1 check 3 (`m8.cli_reproduction`): a Python driver reproduces one
       C++ CLI run of the same declaration.
\author Tommaso Barani

The contract's M8 exit check is "a Python script reproduces one C++ CLI run";
this test is that comparison. It runs the real CLI as a subprocess
(`phase_field_run --model free_energies/mms_ch.json --steps 100 --dt 0.01`),
parses the Lyapunov functional and the field-0 mean it prints, drives the
identical problem through the binding, and compares.

Why `mms_ch` with a uniform 0.3. A uniform field is an EXACT steady state of
plain Cahn-Hilliard (`grad mu == 0` identically), so a plain-CH uniform IC
would make this check pass vacuously however wrong the transfer layer was.
`mms_ch` carries a manufactured source (`exp(-t) sin(x) sin(y)` plus its
cubic companion term), which drives non-trivial, dt-sensitive dynamics from a
uniform state. The declaration gains a CLI-consumed `initial_condition`
block; like `_comment` in gp_fixture.json it never reaches codegen, and
`scripts/check_codegen_baseline.sh` pins that. A non-stationarity guard
asserts the state actually moved, so the check cannot degenerate again.

Why the relative 1e-11 tolerance. It is NOT physics and NOT a scheme
comparison: both sides run the identical arithmetic in the same C++ core
through the same code path. The CLI prints with `%.12g` (src/cli/main.cxx),
i.e. 12 significant digits, so a relative 1e-11 is the PRINT's own
resolution -- the comparison is print-limited, not scheme-limited. The only
non-identical arithmetic is the summation order of the reductions
(`MPI_Allreduce` inside `lyapunov()`, numpy's pairwise mean), which lands at
machine-epsilon relative, orders of magnitude below this bound.

The energy curve is written to `<tmp>/energy.csv` as an artifact for
inspection; it is NOT checked. The check is the live CLI-vs-Python comparison.

Serial check: ctest registers it without mpirun, and the CLI subprocess must
start as a fresh 1-rank MPI singleton rather than join the caller's job, so
the test skips at `size() > 1`. Parallel coverage is
`m8.rank_invariance_{1,2,4}`.
"""

import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import alouette

# ---- the problem, pinned to src/cli/main.cxx's defaults -------------------
# mms_ch.json declares no "grid" block, so the CLI's defaults apply:
# Nx = Ny = 64, Lx = Ly = 2*pi (src/cli/main.cxx). The test re-checks that
# premise against the declaration below, so a future "grid" block cannot
# silently desynchronise the two sides.

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_JSON = REPO_ROOT / "free_energies" / "mms_ch.json"

STEPS = 100          # --steps
DT = 0.01            # --dt
NX = 64              # CLI default (no "grid" block in the declaration)
NY = 64              # CLI default
LX = 2.0 * math.pi   # CLI default
LY = 2.0 * math.pi   # CLI default
PHI0 = 0.3           # the fixture's uniform initial_condition value
SAMPLE_EVERY = 10    # energy-curve sampling interval, in steps

# Print resolution of `%.12g` -- see the module docstring. A double carries
# ~17 significant decimal digits and the CLI prints 12, leaving ~1e-12
# relative uncertainty in the parsed value; 1e-11 is that bound with one
# digit of margin. This is the LOOSEST value this comparison may use, and it
# is still tighter than any scheme-level tolerance could be.
REL_TOL = 1e-11

# The check must not be vacuous: the manufactured source has to move the
# state away from the uniform IC by a macroscopic amount.
NONSTATIONARY_MIN = 1e-6

# The exact CLI stdout formats (src/cli/main.cxx):
#   "  Lyapunov F      = %.12g\n"
#   "  field %d mean    = %.12g%s\n"   (%s is "" or " (conserved)")
_CLI_F_RE = re.compile(r"^  Lyapunov F\s+=\s+(\S+)\s*$", re.MULTILINE)
_CLI_MEAN_RE = re.compile(r"^  field 0 mean\s+=\s+(\S+)(?:\s+\(.*\))?\s*$",
                          re.MULTILINE)

# Set by __main__ from argv[1] (ctest passes $<TARGET_FILE:alouette>).
_CLI_PATH = None


def drive_python_mirror(csv_path):
    """Drive the identical problem through the binding.

    Returns ``(F, mean, max_dev)``: the final Lyapunov functional, the final
    field-0 mean, and the maximum absolute deviation from the uniform IC.

    Every Python object that keeps the solver alive (the solver, the model,
    the zero-copy field views) is a local here, so all of them are released
    by the time this function returns -- which is what lets the caller's
    strict ``alouette.finalize()`` succeed.
    """
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    model = alouette.Model("mms_ch")
    # scheme defaults to "stabilized": the scheme the CLI constructs.
    solver = alouette.Solver(grid, model, dt=DT)

    # The CLI seeds phi = 0.3 uniform from the declaration's
    # `initial_condition` block (init_from_spec in src/cli/main.cxx); the
    # Python side must lay down the same state explicitly.
    # set_field takes the GLOBAL (Nz, Ny, Nx) array -- the same convention
    # as solver.field() and solver.gather().
    solver.set_field(0, np.full((1, NY, NX), PHI0))

    samples = []
    for n in range(1, STEPS + 1):
        solver.step()
        if n % SAMPLE_EVERY == 0:
            # lyapunov() is a pure evaluation: it does an FFT internally but
            # mutates no state, so sampling inside the run cannot perturb it.
            samples.append((n, solver.time(), solver.lyapunov()))

    # The CLI's printed F is the value after all STEPS, so compare a fresh
    # evaluation made after the last step.
    F = solver.lyapunov()
    mean = float(solver.field(0).mean())
    max_dev = float(np.max(np.abs(solver.field(0) - PHI0)))

    with open(csv_path, "w", encoding="ascii") as fh:
        fh.write("step,time,F\n")
        for n, t, f in samples:
            fh.write(f"{n},{t!r},{f!r}\n")

    return F, mean, max_dev


class CliReproductionTest(unittest.TestCase):
    """M8.1 check 3: Python reproduces the C++ CLI run, end to end."""

    def _parse_cli_value(self, stdout, pattern, what):
        """Parse one `%.12g` value out of the CLI's stdout, or fail loudly."""
        m = pattern.search(stdout)
        if m is None:
            self.fail(
                f"could not parse the CLI's {what!r} line -- the stdout "
                f"format changed?\n{stdout}")
        return float(m.group(1))

    def _assert_rel(self, what, computed, reference):
        """Print computed vs reference (house style) and check their relative
        difference. Returns the relative difference."""
        rel = abs(computed - reference) / max(abs(reference),
                                              sys.float_info.min)
        verdict = "ok" if rel <= REL_TOL else "FAIL"
        print(f"GOLD cli_reproduction.{what} computed={computed!r} "
              f"reference={reference!r} rel={rel:.3e} {verdict}")
        self.assertLessEqual(
            rel, REL_TOL,
            f"{what}: Python computed {computed!r}, CLI printed "
            f"{reference!r}, relative difference {rel:.3e} > {REL_TOL:g}")
        return rel

    def test_python_reproduces_cli_run(self):
        if _CLI_PATH is None:
            self.fail("usage: cli_reproduction.py <path-to-alouette-cli> "
                      "(ctest passes $<TARGET_FILE:alouette>)")
        cli = _CLI_PATH
        if not cli.is_file():
            self.fail(f"CLI binary not found: {cli}")

        # Pin the fixture assumptions this check is defined on.
        spec = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
        self.assertNotIn(
            "grid", spec,
            "mms_ch.json gained a 'grid' block: the Python mirror's "
            f"{NX}x{NY} / L=2*pi defaults no longer match the CLI's")
        self.assertEqual(
            spec.get("initial_condition", {}).get("phi"),
            {"kind": "uniform", "value": PHI0},
            "the mms_ch fixture's uniform initial_condition changed; this "
            f"check is defined on phi = {PHI0}")

        # ---- the C++ side: the real CLI ----------------------------------
        # A scratch directory for --out: the CLI always constructs its
        # OutputSeries and would otherwise create ./out wherever it runs.
        tmp = Path(tempfile.mkdtemp(prefix="m8_cli_reproduction_"))
        cmd = [str(cli), "phase_field_run",
               "--model", str(MODEL_JSON),
               "--steps", str(STEPS), "--dt", str(DT),
               "--out", str(tmp / "out")]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  check=True)
        except subprocess.CalledProcessError as exc:
            self.fail(f"CLI exited {exc.returncode}\n"
                      f"stdout:\n{exc.stdout}\nstderr:\n{exc.stderr}")
        cli_F = self._parse_cli_value(proc.stdout, _CLI_F_RE, "Lyapunov F")
        cli_mean = self._parse_cli_value(proc.stdout, _CLI_MEAN_RE,
                                         "field 0 mean")

        # ---- the Python side: the same problem through the binding -------
        alouette.init()
        if alouette.size() != 1:
            alouette.finalize()
            self.skipTest(
                "m8.cli_reproduction is the serial check (ctest registers it "
                "without mpirun); the CLI subprocess would join the caller's "
                "MPI job. Parallel coverage: m8.rank_invariance_{1,2,4}")
        csv_path = tmp / "energy.csv"
        py_F, py_mean, max_dev = drive_python_mirror(csv_path)
        # The mirror's locals (grid, model, solver, views) are gone by now,
        # so the strict finalize() sees no live solver.
        alouette.finalize()

        # ---- the verdict -------------------------------------------------
        rel_F = self._assert_rel("F", py_F, cli_F)
        rel_mean = self._assert_rel("mean", py_mean, cli_mean)
        self.assertGreater(
            max_dev, NONSTATIONARY_MIN,
            f"the manufactured source did not move the state "
            f"(max|phi - {PHI0}| = {max_dev:.6e} <= {NONSTATIONARY_MIN:g}): "
            "the check would be vacuous -- fix the fixture/dt, do not weaken "
            "this guard")
        print(f"energy curve artifact: {csv_path} "
              f"({STEPS // SAMPLE_EVERY} rows: step,time,F)")
        print(f"PASS m8.cli_reproduction: F {py_F!r} vs CLI {cli_F!r} "
              f"(rel {rel_F:.2e}); mean {py_mean!r} vs CLI {cli_mean!r} "
              f"(rel {rel_mean:.2e}); max|phi - phi0| {max_dev:.6e}")


if __name__ == "__main__":
    # ctest passes the CLI binary as argv[1]. unittest.main() would read a
    # bare path as a test selector and abort, so consume it first.
    if len(sys.argv) > 1:
        _CLI_PATH = Path(sys.argv[1])
        del sys.argv[1:]
    program = unittest.main(verbosity=2, exit=False)
    result = program.result
    if not result.wasSuccessful():
        sys.exit(1)
    if result.skipped:
        sys.exit(77)
    sys.exit(0)
