#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
r"""
\file cli_workload_report.py
\brief The CLI workload preflight: reproducible text, no output, real runs keep it.
\author Tommaso Barani

`--report-only` constructs the solver (that allocation is what the report
describes), prints the source-derived workload/memory accounting, and exits
before creating the output directory or the run manifest. Two runs must produce
byte-identical text: the report is configuration-derived, not a timing.

`--report` prints the same accounting while a real run proceeds, and the run
still writes its manifest. The numerical accounting itself is
`solver.workloadReport` (`tests/test_workload_report.cxx`); this check is the
CLI contract.

The CLI runs as a fresh singleton MPI process, so this test does not call
`alouette.init()`.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Set by __main__ from argv[1] (ctest passes $<TARGET_FILE:alouette>).
CLI = None
ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "free_energies" / "spinodal_ch.json"


class CliWorkloadReport(unittest.TestCase):
    """The `--report` / `--report-only` CLI contract."""

    def runCli(self, *args):
        """Run `phase_field_run` and return the completed process."""
        self.assertIsNotNone(
            CLI, "usage: cli_workload_report.py <path-to-alouette-cli> "
                 "(ctest passes $<TARGET_FILE:alouette>)")
        self.assertTrue(CLI.is_file(), f"CLI binary not found: {CLI}")
        cmd = [str(CLI), "phase_field_run", "--model", str(MODEL),
               "--steps", "1", "--dt", "0.01", *args]
        return subprocess.run(cmd, capture_output=True, text=True, check=True)

    def testReportOnlyIsReproducibleAndWritesNothing(self):
        tmp = Path(tempfile.mkdtemp(prefix="cli_workload_report_"))
        out = tmp / "out_report"
        first = self.runCli("--out", str(out), "--report-only")
        second = self.runCli("--out", str(out), "--report-only")
        self.assertEqual(
            first.stdout, second.stdout,
            "--report-only output is not byte-identical between two runs")
        self.assertIn("alouette solver workload report", first.stdout)
        self.assertIn("execution           = host", first.stdout)
        self.assertIn("transforms/advance  = 4", first.stdout)
        self.assertIn("solver buffers", first.stdout)
        self.assertIn("excluded", first.stdout)
        self.assertFalse(
            out.exists(),
            "--report-only created its output directory; a preflight is not a run")

    def testReportKeepsTheAccountingDuringARealRun(self):
        tmp = Path(tempfile.mkdtemp(prefix="cli_workload_report_"))
        out = tmp / "out_run"
        proc = self.runCli("--out", str(out), "--report")
        self.assertTrue((out / "runManifest.json").is_file(),
                        "--report did not write the run manifest")
        self.assertIn("alouette solver workload report", proc.stdout)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        CLI = Path(sys.argv[1])
        del sys.argv[1:]
    unittest.main(verbosity=2)
