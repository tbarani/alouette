#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file test_compare_qualification.py
# \brief Unit tests for scripts/compare_qualification.py.
# \author Tommaso Barani

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

COMPARE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_qualification.py"


def baseSummary(**overrides):
    data = {
        "schemaVersion": 1,
        "caseId": "ch.64x64",
        "revision": "abc1234",
        "dirty": False,
        "execution": "host",
        "fftKind": "r2c",
        "grid": [64, 64, 1],
        "ranks": 1,
        "threadsPerRank": 1,
        "placement": "1socket",
        "steps": 20,
        "samplesSeconds": [1.0, 1.02, 0.99],
        "peakBytes": 10 * 1024 * 1024,
        "reference": None,
        "errors": [],
        "limits": {"repeats": 3, "timeoutSeconds": 60},
        "status": "pass",
        "reason": None,
        "units": {"grid": "cells", "samplesSeconds": "s", "peakBytes": "bytes", "timeoutSeconds": "s"},
        "aggregation": "median",
        "timingScope": "full run",
        "hardware": {
            "system": "Linux",
            "machine": "x86_64",
            "cpuModel": "Test CPU",
            "sockets": 2,
            "physicalCores": 32,
        },
        "caseIdentity": {
            "mode": "run",
            "inputDigest": "sha256:input-a",
            "initialConditionDigest": "sha256:ic-a",
            "model": [{"kind": "spectral_evolution", "name": "ch", "model": "spinodal_ch"}],
            "fftKind": "r2c",
            "grid": [64, 64, 1],
            "steps": 20,
            "workCount": 64 * 64 * 1 * 20,
        },
        "metrics": {
            "finalTime": 0.2,
            "finalMetrics": {"ch.energy": 1.5, "ch.mass": 0.25},
        },
    }
    data.update(overrides)
    return data


class CompareQualificationTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="compare_qual_")
        self.root = Path(self.tempdir.name)

    def tearDown(self):
        self.tempdir.cleanup()

    def writeJson(self, name, obj):
        path = self.root / name
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        return path

    def runCompare(self, base_path, cand_path, extra=()):
        return subprocess.run(
            [
                sys.executable, str(COMPARE_SCRIPT),
                "--baseline", str(base_path),
                "--candidate", str(cand_path),
                *map(str, extra),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def testCompatiblePassAndBaselineUntouched(self):
        base = baseSummary()
        cand = baseSummary(revision="def5678", samplesSeconds=[1.01, 1.00, 1.03])
        bp = self.writeJson("base.json", base)
        cp = self.writeJson("cand.json", cand)
        before_bytes = bp.read_bytes()
        before_mtime = bp.stat().st_mtime_ns
        out = self.root / "report.json"

        res = self.runCompare(bp, cp, ("--out", out))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["metrics"]["status"], "pass")
        self.assertEqual(report["timing"]["status"], "pass")
        self.assertEqual(bp.read_bytes(), before_bytes)
        self.assertEqual(bp.stat().st_mtime_ns, before_mtime)

        # Explicitly refuse overwriting baseline.
        refused = self.runCompare(bp, cp, ("--out", bp))
        self.assertEqual(refused.returncode, 1)
        self.assertEqual(bp.read_bytes(), before_bytes)

    def testIncompatibleRecordsRejected(self):
        base = baseSummary()
        bp = self.writeJson("base.json", base)
        cases = (
            ("caseId", {"caseId": "other.case"}),
            ("execution", {"execution": "device"}),
            ("fftKind", {"fftKind": "c2c"}),
            ("grid", {"grid": [32, 32, 1]}),
            ("ranks", {"ranks": 2}),
            ("threadsPerRank", {"threadsPerRank": 2}),
            ("placement", {"placement": "2socket"}),
            ("steps", {"steps": 10}),
            ("timingScope", {"timingScope": "warm steps only"}),
            ("units", {"units": {"grid": "cells", "samplesSeconds": "ms", "peakBytes": "bytes", "timeoutSeconds": "s"}}),
            ("hardware", {"hardware": {"system": "Linux", "machine": "x86_64", "cpuModel": "Other CPU", "sockets": 1, "physicalCores": 8}}),
            ("inputDigest", {"caseIdentity": dict(base["caseIdentity"], inputDigest="sha256:input-b")}),
        )
        for label, overrides in cases:
            with self.subTest(axis=label):
                cp = self.writeJson("cand_%s.json" % label, baseSummary(**overrides))
                out = self.root / ("rep_%s.json" % label)
                res = self.runCompare(bp, cp, ("--out", out))
                self.assertEqual(res.returncode, 1, label)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(report["status"], "fail")
                self.assertTrue(report["incompatibilities"])

    def testAllowDiffExplicitExperiments(self):
        bp = self.writeJson("base.json", baseSummary())
        for axis, overrides in (
            ("execution", {"execution": "device"}),
            ("ranks", {"ranks": 2}),
            ("fftKind", {"fftKind": "c2c"}),
            ("hardware", {"hardware": {"system": "Linux", "machine": "x86_64", "cpuModel": "Other", "sockets": 1, "physicalCores": 16}}),
        ):
            with self.subTest(axis=axis):
                cp = self.writeJson("cand_allow_%s.json" % axis, baseSummary(**overrides))
                res = self.runCompare(bp, cp, ("--allow-diff", axis))
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def testStaleAnchorInvalidated(self):
        base = baseSummary()
        bp = self.writeJson("base.json", base)
        cp = self.writeJson("cand.json", baseSummary())
        for field, value in (
            ("model", [{"kind": "spectral_evolution", "name": "ch", "model": "other_model"}]),
            ("grid", [128, 128, 1]),
            ("initialConditionDigest", "sha256:ic-stale"),
        ):
            with self.subTest(field=field):
                anchor = {
                    "model": base["caseIdentity"]["model"],
                    "grid": base["caseIdentity"]["grid"],
                    "initialConditionDigest": base["caseIdentity"]["initialConditionDigest"],
                }
                anchor[field] = value
                ap = self.writeJson("anchor_%s.json" % field, anchor)
                res = self.runCompare(bp, cp, ("--anchor", ap))
                self.assertEqual(res.returncode, 1)
                self.assertIn("stale anchor", res.stdout)

    def testNumericalRegressionAndNonFiniteRejected(self):
        bp = self.writeJson("base.json", baseSummary())
        cp_bad = self.writeJson("cand_bad.json", baseSummary(metrics={"finalTime": 0.2, "finalMetrics": {"ch.energy": 1.6, "ch.mass": 0.25}}))
        res = self.runCompare(bp, cp_bad)
        self.assertEqual(res.returncode, 1)
        self.assertIn("regression", res.stdout)

        cp_nan = self.root / "cand_nan.json"
        cp_nan.write_text(json.dumps(baseSummary()).replace("1.5", "NaN"), encoding="utf-8")
        res_nan = self.runCompare(bp, cp_nan)
        self.assertEqual(res_nan.returncode, 1)
        self.assertIn("non-finite", res_nan.stderr)

    def testFailedRecordsRejected(self):
        bp_fail = self.writeJson("base_fail.json", baseSummary(status="fail", reason="boom"))
        cp_ok = self.writeJson("cand_ok.json", baseSummary())
        self.assertEqual(self.runCompare(bp_fail, cp_ok).returncode, 1)

        bp_ok = self.writeJson("base_ok.json", baseSummary())
        cp_fail = self.writeJson("cand_fail.json", baseSummary(status="fail", reason="boom"))
        self.assertEqual(self.runCompare(bp_ok, cp_fail).returncode, 1)

    def testTimingSlowdownPolicy(self):
        bp = self.writeJson("base.json", baseSummary(samplesSeconds=[1.0, 1.0, 1.0]))
        cp = self.writeJson("cand.json", baseSummary(samplesSeconds=[1.25, 1.25, 1.25]))
        out = self.root / "timing.json"
        res = self.runCompare(bp, cp, ("--out", out))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "investigate")
        self.assertEqual(report["timing"]["status"], "investigate")

        res_strict = self.runCompare(bp, cp, ("--fail-on-timing",))
        self.assertEqual(res_strict.returncode, 1)

    def testUnavailableVsZeroDistinguished(self):
        bp = self.writeJson("base_none.json", baseSummary(samplesSeconds=None, peakBytes=None))
        cp = self.writeJson("cand_zero.json", baseSummary(samplesSeconds=[0.0], peakBytes=0))
        out = self.root / "unavail.json"
        res = self.runCompare(bp, cp, ("--out", out))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["timing"]["status"], "unavailable")
        self.assertEqual(report["memory"]["status"], "unavailable")

        bp_zero = self.writeJson("base_zero.json", baseSummary(samplesSeconds=[0.0], peakBytes=0))
        out_zero = self.root / "zero.json"
        res_zero = self.runCompare(bp_zero, cp, ("--out", out_zero))
        self.assertEqual(res_zero.returncode, 0, res_zero.stdout + res_zero.stderr)
        report_zero = json.loads(out_zero.read_text(encoding="utf-8"))
        self.assertEqual(report_zero["timing"]["status"], "pass")
        self.assertEqual(report_zero["memory"]["status"], "ok")
        self.assertEqual(report_zero["memory"]["baselineBytes"], 0)

    def testNestedFinalMetricsComparedWithinTolerance(self):
        nested_base = baseSummary(metrics={
            "finalTime": 0.02,
            "finalMetrics": {"ch": {"dt": 0.001, "lyapunov": 14.798089538863051, "time": 0.02}},
        })
        nested_ok = baseSummary(metrics={
            "finalTime": 0.02,
            "finalMetrics": {"ch": {"dt": 0.001, "lyapunov": 14.798089538863051 + 1e-14, "time": 0.02}},
        })
        nested_bad = baseSummary(metrics={
            "finalTime": 0.02,
            "finalMetrics": {"ch": {"dt": 0.001, "lyapunov": 14.80, "time": 0.02}},
        })
        bp = self.writeJson("nested_base.json", nested_base)
        cp_ok = self.writeJson("nested_ok.json", nested_ok)
        cp_bad = self.writeJson("nested_bad.json", nested_bad)
        out_ok = self.root / "nested_ok_report.json"

        res_ok = self.runCompare(bp, cp_ok, ("--out", out_ok))
        self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
        rep = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(rep["metrics"]["compared"], 3)
        self.assertGreater(rep["metrics"]["maxAbsDiff"], 0.0)

        res_bad = self.runCompare(bp, cp_bad)
        self.assertEqual(res_bad.returncode, 1)
        self.assertIn("ch.lyapunov", res_bad.stdout)


if __name__ == "__main__":
    unittest.main()
