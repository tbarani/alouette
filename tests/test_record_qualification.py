#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file test_record_qualification.py
# \brief Standalone failure-control tests for the minimal CTest recorder.
# \author Tommaso Barani

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


SOURCE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "record_qualification.py"
PASS_SUMMARY = "100% tests passed, 0 tests failed out of 1"
EXPECTED_DIAGNOSTICS = (
    "239:        NaN conductivity",
    "239:   ok   NaN conductivity",
    "239:            -> BoundaryConduction::setConductivity: rank 0: thermal conductivity must be positive and finite at every cell "
    "(a zero or negative k makes the operator singular and the harmonic face rule divides by the sum); "
    "first offender at flat index 0 = nan",
    "239:        Inf conductivity",
    "239:            -> BoundaryConduction::setConductivity: rank 0: thermal conductivity must be positive and finite at every cell "
    "(a zero or negative k makes the operator singular and the harmonic face rule divides by the sum); "
    "first offender at flat index 0 = inf",
    "239:        NaN source",
    "239:            -> BoundaryConduction::setSource: rank 0: the heat source must be finite at every cell; "
    "first offender at flat index 0 = nan",
    "239:   ok   solve with a NaN atol",
    "112: [rank 0] CASE 2 rank-0 NaN: caught std::invalid_argument: rank 0: PhaseFieldMap::compute: "
    "phi(1, 1, 0) = nan is not finite (a loud refusal, never a silent band reading)",
    "112: [rank 1] CASE 3 rank-1 NaN: caught std::invalid_argument: rank 1: PhaseFieldMap::compute: "
    "phi(1, 1, 0) = nan is not finite (a loud refusal, never a silent band reading)",
    "112: [rank 0] CASE 8 rank-1 NaN strain: caught: rank 1: MechanicsCell::assemblePolarisation: "
    "IsotropicLaw::stress: strain_0(0, 0, 0) = nan is not finite (the seam's loud refusal, LocalLaw.h)",
    "112: [rank 1] CASE 9 rank-1 mu = -1: caught: rank 1: MechanicsCell: IsotropicLaw: "
    "mu_voxels(0, 0, 0) = -1.000000 is not positive and finite "
    "(a non-physical stiffness is a loud refusal, not a NaN that propagates into C*)",
)


def loadRecorder(path):
    spec = importlib.util.spec_from_file_location("record_qualification_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

FAKE_CTEST = r'''#!/usr/bin/env python3
import os
import sys
import time

marker = os.environ.get("FAKE_CTEST_MARKER")
if marker:
    with open(marker, "a", encoding="utf-8") as handle:
        handle.write("invoked\n")

if "--version" in sys.argv:
    print("ctest fake-version")
    sys.exit(0)
mode = os.environ.get("FAKE_CTEST_MODE", "pass")
if mode == "missing":
    sys.exit(0)
if mode == "absent":
    print("No tests were found!!!")
    sys.exit(1)
if mode == "skip":
    print("1/1 Test #1: host.case ...........................***Skipped")
    print("100% tests passed, 0 tests failed out of 1")
    sys.exit(0)
if mode == "error":
    print("1/1 Test #1: host.case ...........................***Failed")
    print("0% tests passed, 1 tests failed out of 1")
    sys.exit(1)
if mode == "refusal":
    print("intentional solver refusal: illegal decomposition")
    print("0% tests passed, 1 tests failed out of 1")
    sys.exit(1)
if mode == "multiple":
    print("2/2 Test #2: another.case ........................ Passed")
    print("100% tests passed, 0 tests failed out of 2")
    sys.exit(0)
if mode == "timeout":
    time.sleep(30)
    sys.exit(0)
print("Test project: fake Host build")
print("1/1 Test #1: host.case ........................... Passed")
if mode == "nonfinite":
    print("metric = nan")
print("100% tests passed, 0 tests failed out of 1")
sys.exit(0)
'''


class RecordQualificationTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="record_qualification_")
        self.root = Path(self.tempdir.name)
        (self.root / "scripts").mkdir()
        self.script = self.root / "scripts" / "record_qualification.py"
        shutil.copy2(SOURCE_SCRIPT, self.script)
        self.recorder = loadRecorder(self.script)
        (self.root / ".gitignore").write_text("out/\n", encoding="utf-8")
        subprocess.run(
            ["git", "init", "-q"],
            cwd=self.root,
            check=True,
            capture_output=True,
        )
        self.build = self.root / "build"
        self.build.mkdir()
        (self.build / "CMakeCache.txt").write_text(
            "CMAKE_BUILD_TYPE:STRING=Release\n"
            "ALOUETTE_WITH_GPU:BOOL=OFF\n"
            "Kokkos_VERSION:STRING=4.7.0\n"
            "HEFFTE_DIR:PATH=/opt/heffte-decoy\n"
            "Heffte_DIR:PATH=/opt/heffte-actual\n"
            "_Python3_EXECUTABLE:FILEPATH=/usr/bin/python3-actual\n"
            "Python3_EXECUTABLE:FILEPATH=/usr/bin/python3-decoy\n",
            encoding="utf-8",
        )
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        self.fake_ctest = fake_bin / "ctest"
        self.fake_ctest.write_text(FAKE_CTEST, encoding="utf-8")
        self.fake_ctest.chmod(0o755)
        self.env = os.environ.copy()
        self.env["PATH"] = str(fake_bin) + os.pathsep + self.env.get("PATH", "")
        self.env["FAKE_CTEST_MODE"] = "pass"

    def tearDown(self):
        self.tempdir.cleanup()

    def runCli(self, *args, mode="pass"):
        env = self.env.copy()
        env["FAKE_CTEST_MODE"] = mode
        return subprocess.run(
            [sys.executable, str(self.script), *map(str, args)],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    def runCase(self, mode="pass", grid=(8, 4, 1)):
        args = [
            "--build",
            self.build,
            "--case",
            "host.case",
            "--ranks",
            "2",
        ]
        if grid is not None:
            args.extend(["--grid", *grid])
        return self.runCli(*args, mode=mode)

    def evidenceDirs(self):
        parent = self.root / "out" / "qualification"
        return sorted(parent.iterdir()) if parent.exists() else []

    def readRecord(self, result):
        dirs = self.evidenceDirs()
        self.assertEqual(len(dirs), 1, result.stdout + result.stderr)
        directory = dirs[0]
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        evidence = json.loads((directory / "evidence.json").read_text(encoding="utf-8"))
        return directory, summary, evidence

    def clearEvidence(self):
        shutil.rmtree(self.root / "out")

    def assertFailedRecord(self, result, reason_part=None):
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        directory, summary, evidence = self.readRecord(result)
        self.assertEqual(summary["status"], "fail")
        self.assertTrue(summary["reason"])
        if reason_part is not None:
            self.assertIn(reason_part, summary["reason"])
        self.assertTrue(summary["errors"])
        self.assertTrue((directory / "stdout.log").exists())
        self.assertTrue((directory / "stderr.log").exists())
        self.assertTrue((directory / "ctest.log").exists())
        return summary, evidence

    def testSuccessIsExactAndEachRunIsFreshAndIgnored(self):
        first = self.runCase()
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        first_dir, summary, evidence = self.readRecord(first)
        required = {
            "schemaVersion", "caseId", "revision", "execution", "fftKind",
            "grid", "ranks", "threadsPerRank", "placement", "steps",
            "samplesSeconds", "peakBytes", "reference", "errors", "limits",
            "status", "reason",
        }
        self.assertTrue(required.issubset(summary))
        self.assertEqual(summary["status"], "pass")
        self.assertEqual(summary["execution"], "host")
        self.assertEqual(summary["ranks"], 2)
        self.assertEqual(summary["grid"], [8, 4, 1])
        self.assertEqual(summary["threadsPerRank"], 1)
        self.assertIsNone(summary["samplesSeconds"])
        self.assertIsNone(summary["peakBytes"])
        self.assertEqual(evidence["command"][0], "ctest")
        self.assertEqual(
            evidence["command"][evidence["command"].index("-R") + 1],
            r"^host\.case$",
        )
        self.assertIn("--no-tests=error", evidence["command"])
        self.assertIn("-V", evidence["command"])
        self.assertEqual(evidence["environment"]["OMP_NUM_THREADS"], "1")
        self.assertEqual(evidence["build"]["dependencyVersions"]["Kokkos_VERSION"], "4.7.0")
        self.assertEqual(evidence["build"]["cmakeCache"]["Heffte_DIR"], "/opt/heffte-actual")
        self.assertEqual(
            evidence["build"]["cmakeCache"]["_Python3_EXECUTABLE"],
            "/usr/bin/python3-actual",
        )
        self.assertNotIn("Python3_EXECUTABLE", evidence["build"]["cmakeCache"])
        self.assertNotIn("NaN", (first_dir / "summary.json").read_text(encoding="utf-8"))
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", "--", str(first_dir.relative_to(self.root))],
            cwd=self.root,
            check=False,
        )
        self.assertEqual(ignored.returncode, 0)

        second = self.runCase()
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        dirs = self.evidenceDirs()
        self.assertEqual(len(dirs), 2)
        self.assertNotEqual(dirs[0], dirs[1])

    def testInvalidCliHasNoSideEffects(self):
        commands = [
            (),
            ("--build", self.build, "--case", "host.case", "--ranks", "0"),
            ("--build", self.build, "--case", "host.case", "--ranks", "1", "--grid", "8", "4"),
            ("--build", self.build, "--case", "host.case", "--ranks", "1", "--unknown"),
        ]
        for command in commands:
            with self.subTest(command=command):
                result = self.runCli(*command)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertFalse((self.root / "out").exists())

    def testGpuCacheIsRefusedBeforeCtest(self):
        cache = self.build / "CMakeCache.txt"
        cache.write_text(
            cache.read_text(encoding="utf-8").replace(
                "ALOUETTE_WITH_GPU:BOOL=OFF", "ALOUETTE_WITH_GPU:BOOL=ON"
            ),
            encoding="utf-8",
        )
        marker = self.root / "ctest-invoked"
        self.env["FAKE_CTEST_MARKER"] = str(marker)
        result = self.runCase()
        summary, evidence = self.assertFailedRecord(result, "ALOUETTE_WITH_GPU=ON")
        self.assertFalse(marker.exists())
        self.assertIsNone(summary["execution"])
        self.assertIsNone(evidence["exitStatus"])
        self.assertTrue(evidence["checks"]["cacheRefused"])
        self.assertFalse(evidence["checks"]["ctestAttempted"])

    def testAbsentTestIsNotAPass(self):
        result = self.runCase(mode="absent")
        self.assertFailedRecord(result, "absent")

    def testSkippedTestIsNotAPassEvenWithZeroExit(self):
        result = self.runCase(mode="skip")
        summary, evidence = self.assertFailedRecord(result, "skipped")
        self.assertEqual(evidence["exitStatus"], 0)
        self.assertTrue(evidence["checks"]["skipOrErrorMarker"])

    def testErrorAndMultipleTestResultsAreNotPasses(self):
        for mode in ("error", "multiple"):
            with self.subTest(mode=mode):
                result = self.runCase(mode=mode)
                self.assertFailedRecord(result)
                self.clearEvidence()

    def testIntentionalSolverRefusalIsPreservedAsFailure(self):
        result = self.runCase(mode="refusal")
        summary, evidence = self.assertFailedRecord(result, "status")
        self.assertIn(
            "intentional solver refusal",
            (self.evidenceDirs()[0] / "stdout.log").read_text(encoding="utf-8"),
        )
        self.assertNotEqual(evidence["exitStatus"], 0)

    def testMissingOutputIsNotAPass(self):
        result = self.runCase(mode="missing")
        self.assertFailedRecord(result, "missing CTest output")

    def testNonFiniteMetricIsNotAPass(self):
        result = self.runCase(mode="nonfinite")
        summary, evidence = self.assertFailedRecord(result, "non-finite")
        self.assertTrue(evidence["checks"]["nonFiniteMarker"])

    def testExpectedDiagnosticTextIsExempt(self):
        output = "\n".join((*EXPECTED_DIAGNOSTICS, PASS_SUMMARY))
        status, reason, checks = self.recorder.evaluateCtest(0, output, "", False)
        self.assertEqual(status, "pass", reason)
        self.assertFalse(checks["nonFiniteMarker"])

    def testActualNonFiniteMetricBesideDiagnosticIsNotExempt(self):
        diagnostic = next(line for line in EXPECTED_DIAGNOSTICS if "setConductivity" in line)
        cases = (
            ("before", "metric = nan\n" + diagnostic + "\n" + PASS_SUMMARY),
            ("after", diagnostic + "\nmetric = inf\n" + PASS_SUMMARY),
            ("same_line", diagnostic + " metric = nan\n" + PASS_SUMMARY),
            ("label_same_line", EXPECTED_DIAGNOSTICS[0] + " metric = inf\n" + PASS_SUMMARY),
        )
        for name, output in cases:
            with self.subTest(name=name):
                status, reason, checks = self.recorder.evaluateCtest(0, output, "", False)
                self.assertEqual(status, "fail")
                self.assertIn("non-finite", reason)
                self.assertTrue(checks["nonFiniteMarker"])

    def testRealSubprocessTimeoutIsNotAPass(self):
        module = self.recorder
        args = module.parseArgs([
            "--build", str(self.build),
            "--case", "host.case",
            "--ranks", "2",
        ])
        env = self.env.copy()
        env["FAKE_CTEST_MODE"] = "timeout"
        started = time.monotonic()
        with mock.patch.dict(os.environ, env, clear=True):
            with contextlib.redirect_stdout(io.StringIO()):
                returncode = module.record(args, timeout=0.05)
        elapsed = time.monotonic() - started
        self.assertEqual(returncode, 1)
        self.assertLess(elapsed, 5)
        directory, summary, evidence = self.readRecord(
            subprocess.CompletedProcess([], returncode, "", "")
        )
        self.assertEqual(summary["status"], "fail")
        self.assertIn("timeout", summary["reason"])
        self.assertTrue(evidence["timedOut"])
        self.assertIsNone(evidence["exitStatus"])
        self.assertTrue((directory / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
