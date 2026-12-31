#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file test_run_gates.py
# \brief Unit tests for scripts/run_gates.py.
# \author Tommaso Barani

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SOURCE_GATES = Path(__file__).resolve().parents[1] / "scripts" / "run_gates.py"
SOURCE_RECORDER = Path(__file__).resolve().parents[1] / "scripts" / "record_qualification.py"

FAKE_CTEST = r'''#!/usr/bin/env python3
import json, os, re, sys

mode = os.environ.get("FAKE_GATE_CTEST_MODE", "pass")
args = sys.argv[1:]
tests = json.loads(os.environ.get("FAKE_GATE_TESTS", "[]"))
if "--show-only=json-v1" in args:
    print(json.dumps({"tests": [{"name": name, "properties": []} for name in tests]}))
    sys.exit(0)
if "-N" in args:
    for i, name in enumerate(tests, 1):
        print("  Test #%d: %s" % (i, name))
    print("Total Tests: %d" % len(tests))
    sys.exit(0)

is_oversub = os.environ.get("OMPI_MCA_rmaps_base_oversubscribe") == "1"
if mode == "skip":
    print("1/1 Test #1: smoke ...***Skipped")
    print("100% tests passed, 0 tests failed out of 1")
    sys.exit(0)
if mode == "absent":
    print("No tests were found!!!")
    sys.exit(1)
if mode == "fail_serial" and "-LE" in args:
    print("1/1 Test #1: serial.bad ...***Failed")
    print("0% tests passed, 1 tests failed out of 1")
    sys.exit(1)
if mode == "fail_mpi" and "-L" in args and "mpi" in args:
    print("1/1 Test #1: mpi.bad ...***Failed")
    print("0% tests passed, 1 tests failed out of 1")
    sys.exit(1)
if mode == "timeout":
    print("1/1 Test #1: slow ...***Timeout")
    print("0% tests passed, 1 tests failed out of 1")
    sys.exit(1)
if mode == "cuda_warn":
    print("Kokkos::Cuda::initialize WARNING: running kernels compiled for wrong arch")
if is_oversub:
    print("1/1 Test #1: fft.r2c_ceiling_2d_np40 ... Passed")
    print("100% tests passed, 0 tests failed out of 1")
    sys.exit(0)
count = int(os.environ.get("FAKE_GATE_MATCH_COUNT", "1"))
if "-R" in args:
    pattern = re.compile(args[args.index("-R") + 1])
    matched = [t for t in tests if pattern.search(t)]
    count = len(matched)
    if count == 0:
        print("No tests were found!!!")
        sys.exit(1)
print("100%% tests passed, 0 tests failed out of %d" % max(1, count))
sys.exit(0)
'''

SMOKE_NAMES = [
    "fft.r2c_np2",
    "m2.r2c_np_invariance_2",
    "runtime.collective_validation",
    "eq.trial_retry_mpi",
    "checkpoint.integration_np2",
    "io.resume_pvd_2",
    "io.run_manifest_np2",
    "wave3.problems_coupling_mpi",
    "wave3.generic_boundary_fv_mpi",
    "eq.boundary_subset",
]


class RunGatesTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="run_gates_")
        self.root = Path(self.tempdir.name)
        (self.root / "scripts").mkdir()
        shutil.copy2(SOURCE_GATES, self.root / "scripts" / "run_gates.py")
        shutil.copy2(SOURCE_RECORDER, self.root / "scripts" / "record_qualification.py")
        check_docs = self.root / "scripts" / "check_docs.sh"
        check_docs.write_text("#!/usr/bin/env bash\necho PASS\nexit 0\n", encoding="utf-8")
        check_docs.chmod(0o755)
        (self.root / ".gitignore").write_text("out/\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True, capture_output=True)

        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        for name, body in (
            ("ctest", FAKE_CTEST),
            ("mpiexec", "#!/usr/bin/env bash\nexit 0\n"),
            ("nvidia-smi", "#!/usr/bin/env bash\necho 'T400, 580.0, 7.5, 4096, 3500'\n"),
        ):
            p = fake_bin / name
            p.write_text(body, encoding="utf-8")
            p.chmod(0o755)

        self.build = self.root / "build"
        self.build.mkdir()
        self.writeCache(gpu="OFF", mgis="OFF")

        self.env = os.environ.copy()
        self.env["PATH"] = str(fake_bin) + os.pathsep + self.env.get("PATH", "")
        self.env["FAKE_GATE_TESTS"] = json.dumps(SMOKE_NAMES)
        self.env["FAKE_GATE_CTEST_MODE"] = "pass"

    def tearDown(self):
        self.tempdir.cleanup()

    def writeCache(self, gpu="OFF", mgis="OFF"):
        mpiexec = self.root / "bin" / "mpiexec"
        (self.build / "CMakeCache.txt").write_text(
            "CMAKE_BUILD_TYPE:STRING=Release\n"
            "ALOUETTE_WITH_GPU:BOOL=%s\n"
            "ALOUETTE_WITH_MGIS:BOOL=%s\n"
            "MPIEXEC_EXECUTABLE:FILEPATH=%s\n" % (gpu, mgis, mpiexec),
            encoding="utf-8",
        )

    def runGate(self, *args, mode="pass"):
        env = self.env.copy()
        env["FAKE_GATE_CTEST_MODE"] = mode
        return subprocess.run(
            [sys.executable, str(self.root / "scripts" / "run_gates.py"), *args],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    def testMpiSmokePassAndFailureControls(self):
        summary_out = self.root / "out" / "smoke.json"
        res = self.runGate("--lane", "mpi-smoke", "--build", str(self.build), "--summary-out", str(summary_out))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        data = json.loads(summary_out.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "pass")
        self.assertNotIn("/home/", summary_out.read_text(encoding="utf-8"))

        for mode in ("skip", "absent", "timeout"):
            with self.subTest(mode=mode):
                bad = self.runGate("--lane", "mpi-smoke", "--build", str(self.build), mode=mode)
                self.assertEqual(bad.returncode, 1)

        self.writeCache(gpu="ON", mgis="OFF")
        refused = self.runGate("--lane", "mpi-smoke", "--build", str(self.build))
        self.assertEqual(refused.returncode, 1)

    def testHostLaneRefusalsAndOversubscribeIsolation(self):
        self.writeCache(gpu="ON", mgis="OFF")
        self.assertEqual(self.runGate("--lane", "host", "--build", str(self.build)).returncode, 1)

        self.writeCache(gpu="OFF", mgis="OFF")
        summary_out = self.root / "out" / "host.json"
        res = self.runGate(
            "--lane", "host",
            "--build", str(self.build),
            "--oversubscribe-regex", r"^fft\.r2c_ceiling_2d_np40$",
            "--summary-out", str(summary_out),
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        data = json.loads(summary_out.read_text(encoding="utf-8"))
        step_names = [s["name"] for s in data["steps"]]
        self.assertIn("mpi_oversubscribed_exception", step_names)

        self.assertEqual(self.runGate("--lane", "host", "--build", str(self.build), mode="fail_serial").returncode, 1)
        self.assertEqual(self.runGate("--lane", "host", "--build", str(self.build), mode="fail_mpi").returncode, 1)

        # Docs failure propagates.
        check_docs = self.root / "scripts" / "check_docs.sh"
        check_docs.write_text("#!/usr/bin/env bash\necho FAIL\nexit 1\n", encoding="utf-8")
        check_docs.chmod(0o755)
        self.assertEqual(self.runGate("--lane", "host", "--build", str(self.build)).returncode, 1)

    def testGpuLaneRejectsCudaInitWarning(self):
        self.writeCache(gpu="ON", mgis="OFF")
        ok = self.runGate("--lane", "gpu", "--build", str(self.build), mode="pass")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        warn = self.runGate("--lane", "gpu", "--build", str(self.build), mode="cuda_warn")
        self.assertEqual(warn.returncode, 1)


if __name__ == "__main__":
    unittest.main()
