#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file run_gates.py
# \brief Reproducible local gate runner implementing the P4.2 matrix and P4.3 Host recipe.
# \author Tommaso Barani

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

SCHEMA_VERSION = 1

# Curated 2-rank MPI smoke suite (verified present in build/tests/CTestTestfile.cmake).
MPI_SMOKE_TESTS = (
    "fft.r2c_np2",
    "m2.r2c_np_invariance_2",
    "runtime.collective_validation",
    "eq.trial_retry_mpi",
    "checkpoint.integration_np2",
    "io.resume_pvd_2",
    "io.run_manifest_np2",
    "wave3.problems_coupling_mpi",
    "wave3.generic_boundary_fv_mpi",
)

CUDA_INIT_WARNING_RE = re.compile(r"Kokkos::Cuda::initialize\s+WARNING", re.IGNORECASE)
SUMMARY_RE = re.compile(
    r"^\s*(\d+)% tests passed,\s*(\d+) tests failed out of (\d+)\s*$",
    re.MULTILINE,
)
BAD_CTEST_RE = re.compile(
    r"\*\*\*(?:Skipped|Timeout|Failed|Exception|Not Run)\b|No tests were found!!!",
    re.IGNORECASE,
)


def loadRecorderModule(root):
    path = root / "scripts" / "record_qualification.py"
    spec = importlib.util.spec_from_file_location("alouette_record_qualification", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluateCtestBatch(returncode, stdout, stderr, expected_count=None, timed_out=False):
    output = stdout + "\n" + stderr
    matches = SUMMARY_RE.findall(output)
    bad_marker = BAD_CTEST_RE.search(output)
    observed = int(matches[-1][2]) if matches else None
    if timed_out:
        return "fail", "CTest timed out", observed
    if returncode is None:
        return "fail", "CTest could not be executed", observed
    if bad_marker:
        marker = bad_marker.group(0).lower()
        if "timeout" in marker:
            return "fail", "CTest reported a timeout", observed
        if "skipped" in marker:
            return "fail", "CTest reported a skipped test", observed
        return "fail", "CTest reported an absent or error result", observed
    if returncode != 0:
        return "fail", "CTest exited with status %d" % returncode, observed
    if not matches:
        return "fail", "missing CTest summary", observed
    percent, failed, total = (int(v) for v in matches[-1])
    if percent != 100 or failed != 0 or total < 1:
        return "fail", "unexpected CTest summary: %d%% passed, %d failed out of %d" % (
            percent, failed, total
        ), total
    if expected_count is not None and total != expected_count:
        return "fail", "expected %d tests, observed %d" % (expected_count, total), total
    return "pass", None, total


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(
        description="Run reproducible local qualification gates (P4.2 / P4.3).",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--lane",
        required=True,
        choices=("change", "mpi-smoke", "host", "gpu", "mgis", "p1", "p4-self"),
        help="gate lane to execute",
    )
    parser.add_argument("--build", default="build", help="CMake build directory (default: build)")
    parser.add_argument("--jobs", type=int, default=20, help="parallel jobs for build and serial CTest")
    parser.add_argument("--test-regex", default=None, help="optional focused CTest regex (change lane)")
    parser.add_argument("--build-first", action="store_true", help="run cmake --build before testing")
    parser.add_argument(
        "--oversubscribe-regex",
        default=None,
        help="explicit MPI test regex excluded from strict -j1 MPI pass and run separately with oversubscription",
    )
    parser.add_argument("--timeout", type=float, default=3600.0, help="per-step timeout in seconds")
    parser.add_argument("--summary-out", default=None, help="optional path to write sanitized gate summary JSON")
    return parser.parse_args(argv)


def newGateDir(root, recorder, lane):
    parent = root / "out" / "qualification"
    recorder.requireIgnored(root, parent)
    parent.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="gate-%s-" % lane, dir=str(parent)))
    try:
        recorder.requireIgnored(root, d)
    except Exception:
        d.rmdir()
        raise
    return d


def runStep(name, cmd, cwd, env, log_path, timeout):
    t0 = time.perf_counter()
    returncode = None
    timed_out = False
    stdout = ""
    stderr = ""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        returncode = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    except OSError as exc:
        stderr = "%s: %s\n" % (type(exc).__name__, exc)
    elapsed = time.perf_counter() - t0
    log_path.write_text(stdout + stderr, encoding="utf-8")
    return {
        "name": name,
        "command": list(cmd),
        "exitStatus": returncode,
        "timedOut": timed_out,
        "elapsedSeconds": elapsed,
        "log": log_path.name,
        "stdout": stdout,
        "stderr": stderr,
    }


def stripRawOutput(step, status, reason=None, extra=None):
    record = {
        "name": step["name"],
        "command": step["command"],
        "exitStatus": step["exitStatus"],
        "timedOut": step["timedOut"],
        "elapsedSeconds": step["elapsedSeconds"],
        "log": step["log"],
        "status": status,
        "reason": reason,
    }
    if extra:
        record.update(extra)
    return record


def captureInventory(build, cwd, env, gate_dir, timeout):
    text_step = runStep(
        "inventory_text",
        ["ctest", "--test-dir", str(build), "-N"],
        cwd,
        env,
        gate_dir / "inventory.log",
        timeout,
    )
    json_step = runStep(
        "inventory_json",
        ["ctest", "--test-dir", str(build), "--show-only=json-v1"],
        cwd,
        env,
        gate_dir / "inventory.json",
        timeout,
    )
    test_names = []
    label_counts = {}
    if json_step["exitStatus"] == 0 and not json_step["timedOut"]:
        try:
            payload = json.loads(json_step["stdout"])
            for entry in payload.get("tests", []):
                name = entry.get("name")
                if isinstance(name, str):
                    test_names.append(name)
                for prop in entry.get("properties", []):
                    if prop.get("name") == "LABELS" and isinstance(prop.get("value"), list):
                        for label in prop["value"]:
                            label_counts[label] = label_counts.get(label, 0) + 1
        except ValueError:
            pass
    inv_status = "pass" if (text_step["exitStatus"] == 0 and json_step["exitStatus"] == 0 and not text_step["timedOut"] and not json_step["timedOut"]) else "fail"
    inv_reason = None if inv_status == "pass" else "failed to capture CTest inventory"
    return (
        {
            "totalTests": len(test_names),
            "labelCounts": label_counts,
            "testNames": test_names,
        },
        stripRawOutput(text_step, inv_status, inv_reason, {"totalTests": len(test_names)}),
    )


def runCtestStep(name, args, cwd, env, log_path, timeout, expected_count=None, forbid_cuda_warning=False):
    step = runStep(name, ["ctest"] + args, cwd, env, log_path, timeout)
    status, reason, observed = evaluateCtestBatch(
        step["exitStatus"], step["stdout"], step["stderr"], expected_count, step["timedOut"]
    )
    if status == "pass" and forbid_cuda_warning:
        combined = step["stdout"] + "\n" + step["stderr"]
        if CUDA_INIT_WARNING_RE.search(combined):
            status = "fail"
            reason = "Kokkos::Cuda::initialize WARNING detected"
    return stripRawOutput(step, status, reason, {"testsObserved": observed})


def runGates(args):
    if args.jobs < 1:
        raise ValueError("--jobs must be >= 1")
    root = Path(__file__).resolve().parent.parent
    cwd = root
    recorder = loadRecorderModule(root)
    gate_dir = newGateDir(root, recorder, args.lane)
    build = Path(args.build).expanduser().resolve()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_PROC_BIND"] = "false"
    started = datetime.now(timezone.utc)
    git = recorder.gitInfo(root)
    build_info = recorder.buildInfo(build) if build.is_dir() else {"path": str(build), "cmakeCache": {}, "dependencyVersions": {}}
    execution = "device" if args.lane == "gpu" else "host"
    hw = recorder.hardwareInfo(execution)
    steps = []
    inventory_summary = None
    errors = []

    def addStep(rec):
        steps.append(rec)
        if rec["status"] != "pass":
            errors.append("%s: %s" % (rec["name"], rec.get("reason") or "failed"))

    with_gpu = build_info["cmakeCache"].get("ALOUETTE_WITH_GPU", "").strip().upper()
    with_mgis = build_info["cmakeCache"].get("ALOUETTE_WITH_MGIS", "").strip().upper()

    if args.lane == "p4-self":
        unittest_targets = [
            "tests/test_record_qualification.py",
            "tests/test_compare_qualification.py",
            "tests/test_run_gates.py",
        ]
        s = runStep(
            "p4_unittest",
            [sys.executable, "-m", "unittest", "-v"] + unittest_targets,
            cwd,
            env,
            gate_dir / "p4_unittest.log",
            args.timeout,
        )
        ok = s["exitStatus"] == 0 and not s["timedOut"]
        addStep(stripRawOutput(s, "pass" if ok else "fail", None if ok else "P4 unit tests failed"))
        if importlib.util.find_spec("pytest") is not None:
            s2 = runStep(
                "p2_p3_pytest",
                [sys.executable, "-m", "pytest", "-q", "scripts/test_bench_p2_host.py", "scripts/test_bench_p3_gpu.py"],
                cwd,
                env,
                gate_dir / "p2_p3_pytest.log",
                args.timeout,
            )
            ok2 = s2["exitStatus"] == 0 and not s2["timedOut"]
            addStep(stripRawOutput(s2, "pass" if ok2 else "fail", None if ok2 else "P2/P3 pytest checks failed"))
        else:
            steps.append({
                "name": "p2_p3_pytest",
                "command": None,
                "exitStatus": None,
                "timedOut": False,
                "elapsedSeconds": 0.0,
                "log": None,
                "status": "not_run",
                "reason": "pytest not installed in active Python",
            })

    elif args.lane == "change":
        if args.test_regex:
            if not build.is_dir():
                errors.append("build directory not found: %s" % build)
            else:
                addStep(runCtestStep(
                    "focused_ctest",
                    ["--test-dir", str(build), "-R", args.test_regex, "-j1", "--no-tests=error", "--output-on-failure"],
                    cwd, env, gate_dir / "focused_ctest.log", args.timeout,
                ))
        for name, cmd, log_name in (
            ("check_docs", ["./scripts/check_docs.sh"], "check_docs.log"),
            ("check_codegen_baseline", ["./scripts/check_codegen_baseline.sh"], "check_codegen_baseline.log"),
            ("git_diff_check", ["git", "diff", "--check"], "git_diff_check.log"),
        ):
            s = runStep(name, cmd, cwd, env, gate_dir / log_name, args.timeout)
            ok = s["exitStatus"] == 0 and not s["timedOut"]
            addStep(stripRawOutput(s, "pass" if ok else "fail", None if ok else "%s exited %s" % (name, s["exitStatus"])))

    elif args.lane == "mpi-smoke":
        if with_gpu == "ON":
            errors.append("refusing ALOUETTE_WITH_GPU=ON cache for Host mpi-smoke lane")
        else:
            mpiexec = recorder.resolveMpiexec(build)
            avail_cpus = hw.get("availableCpus")
            cpu_count = len(avail_cpus) if isinstance(avail_cpus, list) else (hw.get("logicalCpus") or 0)
            if not mpiexec:
                errors.append("mpiexec not found for mpi-smoke lane")
            elif cpu_count < 2:
                errors.append("insufficient available CPUs for 2-rank mpi-smoke (%d < 2)" % cpu_count)
            else:
                inv, inv_step = captureInventory(build, cwd, env, gate_dir, args.timeout)
                inventory_summary = {"totalTests": inv["totalTests"], "labelCounts": inv["labelCounts"]}
                addStep(inv_step)
                registered = set(inv["testNames"])
                missing = [name for name in MPI_SMOKE_TESTS if name not in registered]
                if missing:
                    errors.append("missing mpi-smoke tests in inventory: %s" % ", ".join(missing))
                else:
                    regex = "^(" + "|".join(re.escape(name) for name in MPI_SMOKE_TESTS) + ")$"
                    addStep(runCtestStep(
                        "mpi_smoke_tests",
                        ["--test-dir", str(build), "-j1", "-R", regex, "--no-tests=error", "--output-on-failure"],
                        cwd,
                        env,
                        gate_dir / "mpi_smoke.log",
                        args.timeout,
                        expected_count=len(MPI_SMOKE_TESTS),
                    ))

    elif args.lane == "host":
        if with_gpu == "ON":
            errors.append("refusing ALOUETTE_WITH_GPU=ON cache for Host verification lane")
        else:
            if args.build_first:
                s = runStep(
                    "build",
                    ["cmake", "--build", str(build), "-j%d" % args.jobs],
                    cwd,
                    env,
                    gate_dir / "build.log",
                    args.timeout,
                )
                ok = s["exitStatus"] == 0 and not s["timedOut"]
                addStep(stripRawOutput(s, "pass" if ok else "fail", None if ok else "cmake --build failed"))
            if not errors:
                inv, inv_step = captureInventory(build, cwd, env, gate_dir, args.timeout)
                inventory_summary = {"totalTests": inv["totalTests"], "labelCounts": inv["labelCounts"]}
                addStep(inv_step)
                addStep(runCtestStep(
                    "serial",
                    ["--test-dir", str(build), "-j%d" % args.jobs, "-LE", "mpi", "--no-tests=error", "--output-on-failure"],
                    cwd,
                    env,
                    gate_dir / "serial.log",
                    args.timeout,
                ))
                mpi_args = ["--test-dir", str(build), "-j1", "-L", "mpi", "--no-tests=error", "--output-on-failure"]
                if args.oversubscribe_regex:
                    mpi_args.extend(["-E", args.oversubscribe_regex])
                addStep(runCtestStep(
                    "mpi",
                    mpi_args,
                    cwd,
                    env,
                    gate_dir / "mpi.log",
                    args.timeout,
                ))
                if args.oversubscribe_regex:
                    ov_env = dict(env)
                    ov_env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
                    addStep(runCtestStep(
                        "mpi_oversubscribed_exception",
                        ["--test-dir", str(build), "-j1", "-R", args.oversubscribe_regex, "--no-tests=error", "--output-on-failure"],
                        cwd,
                        ov_env,
                        gate_dir / "mpi_oversubscribed.log",
                        args.timeout,
                    ))
                for name, cmd, log_name in (
                    ("check_docs", ["./scripts/check_docs.sh"], "docs.log"),
                    ("git_diff_check", ["git", "diff", "--check"], "diff_check.log"),
                ):
                    s = runStep(name, cmd, cwd, env, gate_dir / log_name, args.timeout)
                    ok = s["exitStatus"] == 0 and not s["timedOut"]
                    addStep(stripRawOutput(s, "pass" if ok else "fail", None if ok else "%s exited %s" % (name, s["exitStatus"])))

    elif args.lane == "gpu":
        if with_gpu != "ON":
            errors.append("refusing ALOUETTE_WITH_GPU!=ON cache for GPU lane")
        elif shutil.which("nvidia-smi") is None:
            errors.append("nvidia-smi not found for GPU lane")
        else:
            inv, inv_step = captureInventory(build, cwd, env, gate_dir, args.timeout)
            inventory_summary = {"totalTests": inv["totalTests"], "labelCounts": inv["labelCounts"]}
            addStep(inv_step)
            addStep(runCtestStep(
                "gpu_tests",
                ["--test-dir", str(build), "-j1", "-L", "gpu", "--no-tests=error", "--output-on-failure"],
                cwd,
                env,
                gate_dir / "gpu.log",
                args.timeout,
                forbid_cuda_warning=True,
            ))
            addStep(runCtestStep(
                "boundary_subset",
                ["--test-dir", str(build), "-j1", "-R", r"^eq\.boundary_subset$", "--no-tests=error", "--output-on-failure"],
                cwd,
                env,
                gate_dir / "boundary_subset.log",
                args.timeout,
                expected_count=1,
                forbid_cuda_warning=True,
            ))

    elif args.lane == "mgis":
        if with_gpu == "ON":
            errors.append("refusing ALOUETTE_WITH_GPU=ON cache for Host-only MGIS lane")
        elif with_mgis != "ON":
            errors.append("refusing ALOUETTE_WITH_MGIS!=ON cache for MGIS lane")
        else:
            inv, inv_step = captureInventory(build, cwd, env, gate_dir, args.timeout)
            inventory_summary = {"totalTests": inv["totalTests"], "labelCounts": inv["labelCounts"]}
            addStep(inv_step)
            addStep(runCtestStep(
                "mgis_tests",
                ["--test-dir", str(build), "-j1", "-R", "(mgis|MGIS)", "--no-tests=error", "--output-on-failure"],
                cwd,
                env,
                gate_dir / "mgis.log",
                args.timeout,
            ))

    elif args.lane == "p1":
        if with_gpu == "ON":
            errors.append("refusing ALOUETTE_WITH_GPU=ON cache for Host P1 lane")
        else:
            p1_out = gate_dir / "p1_summary.json"
            s = runStep(
                "report_p1",
                [sys.executable, "scripts/report_p1.py", "--build", str(build), "--summary-out", str(p1_out)],
                cwd,
                env,
                gate_dir / "report_p1.log",
                args.timeout,
            )
            ok = s["exitStatus"] == 0 and not s["timedOut"]
            addStep(stripRawOutput(s, "pass" if ok else "fail", None if ok else "report_p1.py failed"))

    finished = datetime.now(timezone.utc)
    status = "pass" if not errors else "fail"
    reason = None if not errors else errors[0]

    summary = {
        "schemaVersion": SCHEMA_VERSION,
        "lane": args.lane,
        "revision": git["revision"],
        "dirty": git["dirty"],
        "execution": execution,
        "status": status,
        "reason": reason,
        "errors": errors,
        "buildConfig": recorder.buildConfigFingerprint(build_info),
        "dependencyVersions": build_info.get("dependencyVersions", {}),
        "hardware": hw,
        "inventory": inventory_summary,
        "steps": steps,
        "createdUtc": started.isoformat(),
        "finishedUtc": finished.isoformat(),
        "evidenceDir": str(gate_dir),
    }
    recorder.writeJson(gate_dir / "gate_summary.json", summary)
    if args.summary_out:
        out_summary = dict(summary)
        try:
            out_summary["evidenceDir"] = str(gate_dir.resolve().relative_to(root))
        except ValueError:
            out_summary["evidenceDir"] = recorder.sanitizeText(str(gate_dir), root)
        out_summary = recorder.sanitizeObject(out_summary, root)
        recorder.writeJson(Path(args.summary_out), out_summary)
    print("%s: lane=%s %s" % (status, args.lane, gate_dir))
    return 0 if status == "pass" else 1


def main(argv=None):
    args = parseArgs(argv)
    try:
        return runGates(args)
    except Exception as exc:
        print("FAIL: gate runner error: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
