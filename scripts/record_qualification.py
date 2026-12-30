#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file record_qualification.py
# \brief Record one exact Host CTest with raw evidence and a versioned summary.
# \author Tommaso Barani
#
# Usage:
#   python3 scripts/record_qualification.py --build build --case NAME --ranks N [--grid X Y Z]
#
# The selected CTest owns its executable, MPI launch and workload. Ranks and grid
# are caller-supplied case identity for the summary; this minimal recorder does
# not rewrite that launch or collect solver metrics. Evidence is written below
# the repository's ignored out/ directory.

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

SCHEMA_VERSION = 1
DEFAULT_TIMEOUT_SECONDS = 3600
ENVIRONMENT_ALLOWLIST = (
    "OMP_NUM_THREADS",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "ALOUETTE_ALLOW_FFTW",
    "ALOUETTE_STRICT_SCALING",
)
CACHE_KEYS = {
    "CMAKE_BUILD_TYPE",
    "CMAKE_CXX_COMPILER",
    "CMAKE_CXX_COMPILER_VERSION",
    "CMAKE_PROJECT_VERSION",
    "Heffte_DIR",
    "_Python3_EXECUTABLE",
}
CACHE_PREFIXES = ("ALOUETTE_", "Kokkos_", "HEFFTE_", "MPI_", "HDF5_")
SUMMARY_RE = re.compile(
    r"^\s*(\d+)% tests passed,\s*(\d+) tests failed out of (\d+)\s*$",
    re.MULTILINE,
)
BAD_CTEST_RE = re.compile(
    r"\*\*\*(?:Skipped|Timeout|Failed|Exception|Not Run)\b|No tests were found!!!",
    re.IGNORECASE,
)
NON_FINITE_RE = re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:nan|inf(?:inity)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
EXPECTED_DIAGNOSTIC_RES = (
    re.compile(r"^\s*(?:\d+:)?\s*(?:ok\s+)?NaN conductivity\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:\d+:)?\s*(?:ok\s+)?Inf conductivity\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:\d+:)?\s*(?:ok\s+)?NaN source\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:\d+:)?\s*(?:ok\s+)?solve with a NaN atol\s*$", re.IGNORECASE),
    re.compile(
        r"BoundaryConduction::setConductivity: rank \d+: thermal conductivity must be positive and finite at every cell "
        r"\(a zero or negative k makes the operator singular and the harmonic face rule divides by the sum\); "
        r"first offender at flat index \d+ = (?:nan|inf)",
        re.IGNORECASE,
    ),
    re.compile(
        r"BoundaryConduction::setSource: rank \d+: the heat source must be finite at every cell; "
        r"first offender at flat index \d+ = nan",
        re.IGNORECASE,
    ),
    re.compile(
        r"CASE 2 rank-0 NaN: caught std::invalid_argument: rank 0: PhaseFieldMap::compute: "
        r"phi\(\d+, \d+, \d+\) = nan is not finite "
        r"\(a loud refusal, never a silent band reading\)",
        re.IGNORECASE,
    ),
    re.compile(
        r"CASE 3 rank-1 NaN: caught std::invalid_argument: rank 1: PhaseFieldMap::compute: "
        r"phi\(\d+, \d+, \d+\) = nan is not finite "
        r"\(a loud refusal, never a silent band reading\)",
        re.IGNORECASE,
    ),
    re.compile(
        r"CASE 8 rank-1 NaN strain: caught: rank 1: MechanicsCell::assemblePolarisation: "
        r"IsotropicLaw::stress: strain_0\(\d+, \d+, \d+\) = nan is not finite "
        r"\(the seam's loud refusal, LocalLaw\.h\)",
        re.IGNORECASE,
    ),
    re.compile(r"not a NaN that propagates into C\*", re.IGNORECASE),
)


def hasNonFiniteMetric(output):
    # Mask recognized diagnostic spans only; every other line and span is checked.
    for line in output.splitlines():
        masked = line
        for pattern in EXPECTED_DIAGNOSTIC_RES:
            masked = pattern.sub(lambda match: " " * len(match.group(0)), masked)
        if NON_FINITE_RE.search(masked):
            return True
    return False


class RecorderError(Exception):
    """An expected recorder refusal."""


def positiveInt(value):
    if not re.fullmatch(r"[0-9]+", value):
        raise argparse.ArgumentTypeError("expected a positive integer")
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def caseName(value):
    if not value or value.strip() != value or any(c in value for c in "\r\n"):
        raise argparse.ArgumentTypeError("expected a non-empty, single-line case name")
    return value


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(
        description="Record exactly one Host CTest and its raw evidence.",
        allow_abbrev=False,
    )
    parser.add_argument("--build", required=True, help="CTest build directory")
    parser.add_argument("--case", required=True, type=caseName, help="exact CTest name")
    parser.add_argument("--ranks", required=True, type=positiveInt)
    parser.add_argument("--grid", nargs=3, type=positiveInt, metavar=("X", "Y", "Z"))
    return parser.parse_args(argv)


def quietCommand(command, cwd):
    try:
        return subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def requireIgnored(root, path):
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise RecorderError("evidence directory must be inside the repository") from exc
    result = quietCommand(["git", "check-ignore", "-q", "--", str(relative)], root)
    if result is None or result.returncode != 0:
        raise RecorderError(
            "evidence directory is not ignored by git; refusing to record: %s" % path
        )


def newEvidenceDir(root, case):
    parent = root / "out" / "qualification"
    requireIgnored(root, parent)
    parent.mkdir(parents=True, exist_ok=True)
    safe_case = re.sub(r"[^A-Za-z0-9_.-]+", "_", case).strip("._") or "case"
    evidence_dir = Path(tempfile.mkdtemp(prefix=safe_case[:80] + "-", dir=str(parent)))
    try:
        requireIgnored(root, evidence_dir)
    except RecorderError:
        evidence_dir.rmdir()
        raise
    return evidence_dir


def gitInfo(root):
    revision_result = quietCommand(["git", "rev-parse", "HEAD"], root)
    status_result = quietCommand(["git", "status", "--porcelain"], root)
    revision = None
    if revision_result is not None and revision_result.returncode == 0:
        revision = revision_result.stdout.strip() or None
    status = None
    dirty = None
    if status_result is not None and status_result.returncode == 0:
        status = status_result.stdout
        dirty = bool(status.strip())
    return {"revision": revision, "dirty": dirty, "status": status}


def buildInfo(build):
    info = {"path": str(build), "cmakeCache": {}, "dependencyVersions": {}}
    cache = build / "CMakeCache.txt"
    try:
        with cache.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.rstrip("\n")
                if not line or line.startswith("//") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.split(":", 1)[0]
                if key not in CACHE_KEYS and not key.startswith(CACHE_PREFIXES):
                    continue
                info["cmakeCache"][key] = value
                if "VERSION" in key.upper():
                    info["dependencyVersions"][key] = value
    except OSError as exc:
        info["cmakeCacheError"] = str(exc)
    return info


def hardwareInfo():
    available = None
    if hasattr(os, "sched_getaffinity"):
        try:
            available = sorted(os.sched_getaffinity(0))
        except OSError:
            pass
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "logicalCpus": os.cpu_count(),
        "availableCpus": available,
    }


def environmentInfo(env):
    return {key: env[key] for key in ENVIRONMENT_ALLOWLIST if key in env}


def textValue(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def evaluateCtest(returncode, stdout, stderr, timed_out):
    output = stdout + "\n" + stderr
    matches = SUMMARY_RE.findall(output)
    bad_marker = BAD_CTEST_RE.search(output)
    non_finite = hasNonFiniteMetric(output)
    observed = int(matches[-1][2]) if matches else None
    checks = {
        "outputPresent": bool(output.strip()),
        "summaryCount": len(matches),
        "testsObserved": observed,
        "skipOrErrorMarker": bool(bad_marker),
        "nonFiniteMarker": bool(non_finite),
        "timedOut": timed_out,
    }
    if timed_out:
        return "fail", "CTest exceeded the recorder timeout", checks
    if returncode is None:
        return "fail", "CTest could not be executed", checks
    if bad_marker:
        marker = bad_marker.group(0).lower()
        if "timeout" in marker:
            return "fail", "CTest reported a timeout", checks
        if "skipped" in marker:
            return "fail", "CTest reported a skipped test", checks
        return "fail", "CTest reported an absent or error result", checks
    if returncode != 0:
        return "fail", "CTest exited with status %d" % returncode, checks
    if not output.strip():
        return "fail", "missing CTest output", checks
    if len(matches) != 1:
        return "fail", "missing or ambiguous CTest pass summary", checks
    percent, failed, total = (int(value) for value in matches[0])
    if (percent, failed, total) != (100, 0, 1):
        return "fail", "expected exactly one passing CTest; got %d%% passed, %d failed out of %d" % (
            percent,
            failed,
            total,
        ), checks
    if non_finite:
        return "fail", "non-finite metric in CTest output", checks
    return "pass", None, checks


def writeJson(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def record(args, timeout=DEFAULT_TIMEOUT_SECONDS):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    root = Path(__file__).resolve().parent.parent
    cwd = Path.cwd().resolve()
    build = Path(args.build).expanduser().resolve()
    evidence_dir = newEvidenceDir(root, args.case)
    build_info = buildInfo(build)
    cache_failure = None
    if build_info["cmakeCache"].get("ALOUETTE_WITH_GPU", "").strip().upper() == "ON":
        cache_failure = "refusing ALOUETTE_WITH_GPU=ON cache for Host recording"
    command = [
        "ctest",
        "--test-dir",
        str(build),
        "-R",
        "^" + re.escape(args.case) + "$",
        "--output-on-failure",
        "-V",
        "--no-tests=error",
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    started = datetime.now(timezone.utc)
    returncode = None
    timed_out = False
    ctest_attempted = False
    stdout = ""
    stderr = ""
    try:
        if cache_failure:
            raise RecorderError(cache_failure)
        ctest_attempted = True
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        returncode = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
    except RecorderError as exc:
        cache_failure = str(exc)
        stderr = cache_failure + "\n"
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = textValue(exc.stdout)
        stderr = textValue(exc.stderr)
    except OSError as exc:
        stderr = "%s: %s\n" % (type(exc).__name__, exc)
    finished = datetime.now(timezone.utc)
    status, reason, checks = evaluateCtest(returncode, stdout, stderr, timed_out)
    if cache_failure:
        status, reason = "fail", cache_failure
    checks["cacheRefused"] = bool(cache_failure)
    checks["ctestAttempted"] = ctest_attempted
    git = gitInfo(root)
    grid = list(args.grid) if args.grid is not None else None
    summary = {
        "schemaVersion": SCHEMA_VERSION,
        "caseId": args.case,
        "revision": git["revision"],
        "dirty": git["dirty"],
        "execution": None if cache_failure else "host",
        "fftKind": None,
        "grid": grid,
        "ranks": args.ranks,
        "threadsPerRank": 1,
        "placement": None,
        "steps": None,
        "samplesSeconds": None,
        "peakBytes": None,
        "reference": None,
        "errors": [] if status == "pass" else [reason],
        "limits": {"expectedTests": 1, "timeoutSeconds": timeout},
        "status": status,
        "reason": reason,
        "units": {
            "grid": "cells",
            "samplesSeconds": "s",
            "peakBytes": "bytes",
            "timeoutSeconds": "s",
        },
        "aggregation": "single CTest launch; no aggregation",
        "timingScope": "not measured; CTest status recording only",
        "createdUtc": started.isoformat(),
        "finishedUtc": finished.isoformat(),
        "evidenceDir": str(evidence_dir),
    }
    evidence = {
        "schemaVersion": SCHEMA_VERSION,
        "inputs": {
            "build": str(build),
            "case": args.case,
            "ranks": args.ranks,
            "grid": grid,
        },
        "command": command,
        "workingDirectory": str(cwd),
        "revision": git["revision"],
        "dirty": git["dirty"],
        "gitStatus": git["status"],
        "build": build_info,
        "environment": environmentInfo(env),
        "hardware": hardwareInfo(),
        "binding": {
            key: env[key]
            for key in ("OMP_PROC_BIND", "OMP_PLACES")
            if key in env
        },
        "exitStatus": returncode,
        "timedOut": timed_out,
        "checks": checks,
        "rawSamples": None,
        "logs": {
            "stdout": "stdout.log",
            "stderr": "stderr.log",
            "combined": "ctest.log",
        },
        "ignoredByGit": True,
        "metadataNote": "ranks and grid are caller-supplied identity; CTest owns the launch",
    }
    (evidence_dir / "stdout.log").write_text(stdout, encoding="utf-8")
    (evidence_dir / "stderr.log").write_text(stderr, encoding="utf-8")
    (evidence_dir / "ctest.log").write_text(stdout + stderr, encoding="utf-8")
    writeJson(evidence_dir / "evidence.json", evidence)
    writeJson(evidence_dir / "summary.json", summary)
    print("%s: %s" % (status, evidence_dir))
    return 0 if status == "pass" else 1


def main(argv=None):
    args = parseArgs(argv)
    try:
        return record(args)
    except Exception as exc:
        print("FAIL: recorder error: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
