#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file report_p1.py
# \brief Run and validate P1 numerical verification suites and emit JSON tables.
# \author Tommaso Barani

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SCHEMA_VERSION = 1


def parseArgs(argv=None):
    """Parse CLI arguments for P1 verification recording."""
    parser = argparse.ArgumentParser(
        description="Run P1 verification suites and produce machine-readable tables.",
        allow_abbrev=False,
    )
    parser.add_argument("--build", required=True, help="Host CTest build directory")
    parser.add_argument(
        "--merge-cuda-json",
        help="Optional pre-recorded CUDA Host<->Device JSON from a separate CUDA-view shell",
    )
    parser.add_argument(
        "--summary-out",
        help="Optional path for tracked, machine-local-path-free JSON summary",
    )
    return parser.parse_args(argv)


def requireIgnored(root, path):
    """Ensure evidence directories stay git-ignored."""
    rel = path.relative_to(root)
    proc = subprocess.run(
        ["git", "check-ignore", "-q", "--", str(rel)],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"evidence directory is not git-ignored: {path}")


def readCacheValue(cache_path, key):
    """Read a single CMakeCache entry if present."""
    prefix = key + ":"
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(prefix) and "=" in line:
            return line.split("=", 1)[1].strip()
    return None


def validateFinite(obj, path="root"):
    """Recursively reject any NaN or infinite floating-point value."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite value at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            validateFinite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            validateFinite(v, f"{path}[{i}]")


def loadAndValidateJson(path):
    """Load JSON strictly rejecting NaN/Infinity tokens."""
    def rejectConstant(token):
        raise ValueError(f"non-finite JSON token '{token}' in {path}")

    data = json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=rejectConstant,
    )
    validateFinite(data, str(path))
    if data.get("status") != "pass":
        raise RuntimeError(f"JSON suite did not pass: {path}")
    return data


def runLogged(command, log_path, env):
    """Execute a command capturing stdout/stderr into log_path."""
    proc = subprocess.run(
        command,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    log_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
        raise RuntimeError(
            f"command failed (rc={proc.returncode}): {' '.join(command)}\n{tail}"
        )


def gitRevision(root):
    """Return current HEAD SHA or 'unknown'."""
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def main(argv=None):
    """Run Host P1 suites, validate JSON, and optionally emit summary tables."""
    args = parseArgs(argv)
    root = Path(__file__).resolve().parent.parent
    build = Path(args.build).resolve()
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        raise RuntimeError(f"missing CMakeCache.txt in {build}")
    if readCacheValue(cache, "ALOUETTE_WITH_GPU") == "ON":
        raise RuntimeError(
            "refusing ALOUETTE_WITH_GPU=ON build for Host report; run CUDA leg separately and pass --merge-cuda-json"
        )
    mpiexec = readCacheValue(cache, "MPIEXEC_EXECUTABLE")
    if not mpiexec or not Path(mpiexec).is_file():
        raise RuntimeError(f"MPIEXEC_EXECUTABLE not found: {mpiexec}")

    qual_root = root / "out" / "qualification"
    requireIgnored(root, qual_root)
    qual_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ev_dir = Path(tempfile.mkdtemp(prefix=f"p1-{stamp}-", dir=str(qual_root)))
    requireIgnored(root, ev_dir)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_PROC_BIND"] = "false"

    acc_bin = build / "tests" / "test_p1_accuracy_protocol"
    rst_bin = build / "tests" / "test_p1_restart_protocol"
    acc1_json = ev_dir / "accuracy_np1.json"
    acc2_json = ev_dir / "accuracy_np2.json"
    rst_json = ev_dir / "restart_host.json"

    runLogged([str(acc_bin), "--json", str(acc1_json)], ev_dir / "accuracy_np1.log", env)
    runLogged(
        [mpiexec, "-x", "OMP_NUM_THREADS=1", "-np", "2", str(acc_bin), "--json", str(acc2_json)],
        ev_dir / "accuracy_np2.log",
        env,
    )
    runLogged(
        [str(rst_bin), "--launcher", mpiexec, "--json", str(rst_json)],
        ev_dir / "restart_host.log",
        env,
    )

    acc1 = loadAndValidateJson(acc1_json)
    acc2 = loadAndValidateJson(acc2_json)
    rst = loadAndValidateJson(rst_json)
    for label, data in (("np1", acc1), ("np2", acc2)):
        for case in data["cases"]:
            if case.get("status") != "pass" or not case.get("positiveControl"):
                raise RuntimeError(f"{label} case {case['caseId']} missing passing positive control")

    cuda_data = None
    if args.merge_cuda_json:
        cuda_data = loadAndValidateJson(args.merge_cuda_json)

    summary = {
        "schemaVersion": SCHEMA_VERSION,
        "revision": gitRevision(root),
        "status": "pass",
        "accuracyNp1": {
            "ranks": acc1["ranks"],
            "cases": acc1["cases"],
            "energyPolicies": acc1["energyPolicies"],
        },
        "accuracyNp2": {
            "ranks": acc2["ranks"],
            "cases": acc2["cases"],
            "energyPolicies": acc2["energyPolicies"],
        },
        "restartMatrix": {
            "longRunNp1": rst["longRunNp1"]["longRuns"],
            "longRunNp2": rst["longRunNp2"]["longRuns"],
            "crossRank": rst["crossRank"],
            "fieldStateAbmRefused": rst["fieldStateAbmRefused"],
            "refusals": rst["refusals"],
        },
        "cudaHostDevice": cuda_data,
    }
    validateFinite(summary, "summary")

    evidence = {
        "schemaVersion": SCHEMA_VERSION,
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "revision": summary["revision"],
        "build": str(build),
        "mpiexec": mpiexec,
        "logs": [
            "accuracy_np1.log",
            "accuracy_np2.log",
            "restart_host.log",
        ],
        "summary": summary,
    }
    (ev_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.summary_out:
        out_path = Path(args.summary_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(f"PASS: P1 report recorded at {ev_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
