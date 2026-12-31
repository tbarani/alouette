#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file record_qualification.py
# \brief Record one CTest or `alouette run` invocation with raw evidence and a versioned summary.
# \author Tommaso Barani
#
# Usage:
#   python3 scripts/record_qualification.py --build build --case NAME --ranks N [--grid X Y Z]
#   python3 scripts/record_qualification.py --mode run --build build --case NAME \
#     --config cfg.json --ranks N [--placement 1socket] [--repeats 3] [--summary-out summary.json]
#
# Evidence is written below the repository's ignored out/qualification/ directory.

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

SCHEMA_VERSION = 1
DEFAULT_TIMEOUT_SECONDS = 3600.0
DEFAULT_DETERMINISM_RTOL = 1e-12
DEFAULT_DETERMINISM_ATOL = 1e-12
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
SPACK_PACKAGE_CACHE_KEYS = (
    ("kokkos", ("Kokkos_DIR",)),
    ("heffte", ("Heffte_DIR", "HEFFTE_DIR")),
    ("openmpi", ("MPIEXEC_EXECUTABLE", "MPI_CXX_COMPILER")),
    ("hdf5", ("HDF5_C_LIBRARY_hdf5", "HDF5_DIR")),
    ("python", ("_Python3_EXECUTABLE",)),
    ("gcc", ("CMAKE_CXX_COMPILER",)),
    ("cuda", ("CUDAToolkit_ROOT", "CMAKE_CUDA_COMPILER", "Kokkos_CUDA_DIR")),
)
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
TIME_RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*([0-9]+)")
HOME_PATH_RE = re.compile(r"/home/[^\s\"',:;)]+")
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


class RecorderError(Exception):
    """An expected recorder refusal."""


def hasNonFiniteMetric(output):
    # Mask recognized diagnostic spans only; every other line and span is checked.
    for line in output.splitlines():
        masked = line
        for pattern in EXPECTED_DIAGNOSTIC_RES:
            masked = pattern.sub(lambda match: " " * len(match.group(0)), masked)
        if NON_FINITE_RE.search(masked):
            return True
    return False


def validateFinite(obj, path="root"):
    """Recursively reject NaN or infinite floating-point values."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite value at %s: %r" % (path, obj))
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            validateFinite(value, "%s.%s" % (path, key))
        return
    if isinstance(obj, list):
        for index, value in enumerate(obj):
            validateFinite(value, "%s[%d]" % (path, index))


def sanitizeText(value, root=None):
    """Strip repository root and machine-local /home/... path prefixes."""
    if root is not None:
        root_str = str(root)
        if root_str:
            value = value.replace(root_str, "<repo>")
    return HOME_PATH_RE.sub("<local-path>", value)


def sanitizeObject(obj, root=None):
    """Recursively sanitize strings inside JSON-like structures."""
    if isinstance(obj, str):
        return sanitizeText(obj, root)
    if isinstance(obj, list):
        return [sanitizeObject(item, root) for item in obj]
    if isinstance(obj, dict):
        return {key: sanitizeObject(value, root) for key, value in obj.items()}
    return obj


def positiveInt(value):
    if not re.fullmatch(r"[0-9]+", value):
        raise argparse.ArgumentTypeError("expected a positive integer")
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def positiveFloat(value):
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive finite number") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return parsed


def caseName(value):
    if not value or value.strip() != value or any(c in value for c in "\r\n"):
        raise argparse.ArgumentTypeError("expected a non-empty, single-line case name")
    return value


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(
        description="Record one CTest or `alouette run` invocation and its raw evidence.",
        allow_abbrev=False,
    )
    parser.add_argument("--mode", choices=("ctest", "run"), default=None,
                        help="recording mode: ctest (default) or run")
    parser.add_argument("--build", required=True, help="CTest / Alouette build directory")
    parser.add_argument("--case", required=True, type=caseName, help="case identifier (exact CTest name in ctest mode)")
    parser.add_argument("--ranks", required=True, type=positiveInt)
    parser.add_argument("--grid", nargs=3, type=positiveInt, metavar=("X", "Y", "Z"))
    parser.add_argument("--execution", choices=("host", "device"), default="host",
                        help="expected execution backend (default: host)")
    parser.add_argument("--fft-kind", choices=("r2c", "c2c"), default=None,
                        help="optional FFT representation annotation")
    parser.add_argument("--placement", default=None,
                        help="optional placement policy (e.g. 1socket, 2socket, smt64, single-gpu)")
    parser.add_argument("--steps", type=positiveInt, default=None,
                        help="optional step count (overrides coupling.steps in run mode)")
    parser.add_argument("--timeout", type=positiveFloat, default=DEFAULT_TIMEOUT_SECONDS,
                        help="per-launch timeout in seconds")
    parser.add_argument("--reference", default=None,
                        help="optional reference/anchor JSON file")
    parser.add_argument("--summary-out", default=None,
                        help="optional path to write a sanitized summary JSON")
    parser.add_argument("--config", default=None,
                        help="input JSON config for `alouette run` (required in run mode)")
    parser.add_argument("--repeats", type=positiveInt, default=None,
                        help="number of independent launches in run mode (default: 1)")
    parser.add_argument("--extra-arg", action="append", default=[],
                        help="repeatable extra CLI flag forwarded to `alouette run`")
    args = parser.parse_args(argv)
    if args.mode is None:
        args.mode = "run" if args.config is not None else "ctest"
    if args.mode == "ctest":
        if args.config is not None:
            parser.error("--config cannot be used with --mode ctest")
        if args.repeats is not None and args.repeats != 1:
            parser.error("--repeats > 1 is only supported in --mode run")
        if args.extra_arg:
            parser.error("--extra-arg is only supported in --mode run")
        args.repeats = 1
    else:
        if args.config is None:
            parser.error("--config is required in --mode run")
        if args.repeats is None:
            args.repeats = 1
    return args


def quietCommand(command, cwd=None, timeout=10):
    try:
        return subprocess.run(
            command,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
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


def resolveSpackVersion(raw_path, package):
    """Resolve symlinks on a Spack view path and extract package version."""
    if not raw_path:
        return None
    try:
        resolved = str(Path(raw_path).resolve())
    except OSError:
        resolved = str(raw_path)
    match = re.search(re.escape(package) + r"-([0-9][0-9A-Za-z.]*)", resolved)
    if match:
        return match.group(1)
    return None


def readAllCacheEntries(build):
    """Return raw CMakeCache key->value mapping (without filtering)."""
    entries = {}
    cache = build / "CMakeCache.txt"
    with cache.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or line.startswith("//") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.split(":", 1)[0]
            entries[key] = value
    return entries


def buildInfo(build):
    info = {"path": str(build), "cmakeCache": {}, "dependencyVersions": {}}
    try:
        all_entries = readAllCacheEntries(build)
    except OSError as exc:
        info["cmakeCacheError"] = str(exc)
        return info
    for key, value in all_entries.items():
        if key not in CACHE_KEYS and not key.startswith(CACHE_PREFIXES):
            continue
        info["cmakeCache"][key] = value
        if "VERSION" in key.upper():
            info["dependencyVersions"][key] = value
    for pkg, candidate_keys in SPACK_PACKAGE_CACHE_KEYS:
        if pkg in info["dependencyVersions"]:
            continue
        for ckey in candidate_keys:
            raw_val = all_entries.get(ckey)
            ver = resolveSpackVersion(raw_val, pkg)
            if ver:
                info["dependencyVersions"][pkg] = ver
                break
    return info


def buildConfigFingerprint(build_info):
    cache = build_info.get("cmakeCache", {})
    return {
        "buildType": cache.get("CMAKE_BUILD_TYPE") or None,
        "withGpu": cache.get("ALOUETTE_WITH_GPU") or None,
        "withMgis": cache.get("ALOUETTE_WITH_MGIS") or None,
        "allowFftw": cache.get("ALOUETTE_ALLOW_FFTW") or None,
        "hostFftBackend": cache.get("ALOUETTE_HOST_FFT_BACKEND") or None,
        "compiler": cache.get("CMAKE_CXX_COMPILER_VERSION") or None,
    }


def queryCpuModel():
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def querySocketsAndCores():
    proc = quietCommand(["lscpu", "-p=CORE,SOCKET"], timeout=5)
    if proc is None or proc.returncode != 0:
        return None, None
    pairs = set()
    sockets = set()
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            core_id = int(parts[0])
            sock_id = int(parts[1])
            pairs.add((sock_id, core_id))
            sockets.add(sock_id)
    if not pairs:
        return None, None
    return len(sockets), len(pairs)


def queryMemoryTotalBytes():
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    except OSError:
        pass
    return None


def queryGpuInfo():
    proc = quietCommand(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        timeout=5,
    )
    if proc is None or proc.returncode != 0 or not proc.stdout.strip():
        return None
    parts = [part.strip() for part in proc.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 5:
        return None
    try:
        mem_total = int(float(parts[3]) * 1024 * 1024)
        mem_free = int(float(parts[4]) * 1024 * 1024)
    except ValueError:
        mem_total = None
        mem_free = None
    return {
        "name": parts[0],
        "driverVersion": parts[1],
        "computeCap": parts[2],
        "memoryTotalBytes": mem_total,
        "memoryFreeBytes": mem_free,
    }


def hardwareInfo(execution="host"):
    available = None
    if hasattr(os, "sched_getaffinity"):
        try:
            available = sorted(os.sched_getaffinity(0))
        except OSError:
            pass
    sockets, physical_cores = querySocketsAndCores()
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "logicalCpus": os.cpu_count(),
        "availableCpus": available,
        "cpuModel": queryCpuModel(),
        "sockets": sockets,
        "physicalCores": physical_cores,
        "memoryTotalBytes": queryMemoryTotalBytes(),
    }
    if execution == "device":
        info["gpu"] = queryGpuInfo()
    return info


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


def checkExecutionCache(execution, build_info):
    with_gpu = build_info["cmakeCache"].get("ALOUETTE_WITH_GPU", "").strip().upper()
    if execution == "host" and with_gpu == "ON":
        return "refusing ALOUETTE_WITH_GPU=ON cache for Host recording"
    if execution == "device" and with_gpu != "ON":
        return "refusing ALOUETTE_WITH_GPU!=ON cache for Device recording"
    return None


def writeJson(path, value):
    validateFinite(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def loadStrictJson(path):
    def rejectConstant(token):
        raise ValueError("non-finite JSON constant: %s" % token)

    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=rejectConstant)
    validateFinite(data)
    return data


def loadReference(path):
    if path is None:
        return None
    ref = loadStrictJson(path)
    if not isinstance(ref, dict):
        raise RecorderError("reference file must contain a JSON object: %s" % path)
    return ref


def canonicalDigest(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def extractModelSummary(config):
    problems = config.get("problems")
    if not isinstance(problems, list):
        return None
    summary = []
    for item in problems:
        if not isinstance(item, dict):
            continue
        entry = {}
        for key in ("kind", "name", "model", "scheme", "homogenizationKind"):
            if key in item:
                entry[key] = item[key]
        summary.append(entry)
    return summary


def extractGridFromDomain(domain):
    if not isinstance(domain, dict):
        return None
    nx = domain.get("nx")
    ny = domain.get("ny")
    if isinstance(nx, int) and isinstance(ny, int) and nx > 0 and ny > 0:
        nz = domain.get("nz", 1)
        if isinstance(nz, int) and nz > 0:
            return [nx, ny, nz]
    return None


def extractConfigIdentity(config, steps_override=None, extra_args=None, fft_kind=None):
    coupling = config.get("coupling")
    effective_coupling = dict(coupling) if isinstance(coupling, dict) else coupling
    if isinstance(effective_coupling, dict) and steps_override is not None:
        effective_coupling["steps"] = steps_override
    payload = {
        "domain": config.get("domain"),
        "fields": config.get("fields"),
        "problems": config.get("problems"),
        "coupling": effective_coupling,
        "parameters": config.get("parameters"),
        "extraArgs": list(extra_args or []),
    }
    grid = extractGridFromDomain(config.get("domain"))
    steps = None
    if steps_override is not None:
        steps = steps_override
    elif isinstance(coupling, dict) and isinstance(coupling.get("steps"), int) and not isinstance(coupling.get("steps"), bool):
        steps = coupling.get("steps")
    work_count = None
    if grid is not None and steps is not None:
        work_count = grid[0] * grid[1] * grid[2] * steps
    fields = config.get("fields")
    ic_digest = canonicalDigest(fields) if fields is not None else None
    return {
        "mode": "run",
        "inputDigest": canonicalDigest(payload),
        "initialConditionDigest": ic_digest,
        "model": extractModelSummary(config),
        "fftKind": fft_kind,
        "grid": grid,
        "steps": steps,
        "workCount": work_count,
    }


def resolveMpiexec(build):
    try:
        entries = readAllCacheEntries(build)
        candidate = entries.get("MPIEXEC_EXECUTABLE")
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    except OSError:
        pass
    return shutil.which("mpiexec")


def buildMpiPrefix(mpiexec, ranks, placement):
    if placement is None:
        if ranks <= 1:
            return []
        return [mpiexec, "-x", "OMP_NUM_THREADS=1", "-x", "OMP_PROC_BIND=false", "-np", str(ranks)]
    if placement == "single-gpu":
        if ranks != 1:
            raise RecorderError("placement 'single-gpu' requires --ranks 1")
        return []
    base = [mpiexec, "-x", "OMP_NUM_THREADS=1", "-x", "OMP_PROC_BIND=false"]
    if placement == "1socket":
        if ranks > 16:
            raise RecorderError("1socket placement exceeds 16 physical cores: ranks=%d" % ranks)
        return base + ["--map-by", "core", "--bind-to", "core", "-np", str(ranks)]
    if placement == "2socket":
        if ranks < 2 or ranks % 2 != 0 or ranks > 32:
            raise RecorderError("2socket placement requires even 2..32 ranks: ranks=%d" % ranks)
        return base + ["--map-by", "ppr:%d:socket" % (ranks // 2), "--bind-to", "core", "-np", str(ranks)]
    if placement == "smt64":
        if ranks != 64:
            raise RecorderError("smt64 placement requires ranks=64: ranks=%d" % ranks)
        return base + [
            "--use-hwthread-cpus",
            "--map-by",
            "hwthread",
            "--bind-to",
            "hwthread",
            "-np",
            "64",
        ]
    if ranks > 1:
        return base + ["-np", str(ranks)]
    return []


def parsePeakRssBytes(time_file):
    if not time_file.exists():
        return None
    text = time_file.read_text(encoding="utf-8", errors="replace")
    match = TIME_RSS_RE.search(text)
    if not match:
        return None
    return int(match.group(1)) * 1024


def computeTimingStats(samples):
    if not samples:
        return None
    med = statistics.median(samples)
    lo = min(samples)
    hi = max(samples)
    spread = (hi - lo) / med if med > 0.0 else 0.0
    return {
        "medianSeconds": med,
        "minSeconds": lo,
        "maxSeconds": hi,
        "spreadFraction": spread,
    }


def flattenMetrics(obj, prefix=""):
    """Flatten nested JSON metric dicts into dotted keys (preserving scalars/lists)."""
    flat = {}
    if not isinstance(obj, dict):
        return flat
    for key, value in obj.items():
        dotted = "%s.%s" % (prefix, key) if prefix else str(key)
        if isinstance(value, dict) and value:
            flat.update(flattenMetrics(value, dotted))
        else:
            flat[dotted] = value
    return flat


def metricsAgree(ref_metrics, cur_metrics, rtol=DEFAULT_DETERMINISM_RTOL, atol=DEFAULT_DETERMINISM_ATOL):
    flat_ref = flattenMetrics(ref_metrics)
    flat_cur = flattenMetrics(cur_metrics)
    if set(flat_ref.keys()) != set(flat_cur.keys()):
        return False, "finalMetrics keys differ across repeats"
    for key in sorted(flat_ref.keys()):
        a = flat_ref[key]
        b = flat_cur[key]
        if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
            if not (math.isfinite(a) and math.isfinite(b)):
                return False, "non-finite metric %s" % key
            tol = max(atol, rtol * max(1.0, abs(float(a))))
            if abs(float(a) - float(b)) > tol:
                return False, "non-deterministic metric %s across repeats: %r vs %r" % (key, a, b)
        elif a != b:
            return False, "non-deterministic metric %s across repeats: %r vs %r" % (key, a, b)
    return True, None


def writeSummaryOut(summary, path_str, root):
    if not path_str:
        return
    out_path = Path(path_str)
    sanitized = dict(summary)
    ev_dir = sanitized.get("evidenceDir")
    if isinstance(ev_dir, str):
        try:
            sanitized["evidenceDir"] = str(Path(ev_dir).resolve().relative_to(root))
        except ValueError:
            sanitized["evidenceDir"] = sanitizeText(ev_dir, root)
    sanitized = sanitizeObject(sanitized, root)
    writeJson(out_path, sanitized)


def recordCtest(args, root, cwd, build, evidence_dir, build_info, reference, timeout):
    cache_failure = checkExecutionCache(args.execution, build_info)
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
    hw = hardwareInfo(args.execution)
    summary = {
        "schemaVersion": SCHEMA_VERSION,
        "caseId": args.case,
        "revision": git["revision"],
        "dirty": git["dirty"],
        "execution": None if cache_failure else args.execution,
        "fftKind": args.fft_kind,
        "grid": grid,
        "ranks": args.ranks,
        "threadsPerRank": 1,
        "placement": args.placement,
        "steps": args.steps,
        "samplesSeconds": None,
        "peakBytes": None,
        "reference": reference,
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
        "hardware": hw,
        "caseIdentity": {
            "mode": "ctest",
            "grid": grid,
            "fftKind": args.fft_kind,
            "steps": args.steps,
            "buildConfig": buildConfigFingerprint(build_info),
        },
    }
    evidence = {
        "schemaVersion": SCHEMA_VERSION,
        "mode": "ctest",
        "inputs": {
            "build": str(build),
            "case": args.case,
            "ranks": args.ranks,
            "grid": grid,
            "execution": args.execution,
            "fftKind": args.fft_kind,
            "placement": args.placement,
            "steps": args.steps,
        },
        "command": command,
        "workingDirectory": str(cwd),
        "revision": git["revision"],
        "dirty": git["dirty"],
        "gitStatus": git["status"],
        "build": build_info,
        "environment": environmentInfo(env),
        "hardware": hw,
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
    writeSummaryOut(summary, args.summary_out, root)
    print("%s: %s" % (status, evidence_dir))
    return 0 if status == "pass" else 1


def recordRun(args, root, cwd, build, evidence_dir, build_info, reference, timeout):
    started = datetime.now(timezone.utc)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    hw = hardwareInfo(args.execution)
    git = gitInfo(root)
    cache_failure = checkExecutionCache(args.execution, build_info)
    alouette_bin = build / "src" / "alouette"
    time_bin = "/usr/bin/time"
    has_time_bin = Path(time_bin).is_file() and os.access(time_bin, os.X_OK)

    config_path = Path(args.config).expanduser().resolve()
    config_data = None
    cfg_copy = evidence_dir / "input_config.json"
    preflight_failure = cache_failure
    if not preflight_failure:
        if not config_path.is_file():
            preflight_failure = "input config file not found: %s" % config_path
        else:
            try:
                config_data = loadStrictJson(config_path)
                if not isinstance(config_data, dict):
                    preflight_failure = "input config must be a JSON object"
                else:
                    shutil.copy2(config_path, cfg_copy)
            except (OSError, ValueError) as exc:
                preflight_failure = "failed to load input config: %s" % exc
    if not preflight_failure:
        if not alouette_bin.is_file() or not os.access(alouette_bin, os.X_OK):
            preflight_failure = "alouette binary missing or not executable: %s" % alouette_bin

    mpi_prefix = []
    if not preflight_failure and (args.ranks > 1 or args.placement in ("1socket", "2socket", "smt64")):
        mpiexec = resolveMpiexec(build)
        if not mpiexec:
            preflight_failure = "mpiexec not found for ranks=%d placement=%r" % (args.ranks, args.placement)
        else:
            try:
                mpi_prefix = buildMpiPrefix(mpiexec, args.ranks, args.placement)
            except RecorderError as exc:
                preflight_failure = str(exc)

    case_identity = {
        "mode": "run",
        "inputDigest": None,
        "initialConditionDigest": None,
        "model": None,
        "fftKind": args.fft_kind,
        "grid": list(args.grid) if args.grid is not None else None,
        "steps": args.steps,
        "workCount": None,
        "buildConfig": buildConfigFingerprint(build_info),
    }
    if config_data is not None:
        ident = extractConfigIdentity(
            config_data,
            steps_override=args.steps,
            extra_args=args.extra_arg,
            fft_kind=args.fft_kind,
        )
        ident["buildConfig"] = buildConfigFingerprint(build_info)
        case_identity = ident

    samples_seconds = []
    peak_bytes_samples = []
    repeat_records = []
    errors = []
    all_stdout = []
    all_stderr = []
    any_timed_out = False
    ref_metrics = None
    manifest_grid = case_identity["grid"]
    manifest_steps = case_identity["steps"]
    manifest_final_time = None
    manifest_final_metrics = None
    resolved_fft_kind = args.fft_kind
    last_command = None

    if preflight_failure:
        errors.append(preflight_failure)
        all_stderr.append(preflight_failure + "\n")
    else:
        for idx in range(args.repeats):
            run_out = evidence_dir / ("run_%d" % idx)
            run_out.mkdir(parents=True, exist_ok=True)
            time_file = run_out / "time.txt"
            inner_cmd = mpi_prefix + [
                str(alouette_bin),
                "run",
                "--config",
                str(cfg_copy),
                "--out",
                str(run_out),
                "--execution",
                args.execution,
            ]
            if args.steps is not None:
                inner_cmd.extend(["--steps", str(args.steps)])
            inner_cmd.extend(args.extra_arg)
            cmd = [time_bin, "-v", "-o", str(time_file)] + inner_cmd if has_time_bin else inner_cmd
            last_command = cmd

            returncode = None
            timed_out = False
            stdout = ""
            stderr = ""
            t0 = time.perf_counter()
            try:
                completed = subprocess.run(
                    cmd,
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
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                any_timed_out = True
                stdout = textValue(exc.stdout)
                stderr = textValue(exc.stderr)
            except OSError as exc:
                stderr = "%s: %s\n" % (type(exc).__name__, exc)
            elapsed = time.perf_counter() - t0
            samples_seconds.append(elapsed)
            (run_out / "stdout.log").write_text(stdout, encoding="utf-8")
            (run_out / "stderr.log").write_text(stderr, encoding="utf-8")
            all_stdout.append("=== run_%d ===\n%s" % (idx, stdout))
            all_stderr.append("=== run_%d ===\n%s" % (idx, stderr))

            peak = parsePeakRssBytes(time_file) if has_time_bin else None
            if peak is not None:
                peak_bytes_samples.append(peak)

            rep_error = None
            manifest_path = run_out / "runManifest.json"
            manifest = None
            if timed_out:
                rep_error = "run_%d exceeded timeout (%gs)" % (idx, timeout)
            elif returncode is None:
                rep_error = "run_%d could not be executed" % idx
            elif returncode != 0:
                rep_error = "run_%d exited with status %d" % (idx, returncode)
            elif hasNonFiniteMetric(stdout + "\n" + stderr):
                rep_error = "run_%d emitted non-finite metric in output" % idx
            elif not manifest_path.is_file():
                rep_error = "run_%d did not produce runManifest.json" % idx
            else:
                try:
                    manifest = loadStrictJson(manifest_path)
                except (OSError, ValueError) as exc:
                    rep_error = "run_%d produced invalid or non-finite runManifest.json: %s" % (idx, exc)

            if rep_error is None and manifest is not None:
                if manifest.get("status") != "completed":
                    rep_error = "run_%d manifest status=%r (expected 'completed')" % (idx, manifest.get("status"))
                elif manifest.get("execution") != args.execution:
                    rep_error = "run_%d manifest execution=%r (expected %r)" % (
                        idx,
                        manifest.get("execution"),
                        args.execution,
                    )
                else:
                    coupling = manifest.get("coupling")
                    if isinstance(coupling, dict):
                        c_steps = coupling.get("completed_steps")
                        if isinstance(c_steps, int) and not isinstance(c_steps, bool):
                            manifest_steps = c_steps
                    dom_grid = extractGridFromDomain(manifest.get("domain"))
                    if dom_grid is not None:
                        manifest_grid = dom_grid
                    if resolved_fft_kind is None and isinstance(manifest.get("fftKind"), str):
                        resolved_fft_kind = manifest.get("fftKind")
                    ft = manifest.get("final_time")
                    if isinstance(ft, (int, float)) and not isinstance(ft, bool):
                        manifest_final_time = float(ft)
                    fm = manifest.get("final_metrics")
                    if not isinstance(fm, dict):
                        rep_error = "run_%d manifest missing final_metrics object" % idx
                    else:
                        if ref_metrics is None:
                            ref_metrics = fm
                            manifest_final_metrics = fm
                        else:
                            ok_det, det_reason = metricsAgree(ref_metrics, fm)
                            if not ok_det:
                                rep_error = "run_%d: %s" % (idx, det_reason)

            if rep_error is not None:
                errors.append(rep_error)

            repeat_records.append({
                "index": idx,
                "exitStatus": returncode,
                "timedOut": timed_out,
                "elapsedSeconds": elapsed,
                "peakBytes": peak,
                "manifestPresent": manifest_path.is_file(),
                "error": rep_error,
            })

    finished = datetime.now(timezone.utc)
    status = "pass" if not errors else "fail"
    reason = None if not errors else errors[0]

    case_identity["grid"] = manifest_grid
    case_identity["steps"] = manifest_steps
    case_identity["fftKind"] = resolved_fft_kind
    if manifest_grid is not None and manifest_steps is not None:
        case_identity["workCount"] = manifest_grid[0] * manifest_grid[1] * manifest_grid[2] * manifest_steps

    peak_bytes = max(peak_bytes_samples) if peak_bytes_samples else None
    timing_stats = computeTimingStats(samples_seconds) if samples_seconds else None

    summary = {
        "schemaVersion": SCHEMA_VERSION,
        "caseId": args.case,
        "revision": git["revision"],
        "dirty": git["dirty"],
        "execution": None if cache_failure else args.execution,
        "fftKind": resolved_fft_kind,
        "grid": manifest_grid,
        "ranks": args.ranks,
        "threadsPerRank": 1,
        "placement": args.placement,
        "steps": manifest_steps,
        "samplesSeconds": samples_seconds if samples_seconds else None,
        "peakBytes": peak_bytes,
        "reference": reference,
        "errors": errors,
        "limits": {
            "repeats": args.repeats,
            "timeoutSeconds": timeout,
            "determinismRtol": DEFAULT_DETERMINISM_RTOL,
            "determinismAtol": DEFAULT_DETERMINISM_ATOL,
        },
        "status": status,
        "reason": reason,
        "units": {
            "grid": "cells",
            "samplesSeconds": "s",
            "peakBytes": "bytes",
            "timeoutSeconds": "s",
        },
        "aggregation": "median across %d independent launches (min/max/spread reported)" % args.repeats
        if args.repeats > 1
        else "single `alouette run` launch; no aggregation",
        "timingScope": "full `alouette run` process wall time (includes startup, init, solve, outputs)",
        "createdUtc": started.isoformat(),
        "finishedUtc": finished.isoformat(),
        "evidenceDir": str(evidence_dir),
        "hardware": hw,
        "caseIdentity": case_identity,
        "metrics": {
            "finalTime": manifest_final_time,
            "finalMetrics": manifest_final_metrics,
            "timingStats": timing_stats,
        },
    }
    evidence = {
        "schemaVersion": SCHEMA_VERSION,
        "mode": "run",
        "inputs": {
            "build": str(build),
            "case": args.case,
            "config": str(config_path),
            "ranks": args.ranks,
            "execution": args.execution,
            "fftKind": resolved_fft_kind,
            "placement": args.placement,
            "steps": args.steps,
            "repeats": args.repeats,
            "extraArgs": list(args.extra_arg),
        },
        "command": last_command,
        "workingDirectory": str(cwd),
        "revision": git["revision"],
        "dirty": git["dirty"],
        "gitStatus": git["status"],
        "build": build_info,
        "environment": environmentInfo(env),
        "hardware": hw,
        "binding": {
            key: env[key]
            for key in ("OMP_PROC_BIND", "OMP_PLACES")
            if key in env
        },
        "exitStatus": repeat_records[-1]["exitStatus"] if repeat_records else None,
        "timedOut": any_timed_out,
        "checks": {
            "cacheRefused": bool(cache_failure),
            "preflightFailed": bool(preflight_failure),
            "timeBinaryAvailable": has_time_bin,
            "repeatsCompleted": len(repeat_records),
            "repeatsPassed": sum(1 for r in repeat_records if r["error"] is None),
        },
        "rawSamples": repeat_records,
        "logs": {
            "stdout": "stdout.log",
            "stderr": "stderr.log",
            "combined": "run.log",
        },
        "ignoredByGit": True,
    }
    combined_stdout = "".join(all_stdout)
    combined_stderr = "".join(all_stderr)
    (evidence_dir / "stdout.log").write_text(combined_stdout, encoding="utf-8")
    (evidence_dir / "stderr.log").write_text(combined_stderr, encoding="utf-8")
    (evidence_dir / "run.log").write_text(combined_stdout + combined_stderr, encoding="utf-8")
    writeJson(evidence_dir / "evidence.json", evidence)
    writeJson(evidence_dir / "summary.json", summary)
    writeSummaryOut(summary, args.summary_out, root)
    print("%s: %s" % (status, evidence_dir))
    return 0 if status == "pass" else 1


def record(args, timeout=None):
    effective_timeout = args.timeout if timeout is None else timeout
    if not math.isfinite(effective_timeout) or effective_timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    root = Path(__file__).resolve().parent.parent
    cwd = Path.cwd().resolve()
    build = Path(args.build).expanduser().resolve()
    evidence_dir = newEvidenceDir(root, args.case)
    build_info = buildInfo(build)
    reference = loadReference(args.reference)
    if args.mode == "run":
        return recordRun(args, root, cwd, build, evidence_dir, build_info, reference, effective_timeout)
    return recordCtest(args, root, cwd, build, evidence_dir, build_info, reference, effective_timeout)


def main(argv=None):
    args = parseArgs(argv)
    try:
        return record(args)
    except Exception as exc:
        print("FAIL: recorder error: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
