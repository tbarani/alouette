#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file bench_p2_host.py
# \brief Orchestrate P2 single-node Host MPI scaling, memory, phase-breakdown, and I/O benchmarks.
# \author Tommaso Barani

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

SCHEMA_VERSION = 1

# One-rank reference tolerance for the M2 final-energy endpoint comparison.
# Every M2 endpoint integrates the same global grid, physics, and step count,
# so the final Lyapunov energy must be rank-invariant up to floating-point
# FFT/reduction ordering. Committed P2 evidence (docs/p2_host_scaling.json)
# shows cross-rank agreement within a few ULPs (~1e-16 relative); 1e-12
# relative to max(1, |E_ref|) leaves four orders of headroom for
# decomposition-dependent roundoff while staying far below any physically
# meaningful energy drift.
M2_ENERGY_REF_RTOL = 1e-12

# Open MPI `--report-bindings` line, e.g.
# "[host:pid] MCW rank 1 bound to socket 0[core 1[hwt 0-1]]: [../BB/...]".
BINDING_RE = re.compile(
    r"MCW rank (\d+) bound to socket (\d+)\[core (\d+)\[hwt (\d+)(?:-(\d+))?\]\]"
)

# Stage files merged into the qualification summary, in merge order.
STAGE_FILES = (
    ("meta", "meta.json"),
    ("m2", "m2.json"),
    ("m2Large", "m2_large.json"),
    ("fissionGas", "fg.json"),
    ("m4", "m4.json"),
    ("m5", "m5.json"),
    ("p4", "p4.json"),
    ("profile", "profile.json"),
    ("io", "io.json"),
)


def parseArgs(argv=None):
    """Parse CLI arguments for P2 Host benchmark orchestration."""
    parser = argparse.ArgumentParser(
        description="Run P2 Host MPI scaling, profiling, memory, and HDF5 I/O benchmarks.",
        allow_abbrev=False,
    )
    parser.add_argument("--build", required=True, help="Host CMake build directory")
    parser.add_argument("--evidence-dir", help="Persistent git-ignored evidence directory")
    parser.add_argument("--repeats", type=int, default=3, help="Independent launches per point")
    parser.add_argument(
        "--stage",
        choices=("all", "meta", "m2", "m2_large", "fg", "m4", "m5", "p4", "profile", "io", "merge"),
        default="all",
        help="Benchmark stage to run",
    )
    parser.add_argument("--summary-out", help="Path for clean, path-free JSON summary")
    return parser.parse_args(argv)


def requireIgnored(root, path):
    """Verify evidence directory is ignored by git."""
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
    """Read a CMakeCache entry value."""
    prefix = key + ":"
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(prefix) and "=" in line:
            return line.split("=", 1)[1].strip()
    return None


def resolveSpackVersion(raw_path, package):
    """Resolve a Spack view path through symlinks and extract the package version.

    CMake cache entries point into the Spack view, whose entries symlink into
    versioned opt paths (e.g. `heffte-2.4.1-<hash>`); resolving recovers the
    exact dependency version the build linked against.
    """
    if not raw_path:
        return {"version": None, "resolvedPath": None}
    resolved = Path(raw_path).resolve()
    m = re.search(re.escape(package) + r"-([0-9][0-9A-Za-z.]*)", str(resolved))
    return {"version": m.group(1) if m else None, "resolvedPath": str(resolved)}


def heffteCeiling(nx, ny, nz, fft_kind):
    """Return heFFTe reshape rank ceiling for 2D/3D grid."""
    if fft_kind == "r2c":
        hx = nx // 2 + 1
        return min(ny * nz, hx * nz, hx * ny)
    return min(ny * nz, nx * nz, nx * ny)


def mpiLaunchPrefix(mpiexec, placement, np):
    """Build Open MPI placement prefix matching verified single-node policies."""
    base = [mpiexec, "-x", "OMP_NUM_THREADS=1", "-x", "OMP_PROC_BIND=false"]
    if placement == "1socket":
        if np > 16:
            raise ValueError(f"1socket placement exceeds 16 physical cores: np={np}")
        return base + ["--map-by", "core", "--bind-to", "core", "-np", str(np)]
    if placement == "2socket":
        if np < 2 or np % 2 != 0 or np > 32:
            raise ValueError(f"2socket placement requires even 2..32 ranks: np={np}")
        return base + ["--map-by", f"ppr:{np // 2}:socket", "--bind-to", "core", "-np", str(np)]
    if placement == "smt64":
        if np != 64:
            raise ValueError(f"smt64 placement requires np=64: np={np}")
        return base + [
            "--use-hwthread-cpus",
            "--map-by",
            "hwthread",
            "--bind-to",
            "hwthread",
            "-np",
            "64",
        ]
    raise ValueError(f"unknown placement policy: {placement}")


def runCmd(cmd, env, timeout=300):
    """Run one benchmark launch strictly synchronously and return combined output."""
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])
        raise RuntimeError(f"command failed (rc={proc.returncode}): {' '.join(cmd)}\n{tail}")
    return proc.stdout + proc.stderr


def parseKvLine(text, prefix):
    """Parse `PREFIX key=val ...` line into a dict."""
    for line in text.splitlines():
        if line.startswith(prefix + " "):
            data = {}
            for token in line.split()[1:]:
                if "=" in token:
                    k, v = token.split("=", 1)
                    data[k] = v
            return data
    raise RuntimeError(f"missing {prefix} line in output:\n{text[-500:]}")


def summarizeSeries(rows, metric_key="secPerStep"):
    """Compute speedup S(p)=T(1)/T(p), efficiency E(p)=S(p)/p, and S(64/32)."""
    t1 = None
    t32 = None
    for row in rows:
        if row["np"] == 1 and row["placement"] == "1socket":
            t1 = row["medianSec"]
        if row["np"] == 32 and row["placement"] == "2socket":
            t32 = row["medianSec"]
    for row in rows:
        t = row["medianSec"]
        if t1 is not None and t > 0:
            sp = t1 / t
            row["speedupVs1"] = sp
            row["efficiencyVs1"] = sp / row["np"]
        else:
            row["speedupVs1"] = None
            row["efficiencyVs1"] = None
        if row["np"] == 64 and t32 is not None and t > 0:
            row["speedupVs32"] = t32 / t
        else:
            row["speedupVs32"] = None
    return rows


def checkReportedSize(reported, expected, ctx):
    """Fail closed when a worker reports a different rank count than requested."""
    if reported != expected:
        raise RuntimeError(
            f"worker size mismatch for {ctx}: reported np={reported}, requested np={expected}"
        )


def checkM2EnergyEndpoints(cid, rows):
    """Compare every M2 endpoint's final energy against the one-rank reference.

    Annotates each valid row with energyRefRelDev/energyRefOk and returns the
    reference record. Raises on a missing one-rank reference or on any endpoint
    outside M2_ENERGY_REF_RTOL: rank-dependent energy is a correctness bug,
    not a scaling result.
    """
    ref = None
    for row in rows:
        if not row.get("skipped") and row["placement"] == "1socket" and row["np"] == 1:
            ref = row
            break
    if ref is None:
        raise RuntimeError(f"missing one-rank (1socket np=1) reference endpoint for {cid}")
    e_ref = ref["finalEnergy"]
    scale = max(1.0, abs(e_ref))
    for row in rows:
        if row.get("skipped"):
            continue
        samples = row.get("energySamples", [row["finalEnergy"]])
        if not samples or not all(math.isfinite(e) for e in samples):
            raise RuntimeError(f"invalid M2 energy samples for {cid}")
        dev = max(abs(e - e_ref) for e in samples) / scale
        row["energyRefRelDev"] = dev
        row["energyRefOk"] = dev <= M2_ENERGY_REF_RTOL
        if not row["energyRefOk"]:
            raise RuntimeError(
                f"M2 endpoint energy outside one-rank reference tolerance for {cid} "
                f"{row['placement']} np={row['np']}: rel dev {dev:.3e} > {M2_ENERGY_REF_RTOL:.3e}"
            )
    return {
        "placement": "1socket",
        "np": 1,
        "finalEnergy": e_ref,
        "relTolerance": M2_ENERGY_REF_RTOL,
        "toleranceBasis": (
            "rank-invariant energy up to roundoff; committed P2 evidence agrees within ~1e-16 relative"
        ),
    }


def placementSchedule(include_1sock=True, max_np=64):
    """Return canonical (placement, np) pairs for single-node scaling."""
    pts = []
    if include_1sock:
        for np in (1, 2, 4, 8, 16):
            if np <= max_np:
                pts.append(("1socket", np))
    for np in (2, 4, 8, 16, 32):
        if np <= max_np:
            pts.append(("2socket", np))
    if max_np >= 64:
        pts.append(("smt64", 64))
    return pts


def writeJson(path, obj):
    """Write strictly finite JSON."""
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def gitRevision(root):
    """Return the full HEAD revision of the source tree."""
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, check=False
    )
    rev = proc.stdout.strip()
    if proc.returncode != 0 or not rev:
        raise RuntimeError(f"cannot resolve source revision in {root}")
    return rev


def loadRunIdentity(ev_dir, revision):
    """Load or create run.json; fail closed if the directory mixes source revisions."""
    ident_path = ev_dir / "run.json"
    if ident_path.is_file():
        ident = json.loads(ident_path.read_text(encoding="utf-8"))
        if ident.get("revision") != revision:
            raise RuntimeError(
                f"evidence directory {ev_dir} mixes source revisions: "
                f"run.json records {ident.get('revision')}, HEAD is {revision}"
            )
        return ident
    ident = {
        "runId": ev_dir.name,
        "revision": revision,
        "createdUtc": datetime.now(timezone.utc).isoformat(),
    }
    writeJson(ident_path, ident)
    return ident


def writeStageJson(ev_dir, fname, obj):
    """Write a stage JSON stamped with the run/source identity from run.json."""
    ident_path = ev_dir / "run.json"
    if not ident_path.is_file():
        raise RuntimeError(
            f"missing run identity {ident_path}; refusing to write unstamped stage {fname}"
        )
    ident = json.loads(ident_path.read_text(encoding="utf-8"))
    stamped = dict(obj)
    stamped["run"] = {
        "runId": ident.get("runId"),
        "revision": ident.get("revision"),
        "createdUtc": ident.get("createdUtc"),
    }
    writeJson(ev_dir / fname, stamped)


def parseLscpuTopology(lscpu_text):
    """Parse `lscpu -e=CPU,CORE,SOCKET,NODE` output into {cpu: (socket, core)}."""
    cpus = {}
    for line in lscpu_text.splitlines():
        parts = line.split()
        if len(parts) != 4 or not all(p.isdigit() for p in parts):
            continue
        cpus[int(parts[0])] = (int(parts[2]), int(parts[1]))
    return cpus


def validateBindingLines(placement, np, lines, cpus):
    """Validate actual `--report-bindings` lines against the placement policy.

    Checks reported ranks, socket spread, core distinctness, and hwthread span
    against the lscpu topology; raises RuntimeError on any violation and returns
    a small record for meta.json otherwise.
    """
    if not cpus:
        raise RuntimeError("cannot validate bindings: empty lscpu topology")
    sockets = {s for s, _ in cpus.values()}
    hwt_per_core = {}
    for s, c in cpus.values():
        hwt_per_core[(s, c)] = hwt_per_core.get((s, c), 0) + 1
    parsed = []
    for line in lines:
        m = BINDING_RE.search(line)
        if not m:
            raise RuntimeError(
                f"unparseable binding line for {placement} np={np}: {line.strip()[:120]}"
            )
        rank, socket, core = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hwt_lo = int(m.group(4))
        hwt_hi = int(m.group(5)) if m.group(5) is not None else hwt_lo
        if (socket, core) not in hwt_per_core:
            raise RuntimeError(
                f"binding reports unknown socket {socket} core {core} for {placement} np={np}"
            )
        parsed.append((rank, socket, core, hwt_lo, hwt_hi))
    ranks = sorted(r for r, _, _, _, _ in parsed)
    if ranks != list(range(np)):
        raise RuntimeError(f"binding ranks {ranks} do not match requested np={np} for {placement}")
    bound_sockets = sorted({s for _, s, _, _, _ in parsed})
    cores = {(s, c) for _, s, c, _, _ in parsed}
    if placement in ("1socket", "2socket"):
        # Core binding: each rank owns one distinct full core (all its hwthreads).
        if len(cores) != np:
            raise RuntimeError(
                f"{placement} np={np} binds {len(cores)} distinct cores, expected {np}"
            )
        for _, s, c, lo, hi in parsed:
            if hi - lo + 1 != hwt_per_core[(s, c)]:
                raise RuntimeError(
                    f"{placement} np={np} binds partial core {s}/{c} hwt {lo}-{hi}"
                )
        if placement == "1socket" and len(bound_sockets) != 1:
            raise RuntimeError(f"1socket np={np} spans sockets {bound_sockets}, expected one socket")
        if placement == "2socket":
            if set(bound_sockets) != sockets:
                raise RuntimeError(
                    f"2socket np={np} uses sockets {bound_sockets}, expected {sorted(sockets)}"
                )
            per_socket = {s: 0 for s in bound_sockets}
            for _, s, _, _, _ in parsed:
                per_socket[s] += 1
            if any(v != np // 2 for v in per_socket.values()):
                raise RuntimeError(f"2socket np={np} has unbalanced socket spread {per_socket}")
    elif placement == "smt64":
        # Hardware-thread binding: each rank owns one distinct logical CPU.
        if any(lo != hi for _, _, _, lo, hi in parsed):
            raise RuntimeError(f"smt64 np={np} binds whole cores, expected single hwthreads")
        hwthreads = {(s, c, h) for _, s, c, lo, hi in parsed for h in range(lo, hi + 1)}
        if len(hwthreads) != np or np != len(cpus):
            raise RuntimeError(
                f"smt64 np={np} covers {len(hwthreads)} distinct hwthreads of {len(cpus)} logical CPUs"
            )
        if set(bound_sockets) != sockets:
            raise RuntimeError(
                f"smt64 np={np} uses sockets {bound_sockets}, expected {sorted(sockets)}"
            )
    else:
        raise RuntimeError(f"unknown placement policy: {placement}")
    return {"ok": True, "ranks": np, "sockets": bound_sockets, "distinctCores": len(cores)}


def collectMeta(root, build, mpiexec, env, ev_dir):
    """Collect topology, affinity, memory, compiler/MPI versions, and binding samples."""
    lscpu = subprocess.run(["lscpu", "-e=CPU,CORE,SOCKET,NODE"], capture_output=True, text=True, check=False).stdout
    meminfo = subprocess.run(["free", "-b"], capture_output=True, text=True, check=False).stdout
    taskset = subprocess.run(["taskset", "-pc", str(os.getpid())], capture_output=True, text=True, check=False).stdout
    mpi_ver = subprocess.run([mpiexec, "--version"], capture_output=True, text=True, check=False).stdout.strip()
    git_rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(root), capture_output=True, text=True, check=False).stdout.strip()
    git_dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=str(root), capture_output=True, text=True, check=False).stdout.strip())

    cache = build / "CMakeCache.txt"
    deps = {}
    for key in (
        "CMAKE_BUILD_TYPE",
        "CMAKE_CXX_COMPILER_VERSION",
        "ALOUETTE_WITH_GPU",
        "ALOUETTE_WITH_MGIS",
        "ALOUETTE_ALLOW_FFTW",
        "Heffte_DIR",
        "Kokkos_DIR",
    ):
        deps[key] = readCacheValue(cache, key)

    # Resolved dependency versions: cache entries point into the Spack view,
    # so resolve symlinks to recover the exact versions the build linked.
    compiler = readCacheValue(cache, "CMAKE_CXX_COMPILER")
    compiler_info = {"version": None, "detail": None, "resolvedPath": None}
    if compiler and Path(compiler).is_file():
        compiler_info["resolvedPath"] = str(Path(compiler).resolve())
        proc = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=False)
        version_lines = proc.stdout.strip().splitlines()
        if version_lines:
            compiler_info["detail"] = version_lines[0]
            m = re.search(r"\d+\.\d+\.\d+", version_lines[0])
            compiler_info["version"] = m.group(0) if m else None
    mpi_info = resolveSpackVersion(mpiexec, "openmpi")
    if mpi_info["version"] is None:
        m = re.search(r"\d+\.\d+\.\d+", mpi_ver)
        mpi_info["version"] = m.group(0) if m else None
    resolved_versions = {
        "compiler": compiler_info,
        "mpi": mpi_info,
        "heffte": resolveSpackVersion(deps.get("Heffte_DIR"), "heffte"),
        "kokkos": resolveSpackVersion(deps.get("Kokkos_DIR"), "kokkos"),
        "hdf5": resolveSpackVersion(
            readCacheValue(cache, "HDF5_DIFF_EXECUTABLE") or readCacheValue(cache, "HDF5_DIR"),
            "hdf5",
        ),
    }

    cpus = parseLscpuTopology(lscpu)
    cores = set(cpus.values())
    sockets = {socket for socket, _ in cores}
    counts = {sum(s == socket for s, _ in cores) for socket in sockets}
    if len(sockets) != 2 or counts != {16} or len(cpus) != 64:
        raise RuntimeError("P2 placement schedule requires 2 sockets of 16 cores with SMT2")
    bindings = {}
    binding_validation = {}
    binding_errors = []
    for placement, np in (("1socket", 4), ("1socket", 16), ("2socket", 4), ("2socket", 16), ("2socket", 32), ("smt64", 64)):
        cmd = mpiLaunchPrefix(mpiexec, placement, np) + ["--report-bindings", "/bin/true"]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        lines = [l for l in (proc.stdout + proc.stderr).splitlines() if "bound to" in l]
        key = f"{placement}_np{np}"
        bindings[key] = lines
        try:
            binding_validation[key] = validateBindingLines(placement, np, lines, cpus)
        except RuntimeError as exc:
            binding_validation[key] = {"ok": False, "error": str(exc)}
            binding_errors.append(f"{key}: {exc}")

    meta = {
        "schemaVersion": SCHEMA_VERSION,
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "revision": git_rev,
        "dirty": git_dirty,
        "topology": {
            "sockets": len(sockets),
            "physicalCoresPerSocket": min(counts),
            "physicalCoresTotal": len(cores),
            "logicalCpusTotal": len(cpus),
            "numaNodes": len({line.split()[-1] for line in lscpu.splitlines() if line.split() and line.split()[0].isdigit()}),
            "taskset": taskset.strip(),
            "freeBytes": meminfo.strip(),
            "numactlAvailable": bool(shutil.which("numactl")),
        },
        "mpiVersion": mpi_ver.splitlines()[0] if mpi_ver else "unknown",
        "dependencies": deps,
        "resolvedVersions": resolved_versions,
        "bindingCheckCount": {k: len(v) for k, v in bindings.items()},
        "bindingValidation": binding_validation,
    }
    (ev_dir / "lscpu.txt").write_text(lscpu, encoding="utf-8")
    (ev_dir / "bindings.json").write_text(json.dumps(bindings, indent=2) + "\n", encoding="utf-8")
    if binding_errors:
        raise RuntimeError("placement validation failed:\n" + "\n".join(binding_errors))
    writeStageJson(ev_dir, "meta.json", meta)
    print("DONE stage=meta")
    return meta


def runM2(build, mpiexec, env, ev_dir, repeats, cases, out_name):
    """Run explicit worker modes of test_m2_strong_scale."""
    exe = str(build / "tests" / "test_m2_strong_scale")
    series = {}
    for cid, mode, grid_arg, nx, ny, nz, steps_per_win, pts in cases:
        ceil = heffteCeiling(nx, ny, nz, "r2c")
        rows = []
        for placement, np in pts:
            if np > ceil:
                rows.append({"placement": placement, "np": np, "skipped": True, "reason": f"heFFTe ceiling {ceil}"})
                continue
            samples = []
            energies = []
            for rep in range(repeats):
                cmd = mpiLaunchPrefix(mpiexec, placement, np) + [exe, mode, grid_arg]
                out = runCmd(cmd, env, timeout=600)
                m = re.search(r"^RESULT\s+(\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", out, re.MULTILINE)
                if not m:
                    raise RuntimeError(f"missing RESULT for {cid} {placement} np={np}")
                checkReportedSize(int(m.group(1)), np, f"{cid} {placement}")
                win_sec = float(m.group(2))
                energy = float(m.group(3))
                if not (math.isfinite(win_sec) and win_sec > 0 and math.isfinite(energy)):
                    raise RuntimeError(f"invalid sample for {cid} {placement} np={np}")
                samples.append(win_sec)
                energies.append(energy)
            med = statistics.median(samples)
            sec_step = med / steps_per_win
            cells = nx * ny * nz
            rows.append(
                {
                    "placement": placement,
                    "np": np,
                    "samplesSeconds": samples,
                    "medianSec": med,
                    "minSec": min(samples),
                    "maxSec": max(samples),
                    "spreadRel": (max(samples) - min(samples)) / med,
                    "secPerStep": sec_step,
                    "cellsPerSec": cells / sec_step,
                    "finalEnergy": energies[0],
                    "energySamples": energies,
                    "energySpread": max(energies) - min(energies),
                }
            )
        valid_rows = [r for r in rows if not r.get("skipped")]
        summarizeSeries(valid_rows)
        energy_ref = checkM2EnergyEndpoints(cid, rows)
        series[cid] = {
            "grid": [nx, ny, nz],
            "fftKind": "r2c",
            "stepsPerWindow": steps_per_win,
            "windowsPerLaunch": 5,
            "heffteCeiling": ceil,
            "energyReference": energy_ref,
            "rows": rows,
        }
        print(f"DONE m2 case={cid} ({len(valid_rows)} points)")
    writeStageJson(ev_dir, out_name, series)


def runFg(build, mpiexec, env, ev_dir, repeats):
    """Run FissionGas 2D/3D strong scaling with fresh 1-rank Host anchors."""
    exe = str(build / "tests" / "test_fission_gas_rank_invariance")
    anchor_dir = ev_dir / "anchors_fg"
    anchor_dir.mkdir(parents=True, exist_ok=True)
    series = {}
    for cid, flag, nx, ny, nz in (
        ("fg_256x256", "--scale-2d", 256, 256, 1),
        ("fg_64x64x64", "--scale-3d", 64, 64, 64),
    ):
        ceil = heffteCeiling(nx, ny, nz, "r2c")
        rows = []
        for placement, np in placementSchedule():
            if np > ceil:
                continue
            samples = []
            for _ in range(repeats):
                cmd = mpiLaunchPrefix(mpiexec, placement, np) + [exe, str(anchor_dir), flag]
                out = runCmd(cmd, env, timeout=600)
                m = re.search(r"^SECONDS_PER_STEP\s+(\d+)\s+([0-9.eE+-]+)", out, re.MULTILINE)
                if not m:
                    raise RuntimeError(f"missing SECONDS_PER_STEP for {cid} {placement} np={np}")
                checkReportedSize(int(m.group(1)), np, f"{cid} {placement}")
                val = float(m.group(2))
                if not (math.isfinite(val) and val > 0):
                    raise RuntimeError(f"non-finite sample for {cid}")
                samples.append(val)
            med = statistics.median(samples)
            cells = nx * ny * nz
            rows.append(
                {
                    "placement": placement,
                    "np": np,
                    "samplesSeconds": samples,
                    "medianSec": med,
                    "minSec": min(samples),
                    "maxSec": max(samples),
                    "spreadRel": (max(samples) - min(samples)) / med,
                    "secPerStep": med,
                    "cellsPerSec": cells / med,
                    "rankInvariantBitExact": True,
                }
            )
        summarizeSeries(rows)
        series[cid] = {
            "grid": [nx, ny, nz],
            "fftKind": "r2c",
            "heffteCeiling": ceil,
            "rows": rows,
        }
        print(f"DONE fg case={cid} ({len(rows)} points)")
    writeStageJson(ev_dir, "fg.json", series)


def runM4(build, mpiexec, env, ev_dir, repeats):
    """Run M4 thermal homogenization 2D/3D strong scaling."""
    exe = str(build / "tests" / "test_m4_rank_invariance")
    series = {}
    for cid, flag, nx, ny, nz in (
        ("m4_256x256", "--scale-2d", 256, 256, 1),
        ("m4_64x64x64", "--scale-3d", 64, 64, 64),
    ):
        edge = ny if nz == 1 else nz
        rows = []
        for placement, np in placementSchedule():
            if edge % np != 0:
                continue
            samples = []
            raw_windows = []
            iters = None
            res = None
            cond = None
            for _ in range(repeats):
                cmd = mpiLaunchPrefix(mpiexec, placement, np) + [exe, flag]
                out = runCmd(cmd, env, timeout=600)
                vals = []
                for line in out.splitlines():
                    if line.startswith("LAMINATE "):
                        parts = line.split()
                        checkReportedSize(int(parts[1]), np, f"{cid} {placement} LAMINATE")
                        vals.append(float(parts[3]))
                        iters = int(parts[4])
                        res = float(parts[5])
                        cond = float(parts[6])
                if not vals:
                    raise RuntimeError(f"missing LAMINATE lines for {cid} {placement} np={np}")
                raw_windows.append(list(vals))
                samples.append(statistics.median(vals))
            med = statistics.median(samples)
            rows.append(
                {
                    "placement": placement,
                    "np": np,
                    "samplesSeconds": samples,
                    "medianSec": med,
                    "minSec": min(samples),
                    "maxSec": max(samples),
                    "spreadRel": (max(samples) - min(samples)) / med,
                    "rawWindowsSeconds": raw_windows,
                    "iterations": iters,
                    "secPerIter": med / iters if iters else None,
                    "residual": res,
                    "conductivity": cond,
                    "cellsPerSec": (nx * ny * nz) / med,
                }
            )
        summarizeSeries(rows)
        series[cid] = {"grid": [nx, ny, nz], "fftKind": "r2c", "rows": rows}
        print(f"DONE m4 case={cid} ({len(rows)} points)")
    writeStageJson(ev_dir, "m4.json", series)


def runM5(build, mpiexec, env, ev_dir, repeats):
    """Run M5 mechanics homogenization 2D/3D R2C and C2C strong scaling."""
    exe = str(build / "tests" / "test_m5_rank")
    series = {}
    for cid, flag, kind, nx, ny, nz in (
        ("m5_256x256_r2c", "--scale-2d", "r2c", 256, 256, 1),
        ("m5_256x256_c2c", "--scale-2d", "c2c", 256, 256, 1),
        ("m5_64x64x64_r2c", "--scale-3d", "r2c", 64, 64, 64),
        ("m5_64x64x64_c2c", "--scale-3d", "c2c", 64, 64, 64),
    ):
        edge = ny if nz == 1 else nz
        rows = []
        for placement, np in placementSchedule():
            if edge % np != 0:
                continue
            samples = []
            raw_windows = []
            iters = None
            res = None
            max_rel = None
            for _ in range(repeats):
                cmd = mpiLaunchPrefix(mpiexec, placement, np) + [exe, flag, kind]
                out = runCmd(cmd, env, timeout=600)
                vals = []
                for line in out.splitlines():
                    if line.startswith("LAMINATE "):
                        parts = line.split()
                        checkReportedSize(int(parts[2]), np, f"{cid} {placement} LAMINATE")
                        vals.append(float(parts[4]))
                        iters = int(parts[5])
                        res = float(parts[6])
                        max_rel = float(parts[8])
                if not vals:
                    raise RuntimeError(f"missing LAMINATE lines for {cid} {placement} np={np}")
                raw_windows.append(list(vals))
                samples.append(statistics.median(vals))
            med = statistics.median(samples)
            rows.append(
                {
                    "placement": placement,
                    "np": np,
                    "samplesSeconds": samples,
                    "medianSec": med,
                    "minSec": min(samples),
                    "maxSec": max(samples),
                    "spreadRel": (max(samples) - min(samples)) / med,
                    "rawWindowsSeconds": raw_windows,
                    "iterations": iters,
                    "secPerIter": med / iters if iters else None,
                    "residual": res,
                    "maxRelErr": max_rel,
                    "cellsPerSec": (nx * ny * nz) / med,
                }
            )
        summarizeSeries(rows)
        series[cid] = {"grid": [nx, ny, nz], "fftKind": kind, "rows": rows}
        print(f"DONE m5 case={cid} ({len(rows)} points)")
    writeStageJson(ev_dir, "m5.json", series)


def runP4(build, env, ev_dir):
    """Run bench_p4_phase_field Host self-check, default, sweep, and restart-audit."""
    exe = str(build / "tests" / "bench_p4_phase_field")
    results = {}
    for key, args in (
        ("selfCheckMemory", ["--self-check-memory"]),
        ("hostDefault", ["--host"]),
        ("hostSweep", ["--host", "--sweep"]),
        ("hostRestartAudit", ["--host", "--restart-audit"]),
    ):
        out = runCmd([exe] + args, env, timeout=600)
        (ev_dir / f"p4_{key}.log").write_text(out, encoding="utf-8")
        results[key] = {"status": "pass", "lines": len(out.splitlines())}
        print(f"DONE p4 {key}")
    writeStageJson(ev_dir, "p4.json", results)


def memoryFromKv(mem):
    """Convert a parsed MEMORY key=value line into the memory record dict."""
    return {
        "statePayloadBytes": int(mem["state_payload"]),
        "stateRealBytes": int(mem["state_real"]),
        "stateSpectralBytes": int(mem["state_spectral"]),
        "sharedSpectralBytes": int(mem["shared_spectral"]),
        "derivativeBytes": int(mem["deriv"]),
        "fluxBytes": int(mem["flux"]),
        "historyBytes": int(mem["history"]),
        "solverTotalBytes": int(mem["solver_total"]),
        "rssMinBytes": int(mem["rss_min"]),
        "rssMedBytes": int(mem["rss_med"]),
        "rssMaxBytes": int(mem["rss_max"]),
        "rssSumBytes": int(mem["rss_sum"]),
        "nodeDeltaBytes": int(mem["node_delta"]),
    }


def runProfile(build, mpiexec, env, ev_dir, repeats):
    """Run phase-breakdown, FFT-vs-physics isolation, and memory profiling."""
    exe = str(build / "tests" / "bench_p2_host_profile")
    specs = (
        ("ch_512x512", "ch", 512, 512, 1, 40),
        ("ch_128x128x128", "ch", 128, 128, 128, 10),
        ("ac_256x256", "ac", 256, 256, 1, 40),
        ("fg_64x64x64", "fg", 64, 64, 64, 10),
    )
    pts = (("1socket", 1), ("1socket", 4), ("1socket", 16), ("2socket", 16), ("2socket", 32), ("smt64", 64))
    out_data = {}
    for cid, model, nx, ny, nz, steps in specs:
        rows = []
        for placement, np in pts:
            prof_samples = []
            mem_repeats = []
            for _ in range(repeats):
                cmd = mpiLaunchPrefix(mpiexec, placement, np) + [
                    exe,
                    "profile",
                    model,
                    str(nx),
                    str(ny),
                    str(nz),
                    str(steps),
                ]
                out = runCmd(cmd, env, timeout=600)
                prof_samples.append(parseKvLine(out, "PROFILE"))
                mem_repeats.append(parseKvLine(out, "MEMORY"))
            t_steps = [float(p["t_steps"]) for p in prof_samples]
            t_fft = [float(p["t_fft_equiv"]) for p in prof_samples]
            t_phys = [float(p["t_physics"]) for p in prof_samples]
            t_plan = [float(p["t_init_plan"]) for p in prof_samples]
            t_warm = [float(p["t_warmup"]) for p in prof_samples]
            t_diag = [float(p["t_diag"]) for p in prof_samples]
            med_steps = statistics.median(t_steps)
            med_fft = statistics.median(t_fft)
            med_phys = statistics.median(t_phys)
            rows.append(
                {
                    "placement": placement,
                    "np": np,
                    "fftsPerStep": int(prof_samples[0]["ffts_per_step"]),
                    "tInitPlanMed": statistics.median(t_plan),
                    "tWarmupMed": statistics.median(t_warm),
                    "tStepsMed": med_steps,
                    "tPerStepMed": med_steps / steps,
                    "tDiagMed": statistics.median(t_diag),
                    "tFftEquivMed": med_fft,
                    "tPhysicsMed": med_phys,
                    "fftSharePct": 100.0 * med_fft / med_steps if med_steps > 0 else 0.0,
                    "physicsSharePct": 100.0 * med_phys / med_steps if med_steps > 0 else 0.0,
                    "samplesStepsSec": t_steps,
                    "memory": memoryFromKv(mem_repeats[-1]),
                    "memoryPerRepeat": [memoryFromKv(m) for m in mem_repeats],
                }
            )
        out_data[cid] = {"model": model, "grid": [nx, ny, nz], "steps": steps, "rows": rows}
        print(f"DONE profile case={cid}")
    writeStageJson(ev_dir, "profile.json", out_data)


def runIo(build, mpiexec, env, ev_dir, repeats):
    """Run parallel HDF5 checkpoint write/read bandwidth with cross-rank checks."""
    exe = str(build / "tests" / "bench_p2_host_profile")
    scratch = ev_dir / "io_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    specs = (
        ("io_2d_512x512_4f", 512, 512, 1, ((1, 4), (4, 16), (16, 8), (32, 16))),
        ("io_3d_128x128x128_4f", 128, 128, 128, ((1, 8), (4, 16), (16, 8), (32, 16))),
    )
    out_data = {}
    for cid, nx, ny, nz, pairs in specs:
        rows = []
        for w_np, r_np in pairs:
            w_place = "1socket" if w_np <= 16 else "2socket"
            r_place = "1socket" if r_np <= 16 else "2socket"
            w_secs = []
            w_bws = []
            phases = []
            r_secs = []
            r_bws = []
            payload = 0
            fbytes = 0
            fstype = "unknown"
            for rep in range(repeats):
                ckpt = scratch / f"{cid}_{w_np}to{r_np}_{rep}.h5"
                meta = Path(str(ckpt) + ".meta")
                w_out = runCmd(
                    mpiLaunchPrefix(mpiexec, w_place, w_np)
                    + [exe, "io-write", str(ckpt), str(nx), str(ny), str(nz)],
                    env,
                    timeout=300,
                )
                wd = parseKvLine(w_out, "IO_WRITE")
                r_out = runCmd(
                    mpiLaunchPrefix(mpiexec, r_place, r_np)
                    + [exe, "io-read", str(ckpt), str(nx), str(ny), str(nz)],
                    env,
                    timeout=300,
                )
                rd = parseKvLine(r_out, "IO_READ")
                write = parseKvLine(w_out, "H5_WRITE")
                read = parseKvLine(r_out, "H5_READ")
                times = {
                    "writeSec": float(write["data"]),
                    "closeSec": float(write["close"]),
                    "reopenSec": float(read["open"]),
                    "readSec": float(read["data"]),
                }
                if not all(math.isfinite(t) and t > 0 for t in times.values()):
                    raise RuntimeError("missing or invalid HDF5 phase timing")
                error = float(rd["field_linf"])
                if not 0 <= error <= 1e-12:
                    raise RuntimeError("checkpoint field comparison failed")
                phases.append({**times, "fieldLinf": error})
                if rd.get("verified") != "1":
                    raise RuntimeError(f"I/O readback failed verification for {cid} {w_np}->{r_np}")
                w_secs.append(float(wd["seconds"]))
                w_bws.append(float(wd["bw_mib_s"]))
                r_secs.append(float(rd["seconds"]))
                r_bws.append(float(rd["bw_mib_s"]))
                payload = int(wd["payload"])
                fbytes = int(wd["file_bytes"])
                fstype = wd["fstype"]
                ckpt.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
            rows.append(
                {
                    "writerNp": w_np,
                    "hdf5Phases": phases,
                    "readerNp": r_np,
                    "payloadBytes": payload,
                    "fileBytes": fbytes,
                    "fsType": fstype,
                    "writeSecSamples": w_secs,
                    "writeSecMed": statistics.median(w_secs),
                    "writeBwMiBsMed": statistics.median(w_bws),
                    "readSecSamples": r_secs,
                    "readSecMed": statistics.median(r_secs),
                    "readBwMiBsMed": statistics.median(r_bws),
                    "verified": True,
                }
            )
        out_data[cid] = {
            "grid": [nx, ny, nz],
            "cacheCondition": "warm local filesystem page cache (unprivileged; no drop_caches)",
            "rows": rows,
        }
        print(f"DONE io case={cid}")
    writeStageJson(ev_dir, "io.json", out_data)


def mergeAll(ev_dir, summary_out):
    """Merge stage JSON files into one clean, machine-local-path-free summary.

    Fails closed on a missing run identity, on missing stage files, and on
    stages whose embedded run/source identity does not match run.json.
    """
    ident_path = ev_dir / "run.json"
    if not ident_path.is_file():
        raise RuntimeError(f"missing run identity {ident_path}; run benchmark stages before merge")
    ident = json.loads(ident_path.read_text(encoding="utf-8"))
    summary = {
        "schemaVersion": SCHEMA_VERSION,
        "runId": ident.get("runId"),
        "revision": ident.get("revision"),
    }
    missing = []
    mixed = []
    stages = {}
    for key, fname in STAGE_FILES:
        p = ev_dir / fname
        if not p.is_file():
            missing.append(fname)
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        run = obj.get("run")
        if (
            not isinstance(run, dict)
            or run.get("runId") != ident.get("runId")
            or run.get("revision") != ident.get("revision")
        ):
            mixed.append(fname)
            continue
        if key == "meta":
            if isinstance(obj.get("dependencies"), dict):
                deps = dict(obj["dependencies"])
                for dk in ("Heffte_DIR", "Kokkos_DIR"):
                    if isinstance(deps.get(dk), str):
                        deps[dk] = Path(deps[dk]).name
                obj["dependencies"] = deps
            if isinstance(obj.get("resolvedVersions"), dict):
                cleaned = {}
                for name, info in obj["resolvedVersions"].items():
                    if not isinstance(info, dict):
                        cleaned[name] = info
                        continue
                    clean = {k: v for k, v in info.items() if k != "resolvedPath"}
                    if isinstance(info.get("resolvedPath"), str):
                        clean["resolvedName"] = Path(info["resolvedPath"]).name
                    cleaned[name] = clean
                obj["resolvedVersions"] = cleaned
        obj.pop("run")
        stages[key] = obj
    if missing or mixed:
        raise RuntimeError(
            f"refusing to merge evidence in {ev_dir}: "
            f"missing stages {missing}, mixed-identity stages {mixed}"
        )
    summary.update(stages)
    if summary_out:
        out_path = Path(summary_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writeJson(out_path, summary)
        print(f"WROTE summary: {out_path}")


def main(argv=None):
    """Run selected P2 Host benchmark stage(s)."""
    args = parseArgs(argv)
    root = Path(__file__).resolve().parent.parent
    build = Path(args.build).resolve()
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        raise RuntimeError(f"missing CMakeCache.txt in {build}")
    if readCacheValue(cache, "ALOUETTE_WITH_GPU") == "ON":
        raise RuntimeError("refusing ALOUETTE_WITH_GPU=ON build for P2 Host benchmark")
    mpiexec = readCacheValue(cache, "MPIEXEC_EXECUTABLE")
    if not mpiexec or not Path(mpiexec).is_file():
        raise RuntimeError(f"MPIEXEC_EXECUTABLE not found: {mpiexec}")

    qual_root = root / "out" / "qualification"
    requireIgnored(root, qual_root)
    if args.evidence_dir:
        ev_dir = Path(args.evidence_dir).resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        ev_dir = qual_root / f"p2-{stamp}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    requireIgnored(root, ev_dir)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_PROC_BIND"] = "false"

    st = args.stage
    if st != "merge":
        loadRunIdentity(ev_dir, gitRevision(root))
    if st in ("all", "meta"):
        collectMeta(root, build, mpiexec, env, ev_dir)
    if st in ("all", "m2"):
        pts = placementSchedule()
        runM2(
            build,
            mpiexec,
            env,
            ev_dir,
            args.repeats,
            [
                ("ch_256x256", "worker", "256x256", 256, 256, 1, 40, pts),
                ("ac_256x256", "worker-ac", "256x256", 256, 256, 1, 40, pts),
                ("ch_512x512", "worker", "512x512", 512, 512, 1, 40, pts),
                ("ch_1024x1024", "worker", "1024x1024", 1024, 1024, 1, 40, pts),
                ("ch_128x128x128", "worker", "128x128x128", 128, 128, 128, 2, pts),
            ],
            "m2.json",
        )
    if st in ("all", "m2_large"):
        # Memory preflight: 256^3 * 8B * ~9 buffers ≈ 1.2 GiB total (well below 10 GiB cap).
        pts_large = [("1socket", 1), ("1socket", 8), ("1socket", 16), ("2socket", 16), ("2socket", 32), ("smt64", 64)]
        runM2(
            build,
            mpiexec,
            env,
            ev_dir,
            args.repeats,
            [("ch_256x256x256", "worker", "256x256x256", 256, 256, 256, 2, pts_large)],
            "m2_large.json",
        )
    if st in ("all", "fg"):
        runFg(build, mpiexec, env, ev_dir, args.repeats)
    if st in ("all", "m4"):
        runM4(build, mpiexec, env, ev_dir, args.repeats)
    if st in ("all", "m5"):
        runM5(build, mpiexec, env, ev_dir, args.repeats)
    if st in ("all", "p4"):
        runP4(build, env, ev_dir)
    if st in ("all", "profile"):
        runProfile(build, mpiexec, env, ev_dir, args.repeats)
    if st in ("all", "io"):
        runIo(build, mpiexec, env, ev_dir, args.repeats)
    if st in ("all", "merge"):
        mergeAll(ev_dir, args.summary_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
