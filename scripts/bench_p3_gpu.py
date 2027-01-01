#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
"""Staged P3 single-GPU (T400) qualification harness.

Run Host and CUDA stages in separate shells so Spack MPI environments never mix:
  1. Host shell:  python3 scripts/bench_p3_gpu.py --stage host-anchors --out out/qualification/p3-run1
  2. CUDA shell:  python3 scripts/bench_p3_gpu.py --stage gpu-audit    --out out/qualification/p3-run1
  3. CUDA shell:  python3 scripts/bench_p3_gpu.py --stage gpu-py-probe --out out/qualification/p3-run1
  4. CUDA shell:  python3 scripts/bench_p3_gpu.py --stage gpu-workers  --out out/qualification/p3-run1
  5. CUDA shell:  python3 scripts/bench_p3_gpu.py --stage gpu-capacity --out out/qualification/p3-run1
  6. Any shell:   python3 scripts/bench_p3_gpu.py --stage merge        --out out/qualification/p3-run1 --json-out docs/p3_single_gpu.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
HEADROOM_MIB = 512.0

# Exact P3 workload inventory (mirrors tests/bench_p3_gpu_audit.cxx pfWorkloads()/
# homWorkloads() and the stageGpuWorkers case tables below).
EXPECTED_AUDIT_WORKLOAD_IDS = (
    # Launch and record all 2D workloads before 3D, preserving inventory order
    # within each dimension.
    "ch_256x256", "ch_512x512", "ac_256x256", "fg_128x128",
    "thermal_128x128", "mechanics_128x128",
    "ch_128x128x128", "fg_64x64x64",
    "thermal_64x64x64", "mechanics_64x64x64",
)
EXPECTED_WORKER_INVENTORY = {
    "m2": (
        "ch_256x256", "ac_256x256", "ch_512x512", "ac_512x512",
        "ch_1024x1024", "ac_1024x1024", "ch_128x128x128", "ac_128x128x128",
        "ch_256x256x256",
    ),
    "fg": ("fg_256x256", "fg_64x64x64"),
    "m4": ("m4_256x256", "m4_64x64x64"),
    "m5": ("m5_256x256_r2c", "m5_256x256_c2c", "m5_64x64x64_r2c", "m5_64x64x64_c2c"),
    "p4": ("default", "sweep", "restart_audit"),
}
LAUNCHES_PER_WORKER = 3
FV_CASES = ("fv01_linear", "fv01_hetero", "fv02_direct", "fv02_eqsys")
# Device expectations: conduction (FV-01) is supported on Device; both
# boundary_evolution variants (FV-02 direct and equationSystem) must refuse.
FV_DEVICE_EXPECTATION = {
    "fv01_linear": "supported",
    "fv01_hetero": "supported",
    "fv02_direct": "refused",
    "fv02_eqsys": "refused",
}
REQUIRED_STAGE_FILES = (
    "host_anchors.json",
    "gpu_audit.json",
    "gpu_workers.json",
    "gpu_capacity.json",
    "ctest_inventory.json",
)
VRAM_SAMPLING_NOTE = (
    "nvidia-smi device-wide polling shared across all GPU clients "
    "(e.g. display/desktop); values are not process-attributed"
)


def sanitizeText(value: str) -> str:
    """Strip machine-local /home/... path prefixes from text fields."""
    return re.sub(r"/home/[^\s\"',:;)]+", "<local-path>", value)


def sanitizeObj(obj: Any) -> Any:
    """Recursively sanitize strings inside JSON-like objects."""
    if isinstance(obj, str):
        return sanitizeText(obj)
    if isinstance(obj, list):
        return [sanitizeObj(v) for v in obj]
    if isinstance(obj, dict):
        return {k: sanitizeObj(v) for k, v in obj.items()}
    return obj


def queryGpu() -> dict[str, Any]:
    """Query current NVIDIA GPU state via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,compute_cap,pstate,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    return {
        "name": parts[0],
        "driver_version": parts[1],
        "memory_total_mib": float(parts[2]),
        "memory_used_mib": float(parts[3]),
        "memory_free_mib": float(parts[4]),
        "compute_cap": parts[5],
        "pstate": parts[6],
        "temperature_c": float(parts[7]),
    }


class VramMonitor:
    """Background nvidia-smi poller capturing peak used and min free VRAM."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples_used_mib: list[float] = []
        self.samples_free_mib: list[float] = []

    def _poll(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                if res.returncode == 0 and res.stdout.strip():
                    used_s, free_s = res.stdout.strip().splitlines()[0].split(",")
                    self.samples_used_mib.append(float(used_s.strip()))
                    self.samples_free_mib.append(float(free_s.strip()))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "VramMonitor":
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def summary(self, before: dict[str, Any]) -> dict[str, float]:
        peak_used = max(self.samples_used_mib) if self.samples_used_mib else before["memory_used_mib"]
        min_free = min(self.samples_free_mib) if self.samples_free_mib else before["memory_free_mib"]
        return {
            "before_used_mib": before["memory_used_mib"],
            "before_free_mib": before["memory_free_mib"],
            "peak_used_mib": peak_used,
            "min_free_mib": min_free,
            "peak_delta_mib": max(0.0, peak_used - before["memory_used_mib"]),
            "samples": float(len(self.samples_used_mib)),
            "scope": "device_wide_shared",
            "process_attributed": False,
            "interval_s": self.interval_s,
            "note": VRAM_SAMPLING_NOTE,
        }


def runCmd(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: int = 300,
    check: bool = True,
    sample_vram: bool = False,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any] | None]:
    """Run a command with optional VRAM polling."""
    run_env = os.environ.copy()
    run_env["OMP_NUM_THREADS"] = "1"
    run_env["OMP_PROC_BIND"] = "false"
    if env:
        run_env.update(env)
    vram_summary = None
    if sample_vram:
        before = queryGpu()
        with VramMonitor(0.05) as mon:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=run_env,
                cwd=str(cwd or REPO_ROOT),
                timeout=timeout,
            )
        vram_summary = mon.summary(before)
    else:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=run_env,
            cwd=str(cwd or REPO_ROOT),
            timeout=timeout,
        )
    if check and res.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
    return res, vram_summary


def writeJson(path: Path, data: Any) -> None:
    """Write formatted JSON creating parent directories as needed."""
    if path.name in REQUIRED_STAGE_FILES:
        data = {**data, "candidate": gitProvenance()["repo_head"]}
        if path.name != "host_anchors.json":
            data["anchorRecord"] = sha256File(path.parent / "host_anchors.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _rejectJsonConstant(token: str) -> None:
    """Reject NaN/Infinity literals: stage JSON must hold finite values only."""
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def readJson(path: Path) -> Any:
    """Read JSON from disk, rejecting NaN/Infinity constants."""
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_rejectJsonConstant)


def parseVtiArray(vti_path: Path, array_name: str = "T") -> list[float]:
    """Parse an ASCII or appended-free inline binary Float64 DataArray from a VTI file."""
    root = ET.parse(vti_path).getroot()
    for da in root.iter("DataArray"):
        if da.attrib.get("Name") == array_name:
            fmt = da.attrib.get("format", "ascii")
            text = (da.text or "").strip()
            if fmt == "ascii":
                return [float(tok) for tok in text.split()]
            if fmt == "binary":
                raw = base64.b64decode("".join(text.split()))
                if len(raw) >= 8:
                    hdr_len = struct.unpack("<Q", raw[:8])[0]
                    payload = raw[8 : 8 + hdr_len]
                else:
                    payload = raw
                count = len(payload) // 8
                return list(struct.unpack(f"<{count}d", payload[: count * 8]))
            raise ValueError(f"Unsupported VTI DataArray format: {fmt}")
    raise KeyError(f"Array '{array_name}' not found in {vti_path}")


def latestVti(out_dir: Path) -> Path:
    """Return the last .vti frame in a CLI output directory."""
    vtis = sorted(out_dir.rglob("*.vti"))
    if not vtis:
        raise FileNotFoundError(f"No .vti frame found under {out_dir}")
    return vtis[-1]


FV_FIXTURES: dict[str, Any] = {
    "fv01_linear": {
        "name": "fv01_linear",
        "domain": {"kind": "boundary_2d", "nx": 7, "ny": 13, "lx": 3.0, "ly": 11.0},
        "fields": {"T": {"initialCondition": {"kind": "expr", "formula": "2025.0 - 30.0 * y / 11.0"}}},
        "problems": [
            {
                "kind": "steady_conduction",
                "name": "heat",
                "field": "T",
                "conductivity": 2.7,
                "source": 0.0,
                "bcs": {"x": "insulated", "y": [2025.0, 1995.0]},
                "solver_params": {"max_iter": 2000, "rtol": 1e-12, "atol": 1e-14},
            }
        ],
        "coupling": {"scheme": "staggered", "dt": 1.0, "steps": 1},
        "outputs": {"dir": "OUT_DIR_PLACEHOLDER", "vti": {"every": 1, "initial": False}},
    },
    "fv01_hetero": {
        "name": "fv01_hetero",
        "domain": {"kind": "boundary_2d", "nx": 32, "ny": 32, "lx": 2.0, "ly": 1.5},
        "fields": {"T": {"initialCondition": {"kind": "uniform", "value": 350.0}}},
        "problems": [
            {
                "kind": "steady_conduction",
                "name": "heat",
                "field": "T",
                "conductivity": {"expr": "1.0 + 0.8 * x / 2.0 + 0.4 * cos(3.141592653589793 * y / 1.5)"},
                "source": {"expr": "10.0 * sin(3.141592653589793 * x / 2.0)"},
                "bcs": {"x": "insulated", "y": [300.0, 400.0]},
                "solver_params": {"max_iter": 2000, "rtol": 1e-11, "atol": 1e-13},
            }
        ],
        "coupling": {"scheme": "staggered", "dt": 1.0, "steps": 1},
        "outputs": {"dir": "OUT_DIR_PLACEHOLDER", "vti": {"every": 1, "initial": False}},
    },
    "fv02_direct": {
        "name": "fv02_direct",
        "domain": {"kind": "boundary_2d", "nx": 16, "ny": 16, "lx": 1.0, "ly": 1.0},
        "fields": {"c": {"initialCondition": {"kind": "uniform", "value": 0.5}}},
        "problems": [
            {
                "kind": "boundary_evolution",
                "name": "diffusion",
                "field": "c",
                "diffusivity": 0.1,
                "mass_scale": 1,
                "bcs": {"x": [0, 1], "y": "insulated"},
                "solver_params": {"max_iter": 1000, "rtol": 1e-12, "atol": 1e-14},
            }
        ],
        "coupling": {"scheme": "staggered", "dt": 0.05, "steps": 3},
        "outputs": {"dir": "OUT_DIR_PLACEHOLDER", "vti": {"every": 3, "initial": False}},
    },
    "fv02_eqsys": {
        "name": "fv02_eqsys",
        "domain": {"kind": "boundary_2d", "nx": 16, "ny": 16, "lx": 1.0, "ly": 1.0},
        "fields": {"u": {"history": True, "initialCondition": {"kind": "uniform", "value": 0.5}}},
        "problems": [
            {
                "kind": "boundary_evolution",
                "name": "bv_eqsys",
                "model": {
                    "equationSystem": {
                        "version": 1,
                        "name": "const_diff",
                        "fields": [{"name": "u", "role": "evolved", "layout": "nonconserved"}],
                        "equations": [
                            {
                                "target": "u",
                                "timeCoefficient": 1.0,
                                "rhs": [{"kind": "self_diffusion", "coefficient": 0.1}],
                            }
                        ],
                    }
                },
                "bcs": {"x": [0.0, 1.0], "y": "insulated"},
                "solver_params": {"max_iter": 1000, "rtol": 1e-12, "atol": 1e-14},
            }
        ],
        "coupling": {"scheme": "staggered", "dt": 0.05, "steps": 3},
        "outputs": {"dir": "OUT_DIR_PLACEHOLDER", "vti": {"every": 3, "initial": False}},
    },
}


def ensureFvFixtures(cfg_dir: Path) -> list[str]:
    """Write any missing FV config fixtures; return the names generated."""
    cfg_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for name, spec in FV_FIXTURES.items():
        fixture = cfg_dir / f"{name}.json"
        if not fixture.exists():
            fixture.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
            generated.append(name)
    return generated


def runFvCases(cli: Path, out_root: Path, execution: str) -> dict[str, Any]:
    """Run FV-01 and FV-02 JSON configs with the given CLI and execution mode."""
    cfg_dir = out_root / "fv_configs"
    generated = ensureFvFixtures(cfg_dir)
    if generated:
        print(f"Generated missing FV fixtures in {cfg_dir}: {', '.join(generated)}")
    dest_root = out_root / f"fv_{execution}"
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for case in FV_CASES:
        spec_text = (cfg_dir / f"{case}.json").read_text(encoding="utf-8")
        try:
            json.loads(spec_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"malformed FV fixture {cfg_dir / f'{case}.json'}: {exc}") from exc
        case_out = dest_root / case
        case_cfg = dest_root / f"{case}.json"
        case_cfg.write_text(
            spec_text.replace("OUT_DIR_PLACEHOLDER", str(case_out)), encoding="utf-8"
        )
        res, vram = runCmd(
            [str(cli), "run", str(case_cfg), "--execution", execution],
            check=False,
            sample_vram=(execution == "device"),
        )
        entry: dict[str, Any] = {
            "execution_requested": execution,
            "exit_code": res.returncode,
            "stdout_tail": sanitizeText(res.stdout.strip()[-1500:]),
            "stderr_tail": sanitizeText(res.stderr.strip()[-1500:]),
        }
        if vram is not None:
            entry["vram"] = vram
        manifest_path = case_out / "runManifest.json"
        if manifest_path.exists():
            manifest = readJson(manifest_path)
            entry["manifest_status"] = manifest.get("status")
            entry["manifest_execution"] = manifest.get("execution")
            entry["problems"] = sanitizeObj(manifest.get("problems"))
            entry["final_metrics"] = manifest.get("final_metrics")
        if res.returncode == 0:
            try:
                vti = latestVti(case_out)
                entry["vti_rel"] = str(vti.relative_to(out_root))
            except FileNotFoundError:
                entry["vti_rel"] = None
        results[case] = entry
    return results


def estimatePfVramMib(model_key: str, nx: int, ny: int, nz: int) -> dict[str, float]:
    """Calibrated analytic VRAM preflight estimate (MiB) for R2C SSI on Device.

    Fitted to measured T400 fieldStorageBytes(), workloadReport().cuda_fft_workspace_bytes,
    and nvidia-smi delta overhead (~125 MiB context + allocator headroom).
    Note: FreeEnergy_grain_growth ("ac") has 4 order-parameter fields.
    """
    n_fields = {"ch": 1, "ac": 4, "fg": 5}[model_key]
    real_cells = float(nx) * float(ny) * float(nz)
    spec_cells = float(nx // 2 + 1) * float(ny) * float(nz)
    real_bytes = real_cells * 8.0
    spec_bytes = spec_cells * 16.0
    if model_key == "ch":
        dev_field_est = 12.1 * real_bytes
        fft_ws_est = 3.0 * spec_bytes
    elif model_key == "ac":
        dev_field_est = 36.3 * real_bytes
        fft_ws_est = 11.0 * spec_bytes
    else:
        dev_field_est = (63.2 if nz == 1 else 70.5) * real_bytes
        fft_ws_est = 13.0 * spec_bytes
    ctx_overhead = 125.0 * 1024**2
    total_mib = (dev_field_est + fft_ws_est + ctx_overhead) / (1024**2)
    return {
        "n_fields": float(n_fields),
        "est_fields_mib": dev_field_est / (1024**2),
        "est_fft_ws_mib": fft_ws_est / (1024**2),
        "est_context_mib": ctx_overhead / (1024**2),
        "est_total_mib": total_mib,
    }


def stageHostAnchors(args: argparse.Namespace) -> None:
    """Host-only stage: generate independent Host anchors and FV CLI baselines."""
    out = Path(args.out).resolve()
    host_build = Path(args.host_build).resolve()
    out.mkdir(parents=True, exist_ok=True)

    fg_dir = out / "anchors_fg"
    if fg_dir.exists():
        shutil.rmtree(fg_dir)
    fg_dir.mkdir(parents=True, exist_ok=True)
    fg_bin = host_build / "tests" / "test_fission_gas_rank_invariance"
    runCmd([str(fg_bin), str(fg_dir), "--scale-2d"])
    runCmd([str(fg_bin), str(fg_dir), "--scale-3d"])

    audit_dir = out / "anchors_audit"
    if audit_dir.exists():
        shutil.rmtree(audit_dir)
    audit_bin = host_build / "tests" / "bench_p3_gpu_audit"
    res, _ = runCmd([str(audit_bin), "--write-anchor", str(audit_dir)])
    written = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]

    fv_host = runFvCases(host_build / "src" / "alouette", out, "host")
    writeJson(out / "host_anchors.json", {"written": written, "fv_host": fv_host})
    print(f"Host anchors complete: {len(written)} audit anchors, {len(fv_host)} FV cases.")


def parseJsonLines(stdout: str) -> list[dict[str, Any]]:
    """Extract JSON-object lines from mixed stdout."""
    rows: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return rows


def runPythonDeviceProbe(cuda_build: Path) -> dict[str, Any]:
    """Measure Python Device solver residency, field() refusal, snapshot, and gather."""
    py_dir = str((cuda_build / "python").resolve())
    code = r"""
import json, time
import numpy as np
import alouette

with alouette.session():
    g = alouette.Grid(nx=256, ny=256, lx=25.6, ly=25.6)
    m = alouette.Model("spinodal_ch")
    t0 = time.perf_counter()
    s = alouette.Solver(g, m, dt=0.01, scheme="stabilized", fft="r2c", device="device")
    init_ms = (time.perf_counter() - t0) * 1000.0
    exec_mode = s.execution()
    transport = s.transport()
    x = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    xx, yy = np.meshgrid(x, x, indexing="xy")
    ic = (0.05 * np.cos(xx) * np.sin(yy)).reshape((1, 256, 256)).astype(np.float64, copy=True)
    t0 = time.perf_counter()
    s.setField(0, ic)
    upload_ms = (time.perf_counter() - t0) * 1000.0
    field_refused = False
    field_refusal_msg = ""
    try:
        _ = s.field(0)
    except Exception as exc:
        field_refused = True
        field_refusal_msg = str(exc)
    s.step()
    t0 = time.perf_counter()
    for _ in range(10):
        s.step()
    warmed_10_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    snap = s.snapshot(0)
    snapshot_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    gath = s.gather(0)
    gather_ms = (time.perf_counter() - t0) * 1000.0
    payload = {
        "execution": exec_mode,
        "transport": transport,
        "init_ms": init_ms,
        "upload_ms": upload_ms,
        "field_refused": field_refused,
        "field_refusal_msg": field_refusal_msg,
        "warmed_step_ms": warmed_10_ms / 10.0,
        "snapshot_ms": snapshot_ms,
        "gather_ms": gather_ms,
        "snapshot_shape": list(snap.shape),
        "gather_shape": list(gath.shape),
        "max_snap_gather_diff": float(np.max(np.abs(snap - gath))),
        "snapshot_nbytes": int(snap.nbytes),
    }
    del snap, gath, s
print(json.dumps(payload))
"""
    env = {"PYTHONPATH": py_dir}
    res, vram = runCmd([sys.executable, "-c", code], env=env, check=False, sample_vram=True)
    if res.returncode != 0:
        return {
            "status": "probe_error",
            "exit_code": res.returncode,
            "stderr_tail": sanitizeText(res.stderr.strip()[-1500:]),
            "vram": vram,
        }
    data = json.loads(res.stdout.strip().splitlines()[-1])
    data["status"] = "ok"
    data["vram"] = vram
    return data


def stageGpuPyProbe(args: argparse.Namespace) -> None:
    """CUDA-only stage: run just the Python Device probe and update gpu_audit.json."""
    out = Path(args.out).resolve()
    cuda_build = Path(args.cuda_build).resolve()
    py_probe = runPythonDeviceProbe(cuda_build)
    audit_path = out / "gpu_audit.json"
    if audit_path.exists():
        audit = readJson(audit_path)
        audit["python_probe"] = py_probe
        writeJson(audit_path, audit)
    print(json.dumps(sanitizeObj(py_probe), indent=2))
    if py_probe.get("status") != "ok" or not py_probe.get("field_refused"):
        raise RuntimeError("Python Device probe failed or did not refuse field(0) on Device")


def runVerifyDeviceWorkloads(
    audit_bin: Path, anchor_dir: Path, scratch_dir: Path
) -> list[dict[str, Any]]:
    """Run three VRAM-sampled launches per workload and enforce returned ids."""
    verify_runs = []
    for wid in EXPECTED_AUDIT_WORKLOAD_IDS:
        for run_idx in range(LAUNCHES_PER_WORKER):
            res, vram = runCmd(
                [
                    str(audit_bin),
                    "--verify-device",
                    str(anchor_dir),
                    str(scratch_dir),
                    wid,
                ],
                sample_vram=True,
            )
            rows = parseJsonLines(res.stdout)
            row_ids = [row.get("id") if isinstance(row, dict) else None for row in rows]
            if row_ids != [wid]:
                raise RuntimeError(
                    f"--verify-device workload {wid!r} launch {run_idx} "
                    f"returned ids {row_ids}, expected exactly {[wid]}"
                )
            if vram is None:
                raise RuntimeError(
                    f"--verify-device workload {wid!r} launch {run_idx} captured no VRAM evidence"
                )
            verify_runs.append({"id": wid, "run": run_idx, "vram": vram, "rows": rows})
    return verify_runs


def summarizeVerifyRuns(verify_runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate three launches per id in inventory order with measured VRAM."""
    by_id: dict[str, list[dict[str, Any]]] = {
        wid: [] for wid in EXPECTED_AUDIT_WORKLOAD_IDS
    }
    for run in verify_runs:
        wid = run.get("id")
        if wid not in by_id:
            raise RuntimeError(f"unexpected verify workload id {wid!r}")
        by_id[wid].append(run)

    summary_rows = []
    for wid in EXPECTED_AUDIT_WORKLOAD_IDS:
        runs = by_id[wid]
        launch_ids = [run.get("run") for run in runs]
        if launch_ids != list(range(LAUNCHES_PER_WORKER)):
            raise RuntimeError(
                f"verify workload {wid!r} expected launches "
                f"{list(range(LAUNCHES_PER_WORKER))}, got {launch_ids}"
            )
        samples = []
        for run in runs:
            rows = run.get("rows")
            if (
                not isinstance(rows, list)
                or len(rows) != 1
                or not isinstance(rows[0], dict)
                or rows[0].get("id") != wid
            ):
                raise RuntimeError(f"verify workload {wid!r} has malformed launch rows")
            samples.append(rows[0])
        vram_runs = [run["vram"] for run in runs]
        measured_vram = {
            "vram_runs": vram_runs,
            "vram_peak_mib": max(v["peak_used_mib"] for v in vram_runs),
            "vram_min_free_mib": min(v["min_free_mib"] for v in vram_runs),
            "vram_before_free_mib": vram_runs[0]["before_free_mib"],
        }
        first = samples[0]
        metrics = (("worst_linf", "rel_energy_diff", "rel_mass0_diff",
                    "mass0_drift_dev", "rel_mass_extra_diff")
                   if first["type"] == "pf_audit"
                   else ("worst_linf", "rel_eff_diff", "residual"))
        parity = {key: [sample[key] for sample in samples] for key in metrics}
        worst = {key: max(map(abs, values)) for key, values in parity.items()}
        if first["type"] == "pf_audit":
            step_ms_samples = [s["step_ms"] for s in samples]
            summary_rows.append(
                {
                    **first,
                    **worst,
                    "parity_samples": parity,
                    **measured_vram,
                    "step_ms_samples": step_ms_samples,
                    "step_ms_median": statistics.median(step_ms_samples),
                    "step_ms_min": min(step_ms_samples),
                    "step_ms_max": max(step_ms_samples),
                    "mcells_per_s_median": statistics.median(
                        [s["mcells_per_s"] for s in samples]
                    ),
                }
            )
        else:
            solve_ms_samples = [s["phases"]["warmed_solve"]["ms"] for s in samples]
            summary_rows.append(
                {
                    **first,
                    **worst,
                    "parity_samples": parity,
                    **measured_vram,
                    "warmed_solve_ms_samples": solve_ms_samples,
                    "warmed_solve_ms_median": statistics.median(solve_ms_samples),
                    "warmed_solve_ms_min": min(solve_ms_samples),
                    "warmed_solve_ms_max": max(solve_ms_samples),
                }
            )
    return summary_rows


def stageGpuAudit(args: argparse.Namespace) -> None:
    """CUDA-only stage: parity/transfer audit, Python probe, lifecycle check, FV-01/FV-02."""
    out = Path(args.out).resolve()
    cuda_build = Path(args.cuda_build).resolve()
    audit_bin = cuda_build / "tests" / "bench_p3_gpu_audit"
    anchor_dir = out / "anchors_audit"
    scratch_dir = out / "audit_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    verify_runs = runVerifyDeviceWorkloads(audit_bin, anchor_dir, scratch_dir)
    summary_rows = summarizeVerifyRuns(verify_runs)

    # Lifecycle check with external VRAM sampling.
    lc_before = queryGpu()
    lc_res, lc_vram = runCmd([str(audit_bin), "--lifecycle-check"], sample_vram=True)
    lc_after = queryGpu()
    lifecycle_rows = parseJsonLines(lc_res.stdout)

    # Python Device probe.
    py_probe = runPythonDeviceProbe(cuda_build)

    # FV-01 / FV-02 CUDA CLI runs and comparison against Host CLI baselines.
    fv_device = runFvCases(cuda_build / "src" / "alouette", out, "device")
    host_data = readJson(out / "host_anchors.json")
    fv_host = host_data["fv_host"]
    fv_compare: dict[str, Any] = {}
    for case in ("fv01_linear", "fv01_hetero"):
        h = fv_host[case]
        d = fv_device[case]
        comp: dict[str, Any] = {
            "host_exit": h["exit_code"],
            "device_exit": d["exit_code"],
            "host_execution": h.get("manifest_execution"),
            "device_execution": d.get("manifest_execution"),
        }
        if h["exit_code"] == 0 and d["exit_code"] == 0 and h.get("vti_rel") and d.get("vti_rel"):
            hv = parseVtiArray(out / h["vti_rel"], "T")
            dv = parseVtiArray(out / d["vti_rel"], "T")
            if not hv or len(hv) != len(dv) or not all(map(math.isfinite, hv + dv)):
                raise RuntimeError(f"{case}: invalid Host/Device temperature arrays")
            max_abs = max(abs(a - b) for a, b in zip(hv, dv))
            scale = max(max(abs(a) for a in hv), 1.0)
            comp["linf_abs"] = max_abs
            comp["linf_rel"] = max_abs / scale
            comp["host_metrics"] = h.get("final_metrics", {}).get("heat")
            comp["device_metrics"] = d.get("final_metrics", {}).get("heat")
        if not 0 <= comp.get("linf_rel", math.inf) <= 1e-10:
            raise RuntimeError(f"{case}: missing or mismatched Host/Device temperatures")
        fv_compare[case] = comp

    problems = fvExpectationProblems(fv_host, fv_device) + validatePythonProbe(py_probe)
    if problems:
        raise RuntimeError("; ".join(problems))

    writeJson(
        out / "gpu_audit.json",
        {
            "gpu_at_start": lc_before,
            "verify_summary": summary_rows,
            "verify_vram_runs": [
                {"id": r["id"], "run": r["run"], "vram": r["vram"]}
                for r in verify_runs
            ],
            "lifecycle": {
                "before": lc_before,
                "after": lc_after,
                "vram": lc_vram,
                "rows": lifecycle_rows,
            },
            "python_probe": py_probe,
            "fv_device": fv_device,
            "fv_compare": fv_compare,
        },
    )
    print(f"GPU audit complete: {len(summary_rows)} workloads, {len(lifecycle_rows)} lifecycle samples, python={py_probe['status']}.")
    problems = validatePythonProbe(py_probe) + fvExpectationProblems(fv_host, fv_device)
    if problems:
        raise RuntimeError(
            "gpu-audit expectation violations (evidence retained in gpu_audit.json): "
            + "; ".join(problems)
        )


def parseM2Output(stdout: str) -> dict[str, Any]:
    """Parse RESULT and DEVICE_MEM lines from test_m2_strong_scale."""
    out: dict[str, Any] = {}
    for line in stdout.splitlines():
        if line.startswith("DEVICE_MEM "):
            for tok in line.split()[1:]:
                k, v = tok.split("=")
                out[k] = int(v)
        elif line.startswith("RESULT "):
            parts = line.split()
            out["ranks"] = int(parts[1])
            out["median_sec"] = float(parts[2])
            out["energy"] = float(parts[3])
    return out


def parseLaminateM4(stdout: str) -> dict[str, Any]:
    """Parse LAMINATE and DEVICE_MEM lines from test_m4_rank_invariance."""
    samples = []
    mem: dict[str, int] = {}
    for line in stdout.splitlines():
        if line.startswith("DEVICE_MEM "):
            for tok in line.split()[1:]:
                k, v = tok.split("=")
                mem[k] = int(v)
        elif line.startswith("LAMINATE "):
            parts = line.split()
            samples.append(
                {
                    "sample": int(parts[2]),
                    "sec": float(parts[3]),
                    "iterations": int(parts[4]),
                    "residual": float(parts[5]),
                    "effective": float(parts[6]),
                }
            )
    return {"samples": samples, **mem}


def parseLaminateM5(stdout: str) -> dict[str, Any]:
    """Parse LAMINATE and DEVICE_MEM lines from test_m5_rank."""
    samples = []
    mem: dict[str, int] = {}
    for line in stdout.splitlines():
        if line.startswith("DEVICE_MEM "):
            for tok in line.split()[1:]:
                k, v = tok.split("=")
                mem[k] = int(v)
        elif line.startswith("LAMINATE "):
            parts = line.split()
            samples.append(
                {
                    "fft_kind": parts[1],
                    "sample": int(parts[3]),
                    "sec": float(parts[4]),
                    "iterations": int(parts[5]),
                    "residual": float(parts[6]),
                    "c_normal": float(parts[7]),
                    "max_rel_err": float(parts[8]),
                    "max_shear_abs": float(parts[9]),
                }
            )
    return {"samples": samples, **mem}


def stageGpuWorkers(args: argparse.Namespace) -> None:
    """CUDA-only stage: run 1-rank --device scaling workers (3 launches each) + bench_p4."""
    out = Path(args.out).resolve()
    cuda_build = Path(args.cuda_build).resolve()
    tests_dir = cuda_build / "tests"
    results: dict[str, Any] = {"m2": {}, "fg": {}, "m4": {}, "m5": {}, "p4": {}}

    # M2 workers (1-rank --device; matches test_m2_strong_scale.cxx kSteps=40 / kVolumeSteps=2).
    m2_bin = tests_dir / "test_m2_strong_scale"
    m2_cases = [
        ("ch_256x256", "worker", "256x256", "ch", 256, 256, 1, 40),
        ("ac_256x256", "worker-ac", "256x256", "ac", 256, 256, 1, 40),
        ("ch_512x512", "worker", "512x512", "ch", 512, 512, 1, 40),
        ("ac_512x512", "worker-ac", "512x512", "ac", 512, 512, 1, 40),
        ("ch_1024x1024", "worker", "1024x1024", "ch", 1024, 1024, 1, 40),
        ("ac_1024x1024", "worker-ac", "1024x1024", "ac", 1024, 1024, 1, 40),
        ("ch_128x128x128", "worker", "128x128x128", "ch", 128, 128, 128, 2),
        ("ac_128x128x128", "worker-ac", "128x128x128", "ac", 128, 128, 128, 2),
        ("ch_256x256x256", "worker", "256x256x256", "ch", 256, 256, 256, 2),
    ]
    for cid, mode, grid_tok, model_key, nx, ny, nz, steps in m2_cases:
        gpu = queryGpu()
        est = estimatePfVramMib(model_key, nx, ny, nz)
        budget = gpu["memory_free_mib"] - HEADROOM_MIB
        if est["est_total_mib"] > budget:
            results["m2"][cid] = {
                "status": "capacity_limited_preflight",
                "preflight": est,
                "free_mib": gpu["memory_free_mib"],
                "budget_mib": budget,
            }
            continue
        launches = []
        vrams = []
        failed_reason = None
        for _ in range(3):
            res, vram = runCmd(
                [str(m2_bin), mode, grid_tok, "--device"],
                check=False,
                sample_vram=True,
                timeout=300,
            )
            vrams.append(vram)
            if res.returncode != 0:
                failed_reason = sanitizeText((res.stderr + "\n" + res.stdout).strip()[-1000:])
                break
            launches.append(parseM2Output(res.stdout))
        if failed_reason is not None:
            results["m2"][cid] = {
                "status": "capacity_limited_runtime" if "memory" in failed_reason.lower() or "alloc" in failed_reason.lower() else "failed",
                "launches": len(launches),
                "reason": failed_reason,
                "preflight": est,
                "vram_runs": vrams,
            }
        else:
            secs = [r["median_sec"] for r in launches]
            cells = nx * ny * nz
            step_ms = (statistics.median(secs) / steps) * 1000.0
            results["m2"][cid] = {
                "status": "ok",
                "launches": len(launches),
                "grid": [nx, ny, nz],
                "steps_per_sample": steps,
                "preflight": est,
                "sec_samples": secs,
                "sec_median": statistics.median(secs),
                "step_ms_median": step_ms,
                "mcells_per_s": (cells / 1e6) / (step_ms / 1000.0),
                "energy": launches[0]["energy"],
                "energy_samples": [r["energy"] for r in launches],
                "field_dev": launches[0].get("field_dev"),
                "field_host": launches[0].get("field_host"),
                "field_stage": launches[0].get("field_stage"),
                "fft_ws": launches[0].get("fft_ws"),
                "vram_peak_mib": max(v["peak_used_mib"] for v in vrams),
                "vram_before_free_mib": vrams[0]["before_free_mib"],
            }

    # FissionGas 1-rank --device vs Host anchors_fg.
    fg_bin = tests_dir / "test_fission_gas_rank_invariance"
    fg_dir = out / "anchors_fg"
    for cid, flag, nx, ny, nz in (
        ("fg_256x256", "--scale-2d", 256, 256, 1),
        ("fg_64x64x64", "--scale-3d", 64, 64, 64),
    ):
        launches = []
        vrams = []
        for _ in range(3):
            res, vram = runCmd(
                [str(fg_bin), str(fg_dir), flag, "--device"],
                sample_vram=True,
                timeout=300,
            )
            vrams.append(vram)
            launches.append({"stdout": sanitizeText(res.stdout.strip())})
        # Extract SECONDS_PER_STEP, DEVICE_MEM, and DEVICE_VS_HOST parity lines.
        parsed_secs: list[float] = []
        parsed_mem: dict[str, int] = {}
        field_errors = []
        energy_errors = []
        for l in launches:
            for line in l["stdout"].splitlines():
                if line.startswith("DEVICE_MEM "):
                    for tok in line.split()[1:]:
                        k, v = tok.split("=")
                        parsed_mem[k] = int(v)
                elif line.startswith("SECONDS_PER_STEP "):
                    parts = line.split()
                    if len(parts) >= 3:
                        parsed_secs.append(float(parts[2]))
                elif line.startswith("DEVICE_VS_HOST "):
                    for tok in line.split()[1:]:
                        k, v = tok.split("=")
                        if k == "max_field_err":
                            field_errors.append(float(v))
                        elif k == "lyapunov_rel_err":
                            energy_errors.append(float(v))
        if len(field_errors) != len(launches) or len(energy_errors) != len(launches):
            raise RuntimeError(f"{cid}: missing five-field parity evidence")
        results["fg"][cid] = {
            "status": "ok",
            "launches": len(launches),
            "grid": [nx, ny, nz],
            "mem": parsed_mem,
            "sec_per_step_samples": parsed_secs,
            "sec_per_step_median": statistics.median(parsed_secs) if parsed_secs else None,
            "max_field_err": max(field_errors),
            "lyapunov_rel_err": max(energy_errors),
            "stdout_sample": launches[0]["stdout"][-1200:],
            "vram_peak_mib": max(v["peak_used_mib"] for v in vrams),
            "vram_before_free_mib": vrams[0]["before_free_mib"],
        }

    # M4 1-rank --device.
    m4_bin = tests_dir / "test_m4_rank_invariance"
    for cid, flag, nx, ny, nz in (
        ("m4_256x256", "--scale-2d", 256, 256, 1),
        ("m4_64x64x64", "--scale-3d", 64, 64, 64),
    ):
        runs = []
        vrams = []
        for _ in range(3):
            res, vram = runCmd([str(m4_bin), flag, "--device"], sample_vram=True, timeout=300)
            vrams.append(vram)
            runs.append(parseLaminateM4(res.stdout))
        all_secs = [s["sec"] for r in runs for s in r["samples"][1:]] or [s["sec"] for r in runs for s in r["samples"]]
        last = runs[0]["samples"][-1]
        results["m4"][cid] = {
            "status": "ok",
            "launches": len(runs),
            "grid": [nx, ny, nz],
            "sec_samples": all_secs,
            "sec_median": statistics.median(all_secs),
            "iterations": last["iterations"],
            "residual": last["residual"],
            "effective": last["effective"],
            "effective_samples": [s["effective"] for r in runs for s in r["samples"]],
            "field_dev": runs[0].get("field_dev"),
            "field_host": runs[0].get("field_host"),
            "field_stage": runs[0].get("field_stage"),
            "fft_ws": runs[0].get("fft_ws"),
            "vram_peak_mib": max(v["peak_used_mib"] for v in vrams),
            "vram_before_free_mib": vrams[0]["before_free_mib"],
        }

    # M5 1-rank --device.
    m5_bin = tests_dir / "test_m5_rank"
    for cid, flag, kind, nx, ny, nz in (
        ("m5_256x256_r2c", "--scale-2d", "r2c", 256, 256, 1),
        ("m5_256x256_c2c", "--scale-2d", "c2c", 256, 256, 1),
        ("m5_64x64x64_r2c", "--scale-3d", "r2c", 64, 64, 64),
        ("m5_64x64x64_c2c", "--scale-3d", "c2c", 64, 64, 64),
    ):
        runs = []
        vrams = []
        for _ in range(3):
            res, vram = runCmd(
                [str(m5_bin), flag, kind, "--device"], sample_vram=True, timeout=300
            )
            vrams.append(vram)
            runs.append(parseLaminateM5(res.stdout))
        all_secs = [s["sec"] for r in runs for s in r["samples"][1:]] or [s["sec"] for r in runs for s in r["samples"]]
        last = runs[0]["samples"][-1]
        results["m5"][cid] = {
            "status": "ok",
            "launches": len(runs),
            "grid": [nx, ny, nz],
            "fft_kind": kind,
            "sec_samples": all_secs,
            "sec_median": statistics.median(all_secs),
            "iterations": last["iterations"],
            "residual": last["residual"],
            "c_normal": last["c_normal"],
            "max_rel_err": max(s["max_rel_err"] for r in runs for s in r["samples"]),
            "max_shear_abs": max(s["max_shear_abs"] for r in runs for s in r["samples"]),
            "field_dev": runs[0].get("field_dev"),
            "field_host": runs[0].get("field_host"),
            "field_stage": runs[0].get("field_stage"),
            "vram_peak_mib": max(v["peak_used_mib"] for v in vrams),
            "vram_before_free_mib": vrams[0]["before_free_mib"],
        }

    # bench_p4_phase_field --device modes.
    p4_bin = tests_dir / "bench_p4_phase_field"
    for key, extra in (
        ("default", ["--device"]),
        ("sweep", ["--device", "--sweep"]),
        ("restart_audit", ["--device", "--restart-audit"]),
    ):
        res, vram = runCmd([str(p4_bin), *extra], check=False, sample_vram=True, timeout=600)
        (out / f"p4_device_{key}.log").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")
        results["p4"][key] = {
            "status": "ok" if res.returncode == 0 else "failed",
            "launches": 1,
            "exit_code": res.returncode,
            "vram": vram,
            "lines": len(res.stdout.splitlines()),
            "tail": sanitizeText(res.stdout.strip()[-800:]),
            "stderr_tail": sanitizeText(res.stderr.strip()[-400:]),
        }

    validateWorkers(results)
    writeJson(out / "gpu_workers.json", results)
    print("GPU workers complete.")


def capacityGrids():
    """Return the common execution and merge inventory."""
    return {
        "ch": {
            "2d": [
                (256, 256, 1), (512, 512, 1), (1024, 1024, 1),
                (2048, 2048, 1), (4096, 4096, 1), (5120, 5120, 1), (6144, 6144, 1),
            ],
            "3d": [
                (64, 64, 64), (128, 128, 128), (192, 192, 192),
                (256, 256, 256), (288, 288, 288), (320, 320, 320),
            ],
        },
        "ac": {
            "2d": [
                (256, 256, 1), (512, 512, 1), (1024, 1024, 1),
                (2048, 2048, 1), (2560, 2560, 1), (3072, 3072, 1),
            ],
            "3d": [
                (64, 64, 64), (128, 128, 128), (192, 192, 192),
                (208, 208, 208), (224, 224, 224),
            ],
        },
        "fg": {
            "2d": [
                (256, 256, 1), (512, 512, 1), (1024, 1024, 1),
                (1536, 1536, 1), (2048, 2048, 1),
            ],
            "3d": [
                (64, 64, 64), (128, 128, 128), (160, 160, 160),
                (176, 176, 176), (192, 192, 192),
            ],
        },
    }

def stageGpuCapacity(args: argparse.Namespace) -> None:
    """CUDA-only stage: map actual T400 capacity limits cleanly per model."""
    out = Path(args.out).resolve()
    audit_bin = Path(args.cuda_build).resolve() / "tests" / "bench_p3_gpu_audit"
    rows = []
    for model_key, dims in capacityGrids().items():
        for dim_name, grids in dims.items():
            stopped = False
            stop_reason = None
            for nx, ny, nz in grids:
                gpu = queryGpu()
                est = estimatePfVramMib(model_key, nx, ny, nz)
                budget = gpu["memory_free_mib"] - HEADROOM_MIB
                if stopped:
                    rows.append(
                        {
                            "model": model_key,
                            "dim": dim_name,
                            "grid": [nx, ny, nz],
                            "status": "skipped_after_limit",
                            "reason": stop_reason,
                            "preflight": est,
                            "free_mib": gpu["memory_free_mib"],
                        }
                    )
                    continue
                if est["est_total_mib"] > budget:
                    stopped = True
                    stop_reason = f"preflight {est['est_total_mib']:.1f} MiB > safe budget {budget:.1f} MiB"
                    rows.append(
                        {
                            "model": model_key,
                            "dim": dim_name,
                            "grid": [nx, ny, nz],
                            "status": "capacity_limited_preflight",
                            "reason": stop_reason,
                            "preflight": est,
                            "free_mib": gpu["memory_free_mib"],
                            "budget_mib": budget,
                        }
                    )
                    continue
                res, vram = runCmd(
                    [str(audit_bin), "--capacity-probe", model_key, str(nx), str(ny), str(nz)],
                    check=False,
                    sample_vram=True,
                    timeout=180,
                )
                parsed = parseJsonLines(res.stdout)
                entry = parsed[-1] if parsed else {"status": "failed", "reason": sanitizeText(res.stderr[-500:])}
                entry["dim"] = dim_name
                entry["model"] = model_key
                entry["grid"] = [nx, ny, nz]
                entry["exit_code"] = res.returncode
                entry["preflight"] = est
                entry["vram"] = vram
                rows.append(sanitizeObj(entry))
                if res.returncode != 0:
                    stopped = True
                    stop_reason = f"runtime rc={res.returncode}: {entry.get('reason', 'limit')}"

    writeJson(out / "gpu_capacity.json", {"headroom_mib": HEADROOM_MIB, "rows": rows})
    ok_n = sum(1 for r in rows if r.get("status") == "ok")
    print(f"GPU capacity sweep complete: {ok_n}/{len(rows)} grids fit within T400 budget.")


def bestHostRow(rows: list[dict[str, Any]], key: str = "medianSec") -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return (np=1 row, fastest row) from a P2 Host scaling rows list."""

    np1 = next((r for r in rows if r.get("np") == 1), None)
    best = min(rows, key=lambda r: r[key]) if rows else None
    return np1, best


def _isFiniteNumber(value: Any) -> bool:
    """Return True for finite ints/floats (bools excluded)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _finiteWalk(obj: Any, path: str) -> None:
    """Raise on any non-finite float anywhere in a JSON-like object."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RuntimeError(f"non-finite float at {path}: {obj!r}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            _finiteWalk(value, f"{path}[{index}]")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            _finiteWalk(value, f"{path}.{key}")


def validateWorkers(workers: Any) -> None:
    """Reject malformed worker JSON; enforce exact inventory and launch counts."""
    if not isinstance(workers, dict):
        raise RuntimeError("gpu_workers.json: top level must be an object")
    if set(workers) != set(EXPECTED_WORKER_INVENTORY):
        raise RuntimeError(
            f"gpu_workers.json: families {sorted(workers)} != expected {sorted(EXPECTED_WORKER_INVENTORY)}"
        )
    problems = []
    for family, expected_ids in EXPECTED_WORKER_INVENTORY.items():
        cases = workers[family]
        if not isinstance(cases, dict):
            problems.append(f"{family}: not an object")
            continue
        if set(cases) != set(expected_ids):
            problems.append(f"{family}: ids {sorted(cases)} != expected {sorted(expected_ids)}")
        for cid, entry in cases.items():
            where = f"{family}.{cid}"
            if not isinstance(entry, dict):
                problems.append(f"{where}: entry is not an object")
                continue
            status = entry.get("status")
            if not isinstance(status, str):
                problems.append(f"{where}: missing string status")
                continue
            if status != "ok":
                problems.append(f"{where}: required worker did not pass ({status})")
                continue
            if family == "p4":
                if type(entry.get("exit_code")) is not int or entry["exit_code"] != 0:
                    problems.append(f"{where}: expected successful exit")
                continue
            if entry.get("launches") != LAUNCHES_PER_WORKER:
                problems.append(
                    f"{where}: ok entry has launches={entry.get('launches')!r}, "
                    f"expected {LAUNCHES_PER_WORKER}"
                )
            grid = entry.get("grid")
            if not (
                isinstance(grid, list)
                and len(grid) == 3
                and all(isinstance(g, int) and not isinstance(g, bool) for g in grid)
            ):
                problems.append(f"{where}: grid must be 3 integers")
            sample_key = {"m2": "sec_samples", "fg": "sec_per_step_samples", "m4": "sec_samples", "m5": "sec_samples"}[family]
            samples = entry.get(sample_key)
            # Laminate workers retain four warmed solves per launch.
            count = LAUNCHES_PER_WORKER * (4 if family in ("m4", "m5") else 1)
            if not (isinstance(samples, list) and len(samples) == count
                    and all(_isFiniteNumber(s) and s > 0 for s in samples)):
                problems.append(f"{where}: expected {count} positive {sample_key} samples")
            if family == "m2" and len(entry.get("energy_samples", [])) != LAUNCHES_PER_WORKER:
                problems.append(f"{where}: missing launch energies")
    if problems:
        raise RuntimeError("gpu_workers.json validation failed: " + "; ".join(problems))


def validatePythonProbe(probe: Any) -> list[str]:
    """Return problems with the Python Device probe success/refusal contract."""
    if not isinstance(probe, dict):
        return ["python_probe: not an object"]
    if probe.get("status") != "ok":
        return [f"python_probe: status={probe.get('status')!r}, expected 'ok'"]
    problems = []
    if probe.get("execution") != "device":
        problems.append(f"python_probe: execution={probe.get('execution')!r}, expected 'device'")
    if probe.get("field_refused") is not True:
        problems.append("python_probe: field(0) was not refused on Device")
    for key in ("init_ms", "upload_ms", "warmed_step_ms", "snapshot_ms", "gather_ms"):
        if not _isFiniteNumber(probe.get(key)):
            problems.append(f"python_probe: {key} is not a finite number")
    return problems


def fvExpectationProblems(fv_host: Any, fv_device: Any) -> list[str]:
    """Enforce Host success and Device support/refusal expectations per FV case."""
    problems = []
    for case in FV_CASES:
        host = fv_host.get(case) if isinstance(fv_host, dict) else None
        device = fv_device.get(case) if isinstance(fv_device, dict) else None
        if not isinstance(host, dict) or not isinstance(device, dict):
            problems.append(f"{case}: missing Host or Device entry")
            continue
        if (host.get("exit_code") != 0 or host.get("manifest_execution") != "host"
                or host.get("manifest_status") != "completed"):
            problems.append(f"{case}: Host baseline failed (exit={host.get('exit_code')!r})")
        expected = FV_DEVICE_EXPECTATION[case]
        exit_code = device.get("exit_code")
        status = device.get("manifest_status")
        execution = device.get("manifest_execution")
        if expected == "supported":
            if not (exit_code == 0 and status == "completed" and execution == "device"):
                problems.append(
                    f"{case}: Device conduction must complete as device "
                    f"(exit={exit_code!r}, status={status!r}, execution={execution!r})"
                )
        else:
            refused = exit_code == 2 and "host-only" in (
                device.get("stderr_tail", "") + device.get("stdout_tail", "")
            ).lower()
            if not refused:
                problems.append(
                    f"{case}: Device boundary_evolution must refuse explicitly "
                    f"(exit={exit_code!r}, status={status!r}, execution={execution!r})"
                )
    return problems


def vramProblems(vram: Any, where: str) -> list[str]:
    """Validate finite, honestly labeled shared-device VRAM evidence."""
    if not isinstance(vram, dict):
        return [f"{where}: VRAM summary is not an object"]
    problems = []
    for key in (
        "before_used_mib",
        "before_free_mib",
        "peak_used_mib",
        "min_free_mib",
        "peak_delta_mib",
        "samples",
        "interval_s",
    ):
        if not _isFiniteNumber(vram.get(key)):
            problems.append(f"{where}: {key} is not a finite number")
    if (
        vram.get("scope") != "device_wide_shared"
        or vram.get("process_attributed") is not False
    ):
        problems.append(
            f"{where}: VRAM must be labeled device_wide_shared and not process-attributed"
        )
    return problems


def validateAudit(audit: Any) -> list[str]:
    """Validate audit structure, ordered ids, launch samples, and per-case VRAM."""
    if not isinstance(audit, dict):
        raise RuntimeError("gpu_audit.json: top level must be an object")
    problems = []
    for key in (
        "gpu_at_start",
        "verify_summary",
        "verify_vram_runs",
        "lifecycle",
        "python_probe",
        "fv_device",
        "fv_compare",
    ):
        if key not in audit:
            problems.append(f"gpu_audit.json: missing key {key!r}")
    if problems:
        return problems
    rows = audit["verify_summary"]
    if not isinstance(rows, list):
        return ["gpu_audit.json: verify_summary is not an array"]
    ids = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            problems.append(f"verify_summary[{index}]: malformed row")
            continue
        ids.append(row["id"])
        parity = row.get("parity_samples", {})
        if "worst_linf" not in parity:
            problems.append(f"{row['id']}: missing parity samples")
        for key, values in parity.items():
            if (len(values) != LAUNCHES_PER_WORKER or not all(map(_isFiniteNumber, values))
                    or row.get(key) != max(map(abs, values))):
                problems.append(f"{row['id']}: inconsistent parity samples for {key}")
        samples = row.get("step_ms_samples")
        if samples is None:
            samples = row.get("warmed_solve_ms_samples")
        if not (
            isinstance(samples, list)
            and len(samples) == LAUNCHES_PER_WORKER
            and all(_isFiniteNumber(s) for s in samples)
        ):
            problems.append(
                f"verify_summary {row['id']}: expected {LAUNCHES_PER_WORKER} finite launch samples"
            )
        vram_runs = row.get("vram_runs")
        if not isinstance(vram_runs, list) or len(vram_runs) != LAUNCHES_PER_WORKER:
            problems.append(
                f"verify_summary {row['id']}: expected {LAUNCHES_PER_WORKER} per-launch VRAM summaries"
            )
        else:
            for run_idx, vram in enumerate(vram_runs):
                problems.extend(
                    vramProblems(vram, f"verify_summary {row['id']} vram_runs[{run_idx}]")
                )
        for key in ("vram_peak_mib", "vram_min_free_mib", "vram_before_free_mib"):
            if not _isFiniteNumber(row.get(key)):
                problems.append(f"verify_summary {row['id']}: {key} is not finite")
    if tuple(ids) != EXPECTED_AUDIT_WORKLOAD_IDS:
        problems.append(
            f"verify_summary ids/order {ids} != expected {list(EXPECTED_AUDIT_WORKLOAD_IDS)}"
        )

    expected_launches = [
        (wid, run_idx)
        for wid in EXPECTED_AUDIT_WORKLOAD_IDS
        for run_idx in range(LAUNCHES_PER_WORKER)
    ]
    raw_runs = audit["verify_vram_runs"]
    if not isinstance(raw_runs, list):
        problems.append("gpu_audit.json: verify_vram_runs is not an array")
    else:
        actual_launches = []
        for index, entry in enumerate(raw_runs):
            if not isinstance(entry, dict):
                problems.append(f"verify_vram_runs[{index}]: malformed entry")
                continue
            wid = entry.get("id")
            run_idx = entry.get("run")
            if (
                not isinstance(wid, str)
                or not isinstance(run_idx, int)
                or isinstance(run_idx, bool)
            ):
                problems.append(f"verify_vram_runs[{index}]: invalid id/run")
                continue
            actual_launches.append((wid, run_idx))
            problems.extend(
                vramProblems(entry.get("vram"), f"verify_vram_runs[{index}].vram")
            )
        if actual_launches != expected_launches:
            problems.append(
                "verify_vram_runs id/run order does not match the expected "
                "per-workload 2D-before-3D launches"
            )
        for row in rows:
            if not isinstance(row, dict):
                continue
            expected_vram = [
                entry.get("vram")
                for entry in raw_runs
                if isinstance(entry, dict) and entry.get("id") == row.get("id")
            ]
            if row.get("vram_runs") != expected_vram:
                problems.append(
                    f"verify_summary {row.get('id')}: vram_runs do not match raw per-launch evidence"
                )
    problems.extend(validatePythonProbe(audit["python_probe"]))
    return problems


def parseCtestLog(path: Path) -> dict[str, Any]:
    """Extract pass/fail totals and wall time from a CTest output log."""
    text = path.read_text(encoding="utf-8", errors="replace")
    entry: dict[str, Any] = {"log": path.name}
    summary = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", text)
    if summary:
        total = int(summary.group(3))
        failed = int(summary.group(2))
        entry["passed"] = total - failed
        entry["failed"] = failed
        entry["total"] = total
        names = re.findall(r"Test\s+#\d+:\s+(\S+)\s+\.+\s+Passed\b", text)
        entry["passed_names"] = sorted(names)
        entry["all_passed"] = failed == 0 and total > 0 and len(set(names)) == total
    else:
        entry["all_passed"] = None
        entry["note"] = "no CTest summary line found in log"
    wall = re.search(r"Total Test time \(real\) =\s*([0-9.]+) sec", text)
    if wall:
        entry["total_time_sec"] = float(wall.group(1))
    return entry


def loadCtestEvidence(out: Path) -> dict[str, Any]:
    """Retain the CTest inventory and any ctest_*.log run results."""
    inventory = readJson(out / "ctest_inventory.json")
    tests = inventory.get("tests") if isinstance(inventory, dict) else None
    if not isinstance(tests, list):
        raise RuntimeError("ctest_inventory.json: missing 'tests' array")
    label_counts: dict[str, int] = {}
    names = []
    for index, test in enumerate(tests):
        if not isinstance(test, dict) or not isinstance(test.get("name"), str):
            raise RuntimeError(f"ctest_inventory.json: malformed test entry at index {index}")
        names.append(test["name"])
        properties = test.get("properties")
        if isinstance(properties, list):
            for prop in properties:
                if isinstance(prop, dict) and prop.get("name") == "LABELS":
                    values = prop.get("value")
                    if isinstance(values, list):
                        for label in values:
                            key = str(label)
                            label_counts[key] = label_counts.get(key, 0) + 1
    runs = [parseCtestLog(log) for log in sorted(out.glob("ctest_*.log"))]
    all_passed = None
    expected = {"eq.boundary_subset"}
    for test in tests:
        for prop in test.get("properties", []):
            if prop.get("name") == "LABELS" and "gpu" in prop.get("value", []):
                expected.add(test["name"])
    passed = {name for run in runs for name in run.get("passed_names", [])}
    all_passed = bool(runs) and all(run.get("all_passed") is True for run in runs)
    if not all_passed or len(expected) < 2 or not expected <= passed:
        raise RuntimeError(f"failed, skipped or missing CUDA CTests: {sorted(expected - passed)}")
    return {
        "inventory": {
            "file": "ctest_inventory.json",
            "total_tests": len(names),
            "label_counts": dict(sorted(label_counts.items())),
            "test_names": sorted(names),
        },
        "runs": runs,
        "runs_all_passed": all_passed,
    }


def gitProvenance() -> dict[str, Any]:
    """Capture repo HEAD/dirty state for merge provenance (honest nulls on failure)."""

    def git(*argv: str) -> str | None:
        try:
            res = subprocess.run(
                ["git", *argv], capture_output=True, text=True, cwd=REPO_ROOT, timeout=30
            )
        except Exception:
            return None
        return res.stdout.strip() if res.returncode == 0 else None

    head = git("rev-parse", "--short", "HEAD")
    status = git("status", "--porcelain")
    return {
        "script": "scripts/bench_p3_gpu.py",
        "repo_head": head,
        "repo_dirty": (status != "") if status is not None else None,
    }


def sha256File(path: Path) -> str:
    """Return the SHA-256 of a stage file for provenance."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def computeWorstErrors(
    audit: dict[str, Any],
    workers: dict[str, Any],
    host_vs_gpu: list[dict[str, Any]],
    fv_compare: Any,
) -> dict[str, Any]:
    """Reduce all parity errors to per-family worst (maximum) values."""
    worst: dict[str, float] = {}

    def consider(key: str, value: Any) -> None:
        if _isFiniteNumber(value):
            if key not in worst or float(value) > worst[key]:
                worst[key] = float(value)

    for row in audit.get("verify_summary", []):
        if isinstance(row, dict):
            consider("audit_worst_linf", row.get("worst_linf"))
            consider("audit_worst_rel_energy_diff", row.get("rel_energy_diff"))
            consider("audit_worst_rel_eff_diff", row.get("rel_eff_diff"))
            consider("audit_worst_rel_mass0_diff", row.get("rel_mass0_diff"))
    for entry in workers.get("fg", {}).values():
        if isinstance(entry, dict) and entry.get("status") == "ok":
            consider("fg_worst_max_field_err", entry.get("max_field_err"))
            consider("fg_worst_lyapunov_rel_err", entry.get("lyapunov_rel_err"))
    for entry in workers.get("m5", {}).values():
        if isinstance(entry, dict) and entry.get("status") == "ok":
            consider("m5_worst_max_rel_err", entry.get("max_rel_err"))
    for row in host_vs_gpu:
        family = row.get("family")
        if family == "phase_field_m2":
            consider("m2_worst_rel_energy_diff", row.get("rel_energy_diff"))
        elif family == "fission_gas":
            consider("fg_worst_max_field_err_vs_host", row.get("max_field_err"))
            consider("fg_worst_lyapunov_rel_err_vs_host", row.get("rel_energy_diff"))
        elif family == "thermal_m4":
            consider("m4_worst_rel_effective_diff", row.get("rel_effective_diff"))
        elif family == "mechanics_m5":
            consider("m5_worst_max_rel_err_vs_host", row.get("max_rel_err"))
    if isinstance(fv_compare, dict):
        for comp in fv_compare.values():
            if isinstance(comp, dict):
                consider("fv_worst_linf_rel", comp.get("linf_rel"))
                consider("fv_worst_linf_abs", comp.get("linf_abs"))
    return worst



def stageMerge(args: argparse.Namespace) -> None:
    """Merge raw P3 JSONs and P2 Host references into a path-free tracked JSON.

    Rejects missing stages, malformed stage JSON, inventory/launch-count
    violations, non-finite values, and Python/FV expectation violations.
    """
    out = Path(args.out).resolve()
    json_out = Path(args.json_out).resolve()

    missing = [name for name in REQUIRED_STAGE_FILES if not (out / name).is_file()]
    if missing:
        raise RuntimeError(f"merge refused: missing stage files in {out}: {', '.join(missing)}")

    env_audit = (out / "env_audit.txt").read_text(encoding="utf-8") if (out / "env_audit.txt").exists() else ""
    host_anchors = readJson(out / "host_anchors.json")
    audit = readJson(out / "gpu_audit.json")
    workers = readJson(out / "gpu_workers.json")
    capacity = readJson(out / "gpu_capacity.json")

    for name, obj in (
        ("host_anchors", host_anchors),
        ("gpu_audit", audit),
        ("gpu_workers", workers),
        ("gpu_capacity", capacity),
    ):
        if not isinstance(obj, dict):
            raise RuntimeError(f"{name}.json: top level must be an object")
        _finiteWalk(obj, name)
    candidate = host_anchors.get("candidate")
    digest = sha256File(out / "host_anchors.json")
    for stage in (audit, workers, capacity):
        if not candidate or stage.get("candidate") != candidate or stage.get("anchorRecord") != digest:
            raise RuntimeError("stage revision or Host anchor record mismatch")
    expected = [(m, dim, list(grid)) for m, dims in capacityGrids().items()
                for dim, grids in dims.items() for grid in grids]
    actual = [(row["model"], row["dim"], row["grid"]) for row in capacity.get("rows", [])]
    if actual != expected:
        raise RuntimeError("incomplete GPU capacity sweep")
    limited = set()
    for row in capacity["rows"]:
        series = (row["model"], row["dim"])
        if series in limited:
            if row["status"] != "skipped_after_limit":
                raise RuntimeError(f"{series}: expected skip after capacity limit")
        elif row["status"] == "capacity_limited_preflight":
            if not row["preflight"]["est_total_mib"] > row["budget_mib"]:
                raise RuntimeError(f"{series}: unjustified capacity limit")
            limited.add(series)
        elif row["status"] != "ok" or row.get("exit_code") != 0:
            raise RuntimeError(f"{series}: failed capacity probe")
    workers.pop("candidate")
    workers.pop("anchorRecord")
    validateWorkers(workers)
    problems = validateAudit(audit)
    problems += fvExpectationProblems(host_anchors.get("fv_host"), audit.get("fv_device"))
    if problems:
        raise RuntimeError("merge refused: " + "; ".join(problems))
    ctest = loadCtestEvidence(out)

    # Normalize M2 step_ms_median / mcells_per_s using test_m2_strong_scale.cxx
    # constants (kSteps = 40 in 2D, kVolumeSteps = 2 in 3D) without re-running.
    for cid, w in workers.get("m2", {}).items():
        if w.get("status") != "ok":
            continue
        nx, ny, nz = w["grid"]
        steps = 2 if nz > 1 else 40
        sec_med = w["sec_median"]
        step_ms = (sec_med / steps) * 1000.0
        cells = nx * ny * nz
        w["steps_per_sample"] = steps
        w["step_ms_median"] = step_ms
        w["mcells_per_s"] = (cells / 1e6) / (step_ms / 1000.0)

    p2_path = REPO_ROOT / "docs" / "p2_host_scaling.json"
    host_vs_gpu: list[dict[str, Any]] = []
    p2_rev = None
    p2_meta: dict[str, Any] = {}
    if p2_path.exists():
        p2 = readJson(p2_path)
        p2_meta = p2.get("meta") if isinstance(p2.get("meta"), dict) else {}
        p2_rev = p2_meta.get("revision") or p2_meta.get("gitCommit") or p2_meta.get("git_commit")
        m2_lookup = {**p2.get("m2", {}), **p2.get("m2Large", {})}
        for cid, w in workers.get("m2", {}).items():
            if w.get("status") != "ok" or cid not in m2_lookup:
                continue
            np1, best = bestHostRow(m2_lookup[cid].get("rows", []), "secPerStep")
            if not np1 or not best:
                continue
            dev_ms = w["step_ms_median"]
            np1_ms = np1["secPerStep"] * 1000.0
            best_ms = best["secPerStep"] * 1000.0
            h_e = np1.get("finalEnergy")
            if m2_lookup[cid]["grid"] != w["grid"] or m2_lookup[cid]["stepsPerWindow"] != w["steps_per_sample"]:
                raise RuntimeError(f"{cid}: incompatible Host and Device workloads")
            rel_e = max(abs(e - h_e) / max(abs(h_e), 1.0) for e in w["energy_samples"])
            if not rel_e <= 1e-12:
                raise RuntimeError(f"{cid}: M2 energy mismatch against Host anchor: {rel_e}")
            host_vs_gpu.append({
                "id": cid,
                "family": "phase_field_m2",
                "unit": "ms/step",
                "host_np1_ms": np1_ms,
                "host_best_ms": best_ms,
                "host_best_config": f"{best['placement']} np={best['np']}",
                "gpu_t400_ms": dev_ms,
                "speedup_vs_host_np1": np1_ms / dev_ms,
                "speedup_vs_host_best": best_ms / dev_ms,
                "rel_energy_diff": rel_e,
                "vram_peak_mib": w.get("vram_peak_mib"),
            })
        for cid, w in workers.get("fg", {}).items():
            if w.get("status") != "ok" or cid not in p2.get("fissionGas", {}):
                continue
            np1, best = bestHostRow(p2["fissionGas"][cid].get("rows", []), "secPerStep")
            if not np1 or not best or w.get("sec_per_step_median") is None:
                continue
            dev_ms = w["sec_per_step_median"] * 1000.0
            np1_ms = np1["secPerStep"] * 1000.0
            best_ms = best["secPerStep"] * 1000.0
            host_vs_gpu.append({
                "id": cid,
                "family": "fission_gas",
                "unit": "ms/step",
                "host_np1_ms": np1_ms,
                "host_best_ms": best_ms,
                "host_best_config": f"{best['placement']} np={best['np']}",
                "gpu_t400_ms": dev_ms,
                "speedup_vs_host_np1": np1_ms / dev_ms,
                "speedup_vs_host_best": best_ms / dev_ms,
                "max_field_err": w.get("max_field_err"),
                "rel_energy_diff": w.get("lyapunov_rel_err"),
                "vram_peak_mib": w.get("vram_peak_mib"),
            })
        for cid, w in workers.get("m4", {}).items():
            if w.get("status") != "ok" or cid not in p2.get("m4", {}):
                continue
            np1, best = bestHostRow(p2["m4"][cid].get("rows", []), "medianSec")
            if not np1 or not best:
                continue
            dev_ms = w["sec_median"] * 1000.0
            np1_ms = np1["medianSec"] * 1000.0
            best_ms = best["medianSec"] * 1000.0
            h_eff = np1.get("conductivity")
            rel_eff = max(abs(v - h_eff) / max(abs(h_eff), 1e-30) for v in w["effective_samples"])
            if not rel_eff <= 1e-9:
                raise RuntimeError(f"{cid}: conductivity mismatch against Host anchor: {rel_eff}")
            host_vs_gpu.append({
                "id": cid,
                "family": "thermal_m4",
                "unit": "ms/solve",
                "host_np1_ms": np1_ms,
                "host_best_ms": best_ms,
                "host_best_config": f"{best['placement']} np={best['np']}",
                "host_np1_iters": np1.get("iterations"),
                "host_best_iters": best.get("iterations"),
                "gpu_iters": w.get("iterations"),
                "gpu_t400_ms": dev_ms,
                "speedup_vs_host_np1": np1_ms / dev_ms,
                "speedup_vs_host_best": best_ms / dev_ms,
                "rel_effective_diff": rel_eff,
                "vram_peak_mib": w.get("vram_peak_mib"),
            })
        for cid, w in workers.get("m5", {}).items():
            if w.get("status") != "ok" or cid not in p2.get("m5", {}):
                continue
            np1, best = bestHostRow(p2["m5"][cid].get("rows", []), "medianSec")
            if not np1 or not best:
                continue
            dev_ms = w["sec_median"] * 1000.0
            np1_ms = np1["medianSec"] * 1000.0
            best_ms = best["medianSec"] * 1000.0
            host_vs_gpu.append({
                "id": cid,
                "family": "mechanics_m5",
                "unit": "ms/solve",
                "host_np1_ms": np1_ms,
                "host_best_ms": best_ms,
                "host_best_config": f"{best['placement']} np={best['np']}",
                "host_np1_iters": np1.get("iterations"),
                "gpu_iters": w.get("iterations"),
                "gpu_t400_ms": dev_ms,
                "speedup_vs_host_np1": np1_ms / dev_ms,
                "speedup_vs_host_best": best_ms / dev_ms,
                "max_rel_err": w.get("max_rel_err"),
                "vram_peak_mib": w.get("vram_peak_mib"),
            })

    # Three AC size probes are GPU-only; P2 scales AC at 256² only.
    gpu_only = {"ac_512x512", "ac_1024x1024", "ac_128x128x128"}
    expected_ids = {cid for family, ids in EXPECTED_WORKER_INVENTORY.items()
                    if family != "p4" for cid in ids} - gpu_only
    if not p2_rev or {row["id"] for row in host_vs_gpu} != expected_ids:
        raise RuntimeError("missing P2 revision or incomplete Host vs GPU comparison")
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    worst_errors = computeWorstErrors(audit, workers, host_vs_gpu, audit.get("fv_compare"))
    provenance = {
        **gitProvenance(),
        "benchmark_candidate": candidate,
        "recorder_sha256": sha256File(Path(__file__)),
        "generated_utc": generated_utc,
        "p2_host_reference": {
            "file": "docs/p2_host_scaling.json",
            "revision": p2_rev,
            "dirty": p2_meta.get("dirty"),
            "createdUtc": p2_meta.get("createdUtc"),
        },
        "stage_sha256": {name: sha256File(out / name) for name in REQUIRED_STAGE_FILES},
    }
    merged = sanitizeObj(
        {
            "schema_version": 2,
            "phase": "P3",
            "generated_utc": generated_utc,
            "device": audit["gpu_at_start"],
            "env_summary": {
                "cuda_release": next((l.strip() for l in env_audit.splitlines() if "Cuda compilation tools" in l), ""),
                "mpiexec_version": next((l.strip() for l in env_audit.splitlines() if "mpiexec (" in l), ""),
                "python_version": next((l.strip() for l in env_audit.splitlines() if l.startswith("Python ")), ""),
                "no_fftw_linked": "NO_FFTW_LINKED" in env_audit,
                "kokkos_rpath_override": "kokkos-4.7.04-42hosrl" in env_audit,
            },
            "vram_sampling": {
                "scope": "device_wide_shared",
                "process_attributed": False,
                "note": VRAM_SAMPLING_NOTE,
            },
            "validation": {
                "worker_inventory": "exact",
                "gpu_only_without_host_series": sorted(gpu_only),
                "launches_per_ok_worker": LAUNCHES_PER_WORKER,
                "audit_workload_count": len(EXPECTED_AUDIT_WORKLOAD_IDS),
                "fv_device_expectations": dict(FV_DEVICE_EXPECTATION),
                "python_probe": "ok",
                "finite_values_enforced": True,
            },
            "worst_errors": worst_errors,
            "ctest": ctest,
            "provenance": provenance,
            "audit": audit,
            "workers": workers,
            "capacity": capacity,
            "host_vs_gpu": host_vs_gpu,
            "p2_host_reference_revision": p2_rev,
        }
    )
    _finiteWalk(merged, "merged")
    writeJson(json_out, merged)
    print(f"Merged P3 JSON written to {json_out} ({len(host_vs_gpu)} Host-vs-GPU comparisons)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Staged P3 single-GPU qualification harness")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("host-anchors", "gpu-audit", "gpu-py-probe", "gpu-workers", "gpu-capacity", "merge"),
    )
    parser.add_argument("--out", default="out/qualification/p3-run1")
    parser.add_argument("--host-build", default="out/p03-host")
    parser.add_argument("--cuda-build", default="out/p03-cuda")
    parser.add_argument("--json-out", default="docs/p3_single_gpu.json")
    args = parser.parse_args()

    dispatch = {
        "host-anchors": stageHostAnchors,
        "gpu-audit": stageGpuAudit,
        "gpu-py-probe": stageGpuPyProbe,
        "gpu-workers": stageGpuWorkers,
        "gpu-capacity": stageGpuCapacity,
        "merge": stageMerge,
    }
    dispatch[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
