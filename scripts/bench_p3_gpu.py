#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
"""Staged P3 single-GPU (T400) qualification harness.

Run Host and CUDA stages in separate shells so Spack MPI environments never mix:
  1. Host shell:  python3 scripts/bench_p3_gpu.py --stage host-anchors --out out/qualification/p3-run1
  2. CUDA shell:  python3 scripts/bench_p3_gpu.py --stage gpu-audit    --out out/qualification/p3-run1
  3. CUDA shell:  python3 scripts/bench_p3_gpu.py --stage gpu-workers  --out out/qualification/p3-run1
  4. CUDA shell:  python3 scripts/bench_p3_gpu.py --stage gpu-capacity --out out/qualification/p3-run1
  5. Any shell:   python3 scripts/bench_p3_gpu.py --stage merge        --out out/qualification/p3-run1 --json-out docs/p3_single_gpu.json
"""

from __future__ import annotations

import argparse
import base64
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def readJson(path: Path) -> Any:
    """Read JSON from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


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


def runFvCases(cli: Path, out_root: Path, execution: str) -> dict[str, Any]:
    """Run FV-01 and FV-02 JSON configs with the given CLI and execution mode."""
    cfg_dir = out_root / "fv_configs"
    dest_root = out_root / f"fv_{execution}"
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for case in ("fv01_linear", "fv01_hetero", "fv02_direct", "fv02_eqsys"):
        spec_text = (cfg_dir / f"{case}.json").read_text(encoding="utf-8")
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


def stageGpuAudit(args: argparse.Namespace) -> None:
    """CUDA-only stage: parity/transfer audit, Python probe, lifecycle check, FV-01/FV-02."""
    out = Path(args.out).resolve()
    cuda_build = Path(args.cuda_build).resolve()
    audit_bin = cuda_build / "tests" / "bench_p3_gpu_audit"
    anchor_dir = out / "anchors_audit"
    scratch_dir = out / "audit_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    verify_runs = []
    for run_idx in range(3):
        res, vram = runCmd(
            [str(audit_bin), "--verify-device", str(anchor_dir), str(scratch_dir)],
            sample_vram=True,
        )
        rows = parseJsonLines(res.stdout)
        verify_runs.append({"run": run_idx, "vram": vram, "rows": rows})

    # Aggregate 3 launches per workload id.
    by_id: dict[str, list[dict[str, Any]]] = {}
    for run in verify_runs:
        for row in run["rows"]:
            by_id.setdefault(row["id"], []).append(row)
    summary_rows = []
    for wid, samples in by_id.items():
        first = samples[0]
        if first["type"] == "pf_audit":
            step_ms_samples = [s["step_ms"] for s in samples]
            summary_rows.append(
                {
                    **first,
                    "step_ms_samples": step_ms_samples,
                    "step_ms_median": statistics.median(step_ms_samples),
                    "step_ms_min": min(step_ms_samples),
                    "step_ms_max": max(step_ms_samples),
                    "mcells_per_s_median": statistics.median([s["mcells_per_s"] for s in samples]),
                }
            )
        else:
            solve_ms_samples = [s["phases"]["warmed_solve"]["ms"] for s in samples]
            summary_rows.append(
                {
                    **first,
                    "warmed_solve_ms_samples": solve_ms_samples,
                    "warmed_solve_ms_median": statistics.median(solve_ms_samples),
                    "warmed_solve_ms_min": min(solve_ms_samples),
                    "warmed_solve_ms_max": max(solve_ms_samples),
                }
            )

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
            max_abs = max(abs(a - b) for a, b in zip(hv, dv))
            scale = max(max(abs(a) for a in hv), 1.0)
            comp["linf_abs"] = max_abs
            comp["linf_rel"] = max_abs / scale
            comp["host_metrics"] = h.get("final_metrics", {}).get("heat")
            comp["device_metrics"] = d.get("final_metrics", {}).get("heat")
        fv_compare[case] = comp

    writeJson(
        out / "gpu_audit.json",
        {
            "gpu_at_start": lc_before,
            "verify_summary": summary_rows,
            "verify_vram_runs": [r["vram"] for r in verify_runs],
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
                "grid": [nx, ny, nz],
                "steps_per_sample": steps,
                "preflight": est,
                "sec_samples": secs,
                "sec_median": statistics.median(secs),
                "step_ms_median": step_ms,
                "mcells_per_s": (cells / 1e6) / (step_ms / 1000.0),
                "energy": launches[0]["energy"],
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
        max_field_err = None
        lyapunov_rel_err = None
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
                            max_field_err = float(v)
                        elif k == "lyapunov_rel_err":
                            lyapunov_rel_err = float(v)
        results["fg"][cid] = {
            "status": "ok",
            "grid": [nx, ny, nz],
            "mem": parsed_mem,
            "sec_per_step_samples": parsed_secs,
            "sec_per_step_median": statistics.median(parsed_secs) if parsed_secs else None,
            "max_field_err": max_field_err,
            "lyapunov_rel_err": lyapunov_rel_err,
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
            "grid": [nx, ny, nz],
            "sec_samples": all_secs,
            "sec_median": statistics.median(all_secs),
            "iterations": last["iterations"],
            "residual": last["residual"],
            "effective": last["effective"],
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
            "grid": [nx, ny, nz],
            "fft_kind": kind,
            "sec_samples": all_secs,
            "sec_median": statistics.median(all_secs),
            "iterations": last["iterations"],
            "residual": last["residual"],
            "c_normal": last["c_normal"],
            "max_rel_err": last["max_rel_err"],
            "max_shear_abs": last["max_shear_abs"],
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
            "exit_code": res.returncode,
            "vram": vram,
            "lines": len(res.stdout.splitlines()),
            "tail": sanitizeText(res.stdout.strip()[-800:]),
            "stderr_tail": sanitizeText(res.stderr.strip()[-400:]),
        }

    writeJson(out / "gpu_workers.json", results)
    print("GPU workers complete.")


def stageGpuCapacity(args: argparse.Namespace) -> None:
    """CUDA-only stage: map actual T400 capacity limits cleanly per model."""
    out = Path(args.out).resolve()
    cuda_build = Path(args.cuda_build).resolve()
    audit_bin = cuda_build / "tests" / "bench_p3_gpu_audit"

    progressions = {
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

    rows = []
    for model_key, dims in progressions.items():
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


def stageMerge(args: argparse.Namespace) -> None:
    """Merge raw P3 JSONs and P2 Host references into a path-free tracked JSON."""
    out = Path(args.out).resolve()
    json_out = Path(args.json_out).resolve()

    env_audit = (out / "env_audit.txt").read_text(encoding="utf-8") if (out / "env_audit.txt").exists() else ""
    audit = readJson(out / "gpu_audit.json")
    workers = readJson(out / "gpu_workers.json")
    capacity = readJson(out / "gpu_capacity.json")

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

    # Normalize FG parsed lines from already-saved stdout_sample when needed.
    for cid, w in workers.get("fg", {}).items():
        if w.get("status") != "ok":
            continue
        if w.get("sec_per_step_median") is None and "stdout_sample" in w:
            for line in w["stdout_sample"].splitlines():
                if line.startswith("SECONDS_PER_STEP "):
                    parts = line.split()
                    if len(parts) >= 3:
                        w["sec_per_step_median"] = float(parts[2])
                elif line.startswith("DEVICE_VS_HOST "):
                    for tok in line.split()[1:]:
                        k, v = tok.split("=")
                        if k == "max_field_err":
                            w["max_field_err"] = float(v)
                        elif k == "lyapunov_rel_err":
                            w["lyapunov_rel_err"] = float(v)

    p2_path = REPO_ROOT / "docs" / "p2_host_scaling.json"
    host_vs_gpu: list[dict[str, Any]] = []
    p2_rev = None
    if p2_path.exists():
        p2 = readJson(p2_path)
        p2_rev = p2.get("meta", {}).get("gitCommit") or p2.get("meta", {}).get("git_commit")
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
            d_e = w.get("energy")
            rel_e = abs(d_e - h_e) / max(abs(h_e), 1e-30) if (h_e is not None and d_e is not None) else None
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
            d_eff = w.get("effective")
            rel_eff = abs(d_eff - h_eff) / max(abs(h_eff), 1e-30) if (h_eff is not None and d_eff is not None) else None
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

    merged = sanitizeObj(
        {
            "schema_version": 1,
            "phase": "P3",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "device": audit["gpu_at_start"],
            "env_summary": {
                "cuda_release": next((l.strip() for l in env_audit.splitlines() if "Cuda compilation tools" in l), ""),
                "mpiexec_version": next((l.strip() for l in env_audit.splitlines() if "mpiexec (" in l), ""),
                "python_version": next((l.strip() for l in env_audit.splitlines() if l.startswith("Python ")), ""),
                "no_fftw_linked": "NO_FFTW_LINKED" in env_audit,
                "kokkos_rpath_override": "kokkos-4.7.04-42hosrl" in env_audit,
            },
            "audit": audit,
            "workers": workers,
            "capacity": capacity,
            "host_vs_gpu": host_vs_gpu,
            "p2_host_reference_revision": p2_rev,
        }
    )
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
