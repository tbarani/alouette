#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
r"""
\file g10_cuda_binding.py
\brief G10: the Python binding's explicit CUDA surface.

Pins, in one SPMD script: capability queries before init, explicit
configureCuda() placement, Host remaining the default with its zero-copy
view, CUDA refusing field() live views, owned snapshot() copies, byte-exact
setField/gather and setFieldLocal round trips, one-rank invalid input
refusals, short Host/CUDA stabilized and ABM trajectory agreement, staged
OutputSeries frames, checkpoint transfer across executions, and a CUDA CLI
checkpoint reloaded through the Python boundary. All collectives are called
on every rank.
"""

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

import alouette

NX, NY, NZ = 16, 12, 1
LX = LY = 2.0 * math.pi
DT = 0.01
STEPS = 5
TOL = 1e-10
ROOT = Path(__file__).resolve().parents[2]


def require(ok, what):
    if not ok:
        raise RuntimeError("G10: " + what)


def u0():
    i, j = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    return (0.3 + 0.08 * np.sin(2 * math.pi * i / NX) *
            np.cos(2 * math.pi * j / NY)).reshape(NZ, NY, NX)


def sameBytes(a, b):
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def compareHostCuda(host, device, label):
    require(host.time() == device.time(), label + ": clocks differ")
    for a in range(host.nFields()):
        h = host.snapshot(a)
        d = device.snapshot(a)
        require(h.shape == d.shape and h.dtype == d.dtype and d.flags["C_CONTIGUOUS"],
                label + ": snapshot shape/strides wrong")
        err = float(np.max(np.abs(h - d) / np.maximum(1.0, np.abs(h))))
        require(np.isfinite(err) and err < TOL,
                "{0}: field {1} error {2:.3e} >= {3:g}".format(label, a, err, TOL))
    fh, fd = host.lyapunov(), device.lyapunov()
    rel = abs(fh - fd) / max(1.0, abs(fh))
    require(rel < TOL, "{0}: lyapunov rel {1:.3e}".format(label, rel))
    return max(rel, 0.0)


def runFft(cli, work, fft):
    rank, size = alouette.rank(), alouette.size()
    model = alouette.Model("spinodal_ch")
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    host = alouette.Solver(grid, model, dt=DT, fft=fft)
    device = alouette.Solver(grid, model, dt=DT, fft=fft, device="cuda")
    require(host.execution() == "host", "Host is not the default execution")
    require(device.execution() == "device", "device='cuda' was not selected")
    require(host.workloadReport()["execution"] == "host" and
            device.workloadReport()["execution"] == "device",
            "workload report execution provenance wrong")
    host_manifest = host.runManifest()
    device_manifest = device.runManifest()
    require(host_manifest["runtime"]["execution"] == "host" and
            host_manifest["runtime"]["field_residency"] == "host" and
            device_manifest["runtime"]["execution"] == "device" and
            device_manifest["runtime"]["field_residency"] == "device",
            "manifest execution/field_residency provenance wrong")

    # Host keeps the live zero-copy view, with a write-through negative control.
    u = u0()
    host.setField(0, u)
    host_probe = host.snapshot(0)
    view = host.field(0)
    require(view.shape == host_probe.shape and view.flags["C_CONTIGUOUS"],
            "Host field view shape/strides changed: view {0}, slab {1}".format(
                view.shape, host_probe.shape))
    before = float(view[0, 0, 0])
    view[0, 0, 0] = before + 0.25
    require(float(host.snapshot(0)[0, 0, 0]) == before + 0.25,
            "Host zero-copy view does not write through")
    view[0, 0, 0] = before

    # CUDA has no live view; snapshot/gather/setField are the explicit copies.
    device.setField(0, u)
    try:
        device.field(0)
        raise RuntimeError("G10: CUDA field() live view was not refused")
    except RuntimeError as exc:
        require("snapshot" in str(exc), "CUDA field() refusal does not name snapshot(): " + str(exc))
    g0 = device.gather(0)
    snap = device.snapshot(0)
    require(snap.flags["C_CONTIGUOUS"] and snap.dtype == np.float64,
            "CUDA snapshot is not an owned C-contiguous float64 array")
    if rank == 0:
        require(sameBytes(g0, u), "CUDA setField -> gather is not byte-exact")
    # Ownership: mutating the snapshot must not touch solver state.
    snap[0, 0, 0] += 1.0
    require(float(device.snapshot(0)[0, 0, 0]) == float(u[0, 0, 0]),
            "CUDA snapshot is not independent of the solver")
    device.setFieldLocal(0, device.snapshot(0))
    g1 = device.gather(0)
    if rank == 0:
        require(sameBytes(g1, u), "CUDA setFieldLocal -> gather is not byte-exact")
    try:
        device.gather(device.nFields())
        raise RuntimeError("G10: bad gather index was not refused")
    except RuntimeError as exc:
        require("out of range" in str(exc) or "rank" in str(exc),
                "gather refusal lacks index/rank context: " + str(exc))

    # One rank passes a bad shape; every rank must get the coordinated refusal.
    bad = u if rank != size - 1 else u[:, :-1, :]
    try:
        device.setField(0, bad)
        raise RuntimeError("G10: one-rank bad setField shape was not refused")
    except ValueError as exc:
        require("rank" in str(exc) and "shape" in str(exc),
                "coordinated setField refusal lacks rank/shape context: " + str(exc))
    device.setField(0, u)

    for _ in range(STEPS):
        host.step()
        device.step()
    err = compareHostCuda(host, device, "stabilized " + fft)

    abm_host = alouette.Solver(grid, model, dt=DT, scheme="abm", fft=fft)
    abm_dev = alouette.Solver(grid, model, dt=DT, scheme="abm", fft=fft,
                               device="cuda")
    abm_host.setField(0, u)
    abm_dev.setField(0, u)
    for _ in range(3):
        abm_host.step()
        abm_dev.step()
    abm_err = compareHostCuda(abm_host, abm_dev, "ABM " + fft)

    # A Python provider that raises during output must refuse the write
    # uniformly, not strand peers in the writer's collective halo exchange.
    bad_dir = work / ("bad_" + fft)
    bad_out = alouette.OutputSeries(str(bad_dir), "g10bad", device)
    bad_out.add("phi", 0)
    def boom(a):
        raise ValueError("G10 transfer-exception probe")
    bad_out.addDerived("boom", boom)
    try:
        bad_out.write(device.time())
        raise RuntimeError("G10: raising output provider did not refuse the write")
    except RuntimeError as exc:
        require("G10 transfer-exception probe" in str(exc),
                "output provider exception was not coordinated: " + str(exc))
    del bad_out

    out_dir = work / ("out_" + fft)
    out = alouette.OutputSeries(str(out_dir), "g10", device)
    out.add("phi", 0)
    out.addDerived("tau", lambda a: (a.__setitem__(Ellipsis, 3.0 * a), True)[1])
    out.write(device.time())
    require(out.frameCount() == 1, "OutputSeries did not write one frame")
    if rank == 0:
        subprocess.run([str(ROOT / "scripts" / "verify_vti.sh"), str(out_dir)],
                       check=True, timeout=60)

    ckpt = work / ("checkpoint_" + fft + ".h5")
    device.saveCheckpoint(str(ckpt))
    loaded_host = alouette.Solver(grid, model, dt=DT, fft=fft)
    loaded_cuda = alouette.Solver(grid, model, dt=DT, fft=fft, device="cuda")
    loaded_host.loadCheckpoint(str(ckpt))
    loaded_cuda.loadCheckpoint(str(ckpt))
    require(sameBytes(loaded_host.snapshot(0), loaded_cuda.snapshot(0)),
            "checkpoint transfer across executions changed bytes")

    for obj in (loaded_cuda, loaded_host, abm_dev, abm_host, out, device, host,
                model, grid):
        del obj
    return max(err, abm_err)


def runCliMirror(cli, work):
    """Run the CUDA CLI once, then reload its checkpoint through Python."""
    rank = alouette.rank()
    if alouette.size() > 1:
        # Launching a second singleton MPI/CUDA process from inside an mpirun
        # job inherits the launcher's PMI environment and is not the CLI's
        # supported launch mode; the serial G10 entry covers the CLI mirror.
        if rank == 0:
            print("SKIP gpu.python_cuda_binding CLI mirror at np>1 (serial entry covers it)")
        return
    cli_dir = work / "cli"
    ckpt = work / "cli.h5"
    if rank == 0:
        shutil.rmtree(cli_dir, ignore_errors=True)
        ckpt.unlink(missing_ok=True)
        subprocess.run(
            [cli, "phase_field_run", "--model", "free_energies/spinodal_ch.json",
             "--steps", "2", "--dt", str(DT), "--seed", "0",
             "--out", str(cli_dir), "--checkpoint", str(ckpt),
             "--execution", "cuda", "--cuda-share-device"],
            check=True, timeout=120, cwd=str(ROOT),
            env={**os.environ, "OMP_NUM_THREADS": "1"})
    # Every rank waits for the rank-0-only CLI artifact through the filesystem.
    import time
    for _ in range(1200):
        if ckpt.exists():
            break
        time.sleep(0.1)
    require(ckpt.exists(), "CUDA CLI checkpoint was not written")
    model = alouette.Model("spinodal_ch")
    grid = alouette.Grid(nx=64, ny=64, lx=2 * math.pi, ly=2 * math.pi)
    host = alouette.Solver(grid, model, dt=DT)
    device = alouette.Solver(grid, model, dt=DT, device="cuda")
    host.loadCheckpoint(str(ckpt))
    device.loadCheckpoint(str(ckpt))
    require(sameBytes(host.snapshot(0), device.snapshot(0)),
            "CLI CUDA checkpoint did not cross the Python boundary byte-exactly")
    del device, host, model, grid


def main():
    cli, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    # G10 explicitly forbids an implicit CuPy dependency: the binding must work
    # with numpy only, so no cupy module may have been imported by alouette.
    require(not any(name.split(".")[0].lower() == "cupy" for name in sys.modules),
            "alouette imported CuPy; the Python CUDA surface must not depend on it")

    # mpi4py brings MPI up at import (without installing the Kokkos backend);
    # configureCuda must run before alouette.init() so Kokkos adopts the
    # selected device.
    require(MPI.Is_initialized(), "mpi4py did not bring MPI up at import")
    caps = alouette.cuda_capabilities()
    require(alouette.cuda_available(), "CUDA capability query says unavailable")
    require(caps["compiled"] and caps["deviceCount"] >= 1 and not caps["configured"],
            "pre-init CUDA capability report is wrong: {0}".format(caps))
    placement = alouette.configureCuda(allow_shared=True)
    require(placement["ordinal"] >= 0, "configureCuda returned no ordinal")
    alouette.init()
    caps = alouette.cuda_capabilities()
    require(caps["configured"] and caps["placement"]["ordinal"] == placement["ordinal"],
            "post-configure CUDA capability report disagrees with placement")

    worst = max(runFft(cli, work, fft) for fft in ("r2c", "c2c"))
    runCliMirror(cli, work)

    # Strict finalize still refuses while a solver is alive, then succeeds.
    model = alouette.Model("spinodal_ch")
    grid = alouette.Grid(nx=8, ny=8, lx=LX, ly=LY)
    live = alouette.Solver(grid, model, dt=DT, device="cuda")
    try:
        alouette.finalize()
        raise RuntimeError("G10: finalize() did not refuse with a live CUDA solver")
    except RuntimeError as exc:
        require("live" in str(exc), "finalize refusal does not name live objects: " + str(exc))
    rank = alouette.rank()
    del live, model, grid
    alouette.finalize()
    if rank == 0:
        print("PASS gpu.python_cuda_binding: capabilities, placement, Host default, "
              "CUDA owned snapshots/setters/gather, refusals, staged output, "
              "checkpoint and CLI mirror; worst Host/CUDA scaled error={0:.3e}".format(worst))


if __name__ == "__main__":
    main()
