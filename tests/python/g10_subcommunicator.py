#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file g10_subcommunicator.py
\brief G10: a CUDA Python solver on an mpi4py split subcommunicator.

Run under `mpiexec -np 4`: the world splits into two two-rank colors. Each
color builds Host and CUDA solvers with `comm=sub`, so the FFT plan, gather,
output mosaic and checkpoint all use the subcommunicator. The check compares
each color's gathered global field byte-for-byte with the replicated input and
compares Host/CUDA trajectories on the subcommunicator's own ranks.
"""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

import alouette

NX, NY, NZ = 12, 10, 1
LX = LY = 2.0 * math.pi
DT = 0.01
STEPS = 3
TOL = 1e-10
ROOT = Path(__file__).resolve().parents[2]


def require(ok, what):
    if not ok:
        raise RuntimeError("G10 subcommunicator: " + what)


def main():
    work = Path(sys.argv[1])
    work.mkdir(parents=True, exist_ok=True)
    require(MPI.Is_initialized(), "mpi4py did not bring MPI up at import")
    require(not any(name.split(".")[0].lower() == "cupy" for name in sys.modules),
            "alouette imported CuPy")

    world_rank = MPI.COMM_WORLD.Get_rank()
    world_size = MPI.COMM_WORLD.Get_size()
    require(world_size == 4, "this check is launched with -np 4")
    color = world_rank // 2
    sub = MPI.COMM_WORLD.Split(color, world_rank)
    rank = sub.Get_rank()
    size = sub.Get_size()
    require(size == 2, "split color must contain two ranks")

    placement = alouette.configure_cuda(allow_shared=True)
    require(placement["ordinal"] >= 0, "no CUDA placement")
    alouette.init()

    i, j = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    u = (0.3 + 0.07 * np.sin(2 * math.pi * i / NX) *
         np.cos(2 * math.pi * j / NY)).reshape(NZ, NY, NX)

    model = alouette.Model("spinodal_ch")
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    host = alouette.Solver(grid, model, dt=DT, fft="r2c", comm=sub)
    device = alouette.Solver(grid, model, dt=DT, fft="r2c", device="cuda",
                              comm=sub)
    require(host.execution() == "host" and device.execution() == "cuda",
            "execution selection wrong on a subcommunicator")
    host.set_field(0, u)
    device.set_field(0, u)

    g_host = host.gather(0)
    g_dev = device.gather(0)
    if rank == 0:
        require(g_host.tobytes() == u.tobytes() and g_dev.tobytes() == u.tobytes(),
                "subcommunicator gather did not reproduce the global field")

    for _ in range(STEPS):
        host.step()
        device.step()
    h = host.snapshot(0)
    d = device.snapshot(0)
    err = float(np.max(np.abs(h - d) / np.maximum(1.0, np.abs(h))))
    require(np.isfinite(err) and err < TOL,
            "subcommunicator Host/CUDA error {0:.3e}".format(err))

    out_dir = work / ("color%d" % color)
    out = alouette.OutputSeries(str(out_dir), "g10sub", device)
    out.add("phi", 0)
    out.add_derived("tau", lambda a: (a.__setitem__(Ellipsis, 2.0 * a), True)[1])
    out.write(device.time())
    if rank == 0:
        subprocess.run([str(ROOT / "scripts" / "verify_vti.sh"), str(out_dir)],
                       check=True, timeout=60)

    ckpt = work / ("sub_%d.h5" % color)
    device.save_checkpoint(str(ckpt))
    loaded = alouette.Solver(grid, model, dt=DT, fft="r2c", comm=sub)
    loaded.load_checkpoint(str(ckpt))
    require(loaded.snapshot(0).tobytes() == device.snapshot(0).tobytes(),
            "subcommunicator checkpoint changed bytes")

    del loaded, out, device, host, model, grid, sub
    alouette.finalize()
    if world_rank == 0:
        print("PASS gpu.python_cuda_subcomm_np4: two 2-rank split communicators "
              "ran Host/CUDA solvers, byte-exact gather, staged pvti output and "
              "checkpoint; worst Host/CUDA scaled error={0:.3e}".format(err))


if __name__ == "__main__":
    main()
