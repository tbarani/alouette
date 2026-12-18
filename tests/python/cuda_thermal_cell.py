#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file cuda_thermal_cell.py
\brief G11 Python surface: CUDA `alouette.ThermalCell` versus Host.

Runs a voxel-aligned laminate through the bound cell on both execution
devices, perturbs the iterate through the CUDA-safe snapshot/setter pair,
solves both unit loads, and compares lambda* with Host and the analytic
series/parallel limits. At np=2 this is the shared-GV100 correctness mode:
it proves the binding's slab slicing and CUDA plan together, not scaling.
"""
import math
import sys

import numpy as np
from mpi4py import MPI

import alouette

NX = NY = 32
NZ = 1
LAM1 = 1.0
LAM2 = 100.0
MAX_ITER = 2000
ETA_TOL = 1e-10
REL_TOL = 1e-9


def require(ok, what):
    if not ok:
        raise RuntimeError("cuda_thermal_cell: " + what)


def main():
    # mpi4py owns MPI; configure_cuda must precede alouette.init(), which
    # then leaves the foreign MPI alone (the G10 embedding rule).
    placement = alouette.configure_cuda(allow_shared=True)
    require(placement["ordinal"] >= 0, "no CUDA placement")
    alouette.init()
    rank = alouette.rank()
    size = alouette.size()
    require(size in (1, 2), "this check is launched at np=1 or np=2")

    lam = np.where(np.arange(NX)[None, :] < NX // 2, LAM1, LAM2)
    lam = np.ascontiguousarray(np.broadcast_to(lam, (NY, NX))[None, :, :])
    grid = alouette.Grid(nx=NX, ny=NY, nz=NZ, lx=float(NX), ly=float(NY))

    try:
        alouette.ThermalCell(grid, lam, device="gpu")
        raise AssertionError("device='gpu' was accepted")
    except ValueError as exc:
        require("unknown device" in str(exc), "bad device refusal message")

    host = alouette.ThermalCell(grid, lam, device="host")
    device = alouette.ThermalCell(grid, lam, device="cuda")
    require(host.execution() == "host" and device.execution() == "cuda",
            "execution selection wrong")

    try:
        device.gradient(0)
        raise AssertionError("a live view was exposed on a CUDA cell")
    except RuntimeError as exc:
        require("gradient_snapshot" in str(exc), "CUDA gradient refusal message")

    y0 = rank * (NY // size)
    i = np.arange(NX)
    j = np.arange(NY // size) + y0
    noise = (0.3 * np.sin(2.0 * math.pi * i / NX)[None, None, :]
             * np.cos(2.0 * math.pi * j / NY)[None, :, None])
    noise = np.ascontiguousarray(np.broadcast_to(noise, (NZ, NY // size, NX)))

    worst = 0.0
    for axis in (0, 1):
        for cell in (host, device):
            cell.set_applied_gradient(axis)
            for component in (0, 1):
                base = np.full((NZ, NY // size, NX),
                               1.0 if component == axis else 0.0)
                expected = base + noise
                current = cell.gradient_snapshot(component)
                require(np.array_equal(current, base),
                        "load reset did not restore eps = E")
                cell.set_gradient(component, expected)
                require(np.array_equal(cell.gradient_snapshot(component),
                                       expected),
                        "set_gradient did not publish the noisy iterate")
            try:
                cell.set_gradient(0, np.zeros((NZ, NY // size, NX // 2)))
                raise AssertionError("a wrong local shape was accepted")
            except ValueError as exc:
                require("expected local shape" in str(exc),
                        "shape refusal message")
            require(cell.solve(max_iter=MAX_ITER, eta_tol=ETA_TOL),
                    "solve did not converge from the noisy iterate")
        got_host = float(host.effective(axis, axis))
        got_device = float(device.effective(axis, axis))
        reference = (2.0 * LAM1 * LAM2 / (LAM1 + LAM2) if axis == 0
                     else 0.5 * (LAM1 + LAM2))
        scale = max(1.0, abs(reference))
        err_host = abs(got_host - reference) / scale
        err_device = abs(got_device - reference) / scale
        cross = abs(got_host - got_device) / scale
        worst = max(worst, err_host, err_device, cross)
        require(err_host < REL_TOL and err_device < REL_TOL,
                f"lambda* axis {axis} off the laminate limit")
        require(cross < REL_TOL, f"Host/CUDA lambda* axis {axis} disagree")

    del host, device, cell, grid
    alouette.finalize()
    if rank == 0:
        print(f"PASS gpu.homogenization_thermal_python np={size}: "
              f"worst Host/CUDA/analytic scaled error={worst:.3e}")


if __name__ == "__main__":
    sys.exit(main())
