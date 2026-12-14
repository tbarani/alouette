#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file boundary_pore_cuda.py
# \brief Exercise Example 18 preparation, trajectory, VTK and CUDA checkpoint interoperability.
# \author Tommaso Barani

import csv
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import alouette
import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def compare_fields(root):
    """Load actual example checkpoints via both backends; compare accepted history too."""
    from boundary_pore import controls, model_params, same

    alouette.init()
    grid = alouette.BoundaryGrid(40, 240, 1e-4, 6e-4)
    model = alouette.PoreMigration(model_params())

    def read(name, device, transport="staged"):
        solver = alouette.BoundaryPoreSolver(grid, model, controls(),
                                             device=device, transport=transport)
        solver.load_checkpoint(str(root / name / "checkpoint.h5"))
        state = solver.snapshot_local()
        for field in ("phi", "T", "psi", "rho"):
            np.testing.assert_array_equal(state[field], solver.field(field))
            np.testing.assert_array_equal(state[field], solver.gather(field))
        return state

    host = read("host", "host")
    cuda = read("cuda", "cuda", transport="staged")
    same(cuda, read("cuda", "cuda", transport="aware"))
    try:
        alouette.BoundaryPoreSolver(grid, model, controls(), device="cuda", transport="bogus")
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("BoundaryPoreSolver accepted invalid transport='bogus'")
    same(cuda, read("cuda_restart", "cuda"))
    cuda_read_on_host = read("cuda", "host")
    host_read_on_cuda = read("host", "cuda")
    for name in cuda:
        error = float(np.max(np.abs(np.asarray(cuda[name]) - np.asarray(host[name]))))
        print(f"Example 18 full-field delta {name}: {error:.3g}", flush=True)
        np.testing.assert_allclose(cuda[name], host[name], rtol=3e-11, atol=2e-13)
        readback = cuda_read_on_host[name]
        np.testing.assert_allclose(readback, cuda[name], rtol=3e-11, atol=2e-13)
        np.testing.assert_allclose(host_read_on_cuda[name], host[name], rtol=3e-11, atol=2e-13)
        if name != "rho":
            np.testing.assert_array_equal(readback, cuda[name])
            np.testing.assert_array_equal(host_read_on_cuda[name], host[name])
    if (root / "cuda_mpi").exists():
        mpi = read("cuda_mpi", "cuda")
        for name in cuda:
            np.testing.assert_allclose(mpi[name], cuda[name], rtol=3e-11, atol=2e-13)
    del model, grid
    gc.collect()
    alouette.finalize()


def driver(mpirun):
    example = ROOT / "examples/18_boundary_pore/boundary_pore.py"
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_PROC_BIND="false")
    with tempfile.TemporaryDirectory(prefix="bc_cuda_") as tmp:
        root = Path(tmp)

        def run(name, device, steps, *args, np_=1):
            cmd = [sys.executable, str(example), "--device", device, "--steps", str(steps),
                   "--out", str(root / name), *args]
            if np_ > 1:
                cmd = [mpirun, "-np", str(np_), *cmd, "--cuda-allow-shared"]
            subprocess.run(cmd, env=env, check=True, timeout=60)

        run("host", "host", 5)
        run("cuda", "cuda", 5)
        run("cuda_prefix", "cuda", 2)
        run("cuda_restart", "cuda", 3, "--restart", str(root / "cuda_prefix/checkpoint.h5"))
        run("cuda_mpi", "cuda", 5, np_=2)

        def diagnostics(name):
            manifest = json.loads((root / name / "run_manifest.json").read_text())
            assert manifest["device"] == ("host" if name == "host" else "cuda")
            with (root / name / "diagnostics.csv").open() as stream:
                return list(csv.DictReader(stream))

        host, cuda, shared = [diagnostics(name) for name in ("host", "cuda", "cuda_mpi")]
        for reference, a, b in zip(host, cuda, shared, strict=True):
            for row in (a, b):
                for col in ("time", "centroid_x", "centroid_y", "pore_area",
                            "pore_weight", "displacement_y", "latent_heat"):
                    np.testing.assert_allclose(float(row[col]), float(reference[col]),
                                               rtol=3e-8, atol=2e-14, err_msg=col)
                assert abs(float(row["heat_balance"])) < 1e-9
                assert abs(float(row["potential_budget"])) < 1e-18
        assert float(cuda[-1]["displacement_y"]) < -1e-11
        for name in ("cuda", "cuda_mpi"):
            subprocess.run([str(ROOT / "scripts/verify_vti.sh"), str(root / name)],
                           env=env, check=True, timeout=60)
        compare_fields(root)
        mpi_aware_probe = (
            "from mpi4py import MPI\n"
            "import gc, sys, alouette, numpy as np\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from boundary_pore import controls, model_params\n"
            "alouette.configure_cuda(allow_shared=True)\n"
            "alouette.init()\n"
            "grid = alouette.BoundaryGrid(16, 24, 1e-4, 1.5e-4)\n"
            "model = alouette.PoreMigration(model_params())\n"
            "staged = alouette.BoundaryPoreSolver(grid, model, controls(), device='cuda', transport='staged')\n"
            "ny, nx = grid.local_ny, grid.nx\n"
            "phi = np.ones((1, ny, nx), dtype=np.float64)\n"
            "T = np.full((1, ny, nx), 2000.0, dtype=np.float64)\n"
            "psi = model.psi_eq(T)\n"
            "staged.set_initial_state_local(phi, T, psi)\n"
            "staged.step()\n"
            "try:\n"
            "    aware = alouette.BoundaryPoreSolver(grid, model, controls(), device='cuda', transport='aware')\n"
            "except (ValueError, RuntimeError) as exc:\n"
            "    assert 'GPU-aware MPI' in str(exc), str(exc)\n"
            "else:\n"
            "    aware.set_initial_state_local(phi, T, psi)\n"
            "    aware.step()\n"
            "    for field_name in ('phi', 'T', 'psi', 'rho'):\n"
            "        np.testing.assert_allclose(aware.field(field_name), staged.field(field_name), rtol=1e-13, atol=1e-15)\n"
            "    del aware\n"
            "del staged, model, grid\n"
            "gc.collect()\n"
            "alouette.finalize()\n"
        )
        subprocess.run([mpirun, "-np", "2", sys.executable, "-c", mpi_aware_probe,
                        str(Path(__file__).resolve().parent)],
                       env=env, check=True, timeout=60)


if __name__ == "__main__":
    driver(sys.argv[1])
