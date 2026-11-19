#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file boundary_pore.py
# \brief Example 18: native Python driver of the mixed-boundary joint pore solver.
# \author Tommaso Barani

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import alouette

LX, LY = 100e-6, 600e-6
TEMPERATURE, GRADIENT = 2000.0, 1e5


def arguments():
    parser = argparse.ArgumentParser(description=(
        "Cartesian 25 um-diameter pore near the cold edge; native C++ numerics. "
        "Default is a coarse plumbing smoke, NOT a resolved migration run."))
    parser.add_argument("step_override", nargs="?", type=int,
                        help="small step override for the example smoke harness")
    parser.add_argument("--preset", choices=("smoke", "long"), default="smoke")
    parser.add_argument("--device", choices=("host", "cuda"), default="host")
    parser.add_argument("--cuda-allow-shared", action="store_true",
                        help="allow multiple MPI ranks on one GPU, for correctness tests")
    parser.add_argument("--steps", type=int, help="additional steps, also on restart")
    parser.add_argument("--nx", type=int)
    parser.add_argument("--ny", type=int)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--diameter", type=float, default=25e-6, help="metres, NOT radius")
    parser.add_argument("--epsilon", type=float, default=1e-6, help="metres")
    parser.add_argument("--center-x-frac", type=float, default=0.5)
    parser.add_argument("--center-y-frac", type=float, default=5 / 6)
    parser.add_argument("--rhos-tilde", type=float, default=5e-6)
    parser.add_argument("--snapshot-every", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--out", type=Path, default=Path("out_boundary_pore_python"),
                        help="NEW directory; existing paths are refused")
    parser.add_argument("--restart", type=Path,
                        help="native C++ or Python checkpoint; use matching preset/controls")
    args = parser.parse_args()
    if args.steps is not None and args.step_override is not None:
        parser.error("use either positional steps or --steps, not both")
    if args.cuda_allow_shared and args.device != "cuda":
        parser.error("--cuda-allow-shared requires --device cuda")
    long = args.preset == "long"
    defaults = dict(nx=400 if long else 40, ny=2400 if long else 240,
                    dt=1e-8 if long else 1e-10,
                    snapshot_every=250 if long else 1,
                    checkpoint_every=1000 if long else 0)
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.steps is None:
        args.steps = args.step_override if args.step_override is not None else (10000 if long else 5)
    if min(args.nx, args.ny) < 1 or args.steps < 0:
        parser.error("positive grid counts and non-negative steps required")
    if min(args.snapshot_every, args.checkpoint_every) < 0:
        parser.error("output intervals must be non-negative")
    for key in ("dt", "diameter", "epsilon", "rhos_tilde"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"{key} must be positive and finite")
    radius = args.diameter / 2
    for fraction, length in ((args.center_x_frac, LX), (args.center_y_frac, LY)):
        if not math.isfinite(fraction) or not 0 < fraction < 1:
            parser.error("this full-pore example requires centres strictly inside the box")
        if radius >= length * min(fraction, 1 - fraction):
            parser.error("pore must fit between the walls and reservoirs")
    return args


def root_io(solver, operation):
    """Coordinate a root-only filesystem operation before peers continue."""
    why = ""
    if alouette.rank() == 0:
        try:
            operation()
        except Exception as error:
            why = str(error)
    solver.check_collective(not why, why)


def run(args):
    # 1. model -- script-density demonstration, NOT the source-default fixture.
    params = alouette.PoreMigration.sloth_parameters()
    params.rhos_tilde = args.rhos_tilde
    params.thickness = args.epsilon
    base = alouette.PoreMigration(params)
    params.mobility = (params.diffusivity_vapor / 1.5 / (params.thickness * params.thickness)
                       / base.a_vap(params.temp_ref) / params.rhos / params.rhos_tilde)
    model = alouette.PoreMigration(params)

    # 2. grid -- real cell centres and this rank's actual non-wrapping y slab.
    grid = alouette.BoundaryGrid(args.nx, args.ny, LX, LY)

    # 3. solver -- leave the API's legacy default alone; explicitly select joint.
    controls = alouette.BoundaryPoreStepParams()
    controls.scheme = alouette.BoundaryPoreScheme.JointTest6
    controls.t_bottom = TEMPERATURE + GRADIENT * LY / 2
    controls.t_top = TEMPERATURE - GRADIENT * LY / 2
    controls.dt = args.dt
    controls.newton_atol = 1e-16
    solver = alouette.BoundaryPoreSolver(grid, model, controls, device=args.device)

    # 4. initial state -- all transfer arrays are LOCAL (1, local_ny, nx).
    if args.restart:
        solver.load_checkpoint(str(args.restart))
        # Never repeat preparation: T_old is essential restart state.
    else:
        why = ""
        try:
            x = (np.arange(grid.nx) + 0.5) * grid.hx
            y = (grid.local_y0 + np.arange(grid.local_ny) + 0.5) * grid.hy
            distance = np.hypot(x[None, :] - args.center_x_frac * LX,
                                y[:, None] - args.center_y_frac * LY)
            phi = (0.5 + 0.5 * np.tanh((distance - args.diameter / 2) / args.epsilon))[None]
            T = np.broadcast_to((TEMPERATURE - GRADIENT * (y - LY / 2))[None, :, None],
                                phi.shape).copy()
            psi = model.psi_eq(T)
        except Exception as error:
            why = str(error)
        solver.check_collective(not why, why)
        solver.set_initial_state_local(phi, T, psi)
        solver.prepare_heat()  # zero-source heat only, NOT reference phase relaxation.

    # 5. output -- native writer; no gathered production fields or fake BCs.
    root_io(solver, lambda: args.out.mkdir(parents=True, exist_ok=False))
    out = alouette.BoundaryPoreOutput(str(args.out), "pore_bc", solver)
    manifest = dict(
        scheme="joint-test6-v1", frontend="native-python", preset=args.preset,
        device=solver.execution(),
        scope="adapted Cartesian demonstration; no reference run or physical validation",
        nx=grid.nx, ny=grid.ny, lx=LX, ly=LY, radius=args.diameter / 2,
        diameter=args.diameter, thickness=params.thickness,
        center_x_frac=args.center_x_frac, center_y_frac=args.center_y_frac,
        dt=args.dt, steps=args.steps, start_time=solver.time(),
        target_time=solver.time() + args.steps * args.dt,
        rhos=params.rhos, rhos_tilde=params.rhos_tilde, mobility=params.mobility,
        t_bottom=controls.t_bottom, t_top=controls.t_top,
        prepare_heat=not bool(args.restart), restart=str(args.restart) if args.restart else "",
        mpi_ranks=alouette.size(), OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "unset"),
        fingerprint=solver.checkpoint_identity(), arguments=sys.argv,
        profile="0.5+0.5*tanh(distance/epsilon); reference uses tanh(2*distance/thickness)",
        snapshot_every=args.snapshot_every, checkpoint_every=args.checkpoint_every)
    root_io(solver, lambda: (args.out / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"))
    initial = solver.diagnostics()
    csv_path = args.out / "diagnostics.csv"
    columns = list(initial) + ["displacement_y", "step_wall_rank0_s"]

    def record(diagnostics, elapsed):
        row = dict(diagnostics, displacement_y=diagnostics["centroid_y"] - initial["centroid_y"],
                   step_wall_rank0_s=elapsed)

        def append():
            with csv_path.open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                if stream.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
        root_io(solver, append)

    out.write()
    record(initial, 0)
    if alouette.rank() == 0:
        print(f"{args.preset} ({solver.execution()}): {grid.nx}x{grid.ny}, diameter={args.diameter * 1e6:g} um, "
              f"centre y={args.center_y_frac * LY * 1e6:g} um, M={params.mobility:.17g}",
              flush=True)

    # 6. time loop -- the native transactional solve, no Python PDE rewrite.
    for step in range(1, args.steps + 1):
        start = time.monotonic()
        solver.step()
        elapsed = time.monotonic() - start
        if args.snapshot_every and step % args.snapshot_every == 0:
            out.write()
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            solver.save_checkpoint(str(args.out / "checkpoint.h5"))
        d = solver.diagnostics()  # collective; branch only around use of the result.
        record(d, elapsed)
        if alouette.rank() == 0:
            print(f"step={step} t={d['time']:.9e} centroid_y={d['centroid_y']:.12e} "
                  f"Newton={d['newton_iterations']} FGMRES={d['krylov_iterations']}",
                  flush=True)
    if args.steps and (not args.snapshot_every or args.steps % args.snapshot_every):
        out.write()
    solver.save_checkpoint(str(args.out / "checkpoint.h5"))

    # 7. post-process -- full pore: DO NOT reflect this Cartesian domain.
    if alouette.rank() == 0:
        print(f"ParaView: {out.collector_path()}\nDiagnostics: {csv_path}", flush=True)
    # Scope owns output -> solver -> model; all are destroyed before finalize.


def main():
    args = arguments()
    # A serial run uses Kokkos' selected device. Distributed runs configure
    # explicit placement after MPI is up and before Kokkos initialization.
    if args.device == "cuda" and any(int(os.environ.get(name, "1")) > 1 for name in
            ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "SLURM_NTASKS")):
        from mpi4py import MPI
        if MPI.COMM_WORLD.Get_size() > 1:
            alouette.configure_cuda(allow_shared=args.cuda_allow_shared)
    alouette.init()
    result = 0
    try:
        run(args)
    except Exception as error:
        if alouette.rank() == 0:
            print(f"boundary_pore: {error}", file=sys.stderr)
        result = 1
    gc.collect()
    alouette.finalize()
    return result


if __name__ == "__main__":
    sys.exit(main())
