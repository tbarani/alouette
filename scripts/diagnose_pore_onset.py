#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""\file diagnose_pore_onset.py
\brief Measure the SI pore instability without visualization output.
\author Tommaso Barani
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from mpi4py import MPI

import alouette


def root_action(comm, action):
    """Run root-only work and coordinate failures before another collective.

    :param comm: The MPI world communicator used by the solver.
    :param action: A callable evaluated on rank zero only.
    :return: The callable's result on root, None elsewhere.
    """
    result, error = None, None
    if comm.rank == 0:
        try:
            result = action()
        except Exception as exc:
            error = str(exc)
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(error)
    return result


def run(args, comm):
    """Integrate the example-17 circle and retain diagnostic samples.

    :param args: Parsed command-line settings.
    :param comm: The solver's MPI world communicator.
    :return: Zero at the time cap, one on a coordinated refusal.
    """
    nx, ny = 192 * args.refine, 288 * args.refine
    lx, ly, radius, eps = 1.5e-5, 3e-5, 3e-6, 1e-6
    params = alouette.PoreMigration.sloth_parameters()
    if args.frozen_phi:
        params.mobility = 0.0
    if args.uniform_temperature:
        params.grad_temp = 0.0
    model = alouette.PoreMigration(params)
    solver = alouette.Solver(
        alouette.Grid(nx=nx, ny=ny, lx=lx, ly=ly), model, dt=args.dt)
    x, y = np.meshgrid(np.arange(nx) * lx / nx, np.arange(ny) * ly / ny)
    phi = (0.5 * (1 + np.tanh(
        2 * (np.hypot(x - lx / 2, y - ly / 2) - radius) / eps)))[None]
    temperature = (params.temp_ref - params.grad_temp * ly / (2 * np.pi)
                   * np.sin(2 * np.pi * (y - ly / 2) / ly))[None]
    for index, field in enumerate((phi, temperature,
                                   model.rho_eq(phi, temperature))):
        solver.set_field(index, field)

    out = Path(args.out)
    handle = None

    def open_output():
        """Create a NEW evidence directory; never overwrite previous results."""
        out.mkdir(parents=True, exist_ok=False)
        (out / 'config.json').write_text(json.dumps(vars(args), indent=2))
        return (out / 'metrics.csv').open('w', encoding='ascii', newline='')

    columns = ('step', 'time_s', 'finite', 'phi_min', 'phi_max',
               'psi_departure_max', 'rho_departure_max',
               'psi_departure_phi', 'psi_departure_x_m',
               'psi_departure_y_m', 'centroid_soft_y_m', 'centroid_mask_y_m')
    last_sample = None
    step = 0
    status = 'time_cap'
    message = ''
    try:
        handle = root_action(comm, open_output)
        writer = csv.writer(handle) if comm.rank == 0 else None
        root_action(comm, lambda: writer.writerow(columns))
        steps = round(args.until / args.dt)
        stride = max(1, round(args.sample_time / args.dt))
        for step in range(steps + 1):
            if step % stride == 0 or step == steps:
                fields = [solver.gather(i) for i in range(3)]
                # Derived arrays are evaluated by the actual C++ model, not
                # a Python transcription. All ranks enter the collective hook.
                local_psi = model.derived_field('psi', solver)
                pieces = comm.gather((solver.local_y0(), local_psi), root=0)

                def record():
                    """Check finiteness, record metrics, save the latest sample."""
                    ph, temp, rho = fields
                    psi = np.empty_like(ph)
                    for origin, piece in pieces:
                        psi[:, origin:origin + piece.shape[1], :] = piece
                    finite = all(np.isfinite(v).all()
                                 for v in (ph, temp, rho, psi))
                    if not finite:
                        writer.writerow((step, solver.time(), 0))
                        handle.flush()
                        raise RuntimeError('non-finite sampled state')
                    departure = np.abs(psi - model.psi_eq(temp))
                    _, iy, ix = np.unravel_index(departure.argmax(), ph.shape)
                    gas = 1 - ph[0]
                    mask = ph[0] < 0.5
                    row = (step, solver.time(), 1, ph.min(), ph.max(),
                           departure.max(),
                           np.abs(rho - model.rho_eq(ph, temp)).max(),
                           ph[0, iy, ix], x[iy, ix], y[iy, ix],
                           (gas * y).sum() / gas.sum(),
                           y[mask].mean() if mask.any() else float('nan'))
                    writer.writerow(row)
                    handle.flush()
                    np.savez(out / 'latest_finite.npz', phi=ph, T=temp,
                             rho=rho, psi=psi, step=step, time=solver.time())
                    print(dict(zip(columns, row)), flush=True)

                root_action(comm, record)
                last_sample = step
                del local_psi
            if step < steps:
                solver.step()
    except Exception as exc:
        status, message = 'refused', str(exc)
    finally:
        def close_output():
            """Flush evidence only if this run successfully opened the CSV."""
            if handle is not None:
                handle.close()
                summary = dict(status=status, message=message,
                               attempted_step=step, solver_time_s=solver.time(),
                               last_finite_sample_step=last_sample)
                (out / 'status.json').write_text(json.dumps(summary, indent=2))
                print(summary, flush=True)

        try:
            root_action(comm, close_output)
        finally:
            del solver, model
    return int(status != 'time_cap')


def main():
    """Parse the probe settings and manage the runtime.

    :return: Zero for a completed window, nonzero for a refusal.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dt', type=float, default=1e-12)
    parser.add_argument('--until', type=float, default=1e-8)
    parser.add_argument('--sample-time', type=float, default=1e-10)
    parser.add_argument('--refine', type=int, default=1)
    parser.add_argument('--frozen-phi', action='store_true')
    parser.add_argument('--uniform-temperature', action='store_true')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.refine < 1 or any(not np.isfinite(v) or v <= 0
                             for v in (args.dt, args.until, args.sample_time)):
        parser.error('refine must be positive; times must be positive and finite')
    alouette.init()
    try:
        return run(args, MPI.COMM_WORLD)
    finally:
        alouette.finalize()


if __name__ == '__main__':
    raise SystemExit(main())
