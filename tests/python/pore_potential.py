# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""\file pore_potential.py
\brief Potential-primary binding, derived density and checkpoint contracts.
\author Tommaso Barani
"""
import gc
import tempfile
from pathlib import Path

import numpy as np
from mpi4py import MPI

import alouette as a


def require(ok, message):
    """Coordinate a test verdict before the next collective.

    :param ok: Rank-local verdict.
    :param message: Failure description.
    """
    if not MPI.COMM_WORLD.allreduce(bool(ok), op=MPI.LAND):
        raise RuntimeError(message)


def run(directory):
    """Exercise the public core through the binding on every rank.

    :param directory: Shared scratch directory for checkpoint tests.
    """
    p = a.PoreMigration.sloth_parameters()
    p.evolve_potential = True
    model = a.PoreMigration(p)
    grid = a.Grid(nx=48, ny=48, lx=1.5e-5, ly=3e-5)
    solver = a.Solver(grid, model, dt=1e-12)
    x, y = np.meshgrid(2*np.pi*np.arange(48)/48, 2*np.pi*np.arange(48)/48)
    phi = (0.5 + 0.45*np.cos(x)*np.cos(y))[None]
    temp = (2000 + 0.5*np.sin(y))[None]
    psi = model.psi_eq(temp) + 0.01*np.cos(x)[None]
    for i, v in enumerate((phi, temp, psi)):
        solver.set_field(i, v)
    for _ in range(20):
        solver.step()
    local_phi = solver.field(0).copy()
    local_t = solver.field(1).copy()
    local_psi = solver.field(2).copy()
    require(np.array_equal(model.derived_field('psi', solver), local_psi),
            'field 2 must be psi, not an inverted rho')
    rho = model.derived_field('rho', solver)
    chi = model.derived_field('chi', solver)
    reference = model.rho_eq(local_phi, local_t) + local_t*chi*(local_psi-model.psi_eq(local_t))
    require(np.allclose(rho, reference, rtol=1e-14, atol=1e-20),
            'derived rho does not match the constitutive law')
    checkpoint = str(directory / 'potential.h5')
    solver.save_checkpoint(checkpoint)
    old = [solver.field(i).copy() for i in range(3)]
    solver.step()
    solver.load_checkpoint(checkpoint)
    require(all(np.array_equal(solver.field(i), old[i]) for i in range(3)),
            'potential checkpoint round trip changed fields')
    p.evolve_potential = False
    legacy = a.PoreMigration(p)
    other = a.Solver(grid, legacy, dt=1e-12)
    for i, v in enumerate((phi, temp, legacy.rho_eq(phi, temp))):
        other.set_field(i, v)
    before = [other.field(i).copy() for i in range(3)]
    refused = False
    try:
        other.load_checkpoint(checkpoint)
    except (RuntimeError, ValueError):
        refused = True
    require(refused and all(np.array_equal(other.field(i), before[i]) for i in range(3)),
            'rho solver accepted a psi checkpoint or was mutated on refusal')
    other.save_checkpoint(str(directory / 'density.h5'))
    refused = False
    try:
        solver.load_checkpoint(str(directory / 'density.h5'))
    except (RuntimeError, ValueError):
        refused = True
    require(refused and all(np.array_equal(solver.field(i), old[i]) for i in range(3)),
            'psi solver accepted a rho checkpoint or was mutated on refusal')
    # A single bad rank must refuse uniformly rather than hang in the FFT.
    if MPI.COMM_WORLD.rank == 0:
        solver.field(0)[0, 0, 0] = np.nan
    refused = False
    try:
        solver.step()
    except RuntimeError:
        refused = True
    require(refused, 'rank-local NaN did not refuse collectively')
    p.evolve_potential = True
    p.evolve_temperature = True
    refused = False
    try:
        a.PoreMigration(p)
    except ValueError:
        refused = True
    require(refused, 'transient potential-primary T must refuse')
    p.evolve_temperature = False
    for q in (1, 3):
        p.q_order = q
        refused = False
        try:
            a.PoreMigration(p)
        except ValueError:
            refused = True
        require(refused, 'unchecked potential mobility interpolation must refuse')
    p.q_order = 5
    model3 = a.PoreMigration(p)
    solver3 = a.Solver(a.Grid(nx=16, ny=16, nz=2, lx=1., ly=1., lz=1.), model3, dt=1e-12)
    for i, v in enumerate((np.full((2, 16, 16), .5),
                           np.full((2, 16, 16), 2000.),
                           np.full((2, 16, 16), -331.))):
        solver3.set_field(i, v)
    refused = False
    try:
        solver3.step()
    except (RuntimeError, ValueError):
        refused = True
    require(refused, 'global 3D potential-primary grid must refuse')


if __name__ == '__main__':
    comm = MPI.COMM_WORLD
    scratch = tempfile.TemporaryDirectory(prefix='pore_potential_', dir=Path.cwd()) if comm.rank == 0 else None
    directory = Path(comm.bcast(scratch.name if scratch else None, root=0))
    a.init()
    try:
        run(directory)
        if comm.rank == 0:
            print('potential-primary Python/checkpoint/refusal contracts PASS')
    finally:
        gc.collect()
        a.finalize()
        comm.Barrier()
        if scratch:
            scratch.cleanup()
