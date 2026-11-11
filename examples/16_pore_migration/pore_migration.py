#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file pore_migration.py
# \brief The Python mirror of examples/16_pore_migration: a centred pore in
#        UO2 under the frozen periodic temperature profile, through the M8
#        binding.
# \author Tommaso Barani

import math
import sys

import numpy as np

import alouette

# The pinned SI configuration, mirroring pore_migration.cxx.
LX = 1.0e-4          # box length along x [m]
LY = 1.0e-4          # box length along y [m]
NX = 320             # cells along x (dx = 3.125e-7 m = eps/3.2)
NY = 640             # cells along y (dy = 1.5625e-7 m = eps/6.4)
EPS = 1.0e-6         # interface width [m]
RADIUS = 2.5e-5      # pore radius [m]; 2R = Lx/2, the collar is R a side
TEMP_REF = 2000.0    # the profile's reference temperature [K]
GRAD_T = 1.0e5       # |dT/dy| at the pore centre [K/m]
# The sinusoid's amplitude, fixed by the slope at the pore centre: there
# dT/dy = -(dT/2)(2 pi/Ly) cos(0) = -GRAD_T, so dT = GRAD_T Ly/pi. The profile
# is exactly periodic (T0(0) = T0(Ly) = TEMP_REF) and smooth, which is what
# the frozen field needs: a sawtooth ramp would ring under the spectral
# derivative at the seam.
DT_TEMP = GRAD_T * LY / math.pi

# The measured EXPLICIT stability window of this SI configuration, not SLOTH's
# step. SLOTH solves the case with an implicit Newton step at 1e-9 s; this
# scheme treats the phi-rho coupling explicitly. Measured 2026-11-11 at
# 49f540f+, superseding the d3de8b4-era record: at this grid (eps/dx = 3.2) the
# last finite state at 1e-12 is step 40 (4.0e-11 s) and step 41 is non-finite,
# so the 40-step default sits AT the window's edge, not at a margin. The
# earlier post-fix-9 scan (2026-11-10) measured 1e-11 refusing at 11, 5e-12 at
# 25, 3e-12 at 42 and 1e-12 at 137; fix-10's full rho_phi source is the
# HYPOTHESISED cause of the shorter window (no bisect was run, so causality is
# not established). The C++ example carries the scan.
DT = 1.0e-12         # inside the measured explicit window [s]
SUBSTEPS = 4         # internal updates per step
SNAPSHOT_EVERY = 20  # frames at t = 0, 2e-11, 4e-11 s
DEFAULT_STEPS = 40   # t = 4e-11 s (a machinery window, not a migration one)

OUT_DIR = "out_pore_migration_py"  # relative to the CWD (the smoke's scratch)
LABEL = "pore_migration"
FIELDS = (("phi", 0), ("T", 1), ("rho", 2))
# The model-derived arrays, in the model's own names. "T" is already a field,
# so it is not registered a second time.
DERIVED = ("psi", "mu", "rho_eq", "chi", "M_psi")

# Rank 0's identity, set once init() has run; every print goes through say().
_rank = 0


def say(message):
    """Print one line on rank 0 only.

    Every rank computes the full flow (the collectives are never inside a
    rank-0 branch); this branches around the USE of the values only.

    :param message: The line to print.
    """
    if _rank == 0:
        print(message, flush=True)


def temperature_profile(y):
    """The frozen profile T0(y) = TEMP_REF - (dT/2) sin(2 pi (y - Ly/2)/Ly).

    :param y: The global y coordinates [m] (any shape).
    :return: T0 [K], the same shape as y.
    """
    return TEMP_REF - 0.5 * DT_TEMP * np.sin(
        2.0 * math.pi * (y - 0.5 * LY) / LY)


def initial_state(model):
    """The GLOBAL (1, NY, NX) initial (phi, T, rho).

    The pore is the exact equilibrium profile of the ported (lambda, omega)
    pair, `phi = (1/2)(1 + tanh(2(r-R)/eps))` (phi = 0 in the gas, 1 in the
    solid), the temperature is the frozen T0(y) broadcast over x, and the
    concentration is the model's own equilibrium `rho_eq(phi, T)`: the solid
    collar sits at rho_s_tilde and the pore at rho_vap_eq(T), so
    psi = psi_eq(T0) everywhere and the state starts on the constrained
    equilibrium of the frozen profile. The coordinate is the NODE position
    `i dx` (the C++ example's convention), a function of the GLOBAL index.
    The array forms of rho_eq are used, so the map runs in C++.

    :param model: The PoreMigration model (rho_eq is its own callable).
    :return: Three C-contiguous arrays of shape (1, NY, NX).
    """
    x = np.arange(NX)[None, :] * (LX / NX)
    y = np.arange(NY)[:, None] * (LY / NY)
    radius = np.hypot(x - 0.5 * LX, y - 0.5 * LY)
    phi = 0.5 * (1.0 + np.tanh(2.0 * (radius - RADIUS) / EPS))
    T = np.broadcast_to(temperature_profile(y), (NY, NX)).copy()
    rho = model.rho_eq(phi, T)
    return (np.ascontiguousarray(phi[None]),
            np.ascontiguousarray(T[None]),
            np.ascontiguousarray(rho[None]))


def diagnose(solver, model, time, cell_area, reference):
    """Gather the fields and return the reduced diagnostics (rank 0 only).

    COLLECTIVE: the three gather calls must run on every rank; the reduction
    happens on rank 0, which is the rank that owns a global array. The pore is
    `1 - phi` (phi = 0 in the gas), positioned by its global centroid with the
    C++ example's convention: node coordinates `i dx`, and the seam node on
    each periodic axis weighted at `L/2` (the composite trapezoidal rule, so
    the unpaired endpoint does not bias the first moment). The equilibrium
    departure `rho - rho_eq(phi, T)` is computed from the gathered fields with
    the model's own callable: it is the constitutive quantity the transport
    flux is built from, so a binding that silently dropped the equilibrium
    state would show it on the first line (the t = 0 value is 0).

    :param solver: The Python Solver.
    :param model: The PoreMigration model (rho_eq for the departure).
    :param time: The current time [s].
    :param cell_area: dx * dy [m^2].
    :param reference: The t = 0 return tuple, or None at t = 0.
    :return: (cx, cy, area, phi_mean, rho_mean) on rank 0, None elsewhere.
    """
    phi = solver.gather(0)
    T = solver.gather(1)
    rho = solver.gather(2)
    if _rank != 0:
        return None
    pore = 1.0 - phi[0]
    x = np.arange(NX, dtype=float) * (LX / NX)
    y = np.arange(NY, dtype=float) * (LY / NY)
    x[0] = 0.5 * LX   # the seam node's trapezoidal share: L/2, not 0
    y[0] = 0.5 * LY
    area = float(np.sum(pore)) * cell_area
    if area > 0.0:
        cx = float(np.sum(pore * x[None, :])) * cell_area / area
        cy = float(np.sum(pore * y[:, None])) * cell_area / area
    else:
        cx = cy = float("nan")
    phi_mean = float(np.mean(phi))
    rho_mean = float(np.mean(rho))
    deviation = rho[0] - model.rho_eq(phi[0], T[0])
    line = ("  t={0:9.3e} s  <phi>={1:.6f}  <rho>={2:.6e}  pore y="
            "{3:.9f} um".format(time, phi_mean, rho_mean, cy * 1e6))
    if reference is not None:
        line += "  dy={0:+.6e} m".format(cy - reference[1])
    say(line)
    say("             pore area={0:.6f} um2  max|rho-rho_eq|={1:.4e} "
        "mol/m3".format(area * 1e12, float(np.max(np.abs(deviation)))))
    return (cx, cy, area, phi_mean, rho_mean)


def run(steps):
    """Set up the state, integrate, and write the frames.

    :param steps: The number of solver steps to take.
    """
    model = alouette.PoreMigration(alouette.PoreMigration.sloth_parameters())
    p = model.params()
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    say("pore_migration.py: {0}x{1} cells, Lx = Ly = {2:g} m, dt = {3:g} s "
        "(x{4} substeps), {5} steps".format(NX, NY, LX, DT, SUBSTEPS, steps))
    say("  interface: eps = {0:g} m (eps/dx = {1:.2f}, eps/dy = {2:.2f}), "
        "R = {3:g} m, sigma = {4:g} J/m2, M_phi = {5:g} m3/(J s)".format(
            p.thickness, p.thickness / (LX / NX), p.thickness / (LY / NY),
            RADIUS, p.sigma, p.mobility))
    say("  frozen T0: T_ref = {0:g} K, centre gradient = -{1:g} K/m (the "
        "sine's dT = {2:.4g} K), psi_eq in [{3:.6e}, {4:.6e}] J/(mol K)"
        .format(TEMP_REF, GRAD_T, DT_TEMP,
                model.psi_eq(TEMP_REF - 0.5 * DT_TEMP),
                model.psi_eq(TEMP_REF + 0.5 * DT_TEMP)))
    say("  transport: D_v = {0:g} m2/s, xi = {1:g}, k = {2:g}; derived "
        "arrays: {3}".format(p.diffusivity_vapor, p.xi, p.curvature_ratio,
                             " ".join(DERIVED)))

    solver = alouette.Solver(grid, model, dt=DT)
    solver.set_substeps(SUBSTEPS)
    phi, T, rho = initial_state(model)
    solver.set_field(0, phi)
    solver.set_field(1, T)
    solver.set_field(2, rho)

    out = alouette.OutputSeries(OUT_DIR, LABEL, solver)
    for name, index in FIELDS:
        out.add(name, index)
    for name in DERIVED:
        out.add_derived(name, model)

    cell_area = (LX / NX) * (LY / NY)
    out.write(0.0)
    start = diagnose(solver, model, 0.0, cell_area, None)
    end = start
    for n in range(steps):
        solver.step()
        if ((n + 1) % SNAPSHOT_EVERY == 0) or ((n + 1) == steps):
            out.write(solver.time())
            end = diagnose(solver, model, solver.time(), cell_area, start)

    # ---- the final report, from the same bookkeeping as the C++ example ----
    # Every collective (lyapunov) stays outside the rank-0 guard.
    time_end = solver.time()
    interface_energy = solver.lyapunov()
    # v*: the quasi-steady evaporation/condensation velocity from the model's
    # own callables (the C++ example's expression, design note section 3.2):
    # J = M_psi |d psi_eq/dT| |grad T| at the pore, over the interface's mass
    # sink xi rhos_tilde, evaluated at phi = 0 (the gas side).
    v_star = (model.potential_mobility(0.0, p.temp_ref) *
              abs(model.dpsi_eq_dT(p.temp_ref)) * p.grad_temp /
              (p.xi * p.rhos_tilde))
    if _rank == 0:
        displacement = end[1] - start[1]
        velocity = displacement / time_end if time_end > 0.0 else 0.0
        say("  final state (t = {0:.3e} s): <phi> = {1:.9f}, <rho> = "
            "{2:.9e} mol/m3".format(time_end, end[3], end[4]))
        say("  pore centroid: x = {0:.9f} -> {1:.9f} um (symmetry canary, "
            "the model is x-invariant)".format(start[0] * 1e6,
                                                end[0] * 1e6))
        say("                 y = {0:.9f} -> {1:.9f} um, displacement = "
            "{2:+.6e} m".format(start[1] * 1e6, end[1] * 1e6, displacement))
        say("  centroid velocity = {0:+.6e} m/s ({1:+.6e} um/s)".format(
            velocity, velocity * 1e6))
        say("  v* = M_psi(0,T_ref) |d psi_eq/dT| gradT / (xi rhos_tilde) = "
            "{0:.6e} m/s".format(v_star))
        say("  measured / v* = {0:+.6f}".format(
            velocity / v_star if v_star > 0.0 else 0.0))
        say("  note: the default window is a MACHINERY demonstration, not a "
            "migration measurement.")
        tau_vapour = (RADIUS * RADIUS / p.diffusivity_vapor
                      if p.diffusivity_vapor > 0.0 else float("inf"))
        say("            {0:g} s is {1:.2g} of the pore's vapour diffusion "
            "time R^2/D_v = {2:.3g} s and {3:.2g} of R/v*, so".format(
                time_end, time_end / tau_vapour, tau_vapour,
                (time_end * v_star / RADIUS if v_star > 0.0 else 0.0)))
        say("            the centroid excursion above is the initial "
            "condition's sub-cell transient and does NOT establish")
        say("            the migration sign or rate; a resolved window needs "
            "SLOTH's implicit step.")
        say("  lyapunov() = {0:.6e} (the interface energy; a DIAGNOSTIC "
            "here, not a monotone functional)".format(interface_energy))
        say("  wrote {0} frames + {1}".format(out.frame_count(),
                                              out.collector_path()))
        say("  open in ParaView:  paraview {0}".format(out.collector_path()))


def main(argv):
    """Start the runtime, run the mirror, finalise (collective).

    :param argv: The command line; argv[1] (optional) overrides the step
                 count, which is what the examples smoke check passes.
    :return: The process exit status (0, or 1 on an error, 2 on bad usage).
    """
    global _rank
    steps = int(argv[1]) if len(argv) > 1 else DEFAULT_STEPS
    if steps <= 0:
        sys.stderr.write("pore_migration.py: steps must be positive\n")
        return 2
    alouette.init()
    _rank = alouette.rank()
    error = None
    rc = 0
    try:
        run(steps)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        error = str(exc)
        rc = 1
    # Outside the handler on purpose: the exception (and the traceback that
    # would keep its frame, and any live Solver/OutputSeries it held, alive)
    # is released when `exc` goes out of scope, so the strict finalize()
    # below sees no live object (the coupled_thermal.py precedent).
    if error is not None:
        sys.stderr.write("pore_migration.py: {0}\n".format(error))
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
