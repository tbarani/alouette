#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file three_dimensional.py
# \brief Example 08 in Python: a 3D run with FieldState.periodic,
#       NoiseCoefficient, SpectralEvolutionProblem, and VtiPostProcessing.
# \author Tommaso Barani

import sys

import alouette

KN = 48            # Cells per axis (48^3).
KL = 24.0          # Domain [0, 24)^3; dx = 0.5.
KDT = 0.05         # Time step.
SNAP_EVERY = 40    # Steps between frames.
STEPS_DEFAULT = 400
SEED = 48          # The C++ example's kSeed.
MEAN = 0.0         # IC mean.
AMPLITUDE = 0.05   # Noise amplitude around 0.

OUT_DIR = "out_3d"
LABEL = "three_dimensional"


def _run_body(steps):
    """Drive the 3D workflow so all handles die before finalize().

    \\param steps Number of time steps to execute.
    """
    rank = alouette.rank()

    # ---- 1. model ----------------------------------------------------------
    # The model is dimensionality-agnostic: the same generated class serves
    # 2D and 3D, because it only ever sees ksq() at this rank's global modes.
    model = alouette.Model("spinodal_ch")

    # ---- 2. 3D grid and decomposition-matched FieldState -------------------
    # Three extents, three lengths. A 2D run is this with Nz = 1, Lz = 1.
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL, nz=KN, lz=KL)
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state.add_field("phi", with_history=True)

    # ---- 3. initial state via 3D global-index NoiseCoefficient -------------
    # For a smooth spherical inclusion instead of noise, swap in:
    #   ic = alouette.TanhSphereCoefficient(0.5*KL, 0.5*KL, 0.5*KL, 6.0, 1.0,
    #                                       1.0, -1.0)
    ic = alouette.NoiseCoefficient(MEAN, AMPLITUDE, SEED)
    state.initialize_field("phi", ic, 0.0)

    # In Python snapshots are always 3-shaped (Nz, Ny, Nx): there is no 2D
    # accessor to trigger the C++ host(i, j)-on-3D trap.
    snap = state.field_snapshot("phi")
    if rank == 0:
        print(f"  field snapshot shape = {snap.shape} (always (Nz, Ny, Nx); "
              f"the host(i,j)-on-3D trap is designed out)")

    # ---- 4. composable evolution problem -----------------------------------
    problem = alouette.SpectralEvolutionProblem("spinodal_ch_3d", grid)
    problem.set_model(model, ["phi"])
    int_params = alouette.Parameters()
    int_params.set_str("fft", "r2c")
    int_params.set_double("dt", KDT)
    problem.set_time_integrator("StabilizedSemiImplicit", int_params)
    problem.initialize(state)

    # ---- 5. post-processing ------------------------------------------------
    # The same VtiPostProcessing as in 2D; 3D volumes follow from Nz > 1.
    vti_pp = alouette.VtiPostProcessing(OUT_DIR, LABEL, ["phi"], every=1)

    F0 = problem.lyapunov()  # collective
    if rank == 0:
        print(f"three_dimensional: {KN}x{KN}x{KN}, L={KL:g}, dt={KDT:g}, "
              f"steps={steps}")
        print(f"  F(0) = {F0:.10g}")

    # ---- 6. time loop ------------------------------------------------------
    t = 0.0
    frame_count = 0
    for n in range(steps):
        report = problem.solve(state, t, KDT)
        t += KDT
        if (n + 1) % SNAP_EVERY == 0:
            F_now = report.metrics.get_double("lyapunov")
            vti_pp.execute(state, t, KDT, report.metrics)  # collective
            frame_count += 1
            if rank == 0:
                print(f"  t={t:7.3f}  F={F_now:.10g}")

    # ---- 7. final report ---------------------------------------------------
    F1 = problem.lyapunov()
    pvd = f"{OUT_DIR}/{LABEL}.pvd"
    if rank == 0:
        verdict = "decreased" if F1 < F0 else "DID NOT DECREASE"
        print(f"  F({steps}) = {F1:.10g}  ({verdict})")
        print(f"  wrote {frame_count} frames + {pvd}")
        print(f"  open in ParaView:  paraview {pvd}")


def run(steps):
    """Run Example 08 inside a managed alouette session.

    \\param steps Number of time steps to execute.
    """
    with alouette.session():
        _run_body(steps)


def main(argv):
    """Entry point: parse optional step count and run Example 08.

    \\param argv sys.argv[1:]; argv[0] is an optional step count.
    \\return The process exit code.
    """
    steps = int(argv[0]) if argv else STEPS_DEFAULT
    try:
        run(steps)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        print(f"three_dimensional: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
