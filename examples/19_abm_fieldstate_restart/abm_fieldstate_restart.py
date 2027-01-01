#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file abm_fieldstate_restart.py
# \brief Example 19 in Python: exact assembled ABM FieldState v2 restart.
# \author Tommaso Barani

import math
import os
import sys

import numpy as np

import alouette

KNX = 16
KNY = 16
KLX = 4.0
KLY = 4.0
KDT = 0.05
DEFAULT_STEPS = 6


def _build_abm():
    grid = alouette.Grid(nx=KNX, ny=KNY, lx=KLX, ly=KLY)
    sys_eq = alouette.EquationSystem("ex19_abm_eq")
    sys_eq.addField("u", alouette.FieldLayout.Conserved)
    sys_eq.addInput("T", alouette.FieldLayout.Nonconserved)
    sys_eq.addEquation(alouette.reactionDiffusion("u", 0.5, 0.25, "T - u*u"))
    model = alouette.assembleSpectral(sys_eq)

    prob = alouette.SpectralEvolutionProblem("abm", grid)
    prob.setModel(model, ["u", "T"])
    ip = alouette.Parameters()
    ip.setDouble("dt", KDT)
    ip.setInt("order", 3)
    ip.setInt("correctors", 1)
    ip.setInt("substeps", 2)
    ip.setStr("fft", "r2c")
    prob.setTimeIntegrator("AdamsBashforthMoulton", ip)

    state = alouette.FieldState(grid)
    state.addField("u", with_history=True)
    state.addField("T", with_history=False)

    xs = 2.0 * math.pi * np.arange(KNX, dtype=np.float64) / KNX
    ys = 2.0 * math.pi * np.arange(KNY, dtype=np.float64) / KNY
    x, y = np.meshgrid(xs, ys, indexing="xy")
    state.setFieldLocal("u", (0.3 + 0.1 * np.cos(x) * np.sin(y))[None, :, :])
    state.setFieldLocal("T", (0.2 + 0.05 * np.sin(x))[None, :, :])
    state.update()
    prob.initialize(state)
    return prob, state


def _run_body(steps, out_dir):
    split = max(0, steps // 2)
    clean_p, clean_s = _build_abm()
    part1_p, part1_s = _build_abm()
    t = 0.0
    for _ in range(split):
        clean_p.solve(clean_s, t, KDT)
        part1_p.solve(part1_s, t, KDT)
        t += KDT
        clean_s.update()
        part1_s.update()

    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "abm_state_v2.h5")
    part1_p.saveStateCheckpoint(ckpt, part1_s)

    res_p, res_s = _build_abm()
    res_p.loadStateCheckpoint(ckpt, res_s)
    for _ in range(split, steps):
        clean_p.solve(clean_s, t, KDT)
        res_p.solve(res_s, t, KDT)
        t += KDT
        clean_s.update()
        res_s.update()

    diff = float(
        np.max(np.abs(res_s.fieldSnapshot("u") - clean_s.fieldSnapshot("u")))
    )
    if alouette.rank() == 0:
        print(
            f"abm_fieldstate_restart.py: steps={steps} split={split} "
            f"t={t:.6f} max_diff={diff:.3e}"
        )


def main():
    """Parse optional step count from argv[1] and execute Example 19."""
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_STEPS
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "out_abm_restart"
    with alouette.session():
        _run_body(steps, out_dir)


if __name__ == "__main__":
    main()
