#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file checkpoint_integration.py
# \brief Python and CLI strict numerical restart and override regressions.
# \author Tommaso Barani

import json
from pathlib import Path
import subprocess
import sys

import alouette
import numpy as np


def refused(solver, path, message, **options):
    before = solver.field(0).tobytes()
    time = solver.time()
    try:
        solver.load_checkpoint(path, **options)
    except RuntimeError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("unexpected restart success")
    assert solver.field(0).tobytes() == before
    assert solver.time() == time


def main():
    # CLI subprocesses run before parent MPI initialization.
    model = alouette.Model("spinodal_ch")
    spec = json.loads(model.physics_definition())
    spec["grid"] = {"Nx": 16, "Ny": 12, "Lx": 8.0, "Ly": 6.0}
    spec_path = Path("integration_cli.json")
    spec_path.write_text(json.dumps(spec))
    command = [sys.argv[1], "phase_field_run", "--model", str(spec_path),
               "--steps", "0", "--out", "integration_cli_output"]
    saved = subprocess.run(command + ["--dt", "0.01", "--checkpoint", "integration_cli.h5"],
                           capture_output=True, text=True, timeout=30)
    assert saved.returncode == 0, saved.stderr
    restart = command + ["--dt", "0.02", "--restart", "integration_cli.h5"]
    failed = subprocess.run(restart, capture_output=True, text=True, timeout=30)
    assert failed.returncode != 0 and "dt/substeps mismatch" in failed.stderr
    accepted = subprocess.run(restart + ["--restart-allow-timestep-change"],
                              capture_output=True, text=True, timeout=30)
    assert accepted.returncode == 0, accepted.stderr
    assert "restart override: stored dt=" in accepted.stdout
    stray = subprocess.run(command + ["--restart-allow-timestep-change"],
                           capture_output=True, text=True, timeout=30)
    assert stray.returncode != 0 and "require --restart" in stray.stderr

    alouette.init()
    grid = alouette.Grid(nx=16, ny=12, lx=8.0, ly=6.0)
    source = alouette.Solver(grid, model, dt=0.01)
    source.set_field(0, np.full((1, 12, 16), 0.2))
    source.step()
    source.save_checkpoint("integration_python.h5")
    target = alouette.Solver(grid, model, dt=0.02)
    refused(target, "integration_python.h5", "dt/substeps mismatch")
    report = target.load_checkpoint("integration_python.h5", allow_timestep_change=True)
    assert report["timestep_changed"] and not report["history_reset"]
    assert not report["integration_unverified"]
    assert report["stored_dt"] == 0.01 and target.dt() == 0.02
    assert report["stored_filter"] == "legacy_two_thirds_v1"
    abm = alouette.Solver(grid, model, dt=0.01, scheme="abm")
    abm.set_field(0, np.full((1, 12, 16), 0.25))
    for _ in range(3):
        abm.step()
    abm.save_checkpoint("integration_abm.h5")
    abm_report = abm.load_checkpoint("integration_abm.h5")
    assert not abm_report["history_reset"]
    assert abm_report["stored_scheme"] == "adams_bashforth_moulton"
    assert abm_report["stored_history"] == "saved"
    assert abm_report["stored_predictor_order"] == 2
    abm_dt = alouette.Solver(grid, model, dt=0.02, scheme="abm")
    refused(abm_dt, "integration_abm.h5", "allow_history_reset",
            allow_timestep_change=True)
    abm_reset_report = abm_dt.load_checkpoint("integration_abm.h5",
                                              allow_timestep_change=True,
                                              allow_history_reset=True)
    assert abm_reset_report["history_reset"] and abm_reset_report["timestep_changed"]
    refused(source, "integration_abm.h5", "scheme/filter/order mismatch",
            allow_timestep_change=True, allow_history_reset=True,
            allow_unverified_integration=True)
    def pore_factory(**changes):
        params = alouette.PoreMigrationParams()
        for key, value in changes.items():
            setattr(params, key, value)
        return alouette.PoreMigration(params)

    for factory, changes in [
            (alouette.ThermalPhaseField, {"latent": 0.1}),
            (alouette.FissionGas, {"production_gas": 0.1}),
            (pore_factory, {"q_order": 3})]:
        handwritten = factory()
        other = factory(**changes)
        assert json.loads(handwritten.physics_definition())["formulation"]
        assert handwritten.physics_fingerprint() != other.physics_fingerprint()
        saved_solver = alouette.Solver(grid, handwritten, dt=0.01)
        saved_solver.save_checkpoint("handwritten_python.h5")
        same_solver = alouette.Solver(grid, handwritten, dt=0.01)
        same_solver.load_checkpoint("handwritten_python.h5")
        other_solver = alouette.Solver(grid, other, dt=0.01)
        refused(other_solver, "handwritten_python.h5", "physics",
                allow_timestep_change=True, allow_history_reset=True,
                allow_unverified_integration=True)
        del saved_solver, same_solver, other_solver
    del source, target, abm, abm_dt
    alouette.finalize()
    print("PASS Python/CLI numerical restart metadata")


if __name__ == "__main__":
    main()
