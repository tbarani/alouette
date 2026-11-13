#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file run_manifest.py
# \brief Python and all CLI resolved-manifest regressions.
# \author Tommaso Barani

import json
from pathlib import Path
import subprocess
import sys

import alouette


def cli(command, spec, directory, *options, expected_steps=0):
    path = Path(directory + ".json")
    path.write_text(json.dumps(spec))
    flag = "--model" if command == "phase_field_run" else "--params"
    result = subprocess.run([sys.argv[1], command, flag, str(path),
                             "--steps", "0", "--out", directory, *options],
                            capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((Path(directory) / "run_manifest.json").read_text())
    assert manifest["driver"]["status"] == "completed"
    assert manifest["driver"]["completed_steps"] == expected_steps
    assert manifest["driver"]["command"] == command
    assert manifest["physics"]["verified"]
    return manifest


def main():
    # Querying build information must not initialize MPI before CLI subprocesses.
    build = alouette.build_info()
    assert build["schema_version"] == 1
    assert build["binary_digest"] is None
    assert not build["reproducible_build_certified"]
    spec = json.loads(alouette.Model("spinodal_ch").physics_definition())
    spec["grid"] = {"Nx": 16, "Ny": 12, "Lx": 8.0, "Ly": 6.0}
    manifest = cli("phase_field_run", spec, "manifest_generic", "--seed", "987",
                   "--dt", "0.01", "--checkpoint", "manifest_cli.h5")
    assert manifest["build"] == build
    assert manifest["fft"]["representation"] == "r2c"
    assert manifest["grid"]["shape_xyz"] == [16, 12, 1]
    ic = manifest["driver"]["initialization"]
    assert ic["seed"] == 987
    assert ic["fields"] == {"phi": {"kind": "noise", "mean": 0.0, "amplitude": 0.1}}
    advanced = cli("phase_field_run", spec, "manifest_advanced", "--steps", "2",
                   "--dt", "0.01", expected_steps=2)
    assert advanced["snapshot_time"] == 0.02
    # A checkpoint rename onto an existing output directory fails AFTER the
    # configured manifest was written; it must never be marked completed.
    failed_path = Path("manifest_failed.json")
    failed_path.write_text(json.dumps(spec))
    failed = subprocess.run([sys.argv[1], "phase_field_run", "--model", str(failed_path),
                             "--steps", "0", "--out", "manifest_failed",
                             "--checkpoint", "manifest_failed"],
                            capture_output=True, text=True, timeout=40)
    assert failed.returncode != 0
    assert json.loads(Path("manifest_failed/run_manifest.json").read_text())["driver"]["status"] == "configured"
    restart = cli("phase_field_run", spec, "manifest_restarted", "--dt", "0.02",
                  "--restart", "manifest_cli.h5", "--restart-allow-timestep-change")
    assert restart["restart"]["timestep_changed"]
    assert restart["restart"]["stored_integration"]["dt"] == 0.01
    assert restart["integration"]["dt"] == 0.02
    assert restart["driver"]["initialization"]["initializer"] == "checkpoint"
    assert "seed" not in restart["driver"]["initialization"]

    fission = cli("fission_gas_run", {
        "grid": {"Nx": 16, "Ny": 12, "Lx": 8e-7, "Ly": 6e-7},
        "params": {}, "output": {},
        "initial_condition": {"kind": "uniform", "values": [0, 1, 0, 0.1, 0.1]}},
        "manifest_fission", "--fft", "c2c")
    assert fission["fft"]["representation"] == "c2c"
    assert fission["driver"]["initialization"]["values"] == [0, 1, 0, 0.1, 0.1]
    pore = cli("pore_migration_run", {"nx": 16, "ny": 16}, "manifest_pore")
    assert pore["integration"]["substeps"] == 4
    assert pore["driver"]["initialization"]["temperature_profile"] == "sine_v1"
    assert pore["driver"]["initialization"]["temp_ref"] == 2000.0

    alouette.init()
    grid = alouette.Grid(nx=16, ny=12, lx=8.0, ly=6.0)
    model = alouette.Model("spinodal_ch")
    solver = alouette.Solver(grid, model, dt=0.01, scheme="abm")
    report = solver.run_manifest({"purpose": "python"})
    assert report["integration"]["scheme"] == "adams_bashforth_moulton"
    assert report["driver"] == {"purpose": "python"}
    solver.write_run_manifest("manifest_python.json", {"purpose": "python"})
    assert json.loads(Path("manifest_python.json").read_text()) == report
    try:
        solver.run_manifest([])
    except RuntimeError as error:
        assert "JSON object" in str(error)
    else:
        raise AssertionError("non-object context accepted")
    solver.save_checkpoint("manifest_python.h5")
    solver.load_checkpoint("manifest_python.h5", allow_history_reset=True)
    assert solver.run_manifest()["restart"]["history_reset"]
    del solver
    alouette.finalize()
    assert alouette.build_info() == build
    print("PASS Python/all-CLI resolved run manifests")


if __name__ == "__main__":
    main()
