#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file boundary_pore.py
# \brief Verify native boundary-pore Python transfer, stepping, lifetime and restart.
# \author Tommaso Barani

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import alouette


def same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if key == "time":
            assert a[key].hex() == b[key].hex(), key
        else:
            assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype, key
            assert a[key].tobytes() == b[key].tobytes(), key


def refused(solver, operation, exception=(ValueError, RuntimeError, TypeError)):
    before = solver.snapshot_local()
    caught = False
    try:
        operation()
    except exception:
        caught = True
    solver.check_collective(caught, "expected coordinated refusal")
    same(before, solver.snapshot_local())


def model_params():
    p = alouette.PoreMigration.sloth_parameters()
    p.rhos_tilde = 5e-6
    base = alouette.PoreMigration(p)
    p.mobility = p.diffusivity_vapor / 1.5 / (p.thickness * p.thickness) \
        / base.a_vap(p.temp_ref) / p.rhos / p.rhos_tilde
    return p


def controls():
    p = alouette.BoundaryPoreStepParams()
    p.scheme = alouette.BoundaryPoreScheme.JointTest6
    p.dt = 1e-10
    p.t_bottom, p.t_top = 2030, 1970
    p.newton_atol = 1e-16
    return p


def contract(root):
    assert alouette.BoundaryPoreStepParams().scheme == alouette.BoundaryPoreScheme.LaggedV1
    g = alouette.BoundaryGrid(9, 13, 1e-4, 6e-4, 2e-5, -1e-5)
    p = model_params()
    model = alouette.PoreMigration(p)
    solver = alouette.BoundaryPoreSolver(g, model, controls())
    index = np.arange(g.local_y0 * g.nx, (g.local_y0 + g.local_ny) * g.nx).reshape(
        1, g.local_ny, g.nx)
    phi = 0.1 + 0.7 * index / (g.nx * g.ny)
    T = np.full_like(phi, 2000)
    psi = model.psi_eq(T)
    solver.set_initial_state_local(np.asfortranarray(phi), T.astype(np.float32), psi)
    np.testing.assert_array_equal(solver.field("phi"), phi)
    global_phi = solver.gather("phi")
    if alouette.rank() == 0:
        expected = 0.1 + 0.7 * np.arange(g.nx * g.ny).reshape(1, g.ny, g.nx) / (g.nx * g.ny)
        np.testing.assert_array_equal(global_phi, expected)
    else:
        assert global_phi is None
    d = solver.diagnostics()
    assert d["pore_area"] > 0 and d["pore_weight"] > 0
    state = solver.snapshot_local()
    retained = solver.field("phi")
    copy = solver.field("phi")
    copy.fill(-100)
    np.testing.assert_array_equal(solver.field("phi"), phi)
    solver.restore_state_local(state)
    same(state, solver.snapshot_local())
    # rho is derived, never accepted from an inconsistent Python buffer.
    changed = dict(state, rho=np.full_like(phi, np.nan))
    solver.restore_state_local(changed)
    same(state, solver.snapshot_local())
    last = alouette.size() - 1
    bad = dict(state)
    if alouette.rank() == last:
        bad["T_old"] = state["T_old"].copy()
        bad["T_old"].flat[0] = np.nan
    refused(solver, lambda: solver.restore_state_local(bad))
    bad = dict(state)
    if alouette.rank() == last:
        del bad["psi_old"]
    refused(solver, lambda: solver.restore_state_local(bad))
    bad_phi = phi[:, :, :-1] if alouette.rank() == last else phi
    refused(solver, lambda: solver.set_initial_state_local(bad_phi, T, psi))
    bad_phi = [["not-a-number"]] if alouette.rank() == last else phi
    refused(solver, lambda: solver.set_initial_state_local(bad_phi, T, psi))
    refused(solver, lambda: solver.gather("not-a-field" if alouette.rank() == last else "phi"))
    refused(solver, lambda: solver.check_collective(alouette.rank() != last, "root I/O failed"))
    bad_time = dict(state, time=1.0 if alouette.rank() == last else 0.0)
    if alouette.size() > 1:
        refused(solver, lambda: solver.restore_state_local(bad_time))
    # Invalid origins are not accepted even though a grid is only a value type.
    try:
        alouette.BoundaryGrid(9, 13, 1e-4, 6e-4,
                              float("inf") if alouette.rank() == last else 0.0)
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("non-finite origin accepted")
    if alouette.size() > 1:
        refused(solver, lambda: solver.gather("T" if alouette.rank() == last else "phi"))
        refused(solver, lambda: solver.set_dt(2e-10 if alouette.rank() == last else 1e-10))
        try:
            alouette.BoundaryGrid(8 if alouette.rank() == last else 9, 13, 1e-4, 6e-4)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("rank-disagreeing geometry accepted")
    out = alouette.BoundaryPoreOutput(str(root / "contract"), "contract", solver)
    del solver, model
    gc.collect()
    # Output -> solver -> model keep-alive, and the shared strict runtime counter.
    try:
        alouette.finalize()
    except RuntimeError:
        pass
    else:
        raise AssertionError("finalize accepted live boundary output/solver")
    out.write()
    del out
    gc.collect()
    np.testing.assert_array_equal(retained, phi)  # no dangling numpy storage


def evolve(root, cpp_final):
    g = alouette.BoundaryGrid(16, 30, 1e-4, 6e-4)
    model = alouette.PoreMigration(model_params())
    solver = alouette.BoundaryPoreSolver(g, model, controls())
    solver.load_checkpoint(str(root / "seed.h5"))
    initial = solver.snapshot_local()
    initial_phi = solver.gather("phi")
    initial_T = solver.gather("T")
    # Native preparation must match the CLI exactly from the same unprepared state.
    solver.load_checkpoint(str(root / "unprepared.h5"))
    old = solver.snapshot_local()
    solver.prepare_heat()
    same(initial, solver.snapshot_local())
    np.testing.assert_array_equal(solver.snapshot_local()["T_old"], old["T"])
    solver.step()
    first = solver.snapshot_local()
    solver.step()
    result = solver.snapshot_local()
    final_phi, final_T = solver.gather("phi"), solver.gather("T")
    # The cold-side pore lives in only some slabs. A motion control is GLOBAL,
    # not "every rank's far-field solid must change".
    solver.check_collective(alouette.rank() != 0 or
                            not np.array_equal(final_phi, initial_phi), "evolution path frozen")
    solver.check_collective(alouette.rank() != 0 or
                            not np.array_equal(final_T, initial_T), "heat path frozen")
    np.testing.assert_array_equal(result["T_old"], first["T"])
    refused(solver, solver.prepare_heat)
    solver.save_checkpoint(str(root / "python.h5"))
    solver.load_checkpoint(str(cpp_final))
    same(result, solver.snapshot_local())  # full fields and histories, BIT-identical
    solver.load_checkpoint(str(root / "python.h5"))
    same(result, solver.snapshot_local())
    solver.step()
    continued = solver.snapshot_local()
    solver.restore_state_local(result)
    solver.step()
    same(continued, solver.snapshot_local())
    out = alouette.BoundaryPoreOutput(str(root / "evolved"), "pore_bc", solver)
    out.write()
    # Force a genuine Newton refusal at the cap; no accepted/history byte changes.
    fail = controls()
    fail.newton_max_iter = 1
    fail.newton_rtol, fail.newton_atol = 0, 1e-30
    broken = alouette.BoundaryPoreSolver(g, model, fail)
    broken.restore_state_local(initial)
    refused(broken, broken.step)
    # A mismatched fingerprint must fail transactionally too.
    refused(broken, lambda: broken.load_checkpoint(str(root / "seed.h5")))


def worker(args):
    alouette.init()
    root = Path(args.root)
    if args.worker == "contract":
        contract(root)
    elif args.worker == "evolve":
        evolve(root, root / "cpp.h5")
    elif args.worker == "cross":
        # Read Python np>1 output on np=1, then compare C++ np=1 within MPI
        # reduction/solve roundoff (same-np comparisons above are bit-exact).
        g = alouette.BoundaryGrid(16, 30, 1e-4, 6e-4)
        model = alouette.PoreMigration(model_params())
        s = alouette.BoundaryPoreSolver(g, model, controls())
        s.load_checkpoint(str(root / "python.h5"))
        cross = s.snapshot_local()
        s.save_checkpoint(str(root / "serial_copy.h5"))
        s.load_checkpoint(str(root / "serial_copy.h5"))
        same(cross, s.snapshot_local())  # exact file crossing/round trip
        s.load_checkpoint(str(root / "serial_cpp.h5"))
        reference = s.snapshot_local()
        for name in cross:
            np.testing.assert_allclose(cross[name], reference[name], rtol=3e-12, atol=1e-13)
        del s
    gc.collect()
    alouette.finalize()
    # Grid value access too is guarded after teardown, but numpy copies survive.
    try:
        alouette.BoundaryGrid(8, 8, 1, 1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("grid constructed after finalize")
    print(f"PASS: boundary Python {args.worker}", flush=True)


def driver(args):
    script = Path(__file__).resolve()
    repo = script.parents[2]
    env = dict(os.environ, OMP_NUM_THREADS="1")

    def launch(cmd):
        result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=90)
        assert result.returncode == 0, (cmd, result.stdout, result.stderr)
        print(result.stdout, end="")

    def mpi_cmd(np, cmd):
        return [args.mpirun, "-np", str(np)] + cmd if np > 1 else cmd

    with tempfile.TemporaryDirectory(prefix="boundary_python_", dir=Path.cwd()) as tmp:
        root = Path(tmp)
        common = [args.cli, "boundary_pore_run", "--scheme", "joint-test6",
                  "--nx", "16", "--ny", "30", "--lx", "1e-4", "--ly", "6e-4",
                  "--radius", "1.25e-5", "--center-x-frac", "0.5",
                  "--center-y-frac", str(5 / 6), "--rhos-tilde", "5e-6",
                  "--dt", "1e-10", "--newton-atol", "1e-16", "--snapshot-every", "0"]
        launch(common + ["--steps", "0", "--out", str(root / "unprepared"),
                         "--checkpoint", str(root / "unprepared.h5")])
        launch(mpi_cmd(args.np, common + ["--steps", "0", "--prepare-heat", "1",
                         "--out", str(root / "seed"), "--checkpoint", str(root / "seed.h5")]))
        launch(common + ["--steps", "2", "--restart", str(root / "seed.h5"),
                         "--out", str(root / "serial_cpp"),
                         "--checkpoint", str(root / "serial_cpp.h5")])
        launch(mpi_cmd(args.np, common + ["--steps", "2", "--restart", str(root / "seed.h5"),
                         "--out", str(root / "cpp"), "--checkpoint", str(root / "cpp.h5")]))
        for mode in ("contract", "evolve"):
            launch(mpi_cmd(args.np, [sys.executable, str(script), "--worker", mode,
                                    "--root", str(root)]))
        launch([sys.executable, str(script), "--worker", "cross", "--root", str(root)])
        for output in ("contract", "evolved"):
            launch([str(repo / "scripts/verify_vti.sh"), str(root / output)])
        example = repo / "examples/18_boundary_pore/boundary_pore.py"
        example_out = root / "example"
        launch(mpi_cmd(args.np, [sys.executable, str(example), "2", "--out", str(example_out)]))
        launch([str(repo / "scripts/verify_vti.sh"), str(example_out)])
        manifest = json.loads((example_out / "run_manifest.json").read_text())
        assert manifest["diameter"] == 25e-6
        assert manifest["center_y_frac"] == 5 / 6
        assert manifest["nx"] == 40 and manifest["ny"] == 240
        launch([sys.executable, str(example), "--steps", "1", "--restart",
                str(example_out / "checkpoint.h5"), "--out", str(root / "restart")])
        # Existing paths are refused, not overwritten.
        result = subprocess.run(mpi_cmd(args.np, [sys.executable, str(example), "0",
                                "--out", str(example_out)]),
                                env=env, capture_output=True, text=True, timeout=90)
        assert result.returncode != 0 and "exists" in result.stderr, result.stderr
    print(f"PASS: native boundary-pore Python checks np={args.np}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("contract", "evolve", "cross"))
    parser.add_argument("--root")
    parser.add_argument("--cli")
    parser.add_argument("--mpirun")
    parser.add_argument("--np", type=int, default=1)
    args = parser.parse_args()
    worker(args) if args.worker else driver(args)
