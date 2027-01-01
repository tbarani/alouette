# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
## \file
# \brief Cross-check full definitions, field snapshots and balances for example 17.
# \author Tommaso Barani
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/17_composable_equations"


def run(*args, fail=False):
    p = subprocess.run(args, text=True, capture_output=True, timeout=30)
    if (p.returncode != 0) != fail or p.returncode < 0:
        raise AssertionError((args, p.returncode, p.stdout, p.stderr))
    return p.stdout + p.stderr if fail else p.stdout


def frames(out):
    return [{a.attrib["Name"]: list(map(float, a.text.split()))
             for a in ET.parse(path).findall(".//PointData/DataArray")}
            for path in sorted(out.rglob("*.vti"))]


def check_cli(cli, work, backend):
    original = json.loads((EXAMPLE / "driven.json").read_text())
    discovery = json.loads(run(cli, "--describe", "composed"))
    heat = json.loads((EXAMPLE / "heat.json").read_text())
    assert discovery["syntax"] == heat["problems"][0]["model"]["equationSystem"]
    assert set(discovery["supportedRhsKinds"]) == {
        "self_diffusion", "biharmonic", "reaction", "transport",
        "scaled_laplacian", "bulk_derivative",
        "scaled_laplacian_bulk_derivative", "cahn_hilliard", "allen_cahn",
    }
    assert set(discovery["supportedBulkLawKinds"]) == {
        "double_well_zero_one", "symmetric_double_well", "multi_phase_barrier",
    }
    # Host remains the default when --execution is omitted.
    default_out = work / "heat_default"
    run(cli, "run", EXAMPLE / "heat.json", "--out", default_out)
    default_manifest = json.loads((default_out / "runManifest.json").read_text())
    assert default_manifest["execution"] == "host"
    assert default_manifest["problems"][0]["execution"] == "host"
    assert default_manifest["problems"][0]["transport"] == "staged"
    assert default_manifest["outputs"]["checkpointMode"] == "none"

    cfg = work / "run.json"
    out = work / "out"
    checkpoint = work / "state.h5"
    original["outputs"]["checkpoint"] = {"path": str(checkpoint), "every": 1}
    cfg.write_text(json.dumps(original))
    cmd = (cli, "run", cfg, "--out", out, "--execution", backend)
    key = "problems.0.model.equationSystem.parameters.rate"
    report = run(*cmd, "--dry-run", "--set", key + "=0.03")
    assert "0.03" in report and "densityGroups" in report and "capabilities" in report
    assert not out.exists() and not checkpoint.exists()
    if backend == "host" and '"deviceCompiled": false' in report:
        run(cli, "run", cfg, "--out", out, "--execution", "device", "--dry-run", fail=True)
    run(cli, "run", cfg, "--out", out, "--execution", "host",
        "--device-transport", "aware", "--dry-run", fail=True)
    run(*cmd, "--dry-run", "--set", key + "=bad", fail=True)
    cfg.write_text(json.dumps(original).replace('"rate":', '"rate": 2, "rate":'))
    assert "duplicate key" in run(*cmd, "--dry-run", fail=True)
    for edit in (
        lambda s: s["fields"].pop("T"),
        lambda s: s["problems"][0]["model"].update(plugin="missing"),
        lambda s: s["problems"][0]["model"].update(jit_spec={}),
        lambda s: s["problems"][0]["model"]["equationSystem"].update(version=2),
        lambda s: s["problems"][0]["model"]["equationSystem"].update(typo=1),
        lambda s: s["problems"][0].update(path="other.so"),
        lambda s: s["problems"][0].update(jit_spec={}),
        lambda s: s.update(parameters={"rate": 1}),
        lambda s: s["outputs"]["vti"].update(initial=1),
        lambda s: s["problems"][0].update(fields={"T": "c", "c": "c"}),
        lambda s: s["problems"][0].update(model_params={"rate": 1}),
        lambda s: s["problems"][0].update(scheme="AdamsBashforthMoulton",
                                          integratorParams={"order": 9}),
        lambda s: s["problems"][0].update(integratorParams={"substeps": 0}),
        lambda s: s["problems"][0].update(integratorParams={"fft": "c2c"},
                                          solver_params={"fft": "r2c"}),
        lambda s: s["problems"][0].update(integratorParams={"transport": "aware"}),
        lambda s: s["problems"][0].update(fields=["T", "c"]),
    ):
        spec = json.loads(json.dumps(original))
        edit(spec)
        cfg.write_text(json.dumps(spec))
        if (backend == "device" and
                spec["problems"][0].get("integratorParams", {}).get("transport") == "aware"):
            run(cli, "run", cfg, "--out", out, "--execution", "host",
                "--dry-run", fail=True)
        else:
            run(*cmd, "--dry-run", fail=True)
    assert not out.exists() and not checkpoint.exists()
    renamed = json.loads(json.dumps(original))
    renamed["fields"]["temperature"] = renamed["fields"].pop("T")
    renamed["problems"][0]["fields"] = {"c": "c", "T": "temperature"}
    renamed["outputs"]["vti"]["every"] = 2
    cfg.write_text(json.dumps(renamed))
    run(cli, "run", cfg, "--out", work / "mapped", "--execution", backend)
    mapped = frames(work / "mapped")
    assert len(mapped) == 3 and set(mapped[0]) == {"c", "temperature"}
    assert abs(sum(mapped[1]["c"]) / 256 - 0.20012) < 2e-12
    cfg.write_text(json.dumps(original))
    run(*cmd, "--steps", "2")
    saved = checkpoint.read_bytes()
    restart = (cli, "run", cfg, "--restart", checkpoint, "--execution", backend, "--steps", "2")
    run(*restart, "--out", work / "bad", "--set", key + "=0.03", fail=True)
    cfg.write_text(json.dumps(renamed))
    run(*restart, "--out", work / "bad_map", fail=True)
    cfg.write_text(json.dumps(original))
    assert saved == checkpoint.read_bytes()
    run(*restart, "--out", work / "continued")
    run(cli, "run", cfg, "--out", work / "full", "--execution", backend)
    resumed, full = frames(work / "continued"), frames(work / "full")
    assert len(resumed) == 3 and len(full) == 5
    for field in ("T", "c"):
        assert max(abs(x-y) for x, y in zip(resumed[-1][field], full[-1][field],
                                             strict=True)) < 2e-12

    # Assembled ABM exact checkpoint continuation + dt/order mismatch refusals.
    abm_spec = json.loads(json.dumps(original))
    abm_spec["problems"][0]["scheme"] = "AdamsBashforthMoulton"
    abm_spec["problems"][0]["integratorParams"] = {"order": 3, "correctors": 1}
    abm_ckpt = work / "abm_state.h5"
    abm_spec["outputs"]["checkpoint"] = {"path": str(abm_ckpt), "every": 1}
    abm_cfg = work / "abm_run.json"
    abm_cfg.write_text(json.dumps(abm_spec))
    abm_cmd = (cli, "run", abm_cfg, "--execution", backend)
    run(*abm_cmd, "--out", work / "abm_part1", "--steps", "3")
    abm_restart = (cli, "run", abm_cfg, "--restart", abm_ckpt,
                   "--execution", backend, "--steps", "2")
    run(*abm_restart, "--out", work / "abm_bad_dt", "--dt", "0.02", fail=True)
    abm_bad_ord = json.loads(json.dumps(abm_spec))
    abm_bad_ord["problems"][0]["integratorParams"] = {"order": 2, "correctors": 1}
    abm_bad_cfg = work / "abm_bad_ord.json"
    abm_bad_cfg.write_text(json.dumps(abm_bad_ord))
    run(cli, "run", abm_bad_cfg, "--restart", abm_ckpt, "--execution", backend,
        "--steps", "2", "--out", work / "abm_bad_ord_out", fail=True)
    run(*abm_restart, "--out", work / "abm_continued")
    run(*abm_cmd, "--out", work / "abm_full", "--steps", "5")
    abm_res, abm_full = frames(work / "abm_continued"), frames(work / "abm_full")
    assert len(abm_res) == 3 and len(abm_full) == 6
    for field in ("T", "c"):
        assert max(abs(x - y) for x, y in zip(abm_res[-1][field], abm_full[-1][field],
                                              strict=True)) < 2e-12


def parity(cli, cpp, work, backend):
    import numpy as np
    direct = json.loads(run(cpp, backend))
    cases = {}
    for name in ("heat", "driven"):
        out = work / name
        run(cli, "run", EXAMPLE / (name + ".json"), "--out", out, "--execution", backend)
        manifest = json.loads((out / "runManifest.json").read_text())
        assert manifest["execution"] == backend and manifest["buildInfo"]["fft"]
        problem = manifest["problems"][0]
        assert problem["execution"] == backend and problem["transport"] == "staged"
        assert problem["fft"] == "r2c" and problem["scheme"] == "StabilizedSemiImplicit"
        assert problem["equationSystem"]["plan"]["execution"]["hostSupported"]
        cases[name] = {"physics": manifest["problems"][0]["physicsDefinition"],
                       "frames": frames(out),
                       "execution": problem["execution"],
                       "deviceCompiled": problem["equationSystem"]["plan"]["execution"]["deviceCompiled"]}
    if backend == "host" and not cases["heat"]["deviceCompiled"]:
        # Verify clean non-zero exit (no SIGABRT) when device is requested on CPU build.
        run(cpp, "device", fail=True)
    # Start MPI only after the standalone processes have exited.
    sys.path.insert(0, str(EXAMPLE))
    import equation_frontends as example
    if backend == "device":
        from mpi4py import MPI
        assert MPI.Is_initialized()
    with example.al.session(device=backend == "device"):
        for name, result in cases.items():
            python = example.solve(name, backend)
            assert direct[name]["execution"] == result["execution"] == python["execution"] == backend
            assert direct[name]["transport"] == python["transport"] == "staged"
            assert direct[name]["physics"] == result["physics"] == python["physics"]
            assert len(result["frames"]) == 5
            for i, frame in enumerate(result["frames"]):
                for other in (direct[name], python):
                    expected = other["frames"][i]
                    assert frame.keys() == expected.keys()
                    for field in expected:
                        np.testing.assert_allclose(frame[field], expected[field], atol=2e-12, rtol=0)
                mean = np.mean(frame["u" if name == "heat" else "c"])
                target = 0.2 if name == "heat" else 0.8 - 0.6 * (1 - 0.01 * 0.02)**i
                np.testing.assert_allclose(mean, target, atol=2e-12, rtol=0)
        if backend == "device":
            import gc
            al = example.al
            driven_spec = json.loads((EXAMPLE / "driven.json").read_text())
            driven_inner = driven_spec["problems"][0]["model"]["equationSystem"]
            model = al.assembleSpectral(al.equationSystemFromJson(json.dumps(driven_inner)))
            grid = al.Grid(nx=16, ny=16, lx=16.0, ly=16.0)
            # Host remains the default even on a GPU build.
            host_solver = al.Solver(grid, model, 0.01)
            assert host_solver.execution() == "host"
            assert host_solver.transport() == "staged"
            host_prob = al.SpectralEvolutionProblem("host_def", grid)
            assert host_prob.execution() == "host"
            assert host_prob.transport() == "staged"
            del host_solver, host_prob

            # Device Solver: refuse device pointer view, verify snapshot/gather & OutputSeries copy.
            c_slot = model.fieldSlot("c")
            t_slot = model.fieldSlot("T")
            dev_solver = al.Solver(grid, model, 0.01, device="device")
            assert dev_solver.execution() == "device"
            assert dev_solver.transport() == "staged"
            c0 = np.tile(0.2 + 0.1 * np.cos(np.pi * np.arange(16) / 8.0), (1, 16, 1))
            t0 = np.full((1, 16, 16), 0.8)
            dev_solver.setField(c_slot, c0)
            dev_solver.setField(t_slot, t0)
            try:
                dev_solver.field(0)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Device Solver.field(0) did not refuse")
            dev_solver.step()
            snap = dev_solver.snapshot(c_slot)
            gathered = dev_solver.gather(c_slot)
            assert snap.shape == (1, 16, 16)
            np.testing.assert_allclose(snap, gathered, atol=0.0, rtol=0.0)
            series_dir = work / "dev_py_vti"
            series = al.OutputSeries(str(series_dir), "dev", dev_solver)
            series.add("c", c_slot)
            series.write(dev_solver.time())
            vti_frames = frames(series_dir)
            assert len(vti_frames) == 1
            np.testing.assert_allclose(vti_frames[0]["c"], snap.ravel(), atol=2e-12, rtol=0.0)
            del series, dev_solver, model

            # Device SpectralEvolutionProblem checkpoint save/load and mismatch refusal.
            def make_heat_model(diff):
                sys_b = al.EquationSystem("dev_ckpt_heat")
                sys_b.addField("u", al.FieldLayout.Conserved)
                sys_b.addEquation(al.Equation("u").add(al.selfDiffusion(diff)))
                return al.assembleSpectral(sys_b)

            params = al.Parameters()
            params.setStr("fft", "r2c")
            state = al.FieldState.periodic(grid, fft="r2c", device="device")
            state.addField("u", with_history=True)
            state.initializeField("u", al.ConstantCoefficient(0.3), 0.0)
            prob = al.SpectralEvolutionProblem("dev_ckpt", grid, device="device")
            assert prob.execution() == "device"
            assert prob.transport() == "staged"
            prob.setTimeIntegrator("StabilizedSemiImplicit", params)
            prob.setModel(make_heat_model(0.4))
            prob.initialize(state)
            assert prob.solve(state, 0.0, 1e-4).converged
            ckpt_path = str(work / "dev_state.h5")
            prob.saveStateCheckpoint(ckpt_path, state)
            assert prob.solve(state, 1e-4, 1e-4).converged
            expected_u = state.fieldSnapshot("u").copy()

            state2 = al.FieldState.periodic(grid, fft="r2c", device="device")
            state2.addField("u", with_history=True)
            state2.initializeField("u", al.ConstantCoefficient(0.0), 0.0)
            prob2 = al.SpectralEvolutionProblem("dev_ckpt", grid, device="device")
            prob2.setTimeIntegrator("StabilizedSemiImplicit", params)
            prob2.setModel(make_heat_model(0.4))
            prob2.loadStateCheckpoint(ckpt_path, state2)
            assert prob2.solve(state2, 1e-4, 1e-4).converged
            np.testing.assert_allclose(state2.fieldSnapshot("u"), expected_u,
                                       atol=2e-12, rtol=0.0)

            other = al.SpectralEvolutionProblem("dev_ckpt", grid, device="device")
            other.setTimeIntegrator("StabilizedSemiImplicit", params)
            other.setModel(make_heat_model(0.9))
            state2.initializeField("u", al.ConstantCoefficient(-0.75), 0.0)
            before = state2.fieldSnapshot("u").copy()
            try:
                other.loadStateCheckpoint(ckpt_path, state2)
            except RuntimeError as error:
                assert "checkpoint identity mismatch" in str(error)
            else:
                raise AssertionError("Device checkpoint mismatch was accepted")
            np.testing.assert_array_equal(state2.fieldSnapshot("u"), before)
            del other, prob2, state2, prob, state, grid
            gc.collect()


def distributed(device):
    from mpi4py import MPI
    import numpy as np
    sys.path.insert(0, str(EXAMPLE))
    import equation_frontends as example
    with example.al.session(device=device, allow_shared_gpu=device):
        result = example.solve("driven", "device" if device else "host")
        assert result["execution"] == ("device" if device else "host")
        assert result["transport"] == "staged"
        for i, frame in enumerate(result["frames"]):
            if MPI.COMM_WORLD.rank == 0:
                assert len(frame["c"]) == 256
                np.testing.assert_allclose(frame["T"], 0.8, atol=2e-12, rtol=0)
                np.testing.assert_allclose(np.mean(frame["c"]), 0.8 - 0.6 * 0.9998**i,
                                           atol=2e-12, rtol=0)
            else:
                assert not frame


if __name__ == "__main__" and sys.argv[1] == "mpi":
    distributed("device" in sys.argv)
elif __name__ == "__main__":
    mode, exe, *rest = sys.argv[1:]
    execution = "device" if mode == "device" else "host"
    with tempfile.TemporaryDirectory() as tmp:
        if mode != "parity":
            check_cli(exe, Path(tmp), execution)
        if mode != "cli":
            parity(exe, rest[0], Path(tmp), execution)
