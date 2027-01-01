# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
r"""
\file test_equation_boundary_frontends.py
\brief Frontend tests for P9 2D mixed-boundary FV lowering (CLI, Python, MPI).
\author Tommaso Barani
"""
import json
import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def _run(*args, fail=False):
    proc = subprocess.run(args, text=True, capture_output=True, timeout=60)
    if (proc.returncode != 0) != fail or proc.returncode < 0:
        raise AssertionError((args, proc.returncode, proc.stdout, proc.stderr))
    return proc.stdout + proc.stderr if fail else proc.stdout


def _vti_frames(out_dir):
    return [
        {
            arr.attrib["Name"]: list(map(float, arr.text.split()))
            for arr in ET.parse(path).findall(".//PointData/DataArray")
        }
        for path in sorted(Path(out_dir).rglob("*.vti"))
    ]


def _expect_raises(exc_types, fn, label):
    try:
        fn()
    except exc_types:
        return
    raise AssertionError(f"{label}: expected {exc_types} to be raised")


def _cosine_be_oracle(nx, ny, lx, ly, c_val, d_val, q_val, dt, steps,
                      mean0=1.2, amp0=0.7):
    hx = lx / nx
    hy = ly / ny
    sx = math.sin(math.pi / (2.0 * nx))
    sy = math.sin(math.pi / (2.0 * ny))
    lam_h = (4.0 / (hx * hx)) * sx * sx + (4.0 / (hy * hy)) * sy * sy
    decay = (1.0 / (1.0 + (dt * d_val / c_val) * lam_h)) ** steps
    mean_t = mean0 + (q_val / c_val) * (dt * steps)
    vals = []
    for j in range(ny):
        y = (j + 0.5) * hy
        cy = math.cos(math.pi * y / ly)
        for i in range(nx):
            x = (i + 0.5) * hx
            cx = math.cos(math.pi * x / lx)
            vals.append(mean_t + amp0 * decay * cx * cy)
    return vals


def _solve_tridiag(lower, diag, upper, rhs):
    n = len(diag)
    c_p = [0.0] * n
    d_p = [0.0] * n
    c_p[0] = upper[0] / diag[0]
    d_p[0] = rhs[0] / diag[0]
    for j in range(1, n):
        denom = diag[j] - lower[j] * c_p[j - 1]
        c_p[j] = (upper[j] / denom) if j + 1 < n else 0.0
        d_p[j] = (rhs[j] - lower[j] * d_p[j - 1]) / denom
    x = [0.0] * n
    x[-1] = d_p[-1]
    for j in range(n - 2, -1, -1):
        x[j] = d_p[j] - c_p[j] * x[j + 1]
    return x


def _lagged_1d_y_oracle(nx, ny, ly, c_val, dt, steps, diff_fn, u0_y):
    hy = ly / ny
    inv_hy2 = 1.0 / (hy * hy)
    u = list(u0_y)
    mass = c_val / dt
    for _ in range(steps):
        d = [diff_fn(val) for val in u]
        lower = [0.0] * ny
        diag = [mass] * ny
        upper = [0.0] * ny
        rhs = [mass * val for val in u]
        # Dirichlet 0 at bottom (j=0) and top (j=ny-1).
        diag[0] += 2.0 * d[0] * inv_hy2
        diag[-1] += 2.0 * d[-1] * inv_hy2
        for j in range(ny - 1):
            s = d[j] + d[j + 1]
            face = (2.0 * d[j] * d[j + 1] / s) if s > 0.0 else 0.0
            coeff = face * inv_hy2
            diag[j] += coeff
            upper[j] -= coeff
            lower[j + 1] -= coeff
            diag[j + 1] += coeff
        u = _solve_tridiag(lower, diag, upper, rhs)
    vals = []
    for j in range(ny):
        for _ in range(nx):
            vals.append(u[j])
    return vals


def _constant_spec(nx=8, ny=8, lx=2.0, ly=1.5, c_val=2.5, d_val=0.4,
                   q_val=3.0, dt=0.05, steps=4):
    kx = math.pi / lx
    ky = math.pi / ly
    return {
        "name": "boundary_const_prod",
        "domain": {"kind": "boundary_2d", "nx": nx, "ny": ny, "lx": lx, "ly": ly},
        "fields": {
            "u": {
                "history": True,
                "initialCondition": {
                    "kind": "expr",
                    "formula": f"1.2 + 0.7 * cos({kx:.17g}*x) * cos({ky:.17g}*y)",
                },
            }
        },
        "problems": [{
            "kind": "boundary_evolution",
            "name": "bv",
            "model": {
                "equationSystem": {
                    "version": 1,
                    "name": "const_prod",
                    "fields": [{"name": "u", "role": "evolved", "layout": "nonconserved"}],
                    "equations": [{
                        "target": "u",
                        "timeCoefficient": c_val,
                        "rhs": [
                            {"kind": "self_diffusion", "coefficient": d_val},
                            {"kind": "reaction", "expr": f"{q_val}"},
                        ],
                    }],
                }
            },
            "bcs": {"all": "insulated"},
            "solver_params": {"max_iter": 1000, "rtol": 1e-13, "atol": 1e-14},
        }],
        "coupling": {"scheme": "staggered", "dt": dt, "steps": steps},
        "outputs": {"dir": "out_const", "vti": {"every": 1, "initial": True}},
    }


def _lagged_renamed_spec(nx=4, ny=8, lx=1.0, ly=1.0, c_val=1.5, dt=0.02, steps=4):
    ky = math.pi / ly
    return {
        "name": "boundary_lagged_renamed",
        "domain": {"kind": "boundary_2d", "nx": nx, "ny": ny, "lx": lx, "ly": ly},
        "fields": {
            "phi": {
                "history": True,
                "initialCondition": {
                    "kind": "expr",
                    "formula": f"sin({ky:.17g}*y)",
                },
            }
        },
        "problems": [{
            "kind": "boundary_evolution",
            "name": "bv_lagged",
            "fields": {"u": "phi"},
            "model": {
                "equationSystem": {
                    "version": 1,
                    "name": "lagged_diff",
                    "fields": [{"name": "u", "role": "evolved", "layout": "nonconserved"}],
                    "derived": {"u_c": {"expr": "clamp(u, 0, 1)"}},
                    "equations": [{
                        "target": "u",
                        "timeCoefficient": c_val,
                        "rhs": [
                            {"kind": "self_diffusion", "coefficient": 0.2},
                            {"kind": "transport", "input": "u", "expr": "0.5 * u_c"},
                        ],
                    }],
                }
            },
            "bcs": {"x": "insulated", "y": [0.0, 0.0]},
            "solver_params": {"max_iter": 1000, "rtol": 1e-13, "atol": 1e-14},
        }],
        "coupling": {"scheme": "staggered", "dt": dt, "steps": steps},
        "outputs": {"dir": "out_lagged", "vti": {"every": 1, "initial": True}},
    }


def check_cli(cli, work):
    # 1. --describe composed: P8 keys intact + boundaryFv contract.
    discovery = json.loads(_run(cli, "--describe", "composed"))
    for key in ("syntax", "supportedRhsKinds", "supportedBulkLawKinds"):
        assert key in discovery, f"missing P8 discovery key {key}"
    bfv = discovery["boundaryFv"]
    assert "supportedSubset" in bfv
    assert bfv["execution"]["hostSupported"] is True
    assert bfv["execution"]["deviceSupported"] is False
    assert isinstance(bfv["execution"]["transferBoundary"], str)
    assert bfv["execution"]["transferBoundary"]
    assert isinstance(bfv["capabilityTable"], list) and bfv["capabilityTable"]
    assert "FE" in bfv["scopeNote"] and "SLOTH" in bfv["scopeNote"]

    # 2. Constant C * dt(u) = D * lap(u) + Q dry-run + full run.
    const_spec = _constant_spec()
    cfg = work / "const.json"
    out = work / "const_out"
    cfg.write_text(json.dumps(const_spec))
    dry = _run(cli, "run", str(cfg), "--out", str(out), "--dry-run")
    assert "boundary_fv" in dry.lower()
    assert not out.exists()

    _run(cli, "run", str(cfg), "--out", str(out))
    manifest = json.loads((out / "runManifest.json").read_text())
    assert manifest["execution"] == "host"
    prob = manifest["problems"][0]
    assert prob["execution"] == "host"
    assert prob.get("transferBoundary")
    assert prob.get("physicsDefinition")
    assert prob.get("fingerprint")
    plan = prob["equationSystem"]["boundaryFvPlan"]
    assert plan["formulation"] == "boundary_fv_plan_v1"
    assert math.isclose(plan["massScale"], 2.5, abs_tol=1e-15)
    assert math.isclose(plan["constantDiffusivity"], 0.4, abs_tol=1e-15)
    assert math.isclose(plan["constantReaction"], 3.0, abs_tol=1e-15)
    assert plan["execution"]["hostSupported"] is True
    gpu_compiled = plan["execution"]["deviceSupported"] is True
    if not gpu_compiled:
        assert "ALOUETTE_WITH_GPU=ON" in plan["execution"]["deviceRefusalReason"]

    frames = _vti_frames(out)
    assert len(frames) == 5
    for step, frame in enumerate(frames):
        expected = _cosine_be_oracle(8, 8, 2.0, 1.5, 2.5, 0.4, 3.0, 0.05, step)
        got = frame["u"]
        assert len(got) == len(expected)
        max_err = max(abs(a - b) for a, b in zip(got, expected, strict=True))
        assert max_err < 1e-9, f"const step {step} max_err={max_err}"

    # 3. Lagged D(u) with field rename map {"u": "phi"}.
    lag_spec = _lagged_renamed_spec()
    lag_cfg = work / "lagged.json"
    lag_out = work / "lagged_out"
    lag_cfg.write_text(json.dumps(lag_spec))
    _run(cli, "run", str(lag_cfg), "--out", str(lag_out), "--dry-run")
    assert not lag_out.exists()

    _run(cli, "run", str(lag_cfg), "--out", str(lag_out))
    lag_frames = _vti_frames(lag_out)
    assert len(lag_frames) == 5
    u0_y = [math.sin(math.pi * (j + 0.5) / 8.0) for j in range(8)]
    diff_fn = lambda u: 0.2 + 0.5 * min(1.0, max(0.0, u))
    for step, frame in enumerate(lag_frames):
        assert set(frame) == {"phi"}
        expected = _lagged_1d_y_oracle(4, 8, 1.0, 1.5, 0.02, step, diff_fn, u0_y)
        max_err = max(abs(a - b) for a, b in zip(frame["phi"], expected, strict=True))
        assert max_err < 1e-9, f"lagged step {step} max_err={max_err}"

    # 3b. Literal constant Dirichlet forms remain accepted (retention controls).
    for label, bcs in (
        ("number", {"x": "insulated", "y": {"dirichlet": 0.25}}),
        ("value", {"x": "insulated", "y": {"dirichlet": {"value": 0.25}}}),
    ):
        s = _constant_spec()
        s["problems"][0]["bcs"] = bcs
        ret_cfg = work / f"retention_{label}.json"
        ret_out = work / f"retention_{label}_out"
        ret_cfg.write_text(json.dumps(s))
        _run(cli, "run", str(ret_cfg), "--out", str(ret_out), "--dry-run")

    # 4. CLI refusal controls.
    bad_cfg = work / "bad.json"
    bad_out = work / "bad_out"

    # (a) periodic domain with boundary_evolution
    s = _constant_spec()
    s["domain"] = {"kind": "periodic", "nx": 8, "ny": 8, "nz": 1, "lx": 2.0, "ly": 1.5}
    bad_cfg.write_text(json.dumps(s))
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)

    # (b) 3D nz: 2 on boundary_2d
    s = _constant_spec()
    s["domain"]["nz"] = 2
    bad_cfg.write_text(json.dumps(s))
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)

    # (c) steady_conduction with model.equationSystem
    s = _constant_spec()
    s["problems"][0]["kind"] = "steady_conduction"
    bad_cfg.write_text(json.dumps(s))
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)

    # (d) --execution device/cuda on boundary_evolution with model.equationSystem
    bad_cfg.write_text(json.dumps(_constant_spec()))
    for alias in ("device", "cuda"):
        if gpu_compiled:
            dry_dev = _run(cli, "run", str(bad_cfg), "--out", str(bad_out),
                           "--execution", alias, "--dry-run")
            assert "execution = device" in dry_dev.lower() or "device" in dry_dev.lower()
        else:
            out = _run(cli, "run", str(bad_cfg), "--out", str(bad_out),
                       "--execution", alias, "--dry-run", fail=True)
            if "requires ALOUETTE_WITH_GPU=ON" not in out:
                assert "host-only" in out.lower(), (alias, out)

    # (e) --execution host --device-transport aware
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out),
         "--execution", "host", "--device-transport", "aware",
         "--dry-run", fail=True)

    # (f) missing / incomplete bcs
    s = _constant_spec()
    s["problems"][0].pop("bcs")
    bad_cfg.write_text(json.dumps(s))
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)

    s = _constant_spec()
    s["problems"][0]["bcs"] = {"x": "insulated"}
    bad_cfg.write_text(json.dumps(s))
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)

    # (g) mixed legacy keys (diffusivity) + model
    s = _constant_spec()
    s["problems"][0]["diffusivity"] = 0.4
    bad_cfg.write_text(json.dumps(s))
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)

    # (h) positional fields array ["u"]
    s = _constant_spec()
    s["problems"][0]["fields"] = ["u"]
    bad_cfg.write_text(json.dumps(s))
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)

    # (i) Cahn-Hilliard equation on boundary_evolution
    s = _constant_spec()
    s["problems"][0]["model"]["equationSystem"] = {
        "version": 1,
        "name": "ch_bad",
        "fields": [{
            "name": "u",
            "role": "evolved",
            "layout": "conserved",
        }],
        "equations": [{
            "target": "u",
            "timeCoefficient": 1.0,
            "rhs": [{
                "kind": "cahn_hilliard",
                "mobility": 0.1,
                "kappa": 0.1,
                "bulkLaw": {"kind": "symmetric_double_well", "scale": 1.0},
            }],
        }],
    }
    bad_cfg.write_text(json.dumps(s))
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)

    # (j) periodic solver_params (fft: r2c)
    s = _constant_spec()
    s["problems"][0]["solver_params"] = {"fft": "r2c"}
    bad_cfg.write_text(json.dumps(s))
    _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)

    # A y profile on vertical faces must not silently become the midpoint value.
    overlap = "overlapping boundary conditions"
    for bcs, reason in (
        ({"x": {"dirichlet": {"expr": "y"}}, "y": "insulated"},
         "nonconstant dirichlet coefficient"),
        ({"all": "insulated", "x": [0.0, 1.0]}, overlap),
        ({"x": "insulated", "xmin": "insulated", "y": "insulated"}, overlap),
        ({"x": "insulated", "y": [0.0, 0.0], "ymax": {"dirichlet": 0.0}}, overlap),
    ):
        s = _constant_spec(lx=1.0, ly=1.0)
        s["problems"][0]["bcs"] = bcs
        bad_cfg.write_text(json.dumps(s))
        out = _run(cli, "run", str(bad_cfg), "--out", str(bad_out), "--dry-run", fail=True)
        assert reason in out.lower(), out

    assert not bad_out.exists()


def _make_const_system(al):
    sys_b = al.EquationSystem("py_const_prod")
    sys_b.addField("u", al.FieldLayout.Nonconserved)
    sys_b.addEquation(
        al.heat("u", 2.5, 0.4).add(al.reaction("3.0"))
    )
    return sys_b


def _make_lagged_system(al):
    sys_b = al.EquationSystem("py_lagged")
    sys_b.addField("u", al.FieldLayout.Nonconserved)
    sys_b.addDerived("u_c", "clamp(u, 0, 1)")
    sys_b.addEquation(
        al.Equation("u", 1.5)
        .add(al.selfDiffusion(0.2))
        .add(al.transport("u", "0.5 * u_c"))
    )
    return sys_b


def _make_ch_system(al):
    sys_b = al.EquationSystem("py_ch")
    sys_b.addField("c", al.FieldLayout.Conserved, 0.0, 0.1)
    sys_b.addBulkEnergy(al.doubleWellSymmetric("f", "c", 1.0))
    sys_b.addEquation(al.cahnHilliard("c", 0.1, 0.1, "f"))
    return sys_b


def check_python():
    import numpy as np
    import alouette as al

    # Pre-init pure lowering and capability table checks.
    sys_b = _make_const_system(al)
    resolved = al.resolve(sys_b)
    p_sys = al.lowerBoundaryFv(sys_b)
    p_res = al.lowerBoundaryFv(resolved)
    assert p_sys.planJson() == p_res.planJson()
    assert "boundary_fv(" in p_sys.planSummary()
    plan_doc = json.loads(p_sys.planJson())
    assert plan_doc["formulation"] == "boundary_fv_plan_v1"
    assert p_sys.execution.host_supported is True
    gpu_compiled = bool(al.deviceCapabilities().get("compiled", False))
    assert p_sys.execution.device_supported is gpu_compiled
    assert math.isclose(p_sys.mass_scale, 2.5, abs_tol=1e-15)
    assert math.isclose(p_sys.constant_diffusivity, 0.4, abs_tol=1e-15)
    assert math.isclose(p_sys.constant_reaction, 3.0, abs_tol=1e-15)

    cap_table = al.boundaryFvCapabilityTable()
    assert cap_table
    cap_json = json.loads(al.boundaryFvCapabilityTableJson())
    assert isinstance(cap_json, list) and len(cap_json) == len(cap_table)

    with al.session():
        nx, ny, lx, ly = 8, 8, 2.0, 1.5
        dt, steps = 0.05, 4
        bgrid = al.BoundaryGrid(nx, ny, lx, ly)
        state = al.FieldState(bgrid)
        state.addField("u", with_history=True)
        kx = math.pi / lx
        ky = math.pi / ly
        ic_params = al.Parameters()
        ic_params.setDouble("kx", kx)
        ic_params.setDouble("ky", ky)
        ic = al.ExprCoefficient("1.2 + 0.7 * cos(kx * x) * cos(ky * y)", ic_params)
        state.initializeField("u", ic, 0.0)

        bcs = [al.BoundaryCondition.insulated(al.BoundarySide.All)]
        params = al.Parameters()
        params.setInt("max_iter", 1000)
        params.setDouble("rtol", 1e-13)
        params.setDouble("atol", 1e-14)
        prob = al.assembleBoundaryFv(sys_b, bgrid, bcs, solver_params=params)
        assert prob.requiresHostResidency() is True

        coupling = al.StaggeredCoupling()
        coupling.addProblem(prob)
        coupling.initialize(state)
        t = 0.0
        for _ in range(steps):
            rep = coupling.execute(state, t, dt)
            assert rep.converged
            t += dt

        expected = np.array(
            _cosine_be_oracle(nx, ny, lx, ly, 2.5, 0.4, 3.0, dt, steps)
        ).reshape((1, ny, nx))
        np.testing.assert_allclose(state.fieldSnapshot("u"), expected, atol=1e-9, rtol=0.0)

        # Python refusal/device control.
        if gpu_compiled:
            dev_prob = al.assembleBoundaryFv(sys_b, bgrid, bcs, execution="device")
            assert dev_prob.execution() == "device"
            del dev_prob
        else:
            _expect_raises(
                ValueError,
                lambda: al.assembleBoundaryFv(sys_b, bgrid, bcs, execution="device"),
                "assembleBoundaryFv execution='device'",
            )
        _expect_raises(
            ValueError,
            lambda: al.assembleBoundaryFv(_make_ch_system(al), bgrid, bcs),
            "assembleBoundaryFv Cahn-Hilliard",
        )
        _expect_raises(
            ValueError,
            lambda: al.assembleBoundaryFv(sys_b, bgrid, []),
            "assembleBoundaryFv missing BCs",
        )
        pgrid = al.Grid(nx=8, ny=8, lx=2.0, ly=1.5)
        _expect_raises(
            (TypeError, ValueError),
            lambda: al.assembleBoundaryFv(sys_b, pgrid, bcs),
            "assembleBoundaryFv periodic Grid",
        )
        # P9 safe subset: nonconstant Dirichlet coefficients and overlapping
        # faces are refused; literal constants remain accepted.
        varying = al.ExprCoefficient("0.1 * x + 0.2 * y")
        _expect_raises(
            ValueError,
            lambda: al.assembleBoundaryFv(sys_b, bgrid, [
                al.BoundaryCondition.insulated(al.BoundarySide.XBoth),
                al.BoundaryCondition.dirichlet(al.BoundarySide.YBoth, varying),
            ]),
            "assembleBoundaryFv nonconstant Dirichlet coefficient on y",
        )
        _expect_raises(
            ValueError,
            lambda: al.assembleBoundaryFv(sys_b, bgrid, [
                al.BoundaryCondition.insulated(al.BoundarySide.All),
                al.BoundaryCondition.insulated(al.BoundarySide.XBoth),
            ]),
            "assembleBoundaryFv overlapping faces (all + x)",
        )
        _expect_raises(
            ValueError,
            lambda: al.assembleBoundaryFv(sys_b, bgrid, [
                al.BoundaryCondition.insulated(al.BoundarySide.XBoth),
                al.BoundaryCondition.dirichlet(al.BoundarySide.YBoth, 0.0),
                al.BoundaryCondition.dirichlet(al.BoundarySide.YMin, 0.0),
            ]),
            "assembleBoundaryFv overlapping faces (y + ymin)",
        )
        prob_literal = al.assembleBoundaryFv(sys_b, bgrid, [
            al.BoundaryCondition.insulated(al.BoundarySide.XBoth),
            al.BoundaryCondition.dirichlet(al.BoundarySide.YBoth, 0.0),
        ], solver_params=params)
        prob_const = al.assembleBoundaryFv(sys_b, bgrid, [
            al.BoundaryCondition.insulated(al.BoundarySide.XBoth),
            al.BoundaryCondition.dirichlet(
                al.BoundarySide.YBoth, al.ConstantCoefficient(0.0)),
        ], solver_params=params)
        del varying, prob_literal, prob_const
        del coupling, prob, state, pgrid, bgrid


def check_python_mpi():
    import numpy as np
    import alouette as al

    with al.session():
        nx, ny, lx, ly = 8, 8, 2.0, 1.5
        dt, steps = 0.05, 4
        bgrid = al.BoundaryGrid(nx, ny, lx, ly)
        y0 = bgrid.localY0()
        lny = bgrid.localNy()
        params = al.Parameters()
        params.setInt("max_iter", 1000)
        params.setDouble("rtol", 1e-13)
        params.setDouble("atol", 1e-14)

        # 1. Constant C*dt(u) = D*lap(u) + Q
        sys_const = _make_const_system(al)
        state = al.FieldState(bgrid)
        state.addField("u", with_history=True)
        kx = math.pi / lx
        ky = math.pi / ly
        ic_params = al.Parameters()
        ic_params.setDouble("kx", kx)
        ic_params.setDouble("ky", ky)
        ic = al.ExprCoefficient("1.2 + 0.7 * cos(kx * x) * cos(ky * y)", ic_params)
        state.initializeField("u", ic, 0.0)
        bcs_all = [al.BoundaryCondition.insulated(al.BoundarySide.All)]
        prob = al.assembleBoundaryFv(sys_const, bgrid, bcs_all, solver_params=params)
        assert prob.requiresHostResidency() is True
        coupling = al.StaggeredCoupling()
        coupling.addProblem(prob)
        coupling.initialize(state)
        t = 0.0
        for _ in range(steps):
            assert coupling.execute(state, t, dt).converged
            t += dt
        full_const = np.array(
            _cosine_be_oracle(nx, ny, lx, ly, 2.5, 0.4, 3.0, dt, steps)
        ).reshape((1, ny, nx))
        np.testing.assert_allclose(
            state.fieldSnapshot("u"), full_const[:, y0:y0 + lny, :], atol=1e-9, rtol=0.0
        )

        # 2. Lagged D(u) = 0.2 + 0.5 * clamp(u, 0, 1)
        sys_lag = _make_lagged_system(al)
        lag_state = al.FieldState(bgrid)
        lag_state.addField("u", with_history=True)
        lag_params = al.Parameters()
        lag_params.setDouble("ky", math.pi / ly)
        lag_ic = al.ExprCoefficient("sin(ky * y)", lag_params)
        lag_state.initializeField("u", lag_ic, 0.0)
        bcs_dir = [
            al.BoundaryCondition.insulated(al.BoundarySide.XBoth),
            al.BoundaryCondition.dirichlet(al.BoundarySide.YBoth, 0.0),
        ]
        lag_prob = al.assembleBoundaryFv(sys_lag, bgrid, bcs_dir, solver_params=params)
        assert lag_prob.requiresHostResidency() is True
        lag_coupling = al.StaggeredCoupling()
        lag_coupling.addProblem(lag_prob)
        lag_coupling.initialize(lag_state)
        t = 0.0
        for _ in range(steps):
            assert lag_coupling.execute(lag_state, t, 0.02).converged
            t += 0.02
        u0_y = [math.sin(math.pi * (j + 0.5) / ny) for j in range(ny)]
        diff_fn = lambda u: 0.2 + 0.5 * min(1.0, max(0.0, u))
        full_lag = np.array(
            _lagged_1d_y_oracle(nx, ny, ly, 1.5, 0.02, steps, diff_fn, u0_y)
        ).reshape((1, ny, nx))
        np.testing.assert_allclose(
            lag_state.fieldSnapshot("u"), full_lag[:, y0:y0 + lny, :], atol=1e-9, rtol=0.0
        )
        del lag_coupling, lag_prob, lag_state, coupling, prob, state, bgrid


def main():
    mode = sys.argv[1]
    if mode == "python_mpi":
        check_python_mpi()
    elif mode == "python":
        check_python()
    elif mode == "cli":
        with tempfile.TemporaryDirectory() as tmp:
            check_cli(sys.argv[2], Path(tmp))
    elif mode == "all":
        with tempfile.TemporaryDirectory() as tmp:
            check_cli(sys.argv[2], Path(tmp))
        check_python()
    else:
        raise SystemExit(f"unknown mode '{mode}' (expected cli, python, python_mpi, all)")


if __name__ == "__main__":
    main()
