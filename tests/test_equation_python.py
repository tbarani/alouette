# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
r"""
\file test_equation_python.py
\brief Contract tests for the P8c composable-equation Python bindings.
\author Tommaso Barani

Covers the JSON runtime converter (equationSystemFromJson /
normalizeEquationJson / equationPlanJson), the direct builders, the recipe
factories, the resolver, and the owning assembleSpectral -> SpectralModel
assembly, plus ownership (temporary builder destruction, gc.collect(),
rebinding), solver/problem session lifecycle, communicator MPI behaviour and
refusal contracts.

Run serially (ctest eq.python) or under mpiexec -np 2: the MPI sections
(collective agreement, coordinated mismatch refusal, subcommunicator
lifetime) activate only when alouette.size() > 1 and otherwise print a skip
note. Every rank runs the same calls; only the use of return values branches
on rank (SPMD call ordering).
"""
import gc
import json
import math
import os
import shutil
import tempfile
import weakref
from pathlib import Path

import numpy as np

import alouette

try:
    from mpi4py import MPI
except ImportError:
    MPI = None

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "17_composable_equations"


def _inner(name):
    """Return the inner equationSystem object of example 17's <name>.json."""
    spec = json.loads((EXAMPLE / (name + ".json")).read_text())
    return spec["problems"][0]["model"]["equationSystem"]


HEAT = _inner("heat")
DRIVEN = _inner("driven")


def _expect_raises(exc_type, fn, label):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} to be raised")


def _build_driven_direct(rate=0.02):
    """Mirror examples/17_composable_equations/equation_frontends.cxx."""
    system = alouette.EquationSystem("driven")
    system.setParameter("rate", rate)
    system.addField("c", alouette.FieldLayout.Conserved, 0.0, 0.15)
    system.addInput("T", alouette.FieldLayout.Nonconserved)
    system.addBulkEnergy(alouette.doubleWellSymmetric("f_c", "c", 1.0))
    system.addEquation(
        alouette.cahnHilliard("c", 0.6, 0.15, "f_c").add(
            alouette.reaction("rate*(T-c)")
        )
    )
    return system


def _build_heat_direct(diffusivity=0.4, name="heat"):
    """Mirror the heat branch of examples/17_composable_equations/equation_frontends.cxx."""
    system = alouette.EquationSystem(name)
    system.addField("u", alouette.FieldLayout.Conserved)
    system.addEquation(alouette.Equation("u").add(alouette.selfDiffusion(diffusivity)))
    return system


def _test_pre_init_refusals():
    """Pure construction needs no runtime; MPI/Kokkos entry points refuse."""
    system = alouette.equationSystemFromJson(json.dumps(HEAT))
    resolved = alouette.resolve(system)
    model = alouette.assembleSpectral(system)
    assert model.fieldSlot("u") == 0
    grid = alouette.Grid(nx=8, ny=8, lx=1.0, ly=1.0)
    _expect_raises(RuntimeError, lambda: alouette.rank(), "rank() before init")
    _expect_raises(RuntimeError, lambda: alouette.size(), "size() before init")
    _expect_raises(RuntimeError, lambda: alouette.Solver(grid, model, 0.01),
                   "Solver before init")
    _expect_raises(RuntimeError,
                   lambda: alouette.SpectralEvolutionProblem("p", grid),
                   "SpectralEvolutionProblem before init")
    _expect_raises(RuntimeError,
                   lambda: alouette.verifyCollectiveAgreement(resolved),
                   "verifyCollectiveAgreement before init")


def _test_json_converter_roundtrip():
    text = json.dumps(DRIVEN)
    system = alouette.equationSystemFromJson(text)
    assert system.name() == "driven"
    assert sorted(f.name for f in system.fields()) == ["T", "c"]
    assert system.parameters() == {"rate": 0.02}

    normalized = alouette.normalizeEquationJson(text)
    assert alouette.normalizeEquationJson(normalized) == normalized
    json.loads(normalized)

    raw = alouette.resolve(alouette.equationSystemFromJson(text))
    roundtrip = alouette.resolve(alouette.equationSystemFromJson(normalized))
    assert raw.physicsDefinition() == roundtrip.physicsDefinition()
    assert raw == roundtrip
    assert raw.equivalentPhysics(roundtrip)

    definition = json.loads(raw.physicsDefinition())
    assert definition["formulation"] == "equation_system_v1"
    assert definition["name"] == "driven"

    plan = json.loads(alouette.equationPlanJson(raw))
    assert isinstance(plan, (dict, list)) and plan


def _test_direct_builders_and_resolver():
    system = _build_heat_direct(0.4)
    resolved = alouette.resolve(system)
    assert resolved.name() == "heat"
    assert resolved.nFields() == 1
    assert resolved.nEvolved() == 1
    assert resolved.nInputs() == 0
    assert resolved.nNonconserved() == 0
    assert resolved.nConserved() == 1
    assert resolved.fieldSlot("u") == 0
    assert resolved.fieldName(0) == "u"
    assert resolved.slotToName() == ["u"]
    assert resolved.nameToSlot() == {"u": 0}
    assert resolved.field("u").layout == alouette.FieldLayout.Conserved
    assert not resolved.field("u").isFrozen()
    assert resolved.field(0).name == "u"

    model = alouette.assembleSpectral(system)
    model2 = alouette.assembleSpectral(resolved)
    for m in (model, model2):
        assert m.name() == "heat"
        assert m.nFields() == 1
        assert m.fieldSlot("u") == 0
        assert m.fieldName(0) == "u"
        assert m.resolvedSystem().physicsDefinition() == resolved.physicsDefinition()
        definition = json.loads(m.physicsDefinition())
        assert definition["formulation"] == "equation_system_v1"
        assert definition["name"] == "heat"
    assert model.physicsDefinition() == model2.physicsDefinition()

    # A ScalarRef parameter reference resolves through the parameter scope.
    psys = alouette.EquationSystem("parametrized")
    psys.setParameter("D", 0.5)
    psys.addField("u", alouette.FieldLayout.Conserved)
    eq = alouette.Equation("u")
    eq.add(alouette.selfDiffusion(alouette.ScalarRef.parameter("D")))
    psys.addEquation(eq)
    assert alouette.resolve(psys).parameters() == {"D": 0.5}

    # Driven system via direct builders (mirrors equation_frontends.cxx).
    driven = alouette.resolve(_build_driven_direct())
    assert driven.nFields() == 2
    assert driven.nNonconserved() == 1
    assert driven.nConserved() == 1
    assert driven.fieldSlot("T") == 0  # nonconserved partition precedes conserved
    assert driven.fieldSlot("c") == 1
    assert driven.field("T").isFrozen()
    assert not driven.field("c").isFrozen()
    assert driven.field("c").layout == alouette.FieldLayout.Conserved
    dmodel = alouette.assembleSpectral(driven)
    assert dmodel.fieldSlot("T") == 0
    assert dmodel.fieldSlot("c") == 1
    assert dmodel.nNonconserved() == 1
    assert dmodel.nConserved() == 1

    # Direct builders must match the JSON runtime converter canonically.
    assert driven == alouette.resolve(
        alouette.equationSystemFromJson(json.dumps(DRIVEN)))
    assert resolved == alouette.resolve(
        alouette.equationSystemFromJson(json.dumps(HEAT)))

    # Python int implicitly converts to ScalarRef; bool must not.
    int_term = alouette.selfDiffusion(1)
    assert int_term.diffusivity().literalValue() == 1.0
    _expect_raises(TypeError, lambda: alouette.selfDiffusion(True),
                   "bool must not convert to ScalarRef")
    _expect_raises(TypeError, lambda: alouette.ScalarRef(True),
                   "ScalarRef(True) must raise TypeError")


def _test_recipe_factories():
    for eq in (alouette.heat("T", 1.0, 0.5), alouette.heat("T", 0.5)):
        system = alouette.EquationSystem("heat_recipe")
        system.addField("T", alouette.FieldLayout.Conserved)
        system.addEquation(eq)
        assert alouette.resolve(system).nFields() == 1

    system = alouette.EquationSystem("rd")
    system.addField("u", alouette.FieldLayout.Nonconserved)
    system.addEquation(alouette.reactionDiffusion("u", 0.1, "0.0*u"))
    assert alouette.resolve(system).nFields() == 1

    system = alouette.EquationSystem("ac")
    system.addField("phi", alouette.FieldLayout.Nonconserved, 0.0, 0.02)
    system.addBulkEnergy(alouette.doubleWellZeroOne("w", "phi", 1.0))
    system.addEquation(alouette.allenCahn("phi", 1.0, 0.02, "w"))
    assert alouette.resolve(system).nFields() == 1

    params = alouette.GrandPotentialParams()
    params.alpha = alouette.GrandPotentialPhase(chi=1.0, c_eq=0.25, offset=0.0)
    params.beta = alouette.GrandPotentialPhase(chi=2.0, c_eq=0.75, offset=0.0)
    params.mu_eq = 0.0
    params.mobility = 1.0
    params.phi_mobility = 1.0
    params.barrier_W = 1.0
    params.kappa = 0.1
    params.stabilization = 0.0
    params.reference_diffusivity = -1.0
    gp_system = alouette.grandPotential(params)
    assert alouette.resolve(gp_system).nFields() == 2
    gp_model = alouette.assembleSpectral(gp_system)
    assert gp_model.fieldSlot("phi") == 0
    assert gp_model.fieldSlot("c") == 1

    tp_system = alouette.thermalPhaseField(alouette.ThermalPhaseFieldParams(), 0.0)
    assert alouette.resolve(tp_system).nFields() == 2
    tp_model = alouette.assembleSpectral(tp_system)
    assert tp_model.fieldSlot("phi") == 0
    assert tp_model.fieldSlot("H") == 1


def _test_ownership():
    def make_model():
        # The EquationSystem builder is a temporary: the assembly owns its snapshot.
        return alouette.assembleSpectral(
            alouette.equationSystemFromJson(json.dumps(DRIVEN))
        )

    model = make_model()
    gc.collect()
    assert model.fieldSlot("c") == 1
    assert json.loads(model.physicsDefinition())["name"] == "driven"

    # A resolved snapshot is independent of later builder edits.
    system = alouette.EquationSystem("mutable")
    system.addField("u", alouette.FieldLayout.Conserved)
    system.addEquation(alouette.Equation("u").add(alouette.selfDiffusion(0.4)))
    resolved = alouette.resolve(system)
    before = resolved.physicsDefinition()
    system.addField("v", alouette.FieldLayout.Nonconserved)
    system.setParameter("extra", 1.0)
    gc.collect()
    assert resolved.physicsDefinition() == before
    assert resolved.nFields() == 1

    # resolvedSystem() keeps the owning model alive (reference_internal).
    backing = model.resolvedSystem()
    del model
    gc.collect()
    assert backing.fieldSlot("c") == 1
    assert json.loads(backing.physicsDefinition())["name"] == "driven"

    # Rebinding: a fresh assembly replaces the old one; the old one dies cleanly.
    model = alouette.assembleSpectral(
        alouette.equationSystemFromJson(json.dumps(HEAT)))
    gc.collect()
    assert model.fieldSlot("u") == 0
    model = alouette.assembleSpectral(
        alouette.equationSystemFromJson(json.dumps(DRIVEN)))
    gc.collect()
    assert model.fieldSlot("c") == 1
    del model
    gc.collect()

    # Value semantics: copies share the immutable payload and compare equal.
    a = alouette.resolve(_build_driven_direct())
    b = a
    assert a == b
    assert not (a != b)
    assert a.equivalentPhysics(b)


def _test_refusals():
    # Strict converter refusals: malformed JSON, unsupported version, unknown keys.
    _expect_raises(ValueError, lambda: alouette.equationSystemFromJson("{not json"),
                   "malformed JSON")
    _expect_raises(ValueError,
                   lambda: alouette.equationSystemFromJson(
                       json.dumps(dict(HEAT, version=2))),
                   "unsupported version")
    _expect_raises(ValueError,
                   lambda: alouette.equationSystemFromJson(
                       json.dumps(dict(HEAT, typo=1))),
                   "unknown key")
    _expect_raises(ValueError,
                   lambda: alouette.equationSystemFromJson(
                       json.dumps({"version": 1, "name": "x"})),
                   "missing fields/equations")
    _expect_raises(ValueError, lambda: alouette.normalizeEquationJson("garbage"),
                   "normalize malformed JSON")

    # Resolver refusals (std::invalid_argument -> ValueError, structured path).
    def _bad_target():
        system = alouette.EquationSystem("bad_target")
        system.addField("u", alouette.FieldLayout.Conserved)
        system.addEquation(alouette.Equation("v").add(alouette.selfDiffusion(0.4)))
        alouette.resolve(system)

    _expect_raises(ValueError, _bad_target, "equation targeting an unknown field")

    def _duplicate():
        system = alouette.EquationSystem("dup")
        system.addField("u", alouette.FieldLayout.Conserved)
        system.addField("u", alouette.FieldLayout.Nonconserved)
        alouette.resolve(system)

    _expect_raises(ValueError, _duplicate, "duplicate field name")

    def _kappa_mismatch():
        system = alouette.EquationSystem("kappa_mismatch")
        system.addField("c", alouette.FieldLayout.Conserved, 0.0, 0.15)
        system.addBulkEnergy(alouette.doubleWellSymmetric("f", "c", 1.0))
        system.addEquation(alouette.cahnHilliard("c", 0.6, 0.99, "f"))
        alouette.resolve(system)

    _expect_raises(ValueError, _kappa_mismatch,
                   "kappa mismatch between field and recipe")

    def _assemble_invalid():
        system = alouette.EquationSystem("bad_target")
        system.addField("u", alouette.FieldLayout.Conserved)
        system.addEquation(alouette.Equation("v").add(alouette.selfDiffusion(0.4)))
        alouette.assembleSpectral(system)

    _expect_raises(ValueError, _assemble_invalid,
                   "assembleSpectral on an invalid system")

    # Slot lookups refuse unknown names and out-of-range slots.
    resolved = alouette.resolve(alouette.equationSystemFromJson(json.dumps(HEAT)))
    model = alouette.assembleSpectral(resolved)
    _expect_raises(ValueError, lambda: model.fieldSlot("nope"),
                   "model.fieldSlot unknown name")
    _expect_raises(ValueError, lambda: resolved.fieldSlot("nope"),
                   "resolved.fieldSlot unknown name")
    _expect_raises(IndexError, lambda: resolved.field(99),
                   "resolved.field out of range")
    _expect_raises(IndexError, lambda: resolved.fieldName(99),
                   "resolved.fieldName out of range")

    # Execution capability queries refuse unknown execution strings.
    caps = resolved.executionCapabilities()
    assert caps.canRunOn("host")
    _expect_raises(ValueError, lambda: caps.canRunOn("tpu"),
                   "canRunOn unknown execution")


def _test_solver_session():
    grid = alouette.Grid(nx=8, ny=8, lx=1.0, ly=1.0)
    model = alouette.assembleSpectral(
        alouette.equationSystemFromJson(json.dumps(DRIVEN)))
    c_slot = model.fieldSlot("c")
    t_slot = model.fieldSlot("T")

    _expect_raises(ValueError, lambda: alouette.Solver(grid, model, 0.0),
                   "Solver with dt <= 0")
    _expect_raises(
        ValueError,
        lambda: alouette.Solver(grid, model, 0.01, device="host",
                                transport="aware"),
        "Solver with host execution and aware transport")
    if not alouette.deviceCapabilities()["compiled"]:
        _expect_raises(
            ValueError,
            lambda: alouette.Solver(grid, model, 0.01, device="device"),
            "Solver with device execution on CPU-only build")

    solver = alouette.Solver(grid, model, 0.01)
    assert solver.nFields() == 2
    assert solver.execution() == "host"
    assert solver.transport() == "staged"

    # (Nz, Ny, Nx) C-order float64 arrays through setField/snapshot/gather.
    profile = 0.2 + 0.1 * np.cos(np.pi * np.arange(8) / 8.0)
    c0 = np.tile(profile, (1, 8, 1))
    t0 = np.full((1, 8, 8), 0.8)
    solver.setField(c_slot, c0)
    solver.setField(t_slot, t0)

    # keep_alive<1, 3>: the solver holds the model; dropping our reference is safe.
    del model
    gc.collect()
    solver.step()
    snap = solver.snapshot(c_slot)
    assert snap.ndim == 3 and snap.shape[0] == 1
    assert np.all(np.isfinite(snap))
    gathered = solver.gather(c_slot)
    if alouette.rank() == 0:
        assert gathered is not None and gathered.shape == (1, 8, 8)
        assert np.all(np.isfinite(gathered))
    else:
        assert gathered is None

    # Strict finalize refuses while the solver is alive; the refusal is harmless.
    _expect_raises(RuntimeError, lambda: alouette.finalize(),
                   "finalize with live solver")
    assert abs(solver.dt() - 0.01) < 1e-15

    del solver
    gc.collect()
    del grid


def _test_problem_session():
    grid = alouette.Grid(nx=8, ny=8, lx=1.0, ly=1.0)
    params = alouette.Parameters()
    params.setStr("fft", "r2c")

    model = alouette.assembleSpectral(_build_heat_direct(0.4))
    model_ref = weakref.ref(model)
    prob = alouette.SpectralEvolutionProblem("eq_python", grid)
    assert prob.execution() == "host"
    assert prob.transport() == "staged"
    if not alouette.deviceCapabilities()["compiled"]:
        _expect_raises(
            ValueError,
            lambda: alouette.SpectralEvolutionProblem("p", grid, device="device"),
            "SpectralEvolutionProblem with device execution on CPU-only build")
    prob.setTimeIntegrator("StabilizedSemiImplicit", params)
    # Assembled models bind by value: the problem owns a copy of the resolved
    # snapshot and does not retain the Python object (no keep_alive here).
    prob.setModel(model)
    del model
    gc.collect()
    assert model_ref() is None, "setModel retained the assembled model object"

    # FieldState.periodic matches the solver's pencil slab, so the whole
    # initialize/solve path runs under MPI as well as serially.
    state = alouette.FieldState.periodic(grid, fft="r2c")
    state.addField("u", with_history=True)
    state.initializeField("u", alouette.ConstantCoefficient(0.3), 0.0)
    prob.initialize(state)
    assert prob.solve(state, 0.0, 1e-4).converged

    # Rebind a live, initialized problem twice: no passed model may be retained
    # (keep_alive accumulation would keep superseded objects alive).
    first = alouette.assembleSpectral(_build_heat_direct(0.9, "heat_rebind_a"))
    first_ref = weakref.ref(first)
    prob.setModel(first)
    second = alouette.assembleSpectral(_build_heat_direct(0.7, "heat_rebind_b"))
    second_ref = weakref.ref(second)
    prob.setModel(second)
    del first, second
    gc.collect()
    assert first_ref() is None, "rebind accumulated the superseded assembled model"
    assert second_ref() is None, "setModel retained the assembled model object"

    # The rebound model is live: identity reports its physics and solve works.
    identity = json.loads(prob.identity())
    assert identity["physics"]["name"] == "heat_rebind_b"
    assert prob.solve(state, 1e-4, 1e-4).converged
    snap = state.fieldSnapshot("u")
    assert snap.ndim == 3 and np.all(np.isfinite(snap))

    # Problems are counted by the live-object counter: finalize refuses.
    _expect_raises(RuntimeError, lambda: alouette.finalize(),
                   "finalize with live problem")
    del prob, state, grid
    gc.collect()


def _test_communicator_mpi():
    rank = alouette.rank()
    size = alouette.size()
    resolved = alouette.resolve(alouette.equationSystemFromJson(json.dumps(DRIVEN)))

    # Collective agreement over the world communicator; every rank calls.
    alouette.verifyCollectiveAgreement(resolved)

    # A communicator without a .handle is refused before any collective runs.
    class _FakeComm:
        pass

    _expect_raises(ValueError,
                   lambda: alouette.verifyCollectiveAgreement(resolved,
                                                              comm=_FakeComm()),
                   "verifyCollectiveAgreement with an invalid comm")

    if size == 1:
        if rank == 0:
            print("eq.python: serial run; MPI mismatch/subcommunicator checks skipped")
        return

    # Coordinated mismatch refusal: rank-dependent physics must raise ValueError
    # on EVERY rank (core::collectiveFailure contract), not just the odd one out.
    skewed = alouette.resolve(_build_driven_direct(rate=0.02 + 0.01 * rank))
    caught = None
    try:
        alouette.verifyCollectiveAgreement(skewed)
    except ValueError as exc:
        caught = str(exc)
    assert caught is not None, f"rank {rank}: mismatched physics did not raise"

    # The communicator stays usable after the coordinated refusal.
    alouette.verifyCollectiveAgreement(resolved)

    # Subcommunicator lifetime: keep_alive<1, 9> lets the solver outlive our comm.
    if MPI is not None:
        sub = MPI.COMM_WORLD.Split(rank % 2, rank)
        sub_rank = sub.Get_rank()
        grid = alouette.Grid(nx=8, ny=8, lx=1.0, ly=1.0)
        model = alouette.assembleSpectral(
            alouette.equationSystemFromJson(json.dumps(HEAT)))
        solver = alouette.Solver(grid, model, 0.01, comm=sub)
        del sub
        gc.collect()
        solver.setField(0, np.full((1, 8, 8), 0.3))
        solver.step()
        data = solver.gather(0)
        if sub_rank == 0:
            assert data is not None and data.shape == (1, 8, 8)
            assert np.all(np.isfinite(data))
        else:
            assert data is None
        del solver, model, grid
        gc.collect()
    elif rank == 0:
        print("eq.python: mpi4py unavailable; subcommunicator check skipped")


def _test_checkpoint_session():
    """Serial-only: save, identity-mismatch refusal and valid recovery."""
    if alouette.size() != 1:
        if alouette.rank() == 0:
            print("eq.python: checkpoint checks are serial-only in this script")
        return
    grid = alouette.Grid(nx=8, ny=8, lx=1.0, ly=1.0)
    params = alouette.Parameters()
    params.setStr("fft", "r2c")
    state = alouette.FieldState.periodic(grid, fft="r2c")
    state.addField("u", with_history=True)
    state.initializeField("u", alouette.ConstantCoefficient(0.3), 0.0)

    prob = alouette.SpectralEvolutionProblem("eq_ckpt", grid)
    prob.setTimeIntegrator("StabilizedSemiImplicit", params)
    prob.setModel(alouette.assembleSpectral(_build_heat_direct(0.4)))
    prob.initialize(state)
    assert prob.solve(state, 0.0, 1e-4).converged

    tmpdir = tempfile.mkdtemp(prefix="alouette_eq_py_ckpt_")
    try:
        path = os.path.join(tmpdir, "state.h5")
        prob.saveStateCheckpoint(path, state)

        # Valid recovery: same name + same physics restores fields and clock.
        state2 = alouette.FieldState.periodic(grid, fft="r2c")
        state2.addField("u", with_history=True)
        state2.initializeField("u", alouette.ConstantCoefficient(0.0), 0.0)
        prob2 = alouette.SpectralEvolutionProblem("eq_ckpt", grid)
        prob2.setTimeIntegrator("StabilizedSemiImplicit", params)
        prob2.setModel(alouette.assembleSpectral(_build_heat_direct(0.4)))
        prob2.loadStateCheckpoint(path, state2)
        assert np.allclose(state2.fieldSnapshot("u"), state.fieldSnapshot("u"))
        report = prob2.lastReport()
        assert math.isclose(report.metrics.getDouble("time"), 1e-4,
                            rel_tol=0.0, abs_tol=1e-15)
        assert prob2.solve(state2, 1e-4, 1e-4).converged

        # Mismatch: same name but different physics refuses BEFORE mutating state.
        other = alouette.SpectralEvolutionProblem("eq_ckpt", grid)
        other.setTimeIntegrator("StabilizedSemiImplicit", params)
        other.setModel(alouette.assembleSpectral(_build_heat_direct(0.9)))
        state2.initializeField("u", alouette.ConstantCoefficient(-0.75), 0.0)
        before = state2.fieldSnapshot("u").copy()
        try:
            other.loadStateCheckpoint(path, state2)
        except RuntimeError as error:
            assert "checkpoint identity mismatch" in str(error)
        else:
            raise AssertionError("checkpoint from different physics was accepted")
        assert np.array_equal(state2.fieldSnapshot("u"), before)
        del other, prob2, state2
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    del prob, state, grid
    gc.collect()


def main():
    # Pure phase: no runtime required (also proves no hidden init() dependency).
    _test_pre_init_refusals()
    _test_json_converter_roundtrip()
    _test_direct_builders_and_resolver()
    _test_recipe_factories()
    _test_ownership()
    _test_refusals()

    # Session phase: one init/finalize cycle around every runtime object.
    alouette.init()
    is_root = alouette.rank() == 0
    size = alouette.size()
    _test_solver_session()
    _test_problem_session()
    _test_checkpoint_session()
    _test_communicator_mpi()
    gc.collect()
    alouette.finalize()

    # Post-finalize: runtime entry points refuse; pure construction still works.
    _expect_raises(RuntimeError, lambda: alouette.rank(), "rank() after finalize")
    _expect_raises(RuntimeError, lambda: alouette.size(), "size() after finalize")
    grid = alouette.Grid(nx=8, ny=8, lx=1.0, ly=1.0)
    model = alouette.assembleSpectral(
        alouette.equationSystemFromJson(json.dumps(HEAT)))
    _expect_raises(RuntimeError, lambda: alouette.Solver(grid, model, 0.01),
                   "Solver after finalize")
    _expect_raises(RuntimeError,
                   lambda: alouette.verifyCollectiveAgreement(
                       alouette.resolve(
                           alouette.equationSystemFromJson(json.dumps(HEAT)))),
                   "verifyCollectiveAgreement after finalize")
    assert alouette.equationSystemFromJson(json.dumps(HEAT)).name() == "heat"

    if is_root:
        print(f"eq.python: PASS (size={size})")


if __name__ == "__main__":
    main()
