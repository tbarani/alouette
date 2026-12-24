# 11: The Python binding (modern composable API tour)

**Teaches:** the MFEM/MGIS-style composable Python surface:
`with alouette.session():`, `Parameters`, `Grid`, `FieldState.periodic`,
`NoiseCoefficient` / `ConstantCoefficient`, `SpectralEvolutionProblem`,
`HomogenizationProblem`, `VtiPostProcessing`, `CsvDiagnosticsPostProcessing`,
and pointwise derived-field recovery (`mu`) on `gp_fixture`.

## What it shows

`run.py` walks through the full composable workflow in order:

1. `with alouette.session():` manages `init()`, garbage collection, and strict
   `finalize()`. All live handles stay inside `_run_body(steps)` so they are
   released before `finalize()` runs.
2. `alouette.registered_physics_names()` lists built-in and dynamically
   registered physics models.
3. `alouette.Grid` + `alouette.Parameters` configure domain and solver options
   (`fft="r2c"`, `dt`, `max_iter`, `eta_tol`).
4. `alouette.FieldState.periodic(grid, fft="r2c", device="host")` allocates a
   decomposition-matched two-state storage slab; `initialize_field` evaluates
   `NoiseCoefficient` and `ConstantCoefficient` deterministically from global
   indices.
5. `SpectralEvolutionProblem` integrates `gp_fixture` (`phi`, `c`) while
   `HomogenizationProblem(HomogenizationKind.Thermal)` evaluates effective
   conductivity using `ScalarMap.HInterpolation`.
6. `VtiPostProcessing` writes `.vti`/`.pvti` snapshots + `tour.pvd`, and
   `CsvDiagnosticsPostProcessing` logs global mass/min/max diagnostics and
   metrics to `diagnostics.csv`.
7. `gp_model.derived_field("mu", mu_solver)` demonstrates pointwise chemical
   potential recovery on `gp_fixture` via the classic `alouette.Solver`
   wrapper (which accepts `Model.derived_field`).

## The SPMD rule

One interpreter per MPI rank. **Every rank runs the same calls**; collective
operations (`solve()`, `lyapunov()`, `VtiPostProcessing.execute()`,
`CsvDiagnosticsPostProcessing.execute()`) must never sit inside a rank-0
branch. Branch only around printing or inspecting rank-local output.

## Key `FieldState` transfer methods

| call | direction | shape |
|---|---|---|
| `state.field_snapshot(name)` | this rank's slab → owned numpy copy | local `(nz, ny, nx)` |
| `state.set_field_local(name, arr)` | numpy → this rank's slab | local `(nz, ny, nx)` |
| `state.set_field_global(name, arr)` | global numpy → this rank's slab slice | global `(Nz, Ny, Nx)` |
| `state.initialize_field(name, coeff)` | `Coefficient` evaluated on global coords | matches slab automatically |

## Run it

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python3 examples/11_python_bindings/run.py

# Multi-rank (OMP_NUM_THREADS=1 keeps Kokkos OpenMP from oversubscribing)
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
    python3 examples/11_python_bindings/run.py
```

`argv[1]` overrides the step count (default `20`). Output lands in
`out_python_bindings/` (`tour.pvd`, `.vti`/`.pvti` frames, and
`diagnostics.csv`).

## Go deeper

* [`examples/16_composable_multiphysics/`](../16_composable_multiphysics/README.md),
  staggered coupling, `alouette run <config.json>`, and out-of-tree plugins.
* `examples/09_data_driven_run/`, JSON-driven runs using `FieldState.periodic`
  and `SpectralEvolutionProblem`.
* `examples/12_thermal_cell/`, steady thermal homogenization (`ThermalCell` and
  `HomogenizationProblem`).
* `tests/python/examples_smoke.py`, the smoke check that runs every
  `examples/*/*.py` with `argv[1] = "5"`.
