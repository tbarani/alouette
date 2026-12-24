# 09: A data-driven run (configured by the JSON alone)

**Teaches:** how to drive any registered phase-field model directly from its
JSON specification using the MFEM/MGIS-style composable API:
`alouette::make_physics`, `Parameters`, `FieldState`, `NoiseCoefficient` /
`ConstantCoefficient`, `SpectralEvolutionProblem`, and `VtiPostProcessing`
(and the matching Python surface under `with alouette.session():`).

For a fully declarative multiphysics driver with zero C++ or Python driver code,
see **`alouette run <config.json>`** in
[`examples/16_composable_multiphysics/`](../16_composable_multiphysics/README.md).

## The physics

Whatever the JSON declares. The example ships with two demonstrations:

* `free_energies/kks_two_phase.json`, the grand-potential (KKS/Plapp) model of
  example 03, with a **declared** `initial_condition` block
  ($\phi = 0.5 + \text{noise}$, $c = 0.75$ uniform, the common-tangent
  composition for *that* model's parameters);
* `free_energies/spinodal_ch.json`, the Cahn–Hilliard model of example 01,
  which declares no initial condition, so the generic noise fallback applies.

## The three things that are data-driven

1. **The model, by name, through the physics registry.**
   `alouette::make_physics(name)` checks dynamically registered plugins first
   and falls back to the generated registry built from `free_energies/*.json`.
   An unknown name prints the list from `alouette::registered_physics_names()`.
2. **The grid**, from the spec's `grid` object (`Nx`, `Ny`, `Lx`, `Ly`; defaults
   `64×64` on `2π × 2π`).
3. **The initial condition**, from the spec's per-field block, evaluated with
   `ConstantCoefficient` or `NoiseCoefficient`:

   ```json
   "initial_condition": {
     "phi": {"kind": "noise",   "mean": 0.5, "amplitude": 0.05},
     "c":   {"kind": "uniform", "value": 0.75}
   }
   ```

   with a field that has no entry falling back to deterministic hash noise
   around 0.

## Run it (C++)

```bash
cmake --build build --target data_driven_run
./build/examples/data_driven_run free_energies/kks_two_phase.json 500
./build/examples/data_driven_run free_energies/spinodal_ch.json 500 0.05
paraview out_kks_two_phase/kks_two_phase.pvd
```

The output directory is `out_<name>`, derived from the declaration.
`VtiPostProcessing` writes the named `FieldState` fields (`phi`, `c`, …) in
`.vti`/`.pvti` format with a `.pvd` collector.

In C++, `data_driven_run.cxx` uses:

* `alouette_examples::make_periodic_state(grid, ExecutionKind::Host, FftKind::R2C, comm)`
  to allocate a decomposition-matched `FieldState`;
* `ConstantCoefficient` / `NoiseCoefficient` with `state.initialize_field(...)`;
* `SpectralEvolutionProblem` configured with `Parameters{{"fft", "r2c"}, {"dt", dt}}`;
* `VtiPostProcessing` invoked on snapshot steps inside the explicit time loop;
* a quick diagnostic probe of `model->derived_field(...)` reporting available
  derived fields (such as `mu` on `kks_two_phase`).

## Run it (Python)

`data_driven_run.py` uses the matching composable Python API inside
`with alouette.session():`:

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python3 examples/09_data_driven_run/data_driven_run.py 500
OMP_NUM_THREADS=1 python3 examples/09_data_driven_run/data_driven_run.py \
    500 free_energies/spinodal_ch.json
paraview out_kks_two_phase/kks_two_phase.pvd
```

Notice:

* **Argument order:** `data_driven_run.py [steps] [model.json]` (default
  `500` steps and `free_energies/kks_two_phase.json`; `dt = 0.05`).
* **Deterministic IC:** both C++ and Python use `NoiseCoefficient` /
  `ConstantCoefficient`, so the initial condition is decomposition-independent
  and identical across ranks and languages for the same seed.
* **Lifecycle:** all live handles (`FieldState`, `SpectralEvolutionProblem`,
  `VtiPostProcessing`) live inside `_run_body(...)` called within
  `with alouette.session():`, guaranteeing they are released before
  `finalize()` runs.

## Declarative alternative: `alouette run`

When you do not need a custom driver loop, describe the entire simulation
(grid, coefficients, problems, coupling, post-processing) in one JSON file and
run it with the built-in CLI (see
[`examples/16_composable_multiphysics/`](../16_composable_multiphysics/README.md)):

```bash
./build/src/alouette run examples/16_composable_multiphysics/config.json --dry-run
OMP_NUM_THREADS=1 ./build/src/alouette run examples/16_composable_multiphysics/config.json
```

## Go deeper

* `examples/16_composable_multiphysics/`, full staggered coupling,
  `alouette run <config.json>`, and out-of-tree Schema v2 plugins.
* `examples/10_new_free_energy/`, adding a new model via JSON (legacy Schema v1
  and Schema v2 `tools/codegen_physics.py`).
* `tools/codegen_registry.py`, the generated registry backing built-in models.
