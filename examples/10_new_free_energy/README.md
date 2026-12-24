# 10: Declaring a new free energy (Schema v1 in-tree & Schema v2 plugins)

**Teaches:** how to add a model to `alouette` by writing a JSON specification
(in-tree Schema v1 via `free_energies/` and `tools/codegen_free_energy.py`),
and how the newer Schema v2 workflow (`tools/codegen_physics.py`, opt-in
`compile_physics()`, and out-of-tree `alouette_codegen_physics()`) removes the
need to rebuild Alouette itself.

## The physics

The **same** regular-solution free energy as example 05, so the two paths can be
compared directly:

$$f(\phi) = T\left[\phi\ln\phi + (1-\phi)\ln(1-\phi)\right] + \Omega\,\phi(1-\phi),
\qquad 0 < \phi < 1,$$

with $T = 0.4$, $\Omega = 1.2$ (inline in the Schema v1 declaration below), so
$f''(1/2) = 4T - 2\Omega = -0.8 < 0$ (inside the spinodal) and the fastest mode is
$\lambda^\* = 2\pi\sqrt{2\kappa/(2\Omega-4T)} = 7.02$. The evolution is conserved
(Cahn–Hilliard), so the declaration also fixes $\kappa = 0.5$, $M = 1$, $S = 0$.

## Schema v1 declaration (in-tree `free_energies/`)

```json
"helmholtz": "0.4*(phi*log(phi) + (1-phi)*log(1-phi)) + 1.2*phi*(1-phi)",
"gradient_coeff": { "phi": "kappa" },
"mobility": { "phi": "M" },
"stabilization": { "phi": "S" }
```

The code generator differentiates `helmholtz` with SymPy, emits the kernels
(`linear_symbol`, `explicit_rhs`, `nonlinear_symbol`, `bulk_density`, …), and
regenerates the model registry, so the model becomes selectable **by name**
through `alouette::make_physics(name)` and `alouette.Model(name)`.

**Limit of Schema v1 plain declarations:** the numerics of $f$ must be written
**inline** (only grand-potential declarations substitute parameter names into
`helmholtz`).

### In-tree workflow

```bash
# 1. validate and see what it would derive (no files written):
python3 tools/codegen_free_energy.py \
    examples/10_new_free_energy/regular_solution_ch.json --check

# 2. adopt it: the build globs free_energies/ (CONFIGURE_DEPENDS):
cp examples/10_new_free_energy/regular_solution_ch.json free_energies/

# 3. rebuild (re-globs and regenerates the registry):
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8

# 4. run it through the data-driven example or CLI:
./build/examples/data_driven_run free_energies/regular_solution_ch.json 500
./build/src/alouette phase_field_run --model free_energies/regular_solution_ch.json \
    --steps 500 --dt 0.05 --snapshot-every 25 --out out_regsol
```

## Schema v2 workflow (no Alouette rebuild required)

For new multiphysics models with runtime-overridable parameters, custom
coefficients, and plugin distribution, use Schema v2 with
`tools/codegen_physics.py`:

* **Code generation:** `python3 tools/codegen_physics.py <spec.json> ...` emits
  single-source portable Kokkos C++20 models (and C ABI v1 plugin wrappers with
  `--plugin`).
* **Out-of-tree CMake plugins:** downstream projects link `alouette::core` and
  call `alouette_codegen_physics(<target> <spec.json> PLUGIN)`, then load the
  resulting `.so` at runtime via `alouette::load_physics(path, name, overrides)`
  (Python: `alouette.load_physics(...)`). See
  [`examples/16_composable_multiphysics/external_consumer/`](../16_composable_multiphysics/README.md).
* **Opt-in runtime JIT:** `alouette::compile_physics(json_spec, overrides, comm)`
  (Python: `alouette.compile_physics(...)`) compiles and caches a Schema v2
  plugin library on rank 0 and loads it across all ranks. Parameter-only changes
  hit the cached `.so` without recompiling.

## Python consumer (`new_free_energy.py`)

`new_free_energy.py` runs the composable consumer path under
`with alouette.session():` using:

* `alouette.registered_physics_names()` to check whether `regular_solution_ch`
  is available in the current build;
* `alouette.FieldState.periodic(grid, fft="r2c", device="host")`;
* `alouette.NoiseCoefficient(center, AMPLITUDE, SEED)` with
  `state.initialize_field("phi", ...)`;
* `alouette.SpectralEvolutionProblem` configured with `alouette.Parameters`;
* `alouette.VtiPostProcessing` to write `.vti`/`.pvti` snapshots and `.pvd`.

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python3 examples/10_new_free_energy/new_free_energy.py 500
```

In the tree as shipped, `regular_solution_ch.json` lives outside
`free_energies/`, so the script prints both the Schema v1 adoption commands and
the Schema v2 plugin options, then runs the fallback `spinodal_ch` model to
exercise the exact same consumer code path.

Notice the IC choice: `regular_solution_ch.json` carries no
`initial_condition` block, and noise around 0 would leave the domain of
`log(phi)`, so the script explicitly seeds $\phi = 0.5 \pm 0.05$ when running
`regular_solution_ch` and $\phi = 0.0 \pm 0.05$ for `spinodal_ch`.

## Codegen baseline (in-tree Schema v1 additions)

The Schema v1 code generator's output is pinned by SHA-256 in
`tests/reference/codegen_baseline.txt` (ctest `codegen.baseline_identical`).
After copying a JSON into `free_energies/` and rebuilding:

```bash
./scripts/check_codegen_baseline.sh            # expect: only the new model's files listed
./scripts/check_codegen_baseline.sh --update   # re-record with a clear commit message
```

## Go deeper

* [`examples/16_composable_multiphysics/`](../16_composable_multiphysics/README.md),
  Schema v2 out-of-tree plugin using `alouette_codegen_physics()` and
  `load_physics()`.
* `tools/codegen_physics.py`, Schema v2 single-source Kokkos code generator.
* `tools/codegen_free_energy.py --check`, Schema v1 validation and refusal checks.
* `examples/09_data_driven_run/`, running any registered model from JSON.
