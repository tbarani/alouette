# 16: Composable multiphysics and out-of-tree plugins

**Teaches:** How to assemble a multi-problem simulation with the MFEM/MGIS-style
composable API (`Parameters`, `Coefficient`, `FieldState`, `Problem`,
`StaggeredCoupling`, `PostProcessing`), run the identical workflow from
`alouette run config.json`, use the Python `alouette.session()` interface, and
build a standalone out-of-tree Schema v2 physics plugin via
`find_package(Alouette)`.

All three in-tree frontends evolve `spinodal_ch` on a `32x32` periodic grid
initialized from a `tanh_circle` profile on `[-1, 1]` and evaluate effective
thermal conductivity (`ScalarMap::HInterpolation`, `(1, 10)`) every 5 steps
for 20 steps (`dt = 0.05`).

## 1. C++ explicit user-owned time loop

```bash
cmake --build build --target composable_multiphysics
OMP_NUM_THREADS=1 ./build/examples/composable_multiphysics out_composable 20
```

`composable_multiphysics.cxx` owns the time loop explicitly: it constructs
`FieldState`, initializes `phi` with `TanhCircleCoefficient`, registers
`SpectralEvolutionProblem` and `HomogenizationProblem` on `StaggeredCoupling`,
steps transactionally, and drives `CsvDiagnosticsPostProcessing` and
`VtiPostProcessing`.

## 2. Declarative CLI (`alouette run`)

```bash
./build/src/alouette run examples/16_composable_multiphysics/config.json --dry-run
OMP_NUM_THREADS=1 ./build/src/alouette run examples/16_composable_multiphysics/config.json
```

Override any JSON field without editing the file using `--set`:

```bash
OMP_NUM_THREADS=1 ./build/src/alouette run \
  examples/16_composable_multiphysics/config.json --set coupling.steps=10
```

## 3. Python (`with alouette.session():`)

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python3 examples/16_composable_multiphysics/composable_multiphysics.py 20
```

Uses the `with alouette.session():` context manager together with `Grid`,
`FieldState`, `SpectralEvolutionProblem`, `HomogenizationProblem`, and
`StaggeredCoupling`.

## 4. Out-of-tree Schema v2 plugin (`find_package(Alouette)`)

Install Alouette into a prefix, then configure and run
[`external_consumer/`](external_consumer/CMakeLists.txt) as an independent CMake project:

```bash
cmake --install build --prefix /path/to/alouette-install

cmake -S examples/16_composable_multiphysics/external_consumer \
      -B build-out-of-tree \
      -DAlouette_DIR=/path/to/alouette-install/lib/cmake/Alouette
cmake --build build-out-of-tree
OMP_NUM_THREADS=1 ./build-out-of-tree/out_of_tree_app
```

`external_consumer/physics/custom_ch.json` defines a Schema v2 Cahn-Hilliard model
with runtime-overridable `M`, `kappa`, `W`, and `S`. `alouette_codegen_physics`
compiles it into `custom_ch_plugin`, and `app.cxx` loads the same `.so` twice
with `load_physics` to verify runtime parameter overrides without recompiling.
