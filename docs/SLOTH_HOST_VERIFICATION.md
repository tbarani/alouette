# SLOTH Host integration checks

The signed-off Host pair is installed Alouette `8893c2c`
(`feat/composable-equations`, no tracked edits) and `../SLOTH` `0b9b8e3`
(`fft`). These checks exercise the installed C++20 `alouette::core` interface;
neither build needs the other's private headers. Use a single Host Spack view
for MPI (Open MPI 4.1.8), Kokkos and heFFTe.

## Host verification record (2026-12-28)

- **Build and runtime:** `Release`, C++20, Host, `-DALOUETTE_BUILD_PYTHON=OFF`,
  `-DSLOTH_USE_ALOUETTE=ON`, Open MPI 4.1.8, `OMP_NUM_THREADS=1`,
  `OMP_PROC_BIND=false`.
- **Installed consumers (`alouette` `8893c2c`):** `18/18` passed
  (`ctest --test-dir "$client" -V`). `sloth_field` reported 0 staged copies and
  0 staged bytes on 1, 2 and 4 ranks. `sloth_batch` (11 runs, scalar vs
  grouped) had 0 max difference (limit `1e-12`) and was faster in 4/11 2D and
  5/11 3D runs, so SLOTH retains scalar pool execution.
- **Downstream focused suite (`SLOTH` `0b9b8e3`):** `30/30` passed
  (`FFT|ThermalRvePool`, np1/np2 unit tests and np1/np4 2D and 3D coupled
  examples).
  - 3D thermal FE² linear temperature L² errors were `3.46e-14` (np1) and
    `1.57e-11` (np4), limit `1e-9`.
  - Transient rejection/retry (owning and borrowed) matched the clean 6-step
    schedule within `1e-9` final temperature DOFs, `1e-10` all six tensor
    components and `1e-12` clocks and phase means; T `[350, 550]`, micro clocks
    `[0.364676, 0.891802]`.
- **Direct Host FFT plan counts (`d3c9832`):** GDB counted 26 spectral engine
  factory calls, 26 non-move `FieldFft` constructions and 48
  `SpectralOperators::gradient` calls per rank at both np1 and np2.
- **Heterogeneous 3D transactions (`f228196`):** `[sloth-rve-benchmark]` passed
  at 16³ (np1, 8 steps) and 24³ (np8, 16 steps). On 24³, the last accepted
  trial staged 774144 B owning vs 442368 B borrowed (-43%), with 3 plan owners
  and median accepted-step times of 102.7 vs 103.2 ms/RVE (shared-host, no
  speedup; borrowed fields remain opt-in).
- **Full SLOTH Host regression (`955f858` + 3D pool edits):** `332/332` passed
  cumulatively (6 timeouts and 6 dependent comparisons rerun with isolated CPUs
  and fresh output directories; no numerical tolerances relaxed).
- **Exclusions:** Device/GPU qualification, stateful RVE migration across macro
  mesh changes, MGIS migration, and interpolation/threading/scaling
  optimization remain outside this verification. `transactional_trials` and
  `transactional_borrowed_fields` remain opt-in (`false` default), and legacy
  paths remain for native models (`spinodal_ch`) and unmatched homogenization
  options.

## Installed examples

With the view's `bin` first on `PATH` and its prefix in `CMAKE_PREFIX_PATH`,
run from the Alouette source root:

```sh
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
work=$(mktemp -d)
cmake -S . -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DALOUETTE_BUILD_PYTHON=OFF -DCMAKE_INSTALL_PREFIX="$work/install"
cmake --build "$work/build" -j24
cmake --install "$work/build"
package="$work/install/lib/cmake/Alouette"
cmake -S tests/installed_consumer -B "$work/client" -DAlouette_DIR="$package"
cmake --build "$work/client" -j8
ctest --test-dir "$work/client" --no-tests=error --output-on-failure
```

The main CTest suite also runs `embedding.*` against the build tree. Repeat
the standalone checks above to catch packaging and export errors.
Each client runs directly and on two MPI ranks. On hosts advertising at least
four MPI slots, `embedding.field_split_mpi` also runs two disjoint two-rank
solvers. Only one communicator receives a bad binding; the other uses a
different grid and advances twice.
The sources in `tests/installed_consumer` are public-header usage examples:

- `sloth_fft.cxx`: periodic analytic modes and cutoff checks (`2e-10`),
  gradient/divergence adjoint identity (`2e-9`). The workspace borrows its
  plan; it must not outlive it or run concurrently with another plan user.
- `sloth_field.cxx`: match roles by name, compare a direct Host binding
  with an owning solve and the explicit reaction update (`1e-11`). The
  copy report covers binding only, not rollback, FFT scratch, MPI transposes
  or SLOTH's FE projection.
- `sloth_tensor.cxx`: compare thermal and mechanical columns against
  independent unit-load solves (`2e-9` scaled tolerance, `1e-12` solver
  tolerance). Check convergence before reading a tensor. A mechanical
  unit-load secant is not a consistent tangent.
- `sloth_rve.cxx`: prepare a persistent Host cell, advance a trial and
  compare a rejected step followed by a retry with a clean trajectory
  (`2e-7`). The laminate check uses the harmonic and arithmetic means of
  conductivities 2 and 5 (`2e-5`). Keep the communicator alive until all
  cells, solvers and plans are destroyed. The coordinator stages a trial
  snapshot even for borrowed buffers. Only explicit acceptance publishes
  evolved fields; frozen inputs remain caller-owned.
- `sloth_batch.cxx`: compare scalar and grouped trajectories, including a
  failed point and retry. Run `ctest --test-dir "$work/client" -R embedding.batch -V`
  for timings, plan counts and storage measurements. Peak RSS covers the
  test process, not an isolated per-point allocation. Groups run sequentially;
  each point retains its own plans and mutable state. This is opt-in and does
  not change SLOTH's default execution path.

## Downstream SLOTH checks

Set `mfem_prefix` to the compatible MFEM/Catch2 installation (locally the
`alouette-sloth` view). Use the same MPI installation as Alouette.

```sh
cmake -S ../SLOTH -B "$work/downstream" -DSLOTH_USE_ALOUETTE=ON \
  -DAlouette_DIR="$package" -DMFEM_DIR="$mfem_prefix" \
  -DCatch2_DIR="$mfem_prefix/lib/cmake/Catch2" -DSLOTH_ENABLE_LTO=OFF
cmake --build "$work/downstream" -j12 --target Unit_FFTRuntime \
  Unit_FFTReviewChecks Unit_ThermalRvePool FFT2DCoupledCHHeat FFT2DMultiscaleThermalFE2 FFT3DMultiscaleThermalFE2
"$work/downstream/tests/Unit/Unit_FFTReviewChecks" --list-tests | grep -E 'equation-system JSON|equation bindings match'
"$work/downstream/tests/Unit/Unit_ThermalRvePool" --list-tests | grep 'frozen macro T'
ctest --test-dir "$work/downstream" --output-on-failure --no-tests=error \
  -R '^(Unit\.(FFTRuntime|FFTReviewChecks|ThermalRvePool)\.np|FFT2DCoupledCHHeat|FFT[23]DMultiscaleThermalFE2)'
```

The two listings distinguish compiled equation cases from an older installation
that silently excludes them. The unit tests run on one and two ranks, the
coupled examples on one and four. Passing these tests verifies the migrated
Host adapters, not Device support, stateful RVE migration across macro mesh
changes, MGIS, or a batching speedup.
