# SLOTH Host integration checks

The compatibility target is the working tree of `../SLOTH` at `3eaff69`,
including local spectral, mechanics, thermal and RVE pool changes, not a clean
checkout of that revision. The Alouette base is `1d56f6b`. These checks
exercise the installed C++20 interface; neither build needs the other's
private headers. Use a single Host Spack view for MPI, Kokkos and heFFTe.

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

## Existing SLOTH adapters

Set `mfem_prefix` to the compatible MFEM/Catch2 installation (locally the
`alouette-sloth` view). Use the same MPI installation as Alouette.

```sh
cmake -S ../SLOTH -B "$work/downstream" -DSLOTH_USE_ALOUETTE=ON \
  -DAlouette_DIR="$package" -DMFEM_DIR="$mfem_prefix" \
  -DCatch2_DIR="$mfem_prefix/lib/cmake/Catch2" -DSLOTH_ENABLE_LTO=OFF
cmake --build "$work/downstream" -j12 --target Unit_FFTRuntime \
  Unit_FFTReviewChecks Unit_ThermalRvePool FFT2DCoupledCHHeat FFT2DMultiscaleThermalFE2
"$work/downstream/tests/Unit/Unit_FFTReviewChecks" --list-tests | grep -E 'equation-system JSON|equation bindings match'
"$work/downstream/tests/Unit/Unit_ThermalRvePool" --list-tests | grep 'frozen macro T'
ctest --test-dir "$work/downstream" --output-on-failure --no-tests=error \
  -R '^(Unit\.(FFTRuntime|FFTReviewChecks|ThermalRvePool)\.np|FFT2D(CoupledCHHeat|MultiscaleThermalFE2))'
```

The two listings distinguish compiled equation cases from an older installation
that silently excludes them. The unit tests run on one and two ranks, the
coupled examples on one and four. Passing these tests establishes compatibility
with the current adapters, not migration of those adapters to the new APIs,
Device support or a batching speedup.
