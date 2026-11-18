# Alouette

<p align="center">
  <img src="assets/alouette-logo-ocean.png" alt="Alouette, a lark with phase-field domains in Ocean colors" width="420">
</p>

Alouette is a C++ and Python toolkit for simulating microstructure evolution
and computing effective material properties. It uses distributed FFTs on
periodic grids and a separate finite-volume solver for heat conduction and
thermally driven pore migration with mixed boundary conditions.

[Quick start](#quick-start) · [Examples](examples/README.md) ·
[Python](#python) · [Documentation](docs/README.md) · [Benchmarks](benchmarks/README.md)

## What it solves

| Workflow | Capabilities | Start here |
|---|---|---|
| **Periodic phase-field evolution** | 2D and 3D FFT-based solvers for Cahn–Hilliard, multi-order-parameter Allen–Cahn grain growth, and grand-potential models. Also includes coupled thermal phase-field, fission-gas, and periodic pore-migration models. | [Spinodal decomposition](examples/01_spinodal_decomposition/README.md), [phase-field theory](docs/THEORY_PHASE_FIELD.md) |
| **Mixed-boundary heat and pore migration** | Cell-centered Cartesian finite volumes, with a 2D pore driver for insulated side faces and temperature and equilibrium-potential reservoirs at the ends. The `joint-test6` scheme solves phase and potential together, then updates steady heat with latent heating and reconstructs density. | [Boundary pore example](examples/18_boundary_pore/README.md), [boundary solver status](docs/STATUS_NONPERIODIC_BC_2026-11-16.md) |
| **Periodic homogenization** | Compute effective thermal conductivity and elastic stiffness on voxel grids. Use measured or generated voxel structures, or map evolving phase fields to local properties and track the effective response. Built-in laws do not require MGIS; optional MFront/MGIS support adds constitutive behaviours and material properties. | [Thermal cell](examples/12_thermal_cell/README.md), [mechanics cell](examples/13_mechanics_cell/README.md), [effective properties](examples/14_effective_properties/README.md) |

Simulation drivers can write ParaView time series (`.pvd` with `.vti` or
parallel `.pvti` frames) and HDF5 checkpoints for restart. The
[example index](examples/README.md) covers checkpointing, MPI output, and voxel input.

## Quick start

Run these commands from the repository root in Bash. The build uses C++20,
CMake, MPI, Kokkos, heFFTe with FFTW, parallel HDF5, zlib, and Python with
SymPy for code generation. The default build also includes the pybind11
module.

### Build

Use [Spack](https://spack.io/) with the provided [environment](spack.yaml).
If `spack` is not on `PATH`, add its `bin` directory first. Install the
environment once per checkout, then source `envAlouette.sh` in each new shell
to set up the dependency paths and the build-tree Python module:

```bash
spack -e . install
source ./envAlouette.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

Use `-DALOUETTE_BUILD_PYTHON=OFF` for a C++-only build (SymPy is still
needed). MGIS integration is off by default, even though the supplied Spack
environment includes TFEL and MGIS. To enable it, configure a separate build
with `-DALOUETTE_WITH_MGIS=ON`; see the [build notes](AGENTS.md#build--test-verified)
for CMake package discovery.

### Run periodic spinodal decomposition

```bash
OMP_NUM_THREADS=1 ./build/src/alouette phase_field_run \
  --model free_energies/spinodal_ch.json --steps 200 --dt 0.05 \
  --snapshot-every 20 --out out_spinodal
```

Open `out_spinodal/spinodal_ch.pvd` in ParaView. For MPI, put `mpirun -np 4`
before `./build/src/alouette`, use a separate output directory, and keep
`OMP_NUM_THREADS=1` to avoid launching a full team of threads on each rank.

### Try the mixed-boundary pore solver

```bash
OMP_NUM_THREADS=1 ./build/src/alouette boundary_pore_run \
  --scheme joint-test6 --steps 2 --out out_pore
```

This is a quick check of the solver and output, not a resolved migration
calculation. Inspect `out_pore/pore_bc.pvd` and `out_pore/diagnostics.csv`.
For geometry, restart settings, and a longer runnable setup, see the
[boundary pore example](examples/18_boundary_pore/README.md).

## Python

Use the same Python environment that built the extension. If you did not
source `envAlouette.sh`, add the module directory to `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/build/python${PYTHONPATH:+:$PYTHONPATH}"
OMP_NUM_THREADS=1 python3 examples/11_python_bindings/run.py
```

Python drives the native C++ solvers in-process. See examples for the
[periodic solver](examples/11_python_bindings/README.md),
[thermal homogenization](examples/12_thermal_cell/README.md), and
[mixed-boundary pore solver](examples/18_boundary_pore/README.md).

- **Array layout:** `(Nz, Ny, Nx)`, with `Nz = 1` in 2D. The periodic
  `Solver.field()` provides a live rank-local NumPy view. The mixed-boundary
  `BoundaryPoreSolver.field()` and `snapshot_local()` return owned copies.
- **MPI:** call collective operations such as stepping, gathering, and
  checkpointing on every rank. Branch on rank only when using the result.
- **Shutdown:** release solvers, output objects, and any live views before
  calling `alouette.finalize()`.

See the [periodic Python API design](docs/DESIGN_M8_PYTHON.md) and
[boundary Python API design](docs/DESIGN_BOUNDARY_PORE_PYTHON.md) for contracts.

## Tests and performance

```bash
OMP_NUM_THREADS=1 ctest --test-dir build -R '^fft\.roundtrip$' --output-on-failure
cmake --build build --target run-ctest
```

`run-ctest` runs non-MPI tests in parallel and MPI tests one at a time by
default. If the host is busy, configure with `-DALOUETTE_CTEST_JOBS=4` or
lower. The [benchmark directory](benchmarks/README.md) documents comparisons
such as PFHub spinodal decomposition and Ostwald ripening.

In the [November 2026 performance comparison](docs/evidence/performance_2026-11-17/FULL_CASE_C082C45_VALIDATION.md),
both builds completed **10,000 steps** of the **25 µm-diameter** mixed-boundary
pore case on a **200 × 2400** grid with **32 MPI ranks**. Elapsed time fell from
**6,978 s to 4,412 s (1.58× observed)**. The baseline experienced more host
contention, so this is not a matched-load speedup. All seven final checkpoint
fields agreed within **8.24 × 10⁻¹³** relative to their respective baseline field
maxima. This is numerical agreement between builds, not bitwise identity or
physical validation. The regression retry passed **277/277** tests in the
default build and **289/289** with MGIS.

## Developer resources

- [Documentation index](docs/README.md): numerical methods, design decisions,
  verification records, and limitations.
- [Adding a free energy](examples/10_new_free_energy/README.md): declare a
  model in [`free_energies/`](free_energies/) and rebuild. SymPy generates the
  derivatives for these JSON-defined models.
- [C++ public headers](include/alouette/), [implementation](src/), and
  [developer build notes](AGENTS.md). Run `doxygen Doxyfile` to generate the
  local API reference.

## License

[GPL-3.0-or-later](LICENSE).
