# Alouette

<p align="center">
  <img src="assets/alouette-logo-ocean.png" alt="Alouette, a lark with phase-field domains in Ocean colors" width="420">
</p>

Alouette is a C++20 and Python toolkit for microstructure evolution and
effective material properties, using MPI, Kokkos, heFFTe/FFTW, and
SymPy-generated free-energy derivatives.

| Workflow | What it does | Start here |
|---|---|---|
| Periodic phase field | Cahn–Hilliard, multi-order-parameter Allen–Cahn, grand potential, thermal coupling, fission gas, and periodic pore migration | [Spinodal example](examples/01_spinodal_decomposition/README.md) |
| Periodic homogenization | Thermal conductivity and elastic response on voxel grids; property tracking along a phase-field trajectory; optional Host MFront/MGIS | [Thermal](examples/12_thermal_cell/README.md), [elastic](examples/13_mechanics_cell/README.md), [property tracking](examples/14_effective_properties/README.md) |
| Mixed-boundary heat and pore migration | Separate 2D cell-centred finite volumes with physical reservoirs; `JointTest6` is available on Host and opt-in CUDA | [Example 18](examples/18_boundary_pore/README.md) |

## Get started

With the [Spack dependencies](spack.yaml) installed, run from the checkout:

```bash
./configureAlouette.sh
source ./envAlouette.sh build
cmake --build build -j8
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
  --steps 100 --dt 0.05 --snapshot-every 20 --out out_ch
./scripts/verify_vti.sh out_ch
paraview out_ch/spinodal_ch.pvd
```

Use the [user manual](docs/USER_MANUAL.md) for dependency setup, CUDA/MGIS
builds, CLI and Python use, MPI placement, and HDF5 checkpointing. Host is
the default. CUDA is explicit and qualified for specific solver/model
combinations; shared-device MPI checks do not establish multi-GPU scaling.

## Read more

- [Theory manual](docs/THEORY_ALOUETTE.md): model equations, numerical
  methods, and what the diagnostics measure.
- [Examples](examples/README.md): runnable workflows and physical inputs.
- [Documentation index](docs/README.md): current reference pages, design
  history, and verification evidence.
- [Implementation guide](docs/IMPLEMENTATION.md) and
  [C++ public headers](include/alouette/): contributor and API references.
- [GPL-3.0-or-later license](LICENSE).
