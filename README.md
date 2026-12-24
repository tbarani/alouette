# Alouette

<p align="center">
  <img src="assets/alouette-logo-ocean.png" alt="Alouette, a lark with phase-field domains in Ocean colors" width="420">
</p>

Alouette is a C++20 and Python toolkit for microstructure evolution and
effective material properties, using MPI, Kokkos, heFFTe, and
SymPy-generated free-energy derivatives. The direct host FFT backend
(mixed-boundary transforms) defaults to the vendored PocketFFT header
(`-DALOUETTE_HOST_FFT_BACKEND=FFTW` restores FFTW); the periodic spectral
path runs on the resolved heFFTe's own CPU backend.
`-DALOUETTE_ALLOW_FFTW=ON` opts in to FFTW; the default (OFF) enforces a fully
FFTW-free build and fails loudly against a FFTW-carrying heFFTe — pair the
default with a no-FFTW heFFTe env. See `docs/THEORY_FFT.md` §6.

| Workflow | What it does | Start here |
|---|---|---|
| Periodic phase field | Cahn–Hilliard, multi-order-parameter Allen–Cahn, grand potential, thermal coupling, and fission gas | [Spinodal example](examples/01_spinodal_decomposition/README.md) |
| Periodic homogenization | Thermal and elastic fixed points and property tracking on Host or opt-in CUDA in C++; optional Host MFront/MGIS | [Thermal](examples/12_thermal_cell/README.md), [elastic](examples/13_mechanics_cell/README.md), [property tracking](examples/14_effective_properties/README.md) |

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
- [BSD-3-Clause license](LICENSE).
