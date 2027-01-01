# AGENTS.md

`alouette` is a C++20/Python MPI+Kokkos+heFFTe solver for periodic phase-field
evolution, FFT-based homogenization (optional Host-only MFront/MGIS), 2D
mixed-boundary FV heat conduction, and composable multiphysics (`alouette run`).

**Scope:** No fracture/damage and no pore-migration physics. Check 2D (`Nz = 1`)
before 3D at every milestone.

## Commands

Spack is the dependency manager (ignore `/opt/moose`). Prepend the active Spack
view `bin/` to `PATH` (or `source ./envAlouette.sh`) so LTO uses view `gmake`.

```bash
./configureAlouette.sh                       # build/      Host-only, FFTW-free default
./configureAlouette.sh build-gpu --gpu       # build-gpu/  CUDA (fresh dir; nvcc_wrapper)
./configureAlouette.sh build-mgis --mgis     # build-mgis/ Host-only MGIS
source ./envAlouette.sh [build-dir]          # Spack view + PYTHONPATH + OMP_NUM_THREADS=1
cmake --build build -j24                     # parallel build
cmake --build build --target run-ctest       # serial parallel + LABELS mpi sequential
OMP_NUM_THREADS=1 ctest --test-dir build -R '<regex>' -V
./scripts/check_docs.sh                      # Doxygen warning-clean gate (must PASS)
```

- Use a **fresh build directory** when switching compilers (`g++` vs
  `nvcc_wrapper`), and reconfigure after editing `CMakeLists.txt`.
- Never mix two Spack/MPI environments in one shell (PMIx singleton bug).
- Tag every MPI test `LABELS mpi` in `tests/CMakeLists.txt`; keep
  `OMP_NUM_THREADS=1`.

## Architecture & Boundaries

One-way layering (do not introduce upward includes):

```text
core
 ├── fft ── homogenization ── materials (MGIS ON only)
 │    └── thermal (2D mixed-boundary FV)
 ├── models ── physics ── equations ── assembly
 └── (above) ── time <-> io ── problems ── cli ── python
```

- **Layout:** Public headers in `include/alouette/...` (`.h`, `.tpp`),
  internal/private headers in `include/internal/...` (`.h`, `.tpp`), sources in
  `src/...` (`.cxx`). **Never put `.h` or `.tpp` files in `src/`**
  (`git ls-files 'src/*.h' 'src/**/*.h' 'src/**/*.tpp'` and
  `git ls-files '*.cpp' '*.hpp'` must stay empty).
- **Leaves & vendor isolation:** No `pybind11.h` outside `src/python/`;
  `python/` never includes `HeffteBackend.h`. Vendor GPU APIs (CUDA/HIP/SYCL,
  cuFFT/rocFFT/oneMKL) stay `PRIVATE` inside `src/core/DeviceRuntime.cxx`,
  `src/fft/BatchedR2C.cxx`, and `src/fft/FieldFft.cxx`.
- **Free energies & physics:** Never hand-code free-energy derivatives. Add a
  JSON in `free_energies/` or `physics/` and use codegen (`tools/codegen_*.py`).
- **Execution reporting:** Use `"host"` / `"device"` across C++, Python
  `.execution()`, and `runManifest.json` (`"cuda"` is input-alias only).
- **FFTW policy:** `ALOUETTE_ALLOW_FFTW=OFF` by default (vendored PocketFFT
  direct + heFFTe `~fftw`); do not silently reintroduce FFTW dependencies.
- **SLOTH coupling:** Direct in-process link to `alouette::core` over
  `MPI_COMM_WORLD` (`-DSLOTH_USE_ALOUETTE=ON -DAlouette_DIR=<install>/lib/cmake/Alouette`).
  The former C ABI v2 and `alouette_offline_batch` are retired.

## Universal Invariants

- **Naming:** Functions/methods are `lowerCamelCase` (`evalPoint`, `hasFlux`);
  variables, members, parameters, files, classes/namespaces, and entity-name
  strings stay `snake_case`; CLI flags are `kebab-case`. Persisted keys
  (JSON/HDF5/output names) follow the camelCase functions they configure. Never
  revert a function call to `snake_case` to work around a stale generator—fix
  the generator and update codegen baselines.
- **C++ hygiene:** Follow `.clang-format` and `.clang-tidy`. RAII, `const`
  correctness, `virtual ~T() = default;`, no `using namespace` in headers, no
  C-style casts (`reinterpret_cast` only at `MPI_Comm <-> void*` with comment),
  `constexpr` over magic numbers, `throw` (not `assert`) for release contracts.
- **MPI collectives:** Coordinate rank-local errors via `core::collectiveFailure`
  (`Collective.h`) before collective calls; never wrap already-collective calls
  (e.g. `Problem::initialize`) in an outer `core::collectiveGuard`. Thread global
  offsets (`ox0, oy0, oz0`) everywhere; `Field::host(i,j)` throws when `Nz > 1`.
- **Headers & Doxygen:** Every `.h`/`.cxx`/`.py`/`.sh` starts with
  `SPDX-License-Identifier: BSD-3-Clause`, `Copyright 2026 Tommaso Barani`, and
  minimal `\file` / one-line `\brief` / `\author Tommaso Barani`. Document all
  parameters (`WARN_NO_PARAMDOC=YES`); wrap formulas in `\verbatim`.
- **Verification honesty:** `tests/reference/gold.h` values require analytic or
  independent anchors and same-bookkeeping checks. Never claim GPU runtime tests
  on a CPU-only build, `>=1024`-rank weak scaling, multi-GPU scaling, HIP/SYCL
  hardware qualification, MGIS on GPU, or any test not run after your final edit.
- **Git & license:** Plain `git commit` uses repo-local identity (no `-c user.*`).
  BSD-3-Clause (FFTW opt-in carries GPL-2.0-or-later — see `NOTICE`). Ask before
  pushing `alouette`; never push from SLOTH repos.

## Where to Look Next

| Working on… | Read |
|---|---|
| Spack envs, FFTW/MGIS/CUDA builds, `cuda_arch`, NVCC/CTest debugging | [alouette-build-and-test](.agents/skills/alouette-build-and-test/SKILL.md) |
| Free-energy / Schema v2 physics codegen, baselines, plugins/JIT | [alouette-codegen](.agents/skills/alouette-codegen/SKILL.md) |
| FFT backends, r2c Nyquist weights, heFFTe rank ceilings & 1D clobber | [src/fft/AGENTS.md](src/fft/AGENTS.md), [HEFFTE_LIMITATION.md](docs/HEFFTE_LIMITATION.md), [THEORY_FFT.md](docs/THEORY_FFT.md) |
| Phase-field models (M3 GP, Thermal, FissionGas) & time integrators | [src/models/AGENTS.md](src/models/AGENTS.md), [THEORY_ALOUETTE.md](docs/THEORY_ALOUETTE.md) |
| Homogenization (M4/M5/M6), MGIS, VTK/PNG voxel input | [src/homogenization/AGENTS.md](src/homogenization/AGENTS.md), [THEORY_HOMOGENIZATION.md](docs/THEORY_HOMOGENIZATION.md) |
| Python bindings, `OutputSeries` VTI/HDF5 formats, resume contracts | [src/python/AGENTS.md](src/python/AGENTS.md), [USER_MANUAL.md](docs/USER_MANUAL.md) |
| Scope, qualification limits, architecture, full doc map | [docs/README.md](docs/README.md), [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md), [docs/PHILOSOPHY.md](docs/PHILOSOPHY.md) |
