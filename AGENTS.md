# AGENTS.md

`alouette` is a Fourier-spectral solver for phase-field microstructure evolution and FFT-based homogenization, with MFront/MGIS constitutive behaviours and a 2D Cartesian mixed-boundary heat/pore path (`BoundaryGrid`, `BoundaryPoreSolver`).

**Stack:** C++20, MPI (pencil decomposition, target: thousands of cores), Kokkos, heFFTe + FFTW3 (plus cuFFT in opt-in CUDA builds), `sympy` JSON free-energy codegen, MFront/MGIS (`ALOUETTE_WITH_MGIS=ON`).
**Scope:** Cahn–Hilliard, multi-OP Allen–Cahn, grand-potential (KKS/Plapp), `ThermalPhaseField`, `FissionGas`, `PoreMigration` (SI), steady thermal/elastic homogenization, composite property maps, and 2D mixed-boundary pore evolution. No fracture/damage. Check 2D (`Nz = 1`) before 3D at every milestone.

## Authoritative Documentation

- [`docs/README.md`](docs/README.md) — map of authoritative docs vs historical records, current scope, and evidence.
- [`docs/DEVELOPMENT_PLAN.md`](docs/DEVELOPMENT_PLAN.md) — implementation contract (M0–M8 with exit checks).
- [`docs/M3_CONFORMANCE_AUDIT.md`](docs/M3_CONFORMANCE_AUDIT.md) — M3 verification status and remaining gaps.
- [`docs/HEFFTE_LIMITATION.md`](docs/HEFFTE_LIMITATION.md) — `np` ceiling and empty-pencil hazards.
- [`docs/AUDIT_FFT_AND_PHYSICS.md`](docs/AUDIT_FFT_AND_PHYSICS.md), [`docs/DESIGN_R2C.md`](docs/DESIGN_R2C.md), [`docs/DESIGN_M7_GPU.md`](docs/DESIGN_M7_GPU.md), [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md), [`docs/THEORY_ALOUETTE.md`](docs/THEORY_ALOUETTE.md).
- [`docs/AUDIT_CODEBASE_AND_ROADMAP_2026-12-07.md`](docs/AUDIT_CODEBASE_AND_ROADMAP_2026-12-07.md) — active P0 correctness, architecture, build/test, and GPU-portability remediation roadmap (`d606a8e`).

## Current Status & Qualification Boundaries

- **Implemented milestones:** M0–M2 (2D/3D MPI PF), M3 (grand potential + variable mobility; remaining: O5, CO-01/CO-03, TI-04 spatial half, §12 CI tiers), M4 (thermal homogenization), Mérope VTK/PNG voxel input, M5 (elastic homogenization + optional MGIS), M6 (microstructure → effective-properties pipeline; BM4 deferred), M8 (Python interface), `FissionGas` (stages 1–5), `PoreMigration` (M-a..M-d + affine held-gradient), and mixed-boundary `JointTest6`.
- **M7 GPU port (`G0`–`G13` single-GPU qualified, Phase 4 + Track A/B/D closed):** Opt-in GPU (`ALOUETTE_WITH_GPU=ON`, `build-gpu/`) executes over portable `Kokkos::DefaultExecutionSpace` (`src/core/ExecSpace.h`, `FieldAccess.h`, `FieldFft`, `FieldRealTransform`, `DeviceThermodynamics`, `DeviceStep`, `Device*` boundary-pore stack) with vendor APIs in `src/core/DeviceRuntime.cxx` (CUDA/HIP/SYCL), `src/fft/BatchedR2C.cxx` (cuFFT/rocFFT/oneMKL), and `src/fft/FieldFft.cxx` (heFFTe backends/SYCL queue); `CUDA::cudart`/`CUDA::cufft`/`roc::rocfft`/`MKL::MKL_DPCPP` `PRIVATE`; zero `Cuda*` files in `src/` (`include/alouette/fft/CudaFft.h` remains as a compatibility header); and backend-neutral `Device` CLI/Python/C++ APIs (with `Cuda` compatibility aliases). Single-GPU `G13` qualification on the local GV100 (post-Phase-4 / Track B, `c75f365`) is closed in [`docs/evidence/gpu_2026-12-14/G13_QUALIFICATION.md`](docs/evidence/gpu_2026-12-14/G13_QUALIFICATION.md) and [`RESULTS.json`](docs/evidence/gpu_2026-12-14/RESULTS.json) (`410/410` CTest, `100/100` Compute Sanitizer). Remaining remediation (`docs/AUDIT_CODEBASE_AND_ROADMAP_2026-12-07.md`): Track C Python parity & user-facing binary/HDF5 I/O flags, HIP/SYCL hardware qualification, and separate-device/multi-GPU scaling.
- **r2c FFT default (since 2026-11-09):** `FftKind::R2C` (`Nx/2+1` along x) is default; `c2c` via `--fft c2c`, `fft="c2c"`, or `FftKind::C2C`. Byte-stable contracts (`t.monotone_schedule` MONO-1 archive under `ALOUETTE_MONOTONE_STRICT=1`, frozen C ABI v2) pin `c2c`.
- **SLOTH / `guepier` coupling:** Frozen C ABI v2 in `include/alouette/coupling/alouette_micro.h` (`ALOUETTE_MICRO_ABI_VERSION`). Driver lives in `/home/tommy/projects/guepier` (builds `alouette_core` with `-DALOUETTE_BUILD_PYTHON=OFF -DBUILD_SHARED_LIBS=ON`). **Keep the ABI header byte-stable and that build working.**
- **Never claim:** `>=1024`-rank weak scaling, separate-device/multi-GPU scaling, HIP/SYCL hardware-tested qualification (Phase 4 code is portable `Kokkos::DefaultExecutionSpace`, verified on CUDA GV100 only), MGIS on GPU (Host-only), or any test/count not run after your final edit.

## Environment Facts & Spack Gotchas (Measured)

- `libfftw3-dev` absent, `sudo` needs a password: **Spack is the dependency manager**. Ignore `/opt/moose`.
- **Original host (`tommy`):** spack 1.1.0 at `/home/tommy/school_milano/spack` (set `ALOUETTE_SPACK_ROOT`). Old `project_bis/spack` deleted 2026-10-29.
- **Current host (`tb263902`, updated 2026-12-14):** spack 1.2.2 at `~/projects/spack` **on `PATH`**; 24 physical cores (48 logical), 62 GB RAM; one **NVIDIA Quadro GV100** (`sm_70`, 32 GB, driver 580.178.04).
- **GPU Spack stack (`spack.yaml`):** `cuda@12.9.1`, `openmpi@4.1 +cuda ^cuda@12.9.1` (`^cuda` required on 4.1), `kokkos@4 +openmp +cuda +wrapper cuda_arch=70 ~rocm ~sycl`, `heffte@2.4.1 +fftw +cuda ~mkl ~rocm` (`+cuda` refuses non-CUDA-aware MPI), `fftw@3.3.10 +mpi +openmp`, `hdf5@1.14 +mpi ~cxx ~fortran` (found by `FindHDF5` with `HDF5_PREFER_PARALLEL TRUE`), `nlohmann-json`, `py-sympy`, `py-pybind11@3`, `py-numpy`, `py-mpi4py`.
- **Spack YAML & install gotchas:**
  - Never put trailing colons on specs (`- cmake@3.28`, NOT `- cmake@3.28:`); use hyphens (`nlohmann-json`, `py-sympy`).
  - Kokkos has **no `hip` variant** (`~rocm`), and `+cuda` with `%gcc` **requires `+wrapper`** (`kokkos-nvcc-wrapper`). **`kokkos-fft` and `kokkos-kernels` are NOT in Spack.**
  - Run `spack install` under a pseudo-tty on GPU hosts (CUDA runfile opens `/dev/tty`):
    `nohup script -qec "spack -e <repo> install -j16 >> spack-install.log 2>&1" /dev/null &`
- **`tfel@master` / `mgis@master` (5.2.0-dev lockstep):** Installed in the current Spack environment (MGIS remains Host-only, `ALOUETTE_WITH_MGIS=OFF` by default); use separate `build-mgis/` for `ALOUETTE_WITH_MGIS=ON`. MGIS CMake config is at `share/mgis/cmake/` (`MFrontGenericInterface_DIR`, target `mgis::MFrontGenericInterface`). Compile `.mfront` with `mfront --obuild --interface=generic <file>.mfront`. Note: Spack's `libMFrontGenericInterface.so` links system `libhdf5_serial.so.103` alongside Spack `libhdf5.so.310`, and Spack `libcurl.so.4` pulls OpenSSL 3.6.5 (`view/lib64/libssl.so.3`) while CMake CXX HDF5 pulls system `libcrypto.so.3`; `envAlouette.sh` deliberately omits `view/lib64` from `LD_LIBRARY_PATH` at link time so `build-mgis/` links cleanly, so run MGIS tests with `LD_LIBRARY_PATH="$PWD/.spack-env/view/lib64:${LD_LIBRARY_PATH}" LD_PRELOAD="$PWD/.spack-env/view/lib/libhdf5.so.310"`.
- **Libraries & toolchain:** MKL FFTW3 exports **zero `fftw_mpi_*` symbols** (not needed). View `libz` is `zlib-ng` compat (unmangled symbols, safe; keep `CMAKE_PREFIX_PATH` view-first so view `zlib.h` beats `/usr/include/zlib.h`). Measured active view (2026-12-14): g++ 11.4.0, cmake 3.28.6, CUDA 12.9.1 (`nvcc` 12.9.86), Kokkos 4.7.04, heFFTe 2.4.1, OpenMPI 4.1.8, Python 3.15.2 (system Python lacks Spack numpy/mpi4py), sympy 1.14.0, HDF5 1.14.6.

## Build, Configure & Test

Use `envAlouette.sh` and `configureAlouette.sh` from repo root:

```bash
./configureAlouette.sh                       # build/      host-only (ALOUETTE_WITH_GPU=OFF)
./configureAlouette.sh build-gpu --gpu       # build-gpu/  CUDA build (nvcc_wrapper; fresh dir)
./configureAlouette.sh build-mgis --mgis     # build-mgis/ MGIS tree (ALOUETTE_WITH_MGIS=ON)
source ./envAlouette.sh [build-dir]          # spack activate + view-first CMAKE_PREFIX_PATH + PYTHONPATH + OMP_NUM_THREADS=1
cmake --build build -j8
cmake --build build --target run-ctest       # 2-phase: serial on physical cores, LABELS mpi sequentially
ctest --test-dir build -R <name> -V          # single test
./scripts/check_docs.sh                      # Doxygen warning-clean check (must PASS)
```

- **GPU build notes:** `ALOUETTE_WITH_GPU` defaults `OFF`; `ON` defines `ALOUETTE_HAVE_GPU=1` and requires `CUDAToolkit` + `+cuda` Kokkos. Do not pass extra `-gencode` flags (`Kokkos::kokkos` exports `-arch=sm_<N>`). In this `+cuda` Kokkos env, hiding CUDA devices aborts `Kokkos::initialize()` even when `ALOUETTE_WITH_GPU=OFF` — use a CPU-only Spack env for GPU-independent binaries. Always use a **fresh build dir** when switching compilers (`g++` vs `nvcc_wrapper`).
- **CMake / LTO gotchas:** Re-configure after editing `CMakeLists.txt` before building a new target. `envAlouette.sh` puts view `bin/` first on `PATH` so `lto-wrapper` uses view `gmake` 4.4.1 (system `make` 4.3 fails `--jobserver-auth=fifo:...`). Never mix two Spack/MPI envs in one shell (PMIx singleton-worlds bug).
- **Codegen:** `free_energies/*.json` is globbed (`CONFIGURE_DEPENDS`) using `ALOUETTE_CODEGEN_PYTHON` (`gp_fixture_dref.json`, `gp_fixture_m0.json`, `mms_ch.json` remain in `free_energies/` because CLI/Python gates resolve them by model name). Validate with `python3 tools/codegen_free_energy.py <json> --check`. Outputs are SHA-256 pinned in `tests/reference/codegen_baseline.txt` (`scripts/check_codegen_baseline.sh`, expects SymPy `1.14.0` and exits `77` on mismatch) and `scripts/check_fission_gas_baseline.sh` (`--update` only for intentional changes, documented in commit). `tests/reference/codegen_reference.h` (`tools/gen_derivative_reference.py`) covers the 9 Helmholtz/bulk models (GP models are checked by `m3.coupling`/`m3.thermodynamics`).
- **MPI tests & examples:** Tag every MPI test `LABELS mpi` in `tests/CMakeLists.txt`; keep `OMP_NUM_THREADS=1`. Examples in `examples/` have `.py` mirrors checked by `examples.python_smoke`.

## Architecture & Physics Invariants

- **Layering:** `core → fft → models | homogenization/{thermal,mechanics,composite} | materials (MGIS ON only) → time → io → cli → python`. No `pybind11.h` outside `src/python/`; `python` never includes `HeffteBackend.h`. 3D is general; 2D is `Nz = 1`.
- **Models & Free Energies:** New free energy = JSON in `free_energies/`; new PDE kind = `Model` subclass. Never hand-code free-energy derivatives.
- **Grand potential (M3 / M3b / Variable Mobility):** Constant per-phase `chi` (matched or unmatched) uses one diagonal path `L_c = -D_ref k^2`, `n_c = M mu - D_ref c`, `P_c = -k^2` (`D_ref` is numerical). Variable mobility `M(phi)` uses flux-divergence (`Model::has_flux()` / `flux_density()`, `J_c = M(phi) grad mu`); keep constant-M separate to preserve pinned numbers. **Kernel vs callable rule:** `m3.coupling` (`m3.constitutive`) compares the generated kernel's recovered `mu` across 441 non-uniform `(phi, c)` states with unequal `chi` — never test only a mirror callable on uniform states.
- **`ThermalPhaseField`:** Enthalpy `H = c_p T - S_L h(phi)` (minus sign + `h(phi)` + `-(c_p/2T_m)(T-T_m)^2`); `div(alpha grad T)` via flux-divergence; implicit `A lap H`; `df/dphi|_T` (not `|_H`). `lyapunov()` is NOT monotone for thermal diffusion.
- **`FissionGas`:** Single `kim_parameters()` factory; `B = m [sum(eta^4/4 - eta^2/2) + sum gamma eta^2 eta^2 + 1/4]`; `derived_field` is **collective** (`guarded_cells` + `core::collective_failure`).
- **`PoreMigration`:** Faithful `rho = rho_eq + T*chi*(psi - psi_eq)` transform with `(rho_phi - b) d_t phi + (rho_T - theta_ref) d_t T`; clamped `p`/`q` in constitutive laws & `potential_mobility`, unclamped in dynamics; `rhos_tilde` vs `rhos`; affine mode requires `PoreGeometryLayout` + collective `require_affine_kernel`. 2D mixed-boundary `BoundaryPoreSolver` (`JointTest6`) is a separate non-periodic stack.
- **Integrators (`time/`):** `StabilizedSemiImplicit` is default (`S` damps the nonlinear term; NOT unconditionally stable; CH `S = 0`, grain-growth AC `S >= 0.10`). `AdamsBashforthMoulton` overrides `apply_update`, is **1st order overall** (BE linear term caps order), and discards history on `dt`/substep change. **2/3 dealiasing** mandatory on nonlinear terms. `lyapunov()` is spectral (Parseval); check GP on Helmholtz/Lyapunov, never Ω.
- **Homogenization & Voxel Input:** M4/M5 use WillotFD / HEX1 Green operators (`Classical`/`Continuum` are negative controls); M4 uses harmonic face rule and `core::Anderson` with global `MPI_Allreduce` (single-axis split only). MGIS (`MgisLaw`): zero-copy voxel views, `Temperature` required, true tensor shear (`sigma_xy = 2 mu eps_xy`), 6x6 `sigma = K eps`, 2D via `Nz = 1`, `update()` promotes `s0 <- s1`. M6 (`PhaseFieldMap`, `LaminateLaw`): rank-one laminate with lever fraction over `(c1, c2)` and spectral normals. Voxel input (`io/voxel.h`, `io/png.h`): Mérope VTK (`DIMENSIONS = voxels + 1`, big-endian binary) and 8/16-bit grayscale PNG (`gray = phase id`, explicit `fill_local`).

## FFT, MPI, I/O & Python Gotchas

- **r2c & heFFTe input clobber:** X-axis is **never split** in r2c. In r2c L2 sums (`half_axis()==0`), weight `kx=0` and `kx=Nx/2` (even `Nx`) by 1 and others by 2 (**never double Nyquist**). **heFFTe 2.4.1 r2c forward clobbers real input on 1D line grids (`Ny==Nz==1`, np=1)** — stage input, never pass a live field to raw heFFTe r2c `forward`. Forward is unnormalised; inverse scales by `1/(Nx*Ny*Nz)`.
- **MPI pencils:** Use `heffte::split_world` directly (never `make_pencils`). Ceilings: 3D c2c `np <= min(Ny*Nz, Nx*Nz, Nx*Ny)`, 3D r2c `min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)`, 2D `min(Nx, Ny)` / `min(Ny, Nx/2+1)`; heFFTe segfaults on 0-cell pencils. Thread global offsets (`ox0, oy0, oz0`) everywhere; solver copies the grid so query `solver.grid()` / `local_{x,y,z}0()`. Set `OMP_NUM_THREADS=1` for multi-rank runs.
- **`Field` & collectives:** `Field` defaults to explicit `HostSpace`. `host(i,j)` **throws** when `Nz > 1` (use `host(i,j,k)`). Never expose `data()` to Python; use guarded `host_data()`. `lyapunov()`, checkpoints, `FissionGas::derived_field()`, and affine `PoreMigration::derived_field()` are **collective**; coordinate rank-local errors via `core::collective_failure` (`Collective.h`).
- **I/O & Python:** Use `OutputSeries`. `.vti` defaults to `format="ascii"` (12/line, `setprecision(17)`, diff-able and byte-stable); `OutputFormat::VtiBinary` (inline base64) and `OutputFormat::Hdf5Xdmf` (parallel HDF5 + XDMF 3.0) are opt-in and selectable only from the C++ API today (no `--format` CLI flag, no Python surface). `.pvti` pieces share 1 point layer; verify with `scripts/verify_vti.sh`. Parallel HDF5 checkpoints use `(nz, ny, nx)` C-order and validate before mutating state (`h5dump -H`). Python (`alouette_py` → `alouette`): SPMD, C-order `(Nz, Ny, Nx)`, `gather` returns array on rank 0 / `None` elsewhere, strict `finalize()` while bindings live, `init -> finalize -> init` refuses after owned teardown.

## Code Quality, Docs & Git Rules

- **Layout:** Public headers in `include/alouette/...` (`.h`, `.tpp`), sources in `src/...` (`.cxx`). **No `.cpp`/`.hpp`** (`git ls-files '*.cpp' '*.hpp'` empty).
- **Doxygen:** Every `.h`/`.cxx`/`.py`/`.sh` starts with `SPDX-License-Identifier: GPL-3.0-or-later`, `Copyright 2026 Tommaso Barani`, and minimal `\file` / one-line `\brief` / `\author Tommaso Barani`. Document all parameters (`WARN_NO_PARAMDOC=YES`); wrap formulas in `\verbatim`.
- **C++ rules:** RAII; `const` correctness; **no `using namespace` in headers**; `virtual ~Foo() = default;`; no C-style casts (`reinterpret_cast` only at `MPI_Comm` ↔ `void*` with comment); `constexpr` over magic numbers; `throw` (not `assert`) for release contracts; global `MPI_Allreduce`.
- **Verification discipline:** `tests/reference/gold.h` values need defensible analytic/independent anchors and supplement assertions. Always check comparison bookkeeping (same variables, units, functional, normalisation).
- **Git & License:** Plain `git commit` uses repo-local `tbarani <tommaso.barani@cea.fr>` (no `-c user.*`). License: **GPL-3.0-or-later** (never bare GPL: FFTW3 GPLv2+ + Kokkos Apache-2.0 requires v3+). Never push from SLOTH repos; ask before pushing `alouette`.
