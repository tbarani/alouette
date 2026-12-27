---
name: alouette-build-and-test
description: >-
  Use this skill when configuring, building, or running CTest suites for
  alouette across CPU-only (alouette) and CUDA (alouette-gpu) Spack
  environments, overriding Kokkos cuda_arch for a local GPU, or diagnosing
  LTO, nvcc/JIT, mpiexec RPATH, or full-suite CTest issues.
---

# Alouette Build and Test Runbook

Procedures for reliable CPU-only and CUDA builds and CTest runs without
modifying shared Spack manifests.

## 1. Environment & `PATH` Setup

Prepend the active Spack view's `bin/` to `PATH` for **both** builds and
`ctest` runs (or `source ./envAlouette.sh [build-dir]` for the default env):

- **CPU-only (`alouette` env):** `PATH=<alouette-env>/.spack-env/view/bin:$PATH`
  so `lto-wrapper` picks up view `gmake` 4.4.1 (system `make` 4.3 fails
  `--jobserver-auth=fifo:...`).
- **CUDA (`alouette-gpu` env):** `PATH=<alouette-gpu-env>/.spack-env/view/bin:$PATH`
  so builds find `nvcc_wrapper`/`nvcc` and JIT tests (e.g., `wave5.problems_api`)
  find `nvcc` at runtime.
- Always set `OMP_NUM_THREADS=1` for multi-rank MPI and CTest runs.
- Never mix two Spack/MPI environments in the same shell (PMIx singleton-worlds
  bug).

## 2. Overriding Kokkos `cuda_arch` on Non-GV100 Hosts

`spack-gpu.yaml` targets `cuda_arch=70` (GV100). On another GPU (e.g., T400
`sm_75`), install a matching Kokkos prefix and override it at CMake configure
time without editing the Spack YAMLs:

1. Place `%cxx=gcc@11.4.0` on the **root `kokkos` spec**, never after `^cuda@...`:
   ```bash
   spack install "kokkos@4.7.04 +openmp +cuda +wrapper cuda_arch=75 ~rocm ~sycl %cxx=gcc@11.4.0 ^cuda@12.9.1"
   ```
   (Add the existing dependency hash if matching an installed stack.)
2. Reconfigure the GPU build tree with `DT_RPATH` so `mpiexec`'s injected
   `LD_LIBRARY_PATH` cannot shadow the override with the view's `sm_70`
   `libkokkoscore.so`:
   ```bash
   cmake -S . -B build-gpu \
     -DKokkos_DIR=<kokkos-prefix>/lib/cmake/Kokkos \
     -DCMAKE_BUILD_RPATH=<kokkos-prefix>/lib \
     -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags \
     -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags \
     -DCMAKE_MODULE_LINKER_FLAGS=-Wl,--disable-new-dtags
   ```
3. **Verify** before running the full suite:
   - `readelf -d build-gpu/src/alouette` and
     `readelf -d build-gpu/python/alouette/_alouette*.so` both report `RPATH`
     (not `RUNPATH`) with `<kokkos-prefix>/lib` ahead of the view `lib/`.
   - `OMP_NUM_THREADS=1 ctest --test-dir build-gpu -R eq.device_python_mpi -V`
     passes with **0** `Kokkos::Cuda::initialize WARNING` lines.

## 3. Running Full CTest Suites Safely

Pipe verbose full-suite output to `/tmp/*.log` and keep `OMP_NUM_THREADS=1`:

- **Serial phase:**
  ```bash
  OMP_NUM_THREADS=1 ctest --test-dir <build-dir> -j24 -LE mpi --output-on-failure > /tmp/ctest-serial.log 2>&1
  ```
- **MPI phase (sequential):**
  ```bash
  OMP_NUM_THREADS=1 ctest --test-dir <build-dir> -j1 -L mpi --output-on-failure > /tmp/ctest-mpi.log 2>&1
  ```
- **Known 24-core single-GPU reruns:**
  - `fft.r2c_ceiling_2d_np40` requests 40 OpenMPI slots; rerun with:
    ```bash
    OMP_NUM_THREADS=1 OMPI_MCA_rmaps_base_oversubscribe=1 ctest --test-dir <build-dir> -R '^fft\.r2c_ceiling_2d_np40$' --output-on-failure
    ```
  - Multi-process CUDA CLI tests (e.g., `eq.cli`) can hit their `120 s` timeout
    under 24-way parallel `ctest` GPU contention; re-verify standalone before
    diagnosing a regression.

## 4. Quick Troubleshooting Checks

- **Missing newly added binding/symbol after rebuild:** Compare object mtime
  against source mtime (`ls -l --full-time <obj> <src>`); if a `.cxx.o` is newer
  than a pre-edit race or stale copy, delete that `.cxx.o` and rebuild.
- **Doxygen check:** Run `./scripts/check_docs.sh` after editing headers or docs
  (`PASS: doxygen is warning-clean`).

## 5. Spack Manifests & YAML Gotchas

- `spack.yaml`: default CPU env, FFTW-free (`local.heffte@2.4.1 ~fftw ~cuda ~mkl +avx +avx512` from machine-local overlay repo at `$HOME/projects/spack/var/spack/repos/spack_repo/local`; `+avx/+avx512` are not upstream variants). No `fftw`, `tfel`, or `mgis` roots.
- `spack-fftw.yaml`: opt-in FFTW3 CPU stack (`fftw@3.3.10 +mpi +openmp` + `heffte@2.4.1 +fftw ~cuda ~mkl`; GPL-2.0-or-later in combined binary — see `NOTICE`).
- `spack-gpu.yaml`: CUDA stack (`cuda@12.9.1`, `openmpi@4.1 +cuda`, `kokkos@4 +openmp +cuda +wrapper cuda_arch=70 ~rocm ~sycl`, `local.heffte ~fftw +cuda +avx +avx512`; device transforms stay on cuFFT).
- YAML rules: no trailing colons on specs (`- cmake@3.28`, not `- cmake@3.28:`); use hyphens (`nlohmann-json`, `py-sympy`). Kokkos has `~rocm` (no `hip` variant) and `+cuda` with `%gcc` requires `+wrapper`. `kokkos-fft` and `kokkos-kernels` are not in Spack.
- GPU `spack install` needs a pseudo-tty (CUDA runfile opens `/dev/tty`):
  `nohup script -qec "spack -e <repo> install -j16 >> spack-install.log 2>&1" /dev/null &`
- View `libz` is `zlib-ng` compat: keep `CMAKE_PREFIX_PATH` view-first so view `zlib.h` beats `/usr/include/zlib.h`. MKL FFTW3 exports zero `fftw_mpi_*` symbols.

## 6. FFTW Policy & Host FFT Backend

- `ALOUETTE_ALLOW_FFTW` (default `OFF`): enforces a fully FFTW-free configure (direct PocketFFT + heFFTe `~fftw`); fails loudly against an FFTW-carrying heFFTe. Opt in with `./configureAlouette.sh <dir> --fftw=on` (or `ALOUETTE_ALLOW_FFTW=ON`; `ALOUETTE_REQUIRE_NO_FFTW=ON` is deprecated).
- `ALOUETTE_HOST_FFT_BACKEND` (default `POCKETFFT`, vendored under `src/fft/third_party/pocketfft/`): `=FFTW` restores the direct FFTW path, independently of heFFTe's CPU backend (`ALOUETTE_HEFFTE_HAS_FFTW`). See `docs/THEORY_FFT.md` §6.

## 7. MFront/MGIS Host-Only Build

- Use a separate `build-mgis/` directory (`ALOUETTE_WITH_MGIS=ON`; Host-only).
- If view `tfel`/`mgis` symlinks are absent or dangling, pass matched GCC-11.4.0 store prefixes explicitly:
  ```bash
  ./configureAlouette.sh build-mgis --mgis -- \
    -DMFrontGenericInterface_DIR=<mgis-store>/share/mgis/cmake \
    -DMFRONT_EXECUTABLE=<tfel-store>/bin/mfront
  PATH=<tfel-store>/bin:$PATH cmake --build build-mgis -j24
  ```
  (The generated `Makefile.mfront` calls `tfel-config`.) Compile `.mfront` files with `mfront --obuild --interface=generic <file>.mfront`.
- Spack `libMFrontGenericInterface.so` / `libcurl.so.4` may emit harmless dual-HDF5 or OpenSSL stderr warnings; build RPATH covers the store libs without `LD_PRELOAD`.

## 8. GPU / NVCC Build & Coding Constraints

- Always use a **fresh build dir** when switching compilers (`g++` vs `nvcc_wrapper`). Do not pass extra `-gencode` flags (`Kokkos::kokkos` exports `-arch=sm_<N>`).
- In a `+cuda` Kokkos env, hiding CUDA devices aborts `Kokkos::initialize()` even when `ALOUETTE_WITH_GPU=OFF`; use a CPU-only env for GPU-independent binaries.
- With heFFTe `~fftw +cuda +avx +avx512`, keep host stock-plan TUs (`HeffteBackend.cxx`, `FieldFftHostPlan.cxx`) free of `<Kokkos_Core.hpp>`, compile them with `--host-only` under `nvcc_wrapper`, and guard `<heffte.h>` under `__NVCC__` with `#if defined(__NVCC__) && !defined(HEFFTE_BACKEND_STOCK_FFT_H)`.
- Inside `KOKKOS_LAMBDA`, pass literals (`0.0`/`1.0`) rather than namespace-scope `constexpr` variables to `Kokkos::complex<double>(...)` to avoid NVCC device ODR-use errors.
- Override or forward all sibling virtual overloads in `Model` subclasses (e.g., `explicitRhs`) to avoid `nvcc #611-D` warnings.
