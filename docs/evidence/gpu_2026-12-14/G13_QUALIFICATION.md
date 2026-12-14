# G13 Single-GPU Qualification Report (`build-gpu/`, 2026-12-14)

**Qualification status:** **CLOSED for single-GPU execution on `build-gpu/`** (`ALOUETTE_WITH_GPU=ON`, NVIDIA Quadro GV100, post-Phase-4 + Track A + Track B).  
**Base revision:** `61c41f2ef65a5b6a790d4769870a54b20f0b5f9a` plus Track B implementation, regression tests, and G13 evidence/roadmap updates.  
**Machine-readable record:** [`RESULTS.json`](RESULTS.json)

---

## 1. Hardware, Driver, and Toolchain Manifest

| Component | Measured Value |
|---|---|
| GPU | NVIDIA Quadro GV100 (`sm_70`, 32,768 MiB VRAM, UUID `GPU-0a6e28a6-5229-5072-d8f7-b69ecacebacd`) |
| NVIDIA Driver | `580.178.04` (pre-existing card usage during runs: 2,094 MiB; ~30,082 MiB free before `alouette.init()`) |
| Host CPU | 2-socket Intel Xeon Silver 4214R (24 physical cores, 48 logical CPUs, 2 NUMA nodes) |
| Build Configuration | `./configureAlouette.sh build-gpu --gpu` (`Release`, `ALOUETTE_WITH_GPU=ON`, `ALOUETTE_WITH_MGIS=OFF`, `ALOUETTE_BUILD_PYTHON=ON`) |
| Compiler / CUDA | `g++` 11.4.0 via `nvcc_wrapper`, CUDA Toolkit `12.9.1` (`nvcc` V12.9.86), CMake `3.28.6` |
| Spack Dependencies | `kokkos@4.7.04` (`5gdhybt`), `heffte@2.4.1` (`opfybjn`), `openmpi@4.1.8` (`5u766rv`), `fftw@3.3.10` (`ap33yw2`), `hdf5@1.14.6` (`6guvywx`), `nlohmann-json@3.12.0` (`6jta3io`), `py-pybind11@3.1.0` (`ts7strl`), `py-sympy@1.14.0` (`cl567fv`), `py-numpy@2.5.4` (`lpmaem7`), `py-mpi4py@4.1.2` (`2ecnbf3`), Python `3.15.2` |

---

## 2. Full `build-gpu/` Verification Suite (`410/410` Passed)

All pre-checks and both CTest phases ran **after** the final code/test edits with `OMP_NUM_THREADS=1 OMP_PROC_BIND=false`:

- `./scripts/check_docs.sh` → **PASS** (`doxygen 1.9.1`, 0 warnings)
- `./scripts/check_codegen_baseline.sh` → **PASS** (`16` declarations byte-identical under `sympy 1.14.0`)
- `./scripts/check_fission_gas_baseline.sh` → **PASS** (byte-identical)
- `./scripts/check_codegen_refusals.sh` → **PASS** (`23/23` valid/invalid declaration cases)
- **Phase 1 (`ctest --test-dir build-gpu -j24 -LE mpi --output-on-failure`):** **243/243 passed** (`0` failed, `0` skipped, `435.08 s` real; includes `55` `gpu`, `12` `nightly`, and `20` `smoke` entries)
- **Phase 2 (`ctest --test-dir build-gpu -j1 -L mpi --output-on-failure`):** **167/167 passed** (`0` failed, `0` skipped, `1605.83 s` real; includes `40` `gpu`, `4` `nightly`, and `2` `smoke` entries)
- **Combined `build-gpu/` total:** **410/410 passed** (`95/95` `gpu`-labeled + `315/315` Host-selected tests). Full per-test timings are archived in [`ctest_summary.txt`](ctest_summary.txt).

---

## 3. Compute Sanitizer Qualification (`100/100` Passed)

Ran NVIDIA Compute Sanitizer `2025.2.1.0` across all single-rank CUDA binaries, 4 CLI drivers, Python `ThermalCell`, and shared-device `mpiexec -np 2` binaries (including Track A and Track B regressions; full table in [`sanitizer_summary.tsv`](sanitizer_summary.tsv)):

| Tool & Scope | Runs | Passed | Errors / Hazards | Invocation Notes |
|---|---:|---:|---:|---|
| `memcheck` (single-rank binaries, 4 CLI drivers, Python `ThermalCell`) | 42 | **42** | 0 errors | `OMPI_MCA_opal_cuda_support=false --target-processes application-only --error-exitcode 99` |
| `memcheck` (`mpiexec -np 2` shared GV100) | 13 | **13** | 0 errors | `--report-api-errors=no --error-exitcode 99` |
| `initcheck` (single-rank subsystems) | 15 | **15** | 0 errors | `OMPI_MCA_opal_cuda_support=false --target-processes application-only --error-exitcode 99` |
| `racecheck` (single-rank subsystems) | 15 | **15** | 0 hazards (0 errors, 0 warnings) | `OMPI_MCA_opal_cuda_support=false --target-processes application-only --error-exitcode 99` |
| `synccheck` (single-rank subsystems) | 15 | **15** | 0 errors | `OMPI_MCA_opal_cuda_support=false --target-processes application-only --error-exitcode 99` |

### Recorded tooling behavior (per G13 §4.4)

1. **OpenMPI helper teardown under `--target-processes all`:** Without `--target-processes application-only`, `compute-sanitizer` 2025.2.1.0 crashed intermittently during OpenMPI helper process teardown *after* test completion. Passing `--target-processes application-only` resolved this cleanly across all `87/87` single-rank sanitizer runs (`0` errors, `0` hazards).
2. **OpenMPI host-pointer CUDA probing under `mpiexec`:** Under `mpiexec` with default API error reporting, OpenMPI's `opal_cuda_check_bufs` (`cuMemRetainAllocationHandle` / `cuPointerGetAttribute`) emits expected `CUDA_ERROR_INVALID_VALUE` probes on host MPI buffers; setting `OMPI_MCA_opal_cuda_support=false` breaks CUDA-aware MPI in `test_cuda_distributed` and `test_track_b_regressions`. Using `--report-api-errors=no` verified all `13/13` `np=2` multi-rank runs with `0` memory errors.

---

## 4. Residency, Device Memory, and Paired Benchmarks

### Residency and `cudaMemGetInfo` lifecycle ([`gpu_memory.log`](gpu_memory.log))

- **Manifest `field_io` checks:** Output-free 20-step `spinodal_ch` (`64x64`, `r2c`) recorded `host_to_device_bytes = 32768` (single upload) and `device_to_host_bytes = 0`; 5-step `fission_gas_run` (`16x16`) recorded `H2D = 10240`, `D2H = 0`; 5-step `pore_migration_run` (`32x32`) recorded `H2D = 24576`, `D2H = 32768` (summary diagnostics outside `step()`). All three manifests emitted backend-neutral `device_ordinal`, `device_local_rank`, and `device_uuid` alongside `cuda_*` keys.
- **Device memory (`cudaMemGetInfo`):** Baseline card usage `2401.38 MiB` → after `alouette.init()` `2405.38 MiB` → `1024^2` CH `Solver` construction `2615.38 MiB` (`+210.00 MiB`) → first `step()` `2619.38 MiB` (`+4.00 MiB`) → snapshot & checkpoint `+0.00 MiB` → after destruction `2465.38 MiB` → `400x2400` `BoundaryPoreSolver` (`JointTest6`) construction `4295.38 MiB` (`+1830.00 MiB`) → `set_initial_state_local`, `step()`, `save_checkpoint()` `+0.00 MiB` → after destruction `2465.38 MiB` (`0.00 MiB` leak).

### Paired Host vs. CUDA Benchmarks ([`benchmarks.log`](benchmarks.log))

- **`gpu_field_benchmark` (`y = 1.25*x + 0.75*z`, 16,777,216 entries, 7 trials):**
  - Resident GPU median: `0.6674–0.6685 ms` vs Host `51.53 ms` (1t, **77.21×**), `21.63 ms` (4t, **32.35×**), `11.86 ms` (24t, **17.75×**). With per-op H2D+D2H copies: `87.53–93.57 ms` (**0.136×** vs 24t Host).
- **`gpu_step_benchmark` (spinodal CH resident `step()`, 5 trials × 12 steps, `max_abs_error <= 1.83e-15`):**

| Grid | FFT | Host 24t median (ms) | CUDA median (ms) | Speedup vs 24t Host | Max abs error |
|---|---|---:|---:|---:|---:|
| `256x256x1` | `r2c` | 11.860 | 0.1432 | **82.85×** | `8.88e-16` |
| `256x256x1` | `c2c` | 13.703 | 0.1388 | **98.71×** | `1.72e-15` |
| `1024x1024x1` | `r2c` | 179.443 | 0.8274 | **216.87×** | `9.44e-16` |
| `1024x1024x1` | `c2c` | 243.248 | 1.5773 | **154.22×** | `1.83e-15` |
| `128x128x128` | `r2c` | 346.536 | 4.7758 | **72.56×** | `9.71e-16` |
| `128x128x128` | `c2c` | 611.626 | 3.3210 | **184.17×** | `1.61e-15` |

- **`gpu_cell_benchmark` (2-load homogenization `solve_s`, 3 samples after warmup, identical iteration counts and 12-digit responses):**
  - **Thermal `512²` (202 iters):** Host `38.268 s` (1t) / `17.458 s` (8t) vs CUDA `0.1677 s` (**228.2×** vs 1t, **104.1×** vs 8t).
  - **Elastic `512²` (69 iters):** Host `58.733 s` (1t) / `22.077 s` (8t) vs CUDA `0.1610 s` (**364.8×** vs 1t, **137.1×** vs 8t).

---

## 5. Explicit Qualification Boundaries and Deferred Items

The following items remain **explicitly out of scope / unqualified** (also recorded in [`RESULTS.json`](RESULTS.json)):

1. **Separate-device / inter-node / multi-GPU scaling:** Unqualified (`np=2,4` tests share one GV100).
2. **`>=1024`-rank weak scaling:** Unqualified (single workstation; heFFTe rank ceiling applies).
3. **MGIS on GPU:** Unsupported (Host-only by design; CMake refuses `ALOUETTE_WITH_GPU=ON` + `ALOUETTE_WITH_MGIS=ON`).
4. **`LaggedV1` boundary pore on CUDA:** Unsupported (legacy `LaggedV1` remains Host-only; `JointTest6` supports `Device` execution with both `staged` and `aware` transports).
5. **HIP / SYCL hardware qualification:** Unqualified (`BatchedR2C`, `DeviceRuntime`, `FieldFft`, `FieldRealTransform`, and CMake discovery include HIP `rocFFT` and SYCL `oneMKL` shims in Track B, but only CUDA on GV100 has been compiled and hardware-tested).
6. **`Device*` vs. Host file split:** Scoped (Phase 4 + Track B execute via portable `Kokkos::DefaultExecutionSpace` and `Device*` classes while retaining separate Host vs. `Device*` solver/model files).
7. **CPU-only dependency Spack tree re-run with Python ON:** Deferred (no separate CPU-only Spack environment exists on this GPU host; `build-gpu/` exercised all `315/315` Host-selected tests with Python ON, complementing the `284/284` CPU-only Spack run at `bc7ea7c` with `ALOUETTE_BUILD_PYTHON=OFF`).
