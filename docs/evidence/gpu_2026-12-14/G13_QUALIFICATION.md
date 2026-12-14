# G13 Single-GPU Qualification Report (`build-gpu/`, 2026-12-14)

**Qualification status:** **CLOSED for single-GPU execution on `build-gpu/`** (`ALOUETTE_WITH_GPU=ON`, NVIDIA Quadro GV100).  
**Base revision:** `9dd6d6a6224fcf70d20066674e9f26237de22879` plus the `tests/python/checkpoint_integration.py` ABM dt-change fix and G13 documentation/evidence updates.  
**Machine-readable record:** [`RESULTS.json`](RESULTS.json)

---

## 1. Hardware, Driver, and Toolchain Manifest

| Component | Measured Value |
|---|---|
| GPU | NVIDIA Quadro GV100 (`sm_70`, 32,768 MiB VRAM, UUID `GPU-0a6e28a6-5229-5072-d8f7-b69ecacebacd`) |
| NVIDIA Driver | `580.178.04` (pre-existing card usage during runs: 2,094 MiB from Xorg, gnome-shell, and idle `tools/ragvec/bin/python` at 0% SM util; ~30,391 MiB free) |
| Host CPU | 2-socket Intel Xeon Silver 4214R (24 physical cores, 48 logical CPUs, 2 NUMA nodes) |
| Build Configuration | `./configureAlouette.sh build-gpu --gpu` (`Release`, `ALOUETTE_WITH_GPU=ON`, `ALOUETTE_WITH_MGIS=OFF`, `ALOUETTE_BUILD_PYTHON=ON`) |
| Compiler / CUDA | `g++` 11.4.0 via `nvcc_wrapper`, CUDA Toolkit `12.9.1` (`nvcc` V12.9.86), CMake `3.28.6` |
| Spack Dependencies | `kokkos@4.7.04` (`5gdhybt`), `heffte@2.4.1` (`opfybjn`), `openmpi@4.1.8` (`5u766rv`), `fftw@3.3.10` (`ap33yw2`), `hdf5@1.14.6` (`6guvywx`), `nlohmann-json@3.12.0` (`6jta3io`), `py-pybind11@3.1.0` (`ts7strl`), `py-sympy@1.14.0` (`cl567fv`), `py-numpy@2.5.4` (`lpmaem7`), `py-mpi4py@4.1.2` (`2ecnbf3`), Python `3.15.2` |

---

## 2. Full `build-gpu/` Verification Suite (`403/403` Passed)

All pre-checks and both CTest phases ran **after** the final code/test/manual edits with `OMP_NUM_THREADS=1 OMP_PROC_BIND=false`:

- `./scripts/check_docs.sh` → **PASS** (`doxygen 1.9.1`, 0 warnings)
- `./scripts/check_codegen_baseline.sh` → **PASS** (`16` declarations byte-identical under `sympy 1.14.0`)
- `./scripts/check_fission_gas_baseline.sh` → **PASS** (byte-identical)
- **Phase 1 (`ctest --test-dir build-gpu -j24 -LE mpi --output-on-failure`):** **239/239 passed** (`0` failed, `0` skipped, `282.21 s` real; includes `53` `gpu`, `12` `nightly`, and `20` `smoke` entries)
- **Phase 2 (`ctest --test-dir build-gpu -j1 -L mpi --output-on-failure`):** **164/164 passed** (`0` failed, `0` skipped, `1114.18 s` real; includes `38` `gpu`, `4` `nightly`, and `2` `smoke` entries)
- **Combined `build-gpu/` total:** **403/403 passed** (`91/91` `gpu`-labeled + `312/312` Host-selected tests). Full per-test timings are archived in [`ctest_summary.txt`](ctest_summary.txt).

### Pre-fix diagnostic found during initial G13 run

Before editing, the initial Phase 1 run at `9dd6d6a` passed `238/239` with one failure in `m8.checkpoint_integration` ([`tests/python/checkpoint_integration.py`](../../../tests/python/checkpoint_integration.py)): commit `bc7ea7c` had added saved ABM history support and updated `checkpoint_integration.py` while `ALOUETTE_BUILD_PYTHON=OFF`, leaving the `allow_timestep_change=True` refusal check against the `dt=0.01` `abm` solver whose `dt` matched the checkpoint (`timestep_changed == false`, so history restore succeeded). Updating the test to load into a `dt=0.02` ABM solver (`abm_dt`) aligned it with `tests/test_phase3_abm_checkpoint.cxx` and `tests/test_cuda_abm.cxx`, after which all `403/403` tests passed.

---

## 3. Compute Sanitizer Qualification (`93/93` Passed)

Ran NVIDIA Compute Sanitizer `2025.2.1.0` across all single-rank CUDA binaries, CLI drivers, Python `ThermalCell`, and shared-device `mpiexec -np 2` binaries (full table in [`sanitizer_summary.tsv`](sanitizer_summary.tsv)):

| Tool & Scope | Runs | Passed | Errors / Hazards | Invocation Notes |
|---|---:|---:|---:|---|
| `memcheck` (single-rank binaries, 4 CLI drivers, Python `ThermalCell`) | 40 | **40** | 0 errors | `OMPI_MCA_opal_cuda_support=false --target-processes application-only --error-exitcode 99` |
| `memcheck` (`mpiexec -np 2` shared GV100) | 11 | **11** | 0 errors | `--report-api-errors=no --error-exitcode 99` |
| `initcheck` (single-rank subsystems) | 14 | **14** | 0 errors | `OMPI_MCA_opal_cuda_support=false --target-processes application-only --error-exitcode 99` |
| `racecheck` (single-rank subsystems) | 14 | **14** | 0 hazards (0 errors, 0 warnings) | `OMPI_MCA_opal_cuda_support=false --target-processes application-only --error-exitcode 99` |
| `synccheck` (single-rank subsystems) | 14 | **14** | 0 errors | `OMPI_MCA_opal_cuda_support=false --target-processes application-only --error-exitcode 99` |

### Recorded tooling behavior (per G13 §4.4)

1. **OpenMPI helper teardown under `--target-processes all`:** Without `--target-processes application-only`, `compute-sanitizer` 2025.2.1.0 crashed ~10% of the time with `SIGSEGV` (exit `139`) during process teardown *after* all test assertions printed `PASS` (4/40 in the initial pass and 2/20 in a repeat check). With `--target-processes application-only`, `10/10` stress repeats on `test_cuda_step 3` and `test_joint_pore cuda`, `20/20` native runs without sanitizer, and all `82/82` single-rank sanitizer checks exited `0` with `0` errors/hazards.
2. **OpenMPI host-pointer CUDA probing under `mpiexec`:** Under `mpiexec` with default API error reporting, OpenMPI's `opal_cuda_check_bufs` (`cuMemRetainAllocationHandle` / `cuPointerGetAttribute`) emits expected `CUDA_ERROR_INVALID_VALUE` probes on host MPI buffers; stripping `OMPI_MCA_opal_cuda_support=false` causes `test_cuda_distributed` aware mode to segfault in `PMPI_Alltoallv` when device buffers are passed. Using `--report-api-errors=no` disables those expected host-buffer probe warnings while checking all device memory accesses across all `11/11` `np=2` multi-rank runs (`0` memory errors).

---

## 4. Residency, Device Memory, and Paired Benchmarks

### Residency and `cudaMemGetInfo` lifecycle ([`gpu_memory.log`](gpu_memory.log))

- **Manifest `field_io` checks:** Output-free 20-step `spinodal_ch` (`64x64`, `r2c`) recorded `host_to_device_bytes = 32768` (single upload) and `device_to_host_bytes = 0`; 5-step `fission_gas_run` (`16x16`) recorded `H2D = 10240`, `D2H = 0`; 5-step `pore_migration_run` (`32x32`) recorded `H2D = 24576`, `D2H = 32768` (summary diagnostics outside `step()`).
- **Device memory (`cudaMemGetInfo`):** Baseline card usage `2401.38 MiB` → after `alouette.init()` `2405.38 MiB` → `1024^2` CH `Solver` construction `2615.38 MiB` (`+210.00 MiB`) → first `step()` `2619.38 MiB` (`+4.00 MiB`) → snapshot & checkpoint `+0.00 MiB` → after destruction `2465.38 MiB` → `400x2400` `BoundaryPoreSolver` (`JointTest6`) construction `4295.38 MiB` (`+1830.00 MiB`) → `set_initial_state_local`, `step()`, `save_checkpoint()` `+0.00 MiB` → after destruction `2465.38 MiB` (`0.00 MiB` leak).

### Paired Host vs. CUDA Benchmarks ([`benchmarks.log`](benchmarks.log))

- **`gpu_field_benchmark` (`y = 1.25*x + 0.75*z`, 16,777,216 entries, 7 trials):**
  - Resident GPU median: `0.6676–0.6680 ms` vs Host `41.11 ms` (1t, **61.58×**), `13.47 ms` (4t, **20.16×**), `7.389 ms` (24t, **11.06×**). With per-op H2D+D2H copies: `81.91–83.81 ms` (**0.089×** vs 24t Host).
- **`gpu_step_benchmark` (spinodal CH resident `step()`, 5 trials × 12 steps, `max_abs_error <= 1.83e-15`):**

| Grid | FFT | Host 24t median (ms) | CUDA median (ms) | Speedup vs 24t Host | Max abs error |
|---|---|---:|---:|---:|---:|
| `256x256x1` | `r2c` | 4.956 | 0.1218 | **40.70×** | `8.88e-16` |
| `256x256x1` | `c2c` | 8.555 | 0.1295 | **66.06×** | `1.72e-15` |
| `1024x1024x1` | `r2c` | 118.841 | 0.8445 | **140.73×** | `9.44e-16` |
| `1024x1024x1` | `c2c` | 185.400 | 1.5763 | **117.62×** | `1.83e-15` |
| `128x128x128` | `r2c` | 241.658 | 5.4292 | **44.51×** | `9.71e-16` |
| `128x128x128` | `c2c` | 467.147 | 3.3243 | **140.53×** | `1.61e-15` |

- **`gpu_cell_benchmark` (2-load homogenization `solve_s`, 3 samples after warmup, identical iteration counts and 12-digit responses):**
  - **Thermal `512²` (202 iters):** Host `21.381 s` (1t) / `14.497 s` (8t) vs CUDA `0.1556 s` (**137.4×** vs 1t, **93.1×** vs 8t).
  - **Elastic `512²` (69 iters):** Host `35.486 s` (1t) / `17.926 s` (8t) vs CUDA `0.1497 s` (**237.0×** vs 1t, **119.7×** vs 8t).

---

## 5. Explicit Qualification Boundaries and Deferred Items

The following items remain **explicitly out of scope / unqualified** (also recorded in [`RESULTS.json`](RESULTS.json)):

1. **Separate-device / inter-node / multi-GPU scaling:** Unqualified (`np=2,4` tests share one GV100).
2. **`>=1024`-rank weak scaling:** Unqualified (single workstation; heFFTe rank ceiling applies).
3. **MGIS on GPU:** Unsupported (Host-only by design; CMake refuses `ALOUETTE_WITH_GPU=ON` + `ALOUETTE_WITH_MGIS=ON`).
4. **`boundary_pore_run --cuda-transport aware` and `LaggedV1` CUDA:** Unsupported (`boundary_pore_run` refuses `aware`; `LaggedV1` is Host-only).
5. **`MechanicsCell::solve_newton()` on CUDA:** Unsupported (Host-only; fixed-point `IsotropicLaw`/`LaminateLaw` are CUDA-qualified).
6. **Phase 4 portable Kokkos unification:** Deferred (`24` `Cuda*` shadow files and cuFFT/CUDA API calls remain; HIP/SYCL unqualified).
7. **CPU-only dependency Spack tree re-run with Python ON:** Deferred (no separate CPU-only Spack environment exists on this GPU host; `build-gpu/` exercised all `312/312` Host-selected tests with Python ON, complementing the `284/284` CPU-only Spack run at `bc7ea7c` with `ALOUETTE_BUILD_PYTHON=OFF`).
