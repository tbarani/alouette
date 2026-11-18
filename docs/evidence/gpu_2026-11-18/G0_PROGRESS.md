# G0 progress — initial implementation

**Branch:** `feature/m7-gpu`  
**Starting commit:** `45e4102a0ba67fa98976f286df8606ce0c6fc2d8`  
**Status:** partial G0, not a GPU solver release or a closed baseline.

The existing draft `DESIGN_M7_GPU.md`, its index entry and M7 status amendment
were present before the implementation branch was created. No user work was
discarded. Field residency, numerical operators and solver execution have not
been ported.

## Hardware and dependency identity

Measured with `nvidia-smi --query-gpu=name,uuid,driver_version,memory.total
--format=csv,noheader`:

- Quadro GV100, 32768 MiB, driver 580.173.02.
- UUID `GPU-0a6e28a6-5229-5072-d8f7-b69ecacebacd`.

`source envAlouette.sh build-gpu; spack find -l cuda kokkos heffte openmpi`
reported:

| Dependency | Version | Spack short hash |
|---|---|---|
| CUDA | 12.9.1 | `fm3exa4` |
| Kokkos | 4.7.04 | `pmmno2l` |
| heFFTe | 2.4.1 | `643p5ks` |
| OpenMPI | 4.1.8 | `izxgoma` |

These packages use GCC 11.4.0 on this host (CUDA itself has no compiler
dependency in this listing). Historical GCC 13 baseline claims do not describe
this build.

## Implemented and exercised

1. `gpu.runtime_smoke`: standalone Kokkos/CUDA gate, deliberately not linked to
   the unported solver. Explicit `Kokkos::Cuda` and `CudaSpace`; upload,
   elementwise update, exact reduction and full download comparison on 4096
   entries. All Views/execution instances die before the owning ScopeGuard.
2. GPU-required CTest entry with timeout, single-GPU resource lock and one OMP
   thread. No-hardware is a failure, not a successful skip.
3. Build-tree CUDA runtime rpath on the smoke executable. Without it, the first
   test invocation failed to load `libcudart.so.12`. Merely activating the env
   did not resolve that loader failure.
4. CMake capability discovery uses exported Kokkos feature variables, not
   parsing its generated configuration header. CUDA compiler qualification now
   compiles/links an actual device kernel through the effective compiler and
   launcher instead of matching the compiler filename. The probe is not run.
5. `ALOUETTE_HAVE_GPU` is PUBLIC on core, so future implementation code sees
   the same capability as consumers. Capability does not mean solver support.
6. Host full-build portability fixes discovered before obtaining a baseline:
   C++20 `std::sqrt` in the Stefan fixture is now `const`, not GCC-extension
   `constexpr`; optional pybind11 extras are disabled with CUDA-enabled Kokkos
   to avoid GCC LTO duplicate `fatbinData` symbols from nvcc-generated objects.

Successful command sequence:

```bash
source envAlouette.sh build-gpu
cmake -S . -B build-gpu -DALOUETTE_WITH_GPU=ON
cmake --build build-gpu --target test_gpu_runtime_smoke -j8
ctest --test-dir build-gpu -R '^gpu.runtime_smoke$' -V
```

Final observed test result: **1/1 passed**, 0.15 s test time, exit zero.
Output identifies device 0, Quadro GV100, compute capability 7.0 and reports
clean teardown. The exact integer-valued FP64 reduction is 8390656; both the
sum and every returned element are checked, not just printed.

Negative control:

```bash
source envAlouette.sh build-gpu
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 build-gpu/tests/test_gpu_runtime_smoke
```

Observed exit **1**, `cudaGetDeviceCount: no CUDA-capable device is detected`.

## Open gates

- Complete Host build succeeded, including Python, after the two compiler/link
  fixes. First serial phase: 192/193 passed; the only failure was missing Doxygen
  documentation on the new smoke test's `main`. Added complete parameter/return
  documentation and reran `docs.doxygen_clean`: 1/1 passed (7.11 s).
  The two-phase runner stopped at that failure, so MPI entries have not run in
  this baseline attempt. This is not a full-suite green result.
- CPU-only dependency configure/build, CUDA-required refusal against CPU-only
  packages, and full four-way configuration matrix.
- Configure-script contract tests and fixes.
- Explicit Host execution/storage in CUDA-enabled solver builds; the old
  default-execution-space pin remains temporarily in place for option OFF.
- Runtime embedding/device mapping, sanitizer qualification and host-default
  test in a GPU-capable binary.
- G1 and all subsequent solver/model/FFT stages.

**Next step:** inspect the completed Host build/suite result, record all failures
without weakening physics gates, then finish G0 configuration/default-execution
qualification before changing Field storage.
