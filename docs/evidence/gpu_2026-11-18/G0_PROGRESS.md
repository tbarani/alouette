# G0 progress — initial implementation

**Branch:** `feature/m7-gpu`  
**Starting commit:** `45e4102a0ba67fa98976f286df8606ce0c6fc2d8`  
**Status:** G0 passed; no GPU solver validation. The exit record is below.

The existing draft `DESIGN_M7_GPU.md`, its index entry and M7 status amendment
were present before the implementation branch was created. No user work was
discarded. Ordinary host storage has been made explicit; device residency,
numerical operators and GPU solver execution have not been ported.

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

## Follow-up after commit `725e850`

The initial qualification/timing work was committed as `725e850`. Subsequent
G0 host-default qualification reproduced another pre-fix failure:

```bash
source envAlouette.sh build-gpu
cmake --build build-gpu --target test_field_contract -j8
ctest --test-dir build-gpu -R '^gpu.host_default$' -V
```

At that point the gate reused `test_field_contract`. It **aborted** because
default Fields in a GPU-enabled build were allocated in CUDA memory and
`host()` correctly refused them. The test was subsequently expanded into its
own executable, covering asymmetric 2D/3D real/complex storage, copies, moves,
allocation lifetime, invalid/empty extents, default CH stepping, both FFT kinds
and execution provenance.

Fixes:

- Ordinary Fields now allocate flat `Kokkos::HostSpace` Views, independent of
  Kokkos' default execution space. Host complex Fields own actual
  `std::complex<double>` objects. Explicit CUDA residency remains future work.
- Removed the global default-execution-type override from option OFF.
- Run manifests report `DefaultHostExecutionSpace`, the actual current solver
  execution, rather than the package's `DefaultExecutionSpace` (CUDA).
- The smoke-only runtime rpath fix was insufficient for other CUDA build
  executables: seven broader checks initially failed to load `libcudart.so.12`.
  Build-tree runtime paths now propagate through core's target-scoped PUBLIC
  link options on UNIX. This does not claim an installed-package deployment fix.

After the fixes, the following selection passed **11/11**, 19.73 s total,
in `build-gpu` with one OMP thread:

`gpu.runtime_smoke`, `gpu.host_default`, `runtime.host_default`,
`io.run_manifest`, `test_ch_mass_conservation`, `test_abm`,
`docs.doxygen_clean`, `m3.coupling`, `thermal.phase_field`,
`fission_gas.gates`, `t.monotone_schedule`.

The earlier three-test selection (`gpu.runtime_smoke`, `gpu.host_default`,
`field.access_contract`) also passed 3/3 after the host-storage fix.
These remain **host solver** regression results inside a CUDA-capable binary,
not GPU physics results. Existing nvcc architecture-deprecation, overloaded
virtual and unused-entity warnings were observed; do not call this a
warning-clean CUDA build.

After the final test-source/documentation cleanup, rebuilt the host-default
target and reran `gpu.host_default`, `runtime.host_default` and
`docs.doxygen_clean`: **3/3 passed**, 4.38 s total. A direct host-default run with
`LD_LIBRARY_PATH` removed also passed, confirming that this executable does not
depend on an activation-time loader-path workaround.

A subprocess with CUDA devices hidden was also tried against the Host-selected
`build/tests/test_field_contract` binary (before the storage follow-up).
It terminated with signal 6 in Kokkos initialization:
`cudaGetDeviceCount ... cudaErrorNoDevice`. Core dumps were disabled for that
negative experiment. This establishes the CUDA-enabled dependency runtime's
visible-device requirement even with alouette's GPU option OFF; it does not
establish CUDA-independent Host deployment.

## Open gates at the initial qualification

- Complete Host build succeeded, including Python, after the two compiler/link
  fixes. First serial phase: 192/193 passed; the only failure was missing Doxygen
  documentation on the new smoke test's `main`. Added complete parameter/return
  documentation and reran `docs.doxygen_clean`: 1/1 passed (7.11 s).
  The two-phase runner stopped at that failure, so MPI entries have not run in
  this baseline attempt. This is not a full-suite green result.
- CPU-only dependency configure/build, CUDA-required refusal against CPU-only
  packages, and full four-way configuration matrix.
- Configure-script contract tests and fixes.
- Full Host-selected suite after the explicit-storage/default-pin changes;
  targeted CUDA-capable Host checks are green as listed above.
- Runtime embedding/device mapping, sanitizer qualification and host-default
  test in a GPU-capable binary.
- G1 and all subsequent solver/model/FFT stages.

**Next step:** inspect the completed Host build/suite result, record all failures
without weakening physics gates, then finish G0 configuration/default-execution
qualification before changing Field storage.

## Continued G0 qualification

At `0d81bc5`, started a fresh Host-selected configure, full rebuild and two-phase
suite after the explicit Host-storage change:

```bash
source envAlouette.sh build
cmake -S . -B build -DALOUETTE_WITH_GPU=OFF > build/m7-g0-configure.log 2>&1
cmake --build build -j12 > build/m7-g0-build.log 2>&1
cmake --build build --target run-ctest > build/m7-g0-suite.log 2>&1
```

This attempt is still pending; no full-suite result is inferred from its launch.
The earlier MPI attempt's completion result was not available in the resumed
conversation, so it is not counted as passed.

Added an early GPU+MGIS configuration refusal, before package discovery, and the
`gpu.configure_refusal` regression. The regression deliberately disables Kokkos
and MGIS package discovery and requires the integration-specific diagnostic;
an unrelated missing-package error cannot satisfy it. This is a conservative
build-combination refusal, not a claim that MGIS cannot coexist with CUDA in
any possible future integration.

Reconfigured `build-gpu` with `ALOUETTE_WITH_GPU=ON`, then ran
`gpu.configure_refusal`, `gpu.runtime_smoke`, `gpu.host_default` and
`docs.doxygen_clean`: **4/4 passed**, 4.62 s total.

Remaining permission blockers in this session: reading `configureAlouette.sh`
was denied, as was creating `/tmp/opencode/alouette-cpu-g0/spack.yaml`.
Neither operation was bypassed. Script semantics and the CPU-only dependency
matrix remain unverified. G0 is still open; G1 has not started.

## Full host baseline and configure-wrapper contract

The restarted two-phase run completed at `d63539a`, using CUDA-enabled
dependencies with `ALOUETTE_WITH_GPU=OFF`: **311/311 passed** (195/195
non-MPI-labelled in 239.18 s, 116/116 MPI-labelled in 1174.45 s).
`build/m7-g0-suite.log` is the build-tree log. This establishes the Host
regression baseline, not a CUDA-independent deployment.

Once script access became available, the wrapper was updated to handle
`--help` before Spack activation, refuse unknown switches and duplicate
directories, resolve both absolute and repository-relative paths, and pass
Python ON/OFF explicitly. Wrapper-owned settings win over forwarded CMake
definitions. A cached incompatible compiler is refused before activation,
without rewriting or deleting the build tree. The new `gpu.configure_contract`
fixture passed directly with stubbed activation and CMake; real configuration
and CPU-only dependency checks are separate from that fixture.

The real wrapper successfully reconfigured `build/` (GPU option OFF) and
`build-gpu/` (`--gpu`) on the CUDA-enabled dependency stack using absolute
paths. In `build-gpu`, `gpu.configure_contract`, `gpu.configure_refusal`,
`gpu.runtime_smoke`, `gpu.host_default` and `docs.doxygen_clean` passed
**5/5** in 4.80 s. The real wrapper also refused `./configureAlouette.sh
"$PWD/build" --gpu` with exit 2 and reported the cached `/usr/bin/c++`
compiler. The two CPU-only dependency legs are still pending.

The first isolated Spack install completed but did **not** qualify as
CUDA-independent: `openmpi~cuda` resolved `hwloc+cuda`, which introduced the
CUDA toolkit transitively. The named test environment is being reconcretized
with an explicit `hwloc~cuda` root constraint. No repository dependency
specification was changed for this experiment.

## G0 exit record

The isolated `alouette-cpu-g0` environment rebuilt with `hwloc~cuda`;
`spack -e alouette-cpu-g0 find -c -d --format '{name}'` contained no `cuda`.
The final Spack hashes were `7and3bl` (hwloc), `kyhebi6` (OpenMPI), `3tgfeze`
(HDF5), `lvbibis` (FFTW), `72jq3kh` (heFFTe) and `khn5zrr` (Kokkos).
The CPU-only legs used fresh CMake trees under
`/tmp/opencode/alouette-cpu-g0/matrix.Nu6TqY`, with the CPU Spack view as
`CMAKE_PREFIX_PATH` and first on `PATH`, Python and MGIS disabled, and both
`LD_LIBRARY_PATH` and `PYTHONPATH` unset.

| Dependencies | GPU option | Result |
|---|---|---|
| CUDA-enabled | OFF | Wrapper configured `build/`; full Host baseline 311/311 at `d63539a`, before the additional wrapper contract test. |
| CUDA-enabled | ON | Wrapper configured `build-gpu/`; targeted configure, runtime, host-default and Doxygen checks 5/5. |
| CUDA-free | OFF | Configured with `CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=TRUE`. Built `test_gpu_host_default` and `test_field_contract`; `ldd` on the host-default executable showed no CUDA, cuFFT or unresolved libraries. With `CUDA_VISIBLE_DEVICES=''`, both runtime tests and both configure tests passed (4/4, 1.98 s). |
| CUDA-free | ON | Configuration refused as expected: “the Kokkos found via CMAKE_PREFIX_PATH has no CUDA backend enabled.” |

This closes the G0 configure matrix, wrapper contract, runtime smoke,
host-default check, and complete Host baseline. The CUDA-free run was targeted,
not a second full suite. G1 device storage, sanitizer qualification, device
mapping and all GPU solver physics and performance validation remain separate.
