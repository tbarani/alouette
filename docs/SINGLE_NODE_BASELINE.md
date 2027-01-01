# Single-node baseline: first Host checks

This is the opening inventory for the [qualification plan](SINGLE_NODE_QUALIFICATION_PLAN.md),
not a release verdict. At `d7265f6` only documentation differed from `495ca25`.
The working tree also had a local `.gitignore` edit, two untracked P4R build
trees and untracked logs and setup notes. No solver changes were made.

## P0.1 inventory

Existing Release trees, Python enabled, direct PocketFFT, FFTW disabled.
`ALOUETTE_WITH_GPU` is on only in `build-gpu`; `ALOUETTE_WITH_MGIS`
is on only in `build-mgis`.
Counts come from `ctest --test-dir <tree> --show-only=json-v1` with the
matching Spack view first on `PATH`. Labels overlap; counts are not passes.

| Tree | Spack view | Total | mpi | gpu | smoke | nightly |
|---|---|---:|---:|---:|---:|---:|
| `build` | alouette | 317 | 122 | 0 | 19 | 8 |
| `build-gpu` | alouette-gpu | 411 | 165 | 113 | 19 | 8 |
| `build-mgis` | alouette | 331 | 127 | 0 | 19 | 11 |

All entries had a command. All commands explicitly invoking `mpiexec` had
the `mpi` label. Only the CUDA tree registered GPU-labelled cases; only
the MGIS tree registered the six `mgis.collective_failure_*` cases.
Both optional CLI binaries predated source edits. Rebuild before relying on
either tree for candidate results. The later FIELD-02 checks below used
rebuilt test targets, not the original CUDA CLI.

`CMakeCache.txt`, resolved launcher/interpreter links and `ldd` on each CLI
identified GCC 11.4.0 on Host, `nvcc_wrapper` with CUDA 12.9.1 on GPU,
Open MPI 4.1.8 (`mpiexec` → `orterun`), Python 3.14.5, HDF5 1.14.6,
heFFTe 2.4.1 and Kokkos 4.7.04. Host and GPU use different installations;
GPU Kokkos resolves to `42hosrl`, not the default view library. The MGIS
cache selects MGIS `master` (`fdrjmx7`) and TFEL `master` (`bmgt7s5`).

Resource snapshot: two Xeon Gold 6226R sockets, two NUMA nodes, 16 cores per socket, SMT2,
CPUs 0–63 allowed, 244 GiB available of 251 GiB RAM. T400: 3458 MiB
free of 4096 MiB, driver 580.178.04. Recheck before sizing runs.

## Host evidence

With the Host view first and `OMP_NUM_THREADS=1`, run each selection
separately. All three tests exited 0 on the existing Host build.
To refresh just these targets before repeating the checks:

```bash
cmake --build build -j8 --target test_boundary_conduction test_collective_validation
ctest --test-dir build -j1 -V -R '^bc\.conduction_operator$' --no-tests=error
ctest --test-dir build -j1 --timeout 90 --no-tests=error -R '^runtime\.collective_validation_1$' --output-on-failure
ctest --test-dir build -j1 -V -R '^runtime\.collective_validation$' --no-tests=error
```

* `tests/test_boundary_conduction.cxx:221–266`: the 7 × 13 × 1 zero-source
  case has insulated sides and a linear temperature profile from 2025 to
  1995. Relative maximum error normalized by 30 was 0 (limit `1e-11`).
  Outward heat per unit depth was +22.0909090909 W/m at the top and
  −22.0909090909 W/m at the bottom, matching `2.7 × 30 × 3 / 11`.
  The initial profile needed zero PCG iterations; this is not evidence of
  iterative convergence on a heterogeneous medium.
* `tests/test_collective_validation.cxx`, cases 1–2: on two 64 × 32 × 1
  slabs the positive control counted 2304 band cells globally. Injecting
  NaN at `(1,1,0)` on rank 0 made **both** ranks catch `invalid_argument`
  identifying rank 0 and the non-finite value. Passing means the expected
  refusal occurred, not that the invalid input was accepted.

To capture new evidence, run from the repository root in the Host environment:

```bash
# In a fresh shell, derive the configured Host view from its MPI launcher.
launcher=$(grep '^MPIEXEC_EXECUTABLE:FILEPATH=' build/CMakeCache.txt | cut -d= -f2-)
test -x "$launcher" || exit 1
export PATH="$(dirname "$launcher"):$PATH"
export OMP_NUM_THREADS=1
python3 scripts/record_qualification.py --build build --case bc.conduction_operator --ranks 1 --grid 7 13 1
python3 scripts/record_qualification.py --build build --case runtime.collective_validation --ranks 2 --grid 64 64 1
```

Each invocation creates a separate ignored directory under `out/qualification/`.
Inspect `summary.json` for the verdict, `evidence.json` for launch details
and `ctest.log` for the numerical and rank diagnostics. Ranks and grids are
caller annotations, not launch overrides. The grids identify the subcases
above; each executable runs additional checks. This first recorder only
checks CTest results. It does not measure solver time, verify a binary's
revision or replace the resolved dependency inventory above.
Do not compare runs just because their case names match. Check build,
workload, hardware and placement first; automated comparison is still open.

## Lifecycle and ownership (source trace)

* `src/cli/sim_run.cxx:318–475`: `alouette run` starts MPI, parses the
  configuration, starts the runtime and builds fields and problems. On
  restart it loads solver history or field state **before** normal coupling
  initialization. The driver advances coupling, writes requested outputs
  and records reports in the manifest. `src/cli/Arguments.cxx:141–158`
  finalizes the runtime and only finalizes MPI when owned.
* C++ `FieldState` owns named fields and their residency. Problems borrow
  the communicator, maintain scratch and publish `SolveReport` metrics
  (`include/alouette/problems/Problem.h:31–35,153–164`). Coupling dispatches
  initialization and solves (`src/problems/Coupling.cxx:220–252,300–344`);
  problem implementations must coordinate local errors before internal
  collectives. A guard around a solve cannot rescue a stranded peer.
* Python `session()` brackets runtime use (`python/alouette/__init__.py:31–56`).
  `src/python/solver.cxx:693–863` binds construction, step/advance,
  snapshot/gather and checkpoint save/load to the C++ solver.
  `src/python/module.cxx:193–211` rejects finalization with live objects.
* `cuda` is an input alias (`src/cli/Arguments.cxx:85–98`), not a third
  execution mode. The manifest and Python solver report `host` or `device`
  (`src/cli/sim_run.cxx:280–282`, `src/python/solver.cxx:742–746`).

## P0.2 Host sanitizer check

At `9a9429f`, a separate GCC 11.4 Debug build passed 14 single-process,
8 two-rank and 1 four-rank split-communicator tests **with the Open MPI
leak suppressions below**. No unsuppressed ASan or UBSan findings occurred
in these reruns. This covers the selected C++ paths, not Python, CUDA,
MGIS or the full suite. No project-wide suppressions were installed.

**SAN-01 — isolated runtime leaks.** Unsuppressed `field.residency` failed
(CTest exit 8): 10,202 bytes in 35 allocations. An executable containing
only `MPI_Init` and `MPI_Finalize` reproduced the same totals (exit 1).
Two ranks reported 14,782 and 14,733 bytes separately. With full unwinding,
the three stack filters below gave identical suppressed counts and bytes
for the MPI-only controls and the corresponding MPI-using tests at one,
two and four ranks. A separate 73-byte `malloc` deliberately leaked in
`main` between initialization and finalization was still detected (exit 1).
These filters can hide other leaks on matching stacks. Recheck the control
before using them on a different runtime; do not disable leak detection.

Reproduce in a fresh shell with `view` set to the Host Spack view and `d`
to a fresh evidence directory. Keep the first unsuppressed failure log.

```bash
export PATH="$view/bin:$PATH" OMP_NUM_THREADS=1 OMP_PROC_BIND=false
b=out/san-host
cmake -S . -B "$b" -DCMAKE_PREFIX_PATH="$view" -DCMAKE_BUILD_TYPE=Debug \
  -DALOUETTE_BUILD_PYTHON=OFF -DALOUETTE_WITH_GPU=OFF -DALOUETTE_ALLOW_FFTW=OFF \
  -DCMAKE_CXX_FLAGS_DEBUG='-g1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS=-no-pie
cmake --build "$b" -j18 --target test_gpu_field_storage test_field_contract \
  test_voxel_read test_fft_roundtrip test_checkpoint_integration test_equation_problem \
  test_problems_coupling test_collective_validation sloth_field sloth_fft \
  test_cli_arguments test_io_resume
ctest --test-dir "$b" -j1 -V --no-tests=error -R '^field\.residency$' >"$d/first.log" 2>&1
export ASAN_OPTIONS=fast_unwind_on_malloc=0
printf '%s\n' '#include <mpi.h>' \
  'int main(int argc,char** argv){MPI_Init(&argc,&argv);return MPI_Finalize();}' |
  mpicc -x c -g -fsanitize=address,undefined -no-pie -o "$d/mpi-only" -
"$d/mpi-only" >"$d/mpi-only.log" 2>&1
mpiexec -np 2 "$d/mpi-only" >"$d/mpi2-only.log" 2>&1
```

Only after matching the runtime stacks, run the controls and selected tests:

```bash
printf '%s\n' leak:ompi_mpi_init leak:ompi_mpi_finalize \
  leak:event_process_active_single_queue >"$d/openmpi.supp"
export LSAN_OPTIONS="suppressions=$d/openmpi.supp"
"$d/mpi-only"
mpiexec -np 2 "$d/mpi-only"
mpiexec -np 4 "$d/mpi-only"
ctest --test-dir "$b" -j1 --no-tests=error -V -R \
  '^(field\.(residency|access_contract)|cli\.arguments|voxel\.read_(ascii|binary)|fft\.roundtrip|checkpoint\.integration|eq\.trial_retry|embedding\.(field|fft)|wave3\.problems_coupling|runtime\.collective_validation_1|io\.resume_(pvd|xdmf)_1)$'
ctest --test-dir "$b" -j1 --no-tests=error -V -R \
  '^(checkpoint\.integration_np2|eq\.trial_retry_mpi|embedding\.(field|fft)_mpi|wave3\.problems_coupling_mpi|runtime\.collective_validation|io\.resume_(pvd|xdmf)_2)$'
ctest --test-dir "$b" -j1 --no-tests=error -V -R '^embedding\.field_split_mpi$'
```

## P0.3 warning and maintainability audit

Clean builds ran sequentially on Host (`out/p03-host`, GCC 11.4.0) and CUDA
(`out/p03-cuda`, `nvcc_wrapper` + CUDA 12.9.1) with matching Spack views and
`OMP_NUM_THREADS=1`:

* **Host clean build (`out/p03-host`):** **0 warnings** (`cmake --build out/p03-host --clean-first -j24`).
* **CUDA clean build (`out/p03-cuda`):** **0 `#611-D` partial-override warnings**
  (down from 224 prior to the generator and subclass fixes: 214 from generated
  headers and 10 from hand-written `Model` subclasses). Of the **32** remaining
  warnings, none are in `src/` library code:
  * **9** host `g++` `[-Wattributes]` warnings via `include/alouette/core/Runtime.tpp`
    (anonymous-namespace lambda captured inside `Runtime::forEach3d` in examples/tests).
  * **22** `nvcc` `#177-D` unused-variable/function warnings across two examples
    (`12_thermal_cell`, `13_mechanics_cell`) and ten test files.
  * **1** `nvcc` `#20208-D` notice (`'long double' is treated as 'double' in device code`).
* **Codegen baseline audit (`tests/reference/codegen_baseline.txt`):** with Host
  view Python (`SymPy 1.14.0`), diffing `HEAD` vs. working-tree outputs across
  all `free_energies/*.json` and `tests/free_energies/*.json` confirmed **0**
  `.cxx` changes, `free_energy_gp_varmob.h` byte-identical, and **15** `.h` files
  adding only `using Model::explicitRhs;`. Updated `tests/reference/codegen_baseline.txt`
  accordingly; both `./scripts/check_codegen_baseline.sh` (16 declarations) and
  `./scripts/check_fission_gas_baseline.sh` reported `PASS`.
* **Dispatch fix and regression:** `tools/codegen_free_energy.py` and
  `tools/codegen_physics.py` now emit `using Model::explicitRhs;` /
  `using alouette::Model::explicitRhs;` when a generated subclass overrides only
  the 2-arg overload; five hand-written subclasses (`examples/05_custom_model/custom_model.cxx`,
  `tests/test_abm.cxx`, `tests/test_lyapunov_negative_control.cxx`,
  `tests/test_stefan_probe.cxx`, `tests/test_thermal_flux_conservation.cxx`) add
  the same `using` declaration. `tests/test_codegen_double_well.cxx` now checks
  that calling the 3-arg `explicitRhs` overload directly on `FreeEnergy_double_well_ch`
  forwards to and matches the 2-arg overload. `tests/test_track_b_regressions.cxx`
  moves `#ifdef ALOUETTE_HAVE_GPU` above `require(...)` to silence a Host
  unused-function warning.
* **Maintainability review (no line-count refactoring):**
  * `src/equations/EquationResolver.cxx` is already organized into seven ordered
    pure-planning passes (`validateFieldsAndParameters` →
    `resolveEnergyPolicyAndFinalize`) over `ResolverContext`; no structural split
    was warranted.
  * `src/time/StabilizedSemiImplicit.cxx` had two small defects fixed without
    changing the stage driver: `detail::registerStepOps(this, step_ops_.get())`
    moved to the end of the constructor so a throwing hook or buffer allocation
    cannot leave a dangling pointer in `stepOpsRegistry()`, and the redundant
    shadowed `MPI_Comm_size` call for `step_ops_->distributed_gp` was replaced
    with `step_ops_->distributed_gp = step_ops_->distributed;`.
* **Verification (exact counts, `OMP_NUM_THREADS=1`):**
  * Host (`out/p03-host`): **40/40** unique serial tests (across two selections:
    26 and 17 with 3 overlaps) and **12/12** sequential MPI tests passed, plus
    `./out/p03-host/examples/custom_model` (mean `phi` drift `9.99e-16`).
  * CUDA (`out/p03-cuda`, single T400): `readelf -d out/p03-cuda/src/alouette`
    confirmed `DT_RPATH` places `kokkos-4.7.04-42hosrl` ahead of the view `lib/`;
    **18/18** sequential tests passed (`-j1`, 14 `gpu`-labelled, 4 `mpi`-labelled)
    with **0** `Kokkos::Cuda::initialize WARNING` lines.

## P1 numerical verification summary

Completed on branch `docs/single-node-qualification-plan` from `7aff7d1`; see
the [P1 verification catalogue](P1_VERIFICATION_CATALOGUE.md) and
[p1_refinement_tables.json](p1_refinement_tables.json) for full specifications
and measured tables:

* **Baseline verification (`out/p03-host`, `OMP_NUM_THREADS=1`):** **75/75**
  serial and **43/43** sequential MPI existing P1 family tests passed.
* **P1.1 accuracy & energy policies (`test_p1_accuracy_protocol.cxx`):**
  `p1.accuracy_protocol` (`np=1`) and `p1.accuracy_protocol_mpi` (`np=2`) passed
  **12/12** cases each: non-finite pre-check, MMS CH (`p=0.9972`, floor
  `2.48e-11`), MMS AC SSI/ABM (`p=0.9881`/`0.9974`), `L=0` ABM(3,3,1)
  (`p=3.0000`), spectral decay 2D R2C/C2C (to floor `~2–3e-12`) and 3D R2C
  (`133.8×`), coupled GP MMS (`p=0.9993`, floor `3.74e-11`), 2D FV mixed-BC
  (`p=2.0017`, normalized flux balance `≤1.16e-13`), thermal/elastic laminate
  contrast sweeps (`≤4.45e-12`), and all 4 energy policy regimes (including
  `EnergyPolicy::None` refusal).
* **P1.2 long runs, cross-rank, Host↔Device & refusals
  (`test_p1_restart_protocol.cxx`):** `p1.restart_protocol` passed 18+18 split
  runs (`np=1,2`, `L∞≤4.02e-16`, mass drift `≤9.99e-16`, 9/9 unique PVD
  frames), 9/9 cross-rank Host restarts (`1→2`, `2→1`, `2→4` for direct SSI,
  ABM(3,3,1), `FieldState` SSI), `FieldState` ABM explicit refusal, and 5/5
  late/rank-local transactional refusals (including live ABM history). On the
  T400 (`out/p03-cuda`, 0 warnings, 0 Kokkos warnings), **4/4** CUDA restart
  checks passed including all 6 Host↔Device directions (`L∞≤3.33e-16`).
* **Remaining open items carried forward:** FV-01/FV-02 CUDA CLI parity checks
  remain deferred to P3.

## P2 Host scaling, memory & I/O summary

Completed on branch `docs/single-node-qualification-plan` from `653bf67`; see
the [P2 Host scaling report](P2_HOST_SCALING_REPORT.md) and
[p2_host_scaling.json](p2_host_scaling.json) for full tables and placement
bindings (`2× Xeon Gold 6226R`, 32 physical cores / 64 logical CPUs, 2 NUMA
nodes, `OMP_NUM_THREADS=1`, PocketFFT default):

* **Small 2D grids (`ch_256²`, `ac_256²`, `fg_256²`):** best at `1socket np=16`
  (`6.02×–6.53×` speedup); cross-socket latency outweighs bandwidth.
* **Large 2D & 3D grids (`ch_1024²`, `ch_128³`, `ch_256³`, `fg_64³`, `m4`, `m5`):**
  `2socket` beats `1socket` by up to `2.01×` at `np=16` (single-socket DRAM BW
  wall). `2socket np=32` wins across 10 workloads (`7.75×–11.77×`; M4 `64³`
  separates `10.92×` per-iter from `77` vs `83` iters; M5 holds `44` iters with
  R2C `1.41×–1.62×` faster than C2C).
* **SMT (`np=64`):** slower than `np=32` on 13/14 workloads (`0.33×–0.79×`);
  only `ch_256³` gained (`1.07×`, `279.4 ms/step`, `60.0 Mcells/s`).
* **Phase breakdown, memory & HDF5 I/O (`bench_p2_host_profile`):** FFT +
  redistribution dominates every workload (physics `6%–21%` at `np≥16`);
  `sum(VmHWM)` (`1791 MiB` on `ch_128³ np=32`) differs from simultaneous
  `node_delta` (`499 MiB`); 64 MiB 3D 4-field parallel HDF5 reaches
  `1172 MiB/s` write and `2047 MiB/s` cross-rank read on `ext4` (warm cache,
  all checksums verified).
* **`bench_p4_phase_field`:** `--self-check-memory`, `--host`, `--host --sweep`,
  and `--host --restart-audit` all passed.

## P3 single-GPU (NVIDIA T400) summary

Completed on branch `docs/single-node-qualification-plan` from `71d9127`; see
the [P3 single-GPU report](P3_SINGLE_GPU_REPORT.md) and
[p3_single_gpu.json](p3_single_gpu.json) for full tables and reproduction
commands (T400 `sm_75`, driver `580.178.04`, CUDA `12.9.86`, `kokkos-4.7.04-42hosrl`
via `DT_RPATH`, zero FFTW linkage, `OMP_NUM_THREADS=1`):

* **CUDA CTest suites:** **65/65** serial GPU (`217.35 s`), **1/1**
  `eq.boundary_subset` (`0.90 s`), and **49/49** shared-T400 MPI GPU
  (`190.56 s`, covering `staged` + `aware` transport and coordinated failures)
  passed with **0** `Kokkos::Cuda::initialize WARNING` lines. All 4 single-rank
  `--device` scaling workers refused `mpiexec -np 2` (`RC=1`).
* **Parity & residency (`bench_p3_gpu_audit`):** 10/10 workloads matched
  independent Host-build anchors (`L∞≤6.66e-16` phase-field, `relEff≤1.73e-11`
  thermal, `relEff≤1.28e-13` mechanics) with **0** H2D/D2H transfers during all
  warmed periodic steps and homogenization solves. Python `Solver.field(0)`
  explicitly refused on Device; `snapshot`/`gather` agreed to `0.0`.
* **Lifecycle & capacity:** 25 CH + 15 thermal + 15 mechanics cycles returned
  `fieldStorageBytes() = 0/0/0` after every destroy (`224 → 291 → 224 MiB`
  VRAM, flat RSS after warmup). Calibrated capacity sweep fit **26/34** grids
  within `free - 512 MiB` (max: `ch 4096²` / `288³`, `ac(4f) 2560²` / `192³`,
  `fg(5f) 2048²` / `160³`); remaining 8 stopped cleanly at preflight.
* **Performance vs P2 Host:** `1.27×–5.41×` faster than Host `np=1` and
  `0.15×–0.74×` vs best dual-socket Xeon (`ch_256³`: `377.4 ms` vs `279.4 ms`).
  `bench_p4_phase_field` `--device`, `--device --sweep`, and
  `--device --restart-audit` all exited `0`.

## Issue register

* **MGIS-01 — verified committed state and retry after rank-local refusal.**
  Rebuilt the Host MGIS adapter, MFront fixtures and test targets. In
  `tests/test_mgis_collective_failures.cxx`, rank 1 supplied a non-finite
  strain to the direct and Newton solvers, first in 2D and then on a
  nonzero local z plane in 3D. Both ranks caught the same diagnostic.
  The committed `s0` gradients and stresses matched their snapshots on each
  rank. Reapplying unit xx strain to the same cell and law reproduced the
  homogeneous elastic response (`σxx = λ + 2μ = 1.75`). This exercises
  adapter rejection before integration on the failing rank, not rollback
  after a failure inside a stateful constitutive integration.

  Host commands with the matching TFEL `bin` and Host Spack view on `PATH`
  and `OMP_NUM_THREADS=1` (all exited 0; 4, 2 and 5 tests respectively):

  ```bash
  cmake --build build-mgis -j18 --target test_mgis_collective_failures test_mgis_adapter test_phase3_mgis test_m5_mgis
  ctest --test-dir build-mgis -j1 --no-tests=error -R '^mgis\.collective_failure_(direct|newton)(_np2)?$' -V
  ctest --test-dir build-mgis -j1 --no-tests=error -R '^mgis\.collective_failure_(direct|newton)_3d_np2$' -V
  ctest --test-dir build-mgis -j1 --no-tests=error -R '^(mgis\.(adapter_contract|phase3_serial|phase3_mpi_np2)|m5\.mgis_(elastic|conductivity))$' -V
  ```

* **FFT-01 — rank-local field replacement before a batch transform.**
  On `c1acb1a` with the new shape regression, `mpiexec --timeout 12 -np 2
  build/tests/test_equation_collective` timed out (exit 110). Rank zero
  replaced the last grain-growth field with a slab of equal size but
  different shape. The Host step validated accessibility locally, so a
  peer could enter an FFT while rank zero refused the slab. The new
  `validateStepArgs` in `src/time/StabilizedSemiImplicit.cxx` checks all
  slots against the local FFT plan and requires writable evolving fields
  before the first transform. Frozen inputs may remain read-only.
  Distributed Host stepping now pays one extra validation reduction per
  outer step or direct `advance` call, not per field or internal substep.
  The unchecked FFT API still requires prevalidated inputs. The same
  two-rank command now exits 0: both ranks reject the malformed field and
  a read-only evolving field, preserve the clock and retry successfully.
  `CellFft::checkIterate` also checks mutable strain and gradient slots in
  the cells' existing collective guards. `runtime.collective_validation`
  cases 11a/b reported the same 65 × 32 × 1 versus 64 × 32 × 1 mismatch
  on both ranks. The focused run passed 9 single-process and 9 MPI Host
  checks, plus 5 two-dimensional and 5 three-dimensional CUDA checks
  (`gpu.step_assembly_*` and `gpu.homogenization_{thermal,mechanics}_*`).
  CUDA MPI checks shared one T400.

* **CK-03 — fixed: inconsistent MPI checkpoint metadata.** At `5226b06`
  with the new regression, two ranks supplied different finite times and
  still produced `disputed.h5`. `saveFieldStateH5` now checks agreement on
  the path, global geometry, time, step size, metrics and ordered dataset
  lists before file creation. `loadFieldStateH5` checks the source path
  before opening it. Local slabs remain rank-specific. Reproduce with
  `ctest --test-dir build -j1 --no-tests=error -R '^wave3\.problems_coupling_mpi$'`.
  The regression now rejects conflicting times, history membership and
  input paths on every rank, then restores the original file. Both the
  serial and MPI coupling tests passed on Host, CUDA and the scoped
  sanitizer configuration above.

* **FIELD-01 — fixed: inconsistent checkpoint source shape.** On `8a31304`
  with the new regression, replacing `previous/c` on rank zero with a
  differently shaped field of equal size produced a file on both one and
  two ranks. The writer used the grid's memory dataspace, so a smaller
  allocation could also have been overread. `saveFieldStateH5` in
  `src/problems/PostProcessing.cxx` now checks current and history shapes
  collectively before file creation and coordinates local staging errors
  before dataset creation. `ctest --test-dir build -j1 --no-tests=error
  -R '^wave3\.problems_coupling(_mpi)?$'` failed both cases before the fix
  and passed both after it, including `current/phi` and `previous/c`
  refusal without a destination or temporary file.
* **FIELD-02 — verified on one T400.** A staging lease follows the allocation,
  not the handle. `checkLeaseLifetime` in `tests/test_gpu_field_storage.cxx`
  verifies in 2D and 3D that moving an edited field preserves exclusivity,
  replacing a handle leaves a read valid and a detached commit cannot change
  the replacement. Commit before replacing the last handle to retain access
  to the edits. No change to move semantics was needed.
  `tests/test_problems_coupling.cxx` also leases a history source on rank
  zero only. All ranks refused the save and the original checkpoint still
  restored bit-for-bit. Two ranks shared one GPU; this was not a scaling run.
  Rebuild `test_gpu_field_storage`, `test_field_contract` and
  `test_problems_coupling` in each matching environment. The following
  selection passed 4/4 in `build` and 4/4 in `build-gpu`:

  ```bash
  OMP_NUM_THREADS=1 OMP_PROC_BIND=false ctest --test-dir "$tree" -j1 --no-tests=error \
    -R '^(field\.(residency|access_contract)|wave3\.problems_coupling(_mpi)?)$' -V
  ```

* **CK-01 — misleading ABM restart diagnostic.** On `fdf42d1`,
  `ctest --test-dir build -j1 -V -R '^test_checkpoint$'` reported a
  `1.430e-04` relative signature deviation. `workerAbm` requests
  `allow_history_reset=true`, which deliberately starts from AB1 even
  with saved history (`src/io/Checkpoint.cxx:219–235`). The test now
  requires both saved history and a reported reset, and labels the
  measurement accordingly. This is not a strict restart error.
  `phase3.abm_checkpoint_serial` and `phase3.abm_checkpoint_mpi` exercise
  strict continuation separately. No solver or gold value changed.
* **CK-02 — replacement failure coverage.** The writer creates a sibling
  temporary before replacing the destination (`src/io/Checkpoint.cxx:333–343,436–437`).
  Successful overwrite and malformed restore tests alone do not prove that
  a failed replacement preserves the previous checkpoint. With the sibling
  blocked by a directory, `checkpoint.integration` and `checkpoint.integration_np2`
  passed: every rank reported the expected creation error and a fresh solver
  recovered the original time and field bytes. This probes creation failure, not a crash
  during a write or a failure of the final rename.

* **REC-01 — fixed for the two Host controls.** Both initial
  recorder invocations exited 1 despite CTest reporting 1/1 passed.
  The recorder treated negative-control diagnostics such as `NaN conductivity`
  as computed metrics. After excluding recognized diagnostic text, both
  commands exited 0 with the same numerical and rank results. All 12 tests
  in `python3 tests/test_record_qualification.py` passed, including rejection
  of non-finite metrics. The original logs remain separate from the reruns.

* **FV-01 — verified on CUDA (T400).** The index described all mixed
  boundary solves as Host-only. Compare `steady_conduction` dispatch in
  `src/cli/SimRunProblems.cxx:642–643` with the Device branch in
  `src/problems/SteadyConductionProblem.cxx:460–562`. The index and manual
  now distinguish staged Device solves from Host-only equation lowering.
  P3 verified both linear (`7×13×1`, `L∞ rel = 1.12e-16`, `it = 1/1`,
  `balance_err = -4.36e-12`) and heterogeneous (`32×32×1`, variable `k(x,y)`
  and source `S(x)`, `L∞ rel = 1.43e-16`, `it = 23/23`,
  `balance_err = -4.90e-13`) Device solves against Host CLI outputs.
* **FV-02 — verified on CUDA (T400); direct CLI gap confirmed.** P3 ran both
  `boundary_evolution` forms with `--execution device`:
  * `model.equationSystem`: explicitly refused (`exit_code = 2`,
    `"2D mixed-boundary FV assembly is Host-only; no qualified resident device FV evolution solver exists (staged Host fallback is refused)"`).
  * direct `boundary_evolution`: silently completed (`exit_code = 0`,
    `manifest.execution = "device"`) even though
    `src/problems/BoundaryEvolutionProblem.cxx:310,398` runs through Host
    scratch (`copyFrom`). Tracked for bounded follow-up review (P5) without
    modifying `src/` in P3.
