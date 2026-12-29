# Engineering consolidation plan

Baseline: `f047303`. Branch: `engineering/consolidation-audit`.
Wave 1 boundary sampling is complete; Wave 2 fixes, Wave 3 measurements
and the first Wave 4 optimization are recorded below. This is a work
plan, not a qualification statement. Source references below use the baseline.

## Sequence and acceptance criteria

| Wave | Work | Evidence required to finish |
|---|---|---|
| 1. Audit | Review the subsystem inventory below without changing solver or test behaviour. Record failure triggers, affected users, source locations and missing checks. | Each area has a reviewed boundary and a disposition: reproduce, fix, measure, defer with reason, or no issue found in the sampled path. |
| 2. Correctness | Address reproducible rank divergence, unsafe dimensions, ownership errors and partial state updates first. Check split communicators and the installed SLOTH consumer. | Regression fails before each fix and passes afterwards. A rank-local failure must reach all peers without a hang, preserve committed state and allow retry. Run Host sanitizers where supported. |
| 3. Scaling diagnosis | Reproduce the two-rank deficit on reserved cores. Separate FFT execution, redistribution, reductions, local kernels, allocation and synchronization. Record topology, affinity, build, backend and raw timings. | A repeatable baseline and an attributed time budget for 1, 2 and 4 ranks, with uninstrumented controls. Identify the largest measured cost before changing kernels. |
| 4. Optimization | Change one measured bottleneck at a time. Compare workspace reuse, data movement or communication changes only where supported by wave 3. | Paired before/after runs on the same inputs and hardware, median and spread, peak memory, numerical invariants and regression checks. Report missed targets; do not lower them. |
| 5. Architecture | Review shared HDF5 helpers, resolver passes, CLI parsing, FFT plans and integrator workspaces. Extract only where duplicated behaviour or ownership ambiguity is demonstrated. | Private implementation changes preserve public headers, persisted formats, diagnostics where contractual, codegen baselines and installed consumer behaviour. Check layer boundaries and Doxygen. |
| 6. Qualification | Publish an evidence matrix by model, execution mode and dimension. Separate analytical verification, physical validation, regression and performance. Exercise clean builds, installation, Python and downstream consumers. | Record exact commands, revision, toolchain, hardware, tolerances, results and exclusions. Run applicable Host, Host+MGIS and CUDA suites separately. Mark unavailable platforms untested. |

Use 2D before 3D at every milestone. Keep MPI tests sequential with one
OpenMP thread per rank. Do not mix Spack views. Use focused tests for each
change and the [build runbook](../.agents/skills/alouette-build-and-test/SKILL.md)
for qualification. No new physics or backend expansion is planned here.

## Wave 1 inventory

| Boundary | Review question | State |
|---|---|---|
| Core, fields and embedding | `src/core/Field.cxx:80–108,598–610` checks contiguous strides and retains an optional lifetime token. Without one the caller owns the buffer. | No defect seen there. Recheck split communicator lifetime with `tests/installed_consumer/sloth_field.cxx:470–504` after installation. |
| I/O, problems and materials | MGIS save/load preflight and field-state restore commit. | MPI-01, MPI-02 and IO-01 addressed; retest HDF5 shutdown with aligned dependencies. |
| FFT, time and device runtime | Host M2 advances through transform, nonlinear and update phases (`src/time/StabilizedSemiImplicit.cxx:725–739`). | Measure phases alongside existing transform counts (`:1161–1173`); do not infer device costs. |
| Models, thermal and homogenization | VER-01 plus analytic flux divergence in `tests/test_thermal_flux_conservation.cxx:49–95`. | Keep independent checks separate from decomposition snapshots. |
| Equations, physics, assembly and codegen | `src/equations/EquationResolver.cxx:1754–1760` assumes portable contributions; device assembly consumes that report (`src/assembly/SpectralAssembly.cxx:1213–1255`). | Cross-check each supported contribution against generated kernels and refusal cases before expanding support. No unsupported case reproduced. |
| CLI, Python and packaging | Python exposes history reset (`src/python/solver.cxx:865–887`); CLI restart permissions differ by command (`src/cli/main.cxx:279–314`, `src/cli/sim_run.cxx:416–434`). | Preserve strict defaults. Document differences before consolidating parsing; test C++ exports (`src/CMakeLists.txt:375–388`) separately from build-tree Python. |

## Wave 1 findings

### MPI-01: MGIS staging allocation before collective creation

**Reproduced with temporary fault injection; fixed locally.** In
`src/materials/MgisLawStateIo.cxx:178–199`, slab allocation preceded
collective dataset creation without a coordinated check. Throwing
`std::bad_alloc` immediately before slab allocation on rank zero only,
on the second 2D save, stalled the two-rank run until manual termination
after 49 s. Moving the checked slab allocation, temporary path, dataset
names and transfer diagnostics into collective preflight before file
creation let the injected test pass in 0.42 s. This tests a single failed
allocation, not sustained memory exhaustion.

The injection was removed. The permanent 2D test uses a rank-zero negative
offset to refuse an overwrite, reloads the previous plastic strain and
verifies rank-specific replacement values after retry. Both phase3 tests
passed on the final Host+MGIS build. Verbose output still reports
`PropList::~PropList - H5Pclose failed` after PASS (eight per process);
the adapter contract control did not. Running `test_phase3_mgis` without
arguments (usage exit 2, no checkpoint I/O) also produced eight warnings.
`readelf -d` shows MGIS directly needs system serial HDF5 C and C++;
`LD_DEBUG=bindings` shows `libhdf5_serial_cpp.so.103` resolving `H5Pclose`
to Spack's parallel `libhdf5.so.310`. Retest with aligned dependencies
before qualifying this stack; do not suppress HDF5 diagnostics.

### MPI-02: overflow in MGIS slab validation

**Reproduced and fixed locally.** `src/materials/MgisLawStateIo.cxx:97–102,269–274`
added signed offsets and local lengths. With `INT_MAX` on rank zero only,
both ranks reached HDF5 instead of rejecting the slab on save and load
(`mgis.phase3_mpi_np2`, CTest exit 8). Both paths now check the offset
before subtracting it from the global extent. The 2D regression in
`tests/test_phase3_mgis.cxx` requires the slab diagnostic on both ranks,
then reloads and saves on the same communicator. Host+MGIS Release:
`OMP_NUM_THREADS=1 ctest --test-dir build-mgis -j1 -R '^mgis\.phase3_(mpi_np2|serial)$' --output-on-failure`
passed 2/2 after rebuilding `test_phase3_mgis`. This does not test MPI-01.

### IO-01: field-state restore after successful reads

**Host partial update reproduced and fixed locally.** On `38ae1da`, a
read-only final history destination on rank zero caused that rank to throw
while its peer returned success. Both had changed the first current field
from the sentinel −17 to 0.2. The serial case also partially updated.
`loadFieldStateH5` now checks writability and shapes and allocates all Host
fields collectively before dataset reads. Commit uses those same fields
as sources for `copyFrom`, removing the extra per-device-field Host
allocation formerly at `src/problems/PostProcessing.cxx:292–304`.
The serial and two-rank `wave3.problems_coupling` regressions failed before
the fix and passed afterward, including retry; both `eq.problem_restart`
cases passed. A second regression on an NVIDIA T400 reproduced partial
restore with an active read lease on the final device history field.
Preflight now releases cached staging and rejects active leases before
commit. Both CUDA coupling cases (serial and two ranks sharing one GPU)
passed, including bitwise comparison of all current and history fields on
retry. Rollback after a hardware transfer failure is not established.

### VER-01: distinguish analytical checks from stored results

**Coverage sample, not a test run.** The CH dispersion relation
(`tests/test_ch_spinodal_decomposition.cxx:104–126`) and continuum laminate
stiffness (`tests/reference/laminate_stiffness.h:24–34`,
`tests/test_m5_laminate.cxx:712–718`) provide independent comparisons.
The short- and long-time values in `tests/test_m2_np_invariance.cxx:174–185`
come from a one-rank run. They check decomposition consistency, not the
physical accuracy of nonlinear coarsening. Inventory existing nonlinear
benchmarks before proposing an independent reference, with a stated regime,
finite-size limits and statistical tolerance. Do not treat recorded-only
quantities as acceptance tests.

### PERF-01: M2 strong scaling

**Observed, not diagnosed.** Three sequential runs with the existing
`build-mgis` Release build (Host, Open MPI 4.1.8) all returned CTest status
8 in strict mode. These runs were not on a reserved node. The world-size
and energy checks passed; the two-rank speedup missed 1.3× in every run.

| Trial | 1 rank (s) | 2 ranks (s) | 4 ranks (s) | 8 ranks (s) | 2-rank speedup | 4-rank speedup |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.1317 | 0.1212 | 0.0837 | 0.0458 | 1.09× | 1.57× |
| 2 | 0.1362 | 0.1174 | 0.0610 | 0.0471 | 1.16× | 2.23× |
| 3 | 0.1284 | 0.1154 | 0.0581 | 0.0470 | 1.11× | 2.21× |

Reproduce with the matching CPU Spack view first on `PATH`:

```bash
OMP_NUM_THREADS=1 ALOUETTE_STRICT_SCALING=1 \
  ctest --test-dir build-mgis -R '^m2\.strong_scale$' -V
```

Times are medians of five consecutive 40-step windows on a fixed 256²
problem, not whole-job times. Each window uses the slowest rank
(`tests/test_m2_strong_scale.cxx:62–76`). The driver invokes `mpirun` from
`PATH` with Open MPI binding flags, not the configured CMake launcher
(`tests/test_m2_strong_scale.cxx:95–104`, `tests/CMakeLists.txt:27–35`).
Check actual bindings and launcher identity before comparing machines.
Default CTest success is not evidence that the strict targets were met.

#### Wave 3 placement control (`b98002a`)

Host+MGIS Release, Xeon Gold 6226R, two sockets, 16 physical cores each,
not reserved. Run each row in order, reversing order on even trials:

```bash
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np "$np" --map-by "$map" \
  --bind-to core --report-bindings build-mgis/tests/test_m2_strong_scale worker
```

| np / map | Verified cores | Trials 1–5 (ms per 40 steps) | Median (ms) | Ratio of medians |
|---|---|---|---:|---:|
| 1 / core | 0 | 181.45, 121.22, 121.67, 123.51, 123.38 | 123.38 | 1.00× |
| 2 / core | 0, 1 | 91.37, 109.46, 108.77, 108.08, 108.37 | 108.37 | 1.14× |
| 2 / socket | 0, 16 | 122.90, 115.80, 118.90, 100.93, 117.74 | 117.74 | 1.05× |
| 4 / core | 0–3 | 76.10, 80.39, 57.80, 58.44, 56.71 | 58.44 | 2.11× |

Verified all 20 world sizes and bindings. Final energy spread was below
`1.2e-11`. Neither two-rank placement reached 1.3× in four of five paired
trials. The only pass for each was against the slowest single-rank run.
Cross-socket placement did not resolve the deficit. This does not isolate
the cause. Next: measure transform, redistribution and local update times
on cores 0–3 alongside uninstrumented controls.

#### Wave 3 phase timing (`fe225c4`)

An isolated profiling worker used the Release compile and link commands
with temporary copies of `StabilizedSemiImplicit.cxx` and the M2 driver.
`PMPI_Wtime` bracketed `forwardUnchecked`, `inverseUnchecked` and
`applyUpdate`; MPI wrappers timed collectives and point-to-point calls
inside each 40-step window. No extra synchronization was added to the
timed region. Five pairs per rank count alternated control/probe order
on the same cores as above (`--map-by core`). All 30 rank counts and
bindings matched; final energy spread was below `1.2e-11`.

Times in ms. For each launch select the slowest rank in the median
window; report the median launch and its own breakdown, not a sum of
independently selected phase maxima.

| Ranks | Control | Probe | MPI inside FFT | FFT excluding MPI | Update | Remaining step |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 130.108 | 127.972 | 0.000 | 49.661 | 2.788 | 75.523 |
| 2 | 109.901 | 110.003 | 10.658 | 56.815 | 1.236 | 41.294 |
| 4 | 57.305 | 57.680 | 8.317 | 27.260 | 0.579 | 21.524 |

Every window on every rank had 80 forward and 80 inverse transforms.
At 2 and 4 ranks the only observed wrapped MPI calls inside the step
were 320 `MPI_Alltoallv` calls per window, all inside transforms. Their
time includes waiting for peers. Probe and control medians differed by
less than 2%; this is not a bound on timing error.

The two-rank transform path **outside MPI** took more time per rank than
the single-rank path, despite half the local data. That interval includes
local FFTs, packing, unpacking and backend overhead; it is not pure FFT
arithmetic. The remaining step includes nonlinear work and validation.
Next isolate local transform shapes and packing before proposing a change.
Repeat on reserved cores before treating this as qualification evidence.

#### Wave 3 local transforms and redistribution (`fe225c4`)

Repeated five alternating control/probe pairs for each grid and rank count,
holding the domain length at 128 and changing only `kN` for the larger
worker. The timing probe bracketed PocketFFT calls in
`src/fft/FieldFftHostPlan.cxx` and the complex-double heFFTe all-to-all-v
reshape on this Linux build. The intervals before and after `MPI_Alltoallv`
include packing and unpacking respectively, **not** just copies. Other FFT
is the balance of the transform interval. Same median-window selection as
above; all columns in ms per 40 steps, rounded independently.

| Grid | Ranks | Control | Probe | PocketFFT | Before MPI | MPI | After MPI | Other FFT | Outside FFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256² | 1 | 127.04 | 124.96 | 45.64 | 0 | 0 | 0 | 1.23 | 78.09 |
| 256² | 2 | 109.82 | 109.57 | 26.05 | 8.42 | 10.77 | 11.06 | 12.13 | 41.15 |
| 256² | 4 | 57.36 | 57.52 | 12.70 | 4.03 | 8.24 | 5.33 | 5.00 | 22.22 |
| 512² | 1 | 674.04 | 653.32 | 272.58 | 0 | 0 | 0 | 8.42 | 372.32 |
| 512² | 2 | 619.49 | 642.47 | 132.87 | 46.50 | 52.86 | 66.29 | 119.84 | 224.10 |
| 512² | 4 | 272.90 | 283.12 | 62.63 | 18.98 | 38.57 | 30.03 | 27.46 | 105.45 |

Verified bindings, world sizes and within-grid energy spreads below
`5.3e-11` across 60 launches. Probe/control medians differed by less than
4%. Each rank-window had 80 R2C, 160 C2C and 80 C2R PocketFFT calls.
Distributed windows had 320 reshapes and 320 matching all-to-all-v calls.
At two ranks the real batches were 128 and 256 lines respectively; complex
batches split 65/64 and 129/128, all unit stride.

**Local arithmetic scales; redistribution costs offset the savings.**
The two-rank controls achieved 1.16× and 1.09×. At 256² the two-rank
reshape alone took 30.25 ms, exceeding the 19.59 ms saved in PocketFFT.
At 512² the reshape took 165.65 ms versus 139.71 ms saved. The larger
grid also shows a substantial unexplained transform balance.

Five additional two-rank probes per grid timed the protective input copies
at `src/fft/FieldFft.cxx:326,369`. In the median launches they accounted
for 2.08 of 12.56 ms and 28.02 of 123.88 ms of other FFT time respectively.
Keep those safeguards, especially for the known 1D input clobber. Next
separate local reorders and backend copies from the remaining balance,
then compare supported reshape plans against the same controls. These
isolated probes did not change production code or establish a speedup.

#### Wave 4: strided distributed 2D transforms

Three additional default-plan probes per grid timed heFFTe's local
complex transpose at two ranks. The median launches spent 8.58 of 11.27 ms
(256²) and 86.05 of 121.04 ms (512²) of the remaining FFT balance in
160 local transposes per 40 steps. These probes are separate from the
unmodified timing comparisons below.

On `fe225c4`, isolated workers changed only the heFFTe plan options.
Six rounds on cores 0–3 rotated the six two-rank 256² choices. Median
times in ms: default 109.26, fixed all-to-all 110.16, point-to-point
107.80, pipelined 106.55, slab 108.40, **strided 87.83**. For 512² and
the four-rank comparisons, alternate default/strided order. All 84
launches matched requested bindings and world sizes and stayed within
`1e-9` of their grid's single-rank final energy.

| Grid | Ranks | Default median (ms) | Strided median (ms) | Paired wins | Strided speedup vs 1 rank |
|---|---:|---:|---:|---:|---:|
| 256² | 2 | 109.26 | 87.83 | 6/6 | 1.44× |
| 256² | 4 | 57.79 | 48.21 | 6/6 | 2.62× |
| 512² | 2 | 625.82 | 511.66 | 6/6 | 1.25× |
| 512² | 4 | 282.75 | 236.94 | 6/6 | 2.69× |

`FieldFftHostPlan.cxx` now disables reorder only for distributed 2D Host
PocketFFT R2C. Use the agreed global depth, never local pencil depth.
Serial direct transforms, input protection, 3D, C2C, FFTW and device
plans are unchanged. The solver invariance test now includes 65×47.

Host+MGIS: 13 focused FFT/solver checks and three 3D controls passed.
The CUDA build also passed three Host solver invariance checks; these
do not test device FFT performance. Five consecutive strict 256² CTest
runs passed with the original thresholds: NP2 1.58/1.47/1.42/1.52/1.43×,
NP4 2.95/2.49/2.53/2.55/2.58×. These are shared-host observations, not
reserved-node qualification. The 512² two-rank ratio remains below 1.3×.

#### Wave 4: peak memory and larger 2D grids (`7f74e12`)

Ran 45 Host+MGIS Release launches (three rounds per configuration, reversing
launch order in round two). Used the same 40-step timing windows, fixed
domain, core bindings and one thread per rank. For each `kN`, compared
the committed plan with a separate build overriding only `use_reorder`
back to `true`. The one-rank direct path is common to both. All world sizes
and bindings matched; final energies agreed with the respective one-rank
reference within `1e-9`.

Times are median ms per 40 steps. Speedup uses the same-grid serial median
divided by the strided median. Peak RSS is the median of each run's largest
rank high-water mark (`/usr/bin/time -f %M` per rank, converted to MiB).
It includes runtime and initialization, not just FFT workspace. Both plans
had the same median peak RSS at the observed precision.

| Grid | Ranks | Serial ms | Reordered ms | Strided ms (min–max) | Speedup | Peak MiB/rank |
|---|---:|---:|---:|---:|---:|---:|
| 256² | 2 | 127.57 | 109.13 | 87.36 (86.61–88.40) | 1.46× | 22.0 |
| 256² | 4 | 127.57 | 57.09 | 47.58 (40.82–49.19) | 2.68× | 20.5 |
| 512² | 2 | 646.22 | 615.95 | 499.63 (492.98–683.34) | 1.29× | 36.5 |
| 512² | 4 | 646.22 | 290.98 | 245.73 (241.46–251.47) | 2.63× | 27.5 |
| 1024² | 2 | 3531.75 | 3214.53 | 2918.32 (2709.36–3089.69) | 1.21× | 94.0 |
| 1024² | 4 | 3531.75 | 1916.49 | 1508.23 (1501.83–1658.04) | 2.34× | 56.5 |

Strided won 17/18 pairs; the exception was round three at 512², two ranks.
At 1024² the median time reduction was 9.2% on two ranks and 21.3% on
four. The improvement persists, but the two-rank speedup decreases with
grid size. The strict gate applies to 256², not the larger diagnostics.

#### 3D Host CH baseline (separate from the 2D optimization)

The optional volume worker uses a periodic cube of side 128, `dt=0.05`,
and noise indexed by all three global coordinates. The original 2D
driver and acceptance thresholds remain separate. From the CPU Spack view:

```bash
cmake --build build-mgis -j12 --target test_m2_strong_scale
for shape in 128x128x128 256x256x256; do
  for np in 1 2 4 8 16 32; do
    OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np "$np" --map-by core \
      --bind-to core --report-bindings \
      build-mgis/tests/test_m2_strong_scale worker "$shape"
  done
done
```

`RESULT` gives ranks, median seconds per **two-step window** and final
energy. Divide by two for time per step. One launch per configuration,
five windows each, slowest rank per window. Verified bindings on physical
cores 0 through `np-1`; 32 ranks span both sockets. Peak is the largest
per-rank RSS from separate GNU time reports as above.

| Grid | Ranks | ms/step | Mcells/s | Speedup | Efficiency | Peak MiB/rank |
|---|---:|---:|---:|---:|---:|---:|
| 128³ | 1 | 220.38 | 9.52 | 1.00× | 100% | 260 |
| 128³ | 2 | 248.19 | 8.45 | 0.89× | 44% | 171.5 |
| 128³ | 4 | 109.31 | 19.19 | 2.02× | 50% | 95.5 |
| 128³ | 8 | 84.53 | 24.81 | 2.61× | 33% | 58.5 |
| 128³ | 16 | 57.32 | 36.59 | 3.85× | 24% | 46 |
| 128³ | 32 | 26.65 | 78.68 | 8.27× | 26% | 50 |
| 256³ | 1 | 2471.65 | 6.79 | 1.00× | 100% | 1955 |
| 256³ | 2 | 2049.09 | 8.19 | 1.21× | 60% | 1243.5 |
| 256³ | 4 | 1334.32 | 12.57 | 1.85× | 46% | 632 |
| 256³ | 8 | 873.84 | 19.20 | 2.83× | 35% | 327 |
| 256³ | 16 | 779.16 | 21.53 | 3.17× | 20% | 181 |
| 256³ | 32 | 386.08 | 43.46 | 6.40× | 20% | 128.5 |

**Numerical cross-check.** Maximum absolute energy differences from one
rank were `1.03e-8` and `4.07e-7` respectively, exceeding the 2D gate's
`1e-9`. In separate diagnostic runs a temporary worker compared every
local row to the full serial field at its global offset after ten steps.
Maximum absolute field difference was zero for both grids at every tested
rank count. Re-summing the same bulk densities in `long double` located
the discrepancy in bulk summation: at 256³ the double-precision excess
was `4.106e-7` on one rank and `4.039e-9` on 32 ranks. This is not a
change to solver precision or tolerances. The extra checks are not part
of the timed worker.

#### Wave 4: Host diagnostic accumulation

After the baseline, changed the Host local finite sum used for bulk energy
and field totals to `long double`. This helps where it has more mantissa
bits than `double`. Device sums, MPI reductions, gradient sums and time
stepping retain their original precision. A uniform CH field on a unit
square checks the analytic energy 0.245025 on extended-precision hosts.

Repeating the volume workers at 1, 4 and 32 ranks gave a maximum absolute
energy difference from serial of `1.17e-10` or less on both grids. The
strict 256² gate passed (1.57× at two ranks, 2.88× at four). Its timed
windows exclude the final energy evaluation. Relinking the new uniform
test against `07d97d0`'s `DeviceStep.cxx` reproduced a `1.45e-13` error,
above the `1e-14` bound; the extended sum passed.

Timed `lyapunov()` separately on a fixed field after one CH step and one
warm-up evaluation. A temporary M2 worker checked each call against the
warm-up result. Six paired launches per configuration alternated old/new
order, one thread per core-bound rank. Entries are median ms per call
across launches, each using the median of five slowest-rank windows
(40 calls for 256², two for 128³).

| Grid | Ranks | Double | Extended | Change |
|---|---:|---:|---:|---:|
| 256² | 1 | 2.302 | 2.298 | −0.2% |
| 256² | 4 | 0.665 | 0.671 | +0.8% |
| 128³ | 1 | 122.814 | 122.429 | −0.3% |
| 128³ | 4 | 45.953 | 46.806 | +1.9% |

All timing ranges overlapped on this shared host. These observations
cover the complete energy diagnostic, not the reduction in isolation
or the cost of field totals alone.

#### Wave 4: distributed 3D Host R2C plans

On `f0e7a41`, a temporary worker rotated five options for five rounds
on 128³, one thread per core-bound rank. The serial median was 179.86
ms/step. Two ranks took 169.56 ms by default (1.06×), 170.32 with slabs,
164.07 with pipelined point-to-point and 140.62 with reorder disabled
(1.28×). The earlier slowdown did not repeat; its cause remains open.
The other comparisons alternated default and strided launch order for
four rounds. Each launch used the five two-step windows described above.

| Grid | Ranks | Default ms/step | Strided ms/step | Reduction | Paired wins |
|---|---:|---:|---:|---:|---:|
| 128³ | 2 | 169.56 | 140.62 | 17.1% | 5/5 |
| 128³ | 4 | 98.02 | 85.05 | 13.2% | 4/4 |
| 256³ | 2 | 1761.65 | 1502.01 | 14.7% | 4/4 |
| 256³ | 4 | 988.79 | 841.07 | 14.9% | 4/4 |

Extended the existing Host PocketFFT R2C strided plan to 3D and removed
the now-unused global depth argument. Serial, C2C, FFTW and device plans
are unchanged. With the rebuilt worker, energies at 2/4/8/32 ranks on
both cubes agreed with the extended-sum serial references within `1.17e-10`.
These shared-host timings do not qualify other shapes or placements.

#### Wave 4: two-field Allen–Cahn baseline

Use the volume command above with `worker-ac` instead of `worker` and
omit the shape for 256². The grain-growth model starts with a centered
diffuse disk or sphere of radius 32 in a periodic domain of side 128,
`dt=0.01`. The worker requires finite endpoint energies and a net decrease.
Energy evaluations are outside the timed windows. This is a diagnostic,
not a change to the CH scaling gate.

Three Host+MGIS launches per case, reversing rank order in round two.
Verified world sizes and core bindings. Reported medians use the same
five timing windows and largest-rank RSS convention as above. Throughput
counts grid cells, not field values.

| Grid | Ranks | ms/step | Mcells/s | Speedup | Efficiency | Peak MiB/rank |
|---|---:|---:|---:|---:|---:|---:|
| 256² | 1 | 10.675 | 6.14 | 1.00× | 100% | 36.5 |
| 256² | 2 | 7.704 | 8.51 | 1.39× | 69% | 28.5 |
| 256² | 4 | 3.916 | 16.74 | 2.73× | 68% | 23.5 |
| 256² | 8 | 2.580 | 25.40 | 4.14× | 52% | 21.5 |
| 256² | 16 | 1.623 | 40.38 | 6.58× | 41% | 21.5 |
| 256² | 32 | 1.851 | 35.40 | 5.77× | 18% | 26 |
| 128³ | 1 | 869.344 | 2.41 | 1.00× | 100% | 647.5 |
| 128³ | 2 | 641.101 | 3.27 | 1.36× | 68% | 365 |
| 128³ | 4 | 377.211 | 5.56 | 2.31× | 58% | 192 |
| 128³ | 8 | 273.129 | 7.68 | 3.18× | 40% | 106.5 |
| 128³ | 16 | 241.623 | 8.68 | 3.60× | 22% | 70.5 |
| 128³ | 32 | 101.198 | 20.72 | 8.59× | 27% | 63.5 |

Maximum absolute final energy difference from serial: `1.82e-12` in
2D and `1.86e-9` in 3D. All distributed 3D results exceeded the `1e-9`
comparison target (maximum relative difference `1.18e-15`). A separate
worker checked all 4,194,304 final field values on 128³ by global offset:
maximum absolute difference was zero at every rank count. Extending the
Host gradient accumulator alone did not reduce the worst discrepancy;
that experiment was reverted. The energy discrepancy remains open.

#### Wave 4: five-field multiphase Host baseline

The fission-gas rank-invariance worker now accepts optional scaling modes.
Use a fresh writable anchor directory shared by all ranks and run one
rank first for each shape:

```bash
cmake --build build-mgis -j12 --target test_fission_gas_rank_invariance
anchor=$(mktemp -d)
for mode in --scale-2d --scale-3d; do
  for np in 1 2 4 8 16 32; do
    OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np "$np" --map-by core \
      --bind-to core --report-bindings \
      build-mgis/tests/test_fission_gas_rank_invariance "$anchor" "$mode"
  done
done
```

Three order parameters plus gas and vacancy concentrations use the
rank-invariance test's parameters and global-index initial conditions.
Active-axis spacing is `2π/32`, `dt=0.01`. `SECONDS_PER_STEP` reports
world size and the median of five four-step windows (maximum rank time
per window divided by four). Checkpoint I/O and comparisons are untimed.
Three launches per case, reversing order in round two, with verified
bindings. Peak RSS includes verification: distributed runs allocate a
second solver to load the serial checkpoint, unlike the one-rank writer.

| Grid | Ranks | ms/step | Mcells/s | Speedup | Efficiency | Peak MiB/rank |
|---|---:|---:|---:|---:|---:|---:|
| 256² | 1 | 25.384 | 2.58 | 1.00× | 100% | 56.5 |
| 256² | 2 | 17.888 | 3.66 | 1.42× | 71% | 60.5 |
| 256² | 4 | 9.832 | 6.67 | 2.58× | 65% | 41.5 |
| 256² | 8 | 6.611 | 9.91 | 3.84× | 48% | 33.5 |
| 256² | 16 | 4.521 | 14.50 | 5.62× | 35% | 30.5 |
| 256² | 32 | 4.770 | 13.74 | 5.32× | 17% | 33.5 |
| 64³ | 1 | 133.008 | 1.97 | 1.00× | 100% | 176 |
| 64³ | 2 | 105.241 | 2.49 | 1.26× | 63% | 186 |
| 64³ | 4 | 53.014 | 4.95 | 2.51× | 63% | 105.5 |
| 64³ | 8 | 30.798 | 8.51 | 4.32× | 54% | 66.5 |
| 64³ | 16 | 23.310 | 11.25 | 5.71× | 36% | 48 |
| 64³ | 32 | 15.843 | 16.55 | 8.40× | 26% | 41.5 |

All five final fields matched the serial checkpoints bit for bit in
all 30 distributed launches. The largest absolute energy discrepancy
was `5.69e-14` or less on both grids. These shared-host observations
check decomposition invariance, not physical validation.

#### Wave 4: M4 thermal homogenization

The optional `test_m4_rank_invariance` scaling modes apply a unit gradient
normal to four equal layers of conductivity 1, 4, 10 and 100. The layers
vary along y in 2D and z in 3D. With harmonic face conductivities the
series answer is exactly `4 / (1 + 1/4 + 1/10 + 1/100) = 50/17`.
Each solve must converge within 2000 iterations at `eta <= 1e-10` and
match that conductivity within `1e-8` relative.

```bash
cmake --build build-mgis -j12 --target test_m4_rank_invariance
for mode in --scale-2d --scale-3d; do
  for np in 1 2 4 8 16 32; do
    OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np "$np" --map-by core \
      --bind-to core --report-bindings \
      build-mgis/tests/test_m4_rank_invariance "$mode"
  done
done
```

`LAMINATE` reports ranks, sample index, slowest-rank solve seconds,
iterations, residual and effective conductivity. One Host+MGIS launch
per configuration, five solves on the same cell, resetting gradient
and Anderson history before each timed solve. Bindings and world sizes
verified; peak RSS is the largest rank high-water mark. Speedup uses
median time to convergence, **not** a fixed iteration count.

| Grid | Ranks | Iterations | ms/solve | Speedup | Efficiency | Peak MiB/rank |
|---|---:|---:|---:|---:|---:|---:|
| 256² | 1 | 76 | 654.99 | 1.00× | 100% | 37.5 |
| 256² | 2 | 75 | 401.95 | 1.63× | 82% | 28.5 |
| 256² | 4 | 79 | 227.67 | 2.88× | 72% | 23 |
| 256² | 8 | 78 | 138.75 | 4.72× | 59% | 21 |
| 256² | 16 | 75 | 84.19 | 7.78× | 49% | 21 |
| 256² | 32 | 76 | 74.01 | 8.85× | 28% | 25.5 |
| 64³ | 1 | 83 | 4901.41 | 1.00× | 100% | 147.5 |
| 64³ | 2 | 81 | 3157.34 | 1.55× | 78% | 86.5 |
| 64³ | 4 | 85 | 1779.57 | 2.75× | 69% | 52.5 |
| 64³ | 8 | 85 | 1114.48 | 4.40× | 55% | 36.5 |
| 64³ | 16 | 81 | 830.15 | 5.90× | 37% | 31 |
| 64³ | 32 | 77 | 405.12 | 12.10× | 38% | 29.5 |

All 60 solves converged. The maximum relative error was below `4.49e-11`
in 2D and `2.60e-11` in 3D. This checks one thermal tensor column on a
shared host, not arbitrary microstructures or mechanical homogenization.

#### Wave 4: M5 mechanical homogenization (R2C and C2C)

The optional `test_m5_rank` scaling modes apply a unit normal strain
across four equal mixed-Poisson-ratio layers (`mu = {1, 2, 5, 10}`,
`lambda = {1.5, 2, 7.5, 12}`; 10× shear contrast). The layers vary along
y in 2D (`256²`) and z in 3D (`64³`). On the voxel-centred scheme the
exact continuum response is `C*_{axis,axis} = 13440/1817`, transverse
coupling `C*_{b,axis} = 5260/1817` (`b != axis`, `b in {0, 1, 2}`), and
zero shear. Each solve starts from a deterministic zero-mean
global-index perturbation (zero mean along x on every `(j, k)` line so
non-zero `k_x` modes are exercised while preserving `<eps> = E`) and
must converge within 2000 iterations at `eta <= 1e-10`, matching the
exact normal and transverse entries within `1e-8` relative, shears
within `1e-9 * C*_{axis,axis}`, and `<eps>` within `1e-10`.

```bash
cmake --build build-mgis -j12 --target test_m5_rank
for mode in --scale-2d --scale-3d; do
  for kind in r2c c2c; do
    for np in 1 2 4 8 16 32; do
      OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np "$np" --map-by core \
        --bind-to core --report-bindings \
        /usr/bin/time -f "RSS_KB %M" \
        build-mgis/tests/test_m5_rank "$mode" "$kind"
    done
  done
done
```

`LAMINATE` reports FFT kind, ranks, sample index, slowest-rank solve
seconds, iterations, residual, normal stiffness, maximum relative error,
and maximum absolute shear error. One Host+MGIS Release launch per
configuration, five solves on the same cell, resetting strain, applying
the perturbation, and clearing Anderson history before each timed solve
(setup is untimed). Bindings and world sizes were verified on physical
cores `0..np-1`; peak RSS is the largest rank high-water mark rounded to
0.5 MiB. Every solve converged in exactly 44 iterations. Speedup uses
same-grid, same-FFT median time to convergence; `Mcells/s` is
per-iteration cell throughput (`Ncells / (s_per_iter * 1e6)`).

| Grid | FFT | Ranks | Iterations | ms/solve | ms/iter | Mcells/s | Speedup | Efficiency | Peak MiB/rank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256² | R2C | 1 | 44 | 1026.31 | 23.33 | 2.81 | 1.00× | 100% | 73 |
| 256² | R2C | 2 | 44 | 634.13 | 14.41 | 4.55 | 1.62× | 81% | 46.5 |
| 256² | R2C | 4 | 44 | 327.38 | 7.44 | 8.81 | 3.13× | 78% | 32 |
| 256² | R2C | 8 | 44 | 230.88 | 5.25 | 12.49 | 4.45× | 56% | 26 |
| 256² | R2C | 16 | 44 | 162.35 | 3.69 | 17.76 | 6.32× | 40% | 23.5 |
| 256² | R2C | 32 | 44 | 123.92 | 2.82 | 23.27 | 8.28× | 26% | 27 |
| 256² | C2C | 1 | 44 | 1557.42 | 35.40 | 1.85 | 1.00× | 100% | 84 |
| 256² | C2C | 2 | 44 | 1168.76 | 26.56 | 2.47 | 1.33× | 67% | 52.5 |
| 256² | C2C | 4 | 44 | 586.83 | 13.34 | 4.91 | 2.65× | 66% | 35 |
| 256² | C2C | 8 | 44 | 385.47 | 8.76 | 7.48 | 4.04× | 51% | 27.5 |
| 256² | C2C | 16 | 44 | 294.34 | 6.69 | 9.80 | 5.29× | 33% | 25.5 |
| 256² | C2C | 32 | 44 | 187.97 | 4.27 | 15.34 | 8.29× | 26% | 27.5 |
| 64³ | R2C | 1 | 44 | 4608.93 | 104.75 | 2.50 | 1.00× | 100% | 244 |
| 64³ | R2C | 2 | 44 | 3006.93 | 68.34 | 3.84 | 1.53× | 77% | 135.5 |
| 64³ | R2C | 4 | 44 | 1615.33 | 36.71 | 7.14 | 2.85× | 71% | 77 |
| 64³ | R2C | 8 | 44 | 1024.30 | 23.28 | 11.26 | 4.50× | 56% | 49 |
| 64³ | R2C | 16 | 44 | 886.89 | 20.16 | 13.01 | 5.20× | 32% | 37 |
| 64³ | R2C | 32 | 44 | 506.07 | 11.50 | 22.79 | 9.11× | 28% | 33 |
| 64³ | C2C | 1 | 44 | 6433.33 | 146.21 | 1.79 | 1.00× | 100% | 284.5 |
| 64³ | C2C | 2 | 44 | 5162.55 | 117.33 | 2.23 | 1.25× | 62% | 157.5 |
| 64³ | C2C | 4 | 44 | 2901.64 | 65.95 | 3.98 | 2.22× | 55% | 88 |
| 64³ | C2C | 8 | 44 | 1605.67 | 36.49 | 7.18 | 4.01× | 50% | 55 |
| 64³ | C2C | 16 | 44 | 1291.91 | 29.36 | 8.93 | 4.98× | 31% | 41 |
| 64³ | C2C | 32 | 44 | 861.54 | 19.58 | 13.39 | 7.47× | 23% | 38.5 |

All 120 solves converged. Across 24 launches, maximum relative error was
`2.262e-11` for both 2D R2C and C2C, and `7.354e-12` for both 3D R2C and
C2C; worst absolute shear error was `1.735e-26` (2D) and `7.125e-27`
(3D).

**R2C vs C2C.** At 1 rank, C2C took `1.52×` R2C in 2D and `1.40×` in 3D,
with peak RSS higher by 11.0 MiB (+15%) and 40.5 MiB (+17%). Across
distributed runs the timing gap widened: C2C/R2C reached `1.84×` (2D,
np=2), `1.79×` (2D, np=4), `1.72×` (3D, np=2), and `1.80×` (3D, np=4),
with R2C remaining 28–46% faster and using 1.8–14.3% less peak memory
per rank across all configurations. Distributed Host PocketFFT currently
disables `use_reorder` only for `FftKind::R2C`, not `FftKind::C2C`, in
`src/fft/FieldFftHostPlan.cxx`; that asymmetry is consistent with the
wider distributed C2C/R2C gap at 2–4 ranks, though it was not isolated
with a paired C2C probe here.

**Shared-host note.** This machine is shared with other users, so the
high-rank (16–32 core) efficiencies reflect shared-host contention and
are not reserved-node qualification. This measures one normal column of
linear elasticity on Host only, not MGIS/plasticity or device execution.

#### Wave 4: strided distributed Host C2C plans

Disabling `opts.use_reorder` for distributed Host PocketFFT C2C
initially threw `2D executors are not implemented for pocketfft_backend`
because heFFTe's `fft3d` planner requests a 2D local executor on slabs
when `use_reorder` is false. Implemented native 1D/2D/3D multi-axis
execution in `pocketfft_c2c_executor` (`src/fft/FieldFftHostPlan.cxx`)
by mapping `box.order` directly to PocketFFT axes with zero local
transposes, then enabled `opts.use_reorder = false` for both R2C and
C2C on Host PocketFFT. Serial direct PocketFFT, FFTW, `HeffteBackend.cxx`,
and device plans are unchanged.

Paired alternating comparison against the saved baseline binary
(`/tmp/test_m5_rank_c2c_reordered`, same static build flags), four
rounds per configuration reversing launch order on even rounds, five
solves per launch on physical cores `0..np-1` (verified bindings,
44 iterations every solve, identical max relative errors `2.262e-11` in
2D and `7.285e-12` in 3D):

| Grid | Ranks | Reordered ms (min–max) | Strided ms (min–max) | Reduction | Paired wins | Peak MiB/rank (reo / str) |
|---|---:|---:|---:|---:|---:|---:|
| 256² | 2 | 1159.51 (1150.98–1166.38) | 1009.94 (1007.41–1024.10) | 12.9% | 4/4 | 52.5 / 52.5 |
| 256² | 4 | 601.03 (591.43–604.02) | 517.76 (512.42–526.81) | 13.9% | 4/4 | 35 / 35 |
| 64³ | 2 | 5131.26 (5103.69–5259.20) | 4606.76 (4586.44–4694.86) | 10.2% | 4/4 | 157.5 / 157 |
| 64³ | 4 | 2920.87 (2904.73–2939.55) | 2672.56 (2650.24–2711.90) | 8.5% | 4/4 | 88 / 88 |

Note: in one 64³ `np=2` strided round, concurrent stderr interleaved two
`RSS_KB` lines (`RSS_KB RSS160768`); the uncorrupted sibling rounds all
reported 157–157.5 MiB.

Re-ran the 1–32 rank M5 C2C sweep with the strided executor using the
exact command above (one Host+MGIS launch per configuration, five solves
each, verified core bindings, 44 iterations every solve, worst relative
errors `2.262e-11` in 2D and `7.354e-12` in 3D, worst shears
`1.735e-26` and `3.029e-27`). `C2C/R2C` compares against the R2C
medians recorded above.

| Grid | Ranks | ms/solve | ms/iter | Mcells/s | Speedup | Efficiency | Peak MiB/rank | vs old C2C | C2C/R2C (was) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256² | 1 | 1545.07 | 35.12 | 1.87 | 1.00× | 100% | 83.5 | −0.8% | 1.51× (1.52×) |
| 256² | 2 | 1019.80 | 23.18 | 2.83 | 1.52× | 76% | 52.5 | −12.7% | 1.61× (1.84×) |
| 256² | 4 | 515.49 | 11.72 | 5.59 | 3.00× | 75% | 35.5 | −12.2% | 1.57× (1.79×) |
| 256² | 8 | 337.95 | 7.68 | 8.53 | 4.57× | 57% | 27.5 | −12.3% | 1.46× (1.67×) |
| 256² | 16 | 268.64 | 6.11 | 10.73 | 5.75× | 36% | 25 | −8.7% | 1.65× (1.81×) |
| 256² | 32 | 163.90 | 3.73 | 17.59 | 9.43× | 29% | 27.5 | −12.8% | 1.32× (1.52×) |
| 64³ | 1 | 6531.71 | 148.45 | 1.77 | 1.00× | 100% | 284.5 | +1.5% | 1.42× (1.40×) |
| 64³ | 2 | 4706.86 | 106.97 | 2.45 | 1.39× | 69% | 157.5 | −8.8% | 1.57× (1.72×) |
| 64³ | 4 | 2722.96 | 61.89 | 4.24 | 2.40× | 60% | 88 | −6.2% | 1.69× (1.80×) |
| 64³ | 8 | 1559.43 | 35.44 | 7.40 | 4.19× | 52% | 54.5 | −2.9% | 1.52× (1.57×) |
| 64³ | 16 | 1285.71 | 29.22 | 8.97 | 5.08× | 32% | 41 | −0.5% | 1.45× (1.46×) |
| 64³ | 32 | 834.41 | 18.96 | 13.82 | 7.83× | 24% | 38 | −3.1% | 1.65× (1.70×) |

Added uneven-grid distributed C2C invariance checks to
`tests/test_r2c_solver.cxx` (`65×47` 2D at `np=1,2,4` and `33×25×19` 3D
at `np=1,4`). Verification after rebuilding affected targets:
- Host+MGIS (`build-mgis`): **48/48** serial (including
  `t.monotone_schedule`, `m4.three_d`, `m5.three_d`) and **36/36** MPI
  (`fft.r2c_ceiling_2d_np40` rerun standalone with
  `OMPI_MCA_rmaps_base_oversubscribe=1` on this 32-core host).
- CUDA build Host checks (`build-gpu`, isolated `alouette-gpu` view):
  `FieldFftHostPlan.cxx` compiled cleanly under `nvcc_wrapper`, and
  all 5 `m2.r2c_{np_invariance,three_d}_*` Host tests passed (5/5).

These remain shared-host observations, not reserved-node qualification.

#### Wave 4: single-GPU CUDA baseline (NVIDIA T400 4GB)

Added opt-in single-GPU (`np=1`) `--device` modes to
`tests/test_m2_strong_scale.cxx`,
`tests/test_fission_gas_rank_invariance.cxx`,
`tests/test_m4_rank_invariance.cxx` and `tests/test_m5_rank.cxx`
(backend-free public headers only; each refuses `np != 1`, checks zero
`H2D`/`D2H` `Field` transfers during the timed region, and prints
`DEVICE_MEM` accounting).

**Hardware & toolchain:** single `NVIDIA T400 4GB` (`sm_75`,
`4096 MiB` GDDR6, `31.32 W` power limit, driver `580.178.04`) on a
shared dual-socket Xeon Gold 6226R host. Built with `build-gpu`
(Release, `nvcc_wrapper` / CUDA `12.9.1`, Kokkos `4.7.04`
`cuda_arch=75` via `DT_RPATH`, heFFTe with cuFFT, isolated
`alouette-gpu` Spack view). Verified `RPATH` lists the `sm_75` Kokkos
prefix ahead of view `lib/` on all four executables, and observed **0**
`Kokkos::Cuda::initialize WARNING` lines across all launches.

```bash
PATH=<alouette-gpu-view>/bin:$PATH
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np 1 --map-by core \
  --bind-to core /usr/bin/time -f "RSS_KB %M" \
  build-gpu/tests/test_m2_strong_scale worker 256x256 --device
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np 1 --map-by core \
  --bind-to core /usr/bin/time -f "RSS_KB %M" \
  build-gpu/tests/test_fission_gas_rank_invariance <anchor_dir> --scale-2d --device
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np 1 --map-by core \
  --bind-to core /usr/bin/time -f "RSS_KB %M" \
  build-gpu/tests/test_m4_rank_invariance --scale-2d --device
OMP_NUM_THREADS=1 OMP_PROC_BIND=false mpirun -np 1 --map-by core \
  --bind-to core /usr/bin/time -f "RSS_KB %M" \
  build-gpu/tests/test_m5_rank --scale-2d r2c --device
```

Each configuration ran **three clean timed launches** (without GPU
polling) plus one separate untimed pass polling
`nvidia-smi --query-compute-apps=pid,used_gpu_memory` every ~20 ms to
record peak process GPU VRAM (all 15 cases captured 9–190 samples).
Every timed window passed the zero-`H2D`/`D2H` `Field` transfer gate
with `field_stage = 0`. Fresh `build-mgis` Host `np=1` references were
also captured in a separate CPU-view shell for CH, AC and FissionGas
anchors.

**Phase-field models (single GPU, `np = 1`, R2C):** `Mcells/s` counts
grid cells per second (`Ncells / (s_per_step * 1e6)`). `Field Dev` and
`cuFFT ws` come from `fieldStorageBytes()` and `workloadReport()`;
`Peak VRAM` is from the separate `nvidia-smi` pass; `Host RSS` is the
median GNU time high-water mark. Ratios vs Host `np=1` (fresh / plan
table) and `np=32` (plan table) are cross-architecture single-GPU
references, **not** multi-GPU scaling.

| Model / grid | ms/step med (min–max) | Mcells/s | Field Dev / cuFFT ws (MiB) | Peak VRAM (MiB) | Host RSS (MiB) | Max err vs Host | vs Host 1r fresh (plan) | vs Host 32r plan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CH `256²` | 1.320 (1.320–1.708) | 49.64 | 7.0 / 1.5 | 56 | 141.2 | `0` abs / `0` rel | 2.11× (2.42×) | — |
| CH `512²` | 5.806 (5.782–5.808) | 45.15 | 28.1 / 6.0 | 106 | 144.3 | `4.55e-13` abs / `1.11e-16` rel | 2.30× (2.78×) | — |
| CH `1024²` | 24.879 (24.877–24.880) | 42.15 | 112.1 / 24.0 | 202 | 148.3 | `0` abs / `0` rel | 3.03× (3.55×) | — |
| CH `128³` | 51.787 (51.785–51.795) | 40.50 | 226.2 / 48.5 | 358 | 164.8 | `1.16e-10` abs / `2.22e-16` rel | 3.38× (4.26×) | 0.51× |
| CH `256³` | 377.583 (377.553–377.670) | 44.43 | 1801.0 / 386.0 | 2272 | 394.1 | `1.16e-10` abs / `2.22e-16` rel | 5.31× (6.55×) | 1.02× |
| AC `256²` | 5.030 (5.029–5.031) | 13.03 | 19.1 / 5.5 | 82 | 142.6 | `1.82e-12` abs / `1.47e-16` rel | 2.09× (2.12×) | 0.37× |
| AC `128³` | 190.691 (190.672–190.697) | 11.00 | 613.2 / 177.5 | 922 | 164.9 | `1.63e-9` abs / `1.03e-15` rel | 4.50× (4.56×) | 0.53× |
| FissionGas `256²` | 15.767 (15.764–15.832) | 4.16 | 31.6 / 6.5 | 108 | 185.8 | `6.66e-16` fld / `0` E rel | 1.51× (1.61×) | 0.30× |
| FissionGas `64³` | 102.523 (102.520–102.543) | 2.56 | 141.5 / 26.4 | 372 | 317.1 | `7.77e-16` fld / `2.15e-16` E rel | 1.27× (1.30×) | 0.15× |

All 27 phase-field launches passed. `CH 256³` fit comfortably in the
4 GB T400 (`2272 MiB` peak VRAM) and matched 32 Xeon Gold 6226R cores
(`377.58` vs `386.08 ms/step`). The `AC 128³` absolute energy
difference (`1.63e-9`, `1.03e-15` relative) matches the floating-point
summation spread already recorded on Host; all fields and energies
agree to `<= 1.03e-15` relative. The `CH 256²` upper bound (`1.708 ms`)
occurred on one launch, consistent with GPU clock ramp from idle `P8`.

**Homogenization (single GPU, `np = 1`, five solves per launch):**
`Mcells/s` is per-iteration cell throughput. `cuFFT ws` is not exposed
by `ThermalCell` / `MechanicsCell` `workloadReport()`, so `Field Dev`
and `nvidia-smi` `Peak VRAM` are reported. Every M4 solve converged in
76 (2D) or 78 (3D) iterations (`eta <= 1e-10`); every M5 solve
converged in exactly 44 iterations.

| Model / grid / FFT | iters | ms/solve med (min–max) | ms/iter | Mcells/s | Field Dev (MiB) | Peak VRAM (MiB) | Host RSS (MiB) | Max rel err (shear) | vs Host 1r plan | vs Host 32r plan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M4 `256²` R2C | 76 | 171.629 (171.545–171.798) | 2.258 | 29.02 | 20.5 | 80 | 139.5 | `4.803e-12` | 3.82× | 0.43× |
| M4 `64³` R2C | 78 | 891.797 (891.591–892.115) | 11.433 | 22.93 | 129.1 | 332 | 159.3 | `4.803e-12` | 5.50× | 0.45× |
| M5 `256²` R2C | 44 | 322.433 (322.376–322.570) | 7.328 | 8.94 | 56.1 | 132 | 142.2 | `2.261e-11` (`7.67e-27`) | 3.18× | 0.38× |
| M5 `256²` C2C | 44 | 489.649 (489.564–490.878) | 11.128 | 5.89 | 65.0 | 138 | 145.9 | `2.261e-11` (`1.31e-26`) | 3.16× | 0.33× |
| M5 `64³` R2C | 44 | 1227.290 (1226.856–1227.333) | 27.893 | 9.40 | 225.1 | 536 | 154.3 | `7.285e-12` (`2.43e-27`) | 3.76× | 0.41× |
| M5 `64³` C2C | 44 | 1872.668 (1872.569–1872.876) | 42.561 | 6.16 | 260.0 | 550 | 157.9 | `7.285e-12` (`2.08e-28`) | 3.49× | 0.45× |

On T400, M5 `C2C/R2C` is `1.52×` (2D) and `1.53×` (3D), matching Host
`np=1` (`1.51×` / `1.42×`). Peak VRAM is 1.0–1.05× higher for C2C.
Note that `Host RSS` for the FissionGas runs (`185.8` / `317.1 MiB`)
includes the untimed post-loop Host verification solver loaded from
`anchor.h5`, and the `field_host` residual bytes reported by M4/M5
(`0.5–16 MiB`) belong to the test driver's Host input/seed buffers.

**Qualification boundary.** These are single-GPU (`np=1`) measurements
on an entry-level 31 W T400 (`sm_75`) inside a shared host. No
multi-GPU scaling was measured on this single-GPU machine; shared-device
MPI runs are never interpreted as multi-GPU scaling.

## Wave 5 architecture review

Reviewed all five target areas against private duplication, ownership
clarity, and strict boundary preservation. Extracted only where
duplicated behavior or ownership ambiguity was demonstrated; **zero
public headers** under `include/alouette/` were modified.

| Area | Files reviewed | Disposition | Summary |
|---|---|---|---|
| Shared HDF5 helpers | `src/core/Hdf5Support.h`, `src/io/Checkpoint.cxx`, `src/io/xdmf.cxx`, `src/materials/MgisLawStateIo.cxx`, `src/problems/PostProcessing.cxx` | Extracted | Added `isContiguousSlab3d`, `selectSlab3d`, `makeNoFillDatasetCreatePlist`, and `collectiveRenameTempFile` to `Hdf5Support.h`; migrated all four callers and the remaining DXPL sites in `Checkpoint.cxx` (3) and `xdmf.cxx` (1) to `makeDataTransferPlist`. Preserved exact error prefixes and atomic rank-0 rename semantics (adding exception safety in `saveFieldStateH5`). |
| Integrator workspaces | `src/time/DeviceStep.h`, `src/time/StabilizedSemiImplicit.cxx`, `src/time/AdamsBashforthMoulton.cxx` | Extracted | Moved the ABM corrector spectral source cache from the global static mutex map and thread-local pointers into `StepOpsBase::abm_source_cache` for RAII lifetime (automatically released before Kokkos teardown). Kept `StepOpsRegistryState` intact so `StabilizedSemiImplicit.h` stays unchanged. |
| CLI parsing | `src/cli/PeriodicRunner.h/.cxx`, `src/cli/main.cxx`, `src/cli/fission_gas_run.cxx`, `src/cli/sim_run.cxx` | Extracted | Added `PeriodicCliOptions` and `tryParsePeriodicFlag` covering the nine shared periodic flags (`--steps`, `--dt`, `--out`, `--snapshot-every`, `--restart`, `--checkpoint`, `--checkpoint-every`, `--format`, `--fft`). Preserved strict defaults, usage output, and command-specific flags. |
| Resolver passes | `src/equations/EquationResolver.cxx` | No change | Already cleanly partitioned by resolution pass with shared helpers (`resolveScalarRef`, `appendToGroup`, `bindScalarExpr`, `bindGrandPotential`); extraction would add indirection without reducing duplication. |
| FFT plans | `src/fft/FieldFft.cxx`, `src/fft/FieldFftHostPlan.cxx`, `src/fft/HeffteBackend.cxx`, `src/homogenization/CellFft.h/.cxx` | No change | Single polymorphic `FieldFft` implementation, thin `CellFft` wrapper, shared `PencilBoxes`, and required NVCC `--host-only` isolation on `FieldFftHostPlan.cxx` / `HeffteBackend.cxx`. |

**CLI restart-permission matrix (preserved unchanged):**

| Command | `--restart` | Override flags |
|---|---|---|
| `phase_field_run` (`src/cli/main.cxx`) | Supported (whole-state checkpoint) | `--restart-allow-timestep-change`, `--restart-allow-unverified-integration` (rejected without `--restart`) |
| `fission_gas_run` (`src/cli/fission_gas_run.cxx`) | Supported (strict whole-state checkpoint) | None |
| `alouette run` (`src/cli/sim_run.cxx`) | Supported (`equationProblemIdentity` for single assembled problem or `loadFieldStateH5`) | None |

**Boundary & regression verification:**
- `git diff include/` is empty; `git ls-files '*.cpp' '*.hpp'` is empty;
  zero `pybind11` includes outside `src/python/`; zero
  `HeffteBackend.h` includes in `src/python/`; GPU vendor headers stay
  confined to `src/core/DeviceRuntime.cxx`, `src/fft/BatchedR2C.cxx`,
  and `src/fft/FieldFft.cxx`; zero module-DAG include violations across
  `include/alouette/` and `src/`.
- `build-mgis` (CPU+MGIS Release): full rebuild passed; **26/26** serial
  (31.87 s, including `fission_gas.codegen_baseline`, `eq.cli`,
  `wave4.run_cli`, `cli.contract`) and **22/22** MPI (22.94 s,
  including `phase3.abm_checkpoint_mpi`, `eq.problem_restart_mpi`,
  `wave3.problems_coupling_mpi`).
- `build-gpu` (CUDA Release, `sm_75`): rebuilt affected targets;
  **31/31** passed (73.67 s, including `gpu.abm*`, `gpu.fission_io*`,
  `gpu.restart*`, `eq.problem_restart_device*`, `eq.cli`,
  `fission_gas.cli`, `wave3.problems_coupling*`, and checkpoint tests)
  with **0** `Kokkos::Cuda::initialize WARNING` lines.
- `./scripts/check_docs.sh`: `PASS: doxygen is warning-clean (1.9.1)`.

Next: Wave 6 qualification (evidence matrix across clean builds,
installation / `sloth_field.cxx`, Python, and separate Host /
Host+MGIS / CUDA suites).
