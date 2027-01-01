# Single-node engineering and qualification plan

**Status:** in progress, not a qualification report. **Starting point:**
`495ca25` on `main`, after the performance and consolidation reviews. Checkboxes
describe evidence to collect, not features presumed broken or missing.

Work started: [P0 inventory, Host reference and issue register](SINGLE_NODE_BASELINE.md).

**Goal:** a user can install Alouette, choose a supported configuration,
reproduce a numerical result, restart it, and understand the cost and limits
of that run. Fix demonstrated defects before optimizing. Expand the execution
or physics matrix only after the current paths pass.

## 1. Scope and decisions

The local machine has two Xeon Gold 6226R sockets, each with 16 physical cores
and two hardware threads per core, two NUMA nodes, and one NVIDIA T400 with
4096 MiB of **total** device memory. That is **32 physical cores, 64 logical
CPUs, one GPU**. Recheck topology, allowed CPUs and available memory at run
time. Do not treat 64 ranks as 64 physical cores, or total VRAM as free VRAM.

| Track | Required evidence on this machine | Not established by that evidence |
|---|---|---|
| Host | Serial, intra-node MPI, rank-independent results, physical-core scaling and memory | Network latency, fabric bandwidth, cluster scaling |
| SMT | Separate 64-rank experiment where legal and affordable | Physical-core scaling beyond 32 cores |
| CUDA | One process on the T400; small multi-rank correctness cases sharing that GPU | Separate-device performance, peer transfers, multi-GPU scaling |
| Optional materials | Host MFront/MGIS adapter, failure paths and restart | Device MGIS or Newton |
| Embedding | Local Host library consumer, borrowed fields, communicator isolation and trial rollback | End-to-end qualification of an external application |

**Deferred, not release blockers:** separate GPUs, inter-node MPI, large-scale
weak scaling, HIP/SYCL hardware, GPU MGIS and GPU SLOTH coupling. No simulated
cluster results, speculative transport work or purchases are required. Reopen
each item only with suitable hardware, a use case and a separate test protocol.
Preserve portable kernels, MPI communicator ownership and explicit transport
selection in the meantime. Fracture, damage and pore migration remain outside
the project scope.

## 2. Execution order and review gates

Use one reviewable change per task. Separate public contracts, numerical
algorithms and performance optimizations. The **implementer** supplies a
reproducer and logs. A **verifier** reruns the listed gates from the candidate
revision and checks the independent reference. If working alone, verify in a
fresh shell and output directory.

| Order | Work package | Depends on | Exit decision |
|---|---|---|---|
| P0 | Engineering audit and safety fixes | Baseline inventory | No unresolved reproducible wrong results, hangs or state corruption in scope |
| P1 | Numerical verification | P0 for the path under test | Accuracy, invariants, refusal and restart contracts pinned |
| P2 | Host MPI and memory | P1 references; minimal P4 recorder | Scaling limits explained; only measured improvements retained |
| P3 | Single-GPU correctness and performance | P1 Host references; minimal P4 recorder | Device results, memory and transfers within per-case limits |
| P4 | Reproducible benchmarks and regression automation | Start recorder with P0; automate after P2/P3 | Results comparable from a clean checkout; routine gates repeatable |
| P5 | Close selected FV and coupling gaps | P0–P4 for affected paths | Each new capability independently tested and documented, or explicitly deferred |
| P6 | Installation, examples and release | P0–P4; accepted P5 changes | Clean installation and end-user workflows verified |

P2 and P3 can be developed independently. Do not time them concurrently.
P5 is a set of bounded proposals, not a requirement to ship every extension
before a maintenance release. Prefer a small supported matrix with explicit
refusals over an unverified fallback.

### Common rules for every work package

1. Establish a baseline on the unmodified parent revision. Record the exact
   failing or reference command. Use separate build directories for different
   compilers, optional features and sanitizer configurations.
2. Verify **2D (`Nz = 1`) before 3D**. Start at one rank, then two, then uneven
   decompositions and higher legal counts. Test both a normal case and a
   refusal or negative control. Add a combination when it distinguishes a new
   failure mode; avoid an exhaustive product of unrelated options.
3. Keep the default PocketFFT / FFTW-free policy. Use one matching Spack view
   per shell, with its `bin` first on `PATH`. Record the resolved compiler,
   MPI launcher, HDF5, Kokkos, heFFTe and Python, not just the requested ones.
4. For correctness, set `OMP_NUM_THREADS=1`. Keep MPI CTest entries labelled
   `mpi`, with bounded timeouts, and run them sequentially. Run single-GPU
   tests sequentially. Do not share output paths between independent tests.
5. An absent, filtered, skipped, timed-out or resource-blocked test is **not a
   pass**. Preserve the first failure log. Explain reruns and report both
   outcomes. Rebuild and recheck affected paths after the last edit.
6. Never change a gold value or relax a tolerance to absorb a regression.
   Record the independent anchor, units, grid, normalization and bookkeeping
   before changing a reference. Keep generated derivatives and codegen
   baselines under the existing generator and review process.

## 3. P0 — engineering audit and safety

**Deliverable:** an issue register linking each finding to a source location,
trigger, impact, reproducer, fix, regression test and final disposition. Rank
wrong results, hangs, partial writes and memory errors above warnings and
readability. Separate confirmed failures from hypotheses.

### P0.1 Inventory and baseline

- [x] Record revision, local modifications, CMake options, active dependencies,
      build type, test inventory by label and available resources. Keep Host,
      CUDA and MGIS inventories separate. Compare test selection with intended
      capabilities; a CPU build cannot exercise Device code.
- [x] Trace representative operations from C++/CLI/Python to the core:
      configure, resolve, initialize, advance, output, restore, finalize.
      Record which layer owns buffers, collectives and diagnostics.
- [x] Reconcile the capability tables in [the documentation index](README.md)
      and [user manual](USER_MANUAL.md) with the actual entry points. In
      particular, distinguish `SteadyConductionProblem`'s Device path from the
      Host-only `boundary_evolution` equation lowering. Check input aliases
      separately from reported `host` / `device` execution.

### P0.2 Failure, lifetime and restart audit

| Area | Inspect and deliberately exercise | Required outcome |
|---|---|---|
| MPI | Invalid data on just one rank; split communicators; invalid local extents; exceptions from providers | All participating ranks report failure before the next collective; no unrelated communicator is entered |
| Fields and Python | Read-only and borrowed views, lifetime tokens, moved fields, active staging leases, invalid shapes, local 3D slabs of depth one | No dangling views, unexpected writes or local/global index confusion |
| FFT | Odd/even axes, 1D line, uneven pencils, real input preservation, inverse normalization, Nyquist and rank limits | Direct and distributed paths agree; invalid layouts fail before backend entry |
| HDF5 and output | Missing or malformed late dataset, incompatible metadata, interrupted save, unwritable target, resume after changing rank count | Rejected restore leaves live fields/history intact; failed save preserves last good checkpoint; no duplicate frames |
| Time and coupling | Multiple ABM correctors, rejected trial, retry, source time, cache lifetime, failed nonlinear solve | No stale source, history advance or published trial state after rejection |
| Homogenization | Non-finite or forbidden non-positive properties, zero load, non-convergence, material integration failure on one rank | Correct status on all ranks; committed state unchanged on refused trial |

- [x] Start with `runtime.collective_validation`, `t.communicator_isolation`,
      `eq.trial_retry_mpi`, `checkpoint.integration_np2`, `wave3.problems_coupling_mpi`,
      `embedding.rve_mpi` and `mgis.collective_failure_*`. Add targeted cases
      where existing tests do not distinguish the failure.
- [x] Audit local preconditions before collective HDF5, MPI and FFT calls.
      Coordinate local failures with `core::collectiveFailure` or a guard around
      **local work only**. Do not wrap an already collective initialization.
      Keep unchecked calls limited to demonstrably prevalidated buffers.
- [x] Run a separate Host debug build with AddressSanitizer and UndefinedBehaviorSanitizer
      where supported. Start with field ownership, parsing, FFT, checkpoint and
      trial tests, then a small MPI subset. Isolate third-party runtime findings
      with minimal reproducers; document narrow suppressions. Never time
      instrumented builds.

### P0.3 Maintainability with a purpose

- [x] Capture clean-build warnings by compiler and owner. Investigate NVCC
      overloaded virtual warnings in generated models against the full `Model`
      interface. Fix the generator if needed, not generated files. Verify Host
      and CUDA dispatch and inspect the resulting baseline changes.
- [x] Review `src/equations/EquationResolver.cxx` and
      `src/time/StabilizedSemiImplicit.cxx` for duplicated validation, unclear
      ownership and functions doing both planning and execution. Split only
      where tests can pin a responsibility; do not refactor by line count.
- [x] Keep public interfaces, persisted keys and layer boundaries stable.
      Separate mechanical moves from numerical changes. Require unchanged
      equation plans, refusal behavior and reference results for a pure refactor.

## 4. P1 — numerical verification

**Deliverable:** a case catalogue and machine-readable refinement tables.
Specify the governing equation, domain, initial and boundary conditions,
material parameters, integrator, final time, reference, norm, tolerance and
failure criterion. Numerical verification is not experimental validation of
a material model.

| Family | Start with | Extend or demonstrate |
|---|---|---|
| FFT and operators | `fft.roundtrip`, `fft.r2c_nyquist_control`, `m2.r2c_np_invariance_*`, `m2.r2c_three_d_*` | Analytic Fourier modes, constant and near-Nyquist modes, odd sizes, input preservation, R2C/C2C equivalence in 2D and 3D |
| Periodic phase field | `test_ch_linear_mode`, `test_ch_mass_conservation`, `test_regression_mms_ac`, `test_ch_dt_convergence`, `test_abm_lyapunov` | Linear growth rate, conserved mean, manufactured solution, time refinement for SSI and ABM including startup |
| Coupled models | `m3.mms`, `m3.transport_conservation`, `stefan.validation`, `fission_gas.rank_invariance_*` | Balance including sources and latent terms, independent interface position or limit solution, multi-field restart |
| Runtime equations | `eq.host_2d_qualification`, `eq.host_3d_qualification`, `eq.ch_production`, `eq.frontend_parity` | Match equivalent hand-specified and generated problems; check frozen fields, grouped densities and history |
| Mixed boundaries | `bc.transform_eigenpairs`, `bc.distributed_conduction_*`, `wave3.generic_boundary_fv*` | Constant and linear profiles, signed face flux, nonzero source balance, insulated compatibility and discrete residual |
| Homogenization | `m4.laminate_2d`, `m5.laminate_exact`, `m5.eshelby`, `m6.pipeline_endtoend` | Independent series/parallel limits, mean fields, symmetry, equilibrium, contrast sweep and negative controls |

### P1.1 Accuracy protocol

- [x] Use at least three successively refined resolutions. For temporal order,
      hold final physical time fixed, halve `dt` and double the step count.
      Check the spatial error floor independently. For spatial refinement,
      reduce temporal error first and preserve the physical domain and data.
- [x] Report global volume-weighted L2 and maximum errors, not an average of
      rank-local norms. Compute `p = log(E_coarse/E_fine) / log(2)` for
      factor-two refinement in the asymptotic range. For smooth spectral cases
      report decay to the numerical floor rather than imposing a polynomial
      slope. Do not infer an order from zero or roundoff-dominated errors.
- [x] Pin case-specific bounds from the analytical solution, method order or
      a separately converged reference before checking candidates. Reject any
      non-finite value before max/sum reductions. Use an absolute floor near
      zero and document the relative scale. Include a deliberately perturbed
      input to show the check actually fails.
- [x] Require energy decrease only for the applicable dissipation law and
      step regime. For driven systems audit the budget including source work.
      For diagnostic-only energy check finiteness and reference agreement.
      Check that models without an energy law refuse energy queries.

### P1.2 Long runs and restart

- [x] Pick one conserved, one non-conserved and one coupled case. Compare a
      continuous run against splits at startup, established history and a
      later step. Compare fields, time, step index, history, invariants and
      output cadence at the split and final state. Log drift over the run.
- [x] Test Host checkpoint changes `1 → 2`, `2 → 1` and `2 → 4` where legal,
      then Host ↔ Device on a small supported case. Test direct SSI and ABM
      history separately from `FieldState` SSI. Exact `FieldState` ABM
      continuation must remain an explicit refusal until implemented.
- [x] For unsupported or corrupted combinations, snapshot all destination
      fields and history before the call and compare after rejection. Include
      one rank-local refusal and a late failure after earlier datasets read.

**Exit:** completed — see [P1 verification catalogue](P1_VERIFICATION_CATALOGUE.md)
and [p1_refinement_tables.json](p1_refinement_tables.json). Each qualified family
has a passing positive control, an effective negative control and a documented
error budget. Differences between equivalent implementations alone are not an
independent physical reference.

## 5. P2 — Host scaling and memory

**Deliverable:** a single-node scaling report per representative workload, with
raw samples, placement, accuracy, memory and an explanation of the first
scaling limit. No universal speedup target.

### P2.1 Placement and workload matrix

1. Capture `lscpu -e=CPU,CORE,SOCKET,NODE`, the process CPU allowance,
   `numactl --hardware` if available, and MPI binding reports. Verify actual
   placement. Initialize memory from the ranks that will use it.
2. Run `1, 2, 4, 8, 16` physical cores within one socket. Repeat `2, 4, 8, 16`
   evenly split across sockets. Run `32` on both sockets. Measure `64` only
   as **SMT** with explicit hardware-thread placement and a legal grid.
   Keep oversubscribed correctness tests out of all timing plots.
3. Preflight against [heFFTe limits](HEFFTE_LIMITATION.md), the actual local
   decomposition, worker divisibility and memory. For example, 2D R2C requires
   `np <= min(Ny, floor(Nx/2)+1)`. A rank-ceiling refusal is not a slow run.
4. Start with small 2D cases, then large 2D, then 3D. Hold global grid,
   physics, step count, FFT kind and convergence criteria fixed within a
   strong-scaling series. Compare FFT kinds as separate series.

| Existing worker under `build/tests/` | First run | Follow-up |
|---|---|---|
| `test_m2_strong_scale` | `worker 256x256`, `worker-ac 256x256` | `512x512`, `1024x1024`, `128x128x128`; `256x256x256` only after memory preflight |
| `test_fission_gas_rank_invariance` | `<fresh-dir> --scale-2d` at **one Host rank first** | Reuse that anchor directory for MPI comparisons; create a `--scale-3d` anchor before 3D comparisons |
| `test_m4_rank_invariance` | `--scale-2d` | `--scale-3d`; record conductivity, residual and iteration count |
| `test_m5_rank` | `--scale-2d r2c` then `--scale-2d c2c` | Repeat with `--scale-3d`; compare exact laminate response and work per iteration |
| `bench_p4_phase_field` | `--self-check-memory` then `--host` | `--host --sweep` and `--host --restart-audit`; track field counts, grouping and memory |

The no-argument M2 driver launches its own `1, 2, 4, 8` workers. Do not wrap
that driver in `mpirun`; use the explicit worker modes for placement studies.
M4 and M5 scaling modes require the rank count to divide the grid edge
(`256` in 2D, `64` in 3D). Do not confuse these with their smaller regression
fixtures. For the five-field worker a new one-rank Host run **writes** its
anchor; use a new directory per reference revision and configuration.

### P2.2 Measurement and optimization rules

- [x] Separate initialization, plan creation, warm steps, diagnostics,
      checkpoint and output. Preserve existing worker semantics; identify
      windows that include cold work. Do not mix cumulative solver steps
      with independent repeats or claim an unmeasured phase breakdown.
- [x] Synchronize before each timed window and use the slowest rank's elapsed
      time. Collect at least three independent process launches, retain raw
      windows where available and report median and spread. Repeat noisy
      comparisons in alternating baseline/candidate order on an idle machine.
- [x] Report time/step, cells/s, `S(p) = T(1)/T(p)`, `E(p) = S(p)/p`,
      iterations, time/iteration and final error. Compare identical work.
      Distinguish fewer iterations from faster iterations. Report the 64-rank
      result relative to 32 as well as one rank.
- [x] Measure peak per-rank RSS and node memory separately. Report field,
      staging, FFT scratch and history bytes from available counters; do not
      equate the sum of per-rank RSS peaks with simultaneous physical usage.
- [x] Profile only after finding a reproducible bottleneck: local FFT versus
      redistribution, reduction count and wait, memory traffic, repeated field
      allocation, Anderson history or solver iteration count. Add narrowly
      scoped instrumentation only where existing reports cannot distinguish them.
- [x] Measure checkpoint write, close, reopen and read separately on the same
      local filesystem. Record payload and file size, rank layout, cache
      conditions and effective bandwidth. Read back on a different legal rank
      count and verify contents before accepting a faster I/O path.

**Exit:** completed — see [P2 Host scaling report](P2_HOST_SCALING_REPORT.md)
and [p2_host_scaling.json](p2_host_scaling.json). Identify the best
rank/placement per workload, not just the largest rank count. No speculative
solver optimizations were added during P2. Keep `ALOUETTE_STRICT_SCALING=1`
opt-in for dedicated runs only.

## 6. P3 — one GPU, correctness before speed

- [x] Verify `nvidia-smi`, driver and toolkit versions, the active Kokkos
      architecture and loaded runtime libraries. The T400 needs `sm_75`,
      not the manifest's `sm_70` default. Use a matching Spack prefix and
      fresh CUDA build; do not modify shared manifests to fit one machine.
- [x] Record free VRAM before each case. Estimate real and spectral fields,
      FFT workspace, histories, scratch, context and staging. Start at
      `256x256`; increase only with measured headroom. Reserve space for
      display and runtime use. Stop on memory pressure, record the limit and
      reduce the workload rather than reporting an incomplete run as a pass.
- [x] Run `gpu.fft_field_contract`, `gpu.bc_stencil_1`,
      `gpu.bc_real_transform_1`, `gpu.bc_fgmres_1`, the Device equation
      qualification cases and checkpoint tests. Confirm actual execution and
      residency: merely compiling or running a Host test in a CUDA build is
      not Device evidence.
- [x] Compare one-rank `--device` workers against the P1 Host references at
      identical settings. Start with CH and AC, then five-field, thermal and
      mechanical workloads. Reuse verified Host anchors, not Device-generated
      substitutes. Report worst field error, conserved totals, energy when
      defined, residual, iterations, workspace and high-water memory.
- [x] For warmed, output-free single-rank periodic steps require zero explicit
      full-field Host-to-Device and Device-to-Host transfers. Measure transfers
      separately at initialization, diagnostics, Python access, checkpoint and
      output. Synchronize before ending a timed interval. Check for memory
      growth over repeated initialize/advance/destroy cycles.
- [x] Exercise supported two-rank tests sharing the T400, starting with
      `gpu.bc_stencil_2` and small distributed equation cases. Use staged MPI
      by default; exercise aware transport only if verified. Check clean refusal
      otherwise. Do not launch single-rank `--device` scaling workers under
      multiple ranks or report shared-device speedups.
- [x] Optimize one measured issue at a time: redundant staging, scratch reuse,
      batched transforms, unnecessary synchronization or memory-bound kernels.
      Check stream ordering, live input preservation and P1 after each change.

**Exit:** completed — see [P3 single-GPU report](P3_SINGLE_GPU_REPORT.md) and
[p3_single_gpu.json](p3_single_gpu.json). Actual supported sizes, calibrated
VRAM limits, Host/Device parity (`≤6.66e-16` phase-field, `≤1.73e-11` M4,
`≤2.26e-11` M5), resident zero-transfer proof, lifecycle stability, and
`FV-01`/`FV-02` findings are published. No speculative solver optimizations were
added during P3; the T400 trails the 32-core Xeon node on bandwidth-bound runs
while beating a single core by `1.27×–5.41×`.

## 7. P4 — reproducible runs and automated gates

### P4.1 Minimal recorder, then repeatable comparisons

Start with existing `scripts/bench_*.sh`, `scripts/report_*.sh`, CTest logs,
`runManifest.json` and workload reports. Do not introduce a benchmark framework
until those tools demonstrably cannot express a required comparison.

- [ ] Give each run a fresh, ignored output directory. Preserve inputs,
      exact command and working directory, revision and dirty state, build
      configuration, dependency versions, relevant environment allowlist,
      hardware and binding, stdout/stderr, exit status, raw samples and checks.
      Exclude credentials, unrelated environment data and machine-local paths
      from committed reports.
- [ ] Define a versioned summary with `schemaVersion`, `caseId`, `revision`,
      `execution`, `fftKind`, `grid`, `ranks`, `threadsPerRank`, `placement`,
      `steps`, `samplesSeconds`, `peakBytes`, `reference`, `errors`, `limits`,
      `status` and `reason`. Include units, aggregation method and timing scope.
      Distinguish unavailable measurements from measured zeros.
- [ ] Compare only compatible records. Reject mismatched inputs, hardware,
      execution modes or work counts unless that difference is the explicit
      experiment. Invalidate stale anchors when the model, grid or initial
      condition changes. Never overwrite the baseline automatically.
- [ ] Test the recorder with one success, an invalid CLI invocation, an
      intentional solver refusal, missing output, a non-finite metric and a
      timeout. The summary must not report success for any unexpected failure.

### P4.2 Gate policy

| Trigger | Required action | Where |
|---|---|---|
| Every change | Focused reproducer, affected tests, `git diff --check`, documentation gate | Developer machine |
| Pull request | Retain docs/codegen, no-FFTW serial tests and opt-in FFT install checks | Existing `.github/workflows/ci.yml` |
| MPI/public API change | Add a small 2-rank smoke set after validating dependency provisioning and slots; include refusal and restart | Provisioned runner or documented local gate |
| Numerical or performance change | Full Host suite, affected Device/MGIS checks, P1 references, before/after comparison | Workstation, no concurrent timing |
| Release candidate | Clean builds, complete applicable suites, install smoke tests and evidence review | Workstation and available CI |

Do not enable jobs that lack dependencies or hardware. Reuse the existing CI
dependency setup where practical. Keep CUDA, MGIS, high-rank and sanitizer
lanes locally reproducible even without a hosted runner. Numerical regressions
fail the gate; shared-machine timing changes trigger investigation, not an
automatic failure or a new baseline.

### P4.3 Host verification recipe

From the repository root in the matching Host environment, after configuring
the desired features, use a fresh log directory. Inspect the inventory and
check each command's exit status. Avoid simultaneous CTest invocations in the
same tree. Use an explicit oversubscription exception only for a correctness
case that requires it, never for a scaling measurement.

```bash
set -e
source ./envAlouette.sh build
export OMP_NUM_THREADS=1
logs="$(mktemp -d)"
echo "Evidence: $logs"
cmake --build build -j24 >"$logs/build.log" 2>&1
ctest --test-dir build -N >"$logs/inventory.log"
ctest --test-dir build -j20 -LE mpi --no-tests=error --output-on-failure >"$logs/serial.log" 2>&1
ctest --test-dir build -j1 -L mpi --no-tests=error --output-on-failure >"$logs/mpi.log" 2>&1
./scripts/check_docs.sh
git diff --check
```

In separate matching shells, build the selected CUDA and Host MGIS targets,
inspect `ctest --test-dir build-gpu -N` and `ctest --test-dir build-mgis -N`,
then run the applicable selections with `-j1 --no-tests=error --output-on-failure`.
Keep inventories with reports: counts change with build options and revisions.

## 8. P5 — bounded capability work

Prioritize by demonstrated user need. Before each extension, write the
supported combinations, explicit refusals, ownership model, numerical anchor
and test cost. Update C++, CLI, Python and documentation together where the
feature is exposed. Do not silently change existing configurations.

1. **Coupling diagnostics and rollback.** Report iteration, residual norm,
   convergence threshold and failing problem consistently. Verify a converged
   coupled reference, a forced iteration limit and retry after rollback.
   Confirm the same accepted fields, history, time and metrics as a clean run.
2. **Restart completeness.** Inventory state not serialized by each problem
   and integrator. Define versioning and compatibility checks before extending
   formats. Stage and validate all inputs before commit. Extend exact ABM
   `FieldState` continuation only if every required history and identity is
   representable; otherwise preserve the refusal and document the direct API.
3. **Device 2D FV evolution.** Map the existing Host operator subset and
   distinguish it from steady conduction. Start with constant diffusion and
   supported faces, then sources and variable coefficients. Require analytic
   flux balance, Host parity, explicit unsupported-operator errors, resident
   fields and shared-GPU halo correctness before advertising support.
4. **3D Cartesian FV feasibility.** First pin the existing 2D face conventions
   and conservation baseline. Specify six faces, axis matching, grid offsets,
   halo ownership, null-space handling and memory cost. Prototype a Host
   constant-coefficient operator with a manufactured solution and a one-cell
   local slab. Require a separate design review before extending transforms,
   variable coefficients, frontends or Device support. No general mesh solver.

**Exit per extension:** positive and negative tests, one example, restart
behavior, updated capability matrix, measured resource cost and unchanged
results for the existing supported cases. If any gate is missing, keep the
feature outside the qualified matrix.

## 9. P6 — installation and release readiness

- [ ] Build and install the default Host configuration to a fresh prefix.
      In a separate source tree run `find_package(Alouette REQUIRED)`, link
      `alouette::core`, and exercise a small 2D solve at one and two ranks.
      Check installed headers, transitive dependencies, runtime lookup,
      exported codegen helpers and absence of source-tree dependencies.
- [ ] Repeat applicable checks for optional configurations without mixing
      environments. Verify FFTW-free default linkage and keep FFTW opt-in
      licensing visible. Test Python import and CLI discovery outside the
      checkout with the intended interpreter and MPI runtime.
- [ ] Reproduce examples `01`, `06`, `07`, `08`, `12`, `13`, `16` and `17`
      from [the example catalogue](../examples/README.md). Provide expected
      invariants, output filenames, restart instructions and common failure
      diagnostics. Compare equivalent CLI, Python and C++ outputs.
- [ ] Publish a concise support table by model, dimension, integrator, FFT
      kind, residency, transport and restart mode. Label **tested**, **refused**,
      **not run** and **deferred** separately. Give revision, commands and
      evidence locations for each claim.

### Definition of done

The verifier signs off a revision only when the supported paths have passing
numerical and failure controls, relevant suites and documentation pass,
installed examples reproduce, and every remaining exception has an owner,
impact and next decision. Archive raw evidence separately from source. Keep a
short tracked summary of results and open limits; do not commit generated
build trees, machine-specific logs or large checkpoint files.

**First implementation change after this plan:** establish the P0 inventory
and minimal P4 recorder, demonstrate one 2D Host reference and one coordinated
failure, and reconcile the FV capability documentation. Do not combine that
change with a solver rewrite, a performance claim or an expansion of scope.
