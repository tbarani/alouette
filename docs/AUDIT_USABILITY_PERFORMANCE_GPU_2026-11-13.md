# Critical audit: usability, performance, and GPU readiness

**Date:** 2026-11-13  
**Source identity:** HEAD `9c93f74e3a917d59d33b286c631bc1ba64c58787`, plus the existing working-tree changes.  
**Method:** source review and examination of evidence already inside this repository. No new runtime benchmarks, full test-suite execution, GPU execution, dependency inspection outside the repository, or external-code validation were performed. This is not an exhaustive correctness or security certification.

The working tree already contained changes to the pore model, its Python binding, example 17, tests, and documentation. Those changes were not modified by this audit. Findings about potential-primary pore evolution describe that working tree, not necessarily HEAD. Historical timings below are explicitly attributed; they are not measurements of the current tree or current computer.

## 1. Executive verdict

**Alouette has a credible research-solver core, but its operational maturity and portability lag behind its numerical ambition.** The strongest asset is the verification discipline: independent analytical anchors, negative controls, real-reader I/O checks, collective-failure tests, and unusually candid records of failed hypotheses. Preserve these.

The main weaknesses are structural:

1. **Users can misunderstand what they are actually running.** The README is materially stale; the generic CLI reads a model declaration but selects compiled coefficients by name; restart identity omits physical parameters; several Python interfaces require globally replicated inputs.
2. **Kokkos is presently a host implementation, not a working GPU abstraction.** Host execution, type-erased callbacks, host accessors, CPU FFT tags, host scratch arrays, serial reductions, and exception-based kernels all need attention. CUDA-enabled dependencies alone will not produce a GPU solver.
3. **Memory and communication will constrain scaling before arithmetic does.** Anderson history, dense per-voxel stiffness, broad derivative allocation, repeated FFT passes, and per-frame ASCII/per-rank output are substantial costs.
4. **Scientific usefulness is not established merely by a passing regression suite.** The filter knowingly retains cubic aliases; some coupled physical validations remain open; long-window pore results need convergence and independent physical comparison.

**Recommendation:** do not begin with a wholesale GPU rewrite. First repair run identity and user contracts, instrument representative workloads, remove obvious allocation/memory waste, and build an end-to-end device-resident CH pilot. Extend to complex models only after that pilot passes numerical and performance gates.

### Priority vocabulary

- **P0:** can invalidate interpretation or restart provenance; fix before treating runs as production evidence.
- **P1:** major usability, scaling, or GPU-enablement work.
- **P2:** useful follow-up, conditional on profiling or broader deployment needs.

“Confirmed” means the mechanism is visible in source. It does not mean a new failing execution was reproduced here. “Known” identifies an existing documented limitation, not a newly discovered bug. Performance impact remains unquantified unless historical evidence is cited.

## 2. Usability and operational correctness

### U1 — P0: the generic CLI's model JSON is not a runtime physics configuration

**Confirmed:** `src/cli/main.cxx:300–334` parses the supplied file, takes `name`, and constructs a generated model from the registry. Grid and initial-condition settings are read at runtime, but physical coefficients are compiled into generated code. For example, `build/src/generated/free_energy_spinodal_ch.cxx:21–64` contains numerical literals for mobility, kappa, and stabilization; the emitter lives in `tools/codegen_free_energy.py`.

**Criticism:** `--model <json>` invites the reasonable assumption that changing the JSON changes the run. Editing a coefficient without rebuilding, or supplying another file with the same name, can silently run different physics from the file the user believes authoritative. Compile-time symbolic generation is a legitimate design choice; silently ambiguous configuration is not.

**Solution:** separate immutable model definition from runtime run configuration. As an immediate safeguard, generate a canonical physics-definition fingerprint with the model and compare the runtime declaration against it. Exclude intended runtime grid/IC settings from that comparison. Reject mismatches and print the compiled model identity. Longer term, permit runtime numerical parameters while retaining generated expressions, if the project elects to support that.

**Acceptance:** change a physics coefficient without rebuilding: an explicit mismatch, not a successful run. Change only grid/IC: accepted. Save the resolved compiled identity with every run.

### U2 — P0: checkpoint identity is too weak for trustworthy scientific restart

**Confirmed, already acknowledged in earlier documentation:** `src/time/StabilizedSemiImplicit.cxx:643–667` passes only the model name as physics identity; `src/io/Checkpoint.cxx:410–424` stores geometry, time, model, and field labels, but no complete model-parameter fingerprint or integration configuration.

**Criticism:** the same model name and field count do not identify the same equations. A restart can be shape-compatible while belonging to different coefficients. ABM history is intentionally omitted, so its restart is not continuation-equivalent to an uninterrupted multistep trajectory. Atomic temporary-file replacement is valuable, but it does not solve scientific identity.

**Solution:** versioned metadata for canonical physical parameters, generated-definition hash, field semantics, units, numerical scheme, filter policy, and relevant integration settings. Distinguish exact continuation from an explicitly requested new-physics/reseeded-history restart. Record permitted changes such as a new timestep rather than rejecting every difference indiscriminately. Retain existing transactional read and write guarantees.

**Acceptance:** same name/different physics refuses before mutation; supported overrides are explicit and logged; ABM history restoration or history reset is visible to the user. Check density-primary versus potential-primary identity separately, even if their model names currently differ.

### U3 — P1: the primary onboarding document contains substantive falsehoods

**Confirmed:** `README.md:15–19` calls elasticity planned; `142–147` says the thermal cell is not exposed to Python; `43–46` describes grand-potential evolution as chemical-potential-primary, whereas the implemented generic path evolves composition; `85–95` relies on an already-existing temporary environment script and quotes an obsolete suite count.

The Python snippet at `README.md:169–193` calls strict `finalize()` with `solver` and `out` still alive, despite documenting that this is refused. The snippet in `AGENTS.md` has the same lifecycle contradiction. The Python constructor docstring in `src/python/solver.cxx:346–349` still calls c2c the default although the signature defaults to r2c.

**Criticism:** these are not cosmetic errors. They teach the wrong mathematical variables, hide available functionality, and make copy-paste examples fail.

**Solution:** one short, current quick start using `envAlouette.sh`; a capability matrix generated or checked against bindings/CLI; runnable documentation snippets; no manually duplicated suite totals in onboarding. Scope “supported Python” by compatible interpreter/build ABI, not by whether one historical system interpreter happened to lack NumPy. Keep historical records, but move them away from present-tense instructions.

**Acceptance:** every public quick-start snippet runs in a clean supported environment, including shutdown; documented defaults match signatures.

### U4 — P1: Python distributed initialization scales as replicated global memory

**Confirmed:** `src/python/solver.cxx:169–237` requires the same global `(Nz, Ny, Nx)` array on every rank, then copies the rank's local slice. `src/python/thermalcell.cxx:134–187` uses the same global-input contract for conductivity.

**Impact:** one float64 `512³` field is 1 GiB. Requiring it on every rank makes aggregate initialization memory grow with rank count, defeating distributed storage before integration begins. NumPy temporary arrays can multiply that footprint.

**Solution:** add `set_local_field` with exact local shape/offset validation; expose local coordinates; offer root-owned scatter and parallel file input. Retain the global convenience path for small runs. For GPU initialization, accept explicit host uploads and later a device-array interchange path.

**Acceptance:** initialize a distributed case with no rank allocating the global field; verify cross-rank equivalence on uneven slabs and 3D layouts.

### U5 — P1: gather is root-serialized and its failure contract is fragile

**Confirmed:** despite the Gatherv description, `src/python/solver.cxx:68–166` implements blocking point-to-point sends followed by rank-ordered receives and root assembly. It allocates a global NumPy array on root. Some paths dereference `data()` rather than the guarded `host_data()`.

**Impact:** root remains an unavoidable global-memory bottleneck for gather, but sequential receives amplify it. A root allocation failure before receives can strand sending peers. A rank-local bad field index can also exit before peers communicate. Device memory would be unsafe on the root's direct host dereference path.

**Solution:** advertise gather as small-data analysis; prefer distributed reductions and parallel output. Coordinate preflight validation/allocation success, use checked counts and an appropriate collective or scheduled gather, and stage device data explicitly. A collective improves implementation but does not remove root's O(global size) memory requirement.

**Acceptance:** injected root-allocation/preflight failures terminate uniformly under a timeout; a GPU pointer never reaches NumPy as host storage.

### U6 — P1: CLI parsing and capabilities diverge between commands

**Confirmed:** the generic driver uses `atol`/`atof` (`src/cli/main.cxx:252–267`) without full-token checks or nonnegative step/cadence checks. `--steps garbage` becomes zero; `--steps 10junk` becomes ten; a negative step count skips the loop. The generic driver constructs a 2D grid only (`322–332`) despite 3D support in the core. The pore driver already has stricter parsing helpers (`src/cli/pore_migration_run.cxx`, around `120–180`).

The generic driver defaults `snapshot-every` to zero and writes no final frame unless a cadence fires, yet prints an output collector path. Periodic checkpoints need not include the final state when the final step is off cadence (`397–415`). These behaviors need explicit contracts, not assumptions.

**Solution:** share strict numeric parsing and run-option validation, add `--help`, `--version`, model/capability listing, and `--dry-run`. Either support 3D consistently or explicitly label the command 2D. Make final-frame/final-checkpoint policy explicit. Prefer semantic field labels over `u0`, `u1` in user-facing output.

**Acceptance:** malformed/overflowing numeric tokens and negative budgets refuse; zero-step runs are intentional; dry-run reports all effective settings and expected output.

### U7 — P1: collective behavior is too easy to misuse

**Confirmed:** models and solver methods carry distributed behavior through implicit runtime/model communicators. `FissionGas` derived-field evaluation performs collective validation (`src/models/FissionGas.cxx:55–84`); simple generated derived fields need not. Python Solver operations use the runtime communicator, without exposing the C++ solver's communicator selection. Rank-local validation precedes communication in several public methods, including gather and Anderson.

**Criticism:** SPMD obligations are unavoidable, but identical-looking local and collective methods are a usability hazard. More prose alone does not prevent deadlocks. `collective_failure` also cannot recover a rank that never enters the collective at all.

**Solution:** document collective scope in every binding signature and API page; provide communicator-aware construction and consistent model/solver communicator ownership. Coordinate data-dependent local failures before later communication. Add debug-mode rank agreement checks where useful. Keep main-thread MPI semantics explicit: `Runtime::init` currently uses `MPI_Init`, not a negotiated threaded-MPI contract.

**Acceptance:** timeout-backed tests for one-rank invalid inputs, split communicators, and mismatched model/solver communicator setup. Do not promise detection of arbitrary missing-rank participation.

### U8 — P1: packaging and build logic are development-tree-centric

**Confirmed:** root CMake hardcodes Python 3.14 view paths (`CMakeLists.txt:120–126`), adds tests/examples/benchmarks unconditionally (`225–245`), and provides no install/export package. `src/CMakeLists.txt:49–53,87–88` uses top-level `CMAKE_SOURCE_DIR` assumptions. MPI test launches use OpenMPI-specific `-x`, `-np`, and `--oversubscribe` (`tests/CMakeLists.txt:122–137`).

**Impact:** consumers cannot simply install and `find_package(Alouette)`; embedding via `add_subdirectory` is fragile; `BUILD_TESTING=OFF` does not avoid adding test targets. MPI implementations and Python versions outside the local setup encounter avoidable friction.

**Solution:** preserve the supported Spack workflow but add CMake presets, version-independent Python discovery, build/install interfaces, package exports, and options for tests/examples/benchmarks. Use FindMPI launcher variables plus configurable vendor flags. Test an installed C++ consumer and supported Python environment. Pip packaging is a product decision, not a prerequisite for these improvements.

### U9 — P1: Python feature coverage and runtime ergonomics are uneven

The reviewed bindings expose thermal-cell solving, but not a comparable mechanics/composite driver surface; affine pore geometry remains C++/CLI-only, as the binding documents (`src/python/pore_migration.cxx:213–224`). `OutputSeries` is solver-centric. Long C++ solver calls retain the GIL (`src/python/solver.cxx:411–437` has no release guard).

**Solution:** publish a C++/CLI/Python capability matrix and refuse unsupported combinations early. Add explicit resource/context management without pretending MPI/Kokkos can be repeatedly reinitialized. Release the GIL only for audited callback-free calls; Python output providers need it reacquired, and simultaneous NumPy mutation of live solver views must be prohibited or serialized. Do not make a blanket GIL-release change.

## 3. Performance and scalability

### P1 — P1: per-element type erasure and out-of-line host access obstruct efficient kernels

**Confirmed:** `include/alouette/core/Runtime.tpp` passes a host closure through a `void*` context and function pointer; `src/core/Runtime.cxx:19–27` invokes that callback for every cell. Most numerical kernels then call out-of-line `Field::host()` accessors (`src/core/Field.cxx:178–202`), which perform host-access checks and manual indexing.

**Criticism:** hiding backend types has moved abstraction overhead into the innermost loop. This is an obstacle to inlining/vectorization and a direct obstacle to device execution. Its CPU timing impact must still be profiled; LTO may change the result. The loop policy does not explicitly encode the x-fastest traversal expected by raw storage.

**Solution:** retain owning public types if desired, but give internal kernels lightweight typed views/spans and compile-time functors. Check memory-space/shape once outside the loop. Benchmark a contiguous flat RangePolicy against an explicitly ordered/tiled MDRangePolicy. Keep bounds/host guards at public boundaries, not repeated scalar-access boundaries.

**Gate:** compare numerical output, vectorization reports, effective bandwidth, and kernel timings before/after. No speedup claim based solely on removing abstraction.

### P2 — P1: Anderson allocates full slab history entries on every iteration

**Confirmed:** `src/core/Anderson.cxx:258–290` shifts rows by move assignment, discards the oldest buffers, constructs `2*d` new `Field`s, then copies the newest residual and iterate. The constructor's “allocated up front” narrative does not describe steady-state allocation. Gram/mixing loops and norms are serial host loops (`104–134,337–399`).

**Solution:** preallocate a true circular history; overwrite the oldest slot, keep history metadata separate, reuse small dense scratch arrays, compute only one Gram triangle, and parallelize the large local reductions/mix. Keep the tiny dense coefficient solve on CPU. Add scale-aware conditioning checks or a rank-revealing/regularized solve: `solve_in_place` rejects only exactly zero pivots (`42–89`), which is weak protection against nearly dependent residual histories.

**Gates:** no full-slab allocations after warm-up; identical history ordering and fallback semantics; nearly dependent residual fixtures; time and peak-memory measurements at realistic sizes. Preserve global reductions and collective-safe errors.

### P3 — P1: derivative work is requested too coarsely

**Confirmed:** one `needs_gradients()` flag causes allocation and computation of all first derivatives plus a Laplacian for every field (`src/time/StabilizedSemiImplicit.cxx:138–179,337–405`). Flux buffers allocate `n_fields * dim` even for non-flux fields (`181–205`). Source buffers exist even when no source is active (`118–129`).

Ignoring sources/ABM, a basic stage performs **4*f transforms**: state forward, filtered state inverse, nonlinear forward, updated state inverse. Derivative-taking models add **(dim+1)*f inverses**; fluxes add **dim*f_flux forwards**. This is a source-derived count, not a timing measurement. Frozen fields can still pay derivative/transform costs.

**Solution:** model capability metadata per field: value, gradient components, Laplacian, flux, frozen state, and source needs. Build a stage dependency plan, allocate only required buffers, and benchmark batched transforms where the selected heFFTe version supports them. Do not cache mutable public fields without an explicit invalidation mechanism.

**Gate:** transform/allocation counters per model; identical stage physics, source times, filtering, and frozen-field behavior.

### P4 — P1: memory demand can defeat a GPU port before the first kernel

**Confirmed:** the integrator stores four real and four complex spectral buffers per field, plus two shared complex scratch fields; derivatives and flux buffers add further slabs. `Lhat`/`Phat` occupy complex storage even for the usual real symbols.

Indicative accounting, excluding FFT workspace, allocator overhead, diagnostics, host mirrors, and ABM:

```text
R = local real elements; H = local stored spectral elements
base integrator:        f * (32 R + 64 H) + 32 H bytes
derivatives:           8 f (dim + 1) R bytes
allocated flux slabs:  8 f dim R bytes, if any field has flux
```

For large-x r2c, H is approximately R/2. A three-field 3D derivative/flux model therefore approaches **376 bytes per voxel**, about **47 GiB at 512³**, for these solver buffers alone across the job. Distribution divides that storage; it does not eliminate it.

Anderson adds `2*m*d*8*R` bytes. With `m=5`, six mechanical components require **480 bytes per voxel**, or **60 GiB at 512³**, in history alone. `LaminateLaw` allocates 36 stiffness fields (`src/homogenization/composite/LaminateLaw.cxx:363–365`): **288 bytes per voxel**, another **36 GiB at 512³**.

**Solution:** expose a preflight memory estimator including FFT workspace, mirrors, checkpoint staging, and history. Reuse buffers by lifetime; specialize real/constant symbols; make history depth tunable. For laminate physics, compare dense storage with compact geometry/phase parameters plus on-the-fly constitutive application. Do not assume a naive 21-entry symmetric matrix is valid in the existing true-shear representation: first derive the weighted symmetry or change basis consistently.

**Gate:** predicted versus measured peak host/device memory; graceful refusal before OOM; accuracy and throughput tradeoff for compressed/recomputed operators.

### P5 — P1: serial diagnostics and reductions create CPU and GPU bottlenecks

**Confirmed:** energy sums are serial host loops, with fresh FFTs of gradient-energy fields and two separate scalar Allreduces (`src/time/StabilizedSemiImplicit.cxx:574–634`). Anderson and cell monitors also perform substantial serial work.

**Solution:** parallel local reductions, packed reductions for independent scalars, and a configurable diagnostics cadence. Where model kernels validate values, fuse compatible checks into an existing pass rather than adding scans. Cache spectral energy only after mutable-state ownership is made explicit. Keep reproducibility policy visible: parallel summation changes last bits.

The historical claim “one Allreduce” in `AGENTS.md` does not match the two energy reductions currently visible in source. Code should be authoritative; correct the prose.

### P6 — P1: correctness guards have measurable synchronization cost

**Historical evidence, not rerun:** `docs/evidence/audit_2026-11-09/p4/P4_REPORT.md:212+` reports an approximately **12.6%** repeatable four-rank mechanics-example slowdown, with unchanged iteration counts, associated with collective constitutive validation. This is useful evidence that guard latency matters; it is not evidence that guards should be removed.

**Solution:** count all collective calls per step/iteration and attribute time. Fuse compatible status and monitor reductions only where failure ordering remains safe. Avoid reducing invariant configuration each iteration. Treat rank-local failures before the next FFT/constitutive collective as a non-negotiable correctness boundary.

**Gate:** retain injected one-rank failure tests while reducing collective count; confirm improvements on multi-node hardware, not only local ranks.

### P7 — P1: CPU-specific FFT staging and decomposition choices need measurement

**Confirmed:** FFT tags select FFTW or a default CPU backend (`include/alouette/fft/HeffteBackend.h:27–37`). Scratch storage is `std::vector`. c2c embeds/extracts real values with serial loops; r2c copies every input before forward transforms (`src/fft/HeffteBackend.cxx:283–356`). The latter protects an observed heFFTe input-clobber case and must not simply be removed.

The decomposition preserves historical slabs whenever legal (`50–70`); correctness-oriented history preservation is not evidence of optimal scaling. FFT plan options and alternative spectral layouts are not exposed here.

**Solution:** maintain the read-only input contract, measure staging cost, and specialize only with verified backend/version guarantees. Benchmark slab versus pencil choices and supported reshape options. Consider transposed spectral output only with explicit layout metadata: the current common-origin/x-never-split invariant is pervasive. Do not treat arbitrary layout support as a small patch.

### P8 — P1: scalable computation does not imply scalable usable output

**Confirmed, known:** `src/io/vti.cxx:79–98,129+` streams ASCII; parallel output creates per-rank pieces; `src/io/pvti.cxx:204+` refuses multi-axis decomposition. `ThermalCell` itself refuses multi-axis halos (`src/homogenization/thermal/ThermalCell.cxx:326–347`). Thus some layouts supported by the FFT core do not support the full workflow.

**Criticism:** the source records a failure in one VTK stack and makes ASCII the compatibility path. That is defensible locally, but not a universal reason to abandon binary scalable output. Decimal formatting, byte expansion, metadata operations, and file count can dominate long runs.

**Solution:** retain ASCII for compatibility/debugging; add a scalable binary path, preferably reusing parallel HDF5 with XDMF metadata after verifying the intended reader/centering contract. Reinvestigate VTK binary with a known-good independent reader before changing that path. Generalize halos using gathered box topology; the `.pvti` extension needs both faces and corners, while thermal face conductances need only the relevant neighboring faces. Add output downsampling and cadence controls.

**Gate:** real-reader reconstruction on uneven two-axis decompositions, exact geometry, write throughput, metadata/file count, and restart independence from visualization format.

## 4. Scientific limitations that affect usability and performance decisions

### S1 — P0 for claims: current “dealiasing” is not alias-free cubic evaluation

**Known and explicitly tested:** `tests/test_dealiasing_alias_pin.cxx` pins a retained cubic alias. On N=24, input `cos(7x)` passes the filter; its cubic `cos(21x)` contribution samples as retained mode 3. This is not a new discovery or an accusation that the regression is broken.

**Criticism:** stabilizing/filtering a computation and computing an alias-free projected nonlinearity are different contracts. A regression that preserves a known alias is useful for compatibility but does not validate continuum accuracy. Higher-degree and non-polynomial constitutive expressions deserve particular care.

**Solution:** name the current policy as a legacy 2/3 truncation/filter. Add an explicitly selected higher-fidelity policy: for a cubic product, a strict retained band with `4*K < N`, or sufficient zero-padding (approximately 2x per dimension for full-band cubic evaluation, with endpoint rules specified). General degree p requires `(p+1)*K < N` for same-grid retained-band evaluation. Non-polynomial expressions require convergence/error studies rather than a finite-degree exactness promise.

**Cost:** stronger truncation loses effective resolution; padding increases 3D workspace dramatically. Compare equal physical accuracy, not merely equal grid size. Preserve the legacy archive through a named policy; do not silently regenerate goldens.

### S2 — P0 for claims: a fast finite trajectory is not a validated migration rate

The working-tree investigation `docs/PORE_ONSET_2026-11-12.md` records density-primary refusals, independent-field projection inconsistency, a potential-primary alternative, early-time temporal convergence, and unresolved long-window/spatial/physical comparisons. `docs/README.md:42–51` explicitly retains those open items. Older short SI-window statements in `AGENTS.md` must not be generalized over the newer formulation and geometry.

**Solution:** expose formulation, evolved field semantics, interface resolution, relevant transport timescales, and validation status in run summaries. Require common-final-time dt refinement, at least a third spatial level where feasible, balance diagnostics, agreed displacement measures, and an independent physical reference before claiming production migration kinetics. Do not respond to a fixed-physical-time failure by blindly adding substeps or buying a GPU.

### S3 — P1: test counts and byte equality are not a portable validation strategy

The repository has substantial tests, but default CMake is not a CI matrix. Exact Python/C++ transfer equality is appropriate on the same backend. CPU/GPU FFTs and parallel reductions generally need justified tolerances and convergence/physics invariants instead. Historical closed gates do not certify untested hardware, MPI implementations, or model regimes.

**Solution:** separate same-path transfer tests, numerical convergence, physical validation, performance evidence, and hardware coverage. Add compiler/sanitizer, real-MPI, and actual-GPU CI tiers. Use resource-aware CTest scheduling rather than only a four-core, OpenMPI-specific launcher recipe. Keep timing assertions off contended general CI runners.

## 5. GPU port: concrete architecture and implementation sequence

### 5.1 What must change

| Layer | Present blocker | Required contract |
|---|---|---|
| Runtime | `DefaultHostExecutionSpace`, callback/function-pointer dispatch | Templated execution-space kernels with device-copyable captures |
| Field | opaque owner, host scalar access, `std::copy_n`, no-op sync | Explicit storage layout, device views, host staging, Kokkos deep copies, access-state ownership |
| Spectral grid | host `std::vector` wave numbers and host methods | Device-resident tables or scalar device-callable mode arithmetic |
| FFT | CPU tags and host vectors | Selected GPU heFFTe backend, device workspace, explicit stream ordering |
| Generated physics | host accessors, host captures, std math emission | Device-callable pointwise kernels; host wrapper owns validation/dispatch |
| Handwritten physics | exceptions, `std::atomic`, captured model state | POD/device parameter views, status reductions, no device exceptions |
| Anderson/cell monitors | raw host scans and large history | Device history/reductions/mixing; small host coefficient solve |
| MGIS | CPU behavior integration and host repacking | Explicit CPU-only scope, measured hybrid fallback, or separately proven device constitutive implementation |
| Python/I/O | host NumPy pointers and direct HDF5/VTK buffers | Explicit upload/download; snapshot staging only at boundaries |
| MPI | CPU assumptions, opaque borrowed communicator | Rank/device mapping, GPU-aware capability testing, safe host-staged fallback |

Kokkos is already useful for allocation and host loops, but **the present design is not one backend flag away from GPU support**. A host execution space operating over device-default field allocations can even make a naive CUDA build less functional than the CPU build.

### Phase G0 — Define success and freeze the reference

1. Choose one initial vendor/backend and one real GPU runner. NVIDIA/cuFFT is a reasonable first target if hardware is available; HIP/rocFFT is a separate validation target, not an automatic consequence.
2. Define a device-neutral numerical contract: FFT normalization, real/spectral boxes, r2c Hermitian weights, Nyquist treatment, read-only transform input, filter policy, and field ordering.
3. Freeze CH reference problems in 2D then 3D, including odd/even dimensions and uneven slabs. Preserve CPU c2c compatibility archives separately.
4. Record CPU baseline compute-only and end-to-end timings, memory, accuracy, and compiler/library versions. Include a production-sized grid, not only a 64² example.

**Exit:** an agreed acceptance matrix and reproducible baseline. No GPU speedup promise yet.

### Phase G1 — Repair storage and kernel boundaries on CPU first

1. Separate owning `Field` from internal non-owning `FieldView`; choose explicit x-fastest layout or a flat contiguous view. Never rely on an execution-space-dependent default layout while hand-computing strides.
2. Replace per-cell erased callback dispatch with directly compiled Kokkos functors/lambdas. Keep the backend-free public API where it does not obstruct internal compilation.
3. Implement copy/synchronization using Kokkos operations. Choose explicit host snapshots plus upload/download first, or a correctly tracked DualView design; merely adding a mirror is insufficient.
4. Mutable NumPy views cannot automatically notify the solver when host data changes. Either scope mutable access with an explicit commit/close, use an upload API, or document an explicit `mark_host_modified` protocol. Avoid hidden full-state copies before every operation.
5. Use Kokkos complex values internally; adapt to the selected FFT backend's supported complex pointer types at a narrow, tested boundary. Do not rely only on a comment that two complex layouts match.

**Exit:** existing CPU behavior preserved, explicit transfers tested, portable kernels compile, and allocation/transform counters are available.

### Phase G2 — Single-GPU, device-resident CH vertical slice

1. Add a separate build preset and explicit FFT execution-backend selection. `fft=r2c|c2c` selects representation, not CPU versus CUDA; do not overload it.
2. Instantiate the GPU-supported heFFTe plan using the API actually provided by the selected version; allocate FFT scratch/workspace on device.
3. Establish ordering between Kokkos kernels and heFFTe/cuFFT. Prefer a shared execution instance/stream when supported; otherwise fence at the producer/consumer boundary. Do not fence every elementary kernel indiscriminately.
4. Keep state, symbols, filtered scratch, nonlinear density, and transforms on device for all timesteps. Upload IC once; download only requested diagnostics/snapshots.
5. Port energy and finiteness reductions. Handle device errors through status/index reductions, then throw on host; retain collective coordination when MPI is later enabled.
6. Implement host-staged checkpoint/visualization and explicit Python `to_host`/upload. Keep `field()`'s old zero-copy contract CPU-only or provide a distinctly named GPU interface. DLPack/device-array support can follow with ownership and stream semantics tested.

**Exit:** 2D and 3D CH passes analytical Fourier, conservation, energy, r2c/c2c, input-preservation, and restart tests. A transfer trace shows no O(grid) host/device copies inside an ordinary compute-only step.

### Phase G3 — Expand physics without reintroducing host work

Port multi-OP AC, generated grand-potential models, then thermal/flux models. Emit pure pointwise device functions plus host orchestration; a virtual Model call outside the kernel is acceptable, a host virtual object inside it is not. Replace host vectors/reference wrappers in captures with fixed/device-accessible field-view arrays. Use device math and make generated helper functions device-callable.

Then port pore/fission-gas kernels with live refusal fixtures, not only frozen limits. Their current per-cell try/catch and host atomics cannot be the device error strategy. Preserve all physical guards and test heterogeneous, nonuniform states. Evaluate register pressure/local scratch for the maximum phase count.

**Exit:** each model's kernel-versus-callable, derivative dimensionality, flux conservation/balance, and cross-backend convergence gates pass. No host model evaluation in the GPU step path.

### Phase G4 — Homogenization and memory-aware acceleration

Port thermal conductances/operator, isotropic mechanics, monitors, and circular Anderson history. Reduce Gram blocks on device, transfer only the small dense block to host, solve coefficients, and return a small weight vector. Benchmark compact laminate application against 36 stored coefficients per voxel.

**MGIS must be scoped honestly.** `src/materials/MgisLaw.cxx:505–575` repacks component fields into a point-major CPU manager and unpacks stresses. Its borrowed-manager-buffer contract is not zero-copy sharing of solver component fields. Arbitrary dynamically loaded MFront behavior code does not become device-callable by enabling Kokkos CUDA. Keep the first GPU mechanics release to proven built-in laws. If a CPU MGIS fallback is offered, label it hybrid and measure full transfer/repack/integration cost per nonlinear iteration.

**Exit:** high-contrast thermal/mechanical anchors, mean-load/compatibility invariants, failure propagation, converged effective properties, and memory preflight pass on GPU.

### Phase G5 — Multi-GPU MPI

1. Start with one MPI rank per GPU; determine node-local rank using a shared-memory communicator and respect scheduler-provided device visibility. Validate device assignment before creating Kokkos/FFT resources.
2. Prove whether the selected MPI/heFFTe stack supports device buffers correctly. Provide explicit host staging when it does not; do not silently depend on unified memory.
3. Test same-node and cross-node execution, uneven dimensions, slabs and pencils, r2c ceilings, and error coordination. Keep current x-never-split restrictions until a separately validated layout redesign exists.
4. Generalize thermal/output halo topology, or state and preflight the remaining workflow restrictions. GPU compute success with unusable output is not a complete port.
5. Measure compute, local FFT, reshapes/communication, reductions, staging, and I/O separately. Strong/weak scaling claims require the actual multi-node measurements.

**Exit:** cross-node correctness and scaling evidence; no unsupported thousand-rank claim inferred from local tests.

### Phase G6 — Only then optimize GPU throughput

Use profiling ranges for stage assembly, FFT, filtering, update, reduction, and output. Evaluate kernel fusion, batched transforms, compact symbols, buffer reuse, and launch overhead. For FE² with many small cells, investigate batching independent cells on a GPU before assigning many GPUs to one tiny cell. Preserve frozen C ABI v2; use an additive/versioned extension if batching or new state transfer requires a public ABI change.

Mixed precision and graph capture are later experiments, not initial-port requirements. High contrast, small susceptibilities, long-time morphology, and near-dependent Anderson histories make an unvalidated float32 conversion particularly risky.

## 6. Measurement and acceptance plan

### Workload matrix

| Workload | Why it belongs |
|---|---|
| CH: moderate 2D and memory-fitting large 3D | FFT-dominated baseline and initial GPU target |
| Multi-OP AC with several field counts | Field batching, launch overhead, memory growth |
| Thermal/variable-mobility phase field | Gradient/Laplacian/flux transform overhead |
| Pore/fission gas with live coupled terms | Constitutive cost, stiffness, error guards, sensitive inversions |
| Thermal/mechanics cells at several contrasts | Iteration count, Anderson, collective latency |
| Laminate composite and optional MGIS | Dense stiffness memory versus constitutive/transfer cost |
| Many independent small cells | FE² batching and plan/workspace reuse |
| Snapshot/checkpoint-heavy run | End-to-end rather than compute-only speedup |

For every timed comparison: same physical configuration, final time, stopping criterion and numerical error target; fixed seeds; warm-up; repeated measurements; median and spread; pinned rank/thread/device mapping; compiler/library/backend versions; peak host/device memory. Separate initialization, JIT/plan creation if any, steady state, and output. Record iteration counts so a faster but less-converged solve cannot win.

Report cells/second, steps/second, time to a physical target, transforms and collective calls per step, transfer bytes, and output throughput. Compare GPU against a competently configured multicore CPU, not only one CPU thread. Use Amdahl's law to set expectations: accelerating only a fraction p gives an upper bound `1/(1-p)` even with infinitely fast kernels. Choose a project-specific go/no-go speedup threshold before measurement rather than inventing one after results.

### Required regression tiers

- **Fast CPU:** API contracts, strict parsing, generated-kernel anchors, Fourier modes, malformed inputs.
- **CPU MPI:** uneven layouts, collective one-rank failures, subcommunicators, transactional restart and output reconstruction, all timeout-backed.
- **GPU compile:** compile the selected device backend and every claimed device model; host-only success is not this gate.
- **Real single GPU:** analytical/discrete anchors, conserved/balance quantities, convergence, upload/download/lifetime/stream behavior, memory failure handling.
- **Real multi GPU:** device assignment, device-aware and staged communication where supported, cross-node transforms, failure propagation, parallel restart/output.
- **Performance:** dedicated stable runners; trend warnings rather than noisy correctness failures.

Maintain exact equality for same-path transfer/no-arithmetic contracts where justified. For CPU/GPU results, derive tolerances from precision, conditioning, reduction order, and discretization, with convergence studies and physical invariants. Late chaotic coarsening needs statistical/structural observables as well as early-time field comparison.

## 7. Recommended implementation backlog

| Order | Deliverable | Completion evidence |
|---|---|---|
| 1 | Runtime declaration/compiled-physics fingerprint and restart metadata | Mismatched-physics refusal before mutation; resolved run manifest |
| 2 | Correct quick starts and unified strict parsing | Executed snippets; malformed-token tests; honest capabilities |
| 3 | Local Python initialization and robust transfer preflight | No global input per rank; one-rank failure regressions |
| 4 | Instrumentation and memory/transform preflight | Reproducible workload report and predicted/measured memory |
| 5 | Circular Anderson history and reusable scratch | No slab allocations in steady state; numerical/fallback equivalence |
| 6 | Internal typed views, portable kernels, explicit synchronization | CPU suite preserved; device compile coverage |
| 7 | Single-GPU CH vertical slice | No grid-sized per-step transfers; analytical/convergence gates |
| 8 | Selective derivatives/flux allocation and scalable output | Lower measured work/memory; real-reader multi-axis output |
| 9 | Generated and coupled GPU physics, then homogenization | Per-model numerical/performance gates, explicit MGIS scope |
| 10 | Multi-node GPU validation and FE² batching experiments | Actual scaling and time-to-solution evidence |

Do not assign credible calendar estimates until G0/G1 reveal compiler/backend integration effort and real GPU access is secured. These are multiple engineering work packages, not an afternoon backend replacement.

## 8. Bottom line

The project should retain its mathematical tests, generated physics, FFT normalization contracts, r2c work, and loud failures. It should be much less tolerant of ambiguous run configuration, stale user instructions, development-machine build assumptions, and hidden per-iteration memory costs.

**The best near-term investment is trustworthy run identity plus measurement-driven CPU/storage cleanup. The best GPU strategy is a narrow, fully device-resident CH implementation that proves the new contracts end to end.** A broad port attempted before those changes risks moving a host-centric bottleneck to a more expensive machine while preserving the same usability and scientific-validation problems.
