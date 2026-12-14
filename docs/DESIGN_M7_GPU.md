# M7 GPU implementation strategy and execution guide

**Date:** 2026-11-18  
**Source baseline inspected:** `45e4102a0ba67fa98976f286df8606ce0c6fc2d8`
(upstream `1d78659` plus the local environment/configuration commits).  
**Status:** original implementation plan with subsequent delivery notes.
The source baseline and planned matrix below are historical. For current
support and executed checks use the [documentation index](README.md#current-scope-and-evidence).
G11 was initially deferred and is now implemented for the built-in C++ paths;
see [G11 qualification](evidence/gpu_2026-11-18/G11_PROGRESS.md). Single-GPU G13
qualification on `build-gpu/` (refreshed after Phase 4 Kokkos unification and
Track A/B remediation) is recorded in
[G13 qualification](evidence/gpu_2026-12-14/G13_QUALIFICATION.md) and
[RESULTS.json](evidence/gpu_2026-12-14/RESULTS.json); HIP/SYCL hardware
qualification and separate-device/multi-GPU scaling remain unqualified.

## 0. Decision summary

1. Keep `ALOUETTE_WITH_GPU=OFF` by default. Installing CUDA-capable dependencies
   must not select GPU computation.
2. Separate **compiled capability**, **selected execution**, **field residency**,
   and **FFT kind**. They are four different choices.
3. First deliver a correct, device-resident periodic CH/AC solver, using heFFTe's
   cuFFT backend and double precision. Check 2D before 3D.
4. Keep the existing host loop and CPU arithmetic path. Add an internal,
   statically typed device-kernel path; do not send the type-erased host callback
   to CUDA.
5. Introduce explicit host/device access and copy ownership. Do not implement
   implicit per-element synchronization, automatic host fallback, or managed
   memory as the correctness mechanism.
6. Port generated models through the generator, never by editing generated
   files or hand-coding free-energy derivatives.
7. Preserve periodic r2c conventions, global offsets, filters, schemes,
   conservation identities, and physical checkpoint identity.
8. Stage file I/O and host NumPy transfers explicitly. GPU writable zero-copy
   NumPy views are not part of this milestone.
9. Extend to variable-coefficient/handwritten models, ABM, and built-in
   homogenization only after the first periodic slice closes.
10. Treat the mixed-boundary heat/pore path as a **separate GPU workstream**:
    its Krylov vectors, finite-volume operators, halos, Jacobians and reference
    transforms do not become device-resident by porting the periodic solver.
11. MGIS remains excluded from this GPU installation. Preserve the frozen C
    ABI and its CPU semantics. No CUDA implementation of an external behaviour
    is assumed.
12. One physical GV100 permits single-GPU correctness and shared-GPU MPI
    correctness checks. It does **not** permit multi-GPU scaling validation.

**First useful release boundary:** stages G0–G6 below: explicit CUDA opt-in,
periodic generated CH/AC in 2D and 3D, staged output/restart, analytic and CPU
comparisons, no bulk host transfers during stepping. MPI, other model families,
Python and homogenization have their own subsequent closure records.

The original M7 contract is `DEVELOPMENT_PLAN.md` §6. This note refines its
implementation and validation; it does not change any PDE or relax that
contract. The historical “blocked on hardware” description is obsolete for
single-GPU experiments, not for multi-GPU/HPC claims.

## 1. What is known, what needs correction, what remains unknown

### 1.1 Evidence available before implementation

The preceding environment work reported:

- NVIDIA Quadro GV100, compute capability 7.0, 32 GiB, driver 580.173.02.
- Spack CUDA 12.9.1; Kokkos 4.7.04 with CUDA/OpenMP and Volta70;
  heFFTe 2.4.1 with FFTW/CUDA; OpenMPI 4.1.8 with CUDA support.
- CPU-selected `alouette_core` and CLI built after the upstream pull.
  `field.access_contract` passed. This is **not a full CPU baseline suite**.
- A small Kokkos CUDA reduction produced the expected answer.

Qualifications that must accompany those facts:

- The earlier CUDA smoke executable printed the correct result but then
  **aborted because its View outlived `Kokkos::finalize()`**. It is partial
  execution evidence, not a successful end-to-end smoke test. G0 must replace
  it with a scoped, clean-exit test.
- `ompi_info` CUDA capability is not proof of a working device-buffer exchange,
  nor proof of GPUDirect RDMA. G2/G7 must exercise actual buffers.
- `ldd libheffte.so` showing cuFFT is not proof that alouette selects cuFFT.
- The pseudo-terminal retry succeeded after a status-15 installation failure.
  `/dev/tty` warnings alone do not establish the cause of that SIGTERM.
- CUDA 13 removed offline compilation support for pre-Turing architectures.
  The GV100's **sm_70 target is itself a reason to stay on CUDA 12.x**;
  the earlier claim that every CUDA 13.x toolkit merely needs a newer driver,
  and the claim that Kokkos 4.7 has an established CUDA-12.9 upper bound, were
  not justified. Do not repeat them as measured facts.

No new runtime experiments or timing claims are introduced by this design.
Installed dependency headers were inspected to establish the API observations
below.

### 1.2 Source findings: the actual porting surface

| Area and source | Present mechanism | GPU consequence |
|---|---|---|
| `src/core/Field.cxx`, `include/alouette/core/Field.h` | Opaque Kokkos allocation; `data()` returns its pointer; host access refuses inaccessible storage; `sync_*` are no-ops; deep copy uses `std::copy_n` | Device allocation alone breaks copy, initialization and consumers |
| `src/core/Runtime.cxx:19–28`, `Runtime.tpp` | `DefaultHostExecutionSpace`, host function pointer and `void*` callback context | Cannot substitute a CUDA policy: callback/context/captures are not device-callable |
| `src/core/SpectralGrid.cxx` | Host `std::vector<double>` wavenumbers, host methods and host loop dispatch | Device kernels need device tables or validated device metadata, not a captured grid object |
| `include/alouette/fft/HeffteBackend.h`, `src/fft/HeffteBackend.cxx` | CPU backend aliases; host `std::vector` scratch/workspace; serial pack/unpack | Need concrete CUDA plans and device scratch, not just a link flag |
| `src/time/StabilizedSemiImplicit.cxx` | Host element access throughout filtering/update; host serial Lyapunov sums | Port every step-stage operation and diagnostic, not only model RHS |
| `src/time/AdamsBashforthMoulton.cxx` | Host history copies, host loops, deep-copy assignments | Port separately and preserve order/history/stage-time semantics |
| `tools/codegen_free_energy.py` | Emits host loops and `Field::host()` accesses for symbols/RHS/bulk/source/derived/flux | Generator must emit device-callable kernels with host orchestration |
| `src/models/{ThermalPhaseField,FissionGas,PoreMigration}.cxx` | Host callbacks, member accesses, strings/vectors; guarded cell loops use host exceptions and atomics | Need POD kernel data and non-throwing per-cell evaluation |
| `src/core/Anderson.cxx` | Host pointer loops, serial local sums, small dense host solve | Move voxel/history work and reductions; keep small dense solve on host |
| `src/homogenization/{thermal,mechanics,composite}` | Host pointwise work, reductions, halos, property maps | Independent closure after periodic stepping |
| `src/core/FlexibleGmres.cxx` and `.h` | `KrylovVector = std::vector<double>`; host callbacks, dot/AXPY/Arnoldi | Separate device Krylov storage and actions needed |
| `src/time/{BoundaryPoreSolver,BoundaryPoreJointStep,JointPoreOperator}.cxx` | Host histories/coefficient caches, stencil loops, MPI face traffic | Separate mixed-BC port; do not claim it from periodic results |
| `src/thermal/BoundaryConduction.cxx` | Mixed-BC source-driven thermal machinery | Not the periodic M4 cell solver; retain separate operator tests |
| `src/fft/{RealTransform,DistributedRealTransform}.cxx` | FFTW r2r, host batches/transposes/reference inverses | GPU equivalent must preserve the exact basis, indexing and normalization |
| `src/io/{Checkpoint,pvti,vti,Output}.cxx` | Host dereferences, HDF5 buffers, host halo buffers | Explicit snapshot staging and transactional restart commit |
| `src/python/{solver,output,thermalcell,boundary_pore,voxel}.cxx` | Borrowed NumPy views or host copies | Distinguish live host view from explicit GPU snapshot/edit transfers |
| `src/materials/`, `src/coupling/alouette_micro.cxx` | Host MGIS and frozen CPU coupling contracts | Leave host-only; no silent GPU buffer borrowing |

This table is a navigation map, not an exhaustive list of pointer escapes.
An implementation audit must classify each actual use of `.data()`, `.host()`,
`host_data()`, `memcpy`, standard algorithms and MPI buffer arguments.

### 1.3 Important layout observation

`Field.cxx` allocates a default-layout rank-3 View but calculates host offsets as
`i + Nx*(j + Ny*k)`. The installed OpenMP execution space advertises
`LayoutRight`, while source comments say “default LayoutLeft.”

That comment discrepancy does not by itself prove the current solver is wrong:
current code uses a flat pointer with its own consistent indexing rather than
the View's multidimensional `operator()`. The port must nevertheless make the
layout **explicit**, and must not start using multidimensional View indexing
under an unverified default. Prefer an explicitly contiguous **rank-1 View**
plus the existing flat offset for internal kernels. Test asymmetric shapes
before any performance change.

## 2. Scope, compatibility and release vocabulary

### 2.1 Build capability is not execution selection

Use this target behaviour:

| Configuration | Allowed computation | Default computation |
|---|---|---|
| CPU-only dependency env, `ALOUETTE_WITH_GPU=OFF` | Host | Host |
| CUDA-capable dependency env, option OFF | Host; may still link CUDA transitively | Host |
| CUDA-capable dependency env, option ON | Host and the individually validated CUDA services | Host until explicitly requested |
| CPU-only dependencies, option ON | Configuration refusal | None |

Proposal: introduce backend-free `ExecutionKind { Host, Cuda }` and a small
`ExecutionOptions` object for services, with `Host` as the default. The CLI
spelling should be `--device host|cuda`; Python should use `device="host"|"cuda"`.
`--fft r2c|c2c` remains an independent transform-kind switch.

This adds a second deliberate opt-in after the build option. It allows existing
tests, unsupported classes, the C ABI and CPU users of a GPU-enabled library to
remain host-selected. Do not infer execution from installed packages, GPU count,
the type of an input pointer, or a global mutable “current backend.”

Add new execution arguments at the end of existing C++ constructor signatures,
or provide forwarding overloads. Preserve existing callers and defaults.
Do not change the frozen C header. For C++ libraries, source compatibility does
not imply binary compatibility: record new exported symbols and rebuild C++
consumers as required; do not claim the entire C++ ABI is frozen.

### 2.2 Original qualification matrix

The rows describe planned gates, not current availability:

| Service | Host | CUDA |
|---|---|---|
| Generated constant-mobility CH/AC + stabilized stepping | Preserve | G5/G6 |
| r2c and c2c periodic transforms | Preserve | G2/G4 |
| Snapshot/checkpoint | Preserve | Staged at G6 |
| MPI over the solver's communicator | Preserve | G7, after serial closure |
| GP/variable mobility and handwritten models | Preserve | G8, one family at a time |
| ABM | Preserve | G9 |
| Thermal/mechanical cells and composite pipeline | Preserve | G11 (built-in fixed point only) |
| Mixed-BC heat/pore | Preserve | G12 separate release |
| Python live host field view | Preserve | Refuse; explicit copies at G10 |
| MGIS, frozen coupling ABI | Preserve where dependencies exist | Not offered |
| HIP/SYCL/multi-GPU scaling | No change | Not established here |

Unsupported CUDA requests must fail **before allocating/changing solver state**
and, when preceding collective work, fail uniformly on the service communicator.
Do not silently execute unsupported work on the CPU while reporting CUDA.

### 2.3 Claims allowed at each stage

- “CUDA-capable dependencies installed”: environment claim only.
- “Device kernels and transforms verified”: G0–G4, not a working solver.
- “Periodic generated-model GPU solver validated”: G5–G7 within named cases.
- “GPU pore migration”: name periodic or mixed-boundary explicitly and name the
  validated formulation/loading/window.
- “GPU homogenization”: name thermal or mechanics and supported constitutive law.
- “Multi-rank on one GPU”: communication correctness, **not multi-GPU speedup**.
- “M7 closed”: only after the declared supported surface, CPU regression,
  comparison tolerances and performance report are complete. Partial releases
  must retain the unsupported matrix.

## 3. Architecture decisions to implement

### 3.1 Execution types and boundaries

New proposed files:

- `include/alouette/core/Execution.h` and `src/core/Execution.cxx`:
  backend-free selection, capability queries and descriptions.
- `src/core/ExecutionKokkos.h`: internal host/CUDA type aliases, execution
  instances and helpers. Not a public Kokkos dependency.
- `src/core/FieldAccess.h`: internal typed access to Field storage.
- `src/core/FieldOps.h` / `.cxx`: fill, existing-storage copy, AXPY, linear
  combinations, norms and finite checks shared by solvers.
- Generated implementations may include internal helpers through a **PRIVATE**
  source include directory. Never expose `${PROJECT_SOURCE_DIR}/src` publicly.

Internal headers follow the normal license/header rules. If an interface needs
template definitions, use an include-only `.tpp`. Do not create `.cpp`/`.hpp`.
Keep public `Field`, `Model`, solver and FFT interfaces backend-free.

Use explicit execution and memory types in alouette-owned kernels/storage.
Do not depend on whichever `Kokkos::DefaultExecutionSpace` the package chooses.
Keep `Runtime::for_each_3d` a host convenience for initialization/tests/legacy
paths. Device loops use typed, inlined functors or `KOKKOS_LAMBDA` with
value-captured views/scalars. Do not expose a general host `std::function` as a
GPU kernel API.

The host virtual call `model->explicit_rhs(...)` remains legal: it dispatches to
a method that prepares and launches a kernel. The model vtable, `this`, vectors,
reference wrappers, exceptions and strings must not be dereferenced on device.

**Capability preflight:** add a default Host-only capability query to `Model`
and `LocalLaw`, with an explicit generated/handwritten override when that family
has passed its gates. Check it in the execution-aware solver constructor.
A CUDA-enabled library containing an unported model is legitimate; constructing
a CUDA solver for that model is not. Test this using a small custom Host-only
model, not only the built-in registry.

**State ownership:** execution is fixed when a solver is constructed. Do not
allow switching a live solver's backend while FFT plans, histories or borrowed
views exist. To move a physical state between backends, explicitly transfer
fields into a separately constructed solver or use a validated checkpoint.

### 3.2 Field ownership, residency and coherence

Keep `Field<T>` as the owning public container. Add explicit primary residency
(`Host` or `Cuda`) to construction, defaulting to **Host**, regardless of build.
GPU solvers explicitly allocate their state and scratch on CUDA. Host-only
services explicitly remain Host. A Field's primary location must not change
implicitly as a consequence of access.

Storage design:

- Host field: one contiguous host allocation. Keep current host access semantics.
- CUDA field: contiguous device allocation and a lazy host staging allocation
  when a host read/write is actually requested.
- A named owner holds each allocation and any pending operation's lifetime.
- Use Kokkos copies, not `std::copy_n`, for device data. Copy assignment retains
  documented deep-copy behaviour; add `copy_from` for existing same-shape storage
  so histories/workspaces do not allocate every iteration.
- Deep-copy construction preserves source residency. Cross-residency copy is an
  explicit operation, including synchronized conversion for complex values.
- Preserve zero extents, negative-extent refusals, moved-from ownership,
  shape checks, and self-assignment behaviour.

Proposed access categories, with names finalized at G1:

| Access | Meaning |
|---|---|
| Legacy `host()` / `host_data()` | Legal only for primary Host fields; continue to refuse CUDA fields |
| Scoped host read | Ensure completed current contents in staging; return a const host span |
| Scoped host write, read-modify-write | Ensure current staging; exclusive mutable access; mark HostNewer on successful commit |
| Scoped host overwrite | No initial D2H; full-buffer initialization; commit makes staging authoritative |
| Internal device read | Ensure device current; typed const view; no host dereference |
| Internal device write / overwrite | Typed mutable view; mark DeviceNewer; preserve allocation until completion |

Do not make `host(i,j,k)` trigger a full-buffer D2H. Do not implement “mutable
pointer means contents will never change again.” Writable references can outlive
the accessor; synchronization state cannot infer future writes through them.
Scoped GPU staging is precisely why legacy raw host access remains Host-only.

Coherence states for CUDA fields:

| State | Host read | Device read | Host write commit | Device write scheduled |
|---|---|---|---|---|
| BothCurrent | No copy, wait if needed | No copy, order if needed | HostNewer | DeviceNewer |
| HostNewer | No copy | H2D then BothCurrent | HostNewer | First preserve inputs if required, then DeviceNewer |
| DeviceNewer | Fence/order, D2H then BothCurrent | No copy, order if needed | First stage if read-modify-write; then HostNewer | DeviceNewer |

An uncommitted write lease must not publish partially edited contents. For
transactional operations, stage into separate temporary storage and commit only
after successful validation. Read/write leases may not overlap incompatibly.
Newly allocated/uninitialized contents must not be read; initialize output
buffers explicitly or require overwrite access.

**Raw `data()` migration:** inventory all callers before changing its meaning.
For safety, preserve raw Host behaviour and reject legacy untyped access on
CUDA fields; CUDA kernels and FFTs use internal typed access. This requires a
Field-aware internal FFT dispatch rather than passing a device pointer to an
old CPU factory. Do not leave “sometimes device pointer” as a public footgun.

The existing allocation counter counts logical backing stores, not every
mirror/workspace byte. Keep that meaning stable and add separate byte/copy
counters for host/device/mirrors and transfer directions. Update workload-report
schema deliberately rather than silently redefining `total_bytes()`.

### 3.3 Complex numbers: make the boundary a gate

Host APIs use `std::complex<double>`; device kernels should use
`Kokkos::complex<double>` or another explicitly validated device type.
Equal sizes do not, by themselves, establish C++ aliasing/lifetime correctness.

G2 must select and test one representation:

1. Prefer a device complex type accepted by a documented heFFTe scalar-trait
   customization. Installed `heffte_utils.h` documents `is_zcomplex`
   specialization; validate the complete cuFFT path with the proposed type,
   including size/alignment/real-imag ordering and actual transform output.
2. If that cannot be justified, own a separate heFFTe-native **device** buffer
   and pack/unpack using componentwise device kernels. Extra device memory
   traffic is acceptable for a first correct implementation; measure it.
3. Host staging uses true host complex objects and explicit component conversion
   as needed. Do not dereference device `std::complex` in host code.

Do not add an undocumented `reinterpret_cast` exception to house rules.
Upstream heFFTe's internal casts do not authorize new casts throughout
alouette. Resolve this spike before broad spectral-kernel edits.

### 3.4 FFTs and spectral metadata

Retain current CPU backends and transform-kind factories for host callers.
Add an execution-aware factory/overload that selects new CUDA implementations
in `src/fft/HeffteCudaBackend.cxx`, with a matching header if needed.
Use `heffte::backend::cufft` for both:

- `heffte::fft3d<...>` for the full c2c embedding path;
- `heffte::fft3d_r2c<...>` for the x-half-spectrum path.

Factor/share **decomposition policy**, not CPU buffer code. Preserve the
single-axis-first layout, the two-axis fallback, x-never-split rule and exact
real/spectral box reporting. Preserve separate c2c/r2c rank ceilings.

Allocate all scratch and workspace once:

- r2c: device input staging for the read-only-forward contract and device
  complex workspace;
- c2c: device real-to-complex embedding, complex inverse scratch and workspace;
- device-to-device copies and pack/unpack only, not host staging per transform.

Forward remains unnormalized. Inverse remains `scale::full` using the **global
real cell count**. Test both forward real-input preservation and inverse
spectral-input preservation where callers rely on it; do not infer the latter
from a const pointer or a CPU result.

The installed heFFTe API provides stream-taking constructors and
`plan_options::use_gpu_aware`. First use one explicitly ordered execution stream
and a synchronous boundary around transforms. Remove unnecessary fences only
after correctness. Never assume Kokkos and cuFFT use the same default stream.
If sharing a stream, verify construction, ownership and error propagation.

`SpectralGrid` remains a host descriptor with existing wavenumber conventions.
Introduce an internal cached device view of its tables and scalar offsets.
Copy CPU-generated tables once; do not introduce a different Nyquist sign or
transcendental evaluation just to avoid a small upload. Rebuild caches only when
the actual immutable grid descriptor changes. Cache on the **solver's resolved
local grid**, not the caller's zero-offset input object.

### 3.5 Models and generated code

Keep physics evaluation generated from JSON. The host codegen path should remain
byte-identical where possible. Prefer an additive generated GPU companion
(for example `free_energy_<name>_gpu.cxx`) enabled only in CUDA builds.
The generated class can call a private bridge; common derived expressions still
come from the same symbolic derivation. No copied hand-written derivatives.

Host orchestration:

1. Validate field count, shapes, residency, requested derivative layout and
   model support before launch.
2. Extract typed views into fixed-size packs where the generated field count
   is known; retain their owners until kernels finish.
3. Copy coefficients/scalars into trivially copyable kernel data.
4. Launch device code evaluating symbols, RHS, source, bulk, derived and flux.
5. Check a compact device status result before entering the next collective.

Capture neither `ConstFields`/`Fields` nor a `SpectralGrid` with host vectors.
Choose device math functions deliberately; test log/exp/pow/sqrt and permitted
piecewise expressions. Keep CSE/evaluation-order changes out of the first port.
GPU FMA/libm differences are expected; CPU bytes must not move accidentally.

For handwritten models, factor pure non-throwing pointwise evaluation and POD
parameter packs. Host callables retain their exception API by interpreting a
status result. Device kernels write numeric status codes/first bad index, not
strings, `std::atomic`, exceptions or MPI calls.

Preserve clamped/unclamped distinctions, source terms and diagnostic
bookkeeping. Test the **running kernel** against independent scalar references
on nonuniform, non-equilibrium states with unequal parameters. Comparing two
helpers without comparing the assembly is insufficient.

### 3.6 Errors, MPI and synchronization

Recoverable validation protocol:

1. Host preflight under `core::collective_guard` on the service communicator.
2. Launch non-throwing kernels.
3. Complete the relevant stream and inspect local status/compact diagnostics.
4. Use `core::collective_failure` to select/broadcast a useful failure message.
5. Only then enter FFT exchanges, halo traffic or MPI reductions.

Distinguish invalid physics from a fatal CUDA context error. After illegal
access/device loss, recovery and further kernels may be impossible. Do not
promise transactional continued execution after a poisoned context. Design and
test a coordinated fatal termination policy rather than hanging peers.

Start reductions with device local work, transfer a small scalar/vector to
host, then existing `MPI_Allreduce`. This avoids requiring device collectives
for every norm and makes synchronization visible. Global means, norms,
Anderson Gram terms, Krylov products and stopping decisions remain global.
Never MPI-reduce a result before its producing device operation completes.

For FFT redistribution, first test `use_gpu_aware=false`, then opt into true
only with actual device-buffer tests. Report the selected transport. Host-staged
FFT communication is allowed in correctness stages, but its payload must be
accounted for and it must not masquerade as a no-transfer path.

Device selection is established **before the first device allocation or Kokkos
CUDA initialization**. Record local rank, visible-device ordinal and UUID.
Scheduler `CUDA_VISIBLE_DEVICES` takes precedence over assumptions about world
rank. Use node-local rank on the appropriate communicator; preserve
`MPI_COMM_SELF`/subcommunicator isolation. Shared-GPU MPI checks require an
explicit test policy, not accidental oversubscription.

Kokkos lifecycle ownership stays intact. If an embedding already initialized
Kokkos on a device, validate compatibility; do not switch it behind the host's
back. No resources, views, plans or stream-owned pending work may survive owned
finalization.

### 3.7 Checkpoint, output, Python and provenance

I/O:

- Writers obtain completed host snapshots once per field/frame, then use the
  existing ASCII VTK/HDF5 implementation.
- The `.pvti` z-then-y shared-layer exchange operates on host snapshots at first.
  Do not pass a device send buffer and host receive buffer through the existing
  path by accident.
- Restart reads and validates into staging. Allocate/upload candidate device
  fields, coordinate success, then swap/commit fields, time and history state.
  A rejected file must leave accepted fields and metadata unchanged.
- CPU↔GPU checkpoint state transfer is exact for stored double values; subsequent
  CPU/GPU trajectories are tolerance-comparable, not necessarily bit-identical.
- Preserve format-4 physics/integration validation and explicit restart
  permissions. Do not bypass identity because the device changed.

Python:

- CPU `field()` stays a live zero-copy writable view with its keep-alive rules.
- CUDA `field()` refuses that contract with an actionable error.
- Add explicit owned local snapshots (proposed `field_copy`) and explicit
  `set_field_local`/global setters with synchronization and coordinated errors.
- `gather()` stages each local slab and remains collective on the solver comm.
- GPU setters may not claim to be live aliases. Test a snapshot retained across
  a step: it must remain a snapshot, while a fresh snapshot sees the new state.
- Callable-derived output must either have an explicitly staged host callback
  contract, with copy-back and failure handling, or refuse for GPU output.
  Python callables are not device kernels.
- DLPack/CUDA Array Interface/CuPy are later features with stream/lifetime
  protocols of their own, not prerequisites for the first binding release.

Provenance:

- Report compiled GPU capability, selected service execution, actual FFT backend,
  GPU UUID/architecture, driver/toolkit, transport and relevant math policy.
- Device choice is execution provenance, not a change in physical parameters.
  Keep physics identity separate from numerical/execution metadata.
- Preserve MONO-1's explicitly CPU/c2c same-toolchain byte contract.
- Add host/device/mirror/workspace/transfer accounting without claiming CUDA
  allocator or cuFFT hidden workspace is exactly predicted by Field counters.

## 4. Incremental implementation sequence

Each stage ends with an evidence record: commit, configuration, exact commands,
test cases, numerical errors, resources and unsupported surface. Commit small
slices only after their gate. Do not use a later stage to excuse an earlier red
gate.

### G0 — establish a trustworthy baseline and repair the build boundary

**Files:** `CMakeLists.txt`, `src/CMakeLists.txt`, `configureAlouette.sh`,
`envAlouette.sh`, test registration; proposed `cmake/AlouetteGpu.cmake`.

Tasks:

1. Record source SHA, dirty files, package hashes and hardware identity.
2. Run a clean scoped Kokkos kernel smoke test: create views inside a scope,
   complete work, destroy views, then finalize; require exit code zero.
3. Run the complete current Host suite on this machine. Record unavailable
   external readers/dependencies explicitly; do not quote historical totals.
4. Test four configure combinations from §2.1 in separate directories.
5. Prefer Kokkos' exported feature variables/imported-target compile probes
   (installed package exposes `Kokkos_ENABLE_CUDA`) over regex parsing headers.
6. Propagate an alouette build capability definition to **both core and
   consumers**. Existing `ALOUETTE_HAVE_GPU` is INTERFACE-only and therefore
   unsuitable for core implementation guards.
7. Use explicit host/device types in new code. Audit/remediate the global
   `KOKKOS_ENABLE_DEFAULT_DEVICE_TYPE_OPENMP` override rather than relying on it
   as the permanent selection mechanism across separately compiled libraries.
8. Inspect verbose compiler/launcher commands. Installed Kokkos can redirect
   `/usr/bin/c++` through `kokkos_launch_compiler`; the cache compiler alone
   does not establish “no CUDA compiler used.”
9. Scope compiler flags/launchers to targets. Consume Kokkos-exported arch and
   lambda flags, do not add a second architecture flag.
10. Fix configure-script semantics: `--help`, errors for unknown switches,
    deterministic option precedence, absolute/relative build paths, fresh-tree
    compiler mismatch refusal, and no recommendation to delete unknown work.
    Explicitly set Python ON/OFF rather than leaving an old OFF cache untouched.
11. Reject GPU+MGIS computation requests until a scoped integration design exists.
    Host MGIS builds remain supported separately where installed.
12. Make Host default hold even in a CUDA-enabled binary; report execution
    accurately. A CUDA-enabled Kokkos runtime may still initialize CUDA despite
    Host computation. Test this; do not promise GPU-less deployment of this
    dependency stack. Use a CPU-only Spack env for a CUDA-independent binary.

**Gate:** proposed `gpu.configure_contract`, `gpu.runtime_smoke`,
`gpu.host_default`, plus full Host baseline. CPU-only builds must not discover
CUDA as an alouette requirement. No device-field rewrite starts before this.

### G1 — safe storage and access, with no physics changes

**Files:** `core/Field.*`, new execution/access/ops files; `tests/test_gpu_field.cxx`.

Tasks:

1. Add explicit Host/Cuda residency and flat contiguous storage.
2. Implement deep copies, existing-storage copies, move semantics and allocation
   accounting for each residency.
3. Add scoped staging/access and coherence transitions from §3.2.
4. Preserve legacy Host methods; refuse unsafe legacy access to CUDA storage.
5. Add device fill/copy/AXPY/reduction building blocks.
6. Add copy counters: H2D, D2H, D2D bytes and calls. Tag explicit host snapshots.
7. Resolve complex storage/transfer design with G2's spike before applying it to
   all spectral fields.

**Gate:** asymmetric `7×5×1`, `7×5×3`, zero-sized field, invalid extent,
copy independence, self-copy, move/destruction, stale-host and stale-device
negative controls, failed host edit, host overwrite avoiding D2H, const read,
complex component transfer, forbidden overlapping access, no leaked allocations.
Test under Compute Sanitizer where supported. Check CPU field tests unchanged.

**Do not:** globally move every existing Field to CUDA. That would break every
unported class, including CPU services in the GPU-enabled library.

### G2 — independent CUDA transform qualification

**Files:** new CUDA FFT backend, shared decomposition helper if justified;
`tests/test_gpu_fft.cxx`.

Tasks:

1. Resolve complex representation using a minimal actual heFFTe cuFFT transform.
2. Implement c2c and r2c plans with device scratch/workspace and exact boxes.
3. Establish input-preservation and stream ordering.
4. Add an execution-aware factory; reject pointer/residency mismatches before
   plan execution.
5. Test staged MPI transport first; expose/record explicit transport policy.
6. Do not modify CPU plan options or factorization incidentally.

**Gate:** line grids, odd/even x, asymmetric 2D/3D, delta input (independent
forward coefficients), constant field (DC), individual Fourier modes, roundtrip,
Parseval, input unchanged, real-vs-spectral sizes, Nyquist weighting, rank
ceiling refusal, no new workspace allocation after warm-up.
Roundtrip alone cannot catch a matched forward/inverse permutation error.

Begin with serial. MPI-transform closure waits for G7; no full solver needed.

### G3 — generated device thermodynamics

**Files:** `tools/codegen_free_energy.py`, `cmake/AlouetteCodegen.cmake`,
`src/CMakeLists.txt`, proposed generated GPU companion files/bridges.

Tasks:

1. Add device companions for constant-mobility CH and multi-OP AC.
2. Cover linear/nonlinear symbols, explicit density, bulk density, sources and
   available derived fields; validate each hook, not just RHS.
3. Keep parameter values and expressions from the same symbolic derivation.
4. Preserve existing CPU output hashes; record only deliberate additive baseline
   entries first. If a shared refactor is unavoidable, separate it into a
   justified CPU-gated commit before device emission.
5. Check the generated source actually contains/launches CUDA work and does not
   access host field vectors inside a device lambda.

**Gate:** pointwise sweeps vs independent SymPy/reference values, unequal
coefficients, NaN-prefilled outputs, MMS source coordinates including offsets,
2D then 3D. Compile all declarations or explicitly refuse unsupported generated
families; do not leave the registry claiming universal support.

**Implementation and evidence:** [G3 exit record](evidence/gpu_2026-11-18/G3_PROGRESS.md).
The internal companion takes an already resident local `k²` field for the two
symbols. Producing and caching that field in the solver is G4, not G3.

### G4 — device spectral operations and stabilized step plumbing

**Files:** `core/SpectralGrid.*`, internal spectral metadata/ops,
`time/StabilizedSemiImplicit.*`, execution-aware FFT factory.

Tasks in implementation order:

1. Upload wavenumber metadata and symbols once.
2. Device initialization and existing-storage state copies.
3. `forward_state`.
4. Band-limit copy, `apply_dealias`, inverse to `ubl`.
5. Model density launch, forward density and `P` multiplication.
6. `apply_update`, preserving the exact stabilized formula.
7. `inverse_state`.
8. Device finite-state and mass diagnostics.
9. Device Lyapunov bulk/gradient local reductions; compact host MPI reduction.

Keep the host orchestration and protected `apply_update` extension seam.
Do not create a second physics integrator with diverging equations. Device ops
can be dispatched internally by execution kind; all captured values are views,
scalar coefficients and validated grid data.

**Gate:** compare intermediate `û`, band-limited fields, density, `N̂` and final
state after a **single step** against Host on deterministic identical input.
Exercise `S=0` and nonzero S, nonzero/zero modes, filter boundary modes, c2c/r2c,
odd/even grids, then 3D. Include a deliberately wrong global offset/filter
negative control in the test reference.

**Implementation and evidence:** [G4 exit record](evidence/gpu_2026-11-18/G4_PROGRESS.md).
The explicit C++ execution overload selects the resident stabilized stage on
one MPI rank. Existing constructors still select Host. CLI, Python, output
and checkpoint integration are not part of this gate.

### G5 — first periodic physics closure, no MPI performance claims

**Files:** integration tests and a cross-executable Host/CUDA comparator.

Tasks:

1. Deterministic IC built once on host and copied identically to both runs;
   avoid different random-number generators or GPU trig-generated ICs.
2. CH mass over the contract horizon; spinodal single-mode growth rate.
3. AC stationary flat interface, shrinking grain, and dt-halving order.
4. Helmholtz diagnostic comparisons and energy-decay gates where applicable.
5. A 2D run closes before corresponding 3D tests.
6. Repeat both FFT kinds. Do not use c2c success to infer r2c correctness.

**Gate:** M7's short-horizon CPU comparison `<1e-10` for explicitly scaled
O(1) cases, independent analytic tests, no illegal access and no bulk host
copies in an output-free warmed step. Record reduction differences separately.
If the requested bound fails, investigate before changing it.

**Implementation and evidence:** [G5 exit record](evidence/gpu_2026-11-18/G5_PROGRESS.md).
The independent CPU-only and CUDA builds passed 2D then 3D for both FFT
kinds, with worst short-horizon field difference `1.155e-14`. This closes
single-rank periodic CH/AC physics, not I/O or distributed execution.

### G6 — usable periodic C++/CLI output and restart

**Files:** CLI argument plumbing, `io/Output.*`, `vti/pvti/Checkpoint.*`,
run manifest/build information, workload reports.

Tasks:

1. Add explicit execution option and capability/help reporting.
2. Staged initial conditions, snapshots, derived fields and checkpoints.
3. Preserve distributed box origins and frame freshness.
4. Transactional device restart commit from fully validated staged state.
5. CPU→GPU and GPU→CPU file interoperability with unchanged physics identity.
6. Refuse unsupported models/services before mutation.
7. Update storage/transfer accounting and manifest execution provenance.

**Gate:** real VTK reader on serial output, HDF5 data verified, derived field
freshness at two distinct frames, exact saved-state transfer, same-device
restart continuation, cross-device continuation within the registered bound,
malformed-file refusal with accepted device fields/time unchanged.
ABM restart is still governed by its existing history-reset permission.

**Implementation and evidence:** [G6 exit record](evidence/gpu_2026-11-18/G6_PROGRESS.md).
The opt-in single-rank CLI passed VTK snapshot and HDF5 restart checks
for both FFT kinds in 2D and 3D. Saved-state transfers and same-device
continuation were bit-exact; worst cross-device continuation error was
`1.554e-15` as printed by the verifier.

**Release boundary:** a useful serial periodic CH/AC CUDA implementation.

### G7 — distributed CUDA correctness and device mapping

**Files:** runtime execution initialization, FFT transport policy, MPI tests,
test scheduler/resource configuration.

Tasks:

1. Proper visible-device/local-rank mapping before initialization; log UUIDs.
2. Explicit shared-GV100 test mode for `np=2,4`; no scaling claims from it.
3. Actual device send/receive and collective smoke tests, not `ompi_info` alone.
4. Compare staged and CUDA-aware heFFTe reshapes; retain explicit fallback.
5. Distributed spectral offsets and field reassembly tests.
6. One-rank bad physics, invalid execution, allocation/preflight and subcommunicator
   failure cases; add timeouts to detect deadlocks.
7. CPU/cuda checkpoint rank-count crossing and `.pvti` mosaic checks.

**Gate:** 2D then 3D; uneven slabs, one z-plane/rank, two-axis 3D split; fixed
step fields match serial CUDA within the registered tolerance; same boxes and
rank ceilings as Host. `MPI_COMM_SELF` and split communicators remain isolated.
Compare complete reassembled fields, not rank-independent means alone.

**Not closable here:** separate-GPU execution, inter-node GPU transport,
GPUDirect RDMA, multi-GPU weak/strong scaling.

**Implementation and evidence:** [G7 exit record](evidence/gpu_2026-11-18/G7_PROGRESS.md).
`Runtime::configure_cuda` maps node-local rank to a visible device ordinal/UUID
before Kokkos init. Distributed `CudaFft` plans reuse the Host external pencil
boxes, so 2D uneven slabs, 3D one-z-plane/rank and the two-axis 3D split have the
same boxes and ceilings as Host; staged and CUDA-aware transports were both run on
the shared GV100 at np=2,4. Complete reassembled fields matched serial CUDA within
`3.33e-16`, `.pvti` output was read by the real parallel VTK reader, and HDF5 state
crossed np=4→np=1/np=2/Host bit-exactly. No scaling or multi-GPU claim is made.

### G8 — remaining periodic model families

**Closed for periodic stabilized stepping, opt-in CUDA.** See the
[G8 exit record](evidence/gpu_2026-11-18/G8_PROGRESS.md) for measured
results and scope. Implemented and checked by family:

1. **Grand potential, constant mobility:** unequal susceptibilities, kernel
   constitutive inversion and non-equilibrium states; recovered μ, Helmholtz,
   equilibrium and reference-split checks. **Implemented:**
    constant-M GP companions are checked in 2D/3D for both FFT kinds, with
    a resident `mu` check, `mu` in staged frames and bit-exact Host/CUDA
    restart.
2. **Generated variable mobility:** derivative computation, flux buffers and
   spectral divergence. Add after `P`, filter components consistently and
   enforce zero divergence mode. Never replace flux-divergence with the
   expanded pointwise form. **Implemented and checked** (same G8 record):
   device `rhs3`/`flux` hooks, resident gradients, per-component dealiased
   `sum_c i k_c FT(J_c)`. `gpu.step_assembly_*` checks the complete
   composition `Nhat` at k = 0 to roundoff; it does not isolate the
   divergence contribution.
3. **ThermalPhaseField:** device fixed-T force, enthalpy inversion, flux transport,
   latent sign and reference subtraction. Check the existing scheme's own
   linearized trajectory and enthalpy bookkeeping. **Checked** from C++ in
   2D/3D for both FFT kinds, with staged I/O and shared-device MPI; see the
   [G8 exit record](evidence/gpu_2026-11-18/G8_PROGRESS.md).
4. **FissionGas:** both generated thermodynamics/interpolation paths,
   POD species/interaction packs, bounded scratch and non-throwing statuses.
   Factory values, output overwrite semantics and collective refusals are
   checked. Serial 2D/3D tests cover coupled trajectories, independent
   diffusion modes, staged frames and restart for both FFT kinds.
5. **Periodic PoreMigration:** code/callable parity, clamped constitutive
   interpolation, unclamped dynamics, full fixed-ψ `rho_phi`, thermal rate term,
   affine geometry/Θ/chain-rule flux and collective validation. Frozen and
   free transient thermal cases are checked in 2D/3D, affine in 2D only.
   Both FFT kinds pass complete-field, staged-frame and restart checks.
   The affine CUDA companion requires caller-supplied per-rank geometry
   before construction; staged output uses callbacks on staged Host fields.

For each family: symbol → density → flux → source/derived/bulk → one-step
assembly → analytic operator test → short trajectory → MPI refusal → I/O.
Repeat 2D before 3D for supported configurations; affine pore mode remains
2D-only as currently specified.

Use the existing nondimensional gates as the first references. The periodic SI
pore window is a known physical/numerical limitation of this formulation/run,
not something CUDA is assumed to cure. Do not claim a production SI migration
rate simply because a kernel is faster.

### G9 — ABM without history drift

**Closed for opt-in CUDA ABM stepping.** See the
[G9 exit record](evidence/gpu_2026-11-18/G9_PROGRESS.md). The CUDA history and
`u^n` copy are pre-allocated device Fields; updates use fixed-size capturable
weight/view arrays and existing-storage copies. Host remains the default and
its pinned ABM gates pass unchanged.

**Files:** `time/AdamsBashforthMoulton.*`, history-copy ops, ABM tests.

Tasks:

1. Device-resident history and `u^n`, existing-storage copies, bounded parameter
   pack for weights/history views; no device access to a host vector of Fields.
2. Preserve predictor order cap, corrector order cap, coefficient tables,
   update denominator and stage-end source time.
3. Preserve complete history invalidation when effective h changes.
4. Avoid allocating full fields during every history shift; first preserve
   semantics with copies, optimize to rotation only in a separately tested edit.
5. Keep restart's explicit omitted-history/reset policy.

**Gate:** AB1–AB5 constant forcing/coefficient tests, manufactured
time-dependent sources with substeps, dt/substep change tests, corrector
iterations, CPU comparison and allocation invariance. Do not advertise
high-order full stiff integration: the current scheme remains first order.

### G10 — Python and user-facing capabilities

**Closed for the periodic CUDA Solver/OutputSeries surface.** See the
[G10 exit record](evidence/gpu_2026-11-18/G10_PROGRESS.md). Python gains
`cuda_available()`, `cuda_capabilities()`, `configure_cuda()`, and
`Solver(..., device="host"|"cuda", transport="staged"|"aware")`; Host remains
the default and keeps its zero-copy `field()` view. CUDA refuses live views and
uses owned `snapshot()`, staged `set_field`/`set_field_local`/`gather`, staged
model-derived output and checkpoint transfer. `comm=` accepts an mpi4py
subcommunicator, transfer exceptions are coordinated, and the surface imports
no CuPy.

**Files:** `src/python/{bindings,solver,output,module,thermalcell,boundary_pore}.*`
as each bound service becomes supported; Python tests.

Tasks:

1. Add explicit execution selection and capability queries.
2. Implement owned GPU snapshots and explicit setters/gather.
3. Preserve Host zero-copy tests unchanged.
4. Reject CUDA live views; define callable-derived output policy.
5. Preserve lifetime/atexit/embedded MPI ownership; test CUDA objects destroyed
   before finalization and exceptions during transfer.
6. Mirror a validated CLI run byte-exactly at transfer boundaries and within
   tolerance for subsequent same-configuration numerical outputs.

**Gate:** snapshot independence, setter/gather data identity, correct
`(Nz,Ny,Nx)` shape/strides, keep-alive, one-rank invalid input, output/checkpoint,
subcommunicators, explicit finalization refusals, and no implicit CuPy dependency.

### G11 — built-in homogenization and effective-properties pipeline

**Implemented after G12.** See the [G11 record](evidence/gpu_2026-11-18/G11_PROGRESS.md)
for the executed matrix. Host remains the default. The shared Field-aware
plan dispatches to Host heFFTe or `CudaFft`; the latter uses the selected
MPI transpose transport. Thermal faces use a device-packed, construction-only
Host-staged halo on the existing single-axis layouts. Thermal Green symbols
are assembled once by the common Host formulas and uploaded. Mechanics
evaluates its acoustic tensor on device using the same assembly as the Host
operator. The built-in isotropic and laminate stress kernels are device-resident.
Python `ThermalCell` accepts `device="cuda"`; mechanics Newton, MGIS and the
coupling ABI remain Host-only.

Order and affected files:

1. `core/Anderson.*`: device history/copies, local norms and Gram terms; small
   dense KKT solve stays host. Preserve global reductions, circular history and
   backward-error fallback.
2. `homogenization/thermal/{GreenOperator,ThermalCell}.*`: spectral symbols,
   face-property precompute, iterate/update/current/monitor reductions.
   Keep harmonic faces, physical spacing and k=0 mean-gradient loading.
3. `homogenization/mechanics/{GreenOperator,MechanicsCell,IsotropicLaw}.*`:
   all tensor/shear components, local-law execution capability, residual monitor
   and load pinning. Host virtual law dispatch can launch GPU kernels; a host
   constitutive callback is not device-callable.
4. `homogenization/composite/{PhaseFieldMap,LaminateLaw}.*`:
   spectral normals, lever-rule fractions, property maps, fallback counts and
   anisotropic voxel law.

Keep halo packing device-side where material precompute needs it; start with
explicit small host face staging and report it. Preserve existing refusals for
unsupported decompositions until a separately tested halo implementation exists.

**Gate:** noisy starts, anisotropic grids, laminate exactness, classical-operator
negative controls, contrast 1e4, effective-tensor symmetry, shear-factor tests,
global loading, fixed-iteration rank comparisons, Anderson allocation gates,
normal-field comparisons and M6 error-reduction anchors.
Iteration counts may differ from reduction rounding; acceptance uses independently
checked true residuals and physical results, not forced identical iteration logs.

MGIS laws explicitly reject Cuda execution. No hidden per-iteration full-voxel
GPU→CPU→MGIS→GPU bridge is included or presented as accelerated mechanics.

### G12 — separate mixed-boundary heat/pore CUDA workstream

Implemented for opt-in `JointTest6`. The executed checks, timing and remaining
hardware/application scope are in the [G12 evidence](evidence/gpu_2026-11-18/G12_PROGRESS.md).

This is required for GPU acceleration of the recent boundary-pore application.
It is not an automatic consequence of G8's periodic `PoreMigration` port.
Keep current Host implementation available throughout.

**G12a: storage and stencil primitives**

- Add device vector storage/actions alongside the existing host
  `KrylovVector` API; do not replace the public typedef globally.
- Port `BoundaryConduction` coefficient application, face rules, boundary
  contributions, finite checks, norms and PCG vector operations.
- Device pack/unpack for physical halo rows; initially stage only faces.
- Preserve homogeneous operator vs inhomogeneous RHS separation.
- Check corner/edge ownership, empty local portions where supported, physical
  boundaries, anisotropic spacing and rank-dependent rows.

**G12b: reference inverse / real transforms**

- Start with a device diagonal/Jacobi preconditioner to validate operator
  correctness, explicitly named as a different solver policy. Do not use it to
  claim a port of the existing spectral preconditioner or an equal-cost comparison.
- Port `RealLineTransform`/`DistributedRealTransform` only after qualifying the
  exact DCT-II/DST-II forward and paired inverse conventions, strided batching,
  real eigenvalues and distributed transposes.
- Installed heFFTe headers actually advertise `cufft_cos`, `cufft_sin` and
  `cufft_cos1` tags. Thus the historical blanket statement “heFFTe has no r2r”
  must **not** decide this design. Spike actual basis/scale/layout parity before
  choosing those executors or a custom cuFFT even/odd extension.
- If custom extensions are needed, derive their mode phases and normalization
  against current FFTW basis matrices; test each basis/size independently.
- No full-slab transfer per PCG preconditioner application in the final path.

**G12c: FGMRES**

- Add device Arnoldi/preconditioned bases, residual/image buffers, AXPY and
  local dot/reduction kernels.
- Keep O(restart²) Hessenberg/rotation/backsolve data on host initially.
- Preserve two-pass MGS and separately selectable CGS2 policies, packed global
  reductions, right-preconditioning and **true residual acceptance**.
- No silent policy change from MGS to CGS2 for speed.
- Reuse workspace and preserve breakdown/cap/nonfinite diagnostics.

**G12d: joint pore operator and nonlinear driver**

- Port `JointPoreOperator` cached coefficients, physical halos, residual,
  generated four-block Jacobian actions and inexact Schur preconditioner.
- Inspect `tools/codegen_pore_test6.py` and `tools/pore_test6_laws.json`:
  device emission must remain linked to these laws, not a hand-transcribed
  GPU Jacobian.
- Port `BoundaryPoreJointStep` acceptance, line-search trials, history/stage
  handling and commit/rollback. Keep decisions on host using reduced scalars;
  keep all trial fields on device.
- Preserve original default solver policies, boundary forcing and latest
  evaluation-state distinctions. Port W05 potential/Jacobian/history and W06/W07
  initialization/contour diagnostics rather than treating them as obsolete.
- Only accepted iterates/time/history are committed. A rejected nonlinear trial
  is not a reason to copy or mutate accepted state.

**Gate:** existing `bc.*` tests, independent tiny dense matrix/Jacobian tests,
finite-difference directional derivatives, boundary-face derivatives, potential
evaluation-state checks, BDF/history/stage identities, conservation/balance,
partition-invariant residuals, physical loading and contour metrics.
First one step on a tiny grid, then a fixed short trajectory, then the established
application window at identical input/policies and tolerances. Re-measure the
hot path before optimizing nested Schur/halo/reduction costs.

### G13 — qualification, performance and release

**Single-GPU qualification closed (2026-12-14 on `build-gpu/`, Quadro GV100, refreshed post-Phase-4 / Track B):**
see [G13 qualification](evidence/gpu_2026-12-14/G13_QUALIFICATION.md) and
[RESULTS.json](evidence/gpu_2026-12-14/RESULTS.json) for the full `build-gpu/`
CTest run (`410/410`), Compute Sanitizer matrix (`100/100`), residency/memory
measurements, and paired benchmarks. Remaining deferred and out-of-scope items
(HIP/SYCL hardware qualification, separate-device/multi-GPU scaling, MGIS on GPU,
`>=1024`-rank weak scaling, and re-running a CPU-only dependency Spack tree with
Python ON beyond the `bc7ea7c` host-only run) are explicitly listed in
`RESULTS.json`.

1. Re-run the complete Host suite on a CPU-only dependency tree and the
   Host-selected path in the CUDA-enabled tree.
2. Run every supported CUDA family gate and its refusal tests.
3. Run CPU/GPU transfer and checkpoint interoperability checks.
4. Run Compute Sanitizer small cases; record unsupported tooling rather than
   turning a skipped checker into a pass.
5. Produce the performance/resource report in §6.
6. Update build help, examples, docs index, M7 status, source-level API docs and
   support matrix. State deferred model/service/hardware coverage.
7. Keep `ALOUETTE_WITH_GPU=OFF`. Do not change numerical defaults during release.

## 5. Validation specification

### 5.1 Numerical comparisons and initial thresholds

Pre-register fixtures and thresholds before collecting GPU outcomes.
Proposed initial thresholds (not measured results):

| Quantity | Proposed acceptance | Reference |
|---|---|---|
| Real host↔device transfers | Exact stored FP64 values | Deterministic array with coordinate-coded entries |
| FFT roundtrip | Relative L2 < `1e-13` on small well-conditioned fixtures | Original input |
| Forward coefficients / spectral derivatives | Max scaled error < `1e-12` | Explicit modes / tiny independent DFT |
| CPU/GPU fixed short O(1) trajectory | Max scaled field error < `1e-10` | Same-commit Host run + analytic gates |
| Conservative mean on small nondimensional cases | Absolute drift ≤ `1e-12` over registered horizon | Initial discrete mean, with global reductions |
| Variable-flux zero mode | Exactly zero assembled divergence coefficient | Structural k=0 pin |
| File-state CPU↔GPU transfer | Exact stored values | Reader staging contents before continuation |
| Lyapunov/physical observable comparison | Scaled discrepancy ≤ `1e-10` on short controlled fixtures | Same functional/normalization |
| Iterative solver | Existing true-residual/balance criterion | Independently recomputed residual |
| CPU byte anchors | Existing contracts unchanged on same toolchain | Current pinned references |

Define scaled error explicitly, e.g.
`max_i |u_gpu-u_cpu| / max(1, max_i |u_cpu|)` for O(1) fixtures.
For SI multi-field models choose a **per-field physical scale and absolute floor**
before measuring; the `max(1,...)` rule would make a tiny SI field comparison
vacuous. Record raw max/L2 errors as well as normalized results.

These bounds are starting requirements, not grounds to hide discrepancies:
investigate failures; amend only with a documented independent error analysis.
Long chaotic coarsening uses conserved quantities and pre-registered statistics,
not forced late-time pointwise identity.

Device reductions change accumulation order. Retain CPU serial sums on CPU;
do not globally switch them to parallel reductions just to share code.
Do not claim CPU/GPU or cross-rank GPU bitwise trajectory identity.
Energy-decay checks use a pre-registered roundoff allowance consistent with the
existing test's functional and discretization; no per-failure epsilon inflation.

### 5.2 Required negative controls

- Device kernel output compared to a callable that intentionally differs.
- Wrong slab offset; swapped asymmetric axes; real extent used for r2c spectrum.
- Nyquist double weighting and wrong inverse normalization.
- Input clobber and stale host/device copy state.
- Host callback/device pointer misuse refused before dereference.
- One-rank invalid state before a collective; timeout verifies no hang.
- Unsupported model/law/execution combination; state remains unchanged.
- Expired snapshot/access ownership; no pending work after resource destruction.
- Invalid restart shape/model/physics/integration metadata; no partial commit.
- In the mixed-BC lane: wrong boundary basis/eigenvalue, missing face derivative,
  wrong evaluation state/history, false Krylov residual convergence.

A passing demonstration without these failure teeth is not a closure gate.

### 5.3 Test scheduling and evidence

Suggested names: `gpu.configure_contract`, `gpu.field_coherence`,
`gpu.complex_contract`, `gpu.fft_{r2c,c2c}_{2d,3d}`,
`gpu.codegen_kernel`, `gpu.step_assembly`, `gpu.{ch,ac}`,
`gpu.io_restart`, `gpu.rank_*`, `gpu.collective_refusal`,
`gpu.gp`, `gpu.varmob`, `gpu.thermal`, `gpu.fission_gas`,
`gpu.pore_periodic`, `gpu.abm`, `gpu.python`, `gpu.m4`, `gpu.m5_builtin`,
`gpu.m6`, `gpu.bc_{heat,krylov,pore}`.
These are proposed names, not existing entries.

Use labels `gpu`, family labels, and `mpi` on every MPI test. Serialize access
to this single physical GPU through a CTest resource lock/resource specification;
do not let the default CPU-parallel test runner launch dozens of CUDA jobs.
MPI one-GPU tests reserve the same GPU as one job. Keep OMP threads controlled.

Separate “not built,” “no device,” “unsupported case,” “not run,” and “passed.”
In a hardware-required GPU job, missing hardware is a failure of that job's
preflight; in an optional CPU job it is an explicit skip, never a success.

Archive under `docs/evidence/gpu_<date>/`:

- baseline/source/configuration/package manifest;
- commands and full logs with exit codes (`pipefail` when piping output);
- machine/device/transport records;
- comparison results with fixture hashes and reference provenance;
- sanitizer results;
- performance samples and profiler transfer summaries;
- `RESULTS.json` listing every gate and deferred item with reason.

No predicted suite counts are recorded as executed totals.

## 6. Performance and memory acceptance

### 6.1 First prove residency

For a warmed, output-free single-rank periodic step:

- zero full-field H2D/D2H copies;
- no Field/device-workspace allocation after initialization/warm-up;
- transforms use cuFFT on the selected device;
- initialization and output transfers occur only at explicit boundaries;
- small scalar error/status/diagnostic copies are identified and counted.

For distributed transforms, report the heFFTe transport's staging separately.
For mixed-BC solvers, face staging is O(boundary), not O(local volume), and is
distinguished from scalar reductions and any preconditioner staging.
Profiler traces must confirm the counters; counters in our wrappers cannot see
all upstream-library allocations/copies.

### 6.2 Storage estimates

For periodic stabilized stepping define:

- `R`: local real cell count;
- `C`: local spectral mode count;
- `nf`: number of fields;
- `d`: physical dimension;
- `D`: 1 if gradients are requested, else 0.

Current solver-owned storage before lazy diagnostics/model buffers is:

`8 R [4 nf + D nf(d+1) + N_flux_slabs] + 16 C [4 nf + 2]` bytes,

where `N_flux_slabs` is zero if no field has flux, otherwise the current full
`nf*d` allocation. Do not replace it by “number of opting fields times d” unless
the implementation is deliberately changed. ABM adds its actual history and
saved-state arrays. Lyapunov adds one real and one spectral scratch when used.

Add separately:

- CUDA FFT staging/workspace and any complex conversion buffers;
- device wavenumber/symbol/status packs;
- host mirrors only for fields actually staged;
- cuFFT plans/internal workspace, MPI staging and allocator/runtime overhead;
- model-specific storage and output/checkpoint transaction candidates.

For device FGMRES, vector payload alone is approximately
`8*n_local*(2*m + 4)` bytes for current `m+1` Arnoldi bases, `m`
preconditioned bases and three work vectors, **before** solution/RHS, joint
operator caches, line-search copies and reference-transform workspace.
Check actual implementation rather than treating this estimate as peak memory.

Measure process GPU memory before runtime, after runtime, after solver
construction, after warm-up and at snapshot/restart peak. Reserve headroom on the
32 GiB display-attached GV100; do not choose a benchmark that nearly fills it.
Coordinate allocation failure before later MPI work.

### 6.3 Timing protocol

Benchmark separate:

1. model kernels and spectral kernels;
2. transforms;
3. complete output-free step/solve;
4. diagnostics/output/checkpoint;
5. end-to-end application window.

Fixtures: small latency case `64²`; crossover sweep `128²–1024²`; 3D
`64³,128³`, larger only after memory preflight. Then representative multi-field
and boundary-pore cases once supported. These are candidates, not required
allocations regardless of memory.

Warm plans/JIT/allocators first. Fence the measured stream before/after timing;
for MPI report maximum rank elapsed time over the same completed work.
Use paired alternating Host/GPU runs, at least five measured repetitions,
median and spread, same IC/dt/final time/filter/solver policy/output cadence.
Report CPU one-thread and a stated reasonable multi-thread configuration;
do not manufacture speedup by oversubscribing or starving the CPU baseline.

Record compiler flags, CPU affinity, OMP count, GPU clocks/temperature/power,
display/other-process contention, build type, FP64 precision and math policy.
Do not enable `--use_fast_math` or change timestep/preconditioner to win a timing.

Report speedup even if <1. A suggested **performance objective**, not a physics
pass criterion, is ≥1.5× for a sufficiently large FFT-dominated periodic case
against the stated CPU baseline. Freeze the actual representative case before
optimization. If not met, profile first; no correctness gate is weakened.
No promised speedup or implementation duration is justified by current evidence.

## 7. Build and implementation workflow

Commands already available (the option alone does not mean the solver is ported):

```bash
./configureAlouette.sh build
./configureAlouette.sh build-gpu --gpu --no-python
```

After G0 corrects script behaviour, retain that simple interface. Build/run in
the same selected environment; an executed configure script does not export
activation into the parent shell:

```bash
source envAlouette.sh build
cmake --build build -j8
cmake --build build --target run-ctest
```

For a GPU tree, use a fresh shell/environment and its own build directory:

```bash
source envAlouette.sh build-gpu
cmake --build build-gpu -j8
OMP_NUM_THREADS=1 ctest --test-dir build-gpu -L gpu --output-on-failure
```

The last command is meaningful **only after GPU tests are registered**.
Check `ctest -N -L gpu`; an empty test selection is not a pass.
Stage-specific targets/tests come from the implementation, not this proposal.

Use one environment per shell. For CPU-only dependency validation, create a
separate Spack directory env/view with Kokkos/OpenMPI/heFFTe CUDA disabled and
activate it without stacking this view. Do not add two Kokkos variants into one
flat view or force an existing build directory to use a new compiler.

For each implementation commit:

1. Re-read the stage's source files after any upstream pull.
2. Make the smallest storage/kernel change that exercises one gate.
3. Configure explicitly after CMake edits.
4. Run new stage tests and the touched Host families.
5. Inspect full exit codes/logs; do not use `... | tail` without `pipefail`.
6. Check generated baselines and Doxygen/header rules.
7. Record unsupported surface and next concrete step.
8. Do not push without user authorization.

## 8. Risks and hard stop conditions

| Risk | Prevention / stop condition |
|---|---|
| Host-only execution with a GPU label | Actual execution/FFT reporting + profiler proof; stop on hidden fallback |
| CPU path now requires a physical GPU | Separate CPU-only env test; qualify CUDA-enabled-runtime limitations |
| Host mirrors hide O(N) transfers every kernel | Scoped staging and transfer counters; residency gate |
| Device launch of host callback/vector/`this` | Typed device functors/POD packs, compiler/sanitizer checks |
| Complex/layout undefined behaviour | G1/G2 representation qualification before spectral port |
| Incorrect async ordering or early destruction | Single-stream first, explicit completion/lifetimes, sanitizer tests |
| One rank throws while peers communicate | Collective preflight/status checks and timeout negative controls |
| GPU reduction changes solver decisions | Existing true residual criteria; preserve Host order; compare physically |
| Physics drift while optimizing | Same expressions/scheme/filter, intermediate assembly comparisons |
| SI comparison with meaningless absolute floor | Per-field pre-registered physical scales |
| CUDA-aware build mistaken for working transport | Actual device exchanges; explicit staged policy |
| Periodic success mistaken for boundary-pore success | Separate G12 suite/release/support row |
| Full mirrors/workspace exhaust 32 GiB | Lazy mirrors, source accounting + measured peak, collective allocation preflight |
| MGIS borrowed pointers point at device storage | Host-only capability refusal; no implicit bridge |
| Frozen coupling bytes/ABI move | Host defaults, untouched C header, coupling tests |
| Port and upstream numerical changes mix | Pin/rebase baseline, separate numerical edits from GPU commits |

## 9. Immediate next action and definition of done

**Next concrete implementation task is G0, not a global `Field` allocation flip.**
Replace the partial smoke with a clean scoped test, establish full Host results,
and harden execution/configuration selection. Then G1 can introduce explicit
residency without breaking unported services.

### 9.1 Suggested first implementation commits

These are commit-sized slices, not authorization to implement them in this
documentation task:

| Order | Deliverable | Required evidence before proceeding |
|---|---|---|
| 1 | Clean runtime/kernel smoke and frozen Host baseline artifacts | Zero-exit smoke, scoped destruction, exact suite results |
| 2 | Target-scoped GPU capability/configuration module and configure-script fixes | Four configure combinations, actual launcher commands, defaults/refusals |
| 3 | Backend-free execution selection and Host-only capability defaults | Existing constructor/coupling callers unchanged; unsupported CUDA refusal |
| 4 | Explicit Host Field storage independent of Kokkos defaults | Full touched Host regressions, asymmetric layout and copy tests |
| 5 | CUDA Field allocation, guarded access and existing-storage copies | G1 field/coherence tests; no unported default allocations moved |
| 6 | Complex/heFFTe minimal representation spike | Actual independent forward coefficients and clean lifecycle |
| 7 | CUDA r2c/c2c backend and workspace | G2 serial transform matrix, inputs preserved, allocation counters |
| 8 | Generated CH device companion and direct kernel comparisons | G3 references, CPU codegen baseline unchanged |

Only then wire the first full CH step. AC follows to exercise nonconserved
updates and multiple fields before claiming the periodic slice. Reserve
independent review checkpoints after the memory/complex design (G1/G2), the
first assembled step (G4), and before any release claim (G6/G13).

### 9.2 Service completion checklist

Minimum completion checklist for any supported service:

- [ ] Explicit execution selected, CPU default unchanged.
- [ ] All storage and pointer consumers classified.
- [ ] Real device kernels and appropriate GPU transforms exercised.
- [ ] No implicit full-state fallback/copies during the accepted hot path.
- [ ] Analytic, CPU comparison and kernel-vs-callable tests pass.
- [ ] 2D before 3D, serial before distributed.
- [ ] Collective failures and asynchronous completion/lifetimes checked.
- [ ] Output/restart/diagnostics work at explicit host boundaries.
- [ ] Unsupported requests refuse clearly before mutation.
- [ ] Host regressions, byte-contract qualifications and C ABI preserved.
- [ ] Timing, memory and transfer evidence archived, including negative results.
- [ ] Support statement names the actual validated model/service/hardware scope.

This is deliberately a sequence of independently reviewable closures. A successful
configure, a compiled CUDA object, or a correct reduction printout cannot replace
any of those closures.
