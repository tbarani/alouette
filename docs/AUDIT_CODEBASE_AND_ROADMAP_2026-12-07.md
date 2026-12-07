# Critical Codebase Audit and Remediation Roadmap

**Date:** 2026-12-07

**Source identity:** `HEAD` `1d78659` on `main`

## Executive Verdict

**What you actually did right:** Your scientific verification discipline is unusually strong for a research solver—independent analytical anchors, negative controls, dense FV oracles, real VTK reader checks, transactional restart discipline, and honest written post-mortems of past mistakes. Protect that culture.

**The brutal reality:** Underneath that discipline, `alouette` is turning into a fragile, unpackageable, single-workstation monolith with **live silent-data-corruption bugs**, **fake Kokkos/GPU portability**, **two incompatible solver engines duct-taped into one repo**, **zero CI**, **a 40+ minute test suite that runs several heavy tests 2–3×**, and **19 GB of workspace/git clutter**. Rapid feature accretion (non-periodic BCs, `JointTest6`, SLOTH ABI v2, r2c, physics identity) outran architectural refactoring, and several of your newest features already ship concrete bugs that your 309-test suite completely missed.

---

## 1. Live Critical Bugs (Fix Immediately)

These are confirmed in the current tree (`1d78659`), not theoretical concerns:

### Silent Data Corruption & Wrong Mathematics

1. **3D `.pvti` y-halo exchange silently corrupts every `k >= 1` plane** — [`src/io/pvti.cxx:298-313`](../src/io/pvti.cxx#L298-L313)
   - `Field` stores `(i, j, k)` with `i` fastest (`i + nx*(j + ny*k)`). On the y-face exchange, line 299 sends `ext[a].data()` as `nx * ext_nz` contiguous `MPI_DOUBLE`s—which is `(i, j=0..ext_nz-1, k=0)`, **not** the strided `j == 0` plane `(i, 0, k=0..ext_nz-1)`. Lines 306–311 then unpack it into `ext[a].host(i, ny, k)`. Every multi-axis or y-split 3D `.pvti` output corrupts its shared y-overlap layer. [`tests/test_m2_pvti_multiaxis.cxx:121-189`](../tests/test_m2_pvti_multiaxis.cxx#L121-L189) missed it because it only verifies VTK opens the XML, never checking shared-layer values.
2. **Python `alouette.Solver(..., fft="c2c")` silently runs R2C** — [`src/python/bindings.h:213-229`](../src/python/bindings.h#L213-L229)
   - `kind` is initialized to `FftKind::R2C`, then `if (fft == "r2c") ... else if (fft != "c2c") throw ...`. There is **no `else if (fft == "c2c") kind = FftKind::C2C;` branch**. Zero Python tests pass `fft="c2c"`, so this shipped undetected.
3. **Stale/corrupted Jacobian after `residual()` in `JointPoreOperator`** — [`src/time/JointPoreOperator.cxx:474-481`](../src/time/JointPoreOperator.cxx#L474-L481) & [`src/time/JointPoreOperator.cxx:574-606`](../src/time/JointPoreOperator.cxx#L574-L606)
   - `linearize(u)` writes `a.s_dv` and caches its halos in `a.cached_dv_padded` (aliasing `&a.s_dv`), setting `cached_dv_valid = true`. `residual(u_trial, ...)` overwrites `a.s_dv` and sets `cached_dv_valid = false`. `jacobian()` **never reads `cached_dv_valid`** (it is write-only dead state), so any `linearize -> residual -> jacobian` sequence silently mixes `u_trial`'s interior with `u`'s stale halos. Also, `precondition()` ([`src/time/JointPoreOperator.cxx:608-628`](../src/time/JointPoreOperator.cxx#L608-L628)) omits the `if (!a.linearized)` check and divides by zero if called early.
4. **Thermal `Classical` Green operator uses the wrong denominator** — [`src/homogenization/thermal/GreenOperator.cxx:133-175`](../src/homogenization/thermal/GreenOperator.cxx#L133-L175)
   - The `Classical` branch divides continuous `q[ii] * q[jj]` by the **discrete Willot Laplacian** `ksq = sum 4 sin²(π n/N)/h²` instead of `|q|²`. At Nyquist this is off by `π²/4 ≈ 2.467×`, so your "classical Moulinec–Suquet" negative control isn't even a projector.
5. **Grand-potential codegen silently drops phases 3+ and skips coefficient validation** — [`tools/codegen_free_energy.py:238`](../tools/codegen_free_energy.py#L238), [`L392-L395`](../tools/codegen_free_energy.py#L392-L395), [`L598`](../tools/codegen_free_energy.py#L598), [`L1723-L1788`](../tools/codegen_free_energy.py#L1723-L1788)
   - Admits `len(phases) >= 2` but silently slices `phase_names[0], phase_names[1]` and hardcodes `n_phases() -> 2`. Never calls `validate_coefficients()` on the GP path (negative/NaN `kappa`, `L_mob`, constant `mobility`, or `S` compile cleanly).
6. **Clamped vs. unclamped inconsistency in `test6` generated laws** — [`tools/pore_test6_laws.json:9`](../tools/pore_test6_laws.json#L9) & [`tools/codegen_pore_test6.py:64-87`](../tools/codegen_pore_test6.py#L64-L87)
   - `C`, `m`, and `theta` evaluate clamped `h(clamp(f, 0, 1))`, whereas `rho`, `phase`, and `history` symbolically expand and differentiate **unclamped** `h(f)`.
7. **`PoreMigration::physics_definition()` lies about potential-primary runs** — [`src/models/PoreMigration.cxx:1331-1349`](../src/models/PoreMigration.cxx#L1331-L1349)
   - Even when `evolve_potential == true`, it emits `"fields": ["phi", "T", "rho"]` (field 2 is `psi`), `"formulation": "pore_rho_..."`, and omits `"evolve_potential"`—breaking your physics-identity contract.
8. **Offline batch silently discards `sample.temperature`** — [`src/offline/batch.cxx:214-215`](../src/offline/batch.cxx#L214-L215), [`L382`](../src/offline/batch.cxx#L382), [`L901`](../src/offline/batch.cxx#L901)
   - Parses `sample.temperature` and documents that non-zero temperatures are passed to the ABI to be refused, then hardcodes `state.temperature = 0.0;` at line 901.
9. **MGIS silently corrupts non-small-strain behaviours & ignores output NaNs** — [`src/materials/MgisLaw.cxx:398-435`](../src/materials/MgisLaw.cxx#L398-L435), [`L527-L637`](../src/materials/MgisLaw.cxx#L527-L637)
   - Never checks `behaviour_.btype` or `symmetry` (a finite-strain 9-component behaviour silently writes 6 entries into a 9-stride buffer and reads 6×6 out of a 9×9 tangent), never verifies all required `behaviour.mps` were provided, and never checks `sigma`/`tangent` outputs for NaN/Inf.

### MPI Deadlocks, Undefined Behavior, Crashes & OOM Bombs

10. **1-ULP floating-point crash + MPI deadlock in `PhaseFieldMap::compute()`** — [`src/homogenization/composite/PhaseFieldMap.cxx:344-400`](../src/homogenization/composite/PhaseFieldMap.cxx#L344-L400)
    - For `[-1, 1]`, `phi = nextafter(1.0, 0.0)` passes `value < c2_`, rounds `(value - c1_) / 2.0` to `1.0`, throws **rank-locally** at line 361, and strands all peers inside the two unconditional `MPI_Allreduce` calls at lines 399–400.
11. **Uncaught C++ exceptions escaping `extern "C"` (instant UB / `std::terminate`)** — [`src/coupling/alouette_micro.cxx:913`](../src/coupling/alouette_micro.cxx#L913), [`L941-L977`](../src/coupling/alouette_micro.cxx#L941-L977), [`L1005-L1200`](../src/coupling/alouette_micro.cxx#L1005-L1200), [`L1489-L1497`](../src/coupling/alouette_micro.cxx#L1489-L1497), [`L1750`](../src/coupling/alouette_micro.cxx#L1750)
    - `alouette_micro_set_macro_state` has **zero `try/catch`**; `create`, `finalize`, `set_microstructure`, `field`, and `destroy` all allocate/throw outside `try`. Additionally, 11 functions overwrite a terminal handle's root-cause `last_error` because `handle->terminal` is checked *after* argument/kind validation.
12. **Dangling-reference UAF traps**
    - [`include/alouette/homogenization/mechanics/MechanicsCell.h:74-81`](../include/alouette/homogenization/mechanics/MechanicsCell.h#L74-L81) + [`include/alouette/homogenization/mechanics/IsotropicLaw.h:80-81`](../include/alouette/homogenization/mechanics/IsotropicLaw.h#L80-L81): `MechanicsCell` stores `const Field<double>&` references to caller `lambda`/`mu` fields (unlike `ThermalCell`, which copies) without documenting the lifetime requirement.
    - [`src/io/Output.cxx:255-257`](../src/io/Output.cxx#L255-L257): `OutputSeries::add_derived(name, model, u)` captures `const ConstFields& u` **by reference**—passing a temporary `ConstFields{...}` is immediate UAF on `write()`.
13. **Uncoordinated rank-local failures before MPI/HDF5 collectives (deadlocks)**
    - [`src/io/Checkpoint.cxx:505-L559`](../src/io/Checkpoint.cxx#L505-L559), [`L638-L805`](../src/io/Checkpoint.cxx#L638-L805): If one rank throws on an HDF5 error, `~H5Id()` executes collective `H5Fclose`/`H5Oclose` while peers are in `H5Dwrite`/`H5Dread`.
    - [`src/io/pvti.cxx:328-367`](../src/io/pvti.cxx#L328-L367), [`src/io/Output.cxx:134-136`](../src/io/Output.cxx#L134-L136), [`src/cli/main.cxx:375-380`](../src/cli/main.cxx#L375-L380), [`src/core/Anderson.cxx:301-311`](../src/core/Anderson.cxx#L301-L311), [`src/thermal/BoundaryConduction.cxx:587-592`](../src/thermal/BoundaryConduction.cxx#L587-L592), [`src/python/solver.cxx:220-265`](../src/python/solver.cxx#L220-L265): rank-local throws before collective barriers/reductions.
    - [`src/time/BoundaryPoreSolver.cxx:86-126`](../src/time/BoundaryPoreSolver.cxx#L86-L126): `step_.potential_theta` is omitted from rank agreement; `MPI_Allreduce(MIN/MAX)` runs *before* `std::isfinite`, turning NaN into a misleading "controls differ across ranks" error.
14. **60-byte OOM decompression/header bombs**
    - [`src/io/png.cxx:211`](../src/io/png.cxx#L211), [`L486-L496`](../src/io/png.cxx#L486-L496), [`L599-L608`](../src/io/png.cxx#L599-L608): No pixel/memory cap—a crafted IHDR with `width=2^31-1, height=2^31-1` allocates multi-TB `std::vector` before zlib touches a byte.
    - [`src/offline/batch.cxx:316-368`](../src/offline/batch.cxx#L316-L368): `n_steps`, `n_material_points`, `n_qp` up to `10^9` trigger `resize()` up to `10^18` elements on a 10-line header.
15. **Broken `boundary_pore_run --help`, broken `BuildStamp.cmake.in`, and clean-build race**
    - [`src/cli/main.cxx:249-255`](../src/cli/main.cxx#L249-L255): `alouette boundary_pore_run --help` prints **`phase_field_run`'s** usage.
    - [`cmake/BuildStamp.cmake.in:16-23`](../cmake/BuildStamp.cmake.in#L16-L23): `STREQUAL "ON"` falsely records `mgis=false`/`python=false` if configured with `1`/`TRUE`/`YES`.
    - [`src/CMakeLists.txt:163-172`](../src/CMakeLists.txt#L163-L172) + [`tools/codegen_pore_test6.py:88`](../tools/codegen_pore_test6.py#L88): Omits `make_directory .../generated`, racing on clean parallel builds (`-j8`).
16. **Pointer-comparison UB, moved-from null derefs, and NaN bypasses**
    - [`src/fft/RealTransform.cxx:267`](../src/fft/RealTransform.cxx#L267): raw `<` between unrelated pointers (UB).
    - [`src/core/Field.cxx:190-278`](../src/core/Field.cxx#L190-L278) & [`src/fft/RealTransform.cxx:250-272`](../src/fft/RealTransform.cxx#L250-L272): null-deref on moved-from objects.
    - [`src/homogenization/mechanics/MechanicsCell.cxx:256`](../src/homogenization/mechanics/MechanicsCell.cxx#L256) (`spread > kNewtonTangentSpread` passes `NaN`; absolute `1e-12` also breaks on SI `E ~ 2e11 Pa`), [`src/core/Anderson.cxx:329`](../src/core/Anderson.cxx#L329) (`NaN >= last` bypasses stagnation check), [`src/models/ThermalPhaseField.cxx:23-42`](../src/models/ThermalPhaseField.cxx#L23-L42) (zero `isfinite` checks).

---

## 2. Deep Architectural & Engineering Critique

### A. Kokkos Portability Is Pure Theater
Only **3 files** in the entire 36k-LOC codebase mention `Kokkos::` ([`src/core/Field.cxx`](../src/core/Field.cxx), [`src/core/Runtime.cxx`](../src/core/Runtime.cxx), [`src/io/RunManifest.cxx`](../src/io/RunManifest.cxx)):
- **Factually false layout assumption in [`src/core/Field.cxx:91-133`](../src/core/Field.cxx#L91-L133):** `Kokkos::View<double***>` defaults to **`LayoutRight`** on OpenMP/Serial host builds, *not* `LayoutLeft` as claimed at line 126. It only accidentally works because you strip `v->data()` immediately and index it manually—turning `Kokkos::View` into an over-engineered `malloc` (wrapped in `std::make_shared` + `std::shared_ptr<void>` + `std::unique_ptr<FieldImpl>`). On a GPU backend with padded strides, manual flat indexing will corrupt memory.
- **Fake sync & host-only copy:** [`src/core/Field.cxx:190-191`](../src/core/Field.cxx#L190-L191) copies via `std::copy_n` (instant GPU segfault), and `sync_host()`/`sync_device()` ([`L257-L260`](../src/core/Field.cxx#L257-L260)) are empty `{}`.
- **Host-only dispatch & out-of-line voxel tax:** [`src/core/Runtime.cxx:19-28`](../src/core/Runtime.cxx#L19-L28) hardcodes `DefaultHostExecutionSpace` + C function-pointer dispatch (`void(*)(int,int,int,void*)`), while every inner loop calls out-of-line `Field::host(i,j,k)` (your own comment in [`src/models/FissionGas.cxx:378-380`](../src/models/FissionGas.cxx#L378-L380) admits this ate **30%** of the flux path).
- **Zero `Kokkos::parallel_reduce`:** `Anderson`, `CellSupport`, `StabilizedSemiImplicit::lyapunov`, `FlexibleGmres`, `BoundaryConduction`, `BoundaryPoreSolver`, `LaminateLaw`, `MgisLaw`, and `mechanics::GreenOperator` all run **single-threaded host loops**. Meanwhile [`src/time/JointPoreOperator.cxx:302`](../src/time/JointPoreOperator.cxx#L302) bypasses Kokkos entirely with 5 raw `#pragma omp parallel for` directives on `std::vector<double>`.
- **Device-hostile kernels:** `try/catch` + `std::atomic` inside `Runtime::for_each_3d` ([`src/models/FissionGas.cxx:59-68`](../src/models/FissionGas.cxx#L59-L68), [`src/models/PoreMigration.cxx:57-66`](../src/models/PoreMigration.cxx#L57-L66)); CPU-only heFFTe tags ([`include/alouette/fft/HeffteBackend.h:33-37`](../include/alouette/fft/HeffteBackend.h#L33-L37)); direct CPU `fftw3.h` in `RealTransform`.

### B. Two Incompatible Solver Engines Duct-Taped Together
The non-periodic boundary-pore stack (`BoundaryGrid`, `RealTransform`, `DistributedRealTransform`, `BoundaryConduction`, `BoundaryPoreSolver`, `JointPoreOperator`, `FlexibleGmres`) shares almost nothing with the periodic core:
- Different namespace conventions (`alouette::` vs `alouette::{core,fft,thermal,time}::`), 2D-only 1D-slab grid (`np <= min(nx, ny)`), `std::vector<double>` (`KrylovVector`) instead of `Field<double>`, hardcoded `const PoreMigration&` instead of `Model`, and incompatible checkpoint/manifest/workload plumbing.
- **Massive copy-paste duplication:**
  - **4×** 2D FV diffusion stencil ([`src/thermal/BoundaryConduction.cxx:247-379`](../src/thermal/BoundaryConduction.cxx#L247-L379), [`src/time/BoundaryPoreSolver.cxx:299-354`](../src/time/BoundaryPoreSolver.cxx#L299-L354), [`src/time/JointPoreOperator.cxx:260-442`](../src/time/JointPoreOperator.cxx#L260-L442))
  - **3×** PCG solver, **3×** `MPI_Sendrecv` halo exchange, **4×** global inner products, **3×** dense Gauss–Jordan solver (in `homogenization/`), **2×** `guarded_cells`, **2×** Willot trig utilities.
- **God classes everywhere:**
  - [`include/alouette/models/PoreMigration.h`](../include/alouette/models/PoreMigration.h) (1,175 LOC) + [`src/models/PoreMigration.cxx`](../src/models/PoreMigration.cxx) (1,359 LOC) jams 4 formulations behind boolean flags, dynamically mutates `n_conserved()`/`name()`, requires two out-of-band setters (`set_mpi_comm`, `set_geometry`), and makes `derived_field()` conditionally collective.
  - [`include/alouette/time/BoundaryPoreSolver.h`](../include/alouette/time/BoundaryPoreSolver.h) mixes two unrelated schemes (`LaggedV1` vs `JointTest6`) with 12 scheme-exclusive parameter fields, dead rejected `SchurPreconditioner::Spectral` code, and cramming style (`BoundaryPoreJointStep.cxx`/`JointPoreOperator.cxx` have zero spacing around operators—classic symptom of no `.clang-format`).
  - [`include/alouette/time/StabilizedSemiImplicit.h`](../include/alouette/time/StabilizedSemiImplicit.h) bundles time integration, HDF5 checkpointing, workload accounting, and JSON manifests (with member functions defined in [`src/io/RunManifest.cxx`](../src/io/RunManifest.cxx)!).
  - [`src/coupling/alouette_micro.cxx`](../src/coupling/alouette_micro.cxx) is 1,757 LOC with non-atomic global state, no `struct_size`/version field in its C structs, and an ABI-v2 FFT-kind split (phase-field pinned to `C2C`, thermal/map silently flipped to `R2C`).

### C. Self-Inflicted Performance & Scalability Pathologies
1. **Hidden `MPI_Allreduce` storms inside inner Krylov loops:**
   - [`src/thermal/BoundaryConduction.cxx:251-255`](../src/thermal/BoundaryConduction.cxx#L251-L255) + [`src/fft/DistributedRealTransform.cxx:318-335`](../src/fft/DistributedRealTransform.cxx#L318-L335) execute **4 useless `MPI_Allreduce` calls per PCG iteration** (null/alias checks on internal buffers!) on top of the 2 real dot products.
   - [`src/time/JointPoreOperator.cxx:584-663`](../src/time/JointPoreOperator.cxx#L584-L663) executes **4 extra `MPI_Allreduce`s per FGMRES iteration** (entry + exit finiteness checks on `jacobian` and `precondition`). At hundreds of nodes, latency will crush scaling.
2. **Per-step allocations and FFTW plan thrashing:**
   - [`src/time/BoundaryPoreSolver.cxx:388-524`](../src/time/BoundaryPoreSolver.cxx#L388-L524) (`LaggedV1`) creates and destroys **3 `DistributedRealTransform`s = 12 FFTW plans on every timestep**.
   - [`src/time/BoundaryPoreJointStep.cxx:62-155`](../src/time/BoundaryPoreJointStep.cxx#L62-L155) allocates **14+ `Field`s + 35 `std::vector`s per step** (`snapshot()` deep-copies 7 fields -> `JointPoreOperator` deep-copies those 7 fields again -> 5 more `Field`s for `f, psi, k, source, rho`), even while line 181 comments about avoiding allocation on commit!
   - [`src/time/AdamsBashforthMoulton.cxx:202-223`](../src/time/AdamsBashforthMoulton.cxx#L202-L223) deep-copies/allocates `4*nf` spectral `Field`s every substep (via `Field::operator=` instead of ring-buffer rotation) and performs **2*nf pointless FFTs per corrector iteration**.
   - [`src/time/StabilizedSemiImplicit.cxx:343-350`](../src/time/StabilizedSemiImplicit.cxx#L343-L350) does `inverse_state()` at the end of each substep and `forward_state()` at the start of the next (**2*nf wasted FFTs/substep**).
3. **Brutal per-voxel arithmetic & memory waste:**
   - [`src/models/PoreMigration.cxx:1010-1013`](../src/models/PoreMigration.cxx#L1010-L1013): ~22 redundant `std::exp()` calls per voxel per step in `flux_density`.
   - `pore_test6_generated.h`: **12 `std::pow(..., 2/3/4/5)` calls per voxel** in the Newton/Jacobian inner loop.
   - `fission_gas_interpolation.h:407-424`: re-validates symmetry/finiteness of the entire `P×P` `gamma` matrix **on every single voxel**.
   - [`src/homogenization/mechanics/GreenOperator.cxx:533-675`](../src/homogenization/mechanics/GreenOperator.cxx#L533-L675): runs 6 `std::sin()` + a 3×3 complex Gauss–Jordan inversion per mode **on every iteration** instead of closed-form Sherman–Morrison + 1D trig tables.
   - [`src/homogenization/thermal/ThermalCell.cxx:373-384`](../src/homogenization/thermal/ThermalCell.cxx#L373-L384): allocates, exchanges via MPI, and stores `halo_minus_` forever while **never reading it anywhere**.
   - **Memory explosion:** `ThermalCell` and `MechanicsCell` do 33% extra FFTs with Anderson (mixing in real space instead of spectral); `MechanicsCell` + AA(5) burns ~1,008 B/voxel (~17 GB at 256³); `LaminateLaw` allocates 36 full 3D fields (4.8 GB at 256³); `StabilizedSemiImplicit` allocates `n_fields * dim` flux slabs even for non-flux fields (97% wasted on 64-grain `FissionGas`); `.vti` is ASCII-only (~3.2 GB per 512³ scalar field).
4. **Non-portable MPI & thread-unsafe FFTW:**
   - `reinterpret_cast<void*>(MPI_COMM_WORLD)` / `reinterpret_cast<MPI_Comm>(comm)` appears at **60+ sites** ([`src/core/Runtime.cxx:139`](../src/core/Runtime.cxx#L139)). This **fails to compile on MPICH, Intel MPI, and Cray MPICH**, where `MPI_Comm` is 32-bit `int`.
   - FFTW's planner is **not thread-safe**, yet [`src/fft/RealTransform.cxx:161-198`](../src/fft/RealTransform.cxx#L161-L198) and [`src/fft/HeffteBackend.cxx:143-248`](../src/fft/HeffteBackend.cxx#L143-L248) call plan/destroy with zero mutex protection.

### D. Codegen Has Drifted Away From Its Own Rule
`AGENTS.md` says *"Free energies are declared in JSON and code-generated. Derivatives are never hand-coded."* In practice:
- You now have **5 separate codegen scripts** (2,923 LOC) with 3 different SymPy printers (emitting unqualified `pow()`, `std::pow()`, and a fragile `code.replace('1.0*', '')` bug that corrupts `21.0*x` -> `2x` at [`tools/codegen_fission_gas_interpolation.py:344`](../tools/codegen_fission_gas_interpolation.py#L344)).
- Meanwhile `ThermalPhaseField` and `PoreMigration` hand-code their derivatives anyway (because `codegen_free_energy.py` can't emit runtime-parameterized, multi-species, or coupled models), and **11 of 16 JSONs in `free_energies/` are test/benchmark fixtures** compiled permanently into `alouette_core`.
- `sp.sympify()` calls Python `eval()` on raw JSON strings; `codegen_free_energy.py` skips CSE on grand-potential models (computing `h(phi)` 4–6× per voxel) and emits invalid `()` for `exp == 0` and `std::pow(x, -1.0)` for `1/x`.

### E. CLI Anarchy & Half-Finished Python Bindings
- **4 bolted-on CLI subcommands** ([`src/cli/main.cxx`](../src/cli/main.cxx), [`src/cli/fission_gas_run.cxx`](../src/cli/fission_gas_run.cxx), [`src/cli/pore_migration_run.cxx`](../src/cli/pore_migration_run.cxx), [`src/cli/boundary_pore_run.cxx`](../src/cli/boundary_pore_run.cxx)) with 4 incompatible config formats (free-energy JSON, nested JSON, flat 32-key JSON, no JSON / 40 flags), inconsistent exit codes (1 vs 2 on bad JSON), unguarded stderr spam across all MPI ranks, and `boundary_pore_run.cxx` bypassing `Arguments.h` completely. `phase_field_run` is still hardcoded 2D.
- **Python bindings hold the GIL everywhere** (`0` occurrences of `py::gil_scoped_release` across `src/python/`), risking GIL+MPI deadlocks; `ThermalCell.__init__` forces `O(N³)` global array replication on every MPI rank; `Solver.gather` claims `MPI_Gatherv` while doing serialized blocking `MPI_Send`/`MPI_Recv`; `Solver.model()` uses dangling `return_value_policy::reference`; `VoxelStructure.to_lambda` allocates 2× global memory and forces `alouette.init()` for a lookup table.

### F. Build, Packaging, Test Suite & Repo Hygiene Entropy
- **Zero packaging/install:** No `install()`, no `AlouetteConfig.cmake`, no `SOVERSION`, no `pyproject.toml`, no `.pyi` stubs, no `CMakePresets.json`, no sanitizer builds, and **42 uses of `CMAKE_SOURCE_DIR`** breaking `FetchContent`/`add_subdirectory`.
- **Hardcoded workstation paths:** [`src/python/CMakeLists.txt:54-57`](../src/python/CMakeLists.txt#L54-L57) unconditionally injects `${CMAKE_BINARY_DIR}/../.spack-env/view/include/python3.14` (breaks out-of-tree builds and any Python != 3.14); [`CMakeLists.txt:203-210`](../CMakeLists.txt#L203-L210) hardcodes `python3.14`; **1,566 occurrences of `/home/tommy`**; OpenMPI-only `--oversubscribe`/`-x` flags hardcoded in CTest; `BUILD_TESTING=OFF` is ignored (always builds all 126 test binaries = 333 MB).
- **Test suite pathologies:**
  - **9 heavy tests run TWICE** (because `alouette_add_pf_test` already registers `add_test`, then [`tests/CMakeLists.txt:547-615`](../tests/CMakeLists.txt#L547-L615) registers dotted aliases—with no `TIMEOUT` on the bare duplicates), and **4 of them run THREE TIMES** because `m3.report` ([`scripts/report_m3.sh:59-71`](../scripts/report_m3.sh#L59-L71)) runs them again!
  - **8 check scripts print `SKIP` and `exit 0`** with no CTest `SKIP_REGULAR_EXPRESSION`, so missing `doxygen`/`sympy` silently reports **PASSED**.
  - **`m3.io_pa` and `m3.report` spawn `mpirun` without `LABELS mpi`**, violating your Phase-1/Phase-2 contract.
  - **No fast/medium/slow test tiers:** One sequential MPI test (`pore_migration.si_window_scan`) takes **13.4 minutes alone**, dragging full runs to 40+ minutes.
- **Zero CI & zero code formatting/linting:** No `.github/workflows` or `.gitlab-ci.yml`, no `.clang-format`, no `.clang-tidy`, no pre-commit.
- **Severe repo/doc rot:**
  - **19 GB workspace** for 6.5 MB of source: 8.4 GB of `out_pore_*` at root, 5.2 GB of outputs inside `examples/`, 4.6 GB in untracked `.worktrees/` (missing from `.gitignore`), obsolete 31 KB [`HANDOVER_M8.md`](../HANDOVER_M8.md) at root.
  - **56 MB of binary/log bloat committed to git** in `docs/evidence/` (including 8.5 MB + 4.3 MB `checkpoint.h5`, a **3 MB `sources.tar.gz` tarball inside git**, 5 MB `run.log`s, and a 927 KB `.gif`).
  - [`AGENTS.md`](../AGENTS.md) is **123 KB (1,685 lines)**—so bloated that agent tooling truncates >80% of it on load—contradicting itself on core counts (4 vs 32) and `finalize()`.
  - [`README.md:99-118`](../README.md#L99-L118) has an **unclosed ```` ```bash ```` code fence** that swallows `### Build`, a dangling sentence at [`L185`](../README.md#L185), wrong output path (`out` vs `out_spinodal`), wrong CLI count (says 3, ships 4), and contradicts `HEFFTE_LIMITATION.md` on 2-axis `.pvti`. [`docs/README.md:87-90`](README.md#L87-L90) has two garbled sentences, and [`docs/DEVELOPMENT_PLAN.md:68`](DEVELOPMENT_PLAN.md#L68) still lists invalid Spack variant `~hip`.

---

## 3. What Is Missing

| Area | Missing Capabilities / Engineering Essentials |
|---|---|
| **Packaging & Distribution** | CMake `install()` + `AlouetteConfig.cmake` + `SOVERSION`; `pyproject.toml` (`scikit-build-core`) + `.pyi` type stubs; `CMakePresets.json` (Release, Debug, ASan/UBSan, MGIS, CUDA/HIP). |
| **CI / Quality Gates** | Automated CI (fast PR tier `<3 min`, sanitizer tier, MPI tier, MGIS tier, nightly physics tier); `.clang-format`; `.clang-tidy`; coverage reporting. |
| **Python Parity** | `MechanicsCell`, `IsotropicLaw`, `LaminateLaw`, `PhaseFieldMap`, `MgisLaw`/`MgisProperty`, ABM order/corrector setters, standalone `Checkpoint` API, `mpi4py` communicator handoff, `PoreMigration` affine mode, `BoundaryConduction`, safe GIL release. |
| **Core Numerics & Solvers** | True 2nd/3rd-order time integrators (SBDF2 / CN-AB2 / IMEX-ARK) + adaptive `dt` (both periodic schemes are currently 1st-order!); reusable `LinearOperator`/`PCG`/`FGMRES`/`NewtonKrylov` algebra; 3D non-periodic BCs & general Robin/mixed/periodic-hybrid BCs; alias-free (zero-padded or strict-band) dealiasing option. |
| **Homogenization & MGIS** | Heterogeneous `MechanicsCell` Newton–Krylov solver; arbitrary macro strain/stress/mixed-BC loading (currently unit strains `E_k=1` only!); `strain()`/`stress()` field getters; anisotropic thermal conductivity tensor & multi-axis `ThermalCell` halos; thermo-mechanical per-voxel `T`/ESVs in `MgisLaw`; multi-material MGIS RVEs; ISV extraction & checkpointing; finite-strain & polycrystal rotation support. |
| **I/O & Scale** | Scalable binary `.vti`/`.pvti` or parallel HDF5 + XDMF visualization; `.pvd` append/restart mode; ABM history checkpointing; parallel voxel reader (avoid `O(np)` full-volume reads); replace hand-rolled PNG reader with `libpng` (or add pixel cap + indexed/1-bit mask support). |
| **Real GPU Portability** | Device-resident `Field<T>` with explicit `LayoutLeft` + `HostMirror` + real `sync_*` + `Kokkos::deep_copy`; templated `KOKKOS_LAMBDA` kernels + `Kokkos::parallel_reduce`; device heFFTe backend (`cuFFT`/`rocFFT`); device-safe codegen. |
| **Physics Validation** | Unblocked cross-code SLOTH/PoroMigration `test6` quantitative verification (W01/W03) & converged migration rate; Stefan front-stall closure; FissionGas Stage 6; SLOTH Lane F (S4). |

---

## 4. Concrete Fix Roadmap

### Phase 0 — Stop the Bleeding (1–2 weeks, P0 correctness + hygiene)
1. **Fix silent data/math/API bugs** (with targeted regression tests for each):
   - Pack/unpack the strided `(i, 0, k)` y-plane in [`src/io/pvti.cxx:298-313`](../src/io/pvti.cxx#L298-L313) and strengthen `m2.pvti_multiaxis_np8` to assert exact reconstructed voxel values across the y/z seams.
   - Add `else if (fft == "c2c") kind = FftKind::C2C;` in [`src/python/bindings.h:223-229`](../src/python/bindings.h#L223-L229) and add a Python `fft="c2c"` vs `"r2c"` gate.
   - Fix `JointPoreOperator::jacobian()` to recompute/validate `s_dv` & `cached_dv_padded` when `!cached_dv_valid`, and guard `precondition()` with `if (!a.linearized)` ([`src/time/JointPoreOperator.cxx:583-615`](../src/time/JointPoreOperator.cxx#L583-L615)); add a `linearize -> residual -> jacobian` test.
   - Fix `Classical` thermal Green operator denominator to `qx² + qy² + qz²` ([`src/homogenization/thermal/GreenOperator.cxx:157-174`](../src/homogenization/thermal/GreenOperator.cxx#L157-L174)).
   - Fix `PhaseFieldMap::compute()` 1-ULP rounding (`std::clamp` or classify boundary-rounding to pure well) and move validation into a collective guard before `MPI_Allreduce` ([`src/homogenization/composite/PhaseFieldMap.cxx:344-400`](../src/homogenization/composite/PhaseFieldMap.cxx#L344-L400)).
   - Fix `PoreMigration::physics_definition()` for `evolve_potential == true`, `batch.cxx:901` (`state.temperature = sample.temperature`), `boundary_pore_run --help` in [`src/cli/main.cxx:249-255`](../src/cli/main.cxx#L249-L255), `BuildStamp.cmake.in` truthy check, and `codegen_pore_test6` `make_directory`.
   - Reject `len(phases) != 2` and run `validate_coefficients()` on GP models in [`tools/codegen_free_energy.py`](../tools/codegen_free_energy.py); align clamped/unclamped `h(f)` in [`tools/pore_test6_laws.json`](../tools/pore_test6_laws.json); validate `btype`/`symmetry`/`mps`/output finiteness in [`src/materials/MgisLaw.cxx`](../src/materials/MgisLaw.cxx).
2. **Close UB, UAF, exception-escape, deadlock, and OOM holes:**
   - Wrap *every* `extern "C"` entry point in [`src/coupling/alouette_micro.cxx`](../src/coupling/alouette_micro.cxx) in a top-level `try/catch(...)`, check `handle->terminal` first, and make `g_state`/`g_live_handles` atomic.
   - Capture `ConstFields u` by value in [`src/io/Output.cxx:255`](../src/io/Output.cxx#L255); copy or `shared_ptr`-own fields in [`src/homogenization/mechanics/MechanicsCell.cxx:613`](../src/homogenization/mechanics/MechanicsCell.cxx#L613).
   - Add hard pixel/element caps in [`src/io/png.cxx`](../src/io/png.cxx) and [`src/offline/batch.cxx`](../src/offline/batch.cxx); guard HDF5/PVTI/CLI I/O failures collectively; add a mutex around FFTW planning; fix `RealTransform.cxx:267` pointer `<` and `BoundaryPoreSolver` `potential_theta`/NaN validation.
3. **Clean up workspace & docs immediately:**
   - Delete the 13.6 GB of stale `out_*` dirs and orphaned `.worktrees/`; add `.worktrees/` to `.gitignore`; archive `HANDOVER_M8.md`; stop committing multi-MB `.h5`/`.tar.gz`/`.log`/`.gif` into `docs/evidence/` (move to release artifacts/LFS or trim).
   - Fix the broken markdown/contradictions in [`README.md`](../README.md) and [`docs/README.md`](README.md); cut [`AGENTS.md`](../AGENTS.md) from 123 KB down to <15 KB of current operational rules and move history into `docs/CHANGELOG_ARCHIVE.md`.

### Phase 1 — Build, CI, Test Tiers & Packaging (2–3 weeks)
1. **Fix CMake & portability:**
   - Remove hardcoded `python3.14` and `${CMAKE_BINARY_DIR}/../.spack-env/view/...` from [`CMakeLists.txt:203-210`](../CMakeLists.txt#L203-L210) and [`src/python/CMakeLists.txt:54-57`](../src/python/CMakeLists.txt#L54-L57); replace `CMAKE_SOURCE_DIR` with `PROJECT_SOURCE_DIR`; add `BUILD_TESTING`, `ALOUETTE_BUILD_EXAMPLES`, `ALOUETTE_BUILD_BENCHMARKS` guards.
   - Add `install()`, `AlouetteConfig.cmake`, target `SOVERSION`, and `CMakePresets.json` (including ASan/UBSan).
   - Replace `reinterpret_cast<void*>(MPI_Comm)` with a portable opaque handle (fixes MPICH/Intel MPI/Cray MPICH) and parameterize `MPIEXEC_*` flags instead of hardcoding OpenMPI `--oversubscribe`/`-x`.
2. **Fix the test suite & add CI:**
   - Eliminate the 9 duplicate + 4 triplicate test registrations in [`tests/CMakeLists.txt`](../tests/CMakeLists.txt); add `LABELS mpi` to `m3.io_pa`/`m3.report`; set `TIMEOUT` on all 14 untimed tests; fix `SKIP` scripts to exit 77 with CTest `SKIP_RETURN_CODE 77` (never silent PASS).
   - Split CTest into labeled tiers: `smoke`/`unit` (<2 min), `mpi` (<5 min), `physics`/`long` (nightly—move `pore_migration.si_window_scan` and 2–5 min 3D runs here). Consolidate small unit tests into grouped binaries (e.g., Catch2) to cut link time and the 333 MB binary footprint.
   - Add `.clang-format` (reformat `JointPoreOperator.cxx`/`BoundaryPoreJointStep.cxx`), `.clang-tidy`, and CI workflows running PR smoke + ASan/UBSan + MPI + Doxygen checks.

### Phase 2 — De-bloat Architecture & Eliminate Performance Pathologies (3–5 weeks)
1. **Kill hot-path synchronization & allocation waste:**
   - Remove the 4×/iter `MPI_Allreduce` checks inside `BoundaryConduction`/`DistributedRealTransform` and `JointPoreOperator` (keep entry validation once before the Krylov loop, debug-only assertions inside).
   - Cache `DistributedRealTransform`/FFTW plans in `BoundaryPoreSolver`; make `JointPoreOperator` persistent inside `BoundaryPoreSolver` (zero per-step `snapshot()` + 35-vector reallocations); convert `AdamsBashforthMoulton` history to a ring buffer and eliminate redundant corrector/substep FFTs.
   - Add CSE + integer-power expansion to *all* codegen paths (one shared SymPy CXX17 printer replacing all 5 ad-hoc printers, with AST-safe parsing instead of raw `sympify`), precompute `PoreMigration` thermodynamic intermediates per cell (22 `exp()` -> 2), hoist `gamma` matrix validation out of the voxel loop in `FissionGas`, and use closed-form Sherman–Morrison + 1D trig tables in `mechanics::GreenOperator`.
   - Delete dead `halo_minus_` in `ThermalCell`; allocate only requested derivative/flux slabs per field in `StabilizedSemiImplicit`; move test fixtures out of production `free_energies/` into `tests/free_energies/`.
2. **Refactor monoliths & unify duplicated machinery:**
   - Extract shared `HaloExchanger`, `FVOperator2D`, `PCG`, and `NewtonKrylov` utilities to eliminate the 3×–4× non-periodic duplication.
   - Split `PoreMigration` into `PoreThermodynamics` + separate formulation models; split `BoundaryPoreSolver` into `StaggeredBoundaryPoreSolver` and `JointBoundaryPoreSolver`; pull `Checkpoint` and `RunManifest` out of `StabilizedSemiImplicit`.
   - Unify the 4 CLI drivers onto shared `Arguments.{h,cxx}`, uniform JSON config + CLI override, rank-0 error printing, and consistent exit codes.

### Phase 3 — Python Parity, I/O Scalability & Homogenization/MGIS Maturity (4–6 weeks)
1. **Python bindings & packaging:** Add `pyproject.toml` + `.pyi` stubs; add audited `py::gil_scoped_release` on callback-free C++/MPI calls; add `set_local_field` / `mpi4py` communicator interop; expose `MechanicsCell`, `LaminateLaw`, `PhaseFieldMap`, `MgisLaw`, ABM controls, and standalone `Checkpoint`.
2. **Scalable I/O:** Add binary (base64 inline `.vti` or parallel HDF5 + XDMF) visualization output, `.pvd` restart/append mode, ABM history checkpointing, parallel voxel I/O, and replace hand-rolled [`src/io/png.cxx`](../src/io/png.cxx) with `libpng` (or cap memory + add 1-bit/indexed PNG support).
3. **Homogenization & MGIS upgrades:** Heterogeneous Newton–Krylov + arbitrary strain/stress loading + field getters in `MechanicsCell`; anisotropic tensor conductivity + multi-axis halos in `ThermalCell`; per-voxel `T`/ESVs, multi-material RVE composition, and ISV extraction/checkpointing in `MgisLaw`.

### Phase 4 — Real Kokkos/GPU Enablement & Scientific Closure (6+ weeks)
1. **Make `Field<T>` and kernels genuinely Kokkos-portable:** Explicit `Kokkos::LayoutLeft` view + `HostMirror` + real `sync_host()`/`sync_device()` + `Kokkos::deep_copy`; replace `Runtime::for_each_3d` C-function-pointer dispatch with templated `KOKKOS_LAMBDA` policies and `Kokkos::parallel_reduce`; make SymPy codegen emit device-callable functors; enable GPU heFFTe (`cuFFT`/`rocFFT`) on a single end-to-end 2D/3D CH pilot before porting complex models.
2. **Close open physics validations:** True 2nd-order IMEX + adaptive timestepping; alias-free dealiasing mode; unblocked cross-code SLOTH `test6` quantitative validation; Stefan front-stall and FissionGas Stage 6.
