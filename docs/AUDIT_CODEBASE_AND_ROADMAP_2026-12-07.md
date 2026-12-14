# Critical Codebase Audit and Remediation Roadmap

**Date:** 2026-12-07

**Source identity:** `d606a8e` on `main` (re-audited after rebasing onto the 35-commit M7 CUDA port `1d78659..d606a8e`)

## Executive Verdict

**What genuinely improved in `1d78659..d606a8e`:** Alouette now actually executes on CUDA GPUs across M7 milestones `G0`–`G12`—covering periodic phase-field models (generated CH/AC/GP + variable mobility, `ThermalPhaseField`, `FissionGas`, `PoreMigration`), `StabilizedSemiImplicit` and `AdamsBashforthMoulton`, distributed cuFFT/heFFTe, `ThermalCell`/`MechanicsCell`/`LaminateLaw`/`PhaseFieldMap` fixed points, the mixed-boundary `JointTest6` pore driver, and Python `Solver`/`ThermalCell`/`BoundaryPoreSolver` wrappers. It also fixed several concrete bugs from the pre-rebase audit (`Field` flat-1D layout & moved-from guards, `OutputSeries::add_derived` UAF, `PhaseFieldMap` host MPI deadlock, `README.md` formatting rot, `docs/README.md` cleanup), and added unified documentation ([`docs/USER_MANUAL.md`](USER_MANUAL.md), [`docs/THEORY_ALOUETTE.md`](THEORY_ALOUETTE.md)) plus [`configureAlouette.sh`](../configureAlouette.sh).

**The updated brutal reality:** Underneath that progress, M7 did **not** achieve Kokkos single-source portability—it forked a **10.8k LOC CUDA-only shadow codebase** (24 `Cuda*` files totaling 5,873 LOC plus ~5,000 LOC of `#ifdef ALOUETTE_HAVE_GPU` branches, 20 `friend`s in `FieldOps.h`, raw `<cufft.h>`/`<cuda_runtime_api.h>`, `PUBLIC CUDA::cudart`, `sm_70` lock-in, and zero HIP/SYCL portability). **10 of 12 pre-existing P0 bugs remain live**, M7 introduced **brand-new P0 memory/correctness/deadlock bugs** (a Python CUDA UAF, a non-contiguous `memcpy` over-read, an ABM CUDA restart history bug, a nested-collective deadlock hazard, an early-return GPU OOB bug, and a null-hook segfault), distributed CUDA suffers **up to 88 `MPI_Allreduce`s and ~74 synchronous GPU fences per step**, 3 of 4 CLI drivers lack any GPU flags, `G13` qualification remains unclosed, and build/packaging/CI/test-suite/workspace bloat remain largely untouched.

---

## 1. Delta Scorecard (`1d78659` -> `d606a8e`)

| Item | Change in `1d78659..d606a8e` | Current Status at `d606a8e` |
|---|---|---|
| `Field` `LayoutLeft`/`LayoutRight` mismatch & moved-from null deref | Fixed (`src/core/Field.cxx:193,206-213,356-486`): flat 1D `HostSpace`/`CudaSpace` views + `!impl_` guards | **FIXED** (note: `CudaFft` introduced a new moved-from null deref) |
| `OutputSeries::add_derived` `ConstFields&` dangling ref UAF | Fixed (`src/io/Output.cxx:213,298,304`): stages & captures `views` by value | **FIXED** |
| `PhaseFieldMap::compute()` host MPI deadlock | Fixed (`src/homogenization/composite/PhaseFieldMap.cxx:448-510`): `collective_failure` before `MPI_Allreduce` | **MPI deadlock FIXED**; **1-ULP rounding crash STILL LIVE** on Host + CUDA |
| `AdamsBashforthMoulton` per-substep `Field` reallocation | Fixed (`src/time/AdamsBashforthMoulton.cxx:258,261`): uses `copy_from()` | **Allocation FIXED**; **2*nf wasted corrector FFTs STILL LIVE** (Host + CUDA) |
| `BoundaryPoreSolver` (`JointTest6`) per-step heat rebuild | Fixed (`src/time/BoundaryPoreSolver.cxx:173-180`): persists `joint_heat_` | **`JointTest6` step FIXED**; `LaggedV1` & `prepare_initial_heat()` still rebuild plans |
| `README.md` & `docs/README.md` formatting/broken-link rot | Rewritten/trimmed (`README.md` 463 -> 45 lines; `docs/README.md` 90 -> 66 lines) + unified manuals added | **Formatting FIXED**; minor staleness remains (`ThermalCell` Python CUDA, Spack/GPU caveats) |
| Remaining 10 pre-existing P0 bugs, build/packaging, CI, CLI fragmentation, workspace bloat | Unfixed (and in several areas duplicated onto CUDA) | **STILL LIVE** |

---

## 2. Live Critical Bugs at `d606a8e` (Fix Immediately)

### 2A. New Bugs Introduced in `1d78659..d606a8e`

1. **P0 Use-After-Free in Python CUDA `Model.derived_field`** — [`src/python/solver.cxx:540-557`](../src/python/solver.cxx#L540-L557)
   - Loops over `a = 0 .. n_fields()-1`, calls `staged.emplace_back(...)` **without `.reserve()`**, and stores `std::cref(staged.back())` in `us`. For every multi-field CUDA model (GP: 2 fields, `ThermalPhaseField`: 2, `PoreMigration`: 3, `FissionGas`: 4+), `a = 1` reallocates `staged`, freeing `staged[0]` while `us[0]` still points to it. Line 557 then passes a dangling reference into `model.derived_field()`.
2. **P0 Heap Over-Read / Silent Corruption in Python `ThermalCell.set_gradient`** — [`src/python/thermalcell.cxx:537-571`](../src/python/thermalcell.cxx#L537-L571)
   - Accepts `py::array_t<double> value` **without `py::array::c_style`** and executes raw `std::memcpy(dst.data(), value.data(), value.size() * sizeof(double))` at lines 564 and 568. Any non-contiguous, transposed, Fortran-order, or negative-stride NumPy array silently corrupts data or reads out of bounds.
3. **P0 CUDA `load_checkpoint()` Skips `reset_checkpoint_history()`** — [`src/time/StabilizedSemiImplicit.cxx:1136-1140`](../src/time/StabilizedSemiImplicit.cxx#L1136-L1140) & [`src/time/AdamsBashforthMoulton.cxx:132`](../src/time/AdamsBashforthMoulton.cxx#L132)
   - On CUDA, `load_checkpoint()` returns early at line 1136, bypassing `reset_checkpoint_history();` at line 1140. Restarting a CUDA ABM solver silently reuses stale pre-restart `hist_` / `hist_len_` / `last_h_` multistep history.
4. **P0 Nested MPI Collectives Inside `collective_guard` in CUDA ABM** — [`src/time/StabilizedSemiImplicit.cxx:517`](../src/time/StabilizedSemiImplicit.cxx#L517) & [`src/time/AdamsBashforthMoulton.cxx:180-201`](../src/time/AdamsBashforthMoulton.cxx#L180-L201)
   - Wraps virtual `apply_update(h, t)` in `cuda_guard(...)` (`MPI_Allreduce`), while `AdamsBashforthMoulton::apply_update()` invokes `inverse_state()`, `forward_state()`, and `compute_nhat()` (heFFTe MPI collectives + nested `collective_guard`s). Any rank-local throw before the corrector loop sends one rank to the outer `MPI_Allreduce` while peers enter heFFTe `MPI_Alltoallv` -> deadlock / tag mismatch.
5. **P0 GPU Out-of-Bounds Access in `IsotropicLaw::stress`** — [`src/homogenization/mechanics/IsotropicLaw.cxx:170-226`](../src/homogenization/mechanics/IsotropicLaw.cxx#L170-L226)
   - The CUDA branch executes `Range(exec, 0, lambda_.size())` and returns at lines 171–205 **before** the local slab-shape validation loop at lines 208–226, risking OOB device reads/writes on mismatched `strain`/`sigma` slabs.
6. **P0 Null Function-Pointer Segfault on CUDA Source Models** — [`src/time/StabilizedSemiImplicit.cxx:138-143`](../src/time/StabilizedSemiImplicit.cxx#L138-L143), [`L755-L761`](../src/time/StabilizedSemiImplicit.cxx#L755-L761)
   - CUDA preflight validates `density`/`density3` and `flux` hooks, but never verifies `hooks->source != nullptr` when `model.has_source()` is true; `cuda_->model.source(...)` at line 759 calls a null function pointer.
7. **P0 `CudaFft` Moved-From Null Deref & `CudaThermodynamics` Stack OOB**
   - [`src/fft/CudaFft.cxx:142-193`](../src/fft/CudaFft.cxx#L142-L193): Defaulted move leaves `impl_ == nullptr`; `workspace_bytes()`, `forward()`, and `inverse()` unconditionally dereference `impl_`.
   - [`src/models/CudaThermodynamics.tpp:128-190`](../src/models/CudaThermodynamics.tpp#L128-L190): `bind()` checks `grad.size() % n != 0` but never checks `dim <= 3`, overflowing stack array `grad_views` (`n * 3`) if `dim > 3`.
8. **Additional New M7 P1 Hazards:**
   - **Silent zero output on invalid `ScalarMap` enum on CUDA**: [`src/homogenization/composite/PhaseFieldMap.cxx:578-610`](../src/homogenization/composite/PhaseFieldMap.cxx#L578-L610) returns before enum validation.
   - **Unchecked buffer sizes in `thermal::GreenOperator`**: [`src/homogenization/thermal/GreenOperator.cxx:201-307`](../src/homogenization/thermal/GreenOperator.cxx#L201-L307) launches CUDA kernels without checking vector sizes or extents.
   - **Borrowed-view staleness & missing Schur reference guard in `CudaJointPoreOperator`**: [`src/time/CudaJointPoreOperator.cxx:373-401`](../src/time/CudaJointPoreOperator.cxx#L373-L401) stores borrowed `Kokkos::View`s from `Field` without re-checking `FieldOps::check()`/`ensure_device()` across calls; [`L446-L454`](../src/time/CudaJointPoreOperator.cxx#L446-L454) omits `mass_ref`/`scale_ref` singularity/finiteness validation during `linearize()`.
   - **Missing rank-agreement checks in CUDA boundary solvers**: [`src/thermal/CudaBoundaryStencil.cxx:70-82`](../src/thermal/CudaBoundaryStencil.cxx#L70-L82) (`faces`), [`src/thermal/CudaBoundaryConduction.cxx:76-85`](../src/thermal/CudaBoundaryConduction.cxx#L76-L85) (`cap`, `rtol`, `atol` -> deadlock risk), [`src/fft/CudaRealTransform.cxx:304-313`](../src/fft/CudaRealTransform.cxx#L304-L313) (`mass`, `scale`).
   - **Partial device-buffer mutation & async cuFFT error gaps**: [`src/models/CudaFissionGas.cxx:434-691`](../src/models/CudaFissionGas.cxx#L434-L691) and [`src/models/CudaPoreMigration.cxx:499-931`](../src/models/CudaPoreMigration.cxx#L499-L931) write destination buffers before checking failure flags (leaving `Current::Both` desynced on throw) and use sum reduction instead of `Max`/`BOr`; [`src/fft/CudaRealTransform.cxx:81-84,232-247`](../src/fft/CudaRealTransform.cxx#L81-L84) can pass `nullptr` to `cufftSetWorkArea` when workspace is 0 and skips fencing inside `collective_guard`.
   - **Broken `mpi4py` `COMM_NULL` check & contradictory multi-rank Python CUDA init**: [`src/python/bindings.h:238-242`](../src/python/bindings.h#L238-L242) only rejects `handle <= 0` (fails on OpenMPI's non-null `MPI_COMM_NULL` pointer); [`src/python/module.cxx:148-157`](../src/python/module.cxx#L148-L157) gives a self-contradictory `configure_cuda()` init error and offers no `init_mpi()`.
   - **Broken command in `docs/USER_MANUAL.md:51`**: `./configureAlouette.sh build -- -DALOUETTE_BUILD_PYTHON=OFF` is silently overridden by [`configureAlouette.sh:106-114`](../configureAlouette.sh#L106-L114), which places `-DALOUETTE_BUILD_PYTHON=ON` *after* `"${EXTRA[@]}"`.

### 2B. Pre-Existing Silent Data Corruption & Wrong Math Still Live at `d606a8e`

1. **3D `.pvti` y-halo exchange silently corrupts every `k >= 1` plane** — [`src/io/pvti.cxx:298-313`](../src/io/pvti.cxx#L298-L313)
   - `Field` stores `(i, j, k)` with `i` fastest (`i + nx*(j + ny*k)`). On the y-face exchange, line 299 sends `ext[a].data()` as `nx * ext_nz` contiguous `MPI_DOUBLE`s—which is `(i, j=0..ext_nz-1, k=0)`, **not** the strided `j == 0` plane `(i, 0, k=0..ext_nz-1)`. Lines 306–311 then unpack it into `ext[a].host(i, ny, k)`. [`tests/test_m2_pvti_multiaxis.cxx:121-189`](../tests/test_m2_pvti_multiaxis.cxx#L121-L189) missed it because it only checks VTK XML headers, never shared-layer values.
2. **Python `alouette.Solver(..., fft="c2c")` silently runs R2C** — [`src/python/bindings.h:249-255`](../src/python/bindings.h#L249-L255)
   - `kind` is initialized to `FftKind::R2C`, then `if (fft == "r2c") ... else if (fft != "c2c") throw ...`. There is **no `else if (fft == "c2c") kind = FftKind::C2C;` branch**. Zero Python tests pass `fft="c2c"`.
3. **Stale/corrupted Jacobian after `residual()` in `JointPoreOperator`** — [`src/time/JointPoreOperator.cxx:474-481`](../src/time/JointPoreOperator.cxx#L474-L481) & [`L574-L628`](../src/time/JointPoreOperator.cxx#L574-L628)
   - `residual(u_trial, ...)` overwrites `a.s_dv` and sets `cached_dv_valid = false`, yet `jacobian()` **never reads `cached_dv_valid`**, silently mixing `u_trial`'s interior with `u`'s stale halos. `precondition()` ([`L608-L664`](../src/time/JointPoreOperator.cxx#L608-L664)) also still omits `if (!a.linearized)` (unlike `CudaJointPoreOperator`).
4. **Thermal `Classical` Green operator uses the wrong denominator (now uploaded to CUDA too)** — [`src/homogenization/thermal/GreenOperator.cxx:139-198`](../src/homogenization/thermal/GreenOperator.cxx#L139-L198)
   - Divides continuous `q[ii] * q[jj]` by the **discrete Willot Laplacian** `ksq = sum 4 sin²(π n/N)/h²` instead of `|q|²` (`π²/4 ≈ 2.467×` error at Nyquist), and uploads that broken symbol table to CUDA.
5. **Grand-potential codegen silently drops phases 3+ and skips coefficient validation (now duplicated onto CUDA)** — [`tools/codegen_free_energy.py:238`](../tools/codegen_free_energy.py#L238), [`L392-L395`](../tools/codegen_free_energy.py#L392-L395), [`L597-L598`](../tools/codegen_free_energy.py#L597-L598), [`L1540-L1541`](../tools/codegen_free_energy.py#L1540-L1541), [`L1954-L2058`](../tools/codegen_free_energy.py#L1954-L2058)
   - Admits `len(phases) >= 2`, silently slices `phase_names[0], phase_names[1]` in both Host and CUDA GP emitters, hardcodes `n_phases() -> 2`, never calls `validate_coefficients()` on GP, and skips constant-mobility / `reference_diffusivity` validation.
6. **Clamped vs. unclamped inconsistency in `test6` generated laws** — [`tools/pore_test6_laws.json:2,6,7,9`](../tools/pore_test6_laws.json#L2-L9) & [`tools/codegen_pore_test6.py:22-28,67-71`](../tools/codegen_pore_test6.py#L22-L71)
   - `C`, `m`, and `theta` evaluate clamped `h(clamp(f, 0, 1))`, whereas `rho`, `phase`, and `history` expand and differentiate **unclamped** `h(f)` (growing as `30 f^4` outside `[0, 1]`).
7. **`PoreMigration::physics_definition()` lies about potential-primary runs** — [`src/models/PoreMigration.cxx:1330-1366`](../src/models/PoreMigration.cxx#L1330-L1366)
   - Hardcodes `"formulation": "pore_rho_full_chain_rule_continuum_rates_v1"`, field 2 as `"rho"` (actually `psi`), and omits `"evolve_potential"`.
8. **Offline batch silently discards `sample.temperature`** — [`src/offline/batch.cxx:214-215,382,901`](../src/offline/batch.cxx#L214-L901)
   - Parses `sample.temperature`, then hardcodes `state.temperature = 0.0;` at line 901 instead of passing it to the ABI.
9. **MGIS silently corrupts non-small-strain behaviours & ignores output NaNs** — [`src/materials/MgisLaw.cxx:233-248,410-435,556-637`](../src/materials/MgisLaw.cxx#L233-L637)
   - Never checks `behaviour_.btype` or `symmetry`, never verifies all required `behaviour_.mps` were provided, and never checks `sigma`/`tangent` outputs or `material_properties` inputs for NaN/Inf.

### 2C. Pre-Existing Deadlocks, UB, UAF, OOM Bombs & Build Races Still Live at `d606a8e`

10. **1-ULP floating-point crash in `PhaseFieldMap::compute()` (Host + CUDA)** — [`src/homogenization/composite/PhaseFieldMap.cxx:58-62,472-481`](../src/homogenization/composite/PhaseFieldMap.cxx#L58-L481)
    - Host MPI deadlock was fixed via `collective_failure`, **but** the 1-ULP crash (`value = nextafter(c2_, c1_)` passing `value < c2_` then rounding `(value - c1_)/width` to `1.0`) remains live on Host and was copied into the CUDA kernel.
11. **Uncaught C++ exceptions escaping `extern "C"` & `last_error` overwrite** — [`src/coupling/alouette_micro.cxx:913-1750`](../src/coupling/alouette_micro.cxx#L913-L1750)
    - `set_macro_state` has zero `try/catch`; `finalize`, `create`, `set_microstructure`, `advance`, `field`, and `destroy` allocate/throw outside `try` (or lack `catch (...)`). 11 functions still check `handle->terminal` *after* `refuse()`, overwriting root-cause error messages.
12. **`MechanicsCell` isotropic ctor dangling reference** — [`include/alouette/homogenization/mechanics/MechanicsCell.h:78-87`](../include/alouette/homogenization/mechanics/MechanicsCell.h#L78-L87), [`src/homogenization/mechanics/IsotropicLaw.cxx:71-104`](../src/homogenization/mechanics/IsotropicLaw.cxx#L71-L104)
    - `IsotropicLaw` stores `const Field<double>&` directly to caller fields on Host *and* on CUDA when inputs are already `FieldResidency::Cuda` (while copying when inputs are Host—creating residency-dependent lifetime!).
13. **Uncoordinated rank-local failures before MPI/HDF5 collectives** — [`src/io/Checkpoint.cxx:505-805`](../src/io/Checkpoint.cxx#L505-L805), [`src/io/pvti.cxx:328-367`](../src/io/pvti.cxx#L328-L367), [`src/io/Output.cxx:134-136`](../src/io/Output.cxx#L134-L136), [`src/cli/main.cxx`](../src/cli/main.cxx), [`src/core/Anderson.cxx`](../src/core/Anderson.cxx), [`src/thermal/BoundaryConduction.cxx`](../src/thermal/BoundaryConduction.cxx), [`src/python/solver.cxx`](../src/python/solver.cxx), [`src/homogenization/mechanics/MechanicsCell.cxx:649-654`](../src/homogenization/mechanics/MechanicsCell.cxx#L649-L654), and [`src/time/BoundaryPoreSolver.cxx:118-158`](../src/time/BoundaryPoreSolver.cxx#L118-L158) (`potential_theta` omitted from rank agreement + `MPI_MIN`/`MPI_MAX` run before `std::isfinite`).
14. **60-byte OOM decompression/header bombs** — [`src/io/png.cxx:211,391-393,491,604-608`](../src/io/png.cxx#L211-L608) (multi-TB allocation on crafted IHDR before zlib reads a byte) and [`src/offline/batch.cxx:180,316-368`](../src/offline/batch.cxx#L180-L368) (`10^9 x 10^9` resize before reading rows).
15. **Broken `boundary_pore_run --help`, broken `BuildStamp.cmake.in`, and clean-build race** — [`src/cli/main.cxx:335-341`](../src/cli/main.cxx#L335-L341) prints `phase_field_run` usage; [`cmake/BuildStamp.cmake.in:17-21`](../cmake/BuildStamp.cmake.in#L17-L21) checks `STREQUAL "ON"` instead of boolean truthiness; [`src/CMakeLists.txt:196-205`](../src/CMakeLists.txt#L196-L205) + [`tools/codegen_pore_test6.py:97`](../tools/codegen_pore_test6.py#L97) omit `generated/` directory creation.
16. **Pointer-comparison UB & NaN bypasses** — [`src/fft/RealTransform.cxx:267`](../src/fft/RealTransform.cxx#L267) (raw `<` on unrelated pointers), [`src/core/Anderson.cxx:408-425`](../src/core/Anderson.cxx#L408-L425) (`NaN >= last` bypasses stagnation and poisons history), [`src/homogenization/mechanics/MechanicsCell.cxx:256`](../src/homogenization/mechanics/MechanicsCell.cxx#L256) (`spread > 1e-12` passes `NaN` and breaks on SI moduli `~2e11 Pa`), [`src/models/ThermalPhaseField.cxx:23-42`](../src/models/ThermalPhaseField.cxx#L23-L42) (missing `isfinite` checks).

---

## 3. Deep Architectural & Engineering Critique

### A. M7 GPU Architecture: A 10.8k LOC CUDA-Only Shadow Fork
Instead of replacing host wrappers with portable Kokkos views/kernels, M7 built a parallel CUDA-only codebase beside the host code (`+10,871` insertions across `include/`, `src/`, `tools/`):
- **24 dedicated `Cuda*` files (5,873 LOC)** (`CudaStep`, `CudaBoundaryPore`, `CudaJointPoreOperator`, `CudaBoundaryConduction`, `CudaBoundaryStencil`, `CudaFft`, `CudaRealTransform`, `CudaFlexibleGmres`, `CudaPhysicalRows`, `CudaFissionGas`, `CudaPoreMigration`, `CudaPoreConstitutive`, `CudaThermalPhaseField`, `CudaThermodynamics`) + ~5k LOC of `#ifdef ALOUETTE_HAVE_GPU` branches.
- **Hard vendor lock-in (zero HIP/SYCL portability):** Public APIs explicitly name CUDA (`ExecutionKind::Cuda`, `FieldResidency::Cuda`, `Runtime::configure_cuda`, `class CudaFft`); 30 files hardcode `Kokkos::Cuda` / `Kokkos::CudaSpace`; [`src/CMakeLists.txt:143`](../src/CMakeLists.txt#L143) puts `CUDA::cudart` in `PUBLIC` link libraries; [`src/core/Field.cxx`](../src/core/Field.cxx) / [`src/core/FieldOps.h`](../src/core/FieldOps.h) directly `#include <cufft.h>` and store `cufftDoubleComplex`; [`src/fft/CudaRealTransform.cxx`](../src/fft/CudaRealTransform.cxx) calls raw `cufft*` APIs; [`src/core/Runtime.cxx`](../src/core/Runtime.cxx) calls `cuda_runtime_api.h` directly; [`tools/codegen_pore_test6.py`](../tools/codegen_pore_test6.py) emits `#if defined(__CUDACC__)` + `::pow`.
- **Inconsistent MPI transport policy inside the same solver:** `CudaFft` defaults to `Staged` (`Aware` opt-in), `CudaRealTransform` **hard-refuses** without CUDA-aware MPI, while `CudaPhysicalRows` **always** host-stages faces through `HostSpace`—and `CudaBoundaryPore`/`CudaJointPoreOperator` use *both* `CudaRealTransform` and `CudaPhysicalRows`.
- **Massive physics & solver duplication:** `CudaPoreMigration` + `CudaPoreConstitutive.h` (1,432 LOC), `CudaFissionGas` (699 LOC), and `CudaThermalPhaseField` (257 LOC) hand-transcribe the host models via exact-type `typeid` RTTI (already drifted: `CudaPoreMigration` refuses `evolve_potential`), and every boundary/Krylov solver (`FlexibleGmres`, `BoundaryConduction`, `JointPoreOperator`, `BoundaryPoreSolver`) is forked 1:1.
- **Encapsulation breakdown:** [`src/core/FieldOps.h:85-104`](../src/core/FieldOps.h#L85-L104) declares **20 `friend` classes** to bypass `Field`'s pimpl and extract raw `Kokkos::CudaSpace` views.

### B. Two Incompatible Solver Engines + God Classes
The periodic core and the non-periodic boundary-pore stack remain two separate, incompatible solver engines (`SpectralGrid` vs 2D-only `BoundaryGrid`, `FftBackend` vs `RealTransform`/`DistributedRealTransform`, `Field<double>` vs `KrylovVector`, `Model` vs hardcoded `PoreMigration`), with **3×–4× duplication** of 2D FV stencils, PCG solvers, halo exchanges, inner products, and dense 3×3/6×6 solvers, plus god classes ([`PoreMigration.h`](../include/alouette/models/PoreMigration.h) 1,175 LOC + [`.cxx`](../src/models/PoreMigration.cxx) 1,359 LOC; [`BoundaryPoreSolver.h`](../include/alouette/time/BoundaryPoreSolver.h); [`StabilizedSemiImplicit.h`](../include/alouette/time/StabilizedSemiImplicit.h) implementing manifest methods in [`src/io/RunManifest.cxx`](../src/io/RunManifest.cxx); [`src/coupling/alouette_micro.cxx`](../src/coupling/alouette_micro.cxx) 1,757 LOC).

### C. Self-Inflicted Performance & Scalability Pathologies
1. **Distributed CUDA synchronization & fence storms:**
   - `CudaFft` wraps *every* forward/inverse transform in 2 `collective_guard` (`MPI_Allreduce`) calls, and `StabilizedSemiImplicit` wraps almost every kernel in `cuda_guard`. **One 3D `PoreMigration` step executes 88 `MPI_Allreduce` calls** (13/step even for 2D CH), while `CudaBoundaryConduction` / `CudaJointPoreOperator` execute ~6 `MPI_Allreduce`s per PCG/Schur iteration.
   - Almost every trivial kernel creates a temporary `Kokkos::Cuda` instance and immediately calls `exec.fence()`—**~74 host-blocking GPU fences per 3D `PoreMigration` step**, and per-component fences across CUDA homogenization (`ThermalCell`, `MechanicsCell`, `IsotropicLaw`, `LaminateLaw`, `PhaseFieldMap`, `Anderson`).
   - `CudaFlexibleGmres`, `CudaBoundaryConduction`, and `CudaJointPoreOperator` compute every `dot(a, b)` via `FieldOps::dot_pair(a, b, b)[0]`, reading `b` and multiplying **twice per cell** only to discard `sum[1]`.
   - `Field` staging buffers allocated by `read_host`/`edit_host`/`overwrite_host` are **never freed** until `Field` destruction (2× memory leak on host-touched device fields), and complex `upload`/`download` allocate a fresh host Kokkos view on every transfer.
2. **Remaining CPU & shared pathologies:**
   - **Host & CUDA ABM** still perform `2*nf` wasted `inverse_state(); forward_state();` FFTs per corrector iteration ([`src/time/AdamsBashforthMoulton.cxx:199-200,274-277`](../src/time/AdamsBashforthMoulton.cxx#L199-L277)); `StabilizedSemiImplicit` still wastes `2*nf` FFTs between substeps; `LaggedV1` still rebuilds 12 FFTW plans/step; `BoundaryPoreJointStep` still allocates 14+ `Field`s/step; `PoreMigration` still computes ~22 `exp()`/voxel in `flux_density`; `mechanics::GreenOperator` runs a 3×3 complex Gauss–Jordan inversion per mode per iteration on **both Host and GPU threads**; `ThermalCell` still allocates/exchanges unused `halo_minus_`; `StabilizedSemiImplicit` still allocates `n_fields * dim` flux slabs when any field has flux; `MPI_Comm <-> void*` `reinterpret_cast` now appears at **90 sites** (unportable to MPICH); FFTW planning still has zero mutex thread-safety.

### D. Codegen Drift & CUDA Codegen Regressions
- **5 fragmented codegen scripts** (`tools/codegen_*.py`) still emit host-only + separate CUDA companions, while `ThermalPhaseField` and `PoreMigration` continue hand-coding derivatives in duplicate C++ and CUDA files.
- `codegen_free_energy.py` still emits `std::pow` on negative/non-integer/>8 exponents inside `KOKKOS_INLINE_FUNCTION`, still skips CSE on GP models (Host + CUDA `render_cuda_gp` even re-evaluates `h_a`, `h_b` inside `chi_c` immediately after computing them), still uses `sp.sympify()` (`eval()`), skips `render_cuda_gp` under `--check --cuda` (`line 2010`), and bakes 11 test fixtures into `alouette_core`.
- `codegen_fission_gas_thermodynamics.py --device` emits 3 raw `pow()` calls per cell per species; `codegen_fission_gas_interpolation.py` re-validates the constant `P×P` `gamma` matrix **on every GPU thread for every voxel on every step**; `codegen_pore_test6.py` uses `.replace("std::pow", "::pow")`.

### E. CLI Anarchy & Incomplete Python Bindings
- **3 of 4 CLI drivers completely ignored by M7:** [`src/cli/fission_gas_run.cxx`](../src/cli/fission_gas_run.cxx), [`src/cli/pore_migration_run.cxx`](../src/cli/pore_migration_run.cxx), and [`src/cli/boundary_pore_run.cxx`](../src/cli/boundary_pore_run.cxx) have **zero** GPU/execution/transport flags despite all three models/solvers having CUDA ports. Only `phase_field_run` (`main.cxx`) accepts `--execution cuda` (and still silently skips derived means on CUDA at `731-762`). The 4 incompatible config formats, exit code mismatches, and unguarded MPI rank stderr spam remain.
- **Python bindings (`src/python/`):** `ThermalCell` now supports `device="cuda"` (`d606a8e`) and `Solver`/`BoundaryPoreSolver` support CUDA, **but**: `0` `gil_scoped_release` guards (GIL+MPI deadlock risk); M5 (`MechanicsCell`/`IsotropicLaw`), M6 (`LaminateLaw`/`PhaseFieldMap`), MGIS, ABM order/corrector setters, and standalone `Checkpoint` API remain absent; `mpi4py` `comm=` is only accepted by `Solver` (missing on `ThermalCell`, `BoundaryGrid`, `configure_cuda`); `ThermalCell` still replicates global `O(N³)` arrays on every rank; `Solver.gather` still uses serialized `MPI_Send`/`MPI_Recv`; `src/python/CMakeLists.txt` still hardcodes `python3.14` and `${CMAKE_BINARY_DIR}/../.spack-env/view`.

### F. Build, Packaging, Test Suite (313 Host / 393 GPU), CI & Repo/Doc Hygiene
- **Zero packaging/CI/linting:** No `install()`, no `AlouetteConfig.cmake`, no `SOVERSION`, no `pyproject.toml`, no `.pyi` stubs, no `CMakePresets.json`, no CI, no `.clang-format`, no `.clang-tidy`; `BUILD_TESTING=OFF` is ignored; 53× `CMAKE_SOURCE_DIR` & 37× `CMAKE_BINARY_DIR` break embedding; OpenMPI flags (`-x`, `--oversubscribe`) are hardcoded; CUDA build is not warning-clean.
- **New `configureAlouette.sh` / `AlouetteGpu.cmake` / `spack.yaml` warts:** `configureAlouette.sh` lacks `set -euo pipefail`, hardcodes checkout-local `.spack-env/view/bin/nvcc_wrapper`, silently overrides `USER_MANUAL.md:51` (`-DALOUETTE_BUILD_PYTHON=OFF`), and only checks cached compiler mismatch in one direction (`Host -> GPU`). `AlouetteGpu.cmake` unsets its compile probe cache on every reconfigure. `spack.yaml` hardcodes `cuda_arch=70` (GV100 only) and comments out `tfel`/`mgis` globally.
- **Test suite pathologies (313 Host / 393 GPU / 325 MGIS):**
  - **10 duplicate tests** (9 legacy `alouette_add_pf_test` doubles + new `gpu.host_default` / `runtime.host_default`) and **4 triplicate tests** (`m3.report` re-running `test_m3_*`).
  - **8 silent `SKIP -> PASS` scripts** with zero CTest `SKIP_RETURN_CODE`.
  - `m3.io_pa` and `m3.report` still spawn `mpirun` without `LABELS mpi`.
  - New GPU CTest issues: `gpu.configure_*` lack `LABELS gpu` while `field.residency` has `LABELS gpu` without `gpu.*` prefix; 6 serial GPU tests are trapped inside `if(MPIEXEC_EXECUTABLE)` while **11 MPI GPU tests lack `if(MPIEXEC_EXECUTABLE)` guards**; `examples/CMakeLists.txt:37` registers `gpu.homogenization_pipeline_example` in violation of its own no-ctest contract; zero fast/slow test tiers.
- **Repo & doc entropy:**
  - **19 GB workspace** (`8.3 GB` `out_pore_*` at root, `4.6 GB` `.worktrees/` untracked, `5.2 GB` in `examples/`, `56 MB` of tracked binaries/logs/`sources.tar.gz` in `docs/evidence/`, `HANDOVER_M8.md` at root).
  - [`AGENTS.md`](../AGENTS.md) grew to **129 KB (1,757 lines)** and **still states `"solver GPU support is still NOT implemented"`** (`:157-159,233-235`); [`docs/DESIGN_M7_GPU.md`](DESIGN_M7_GPU.md) (1,230 lines) has stale CLI flags (`--device` vs `--execution`), nonexistent filenames, an unchecked G0 checklist, and `G13` unclosed (no full `build-gpu` `run-ctest`, no Compute Sanitizer run, no `RESULTS.json` in `docs/evidence/gpu_2026-11-18/`). [`docs/DEVELOPMENT_PLAN.md`](DEVELOPMENT_PLAN.md) still says `"No GPU of any kind"` (`:50`) and invalid `~hip` (`:68`). `scripts/report_m3.sh:88,105` still claims no GPU and `c2c`. `README.md` and `docs/README.md` omit `d606a8e`'s Python `ThermalCell` CUDA support.

---

## 3. What Is Missing

| Area | Missing Capabilities / Engineering Essentials |
|---|---|
| **Portable Single-Source GPU** | Real `Kokkos::DefaultExecutionSpace` / `DeviceSpace` single-source implementation (HIP/SYCL portability, elimination of the 10.8k LOC `Cuda*` fork and raw `cufft`/`cuda_runtime_api` lock-in); `G13` closure (full `build-gpu` suite, Compute Sanitizer, multi-GPU scaling, `RESULTS.json`). |
| **Packaging & Distribution** | CMake `install()` + `AlouetteConfig.cmake` + `SOVERSION`; `pyproject.toml` (`scikit-build-core`) + `.pyi` type stubs; `CMakePresets.json` (Release, Debug, ASan/UBSan, MGIS, CUDA/HIP). |
| **CI / Quality Gates** | Automated CI (fast PR tier `<3 min`, sanitizer tier, MPI tier, MGIS tier, GPU tier, nightly physics tier); `.clang-format`; `.clang-tidy`; coverage reporting. |
| **CLI & Python Parity** | `--execution`/`--cuda-*` flags on `fission_gas_run`, `pore_migration_run`, `boundary_pore_run`; Python `MechanicsCell`, `IsotropicLaw`, `LaminateLaw`, `PhaseFieldMap`, `MgisLaw`, ABM controls, standalone `Checkpoint`, `mpi4py` comm on `ThermalCell`/`BoundaryGrid`/`configure_cuda`, safe `gil_scoped_release`. |
| **Core Numerics & Solvers** | True 2nd/3rd-order time integrators (SBDF2 / CN-AB2 / IMEX-ARK) + adaptive `dt` (both periodic schemes are 1st-order!); reusable `LinearOperator`/`PCG`/`FGMRES`/`NewtonKrylov`; 3D non-periodic BCs & Robin/mixed/periodic-hybrid BCs; alias-free dealiasing mode. |
| **Homogenization & MGIS** | Heterogeneous `MechanicsCell` Newton–Krylov solver (Host + GPU); arbitrary macro strain/stress/mixed-BC loading (currently unit strains `E_k=1` only); `strain()`/`stress()` getters; anisotropic thermal conductivity tensor & multi-axis `ThermalCell` halos; thermo-mechanical per-voxel `T`/ESVs in `MgisLaw`; multi-material MGIS RVEs; ISV extraction & checkpointing; finite-strain & polycrystal rotation support. |
| **I/O & Scale** | Scalable binary `.vti`/`.pvti` or parallel HDF5 + XDMF visualization; `.pvd` append/restart mode; ABM history checkpointing; parallel voxel reader; replace hand-rolled [`src/io/png.cxx`](../src/io/png.cxx) with `libpng` (or cap memory + add 1-bit/indexed PNG support). |
| **Physics Validation** | Unblocked cross-code SLOTH/PoroMigration `test6` quantitative verification (`W01`/`W03`) & converged migration rate; Stefan front-stall closure; FissionGas Stage 6; SLOTH Lane F (`S4`). |

---

## 4. Concrete Fix Roadmap

### Phase 0 — Stop the Bleeding (1–2 weeks, P0 correctness + hygiene)
1. **Fix newly introduced M7 P0 bugs (with regression tests):**
   - `.reserve()` `staged` before `emplace_back` in [`src/python/solver.cxx:540-553`](../src/python/solver.cxx#L540-L553) (`Model.derived_field` UAF).
   - Enforce `py::array::c_style | py::array::forcecast` (or strided copy) in [`src/python/thermalcell.cxx:537-571`](../src/python/thermalcell.cxx#L537-L571).
   - Call `reset_checkpoint_history()` before returning on CUDA in [`src/time/StabilizedSemiImplicit.cxx:1136`](../src/time/StabilizedSemiImplicit.cxx#L1136) (fixes CUDA ABM restart).
   - Move `collective_guard` *inside* rank-local blocks instead of wrapping `AdamsBashforthMoulton::apply_update` ([`src/time/StabilizedSemiImplicit.cxx:517`](../src/time/StabilizedSemiImplicit.cxx#L517)); validate `hooks->source != nullptr` when `model.has_source()` ([`:138-143`](../src/time/StabilizedSemiImplicit.cxx#L138-L143)).
   - Validate slab shapes *before* the CUDA early return in [`src/homogenization/mechanics/IsotropicLaw.cxx:170-226`](../src/homogenization/mechanics/IsotropicLaw.cxx#L170-L226), validate `ScalarMap` enum before CUDA dispatch in [`src/homogenization/composite/PhaseFieldMap.cxx:578-610`](../src/homogenization/composite/PhaseFieldMap.cxx#L578-L610), add null-`impl_` guards in [`src/fft/CudaFft.cxx`](../src/fft/CudaFft.cxx), and check `dim <= 3` in [`src/models/CudaThermodynamics.tpp`](../src/models/CudaThermodynamics.tpp).
2. **Fix remaining pre-existing P0 bugs:**
   - Pack/unpack strided `(i, 0, k)` y-planes in [`src/io/pvti.cxx:298-313`](../src/io/pvti.cxx#L298-L313) and assert seam values in `m2.pvti_multiaxis_np8`.
   - Add `else if (fft == "c2c") kind = FftKind::C2C;` in [`src/python/bindings.h:249-255`](../src/python/bindings.h#L249-L255); fix `mpi4py` `MPI_COMM_NULL` check (`:238-242`).
   - Fix `JointPoreOperator::jacobian()` stale `cached_dv_valid` and guard `precondition()` with `!a.linearized` ([`src/time/JointPoreOperator.cxx:583-628`](../src/time/JointPoreOperator.cxx#L583-L628)); fix `CudaJointPoreOperator` borrowed-view residency & Schur reference validation.
   - Fix `Classical` thermal Green operator denominator to `qx² + qy² + qz²` ([`src/homogenization/thermal/GreenOperator.cxx:139-181`](../src/homogenization/thermal/GreenOperator.cxx#L139-L181)).
   - Fix `PhaseFieldMap::compute()` 1-ULP rounding on both Host and CUDA; fix `PoreMigration::physics_definition()` for `evolve_potential == true`; pass `sample.temperature` in [`src/offline/batch.cxx:901`](../src/offline/batch.cxx#L901); validate `btype`/`symmetry`/`mps`/output finiteness in [`src/materials/MgisLaw.cxx`](../src/materials/MgisLaw.cxx).
   - Reject `len(phases) != 2` and run `validate_coefficients()` on GP models (Host + CUDA) in [`tools/codegen_free_energy.py`](../tools/codegen_free_energy.py); align clamped/unclamped `h(f)` in [`tools/pore_test6_laws.json`](../tools/pore_test6_laws.json).
   - Wrap all `extern "C"` entry points in [`src/coupling/alouette_micro.cxx`](../src/coupling/alouette_micro.cxx) in `try/catch(...)` and check `handle->terminal` first; own/copy `lambda_`/`mu_` in [`IsotropicLaw`](../src/homogenization/mechanics/IsotropicLaw.cxx); cap allocations in [`src/io/png.cxx`](../src/io/png.cxx) and [`src/offline/batch.cxx`](../src/offline/batch.cxx); guard HDF5/PVTI/CLI failures collectively; fix `boundary_pore_run --help`, `BuildStamp.cmake.in`, and `codegen_pore_test6` `mkdir`.
3. **Clean up workspace & urgent doc lies:**
   - Remove the 13+ GB of stale `out_*` dirs and orphaned `.worktrees/`; add `.worktrees/` to `.gitignore`; archive [`HANDOVER_M8.md`](../HANDOVER_M8.md); trim or externalize 56 MB of binaries/tarballs/logs in `docs/evidence/`.
   - Update [`AGENTS.md`](../AGENTS.md) (cut from 129 KB to `<15 KB`, remove false `"GPU not implemented"` claims), update [`docs/DEVELOPMENT_PLAN.md`](DEVELOPMENT_PLAN.md), [`scripts/report_m3.sh`](../scripts/report_m3.sh), and fix [`configureAlouette.sh`](../configureAlouette.sh) vs [`docs/USER_MANUAL.md:51`](USER_MANUAL.md#L51).

### Phase 1 — Build, CI, Test Tiers & Packaging (2–3 weeks)
1. **Fix CMake & portability:** Remove hardcoded `python3.14` and `${CMAKE_BINARY_DIR}/../.spack-env/view/...` from [`CMakeLists.txt`](../CMakeLists.txt) and [`src/python/CMakeLists.txt`](../src/python/CMakeLists.txt); replace `CMAKE_SOURCE_DIR`/`CMAKE_BINARY_DIR` with `PROJECT_*`; honor `BUILD_TESTING`; add `install()`, `AlouetteConfig.cmake`, `SOVERSION`, and `CMakePresets.json` (ASan/UBSan, CUDA arches); replace `reinterpret_cast<void*>(MPI_Comm)` with a portable wrapper; parameterize MPI launcher flags; fix `configureAlouette.sh` `set -euo pipefail` + `nvcc_wrapper` discovery.
2. **Fix CTest & add CI:** Remove all 10 duplicate + 4 triplicate test runs; fix `m3.io_pa`/`m3.report` `LABELS mpi`; fix `gpu.*` vs `LABELS gpu` and `MPIEXEC_EXECUTABLE` guards; fix 8 silent `SKIP -> PASS` scripts (`SKIP_RETURN_CODE 77`); separate `smoke` (`<2 min`), `mpi`, `gpu`, and `nightly` tiers; add `.clang-format`, `.clang-tidy`, and CI pipelines.

### Phase 2 — Kill Sync Storms & De-bloat Architecture (3–5 weeks)
1. **Eliminate GPU & CPU sync/allocation bottlenecks:**
   - Replace per-kernel `cuda_guard` (`88 Allreduce/step`) and per-kernel `exec.fence()` (`74 fences/step`) with stream-ordered launches + single step-boundary status check; remove the 4×/iter `MPI_Allreduce`s in `BoundaryConduction`/`DistributedRealTransform` and `JointPoreOperator`/`CudaJointPoreOperator`; replace `dot_pair(a, b, b)[0]` with single-pass `dot(a, b)`; release/avoid permanent `Field` staging copies.
   - Remove redundant `2*nf` ABM corrector FFTs (Host + CUDA) and `2*nf` `StabilizedSemiImplicit` substep FFTs; cache `LaggedV1` FFTW plans; persist `JointPoreOperator` across steps; precompute `PoreMigration` exp/log intermediates; hoist `FissionGas` `gamma` validation out of cell/GPU loops; use closed-form Sherman–Morrison in `mechanics::GreenOperator`; delete dead `halo_minus_` in `ThermalCell`; add CSE across all codegen paths and move test JSONs out of `free_energies/`.
2. **Refactor monoliths & unify CLI:** Extract shared `HaloExchanger`, `FVOperator2D`, `PCG`, `NewtonKrylov`; split `PoreMigration` and `BoundaryPoreSolver`; decouple `Checkpoint`/`RunManifest` from `StabilizedSemiImplicit`; unify the 4 CLI drivers and expose `--execution`/`--cuda-*` on `fission_gas_run`, `pore_migration_run`, and `boundary_pore_run`.

### Phase 3 — Python Parity, I/O Scalability & Homogenization/MGIS Maturity (4–6 weeks)
1. **Python & packaging:** Add `pyproject.toml` + `.pyi` stubs; add audited `py::gil_scoped_release`; add `mpi4py` comm support on `ThermalCell`/`BoundaryGrid`/`configure_cuda`; expose `MechanicsCell`, `LaminateLaw`, `PhaseFieldMap`, `MgisLaw`, ABM controls, and standalone `Checkpoint`.
2. **Scalable I/O & Homogenization/MGIS:** Binary `.vti`/`.pvti` or parallel HDF5 + XDMF; `.pvd` append/restart mode; ABM history checkpointing; parallel voxel reader; `libpng` (or capped PNG reader); heterogeneous `MechanicsCell` Newton–Krylov + arbitrary loading + field getters; anisotropic thermal conductivity + multi-axis `ThermalCell` halos; per-voxel `T`/ESVs, multi-material RVEs, and ISV checkpointing in `MgisLaw`.

### Phase 4 — Collapse the CUDA Fork into Real Portable Kokkos & Close Validation (6+ weeks)
1. **Unify Host and GPU under `Kokkos::DefaultExecutionSpace`:** Replace the 24 `Cuda*` shadow files and `cufft`/`cuda_runtime_api` lock-in with single-source templated `Kokkos::View` + `KOKKOS_LAMBDA` kernels, single-source generated device+host physics, and backend-selectable heFFTe (`fftw`/`cufft`/`rocfft`), enabling HIP/SYCL portability and halving maintenance surface.
2. **Close `G13` and open physics validations:** Full `build-gpu` `run-ctest` + Compute Sanitizer + multi-GPU scaling + `RESULTS.json`; true 2nd-order IMEX + adaptive `dt`; alias-free dealiasing policy; unblocked cross-code SLOTH `test6` validation (`W01`/`W03`); Stefan front-stall and FissionGas Stage 6.

---

## Addendum — Remediation Status at `bc7ea7c` (2026-12-09)

**How to read this.** Sections 1–4 above are the historical record at `d606a8e` and are deliberately left unedited; several of their statements are now false because the work they demanded was done. This addendum reports what actually changed in the **15 commits `d606a8e..bc7ea7c`** (193 files, +24,050/−11,069), verified by reading HEAD, never from commit subjects.

**Verification boundary.** The per-item verdicts below were first established by *static* reading of HEAD; the build-and-test evidence in the last subsection of this addendum then compiled and ran the tree, and confirms them. Scope of that evidence: **host-only**. This host has no GPU and no CUDA toolkit at all, so no `build-gpu` claim is possible here and `G13` stays untouched. The build also ran with `ALOUETTE_BUILD_PYTHON=OFF` (no `pybind11` available) and without MGIS, and with **gcc 11.4.0** rather than the documented 13.3.0. No timing or scaling claim is made. One gate is version-sensitive: `scripts/check_codegen_baseline.sh` fails on 18 pins under sympy 1.9 but passes under **sympy 1.14.0**, so its verdict depends on the ambient sympy rather than a pin — a latent weakness, not a regression.

### Phase status

| Phase | Verdict at `bc7ea7c` | Note |
|---|---|---|
| 0 — Stop the Bleeding | **~90% closed** | All 7 new M7 P0 bugs and 8 of 9 pre-existing corruption bugs fixed |
| 1 — Build, CI, Test Tiers, Packaging | **~60%** | CMake + CTest + packaging done; CI and linting absent |
| 2 — Sync Storms & De-bloat | **~75%** | The headline pathologies are gone; residual per-iteration collectives remain |
| 3 — Python, I/O, Homogenization/MGIS | **half** | I/O and MGIS advanced substantially; Python parity untouched |
| 4 — Collapse the CUDA Fork, Close `G13` | **not started** | Fork trimmed, not dismantled; branching grew |

### Section 2A — new M7 bugs: all seven closed

| # | Verdict | Evidence at HEAD |
|---|---|---|
| 1 | **FIXED** | `staged.reserve()`/`us.reserve()` before `emplace_back` — [`src/python/solver.cxx:544-552`](../src/python/solver.cxx#L544-L552) |
| 2 | **FIXED** | `py::array_t<double, py::array::c_style \| py::array::forcecast>` — [`src/python/thermalcell.cxx:540`](../src/python/thermalcell.cxx#L540) |
| 3 | **FIXED** | `reset_checkpoint_history()` now precedes the CUDA early `return` — [`src/time/StabilizedSemiImplicit.cxx:1284`](../src/time/StabilizedSemiImplicit.cxx#L1284) |
| 4 | **FIXED** | `apply_update` is no longer wrapped in a collective guard; one step-boundary check remains — [`src/time/StabilizedSemiImplicit.cxx:586-621`](../src/time/StabilizedSemiImplicit.cxx#L586-L621) |
| 5 | **FIXED** | Slab-shape validation now precedes the CUDA branch — [`src/homogenization/mechanics/IsotropicLaw.cxx:177-206`](../src/homogenization/mechanics/IsotropicLaw.cxx#L177-L206) |
| 6 | **FIXED** | `if (model.has_source() && hooks->source == nullptr)` — [`src/time/StabilizedSemiImplicit.cxx:227`](../src/time/StabilizedSemiImplicit.cxx#L227) |
| 7 | **FIXED** | `impl_` guards throw `moved-from object` ([`src/fft/CudaFft.cxx:213-258`](../src/fft/CudaFft.cxx#L213-L258)); `dim` bounded to 1..3 ([`src/models/CudaThermodynamics.tpp:129,173`](../src/models/CudaThermodynamics.tpp#L129)) |
| 8 | **PARTIAL** | `ScalarMap` validated before dispatch, `GreenOperator` buffer/extent checks, `MPI_COMM_NULL` fixed ([`src/python/bindings.h:241-247`](../src/python/bindings.h#L241-L247)); transport incoherence survives — see Phase 4 |

### Section 2B — pre-existing corruption: eight of nine closed

| # | Verdict | Evidence at HEAD |
|---|---|---|
| 1 | **FIXED** | y-planes now packed strided `host(i, 0, k)` and unpacked to `host(i, ny, k)` — [`src/io/pvti.cxx:298-320`](../src/io/pvti.cxx#L298-L320); `test_m2_pvti_multiaxis.cxx` gained 119 lines of seam assertions |
| 2 | **FIXED** | `else if (fft == "c2c") kind = FftKind::C2C;` — [`src/python/bindings.h:257-258`](../src/python/bindings.h#L257-L258) |
| 3 | **FIXED** | `jacobian()` consults `cached_dv_valid`; `!a.linearized` guards both entry points — [`src/time/JointPoreOperator.cxx:603,613,634`](../src/time/JointPoreOperator.cxx#L603) |
| 4 | **FIXED** | `Classical` now divides by `qsq` = `\|q\|²` — [`src/homogenization/thermal/GreenOperator.cxx:164-178`](../src/homogenization/thermal/GreenOperator.cxx#L164-L178) |
| 5 | **FIXED** | `len(phases) != 2` rejected; `validate_coefficients()` now runs before both host and CUDA GP emitters — [`tools/codegen_free_energy.py:265-268,2204-2215`](../tools/codegen_free_energy.py#L265-L268) |
| 6 | **FIXED** | `rho` rewritten in the clamped `s`/`z` fraction pair with derivatives on the clamped branch — [`tools/pore_test6_laws.json:2-9`](../tools/pore_test6_laws.json#L2-L9), [`tools/codegen_pore_test6.py:52,110`](../tools/codegen_pore_test6.py#L52) |
| 7 | **FIXED** | Field 2 is `psi` when `evolve_potential`, and the flag is reported — [`src/models/PoreMigration.cxx:241-257`](../src/models/PoreMigration.cxx#L241-L257) |
| 8 | **STILL LIVE (deliberate)** | `state.temperature = 0.0` with a T0 pin — [`src/offline/batch.cxx:910`](../src/offline/batch.cxx#L910). The ABI now supports `T_LAMBDA`/`T_FEEDBACK`, so the parsed `sample.temperature` is dead by pinning, not by a missing wire |
| 9 | **FIXED** | `btype`/`symmetry` checked, required `mps` enforced, `sigma`/tangent/ESV inputs screened for finiteness — [`src/materials/MgisLaw.cxx:237-251`](../src/materials/MgisLaw.cxx#L237-L251); grew `MultiMaterialMgisLaw` |

### Section 2C — deadlocks, UB, OOM: all seven closed

| # | Verdict | Evidence at HEAD |
|---|---|---|
| 10 | **FIXED** | Strict band plus `fraction <= 0`/`>= 1` clamping replaces the 1-ULP throw, host and CUDA — [`src/homogenization/composite/PhaseFieldMap.cxx:481-500`](../src/homogenization/composite/PhaseFieldMap.cxx#L481-L500) |
| 11 | **FIXED** | 17 of the 18 `extern "C"` entry points are wrapped in `try`/`catch(const std::exception&)`/`catch(...)`; the 18th, `alouette_micro_version`, returns a string literal and cannot throw. Handle-taking functions check `handle->terminal` before their first `refuse()` — [`src/coupling/alouette_micro.cxx:1002-2064`](../src/coupling/alouette_micro.cxx#L1002) |
| 12 | **FIXED** | `IsotropicLaw` owns `Field<double> lambda_` instead of a reference — [`include/alouette/homogenization/mechanics/IsotropicLaw.h:86`](../include/alouette/homogenization/mechanics/IsotropicLaw.h#L86) |
| 13 | **MOSTLY FIXED** | `core::collective_failure` now used in 33 sources, including `Checkpoint`, `pvti`/`Output`, `Anderson`, `BoundaryConduction`, `solver.cxx`, `MechanicsCell`; `potential_theta` joined rank agreement — [`src/time/BoundaryPoreSolver.cxx:119-125`](../src/time/BoundaryPoreSolver.cxx#L119-L125) |
| 14 | **FIXED** | `png.cxx` is libpng-backed with file/inflated/chunk caps; `batch.cxx` streams instead of pre-resizing — [`src/io/png.cxx:35-38,130-131`](../src/io/png.cxx#L35-L38) |
| 15 | **FIXED** | Per-command usage table ([`src/cli/main.cxx:579-585`](../src/cli/main.cxx#L579-L585)); `BuildStamp.cmake.in` uses boolean truthiness |
| 16 | **FIXED** | `std::less<const double*>` for overlap ([`src/fft/RealTransform.cxx:277-278`](../src/fft/RealTransform.cxx#L277)); `isfinite` guards in `Anderson`, `MechanicsCell` spread, `ThermalPhaseField` |

### Sections 3–4 — what moved and what did not

**Closed:** workspace 19 GB → 96 MB; [`AGENTS.md`](../AGENTS.md) 129 KB/1,757 lines → 14,338 B/83 lines with the false "GPU not implemented" claims removed; `docs/DEVELOPMENT_PLAN.md`, [`scripts/report_m3.sh`](../scripts/report_m3.sh) and [`docs/DESIGN_M7_GPU.md`](DESIGN_M7_GPU.md) now state `G13` honestly; whole-tree `fence()` 65 → 24; per-step `MPI_Allreduce` reduced to one step-boundary check, with hot transforms on `forward_unchecked`/`inverse_unchecked` ([`src/time/StabilizedSemiImplicit.cxx:644-654`](../src/time/StabilizedSemiImplicit.cxx#L644-L654)); `dot_pair(a,b,b)[0]` replaced by single-pass `FieldOps::dot`; ABM's `2*nf` corrector FFTs removed; `GreenOperator` on closed-form Woodbury; `LaggedV1`/`JointStep` workspaces persisted; `ThermalCell` `halo_minus_` deleted; `Field` staging released; `FftwLock.h` added; `HaloExchanger`/`FVOperator2D`/`ConjugateGradient`/`NewtonKrylov` extracted; `PoreMigration` split (`.cxx` 1,368 → 268) and `BoundaryPoreSolver` split (`.h` 484 → 295, `.cxx` 853 → 473). Packaging: `install()`/`EXPORT`/`AlouetteConfig.cmake`/`SOVERSION` plus a shipped `FindFFTW3.cmake` and `find_dependency(FFTW3)` so the export names a target instead of a host path, `CMakePresets.json` (6 presets), `BUILD_TESTING` honored, `CMAKE_SOURCE_DIR` 57 → 4, `CMAKE_BINARY_DIR` 37 → 0, MPI launcher flags behind cache vars, `MpiComm.h` wrapper (95 → 2 raw casts in `src/`+`include/`, 12 in tests), `smoke`/`nightly` tiers, 68 `SKIP_RETURN_CODE` properties, `LABELS mpi` fixed on `m3.io_pa`/`m3.report`. I/O and MGIS: binary VTI, parallel HDF5 + XDMF 3.0, `.pvd` append/restart, ABM history checkpointing, parallel voxel reader, `MgisLaw` per-voxel temperature, and heterogeneous `MultiMaterialMgisLaw`.

**Still open at `bc7ea7c`:**

- **Phase 4 is untouched.** 24 `Cuda*` files (5,873 → 5,507 LOC), `#ifdef ALOUETTE_HAVE_GPU` **grew** 123 hits/29 files → 157/33, `Kokkos::Cuda`/`CudaSpace` **grew** 30 → 34 files (a vendor name now leaks into [`src/io/RunManifest.cxx:68`](../src/io/RunManifest.cxx#L68)), zero `Kokkos::DefaultExecutionSpace`, `<cufft.h>` still in [`FieldOps.h:15`](../src/core/FieldOps.h#L15), `CUDA::cudart` still `PUBLIC` ([`src/CMakeLists.txt:165`](../src/CMakeLists.txt#L165)), 20 `friend`s ([`FieldOps.h:91-110`](../src/core/FieldOps.h#L91-L110)), and the three-way transport split survives (`CudaFft` defaults `Staged`, `CudaRealTransform` refuses, `CudaPhysicalRows` always host-stages, `boundary_pore_run` advertises `aware` then throws).
- **`G13` unclosed and unrefuted:** zero `RESULTS.json` anywhere, and these 15 commits added **zero** evidence files; the only recorded `build-gpu` run is `-R`-filtered and exited 8.
- **Python parity:** zero `gil_scoped_release`; no `MechanicsCell`/`LaminateLaw`/`PhaseFieldMap`/`MgisLaw`/`Checkpoint` bindings and no ABM controls; `mpi4py comm=` still only on `Solver`; no `pyproject.toml`, no `.pyi`.
- **CI and linting:** no `.github/`, no `.clang-format`, no `.clang-tidy`; `CMakePresets.json` has no `testPresets` and no CUDA-arch cache var.
- **Test-suite residue:** `m3.report` still re-runs 8 `test_m3_*` binaries (now merely tiered `nightly` + `SKIP_RETURN_CODE 77`); `gpu.host_default`/`runtime.host_default` still execute the same binary; `field.residency` has `LABELS gpu` without the `gpu.` prefix; ~40 entries use `${ALOUETTE_MPIRUN}` unguarded.
- **Deferred refactors:** `PoreMigration.h` 1,175 → 966 LOC; `RunManifest` still takes `StabilizedSemiImplicit&`; C2C inner loop still round-trips per substep ([`src/time/StabilizedSemiImplicit.cxx:592-597`](../src/time/StabilizedSemiImplicit.cxx#L592-L597)); flux slabs still `nf * dim`; only 6 of 16 fixture JSONs moved to `tests/free_energies/`; `sp.sympify()` still used.
- **Residual sync:** one host-blocking fence per Schur iteration ([`src/fft/CudaRealTransform.cxx:330-335`](../src/fft/CudaRealTransform.cxx#L330-L335)) and two collectives per Jacobian/preconditioner call ([`src/time/CudaJointPoreOperator.cxx:416-524`](../src/time/CudaJointPoreOperator.cxx#L416)).
- **Repo hygiene:** `docs/evidence/` still 57 MB with an 8.6 MB tracked `checkpoint.h5`; `HANDOVER_M8.md` still at root; `.gitignore` still lacks `.worktrees/`.

### New findings not in this document

1. **Non-relocatable install — FIXED the same day.** `install(EXPORT AlouetteTargets)` coexisted with a baked absolute `${FFTW3_LIBRARY}` link and a config with no `find_dependency(FFTW3)`, so a static install pinned the build-host Spack view. FFTW3 now resolves through [`cmake/FindFFTW3.cmake`](../cmake/FindFFTW3.cmake) — CMake ships no such module, and upstream's config is unusable here — which carries the documented heFFTe consistency guard and is installed beside `AlouetteConfig.cmake`. `alouette_core` links `FFTW3::FFTW3`, so a static export names `$<LINK_ONLY:FFTW3::FFTW3>` instead of a path. Verified on this host with CMake 3.22 through a provider/consumer pair, and then on the real tree: configure, build, `cmake --install`, and a downstream `find_package(Alouette)` against a **relocated** install tree that resolved `FFTW3_VERSION=3.3.10` and linked `libfftw3.so` (see *Build and test evidence*).
2. **New I/O has no user surface.** `VtiBinary`/`Hdf5Xdmf` and `.pvd` `append`/`restart_time` exist only in C++: no `--format` CLI flag, and [`src/python/output.cxx`](../src/python/output.cxx) binds the 3-argument constructor, so CLI and Python runs always emit ascii.
3. **Dependency without a consumer.** [`spack.yaml`](../spack.yaml) adds `py-scikit-build-core` while no `pyproject.toml` exists, and makes `libpng`/HDF5 hard `REQUIRED` (the tree was previously self-contained).
4. **Version-sensitive gate — CONFIRMED.** `scripts/check_codegen_baseline.sh` falls back to system `python3` and is not sympy-version-pinned: on the real build it fails on 18 pins under sympy 1.9 and passes all three codegen gates under sympy 1.14.0. The gate should pin or verify the sympy version instead of silently trusting whatever `python3` is first on `PATH`.
5. **Two stale doc lines were corrected in this pass** (`AGENTS.md`): the claim that `--execution` flags remain to be added to `fission_gas_run`/`pore_migration_run`/`boundary_pore_run` (they all have them via `cli::Arguments.h`), and the claim that `.vti` is ascii-only because of a "VTK 9.2 limitation" (ascii is now only the default). `src/python/solver.cxx`'s `gather_field` comment claimed `MPI_Gatherv`; the implementation is a serialized `MPI_Send`/`MPI_Recv` loop, now documented as such.

### Build and test evidence (2026-12-09)

The tree was configured, built, installed and consumed on this host — the first compile of `d606a8e..bc7ea7c`. Environment: gcc 11.4.0, CMake 3.22.1, OpenMPI 5.0.8, Kokkos 4.6.01 (`+openmp ~cuda`), heFFTe 2.4.1 (`~cuda+fftw`), FFTW 3.3.10 (`+mpi+openmp`), HDF5 1.14.6 (`+mpi`), nlohmann-json 3.11.3 — from a purpose-built Spack environment of 50 packages rooted outside `/home` (which is full). `ALOUETTE_WITH_GPU=OFF`, `ALOUETTE_BUILD_PYTHON=OFF`, no MGIS.

| Step | Result |
|---|---|
| Configure | Clean. `-- Found FFTW3: …/fftw-3.3.10…/lib/libfftw3.so (found version "3.3.10")`. The `FFTW3_INCLUDE_DIR-ADVANCED:INTERNAL` cache entry proves the new `FindFFTW3.cmake` ran, not the `FFTW3Config.cmake` shipped inside the same Spack prefix |
| Build | `libalouette_core.a` (5.3 MB), the `alouette` CLI and 130 test binaries; no diagnostic blocked it under gcc 11.4.0 |
| Tests | `ctest -j8` → **284/284 passed, 0 failed** (770 s), including 109 `mpi` and 16 `nightly`. Under the ambient sympy 1.9 the three codegen gates fail; with sympy 1.14.0 on `PYTHONPATH` all three pass — the failure is the sympy version, nothing else |
| Install + consume | `cmake --install` yields `lib/cmake/Alouette/{AlouetteConfig,AlouetteTargets,FindFFTW3}.cmake`; the export carries `$<LINK_ONLY:FFTW3::FFTW3>` and **no** build-host path. A downstream project configured against a **relocated** copy of that tree, resolved `FFTW3_VERSION=3.3.10` through `find_dependency(FFTW3)`, linked `libfftw3.so`, and ran |

**What this does not establish:** anything GPU (no device or CUDA toolkit on this host, so `G0`–`G12` were not exercised and `G13` remains open), the Python bindings, MGIS, any `>=1024`-rank or multi-GPU scaling number, or any timing claim — `RESULTS.json` is still absent.

### Recommended next action

Phase 0 is done and Phase 2 delivered its headline wins; what remains is concentrated in two decisions rather than in bug-fixing. **Either commit to Phase 4** — one `Kokkos::DefaultExecutionSpace` source replacing the 24 `Cuda*` files and the `cufft`/`cuda_runtime_api` lock-in, which is the only route to HIP/SYCL and to halving the maintenance surface — **or retire it from the plan explicitly**, and accept the fork as the GPU architecture of record. Either way, `G13` closure with real evidence (full `build-gpu` `run-ctest`, Compute Sanitizer, `RESULTS.json`) gates every GPU claim the project makes and should be settled before any further GPU feature work.

---

## Addendum — G13 Single-GPU Qualification on `build-gpu/` (2026-12-14)

**Status:** Single-GPU `G13` qualification is now **closed** on `build-gpu/` (`ALOUETTE_WITH_GPU=ON`, NVIDIA Quadro GV100, driver `580.178.04`, CUDA `12.9.1`, `g++` `11.4.0`, Kokkos `4.7.04`, heFFTe `2.4.1`, OpenMPI `4.1.8`, Python `3.15.2`) in [`docs/evidence/gpu_2026-12-14/G13_QUALIFICATION.md`](evidence/gpu_2026-12-14/G13_QUALIFICATION.md) and [`RESULTS.json`](evidence/gpu_2026-12-14/RESULTS.json).

- **Test bug caught and fixed:** Running the Python suite in `build-gpu/` exposed a regression in [`tests/python/checkpoint_integration.py`](../tests/python/checkpoint_integration.py) introduced in `bc7ea7c` (when `ALOUETTE_BUILD_PYTHON=OFF`): it passed `allow_timestep_change=True` on an ABM solver whose `dt=0.01` matched the checkpoint. Switching that leg to a `dt=0.02` ABM solver (`abm_dt`) fixed `m8.checkpoint_integration`.
- **Verified post-edit suite (`build-gpu/`):** `./scripts/check_docs.sh` (Doxygen 1.9.1, 0 warnings), `./scripts/check_codegen_baseline.sh` (`sympy 1.14.0`, 16 declarations), `./scripts/check_fission_gas_baseline.sh`, and **403/403** CTest entries passed (`239/239` Phase 1 `-LE mpi` in `282.21 s` + `164/164` Phase 2 `-L mpi` in `1114.18 s`, `0` skipped, including `91/91` `gpu`-labeled and `312/312` Host-selected tests).
- **Compute Sanitizer (`2025.2.1.0`):** **93/93** runs passed with `0` errors and `0` hazards (`40/40` single-rank `memcheck` with `OMPI_MCA_opal_cuda_support=false --target-processes application-only`, `11/11` `mpiexec -np 2` `memcheck` with `--report-api-errors=no`, `14/14` `initcheck`, `14/14` `racecheck`, `14/14` `synccheck`).
- **Benchmarks & GPU memory:** Measured `gpu_field_benchmark`, `gpu_step_benchmark` (e.g. `1024^2 r2c` `140.73x`, `128^3 c2c` `140.53x` vs 24-thread Host, `max_abs_error <= 1.83e-15`), `gpu_cell_benchmark` (`512^2` thermal `93.1x` / elastic `119.7x` vs 8-thread Host), and `cudaMemGetInfo` lifecycle (`1024^2` CH `+214 MiB`, `400x2400` `JointTest6` `+1830 MiB`, `0 MiB` leak after destruction).
- **Still open / deferred:** Phase 4 portable `Kokkos::DefaultExecutionSpace` unification (24 `Cuda*` shadow files remain), `boundary_pore_run --cuda-transport aware` refusal, separate-device/multi-GPU scaling, `>=1024`-rank weak scaling, and MGIS on GPU (Host-only).

---

## Addendum — Phase 4 Portable Kokkos Unification Closed (2026-12-14)

**Status:** Phase 4 (`Kokkos::DefaultExecutionSpace` unification) is **closed** and merged into `main` (`55d88ab..f93b2a9`).

- **Zero `Cuda*` files in `src/`** (down from 23) and **zero `Kokkos::Cuda` / `Kokkos::CudaSpace` in `src/` and `include/`** (down from 34 files).
- **Vendor lock-in isolated to two private shims:** `src/core/DeviceRuntime.cxx` (`<cuda_runtime_api.h>`) and `src/fft/BatchedR2C.cxx` (`<cufft.h>`); `CUDA::cudart` moved from `PUBLIC` to `PRIVATE`; `FieldOps.h` dropped `<cufft.h>` and all 20 `friend` declarations in favor of a single internal `FieldAccess` friend on `Field<T>` using `Kokkos::complex<double>`.
- **Single-source codegen & FFT:** Eliminated all separate `cuda_free_energy_*.cxx`, `cuda_*_registry.cxx`, and `cuda_fission_gas_*.h` generated companions; unified periodic `FieldFft` (`heFFTe`) and distributed `FieldRealTransform` / `DevicePhysicalRows` with `Staged`/`Aware` MPI transport; added backend-neutral `Device` C++/CLI/Python APIs with `Cuda` compatibility aliases.
- **Verification (`build-gpu/` on GV100):** `403/403` CTest passed (`239/239` Phase 1 `-LE mpi` + `164/164` Phase 2 `-L mpi`), `4/4` Compute Sanitizer `memcheck` spot checks clean, `./scripts/check_docs.sh` warning-clean, `./scripts/check_codegen_baseline.sh` and `./scripts/check_fission_gas_baseline.sh` PASS, and Host-only `build/` verified. HIP/SYCL hardware runs and multi-GPU / `>=1024`-rank scaling remain unqualified until tested on target hardware.
