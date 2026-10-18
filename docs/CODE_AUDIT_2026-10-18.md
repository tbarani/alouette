# Independent code audit — 2026-10-18

## Audit identity and limitations

- Repository: `tbarani/alouette`.
- Audited commit: `5aa807ea83eff69b77f89ac37ef42b853aee909d`.
- Author: Perplexity AI assistant, at the repository owner's request.
- Method: read-only source inspection plus independent rational-arithmetic and NumPy probes. The repository was NOT compiled or executed during this audit.
- Status: findings are open recommendations, not implemented fixes. Severity is an audit assessment, not a runtime qualification.
- Resolution: entries land in the **resolution log at the end** of this file as findings close; the body above stays the point-in-time record and is not rewritten.
- This report supplements, and does not replace, `CODE_AUDIT.md`. Statements in the earlier report describe its own historical scope and evidence.

Reviewed areas: core field/runtime/grid implementation, FFT backend, both time integrators, thermal phase-field model, checkpoint reader/writer, Python solver/runtime bindings, composite phase-field mapping, build configuration, and selected tests. Large retrieved files were truncated: the mechanics and thermal homogenization drivers and thermodynamic generator received partial review. Image parsers, constitutive adapters, all tests, and the complete generated-model execution paths were not exhaustively audited.

File links below are pinned to the audited commit. Locations identify functions or symbols; exact line numbers are deliberately not asserted. Repository comments and commit messages describing passing tests were not treated as independently verified results.

## Executive summary

Twelve actionable findings were identified: six high and six medium. The principal numerical risks are decomposition-dependent omission of 3D gradient components, loss of discrete enthalpy conservation through aliased chain-rule products, and incorrect Adams–Bashforth coefficient selection and values.

| ID | Severity | Finding | Evidence |
| --- | --- | --- | --- |
| F01 | High | Derivative dimensionality depends on local slab depth | Source defect |
| F02 | High | Expanded thermal transport is not discretely conservative | Source analysis and independent NumPy reproduction |
| F03 | High | Predictor-order selection is off by one | Source defect |
| F04 | High | AB5 coefficient fails constant-forcing consistency | Exact rational arithmetic |
| F05 | Medium | Timestep changes retain incompatible history | Source control-flow analysis |
| F06 | Medium | Corrector source time is wrong during substeps | Source defect |
| F07 | High | Rank-local exceptions can strand peers in collectives | Source control-flow analysis; MPI reproduction pending |
| F08 | High | HDF5 attribute readers assume scalar shape without validation | Memory-safety analysis; sanitizer reproduction pending |
| F09 | Medium | Rejected restart can mutate live state | Source defect |
| F10 | Medium | Python array dimensions are accessed before rank validation | Binding analysis; runtime reproduction pending |
| F11 | Medium | Runtime guard accepts finalized MPI | Lifecycle analysis; runtime reproduction pending |
| F12 | Medium | Build configuration embeds local Python paths and incompletely enforces HDF5 requirements | Configuration review; clean-environment build pending |

## F01 — High: physical dimensionality depends on local decomposition

Source: [StabilizedSemiImplicit.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/time/StabilizedSemiImplicit.cxx), constructor and `compute_derivs()`.

The constructor assigns `derivs_.dim = (nz > 1) ? 3 : 2`, where `nz` is the backend's LOCAL slab depth. A globally 3D run with one z-plane per rank therefore allocates only x/y gradients. Uneven slabs can make dimensionality differ between ranks. The Laplacian still includes z-wavenumbers, while gradient contractions omit the z contribution.

Affected paths include derivative-taking models such as `ThermalPhaseField`, whose chain-rule terms use `d.dim`. Constant-coefficient models that do not request derivatives do not exercise this defect.

Remediation: derive dimensionality from `grid_.Nz`, not local `nz`. Add a variable-coefficient 3D fixture with nonzero z-gradients, and compare serial, one-plane-per-rank, and uneven decompositions. Establish full-field and conservation agreement within justified tolerances.

## F02 — High: chain-rule thermal transport can change total enthalpy

Sources: [ThermalPhaseField.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/models/ThermalPhaseField.cxx), derivative-taking `explicit_rhs()`; [StabilizedSemiImplicit.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/time/StabilizedSemiImplicit.cxx), `compute_nhat()`.

The pointwise expansion `alpha * lap(T) + grad(alpha) . grad(T)` equals `div(alpha grad(T))` continuously, but the sampled pseudospectral expansion is not automatically discretely conservative. Aliasing can put a nonzero value into the zero mode. Filtering the nonlinear spectrum afterward does not remove an already aliased DC contribution. The implicit reference Laplacian has zero DC and cannot cancel it.

Independent reproduction: periodic length `2*pi`, `phi = 0.5 + 0.2*cos(6*x)`, `H = cos(6*x)`, `cp = 1`, latent heat zero, `alpha_alpha = 2`, `alpha_beta = 1`. A constant positive offset may be added to H without changing this transport calculation. Mode 6 lies inside the configured cutoff for all grids below. The 1D fixture embeds in the 2D solver by remaining constant along y.

| Grid points along x | Mean expanded RHS | Mean flux-form RHS |
| --- | --- | --- |
| 24 | 0.28799999999999787 | 0.0 |
| 48 | 0.0 | 0.0 |
| 96 | 5.92e-16 | -7.40e-16 |

These are independent NumPy evaluations of the retrieved expressions, NOT C++ solver measurements. They demonstrate the structural counterexample; a repository regression is still required.

Remediation: introduce a conservative flux-divergence path: recover T, compute its spectral gradient, form `J = alpha * grad(T)`, then apply spectral divergence. The divergence's zero mode is zero by construction. Product accuracy still requires an appropriate aliasing policy. Do not rely solely on post-step mean correction, which can hide an incorrect operator. Audit generated variable-mobility transport separately for the same failure class.

Reproduction, requiring Python and NumPy:

```python
import numpy as np

for N in (24, 48, 96):
    x = 2 * np.pi * np.arange(N) / N
    k = np.fft.fftfreq(N, 1 / N)
    def grad(u):
        return np.fft.ifft(1j * k * np.fft.fft(u)).real
    def lap(u):
        return np.fft.ifft(-k * k * np.fft.fft(u)).real
    phi = 0.5 + 0.2 * np.cos(6 * x)
    H = np.cos(6 * x)
    alpha = 1 + phi * phi * (3 - 2 * phi)
    alpha_prime = 6 * phi * (1 - phi)
    expanded = alpha * lap(H) + alpha_prime * grad(phi) * grad(H)
    conservative = grad(alpha * grad(H))
    print(N, expanded.mean(), conservative.mean())
```

## F03 — High: predictor-order selection is off by one

Source: [AdamsBashforthMoulton.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/time/AdamsBashforthMoulton.cxx), `apply_update()` and `kBeta`.

The code computes `order = min(dt_changed ? 0 : hist_len_, pred_order_)`, indexes `kBeta[order]`, and includes history through `i <= order`. Row zero is AB1. With mature history, requested orders 1, 2, 3, 4, 5 select AB2, AB3, AB4, AB5, AB5 respectively. Startup can hide this because it initially selects row zero.

Remediation: distinguish term count from row index, for example `terms = dt_changed ? 1 : min(hist_len_ + 1, pred_order_)`, `row = terms - 1`, and iterate over `i < terms`. Test each requested order directly against an independent recurrence, not just convergence ratios or differing final outputs.

## F04 — High: AB5 constant-forcing inconsistency

Source: [AdamsBashforthMoulton.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/time/AdamsBashforthMoulton.cxx), `kBeta`.

The first AB5 coefficient is `190/720`, rather than `1901/720`. The implemented row sums to `-991/720`, not one. For `L = 0` and constant `N = 1`, the mature predictor increments by approximately `-1.376388889*h` instead of `+h`. F03 exposes this row for requested order 4 as well as 5.

Exact reproduction:

```python
from fractions import Fraction as F
row = [F(190, 720), F(-2774, 720), F(2616, 720),
       F(-1274, 720), F(251, 720)]
assert sum(row) == F(-991, 720)
assert sum([F(1901, 720)] + row[1:]) == 1
```

Remediation: correct the coefficient; add coefficient-sum and polynomial-forcing checks for every supported order. Revalidate affected ABM reference results rather than merely updating expected outputs.

## F05 — Medium: timestep changes retain incompatible history

Source: [AdamsBashforthMoulton.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/time/AdamsBashforthMoulton.cxx), `apply_update()`.

A change in h triggers an AB1 predictor for one update but does not reset `hist_len_`. Higher-order predictors can then reuse samples with old spacing. Higher-order correctors can use incompatible history during the changed-step update itself. A single fallback update is not sufficient for arbitrary multistep order.

Remediation: either use variable-step coefficients based on actual history times, or discard incompatible history and ramp up using new-spacing samples. Test timestep and substep-count changes for every supported order, including active correctors.

## F06 — Medium: correctors use the wrong stage time

Sources: [AdamsBashforthMoulton.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/time/AdamsBashforthMoulton.cxx), `apply_update()`; [StabilizedSemiImplicit.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/time/StabilizedSemiImplicit.cxx), `step()` and `advance()`.

The base driver evaluates the explicit term at its supplied stage time t. The ABM corrector instead calls `compute_nhat(time_ + h)`, where `time_` remains the outer-step start throughout substeps. Starting at 1.0 with four substeps of 0.1, corrector source times should be 1.1, 1.2, 1.3, 1.4; the implementation uses 1.1 every time. Direct `advance(h, t)` calls with t different from `time_` are also inconsistent.

Remediation: pass stage time into the update hook, or store it explicitly. Add a time-dependent manufactured source with active correctors and multiple substeps.

## F07 — High: rank-local refusals are not collective-safe

Concrete source: [PhaseFieldMap.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/homogenization/composite/PhaseFieldMap.cxx), `compute()`.

The local phase-value scan throws immediately on a non-finite value. If only one rank finds an invalid voxel, peers may enter the collective FFT while that rank unwinds. Later local validation followed by reductions has the same risk. Similar patterns need checking in slab validation and checkpoint operations.

This is library-induced divergence even when the caller correctly invokes the same operation on every rank. Actual timeout behavior was not executed in this audit.

Remediation: collect local validation status, reduce it over the communicator, then throw consistently on all ranks before the next collective. Define an explicit policy for unrecoverable collective failures. Add timeout-protected tests with an invalid value on exactly one rank; verify that all ranks terminate promptly rather than hang.

## F08 — High: HDF5 attribute readers trust scalar shape

Source: [Checkpoint.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/io/Checkpoint.cxx), `read_int_attr()`, `read_double_attr()`, `read_string_attr()`.

Numeric readers pass a single scalar address to `H5Aread()` without first checking the attribute dataspace or element count. A malformed multi-element attribute can therefore write beyond the scalar destination. The string reader similarly assumes one string pointer. This is a malformed-file memory-safety issue, not a demonstrated failure for checkpoints produced normally by the writer. A sanitizer-based C++ reproduction remains required.

Remediation: validate scalar dataspace, element count, and compatible type before reading. Bound metadata counts; validate dataset ranks and dimensions independently of root attributes; reject non-finite domain lengths and times. Include corrupted/external HDF5 fixtures under AddressSanitizer, with collective-safe failure handling.

## F09 — Medium: restart is not transactional

Sources: [StabilizedSemiImplicit.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/time/StabilizedSemiImplicit.cxx), `load_checkpoint()`; [Checkpoint.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/io/Checkpoint.cxx), `read_checkpoint()`.

Datasets are read into live solver fields before the model-name check. A wrong-model file can overwrite the fields and then throw, leaving the old clock with new data. A later-dataset failure can leave partially restored state. Model-name equality also does not establish parameter equality: differently parameterized thermal models share the name `thermal_phase_field`.

Remediation: validate metadata before mutation, load into temporary fields, and commit fields and clock only after complete success. Record a model/configuration fingerprint and provide an explicit override for intentional parameter-changing restarts. Verify that rejected loads preserve every field, clock, and integrator history.

## F10 — Medium: Python input rank is checked too late

Source: [src/python/solver.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/python/solver.cxx), `set_field()`.

The binding accesses `u.shape(0)`, `u.shape(1)`, and `u.shape(2)` before checking `u.ndim()`. Scalar, 1D, or 2D arrays can access nonexistent shape entries before the later `unchecked<3>()` dimensionality check. The exact runtime manifestation was not measured.

Remediation: require `u.ndim() == 3` before accessing any shape component. Test scalar, 1D, 2D, 4D, non-contiguous, and valid inputs; invalid inputs must raise a deterministic Python exception without modifying the field.

## F11 — Medium: initialized is not equivalent to usable MPI

Sources: [src/python/module.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/python/module.cxx), `require_init()`; [Runtime.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/core/Runtime.cxx), `init()`.

The Python guard checks only `MPI_Initialized`, not `MPI_Finalized`. After successful owned finalization, rank/size calls can pass that guard and invoke communicator operations on finalized MPI. The C++ initialization path also needs to detect externally finalized MPI, which its internal owned-teardown flag does not represent. MPI initialization alone does not establish that Kokkos is alive for constructing solver storage.

Remediation: require initialized AND not finalized MPI, validate required Kokkos state, and exercise owned and externally managed runtime lifecycle cases in subprocess tests.

## F12 — Medium: environment-specific build discovery

Source: [CMakeLists.txt](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/CMakeLists.txt).

Python include/library cache values are forcibly set to checkout-local `.spack-env/view` paths for Python 3.14, before the Python-binding option is tested. Development-module discovery is unconditional, even for the nominal C++-only configuration. This overrides user configuration and entangles interpreter-only code generation with binding development requirements.

The project also requests the HDF5 C component while enabling only CXX, and sets parallel HDF5 as a preference without explicitly rejecting a serial HDF5 result, despite MPI-specific HDF5 calls in the implementation. The exact configure failure depends on the environment and was not reproduced here.

Remediation: discover the code-generation interpreter separately; discover Python development components only when bindings are enabled; remove forced version-specific paths; enable C where needed for HDF5 discovery; and enforce parallel HDF5 explicitly. Test bindings ON/OFF in a clean environment outside the original checkout-local Spack view.

## Verification gaps observed in inspected tests

- [test_abm.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/tests/test_abm.cxx) checks first-order convergence and differing outputs, but neither proves correct coefficient-row selection. Its exercised configurations omit requested orders 4 and 5.
- [test_checkpoint.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/tests/test_checkpoint.cxx) describes bit-for-bit restart, but the inspected comparison uses aggregate signatures with a tolerance. That is not a full-field byte-equality test. This observation does not claim that no other repository test checks byte equality.
- [test_latent_stability.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/tests/test_latent_stability.cxx) verifies useful analytic identities, but some reported historical stability outcomes are printed constants rather than outcomes rerun by that test. Keep recorded evidence distinct from executable regression checks.

## Additional concerns, not included in the twelve-finding count

1. Finite-value validation is inconsistent: grid positivity checks accept positive infinity, while the integrator constructor's `dt <= 0` check accepts NaN. Validate finiteness explicitly.
2. Some FFT rank-ceiling and MPI transfer products use signed `int` arithmetic. Introduce checked wide arithmetic and an explicit large-count policy.
3. The variable-mobility parser samples 1,001 points for positivity and maximum estimation. Sampling cannot prove interval-wide positivity or locate every narrow maximum. Its declared validation/stability contract should reflect that limitation.
4. GPU support is explicitly unfinished in `Field.h`. Device copying, mirror ownership, execution spaces, and host/device access require a separate audit before qualification; this is a documented limitation, not a newly discovered missing feature.

Relevant sources: [SpectralGrid.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/core/SpectralGrid.cxx), [HeffteBackend.cxx](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/src/fft/HeffteBackend.cxx), [codegen_free_energy.py](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/tools/codegen_free_energy.py), [Field.h](https://github.com/tbarani/alouette/blob/5aa807ea83eff69b77f89ac37ef42b853aee909d/include/alouette/core/Field.h).

## Remediation and acceptance sequence

1. Fix F01, F03, F04 with small, independent regression tests.
2. Add the F02 conservation counterexample and implement conservative transport; audit analogous generated operators.
3. Repair timestep-history and corrector-time handling.
4. Make rank-local validation and collective failures coordinated.
5. Harden checkpoint parsing and make restoration transactional.
6. Repair Python input/runtime guards and portable dependency discovery.
7. Run the full suite under sanitizers and across intentionally adverse decompositions, including uneven and one-plane local slabs. Revalidate physical results affected by numerical changes.

Preserve the existing architecture unless evidence establishes that a change is necessary. Do not update numerical gold values merely to make tests pass. Each fix should demonstrate the old failure, the corrected invariant, and relevant physics regressions. No performance, GPU, cluster-scale, or complete-suite qualification is claimed by this report.

## Resolution log

Entries land here as findings close, each with its measured evidence. The body
above is the point-in-time report and is not rewritten.

- **F10 (Python input rank checked too late) — CLOSED (2026-10-18).**
  `set_field` now rejects `ndim() != 3` as its FIRST validation, before any
  shape access. Measured pre-fix (pybind11 3.0.4, this toolchain): 0/1/2-D
  inputs raised the undocumented `IndexError: invalid axis` (pybind11 3.0.4
  bounds-checks `shape()`; older versions would read past the shape array —
  the structural memory-safety concern stands even though this toolchain's
  manifestation is deterministic), and a 4-D input slipped past the shape
  check into `unchecked<3>()` with a message that never named the rank
  problem. Post-fix: all four ranks raise `ValueError` naming the expected
  3-D shape, the field is snapshot-verified UNCHANGED after each refusal, and
  a valid non-contiguous 3-D input still round-trips (gate:
  `m8.binding_contract`, 40 checks).
- **F11 (initialized is not usable MPI) — CLOSED (2026-10-18).** Measured
  pre-fix: `alouette.rank()` after an owned teardown **aborted the MPI job**
  (`MPI_Comm_rank` after `MPI_FINALIZE`), `rank()` after a foreign-MPI
  finalize silently returned 0, and `init()` on externally finalised MPI
  silently succeeded. Post-fix: `Runtime::usable()` (MPI initialised AND not
  finalised, Kokkos alive) backs one `require_init` guard whose message
  covers both dead states truthfully (never initialised vs finalised/torn
  down); `Runtime::init` refuses externally finalised MPI and externally
  finalised Kokkos before touching Kokkos. New subprocess cases (f)/(g)/(h)
  in `m8.embedding_contract` (8 cases total); the existing "MPI not
  initialised" message is byte-identical. The same guard covers
  OutputSeries/ThermalCell/`VoxelStructure.to_lambda`/Solver.

- **F01 (derivative dimensionality from the local slab) — CLOSED
  (2026-10-18).** `derivs_.dim` now reads the GLOBAL `grid_.Nz`. The
  regression gate (`thermal.phase_field_3d_1` / `_4`) runs a 3D
  ThermalPhaseField fixture (3x conductivity contrast, latent heat) on
  32x32x4 at np=1 and np=4 (one z-plane per rank, asserted) against anchors
  measured from the fixed serial run; the pre-fix np=4 run misses them by
  4.4e-05..7.5e-01 across the 11 signatures. Measurement corrected the
  first draft of the fixture: np=2 on Nz=2 is BLIND — the only non-DC
  z-mode is the Nyquist mode, whose sampled first derivative vanishes
  identically, so the dropped terms were exactly zero and the gate would
  not have failed before the fix. Recorded in the test header; the F01
  tooth is the np=4 leg.
  Residual (recorded, not exercised): the audit's remediation also names
  UNEVEN decompositions (for example np=3 on Nz=4, slab depths 2/1/1). The
  gate covers np=1 and np=4 at 32x32x4 with one z-plane per rank, asserted.
  The fix is dimension-global, so uneven slabs are covered by construction;
  a dedicated uneven-slab leg remains an optional future addition.

- **F03 (predictor-order selection off by one) — CLOSED (2026-10-18).**
  Row index `min(hist_len, order - 1)`: requested order k selects ABk.
  The new recurrence test compares the solver against an INDEPENDENT
  reference recurrence whose AB/AM weights are derived by Lagrange
  integration at runtime (never copied from the production tables);
  pre-fix mismatches 9.6e-04..2.6e-01 across requests 1..5, post-fix
  <=1.75e-15 (tol 1e-12). The semantics change moved the pre-existing
  RECORDED (not gated) MMS error figures; the gated first-order-ratio and
  wired-history checks still pass.

- **F04 (AB5 first coefficient) — CLOSED (2026-10-18).** 190/720 ->
  1901/720 (the row now sums to exactly 1). The constant-forcing ladder
  (orders 1..5, mature history) fails pre-fix at orders 4 and 5 by
  2.376389e-01 per step — exactly the -991/720 row, now exposed by F03 for
  request 4 as well as 5 — and passes post-fix at <=3.61e-16 (tol 1e-13).

- **F05 (incompatible history across step changes) — CLOSED (2026-10-18).**
  A step-size or substep-count change now DISCARDS the history and ramps
  from new-spacing samples (the audit's second remediation option); the
  changed step's corrector is consequently capped at AM2 (spacing
  consistent). New dt-change/substeps-change cases with the corrector
  active; pre-fix mismatches 3.1e-04..4.7, post-fix <=7.6e-15 (tol 1e-12).

- **F06 (corrector source time during substeps) — CLOSED (2026-10-18).**
  The stage time is threaded through `apply_update(h, t)`; the corrector
  evaluates `compute_nhat(t + h)` (stage end), so every substage sees its
  own time. New substep cases (substeps=4, AM1 and AM2) plus a direct
  `advance(h, t != time_)` case; pre-fix AM1 1.8e-01 / AM2 9.1e-02 /
  direct-advance 0.0805-vs-3.6968, post-fix <=5.6e-17 (AM2 exactly 0).

- **Additional concern 1 (finiteness validation) — PARTIALLY CLOSED
  (2026-10-18).** The integrator refuses non-finite `dt` (constructor and
  `set_dt`; `dt <= 0` previously accepted NaN and `dt > 0` accepted +inf),
  and `SpectralGrid` now refuses non-finite domain lengths (the message
  already claimed "positive and finite" while +inf slipped through and
  silently degenerated the wavenumber table). The other additional
  concerns (signed-int FFT count arithmetic, the mobility sampler's
  declared contract, the GPU audit) remain open.

- **Integration evidence.** After the above, the full default suite is
  **143/143** (102 serial + 41 mpi; the two new 3D entries included), the
  touched TUs build warning-clean, and Doxygen stays warning-clean.

- **F02 (aliased chain-rule transport is not discretely conservative) —
  CLOSED (stages 1 + 2, 2026-10-18).**
  The flux-divergence path (`J = alpha grad T`, spectral divergence; k=0
  exactly zero for any aliasing) is implemented behind the optional
  `Model::has_flux`/`flux_density` hook (non-pure, throwing default; post-`P_a`
  contract; byte-identical null path) and `ThermalPhaseField` is converted.
  New gate `thermal.flux_conservation` permanently carries the expanded form
  as an in-test assembly — `0.288` at Nx=24 (repr. to 5.9e-15), roundoff at
  Nx>=48 — plus the operator-level leg (5.4e-13, 119x margin), the
  structural-zero solver drift (1e-18..3.4e-17; 292x margin), matched-alpha
  invariance and the D2/D8 refusals. Pre-conversion capture: first-step
  solver drift exactly `dt * 0.288`. The D-DEMO-2 prediction (the Stefan D5
  audit improves) was REFUTED and recorded (+6.7e-8 rel on the resolved
  fixture — the folded DC was already negligible there; the structural win is
  the marginal-grid demonstration). CASE 2 rewritten (old check collapses by
  construction); CASE 1/3/4/5 pin-identical; the 3D F01 gate's drift pin
  tightened 1e-3 -> 1e-12. Suite: 144/144. Design and full outcome:
  `docs/DESIGN_THERMAL_FLUX_TRANSPORT.md` §10.
  **Stage 2 (2026-10-18):** the generated variable-mobility path
  (`gp_varmob`) converted by the code generator (flux
  `J_c = M(phi) grad mu(phi, c)`; density `-Dref lap c`); the
  constant-mobility emission is BYTE-IDENTICAL and the baseline re-record
  moved exactly the two `free_energy_gp_varmob` hashes. `m3.varmob`
  restructured: density pinned EXACTLY (tolerance 0), per-component flux vs
  independent transcriptions, the old conservation identity demonstrated as
  `0 = 0` and replaced by the structural `|delta mean(c)| <= 1e-14`; mass
  drift now `1.1e-15` (`sp03_variable_mobility` row `pass`, `error_Linf
  2.1e-17`); `m3.*` 12/12, `m3.varcoeff`/`m3.reference_split` pin-identical.
  Recorded finding: the conversion retired an incidental transcription tie
  (the old mean identity was nonlinear in the derivatives and had caught a
  wrong hand-transcribed `lap c` at 3.7e-6; the framework derivative side
  stays gated by `m3.varcoeff`, green).

- **F07 (rank-local refusals before collectives are not collective-safe) —
  CLOSED (2026-10-18).** New `core::collective_failure(local_ok, message,
  comm)`: allreduce the failure flags, rank-min to the FIRST failing rank,
  broadcast its message — returns "" when every rank passed, otherwise the
  byte-identical `"rank N: <message>"` on every rank; the caller then throws
  its own type uniformly, before the next collective. The policy and its
  BOUNDARY (post-collective/unrecoverable failures and object-lifecycle
  misuse are not converted — recorded, not papered over) are documented in
  the header. Converted: `PhaseFieldMap`'s constructor (extents + the pair)
  and `compute()` (slab shape + the non-finite scan), one gate each before
  the first collective; null-comm, moved-from and band-pass refusals stay
  local with recorded reasons. Measured pre-fix: the one-rank-NaN scenario
  HANGS (exit 124 under `timeout 30` — the failing rank unwinds while its
  peer sits in `fft_->forward`); post-fix every rank catches the identical
  `rank 0: …` message. New gates: `runtime.collective_validation` (np=2) and
  `_1` (TIMEOUT 120, LABELS mpi). The read-only sweep covered the five
  target sites (cells, integrator ctor, checkpoint, writers); the
  "already-safe" refusals split into products of a preceding reduction
  (both reference midpoints, the tangent-spread check), metadata/gathered-
  array decisions (checkpoint read side — its own F07 comment; pvti
  post-exchange), and no-communicator cases. Recorded candidates: the
  ctor-check family (ThermalCell / MechanicsCell / StabilizedSemiImplicit —
  one-gate sketches, caller-bug-reachable), the mid-schedule refusals
  (Newton pivot, `IsotropicLaw` voxel re-validation, a derived provider
  failing at frame k — per-iteration gate or deferred latch), and the
  sharpest remaining instance, `OutputSeries`' rank-0 `create_directories`
  failure before the `MPI_Barrier` (genuinely rank-local and
  filesystem-dependent) — **CONVERTED in the follow-up micro-lane**: the
  ctor's mkdir and `write()`'s per-rank derived-provider Booleans now go
  through `collective_failure` before the barrier / the writer; the new gate
  cases 6 and 7 measured the pre-fix HANGS (exit 124 — the peer blocked in
  the ctor's `MPI_Barrier` and in the `.pvti` Allgather respectively) and
  post-fix every rank throws the identical `rank 0: …` message. The ctor's
  argument checks and `write()`'s empty-fields check stay local (the
  recorded SPMD boundary). Amusingly instructive: the follow-up lane's own
  FIRST conversion had the success path unsanitised (`local_ok` initialised
  from the rank), so a VALID np>1 series would have thrown `"rank 0: "` —
  case 7's ctor caught it before landing; the gate is correct only when the
  success path passes too. The Checkpoint write side records its
  determinism argument (doc-only).

- **F12 (environment-specific build discovery) — CLOSED (2026-10-18).** The
  root CMake no longer forces checkout-local view paths before the binding
  option is tested: the option comes first; `Python3` discovery
  (Interpreter + Development.Module, one call — the measured constraint) and
  pybind11 live inside it; the `.spack-env/view` seeds are now a
  binding-scoped, `if(EXISTS ...)`-guarded, NON-FORCE fallback (measured: a
  plain non-FORCE seed reproduces the forced cache values exactly and the
  module builds and imports; an explicit operator `-D` is no longer silently
  overridden — the FORCE variant was kept only as the fallback the
  measurement obsoleted). The code generator gets its own interpreter:
  `ALOUETTE_CODEGEN_PYTHON` (`find_program`, cache-overridable) with ONE
  configure-time `import sympy` smoke check whose failure names the variable
  and the fix — the generated bytes are unchanged
  (`codegen.baseline_identical` PASS; all 32 generated files sha256-identical
  to the baseline). A C++-only configure (`ALOUETTE_BUILD_PYTHON=OFF`) now
  performs ZERO Python-development discovery: fresh-tree evidence shows no
  Python3/pybind11 in the configure log, no `m8.*` entries, and the codegen
  tests green via the new interpreter variable. HDF5: `C` enabled in
  `project(... LANGUAGES C CXX)` so `COMPONENTS C` is coherent, and a serial
  HDF5 is now a hard `FATAL_ERROR` (the checkpoint's `H5Pset_fapl_mpio`
  needs it; live but unexercised — no serial HDF5 exists on this box).
  Measured on this box: fresh ON and OFF trees, the campaign `build/` and
  `build-mgis/` (reconfigure + build green; `build/` at 146 entries).
  Residuals recorded: `src/python/CMakeLists.txt`'s own view include/link
  lines (out of the lane's scope; a harmless `-I` when the view is absent),
  the `tests/CMakeLists.txt`-only dependency on `Python3_EXECUTABLE` (fed by
  the codegen-interpreter seed), and the foreign-environment case
  (Kokkos/heFFTe/MPI themselves come from this view — not testable here).

- **Final integration evidence (2026-10-18, the campaign close-out).** The
  full suites after the COMPLETE campaign: **146/146 in the default tree**
  (103 serial + 43 mpi) and **152/152 in the `build-mgis` tree** (109 serial
  + 43 mpi), zero failures; zero warnings under `-Wall -Wextra` in both;
  Doxygen warning-clean; `git ls-files '*.cpp' '*.hpp'` empty. The
  environment recipe is now a checked-in sourceable script,
  **`envAlouette.sh`** (repo root): spack activation + view-first
  `CMAKE_PREFIX_PATH` + `PYTHONPATH` to the built module + an
  `OMP_NUM_THREADS=1` default when the caller has not set one; smoke-tested
  in a bare environment, from a foreign cwd, for both build trees, and on
  its refusal paths (executed-instead-of-sourced; no spack found).

- **Post-review follow-ups (from the council review, 2026-10-18).** (i)+(ii)
  CLOSED in the maintenance pass: the CASE 5 check is now TWO-SIDED (no dt may
  anti-damp above a 1.001 ratio at any dt; the departure from the continuum is
  bounded at 1e-2, measured worst 5.887e-3 at dt=6.4e-2) and the comments and
  labels state the measured behaviour (ratios falling 0.999858 -> 0.994113;
  the pre-fix growth above 1 is history). AGENTS.md's CASE-5 numbers now match,
  and its "<= 0.5 %" amplitude claim became the measured "<= 0.6 %". (iii) The
  ASAN build/test pass is CLOSED (2026-10-18): the base commit reproduces the
  F08 overrun under ASAN as a stack-buffer-overflow, and the fixed tree
  refuses cleanly with `test_checkpoint` at zero ASAN errors (recipe and raw
  outputs under /tmp/opencode/asan/; the pre-fix report is pre_probe.out).
  The F09 parameter fingerprint and a serial-HDF5 refusal test (no serial
  HDF5 exists on this box) remain, recorded.

- **F08 (HDF5 attribute readers trust scalar shape) — CLOSED (2026-10-18).**
  All three readers validate BEFORE any `H5Aread`: a single-element dataspace
  (scalar rank-0 or simple rank-1 with one element — the writer emits
  `H5S_SCALAR`, so a literal rank-1 requirement would reject every valid file;
  both accepted, everything else refused with dataspace rank/element count/type
  class named) and the type class (integer/float/string). `n_fields` bounded
  (1024) before any per-field loop; every field dataset's rank and dims are
  validated independently of the root attributes; non-positive extents and
  non-finite `lx/ly/lz/time` refused. Measured pre-fix: a 3-element `nz`
  int attribute was SILENTLY ACCEPTED (H5Aread wrote 12 bytes into the
  4-byte destination; no crash in this Release build, and the ASAN
  reproduction (pending in the audit) is now CLOSED: the 2026-10-18 pass
  reproduced the overrun against the base commit as a stack-buffer-overflow
  (WRITE of size 12 into the 4-byte `int v` in `read_int_attr`, reached via
  `load_checkpoint`, mpirun included) and the fixed tree refuses the poisoned
  attribute cleanly with the whole `test_checkpoint` driver (12 legs, np=1
  and np=4) at zero ASAN errors; probe and outputs under
  /tmp/opencode/asan/); a float-typed `nx` was silently converted and
  accepted; a NaN
  `time` was accepted; a deleted `u1` was refused only after `u0` had been
  read into the live field. Post-fix all refuse with zero bytes changed and a
  named malformation; five HDF5-crafted workers keep the teeth
  (multi-element, wrong-type, +inf lx, NaN time, missing dataset).

- **F09 (restart is not transactional; model checked after mutation) —
  CLOSED except the deferred fingerprint item (2026-10-18).**
  `read_checkpoint` now takes the expected model name and refuses a mismatch
  BEFORE any dataset read; datasets stage into reader-owned buffers and commit
  in a single `memcpy` only after every read succeeded. Measured pre-fix: a
  wrong-model load threw with 30559 field bytes already overwritten and the
  clock replaced; the missing-dataset refusal left `u0` mutated (32683 bytes).
  Post-fix every refusal leaves the solver byte-identical (asserted) and the
  restart equality is now FULL-FIELD byte equality (per-rank local-slab
  memcmp summed to zero bytes at np=1 and np=4 — the audit's
  verification-gap observation). Ordering note: the model check sits after the
  grid/length/count validations (the pre-existing `m8.checkpoint_from_python`
  gate pins the field-count message for a wrong-model + wrong-count file); the
  F09 property — no mutation before the model check — holds regardless.
  DEFERRED: the model/parameter FINGERPRINT + explicit override (name
  equality does not establish parameter equality) needs a `Model`-interface
  addition and remains open.
