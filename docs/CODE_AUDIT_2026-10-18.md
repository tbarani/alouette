# Independent code audit — 2026-10-18

## Audit identity and limitations

- Repository: `tbarani/alouette`.
- Audited commit: `5aa807ea83eff69b77f89ac37ef42b853aee909d`.
- Author: Perplexity AI assistant, at the repository owner's request.
- Method: read-only source inspection plus independent rational-arithmetic and NumPy probes. The repository was NOT compiled or executed during this audit.
- Status: findings are open recommendations, not implemented fixes. Severity is an audit assessment, not a runtime qualification.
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
