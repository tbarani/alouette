# W03 verification review — 2026-11-16

## Verdict

The earlier **267/267** suite result is real, but it did not establish full
W03 completion. The first slice is a **pointwise callable comparison and
self-transcribed local-derivative probe**, not a reference/production
monolithic Jacobian check, prescribed spatial state or one-step solver.
No SLOTH code was built or executed in this review.

## Findings and corrections

1. **SI comparisons were too weak.** `relative_error` divided by
   `max(1,|a|,|b|)`. Capacity/mobility/theta are much smaller than 1, so
   the reported values were scaled absolute errors, not relative errors.
   The corrected metric is `|a-b|/max(|a|,|b|)`, with exact zero/zero
   handled as zero and any nonfinite input rejected. A regression check
   pins `error(1e-20,2e-20)=0.5` and NaN refusal. Current tolerances are
   `5e-13` for ordinary coefficient comparisons and `5e-10` for theta
   (its implemented vapor-term cancellation can amplify roundoff).
2. **The rho oracle misrepresented the reference outside [0,1].**
   The old oracle used clamped interpolation like alouette, whereas
   PoroMigration `src/Property/ConcUpdate.hpp:176–192` uses raw `h(phi)`.
   The corrected probe compares rho only inside the physical interval,
   exports both laws outside it, and requires a nonzero discrepancy.
   No production law was changed.
3. **The claimed J10 phase-history coverage was incomplete.** The old
   check differentiated only `p'`, not `L(phi)*(phi-phi_n)/dt`; it omitted
   the direct `L/dt` contribution. The corrected check differentiates the
   complete local phase-history residual with a fixed normalization
   `xi*rhos_tilde/dt`, checking `p' + p''*(phi-phi_n)`.
4. **Neither the old nor current test verifies the executed history
   schedule.** They supply a thermal rate. The revised export makes
   `T_a=2000`, `T_b=1999`, `dt=1e-9` explicit; it does not exercise a
   temperature-history owner or prove the previous-heat ordering.
5. **The old export had only summary errors.** Version 2 exports 81
   `(phi,T,psi)` samples with reference/model coefficient values, five
   local derivative samples with analytic/FD values and normalization,
   and one explicit accepted/trial/history probe. It still has no mesh,
   coordinates, post-subsolve fields or spatial residuals.
6. **Write failures after opening were unchecked.** The corrected test
   explicitly closes and checks the output stream. `/dev/full` returns 1
   with `incomplete write`, rather than reporting success.
7. Removed the unused `Probe` struct and nonminimal file-header rationale.
   Fixed the evidence README's broken relative link.

## Corrected measurements

All coefficient errors below use the corrected genuinely relative metric.
Five trial phi values are used for the local-derivative probe:
`0.1,0.25,0.5,0.75,0.9`; `T_a=2000 K`, `psi=psi_eq(T_a)+25`.
Differences use `h_phi=1e-6`, `h_psi=1e-2`. Local derivative tolerance is
`1e-6`; these are not mesh residual or convergence tolerances.

| Comparison | Maximum error |
|---|---:|
| Capacity | `3.969e-16` |
| Mobility | `3.232e-16` |
| Theta | `3.187e-15` |
| Raw-reference rho versus model, inside [0,1] only | `2.791e-15` |
| Conductivity | `1.986e-16` |
| Double-well energy | `0` |
| J00 local source derivative (no mass/diffusion) | `1.068e-7` |
| J01 local source derivative | `9.208e-13` |
| J10 normalized complete local phase history | `1.001e-10` |
| J10 local theta derivative | `4.456e-9` |
| J11 local theta derivative | `7.482e-7` |
| J11 frozen-capacity derivative | `1.338e-12` |

The theta finite difference is the least well-conditioned comparison and
has limited margin to `1e-6`. No claim of `4.9e-10` relative Jacobian
accuracy survives this review.

## Evidence and remaining gaps

- `terms.json` and `ctest.log` are retained unchanged as the historical v1
  evidence. Their previous numerical interpretation is superseded here.
- `terms-reviewed.json`, schema `pore-test6-terms-v2`, contains the reviewed
  output. `reviewed-run.txt` records the 17 checks.
- `reviewed-ctest.txt` records the focused regression selection.
- No production solver/model arithmetic changed; only this test changed.
- The source/algebra identity script remains a separate check of the
  transcribed reference weak forms, not C++ FE execution.

**W03 remains incomplete:** no nonuniform mesh probe, spatial Jacobian,
independent assembled local block implementation, step solve, per-subsolve
exports or cross-code comparator exists. The full-suite **267/267** log
predates these corrections; do not relabel it as a post-review suite run.

**Subsequent extension:** the gaps in spatial probing, four-block directional
checking, heat-stage execution, per-stage exports and comparator/refusals are
addressed by `pore_migration.test6_step`; see
[`../w03_step/README.md`](../w03_step/README.md) and the predeclared
`docs/DESIGN_W03_TEST6_PROBE.md` protocol. The production joint-step solver
and actual cross-code acceptance are still not implemented/established.
