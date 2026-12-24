# Lane T amendment: temperature-dependent conductivity and spinodal kinetics

> **RETIRED (2026-12-24).** This amendment extends the C ABI v2 contract of
> `DESIGN_SLOTH_COUPLING.md`, which was retired in commit `4e2cff1` (see the
> retirement banner at the top of that note). SLOTH now couples by linking
> `alouette::core` directly in-process; the current contract is the
> "Direct SLOTH coupling" bullet in `AGENTS.md`. Everything below is the
> **historical record** of the retired design, kept for provenance.

Date: 2026-10-22; council-reviewed 2026-10-25. Status: amended design contract. The five-seat council review (unanimous APPROVE WITH MUST-FIXES; the record is the 2026-10-25 temperature-amendment council review, the house pattern of the 2026-10-21 two-round council review) returned nine must-fixes; this revision folds all nine, and S3a opens under this contract, not under the 2026-10-22 text. S3a (T-lambda) and S3b (T-feedback) are implemented and their checks are EXECUTED and green. The exit records are in `DESIGN_SLOTH_COUPLING.md` section 6 (S3a 2026-10-26, S3b 2026-10-25).

## 1. Authority and scope

Read this document with `DESIGN_SLOTH_COUPLING.md`. For Lane T only, this amendment supersedes the temperature-independent demonstration target and the deferral of all temperature dependence in sections 1.1, 3.2-3.3, 3.5, 3.7, 4 and the corresponding stage/exit requirements in section 6. It changes only the subjects explicitly specified below; all other original requirements remain in force. The original temperature-independent case remains a mandatory baseline.

S0 communicator isolation, unified-MPI build, host-owned runtime lifecycle, coordinated refusal, real-SLOTH-loop embedding proof, and provisional-ABI discipline are NOT relaxed. The C ABI versus C++ ABI choice is unchanged. Lane F remains blocked on its existing formulation requirements. The historical council report is not retroactively approval of this amendment.

This is a phenomenological thermal-history-dependent microstructure/conductivity demonstration, not a calibrated ceramic, cermet or nuclear-fuel material model. No code, benchmark, scaling, GPU capability or verification outcome is claimed here.

## 2. Three separately selectable cases

- T0: existing autonomous `spinodal_ch` evolution, constant phase conductivities, constant reference micro-clock rate. Mandatory regression baseline.
- T-lambda: the same autonomous morphology, but phase conductivities depend on the macro material-point temperature. Temperature affects the constitutive response, NOT the morphology.
- T-feedback: T-lambda plus a temperature-dependent scalar mobility, implemented by effective-time rescaling of the unchanged source-free spinodal model. Temperature affects the speed of morphology evolution, NOT the free-energy wells or equilibrium phase diagram.

A temperature-dependent free energy, a critical-temperature quench, spatially varying mobility inside an RVE, thermodiffusion and fully coupled micro heat storage are separate future model work, not implicit parts of T-feedback.

### 2.1 The ABI v2 case matrix (council must-fix 3)

S3a opens with an ABI bump: both the integer and the version string move to `alouette-micro/2`. The bump makes the case selector and the per-case contract explicit; it does not reinterpret `parameters[]` or `n_parameters` (the phase-field kind continues requiring `n_parameters == 0`; that reservation belongs to S4), and `exchange` stays refused. The scheme stays the stabilized one-step method; if a scheme identifier is exposed, it refuses ABM and every unsupported identifier.

| Case | Required behavior under v2 |
|---|---|
| T0 | Preserve the v1 advance path, the threshold map and the configured `n_sub`. Keep `Delta_tau = clock_scale * dt`. Do not apply `h_tau_max`. Continue refusing nonzero temperature. Define neutral values for all new temperature-only fields. |
| T-lambda | Require the declared law, interval and map on `spinodal_ch`. Temperature must not change the micro clock or the substep schedule. Refuse nonzero `A`; do not require feedback-only cap fields. |
| T-feedback | Require the law, interval, map, finite `A >= 0`, positive `h_tau_max`, the substep policy and the explicit resource cap. `A = 0` remains valid. |
| Existing Lane F handles | Retain their isothermal behavior and refusals. Do not acquire temperature acceptance or the effective clock. |

The case selector: `0` is unset/invalid, and a zero-initialized v2 configuration is REFUSED (the council resolved the selector dissent in grok's favor; mistral's migration concern is honored by editing the existing zero-initializing callers to select T0 explicitly and then proving numerical preservation, v1 callers cannot safely consume a changed v2 structure without migration anyway). T0 carries an explicit nonzero identifier.

T0 preservation is an S3a EXIT item, not a hope: re-run the S1/T0 regression family (the closed 11/11 set) under v2, reproduce the archived trajectory byte-identically (FNV `0x4170ce4ef95557a7`; T0's archived energy sequence `15.2109514714` to `11.1669572011`), and keep the v1 advance path byte-identical for T0.

## 3. Conductivity law, mapping and admissibility

At material point q, `T_q^n` is the element-average accepted macro temperature at `t^n`, in kelvin, sampled before assembly (council must-fix 1). It is neither a Newton trial value nor a corrector fluctuation. In a cell query it is frozen and uniform over the RVE. Define synthetic phase laws

```text
lambda_i(T) = lambda_i_ref * exp[-b_i * (T - T_ref) / T_ref], i = 1,2.
```

The verification fixture uses T_ref = 600 K, a declared admissible interval [500,700] K, lambda_1_ref = 2 and lambda_2_ref = 40 W/(m K). The common-factor anchor uses b_1 = b_2 = 0.5; the changing-contrast fixture uses b_1 = 0.5, b_2 = 1. Its contrast is 21.74 at 500 K and 18.40 at 700 K, so the common-b exact rescaling does NOT apply to it. These are SYNTHETIC test parameters, not measured properties. Additional laws require their own validation and an explicit validity interval.

The old thermal window is NOT the new fixture (council must-fix 5): its boundaries are 700 K and 800 K, and its smooth initial condition `700 + 100x + 20 sin(pi x)` reaches 800 K, outside [500,700] K. The genuinely new freeze, the T0 fixture-freeze pattern, committed BEFORE any acceptance check exists, must contain in-interval boundary values, a smooth compatible initial condition, trajectory range checks, map-specific RVE/size eligibility, anisotropy measurements over the declared temperature range and the evolving trajectory, expected fallback counts, and the temperature-dependent cost measurement. Keep the anisotropy bound at 0.10: T0's worst `4.232950e-2` is prior evidence, not a certificate under another map and changing contrast, and the existing diagonal screen is not a full-tensor anisotropy certificate. Voigt results are never compared as continuations of T0's threshold-map conductivity record (`33.44696227577705` to `36.58917667310354`).

The production conductivity field is constructed INSIDE alouette, through the existing M6 `PhaseFieldMap::compute` and `scalarProperty` with pair (-1,+1), evaluating the phase laws from the single accepted `T_q^n` (council must-fix 2). The council rejected a SLOTH-side Voigt re-expression and a second core-linked implementation: M6 already owns the spectral gradient, the `1e-10` floor, the nearest-well fallback and the midpoint tie, and a second implementation adds avoidable failure modes. The field is served to SLOTH through a NEW ABI v2 property-field query, specified before S3a opens: array shape, ownership, lifetime, collective behavior, and the transfer of M6's band/fallback counts. Keep the thermal handle's existing `set_microstructure` semantics for S1; do not broadly enable phase-field `solve`/`effective`/`flux` operations merely to obtain the mapped field.

Use `VoigtMixture` for the first new fixture and state why in the fixture: it is not universally best (measured against this repo's own checks: HInterpolation 13.99 vs Voigt 4.69 at 64^2; Voigt 8.50 vs HInterpolation 7.78 at 128^2; Reuss 0.705 at 64^2), so the selection is per-fixture and recorded, never silent. Do not interpolate from raw phi as though its wells were (0,1). Reuse M6's existing pure-phase branches outside the coexistence interval and its counted low-gradient fallback; report the fallback count. This property mapping does not modify or clip the evolved conserved field. Record the map in results and checkpoints. Other existing maps are opt-in comparisons, not silent substitutions. Keep T0's SLOTH-side threshold path and the `map=threshold` fingerprint unchanged.

The independent-comparison test (kimi's requirement, retained as a check obligation): compare the ACTUAL field entering `ThermalCell`, not two helper functions, on a nonuniform diffuse-interface field with wells at +-1, including values where a raw [0,1] interpretation differs from the lever rule; plant a sub-floor band voxel and check M6's own count, nearest-well result and midpoint tie; retain the NaN-prefill output check. The same wrong lever rule can pass common-b scaling at both temperatures. The map mirror is this repo's most expensive historical bug class, and the common-scaling check alone cannot catch it.

For VoigtMixture, the voxel law is (1-f_2)*lambda_1(T_q) + f_2*lambda_2(T_q), with f_2 supplied by M6, including its existing fallback policy. NaN/inf inputs, an invalid temperature interval, nonpositive/nonfinite T_ref or phase conductivities, T outside the interval, and nonfinite law parameters/results are loud coordinated refusals. There is no temperature clamping or extrapolation. Validate the full declared law interval before starting.

`ThermalCell` continues to solve a LINEAR steady cell problem with this frozen voxel field. Sweep its existing unit loads to obtain the full conductivity tensor. Temperature dependence is evaluated by the adapter, not introduced into the M4 iteration. Reconstruct the cell whenever its conductivity field changes; no in-place setter or FFT-plan reuse is assumed. Cache keys, if introduced, must include morphology version, temperature and law/map configuration.

## 4. Temperature-dependent mobility through a restricted effective clock

The unchanged reference model is

```text
d_phi/d_tau = M_ref * laplacian(phi^3 - phi - kappa*laplacian(phi)).
```

`spinodal_ch` currently uses M_ref = 1. Define the physical-time model by multiplying the ENTIRE reference right-hand side by clock_scale*r(T_q), where clock_scale is reference dimensionless micro time per macro second and

```text
r(T) = exp[-A * (1/T - 1/T_ref)],
A = Q/R, in kelvin; synthetic fixture A = 2400 K.
d_tau/d_t = clock_scale * r(T_q).
```

A = 0 recovers temperature-independent mobility. Require finite A >= 0, positive finite clock_scale, and finite strictly positive r over the admissible interval. A nonfinite/zero effective increment caused by overflow or underflow is refused, not silently accepted.

Every documented restriction is executable, transactional and independently tested (council must-fix 4). The refusal matrix covers: unsupported models, source-bearing configurations and ABM; invalid `clock_scale`; nonfinite or negative `A`; invalid law parameters and phase conductivities; invalid intervals, out-of-range temperatures, nonfinite or nonpositive `r` and effective increments, including underflow to zero; invalid `h_tau_max`; resource-cap violations; and overflow in the effective-substep calculation. Interval validity is finite `0 < T_min < T_max` with `T_ref` inside; for these particular laws, full-interval validation is the endpoint sweep plus monotonicity (lambda_i and r are smooth exponentials with no interior extremum, so the endpoints bound the interval). Refusals are detected transactionally in `set_macro_state`, BEFORE mutation, never for the first time inside terminal `advance`, and coordinated before the next collective (the F07 rule one level up). A live per-point micro-clock readback validates the actual solver `tau`, not only the manager's commanded accumulation, and compares it with an independently transcribed clock law integrated over the accepted history.

This reduction is justified ONLY because temperature is uniform within each RVE and the same scalar mobility multiplies the whole autonomous, source-free CH right-hand side. It does not apply to a spatially varying M(x), a temperature-dependent free energy or gradient coefficient, a time-dependent source, or a model with other unscaled dynamics. The first implementation accepts only the reference `spinodal_ch` configuration and the stabilized one-step scheme; refuse unsupported configurations. ABM requires a separately verified variable-step/history contract before enabling it.

For a macro interval dt and a frozen old temperature T_q^n:

```text
Delta_tau = clock_scale * r(T_q^n) * dt
solver.setDt(Delta_tau)
solver.setSubsteps(n_sub_effective)
solver.step()
```

Use `step()`, not a naked `advance()` followed by an assumed clock update: the current integrator's `advance()` does not update its stored clock. The stored solver time is tau, NOT macro time in seconds. Retain and validate both clocks separately. Do not multiply the reference model's mobility again: that would double-count r. Scaling only the nonlinear term is also wrong.

Continuous-time reparameterization is exact under these restrictions; a finite-step numerical trajectory is not guaranteed identical under different partitions of effective time. Establish numerical equivalence with matched effective update sizes and convergence checks.

Declare a positive finite maximum effective substep h_tau_max. Let n_sub_effective = max(n_sub_configured, ceil(Delta_tau/h_tau_max)); bound integer conversions and impose an explicit resource limit. Refuse a step exceeding that limit and request a smaller macro step rather than weakening accuracy. Pin h_tau_max through micro refinement at the MAXIMUM `r` of the interval (for the synthetic law, `exp(4/7)` at 700 K, the fastest-diffusing end) before the coupled demonstration, and deliberately trigger the resource refusal in its check: the ordinary fixture increments (measured `[0.00351, 0.01384]` on the T0 fixture) will never exercise a reasonable cap, so an unexercised refusal is an untested refusal (the fission-gas frozen-path lesson). `S = 2` in the substep policy follows the effective numerical step; it is not another physical coefficient. Do not call the stabilized scheme unconditionally stable.

## 5. Lagged macro/micro schedule and immutable assembly

At an accepted macro time t^n the state is (T^n, phi_q^n, tau_q^n). Resolve cadence k = 1 at opening: every accepted macro step resolves the served table for the temperature cases (council must-fix 1, following grok over leaving both options available). The cost evidence permits it, at the frozen 400-point T0 scale, every-step resolution measured 1145.4 s, inside the 1800 s "in minutes" reading; cadence k = 4 measured 302.6 s, but its temperature-dependent accuracy is unestablished. A later cadence extension is a new decision that must (a) replace the morphology-only staleness bound with one including the direct `d lambda*/dT * dT/dt` contribution and temperature-accelerated morphology, (b) derive both the observable-staleness and served-table-deviation windows in a newly committed freeze artifact, and (c) amend the cache prohibition explicitly rather than silently serving a table evaluated at another temperature. T0's bound `1.6366405708448113` (from morphology slope `0.54554685694827043`) is never reused for a temperature case; the common-b exact rescaling may be sanctioned separately, and it does not apply to the changing-contrast fixture. This is the council's watch-first risk: the cadence machinery exists today, and a prominently recorded morphology-only bound could appear to justify using it under temperature dependence. For every material point:

1. Validate T_q^n, the clocks, configuration and proposed increment, transactionally in `set_macro_state`, before any mutation (must-fix 4). Build lambda(phi_q^n,T_q^n), solve the unit-load cells and freeze Lambda_q^n.
2. Coordinate all micro failures over the macro communicator BEFORE macro assembly. Run the existing SLOTH thermal step with Lambda_q^n fixed throughout every residual and Jacobian evaluation.
3. Once the macro solve succeeds, advance phi_q by Delta_tau computed from T_q^n and dt. This is the explicitly chosen old-temperature, first-order lagged coupling. Coordinate any post-solve micro failures before the next macro collective.
4. Publish the accepted bundle (T^{n+1},phi_q^{n+1},tau_q^{n+1},t^{n+1}); rebuild conductivity for the next interval from that bundle. No microstate changes occur in assembly callbacks.

A first implementation may fail-stop on any failed macro or micro step. It must not continue from a partially advanced bundle. Adaptive retry or fixed-point coupling is unsupported until transactional rollback of macro and all micro states is implemented and tested.

Although the material law has d_lambda/d_T != 0, the derivative of the FROZEN coefficient with respect to the current Newton unknown is zero. Preserve the original frozen-coefficient tangent. Re-evaluating lambda at Newton trial temperatures would define a different nonlinear scheme requiring its own Jacobian and state discipline; it is not an accidental implementation option. Existing Fick/Fourier noncoupling regression requirements remain.

## 6. Physical limits, tensor projection and honest claims

Uniform T_q in the property and mobility laws is a leading-order small-RVE temperature approximation. Retain the imposed macro gradient for the linear cell corrector/flux, but do not feed that artificial unit-load temperature fluctuation into lambda_i(T). Doing so would turn the cell into a nonlinear temperature-dependent micro problem and invalidate unit-load superposition.

Before claiming thermal FE2, run the scale-separation screen as a COMMITTED, NAMED artifact (committed with the fixture, before any acceptance run; council must-fix 6) recording: the physical RVE size and macro variation length; the volumetric heat capacity; the RVE temperature variation, including corrector amplification; the induced relative variations of BOTH phase conductivities and `r`; and the pre-registered acceptance tolerances. The numerical cell length 12.0 and the macro slab length 1.0 do not by themselves establish physical scale separation. The screen's sensitivities are not symmetric: the conductivity sensitivity is ~1e-3/K while the clock sensitivity is `A/T^2` = 6.7e-3/K on the synthetic fixture. The clock can dominate the screen. A coarse check uses L_RVE*|grad T| times max|d(log lambda_i)/dT| and |d(log r)/dT|; it is a screening estimate, not a replacement for assessing the corrector. A FAILED screen mechanically produces the "mechanism-only prototype" label in the results JSON and the close-out text; without physical scale separation the run IS a mechanism-only prototype, not a manually-worded near-miss.

The CH free energy stays fixed. The macro heat equation does NOT include heat released by phase separation or the CH dissipation. Constant macro heat capacity and no such micro heat source are explicit approximations; the demonstration is not a fully energy/entropy-closed nonisothermal model. Check the macro heat equation's own balance and conserved composition, not an invented combined free-energy Lyapunov law.

Return and record the full tensor. Retain the original pre-registered anisotropy criterion for any scalar macro projection; do not tune it after seeing results. Laminate tensor anchors are micro-side tests, not evidence that trace projection gives series conductivity. If the scalar criterion fails, report that failure and either select a separately declared fixture or approve a tensor macro extension; do not silently claim a general anisotropic FE2 capability.

Coarsening at fixed fraction need not produce a large change in effective conductivity. A weak morphology signal is a possible result, not permission to attribute the direct lambda_i(T) response to microstructural feedback. S3b's deliverable is therefore CONDITIONAL on measured attribution: it promises a selectable path and an assessment, not a guaranteed detectable morphology contribution (council must-fixes 6 and 7). An honest weak-signal result is allowed; an unsupported positive claim is not.

## 7. Restart and response contract

Use the existing macro-state temperature input; extending its use does not require deciding C versus C++ linkage. Before freezing the thermal interface, document the case selector, law identifiers and named parameters, kelvin/SI conventions, validity interval, mapping identifier/coexistence pair, clock_scale, A, T_ref, effective-step cap, substep policy and scheme. Configuration is owned by the handle, never borrowed from temporary caller storage.

Checkpoint accepted bundles at macro-step boundaries. Persist macro time, each point's ACTUAL `tau` (the readback value, not the commanded accumulation), all micro fields and global material-point identities, macro temperature/state through the host, the complete new case/law/map/policy configuration, the temperature and morphology version associated with any cached tensor, the scheduling state needed to identify that accepted bundle, and law/configuration fingerprints. Validate mismatches before altering live fields: a missing new field is a MISMATCH, never an implicit T0 default (council must-fix 8). Do not rely on the current generic checkpoint's model-name check to detect parameter changes: the existing parameter-fingerprint gap is not solved automatically. Do not infer tau = clock_scale*t once r varies.

The v1 shared-clock equalities do not survive heterogeneous per-point clocks: no `metas.front().micro_time`, no `micro_time_ += clock_scale * dt`, and the assertion `micro_time_final == steps * clock_scale * dt` is a T0-ONLY pin. Under the opening k = 1 policy a mid-cadence restart is not applicable to the new cases; it becomes mandatory the moment a later cadence extension is admitted. Keep the transactional rejection tests and the cross-rank restart coverage.

Archive conductivity tensors with the actual morphology version and sampled temperature. Keep physical Fourier flux q = -Lambda*grad T distinct from the thermal cell's positive conductivity-times-load current convention. No cached response may be reused for a different temperature or morphology.

## 8. New checks (EXECUTED: the four S3a checks and the five S3b checks are green per the exit records in `DESIGN_SLOTH_COUPLING.md` section 6, S3a 2026-10-26, S3b 2026-10-25)

Numerical tolerances are derived in committed fixture-freeze artifacts and check scripts BEFORE the acceptance runs, and each one names its BINDING error term (council must-fix 9, following grok): cell checks use the cell residual and the relevant discretisation error; the macro balance uses the MACRO discretisation budget, T0's macro balance measured 1.081e-1 against its 1.5e-1 bound while the Newton floor was 1e-8, because the Q1 flux term binds, not the cell residual, so a cell-residual-only prescription is wrong; clock and attribution comparisons use their independently established numerical uncertainty; the analytic antiderivative and laminate anchors are independently hard-coded in the checks. Tolerances are never chosen after seeing the outcome, and existing tolerances are not weakened: the closed T0 pins (conserved mean <= 1e-12, the archive memcmp, the dt-ratio band [1.7, 2.3]) stand, and the old RVE window `2.5852297633677024` is NOT inherited after the map change.

| Check | Required evidence and failure controls |
|---|---|
| t.temperature_law | Pure-phase endpoints and independent temperature-law values at 500,600,700 K; the full admissibility/refusal matrix of section 4, including the transactional `set_macro_state` placements; compare the actual assembled voxel field against the independent law, not only a helper callable, and the served tensor at the accepted (phi_q^n, T_q^n) against an independent law + M6 + `ThermalCell` calculation end to end (S3a's served-assembly check, must-fix 7). The diffuse-interface map test (must-fix 2): wells at +-1, values where a raw [0,1] reading differs from the lever rule, a planted sub-floor band voxel with M6's own count, nearest-well result and midpoint tie, the actual field entering `ThermalCell`. NaN-prefill outputs to catch unwritten components. |
| t.temperature_scaling | Frozen nonuniform morphology, identical map, common b: Lambda*(T) = g(T)*Lambda*(T_ref) in every tensor entry to a documented residual-based tolerance; verify unit-load currents and physical-flux sign. g(T_ref)=1. |
| t.temperature_laminate | Frozen pure-phase laminate, unequal b: each temperature recovers the harmonic series component and arithmetic parallel component. Check homogeneous-phase tensors too. Use declared phase fractions; do not compare a diffuse-interface Voigt field against a sharp two-phase formula. |
| t.mobility_clock | Constant temperatures away from T_ref, preferably BOTH endpoints. The T-lambda clock checked against T0, and T-feedback with `A = 0` against T0; moving temperature in T-lambda leaves `phi` IDENTICAL to the matched T0-clock reference (temperature must not move morphology). The live readback's actual solver `tau` against an independently transcribed clock law integrated over the accepted history; `r(T)` pinned against an independently transcribed closed form. `h_tau_max` pinned by refinement at the maximum `r` (exp(4/7) at 700 K for the synthetic law); the resource refusal DELIBERATELY triggered (ordinary fixture increments [0.00351, 0.01384] will not exercise a reasonable cap). `S = 2` stated as the effective numerical step, not another physical coefficient. Prescribed temperature histories test clock accumulation; matched-total-clock histories compare under refinement, not an unjustified bit-exact claim for different update schedules. Compare fields and mass, not merely helper-computed times. |
| t.temperature_macro_anchor | Homogeneous single-phase micro response in a 1D macro slab, endpoint temperatures in range: at converged steady state physical flux equals -[K(T_right)-K(T_left)]/L, where K'(T)=lambda(T). Use the independent analytic antiderivative of the exponential law and spatial/time refinement. The steady T profile is nonlinear here; do not reuse the lambda-blind constant-conductivity profile anchor. Frozen assembly behavior: changing the Newton unknown within a macro step must not change the served coefficient, the frozen-tangent property is TESTED here, not assumed (must-fix 7). |
| t.temperature_feedback | Attribution by prescribed-history REPLAY legs, verified bit-consistent with the served tables of the coupled calculation, paired same-seed runs are NOT a controlled experiment (their temperature histories diverge: different lambda*(t) gives different T(t); must-fix 7), though a paired comparison may be recorded beside the replay as context. Independently show different effective clocks and morphology at a common physical time. Pre-register the numerical uncertainty and the morphology-claim criterion BEFORE the run (qwen's conditional-deliverable form, not a universal 5 percent signal rule); require any claimed morphology contribution to exceed the measured uncertainty; report a weak/absent signal honestly, the S3b deliverable stays conditional on this attribution. |
| t.temperature_convergence | Independent macro dt, effective micro-substep and spatial refinements; the SAME final time and a fixed micro substep when claiming macro order, T0's 0.48-order artifact was three different final times, not convergence (grok's reminder); smooth compatible initial data; retain resolved interfaces and fixed global seeds. Establish the expected first-order lagging behavior in its asymptotic regime. Check conserved composition and the macro heat balance with boundary fluxes/sources. |
| t.temperature_restart | Variable-temperature uninterrupted versus restarted trajectory with identical accepted update schedule; both clocks and the per-point ACTUAL `tau` (must-fix 8), fields, tensor and host state; a missing new field is a mismatch, never an implicit T0 default; deliberate law/map/clock-configuration mismatches refused transactionally; cross-rank restart coverage retained; under k = 1 the mid-cadence case is not applicable to the new cases. |
| t.temperature_parallel | np=1,2,4 where legal; exact independent serial micro responses only for identical inputs/seeds/schedules, macro fields within justified FEM tolerance. Different per-rank temperatures, substep counts and material-point counts; one-rank bad-temperature refusal with timeout. Retain S0 communicator-isolation checks. |

The claim-to-check matrix (council must-fix 7; the check names alone do not establish coverage):

| Contract claim | Check that tests it |
|---|---|
| The law evaluates where it is consumed, never in a mirror | `t.temperature_law` (the actual field, the served tensor end to end, NaN-prefill) |
| Common-b scaling is exact, and never applied to changing contrast | `t.temperature_scaling` |
| Pure-phase/endpoint physics stays anchored | `t.temperature_laminate` |
| The clock is the declared law and only the declared law | `t.mobility_clock` (the readback vs the transcribed law; T-lambda phi invariance) |
| The served coefficient is the frozen accepted-temperature one | `t.temperature_macro_anchor` (frozen-assembly behavior) |
| The macro sees the micro response end to end | `t.temperature_law` (the served tensor) + `t.temperature_macro_anchor` (the flux anchor) |
| The coupled solution converges in dt, substep and space | `t.temperature_convergence` (the same final time) |
| Feedback attribution is measured, not paired | `t.temperature_feedback` (the replay legs) |
| Restart preserves heterogeneous per-point clocks | `t.temperature_restart` |
| The refusal discipline is transactional and collective | every check's refusal cases + `t.temperature_parallel` (the one-rank timeout) |

The demonstration uses a 2D macro rectangle and periodic 2D spinodal RVEs, fixed global seeds, declared mean composition, resolved-interface micro grid, fixed macro mesh and AMR disabled. Start from the original 64x64 cost envelope only as a measurement target; neither adequate resolution nor runtime is assumed. Select the actual clock scale, h_tau_max, forcing duration and macro size only after the standalone refinement and scale checks, then freeze the fixture before claiming acceptance.

## 9. Staging and close-out

- S0 remains infrastructure-only. Reserve/document the thermal configuration and dual-clock semantics before ABI freeze; do not claim that S0 proves thermal feedback.
- Preserve the original null/homogeneous and temperature-independent analytic stages.
- S3a / T-lambda: temperature-law, common-scaling, laminate and macro-anchor checks; demonstrate evolving morphology with direct temperature-dependent phase conductivities.
- S3b / T-feedback: effective-clock, feedback attribution, convergence, restart and asymmetric parallel checks. This is the first thermal-history-dependent morphology deliverable, and it is CONDITIONAL (must-fix 6): it promises a selectable path and a measured attribution, not a guaranteed detectable morphology contribution, and a failed scale screen mechanically labels the results. T0 and T-lambda remain selectable controls.
- Lane F and its prerequisites are unchanged. Temperature-dependent thermodynamics and thermodynamically closed micro/macro heat exchange remain separately scoped future work.

The cross-links exist: the original design note and `docs/README.md` reference this amendment, and no second link is added here. The council review of 2026-10-25 (the 2026-10-25 temperature-amendment council review: the seat reports, the synthesis, the resolution log and the reading notes, the house pattern of the 2026-10-21 review) returned nine must-fixes, and this revision folds them. The remaining conditions are implementation conditions, not documentation conditions: the ABI v1->v2 bump with the case matrix of section 2.1, the property-field query of section 3, the genuinely new fixture freeze of section 3, and the S1/T0 family re-run green under v2 are S3a's opening obligations. Record any accepted deviations in the review record. At close-out add actual commands, configurations, tolerances and measured outcomes, including weak signals or refuted expectations; never convert a proposed check into a claimed pass without execution.
