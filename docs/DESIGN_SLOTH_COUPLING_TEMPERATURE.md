# Lane T amendment: temperature-dependent conductivity and spinodal kinetics

Date: 2026-10-22. Status: design amendment; implementation and all new gates UNEXECUTED. This amendment has not undergone the two-round council review recorded for the original design.

## 1. Authority and scope

Read this document with `DESIGN_SLOTH_COUPLING.md`. For Lane T only, this amendment supersedes the temperature-independent demonstration target and the deferral of all temperature dependence in sections 1.1, 3.2-3.3, 3.5, 3.7, 4 and the corresponding stage/exit requirements in section 6. It changes only the subjects explicitly specified below; all other original requirements remain in force. The original temperature-independent case remains a mandatory baseline.

S0 communicator isolation, unified-MPI build, host-owned runtime lifecycle, coordinated refusal, real-SLOTH-loop embedding proof, and provisional-ABI discipline are NOT relaxed. The C ABI versus C++ ABI choice is unchanged. Lane F remains blocked on its existing formulation requirements. The historical council report is not retroactively approval of this amendment.

This is a phenomenological thermal-history-dependent microstructure/conductivity demonstration, not a calibrated ceramic, cermet or nuclear-fuel material model. No code, benchmark, scaling, GPU capability or verification outcome is claimed here.

## 2. Three separately selectable cases

- T0: existing autonomous `spinodal_ch` evolution, constant phase conductivities, constant reference micro-clock rate. Mandatory regression baseline.
- T-lambda: the same autonomous morphology, but phase conductivities depend on the macro material-point temperature. Temperature affects the constitutive response, NOT the morphology.
- T-feedback: T-lambda plus a temperature-dependent scalar mobility, implemented by effective-time rescaling of the unchanged source-free spinodal model. Temperature affects the speed of morphology evolution, NOT the free-energy wells or equilibrium phase diagram.

A temperature-dependent free energy, a critical-temperature quench, spatially varying mobility inside an RVE, thermodiffusion and fully coupled micro heat storage are separate future model work, not implicit parts of T-feedback.

## 3. Conductivity law, mapping and admissibility

At material point q, T_q is the absolute macro temperature in kelvin. In a cell query it is frozen and uniform over the RVE. Define synthetic phase laws

```text
lambda_i(T) = lambda_i_ref * exp[-b_i * (T - T_ref) / T_ref], i = 1,2.
```

The verification fixture uses T_ref = 600 K, a declared admissible interval [500,700] K, lambda_1_ref = 2 and lambda_2_ref = 40 W/(m K). The common-factor anchor uses b_1 = b_2 = 0.5; the changing-contrast fixture uses b_1 = 0.5, b_2 = 1. These are SYNTHETIC test parameters, not measured properties. Additional laws require their own validation and an explicit validity interval.

Reuse the M6 coexistence-normalized `PhaseFieldMap` with pair (-1,+1), and a named existing `scalar_property` map; use `VoigtMixture` for the first new fixture. Do not interpolate from raw phi as though its wells were (0,1). Reuse M6's existing pure-phase branches outside the coexistence interval and its counted low-gradient fallback; report the fallback count. This property mapping does not modify or clip the evolved conserved field. Record the map in results and checkpoints. Other existing maps are opt-in comparisons, not silent substitutions.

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

This reduction is justified ONLY because temperature is uniform within each RVE and the same scalar mobility multiplies the whole autonomous, source-free CH right-hand side. It does not apply to a spatially varying M(x), a temperature-dependent free energy or gradient coefficient, a time-dependent source, or a model with other unscaled dynamics. The first implementation accepts only the reference `spinodal_ch` configuration and the stabilized one-step scheme; refuse unsupported configurations. ABM requires a separately verified variable-step/history contract before enabling it.

For a macro interval dt and a frozen old temperature T_q^n:

```text
Delta_tau = clock_scale * r(T_q^n) * dt
solver.set_dt(Delta_tau)
solver.set_substeps(n_sub_effective)
solver.step()
```

Use `step()`, not a naked `advance()` followed by an assumed clock update: the current integrator's `advance()` does not update its stored clock. The stored solver time is tau, NOT macro time in seconds. Retain and validate both clocks separately. Do not multiply the reference model's mobility again: that would double-count r. Scaling only the nonlinear term is also wrong.

Continuous-time reparameterization is exact under these restrictions; a finite-step numerical trajectory is not guaranteed identical under different partitions of effective time. Establish numerical equivalence with matched effective update sizes and convergence checks.

Declare a positive finite maximum effective substep h_tau_max. Let n_sub_effective = max(n_sub_configured, ceil(Delta_tau/h_tau_max)); bound integer conversions and impose an explicit resource limit. Refuse a step exceeding that limit and request a smaller macro step rather than weakening accuracy. Pin h_tau_max through micro refinement before the coupled demonstration. Do not call the stabilized scheme unconditionally stable.

## 5. Lagged macro/micro schedule and immutable assembly

At an accepted macro time t^n the state is (T^n, phi_q^n, tau_q^n). For every material point:

1. Validate T_q^n, the clocks, configuration and proposed increment. Build lambda(phi_q^n,T_q^n), solve the unit-load cells and freeze Lambda_q^n.
2. Coordinate all micro failures over the macro communicator BEFORE macro assembly. Run the existing SLOTH thermal step with Lambda_q^n fixed throughout every residual and Jacobian evaluation.
3. Once the macro solve succeeds, advance phi_q by Delta_tau computed from T_q^n and dt. This is the explicitly chosen old-temperature, first-order lagged coupling. Coordinate any post-solve micro failures before the next macro collective.
4. Publish the accepted bundle (T^{n+1},phi_q^{n+1},tau_q^{n+1},t^{n+1}); rebuild conductivity for the next interval from that bundle. No microstate changes occur in assembly callbacks.

A first implementation may fail-stop on any failed macro or micro step. It must not continue from a partially advanced bundle. Adaptive retry or fixed-point coupling is unsupported until transactional rollback of macro and all micro states is implemented and tested.

Although the material law has d_lambda/d_T != 0, the derivative of the FROZEN coefficient with respect to the current Newton unknown is zero. Preserve the original frozen-coefficient tangent. Re-evaluating lambda at Newton trial temperatures would define a different nonlinear scheme requiring its own Jacobian and state discipline; it is not an accidental implementation option. Existing Fick/Fourier noncoupling regression requirements remain.

## 6. Physical limits, tensor projection and honest claims

Uniform T_q in the property and mobility laws is a leading-order small-RVE temperature approximation. Retain the imposed macro gradient for the linear cell corrector/flux, but do not feed that artificial unit-load temperature fluctuation into lambda_i(T). Doing so would turn the cell into a nonlinear temperature-dependent micro problem and invalidate unit-load superposition.

Before claiming thermal FE2, declare a physical RVE size, macro variation length and heat capacity per volume; demonstrate thermal diffusion across the RVE is fast relative to relevant macro forcing and morphology times. Estimate the physical temperature variation across the RVE (including corrector amplification), and show its induced relative variation of lambda_i and r is below pre-registered tolerances. A coarse check uses L_RVE*|grad T| times max|d(log lambda_i)/dT| and |d(log r)/dT|; it is a screening estimate, not a replacement for assessing the corrector. Without physical scale separation, label the run a mechanism-only prototype.

The CH free energy stays fixed. The macro heat equation does NOT include heat released by phase separation or the CH dissipation. Constant macro heat capacity and no such micro heat source are explicit approximations; the demonstration is not a fully energy/entropy-closed nonisothermal model. Gate the macro heat equation's own balance and conserved composition, not an invented combined free-energy Lyapunov law.

Return and record the full tensor. Retain the original pre-registered anisotropy criterion for any scalar macro projection; do not tune it after seeing results. Laminate tensor anchors are micro-side tests, not evidence that trace projection gives series conductivity. If the scalar criterion fails, report that failure and either select a separately declared fixture or approve a tensor macro extension; do not silently claim a general anisotropic FE2 capability.

Coarsening at fixed fraction need not produce a large change in effective conductivity. A weak morphology signal is a possible result, not permission to attribute the direct lambda_i(T) response to microstructural feedback.

## 7. Restart and response contract

Use the existing macro-state temperature input; extending its use does not require deciding C versus C++ linkage. Before freezing the thermal interface, document the case selector, law identifiers and named parameters, kelvin/SI conventions, validity interval, mapping identifier/coexistence pair, clock_scale, A, T_ref, effective-step cap, substep policy and scheme. Configuration is owned by the handle, never borrowed from temporary caller storage.

Checkpoint accepted bundles at macro-step boundaries. Persist macro time, per-point effective time, all micro fields and global material-point identities, macro temperature/state through the host, law/configuration fingerprints and all settings needed to reproduce the update schedule. Validate mismatches before altering live fields. Do not rely on the current generic checkpoint's model-name check to detect parameter changes: the existing parameter-fingerprint gap is not solved automatically. Do not infer tau = clock_scale*t once r varies.

Archive conductivity tensors with the actual morphology version and sampled temperature. Keep physical Fourier flux q = -Lambda*grad T distinct from the thermal cell's positive conductivity-times-load current convention. No cached response may be reused for a different temperature or morphology.

## 8. New gates (proposed names; all UNEXECUTED)

Numerical tolerances must be pre-registered in implementation from the cell residual/error budget, reduction roundoff and refinement order, not chosen after seeing the outcome. Existing tolerances are not weakened.

| Gate | Required evidence and failure controls |
|---|---|
| t.temperature_law | Pure-phase endpoints and independent temperature-law values at 500,600,700 K; admissibility/refusals; compare the actual assembled voxel field against the independent law, not only a helper callable. NaN-prefill outputs to catch unwritten components. |
| t.temperature_scaling | Frozen nonuniform morphology, identical map, common b: Lambda*(T) = g(T)*Lambda*(T_ref) in every tensor entry to a documented residual-based tolerance; verify unit-load currents and physical-flux sign. g(T_ref)=1. |
| t.temperature_laminate | Frozen pure-phase laminate, unequal b: each temperature recovers the harmonic series component and arithmetic parallel component. Check homogeneous-phase tensors too. Use declared phase fractions; do not compare a diffuse-interface Voigt field against a sharp two-phase formula. |
| t.mobility_clock | At constant T, compare actual adapter evolution against the unchanged reference solver with identical effective substeps. Prescribed temperature histories test clock accumulation; matched-total-clock histories compare under refinement, not an unjustified bit-exact claim for different update schedules. Compare fields and mass, not merely helper-computed times. |
| t.temperature_macro_anchor | Homogeneous single-phase micro response in a 1D macro slab, endpoint temperatures in range: at converged steady state physical flux equals -[K(T_right)-K(T_left)]/L, where K'(T)=lambda(T). Use the independent analytic antiderivative of the exponential law and spatial/time refinement. The steady T profile is nonlinear here; do not reuse the lambda-blind constant-conductivity profile anchor. |
| t.temperature_feedback | Paired same-seed T-lambda and T-feedback runs: independently show different effective clocks and morphology at a common physical time. Replay archived histories/morphologies to separate direct lambda(T) response from morphology response. Require any claimed morphology contribution to exceed measured numerical uncertainty; report a weak/absent signal honestly. |
| t.temperature_convergence | Independent macro dt, effective micro-substep and spatial refinements; retain resolved interfaces and fixed global seeds. Establish the expected first-order lagging behavior in its asymptotic regime. Check conserved composition and the macro heat balance with boundary fluxes/sources. |
| t.temperature_restart | Variable-temperature uninterrupted versus restarted trajectory with identical accepted update schedule; both clocks, fields, tensor and host state; deliberate law/map/clock-configuration mismatches refused transactionally. |
| t.temperature_parallel | np=1,2,4 where legal; exact independent serial micro responses only for identical inputs/seeds/schedules, macro fields within justified FEM tolerance. Different per-rank temperatures, substep counts and material-point counts; one-rank bad-temperature refusal with timeout. Retain S0 communicator-isolation gates. |

The demonstration uses a 2D macro rectangle and periodic 2D spinodal RVEs, fixed global seeds, declared mean composition, resolved-interface micro grid, fixed macro mesh and AMR disabled. Start from the original 64x64 cost envelope only as a measurement target; neither adequate resolution nor runtime is assumed. Select the actual clock scale, h_tau_max, forcing duration and macro size only after the standalone refinement and scale checks, then freeze the fixture before claiming acceptance.

## 9. Staging and close-out

- S0 remains infrastructure-only. Reserve/document the thermal configuration and dual-clock semantics before ABI freeze; do not claim that S0 proves thermal feedback.
- Preserve the original null/homogeneous and temperature-independent analytic stages.
- S3a / T-lambda: temperature-law, common-scaling, laminate and macro-anchor gates; demonstrate evolving morphology with direct temperature-dependent phase conductivities.
- S3b / T-feedback: effective-clock, feedback attribution, convergence, restart and asymmetric parallel gates. This becomes the first thermal-history-dependent morphology deliverable; T0 and T-lambda remain selectable controls.
- Lane F and its prerequisites are unchanged. Temperature-dependent thermodynamics and thermodynamically closed micro/macro heat exchange remain separately scoped future work.

Before implementation begins, cross-link this amendment from the original design and the documentation index, reconcile the corresponding Lane T stage/ABI tables, and record any accepted deviations. Preserve the historical review verbatim. The current amendment commit adds this companion contract only; those integration edits and every implementation/test remain outstanding. At close-out add actual commands, configurations, tolerances and measured outcomes, including weak signals or refuted expectations; never convert a proposed gate into a claimed pass without execution.
