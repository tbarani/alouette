# Pore migration: discrete match against PoroMigration test5

**Status: corrected source/algebra audit, independently rechecked 2026-11-16.
The first version was NOT reliable as written; §9 records its corrections.
No implementation change authorized by this note.** This is work order W02 of
[`ROADMAP_PORE_SLOTH_ALIGNMENT.md`](ROADMAP_PORE_SLOTH_ALIGNMENT.md). It records
what the audited reference actually assembles, term by term, and what alouette's
mixed-boundary driver assembles today. It does **not** establish agreement, a
migration rate, or a validated test5 reproduction.

**Target amendment:** the user subsequently selected **test6** as the
reference. This document remains the historical test5 audit; its staggered
schedule and proposed fixture do not define the new target. Test6 uses a
joint `(phi, psi)` Newton solve before steady heat and concentration update.
Its block Jacobian, coefficient evaluation states and accepted/old auxiliary
temperature histories still require a dedicated audit. No SLOTH build/run
is authorized.

## 1. Provenance and limits

| Item | Value |
|---|---|
| PoroMigration | `026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f` (`dev-ci-11_26`) |
| SLOTH | `46e7b11` (extension points for user-defined integrators) |
| Local SLOTH checkout | `e5e39b0` — **NOT** the matched revision; it lacks the extension points |
| Matched SLOTH tree used here | `/tmp/opencode/sloth-audit-46e7b11` (read-only) |
| alouette | `4bfb7f9` + the uncommitted potential-primary/boundary work |

The verification compared 23 inspected PoroMigration/SLOTH files byte for byte
against the named git objects; all matched. Full commit IDs and SHA-256 values
are in `evidence/pore_sloth_alignment/w02_verify/source_identity.json`.
This identifies the inspected files, not every file in either build.

The matched pairing is the one established in
`STATUS_NONPERIODIC_BC_2026-11-16.md` (§Scope). The local SLOTH checkout and the
headers under `/home/tb263902/projects/SlothInstall` are older and must not be
used to answer evaluation-state questions.

**Not established by this audit:** a reference trajectory, a test5 command, a
physical migration rate, AMR equivalence, or that any alouette run matches the
reference. This document is a *source* audit plus the fixture decisions it
forces.

## 2. The reference residuals, as assembled

Notation: `phi` is the phase (1 solid, 0 vapor), `T` the temperature, `psi = mu/T`
the potential, `rho` the concentration. Superscript `n` is the accepted state;
un-superscripted symbols are the trial unknowns at `n+1`. `A_k u = -div(k grad u)`
is the positive finite-element operator, and `b_k` the Dirichlet right-hand side.

### 2.1 Phase (Allen–Cahn + SolidGas + time derivative)

`test5/main.cpp:297-305` builds
`IntegratorList{"AllenCahn", SolidGas}` with `TimeScheme::EulerImplicit` and
`"TimeDerivative"`, and `-semi_imp` optionally appends
`PhaseChangeStabilization`.

```text
R_phi = (phi - phi^n)/dt
        + M [ lambda A_1 phi + W'(phi) ]
        - M p'(phi) Delta_rho T^n (psi^n - psi_eq(T^n))

Delta_rho = rho_s    (test5's default real_delta_rho=false)
```

- `M` is the supplied `Mobility` coefficient. `AllenCahnNLFormIntegrator`'s
  `get_mob_at_ip` returns `eval_coefficient(mobility[blk], values, aux_values,
  blk)`; the fixture supplies a **scalar**, so no auxiliary temperature enters.
- `lambda = 1.5 sigma eps`, `omega = 12 sigma/eps` (`main.cpp:97-98`).
- The SolidGas force is `-delta_rho_eq * delta_pot * T`
  (`SolidGasPhaseChangeNLFormIntegrator.tpp:104-122`), multiplied by the
  derivative of the interpolation potential in the weak form
  (`MeltingBaseNLFormIntegrator.tpp:150-162`). So the `p'(phi)` factor is
  present and the barrier/driving terms are evaluated at the **trial** `phi`.
- `delta_rho_eq = rho_s - rho_v,eq` only when `real_delta_rho` is true; the
  default is **false** (`...:140-141`), so `delta_rho_eq = rho_s` and the
  reference uses the physical `rhos = 3.91e4` in the driving force.
- For this one-pass schedule, the phase auxiliaries are accepted `T^n,psi^n`
  (see §3). The `rho_s-rho_v` alternative must not appear as the default
  residual when `real_delta_rho` is false.
- The barrier sign is **positive in the residual**: the weak assembly adds
  `M W'` (`AllenCahnNLFormIntegrator.tpp:163-166`). It is negative in the
  evolution rate. The first report confused those two conventions.

### 2.2 Heat (steady, with latent source)

`test5/main.cpp:307-312` builds a `SteadyOPE` with `{"Fourier",
LatentConcentration}`; there is **no heat-capacity term**.

```text
A_k(phi) T - b_T = +H_EVAP xi rho_s,scaled (phi - phi^n)/dt
k(phi)     = (p(phi) kappa_s + (1-p(phi)) kappa_g) xi
```

- The latent coefficient is `-H_EVAP * rhos_scaled * xi` (`main.cpp:127-128`),
  a constant: `LatentConcentrationNLFormIntegrator.tpp:280-294` evaluates the
  coefficient at the trial state but the expression has no phase dependence.
- The increment is the **actual** trial-minus-accepted phase increment.
- `p` is the clamped interpolation (`TwoPhaseConductivity` clamps).
- The integrator ADDS the negative latent coefficient to its weak residual,
  so moving that term to the RHS changes its sign. This is the same positive
  source used by alouette; no unexplained "sign convention absorbed" is needed.

### 2.3 Potential (transient, with two history sources)

`test5/main.cpp:314-321` builds a `TransientOPE` with
`{PotentialDiffusion, LatentConcentration, TemperatureTimePotential}` and
`PotentialTimeDerivative`, Euler implicit.

```text
R_psi = C (psi - psi^n)/dt
        + A_M psi - b_psi
        + b (phi - phi^n)/dt
        + theta (T - T^n)/dt
```

Here `A_M=-div(M_psi grad)` is positive. The diffusion weak form adds a
positive stiffness (`DiffusionNLFormIntegrator.tpp:150-158`). The first report
incorrectly printed `+div`, which would describe anti-diffusion.

with the generated coefficients (`coefficients.json`):

```text
C      = (rho_v,eq(T)/R) [1 - p(phi) (1 - 1/k)]          (StaggeredSusceptibility)
M_psi  = xi D_v (1 - p(phi)) rho_v,eq(T)/R               (StaggeredPotentialMobility)
b      = p'(phi) xi rho_s,scaled                         (StaggeredLatentConcentration)
theta  = (1-p) rho_v,eq/T (3/2 - psi/R) + psi C/T        (StaggeredThetaPsi)
```

`k = 1e4` is fixed in the JSON; the runtime `-k` flag does not reach these
generated expressions. `rho_s,scaled = rhos_tilde` when `rho_scaling == 1`
(`main.cpp:74-75`).

### 2.4 Concentration

`test5/main.cpp:279-280` builds a `ConcUpdate` property problem. Its variable
declares Dirichlet data `rhos_scaled` on both y ends and Neumann on x
(`main.cpp:85-87`). `rho` is algebraic, not evolved. A declared BC alone does
not prove that the property-update path enforces it; see F5.

## 3. Evaluation-state semantics (the rule that decides everything)

`SlothNLFormIntegrator.tpp:309-326`:

```cpp
return coef.compute(coef.is_implicit() ? u : un, aux_values);
```

- `Scheme::Implicit` → evaluated at the **trial** unknown `u` at the end of the
  step (`values_at_end_of_step`, `TimeNLFormIntegrator.tpp:187`).
- `Scheme::Explicit` → evaluated at the **old** unknown `un`.
- Auxiliary fields are passed as `[aux_current..., aux_old...]`
  (`SlothNLFormIntegrator`'s `vaux_gf_` construction; see also
  `TemperatureTimePotentialNLFormIntegrator.tpp:119-125`).
- `get_physical_time_step()` falls back to the stage step
  (`SlothNLFormIntegrator.tpp:695-696`); for Euler they coincide.

The `Explicit/Implicit` choice applies to the **primary unknown**, not to
the auxiliary arguments. During the potential solve the already-updated
`phi,T` auxiliaries are current, even when `C` is marked Explicit.
`C` has no psi dependence, so this tag does NOT make it `C(phi^n,T^n)`.
The phase solve reads accepted T/psi; the subsequent heat and potential
problems see the newly promoted phase/temperature in the staggered order.

Applied to test5's declarations:

| Coefficient | Scheme | Variables | Aux | Consequence |
|---|---|---|---|---|
| `StaggeredSusceptibility` | Explicit | `psi` | `phi,T` | `C = C(phi,T)`; the `psi` variable is unused |
| `StaggeredThetaPsi` | **Implicit** | `psi` | `phi,T` | `theta = theta(phi,T,psi_trial)` — **psi-dependent** |
| `StaggeredPotentialMobility` | Implicit | `psi` | `phi,T` | `M = M(phi,T)`; `psi` unused |
| `StaggeredLatentConcentration` | Implicit | `psi` | `phi,T` | `b = b(phi)`; `psi` unused |
| `Stabilization*` | Explicit | `phi` | `T` | used only with `-semi_imp` |

`TemperatureTimePotentialNLFormIntegrator.tpp:313-326` assembles the Jacobian
entry `d(theta)/d(psi) * (T - T^n)/dt`. So the reference's potential equation is
**implicit but linear in `psi` for the specified generated coefficients**.
Newton infrastructure is used, but `theta=alpha+beta*psi` has zero second
derivative with respect to psi. See F1 for the exact linear rearrangement.

## 4. Term-by-term comparison with alouette's boundary driver

alouette's `BoundaryPoreSolver::step()` (`src/time/BoundaryPoreSolver.cxx`) is
the object of comparison. Its phase source and thermal latent term were already
transcribed in `DESIGN_BC_PORE_SCHEDULE_2026-11-16.md`.

| Term | Reference | alouette boundary driver | Status |
|---|---|---|---|
| Phase time term | `(phi-phi^n)/dt`, Euler implicit | same | match |
| Phase gradient energy | `M lambda A_1 phi`, implicit | `M lambda A_N phi` through the SPD mass-plus-operator matrix | match (discretisation differs) |
| Phase barrier `W'` | at trial `phi`, implicit Newton | at `phi^n`, lagged | **structural** |
| Phase driving force | `-M p'(phi) rho_s T (psi-psi_eq(T))`, trial `phi`, aux `T,psi` | at `phi^n, T^n, psi^n` | **structural** |
| Phase mobility | scalar, computed at `p.temp` | scalar `p.mobility` | match (value depends on the fixture, §5) |
| Heat operator | `-div(k(phi) grad T)`, steady, clamped `p` | same FV operator, harmonic faces | match (discretisation differs) |
| Heat latent RHS | `+H xi rho_s,scaled (phi-phi^n)/dt`, no `p'` | same | match |
| Heat capacity | none (steady) | none (steady) | match |
| Potential time | `C (psi-psi^n)/dt`, `C` at current `phi,T` | same | match |
| Potential diffusion residual | `A_M psi = -div(M grad psi)` | same FV operator | match (discretisation differs) |
| Potential latent | `b (phi-phi^n)/dt`, `b = p'(phi) xi rho_s,scaled` | same | match |
| Potential thermal | `theta(phi,T,psi_trial) (T-T^n)/dt` | `theta(phi,psi^n,T) (T-T^n)/dt` | **structural** |
| Concentration | algebraic `ConcUpdate`, uses unclamped `p_raw` in final mixture; rho BCs declared | algebraic `rho_of`, uses clamped mixture | **off-range mismatch; BC enforcement not established** |
| Pre-initialization | steady AC → steady heat → `psi_eq(T)` → `rho` | tanh + linear `T` + `psi_eq(T)` (CLI) | **missing** |

## 5. Findings

### F1 — `theta` is evaluated at the trial `psi` in the reference

`StaggeredThetaPsi` is `Scheme::Implicit` with `variables: psi`, so the reference
evaluates `theta` at `psi^{n+1}` and its Jacobian carries
`d(theta)/d(psi) * (T-T^n)/dt`. alouette evaluates `theta` at `psi^n`.

Analytic sensitivity, from the reference expression:

```text
theta = (1-p) rho_v/T (1.5 - psi/R) + psi chi
d(theta)/d(psi) = chi - (1-p) rho_v/(R T) = p/a_s
```

For fixed current phi and T, write:

```text
alpha = 1.5 (1-p) rho_v/T
beta  = p/a_s
theta = alpha + beta psi
```

The complete reference potential equation can therefore be solved as ONE
linear system:

```text
[(C + beta DeltaT)/dt + A_M] psi_new
  = C psi^n/dt + b_psi - b DeltaPhi/dt - alpha DeltaT/dt
```

where `DeltaT=T_new-T^n` and `DeltaPhi=phi_new-phi^n` are fixed during that
subsolve. **Implemented** as `BoundaryPoreStepParams::potential_theta`
(`Lagged` default, `Trial` reference-faithful); `Trial` is still one linear
solve, not a nonlinear iteration.

The modified matrix is SPD whenever both temperatures are positive, and this
is a theorem, not a hope. Write `w = (p/k)/(p/k + 1-p)`, which lies in
`[0,1]`:

```text
beta/C = w/T
C + beta DeltaT = C [(1-w) + w T_new/T]
                >= C w T_new/T > 0
```

So the solver's non-positive-mass guard is **defensive and unreachable on a
physical state**; it cannot be exercised without first violating the
positive-temperature guard. The first version of this note said strong
cooling could violate SPD. That was wrong: cooling by at most `T` keeps the
form positive, and `T_new <= 0` is refused earlier. The identity is pinned by
`bc.pore_driver`'s `spd_min` check over `phi in [0,1]`, `T in [1999,2001]`
and `T_new in [1,4000]`.

In the **solid** (`p = 1`): `C = rho_v/(k R)` and `d(theta)/d(psi) = rho_v/(k R T)`,
so the residual difference between old and new `psi` is a fraction

```text
(d theta/d psi) (psi^{n+1}-psi^n) (T^{n+1}-T^n)/dt
--------------------------------------------------  =  (T^{n+1}-T^n)/T
        C (psi^{n+1}-psi^n)/dt
```

of the capacity term, when the divided increment is nonzero. In the vapor
(`p = 0`) the sensitivity vanishes exactly; it is also nonzero in mixed cells.
For `0<=p<=1` and the same physical coefficients in both codes, the general ratio is

```text
[ (p/k) / (1-p+p/k) ] DeltaT/T.
```

Its magnitude is bounded by `abs(DeltaT/T)`. The examples `5e-4` at 1 K and
`5%` at 100 K (T=2000 K) are **local residual-term ratios**, not measured
trajectory errors, stability guarantees or global solution-error bounds.
The lagged-theta discrepancy is real, but the first report's claim that it
requires a nonlinear potential solve was wrong.

### F2 — The reference's phase solve is nonlinear; alouette's is lagged

The barrier and the SolidGas driving force are evaluated at the trial `phi`
inside Newton. alouette lags both at `phi^n`. The existing boundary driver is
therefore a first-order semi-implicit variant, not the reference's scheme. The
scalar `--stabilization` knob is unrelated to SLOTH's
`PhaseChangeStabilizationNLFormIntegrator` (which is `K = S L/(C + dt M/l^2)`,
`S = rho_s T`, `L = xi rho_s_tilde p'`, `C = T chi`, and multiplies
`M_phi h'(phi) K (phi-phi^n)`).

### F3 — `rhos_tilde` is the fixture's largest ambiguity

| Source | `rhos_tilde` |
|---|---|
| `TestParameters.hpp:56` default | **`3.91e4`** |
| `clusters/run_example_pleiades.sh:35` | `5.0e-6` (that script launches **test2**) |
| `alouette::PoreMigrationParams` default | `5.0e-6` |

`rho_scaling = 1` makes `rho_s,scaled = rhos_tilde` (`main.cpp:74-75`), so this
one number sets:

- the heat latent coefficient `H xi rho_s,scaled`,
- the potential latent `b = p' xi rho_s,scaled`,
- the solid equilibrium concentration branch used by `ConcUpdate` (not the
  physical `rho_s` in the SolidGas driving force),
- `mob_default = D_v/(1.5 eps^2 a_v(T) rhos rho_s,scaled)`,
- the pre-calculation tolerance factor `1000 rhos/rho_s,scaled`
  (`main.cpp:260`).

Recomputed constants at 2000 K (`R=8.314462618`, `D_v=1e-3`, `eps=1e-6`,
`rhos=3.91e4`); these are algebraic calculations, not runtime measurements:

| Quantity | `rhos_tilde = 5e-6` | `rhos_tilde = 3.91e4` | Ratio |
|---|---:|---:|---:|
| `mob_default` [m^3/(J s)] | `0.1244658637869486` | `1.591635086789624e-11` | inverse density ratio `7.82e9` |
| heat/potential latent scale | `5e-6` | `3.91e4` | `7.8e9` |
| pre-calc AC tolerance factor | `7.82e12` | `1.0e3` | `7.8e9` |

With `ac_abs_tol = ac_rel_tol = 1e-17` (`TestParameters.hpp:86-87`), the
pre-calculation receives absolute and relative tolerance PARAMETERS
`7.82e-5` with the script value, versus `1e-14` with the source default.
These are not a measured final residual or proof of zero relaxation.
With computed default mobility, changing `rhos_tilde` also scales the phase
residual through M; absolute tolerance alone cannot establish how many
Newton steps run. Initial residuals and solver stopping rules are needed.
With explicit `-mob 250`, mobility does NOT change when `rhos_tilde` changes.
The earlier blanket claim of a `7.8e9` mobility change was conditional on
`-mob 0` and must not be applied to a fixed-mobility fixture.

No authoritative test5 production command was identified in the inspected
launchers. Pleiades launches **test2** (`run_example_pleiades.sh:32`);
Topaze launches **test4** (`run_example_topaze.sh:47`). Both provide the
`50x300 um`, `-mob 250`, `-rhos_tilde 5e-6` candidate overrides.
The first report incorrectly claimed both scripts launch test2.

### F4 — The pre-initialization sequence is absent from alouette

The reference runs, before the first coupled step (`main.cpp:252-289`):

1. steady Allen–Cahn (`SteadyOPE {"AllenCahn"}`) with the scaled tolerance;
2. steady heat (`SteadyOPE {"Fourier"}`, no latent);
3. `psi = psi_eq(T)` (`PotUpdate`);
4. `rho` from `ConcUpdate`.

alouette's `boundary_pore_run` starts from a tanh pore, a linear temperature and
`psi = psi_eq(t_lin)`; it does not relax the phase or solve the heat equation
first. Whether the reference pre-calculation performs meaningful relaxation
must be measured; raw tolerance scaling alone does not answer that (F3).

### F5 — Concentration clamp mismatch is confirmed; boundary enforcement is not

`ConcUpdate.hpp:176-192` computes `p = clamp(p_phi,0,1)` but the FINAL
mixture uses `p_phi`, not `p`. alouette's `rho_of` uses the clamped weight.
The laws agree on `0<=phi<=1` with matched constants but can differ after
overshoot. At equilibrium psi, T=2000 K and `rhos_tilde=5e-6`:

| phi | raw p | reference rho [mol/m^3] | alouette rho [mol/m^3] |
|---|---:|---:|---:|
| -0.1 | -0.01156 | `5.561656962065451e-7` | `6.06949361586604e-7` |
| 1.1 | 1.01156 | `5.05078366538007e-6` | `5e-6` |

This is a real source-level mismatch, not permission to remove alouette's
clamp. Characterize it and agree the desired reference scope before a change.

The reference rho variable DECLARES Dirichlet values on the y ends.
However, `ConcUpdate` assigns its algebraic output over all supplied entries,
and `PropertyProblem.tpp:447` calls its `compute` directly. The declaration
alone does not prove essential DOFs are re-imposed after the update. The
first report's assertion that the boundary rows necessarily differ was
unverified; final enforcement remains an explicit check.

Also, test5's phase/heat/potential problems use phi/T/psi auxiliaries, not
the reconstructed rho. An output difference in rho is not by itself evidence
of a different phase trajectory. Trace any feedback before making that claim.

### F6 — What already matches

- The heat equation has no capacity term in either code.
- The heat latent source carries no `p'` in either code.
- The potential latent `b` carries `p'` in both.
- `C`, `M_psi`, `b`, `theta` expressions agree with the listed reference
  coefficients in their physical range when constants match, `k=1e4` and
  the mobility interpolation is order 5. This is not an arbitrary-parameter
  or generated-kernel execution equivalence claim.
- The phase mobility is a constant in both; the reference computes it at
  `p.temp`, not the local temperature.
- The SolidGas force uses the physical `rhos`, not `rho_s,scaled`.
- The schedule is one-pass staggered `phi → T → psi`, with each problem's
  history promoted immediately (already recorded in
  `DESIGN_BC_PORE_SCHEDULE_2026-11-16.md`).

## 6. Decisions required before W03/W04

1. **Target case.** Confirm unstabilized test5 (`-no_semi_imp`) as the initial
   target, and confirm test6 (monolithic phase/potential) stays out.
2. **`rhos_tilde`.** Choose `5e-6` (script value, the value alouette's example
   and the earlier notes assume) or `3.91e4` (source default). Computed default
   mobility changes by `7.82e9`; an explicitly fixed mobility does not.
3. **Mobility.** Choose `-mob 250` (script) or `-mob 0` (computed default).
   Both are legal with either density value, but all four combinations are
   distinct fixtures and must not be conflated.
4. **Geometry.** Choose test5 source defaults (`5e-5 × 1e-4 m`, `10 × 20`,
   `c_y = 5e-5`) or the test2 script geometry (`5e-5 × 3e-4 m`, `10 × 60`,
   `c_y = 2.5e-4`). The half-pore stays on the right wall either way.
5. **AMR.** Uniform comparison requires `-no_amr_phi -no_amr_pot`. Confirm that
   the reference comparison is uniform-grid, with AMR sensitivity a later item.
6. **`theta` treatment.** For an exact discrete match, use the trial-psi
   dependence through the linear rearrangement in F1, after checking the
   matrix properties. Keeping old psi is a different approximation, not a
   prerequisite fixture decision. The local ratio does not bound trajectory
   error, so it cannot justify bypassing the faithful treatment.

   **Implemented 2026-11-16:** `PotentialTheta::Trial` is available and
   checked; `Lagged` remains the default so the v1 arithmetic stays
   byte-identical. A reference-matching fixture must select `Trial`
   (`--potential-theta trial`).

## 7. Proposed frozen fixture (pending decisions)

```text
Poro_ThermalCoupling2Damrtest5
  -nx 10 -ny 20 -lx 5.0e-5 -ly 1.0e-4
  -c_x 5.0e-5 -c_y 5.0e-5 -rad 2.5e-5 -ax 1.0 -ay 1.0
  -eps 1.0e-6 -temp 2000 -gradt 1.0e5
  -sig 0.57 -diffu 1.0e-3 -k 1.0e4
  -k_s 2.25 -k_g 0.63 -xi 1.0 -rho_scal 1.0
  -rhos 3.91e4 -rhos_tilde <DECISION> -mob <DECISION>
  -dt 1.0e-9 -tend <N*dt> -end_iter <N>
  -no_amr_phi -no_amr_pot -no_semi_imp
```

Every value above is a **proposal**; the `<DECISION>` entries block the run.
The reference must also be run with `-no_semi_imp` explicitly, because the
default is already false but the resolved `Simulation_params` must show it.
`-tend` controls final physical time. `-end_iter` only selects an iteration
for specialized grid-function saving (`main.cpp:242-249`); it does NOT set
the number of steps. The first report omitted `-tend` and would therefore
have retained the default one-step final time regardless of N.

## 8. Next work order

W03 (prescribed-state one-step comparison tool) is the correct next step, but it
needs the §6 decisions to freeze its fixture. The first executable artifact
should be a tiny uniform-mesh reference run that dumps `phi, T, psi, rho` and
the pre-initialization diagnostics, so the projection and the first coupled step
can be compared before any long run.

## 9. Verification record and limitations

The first report required these material corrections:

1. Phase residual barrier sign: `+W'`, not `-W'`.
2. Heat latent RHS: positive H times the phase rate, not negative.
3. Potential diffusion residual: `-div`, not `+div`.
4. Default phase driving uses `rho_s`, not `rho_s-rho_v`.
5. Trial-psi theta is affine; the specified potential subproblem is linear.
6. `DeltaT/T` is a local residual-term ratio, not a solution-error bound.
7. Topaze launches test4; only Pleiades launches test2.
8. Concentration clamping is NOT equivalent outside the physical phase range;
   the declared rho boundary does not by itself establish enforcement.
9. Raw tolerance scaling does not prove relaxation/no relaxation.
10. Default mobility scaling is conditional on `-mob 0`; its SI unit is
    `m^3/(J s)`, not `1/s`.
11. The command needs `-tend`; `-end_iter` is not a step-count control.

Reproducible evidence:

- `evidence/pore_sloth_alignment/w02_verify/verify_algebra.py`: symbolic
  identities, constant calculations, clamp counterexamples and analytical
  sign checks; results in `algebra_results.json`.
- `verify_sources.py`: 23 inspected-file vs git-object byte comparisons;
  results and SHA-256 values in `source_identity.json`.
- `README.md` in that evidence directory gives exact commands and scope.

These checks are **not** a reference finite-element assembly execution,
generated-kernel comparison, pre-initialization run, matched trajectory,
or a completed W00/W01 baseline. The earlier W02 declaration of completion
was premature: its planned assembly-path coefficient sweep and nonzero
uniform-increment run remain unexecuted. No production solver, external
source or physical fixture was changed by this report verification.
