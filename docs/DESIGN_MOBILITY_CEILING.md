# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
/**
 * \file DESIGN_MOBILITY_CEILING.md
 * \brief Design note: the thermal/phase-field mobility ceiling -- two
 *        observations, three candidate mechanisms, and the experiments that
 *        discriminate them, to run BEFORE any scheme change.
 * \author Tommaso Barani
 *
 * Revision 6. RESOLVED: the ceiling was a SIGN ERROR in the model's enthalpy,
 * not a property of the model. The `-beta h'^2` "anti-damping" tracked below
 * was the at-fixed-H feedback of an enthalpy carrying `+S_L h(phi)` where the
 * internal energy requires `-S_L h(phi)`. With the sign fixed the entry is
 * DAMPING, the probe runs `L_phi = 10, 30, 100` stable to `t = 12` (they were
 * NaN at `t ~ 5.4-8.0`), and the `s ~ ln T` thermodynamics this note proposes
 * as "what is left" is NOT needed for the ceiling. The sections below remain
 * accurate about what they MEASURED; their premise -- that the model was right
 * and the scheme at fault -- was the error. Full derivation and post-mortem:
 * docs/DESIGN_THERMAL_LATENT_SIGN.md.
 *
 * Revision 5. Section 11 reports the local-solve experiment: it ran, it did
 * NOT succeed, and it was MIS-SPECIFIED. The fixed-H local relaxation is
 * ill-posed for this model, and the reason is the same quadratic-potential
 * artifact AGENTS.md already flags. Three routes are now closed.
 *
 * Revision 4. Section 10 adds the literature comparison. It corrects section
 * 9's conclusion in one respect: "no time scheme can fix it" was too strong.
 * The eigenvalue IS the operator's, but the DYNAMICS ARE BOUNDED, and a local
 * implicit solve of the phi relaxation -- the standard treatment in the
 * solidification literature -- follows the flow instead of amplifying it.
 *
 * Revision 3. E1a/E1b/E1c have RUN (section 8). The answer is H2 for O1 and H1
 * for O2, with H3 excluded: the racing is the initial condition and the NaN is
 * not. The contingent design is therefore 5.2, and 5.1's cheap outcome is
 * unavailable.
 *
 * Revision 2. The first draft made the evidence "favour" a physical runaway over
 * a numerical gain, on the strength of a saturation argument that does not hold
 * (section 3). It also used the mobility relation in a regime where it is
 * invalid, and it conflated two observations that probably have different
 * mechanisms. This revision records the challenges and what survived them;
 * nothing else about the first draft's stance changes: no scheme code before the
 * experiments run.
 */

# The mobility ceiling: design note (rev 2)

## 1. Two observations, not one

The boundary measurement (`tests/test_stefan_probe.cxx`, one knob at a time, all
variants concurrent) contains TWO distinct behaviours that must not be merged:

```text
L_phi=100, S_L=0   plain Allen-Cahn, mobility 100     STABLE to t=12
L_phi=0,   S_L=1   thermal machinery alone            STABLE
L_phi=3,   S_L=1   coupled, small mobility             STABLE -- but RACES:
                    dT_kin -> 280% of dT, s -> 4.4x the target
L_phi=10,  S_L=1   NaN at t ~ 8.0
L_phi=30,  S_L=1   NaN at t ~ 5.4
L_phi=100, S_L=1   NaN at t ~ 5.4
L_phi=100  + S_phi=5000, or S_H=5000, or dt/4          NaN, unchanged
```

**O1 (racing at `L_phi = 3`)**: stable, fields bounded, but the interface is
kinetics-dominated. **O2 (NaN at `L_phi >= 10`)**: the run goes non-finite in
~1.3 time units. O1 is explained by the model's own kinetics; O2 is the thing
that blocks `L_phi ~ 80`. Any hypothesis must be tested against O2, not O1.

## 2. Three candidate mechanisms for O2

**H1 -- explicit-coupling gain.** The two cross terms in `explicit_rhs` are
pointwise products of two fields (`-L_phi (S_L/T_m) h'(phi) T` and
`-S_L (h''|grad phi|^2 + h' lap phi)`), hence convolutions in Fourier space and
not diagonal symbols. The loop `phi -> h(phi) -> H -> T -> dfdphi -> phi` is
treated explicitly end to end; above some mobility its gain exceeds 1.

**H2 -- physical runaway destroying resolution.** The IC (the similarity
solution) puts the interface at `T_m`; the model demands
`dT_kin = v T_m/(3 eps L_phi S_L)`. The interface accelerates into colder liquid,
the profile sharpens, and once it is thinner than `dx` the grid cannot represent
it. This is real for O1 -- the racing is exactly this -- but see section 3 for
why it is a poor explanation of O2.

**H3 -- representability / aliasing.** NaN is the COMMON ENDPOINT of H1 and H2
(and of a third route): as the profile sharpens, its spectral content piles into
the truncated modes, pointwise products alias, and the explicit terms diverge.
H3 is not an independent cause of O2 so much as the shared final step -- which is
why "the run NaNs" cannot be read as evidence for a mechanism. What discriminates
is the STATE'S APPROACH to the NaN, which the probe does not currently record.

## 3. What the evidence does and does not support

**The saturation argument -- which this note's first draft built its case on --
does not hold.** The draft argued: a gain proportional to `L_phi` must fail
measurably EARLIER at `L_phi=100` than at `L_phi=30`, but both blow at t~5.4, so
H1 is disfavoured. That is wrong. A two-leg loop gain is
`g = g_phi(L_phi) * g_thermal`: the `phi` leg saturates at its infinite-mobility
limit, so ABOVE some mobility the loop gain -- and hence the blow-up time -- is
`L_phi`-independent. Identical blow-up times at 30 and 100 are what H1 predicts.
(The same observation, "saturates near the thermal rate", was used in commit
`8e15728` to SUPPORT the gain reading. An observation used to support both sides
of a question discriminates nothing, and that is the lesson of this revision.)

**The fuel argument cuts against H2 for O2.** H2's fuel is the IC inconsistency,
which SHRINKS with `L_phi`, while the blow-up gets FASTER:

```text
  L_phi    dT_kin at the IC    blow-up
     3        23.6% of dT      stable (O1)
    10         7.1%            t ~ 8.0
    30         2.4%            t ~ 5.4
   100         0.7%            t ~ 5.4
```

At `L_phi = 100` the model's true solution is diffusion-limited -- `dT_kin` is
0.7% of `dT` and the drift number is `P = v/(eps L_phi W) = 0.0021`, so there is
no sharpened profile and no runaway to amplify a 0.7% transient, which should
DECAY. Yet O2 occurs there in ~1.3 time units. H2 has no mechanism for that; H1
(or H3 seeded by roundoff once a gain exists) does.

**A quantitative claim from the first draft is invalid where it was used.** The
draft computed `P = 4.2` and profile width `kappa/v = 0.008` from the mobility
relation `v = 3 eps L_phi dF` -- a relation whose validity REQUIRES `P << 1` --
and then used those numbers at `P = 4.2` to argue the profile is unresolvable.
A relation cannot be evaluated in the regime that violates its own assumption.
The racing observation O1 stands; those two numbers do not.

**Conclusion: NEITHER mechanism is established for O2.** The honest reading is:
H2 is established for O1 (the racing is the model's own kinetics-dominated
solution, reached from an inconsistent IC); H1 is plausible, untested and
unrefuted for O2; H3 is the shared final step. The instrumentation so far
(max, min, NaN) cannot discriminate them.

## 4. The experiments, revised

**E1a -- kinetically-consistent IC at `L_phi = 3`.** Where H2's fuel is largest
(23.6%) and its prediction sharpest: the racing should become the corrected
steady law, `s(t)` following the kinetically-reduced similarity solution with
`dT_eff = dT - dT_kin` and `lam_eff` from `sqrt(pi) lam erfc(lam) e^{lam^2} =
dT_eff/S_L` (a one-line fixed point, since `dT_kin` depends on the velocity and
the velocity on `lam_eff`). Predicts: no transient runaway, `P <= 0.36`
throughout. This tests H2 where H2 is strong. It says nothing about O2.

**E1b -- the same consistent IC at `L_phi = 10, 30, 100`.** ASYMMETRIC, and the
note must say so: if any of these is STABLE, H1 is killed at that mobility and
the ceiling was an IC artifact -- the decisive outcome, and `L_phi ~ 80` becomes
runnable. If they still NaN, that is AMBIGUOUS: it is consistent with H1, and
also with H2/H3 seeded by the residual 0.7-7% inconsistency, since any positive
gain amplifies any seed. Do not read E1b instability as H1 confirmed.

**E1c -- instrument the approach to the NaN.** The discriminator the first draft
omitted. Dump `phi(x)` and `T(x)` at several times approaching the blow-up, and
classify:

- interface-localised sharpening, decaying away from the interface -> H2, or H1
  acting at the interface;
- GLOBAL high-mode ringing, growing everywhere -> H3/aliasing;
- growth localised in the interface band without sharpening -> H1's loop.

Plus one cheap aliasing knob: a run with `set_dealiasing(false)`. If the blow-up
time moves materially, truncated-mode aliasing is implicated.

**E2 (only if E1 suggests H1) -- the direct linear test.** The semi-discrete
coupled operator linearised at the actual interface profile has a spectrum; if
it has an eigenvalue with positive real part, H1 is proven, and the growth rate
prediction can be checked against the measured blow-up times. The codebase has
precedent for exactly this analysis (`thermal.phase_field` CASE 5 builds the
linearisation and compares trajectories against `expm(J dt)`), so this is an
extension of an existing gate, not a new method.

## 5. Design, contingent

### 5.1 If E1 shows stability at high mobility: no scheme change

**UNAVAILABLE -- E1b came back unstable (section 8).** Kept for the record: this
was the cheap outcome, and it is ruled out.

### 5.2 If E1/E2 confirm H1: the coupled-block scheme

**WITHDRAWN. E2 shows the fix cannot work.** E1 established H1 (section 8) and
E2 then located the unstable eigenvalue in the SEMI-DISCRETE OPERATOR: no `dt`
and no time-scheme constant appears in the 2x2, so no time discretisation removes
it. See section 9. The coupled-block candidates below are kept only as a record
of what was considered. What the fix CANNOT be: a symbol. A constant implicit
addition cancels between the scheme's numerator and denominator exactly, which
is why `S_phi = 5000` does nothing. The candidates, in increasing cost:

1. Gauss-Seidel sub-iteration on the coupled block (alternate
   `phi^{n+1}` with the coupling at `H^{(k)}`, `H^{n+1}` with the source at
   `phi^{n+1}`, to a tolerance). A sequential iteration can converge where the
   simultaneous one diverges.
2. Predictor-corrector, two passes. Reduces the gain per step rather than
   removing it; acceptable only if E2 shows a modest requirement.
3. Strang splitting with the coupling in its own sub-step. Most invasive.

Either way the work lands in `time/` or in the model's step contract, not in
`fft/`, and goes through review before code -- the AGENTS.md rule.

### 5.3 If E1c shows H3: resolution, not stability

Then the state is leaving the representable manifold before any "instability" in
the scheme sense, and neither a symbol nor a coupled-block solve fixes that. The
responses are resolution (not available adaptively here) or bounding the state --
both out of scope for this validation, and the honest outcome is that the
pre-registered parameter set cannot be run at `L_phi ~ 80` on a fixed grid.

## 6. What this note corrects in its own first draft

- Section 3's saturation argument is withdrawn: a saturating two-leg gain
  predicts exactly the observed saturation, so the observation discriminates
  nothing between H1 and H2.
- The `P = 4.2` / width `0.008` numbers are withdrawn: they evaluate the mobility
  relation at a drift number that violates its own validity condition.
- The claim "the evidence favours H2" is withdrawn. What the evidence supports:
  H2 for O1 (the racing), nothing established for O2.
- O1 and O2 are now separated; the first draft treated the NaN as the only
  observation and used O1's explanation as a candidate for O2's cause.
- H3 is added: NaN is the shared endpoint, so "it went NaN" is not evidence for
  any mechanism, and E1 as first specified was asymmetric without saying so.

The first draft's stance survives unchanged: the observation set is real, `P`
as a group is the right way to state the moving-profile regime, and **no scheme
code is written before the experiments run.**

## 7. Risks

- The largest risk is unchanged and is the reason this note exists: writing a
  coupled-block scheme that lifts a ceiling which was never a stability ceiling.
- E1b's ambiguity is a trap: an unstable E1b run will look like "H1 confirmed"
  and is not. E1c exists to close that gap.
- The racing at `L_phi = 3` is O1 and is NOT a failure -- it is the model's
  correct kinetics-dominated solution. A validation at `L_phi = 3` with the
  corrected target is legitimate but weak (a 23.6% quasi-steady correction); the
  strong result needs E1b to come back stable.


## 8. Results: E1 implemented

`tests/test_stefan_probe.cxx` implements E1a/E1b/E1c: the kinetically-consistent
initial condition (a one-line fixed point for `lam_eff`, `dT_kin`, `t_0`), the
interface-localised-versus-global classification (the discrete second difference
inside and outside the band), and the dealiasing knob. All seven runs concurrent.

```text
E1a  L=3   consistent IC   STABLE to t=12
       lam_eff=0.340313  dT_kin=0.073114 (14.6% of dT)  t_0=6.6867
       overshoot 9.6e-07   d2out/d2in = 0.846   profile stays ~5 cells

E1b  L=10  consistent IC   NaN at t=8.500     (ORIGINAL IC: 8.000)
E1b  L=30  consistent IC   NaN at t=5.699     (ORIGINAL IC: 5.446)
E1b  L=100 consistent IC   NaN at t=5.524     (ORIGINAL IC: ~5.4)
E1c  L=30  dealiasing OFF  NaN at t=5.699     -- IDENTICAL to dealiasing ON
E1c  L=100 dealiasing OFF  NaN at t=5.524     -- IDENTICAL to dealiasing ON
     classification at every blow-up: d2out/d2in = 0.675-0.726, i.e. LOCALISED
```

**O1 is H2, confirmed.** The consistent IC removes the racing entirely: stable,
a proper ~5-cell interface, overshoot 1e-6, against the 280%-of-`dT` kinetic
undercooling the inconsistent IC produced. The racing was the IC, exactly as
hypothesised, and this is the note's one fully closed item.

**O2 is NOT the IC.** The consistent IC still blows up at every mobility, and the
delay it buys SCALES WITH THE SEED and vanishes as the seed vanishes:

```text
  L_phi    seed (dT_kin)    delay bought by the consistent IC
     10       7.1% of dT     0.50 time units
     30       2.4%           0.25
    100       0.7%           0.12
```

so the blow-up time converges to ~5.5 as the seed goes to zero. A seed-INDEPENDENT
instability is the signature of a genuine linear instability amplifying roundoff,
not of a runaway. (And H2 had no mechanism at `L_phi = 100` in any case: `dT_kin`
is 0.7% and `P = 0.0021`, so the steady state is diffusion-limited.)

**H3 is excluded, two independent ways.** Turning the 2/3 dealiasing OFF changes
the blow-up time by NOTHING (5.699 vs 5.699; 5.524 vs 5.524), so truncated-mode
aliasing is not the mechanism. And the classification ratio `d2out/d2in` is
0.67-0.73 at every blow-up -- below 1, i.e. the growth is localised in the
interface band and NOT global ringing.

**Conclusion: O2 is H1.** A seed-independent, interface-localised instability of
the explicitly coupled system, whose blow-up time saturates in `L_phi` (5.70 at
30, 5.52 at 100, the difference being `t_0`). Section 5.2 is the route to
`L_phi ~ 80`; 5.1 is ruled out; 5.3 is excluded. Note that the saturation is now
SUPPORTED rather than argued away -- the seed-independence is what makes it a
property of the operator rather than of the data.

**A usable by-product.** `L_phi = 3` with the consistent IC is now a stable
configuration with a proper interface, `dT_kin` = 14.6% of `dT`. That is a WEAK
Stefan validation (the target needs the quasi-steady kinetic correction) but it
is a real one, and it is available now, at no further cost.

**Wart, recorded.** The probe aborts during shutdown (after the verdict prints);
the gate test `test_stefan.cxx` exits cleanly. The probe is a diagnostic, so this
does not affect any recorded number, but it should be fixed before it is relied on
in a script.


## 9. Results: E2 -- the instability is the OPERATOR's, and 5.2 is withdrawn

`tests/test_latent_stability.cxx` (ctest `latent_stability`) linearises the model
at the interface (`phi = 1/2`, so `g'' = -1`, `h' = 1.5`) in `(dphi, dH)` on
modes `e^{ikx}`:

```text
M11 = -L_phi (kappa k^2 + W g'' - beta h'^2)      beta = S_L^2/(T_m c_p)
M12 = -L_phi (S_L/(T_m c_p)) h'
M21 =  (alpha S_L h'/c_p) k^2
M22 = -(alpha/c_p) k^2
```

**Two exact consequences.**

1. **The anti-damping is NOT in the determinant.**
   `det(M) = L_phi (alpha/c_p) k^2 (kappa k^2 + W g'')` -- the `beta h'^2` term
   CANCELS, verified to 2e-16 relative. So this is not a free-energy instability
   (the free energy remains a Lyapunov function of the phi dynamics alone); it is
   a DYNAMICAL one, entering the TRACE.
2. **It is the at-fixed-enthalpy feedback.** At fixed `H`, raising `phi` LOWERS
   `T`, which increases the driving force for `phi -> 1`: positive feedback,
   proportional to `L_phi`, localised where `h'` is large -- AT THE INTERFACE.
   That is the measured signature exactly.

**The trace criterion** (the exact content):

```text
tr(M) < 0  <=>  k^2 (L_phi kappa + alpha/c_p) > L_phi (1 + 2.25 beta)
```

so the trace is positive for `k < k*`, and `k*` SATURATES as `L_phi -> infinity`
-- the measured saturation of the blow-up time.

```text
  L_phi    k* (trace band edge)     interface content k ~ 1/eps = 5.0
     3        3.033                  STABLE
    10        5.204                  UNSTABLE
    30        7.806                  UNSTABLE
   100       10.408                  UNSTABLE
   inf       12.748                  UNSTABLE (saturates)
```

**THE ONSET IS HEURISTIC; THE MECHANISM IS NOT.** A plane-wave analysis cannot
resolve a LOCALISED profile: the determinant also carries the Allen-Cahn band
`kappa k^2 < W|g''|` (`k < 7.07` here), which would be violated at `k ~ 1/eps`
even though the interface profile is a minimiser and is demonstrably stable. So
`k*` against `k ~ 1/eps` is a heuristic comparison and the onset it gives
(`L_phi = 9.09`) is a heuristic number -- which the MEASURED boundary (stable at
3, unstable at 10) brackets. What is exact: the trace criterion, the determinant
cancellation, and the mechanism's `L_phi`-proportionality, interface localisation
and scheme-independence.

**THE REACHABILITY CONCLUSION.** The thin-interface cancellation of audit 5.9
wants `L_phi* ~ 80` for a zero kinetic coefficient. The instability onset is
~9, far below it. So the diffusion-limited regime is UNREACHABLE for this model:
it becomes linearly unstable well before it gets there. This is the "negative
interface dissipation" pathology the thin-interface literature documents for
exactly this reason.

**What this rules out, and what it leaves.**

- **5.1** (no scheme change) was already ruled out by E1b.
- **5.2** (the coupled-block scheme) is WITHDRAWN: the unstable eigenvalue is the
  operator's, so no time discretisation removes it. Implementing it would have
  lifted nothing.
- **5.3** (resolution) is not the mechanism either: the growth is an operator
  eigenvalue, not the state leaving the representable manifold.
- What is LEFT is a MODEL-level change: the `beta h'^2` term in the trace is what
  destabilises, and it comes from relaxing `phi` at fixed TEMPERATURE while the
  enthalpy is the conserved variable. That is a model question, not a scheme one,
  and it is the honest next item.


## 10. What other FFT / phase-field codes do, and what it corrects

Searched on request. The relevant precedent is the solidification literature,
which has been treating exactly this coupling for decades.

**The standard treatment is a SPLIT with a LOCAL IMPLICIT or CLOSED-FORM solve of
the latent-heat coupling.**

- "A fast, robust, and accurate operator splitting method for phase-field
  simulations of crystal growth" splits the phase-field equation into three
  parts; the first is explicit, **the heat equation with a source term is solved
  by a fast solver (multigrid), and the third -- a nonlinear equation -- is
  evaluated using a CLOSED-FORM SOLUTION.**
- The enthalpy-method iterative schemes for solidification (Voller; Bhattacharya
  et al.) split the energy equation into diffusion and a **latent-heat
  correction** in which the phase fraction is obtained from a **quadratic
  equation**, then **iterate the coupling to convergence within the step**
  (measured: 38 iterations to `1e-6` in the benchmark).
- The same family is what the FFT-based dendritic-growth frameworks cite
  (Ramirez/Beckermann/Karma; Sinhababu & Bhattacharya's pseudo-spectral PF).

**The standard stabilizations do NOT apply here, and that is now confirmed from
outside.** Convex-concave splitting (Eyre), C-IMEX with an optimised C, SAV, and
energy quadratization all target the **free-energy nonlinearity**. Section 9's
determinant cancellation proves the anti-damping is *outside* the free energy, so
none of them can address it -- which is exactly why `S_phi = 5000` did nothing.
An external reading of the field agrees with the internal derivation.

**A velocity CFL exists and is quoted in the same paper**: `dt <= h/(10 |V_max|)`
with `V_max` the maximum interface velocity. At `h = 0.04` and `V_max ~ 2.5` that
is `dt <= 1.6e-3`, so the runs were inside it -- consistent with the measured
`dt`-independence.

**WHAT THIS CORRECTS IN SECTION 9.** Section 9 concluded "no time discretisation
removes the eigenvalue, so no scheme change can work". The first half is right and
the second half is too strong:

- The eigenvalue IS the operator's, and it IS positive. But the DYNAMICS ARE
  BOUNDED: at fixed `H`, `phi = 1/2` is a MAXIMUM of
  `F(phi) = W g(phi) + (S_L/T_m)(T(phi) - T_m) h(phi)` with
  `T(phi) = (H - S_L h(phi))/c_p` -- the linearisation gives `F'' = -5.5` there --
  so the flow leaves the barrier top and lands in a WELL.
- An EXPLICIT treatment amplifies the positive eigenvalue without bound, which is
  what the runs measured. A **local implicit (or closed-form) solve follows the
  flow and is bounded** -- which is precisely why every code in the literature
  splits off the local part and solves it implicitly rather than explicitly.
- So the fix is not the withdrawn coupled-block iteration (which changes only the
  time discretisation of the same explicit operator). It is a **local implicit
  solve of the `phi` relaxation**, which changes the effective operator.

**The next experiment, before any code.** A probe that replaces the explicit local
relaxation `n_phi = -L_phi df/dphi|_T` with an implicit one at fixed `H` (a local
Newton or closed-form solve per cell per step, with the spectral diffusion
unchanged), run at `L_phi = 10, 30, 100`. Prediction: the blow-up goes away and
the profile stays resolved, because the positive eigenvalue is no longer being
amplified. Falsifier: it still blows up, in which case the amplification is not
the mechanism and section 9 stands as written.

**Scope note.** This is a SCHEME change (a new integrator or a model step hook),
not a model change -- but it is not the change section 5.2 described, and it must
be designed against the local-solve structure the literature uses rather than
invented.


## 11. Results: the local-solve experiment -- it ran, and it was mis-specified

`tests/test_stefan_probe.cxx` gained a `split_phi` mode: a test-only subclass
zeroes the order-parameter part of the explicit RHS (so the framework's step
carries only the linear phi term and the whole enthalpy update), and the probe
then applies the local phi relaxation IMPLICITLY at fixed `H`, by Newton on the
model's own callables, with the `[0,1]` clamp the enthalpy methods use.

```text
baseline (explicit)   L=10  NaN at 8.500     L=100 NaN at 5.524
split (implicit, H)   L=10  "STABLE"         L=30, L=100 "STABLE"
                          but d2in = d2out = 0, phi UNIFORM, overshoot = 1
```

**The "STABLE" is a failure mode.** `d2in = d2out = 0` with `overshoot = 1` means
phi became a CONSTANT -- there is no interface left to destabilise. The split did
not fix the instability; it destroyed the physics.

**Why, computed.** The local free energy at fixed `H` is

```text
F(phi) = W g(phi) + (S_L/T_m)(T(phi)-T_m) h(phi) - (c_p/(2 T_m))(T(phi)-T_m)^2
         with  T(phi) = (H - S_L h(phi))/c_p
```

```text
  H      F(0) liquid   F(1) solid    fixed-H minimum
  0.50    -0.1250      -2.6250       phi = 1
  1.00    +0.0000      -1.5000       phi = 1
  1.50    -0.1250      -0.6250       phi = 1     <- the interface's OWN enthalpy
  1.75    -0.2812      -0.2812       phi = 0
  2.00    -0.5000      +0.0000       phi = 0
```

At the interface's own enthalpy (`T = T_m`, `phi = 1/2` implies `H = 1.5`) the
fixed-`H` minimum is `phi = 1`: **the fixed-H relaxation solidifies the entire
domain**, which is exactly what the runs did.

**So the proposed fix was MIS-SPECIFIED**, and not for a scheme reason. `f`
carries `-(c_p/(2 T_m))(T-T_m)^2`, so at fixed `H` the well with the LOWER
temperature always wins, and converting liquid to solid at fixed `H` lowers `T`.
That is the quadratic-potential artifact AGENTS.md already flags as a known
omission (`de/dT = c_p T/T_m` is linear; the exact constant-`c_p` entropy is
`s ∝ ln T`). It is what makes the fixed-`H` local solve ill-posed.

**And the correct version does not help either.** Holding `T` fixed inside the
local solve instead (which is what the model's own "relaxes at fixed TEMPERATURE"
statement means) removes the nonlinearity's amplification but NOT the
anti-damping: that comes from `T`'s phi-dependence, which is treated explicitly
either way. So the local-solve route is closed as well.

**What this reinforces.** The instability (section 9) and this ill-posedness share
ONE root: the at-fixed-`H` thermodynamics of a quadratic free energy. Section 9's
trace term `-beta h'^2` and this section's collapsed interface are two faces of
the same structure.

## 12. Status: three routes closed, and what is left

```text
5.1  no scheme change                       RULED OUT   (E1b: still blows up)
5.2  coupled-block time scheme              WITHDRAWN   (E2: operator eigenvalue)
5.3  resolution / representability          NOT THE MECHANISM (E1c: localised, dealias no-op)
10   local implicit solve at fixed H        MIS-SPECIFIED (section 11: ill-posed)
```

What is left is a MODEL thermodynamics change, and it is the one AGENTS.md
already names as the known omission: replace the quadratic heat-capacity term,
whose `s` is linear in `T`, with the exact `s ∝ ln T` entropy, so that `f` is
bounded and the at-fixed-`H` comparison of the wells is not decided by
temperature alone. That is a model change, it needs its own design and review, and
it is not something to start from a failing test.

RESOLVED (revision 6). The ceiling was the latent SIGN: the model's enthalpy
carried `+S_L h(phi)` where the internal energy carries `-S_L h(phi)`, which
made freezing COOL the system and closed the `-beta h'^2` anti-damping this note
was tracking. With the sign fixed (docs/DESIGN_THERMAL_LATENT_SIGN.md) the entry
is damping, `L_phi = 100` is stable, and the `s ∝ ln T` change above is not
needed for the ceiling. What the fix did NOT unblock is the physical Stefan
closing: at `L_phi = 100` the interface band thickens (11 -> 45 cells) and the
front stalls at `t ~ 5.5` (the test records it), so the case still ships at
`L_phi = 3` as a machinery validation. The sections above are kept as the record
of the investigation; read them with this resolution in hand.

