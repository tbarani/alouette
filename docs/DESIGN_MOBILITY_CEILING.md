# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
/**
 * \file DESIGN_MOBILITY_CEILING.md
 * \brief Design note: the thermal/phase-field mobility ceiling -- two
 *        observations, three candidate mechanisms, and the experiments that
 *        discriminate them, to run BEFORE any scheme change.
 * \author Tommaso Barani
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

The ceiling was an IC artifact; the Stefan validation closes at `L_phi ~ 80`
(with `P = 0.013` there, the profile is comfortably quasi-equilibrium), and the
kinetic correction is 0.9% -- the pre-registered target holds to within its own
accuracy. This is the cheapest outcome and E1b is the test of it.

### 5.2 If E1/E2 confirm H1: the coupled-block scheme

Then, and only then. What the fix CANNOT be: a symbol. A constant implicit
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
