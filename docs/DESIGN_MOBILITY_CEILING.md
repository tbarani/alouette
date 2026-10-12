# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
/**
 * \file DESIGN_MOBILITY_CEILING.md
 * \brief Design note: the thermal/phase-field mobility ceiling -- what it is,
 *        what it is NOT established to be, and the experiment that decides.
 * \author Tommaso Barani
 *
 * This note exists because the audit attributes the ceiling to a NUMERICAL GAIN
 * and that attribution has never been established. It is a plausible reading of
 * the observations and it is contradicted by one of them. Until the experiment
 * in section 4 runs, no scheme change should be written.
 */

# The mobility ceiling: design note

## 1. The observation

`tests/test_stefan.cxx` cannot run the pre-registered Stefan calibration. The
mobility it needs is `L_phi ~ 80` (audit 5.9); above ~3 the run goes NaN over the
window. `tests/test_stefan_probe.cxx` measured the boundary with one knob at a
time, all variants concurrent:

| configuration | result |
|---|---|
| `L_phi=100, S_L=0` — plain Allen-Cahn, mobility 100 | STABLE to t=12 |
| `L_phi=0, S_L=1` — thermal machinery alone | STABLE |
| `L_phi=3, S_L=1` — coupled, small mobility | STABLE |
| `L_phi=100, S_L=1` — coupled, large mobility | BLOW-UP (t~5.4) |
| `L_phi=100` + `S_phi=5000`, or `S_H=5000`, or `dt`/4 | BLOW-UP |
| boundary | `L_phi <= 3` stable, `L_phi >= 10` unstable |

The audit (5.7) reads this as "the explicit latent-heat feedback loop, whose gain
scales with `L_phi`". The observation "each part alone is stable, the coupled
system is not" is real. The *mechanism* is what this note questions.

## 2. Two hypotheses

**H1 -- numerical gain.** The two cross terms are explicit and each is a pointwise
product of two fields:

```text
phi <- T :  -L_phi (S_L/T_m) h'(phi) T        (in explicit_rhs, N[0])
H   <- phi: -S_L (h''|grad phi|^2 + h' lap phi)   (in explicit_rhs, N[1], via lap T)
```

A pointwise product is a convolution in Fourier space, so neither can be a
diagonal symbol, and the loop's gain grows with `L_phi`. Above a threshold the
explicit treatment diverges.

**H2 -- physical runaway plus resolution failure.** The initial condition is the
similarity solution, which puts the interface at `T_m`. The model's interface
CANNOT be at `T_m` while moving: its own mobility relation demands

```text
v = 3 eps L_phi (S_L/T_m) dT_kin   =>   dT_kin = v T_m / (3 eps L_phi S_L)
```

At `L_phi = 3` and the Stefan velocity `v = lam sqrt(alpha/t_0) = 0.213`, that is
`dT_kin = 0.118`, i.e. **23% of `dT`**. So the IC hands the interface a state it
cannot occupy: it immediately sees a large undercooling, accelerates, moves into
colder liquid, sees more undercooling, accelerates again -- a runaway. The runaway
sharpens the profile, and once the profile is thinner than `dx` the grid cannot
represent it and the run NaNs.

The right dimensionless group for H2 is the drift number of the steady moving
profile. With `u = x/eps`, `-v phi' = L_phi[kappa phi'' - f']` becomes

```text
-P phi_u = (1/2) phi_uu - f'/W ,      P = v / (eps L_phi W)
```

and the profile is quasi-equilibrium only for `P << 1`. Measured:

```text
Stefan velocity (the TARGET):   P = 0.355 at L_phi=3      P = 0.013 at L_phi=80
the velocity the run MEASURED:  P = 4.2                     width kappa/v = 0.008
                                                            (dx = 0.04)
```

So in the run as executed the profile is ~5x narrower than the grid.

## 3. What discriminates them, and it is already in hand

**The saturation.** The probe blew up at `t ~ 8.0` for `L_phi = 10` and at
`t ~ 5.4` for BOTH `L_phi = 30` and `L_phi = 100`. Under H1 the gain is
proportional to `L_phi`, so `L_phi = 100` must fail measurably EARLIER than
`L_phi = 30` -- a factor 3.3 in gain cannot leave the two identical. Under H2 the
blow-up time is set by the thermal response, which is `L_phi`-independent once the
runaway is established, and saturation is exactly what is expected.

**`dt`-independence** is consistent with both, so it does not discriminate.

**"Each part alone is stable"** is consistent with both: with `S_L = 0` there is no
latent release and hence no runaway; with `L_phi = 0` the interface cannot move and
hence cannot sharpen.

**Conclusion of section 3: the evidence favours H2, and H1 has never been
demonstrated.** The audit's attribution is therefore premature, and the "enabler"
it implies -- a semi-implicit treatment of the coupling -- may be solving a problem
that does not exist.

## 4. The decisive experiment (E1) -- run this BEFORE writing any scheme code

**Kinetically-consistent initial condition.** Build the IC from the similarity
solution with the interface temperature offset by its own kinetic requirement, i.e.
with the effective undercooling

```text
dT_eff = dT - dT_kin,    dT_kin = lam sqrt(alpha/t_0) T_m / (3 eps L_phi S_L)
```

and `lam_eff` solving `sqrt(pi) lam erfc(lam) exp(lam^2) = dT_eff / S_L`. The two
are coupled (`dT_kin` depends on the velocity, the velocity on `lam_eff`), so it is
a one-line fixed point. The target for the run becomes the same solution with
`lam_eff`, and the interface sits at `T_m - dT_kin` throughout.

**Predictions, which are falsifiable:**

| | H1 (numerical gain) | H2 (runaway + resolution) |
|---|---|---|
| `L_phi = 10, 30, 100` | still blow up | no blow-up |
| blow-up time vs `L_phi` | separated by the gain | n/a (stable) |
| `s(t)` | diverges from `sqrt(t)` | follows the corrected `sqrt(t)` |
| band cells | collapse | stay `>= 8` |
| `P` | grows past 1 | `<= 0.02` at `L_phi >= 30` |

**Cost.** Three short probe runs at `L_phi = 10, 30, 100` to `t = 12`, i.e. the
existing probe with a different IC. No model change, no integrator change.

**Decision rule.** If H2 holds, no scheme change is written and the Stefan
validation closes at whatever mobility the scheme reaches with the kinetic
correction carried in the target -- and `L_phi ~ 80` becomes reachable, because
`P = 0.013` there. If H1 holds, section 5 applies.

## 5. Design, contingent on E1

### 5.1 If H2 holds: no scheme change

The ceiling is then a statement about the INITIAL CONDITION, not about stability,
and the fix is the IC. This is the cheapest possible outcome and the reason E1
comes first.

Two caveats to carry, both stated rather than hidden:

- The kinetic correction is **quasi-steady**. `dT_kin` scales exactly as `1/sqrt(t)`
  while `dT` is constant, so the self-similar structure is broken whenever
  `dT_kin/dT` is not small -- it is 23% at `L_phi = 3` and 0.9% at `L_phi = 80`.
  So a validation at `L_phi = 3` is WEAK (an approximate target) and one at
  `L_phi >= 30` is strong. Which one is available is what E1 tells us.
- The pre-registered target in audit 5.1 assumes the interface is at `T_m`. Carrying
  a kinetic correction therefore CHANGES THE TARGET, which is exactly the
  recalibration D4 was pre-registered to trigger ("lag => mis-scaled `L_phi`; stop
  and recalibrate"). It must be recorded as a target change with the measured
  `dT_kin`, not folded in silently.

### 5.2 If H1 holds: the coupled-block scheme

Only then. And note what the fix CANNOT be: adding a term to a symbol. A constant
implicit addition cancels between the scheme's numerator and denominator exactly,
so the gain is unchanged -- verified algebraically, and it is why `S_phi` up to
5000 does nothing. The same reason the variable-coefficient operator needed the
pointwise extension, one level up: a pointwise product is not a symbol.

The candidates, in increasing cost:

1. **Gauss-Seidel sub-iteration on the coupled block.** Within a step, alternate
   `phi^{n+1}` (linear symbol implicit, coupling evaluated at `H^{(k)}`) and
   `H^{n+1}` (reference split implicit, source at `phi^{n+1}`), iterating to a
   tolerance. A sequential iteration can converge where the simultaneous one
   diverges. Needs: a convergence criterion, a cap on iterations, and a measured
   iteration count per step at the target mobility.
2. **Predictor-corrector**, fixed at two passes. Cheaper, but it only REDUCES the
   gain by roughly the gain per pass, so it moves the ceiling rather than removing
   it. Acceptable only if E1 shows a modest requirement.
3. **Strang splitting with the coupling in its own sub-step.** Most invasive; not
   preferred.

Either way the work lands in `time/` (a scheme) or in the model's step contract,
not in `fft/`, and it is a change of the kind AGENTS.md says goes through review
before code.

## 6. What this note corrects

- Audit 5.7 attributes the ceiling to the explicit coupling loop as a **gain**.
  The observation stands; the mechanism is unproven and the saturation argues
  against it. Section 3 records the doubt, E1 resolves it.
- Audit 5.9 ends with "the only enabler is the semi-implicit latent coupling".
  That is true only under H1. Under H2 the enabler is the initial condition, and
  the required mobility may already be runnable.
- The claim in the commit message of `8e15728` that the growth is "a per-unit-time
  growth, not a per-step one" is an OBSERVATION and remains correct. It is not
  evidence for H1: H2 produces the same signature.

## 7. Risks and falsification

- **The strongest falsifier of H2** is E1 itself: if a kinetically-consistent IC
  still blows up with an `L_phi`-dependent time, H2 is dead and section 5.2 is the
  route.
- **A weaker one**, cheaper: measure `P` and the band-cell count in the existing
  `L_phi = 3` run. Both are already recorded in `tests/test_stefan.cxx` (D4 and
  D1) and both already show the runaway (`dT_kin` reaching 280% of `dT`, band cells
  collapsing). That is consistent with H2 and is not evidence for H1.
- **The risk of skipping E1** is writing a scheme change that lifts a ceiling which
  was never a stability ceiling, and then discovering the real blocker is the IC.
  That is the expensive failure mode this note exists to prevent.
