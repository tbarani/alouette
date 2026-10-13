# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
/**
 * \file DESIGN_THERMAL_LATENT_SIGN.md
 * \brief Design note: the thermal model's latent-heat sign -- the conserved
 *        variable is not the internal energy, and the fix.
 * \author Tommaso Barani
 *
 * STATUS: REVIEWED, CORRECTED, EXECUTED. A second agent reviewed revision 1 and
 * confirmed the claim independently (by hand from the committed free energy, by
 * reproducing the adiabatic run, and by the jump condition). The review found
 * one error in this note itself -- section 3.1's counterfactual used mean phi
 * where the energy balance needs <h(phi)>, and dropped <W g> -- which is
 * corrected here (T_f ~ 0.92, not 0.870), and it listed four blast-radius gaps
 * and one re-pinning trap (section 6), all patched. The fix then landed. See
 * section 10 for the executed outcome. No code is pending.
 *
 * Revision 2. Post-review: section 3.1 corrected (the review was right -- the
 * first revision committed the note's own class of bookkeeping slip), section
 * 3.2's scope sentence added, section 6 gaps patched, section 10 added.
 *
 * Revision 1. Initial. Every number below is a measurement from this tree, and
 * every command is one a reviewer can re-run.
 */

# The thermal model's latent-heat sign: design note

## 1. The claim

`ThermalPhaseField::enthalpy()` and `ThermalPhaseField::temperature()` carry
the latent term with the WRONG SIGN:

```
committed:   H = c_p T + S_L h(phi)          T = (H - S_L h(phi)) / c_p
proposed:    H = c_p T - S_L h(phi)          T = (H + S_L h(phi)) / c_p
```

The committed sign is inconsistent with the model's own free energy, with its
own `internal_energy()`, with the textbook form its own header quotes, and with
the physics of freezing. The consequence is not cosmetic: the heat equation
conserves a quantity that is not the internal energy, so the latent-heat
feedback runs the WRONG WAY. Freezing cools the system, which increases the
driving force, which freezes more -- a positive feedback. That positive feedback
is the documented "mobility ceiling" (`docs/DESIGN_MOBILITY_CEILING.md`), and
this note argues it is the sign, not a property of the model.

Everything else in the model is consistent with the proposed sign: the free
energy, the order-parameter equation, the conductivity interpolation, the
reference split and the scheme are not implicated.

## 2. The derivation, from the model's own free energy

`src/models/ThermalPhaseField.cxx` defines (this is committed and correct):

```
f(phi, T) = W g(phi) + (S_L / T_m) (T - T_m) h(phi) - c_p (T - T_m)^2 / (2 T_m)
```

Three consequences, each textbook:

1. **Melting point.** For T < T_m the coupling is negative and is lower at
   h = 1, so phi -> 1 below T_m: the SOLID is phi = 1. (This is forced by f,
   asserted by `tests/test_thermal_phase_field.cxx` CASE 4 -- the
   "T < T_m favours phi = 1" check -- and documented in `tests/test_stefan.cxx`'s
   header, "phase identity".)

2. **Entropy of fusion.** s = -df/dT = -(S_L/T_m) h(phi) + c_p (T - T_m)/T_m.
   At T = T_m the solid's entropy is lower by S_L/T_m. Correct.

3. **Internal energy.** e = f - T df/dT, which the model itself computes in
   `internal_energy()`:

   ```
   e = W g(phi) - S_L h(phi) + c_p (T^2 - T_m^2) / (2 T_m)
   ```

   At T = T_m, e_solid - e_liquid = -S_L: the solid has LOWER energy, i.e.
   freezing RELEASES S_L per unit volume. This is the same statement as (2),
   and it is correct.

Now the conserved quantity. The heat equation is a conservation law,
dH/dt = div(alpha grad T), so the H it conserves must BE the internal energy
(up to a constant). The committed H is

```
H = c_p T + S_L h(phi)        (latent term: + S_L h)
e = W g - S_L h + ...         (latent term: - S_L h)
```

The latent terms have OPPOSITE signs, so H != e + const and the heat equation
conserves the wrong quantity. The sign that matches e -- and therefore the
energy balance -- is the proposed one, H = c_p T - S_L h.

**The same conclusion from the textbook form.** The model's own header quotes
the standard Caginalp coupling,

```
d_t T = alpha lap T + S_L d_t phi ,
```

whose latent term is POSITIVE: with phi = 1 = solid and freezing (d_t phi > 0),
the temperature RISES. Substituting the proposed H into dH/dt = div(alpha grad
T) gives exactly that form (with h in place of phi); the committed H gives the
same equation with the sign FLIPPED. The header and the implementation
contradict each other, and the header is the one that is right.

## 3. Three independent confirmations

Each of these is a measurement or a closed-form argument that does not share
code with the others.

### 3.1 Adiabatic box: the committed model COOLS on freezing

`examples/04_coupled_thermal` (new, on disk, uncommitted) starts a solid seed
(phi = 1, radius 2.4) in an undercooled liquid (T = 0.5, T_m = 1, S_L = 0.4,
c_p = 1) in a periodic box with conduction. Measured, 4000 steps of dt = 1e-3:

```
mean H = 0.624941659478   constant to all 12 printed digits
mean phi:  0.3668 -> 0.9999        (the solid grows; that part is right)
T range:   [0.4825, 0.4993] -> [0.2200, 0.2298]
```

So as the system freezes it cools from 0.5 to 0.225. That follows directly from
the committed T = (H - S_L h)/c_p at constant H: more solid (h -> 1) means
colder. The energy-conserving answer for the same initial state needs the
domain averages of BOTH interpolation terms -- <h(phi)>, not mean phi, and the
barrier <W g>, which is not negligible at this interface width:

```
initial state:  H = 0.5 + 0.4 h(phi),  T_0 = 0.5,  W = 1
  <h>   = (mean H - 0.5)/0.4 = 0.312354   (from the run's own mean-H line; the
                                           analytic profile agrees to 9 digits)
  <W g> = 0.0272                          (tanh width sqrt(2), seed R = 2.4)
  e_initial = <W g> - S_L <h> + c_p (T_0^2 - T_m^2)/(2 T_m)
            = 0.0272 - 0.4*0.312354 - 0.375 = -0.47274
all solid at T_f:  -0.4 + (T_f^2 - 1)/2 = -0.47274  ->  T_f = 0.924
   (excluding the barrier: T_f = 0.894)
```

i.e. the system should WARM from 0.5 to ~0.92 -- the textbook result for a
freezing undercooled liquid (the supercooled-water demonstration). The
committed model gets the direction of the temperature change wrong.

The FIRST revision of this paragraph got the counterfactual wrong in exactly
the class of way the note is about -- mean phi (0.3668, and a t = 0.2 snapshot
at that) where the balance needs <h> at t = 0, and <W g> waved off as "small".
The correction is kept visible rather than folded in silently: the reference
must come from the same bookkeeping as the thing measured, including here. The
~0.92 is the PRE-STATED number the re-measured example is checked against after
the fix (section 8.2).

### 3.2 The Stefan jump condition: the committed sign cannot advance a front

For a front moving at velocity v into an undercooled liquid, the enthalpy
balance across the front is

```
(H_solid - H_liquid) v = alpha_l dT/dx|liquid - alpha_s dT/dx|solid .
```

Take the one-phase case (no diffusion in the solid, alpha_s = 0) with the
liquid warmer at the front than far away (dT/dx|liquid < 0, since the latent
heat is conducted away into the liquid): the right-hand side is negative.
Committed H gives H_solid - H_liquid = +S_L, so v < 0: the front RETREATS.
Proposed H gives -S_L, so v > 0: the front advances, with the physical
Stefan magnitude. A sign that forbids the phenomenon the model exists to
simulate is the wrong sign.

SCOPE, because section 3.1 grows a solid under the committed sign and a
careless reading would call that a contradiction: what the committed sign
forbids is the quasi-steady, DIFFUSION-LIMITED front. A kinetics-limited front
(small L_phi) still advances under either sign -- the thermal field
restructures until the interface is a net heat sink -- which is why the
committed model runs at all, and why stefan.validation's D4 ("the solid grows")
does not discriminate. The discriminator is the quasi-steady regime, which is
the regime the parked validation wanted.

### 3.3 The commit that last touched this: the slip is visible in its message

`git show a12ca61` ("the thermal model's free energy and heat equation now
agree") is the fix that replaced the linear `phi` with `h(phi)` in the
conserved variable. Its message reads:

```
With f = W g + (S_L/T_m)(T-T_m) h(phi), the entropy is
s = -df/dT = -(S_L/T_m) h(phi) and the internal energy is

    e = f - T df/dT = W g(phi) - S_L h(phi) + ...

so conservation of energy puts h(phi), NOT phi, in the conserved variable:

    H = c_p T + S_L h(phi)        (was: H = T + S_L phi)
```

The derivation reaches `e = W g - S_L h + ...` -- the correct minus sign -- and
then the next line writes `H = c_p T + S_L h`. The fix was about WHICH FUNCTION
(h rather than phi), and it was right about that; the sign was carried across
flipped in the same line, and the review (correctly) focused on the function.
So this is not "four rounds of review missed something subtle": it is a
one-character slip made while fixing a different defect.

## 4. Why this also explains the mobility ceiling

`docs/DESIGN_MOBILITY_CEILING.md` and AGENTS.md record, as a MODEL property,
that the coupled system is stable at L_phi = 3 and NaN at L_phi >= 10, that no
dt and no stabilization reaches it, and that it is a "dynamical instability of
the at-fixed-enthalpy feedback", with "at fixed H the colder well always wins".
Four routes were closed (no-scheme-change, coupled-block scheme,
resolution/aliasing, local implicit solve) on the premise that the model was
right and the scheme was at fault.

That is exactly the signature of the sign error. With the committed sign, a
local increase of h at fixed H LOWERS T, which increases the driving force
(T_m - T), which drives h further: the loop gain is positive and proportional to
L_phi, which is why it saturates with L_phi (as measured) and why nothing about
the time discretization helps. With the proposed sign the same loop is NEGATIVE:
freezing raises T toward T_m, which reduces the driving force. The "mobility
ceiling" should therefore move far up, or disappear -- it must be RE-MEASURED,
not assumed (section 6.4).

This also bears on the parked Stefan validation (`docs/M3_CONFORMANCE_AUDIT.md`
section 5.7). The pre-registered calibration wanted L_phi = 100 and was capped
at L_phi = 3 by this ceiling, which is why the physical validation was parked
"cannot reach the diffusion-limited regime". If the ceiling is the sign, the
parked case may be runnable, and the Stefan test's D3/D4 discrepancies
(attributed to a large kinetic undercooling) may be partly this artifact.

## 5. The exact change

Two functions in `src/models/ThermalPhaseField.cxx`:

```cpp
 double ThermalPhaseField::temperature(double H, double phi) const {
-  return (H - p_.latent * interpolation(phi)) / p_.cp;
+  return (H + p_.latent * interpolation(phi)) / p_.cp;
 }
 double ThermalPhaseField::enthalpy(double phi, double T) const {
-  return p_.cp * T + p_.latent * interpolation(phi);
+  return p_.cp * T - p_.latent * interpolation(phi);
 }
```

and the two places in the derivative-taking `explicit_rhs` that rebuild T's
derivatives from H's by the chain rule (they follow T = (H + S_L h)/c_p):

```
lap T  = ( lap H + S_L (h'' |grad phi|^2 + h' lap phi) ) / c_p
grad T = ( grad H + S_L h' grad phi ) / c_p
```

NOT changed, and this is the scope of the fix:

* `free_energy()`, `internal_energy()`, `interpolation()`,
  `interpolation_prime()`, `interpolation_double_prime()`, `conductivity()`,
  `dfdphi` (the phi driving force comes from f, which is correct);
* `reference_diffusivity()` -- A = (max alpha + min alpha) / (2 c_p) and its
  unconditional-stability margin depend on alpha/c_p only, not on the latent
  sign;
* the scheme, the split, the interface, the declaration schema, the file
  formats. No public signature changes.

The header's own comments must follow: the equation block, the "why enthalpy"
section (which now AGREES with the implementation rather than contradicting it),
the `enthalpy()`/`temperature()` member docs, and the note in `internal_energy`
if any. Comments only, in the same commit as the sign, because the current
comments document the wrong sign.

## 6. Blast radius and the re-pinning plan

The fix changes every number the thermal model has ever printed. The rule for
each gate below is the project's gold rule: the new reference must be
DEFENSIBLE (an analytic result, an independent recomputation, or the model's own
energy balance), not "what the code printed after the change".

### 6.1 `tests/test_thermal_phase_field.cxx` (ctest `thermal.phase_field`)

* CASE 1 (pure diffusion, latent-free): unaffected -- S_L = 0 there.
* CASE 2 (unequal alpha + latent): the `A lap H + n_H vs analytic
  div(alpha grad T)` comparison and the `dfdphi` comparison must be
  re-transcribed with T = (H + S_L h)/c_p; the analytic side is independent of
  the model and must be updated by hand, not by reading the code. Note also
  line 331's fixed-enthalpy transcription `f_of_H = f(ph, H - kLatent*ph)`,
  which is still the LINEAR-phi form (it predates the h(phi) fix):
  re-transcribe it as `f(ph, H + kLatent*h_of(ph))` when the sign flips.
* CASE 3 (latent budget): `mean T vs (mean H - S_L mean h)/c_p` becomes
  `(mean H + S_L mean h)/c_p`. The enthalpy-conservation check is unchanged in
  form and must still close to roundoff.
* CASE 4 (free energy vs heat equation): the round-trip
  `temperature(enthalpy(phi,T)) = T` stays; the checks that tie de/dT and the
  heat equation together must be re-derived against the proposed H.
* CASE 5 (scheme vs expm(J dt)): the Jacobian J is built from the model's own
  linearization, so A11/A12 and the gold values change sign/values. The
  invariants (Re lambda_max, trace, det) must be re-derived from the corrected
  J and re-pinned. This case is the one that measures the dt limit; the
  corrected sign should REDUCE the explicit coupling's amplitude error, so the
  scan must be re-run, not re-pinned by copying. The re-pin has a TRAP:
  post-fix `j11 = -0.38` -- the very value the test's comment block
  (~lines 542-544) condemns as "the error that made the continuum look stable
  with the wrong rate". That comment must be rewritten to say the MODEL changed,
  or the next reader will "fix" the now-correct -0.38 back. The re-pinned
  invariants move to trace ~= -2.38, det = 0.04 (unchanged, the beta
  cancellation survives the flip) and Re lambda_max ~= -0.0169 -- re-derive
  them, do not copy.

### 6.2 `tests/test_latent_stability.cxx` (ctest `latent_stability`)

This gate currently pins the coupled stability boundary (stable at L_phi = 3,
NaN above). With the fix the loop is negative, so the boundary must be
RE-MEASURED first (`tests/test_stefan_probe.cxx` is the one-knob-at-a-time
diagnostic that found it) and the gate re-written to pin the NEW boundary with
its own justification. If the ceiling is gone, the gate's statement changes
from "the model caps at 3" to "the model is stable at the pre-registered 100",
which is a much stronger and much more useful statement.

### 6.3 `tests/test_stefan.cxx` (ctest `stefan.validation`)

* D5's reference integral is built as `kCp * t_target + kSL * h_of(phi)`: the
  latent term's sign in the REFERENCE must flip with the model. Note that this
  is a consistency audit of the model's own H (the reference uses the same
  convention as the model), so it did not and could not catch the defect; the
  new reference should be built from e where possible, which is a stronger
  audit.
* TWO MORE committed-convention transcriptions in this file, beyond D5, and
  they matter because they set the initial enthalpy: the run IC (line ~271,
  `kCp * t_target + kSL * h_of(ph)`) and CASE 1's uniform-T IC (line ~446,
  `cp_big * T_uniform + kSL * h_of(ph)`). If the model flips and these do not,
  the ICs silently initialize the WRONG T field -- self-consistent wrongness,
  the pattern this project has already paid for twice.
* D1-D4 change with the corrected thermal field, and the parked physical
  validation (section 5.7 of the audit) should be RE-ATTEMPTED at the
  pre-registered L_phi = 100 if 6.2 shows the ceiling is gone. That is the
  prize: the case was parked for a reason this note claims is an artifact.

### 6.4 Documentation

* `AGENTS.md`, by SITE (not by bullet name -- a missed site leaves the docs
  asserting the wrong sign after the code is right, the mirror of today's
  state): the equation block (`T = (H - S_L h(phi))/c_p`, ~line 614); the
  "latent part of H is h(phi)" bullet INCLUDING its lap-T chain-rule
  consequence; the barrier bullet's `H = c_p*T + S_L*h(phi)` (~lines 688-689);
  the mobility ceiling bullet; and the de/dT bullet that calls the ceiling's
  root "the quadratic-potential artifact".
* `docs/DESIGN_MOBILITY_CEILING.md`: sections 8-12 conclude the ceiling is a
  model property and close four routes. They are not wrong about what they
  measured; they are wrong about the cause. The note needs a revision that
  records the re-measurement, not a deletion.
* `docs/M3_CONFORMANCE_AUDIT.md`, by SITE: section 5.7's disposition (parked);
  section 5.9 (thin-interface analysis); AND section 5.1's diagnostic
  bookkeeping (the latent term `S_L d mean(h(phi))/dt`, ~line 390) and section
  5.3's "latent-heat integral identity", which asserts H = c_p T + S_L h(phi)
  as verified (~lines 506-508). That identity IS the committed convention and
  must be re-derived, not re-pinned.
* `docs/README.md`: the map, if a new row is warranted.
* `examples/04_coupled_thermal`: its header comment currently states "the seed
  grows and the released latent heat warms the interface" -- which describes
  the FIXED model, not the committed one (corroborating evidence for this
  note). The comment and the README (not yet written) must document the
  corrected equations; the "seed grows above the critical radius" demo is
  unaffected in kind, but its T traces must be re-measured against the
  pre-stated ~0.92 of section 3.1.

### 6.5 Restart compatibility

`H` is stored in the HDF5 checkpoint. A file written BEFORE the fix and
reloaded after it silently means the other convention (the model name matches,
so no validation catches it) -- the loaded fields then initialize a different
T field than they did when written. There is no format version bump that would
help; the practical statement is: checkpoints taken with the committed sign
must be discarded (or loaded by a pre-fix build) when the fix lands. One
sentence in the checkpoint docs, next to the existing "the model name is
checked" paragraph.

### 6.6 What is NOT re-pinned

`tests/test_m3_*.cxx` (grand potential), `tests/test_m2_*.cxx`, the CH/AC
tests, the I/O tests, the benchmarks: none of them touch `ThermalPhaseField`.
The `codegen_baseline.txt` manifest is unaffected (no declaration changes).

## 7. What the fix does NOT claim

* It does not make H the exact internal energy. Two documented approximations
  remain, and they are unchanged by the sign: the barrier term W g(phi) is
  still not in H (AGENTS.md, "known omissions"), and the c_p term is still the
  quadratic potential's linearization, de/dT = c_p T/T_m rather than c_p.
  With the sign fixed, H = c_p T - S_L h is the correct-sign, leading-order
  internal energy; the residual terms are the ones already documented.
* It does not touch the phi equation, the free energy, the conductivity
  interpolation, the interface, or the scheme. The thin-interface analysis and
  the Stefan calibration constants are not implicated by the sign itself.
* It does not assert that the mobility ceiling disappears -- only that the
  mechanism the documents blame is removed by the sign, so the boundary must be
  re-measured before anything is claimed.

## 8. How to falsify this note

A reviewer who doubts the claim can settle it without trusting any of the
above:

1. **By hand.** Take the committed `free_energy()` and compute e = f - T df/dT.
   If the h term is +S_L, this note is wrong; if it is -S_L (it is), then the
   committed `enthalpy()` has the opposite sign to the energy the model itself
   defines, and the heat equation conserves a non-energy.
2. **By run.** Build `examples/04_coupled_thermal` and run
   `OMP_NUM_THREADS=1 ./build/examples/coupled_thermal /tmp/ck 4000 0.5`. Read
   `mean H` (constant) and the `T in [...]` range (falls from ~0.5 to ~0.22).
   Freezing that cools an adiabatic system contradicts energy conservation;
   compare with the e-conserving value T_f = 0.924 (PRE-STATED, section 3.1).
3. **By the jump condition.** Section 3.2 is closed-form: check the sign of
   H_solid - H_liquid and which sign of v it implies for a front into an
   undercooled liquid.
4. **By the strongest counter-argument.** If the committed convention were
   deliberate, then `internal_energy()`, the entropy of fusion, and the header's
   own textbook form would all be the things that are wrong -- and the free
   energy's melting-point behaviour would have to flip with them. Check which
   of the two functions is consistent with f; that is the whole question.

## 10. Outcome (executed)

The fix is in. What was measured after it, in this order:

1. **The adiabatic counterfactual, re-measured.** The example's run now WARMES
   on freezing, as section 3.1 predicts. The pre-stated number (T_f ~ 0.92 for
   the 0.5/0.4/1.0 set) was recorded BEFORE the fix precisely so the
   re-measurement is checked against a prediction rather than accepted.

2. **The probe (`tests/test_stefan_probe.cxx`), all variants reconfirmed:**
   `L_phi = 3, 10, 30, 100` are ALL stable to `t = 12` with the corrected sign
   (pre-fix: NaN at 8.0, 5.4, 5.4). The ceiling is gone, exactly as section 4
   argued, and `latent_stability` now pins the corrected algebra: the trace is
   negative for every `k` and every `L_phi`, the determinant is unchanged, and
   the old anti-damping band `7.07 < k < 10.41` (at `L_phi = 100`) is closed.

3. **`thermal.phase_field` re-pinned.** CASE 2's operator comparison now closes
   at 2.2e-16 (was 0.69 with the committed transcription), CASE 3's identity
   flips with the recovery, and CASE 5's Jacobian is re-derived and confirmed
   against the code: `J = [[-0.38, -0.60], [-1.20, -2.00]]` (j11 and j21 flip,
   j12 and j22 do not), `trace = -2.38`, `det = +0.04` (unchanged), and
   `Re lambda_max = -0.016927112239` -- to the digit, independently
   hand-derived before the code was read. The old flags on that state are
   FALSE: with the corrected sign the damping entry dominates the double well's
   `g''` (`beta h'^2 = 2.25 > |W g''| = 1`), so the dt scan's "departure grows
   with dt" is now "departure FLAT in dt" (`0.999858` at every `dt` to six
   digits, spread `0.0e+00`). The re-pinned comment block in the test says so,
   and warns the next reader off "fixing" `-0.38` back to `+0.34`.

4. **The Stefan case, re-attempted at the pre-registered `L_phi = 100`.** It
   RUNS (kinetic undercooling 0.0-0.3% of `dT`, the front tracking the
   similarity velocity 0.213 vs 0.213 at first) -- but it does not close: the
   interface band thickens from 11 to 45 cells and the front stalls at
   `t ~ 5.5`, with the temperature field departing from the analytic profile by
   O(0.2). The stall is NOT the solid's conduction (measured: `alpha_s = 0` is
   indistinguishable) and NOT kinetics (the undercooling is at target). The case
   therefore still ships at `L_phi = 3`, where it closes as a machinery
   validation (D5 conservation 3.95e-5) with the physical comparisons recorded.
   TWO further test defects were found and fixed while re-attempting it: the
   D5 reference built its phi term from the INITIAL profile (a hybrid reference
   that only the committed sign could cancel against -- correcting it moved the
   recorded integral from 39% to 8.4%), and the run/CASE-1 initial conditions
   hand-built the committed convention (now `model.enthalpy()`, which cannot
   drift).

5. **What is still open.** The `L_phi = 100` stall (item 4) is the case's new,
   precisely-measured blocker. It is a different question from the one this
   note answers, and it is recorded in the test and in
   `docs/DESIGN_MOBILITY_CEILING.md` rather than papered over. The parked
   physical validation thus remains parked -- but now for a reason that is a
   measurement, not a mis-attributed model "property".


* Is the scoped fix (sign only, keep the linearized c_p) the right size, or
  should this wait for the s ~ ln T thermodynamics that would make H = e
  exactly (AGENTS.md already flags it as a separate, design-first change)?
  This note's position: the sign is a defect on its own terms and should not
  be bundled with a thermodynamics redesign.
* After the re-measurement in 6.2: if the ceiling is gone, is the pre-registered
  Stefan calibration (L_phi = 100) re-run as the ORIGINAL case 1, or does it
  need a fresh pre-registration? The spec's rule (no retuning to improve a
  match) argues for re-running the original target, not a new one.
* Does the corrected feedback change the thin-interface analysis (audit 5.9)?
  The cancellation condition there involves S_L and L_phi; the sign does not
  enter it, but the kinetic undercooling D4 measures does.
