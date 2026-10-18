# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
/**
 * \file DESIGN_M3_VARIABLE_MOBILITY.md
 * \brief Design for spec SP-03: variable mobility M(phi) in the grand-potential
 *        model. The derivation, the two code paths, the decision, and the gate.
 * \author Tommaso Barani
 *
 * The two most expensive bugs in this project were both in the generated
 * grand-potential kernels, and both survived tests that should have caught them.
 * This note exists so that SP-03 is designed before the codegen is touched, and
 * so that the kernel-vs-callable gate is specified in the same breath as the
 * kernel change -- the discipline those two bugs bought.
 */

# SP-03: variable mobility — design

## 1. What SP-03 asks, and what M3b already settled

The conserved equation is `dc/dt = div(M grad mu)`. For CONSTANT per-phase
susceptibility the generated model evolves `(phi, c)` and recovers `mu` pointwise,
and M3b showed that

```text
L_c = -D_ref k^2 ,   n_c = M mu - D_ref c ,   P_c = -k^2
```

reproduces `div(M grad mu) = lap(M mu)` EXACTLY, independently of `D_ref`, because
the added and subtracted reference operators cancel term by term. The framework
applies the diagonal symbol to a POINTWISE FUNCTION, and `M mu(phi, c)` is
pointwise in the evolved fields. That is why SP-03 was recorded `untested` rather
than scoped: the constant-M case needed nothing.

SP-03 asks for `M = M(phi)`. Then

```text
div(M grad mu) = M lap mu + grad M . grad mu
```

and the second term is a product of two gradients -- the same structural limit the
variable-coefficient extension already solved for `ThermalPhaseField`
(`needs_gradients()`, the 3-arg `explicit_rhs`, pointwise density with `P = 1`).

## 2. The structural fact that forces a choice

The correction `grad M . grad mu` CANNOT ride in the existing density, because the
scheme applies `P_c = -k^2` to the WHOLE local density: adding it there would
compute `lap(grad M . grad mu)`, which is not the operator. (The manufactured-source
hook adds terms RAW, but a source is a function of `(x, y, z, t)`, not of the
state -- it cannot express this either.)

So variable M requires the thermal-model structure on the conserved field:
`P_c = 1` and the whole operator pointwise. That is where the two options split.

## 3. The two options

**Option 1 -- two paths, additive.** The existing constant-M path (exact,
`P_c = -k^2`) is untouched. When the declared mobility expression mentions `phi`,
the emitter instead generates the pointwise form:

```text
L_c = -D_ref k^2 ,   P_c = 1 ,
n_c = M(phi) lap mu + grad M . grad mu - D_ref lap c
```

with `grad M = M'(phi) grad phi` and `mu`'s derivatives by the chain rule, both
first and second order (the `lap mu` assembly needs `mu_c lap c + mu_phi lap phi +
mu_cc |grad c|^2 + 2 mu_cphi grad c . grad phi + mu_phiphi |grad phi|^2` -- the
same chain-rule shape as the thermal model's `lap T`, and every partial is
sympy-generatable from the `mu(phi, c)` the emitter already builds).

**Option 2 -- one path, always pointwise.** For constant M the pointwise form is
algebraically identical (M pulls out of the Laplacian), so the constant case could
migrate onto it and the two paths unify -- the same unification matched/unmatched
chi just paid for.

## 4. Why the algebraic identity does NOT survive discretisation, and the decision

The two forms agree exactly in the CONTINUUM. On the grid they differ at the
truncation level, and that difference is not roundoff:

- the constant-M form computes `lap(M mu)` as ONE spectral operation on the
  pointwise product `M mu`;
- the pointwise form assembles `lap mu` from the spectrally-exact `lap c`,
  `lap phi`, `grad c`, `grad phi` of the BAND-LIMITED state, then transforms the
  assembled density.

`mu(phi, c)` is a nonlinear function of band-limited fields, so it is not itself
band-limited, and the two routes truncate its high-mode content differently. The
2/3 dealiasing treats both the same way, but the results agree to the
DISCRETISATION level, not to roundoff -- the same status as "a fixed effective dt
and a substepped schedule agree to the discretisation level".

**Consequence: Option 2 would move every pinned M3 gold number** --
`m3.reference_split`, `m3.grand_potential`, the MMS cases -- by amounts at the
truncation level, and each pin would have to be re-derived and re-justified. That
reopens CLOSED results for elegance, which is exactly what the pre-registration
discipline exists to prevent.

**Decision: Option 1.** The constant-M path is closed and pinned; it is not
reopened. The variable-M path is ADDITIVE, opt-in by declaring a mobility that
mentions `phi`, and carries its own gate. The two-path cost is real but
contained: the constant path is finished and its behaviour is not a question, and
the new path is exactly the structure `ThermalPhaseField` already exercises, so
the second path is not new machinery -- it is the first path's already-built
alternative.

## 5. The declaration

```json
"grand_potential": {
  "mobility": "M0 * (1 - 0.5 * (phi*phi*(3 - 2*phi)))"
}
```

Any expression in `phi` (and params). The emitter sympifies it, differentiates for
`M'(phi)`, and selects the pointwise path iff the expression's free symbols
include `phi`. A bare parameter name keeps the existing exact path, so every
current JSON is unchanged in behaviour.

## 6. The gate, specified in the same breath as the kernel

The lesson of the two costliest bugs: a callable that mirrors a kernel is not a
test of the kernel until something compares them, and a uniform state hides
coupling mistakes. So, in the same commit as the codegen change:

1. `m3.varmob` (or a case in `test_m3_varcoeff.cxx`): sweep NON-UNIFORM
   `(phi, c)` states on a grid -- a phi ramp crossed with a c ramp, so that
   `grad phi`, `grad c`, `lap phi`, `lap c` are all nonzero -- and compare the
   KERNEL's `n_c` (through the framework's `explicit_rhs`) against an
   INDEPENDENTLY TRANSCRIBED closed form of
   `div(M(phi) grad mu) - D_ref lap c`, to roundoff. The closed form is written
   by hand from the equations in this note, not generated.
2. `needs_gradients()` is true on the variable path and the 2-arg `explicit_rhs`
   THROWS there (the `ThermalPhaseField` precedent); a test pins that the
   constant path still answers the 2-arg form.
3. The chi-partials in the chain rule are the exact shape of bug 2 (the constant-chi
   recovery): the sweep must use UNEQUAL chi deliberately, as the fixture does,
   "to expose coupling mistakes".
4. Mass conservation: the k = 0 mode of the conserved density must vanish -- on
   the constant path by construction, on the variable path only if the pointwise
   density has zero mean; pin it explicitly.

## 7. What this does not change

Constant-M models: byte-identical behaviour, existing gates untouched. The
`untested` record for SP-03 flips to a result only when the gate passes.

## 8. Outcome (implemented)

**Constant-M models are byte-identical.** Every one of the 15 declarations in
`free_energies/` regenerates to the same bytes as before the change (`diff -r` of
the generated tree, only the new fixture added). That is the sharp check that
Option 1 was implemented and did not quietly drift into Option 2.

**The gate is `m3.varmob`** (`tests/test_m3_varmob.cxx`). Since the flux
conversion (below; audit F02, `docs/DESIGN_THERMAL_FLUX_TRANSPORT.md` section 5)
it pins the transport in its two pieces, each against an independently
transcribed closed form on the non-uniform `(phi, c)` state (a phi ramp crossed
with a c ramp) with the fixture's UNEQUAL chi:

- the density, `n_c == -Dref lap c`: EXACT (both sides multiply the same
  transcribed Laplacian by the same constant), on a density scale of 2.4e-1;
- the flux per component, `J_{c,axis} == M(phi) (mu_c d_c + mu_phi d_phi)`: 2.1e-17
  and 4.3e-18 against components of scale 3.0e-2 and 8.6e-3 -- roundoff, as the
  pointwise assembly demands;
- the non-vacuity measures: the chi-coupling content of the flux (what a
  constant-chi recovery would drop) is 1.9e-2, and the transport the density
  sheds (`M lap mu + grad M . grad mu`) is 1.7e-1;
- the constant-M kernel differs by 2.8e-1, so a silent fallback cannot hide.

**Conservation: HISTORY, then structural (converted 2026-10-18).** As first
implemented, `P_c(0) = 1`, so the k = 0 mode moved by exactly the mean of the
pointwise density -- and that mean was the ALIASING of the expanded chain-rule
assembly, not zero by construction: 4.2e-6 on the deliberately near-cut test
state (~4.2e-9 per step), against 2.4e-2 for the wrong (constant-M) operator. The
one-step identity `mean(c)^1 - mean(c)^0 = dt * mean(n_c)` held to the roundoff of
the mean -- a consistency check, not a conservation guarantee -- and the
conversion below supersedes the pre-conversion item 4 of the gate specification
above.

The F02 conversion moved the transport off the density and onto the flux hook
(`has_flux(1)`, `J_c = M(phi) grad mu`; the density is only `-Dref lap c`), so the
assembled divergence `sum_c i k_c FT(J_c)` has an EXACTLY zero k = 0 symbol on any
grid, whatever the aliasing: conservation is now BY CONSTRUCTION. `m3.varmob`
CASE 4 prints the identity as the 0 = 0 demonstration and gates the structural
form -- one step moves `mean(c)` by 0 to 1e-14 (measured 1.1e-15, the summation
roundoff of the mean; the pre-conversion 4.2e-9 sits five orders above the gate).
The constant path's `P_c(0) = 0` was already structural and stays pinned.

**The identity earned its place immediately -- and the conversion retired that
tie.** It caught a wrong hand-transcribed `lap c` in the test itself (3.7e-6),
which the pointwise comparison could NOT see: both sides consumed the same
derivative input, so they agreed while both were wrong. That is the project's
oldest lesson in a new place -- a comparison is only as good as the independence
of its two sides. Under the flux form the mean is linear in `lap c`, so a
zero-mean transcription error no longer shifts it (the framework's own derivative
production remains gated by `m3.varcoeff`); the restructured test says so at the
site (`AnalyticDerivs`, `lapc_of`) rather than dropping the protection silently,
and the F02 stage-2 report records it as an open observation.

**One latent bug fixed on the way.** The declared `grand_potential.mobility` was
DECORATIVE: `main()` read it from the DERIVED dict, which does not carry the key,
so every declaration silently fell through to `params["M"]`. It happened to
resolve to the same number in the old fixtures. The variable path reads the
declaration from the spec, which is what makes "a mobility that mentions `phi`"
an actual contract.
