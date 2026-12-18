# Fission gas: the 2D PDE, the model integration and its checks

Base: tbarani/alouette, branch `aagesen-uo2`. Date: 2026-10-19. Status:
design, before implementation.

The contract is `docs/DESIGN_AAGESEN_UO2.md`; this note is the stage-3
design it asks for, and the record of what the integration into the
Alouette core requires. Stage 1 (the species thermodynamics) and stage 2
(the switching weight, the barrier and the pointwise force) are implemented
and checked; this note starts from their generated kernels.

## What the model is

One hand-written `Model`, `FissionGas`, in the spirit of
`models/ThermalPhaseField`: a new KIND of PDE is a new class behind the
interface, and the free energies stay generated.

The fields, in the framework's fixed layout (non-conserved first):

| index | field | kind |
|---|---|---|
| 0 | `eta_b`, the bubble order parameter | non-conserved (Allen-Cahn) |
| 1 .. N-1 | `eta_1 .. eta_{N-1}`, the grains | non-conserved (Allen-Cahn) |
| N | `c_g`, the gas site fraction | conserved (inventory) |
| N+1 | `c_v`, the vacancy site fraction | conserved (inventory) |

The bubble is index 0 among the order parameters, which is the generated
kernel's convention (`kBubbleIndex`) and the 2019 original's `b0`; the
kernel's `eta` vector is exactly the model's non-conserved fields.

The equations, from the 2019 original's Eq. (23) and Eqs. (28)-(29) reduced
to the two thermodynamic phases:

Erratum (2026-11-10): `kappa` is ONE scalar for all order parameters, not per
phase. The `kappa_i` and PER PHASE wording below is the pre-stage-4 historical
form, kept for traceability; the stage-4 note records the correction.

    d_t eta_i = L kappa_i lap eta_i - L [ dB/deta_i + h_eta_i (omega_b - omega_m) ]
    d_t c_s   = div( Va D_s chi_s grad mu_s ) + Va s_s0 (1 - h)

with `B` the barrier of the stage-2 kernel, `h` the bubble switching
weight, `omega_p` the species-summed grand potentials, and the species
`chi_s`, `mu_s` from the stage-1 kernel. The `c_s` equation is the
conservative inventory form, which the plan's source verification showed to
be the exact image of the 2019's chemical-potential equations.

## The hooks, one by one

* `n_nonconserved()` returns the number of order parameters, `n_conserved()`
  returns 2.
* `linear_symbol`: `-L kappa_i k^2` for the order parameters (the 2019's
  `kappa` is PER PHASE, Eq. (1)), and `-D_ref_s k^2` for the two inventory
  fields. The framework imposes no assumption about a conserved field's
  symbol: `conserves_mass` is used for reporting only, and the inventory
  field here is a DIFFUSION (`k^2`), not a Cahn-Hilliard field (`k^4`).
* `nonlinear_symbol`: 1 for every field.
* `explicit_rhs`: for the order parameters, `-L [dB/deta_i + h_eta_i
  (omega_b - omega_m)]`; for the inventory fields, the PRODUCTION term
  `Va s_s0 (1 - h)` and nothing else, because the transport is in the flux.
* `needs_gradients`: true. The flux needs `grad mu_s`, and `grad h` needs
  `grad eta`.
* `has_flux`: true for the two inventory fields only. The flux is
  `J_{s,c} = Va D_s chi_s (mu_c_s grad c_s + mu_h_s grad h) - D_ref_s grad c_s`,
  and `grad h = sum_k h_eta_k grad eta_k`.
* `bulk_density`: the Helmholtz density `B + sum_s helmholtz_s`, which is
  what the framework's `lyapunov()` assembles, with `gradient_coeff` equal
  to `kappa_i` for the order parameters and 0 for the inventory fields.
* `derived_field`: `mu_g`, `mu_v`, `chi_g`, `chi_v`, `h`, `rho_g`, `rho_v`,
  with `rho_s = c_s / Va`.
* `source`: NOT used. The 2019's production is switched by the matrix
  weight, `s_g = s_g0 h_m` with `h_m = 1 - h`, so it is a function of the
  STATE, and the framework's `source(field, grid, t, out)` receives space
  and time only. The production therefore sits in the density path, which
  is where a state-dependent source belongs. This is the plan's "state-local
  reactions require explicit_rhs" clause, and it is a deliberate choice, not
  an omission: the alternative would be a change to the `Model` interface,
  which this stage does not need.

## The reference split, and why it is invisible in the limit

The inventory field's transport is variable-coefficient, because `chi_s` and
`mu_h,s` depend on the switching weight. The framework's diagonal symbol
cannot express `div(a(u) grad v)` (a product of two derivatives), so the
transport is carried as a flux divergence, exactly as the thermal model
does after the F02 conversion.

The reference split puts the constant part of the diffusivity in the
IMPLICIT symbol and the rest in the flux:

    implicit:  -D_ref_s k^2 (the symbol acts on the field's own transform)
    flux:      J_s = Va D_s chi_s grad mu_s - D_ref_s grad c_s

At the PDE level the two `-D_ref_s lap c_s` pieces cancel term by term, so
the continuum equation does not depend on `D_ref_s` at all. DISCRETELY it
does, and it must: the split changes which part of the diffusion is
integrated implicitly. The requirement is therefore that the SOLUTION
converge to the `D_ref_s`-independent one as `dt` goes to zero, which is
one of the stage-3 checks. The reference coefficient is a numerical choice,
not a physical parameter, exactly as in M3b.

The frozen-eta case is the sharpest check of the whole assembly. With the
order parameters frozen, `h` is constant, `chi_s = H_s/Va^2` is constant and
`mu_c_s = 1/(Va chi_s)`, so

    Va D_s chi_s grad mu_s = Va D_s chi_s mu_c_s grad c_s = D_s grad c_s

and the transport collapses to a CONSTANT-coefficient diffusion with
diffusivity exactly `D_s`. The site-fraction and the number-density
conventions cancel, and the analytic decay rate of a mode is
`exp(-D_s k^2 t)`. That is the first stage-3 check, and it is also the
check that the units are right end to end.

## Units, and the reference scales

The model carries SI quantities: `Va` in m^3, the curvatures in J/m^3, `mu`
in J/defect, `chi` in 1/(J m^3), `D` in m^2/s, `L` in m^3/(J s), `kappa` in
J/m, the barrier coefficient in J/m^3, and the site fractions
dimensionless. Kim's coefficients are the ones this branch uses (the 2019's
are recorded in the plan for stage 6).

Those numbers are extreme for a time step: `D = 6.4e-21 m^2/s` and
`L = 1.254e-16 m^3/(J s)`. The checks therefore run in a NONDIMENSIONAL
configuration with the scales stated explicitly, which is also what the
plan asks for ("define explicit reference scales before production time
integration"). The scales are the interface width `l` (length), the barrier
energy density `E` (energy per volume) and the derived time `l^2 / D_s`
(the DIFFUSION time: the reference split's `D_ref` is a numerical knob and
must not define a physical scale). The mapping from the SI set is
recorded in the check's header, so the nondimensional numbers cannot be
mistaken for physical ones, and the one check that needs the atomic volume
runs it at its physical value (the transport's `Va` cancels identically, so
the production is the only path where it shows).

## The dissipation question, stated honestly

The 2019's production is a SOURCE, so the system is not a gradient flow and
no functional is monotone in general. The stage-3 check is on the HELMHOLDTZ
functional, never on the grand potential, for the same reason the thermal
model's check is on the enthalpy.

Even without a source, the two parts of the system are gradient flows of
the same Helmholtz ONLY under stated assumptions:

* the order-parameter part is a gradient flow of the Helmholtz at fixed
  site fraction, because the fixed-`mu` grand-potential force and the
  fixed-`c` Helmholtz force are EQUAL (the stage-2 identity, proved
  symbolically in the generator and checked numerically in the check);
* the inventory part is a gradient flow of the Helmholtz with respect to
  `c_s` ONLY while the diffusivity is constant, that is while the order
  parameters are frozen. The `mu_h,s grad h` term in the flux is the drag
  of the moving interface, and it has no sign.

So the check states its assumptions: with the order parameters frozen and no
source, the Helmholtz must decrease, and the check measures the DECREASE
RATE against the analytic dissipation. With the order parameters moving,
the Helmholtz is not guaranteed to be monotone and the check does not claim
it is; it measures the energy balance instead, with the interface-drag term
identified.

## The check list

All of them live in the main tree (this is the integration stage), with the
`fission_gas.` name prefix, and the MPI-labelled ones added later, at
stage 5.

1. `fission_gas.diffusion_rate`: the frozen-eta analytic rate. The two
   inventory fields are initialised with a single Fourier mode, the
   order parameters are frozen, and the mode amplitude is compared against
   `exp(-D_s k^2 t)`. Reference: the analytic decay, exact.
2. `fission_gas.inventory`: the gas and vacancy budgets. The total of each
   inventory field is conserved to roundoff when there is no production,
   and changes by exactly the production when there is. The conservation is
   structural: the flux divergence's `k = 0` symbol vanishes identically.
3. `fission_gas.mms`: a manufactured coupled solution. The order
   parameters and the two site fractions follow prescribed functions, and
   the model is asked to reproduce them from the manufactured source. The
   source is a function of space, time AND the state, so it sits in the
   density path; the check must show that a state-dependent source in the
   density path is what the framework's `source` hook cannot express, and
   that the manufactured solution is recovered to the expected order.
4. `fission_gas.convergence`: the mesh and time-step convergence, in the
   house's style (the error against a reference, the observed order, and
   the floor where the roundoff takes over).
5. `fission_gas.reference_split`: the solution must not depend on
   `D_ref_s` in the limit, and the check shows the convergence of the
   `D_ref_s`-dependent error with `dt`.
6. `fission_gas.dissipation`: the source-free Helmholtz dissipation with
   the assumptions above stated, measured against the analytic rate.

## What this stage does not claim

No nucleation (the 2019 initialises the bubbles), no grain tracking, no
fission gas release through the periodic boundary (a periodic cell does not
release gas), no elastic coupling, and no reproduction of the 2019's own
results. The bubble growth in this stage is driven by whatever inventory and
switching weight the initial condition carries.

## Open questions for the review

1. Is the source contract right? The production is state-dependent, so it
   sits in the density path. The alternative is a `Model` interface change
   (a state-dependent `source`), which this stage avoids. Is the density
   path the right place, and does the `P_a` multiply and the dealiasing of
   that path cause any trouble for a smooth production term?
2. Is the reference split the right one for a `k^2` field? The framework's
   `P_a` multiply and the `L_a` symbol have different `k` powers for a
   Cahn-Hilliard field, and here the inventory field's symbol is `k^2`
   while the order parameters' is also `k^2` but with a different
   coefficient and a different physical meaning. Is there a hidden
   assumption in the integrator about the two families?
3. Is the dissipation check stated the right way, given that the interface
   drag term has no sign? Is the "frozen order parameters" restriction the
   honest minimum, or can the full coupled dissipation be shown to have a
   sign under the model's own assumptions?
4. The `mu_h,s grad h` term in the flux: is it implemented the way the
   2019's equations require, given that the framework hands the model the
   gradients of the band-limited fields and not of the raw ones?

## The council review of stages 1-3 (2026-10-19)

Five seats (bugs, design, perf, spec, free) reviewed the branch before
stage 4 could open, and the verdict was unanimous: ACCEPT-WITH-FIXES. The
full record, the synthesis, the resolution log, and the five seat reports
verbatim, comes from the 2026-10-19 fission-gas council review; this section
is the summary that matters to the next stage. The verdict's substance:

**One critical defect, found independently by all five seats** (three of
them with machine-level measurements, before the fix was in the tree): the
generated kernel ACCUMULATED into a buffer its own documentation called an
OUTPUT, and the model passed it an uninitialized stack array, so the
order-parameter force carried the previous cell's derivative. The
measurements agreed: -0.2346 correct against -1327 at cell 4096 on a
uniform state; -591.872 against -0.1445 at -O0/-O1, and a correct value at
-O2 only by compiler accident. The five seats disagreed on the SHAPE of the
fix (the generator assigns, or the kernel zeroes on entry) and on the
deadline for the collective wiring (before stage 4, or before stage 5); the
chair took the generator fix, because it makes the emitted code match its
documented contract, and stage 4 for the wiring, because stage 4 sits
directly on the affected paths.

**Why every check missed it** is the part worth keeping. Five of the six
stage-3 checks freeze the order parameters, so the one contaminated quantity
is multiplied by zero in every check that has a reference; the sixth was a
one-sided net inequality, which a one-cell-lagged force still passes; the
stage-2 check that does exercise the kernel pre-zeroes its buffers, so the
kernel was pinned under a precondition the production caller did not hold;
and the check that would have caught it, the coupled dissipation rate
against the continuum, is the item this note records as STILL OPEN. At -O2
the compiler hid the defect entirely. This is the house's own pattern one
level up: a callable that mirrors a kernel is not a test of the kernel until
something compares them, and here the mirror's test held a precondition the
model broke.

**What the council established as sound**, and what stage 4 leans on: the
physics (re-derived at equation level by three seats, including the sign
structure and the Helmholtz-versus-grand-potential argument), the source
verification, the generator's self-proofs as real algebra rather than
tautologies, the hand-transcribed references, the conservation argument (the
frozen-eta collapse `Va D chi mu_c = D` and the discrete amplification
pinned to 1e-11 across five `D_ref` values including anti-diffusive ones),
the reference split's default as the drag-only flux, and the wired half of
the collective pattern.

**What the council did not settle**: the Eq. (1) versus Eq. (23) tension
inside the 2019 paper itself, the c-form versus mu-form equivalence (which
has no check, because at a frozen uniform switching weight the two forms are
the same equation by construction), the production's dealiasing, and the
grain-grain `gamma` factor-2 question. Those are stage-4 and stage-6
items, and the council's own residual-risk list says so. (Stage 4 settled
all four: Eq. (23) IS Eq. (1)'s derivative, the c/mu equivalence is a stage-3
recorded limitation, the dealiasing is still recorded open, and the
factor-2 question dissolved into a text-extraction artefact. See
`docs/DESIGN_STAGE4_INTERFACE.md`.)

## Review outcome (2026-10-19)

The design went through an oracle review before the implementation, and the
review changed four decisions.

**The dissipation has a sign, and the earlier text was wrong.** The
continuum's coupled, source-free dissipation is

    dF/dt = -L sum_k int (dF/d eta_k)^2 - sum_s int D_s chi_s |grad mu_s|^2 <= 0

for ANY state, moving interfaces included: the `mu_h grad h` term has no
sign, but the FUNCTIONAL's dissipation is a sum of squares. The earlier
version of this note said the drag term has no sign and therefore restricted
the check to frozen order parameters; that conflated a term's sign with the
functional's. The check is stronger now (see below).

**The reference split is coarser than the algebra.** The identity
`Va chi_s mu_c,s = 1` holds for ANY h, so the transport's constant-coefficient
part is exactly `D_s` and can be carried implicitly and exactly. The
split's default is therefore `D_ref = D_s` (the drag-only flux), which is
also the unconditionally stable choice: with it the explicit part carries no
Laplacian at all, so there is no forward-Euler ceiling. The check keeps a
sweep over off-default values.

**The MMS source is DATA, and the production is STATE.** The physical
production is state-dependent and belongs in the density path (it is also a
nonlinear term, and the density path is the one that dealiases). The
MANUFACTURED source is a function of space and time only, and rides the
framework's `source` hook. Both exist, and they are different mechanisms.

**The per-cell refusals need the collective-failure wiring.** The pointwise
kernel refuses per cell (`Q = 0`, a non-finite value) inside a distributed
cell loop, and a refusal on one rank only would unwind that rank while its
peers walk into the next collective: the measured F07 hang. The model
catches the refusal inside the cell loop, counts it atomically, and reduces
it through `core::collective_failure` before the next collective. This now
applies to ALL FOUR cell loops (the force, the flux, the Helmholtz density
and the derived fields), through one shared helper: the first version
applied it to the force loop alone, which the council review caught (an
exception escaping a Kokkos parallel region terminates the process at any
rank count, and `lyapunov()` reduces right after the density).

Two of the review's findings also corrected the HOUSE rather than the design:
the kernel's derivatives must not square `Q` (the factored form is emitted
and the factorisation is proved), and the "reference split" is a numerical
knob that must not define a physical scale (the nondimensional time scale
uses `D_s`).

## Stage-3 outcome (2026-10-19)

IMPLEMENTED: the model (`include/alouette/models/FissionGas.h`,
`src/models/FissionGas.cxx`), the two generators wired into the main build
(`src/CMakeLists.txt`), and the check (`tests/test_fission_gas.cxx`,
registered as `fission_gas.gates`).

The check runs NONDIMENSIONAL, with the scales stated in its header, and it
covers:

* `G1` the frozen-order-parameter diffusion rate. The order parameters are
  frozen with `L = 0`, the switching weight is uniform, and the transport is
  then a constant-coefficient diffusion with diffusivity exactly `D`
  (`Va D chi mu_c = D`). The check pins the scheme's OWN discrete
  amplification, `(1 + dt D k^2)^{-n}`, to 1e-11, and separately shows the
  measured rate approaching `D k^2` as dt falls (0.987705 at dt = 2.5e-2
  against the reference 1). A finite-dt comparison against the continuum's
  `exp(-D k^2 t)` would either false-fail or get loosened into
  toothlessness.
* `G2` the inventory budgets. With no production the inventory is conserved
  to 1e-12 (the flux divergence's k = 0 symbol vanishes identically); with
  a production the change equals the production integral, and the switching
  weight is SPATIALLY VARYING, because with a uniform one a wrongly switched
  production would pass the budget. The expected integral is computed from
  the PRESCRIBED order parameters, not from the model's own switching field.
* `G3` the manufactured solution. The source is computed in the MU form
  (Kim's Eq. (6b), the 2019's own form) and handed to the model in the c
  form, and the measured error after forty steps is 1.06e-4, the
  first-order scheme's error. The observed ORDER is measured too: the same
  final time at half the dt halves the error, and the measured ratio is
  1.99227 against the first-order value 2 (the check accepts 1.6 to 2.5).
  WHAT THE CHECK DOES NOT SHOW, stated plainly: at a frozen, uniform
  switching weight the two forms are the SAME equation by construction
  (`Va chi mu_c = 1` makes the conversion the identity), so the check
  exercises the source's construction and the solution, not a non-trivial
  equivalence between the forms. The equivalence's non-trivial content is
  the mu form's coupling term `sum_i d rho_s/d phi_i d phi_i/dt`, which
  vanishes exactly when the order parameters are frozen.
* `G5` the reference split. Five reference values, each against the
  scheme's own discrete amplification
  `[(1 - dt (D - D_ref) k^2)/(1 + dt D_ref k^2)]^n`, to 1e-11.
* `G6` the dissipation, in two parts. With the order parameters frozen and
  no source, the functional must decrease at EVERY step (it does, and it is
  the sharp check). In the coupled case the net change over the run must be
  a decrease, at a dt where the discretisation's artefact is below the
  dissipation.

THE DISSIPATION, RE-MEASURED. An earlier version of this note recorded a
"discretisation artefact": the coupled discrete functional was not monotone
at a practical dt, and the turn-around was attributed to the reference
split's O(dt) residual. THAT MEASUREMENT WAS TAKEN WITH A DEFECTIVE KERNEL
LIVE, and the attribution was an artefact of the defect. The generated
kernel accumulated into a buffer its own documentation called an OUTPUT,
and the model passed it an uninitialised stack array, so the
order-parameter force carried the previous cell's derivative (three council
seats found it independently, one with a machine-level probe). On the fixed
kernel the coupled functional decreases at EVERY step at dt = 5e-3 (6.554
-> 4.877 over twenty steps) and at dt = 5e-4, and the check now asserts the
per-step decrease rather than a net one. The continuum's dissipation has a
sign (the oracle's derivation, re-derived here), and the discrete one
follows it once the kernel is correct.

The lesson is the house's own: five of the six stage-3 checks froze the order
parameters and the sixth was a one-sided inequality, so NOTHING pinned the
eta assembly. The model-level assembly check (G7) and the stage-2 regression
that pre-fills the derivative buffers with NaN now do.

THE HOT PATH, MEASURED. A council performance seat measured the model at
512^2 with five phases, 2D, np = 1, Release -O3: a full step is 1314.8 ms,
of which the model's pointwise hooks are 282.1 ms (21%), the density path
81.8 ms and the flux path 200.2 ms, and the FFT plumbing owns the rest.
Three findings, in the order they are worth doing:

* `grad h` is species-independent and was computed INSIDE the species loop,
  so the reduction ran twice per axis. Hoisting it above the loop is five
  lines and was measured at -30% of the flux path. DONE in this commit.
* The flux path re-runs the interpolation and both species solves that the
  density path computed from the SAME band-limited fields one call earlier:
  two full interpolations and four species solves per cell per stage where
  one and two suffice, including the barrier arithmetic the flux discards.
  A per-stage cache of the thirteen doubles the flux needs was measured at
  -37% of the pointwise path (-8% of the whole step).
* Every field access is an out-of-line `Field::host()` call with a guard
  branch and index arithmetic: about 49 calls per cell per stage at 2D with
  five phases, measured at ~78% of the fused pointwise path. Hoisting the
  slab pointers once per hook invocation (the guard then fires once per
  slab, not per access) is the fix, and it does not change `Field`'s public
  contract.

The second and third are stage-4 work, before the interface-energy terms
make the per-cell state heavier, and the kernel's re-validation of
domain-constant data (the interaction table's symmetry and finiteness, 43%
of the kernel call) wants a hot variant with pre-validated parameters.

STILL OPEN IN STAGE 3:

* The coupled dissipation RATE against the continuum's analytic rate. The
  continuum's rate needs the gradients of `mu`, and the check's own
  independent evaluation of them would introduce its own truncation error;
  the sign is pinned (at every step), the rate is not.
* The DEALIASING of the production. The production is `s0 (1 - h)`, and
  `1 - h` is a rational function of the order parameters, NOT a band-limited
  field: the 2/3 rule removes its high modes, so only its MEAN (and hence
  the inventory budget) is exact. The inventory check is a budget check, not a
  pointwise one, and the question is recorded rather than answered.
* The SPATIAL part of the eta equation has no analytic reference in the
  check. The assembly check (G7) pins the model's force, density, symbols,
  gradient coefficients and FLUX against the kernel, on a non-uniform state
  with unequal interaction entries and the ANALYTIC gradients of the
  fixture's profiles; what it does not pin is the eta equation's
  interaction with the Laplacian, which is the framework integrator's
  business (checked elsewhere) rather than the model's. The flux comparison
  (G7b) is the one that sees a SIGN: the drag term `mu_h grad h` was the
  branch's least-pinned physics path, because every analytic check froze the
  order parameters (`grad h = 0`), the inventory budget is sign-blind by
  construction, and the stage-4 checks run at `D = 0`.
* The manufactured check uses a spatially UNIFORM switching weight, because
  the manufactured source of a spatially varying one needs the analytic
  derivatives of a rational function of the order parameters. The spatially
  varying coupling therefore has no analytic reference of its own; it is
  covered by the G7b flux comparison (the only one of the three that can see
  a sign), by the inventory check (the budget) and by the dissipation check,
  and that is recorded rather than glossed.
* The mesh-convergence axis. The method is spectral, so a band-limited
  prescribed field has roundoff-level error at every mesh size, and a
  non-band-limited one decays exponentially: the axis is ill-posed as a
  convergence measurement, and the dt axis is the meaningful one. It is
  dropped with that reason, not silently.
* The model is not in the JSON registry (it is not a free-energy
  declaration) and is not exposed from the CLI. The Python registration
  and its check landed early (the stage-5 landing record in
  docs/DESIGN_STAGE5_MULTID.md); the CLI remains a stage-5 item.

THE NEXT STAGES' CHECK LISTS, recorded now rather than improvised later.
Stage 4 (planar interface, interface energies, the bubble on a grain
boundary, the dihedral convention, the width convergence, the third phase)
was implemented after a source re-read that corrected this note's own
premises: Eq. (15) is `sigma_ij = g(gamma_ij) sqrt(kappa m)` (not
`sqrt(2 kappa)`), the barrier has ONE scalar `m` multiplying the whole
bracket (there is no per-phase offset; the pure-phase barrier is zero), and
the grain-grain `gamma` is 1.5 in both papers (there is no factor 2). The
design, the checks and the measured numbers are
`docs/DESIGN_STAGE4_INTERFACE.md`. Stage
5 (3D and MPI) needs: the CLI and Python registration, the checkpoint and
restart coverage for a many-field hand-written model (nothing pins that
today: the `name()` and the per-field datasets should work generically, but
that is UNVERIFIED), the one-plane local slabs, and the output path. Stage 6
needs: the 2019's own parameter set (recorded in the plan), the Eq. (1)
versus Eq. (23) discrepancy, and the coverage and saturation cases.

## Stage-4 outcome (2026-10-19)

The stage-4 design is `docs/DESIGN_STAGE4_INTERFACE.md`, and it starts from
a source re-read that corrected the stage-2 barrier reading (one scalar
`m`, the pair terms inside it, one scalar `kappa`, no pure-phase offset)
and dissolved the grain-grain factor-2 question. The two new checks are in
the default suite:

* `fission_gas.interface` (`tests/test_fission_gas_interface.cxx`, 6.6 s):
  the exact `gamma = 3/2` planar interface (force against `kappa eta''`,
  `lyapunov()/2 = 1.5 J/m^2` exactly, one step stationary to 7.7e-12), the
  general-gamma energies 1.167055 (0.922), 2.202796 (11.2) against the
  independently solved geodesic, the third-phase indexing, and the width
  convergence (5.8e-5, 6.2e-11, 1.5e-16, 4.4e-16 at 128/256/512/1024).
* `fission_gas.bubble_gb` (`tests/test_fission_gas_bubble.cxx`, 39.5 s):
  a 2D bubble on a grain boundary, relaxed under the Gibbs-Thomson closure
  (a `mu = 0` bubble collapses before the lens forms, which the design note
  records), the circle-fit semi-dihedral angle 51.06 and 51.70 degrees at
  two sizes against Young's 50.01.

The suite is 152 entries. The stage-3 dissipation numbers were re-measured
and are unchanged: that check runs at `m = 1`, where the two barrier
readings coincide.
