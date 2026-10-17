# M5 design note: tensor elasticity homogenization + MFront/MGIS behaviours

**Status:** DRAFT v3 — the oracle review of 2026-10-16 (R1–R13) applied, and the
interface-sampling derivation that §3b reserved is DONE: its outcome (recorded there
in full) OVERTURNS the v2 face-structure assumption and simplifies the design. Design
only, nothing implemented; the user's green light for implementation is given (v3 is
its basis).
**Author:** Tommaso Barani.
**Contract:** `DEVELOPMENT_PLAN.md` §M5 and its gate list, plus the user's direction of
2026-10-16: **the thermal homogenization (M4) also consumes MGIS** for its local
constitutive data, and **the MGIS link is optional at CMake level**. Two recorded
readings of the plan's text are amended here rather than silently reinterpreted (D1,
D2); PFHub BM4's disposition is recorded in §9.
**References:** Moulinec & Suquet 1994, 1998; Willot & Pellegrini 2008; Willot 2015
(the elasticity schemes — the primary reference, quoted by equation number below);
Michel, Moulinec & Suquet 2001; Eshelby 1957; Hashin & Shtrikman 1963; Willis 1977;
Torquato 2002; MFront and MGIS (Helfer, CEA) — the behaviour interface; AMITEX_FFTP
(Gélébart et al., CEA) — the closest industrial implementation, reference only, not a
dependency. See §1.

---

## 1. What each reference contributes

**Moulinec & Suquet (1994; 1998)** contribute the method and the naming. The periodic
cell problem for elasticity:

```
div( C(x) : eps ) = 0 ,   u(x) = E.x + u~(x) periodic ,   <eps> = E ,
sigma = C : eps ,   <sigma> = C* : E ,
```

is rewritten as a Lippmann–Schwinger fixed point over a reference medium `C0`, with
the polarization `tau = sigma − C0 : eps` (Willot 2015 eq. 6):

```
eps = E_bar − G0 * ( C : eps − C0 : eps ) .                       (direct scheme, eq. 9)
```

**Willot & Pellegrini (2008)** contribute the first *discrete* operator: express
equilibrium and strain admissibility with **forward-and-backward** finite differences,
`k_i(q) = e^{i q_i} − 1` (Willot 2015 eq. 21, 23), form the modified Green operator

```
G'_ij,kl(q) = { k_i [ k_m C0_mj,kn k*_n ]^{-1} k*_l }_sym ,        (eq. 24)
```

and the operator inverts the *discrete* scheme exactly instead of approximating the
continuum Green function. This is the scheme the plan calls **Willot HEX1**, and its
symbol `k_i = e^{i q_i} − 1` is **verbatim the scalar operator M4 already derived,
implemented and gated** (`thermal::GreenOperator`, M4's decision **D3** — the operator
default; M4's D2 is the face rule): the tensor path is a continuation, not a new
construction. The internal consistency gate (§6, `m5.antiplane_reduction`) pins it
through the laminate anchors — which both the M4 scalar structure and the tensor
reduction reproduce exactly (the recorded difference between the two structures is
§3b's, v3). **The naming is recorded because it is ambiguous in
the literature**: this note calls the `k_i = e^{i q_i} − 1` family "HEX1" following
AGENTS.md and the plan; Willot 2015 labels it the `W` scheme; the plan's fuller phrase
"Willot HEX1 rotated staggered" is read as "HEX1 = the W (staggered) scheme, rotated =
the separate `G^R` kind, deferred" (D2, a recorded reading of the contract).

**Willot (2015)** contributes, and this note transcribes from it:

1. **The general modified Green operator** (eqs. 24, 39) and its isotropic closed form
   (eqs. 25, 39) — the derivation chain from one general formula, so the schemes differ
   only in the symbol table (§3a below).
2. **Further symbols**: the centred scheme `k_i^C = i sin(q_i)` (eq. 20 — always finite;
   its symbol *vanishes* at `q_i = pi`) and the **rotated scheme**
   `k_i^R = (i/2) tan(q_i/2) (1+e^{iq_1})(1+e^{iq_2})` in 2D (eq. 33; 3D eq. 36) — the
   paper's own new discretization, more accurate local fields and symmetric under the
   disc's axis exchanges.
3. **The reference-medium choice** (eqs. 17–18): for the accelerated scheme
   `kappa0 = sqrt(kappa1 kappa2), mu0 = sqrt(mu1 mu2)`; for the direct scheme
   `kappa0 = beta(kappa1 + kappa2), mu0 = beta(mu1 + mu2)` with `beta = 1/2` — and
   §6 of the same paper measures the optimal `beta` at `0.5003..0.509`,
   operator-independently. The `beta = 1/2` form is the tensor reading of the M4
   midpoint default (D4).
4. **The Nyquist-frequency subtlety** (eqs. 13–15, 27, 34, 41): for `L` even, the
   *continuum* operator violates `G(q)* = G(−q)` at `q_i = pi` and needs a convention
   there; the `C`, `W` and `R` discretizations *do not* (their symbols are real at
   `pi`), except that `G^C` and `G^R` are undefined where their symbol vanishes and are
   set to zero exactly there (eqs. 29, 41). **This is a trap the scalar M4 path never
   met**: each operator kind must declare its own `q_i = pi` convention, or it is not
   the object it is claimed to be (§3c).
5. **The measured performance story**: on the same fixtures the discrete operators
   converge in vastly fewer iterations than the continuum one at contrast, and the
   rotated scheme is the most accurate on local fields; the paper also *measures* the
   continuum operator's interface oscillations that M5's checkerboard gate pins.

**Eshelby (1957)** contributes the only *analytic finite-contrast* reference available
here: the dilute-inclusion problem. For an isotropic inclusion the strain-concentration
tensor `A` is built from the Eshelby tensor `S(nu_m)` (a textbook closed form) and

```
C*_dilute = C_m + phi ( C_i − C_m ) : A ,   A = [ I + S : C_m^{-1} : ( C_i − C_m ) ]^{-1}
```

is computed **in the test from that formula**, not quoted (§3e, the `m3.varcoeff`
"independently transcribed reference" discipline).

**Hashin & Shtrikman (1963) / Willis (1977)** contribute the elastic bounds: the bulk
and shear bounds of a two-phase isotropic composite, evaluated with the grid's *actual*
dimensionality (§3f — the M4 dimension trap is real here too).

**MFront / MGIS (Helfer, CEA)** contribute the behaviour interface the plan names.
Measured on the installed masters (2026-10-16): the env carries `tfel@master`
(reported by `mfront` as **5.2.0-dev**, git hash `ff0959ece`) and `mgis@master`
(spack built both today; the old 5.1.0/3.1.0 pair is uninstalled), and MGIS's own
sources were read at `/tmp/opencode/mgis/src` (commit `e8ef4b4`) plus verified live:
`mgis::behaviour::load(library, behaviour, Hypothesis)`;
`MaterialDataManager(Behaviour, n, MaterialDataManagerInitializer)` whose
`std::span` members let the caller **own the arrays** (`K`, `s0`/`s1` gradients,
thermodynamic forces, internal state variables, energies); the integration entry point
is `integrate(m, const BehaviourIntegrationOptions&, dt[, b, e])` — **the options are
load-bearing**: they carry the `IntegrationType` (no tangent / tangent / consistent
tangent / secant / elastic), which decides whether `K` is produced (§3g-iv);
`update(m)` promotes `s0 <- s1`; `mgis::material_property::load(library, property)`
returns a plain C function pointer with an `OutOfBoundsPolicy` argument.
`Hypothesis::{Tridimensional, PlaneStrain}` select the modelling hypothesis. **A
smoke test compiled a behaviour with this `mfront` and integrated it through this
MGIS** (the measured conventions are in §3g-iii). **Version lockstep is a fact of
this environment**: the spack recipe pins `mgis@master -> tfel@master`, both were
installed at master by user direction, and the compiled-behaviour/loader ABI match
is by construction — that is why they move together.

**Deferred, recorded, not silently dropped** (§8, §9): the rotated (`G^R`) and centred
(`G^C`) schemes as further operator kinds; **TETRA2**, attributed in the CEA/AMITEX
literature to A. Finel — its exact operator must be pinned from its source before
implementing, and it is not on the critical path of any M5 gate; **PFHub BM4** (the
plan's named M5 regression — a *coupled* phase-field/mechanics benchmark, i.e. M6's
bridge territory; §9 records the deferral); `MFEM-MGIS`, µSpectre and Cast3M as
cross-validation codes (none is installed here; §6 records what replaces each).

## 2. The problem and the fixed point

One tensor cell solver serves 2D and 3D exactly as one scalar solver served M4:
**3D is the general case, 2D is `Nz = 1`**, and a 2D run carries **generalized plane
strain**: the in-plane components `{11, 22, 12}` — with `eps_33 ≡ 0` as a *constraint*
and `sigma_33` a reaction, not an unknown of the homogenization — **plus the anti-plane
block `{13, 23}`**. Five components, five unit loads. The anti-plane block is not
optional: it is where the M4-continuity gate lives, and at `kz = 0` it decouples
automatically (the reference acoustic tensor's third row is `[0, 0, mu0 |k_in-plane|^2]`,
so `u_3` resolves with no special-casing beyond `k = 0`). An earlier draft of this note
declared 2D as plane strain with the anti-plane components zeroed — which would have
given its own flagship gate no home; the generalized-plane-strain set is the fix.

The local law of v1 is isotropic per phase — `lambda(x)`, `mu(x)` — which covers every
gate's fixture (Eshelby, HS two-phase, laminate, MFront elastic, Norton, J2); the
general anisotropic-`C(x)` container is a recorded extension (§9). The loads are the
six symmetric unit strains in 3D (five in 2D, above), and

```
C*_ij,kl = < sigma_ij >  evaluated at eps_bar = the (k,l) unit strain .
```

The iteration is the direct scheme in strain form (Willot 2015 eq. 9):

```
tau^k_ij  = ( C(x) : eps^k )_ij − ( C0 : eps^k )_ij        (pointwise)
eps^{k+1} = E_bar − G'0 * tau^k                            (FFT pairs, §3h)
```

with `G'0` the *discrete* tensor operator (§3a). The mean constraint `<eps> = E_bar`
is carried by the `k = 0` mode exactly as in M4 (`G'(0) = 0` by construction; the k=0
bookkeeping passes through `grid.ox0 + i` — the M2 bug class applies verbatim). The
same three structural checks as M4:

- `C*` obeys the minor symmetries `C*_ij,kl = C*_ji,kl = C*_ij,lk` and the major
  symmetry `C*_ij,kl = C*_kl,ij` — the discrete problem is self-adjoint (§6
  `m5.symmetry`, which asserts both families);
- `< eps > = E_bar` *exactly* at every iteration (§6 `m5.mean_strain`);
- no dealiasing (the fixed point is the definition of the discrete problem; M4 D5
  transfers unchanged).

**Anderson** is `core::Anderson` — the accelerator M4 and M5 contractually share; it
already entered `core/` with M4 for exactly this reuse, and it mixes the strain
sequence with global `MPI_Allreduce` Gram matrices. M4's D7 is inherited, not re-taken.

## 3. The decisive numerical facts

**(a) One derivation, four symbol tables.** Willot 2015's eqs. (24)/(39) give the
modified operator from one formula; substituting the symbol gives the scheme:

```
HEX1 (this note's default; Willot's W):   k_i = e^{i q_i} − 1                  (eq. 21)
Continuum (the NEGATIVE CONTROL; = M4's Classical kind; the plan's
    "classical Moulinec–Suquet"):         k_i = i q_i, no discretization        (eqs. 8, 24)
Centred (recorded, deferred):             k_i^C = i sin(q_i)                    (eq. 20)
Rotated (recorded, deferred):             k_i^R = (i/4) tan(q_i/2) prod_j (1+e^{i q_j})  (eq. 36)
```

**The control is the Continuum operator, not the centred one.** M4's `Classical` kind
is the continuum symbol `q_i q_j / (λ0 q²)` — the Michel/Moulinec/Suquet object whose
ringing and non-convergence the literature measures — and §3c gives it the `q_i = pi`
convention its symbol needs. The centred scheme is a *different* discretization (its
symbol vanishes at `pi`; its own convention is set-to-zero, eq. 29): building it and
labelling it the control would be a gate whose reference describes another object. It
is deferred with the rotated scheme.

The operator is assembled from `k`, `k*` and the reference acoustic tensor
`A_ik = k*_j C0_ij,kl k_l` (Hermitian, NOT symmetric for complex k). **Two
corrections from the oracle verification of 2026-10-17 are recorded here because
both are silent-plausible errors:**

- **Eq. (24) as printed is TRANSPOSED.** The paper's bracket `[k_m C0_mj,kn k*_n]`
  is the transpose of the acoustic tensor its own eq. (19) produces; the correct
  operator conjugates the two symbols (`[k*_m C0_mj,kn k_n]` — the backward symbol on
  the stress slot, the forward on the displacement slot, exactly as eq. (19) assigns
  them). The two coincide at `lambda0 = mu0`, at real-symbol modes, and on
  1D-support fields — and the paper's `nu = 0.25` 3D fixtures have `lambda = mu`
  exactly, so its 3D measurements are blind to the difference (the measured referee:
  the corrected assembly satisfies the discrete equilibrium at 4.9e-16, the printed
  one stalls at 8.3e-2).
- **The apply is STRUCTURAL, never a naive stored contraction.** Per mode:
  `b_i = sum_j k*_j tau_ij` (each stored shear component enters BOTH `b` rows — the
  full 9-pair contraction counts every off-diagonal pair twice), `u = -A^{-1} b`,
  `eps_corr = sym(k u)`. A stored 6x6 built from the naive `(1/4)`-symmetrized form
  is WRONG BY 2X ON EVERY SHEAR COLUMN (measured: it still converges — to a
  different problem — and corrupts every C* involving shear).

The scalar operator falls out of the same formula as a special case, and the
**anti-plane gate** makes the continuation executable — with one bookkeeping factor that is **stated so
nobody "fixes" the operator by it**: restricting to `u_3(x_1, x_2)`, the tensor block
reads `u_3 = −(k_1 tau_13 + k_2 tau_23)/(mu0 |k|²)`, `eps_corr_i3 = (k_i/2) u_3`, i.e.

```
the anti-plane block is (1/2) G~  in the STRAIN variables,
G~_ij = k_i k_j*/(mu0 |k|^2),  and with  g_i = 2 eps_i3,  tau_i3 = (mu − mu0) g_i
```

— which is **verbatim M4's polarization**. The `1/2` of the strain symmetrization
cancels the `2` of `g = 2 eps_i3` — and it does so only through the structural
apply's both-rows entry of the shear (the naive stored form gives exactly half); the
fixed points and `lambda*` coincide to the solve tolerance, and that (never the
operator entries, and never bit-identity) is the gate's criterion.

**(b) The interface treatment: the derivation is done, and it picks the paper's own
voxel-centered sampling — there are no face rules in the tensor scheme.** This section
was reserved for the milestone's flagged risk (the v2 "free entries" problem); the
derivation is recorded here in full because its outcome *simplifies* the design:

- **The candidate structures.** The scheme must decide where each constitutive product
  `C(x) : eps(x)` is sampled. Two families exist: (i) the **bond/face structure** —
  M4's choice — where the per-axis fields live at bond centres and the coefficients at
  faces (M4 derived the harmonic face rule from the 1D series composition, and
  `m4.laminate_teeth` proved arithmetic faces wrong); (ii) the **voxel-centered
  structure** — Willot 2015's own formulation (eq. 19: the fields are voxel-centred
  grid functions, `sigma(x) = C(x) : eps(x)` pointwise) — the same discrete problem as
  Willot's scalar convention "bonds inherit the voxel anchored at their origin node"
  (his eq. 16, quoted in the M4 note §3b): the operator `d- (c d+ )` with the product
  at the origin voxel *is* the origin-node network.
- **The exactness theorem (voxel-centered).** For a laminate with layers normal to
  `x1`, the exact continuum solution — per-layer constant `eps_11`, uniform tractions
  `sigma_i1`, uniform transverse strains — sampled at voxel centres satisfies the
  voxel-centered scheme IDENTICALLY: `sigma_11(x) = (lambda(x)+2 mu(x)) eps_11(x) +
  lambda(x)(eps_22+eps_33)` is uniform by construction (each voxel uses its own phase
  constants), every equilibrium direction closes, and the means are the
  volume-fraction-weighted continuum closed form EXACTLY — every component, every
  load, every contrast, ZERO interface corrections. The discrete `C*` IS the
  continuum laminate stiffness.
- **The rejection (bond/face structure).** The same coupling in the face structure
  fails: `C*_{2211}` requires `eps_11 = S/(lambda_l + 2 mu_l)` at every point of layer
  `l`, but harmonic-face bonds give `S/(lambda+2 mu)_h` at the interface bonds, and
  every natural sampling of `eps_11` near an interface (left bond, right bond,
  centred average) touches an interface bond — an `O(1/N)` deviation on the coupling
  for EVERY face rule except the origin-node rule. The origin-node rule is not a face
  rule at all: it IS the voxel-centered structure. So the v2 assumption (harmonic `mu`
  and `lambda+2 mu` on bonds, free `lambda` entries fixed by the coupling loads) is
  **unworkable as stated**: full-laminate exactness — v2's own principle — forces the
  voxel-centered sampling throughout, and the free entries never exist.
- **The consequence for the design.** No face precompute, no setup halo exchange, no
  free-entry derivation; the tensor solver's constitutive work is pointwise at voxel
  centres (and the symbol table becomes on-the-fly — a stored 6x6 complex table would
  be ~9.7 GB at 256^3, §3h). The M4 SCALAR solver keeps its harmonic-face structure —
  closed, pinned, its own legitimate object; the two structures coincide on
  laminates (both exact) and differ on general microstructures by the interface
  treatment, a recorded difference. The anti-plane reduction (§3a) therefore
  reproduces the ORIGIN-NODE scalar network, not M4's harmonic-face one: the
  `m5.antiplane_reduction` gate compares the analytic laminate anchors (which both
  structures reproduce exactly) — the disk-level continuation is not claimed. (Honesty
  note: M4's own 1D derivation under-determined its rule the same way — harmonic is
  one solution of `sum_boundaries 1/g = sum_alpha 1/lambda_alpha`, origin-node another;
  M4's teeth gate killed arithmetic only. The scalar choice was free; the tensor
  choice is forced.)
- **The teeth.** `m5.laminate_teeth` compiles the M4-style harmonic-face sampling into
  the tensor law as the negative control: it PASSES the series/parallel scalars (exact,
  as in M4) and FAILS the coupling loads at `O(1/N)` — measured, then pinned. The
  teeth bite on exactly the component that forced the structure choice.
  **The teeth' blindness condition, measured (2026-10-17): the `C*_{1122}` deviation
  vanishes IDENTICALLY whenever the two phases share a Poisson ratio** — the gate
  fixer's algebra: at the E22 fixed point the deviation reduces to the interface
  voxels' `(L-lam1)/(lam1+2 mu1) + (L-lam2)/(lam2+2 mu2)`, zero iff
  `mu1/lam1 = mu2/lam2` — so the nu = 0.25 fixture AND a proportionally-scaled
  nu != 0.25 pair are both blind on that entry (the orchestrator's original
  "lam != mu un-blinds it" premise was wrong, refuted by measurement at 4.88e-16);
  only a MIXED-nu pair bites. The gate therefore runs FOUR legs: the nu = 0.25 blind
  boundary (the degeneracy derivation recorded), the nu = 0.25 deviations, the
  proportional-nu still-blind leg (asserting the measured identity — the honest
  negative control's negative control), and the mixed-nu leg where all three
  coupling entries deviate, `C*_{1122}` included.

**(c) The Nyquist convention is part of each operator's definition.** The *Continuum*
control needs it, and the mechanism is recorded (oracle-verified): the reality pairing
`tau_hat(-q) = conj(tau_hat(q))` fails at a Nyquist index because `-q` flips only the
OTHER components (`pi` is its own negative); the continuum operator's cross entries
are odd under that single flip, so the inverse transform of `G*tau` picks up an
imaginary part there. Willot's measured choice, `G(q) = (C0)^{-1}` at those modes
(eq. 14), restores the pairing trivially (the symmetrisation (15) is his recorded
measured-inferior alternative). The `W` (HEX1) scheme needs none — its symbol
`e^{i pi} - 1 = -2` is real, invariant under its own sign flip, and the k/k*
structure conjugates correctly under the partial flip (verified entry by entry). The
deferred `C`/`R` kinds have their own set-to-zero convention (eqs. 29, 41), recorded
with them. A negative control with an undeclared convention is not a control. **The
compliance is the STORED-convention inverse**: invert the stored 6x6 reference
stiffness once at construction (the normal block `lambda0`, the shear diagonal
`2 mu0` — the true-component storage), and every convention (the `1/(2 mu0)` shear
entries included) carries by construction. **The monitor is kind-independent**: its
symbols are ALWAYS the HEX1 backward physical symbols (willot_kstar), for both kinds
— M4's own discipline (thermal's `sym_res_` is filled unconditionally): the monitor
judges the DISCRETE equilibrium, so the Continuum control's pathology shows up as a
residual instead of being hidden by judging the control against its own continuum
equilibrium.

**(d) The reference medium: `C0` isotropic, per-component midpoint.** Default
`kappa0 = (kappa_min + kappa_max)/2`, `mu0 = (mu_min + mu_max)/2` over the *voxel
extremes* (not the phase table), the tensor reading of M4's D4 midpoint — and Willot
2015 eq. (18)+§6 *measures* exactly this `beta = 1/2` optimum for the direct scheme,
operator-independently. **What does NOT transfer is the M4 scalar stability proof**:
that argument is a per-mode scalar contraction `|1 − c/c0| < 1`, while the tensor mode
map is a 6×6 amplification — and an opposite-sign contrast (`lambda` up, `mu` down) is
outside the scalar argument's reach entirely. Stability is therefore stated as
anchored by Willot's measurements and **re-measured by the gates**, with an
opposite-contrast-sign fixture added to `m5.hs_bounds` (cheap, and it is the one case
the scalar heuristic genuinely cannot speak to). The accelerated-scheme `sqrt` rule
(eq. 17) is recorded as an alternative default for a future accelerated driver.
Overridable, like `lambda_ref` in M4. For a `LocalLaw`-driven (nonlinear) cell the
default has no voxel moduli to read: **the law constructor requires an explicit `C0`**
(recorded; a sensible caller default is the initial elastic tangents' midpoint).

**(e) The dilute-inclusion reference is computed in the test** from the Eshelby
formula of §1, with the textbook `S(nu)` closed form and one small linear solve
(`A` is a 6×6 inverse). **2D comes first** (the milestone rule): there the inclusion is
a circular **cylinder** under generalized plane strain and the Eshelby tensor has its
own 2D closed form (the reference builder carries both, dispatched by dimension — a
sphere reference on a cylinder fixture is the dimension trap of §3f in other clothes).
Defensibility conditions, carried as asserts in the builder: `C*_dilute` is isotropic
for isotropic phases; the `nu_m -> 1/2` and void/rigid limits of `S` are checked
against their known one-sided values; and the `nu = 0.25` phases of Willot's fixtures
give the round-number sanity values printed beside the measured ones. The periodic
finite-size bias at small `phi` is **measured by the gate's two-resolution run, not
assumed at an order**: `phi <= 2%` pre-registered, tolerance pinned after the first
measured run, the observed order printed (the M4 pre-register-then-pin discipline).

**(f) The bounds, and the dimension trap.** 3D, with `kappa2 > kappa1`, transcribed
from the standard elastic Hashin–Shtrikman forms (Hashin–Shtrikman 1963; Willis 1977;
Torquato 2002 §20):

```
kappa_HS- = kappa1 + phi2 / ( 1/(kappa2-kappa1) + 3 phi1/(3 kappa1 + 4 mu1) )
mu_HS-    = mu1    + phi2 / ( 1/(mu2-mu1) + 6 phi1 (kappa1 + 2 mu1) / (5 mu1 (3 kappa1 + 4 mu1)) )
```

and the `+` bounds by exchanging the roles. The `d`-dependence is real: the M4 note's
trap ("the bounds widen with `d`; running a 2D fixture against `d = 3` formulae admits
values the 2D problem cannot produce") applies verbatim. The 2D (generalized
plane-strain) forms are derived for the 2D material pair `(kappa_2D, mu)` with
`kappa_2D = lambda + mu` (the plane-strain bulk identity — the same `1/(d kappa)`
structure the scalar `d = 2` bound already exercises in `m4.hs_bounds_2d`). The bound
evaluator carries the M4-style unit asserts — the `phi -> 0` collapses, the
single-phase collapse, and **the dilute-consistency cross-check: the `phi2 -> 0`
expansion of each bound must reproduce the §3e Eshelby dilute coefficient**, bulk and
shear, in both dimensions. That last assert is load-bearing: the two formulas are
derived independently (variational principle vs inclusion problem), so a
mistranscribed `6/5`-type coefficient fails it (the oracle verified the 3D forms
against exactly this test: the collapses, the dilute slopes, and the Einstein-2.5
rigid limit all check).

**(g) What MGIS does and does not decide.** (i) The behaviour integration is the
behaviour's own; we drive it. (ii) **The v1 adapter is ONE `MaterialDataManager` over
all voxels, 1:1** — integration point `i` is voxel `i`, and phase differences enter
through **spatially-varying material properties** (per-voxel spans through
`setMaterialProperty`-style storage), which is natively supported and borrowable. This
is what makes the plan's "integration points are voxels; borrow your buffers, no
copying" literally true, instead of the earlier draft's per-phase managers and
compaction. Per-phase managers (needed only when phases run *different behaviour
libraries*) are the recorded v2 extension, with their compaction copy measured when
they come. (iii) **Measured conventions** (the smoke test of 2026-10-16, `mfront`
5.2.0-dev -> MGIS master -> integrate): `Temperature` is declared by MFront as an
external state variable on every behaviour and **must be set** or the first integration
throws; gradients and thermodynamic forces are 6-component, order
`(xx, yy, zz, xy, xz, yz)`, and the shear entries are the **true tensor components** —
verified, not assumed: a pure `eps_xy = 1e-3` returns `sigma_xy = 2 mu eps_xy =
0.7692307692` exactly (the engineering-shear reading would have returned half);
`K` is the 36-entry 6×6 tangent with `sigma_a = K_ab eps_b` on those same components,
so its shear–shear entry reads **`2 mu`, not `mu`** (measured: `K[0] = lambda + 2 mu`,
`K[1] = lambda`, `K[21] = 2 mu`); strides are 6/6/36 for Tridimensional; `integrate`
returns `1` on success. The adapter gate pins every one of these as an identity test
before any mechanics gate uses MGIS. (iv) The integration **options select the
operator**: the plain fixed point requests `INTEGRATION_NO_TANGENT_OPERATOR`, the
Newton step (D13) requests `INTEGRATION_CONSISTENT_TANGENT_OPERATOR`; `LocalLaw`
carries a `want_tangent` flag so the plain path does not pay for `K`. (v) **`update(m)`
promotes `s0 <- s1`** (verified in `MaterialDataManager.cxx`); the master *header
comment* says the opposite direction, for both `update` and `revert` — an upstream
documentation defect, recorded here because an implementer trusting the comment would
silently discard every step. Our driver's restart discipline builds on the verified
direction, always re-integrating each step's fixed point from `s0`. (vi) **Layout**:
the FFT side uses per-component spectral `Field`s; the law side needs point-major
contiguous buffers (stride 6, 36) — the cell owns those staging buffers and hands
their spans to `LocalLaw`/MGIS, and the per-iteration repack between the two layouts
is a measured permutation, stated, not hidden.

**(h) Cost.** Per load per iteration: **one forward and one inverse transform per
strain component the operator acts on** — 6 pairs in 3D, 5 in the 2D generalized
plane-strain set (3 in-plane + 2 anti-plane); M4's "`d` forward transforms" becomes the
component count. A full `C*` needs 6 loads in 3D / 5 in 2D, each with its own solve.
The Anderson history is `m · (component count) · n_local` doubles plus the component
fields; the 256³ sizing reference is re-derived once the component count lands (the
M4 sizing note's frame, not its number). The operator symbols are computed **on the
fly** per mode (a stored 6×6 complex table would be ~9.7 GB at 256³; the per-mode
assembly is a 3×3 inverse plus ~hundreds of flops, noise against the transforms) —
a consequence of §3b v3, and a second one: the tensor linear path needs **no face
precompute and no halo exchange at all**.

**(i) The checkerboard index refutation (2026-10-17) and the v2.** The pre-registered
2h-neighbour-mean index measured, on the interface band, the *physical* jump:
X ~ jump/(2*||eps||) ~ 0.43-0.45 for both schemes (the model reproduces the measured
0.4475 to 6%), so the scheme difference — the gate's object — was a few-percent
perturbation under an O(1) physical floor, and the ratio inverted (the Continuum kind
measures smoother because its spectral-collocation fixed point *is* the smoother
object: the implemented Nyquist convention G=(C0)^{-1} is Willot's own measured-smoother
choice (eq. 14 vs 15), and its band field's 2h deficit is its error — proven by its
eta-floor of ~4.6e-2 under the discrete monitor at its own stagnated fixed point). The
paper refutes the v1's premise twice over: its oscillations are documented at chi=10^3
at a singular square corner (not the chi=10 disk), and it states the oscillations
*survive local averaging* — the v1's S operator is precisely the averaging the artifact
survives. The finding is an **index-validity** finding, not a thin-ratio one: the v2
measures the inclusion-interior deviation from the *exactly uniform* analytical
interior (`eps_int = A:E`, the classical circular-inhomogeneity result — zero physical
content by construction, the mask at Chebyshev distance >= 2 so every strain stencil
plus one bond of margin lies fully inside the phase), which is the paper's own
inside-the-inclusion artifact observation (secs. 5.1/5.2: "checkerboard patterns in the
inclusion", "oscillations ... close to the interface", "greatly reduced by G^W") made
quantitative, at the highest contrast where both direct schemes stagnate (the scan
{10..1000} with the stagnation contract; the Continuum's stopping criterion is
stagnation, NEVER the discrete eta — its 4.6e-2 floor is itself the recorded
moderate-contrast violation of the discrete equilibrium). The fixture: the DISK at
f2 ~ 20% (r ~ 16 voxels, an interior mask of ~600 voxels), the load the paper's own
eq. (42) pure in-plane shear. The general lesson is the house rule the thermal monitor
already taught — *the reference must share the bookkeeping of the thing measured*: the
v1's reference (the 2h-smooth field) shared its bookkeeping with the jump, so the
index rewarded the continuum's diffused wrongness; the v2's reference has no physical
structure at all on the mask, so every bit of it is numerical. **The v2's first
measurement (2026-10-17): the criterion MET.** At the pinned chi=1000 (the highest
stagnating contrast of the scan) the ratios are 9.41 / 9.41 / 9.50 against the
pre-registered R=3 (the oracle's expected 3-10 band reproduced; the ratio rises
monotonically through the scan, 3.01 at chi=100), HEX1's interior deviation 0.28% of
E, and the Continuum's eta-floor rises 0.158 -> 1.566 across the scan — the
moderate-contrast discrete-equilibrium violation growing with contrast, the free
datum the negative control cannot provide. One pre-register-then-pin event came with
it: the stagnation bound 1e-15 was inside the roundoff floor of a max over 6x4096
values; pinned at 1e-12 (>= 2.6x above every measured verdict), the pre-registration
kept verbatim and the rationale printed by the gate.

## 4. Gap analysis: what the code has, what it lacks

**Present and reused as-is:** the c2c FFT layer and heFFTe pencil decomposition with
the global-mode-offset discipline; `Field<double>`; `SpectralGrid` with physical wave
numbers; `core::Anderson` (M4's D7 — this note does not re-decide it); the
first-halo-exchange pattern and the face-precompute scaffolding from
`thermal::GreenOperator` (listed for reuse *if* a future stencil needs it — under
§3b v3 the tensor linear path needs NO halos and NO face precompute); the gold-sample
harness; the ownership/strict-`finalize` runtime; the two-phase ctest default; the
`m4.*` gate/count conventions; the build-time-codegen pattern (the precedent for
compiling `.mfront` files at build time, exactly as `free_energies/*.json` are
code-generated).

**Missing, all new code:**

- The **tensor Green operator** (`mechanics/GreenOperator.{h,cxx}`): the per-kind
  symbols for HEX1 / Continuum (the control), the acoustic-tensor inverse and the
  symmetrized eq. 24 assembly per mode — **on the fly** (§3h), the per-kind Nyquist
  conventions of §3c. No face precompute exists to write (§3b v3).
- The **tensor cell driver** (`mechanics/MechanicsCell.{h,cxx}`): own FFT backend, load
  management (five/six strains), the fixed point, Anderson, the residual monitor
  (physical units — the M4 D6 *amendment*, one bookkeeping), the effective-tensor
  extraction (one column per load), and the staging-buffer layout of §3g-vi — the
  shape of `thermal::ThermalCell`, tensorial.
- The **local-law seam** (`mechanics/LocalLaw.h`): a backend-free interface
  (`strain, want_tangent -> stress[, tangent]` per voxel, bulk-buffered) so the
  built-in isotropic path and the MGIS path are interchangeable *behind it* — this is
  what makes the plan's "MFront elastic reproduces the linear result" gate expressible
  without the cell knowing about MGIS.
- The **MGIS adapter** (`materials/`, new module — D1): library/behaviour loading, the
  external-span borrow of §3g, the single 1:1 manager, per-voxel properties, the
  `s0/s1` restart discipline, the hypothesis mapping (Tridimensional / PlaneStrain),
  the material-property evaluator.
- The **behaviours** (`behaviours/*.mfront`, new top-level directory, the
  `free_energies/` mirror): isotropic linear elasticity, Norton creep, J2 plasticity,
  and a demonstrator thermal conductivity *material property*.
- The **CMake option** and its registration logic (§5, D10).
- The bounds/Eshelby/laminate reference builders; the gates; the example.

## 5. Proposed design

**D1 — module placement, with the plan amendment recorded.** `mechanics/` takes the
tensor side (`green_operator`/`lippmann_schwinger` in the plan §5's own words). The
MGIS adapter goes to a new **`materials/`** sibling — it is *constitutive interface*,
shared by both homogenizations (the user's thermal requirement makes it shared: the
thermal path consumes the material-property side, the mechanics path the behaviour
side). **This moves `mgis_adapter` out of the plan §5 tree line that lists it under
`mechanics/`; the move is recorded here as the design authority for M5** (the M4 D1
precedent: record, never silently reinterpret), and the plan's §5 tree is amended in
the same commit that first lands `materials/`. Dependencies: `materials -> {core,
mechanics}`; `mechanics -> {core, fft}`; `materials` never leaks into `thermal/`'s or
`mechanics/`'s public headers except through `mechanics/LocalLaw.h`, which mentions no
MGIS type. `core/` gains exactly one piece: **`core::cell`
(`core/CellSupport.{h,cxx}`)** — the physics-free driver plumbing (real/complex
embedding, the applied-mean mode injection, the global mean / product mean / min-max
reductions, the unit-load validation), extracted from the M4 driver by user direction
(2026-10-16) rather than duplicated into M5 — the Anderson precedent one level up: a
piece that proved shared moves into `core/`. The extraction is under a **bit-identity
contract**: `thermal/` is closed and pinned, so the refactor replaced ThermalCell's
inline patterns with helper calls and every m4 gold sample had to reproduce to the
printed digit (the pre-refactor baseline was captured and diffed).

**D1 amendment (2026-10-17, by user direction): the `homogenization/` umbrella.** Both
cell-solver modules are one method family — `thermal/` and `mechanics/` contain nothing
but the steady cell problems, and the `thermal/` name becomes genuinely ambiguous the
moment the phase-field thermal model migrates into it (the M4 note already flagged that
migration as possible) or M6 couples `lambda(phi)`. By user direction the two modules
move under **`homogenization/`** with the physics subfolders kept —
`include/alouette/homogenization/{thermal,mechanics}/`, the namespaces mirroring
(`alouette::homogenization::thermal`; three levels, the `core::cell` precedent) —
because a flat umbrella would collide the two `GreenOperator` classes and the two
public `GreenOperatorKind` enums, and the subfolder form needs NO class or enum renames
through the closed M4 surface and NO Python-binding API change. `materials/` stays a
top-level sibling (named by role, like `core/`; its property path serves frontends, not
only the cells). **Sequencing: the move is a DEDICATED MECHANICAL COMMIT at the next
boundary** — after the in-flight gate swarm lands green, whose files write against the
current paths and are re-included by the move — so the full suite re-run plus the m4
gold diff PROVE the no-behavior-change claim (the same bit-identity-baseline discipline
as the `core::cell` extraction). The plan's §5 tree is amended in that commit (the
record-not-reinterpret rule; the M4-D1 precedent).

**D2 — the default operator is HEX1** (the `W`/forward-backward scheme, the exact
continuation of the gated M4 scalar operator); the **Continuum** operator is the
negative control behind a switch (M4's `Classical`, the plan's "classical
Moulinec–Suquet", with the §3c `q_i = pi` convention); the **Centred** and **Rotated**
schemes and **TETRA2** are recorded as deferred kinds — a kind is a symbol table, not a
code path. The plan's "Willot HEX1 rotated staggered" is read as D1's note records:
HEX1 = the staggered `W` scheme; "rotated" = the deferred `G^R`, never the default.

**D3 — the interface sampling is the paper's voxel-centered structure** (§3b v3: the
derivation is done; the M4-style face structure is REJECTED by the full-laminate
principle it itself introduced). Pointwise `C(x) : eps(x)` at voxel centres; no faces,
no free entries, no halos. Pinned by `m5.laminate_exact` on EVERY component including
the coupling loads, with the harmonic-face variant as the teeth (it passes the
series/parallel scalars and fails the coupling at O(1/N)), and cross-checked by the
anti-plane reduction gate (the origin-node scalar identity, §3a).

**D4 — `C0` = per-component midpoint of the voxel extremes** (§3d), Willot's measured
direct-scheme optimum, overridable; for a `LocalLaw`-driven cell it is an explicit
constructor argument (no voxel moduli to read); the accelerated `sqrt` rule recorded.

**D5 — no dealiasing** (inherited from M4 D5, same reason: the fixed point is the
discrete problem's definition).

**D6 — one wave-number bookkeeping: physical units throughout.** M4's D6 was amended
after the anisotropic-grid monitor bug (the pixel-unit residual is not a divergence);
M5 inherits the amendment, not the original.

**D7 — `core::Anderson` is inherited** (M4 D7); M5 re-does no accelerator work.

**D8 — the driver owns its FFT backend; the cell problem is not a `Model`; `time/` and
`fft/` are untouched** (M4 D8).

**D9 — `mechanics/LocalLaw.h`: the seam.** The built-in isotropic law implements it
directly (the fast path every linear gate uses); `materials::MgisLaw` implements it
over **one** MGIS manager (all voxels, 1:1, per-voxel properties — §3g-ii). The
interface is *bulk over the per-component `Field`s* (whole local slab in, whole local
slab out) because both implementations are vectorized over voxels — per-point virtual
calls would be a cost with no benefit. The MGIS **adapter owns its point-major staging
buffers internally** and repacks at its own boundary (the measured permutation of
§3g-vi) — so the cell is layout-agnostic and the borrow contract's pointer-identity
proof is adapter-local (`mgis.adapter_contract`). The tangent joins the interface with
the Newton driver (D13, phase two): v1's seam is `stress()` only, and the MGIS
`IntegrationType` maps to it (`INTEGRATION_NO_TANGENT_OPERATOR` on the plain path).

**D10 — the CMake option: `ALOUETTE_WITH_MGIS` (default OFF).** When OFF: no
`materials/` sources, no MGIS headers, no behaviours, no MGIS-dependent ctest entries —
the base build needs neither TFEL nor MGIS. **Why OFF deviates from the
`ALOUETTE_BUILD_PYTHON` default-ON precedent, recorded so a consistency-fixer does not
flip it**: pybind11 is a header-only-ish dependency already in every environment,
while TFEL is this project's heaviest single build (11m33s here) and is not needed by
any non-MGIS feature. When ON: `find_package(MFrontGenericInterface CONFIG REQUIRED)`
with the **measured discovery recipe** — the package config lives at
`<view>/share/mgis/cmake/` (NOT `lib/cmake/`), the view's directory is `mgis` while the
package name is `MFrontGenericInterface`, so CMake's name-directory convention misses
it and the wiring must pass the directory explicitly (`MFrontGenericInterface_DIR` or
`share/mgis/cmake` on the prefix path; both measured working) — the exported target is
**`mgis::MFrontGenericInterface`**; the config's own `find_dependency(TFELMath/TFELMFrontDatabase)`
resolve from the view's `share/tfel/cmake/` (measured). Then `materials/` compiles into
`alouette_core`, `ALOUETTE_HAVE_MGIS=1` is an INTERFACE define so frontends can refuse
their MGIS flags politely, the `behaviours/` build-time compilation via `mfront` is
registered (hard error if `mfront` is absent), and the MGIS-dependent tests are
registered. With ON but MGIS-paths unused per invocation, every pinned number is
byte-identical (the MGIS paths are opt-in at the frontends). **The exit gate includes
the full suite green with `ALOUETTE_WITH_MGIS=ON`** (the M8 precedent: OFF *and* ON) —
`run-ctest` defaults OFF, so otherwise the ON path would ship completely unexercised.

**D11 — behaviours are checked-in `.mfront` sources, compiled at build time.**
`behaviours/{elasticity,norton,j2,thermal_conductivity}.mfront`, mfront-globbed like
`free_energies/`, output under `build/behaviours/`; adding a behaviour is adding a
file. **Runtime discovery is pinned** (a known first-run failure mode): the tests load
the built library by an absolute path (CTest passes the build-tree path) and the
example documents `LD_LIBRARY_PATH`/`BUILD_RPATH`; each test sets its
`WORKING_DIRECTORY` explicitly rather than relying on ctest's default.

**D12 — the thermal consumption is a precompute, and the thermal cell does not change.**
`ThermalCell` already accepts `lambda_voxels`; the MGIS path produces that field:
`materials::evaluate_property(library, property, args_per_voxel) -> Field<double>`
driving the material-property function pointer with an **`OutOfBoundsPolicy::STRICT`
and the returned `OutputStatus` checked on every call** (a silently extrapolating
`T0`-varying law is exactly the class of silent-wrong the house refuses). v1 evaluates
at caller-given arguments (per-phase constants and/or a temperature field), which
covers (i) the two-phase table case — where the gate requires **exact** agreement with
the direct path — and (ii) the within-phase-varying case (a temperature-dependent law
on a non-uniform `T0` field) the direct path cannot express as cleanly. The
**nonlinear** `lambda(theta)` outer iteration is recorded as a follow-up (§9) because
it needs the mechanics Newton machinery; it is not smuggled into M4's closed surface.
The M4 note's §11 amendment points here rather than restating the design.

**D13 — nonlinear drivers, phase two.** The quasi-static path: pseudo-time steps; per
step, the fixed point re-integrates the local law **always from `s0`** (§3g-v); the
tangent `K` enters the **Newton iteration on the fixed-point equation**

```
F(eps) = eps − E_bar + G' * ( sigma(eps) − C0 : eps )        (the scheme's own residual)
J(eps) = I + G' * ( K(eps) − C0 )                            (K from MGIS, §3g-iv)
```

and `m5.newton_quadratic` measures the Newton residual's slope on the **homogeneous
problem — which is the right fixture**: there `G' * (anything with nonzero mean)` is
trivial, the Jacobian solve is exact, and quadratic convergence is cleanly observable
from a noisy start (an earlier draft's "local Newton" framing had no Newton to
observe at all). The full Newton–Krylov composite driver is **not** v1: the nonlinear
composite gates run on laminate fixtures where the fixed point suffices and the
in-test 1D reference is available (§6).

**D13 sign record (measured 2026-10-17, at the driver's landing).** In the code the
operator's symbol is `S = -Gamma_hat`: `apply_operator` carries the minus INSIDE (it
returns the strain correction `-Gamma:tau`; the driver's fixed point is
`eps = E - Gamma:tau`), so the per-mode Newton system assembles as
`(I - S (K - C0)) delta_hat = -F_hat` — algebraically the `J` above with `G' = -S`.
The sign is structural, not stylistic: the flipped form is SINGULAR at 31/32 modes on
the standard fixture (measured; the one "solvable" mode is k = 0, where the symbol
vanishes anyway). Recorded here and in the MechanicsCell.cxx header so nobody
"corrects" it.

**D13 v1 implementability record (measured 2026-10-17).** The v1 Newton's homogeneous
scope is a TANGENT-CONSTANCY requirement, and it bites exactly where §3b predicted: a
genuinely strain-dependent consistent tangent (the TRUE MGIS Norton/J2 tangent at a
spatially non-uniform iterate) spreads over the slab — measured 0.79 on the scratch
analogue against the 1e-12 floor — and the driver refuses it, correctly: a
spatially-varying `K` makes `J` a field product, the convolution limit again, the v2
composite Newton–Krylov driver's territory (§9). `m5.newton_quadratic` therefore runs
a TEST-LOCAL nonlinear law with the analytic tangent frozen at the reference state
(a spatially-constant `K` with a genuinely nonlinear stress): the noisy start still
exercises the per-mode spectral machinery, and the multi-step residual slope measures
the driver's quadratic convergence — measured 2.36 and 1.94 from amplitude-0.3 noise
(against the >= 1.9 criterion), with the linear one-step exactness at 1.5e-16 beside
it. The MGIS Norton/J2 stay gated through the paths they can carry: the plain fixed
point (`m5.nonlinear_laminate`) and the closed-form uniaxial law-level path
(`m5.j2_uniaxial`).

**D14 — frontends.** Example 12 grows `--conductivity <lib>:<property>` for the
thermal path; the M5 example (the design's "the example", §4 — a new
`13_mechanics_cell`, the seven-step skeleton) carries `--mgis <lib>:<behaviour>` for
the elastic path. (The earlier draft's "Example 12 grows `--mgis` for the elastic
path" conflated the two: example 12 is the thermal cell and has no elastic path —
amended here for precision, 2026-10-17.) Both flags are refused with a clear
message under `ALOUETTE_WITH_MGIS=OFF`, printing the same characteristics summary and
the same physics tables. CLI and Python binding are *not* in M5's exit gate (the M4
D10 pattern); they follow once green.

**The class sketch** (house style: backend-free interfaces, RAII, `const`):

```
// mechanics/LocalLaw.h -- no MGIS type in sight; bulk over the per-component Fields
namespace alouette::mechanics {
class LocalLaw {
 public:
  virtual ~LocalLaw() = default;
  // 6 per-voxel strain components in, 6 stress components out, the TFEL order,
  // the CALLER's buffers. The tangent joins with the Newton driver (D13).
  virtual void stress(const std::vector<Field<double>>& strain,
                      std::vector<Field<double>>& sigma) = 0;
};
}  // namespace alouette::mechanics

// mechanics/MechanicsCell.h
namespace alouette::mechanics {
enum class GreenOperatorKind { WillotHEX1, Continuum };  // default WillotHEX1
class MechanicsCell {
 public:
  MechanicsCell(const SpectralGrid&, MPI_Comm,
                const Field<double>& lambda_voxels, const Field<double>& mu_voxels,
                GreenOperatorKind kind = GreenOperatorKind::WillotHEX1,
                double lambda_ref = kAutoMidpoint, double mu_ref = kAutoMidpoint);
  MechanicsCell(const SpectralGrid&, MPI_Comm, LocalLaw& law,
                double lambda_ref, double mu_ref);       // C0 explicit (D4)
  void set_applied_strain(const std::array<double, 6>& E);   // TFEL component order
  bool solve(int max_iterations, double eta_tolerance);
  // mean_stress(ij) of the last-solved load IS the C*_{ij,(kl)} column: sweep the
  // loads to fill the matrix (the m4 effective(i,j) semantics, documented).
  double mean_stress(int component) const;
  int iterations() const;  double residual() const;
  Field<double>& strain(int component);   // non-const: the noisy-iterate discipline
};
}  // namespace alouette::mechanics
```

## 6. Validation strategy (the gates, pre-registered)

Everything runs 2D first, 3D repeats the analytic ones; every gate prints computed and
reference; every margin is pre-registered then pinned after the first measured run
(the M4 §8 discipline). The MGIS-dependent entries exist only under
`ALOUETTE_WITH_MGIS=ON`; the results JSON records them as "not configured" otherwise.
Multi-rank entries carry `LABELS mpi` (the AGENTS.md label contract).

| gate | fixture | reference | criterion |
|---|---|---|---|
| `m5.antiplane_reduction` | 2D medium whose only stiffness is the anti-plane shear, `C_1313 = C_2323 = 2 mu` in the symmetric storage (stated, so the fixture is unambiguous) — an anisotropic C, so the fixture rides the LAW path with a test-local law (the built-in path is isotropic v1) | the analytic laminate anchors (the §3a origin-node reduction reproduces them exactly; M4's scalar path does too — the recorded §3b difference is not claimed at disk level) | the tensor path lands on the analytic values to the solve tolerance from the same noisy start — the symbol-table continuation proof; the block's `1/2` bookkeeping (§3a) is asserted, never "corrected" |
| `m5.laminate_exact` | voxel-aligned 2- and 5-layer laminates, contrasts 10/100/1e4, the series/parallel load sets **and the coupling loads** (`E = (0, E22, 0)` and relatives) | the full 6×6 continuum laminate stiffness computed in-test from the 1D reduced system (§3b) | GOLD on EVERY component — the §3b v3 theorem says zero interface corrections, so the pinning should land near roundoff, and the pin RECORDS where it landed (an index/sign error in the operator assembly cannot hide here) |
| `m5.laminate_teeth` | the harmonic-FACE variant compiled in (the M4-style bond sampling — the rejected structure), FOUR legs: the nu=0.25 blind boundary, the nu=0.25 deviations, the proportional-nu still-blind leg, the MIXED-nu leg (nu=0.25 vs 0.3) | must PASS the series/parallel scalars; `C*_{2222}`/`C*_{3322}` deviate on every leg, `C*_{1122}` deviates ONLY on the mixed-nu leg (the equal-nu blindness, section 3(b)) | the D3 negative control, biting on exactly the component that forced the structure choice — with its own blindness condition derived and gated |
| `m5.eshelby` | single cylinder (2D) / sphere (3D), `phi <= 2%`, contrast 10 | §3e dilute formula, dimension-dispatched | GOLD relative to the dilute estimate; tolerance pinned after measurement; two resolutions print the measured order |
| `m5.checkerboard` | the DISK at `f2 ~ 20%` (`r ~ 16` voxels — the v2 needs the exactly-uniform interior; the square's singular corner is the physical contamination the v1 died of), the contrast the highest at which BOTH direct schemes stagnate (the scan {10, 30, 100, 300, 1000}; the stagnation contract `<= 1e-15` over a 100-iteration continuation), the load the paper's own eq. (42) pure in-plane shear | the v2 index: the inclusion-INTERIOR uniformity deviation `X_c = \|\|eps_c − <eps_c>_mask\|\|_2 / \|\|E_c\|\|`, the mask = the inclusion voxels whose Chebyshev-2 ball lies fully in the phase (every strain stencil plus one bond of margin) — ZERO physical content BY CONSTRUCTION (the exact interior is the uniform `A:E`; sec 3(i); the paper's inside-the-inclusion artifact made quantitative) | the ratio `X_continuum / X_hex1 >= 3` pre-registered, pinned by the first measurement at the pinned contrast; the stagnation contract for BOTH solves (the Continuum's stopping is stagnation, NEVER the discrete eta — its eta-floor ~ 4.6e-2 recorded as a gate output, the moderate-contrast discrete-equilibrium violation); HEX1's absolute bound re-pinned from the measurement (the v1's 0.5 does not carry — a different quantity); the v1 attempt kept in the test header as the refuted pre-registration with its evidence |
| `m5.hs_bounds` | sphere/random two-phase, contrasts 10/100/1e4 x both phases stiffer **including one opposite-sign contrast pair (`lambda` up, `mu` down)** | §3f 3D and 2D bounds | strict inside, all loads; the evaluator carries the collapse and dilute-consistency asserts (§3f) |
| `m5.contrast_1e4` | the disk, contrasts 100 / 1e4 / 1e5 / 1e6 (the saturation probe) | finite iteration counts at high contrast — Willot's finite-at-infinity claim | the m4 SCALAR statistic (`<= 3`) was REFUTED by the tensor's measurement (4.1288 — the two-constant in-plane conditioning does not follow the scalar proxy) and RE-PINNED at 4.5, with the saturation CO-GATED in the same run: r1=4.13 (100→1e4), r2=1.29 (1e4→1e5), r3=1.04 (1e5→1e6) — the count essentially flat by 1e6, the increments collapsing toward ~1300; the refuted pre-registration kept verbatim in the gate's record |
| `m5.classical_negative_control` | sphere, contrast 1e4, `GreenOperatorKind::Continuum` | Willot 2015 §5-6: ringing + slow/diverging | must FAIL to reach the tolerance in budget, **with the §3c `q_i = pi` convention declared in the code**; its contrast-100 count recorded |
| `m5.symmetry` | sphere, contrast 100 | §2 self-adjointness | the major bound `|C*ij,kl − C*kl,ij| <= C eta_final C_scale` (`C` pinned after measurement, the m4.symmetry form) **and the minor asserts** `C*ij,kl = C*ji,kl = C*ij,lk` |
| `m5.mean_strain` | any | §2 | `< eps > = E` to roundoff, `G'(0) = 0` asserted |
| `m5.monitor_equilibrium` | the disk/sphere fixture with phases at `nu != 0.25` (so `lambda0 != mu0` — the `nu = 0.25` convention is BLIND to the eq. (24) transposition class) | the monitor's own floor (the `m4.anisotropic_monitor` precedent) | `eta_final` below the pre-registered floor (pin after measurement) — the gate for the two measured error classes (the shear-column factor 2: residual 0.43; the eq. (24) transposition: 8.3e-2) which `m5.laminate_exact` PROVABLY cannot referee: both candidate assemblies coincide identically on the laminate's 1D spectral support |
| `m5.rank_invariance_{1,2,4}` | sphere, plain scheme, fixed iteration count | the M2/M8 pattern | fields bit-identical; `C*` to 1e-12 (the documented `MPI_Allreduce` caveat) |
| `m5.three_d` | 3D laminate + 3D sphere 64³ | 2D analogues + §3e/f in 3D | same criteria; at least one `np = 2` run puts the interface ON the slab boundary (the decomposition edge case — v3: the tensor path has no halos, so the teeth are the k = 0-owner and global-offset discipline, not a stencil exchange) |
| `mgis.adapter_contract` | the checked-in behaviours | §3g-iii | load/integrate/update on the **single 1:1 manager**; **pointer-identity borrow proof** on gradients/forces/tangent; the measured conventions pinned as identity tests (`Temperature` required; `sigma_xy = 2 mu eps_xy`; `K` 6×6 with `K[21] = 2 mu`; strides 6/6/36); PlaneStrain mapping (4-component order `(xx, yy, zz, xy)`, `eps_zz = 0`) and that **MGIS PlaneStrain cannot express the anti-plane loads** — a permanent hypothesis limitation, recorded (§9); `update` direction verified; the `STRICT` out-of-bounds policy and per-call status check; the refusals (missing library/behaviour, unsupported hypothesis) named |
| `m5.mgis_elastic` | the two-phase sphere, `Elasticity.mfront` through `MgisLaw` | the built-in path | `C*` agrees to the solve tolerance — the plan's "MFront elastic reproduces the linear result" |
| `m5.mgis_conductivity` | (thermal, the M4 material) the laminate fixture + a `T0`-dependent law | the direct `lambda` field | the table case is **exact** (roundoff) against the direct path and lands on the `m4.laminate_2d` anchors; the `T0`-varying case matches a directly computed field; an out-of-bounds argument refuses through the policy |
| `m5.nonlinear_laminate` | Norton two-layer laminate, series load — **with the v1 MEASURED LIMIT (2026-10-17): the StandardElastoViscoPlasticity brick's `A`/`n` are process-global PARAMETERS, not material properties (`behaviour().mps` is empty, measured), so PER-PHASE creep constants are not expressible through the single 1:1 manager; the fixture is the two-layer GEOMETRY with a shared `A` (the f-weighted series formula collapses to the homogeneous form), and the two-phase series rate joins the v2 list (a properties-based Norton, or the mixed-behaviour managers, sec 9)** | the **transient** is an in-test ODE integration of the 1D system (stated, not "analytic"); the reference is the late-time rate balance of the held-strain relaxation (the only realizable history — `set_applied_strain` is unit-load-only, v1) — with the brick's first-step half-amplitude artifact worked around by an elastic pre-load + commit (source-derived; the measured effect on the trajectory 4.5e-2 -> 1.5e-3) | rate and transient within pinned tolerances (measured: worst trajectory 1.5e-3 vs 5e-3, end rate balance 1.4e-3 vs 5e-3, the RK4 sub-stepped cross-check 1.5e-14); MFEM-MGIS/literature recorded as untested (sec 9) |
| `m5.newton_quadratic` | homogeneous Norton/J2, noisy start | D13's `F(eps)`, `J(eps) = I + G'(K − C0)` | Newton residual slope >= 1.9 over the last iterations, pinned |
| `m5.j2_uniaxial` | homogeneous J2, monotone path | the closed-form uniaxial elasto-plastic curve | stress to a pinned tolerance, printed |

`scripts/report_m5.sh` writes `build/m5_results.json` (the M3/M4 pattern), with every
unrun item recorded `untested` and its reason: TETRA2, the centred and rotated schemes,
PFHub BM4 (deferred to M6 — a *coupled* PF–mechanics benchmark, §9), the MGIS
nonlinear composite driver beyond D13, mixed-behaviour per-phase managers (the v2
compaction), MFEM-MGIS/µSpectre/Cast3M cross-codes, GPU, >=1024 ranks, anisotropic
phases, the nonlinear thermal coupling.

## 7. Decisions taken

- **D1** — `mechanics/` for the tensor solver; new `materials/` for the shared MGIS
  interface, **recorded as an amendment of the plan §5 tree** (which lists
  `mgis_adapter` under `mechanics/`); `core/` untouched.
- **D2** — HEX1 default (the M4 operator's exact tensor continuation); the **Continuum**
  operator as the control with its own declared Nyquist convention; Centred, Rotated
  and TETRA2 deferred; the plan's "rotated staggered" read as recorded in §1/D2.
- **D3** — interface rules: harmonic `mu` / `lambda + 2 mu` derived; the free `lambda`
  cross-coupling entries stated and fixed by full-laminate exactness (precedent check
  first); anti-plane reduction as the M4-continuity proof; coupling-load and
  arithmetic-variant teeth.
- **D4** — reference `C0` by per-component midpoint of voxel extremes; explicit
  argument for `LocalLaw` cells; Willot's measured optimum; stability re-measured, not
  inherited (§3d).
- **D5** — no dealiasing.
- **D6** — one bookkeeping, physical units (the M4 D6 amendment, inherited).
- **D7** — `core::Anderson` inherited.
- **D8** — own FFT backend; not a `Model`.
- **D9** — `LocalLaw` is the seam; one 1:1 manager; caller-owned point-major staging
  buffers; `want_tangent` selects the MGIS integration type.
- **D10** — `ALOUETTE_WITH_MGIS`, default OFF with the reason recorded; ON means
  REQUIRED-in-CMake with the measured discovery recipe, interface define, behaviours
  compiled, gates registered; the exit gate includes **the full suite green with ON**;
  OFF changes nothing.
- **D11** — behaviours as checked-in `.mfront`, build-time mfront; runtime discovery
  and the ctest working-directory pinned.
- **D12** — thermal MGIS consumption is a property precompute with a strict
  out-of-bounds policy; `ThermalCell` unchanged; M4 note amended; the nonlinear
  thermal coupling deferred (§9).
- **D13** — nonlinear via the per-step fixed point + Newton on the scheme's own
  residual with the MGIS tangent; the composite Newton–Krylov deferred.
- **D14** — example frontends only in the exit gate; CLI/Python after green.

## 8. Risks and open items

- **Every margin above is pre-registered, not measured.** The first measured run pins
  each where it is defined. A gate whose tolerance ends up below its residual floor is
  redesigned, not loosened (the M4 §8 lesson).
- **The interface-sampling risk is RESOLVED** (§3b v3), and the symbol-assembly
  risk was resolved BY THE VERIFICATION ITSELF (2026-10-17): the oracle's independent
  re-derivation caught the shear-column factor 2 and the paper's transposed eq. (24)
  BEFORE any code ran (§3a records both, with the numbers). The lesson that came with
  them: `m5.laminate_exact` bites the factor 2 (the shear loads land ~17% off in a
  two-phase example) but PROVABLY cannot referee the eq. (24) index placement — both
  candidate assemblies coincide identically on the laminate's 1D spectral support —
  which is exactly why the `m5.monitor_equilibrium` gate exists (§6): eta IS the
  discrete-equilibrium residual, the quantity every error class found here violates
  at a measurable scale.
- **`TETRA2` cannot be implemented from memory.** Recorded, not guessed: its operator
  must be pinned from its source (Finel's proposition, via the AMITEX literature) as a
  separate design act.
- **The cross-code story**: the plan says "agree with µSpectre/Cast3M"; neither is
  installable here, MFEM-MGIS likewise. What replaces them, each defensible on its own:
  exact laminates (full 6×6), Eshelby dilute, HS bounds with the dilute-consistency
  assert, and the analytic Norton laminate. The plan's named codes are recorded
  `untested` with this reason — never claimed. **PFHub BM4** is deferred to M6 with the
  same honesty (§9).
- **The continuum control's divergence at 1e4 is expected and is a pass**, but only
  with the §3c convention declared; the control's *convergence* counts at lower
  contrast are recorded, not gated.
- **The checkerboard index is now a pre-registered formula and a ratio criterion**
  (§6); its absolute bound is pinned from the first measurement, and if the ratio's
  measured headroom is thin the fixture is redesigned, not the index.
- **2D is generalized plane strain**, and its HS bounds are the plane-strain forms; the
  gate uses the grid's actual dimensionality (the dimension trap). The anti-plane
  components are part of the solver's 2D set (§2) — and **not** expressible through
  MGIS's PlaneStrain hypothesis, which is why the MGIS gates run 3D or use the
  built-in law for 2D mechanics (§9).
- **MGIS behaviours at build time** add `mfront` to the codegen-style build-time tools;
  under `ALOUETTE_WITH_MGIS=OFF` the base build keeps the old toolchain exactly.
- **The measured conventions are fresh** (the smoke test, §3g-iii): the `Temperature`
  requirement, the true-component shear, the `2 mu` tangent entry. The adapter gate
  re-measures all three in CI as identity tests — a wrong guess here would be silently
  absorbed by every linear gate (C* would still be symmetric and plausible), which is
  exactly why the dedicated gate exists.
- **Disk/time**: the masters are installed (tfel@master 11m33s to build once; the
  behaviour libraries are seconds); the 64³ gates are sized to this box (the M4 sizing
  note).

## 9. What M5 explicitly does not do

No finite strain (small-strain behaviours only; "stretch" in the plan's M5 line is
recorded as uninterpreted here rather than guessed at). No damage, no fracture (repo
scope). No composite voxels and no `C(phi)` coupling (M6). **No PFHub BM4**: the plan
names it as M5's regression, but it is a *coupled* phase-field/mechanics benchmark —
the M6 bridge's territory, by the plan's own architecture — so it is recorded
`untested` with that reason in `build/m5_results.json` rather than silently dropped.
No anisotropic phases **in the built-in path** (the `LocalLaw` seam is C-agnostic —
the anti-plane gate rides it with a test-local law); no general `C(x)` container
beyond the documented extension path. No mixed-behaviour per-phase managers (the v2 compaction; v1 is one 1:1 manager,
§3g-ii). **No per-phase creep constants in the Norton brick fixture**: the
StandardElastoViscoPlasticity brick exports `A`/`n` as process-global parameters
(`behaviour().mps` empty, measured 2026-10-17), so `m5.nonlinear_laminate` runs the
two-layer geometry with a shared `A` — the two-phase series rate needs a
properties-based Norton behaviour or the v2 mixed-behaviour managers (the sec 6 row
records it). **No MGIS `PlaneStrain` anti-plane coupling**: the hypothesis carries the
4-component set `(xx, yy, zz, xy)` and cannot express the `13`/`23` loads — the 2D
mechanics gates therefore run the built-in law, and the MGIS mechanics gates run 3D (a
permanent limitation of the interface, not a deferral). No GPU and no >=1024-rank
claims. No Python binding or CLI in the exit gate. No centred/rotated/TETRA2 schemes.
No nonlinear thermal coupling (the `lambda(theta)` outer iteration needs the D13
Newton machinery and is recorded, not smuggled). The integrator, the FFT layer, the
codegen and `core/` are untouched.

## 10. Executed outcome

**The stages.** The implementation landed in four verified commits: (1) the skeleton —
the tensor Green operator (HEX1 the default, the Continuum kind the gated negative
control with its declared Nyquist convention), the `MechanicsCell` driver, the
`LocalLaw` seam, the built-in isotropic law, and the `core::cell` extraction (the
shared driver plumbing, proven bit-identical by the 221-line m4 gold diff); (2) the
reference math (the oracle-pinned builders, their embedded self-checks at
2791+98 checks) and the sixteen base gates; (3) the `homogenization/` umbrella move
(by user direction, the physics subfolders kept — 135/135 after the move); (4) the
MGIS stage — `materials/` (the adapter over one 1:1 manager + the property
evaluator), `behaviours/` (four checked-in `.mfront` sources compiled at build
time), the `ALOUETTE_WITH_MGIS` option (default OFF), the six MGIS gates and the
example frontends.

**The verification state.** The full suite is **135/135 under OFF** (the default;
the MGIS entries do not exist there — OFF means NOTHING, D10) and **141/141 under
ON** (`build-mgis/`, the six MGIS gates included). Doxygen is warning-clean in both
trees. `scripts/report_m5.sh` writes `m5_results.json` in the M3 pattern: the OFF
report records 16 pass + 6 `not_configured` + the untested surface, the ON report
22 pass. Every tolerance is pinned from measurement with its margin, and every
refuted pre-registration is kept verbatim in the gates' records.

**The measured headline numbers** (every gate prints computed AND reference):
`laminate_exact` every component of the 6x6 closed form from noisy starts, worst
structural rel 5.04e-15 at contrast 10 and 6.2e-10 at 1e4; `laminate_teeth` four
legs with `C*_{1122}` deviating only on the mixed-nu leg (the equal-nu blindness
condition derived and gated); `antiplane_reduction` the tensor `C_1313/2` equal to
M4's scalar `lambda*_{11}` to 3e-12 — two codes, one number;
`monitor_equilibrium` the eta floor 9.83e-11 pinned at nu != 0.25;
`rank_invariance_{1,2,4}` the fields BIT-IDENTICAL across np, `C*` to 3e-15;
`eshelby` the dilute reference at two resolutions (the observed order 0.676
printed); `checkerboard` the v2 criterion MET at the pinned chi=1000 — the ratios
9.41/9.41/9.50 against the pre-registered R=3, with the Continuum's eta-floor
rising 0.158 -> 1.566 across the scan (the moderate-contrast discrete-equilibrium
violation, the free datum the negative control cannot provide); `hs_bounds` the
envelopes at four contrasts including the opposite-sign pair, with the in-plane
anisotropy findings recorded; `contrast_1e4` the scalar statistic refuted (4.1288)
and re-pinned at 4.5 with the saturation CO-GATED (r = 4.13 -> 1.29 -> 1.04, the
count essentially flat by 1e6); `classical_negative_control` the Continuum kind
DIVERGING at 1e4 (eta 139.7 within the budget), stalling at c100, and NOT rescued
by AA — stronger than the m4 scalar control; `symmetry` the major |dC| 5.03e-12,
the minor residue exactly 0; `mean_strain` 2.78e-15; `three_d` (+`_2`) the 64^3
laminate all-36-components exact (1.07e-12), the sphere strictly inside the 3D
bounds, and the np=2 z-laminate edge case (the interface ON the slab boundary) at
5.6e-13. The MGIS side: the adapter contract's identity pins (the pointer-identity
borrow proof, the strides 6/6/36, `sigma_xy = 2 mu eps_xy`, `K[21] = 2 mu`, the
update direction executably verified, the K lazy allocation, the PlaneStrain
4-component world with the anti-plane refusal); `mgis_elastic` the built-in and
MFront paths agreeing at 4.7e-14 worst structural rel with IDENTICAL iteration
counts per load; `mgis_conductivity` the property path bit-exact onto the direct
field and the m4 laminate anchors (series 0.72727... at 3.06e-12); the nonlinear
family: the J2 closed-form curve at 1e-13, the Newton slope 1.9406 against the
pre-registered 1.90 (with the linear one-step exactness 1.5e-16 and the three
refusals), and the Norton laminate trajectory against the in-test ODE at 1.5e-3
(the elastic pre-load working around the brick's first-step half-amplitude).

**The review catches** (the honest record; the oracle's review of 2026-10-16
applied R1–R13 before implementation — these are the catches DURING it):

1. **Two oracle reference slips**, both caught by the builders' probes: the printed
   laminate anchor 2.0639 (the exact value 64/31 — the formulas right, the printed
   value wrong) and the 2D reaction column (wrong by exactly
   `f(mu_i - mu_m)(A_m - A_k)`, masked at `lam == mu` by the fixture coincidence
   the oracle itself warned about). Both fixed with the guards extended — the
   anchor asserted, the mutual assembly-vs-closed-form assert covering the
   reaction row (the mutation tests prove both directions).
2. **The monitor's equilibrium rows looped `i < d_`**, omitting the x3 force row —
   exactly where the anti-plane equilibrium lives — so the anti-plane loads
   converged vacuously after one iteration. Caught by `m5.antiplane_reduction`
   (the operator proven correct by forcing the count); fixed; the gate is the
   regression cover.
3. **The teeth blindness condition**: the `C*_{1122}` leg is blind whenever the
   phases share a Poisson ratio (the orchestrator's `lam != mu` premise refuted by
   measurement at 4.88e-16; the fixer's algebra plus the mixed-nu leg closed the
   row).
4. **The checkerboard v1 refuted** (the ratio INVERTED: the index measured the
   physical jump; the paper states the oscillations SURVIVE local averaging — the
   v1's S operator is exactly that averaging) -> the oracle's paper-backed
   diagnosis -> the v2 inclusion-interior uniformity deviation (zero physical
   content by construction) -> the criterion MET at 9.4.
5. **The contrast statistic refuted** (the m4 SCALAR `<= 3` proxy) -> the
   saturation probe -> the re-pin at 4.5 with the saturation co-gated.
6. **The in-plane anisotropy findings** (9–21 % extraction spreads; the anti-plane
   at 1e-13, its exact scalar parent) — the staircase boundary's O(1/N)
   orientation-dependent response, recorded, not hidden.
7. **The D13 sign record and the v1 implementability record** (both in D13): the
   operator's symbol carries the minus INSIDE (the flipped form singular at 31/32
   modes, measured); a strain-dependent consistent tangent at a non-uniform
   iterate spreads (0.79 against the 1e-12 floor) and is refused — so the Newton
   gate's fixture is test-local BY DESIGN, and the MGIS-tangent Newton is the v2
   composite driver's territory.
8. **The Norton brick's parameters-vs-properties limit** (measured:
   `behaviour().mps` empty) -> the nonlinear_laminate fixture's shared `A` and the
   sec 9 deferral.
9. **The adapter-side catches**: the frozen header's const-qualified integration
   helper was un-implementable (MGIS's `integrate` has no const overload — the
   declaration removed, the fact recorded); MGIS's `update()` header comment
   claims the OPPOSITE direction (`s0 <- s1` is the verified one, pinned
   executably by the A-B-A and commit tests); the K array is lazily allocated;
   the Elasticity behaviour's missing-default properties fail at the FIRST
   INTEGRATE, not at load; MGIS's PlaneStrain leaves `eps_zz` FREE (the cell pins
   it).
10. **The D14 example-wording amendment** (the thermal example grows
    `--conductivity`; the new mechanics example (13) carries `--mgis`), with the
    example evidence: the MGIS path ITERATION-FOR-ITERATION identical to the
    built-in, agreeing to 6.7e-16.

**The deviations from the pre-registered table** (all recorded in the rows
themselves): the checkerboard v1 -> v2 (item 4), the contrast re-pin (item 5), the
nonlinear_laminate's degenerate two-phase fixture (item 8), the Newton gate's
test-local law (item 7), the thermal homogenization's unchanged surface (D12: the
precompute only, M4 stays closed), and the CLI/Python deferral (D14: the exit gate
covers the example frontends; CLI and Python follow once green). The results JSON
records the untested surface honestly: TETRA2, the centred and rotated schemes,
PFHub BM4 -> M6, the composite Newton beyond D13, the mixed-behaviour managers,
the external cross-codes, GPU, the >=1024-rank gate, anisotropic phases, and the
nonlinear thermal coupling.
