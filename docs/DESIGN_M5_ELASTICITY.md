# M5 design note: tensor elasticity homogenization + MFront/MGIS behaviours

**Status:** DRAFT v2 — the oracle review of 2026-10-16 is applied (R1–R13 of its report;
§10 records the catches at close-out). Design only, nothing implemented; the user's
green light comes after this revision.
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
through the measured M4 anchors. **The naming is recorded because it is ambiguous in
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
`A_ik = k*_j C0_ij,kl k_l` in the symmetrized combination of eq. (24). The scalar
operator falls out of the same formula as a special case, and the **anti-plane gate**
makes the continuation executable — with one bookkeeping factor that is **stated so
nobody "fixes" the operator by it**: restricting to `u_3(x_1, x_2)`, the tensor block
reads `u_3 = −(k_1 tau_13 + k_2 tau_23)/(mu0 |k|²)`, `eps_corr_i3 = (k_i/2) u_3`, i.e.

```
the anti-plane block is (1/2) G~  in the STRAIN variables,
G~_ij = k_i k_j*/(mu0 |k|^2),  and with  g_i = 2 eps_i3,  tau_i3 = (mu − mu0) g_i
```

— which is **verbatim M4's polarization**. The factor `1/2` cancels in `tau` and in
the correction; the fixed points and `lambda*` coincide to the solve tolerance, and
that (never the operator entries, and never bit-identity) is the gate's criterion.

**(b) The interface treatment: derived by laminate exactness — and the part that is
NOT determined by it, stated.** The discrete scheme evaluates `C(x) : eps(x)` where its
own symbols put the components, so the staggering decides where each product is
sampled. The three 1D reductions of a laminate with layers normal to `x1` fix:

- the **anti-plane shear** problem (`u_3(x_1)`, `sigma_13 = mu d u_3/dx_1` continuous)
  is literally M4's 1D network: the `mu` on the normal bond is the **harmonic mean**;
- the **in-plane shear** problem (`u_2(x_1)`, `sigma_12 = mu d u_2/dx_1`) fixes `mu`
  again;
- the **normal** problem (`u_1(x_1)`, `sigma_11 = (lambda + 2 mu) d u_1/dx_1`) fixes
  `lambda + 2 mu` on the normal bond. **But `harmonic(lambda + 2 mu)` is NOT
  `harmonic(lambda) + 2 harmonic(mu)`, and every pure 1D reduction has the transverse
  strains `eps_22, eps_33` identically zero** — so the `lambda` entries that multiply
  them at an `x1`-bond are **free**: they change `C*_1122` of the same laminate, and
  laminate "exactness" alone does not pick them. The note states the free entries
  explicitly instead of overclaiming a derivation.

The free entries are fixed by a stated principle: **the voxel-constant laminate must
reproduce the full continuum laminate closed form, coupling components included** —
not only the series/parallel scalars. Before the derivation is written,
**Willot & Pellegrini 2008's own staggered-storage convention is checked as precedent**
(their construction may already pin it; one hour of source reading beats inventing a
rule). The gate then has teeth on the free part: `m5.laminate_exact` includes the
**coupling loads** (`E = (0, E22, 0)` on an `x1`-laminate and its relatives) against
the in-test full 6×6 laminate stiffness, and the arithmetic variant must fail the
coupling loads too — not only the series scalar. **Measured clamp:** the anti-plane
case above is already proven end-to-end at the M4 level; the normal/shear/coupling
cases are the new work, gated before anything downstream uses them.

**(c) The Nyquist convention is part of each operator's definition.** The *Continuum*
control needs it stated and pinned: Willot's measured choice, `G(q) = (C0)^{-1}` at
`q_i = pi` for even `L` (eq. 14), with the symmetrisation (15) recorded as his
measured-inferior alternative. The `W` (HEX1) scheme needs none (symbol real at `pi`).
The deferred `C`/`R` kinds have their own set-to-zero convention (eqs. 29, 41), recorded
with them. A negative control with an undeclared convention is not a control.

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
M4 sizing note's frame, not its number).

## 4. Gap analysis: what the code has, what it lacks

**Present and reused as-is:** the c2c FFT layer and heFFTe pencil decomposition with
the global-mode-offset discipline; `Field<double>`; `SpectralGrid` with physical wave
numbers; `core::Anderson` (M4's D7 — this note does not re-decide it); the
first-halo-exchange pattern and the face-precompute scaffolding from
`thermal::GreenOperator` (setup-only halos, one layer per split axis); the gold-sample
harness; the ownership/strict-`finalize` runtime; the two-phase ctest default; the
`m4.*` gate/count conventions; the build-time-codegen pattern (the precedent for
compiling `.mfront` files at build time, exactly as `free_energies/*.json` are
code-generated).

**Missing, all new code:**

- The **tensor Green operator** (`mechanics/GreenOperator.{h,cxx}`): symbol tables for
  HEX1 / Continuum (the control), the acoustic-tensor inverse per mode, the symmetrized
  assembly, the per-kind Nyquist conventions of §3c, and the interface rules of §3b
  (with the free entries of §3b fixed by the stated principle and pinned by the
  coupling-load gate) as a per-component face/edge precompute.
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
MGIS type. `core/` is untouched.

**D2 — the default operator is HEX1** (the `W`/forward-backward scheme, the exact
continuation of the gated M4 scalar operator); the **Continuum** operator is the
negative control behind a switch (M4's `Classical`, the plan's "classical
Moulinec–Suquet", with the §3c `q_i = pi` convention); the **Centred** and **Rotated**
schemes and **TETRA2** are recorded as deferred kinds — a kind is a symbol table, not a
code path. The plan's "Willot HEX1 rotated staggered" is read as D1's note records:
HEX1 = the staggered `W` scheme; "rotated" = the deferred `G^R`, never the default.

**D3 — the interface rules are derived and gated as §3b**: harmonic `mu` and
`lambda + 2 mu` from the 1D reductions, the *free* `lambda` cross-coupling entries fixed
by the full-laminate closed form (precedent check in Willot–Pellegrini 2008 first),
pinned by `m5.laminate_exact` **including the coupling loads**, with arithmetic-variant
teeth, and structurally cross-checked by the anti-plane reduction gate — which is also
the M4-compatibility proof.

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
interface is *bulk* (whole local field in, whole local field out) because both
implementations are vectorized over voxels — per-point virtual calls would be a cost
with no benefit; a `want_tangent` flag maps to the MGIS `IntegrationType` (§3g-iv).
The staging buffers are the cell's and are handed to the law by span — the borrow
contract lives here, with the pointer-identity proof in `mgis.adapter_contract`.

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

**D14 — frontends.** Example 12 grows `--mgis <lib>:<behaviour>` for the elastic path
and `--conductivity <lib>:<property>` for the thermal one (both refused with a clear
message under `ALOUETTE_WITH_MGIS=OFF`), printing the same characteristics summary and
the same physics tables. CLI and Python binding are *not* in M5's exit gate (the M4
D10 pattern); they follow once green.

**The class sketch** (house style: backend-free interfaces, RAII, `const`):

```
// mechanics/LocalLaw.h -- no MGIS type in sight; point-major buffers, stride 6 / 36
namespace alouette::mechanics {
class LocalLaw {
 public:
  virtual ~LocalLaw() = default;
  virtual std::size_t n_points() const = 0;
  virtual void integrate(const double* strain,   // n_points * 6, point-major
                         double* stress,         // n_points * 6, the caller's buffers
                         double* tangent,        // n_points * 36, when want_tangent
                         bool want_tangent) = 0;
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
  double effective(int ij, int kl) const;                    // one column per load
  int iterations() const;  double residual() const;
  const Field<double>& strain(int component) const;
  double mean_stress(int component) const;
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
| `m5.antiplane_reduction` | 2D medium whose only stiffness is the anti-plane shear, `C_1313 = C_2323 = 2 mu` in the symmetric storage (stated, so the fixture is unambiguous) | M4's scalar `willot_kstar` path and its pinned laminate anchors | the tensor path lands on the M4 `lambda*` values to the solve tolerance from the same noisy start — the continuation proof; the block's `1/2` bookkeeping (§3a) is asserted, never "corrected" |
| `m5.laminate_exact` | voxel-aligned 2- and 5-layer laminates, contrasts 10/100/1e4, the series/parallel load sets **and the coupling loads** (`E = (0, E22, 0)` and relatives) | the full 6×6 continuum laminate stiffness computed in-test from the 1D reduced system (§3b) | GOLD on every component the free entries can move — `C*_1122` included; tolerance pinned after measurement (the M4 1e-8 precedent) |
| `m5.laminate_teeth` | the same with an arithmetic face variant compiled in | must FAIL the series case **and** a coupling load | the D3 negative control on both the derived and the free part |
| `m5.eshelby` | single cylinder (2D) / sphere (3D), `phi <= 2%`, contrast 10 | §3e dilute formula, dimension-dispatched | GOLD relative to the dilute estimate; tolerance pinned after measurement; two resolutions print the measured order |
| `m5.checkerboard` | the Eshelby fixture | the index `X = ||eps − S(eps)||_2 / ||eps||_2` (per component; `S` the 2h neighbour mean) evaluated **on the interface band** (voxels with a different-phase neighbour, computed from the fixture) | `X` is pre-registered by formula *before* the run; the criterion is the **ratio** `X_continuum / X_hex1 >= R`, `R` pre-registered at >= 3 and pinned by the first measurement; HEX1's own `X` also below a pinned absolute bound; Willot 2015 §5 is the defense of the direction, the ratio is its defensible form |
| `m5.hs_bounds` | sphere/random two-phase, contrasts 10/100/1e4 x both phases stiffer **including one opposite-sign contrast pair (`lambda` up, `mu` down)** | §3f 3D and 2D bounds | strict inside, all loads; the evaluator carries the collapse and dilute-consistency asserts (§3f) |
| `m5.contrast_1e4` | sphere, contrast 1e4 | finite iteration counts at high contrast | `n(1e4) <= 3 n(100)`, pinned after measurement (the m4 statistic) |
| `m5.classical_negative_control` | sphere, contrast 1e4, `GreenOperatorKind::Continuum` | Willot 2015 §5-6: ringing + slow/diverging | must FAIL to reach the tolerance in budget, **with the §3c `q_i = pi` convention declared in the code**; its contrast-100 count recorded |
| `m5.symmetry` | sphere, contrast 100 | §2 self-adjointness | the major bound `|C*ij,kl − C*kl,ij| <= C eta_final C_scale` (`C` pinned after measurement, the m4.symmetry form) **and the minor asserts** `C*ij,kl = C*ji,kl = C*ij,lk` |
| `m5.mean_strain` | any | §2 | `< eps > = E` to roundoff, `G'(0) = 0` asserted |
| `m5.rank_invariance_{1,2,4}` | sphere, plain scheme, fixed iteration count | the M2/M8 pattern | fields bit-identical; `C*` to 1e-12 (the documented `MPI_Allreduce` caveat) |
| `m5.three_d` | 3D laminate + 3D sphere 64³ | 2D analogues + §3e/f in 3D | same criteria; at least one `np = 2` run puts the interface on the slab boundary (the halo teeth) |
| `mgis.adapter_contract` | the checked-in behaviours | §3g-iii | load/integrate/update on the **single 1:1 manager**; **pointer-identity borrow proof** on gradients/forces/tangent; the measured conventions pinned as identity tests (`Temperature` required; `sigma_xy = 2 mu eps_xy`; `K` 6×6 with `K[21] = 2 mu`; strides 6/6/36); PlaneStrain mapping (4-component order `(xx, yy, zz, xy)`, `eps_zz = 0`) and that **MGIS PlaneStrain cannot express the anti-plane loads** — a permanent hypothesis limitation, recorded (§9); `update` direction verified; the `STRICT` out-of-bounds policy and per-call status check; the refusals (missing library/behaviour, unsupported hypothesis) named |
| `m5.mgis_elastic` | the two-phase sphere, `Elasticity.mfront` through `MgisLaw` | the built-in path | `C*` agrees to the solve tolerance — the plan's "MFront elastic reproduces the linear result" |
| `m5.mgis_conductivity` | (thermal, the M4 material) the laminate fixture + a `T0`-dependent law | the direct `lambda` field | the table case is **exact** (roundoff) against the direct path and lands on the `m4.laminate_2d` anchors; the `T0`-varying case matches a directly computed field; an out-of-bounds argument refuses through the policy |
| `m5.nonlinear_laminate` | Norton two-layer laminate, series load | the **steady** series rate is analytic; the **transient** is an in-test ODE integration of the 1D two-layer system (stated, not "analytic") | rate and transient within pinned tolerances; MFEM-MGIS/literature recorded as untested (§9) |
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
- **The interface rules (§3b) are the milestone's real technical risk, and the free
  entries are its sharpest part.** The 1D reductions fix the harmonic `mu` and
  `lambda + 2 mu`; they provably do not fix the `lambda` cross-coupling sampling, which
  the coupling-load gate now bites. If Willot–Pellegrini 2008's precedent and the
  full-laminate principle disagree with the transcription, the disagreement is the
  finding — and it surfaces before anything downstream consumes the operator.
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
No anisotropic phases, no general `C(x)` container beyond the documented extension
path. No mixed-behaviour per-phase managers (the v2 compaction; v1 is one 1:1 manager,
§3g-ii). **No MGIS `PlaneStrain` anti-plane coupling**: the hypothesis carries the
4-component set `(xx, yy, zz, xy)` and cannot express the `13`/`23` loads — the 2D
mechanics gates therefore run the built-in law, and the MGIS mechanics gates run 3D (a
permanent limitation of the interface, not a deferral). No GPU and no >=1024-rank
claims. No Python binding or CLI in the exit gate. No centred/rotated/TETRA2 schemes.
No nonlinear thermal coupling (the `lambda(theta)` outer iteration needs the D13
Newton machinery and is recorded, not smuggled). The integrator, the FFT layer, the
codegen and `core/` are untouched.

## 10. Executed outcome

*(to be recorded at close-out, the M4 §10 pattern: the measured gate table, the
pinning, the review catches — the v2 revision applied R1–R13 of the oracle review of
2026-10-16, whose catches are listed here at close-out — and the deviations.)*
