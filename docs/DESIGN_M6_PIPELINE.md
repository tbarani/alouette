# M6 design note: the microstructure → effective-properties pipeline

**Status: reviewed and approved (2026-10-17). v1 was drafted from two research
fetches (the composite-voxel literature and the PFHub BM4 specification), the
oracle review returned R1–R14 and eight confirming verdicts, all catches are applied,
and the user gave the implementation green light (2026-10-17). The implementation
contract is `docs/DEVELOPMENT_PLAN.md` §M6; this note is the design authority.**

*Tommaso Barani*

---

## 0. Summary, in one paragraph

M6 closes the loop the plan's title states: a phase-field microstructure evolves, and
its **effective properties are measured over time**. The coupling is deliberately
**post-hoc** (one-directional: the phase field drives the material-property fields; no
back-reaction), the interface-crossing voxels are treated with **composite voxels**
(the literature's rank-one laminate rule, not a mixture average), and the gate is the
plan's own: an end-to-end CH spinodal → snapshots → thermal homogenization →
`lambda*(t)`, with the composite treatment measurably out-performing thresholding at
fixed resolution — with the word "measurably" pre-registered against the literature's
measured claim shape (a **constant-factor** error reduction, NOT a higher convergence
order, NOT fewer iterations; sec 3). PFHub BM4 is **out of v1's scope, recorded with
its complete specification** (appendix A): it is a *fully-coupled* elasto-chemical
benchmark (the two-way coupling: the elastic driving force in the chemical potential
plus a phase-dependent eigenstrain), a milestone-sized extension beyond the plan's
post-hoc M6, with two spec findings that must be handled whenever it is taken up.

## 1. What each reference contributes

**The composite-voxel canon** (the librarian's survey, 2026-10-17, the primary sources
fetched and the load-bearing formulas numerically cross-verified to 1.3e-13):

- **P1** Kabel, Merkert, Schneider, *CMAME* **294** (2015) 168–188, DOI
  `10.1016/j.cma.2015.06.003` — the original composite-voxel paper: "given sufficiently
  accurate volume fraction and normal data using laminate voxels significantly
  improves the computed effective properties, often decreasing the relative error by
  one or two orders of magnitude", plus the two consistency axioms (sec 3.4).
- **P2** Merkert, PhD thesis (TU Kaiserslautern, 2018), open — P1's formulas, the
  normal estimators, and the polycrystal convergence study (the laminate 10× better;
  64× fewer voxels at equal quality).
- **P3** Gélébart, Ouaki, *J. Comput. Phys.* **294** (2015) 90–95, arXiv:1412.3228 —
  the AMITEX-side origin: the "2-layer" (laminate) rule; the resolution ÷2.6–7.2 at 1 %
  tolerance; **the iteration counts are unaffected** (their fig. 3: "almost
  superimposed").
- **P5** Josien, *J. Comput. Sci.* **81** (2024) 102359 — Mérope: the generation-side
  composite voxels; the thermal case where Reuss compositing takes the error "from
  100 % to 1 %"; the scalar laminate rationale in one line ("a homogenization rule in
  a laminate where the thermal flux is assumed orthogonal to the layers").
- **P7** Kabel, Fink, Schneider, "The composite voxel technique for inelastic
  problems", *CMAME* **322** (2017) 396–418, DOI `10.1016/j.cma.2017.04.025` — the
  inelastic extension (per-phase internal variables; the traction-continuity Biot
  equation solved by Newton per voxel). Cited in §9.
- **P8** Kabel, Fink, Ospald, Schneider, "Nonlinear composite voxels and FFT-based
  homogenization", 2016, DOI `10.7712/100016.1944.5977` (open via CIMNE) — the
  nonlinear companion and the source of the unchanged-iterations quotes in §3.2:
  "For linear elastic problems composite voxels do not influence the convergence
  speed" (with the nonlinear case's counts genuinely reduced).
- **P9** Ospald, Schneider, Kabel, *CMAME* **309** (2016) 476–496, DOI
  `10.1016/j.cma.2016.06.021` — the finite-strain hyperelastic-laminate work, cited
  in §2 for the "our approach only changes the material property" statement.
- **P10** Keshav, Fritzen, Kabel, *Comput. Mech.* **71** (2023) 191–212, arXiv:2204.13624
  — ComBo: the laminate λ-form restated cleanly (their eqs. 18–19), the normal-quality
  measurements (0.7761 colinearity for the centroid normal vs 0.99998 for the
  Laplacian one).
- **P11** Lendvai, Kabel, Schneider, *Comput. Mech.* **77** (2026) 1467–1487, open —
  **the modern authoritative treatment**: the direct laminate rule (eqs. 2.15/2.19/
  2.20, sec 3.1 below), the DAN normal (fully local, provably convergent), the
  convergence measurements, and the contrast-degeneracy caveat.
- **P12** Lendvai, Schneider, "Assumed strain methods in micromechanics, laminate
  composite voxels and level sets", *IJNME* **125** (2024) e7459, DOI
  `10.1002/nme.7459` — the assumed-strain re-interpretation cited in §2: composite
  voxels are "leaving the discrete versions of both the kinematic compatibility and
  equilibrium equations unchanged".
- **P15** Chen, Gélébart, Marano, Marrow, "FFT phase-field model combined with
  cohesive composite voxels for fracture of composite materials with interfaces",
  *Comput. Mech.* **68** (2021), DOI `10.1007/s00466-021-02041-1` — the 3-layer
  interface-fracture composite solved by Newton–Raphson per voxel. Cited in §9.
- **P16** Jabs, Zhou, Penter, Ihlenfeldt, Schneider, "Microstructure modeling and
  computational micromechanics of glued metallic hollow-sphere composites", *Arch.
  Appl. Mech.* **96** (2026) 141, DOI `10.1007/s00419-026-03139-9` — the strongest
  thresholding-fails measurement cited in §3.2: plain voxels "still show an error of
  greater than 5 % for the resolution 512³" where composites pass 1 % at 128³.
- **P17** Gehrig, Schneider, *IJNME* **127** (2026) e70342 — the state-of-the-art
  summary: laminate best at finite contrast, Voigt for voids, Reuss for rigid
  inclusions; and the sentence the gate design leans on: "the solution fields of the
  composite voxels still converge with the same rate as those of voxel FEM".
- **P18** Backus, *J. Geophys. Res.* **67** (1962) 4427–4440 — the aligned-laminate
  closed forms (the validation anchors for the rule's implementation).

**BM4's specification** (appendix A): the PFHub notebook
(`benchmarks/benchmark4.ipynb`, revision 1 "Elastic Precipitate", commit
`e8ecca6...`), the paper (Jokisaari et al., *Comput. Mater. Sci.* **149** (2018)
336–347, DOI `10.1016/j.commatsci.2018.03.015`, arXiv:1910.14111), and the portal's
submission data (the 10–30 % spread).

**The house's own precedents**: M4's D2 (the harmonic face rule *derived* from the
laminate's series composition — the composite voxel is the same analysis one level
down, inside the voxel); M4's D9 (the one-ghost-slice setup-time halo — the scoped
precedent for any real-space normal estimator); M5's `LocalLaw` seam (C-agnostic —
the anisotropic composite law rides it exactly as the anti-plane gate's test-local law
already does); the `ThermalPhaseField` model's `h(phi)` property interpolation
(Moelans' quintic — the house's own property-mapping precedent); the snapshot series
(`io/Output.h`) and the voxel input (`io/voxel.h`, the pre-M5 feature).

## 2. The problem, and what "post-hoc" pins

The plan's M6 line: *"Post-hoc coupling: `lambda(phi)`/`C(phi)` from the phase field →
homogenized properties. Composite voxels for interface-crossing cells (removes
spurious interface resistance; may need a scoped halo). Gate: end-to-end CH spinodal
→ snapshots → thermal homogenization → effective conductivity vs time; composite
voxels measurably improve convergence vs thresholding."*

**Post-hoc pins three things**, and they are what keep M6 a pipeline and not a coupled
solver:

1. The phase-field evolution is UNCHANGED — the M1 CH/AC machinery runs as-is; the
   free energies, the integrators and the FFT layer are untouched. The material
   properties are a POST-PROCESSING of the evolved field, per snapshot.
2. The coupling is ONE-DIRECTIONAL: the property field never feeds back into the
   evolution. The elastic back-reaction (the BM4 class) is out of scope (appendix A
   records the full spec for whenever it is taken up).
3. The cell solvers are UNCHANGED as solvers: the composite voxel is — the literature
   is unanimous (P3, P9, P12) — *"only a material property" modification: "leaving the
   discrete versions of both the kinematic compatibility and equilibrium equations
   unchanged"*. No Green-operator change, no discretization change, no halo inside any
   iteration. Everything M6 adds lives in the property-field CONSTRUCTION and in the
   driver that sequences the two existing solvers.

The pipeline, end to end:

```
the CH spinodal run (the M1 model, the M1 integrator)
  → at each snapshot interval:
      the phi field (the solver's own local slab)
      → the composite precompute (sec 5.2): per interface voxel, the fraction f and
        the normal n → the per-voxel property (the scalar rules / the laminate tensor)
      → the ThermalCell (M4) / the MechanicsCell (M5) solve on the composite field
      → lambda*(t) / C*(t) recorded
  → the effective-property-vs-time series
```

## 3. The decisive facts

### 3.1 The rule: the rank-one laminate, and the exact closed form

For a voxel crossed by a planar interface between phases 1 and 2 with volume fractions
`phi_1, phi_2` and unit normal `n`, the laminate effective stiffness is defined by
traction continuity and Hadamard compatibility (P11, eqs. 2.15–2.20, verbatim in the
librarian's report): the strains are

```
eps_1 = <eps> + phi_2 (a ⊗^s n),      eps_2 = <eps> − phi_1 (a ⊗^s n),
```

with `a ⊗^s n := (a⊗n + n⊗a)/2` the symmetric product, and the jump vector `a` solves
the 3×3 system

```
(phi_2 D(C_1) + phi_1 D(C_2)) · a = ([C_2 − C_1] : <eps>) n,
      where  D(C)_ik := C_ijkl n_j n_l ,
```

so the effective stress is

```
<sigma> = (phi_1 C_1 + phi_2 C_2) : <eps> + phi_1 phi_2 (C_1 − C_2) : (a ⊗^s n).
```

This is **anisotropic** (transversely isotropic about `n`) — *neither the arithmetic
nor the harmonic mean*, which survive only in the decoupled modi (P18's Backus forms:
harmonic in `lam+2mu` and in `mu` across the interface, arithmetic in `mu` along it,
the coupled combinations for the rest). For the SCALAR (thermal) problem the
degeneration is exact and worth writing out because it is the M6 thermal gate's
reference:

```
lam*(n) = [<1/lam>]^-1 (n⊗n) + <lam> (I − n⊗n)
        = harmonic across the interface, arithmetic along it.
```

The independent cross-check path is the λ-regularised implicit form (P10's eqs. 18–19,
after Milton §9.5): `(P + lam (C^lam − lam I)^-1)^-1 = <(P + lam (C − lam I)^-1)^-1>`
with `P_ijkl = ½(N_i δ_jk N_l + N_i δ_jl N_k + N_j δ_ik N_l + N_j δ_il N_k) − N_iN_jN_kN_l`.
**The minus sign in the last term is load-bearing**: the librarian's numerical check
has the `+NNNN` variant disagreeing by ~53 stiffness units where the correct form
agrees with the direct rule to 1.3e-13 — a transcription trap the implementation must
gate against (the two paths cross-checked in the reference builder, the M5
`m5_fixtures` precedent).

### 3.2 The measured claim shape — and the gate wording it forces

The literature is consistent and quantitative on what compositing buys:

- P1: "often decreasing the relative error by **one or two orders of magnitude**"
  (conditional: "given sufficiently accurate volume fraction and normal data");
- P2: the laminate 10× better than plain at equal resolution; "reduce the number of
  voxels by a factor of 64" at equal quality (polycrystal);
- P11: ~1 % error at 64³ where plain needs 128³–256³ (tilted laminate); "to match the
  accuracy of the None approach at 256³ voxels, only 59³ voxels are required";
- P16: plain voxels "still show an error of greater than 5 % for the resolution 512³"
  where composites pass 1 % at 128³;
- P5 (thermal, the high-contrast coating): the Reuss composite "from 100 % to 1 %".

And equally consistent on what it does **not** buy:

- **Not a higher convergence order** (P17: "the solution fields of the composite
  voxels still converge with the same rate as those of voxel FEM");
- **Not fewer solver iterations** (P3's fig. 3, P8: "For linear elastic problems
  composite voxels do not influence the convergence speed").

So the plan's gate wording — "composite voxels measurably improve convergence vs
thresholding" — is pre-registered here in its measured meaning: **at fixed resolution
the composite's effective property is measurably more accurate than the threshold's
(a pre-registered factor), equivalently the composite reaches the threshold's
accuracy at a fractional voxel count**; and the iteration counts are recorded to
show they are UNCHANGED (the negative expectation, pre-registered — a gate that
silently expected fewer iterations would fail for a reason the literature already
documents).

### 3.3 The halo answer: none needed — and the phase field is the clean case

The plan's "may need a scoped halo" is answered by the literature's own ranking of
the four neighbor-access patterns (the librarian's §7): the accurate normals are
**fully local** — P11's DAN method "does not require information from neighboring
voxels" — and the biased ones (the centroid-to-centroid normal, P1/P2's C2C) are
exactly the rules to avoid ("consistently converges to an incorrect result", P11).

M6's input is cleaner than any case in that literature: **the phase field is a smooth
level-set-like representation**. The interface voxel's volume fraction IS `phi` (the
conserved field, no sub-voxel sampling needed), and the interface normal is

```
n = grad(phi) / |grad(phi)|
```

— computable per voxel with the SPECTRAL gradient (one FFT pair on the snapshot
field: exact, periodic by construction, **no ghost slice at all**; AGENTS.md's "no
ghost layers for spectral operators" stands unbroken). The one-ghost-slice real-space
alternative (the M4 face-precompute precedent) is recorded as the fallback if the
snapshot precompute ever moves off the spectral path, and the naive
centroid-to-centroid rule is RECORDED AS EXCLUDED (the literature's measured
systematic bias).

For the pre-existing VOXEL-IMAGE input (the binary label path, the pre-M5 feature),
the sub-voxel machinery (the DAN/Mirtich regression on the label image) is out of
v1's scope and recorded in §9: the M6 composite rides the PHASE-FIELD input.

### 3.4 The consistency axioms (the design targets) — and the regime they live in

P1's admissible-mixing-rule axioms (via P2, def. 4.1): the mixed stiffness must be
(a) **bounded and elliptic with the same constants** as the constituents — so the
Lippmann–Schwinger iteration bound survives compositing, and the solver behaviour is
unchanged (consistent with the measured unchanged iteration counts), and (b)
**pointwise consistent** under refinement (the mixed property → the true property as
the voxel shrinks). Both hold for the laminate rule (it is exact for the planar
interface at ANY resolution — P2's theorem 4.3: the voxelized laminate problem with
laminate composite voxels reproduces the exact effective stiffness at any
resolution). Both FAIL in the degenerate limits (sec 3.5).

**The regime caveat (R8, the oracle review): these theorems — and the
"same convergence rate / unchanged iterations" claims — are VOXEL-CENTERED
results.** P2's theorem and P17's rate statement are proven and measured in
voxel-centered schemes (the property sampled at voxel centres); M4's thermal cell
is a face/bond network, a different discretisation — and a tensor voxel has **no
expression in that structure** (the flux through a face depends on all gradient
components while the staggered network carries only the along-axis difference; M5
§3b's "there are no face rules in the tensor scheme" is the converse witness). The
v1 scalar gates therefore validate the rules through the face network **by
measurement** (`m6.scalar_maps`, `m6.composite_vs_threshold`), never by appeal to
the theorems; the elastic side (M5's scheme) IS the voxel-centered regime — M5 §3b's
own laminate exactness theorem is the composite-friendly property, which is exactly
why D4 rides the `LocalLaw` seam. This paragraph exists so a future reader does not
misapply "exact at any resolution" to the thermal path.

### 3.5 The contrast degeneracy — the rule selection must be recorded, not default

P11 and P16 both measure that at extreme contrasts (a phase → void, or → rigid) the
laminate DEGENERATES and compositing can be WORSE than plain voxels; the literature's
rule selection: **Voigt composites for voids, Reuss for rigid inclusions, laminate
for finite contrast** (P17's summary). M6's gate fixtures are finite-contrast (the
spinodal pair), so the laminate is the rule; the degeneracy is recorded here so the
operator never "fixes" a void-containing case by silently switching rules — the
selection is an explicit, named choice.

### 3.6 BM4's two spec findings (recorded for whenever the coupled problem opens)

(i) BM4's displacement BCs are **traction-free on a finite domain, not periodic** —
an FFT/Lippmann–Schwinger solver necessarily runs the periodic variant (the domains
were sized for field decay, which bounds the deviation, but it is a recorded spec
deviation, the M3-audit pattern). (ii) The benchmark's public reference data spreads
**10–30 %** in the integral energies (the paper's Tables 4–5 are the only
self-consistent reference) — any future agreement gate is spread-conscious by
construction. The full specification (the equations, the 10th-order polynomial
coefficients, the eight variants, the quintic `h`, the `L_0` bifurcation analysis,
the elastic driving force's derivation and its error-proneness) is appendix A.

## 4. Gap analysis: what the code has, what it lacks

**Present and reused as-is**: the M1 CH/AC machinery (the spinodal model exists as a
free-energy JSON); the snapshot series (`OutputSeries`, the per-interval `write`);
the M4 `ThermalCell` (takes `lambda_voxels`) and the M5 `MechanicsCell` (takes
`(lam, mu)` voxel fields, or any `LocalLaw`); the spectral gradient machinery (the
exact per-component transforms); the `m4`/`m5` gate families and their fixture
discipline; the voxel-input path (the label-image alternative input, out of v1's
composite scope).

**Lacking, and M6's to add**:

1. **The composite precompute**: the per-interface-voxel `(f, n)` and the resulting
   property field(s) — a new, spectral-gradient-based, snapshot-time pass. Nothing
   like it exists (the M4 face precompute is the nearest cousin and is NOT reused: it
   is a solver-internal bond construction, not a property-field construction).
2. **The scalar composite rules** (the threshold / the h-interpolation / the Reuss /
   the laminate-scalar degenerate) as a selectable, named mapping `phi → lambda(x)`.
3. **The laminate tensor** for the elastic side — as a `LocalLaw` (the M5 seam was
   built for exactly this; the anti-plane gate's test-local law proved the path). The
   built-in `(lam, mu)`-field constructor does NOT express an anisotropic voxel.
4. **The anisotropic thermal input question**: the exact scalar composite
   (sec 3.1's `lam*(n)`) is a TENSOR; the `ThermalCell` API takes a scalar `lambda(x)`.
   The isotropic scalar rules (Reuss/Voigt/h-interpolation) need NO API change and
   already carry the measured benefit (P5's 100 %→1 %); the tensor input is the exact
   general rule and is the recorded v2 (sec 5.5) — because a tensor voxel has **no
   expression in M4's face/bond network at all** (sec 3.4's regime caveat, R8): the
   anisotropic thermal input is not a "character shift of the current fixed point"
   but a **voxel-centered thermal variant** — a new scheme with its own gates, and
   that new scheme is not smuggled into M4's closed surface.
5. **The pipeline driver**: the sequencing (the evolution → the precompute → the cell
   solves → the series) — an in-process handoff (sec 5.6).
6. **The MGIS property path for `lambda(phi)`** (the optional extension, D12's shape:
   the per-voxel property evaluation at the phi-derived argument) — recorded in §9
   as the optional M6 extension, the D10 pattern (OFF means nothing changes).

## 5. Proposed design

**D1 — module placement.** The composite rule is shared by both cell families (the
scalar degenerate for thermal, the full tensor for the elastic `LocalLaw`), so it
cannot live in `homogenization/thermal` or `homogenization/mechanics`. It goes in a
new **`homogenization/composite/`** subfolder (inside the umbrella, a sibling of the
two solvers: it is homogenization *input* preparation, which is what the umbrella
names), with `alouette::homogenization::composite` as its namespace. It depends on
`core` only (the Fields, the spectral gradient helper) — never on the solvers; the
solvers consume its output as plain property fields / a `LocalLaw`. `materials/`
(the MGIS adapter) stays a top-level sibling and is NOT involved in v1.

**D2 — the composite precompute (`homogenization/composite/PhaseFieldMap.{h,cxx}`).**
The one-pass construction, per snapshot. **The fraction/band convention (R1, the
oracle review's first catch): parameterized by the coexistence pair, never by the
raw field.** The models this milestone gates do NOT have wells at 0 and 1
(`free_energies/spinodal_ch.json` is `(phi^2 − 1)^2/4` — wells at ±1;
`free_energies/pfhub_bm1.json` is `5(c−0.3)^2(0.7−c)^2` — wells at 0.3/0.7), and a
`[0,1]` reading would produce a smooth, self-consistent, plausible-looking WRONG
composite on exactly those models (the M3-kernel failure class AGENTS.md records).
The `phases` constructor argument therefore carries the coexistence compositions
`(c1, c2)` per phase pair, and:

```
band   = { x :  c1 < phi(x) < c2 }        (strictly; the pure-phase voxels are
                                           everything else, and need NO normal)
f_2(x) = (phi(x) − c1) / (c2 − c1)        (the lever rule; exact for the symmetric
                                           double well where the wells ARE the
                                           binodal compositions — stated as the
                                           assumption; the (0,1) pair is the
                                           special case)
n(x)   = grad(phi) / |grad(phi)|          (the SPECTRAL gradient: exact for the
                                           field as given, periodic by
                                           construction, NO halo; in 2D (Nz = 1)
                                           the z-component vanishes identically
                                           — the house FFT fact — so
                                           n = (nx, ny, 0) exactly)
```

The sub-floor band voxel (R7, one rule stated once): a band voxel whose
`|grad(phi)|` falls below the pinned floor is a **loud, counted fallback** to the
nearest-well phase's property (nearest well = `phi` vs `(c1+c2)/2`), the count
reported per snapshot in the results JSON; a dedicated teeth fixture plants one and
pins the fallback; `m6.normal_spectral` measures the real count on the spinodal
snapshots (expected ~0 — the teeth exist so it stays measurable). The REFUSALS stay
for construction bugs only: `f` outside `[0,1]` after the lever rule, `|n| != 1`
above the floor, `c1 >= c2` — never a silent clamp (house rule). D2 and D4 share
this one rule; the earlier draft's D2/D4 inconsistency (a silent fallback vs a
refusal for the same case) is superseded.

The pass is collective-free beyond the transforms it borrows (the SPMD pattern: each
rank computes its own slab's composite from its own `phi` — the spectral gradient
needs the field's transform, which is the standard collective the FFT layer already
is). The gradient helper borrows an FFT backend (D1's dependency line: `core` +
`fft`, R14a). **The monitor semantics, ruled at the implementation (2026-10-18): the
band count INCLUDES the sub-floor fallback voxels** (they are interface voxels whose
fraction was replaced — the `fb(t)` correlate counts them; the separate fallback count
is the tripwire), **and the fallback's tie at the exact midpoint resolves to phase 1**
(the lower well) — a stated decision, pinned by the planted-crest fixture at both
wells.

**D3 — the scalar rules (the thermal side), a named enum, all four in the gate.**

```
enum class ScalarMap {
  Threshold,        // phi > 0.5 ? lam_2 : lam_1        (the plan's baseline)
  HInterpolation,   // lam = h(phi) lam_2 + (1-h(phi)) lam_1
                    //   (the phase-field standard; the house's OWN ThermalPhaseField
                    //    precedent uses exactly this Moelans quintic for alpha(phi))
  ReussMixture,     // 1 / (phi/lam_2 + (1-phi)/lam_1)
  VoigtMixture,     // phi lam_2 + (1-phi) lam_1
};
```

The laminate-scalar (the anisotropic `lam*(n)`) is NOT in the scalar enum — it is the
tensor input, D5. The enum exists so the gate can run all four and the ranking is
measured, not asserted; the h-interpolation is included because it is the naive
phase-field default and the gate must show where it actually lands (the literature
predicts: above threshold, below the normal-aware rules — it is the Voigt-like
mixture with the smoothstep weights).

**D4 — the laminate tensor (`homogenization/composite/LaminateLaw.{h,cxx}`).** The
elastic side, as a `LocalLaw` (the M5 seam): constructed with the two phases'
isotropic constants and the per-voxel `(f, n)` from D2, it evaluates the closed form
of sec 3.1 per voxel (the 3×3 solve for `a`; precomputed per voxel per step in the
linear-elastic case — the tensor depends only on `(f, n)`, so the constructor
assembles `C*(x)` once and `stress()` is a pointwise contraction, the `IsotropicLaw`
cost class). The degeneracy guards: `f` outside `[0,1]` clamped loudly (a named
refusal, never a silent clamp), `|n|` below the floor in an interface voxel refused
(the band definition and the normal must agree), and the phase pair's contrast class
recorded at construction (the void/rigid degeneracy of sec 3.5 — the class is
reported, and the rule selection is the CALLER's named choice).

**D5 — the thermal tensor input is v2, recorded — and it is a NEW SCHEME, not a
tweak.** The exact scalar composite is the tensor `lam*(n)`; `ThermalCell` takes a
scalar field. The sharpened reason (R8): a tensor voxel has **no expression in M4's
face/bond network at all** (the flux through a face depends on all gradient
components while the staggered structure carries only the along-axis difference;
M5 §3b's "there are no face rules in the tensor scheme" is the converse witness) —
so the anisotropic thermal input is not a "character shift of the current fixed
point" but a **voxel-centered thermal variant** (M5's regime), a new scheme with its
own gates. v1 ships the scalar rules (which carry the measured thermal benefit,
P5's 100 %→1 %) and RECORDS the voxel-centered thermal variant as the v2 follow-up,
stated as what it is. The v1 gate's thermal comparisons are therefore honest about
being scalar-rule comparisons validated by measurement; the elastic side DOES get
the exact laminate (D4) because the M5 seam is already the voxel-centered regime
the theorems live in.

**D6 — the pipeline driver.** In-process, no disk round-trip for the gate: the CH
solver and the cell solvers live in the same run; at each snapshot interval the
driver takes the solver's `phi` field (the local slab), runs the D2 precompute,
solves the cell, and appends to the series. The slab-alignment check is well-defined
and the repo already contains its mechanism (R14b): the cell's backend factory is
DETERMINISTIC for fixed (extents, comm) (`choose_proc_grid` + `split_world`), a probe
of the same kind returns the decomposition the cell will build, and the cell's
constructor already compares the input field's local extents with its own box and
throws on drift — the pattern example 12 (lines 135–142) documents as "a CHECKED
convention, not an assumed one". D6's assertion is therefore: the solver's exposed
local offsets (`StabilizedSemiImplicit::local_x0()/y0()/z0()`) compared against the
PROBE's box offsets — **offsets, not just extents** (the constructor's check covers
extents only) — with the probe factory hoisted from the example to a shared helper.
The gather/scatter alternative (routing through the global field) is REJECTED: it is
cheaper in design effort but strictly worse in cost and complexity (global buffers,
extra collectives per snapshot, a second layout convention to keep honest).

**The per-snapshot cell reconstruction (R14c, stated so it is a decision, not a
surprise): `ThermalCell` takes `lambda_voxels` at construction and has no
field-update path, so the driver REBUILDS the cell (the backend, the face
precompute, the setup halo) every snapshot.** That is the v1 form — correct,
wasteful, the cost measured and recorded in the gate's own walls; a
`set_lambda`-style update API is the recorded optimization, and taking it would be
an M4/M5 surface addition — a recorded decision for a later round, not smuggled in
here.

The disk round-trip is the DOCUMENTED alternative for the example (the user-facing
workflow: run → snapshots → a homogenization pass over the frames) and is what the
example demonstrates; the GATE uses the in-process form (the deterministic,
in-memory path — no I/O in the gate's measured path). **The round-trip rides the
CHECKPOINT, not the `.vti` frames (amended at the implementation, 2026-10-18)**:
the repo WRITES `.vti` (the 17-digit ParaView output) but has no `.vti` READER —
the R14e assumption of a `.vti` round-trip was wrong, and an in-test reader of our
own format is exactly the fragile thing the house refuses. The validated read path
is the solver's own HDF5 checkpoint (`save_checkpoint`/`load_checkpoint`,
np-portable, the m2 gates' own cross-rank discipline): the two-run workflow is run
→ the checkpoint at the snapshot steps → the homogenization pass loads each
checkpoint and maps its `phi`. The two forms' agreement is pinned bit-exact
through this path. The example is `examples/14_effective_properties` (the
seven-step skeleton; the README shows both workflows).

**D7 — the eigenstrain-free scope.** No eigenstrain, no applied-load generalization:
the cells run their existing unit-load sweeps. (BM4's needs are inventoried in
appendix A precisely so the future extension knows its API surface: the eigenstrain
input and the elastic driving force.)

**D8 — the `lambda*(t)` series and the results record.** The driver writes
`build/m6_results.json` in the M3/M5 pattern (`scripts/report_m6.sh`), with the
per-snapshot `lambda*` / `C*` columns, the map's rule label, and the honest
`untested` records (§9).

## 6. Validation strategy (the gates, pre-registered)

Everything 2D first (the spinodal is 2D in the gate); every gate prints computed AND
reference; every margin pre-registered then pinned after the first measured run (the
M4 §8 discipline). The composite-rule implementations carry their OWN reference
builders with embedded self-checks (the `m5_fixtures` precedent), before any solver
gate uses them.

| gate | fixture | reference | criterion |
|---|---|---|---|
| `m6.laminate_rule` | the rule builder itself: isotropic phase pairs, fractions swept, normals swept **in-plane AND out-of-plane** (e.g. `n = (1,1,1)/√3` and a near-axis case — the algebra is dimension-generic, and a 2D-only normal sweep can pass with an indexing bug only a 3D normal exercises, R12) | the two independent forms (sec 3.1's direct rule vs P10's λ-form, the MINUS sign) cross-checked; the aligned case vs P18's Backus closed forms; the scalar degeneration vs the harmonic/arithmetic identities; identical phases → the identity | GOLD to roundoff on every component (the two forms' 1e-13-class agreement is the librarian's own measured cross-check, re-derived in-repo); the `+NNNN` sign trap as a REFUSING test (the wrong form is caught); the degeneracy guards' refusals; the out-of-plane components checked |
| `m6.scalar_maps` | TWO legs (R10): (a) the SHARP voxel-aligned laminate — the M4 D2 anchor, where the band is empty and all four maps degenerate to the same field; (b) the smooth-ramp **PERIODIC TILTED LAMINATE** (a rational-tilt stack, periodic-box-consistent — a single tilted plane is not), the band resolved at 2–3 resolutions | leg (b) via the exact 1D reduction through the composite band (the periodic quadrature, spectrally accurate, in the reference builder): through a band with fraction profile `f(x)`, the Reuss map's series response `1/<f/lam_2 + (1-f)/lam_1>` is **exactly** the sharp laminate's normal response; the Voigt map's tangential response is exactly the arithmetic; the h-interpolation is biased in BOTH directions (the quintic re-weights the fraction); the threshold is biased everywhere (the staircase) — **the order prior is DERIVED for this fixture and carried in the builder**, load-direction dependence stated | leg (a): all four maps exact (the degenerate field); leg (b): each map's series/parallel values GOLD against the 1D reduction at every resolution; the derived order (threshold worst, the mixtures direction-exact, h-interp between) confirmed on the fixture and only MEASURED (never pre-asserted) on the spinodal |
| `m6.pipeline_endtoend` | the plan's gate: the CH spinodal (the M1 model, the PFHub BM1(a)-class parameters), 2D, snapshots at a fixed interval, the thermal homogenization per snapshot | `lambda*(t)` per map, with (d) the **t=0 analytic anchor**: `lambda*(0) = map(c0)` + O(noise²) — the cheap gross-error catch; and the per-map envelopes (R2 — the two-phase HS bounds at the lever fractions do NOT bound the graded mapped field, and a naive check fails its own first run): (a) the threshold map — the two-phase HS bounds at the **thresholded voxel-count fractions** (the m4 rasterised-fraction discipline, `tests/test_m4_hs_bounds_2d.cxx`'s own form); (b) the mixture maps — the monotonicity bracket `[HS−(f1+fb, f2), HS+(f1, f2+fb)]` with `(f1, f2, fb)` measured per snapshot on the mapped field (`fb` = the band-voxel fraction); (c) the **lever fraction recorded as the invariant** (the per-snapshot roundoff check — the CH conserves it); (e) the **plateau** (R3's mechanism: the finite-time morphology relaxing toward the self-similar coarsening state, plus the band/interface-density decay relaxing the map-dependent bias toward the common two-phase value — the interface width is a CONSTANT model parameter, it does not grow; what grows is the domain scale, what decays is the interface density); the window condition stated (the run stops before finite-size domination, the chosen length quoted against it) | every snapshot's fractions + envelope margins printed; the plateau's existence measured (the late-time drift pinned after the first run; the cross-resolution agreement of the plateau value is the scale-invariance check); the free correlate pre-registered: `lambda*(t) − lambda_plateau` tracks the measured `fb(t)` for the mixture maps; the snapshot interval's adequacy checked (an interval halving must not change the series beyond the discretisation level, the pre-register-then-pin); the in-process vs disk-round-trip forms agree **bit-exactly** (the CHECKPOINT form — D6's amendment: the repo has no `.vti` reader; the solver's HDF5 path is the validated read route) |
| `m6.composite_vs_threshold` | THE plan claim: the same spinodal snapshots, the thermal homogenization under (i) the threshold map vs (ii) the composite map — **the MEASURED-BEST scalar rule, selected from `m6.scalar_maps`' pinned result (or all four — cheap); NO rule named in advance** (R4 — the row must not pre-empt the measurement it cites), at 2–3 resolutions | the exact-reference leg FIRST (R5): the `m6.scalar_maps` periodic tilted laminate carries the ABSOLUTE accuracy ladder (error vs the exact 1D reduction — no anchor); the spinodal ladder corroborates with the Richardson anchor at the finest resolution, scoped to **RATIO claims only** (the anchor bias largely cancels between the two maps measured against the same anchor; never an absolute-accuracy claim), with the anchor's own error bounded out of the factor (measure where `err_threshold >>` the anchor's discretisation error, or extrapolate the two finest) and the epoch pre-registered (the early/deterministic snapshots — the late coarsening is CHAOTIC, the 2N microstructure is not a refinement of the N one: the trajectory hazard, the house's benchmarks agreement policy) | the composite's error factor vs the threshold's, with a pre-registered MINIMUM factor of **2×** (the floor of "measurably" — the plan pre-registers numbers when it means them; pinned after the first measurement, the pinning recorded); the iteration counts **recorded, not asserted** on the thermal face network (R6: a change is a finding to explain — the mixture band puts voxels closer to `lam_0`, reducing the local contraction, a known mechanism — not an automatic failure; the factor criterion does not depend on the counts) |
| `m6.elastic_composite` | the elastic mirror: (i) the **tilted-laminate leg as the PRIMARY** (R11 — the composite band vs the exact closed form `laminate_stiffness.h` already gates; no self-anchor); (ii) the disk/sphere as the curved-normal ROBUSTNESS leg (the normals rotate through the band — a genuinely different exercise of the rule), with the finest-resolution anchor as corroborating evidence | (i) the exact laminate closed form (the `m5.laminate_exact` anchor); (ii) the finest-resolution self-anchor, honestly labelled | (i) the composite band's `C*` error factor vs the threshold's, against the EXACT reference (the same ≥2× floor, pinned — measured: the factors 6105/24396/97560 at 64²/128²/256², the tilted laminate being the geometry where thresholding fails hardest); (ii) the robustness recorded; the iteration counts RECORDED — **the measured reality (2026-10-18): the map-vs-map comparison MOVES them** (the circle: 54–56 composite vs 46–51 threshold, ratio ≤ 1.19), because P3's fig. 3 / P8's unchanged-iteration claim compares the SAME microstructure with and without filtering while the map-vs-map comparison changes the material field itself — the gate therefore asserts the RESOLUTION STABILITY (the per-map spreads within a small cap) and the composite/threshold ratio ≤ 1.5, both pinned from the measurement (the R6 "asserted unchanged" was the design's prior; this record supersedes it); the laminate's pure-phase voxels reproduce the `m5` anchors exactly |
| `m6.normal_spectral` | the spectral-normal + convention implementation: (i) the **known-wells ramp** (R1's pin: e.g. the bm1 field — wells 0.3/0.7) asserting the analytic band is exactly the `(0.3, 0.7)` voxels and the lever rule `f_2 = (phi−0.3)/0.4` at a swept set of voxels; (ii) smooth `phi` fields (the tanh interface at tilts, the circle) | the analytic normals `n = grad(phi)/|grad(phi)|` of the same fields; the analytic band; the analytic fractions | GOLD at the spectral exactness; the 2D `nz ≡ 0` checked; the floor refusals (the vanishing-gradient voxels); the **fallback teeth**: a planted sub-floor band voxel takes the loud nearest-well fallback and is COUNTED (R7), and the real spinodal snapshots' fallback count measured (expected ~0 — the teeth exist so it stays measurable) |

The results JSON records `untested` with reasons: the thermal tensor input (D5's v2),
the sub-voxel image compositing (§9), BM4 (appendix A), the nonlinear composites
(P7/P8/P15), the MGIS property path for `lambda(phi)` (§9).

## 7. Decisions taken (the D-list, for the review)

- **D1** — `homogenization/composite/` (inside the umbrella; depends on core only).
- **D2** — the precompute: the fraction by the LEVER RULE over the coexistence pair
  `(c1, c2)` (R1 — the raw `[0,1]` reading is wrong for the gate's own models, whose
  wells are ±1 and 0.3/0.7), the normal from the spectral gradient (NO halo; the
  one-ghost fallback recorded; the centroid normal EXCLUDED, the literature's
  measured bias; the sub-floor band voxel's fallback loud and counted, R7).
- **D3** — the scalar rules as a named enum, all four in the gate (the ranking
  MEASURED on the spinodal; DERIVED on the controlled fixture only, R10).
- **D4** — the laminate tensor as a `LocalLaw` (the M5 seam), precomputed per voxel
  per step.
- **D5** — the thermal tensor input is v2 (the VOXEL-CENTERED THERMAL VARIANT — a
  new scheme with no expression in M4's face network, not a tweak; recorded, not
  smuggled).
- **D6** — in-process pipeline for the gate; the disk round-trip for the example.
- **D7** — no eigenstrain, no applied-load generalization (BM4's inventory in the
  appendix).
- **D8** — the results JSON in the M3/M5 pattern.

## 8. Risks and open items

- **The scalar-rule ranking on the spinodal morphology is not predicted by the
  literature** (the measurements are laminates/spheres/shells, not bicontinuous
  spinodals): the fixture-scoped DERIVATION (sec 6's `m6.scalar_maps` row, R10)
  carries the prior on the controlled periodic-tilted-laminate fixture only; the
  spinodal gates measure and pin, with NO rule named in advance (R4 — the plan's
  claim is composite-vs-threshold, not composite-rule-vs-composite-rule).
- **NO monotonicity expectation on `lambda*(t)` (R13, struck by the review)**: the
  series' direction is MAP-DEPENDENT — with `lam_1 = 1, lam_2 = 10` at `f = 0.5`
  (HS− = 2.385, HS+ = 4.194 in d = 2), the Voigt/h-interp maps' series *decreases*
  from `lam(c0) = 5.5` toward the plateau, the Reuss map's *increases* from 1.818,
  and the threshold map starts near a phase end-member; within a map, topology
  events can move `lambda*` either way. The defensible one-sided quantities are the
  **band fraction `fb(t)`** (statistically non-increasing under coarsening, with a
  tolerance — blips exist) and the **energy** (the M1 machinery's own gate). The
  series' checks are the per-map envelopes (R2), the fractions' invariance, the
  plateau's existence and window (R3), and the interval-halving stability.
- **The plateau's mechanism (R3, corrected)**: the interface width is a MODEL
  parameter (set by kappa), constant in physical units and in cells at fixed
  resolution — it does not grow. What grows is the domain scale; what decays is the
  interface density and the band volume fraction. The measured drift toward the
  plateau is (i) the finite-time morphology relaxing toward the self-similar
  coarsening state and (ii) the band/interface-density decay relaxing the
  map-dependent bias toward the common two-phase value; the residual plateau offset
  is the surviving discretisation bias, measured by the resolution ladder. The
  window condition: the plateau claim holds while the coarsened scale stays well
  inside the box — the run stops before finite-size domination, the chosen length
  quoted against that window.
- **The resolution anchor (R5)**: scoped to RATIO claims only (the anchor's bias
  largely cancels between the two maps measured against the same anchor); the
  absolute-accuracy ladder lives on the exact-reference fixture (the periodic
  tilted laminate, error vs truth); the anchor's own discretisation error must be
  bounded out of the factor, and the epoch is pre-registered (the early/
  deterministic snapshots — the late coarsening is CHAOTIC, the 2N microstructure
  is not a refinement of the N one, the house's benchmarks agreement policy).
- **The thermal face-network regime (R8)**: the compositing theorems and the
  unchanged-iteration claims are voxel-centered; the thermal gates validate by
  measurement, never by appeal to the theorems — and the thermal iteration counts
  are RECORDED, not asserted (R6: the mixture band legitimately reduces the local
  contraction around `lam_0`, a known, explainable mechanism).
- **The M4 surface (D5)** is the one place M6 touches a closed surface's
  interpretation — deferred as the voxel-centered thermal variant, recorded with
  the reason, and the per-snapshot cell reconstruction (R14c) stated as the v1 cost.
- **The spectral normal's exactness on a NOISY snapshot**: the spinodal's `phi` has
  the solver's spectral content; the normal is exact for the field AS GIVEN (the
  spectral gradient), which is the right object — but the band-detection floor
  (where `|grad(phi)|` is roundoff-level noise) needs the pinned floor from
  `m6.normal_spectral`'s own measurement, and the fallback count is the honest
  monitor (R7: the teeth planted, the real count measured, expected ~0).

## 9. What M6 explicitly does not do

No elastic back-reaction on the phase field (BM4's class — appendix A is the record,
and it RESOLVES M5 §9's deferral pointer explicitly: M5's note pointed BM4 at "the
M6 bridge's territory"; this note overrides that with the plan's own M6 wording —
the post-hoc pipeline — so the deferral resolves HERE, appendix A is the record,
both results JSONs carry the untested entry, and if the coupled problem is wanted it
is its own re-scoped milestone ("M6b") with its own design note, not a rider on
M6's exit gate).
No thermal tensor input in v1 (D5's record). No sub-voxel compositing for the binary
label-image input (the DAN/Mirtich machinery — the phase-field input only; the image
path keeps its existing pure-phase semantics, unchanged). No nonlinear composite
voxels (P7/P8/P15's per-voxel Newton — the plan's M6 is the steady linear pipeline).
No MGIS property path for `lambda(phi)` in v1 (the optional extension follows the D12
shape if directed; the direct rules are the core). No 3D in the gates before the 2D
family is green (the house rule; the 3D mirror is one sweep away once 2D is pinned).
No CLI/Python surface beyond the example (the M4/M5 pattern: the example is the
user-facing surface; the CLI/Python binding follows once green — and would, when it
lands, be the natural trigger to re-open `QUESTION_MGIS_DEFAULT.md`).

---

## 10. Executed outcome

**The stages.** One continuous stage (2026-10-17/18, the green light after the
reviewed v1 + R1–R14 applied): the frozen contracts first (`PhaseFieldMap.h` +
`LaminateLaw.h` — amended once, at the implementer's report: the phantom
`alouette::fft` namespace corrected to the library `alouette::FftBackend`, the
grid/communicator members added, removing a 100-line legal-but-second-class adapter
workaround), the CMake wiring (the composite glob into `alouette_core`, the six
`m6.*` ctest entries, example 14), then the implementation and reference waves in
parallel: the composite module (the spectral-normal precompute + the laminate law),
the reference builders (`tests/reference/m6_reference.h`, 38437 embedded checks,
worst 4.19e-14), the four gate binaries, and the example.

**The verification state.** The full suite is **141/141 under OFF** (the default
tree: 135 + the six M6 gates) and **147/147 under ON** (`build-mgis/`: the six MGIS
gates of M5 plus the six M6 gates — the composite is MGIS-free, both trees carry
it identically). Zero warnings under `-Wall -Wextra` in both trees; Doxygen
warning-clean. `scripts/report_m6.sh` writes `m6_results.json` for either tree:
6 pass + the untested surface with its reasons (the voxel-centered thermal
variant, the sub-voxel image compositing, BM4, the nonlinear composites, the MGIS
property path, the multi-rank mirrors).

**The measured headline numbers.** The plan's claim is MEASURED and decisively
confirmed: the composite-vs-threshold ladder on the spinodal snapshots gives the
best map a factor **13.99 at 64² and 8.50 at 128²** against the pre-registered ≥2×
floor (with the honest counter-record: the Reuss map is *worse* than thresholding at
64², factor 0.705 — the direction-dependent bias the R10 derivation predicts, the
series-dominant fixture punishing the series-biased map). The three-way `C*`
agreement (the implementation against BOTH independent reference forms) lands at
**1.5e-16** over the full 3-pair × 7-fraction × 5-normal sweep; the sign trap's
gaps measure 0.89–3.57 with the projector idempotence pinned both ways; the
elastic tilted-laminate leg measures factors **6105/24396/97560** against the exact
closed form (the geometry where thresholding fails hardest); the scalar-maps gate
confirms the derived order ON THE CELL VALUES at every resolution with the two
exact identities at 0.000% and the anisotropic face-network floor measured
(≈16×/doubling series, ≈4×/doubling parallel — explained: the harmonic face rule is
exact for the series limit); the pipeline's lever-fraction invariant holds to
**4.44e-16**, the interval-halving and the checkpoint round-trips are BIT-EXACT,
and the plateau/correlate/fb predictions land (the correlate −0.995 Reuss /
+0.799 Voigt). The normal anchors: the single-mode 3.7e-14, the independent
naive-DFT cross-check 1.9e-13 (a different transform implementation), and the
honest grid-limited analytic comparisons (the resolved-width gates; the
default-width O(1) aliasing recorded, never gated — the naive-DFT agreement proves
the disagreement is in the spectrum, not the FFT).

**The review catches (R1–R14, the oracle's review of v1 — all applied before
implementation, and the two must-fixes proved their worth):**

1. **R1 (the coexistence pair)** — the models this milestone gates have wells at
   ±1 and 0.3/0.7, so the naive `[0,1]` fraction reading would have produced
   smooth, self-consistent, plausible-looking WRONG composites on exactly the gate
   models (the M3-kernel class). The lever rule over `(c1, c2)` is pinned bitwise
   — and the gate found the one-ulp trap inside it: the literal `(phi−0.3)/0.4`
   is FALSE bitwise (the span `0.7−0.3` is one ulp below `0.4`; 1856 of 2048 band
   voxels differ) — the span form is pinned, the literal form's disagreement
   recorded.
2. **R2 (the per-map envelopes)** — the two-phase HS bounds at the lever fractions
   do NOT bound the graded mapped fields (the t=0 counterexample: the mixtures land
   outside), so the naive check would have failed its own first run on a correct
   implementation. The threshold map gets the m4 rasterised-fraction discipline;
   the mixtures the monotonicity bracket with the measured band fraction; the
   lever fraction recorded as the invariant.
3. **R3 (the plateau mechanism)** — the interface width is a model constant; what
   decays is the interface density. The gate's correlate predictions and the
   window condition follow the corrected mechanism.
4. **R4/R5/R10/R11/R12/R13** — the measured-best rule (no rule named in advance;
   the counter-record proved the point), the ≥2× floor, the anchor conditions
   with the chaotic-epoch restriction, the derived-not-hoped order, the
   exact-reference primary, the 3D normal sweep (which the reference builders'
   own cross-checks exercise), and the monotonicity strike.
5. **R6 (the iteration counts)** — resolved TWICE, both times honestly: at design
   (the thermal face network records, not asserts — a known mechanism can move
   them) and at measurement (the elastic map-vs-map comparison MOVES them too,
   54–56 vs 46–51, because P3/P8's unchanged-iteration claim compares the same
   microstructure with and without filtering, not two different maps; the gate
   asserts the resolution stability and the ≤1.5 ratio, and the row records the
   contradiction).

**The implementation-wave catches** (each reported, none hidden): the frozen-header
flaws (the phantom `alouette::fft::FftBackend` namespace and the missing
grid/comm members — the implementer's legal adapter was accepted for the wave and
then removed against the amended header with byte-identical output); the λ-form's
`P` is the rank-3 ELASTICITY projector, so the scalar degeneration cannot be
cross-checked through it and carries its own 3×3 jump solve (the elastic embedding
of a scalar pair differs in the shear slot by a measured 2.33 — pinned both
sides); the symmetric-profile trap (a symmetric 1D profile makes the threshold map
EXACT at `p = f̄ = 0.5`, hiding the staircase bias — the pinned asymmetric profile
keeps the gate honest); the Backus↔TFEL shear-index mapping (the obvious
index-preserving map is wrong — caught at 0.355 before it could bite, and the
anchors reproduce `m5ref`'s rational values at 0.0); the ladder's indexing bug
(the diagonal read inside the load loop — the first run's own factor table was
wrong until fixed; the corrected table matches the probe to all digits); the
example's lever column (the clamped per-voxel field averages to the volume
fraction, not the conserved composition lever — the compare-like-functionals
trap, caught and fixed before shipping); the scalar-maps ladder draft (the
bias-vs-sharp comparison is resolution-constant — the vacuous-ladder self-catch);
and the note's own `.vti`-round-trip assumption (R14e) was WRONG: the repo has no
`.vti` reader, so the disk workflow rides the checkpoint (D6 amended before the
gates were written).

**The deviations from the plan's text, recorded**: "measurably improve convergence"
is realised as the measured constant-factor improvement with the iteration counts
recorded (the literature's claim shape, sec 3.2); BM4 is deferred with its complete
specification in appendix A (the two-way coupling is a milestone-sized extension —
a future "M6b" with its own design note; the M5 §9 deferral pointer resolves
here); the thermal tensor input is the recorded v2 (a voxel-centered thermal
variant, a new scheme); the multi-rank mirrors are validated at the implementation
level (the precompute's global counts invariant at np=1/2/4) but no mpirun ctest
entry exists yet; and the MGIS property path for `lambda(phi)` remains the
optional extension (sec 9).

## Appendix A: the PFHub BM4 record (for whenever the coupled problem opens)

*The complete specification, per the librarian's fetch (2026-10-17), recorded so the
future work starts from facts, not from a memory of them.*

**The benchmark**: PFHub Benchmark 4, revision 1, "Elastic Precipitate" (the portal
IDs `4a.1`–`4h.1`; revision 0, "Linear Elasticity in 3D", is superseded). The spec is
the notebook `benchmarks/benchmark4.ipynb` (commit `e8ecca6...`, 2017-12-05); the
paper: Jokisaari, Voorhees, Guyer, Warren, Heinonen, *Comput. Mater. Sci.* **149**
(2018) 336–347, DOI `10.1016/j.commatsci.2018.03.015` (arXiv:1910.14111).

**The physics**: 2-D Cahn–Hilliard + quasi-static linear elasticity, re-solved each
step. The free energy: a 10th-order polynomial double well (minima of zero; the
coefficients' many digits exist to make `f' = 0` at the wells exactly) + the gradient
term + the elastic energy in the LOCAL EIGENSTRAIN form with INHOMOGENEOUS moduli:
`sigma = C(eta):(eps − eps^0(eta))`, with `C(eta)` and `eps^0(eta) = eps^T h(eta)`
both interpolated by the QUINTIC smoothstep `h(eta) = eta^3(6eta^2 − 15eta + 10)`
(C² at the wells — NOT the generic `3eta^2 − 2eta^3`). The evolution:
`d_t eta = div(M grad(mu))` with `mu = df_chem/deta + df_el/deta − kappa lap(eta)`;
the elastic term is the variational derivative AT FIXED TOTAL STRAIN,
`df_el/deta = ½ (dC/deta) eps^el eps^el − sigma (deps^0/deta)` — the modulus-variation
term must not be dropped (it vanishes only at the wells, where `h' = 0`; the public
sfepy reference carried a "fix broken elastic energy second derivative" commit for
exactly this class).

**The parameters**: `kappa = 0.29 aJ/nm`, `w = 0.1 aJ/nm³`, `M = 5`, the misfit
`eps^T_11 = eps^T_22 = 0.5 %`, the matrix stiffness `250/150/100` (GPa-class
`aJ/nm³`), the precipitate 1.1× stiffer in the heterogeneous variants. Eight
variants (a–h): the size axis (r = 20 nm in a 400 nm domain; r = 75 nm in 1500 nm),
the shape axis (circle; ellipse `a_10 = r/0.9, a_01 = 0.9r`), the modulus axis
(homogeneous; 1.1×). The matrix baseline `eta_0 = 0.0065` (small) / `0.005` (large)
is REQUIRED (else the precipitate can vanish).

**The BC finding (i)**: traction-free on the finite domain (plus point constraints
removing the rigid-body nullspace) — NOT periodic; an FFT solver runs the periodic
variant, a recorded deviation bounded by the domain sizing ("to allow long-range
elastic fields to decay").

**The out-of-plane ambiguity**: the spec gives 3-D cubic constants but never states
the 2-D reduction; the sfepy reference uses the in-plane 2×2 block only; alouette's
convention is generalized plane strain — the future design decides explicitly.

**The reference-data finding (ii)**: the paper's Tables 4–5 (MOOSE) are the only
self-consistent reference; the portal's public submissions spread 10–30 % in the
integral energies (the sfepy and FEniCS runs both differ from the paper at that
scale). Any agreement gate is spread-conscious (the BM1 policy) and anchored on
Tables 4–5. The `L_0` bifurcation analysis: the large-particle variants are
metastability-sensitive (the circular seeds stay 4-fold; the elliptical seeds reach
the 2-fold branch) — the IC fidelity is part of any reproduction.

**The API surface the coupled problem would need** (inventoried against the current
code): the eigenstrain input for `MechanicsCell` (a phase-dependent `eps^0` field —
today only unit applied loads exist); the elastic driving force in the model
interface (the `mu` term computed from the cell's stress field — a field-level input
to the codegen'd model, a `Model`-interface extension); the `h(eta)` interpolation
(the house already has the Moelans quintic in `ThermalPhaseField`); the 10th-order
polynomial as a free-energy JSON (the codegen handles it); the periodic-variant
deviation record. The two-way coupling machinery is a milestone-sized extension —
the reason it is not M6's.
