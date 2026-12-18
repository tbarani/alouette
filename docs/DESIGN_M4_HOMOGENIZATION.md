# M4 design note: scalar steady thermal homogenization (the Green-operator pilot)

**Status:** implemented and checked (2026-10-15). §10 records the executed outcome: the
measured check table, the pinning, the six review catches and the measured deviations.
See §7 for the ten decisions and their consequences. D1 was revised after review: v1
proposed one `mechanics/` module; the revision keeps the reserved `thermal/` +
`mechanics/` split.
**Author:** Tommaso Barani.
**Contract:** milestone M4 and its check list (contract archived in the private pre-split tree).
**References:** Moulinec & Suquet 1994, 1998; Michel, Moulinec & Suquet 2001; Willot 2014
(the scalar discrete Green operator, the primary reference); Willot 2015 (the elasticity
companion, M5's preview); Hashin & Shtrikman 1963; AMITEX_FFTP (Gélébart et al.). See §1.

---

## 1. What each reference contributes

**Moulinec & Suquet (1994; 1998)** contribute the method itself. The periodic cell problem
for conduction,

```
div( lambda(x) grad T ) = 0 ,   T(x) = E.x + theta(x) ,   <grad theta> = 0 ,
lambda*_ij = < lambda (grad theta_j + e_j)_i > ,
```

is rewritten as a Lippmann–Schwinger fixed point over a *reference medium* `lambda⁰`: with
the polarization `P = (lambda − lambda⁰) E` (their `P = J − σ⁰E`),

```
E = E_bar − G⁰ * P ,
```

and the convolution is applied in Fourier space, one FFT pair per iteration. The 'direct'
(basic) scheme is `E^{k+1} = E_bar − G⁰ * [(λ − λ⁰) E^k]`. The reference conductivity is a
*numerical* parameter, not a physical one. The same lesson the M3b reference split taught
(`D_ref` there, `λ⁰` here; see §3).

**Michel, Moulinec & Suquet (2001)** contribute the stress test and the first documented
operator defects: with the *continuous* Green operator, high-contrast media converge
intolerably slowly and the local fields carry interface oscillations (a Gibbs-type
artifact), which motivated truncated/modified operators.

**Willot (2014)** is the primary reference for M4. It does for conduction exactly what M4
is scoped to do, and it contributes seven load-bearing things:

1. The **'discrete' Green operator** (his eq. 18):

   ```
   G̃⁰_ij(q) = k_i k_j* / (λ⁰ |k|²) ,   k_i = e^{i q_i} − 1 = 2i sin(q_i/2) e^{+i q_i/2} ,
   ```

   where `k_i` is the *forward* difference symbol and `−k_i*` the *backward* one, so
   `|k|² = Σ_i 4 sin²(q_i/2)` is the 5-point (2D) / 7-point (3D) Laplacian. The phases
   `e^{±i q_i/2}` are the half-cell stagger: the polarization along axis `j` lives at
   bond centers `x + e_j/2`, and the corrected gradient along axis `i` lives at
   `x + e_i/2`. AGENTS.md calls this operator "Willot HEX1".
2. The equivalence with a **resistor network** on the voxel grid (nodes, bonds): the
   discrete operator is the *exact* inverse of the network's Laplacian, not an
   approximation of the continuum Green function sampled on a grid, and local current
   conservation (Kirchhoff) holds at every node.
3. The **measured contrast behavior**: on the 2D disk inclusion at contrast 2·10³, the
   direct scheme needs **15 621 iterations** with the continuous operator and **46** with
   the discrete one (both with their optimal reference).
4. The central claim of the abstract: with the discrete operator **the iteration count
   stays finite as the contrast goes to infinity**, which is precisely the plan's
   "no degradation at contrast 10⁴" check, with literature backing.
5. The **stopping criteria** (his eq. 19): current conservation `η1` and compatibility
   `η2`, both evaluated *spectrally* with the same difference symbols, no real-space
   stencil pass, hence no halo exchange inside the iteration.
6. The **optimal reference** for the direct scheme (his eq. 12): `λ⁰ ≈ ½(λ1 + λ2)`,
   empirically optimal with the discrete operator as well.
7. Local-field accuracy: near the singular corners of the four-cell microstructure, the
   discrete operator at resolution 1024 beats the continuous one at 32 768 (his fig. 4).

**Willot (2015)** is the elasticity companion (the same construction for tensor problems).
M4's role as the "Green-operator pilot" is exactly to establish the construction in the
scalar case first, where every check has an analytic answer, before M5 repeats it for the
tensor case.

**Hashin & Shtrikman (1963)** contribute the bounds the second check uses. The bounds
depend on the *dimension*; §3 derives the `d = 1` and `d → ∞` limits as a self-check, and
§6 records the corresponding trap.

**AMITEX_FFTP (Gélébart et al., CEA)** is the closest industrial implementation (pencil
decomposition, FD Green operators, Anderson acceleration, MFront behaviours) and the
cross-validation target named in AGENTS.md. Reference only, **not** a dependency.

One further comparison, recorded but not checked: the 2D *continuum* checkerboard has the
exact effective conductivity `λ* = √(λ1 λ2)` (Dykne's result; see Milton's monograph). The
*voxel* checkerboard is a different object at the corner scale, so this is a sanity number
to print beside the solve, never a tolerance.

## 2. The problem and the fixed point

We solve, on the same pencil-decomposed periodic grids as the rest of the code (2D is
`Nz = 1`), the steady cell problem for a *given* voxel conductivity field `lambda(x)`:

```
div( lambda(x) (grad theta + E) ) = 0 ,   <theta> = 0 ,
```

with `E = e_j` the applied unit macroscopic gradients (2 loads in 2D, 3 in 3D) and

```
lambda*_ij = < lambda (grad theta_j + e_j)_i >  = < J_i^(j) > .
```

The flux is `J = lambda_face (E + grad theta)`, evaluated at bond centers (§3). The
extracted `lambda*` must be **symmetric**, the discrete problem is self-adjoint, and
the check for that is §6's `m4.symmetry`.

The iteration is the direct scheme in the **gradient form** (the potential `theta` is
never stored; it exists only as the inverse transform inside the operator application):

```
P^k_i    = (lambda_face,i − λ⁰) · eps^k_i                    (pointwise, per axis)
eps^{k+1}= E − G̃⁰ * P^k                                      (one FFT pair)
eps^k_i  = E_i + grad^+_i theta  ,  <eps^k> = E  by construction (k=0 mode)
```

The mean constraint holds *exactly at every iteration* because `G̃⁰(0) = 0`: the k = 0
mode of `eps` is set to the applied `E` and never touched again. That is a free check
(`|<eps> − E| = 0` to roundoff).

The reference `λ⁰` default is the **midpoint of the field's extremes**,
`λ⁰ = ½(min lambda + max lambda)`. For two phases this is Willot's eq. 12, and it has a
one-line stability proof worth recording (§3): the plain iteration's per-phase contraction
factor is `|1 − λ/λ⁰|`, and at the midpoint it is `(λmax − λmin)/(λmax + λmin) < 1` for
*any* contrast, unconditionally stable, with the rate degrading towards 1 as contrast
grows. Stability is free; *speed* is what Anderson buys (§5).

## 3. The decisive numerical facts

These are the facts the design hangs on. Each is either derived here or has a measured
literature anchor; nothing in §5 is justified by "it is customary".

**(a) The discrete operator is the exact inverse of a local scheme.** With the forward
difference `∂⁺_i` (symbol `k_i = 2i sin(q_i h/2)/h · e^{+i q_i h/2}`) and the backward
difference `∂⁻_i` (symbol `−k_i*`), the reference-medium operator inverts
`λ⁰ ∂⁻∂⁺ = −λ⁰ Σ|k_i|²`, the 5/7-point Laplacian, *exactly*: applying `G̃⁰` in Fourier
space and re-transforming reproduces the network solution with no split error. This is the
structural difference from the continuous operator `q_iq_j/(λ⁰q²)`, which inverts the
*continuum* Laplacian and therefore leaves the discrete equilibrium of a voxel medium
unresolved, the origin of the interface ringing (Michel et al. 2001; Willot fig. 3).

**(b) The face-conductance rule is decided by the laminate, not by taste.** The bonds
cross voxel boundaries, so a voxel-constant `lambda` must be turned into bond
conductances. Consider the 1D periodic network: `N` bonds between the `N` voxel centers,
bond `i` carrying `g_i`; the exact discrete effective conductivity is
`λ* = N / Σ_i (1/g_i)`. For a voxel-aligned laminate with layer `α` spanning `n_α`
voxels: `Σ_α (n_α − 1)` bonds lie strictly inside layers, and `P` bonds (one per cyclic
boundary) straddle. The exact continuum answer is
`N / Σ_α (n_α/λ^α)`. Matching the two:

```
Σ_boundaries 1/g  =  Σ_α 1/λ^α   ⟺   1/g(λ^α, λ^β) = ½ (1/λ^α + 1/λ^β) ,
```

i.e. **the harmonic mean of the two adjacent voxels**. With harmonic faces the
voxel-aligned laminate's series limit is *exact* (not second-order, not close: exact, the
network being the exact series composition). With arithmetic faces the same computation
shows an `O(1/N)` interface error per boundary. Willot's own storage convention (bonds
inherit the voxel anchored at their origin node, his eq. 16) is the same network up to the
half-voxel translation he notes; our code samples *every* field at voxel centers, so we
keep the center convention and the harmonic rule. This is Decision D2, and it is why the
`m4.laminate_2d` check can be a GOLD sample at roundoff rather than a tolerance.

**(c) Two wave-number bookkeepings, used by different functionals, stated separately.**
The house rule says the reference and the measurement must share bookkeeping. Here two
*different* quantities legitimately use two different conventions, and the note's job is
to keep them from being conflated:

- The **operator and the gradients use physical** `k̃_i = 2 sin(q_i h/2)/h`, so `eps` is a
  physical gradient and `lambda*` comes out in physical units.
- The **stopping monitor** uses Willot's `η1` (current conservation) with *pixel-unit*
  symbols (dimensionless `2 sin(q_i/2)`), so it is a dimensionless, literature-comparable
  number: `η = || div J ||_2 / || <J> ||_2`, evaluated spectrally with the backward
  symbols in the *same* FFT pair as the operator application (no real-space pass, no
  halos, his eq. 19 works this way).

**(d) Self-adjointness gives symmetry for free.** The face network is a symmetric
conductance matrix, so the exact discrete response `lambda*` is symmetric. The iteration
converges to the exact discrete fixed point, so the asymmetry of the computed `lambda*`
is bounded by the residual, not by roundoff. The `m4.symmetry` check ties its tolerance
to the solve tolerance (§6), not to `eps`.

**(e) The Hashin–Shtrikman bounds, derived and checked, with the dimension trap.** For
`λ1 < λ2`, volume fractions `f1, f2`, dimension `d`:

```
λ_HS− = λ1 + f2 / ( 1/(λ2−λ1) + f1/(d λ1) )
λ_HS+ = λ2 + f1 / ( 1/(λ1−λ2) + f2/(d λ2) )
```

Self-checks (the bound evaluator carries these as unit asserts): at `d = 1` both bounds
collapse to the harmonic mean `1/(f1/λ1 + f2/λ2)` (in true 1D only the series topology
exists); as `d → ∞` both tend to the arithmetic mean. The trap: the bounds *widen* with
`d`, so running a 2D fixture against the `d = 3` formulae would admit values the 2D
problem cannot produce. The check must use the grid's actual dimensionality: a
comparison-framing defect the house has paid for before (AGENTS.md, "suspect the framing
first").

**(f) No dealiasing in the cell solve.** The 2/3 rule is a *time-stepping* rule: it
exists because a pseudospectral ODE's nonlinear term aliases into the resolved modes. The
cell solve has no time and no ODE: the fixed point **is** the definition of the discrete
solution, and the pointwise product `lambda_face · eps` is part of that definition.
Dealiasing would change *which* discrete problem is solved, silently. The boundedness
that matters is already provided by the operator: every entry of `G̃⁰` is bounded by
`1/λ⁰` uniformly in `q` (since `|k_i k_j*| ≤ |k|²`), and the measured literature behavior
(§1, item 3–4) is that this suffices.

**(g) Cost.** One forward + one inverse FFT per iteration (the residual piggybacks on
the same pair), plus `O(d)` pointwise passes. The Anderson history is the only new memory:
`m · d` slab-sized arrays (§5 gives the formula and the default).

## 4. Gap analysis: what the code has, what it lacks

**Present and reused as-is:** the c2c FFT layer and heFFTe pencil decomposition (M2),
including the global-mode offset machinery (`grid.ox0 + i` threading through every
spectral symbol, the single most dangerous M2 bug class, and it applies verbatim to
`G̃⁰`); `Field<T>`; `SpectralGrid` with *physical* wave numbers; the global-reduction
discipline (house rule 8); the gold-sample harness (`tests/reference/gold.h`); the
strict-`finalize`/ownership runtime; the test/CI layout (`m4.*` ctest entries).

**Missing, all new code, none of it touching existing layers:**

- A **Green-operator symbol assembler** (`WillotFD` default, `Classical` behind a switch,
  the negative control).
- The **face-conductance precompute** (`lambda_face,i` per axis): the first *real-space
  stencil* in the codebase. AGENTS.md reserves exactly this: "Halos appear only if a
  real-space stencil or a neighbor-based composite voxel is added." M4 introduces the
  first halo exchange, a one-layer-per-split-axis exchange at *construction time only*
  (the conductivity field is static; no per-iteration halos).
- **Anderson acceleration** with global Gram-matrix reductions.
- The **cell driver**: a new solver class that owns its own `FftBackend` instance
  exactly as the integrator does. It is *not* a `Model` (no time stepping), *not* a
  subclass of `StabilizedSemiImplicit` (that would touch the integrator), and the `fft/`
  and `time/` layers are untouched.
- The **input path** for `lambda(x)` (a `Field<double>` built by the caller; `λ(φ)` from
  the phase field is M6's bridge, not M4's).
- The bound evaluator, the tests, the fixtures.

## 5. Proposed design

**D1: module placement: the reserved split** (revised after review; v1 proposed one
`mechanics/` module, the revision keeps the tree AGENTS.md reserved, "thermal/ and
mechanics/ do not exist yet (M4/M5)"). `thermal/` hosts M4: the scalar steady cell solver
and its Green operator. `mechanics/` stays reserved for M5's tensor solver. The two are
siblings and neither imports the other, what M4 pilots for M5 is the *derivation and
the validation order* (this note), not a directory. The one piece both milestones
contractually share, Anderson acceleration, named by the plan for M4's `div(flux)` and
M5's `div τ`, is physics-agnostic (Fields + a communicator + a small least-squares
solve) and lives in `core/`: `include/alouette/core/Anderson.h`,
`alouette::core::Anderson`. The dependency DAG stays
`core → fft → models|thermal|mechanics → time → io → cli`. Public headers mirror the
house layout: `include/alouette/thermal/{GreenOperator.h, ThermalCell.h}`, sources in
`src/thermal/`, tests `tests/test_m4_*.cxx` with shell checks in `scripts/check_*.sh`.
`models/ThermalPhaseField` stays where it is; a possible future migration into
`thermal/` is out of scope here.

**The class sketch** (interfaces backend-free, RAII, `const`-correct, as everywhere else):

```
// alouette::core::Anderson (include/alouette/core/Anderson.h) — the accelerator is
// physics-agnostic and CONTRACTUALLY shared with M5 (the plan names Anderson for
// both), so it lives in core, the module both siblings depend on:
//   AA(m) on the iterate sequence; residual = eta (sec 3c); Gram matrix via
//   MPI_Allreduce over the full grid (house rule 8); replicated small
//   least-squares solve; restart on stagnation; memory: m * d slab arrays.

namespace alouette::thermal {

enum class GreenOperatorKind { WillotFD, Classical };   // default WillotFD

class ThermalCell {       // the M4 solver: the steady scalar cell problem
 public:
  ThermalCell(const SpectralGrid& grid, MPI_Comm comm,
              const Field<double>& lambda_voxels,
              GreenOperatorKind kind = GreenOperatorKind::WillotFD,
              double lambda_ref = kAutoMidpoint);
  void set_applied_gradient(const std::array<double, 3>& E);  // unit loads per axis
  bool solve(int max_iterations, double eta_tolerance);
  double effective(int i, int j) const;    // lambda*_ij from <J_i^(j)> (global mean)
  int iterations() const;
  double residual() const;                 // eta, the monitored criterion
  const Field<double>& gradient(int axis) const;   // eps_i (per-axis storage)
  double mean_current(int axis) const;     // <J_i>, for tests and evidence
};

}  // namespace alouette::thermal
```

**Construction** precomputes, once: the face conductances (harmonic, per axis, one
setup-time halo exchange per split axis), `lambda⁰` (midpoint unless overridden), the
operator symbols over the *local slab's global modes*, and its own `FftBackend`. The
`k = 0` bookkeeping follows the house FFT conventions (unnormalised forward, `1/N`
inverse, pinned by `fft.roundtrip`): the mean mode of `eps` carries the applied `E`.

**The iteration** is the §2 loop; per iteration: pointwise `P` assembly, one forward FFT,
the symbol multiply (phases included, global modes), one inverse FFT, and the residual
evaluation folded into the same pair. `solve()` returns whether `eta` reached the
tolerance within the budget; `iterations()`/`residual()` carry the evidence out. The
*classical* operator differs only in its symbol table (`q_iq_j/(λ⁰q²)`, no phases), the
negative control is a constructor argument, not a code path.

**Anderson** mixes the `eps` sequence (all axes concatenated), minimizing the equilibrium
residual; default `m = 5`, configurable, restart on stagnation. The small least-squares
problem is solved on the replicated Gram matrix; the memory cost is
`m · d · n_local` doubles, documented in the header with the default sized so that
history stays a minority of the field set (the 256³ three-decimal case is the sizing
reference). The history is CIRCULAR: the m slots are allocated once and a step
overwrites the oldest, so a steady-state step allocates no slab; the dense
Gram/KKT scratch is preallocated too. The conditioning guard is a scale-aware
backward-error check on the SOLVED KKT system, not a rank floor on the Gram: a
relative Cholesky pivot floor at 1e-12 was measured to reject 6308 legitimate
high-contrast histories in `m4.laminate_2d` and destroy the acceleration, while
the KKT constraint already makes the system nonsingular. A singular solve or a
backward error above 1e-10 falls back to the newest entry. Pinned by
`anderson.history` (ordering, no `Field` allocation after warm-up, bounded
rank-deficient history).

**Deliverables:** the module; `tests/test_m4_*.cxx` + `scripts/check_m4.sh`;
`scripts/report_m4.sh` writing `build/m4_results.json` (the M3 results-JSON pattern);
an example `examples/12_thermal_cell` (laminate and disk, printing `lambda*`, the HS
bounds, and the iteration counts, examples stay non-checks and print rather than assert).
Python exposure and the CLI are *not* in M4's exit check (D10); the M8 pattern, binding
after green C++ checks, applies when they come.

## 6. Validation strategy (the checks, pre-registered)

All fixtures run 2D first (`Nz = 1`); 3D repeats the analytic ones. Contrasts are
`lambda2/lambda1`. Every check prints its computed *and* reference values (gold-sample
rule), and each carries a demonstrated-failure story (teeth).

| check | fixture | reference | criterion |
|---|---|---|---|
| `m4.laminate_2d` | voxel-aligned 2- and 5-layer laminates, contrasts 10 and 10³, noisy initial `eps` | series: voxel-weighted harmonic mean; parallel: voxel-weighted arithmetic | **GOLD, exact** (§3b; the noise IC means the iteration must *find* `theta = 0` in the parallel case, not start on it) |
| `m4.laminate_teeth` | same, with the *arithmetic* face rule compiled into the test | must FAIL the series case | the negative control for D2 |
| `m4.hs_bounds_2d` | disk inclusion, 25% (Willot's fixture), contrasts 10 / 100 / 10⁴ | 2D Hashin–Shtrikman bounds (§3e) | `λ_HS− ≤ λ* ≤ λ_HS+` strictly, both applied loads; the bound evaluator carries the `d=1`/`d→∞` unit asserts |
| `m4.anderson` | disk, contrast 100 | plan's own number | iterations(AA) ≤ iterations(direct)/3, and both runs agree on `lambda*` to the solve tolerance; counts printed as recorded GOLD |
| `m4.contrast_1e4` | disk, contrast 10⁴ | literature: finite iteration count at ∞ contrast | converges within ≤ 3× the contrast-100 iteration count (margin pre-registered; **pinned after the first measured run**, with the pinning recorded in the test header) |
| `m4.classical_negative_control` | disk, contrast 10⁴, `GreenOperatorKind::Classical` | Willot's measured pathology (§1, item 3) | must FAIL to reach the tolerance within 3× the FD budget (stall or divergence both count as a pass); its contrast-100 iteration count is recorded, not checked |
| `m4.symmetry` | disk, contrast 100 | self-adjointness (§3d) | `|λ12 − λ21| ≤ C · eta_final · λ_scale` with `C` pre-registered and pinned after measurement |
| `m4.mean_gradient` | any | §2 | `<eps> = E` exactly (the k=0 bookkeeping), and `G̃⁰(0) = 0` asserted |
| `m4.rank_invariance_{1,2,4}` | disk, contrast 100, plain scheme | the M2/M8 pattern | the `eps` fields bit-identical across `np`; `lambda*` to 1e-12 (the `MPI_Allreduce` summation order changes with `np`, the one documented non-bit comparison, as in `m8.rank_invariance`) |
| `m4.three_d` | 3D laminate + 3D disk, 64³ | the 2D references' analogues | same criteria, `np = 1` (a `np = 2` entry if budget allows) |

Two recorded-not-checked comparisons print beside the solves: the continuum checkerboard
value `√(λ1λ2)` next to the voxel checkerboard's `lambda*` (the difference is the corner
resolution), and the classical operator's iteration counts at every contrast (the
literature mirror of §1, item 3).

Nothing in this table claims GPU support, ≥1024 ranks, or any performance beyond
iteration counts on this box.

## 7. Decisions taken

- **D1: the reserved split** (revised after review): `thermal/` for M4's scalar cell
  solver and its Green operator; `mechanics/` reserved for M5's tensor solver; the
  siblings never import each other. What M4 pilots for M5 is the derivation and the
  validation order, not a directory.
- **D2: the scheme is the face/bond network with harmonic face conductance**, because
  the 1D network computation (§3b) makes the voxel-aligned laminate *exact*; arithmetic
  faces are rejected by the same computation and pinned by `m4.laminate_teeth`.
- **D3: default operator `WillotFD`; `Classical` retained behind a switch** as the
  negative control, not deleted. The plan's "document the classical operator failing"
  becomes a check with teeth.
- **D4: `λ⁰` = midpoint of the field extremes** (Willot's eq. 12), with the
  unconditional two-phase contraction proof recorded in §2. Overridable, like `D_ref`.
- **D5: no dealiasing in the cell solve** (§3f): the fixed point is the discrete
  problem's definition, and the 2/3 rule is a time-stepping rule that does not transfer.
- **D6: two stated bookkeepings** (§3c): physical symbols for the operator/gradients
  and `lambda*`; pixel-unit symbols for the dimensionless stopping monitor. Same-units
  discipline within each; the separation is documented so it cannot silently blur.
- **D7: Anderson AA(m), m = 5 default, in `core/`** (the one piece M4 and M5
  contractually share; the siblings never import each other), Gram matrix by
  `MPI_Allreduce` over the full grid (house rule 8, "not per-rank"), replicated small
  solve, restart on stagnation, memory formula in the header. The history is circular
  with preallocated dense scratch, and the conditioning guard is a backward-error
  check on the solved KKT system (a Gram rank floor was measured to reject legitimate
  high-contrast histories); a failed check falls back to the newest entry.
- **D8: the driver owns its own FFT backend** (as the integrator does); `time/` and
  `fft/` are untouched; the cell problem is not a `Model` and never touches the
  integrator.
- **D9: the first halo exchange lands here**, setup-only, one layer per split axis,
  scoped exactly as AGENTS.md reserves it (a real-space stencil); no per-iteration halos
  (the residual is spectral, §3c).
- **D10: Python exposure and CLI are not in M4's exit check.** The M8 pattern (binding
  after green C++ checks) applies when they come; `λ(φ)` and composite voxels are M6's.

## 8. Risks and open items

- **Iteration-count margins are pre-registered targets, not yet measurements.** The ≥3×
  Anderson factor is the plan's own number; the ≤3× contrast-10⁴ budget and the symmetry
  constant `C` are mine. The first measured run pins each, and the pinning is recorded
  where the check is defined, the house's pre-register-then-pin discipline.
- **The residual floor in double precision.** Willot used quadruple precision to display
  tiny `eta`; in double the monitor will floor at roughly `eps`-scaled by the problem's
  condition. The floor must be measured before the tolerance is pinned (a tolerance
  below the floor is a check that can never pass).
- **The classical operator at 10⁴ may stall or diverge**, both are a pass for the
  negative control (the criterion is "fails to reach tolerance within budget", not a
  specific failure mode).
- **3D sizing.** 64³ with AA(5) fits this box comfortably; 128³ is deferred until
  someone needs it (the heFFTe `np` ceiling and the `.pvti` two-axis limitation apply
  unchanged, `docs/HEFFTE_LIMITATION.md`).
- **The M6 coupling risk is real but deferred**: the harmonic face rule is exact for
  sharp laminates and degenerates to the arithmetic mean as contrast → 0, so smooth
  `λ(φ)` fields are safe in the limit; the intermediate regime gets measured in M6,
  not asserted here.
- **Complex cost.** The cell solve rides the same c2c transform as everything else and
  pays the same 2× complex overhead; an r2c plan remains a non-goal.
- **A local-field check is possible later** (the four-cell geometry has an exact solution
  in the literature, Willot §5), recorded as an option, deliberately not scheduled;
  M4's checks are the plan's.

## 9. What M4 explicitly does not do

No time dependence (steady cells only). No `λ(φ)` bridge, no composite voxels (M6). No
tensor elasticity, no MGIS (M5). No GPU and no ≥1024-rank claims. No CLI or Python in
the exit check. No new free energies (the conductivity field is *data*, not a generated
model). The integrator, the FFT layer, and the codegen are untouched.

## 10. Executed outcome (2026-10-15)

**Status: implemented and checked.** All thirteen `m4.*` ctest entries are green; the
full suite is 103/103 through the new two-phase default (`run-ctest`: the serial bulk
at `ctest -j4`, the `mpi`-labelled entries sequential, an infrastructure change that
landed with this close-out, measured ~2× on this box, and the only safe way to use
ctest's own `-j` here: concurrent `mpirun` launches exhaust OpenMPI's slot count).
Zero warnings under `-Wall -Wextra`, Doxygen warning-clean.

The measured check table:

| check | measured |
|---|---|
| `laminate_2d` | series = the voxel harmonic mean, parallel = the arithmetic mean, both EXACT: worst rel **8.7e-12** against the pre-registered 1e-8; ⟨ε⟩=E at 1.5e-15; AA(5) counts 19/15 (contrast 10), 440/81 (1e3), 1375/323 (5-layer) |
| `laminate_teeth` | the harmonic build hits (8.7e-12); the arithmetic build lands on the network prediction 2.0621881179478643 (6.25e-12) and MISSES the harmonic reference by **3.2e-2**: the 1e-3 detectability floor beaten 32× |
| `hs_bounds_2d` | all six solves (contrasts 10/100/1e4 × both loads) inside the d=2 bounds at the MEASURED voxel fraction; the dimension trap carries the d=1/d→∞ unit asserts |
| `anderson` | AA(5) 139 vs plain 942 on the contrast-100 disk: **6.78×** (check ≥3×); λ* agreement 1.44e-10 |
| `anderson.history` | circular newest-first ordering (three orthogonal residuals, then an overwrite: the inverse-variance weights match an independent formula; the oldest component is exactly zero); **no `Field` allocation after warm-up** (50 steps); a rank-deficient pair stays finite and bounded (the KKT constraint makes it solvable), and a zero residual row still yields the newest entry; reset clears the live history |
| `contrast_1e4` | n(1e4)=297 vs n(100)=128: ratio **2.32 ≤ 3**, passes with MODEST HEADROOM (~77% of the budget consumed); the pin is recorded, the pre-registration kept |
| `classical_negative_control` | the plain classical operator is NON-FINITE within 3·n_fd = 891 at 1e4; recorded: classical+AA(5) also non-finite in budget (the operator is the culprit, not the accelerator), and plain classical diverges even at contrast 100 within 20000, stronger than the literature's "slow" (Willot's 15 621 was with the optimal σ⁰) |
| `symmetry` | \|λ*yx − λ*xy\| = **1.50e-12** against the limit C·η·λ2 = 8.13e-6; measured ratio 1.85e-6 → **C = 10 kept**; the raster anisotropy \|λ*xx−λ*yy\|/λ*xx = 4.8e-12, recorded |
| `mean_gradient` | ⟨ε⟩ = E on both disk loads and the 5-layer laminate: worst **3.44e-15** against 1e-12 |
| `three_d` (+`_2`) | the 3D laminate exact (harmonic 200/101, arithmetic 50.5, fractions counted); the 25% sphere inside the d=3 bounds at the measured fraction 0.2490; at np=2 the z-aligned interface sits ON the slab boundary, the halo genuinely exercised |
| `rank_invariance_{1,2,4}` | the plain-scheme fields BIT-IDENTICAL to the np=1 anchor at np=2 and np=4 (32 768 bytes memcmp'd); λ* within 1.6e-15 of the bound |

Cross-validation, unplanned and free: the two disk rasterizations (integer-centre and
cell-centre) each reproduce EXACTLY across independently written checks, λ*xx =
1.6636941349716186 in both `anderson` and `hs_bounds_2d` (integer-centre, 1033 voxels),
1.6507201879080198 in both `symmetry` and `contrast_1e4` (cell-centre, 1020 voxels):
two files, one number, per family.

The six review catches, each credited at its site:

1. **The orchestrator's Sendrecv spec was a circular-wait deadlock** (each rank's first
   call waits on a message its neighbour only sends in its second); the driver fixer's
   ring shift is the deadlock-free pattern.
2. **Two compile defects in `ThermalCell.h`** (an invalid elaborated-type-specifier
   member of an incomplete type; a duplicate member name colliding with the monitor),
   caught by the laminate-check fixer's syntax check before anything linked.
3. **The first Anderson draft's stagnation path zeroed the entry it had just stored**
   (plus a self-move and m² Allreduces per mix); the rewrite fixes all three and cuts
   the reduction budget to one per step and per mix.
4. **`test_m4_mean_gradient`'s `fill_five_layer` dropped the exemplar's `x0 = x1`
   advance**: columns 16..63 were NEVER WRITTEN, an uninitialized medium on 3/4 of
   the domain that diverged (η = 8.56 after 20 000) while the mean checks still passed.
   Found by the isolation-probe method (isolation → exact replication → the project's
   own `-march` flags); the lesson, the checksum comparisons covered `eps` but never
   the `lambda` field, is recorded in the test.
5. **The orchestrator's `hs_bounds` spec was numerically impossible** (a 1e-12
   asymptotic equality at d=1000, where the finite-d residual is 4.6e-3, this note's
   own "tolerance below the floor" trap, §8); implemented as a widening check at
   d=1000 and the equality at d=1e18. The spec author accepts the correction.
6. **The `laminate_teeth` prompt carried a mental-arithmetic slip** ("~2.0636"); the
   network prediction is 2.0621881179478643, and the check measured it to 6.25e-12.

Measured deviations, documented at their sites: the rank-invariance λ* bound is applied
against the matrix's magnitude scale (the structural-zero cross terms make a pure
relative bound ill-posed, measured rel 0.6–1.35 on a 1e-15 residue); both disk
rasterization conventions stand, each pinned by its own cross-validation; the 3D
mean-gradient tolerance is 1e-10 (its own summation floor over 64³ is ~2.4e-12,
measured); the λ* column semantics (`effective(i,j)` is one column per load) are
documented on the accessor.

Still open, as scoped: M5 inherits the operator *pattern* in `mechanics/` (the tensor
Lippmann–Schwinger is a new class, not a shared one); the multi-axis halo refusal stays
in force (D9). Python exposure of the cell solver and the CLI were not in the exit
check. The Python exposure has since landed by user direction (the voxel-input
amendment, `docs/DESIGN_VOXEL_INPUT.md` §10).

**Postscript (2026-10-16): the pixel-unit monitor was a bug, found outside M4.**
Section 3(c)'s "pixel-unit symbols for the stop monitor" was only meaningful as a
*separate bookkeeping* from the operator's physical symbols, and on anisotropic grids
the pixel-unit residual is NOT a divergence: the per-axis `h_a·kb_a` scaling stalls
η at ~10⁻² AT the exact fixed point (the physical divergence there is roundoff) while
λ\* stays correct, so an anisotropic Mérope file burned its whole iteration budget
reporting `converged = no`. Every m4 check runs h = 1 isotropic, the two forms are
bit-identical there, which is exactly why the check table never saw it. Found by the
voxel example with real Mérope spacing (the cross-read fixer's quantitative proof:
physical form 3.4e-16 vs monitor form 2.97e-2 at one stalled iterate); fixed by
switching the residual symbols to the physical `willot_kstar` (no isotropic pin
moved); checked by `m4.anisotropic_monitor`, whose author then PROVED the originally
specified laminate fixture has no regression teeth (at the laminate fixed points
the residual degenerates and both forms converge) and added the disk fixture, the
old form stalls at η = 9.4e-2 / 4.8e-2 after 2000 iterations where the physical form
converges in 348 / ~145. D6's amendment: one bookkeeping, physical units throughout;
"pixel-unit" survives only as the h = 1 reading of Willot's isotropic η₁.

## 11. Amendment (2026-10-16, by user direction): the optional MFront/MGIS conductivity path

The thermal homogenization gains an **optional** constitutive-data path: `λ(x)` may be
produced by an MFront **material property** evaluated through MGIS (e.g. a
temperature-dependent conductivity law) instead of, or combined with, the direct
voxel field of §2. The design, the adapter contract (borrowed buffers, the TFEL
component conventions, the `ALOUETTE_WITH_MGIS` CMake option and its OFF-means-nothing
guarantee) and the checks (`mgis.adapter_contract`, `m5.mgis_conductivity`) live in
**`docs/DESIGN_M5_ELASTICITY.md`** §5 (D10–D12) and §6; this section exists so a reader
of this note finds the extension rather than a surprise. Three things about the
boundaries, stated here because they are M4's surface:

- **`ThermalCell` does not change.** It already accepts `lambda_voxels`; the MGIS path
  is a *precompute* upstream of that constructor. No MGIS type enters `thermal/`.
- **The shipped numbers do not move.** With `ALOUETTE_WITH_MGIS=OFF` (the default) the
  build, the checks and every pinned value are byte-identical; with it ON the path is
  opt-in per invocation (the example's frontend flag), and the `mgis.*` checks assert
  the property-driven λ equals the direct one exactly where they describe the same
  material.
- **The nonlinear `λ(θ)` coupling is NOT part of this amendment.** A
  temperature-dependent law evaluated at a caller-given `T0` field is a precompute; a
  law evaluated *at the solution* makes the cell problem nonlinear and needs the M5
  nonlinear machinery. It is recorded as a follow-up in the M5 note (§9), not smuggled
  in here. The property evaluation uses a strict out-of-bounds policy with the
  per-call status checked (a silently extrapolating law is the silent-wrong class the
  house refuses), see the M5 note's D12.

