# The thermal transport in flux form — the F02 remediation (design note)

**Status: v2 (2026-10-18): oracle-reviewed with the fourteen catches applied;
the implementation green light is given (2026-10-18), staged as §8.** This note
addresses finding **F02** of `docs/CODE_AUDIT_2026-10-18.md` (the independent
audit of `5aa807e`). The mechanism was source-verified against the tree before
v1 was drafted, and v1 was then independently reviewed by the oracle; the
review's fourteen catches (5 HIGH, 5 MEDIUM, 4 LOW) are applied in this
revision. The load-bearing ones:
the `CASE 2` rewrite spec (§4a), the `S_L` scoping of the invariance lemma
(§1.4), the in-test expanded-form assembly that makes the demonstration
permanent (§2), the operator-level resolved-grid leg (§2), and the hook's three
under-specified details (D3/D8). Companion records:
`docs/DESIGN_THERMAL_LATENT_SIGN.md` (the enthalpy bookkeeping this tightens)
and the generated `gp_varmob` header comment (the same defect class, already
documented and measured on the M3 path — §5).

## 0. The finding, and what it does and does not claim

The thermal model's enthalpy transport is computed as the **expanded** form

```
div(alpha grad T)  =  alpha lap T  +  grad alpha . grad T
```

pointwise, from spectrally computed derivatives of the band-limited state
(`src/models/ThermalPhaseField.cxx`, `explicit_rhs`, the `alpha * lapT + dot`
line), and the assembled density is dealiased **after** the real-space product
(`src/time/StabilizedSemiImplicit.cxx`, `compute_nhat`: `fft_->forward` then
`apply_dealias`).

Continuum, the two sides are the same operator. Discretely they are not.
A pointwise product of sampled fields folds harmonics beyond Nyquist back onto
the resolved band, and a post-hoc spectral truncation cannot remove content
that has already folded. Two consequences, in the audit's own words:

> Filtering the nonlinear spectrum afterward does not remove an already aliased
> DC contribution. The implicit reference Laplacian has zero DC and cannot
> cancel it.

The implicit reference split (`L_H = -A k^2`, `A = (alpha_a + alpha_b)/(2 c_p)`)
has `L(0) = 0`, so its DC contribution is exactly zero and it cannot cancel a
spurious explicit DC. The expansion's zero mode is therefore **not** zero by
construction, and total enthalpy can drift by the spurious mean.

The **flux form** treats the transport as a single divergence of a
pointwise-assembled flux,

```
J = alpha(phi) grad T,     div J  realized spectrally as  sum_c i k_c FT(J_c),
```

and has **exactly zero DC by construction on every grid**: the `k = 0`
coefficient of `sum_c i k_c Jhat_c` is zero whatever the aliasing in `Jhat_c`,
because the symbol vanishes there (the `k_c` are read at the GLOBAL index; the
mode-0 rank contributes `0 * finite = 0` exactly in FP — verified). That
structural difference between two discretizations of one continuum operator is
the whole content of the finding.

**What F02 does not claim** (the audit says so itself, and we agree):
its verification is an independent NumPy evaluation of the retrieved
expressions, not a solver run. The headline number — mean of the expanded RHS
`0.288` versus `0.0` for the flux form at a 24-point grid against a mode-6
fixture — is a *structural counterexample at a deliberately marginal grid*: at
48 and 96 points the expanded form's mean collapses to roundoff. No repository
regression was performed ("a repository regression is still required"). The
claim to act on is the *structure*, not the magnitude: the discrete operator is
not conservative by construction, the fix is cheap and principled, and the
demonstration is ours to produce (§2, D5).

One sharpening the review surfaced: at the fixture, `S_L = 0` makes the model's
`mean(n_H)` **identically the audit's number** (`lap T = lap H`, and the
`-A lap H` mean is zero by the spectral Laplacian), so the solver's first-step
mean drift is exactly `dt * 0.288` — measurable at roughly eleven orders above
roundoff. The signal is not marginal at the solver level; the resolved-grid
leg is what keeps it honest (§2).

**The house has already recorded this exact class**, on the variable-mobility
path (M3). The generated `gp_varmob` density carries the note, verbatim:

> CONSERVATION IS NOT BY CONSTRUCTION on this path: P_c(0) = 1, so the k = 0
> mode moves by exactly the MEAN of the density, and that mean vanishes only up
> to the aliasing of the chain-rule assembly (on the constant path P_c(0) = 0
> and the explicit term cannot move mass at all). A test measures the residual.

F02 is the thermal instance of that class. `m3.varmob` measures the residual
because the interface offered no better option; this note proposes to remove
the structural defect instead — on the thermal path first (§4), then on the
variable-mobility path (§5). The constant-mobility paths are untouched: their
`P(0) = 0` already makes conservation exact by construction.

## 1. Why the two forms differ discretely

1. In Fourier space, differentiating a product is a convolution: no diagonal
   symbol expresses `grad alpha . grad T` acting on one field's transform.
   That is why the density is pointwise at all (the structural limit recorded
   in `Model.h`'s `FieldDerivatives` block) — the flux form does not escape it;
   it *reorganizes* it so the telescope survives the discrete step.
2. The folding, worked on the audit's single path: with `phi = 0.5 + 0.2 cos 6x`
   and `alpha(phi) = 1 + phi^2 (3 - 2 phi)`, `alpha` carries a genuine 18th
   harmonic (from `phi^3`); with `T = cos 6x`, `lap T` carries the 6th. The
   product's 24th harmonic exists in the continuum — on a 24-point grid it is
   indistinguishable from the DC mode. The full fixture's mean is a
   superposition of several such paths (the triple product
   `alpha' phi' T'` contributes a 12+6+6 = 24 path too), which is why the
   measured number (0.288) is not one clean term; the mechanism is one clean
   term, and the gate of §2 measures the total.
3. Why the truncation cannot help: the 2/3 rule removes content *above* the
   cut. Folded content lands *below* it — that is what folding means. The
   filter is applied at the right place for quadratic products of
   band-limited operands (the classic result: their folded images land above
   the cut); the thermal `alpha(phi)` is a pointwise nonlinear function whose
   own sampling already folds, so the operand hypothesis fails at the source.
4. **Equivalence where it must hold, correctly scoped.** With `alpha` constant
   **and `grad T` band-limited** — i.e. `S_L = 0` on this fixture — `alpha`
   commutes with the transforms and
   `dealias(sum_c i k_c FT(alpha g_c)) = dealias(FT(alpha lap T))` exactly, up
   to roundoff. With **latent heat on**, `gT_c = (grad H_c + S_L h'(phi)
   grad phi_c)/c_p` is a pointwise product whose spectrum reaches mode 18 on a
   32-point grid, so the two forms then agree only at the *aliasing* level even
   with matched `alpha`. The `S_L = 0` scope is part of the lemma, not a
   convenience: D-DEMO-3's roundoff-pinned legs run with `S_L = 0`, and a
   latent-on matched-alpha fixture, if wanted, is **recorded, not
   roundoff-pinned**.
5. Mean-correction hacks are excluded, by house policy and by the audit's own
   warning: "Do not rely solely on post-step mean correction, which can hide an
   incorrect operator."

## 2. The demonstration the regression must show (what "the old failure" is)

The audit's acceptance sequence requires: *demonstrate the old failure, the
corrected invariant, and relevant physics regressions*. Because §4 deletes the
expanded form from the production model, the demonstration **cannot** simply
"run the old code": the gate must carry the comparison itself.

- **D-DEMO-1 (the counterexample, in-repo and permanent).** The gate carries
  the expanded form as an **in-test independent assembly**, built from the
  model's own **public** callables (`conductivity(phi)`,
  `ThermalPhaseField::interpolation_prime(phi)`, `reference_diffusivity()`) and
  the fixture's analytic derivatives — the m4 negative-control pattern (the
  Classical Green operator's role there). The fixture, precisely:
  periodic `L = 2 pi`; `phi = 0.5 + 0.2 cos 6x` with **`L_phi = 0`** (frozen
  order parameter, as `test_thermal_phase_field` CASE 1 does — the drift must
  not be convolved with an evolving `phi`, or the pin against 0.288 is not
  clean); `H = cos 6 x`; `c_p = 1`; **`S_L = 0`**; `alpha_a = 2`, `alpha_b = 1`;
  mode 6 inside the configured cut; grids `Nx = 24, 48, 96` with `Ny = 1`,
  `Nz = 1` (the audit's 1D-in-2D embedding; **serial only** — the 2D rank
  ceiling is 1 by design, like the Stefan case). Fixed steps; `mean(H)` per
  step. The gate **permanently** shows all three:
  (i) the in-test expanded assembly's discrete mean at `Nx = 24`, pinned
  against the audit's `0.288` — a live tie to the independent reproduction;
  (ii) the same assembly's mean at `Nx >= 48` at roundoff — the folding is a
  marginal-grid phenomenon, and the gate says so;
  (iii) the solver's flux-form mean drift at roundoff over the same window,
  with the tolerance's provenance stated: the `k = 0` coefficient is zero
  exactly in exact arithmetic, and the forward-transform sum of `-A lap H`
  leaves `~ N * eps * max|lap H|` (the varmob constant-path leg pins `1e-14`
  the same way).
  The pre-fix connection is quantitative and stated: the first-step solver
  drift is exactly `dt * 0.288` (the §0 sharpening). If the in-test assembly
  ever fails to reproduce 0.288 for a documented reason, the fallback protocol
  is written down here: land the gate first against the unconverted tree and
  record its output in the F02 resolution log — the audit's own alternative.
- **D-DEMO-1b (the operator-level leg — the mean alone is not enough).** A
  wrong `alpha`, a missing latent term in `gT_c` or a sign error in `J_y` all
  leave the mean at exactly zero; mean-agreement is a conservation check
  wearing an operator-equality check's clothes. So at `Nx >= 48` the gate also
  compares the flux-assembled right-hand side — or the full field after a fixed
  step count — against the analytic `div(alpha grad T)` to roundoff, not just
  the mean. Legality is argued, not assumed: the fixture is a single-mode
  trigonometric state; at `N = 48` the top product harmonic (24) is the signed
  mode −24, above the 2/3 cut, so below the cut both assemblies are the exact
  continuum operator.
- **D-DEMO-2 (interface physics, with its mechanism).** The Stefan case
  re-run: the integrated latent bookkeeping identities stay exact; the D5
  conservation-audit number is re-measured and the change **predicted, then
  checked**: the spurious DC is a spatially *constant* source in `d_t H`, so
  inside the D5 audit volume it contributes `DC * |V|` to `d/dt int_V H` and
  nothing to the boundary flux — it appears directly in the D5 residual. The
  prediction is an improvement; a failure of that prediction is a finding, not
  a re-pin. **Measured at stage 1 (2026-10-18): the prediction is REFUTED —
  the D5 residual moved by only +6.7e-8 relative (3.9515243398e-05 ->
  3.9515246059e-05), because on this resolved fixture the folded DC is
  already negligible; the structural win belongs to the marginal grid, where
  D-DEMO-1 demonstrates it. The prediction is kept here as history; see §10.**
- **D-DEMO-3 (form invariance where physics forces it).** Matched-conductivity
  and uniform-`alpha` fixtures **with `S_L = 0`** (§1.4): the two forms agree to
  roundoff; pinned, so the refactor cannot silently move the matched cases. A
  latent-on matched-alpha leg is recorded (at the aliasing level), not
  roundoff-pinned.

The gate is its own binary, **`thermal.flux_conservation`** (D5), with the
existing thermal family re-validated per §6.

## 3. The design: the flux-divergence extension (option A)

The framework owns every spectral operator; models are FFT-free (`Model.h`).
The flux form needs one new *optional* piece of the model interface, one new
assembly line in `compute_nhat`, and three contract details that v1 left to the
implementer (the review's catch 5 — each had a wrong-but-plausible default):

```cpp
// in Model:
/// Whether field a's explicit term carries a flux-divergence component.
virtual bool has_flux(int field) const { return false; }
/// Pointwise flux densities J_{a,c} for the fields with has_flux().
/// Non-pure, with a THROWING default (std::logic_error, the same refusal
/// style as the derivative-free explicit_rhs): a model that says
/// has_flux(a) == true without providing the flux is a loud construction
/// error, and -- the load-bearing half -- every generated model that does
/// NOT adopt the hook stays SOURCE-IDENTICAL (no override to emit), which is
/// what makes the stage-2 containment claim checkable.
virtual void flux_density(const ConstFields& u, const FieldDerivatives& d,
                          Fields& J) const;
```

and, for the fields that opt in:

```
nhat_[a] = P_a * dealias(FT(n_a))            // the existing density path, unchanged
for c in 0..dim-1:
    Jhat_c = dealias(FT(J_{a,c}))            // same truncation policy as the density
    nhat_[a] += (i k_c, GLOBAL index) * Jhat_c
```

The three contract details, settled here:

- **Layout.** The flux buffer is the full `n_fields() * dim` fields, indexed
  `a * dim + c` — uniform indexing everywhere; the waste is bounded at `dim`
  slabs per non-opting field (v1's text and comment contradicted each other;
  this is the resolution).
- **The `P_a` contract.** The flux term is added **after** the `P_a` multiply
  and is **not** subject to `P_a`. Both current users have `P = 1`, so this is
  silent today; without the statement, a future `has_flux` model with
  `P_a != 1` has no defined semantics.
- **Dealias placement.** The dealias applies to each `FT(J_c)` before the
  `i k_c` multiply. This is *exactly equivalent* to applying it after: the
  truncation mask commutes with the diagonal `i k_c` symbol. Stated so a
  future reader does not relitigate it.

The integrator allocates the flux buffers only when some field opts in (`dim`
extra slabs per opting field, `dim` extra forward transforms per opting field
per stage — the price of structural conservation; the expanded form pays zero
extra transforms and is not conservative).

**No scheme interactions** (verified against `AdamsBashforthMoulton::apply_update`
during the review): the flux joins `nhat_` inside `compute_nhat`, so the history
push and the corrector re-evaluations see it consistently; substeps recompute it
per advance; the manufactured source is a separate additive block and is
unaffected.

Rejected alternatives, with reasons:

- **(B) Post-hoc mean correction.** Explicitly warned against by the audit;
  also hides an incorrect operator behind a clamp. Rejected.
- **(C) Band-limit the operands and keep the expansion.** Requires auxiliary
  transforms of `alpha` and `grad T`, roughly doubles the stage's transform
  count for the field, and *still* does not telescope: truncating several
  products separately breaks the discrete cancellation. Rejected on cost and
  structure.
- **(D) Real-space finite-difference divergence.** Needs halos, violates the
  house's "no ghost layers for spectral operators" record, and changes the
  discretization wholesale. Rejected for v1.

Back-compatibility: every existing model has `has_flux` false; its code path is
byte-identical (no new transforms, no new buffers). The proof does not rest on
a new test alone: the tree already carries bit-exact gates over the null path —
the m1/m2 serial anchors, `m8.serial_equivalence`'s HEX anchor and
`codegen.baseline_identical` — and the dominant consumers (CH/AC integration,
the m4/m5/m6 cell solvers, the benchmarks) traverse it. They are not
enumerated in §6 because the byte-identity covers them as a class; the fixture
pins the class. The generated CH/AC models keep `P = -M k^2` exactness and are
untouched.

## 4. The thermal instantiation

`ThermalPhaseField` changes exactly one way: the `div(alpha grad T)` content
moves from the density to the flux.

```
density:   n_H = - A * lap H                      (the reference split, UNCHANGED)
flux:      J_H = alpha(phi) * grad T              (grad T from the chain rule,
                                                   already computed today as gT)
```

with `grad T = (grad H + S_L h'(phi) grad phi)/c_p`, `alpha(phi)` the Moelans
interpolation, and `A = (alpha_a + alpha_b)/(2 c_p)` exactly as
`reference_diffusivity()` defines it today. The stabilized split's stability
argument (`A >= alpha_max/(2 c_p)` gives `|rho| <= 1` for every dt) is
untouched: it constrains the implicit reference, and the implicit reference
does not move (the explicit `-A lap H` and the implicit `-A k^2` still cancel
term by term below the cut). The chain-rule construction of `lap T` disappears
from the density — the flux needs only the first derivatives it already
computes (post-refactor the model stops reading `lapPhi`/`gphi_sq` and reuses
`gT_c`).

### 4a. The CASE 2 rewrite (mandatory, same commit)

`test_thermal_phase_field` CASE 2 calls `model.explicit_rhs(us, derivs, ns)`
directly and checks `A * lapH + n1` against the analytic `div_alpha_grad_T`.
After the conversion, the H density is `-A lapH` only, so that total collapses
to zero against a nonzero analytic reference — a **guaranteed** failure that
must be **rewritten, not investigated**. The rewrite:

- pin `n_H == -A * lapH` pointwise (the reference split's density half);
- call the new `flux_density` and pin `J_c == alpha(phi) * gT_c` per component
  against the analytic gradients the case already transcribes (`gTx`, `gTy`);
- keep `div_alpha_grad_T` as the analytic bridge: the divergence of the
  analytic flux **is** the expansion the case's closed form already expresses,
  so the identity `d_x Jx + d_y Jy == div_alpha_grad_T` on the analytic side
  keeps the chain-rule content (`h'' |grad phi|^2` lives in `gT_c` now)
  compared at the same `1e-13 * gs` tolerance the case uses today.

The teeth survive the rewrite: every analytic content the old check pinned
still gets pinned, now against the two pieces the new scheme actually computes.

Notes:

- `has_flux` for `H` requires the derivative view → `needs_gradients()` stays
  true; the framework refuses `has_flux` on a model that does not request
  gradients (loud; D2).
- The `- A * lap H` density term is dealiased exactly as every density is
  today; that truncation is pre-existing and out of scope (recorded as O4).
- `CASE 5` invariance, correctly justified: the scan state is an `eps = 1e-8`
  perturbation, so every product of two perturbations is `O(eps^2) ~ 1e-16`,
  invisible at the case's `1e-5` spread tolerance — the pins hold because of
  the *order of the state*, not because matched alpha makes the forms equal
  (with `S_L = 0.4` on, they are not equal; §1.4). Any movement beyond
  roundoff is a finding.
- The Stefan case's numbers *will* move at the aliasing level; they are
  re-derived with margins (never loosened), and the movement is the point.

## 5. The variable-mobility instantiation (stage 2)

The generated `gp_varmob` transport is the same class, already documented
(§0). The conversion is mechanical once the interface exists:

```
density:   n_c = - D_ref * lap c
flux:      J_c = M(phi) * grad mu(phi, c)
```

(`grad mu` per axis from the same chain-rule partials the kernel already
computes for `grad M . grad mu`.)

**The test restructures this forces** (the review's catch 6 — without them
stage 2 lands a vacuous check):

- `test_m3_varmob` CASE 2's kernel-vs-`density_of` comparison **splits**:
  the density pins `-D_ref * lap c`; the flux components pin the analytic
  `M(phi) * (mu_c d_c c + mu_phi d_c phi)` (all pieces already exist in `fx::`
  and the `*_of` transcriptions).
- CASE 4's conservation identity (`mean(c)^1 - mean(c)^0 == dt * mean(n_c)`)
  becomes **0 = 0 and vacuous** post-conversion — both sides are zero
  regardless of the flux's correctness. It is **replaced** by the structural
  check `|delta mean(c)| <= 1e-14` in the style of the same file's
  constant-path leg, which has independent teeth.
- The result note text (`r.note`) mentioning the old identity is updated.
- **Doc sync**: `AGENTS.md`'s varmob conservation-caveat sentence ("measured,
  not assumed") and `docs/DESIGN_M3_VARIABLE_MOBILITY.md`'s §8 caveat go stale
  in stage 2; both are updated to record the structural fix (the comment
  quoted in §0 becomes the history, not the present tense).

**The codegen criterion, stated checkably** (the review's catch 7): the gate
(`scripts/check_codegen_baseline.sh`) is a per-file sha256 manifest, not a
line diff. The claim is: **only the two `free_energy_gp_varmob.{h,cxx}`
hashes change; every other entry is identical.** "Added lines only" is the
rule for *adding* a model; this **modifies** one — removals from the density
expression are expected and part of the intended delta. The re-record carries
its reason in the commit.

## 6. Re-validation matrix

| Gate | What must hold | What may move (and how it is defended) |
| --- | --- | --- |
| `thermal.phase_field` CASE 2 | the density half (`n_H == -A lapH`), the flux components (`J_c == alpha gT_c`), the analytic bridge | **REWRITTEN in the same commit** (§4a); a failure here is a bug, not a finding — treating it as a "finding" is the failure mode this row exists to prevent |
| `thermal.phase_field` CASE 1, 3, 4 | the algebraic relaxation identities (form-invariant) | nothing expected; movement is a finding |
| `thermal.phase_field` CASE 5 | the trajectory-vs-`expm` ratios (scan state, `eps = 1e-8`) | roundoff only, justified by the `O(eps^2)` argument (§4), not by form equality; movement is a finding |
| `stefan.validation` | the machinery checks (D5 conservation audit, integrated latent bookkeeping, front tracking) | D1/D3/D4/D5 numbers re-derived with margins; **measured at stage 1: the D5 movement is +6.7e-8 rel (the D-DEMO-2 prediction is refuted on this resolved fixture — the DC was already negligible; see §10/§2)**; CASE 1 runs `alpha_a = alpha_b = 0` — the flux is identically zero there, form-invariant; wall-time watch (measured 91.25 s in-suite, 13x inside TIMEOUT 1200) |
| `latent_stability` | the 2x2 criteria (continuum algebra — form-invariant) | the file is continuum-only plus **printed constants** ("MEASURED (test_stefan_probe.cxx)", the audit's own flagged pattern): the `L_phi = 3/10/30/100` outcomes are **re-measured with `test_stefan_probe`** and the recorded lines updated if anything moves. The probe's `SplitModel` subclasses `ThermalPhaseField` and calls the parent's `explicit_rhs`: post-conversion the parent density is `-A lapH` and the transport arrives via the inherited `flux_density` — its semantics survive, stated because it is the only external consumer of the model's `explicit_rhs` contract |
| NEW `thermal.flux_conservation` | D-DEMO-1/1b/2/3 (§2) | new pins from measurement |
| `examples/04_coupled_thermal` + its Python mirror | the only place outside `tests/` that *steps* the converted model | must still run; the mirror is rot-checked by `examples.python_smoke` |
| `m8.binding_contract` (thermal case) | surface-only (`name`/`n_fields` — unaffected) | nothing; stated so the matrix is complete |
| everything non-opting | the null-path byte-identity (§3) | covered as a class by the m1/m2 serial anchors, `m8.serial_equivalence`'s HEX anchor and `codegen.baseline_identical`, not enumerated |
| `m3.varmob` (stage 2) | the varmob equilibrium/dynamics | the residual pin moves to structural zero with before/after evidence; CASE 2 splits, CASE 4 is replaced (§5) |
| `codegen.baseline_identical` (stage 2) | only the two `gp_varmob` hashes change; every other entry identical | the intended re-record, reason in the commit |

## 7. Decisions (the review confirmed D1-D7 as amended; D8 added)

- **D1** The flux hook is per-field opt-in (the per-field precedent is
  `conserves_mass(int field)`; `has_source()` is per-model — v1 cited the wrong
  precedent); default false; the non-opting path is byte-identical (pinned by
  the existing bit-exact gates).
- **D2** `has_flux(a) == true` on a model without `needs_gradients()` is a loud
  construction refusal (the flux needs the derivative view).
- **D3** The flux contract, three details settled: the buffer layout is the
  full `a * dim + c`; the flux is added **after** the `P_a` multiply and is
  **not** subject to `P_a`; the per-component dealias runs before the `i k_c`
  multiply (equivalent — the mask commutes with the symbol — stated once).
- **D4** The thermal reference split (`A * lap H` implicit + subtraction
  explicit) is preserved exactly; only the `div(alpha grad T)` content moves.
- **D5** The demonstration is its own gate binary `thermal.flux_conservation`;
  it **permanently carries the in-test expanded-form assembly** (the m4
  negative-control pattern) so the old failure remains demonstrable after the
  conversion, plus the operator-level resolved-grid leg and the matched-alpha
  invariance.
- **D6** The varmob conversion rides the same change (stage 2), landing as a
  **separate commit** after stage 1's re-validation closes (stacking the
  thermal re-derivations and the codegen re-record in one commit is what the
  baseline discipline exists to prevent); if stage 1's aftermath forces an
  interface change, the baseline re-records again, with its reason.
- **D7** **In production models**, thermal and varmob are the only
  variable-coefficient transport paths; a future one converts with its own
  fixture under this note's rules. `tests/test_m3_varcoeff.cxx`'s
  `VarCoeffModel` is a third instance and **stays expanded by record**: it pins
  the framework's derivative machinery and the expanded assembly against an
  independent closed form, and converting it would move its pins for no gate
  benefit. D7 says so explicitly so a consistency pass does not "complete" the
  conversion.
- **D8** `flux_density` is a **non-pure** virtual with a throwing default, so
  non-adopting generated models stay source-identical (the stage-2 containment
  claim's mechanical basis).

## 8. Rollout

1. **Stage 1**: the interface (§3), the `ThermalPhaseField` conversion (§4),
   the CASE 2 rewrite (§4a), the new gate (§2), the `thermal.*`/`stefan`/
   `latent_stability` probe re-validation (§6), the docs.
2. **Stage 2**: the codegen-driven varmob conversion (§5) + its test
   restructures + the codegen baseline re-record + the doc sync — separate
   commit.
3. **Stage 3** (record): the audit finding F02 closes in
   `docs/CODE_AUDIT_2026-10-18.md`'s resolution log with the measured
   before/after.

## 9. Open questions carried forward

- **O2** `flux_density` naming; the `FieldDerivatives` view is reused as v1
  proposed (the review did not object).
- **O3** The flux cannot be offered to non-derivative models (it needs at least
  first derivatives) — recorded as a non-question for the record.
- **O4** The density-path truncation of the linear reference term
  (`-A lap H` dealiased like any density) is pre-existing and benign for the
  band-limited state (the derivative pipeline feeds it the already-dealiased
  spectrum); the real pre-existing oddity is that the reference cancellation
  holds only below the cut. Flagged as a candidate follow-up audit item; this
  note does not touch it.
- **O5** Stage 2 stays "now", constrained by D6's landing rule.

## 10. Executed outcome — stage 1 (2026-10-18)

Landed in one lane, test-first: `Model::has_flux`/`flux_density` (non-pure,
throwing default, the `a*dim+c` layout, post-`P_a`), the integrator's
spectral-divergence assembly (opt-in buffers; per-component dealias then the
global-index `i k_c`; additive into `nhat_`, ABM-safe), the `ThermalPhaseField`
conversion (density `-A lap H`; flux `alpha(phi) grad T`), the CASE 2 rewrite,
the new `thermal.flux_conservation` gate, and the re-validation.

**The gate's permanent pins (all margins measured):** the in-test expanded-form
assembly reproduces the audit's number at Nx=24 — `0.288` computed vs
`0.28799999999999787` audited, err 5.9e-15 — and collapses to roundoff at
Nx=48/96; the flux-assembled operator matches the analytic `div(alpha grad T)`
at 5.4e-13 against `1e-12 * max|div|` (119x margin) at Nx=96; the solver's
`mean(H)` drift is `1e-18 .. 3.4e-17` (292x .. 8600x inside the 1e-14 pin) —
the structural zero, demonstrated. The pre-conversion capture shows the old
failure exactly: first-step drift `dt * 0.288` (measured
`0.002879999999999970` vs `dt * 0.288 = 0.0028799999999999997`); over 10 steps
`8.10e-3`, NOT `10 * dt * 0.288` — the folded source decays with the mode it
rides. The CASE 2 rewrite pins `n_H == -A lap H` EXACTLY, the flux components
at 2.2e-16/0, and keeps the analytic bridge at 4.4e-16; the latent
discrimination (the `lap H` vs `lap T` gap, 0.268517) is pinned as its own
tooth. Matched-alpha + `S_L = 0` agrees at roundoff (D-DEMO-3); the D2/D8
refusals fire.

**Measured deviations from the note, all recorded:**

1. **D-DEMO-2's prediction is refuted** (see §2): the Stefan D5 residual moved
   by +6.7e-8 rel, not improved — on the resolved Stefan fixture the folded DC
   was already negligible, so there was nothing to remove. Consistent with
   §1.3's scoping; the prediction was over-general.
2. **The F01 3D gate's anchors were re-recorded** (movement 6.5e-6 .. 2.8e-2
   relative — the corrected flux changes the coupled `phi <-> H` trajectory),
   and its enthalpy-drift pin was tightened 1e-3 -> 1e-12 (measured 1.1e-15 /
   1.4e-16 at np=1/4): the 3D gate is now a second structural pin on F02. The
   F01 tooth itself is unchanged.
3. **The latent probe's `L_phi = 10` diagnostic line moved** (0.72 -> 0.672);
   all four stability verdicts are unchanged.
4. `test_thermal_phase_field` CASE 1/3/4/5 are pin-identical apart from print
   noise — CASE 5's roundoff-only expectation (§4) held exactly. No tolerance
   was loosened anywhere. `examples/04_coupled_thermal` runs rc=0 with mean-H
   drift -1.0e-15. The flux costs are negligible (gate 0.21 s; the added
   transforms leave `stefan.validation` 13x inside its timeout).

**Integration evidence:** the full default suite is **144/144** (103 serial +
41 mpi; the new gate included), touched TUs warning-clean, Doxygen PASS. Stage
2 (varmob + codegen) follows under D6.

**Stage 2 executed outcome (2026-10-18).** The generator now emits the flux
hook for declarations whose mobility mentions fields: `n_c = -Dref lap c` plus
`J_c = M(phi)(mu_c grad c + mu_phi grad phi)` per axis; the constant-mobility
path is BYTE-IDENTICAL (the baseline re-record moved exactly the two
`free_energy_gp_varmob` hashes; the other 14 declarations' hashes unchanged),
and the codegen re-triggered purely by the generator's mtime dependency.
`test_m3_varmob` was restructured per the catch-6 spec: the density is pinned
EXACTLY (tolerance 0), the flux components against independently transcribed
closed forms (`tol = 1e-12*scale + 1e-14`), the old conservation identity is
demonstrated as `0 = 0` (1.1e-15 vs 2.9e-20) and replaced by the structural
gate `|delta mean(c)| <= 1e-14`; three non-vacuity checks keep the pins
honest. The measured outcome: `m3.varmob` green with mass drift `1.1e-15` and
`m3.report`'s `sp03_variable_mobility` row `pass` (`error_Linf = 2.08e-17`);
`m3.varcoeff` and `m3.reference_split` pin-identical; `m3.*` 12/12. Recorded
finding: the conversion RETIRED an incidental transcription tie — the old
mean identity was nonlinear in the derivatives and had caught a wrong
hand-transcribed `lap c` at 3.7e-6; under the flux form a zero-mean
transcription error no longer shifts the mean, so that class is recorded at
the site and in the M3 note, with the framework's derivative production
remaining gated by `m3.varcoeff` (green). The M3 design note's §8 converged
(conservation rewritten as HISTORY + the structural fix).
