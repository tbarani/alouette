# Documentation index

Which document is authoritative for what. Read in this order.

| Document | Authority | Status |
|---|---|---|
| [`../AGENTS.md`](../AGENTS.md) | Orientation. Measured environment facts, build/test commands, the gotchas that cost real time, and the enforced code patterns. Start here. | live |
| [`DEVELOPMENT_PLAN.md`](DEVELOPMENT_PLAN.md) | **The implementation contract.** Milestones M0–M8 with numbered exit gates, the locked decisions, and the numerics. If code and this document disagree, one of them is a bug. | live |
| [`HEFFTE_LIMITATION.md`](HEFFTE_LIMITATION.md) | The `np` ceiling, measured, plus the two residual gaps it leaves: `.pvti` cannot yet write a two-axis decomposition, and 2D stays capped at `min(Nx, Ny)`. | live, gaps open |
| [`DESIGN_M3_GRAND_POTENTIAL.md`](DESIGN_M3_GRAND_POTENTIAL.md) | M3 design note. What grand-potential needs from the `Model` interface and the free-energy schema, the matched-susceptibility restriction that makes the μ operator exactly diagonal, the deliberate non-goals, and the layered validation strategy. | **approved**, decisions in §7 |
| [`DESIGN_MOBILITY_CEILING.md`](DESIGN_MOBILITY_CEILING.md) | Design note for the thermal/phase-field mobility ceiling. Revision 2. Separates the two observations (racing at `L_phi=3`, NaN at `>=10`), gives three candidate mechanisms, withdraws the first draft's saturation argument (a saturating two-leg gain predicts the same saturation) and its `P=4.2` numbers (the mobility relation is invalid at that drift number), and specifies E1a/E1b/E1c plus a direct linear test -- to run BEFORE any scheme change. | **resolved by revision 6**: the ceiling was the latent SIGN (see `DESIGN_THERMAL_LATENT_SIGN.md`); the sections are kept as the record of the investigation |
| [`DESIGN_THERMAL_LATENT_SIGN.md`](DESIGN_THERMAL_LATENT_SIGN.md) | The latent-heat sign defect: `enthalpy()` carried `+S_L h(phi)` where the internal energy requires `-S_L h(phi)`, so freezing cooled the system and closed the positive feedback documented as the "mobility ceiling". Derivation from the model's own free energy, three independent confirmations (the adiabatic run, the Stefan jump condition, the commit that slipped), the exact fix, the blast radius, and §10's executed outcome (probe stable at `L_phi = 100`; the Stefan case's NEW open item is a front stall, measured). | **fixed, gates re-pinned**; §10 records the outcome and the remaining open item |
| [`DESIGN_M3_VARIABLE_MOBILITY.md`](DESIGN_M3_VARIABLE_MOBILITY.md) | SP-03 design: variable mobility `M(phi)` in the grand-potential model. The structural fact that the correction cannot ride the existing density (`P_c = -k^2` would apply a Laplacian to it), the two code paths, and why the pointwise form agrees with the exact form only to the DISCRETISATION level -- which is why the pinned constant-M gates stay closed and the variable path is additive. | **implemented and gated** (`m3.varmob`); §8 records the outcome and the two things the gate caught |
| [`DESIGN_M8_PYTHON.md`](DESIGN_M8_PYTHON.md) | M8 design note. The Python interface: the in-process SPMD embedding decision, the transfer layer (`set_field`/`gather`), the shutdown contract (strict explicit finalize, best-effort atexit, ownership-based), the type surface, and the per-gate validation references. | **implemented and gated** (`m8.*`); §8 records the outcome, the §4.4 amendment and the four defects the gates caught |
| [`DESIGN_M4_HOMOGENIZATION.md`](DESIGN_M4_HOMOGENIZATION.md) | M4 design note. The scalar steady thermal cell problem as the Green-operator pilot: the Willot FD operator (derived, with the half-cell phases), the harmonic-face rule *derived from the laminate exactness* (not taste), the physical wave-number bookkeeping (operator AND monitor — the pixel-unit monitor was a bug on anisotropic grids, see the §10 postscript), no dealiasing, Anderson with global reductions, the pre-registered gate table with teeth, and the split placement (`thermal/` for M4, `mechanics/` reserved for M5, the shared Anderson in `core/`). | **implemented and gated** (`m4.*`); §10 records the measured outcome, the pinning and the six review catches |
| [`DESIGN_M5_ELASTICITY.md`](DESIGN_M5_ELASTICITY.md) | M5 design note. The steady tensor cell problem: the voxel-centred interface sampling (derived — the v3 theorem: zero interface corrections, the harmonic-face structure REJECTED), the structural Green-operator assembly (the naive (1/4)-stored form wrong by 2x on every shear column), the kind-independent monitor (the laminate PROVABLY cannot referee the eq. (24) transposition class), the D10–D14 MGIS design (materials/, the optional CMake link — OFF means nothing, the borrowed-buffer adapter contract, the s0/s1 restart discipline), the pre-registered gate table with its refutations RECORDED (the checkerboard v1 → the v2, the contrast saturation re-pin, the Newton v1 implementability, the sign record), and the `homogenization/` umbrella amendment (D1). | **implemented and gated** (`m5.*`, plus `mgis.adapter_contract` and the five MGIS/nonlinear gates under `ALOUETTE_WITH_MGIS=ON`); §10 records the executed outcome, the measured headline numbers and the ten review catches |
| [`DESIGN_M6_PIPELINE.md`](DESIGN_M6_PIPELINE.md) | M6 design note. The microstructure → effective-properties pipeline: the post-hoc contract (the phase field drives the properties, never the reverse; the solvers unchanged as solvers), the rank-one laminate composite voxel (the coexistence pair + the lever rule — R1: the naive `[0,1]` reading is the M3-kernel failure class — and the spectral normal, NO halo), the four scalar maps measured against the DERIVED order, the two must-fix review catches (R1 the coexistence pair; R2 the HS envelope that fails its own first run on the graded mapped field), the measured claim shape (a constant-factor improvement, not a higher convergence order, not fewer iterations — and the map-vs-map iteration move, the R6 record), the deferred thermal tensor (a voxel-centered thermal variant — a new scheme), and BM4's complete deferred specification (appendix A). | **implemented and gated** (`m6.*` — six gates, both trees); §10 records the executed outcome (the factors 13.99/8.50 against the ≥2× floor, the three-way `C*` agreement at 1.5e-16), the review and implementation catches |
| [`DESIGN_VOXEL_INPUT.md`](DESIGN_VOXEL_INPUT.md) | The voxelized-microstructure input (the Mérope path **and the grayscale-PNG path**): both formats specified byte-by-byte from their sources (every fact cited), the frozen API (`read_structure`, `read_png_gray`, `PhaseMap`, `fill_local`), the refusals, the fixture-provenance discipline (hand-authored bytes, validated by the real VTK legacy reader and by PIL respectively), and the Python-exposure amendment (§10: the bound surface, D9–D12, the slice-proof gate). | **implemented, gated and bound** (`voxel.*`); §11 records the executed outcome, §12 the PNG amendment and its measured outcome |
| [`CODE_AUDIT.md`](CODE_AUDIT.md) | Code audit. §1 lists defects found and fixed; §2 lists findings with their current status. | §1 closed, §2 partly closed |
| [`CODE_AUDIT_2026-10-18.md`](CODE_AUDIT_2026-10-18.md) | Independent code audit (2026-10-18, read-only, no compile/run) of `5aa807e`: twelve findings (F01–F12; six high, six medium) plus verification-gap observations, each with its remediation sketch and the audit's acceptance sequence. Every mechanism source-verified against the tree by the maintainers; the resolution log lands here as findings close. | **all twelve findings closed (F09's parameter fingerprint deferred by record); campaign landed — 146/146 default, 152/152 MGIS** |
| [`DESIGN_THERMAL_FLUX_TRANSPORT.md`](DESIGN_THERMAL_FLUX_TRANSPORT.md) | The F02 remediation design: the thermal transport in flux-divergence form (conservation exact by construction — the divergence's k=0 is zero for any aliasing in the flux), the optional per-field `Model::has_flux`/`flux_density` hook (non-pure, throwing default, post-`P_a` contract), the thermal instantiation with the mandatory CASE 2 rewrite, the variable-mobility stage 2 (with its test restructures and the codegen containment criterion), the permanent in-test expanded-form assembly that keeps the old failure demonstrable, the operator-level resolved-grid leg, and the re-validation matrix. | **fully landed (both stages, 2026-10-18; §10 records the outcome incl. the refuted D-DEMO-2 prediction and the stage-2 varmob conversion); campaign landed (146/146 default / 152/152 MGIS)** |
| [`AUDIT_FFT_AND_PHYSICS.md`](AUDIT_FFT_AND_PHYSICS.md) | Physics / FFT / deployment audit. Reproduced baseline, the FFT conventions, and the F1–F5 findings. | F1–F5 closed |
| [`PLAN_REVIEW.md`](PLAN_REVIEW.md) | History. A closed review of the plan as it stood. Not a contract, not current. | historical |

## How the documentation is organised

The comments in the source are the primary documentation, not these files. Every `.h`, `.cxx`,
`.py` and `.sh` file opens with a Doxygen block (`\file`, `\brief`, `\author`, then the
rationale), and the rationale records *why* a decision was made and what was measured, often
including the failure that motivated it. That is deliberate: a reader who has only the code
should still be able to tell a guard apart from an accident.

Build the API docs with:

```bash
doxygen Doxyfile          # writes build/doxygen/html/ (gitignored)
doxygen Doxyfile 2>&1 | grep -i warning   # the intent is zero
```

A file header carries `\author Tommaso Barani`.

## What belongs where

- A **measured fact about this machine or this toolchain** (versions, spack quirks, the VTK
  reader's behaviour, the heFFTe segfault) goes in `AGENTS.md` if it changes how you work, and
  otherwise into the source comment at the site it affects.
- A **decision about the physics or the numerics** goes in `DEVELOPMENT_PLAN.md`, and in the
  code.
- **Anything that was measured and could regress** gets a test that pins it, plus a comment. A
  claim with no test is a claim that will rot. Several findings in `CODE_AUDIT.md` exist
  precisely because a comment asserted something the code no longer did.
- **History** (what was tried, what was wrong, what was retracted) is kept, and marked as history
  rather than deleted. The retraction in `CODE_AUDIT.md` §2.9 is worth more than a silently
  edited paragraph.
