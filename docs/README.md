# Documentation index

Which document is authoritative for what. Read in this order.

| Document | Authority | Status |
|---|---|---|
| [`../AGENTS.md`](../AGENTS.md) | Orientation. Measured environment facts, build/test commands, the gotchas that cost real time, and the enforced code patterns. Start here. | live |
| [`DEVELOPMENT_PLAN.md`](DEVELOPMENT_PLAN.md) | **The implementation contract.** Milestones M0–M8 with numbered exit checks, the locked decisions, and the numerics. If code and this document disagree, one of them is a bug. | live |
| [`THEORY_FFT.md`](THEORY_FFT.md) | The Fourier spectral layer: DFT conventions and the signed-mode ordering, why diagonal operators are exact, the r2c half spectrum (Nyquist rule, x-never-split invariant, rank ceiling, the heFFTe input-clobber hazard), MPI pencil reshapes, dealiasing, Parseval/Lyapunov weights. | live |
| [`THEORY_PHASE_FIELD.md`](THEORY_PHASE_FIELD.md) | The phase-field models and their time integration: CH / multi-OP AC / grand-potential KKS / thermal / fission gas, the stabilized semi-implicit scheme vs ABM, the reference split for variable coefficients, flux-divergence conservation. | live |
| [`THEORY_HOMOGENIZATION.md`](THEORY_HOMOGENIZATION.md) | Homogenization theory: the Lippmann–Schwinger fixed point, WillotFD vs classical Green operators, the derived harmonic face rule, Anderson, the M4/M5 cell problems, the M6 composite pipeline, voxel input. | live |
| [`IMPLEMENTATION.md`](IMPLEMENTATION.md) | Implementation guide: module map, file/license conventions, build and test, the verification philosophy, I/O/checkpoint/Python/coupling summaries. | live |
| [`PHILOSOPHY.md`](PHILOSOPHY.md) | How and why the project is built this way: gates-over-trust, kernel-vs-callable comparisons, same-bookkeeping references, loud collective-safe refusals, docs-as-record, measured environment, licensing, standing rules. | live |
| [`HEFFTE_LIMITATION.md`](HEFFTE_LIMITATION.md) | The `np` ceiling, measured, plus the two residual gaps it leaves: `.pvti` cannot yet write a two-axis decomposition, and 2D stays capped at `min(Nx, Ny)`. | live, gaps open |
| [`PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md`](PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md) | Detailed performance implementation plan: baseline/profiling first, persistent joint-pore and heat workspaces/plans, constitutive/face caches, fused Jacobian and communication reduction, separately gated solver/timestep changes, shared spectral/kernel/Anderson/I/O work, and conditional GPU/AMR studies. Includes dependencies, cache lifetimes, rollback/restart requirements and acceptance gates. | **P0-P4b, P5 fused-block/frozen-row slice and first P7 packed-Schur slice implemented in `perf/pore-core-2026-11-17`**; smoke `.vti` byte-identical, focused `bc.*`+test6 33/33; 200-step long-case pilot **1.258x** against the exact 10k-run binary (full 10k candidate run pending); full P5 halo-only storage, P6 and P8-P12 planned |
| [`DESIGN_M3_GRAND_POTENTIAL.md`](DESIGN_M3_GRAND_POTENTIAL.md) | M3 design note. What grand-potential needs from the `Model` interface and the free-energy schema, the matched-susceptibility restriction that makes the μ operator exactly diagonal, the deliberate non-goals, and the layered validation strategy. | **approved**, decisions in §7 |
| [`DESIGN_MOBILITY_CEILING.md`](DESIGN_MOBILITY_CEILING.md) | Design note for the thermal/phase-field mobility ceiling. Revision 2. Separates the two observations (racing at `L_phi=3`, NaN at `>=10`), gives three candidate mechanisms, withdraws the first draft's saturation argument (a saturating two-leg gain predicts the same saturation) and its `P=4.2` numbers (the mobility relation is invalid at that drift number), and specifies E1a/E1b/E1c plus a direct linear test, to run BEFORE any scheme change. | **resolved by revision 6**: the ceiling was the latent SIGN (see `DESIGN_THERMAL_LATENT_SIGN.md`); the sections are kept as the record of the investigation |
| [`DESIGN_THERMAL_LATENT_SIGN.md`](DESIGN_THERMAL_LATENT_SIGN.md) | The latent-heat sign defect: `enthalpy()` carried `+S_L h(phi)` where the internal energy requires `-S_L h(phi)`, so freezing cooled the system and closed the positive feedback documented as the "mobility ceiling". Derivation from the model's own free energy, three independent confirmations (the adiabatic run, the Stefan jump condition, the commit that slipped), the exact fix, the blast radius, and §10's executed outcome (probe stable at `L_phi = 100`; the Stefan case's NEW open item is a front stall, measured). | **fixed, gates re-pinned**; §10 records the outcome and the remaining open item |
| [`DESIGN_M3_VARIABLE_MOBILITY.md`](DESIGN_M3_VARIABLE_MOBILITY.md) | SP-03 design: variable mobility `M(phi)` in the grand-potential model. The structural fact that the correction cannot ride the existing density (`P_c = -k^2` would apply a Laplacian to it), the two code paths, and why the pointwise form agrees with the exact form only to the DISCRETISATION level, which is why the pinned constant-M gates stay closed and the variable path is additive. | **implemented and gated** (`m3.varmob`); §8 records the outcome and the two things the gate caught |
| [`DESIGN_M8_PYTHON.md`](DESIGN_M8_PYTHON.md) | M8 design note. The Python interface: the in-process SPMD embedding decision, the transfer layer (`set_field`/`gather`), the shutdown contract (strict explicit finalize, best-effort atexit, ownership-based), the type surface, and the per-gate validation references. | **implemented and gated** (`m8.*`); §8 records the outcome, the §4.4 amendment and the four defects the gates caught |
| [`DESIGN_M4_HOMOGENIZATION.md`](DESIGN_M4_HOMOGENIZATION.md) | M4 design note. The scalar steady thermal cell problem as the Green-operator pilot: the Willot FD operator (derived, with the half-cell phases), the harmonic-face rule *derived from the laminate exactness* (not taste), the physical wave-number bookkeeping (operator AND monitor, the pixel-unit monitor was a bug on anisotropic grids, see the §10 postscript), no dealiasing, Anderson with global reductions, the pre-registered gate table with teeth, and the split placement (`thermal/` for M4, `mechanics/` reserved for M5, the shared Anderson in `core/`). | **implemented and gated** (`m4.*`); §10 records the measured outcome, the pinning and the six review catches |
| [`DESIGN_M5_ELASTICITY.md`](DESIGN_M5_ELASTICITY.md) | M5 design note. The steady tensor cell problem: the voxel-centred interface sampling (derived, the v3 theorem: zero interface corrections, the harmonic-face structure REJECTED), the structural Green-operator assembly (the naive (1/4)-stored form wrong by 2x on every shear column), the kind-independent monitor (the laminate PROVABLY cannot referee the eq. (24) transposition class), the D10–D14 MGIS design (materials/, the optional CMake link, OFF means nothing, the borrowed-buffer adapter contract, the s0/s1 restart discipline), the pre-registered gate table with its refutations RECORDED (the checkerboard v1 → the v2, the contrast saturation re-pin, the Newton v1 implementability, the sign record), and the `homogenization/` umbrella amendment (D1). | **implemented and gated** (`m5.*`, plus `mgis.adapter_contract` and the five MGIS/nonlinear gates under `ALOUETTE_WITH_MGIS=ON`); §10 records the executed outcome, the measured headline numbers and the ten review catches |
| [`DESIGN_M6_PIPELINE.md`](DESIGN_M6_PIPELINE.md) | M6 design note. The microstructure → effective-properties pipeline: the post-hoc contract (the phase field drives the properties, never the reverse; the solvers unchanged as solvers), the rank-one laminate composite voxel (the coexistence pair + the lever rule, R1: the naive `[0,1]` reading is the M3-kernel failure class, and the spectral normal, NO halo), the four scalar maps measured against the DERIVED order, the two must-fix review catches (R1 the coexistence pair; R2 the HS envelope that fails its own first run on the graded mapped field), the measured claim shape (a constant-factor improvement, not a higher convergence order, not fewer iterations, and the map-vs-map iteration move, the R6 record), the deferred thermal tensor (a voxel-centered thermal variant, a new scheme), and BM4's complete deferred specification (appendix A). | **implemented and gated** (`m6.*`, six gates, both trees); §10 records the executed outcome (the factors 13.99/8.50 against the ≥2× floor, the three-way `C*` agreement at 1.5e-16), the review and implementation catches |
| [`DESIGN_VOXEL_INPUT.md`](DESIGN_VOXEL_INPUT.md) | The voxelized-microstructure input (the Mérope path **and the grayscale-PNG path**): both formats specified byte-by-byte from their sources (every fact cited), the frozen API (`read_structure`, `read_png_gray`, `PhaseMap`, `fill_local`), the refusals, the fixture-provenance discipline (hand-authored bytes, validated by the real VTK legacy reader and by PIL respectively), and the Python-exposure amendment (§10: the bound surface, D9–D12, the slice-proof gate). | **implemented, gated and bound** (`voxel.*`); §11 records the executed outcome, §12 the PNG amendment and its measured outcome |
| [`DESIGN_R2C.md`](DESIGN_R2C.md) | The Hermitian r2c half spectrum for the FFT layer: the two `FftBackend` kinds (r2c default since 2026-11-09, c2c one flag away via `FftKind`), the x-never-split invariant that keeps `SpectralGrid` unchanged, the `(Nx/2+1, Ny, Nz)` outbox, the Hermitian Parseval weights (never double the Nyquist column), the recomputed rank ceiling, the heFFTe 2.4.1 facts (r2c API, `scale::full` on the real count, issue #88), the pre-registered gate table and worth-it bar. | **implemented and gated** (`fft.r2c_*`, `r2c.*`, `m4.r2c_*`, `m6.r2c_normal`, `m2.r2c_*`; verificator PASS on lane A); §10 records the executed outcome and the default-flip verdict |
| [`DESIGN_PORE_MIGRATION.md`](DESIGN_PORE_MIGRATION.md) | The pore-migration port, M-a onwards: the PoroMigration `2D_amr/test1` thermal-coupled case restated in the spectral convention (the AC source's two concentration differences and the key collision that implements them, the two-parabola constitutive law and its exact inverse), the three-field layout `(phi, T, rho)` and why `rho` is evolved rather than `psi`, the term-by-term hook map with the flux form and the `D_ref = D_v/2` split, the periodic translation of the FEM Dirichlet data (a frozen smooth `T0(y)`), the AMR-to-uniform grid arithmetic, the measured stiffness numbers and the linearisation, the G0-G9 gate table, the affine held-gradient mode (`PoreGeometryLayout`, the thermodynamics at `Theta`, the seam-isolation comparison and why its original budget claim is UNRESOLVED), and the file map of M-a to M-d plus the affine phase. | **M-a..M-d plus the affine held-gradient mode implemented and gated** (33 `pore_migration.*` gates; M-d closed 2026-11-11 with the design review ora-1 in two rounds BEFORE implementation and the implementation review ora-2, incl. fix-9's faithful `psi`->`rho` transform, fix-10's full `rho_phi` derivative, and M-d's `T` equation + the `(rho_T - theta_ref) d_t T` source; G5's laminate slope ratio measured at 1.1e-7 relative; the affine mode (§11 item 10) added 2026-11-11: G7-G9 + the rank trio + the two MPI refusal regressions (`affine_{global_3d,collective}`); the seam gate's matched-time numbers are explicitly amended regression checks and its full-interface budget claim is UNRESOLVED; suite 226/226 at the M-d close, before phase 1 and the subsequent eleven additions) |
| [`DESIGN_THERMAL_FLUX_TRANSPORT.md`](DESIGN_THERMAL_FLUX_TRANSPORT.md) | The F02 remediation design: the thermal transport in flux-divergence form (conservation exact by construction, the divergence's k=0 is zero for any aliasing in the flux), the optional per-field `Model::has_flux`/`flux_density` hook (non-pure, throwing default, post-`P_a` contract), the thermal instantiation with the mandatory CASE 2 rewrite, the variable-mobility stage 2 (with its test restructures and the codegen containment criterion), the permanent in-test expanded-form assembly that keeps the old failure demonstrable, the operator-level resolved-grid leg, and the re-validation matrix. | **fully landed (both stages, 2026-10-18; §10 records the outcome incl. the refuted D-DEMO-2 prediction and the stage-2 varmob conversion); campaign landed (146/146 default / 152/152 MGIS)** |
| [`DESIGN_AAGESEN_UO2.md`](DESIGN_AAGESEN_UO2.md) | The fission-gas contract: the Aagesen et al. (2019) model as read off the original (the switching weight, the barrier with its ONE scalar coefficient multiplying the whole bracket, the grand-potential thermodynamics, the conservative inventory form), the source verification against Kim et al. (2022) AND against the 2019 original, the stage-by-stage gate list, and the stage-2 amendments (the fixed-mu versus fixed-c identity, the refusal surface, the Q = 0 collective requirement). | **stages 1-5 implemented and gated** (`fission_gas.*` in the default suite); stage 6 open |
| [`DESIGN_STAGE4_INTERFACE.md`](DESIGN_STAGE4_INTERFACE.md) | The stage-4 interface design and outcome: the source re-read that corrected the barrier, the exact gamma = 3/2 planar solution, the general-gamma geodesic reference, the bubble-on-a-grain-boundary Gibbs-Thomson closure, the dihedral angle, the width convergence, and the measured numbers. | **implemented and gated** (`fission_gas.interface`, `fission_gas.bubble_gb`) |
| [`DESIGN_STAGE5_MULTID.md`](DESIGN_STAGE5_MULTID.md) | The stage-5 design: 3D/MPI decomposition equivalence, the one-plane slab, the checkpoint/restart coverage for the five-field model, the CLI registration, and the landing record of the Python binding and its gate coming early (with the example that needed them). | **implemented and gated (2026-10-30)**: `fission_gas.three_d`, `rank_invariance_{1,2,4}`, `checkpoint`, `cli`, plus the early `fission_gas.python` |
| [`DESIGN_FISSION_GAS_PDE.md`](DESIGN_FISSION_GAS_PDE.md) | The stage-3 design for the fission-gas model: the hook-by-hook wiring (the flux-divergence transport, the production in the density path, the reference split), the unit and scale convention, the review outcome, the measured hot path, and the stage-3 gate list with what it does not close. | **stage 3 landed** (the model in the core, the gate in the default suite); the performance pass and stage 6 open (stages 4 and 5 landed, the CLI included) |
| [`DESIGN_SLOTH_COUPLING.md`](DESIGN_SLOTH_COUPLING.md) | The SLOTH / alouette double-scale (FE²) interface: the two lanes (thermal homogenization of an evolving spinodal microstructure; intragranular fission gas against SLOTH's intergranular `test1`), the verified integration surface on both codes (SLOTH's coefficient callback cannot see the element or quadrature point, the `MfemCoefficient` direction, the H1-only property fields; alouette's host-owned-MPI `Runtime` and the M4 unit-load contract), the C ABI, the material-point map and the pre-step manager (why the micro solve is not inside the assembly), the additive SLOTH hook (R2) vs the kernel-free field route (R1), the OpenMPI 5.0.10 unification measured as concretizable, the licensing consequence (the combined work is GPL-3.0-or-later), and the staged gates S0-S5. | **S0-S3b all CLOSED** (exit records in its §6: S0/S1 2026-10-23, S2/S3 2026-10-24, S3b 2026-10-25, S3a 2026-10-26; ABI v2 frozen); the alouette side (ABI header + `t.*` gates + this note) was merged into `main` on 2026-10-30 from branch `sloth-coupling`; the FE² driver app lives in the separate `guepier` repo, which pins alouette `d6a8790` / ABI v2. S4 (Lane F) remains blocked on its re-scope |
| [`DESIGN_SLOTH_COUPLING_TEMPERATURE.md`](DESIGN_SLOTH_COUPLING_TEMPERATURE.md) | The Lane T temperature amendment (2026-10-22, council-reviewed and must-fix-folded 2026-10-25): the three selectable cases (T0 the mandatory baseline; T-lambda, declared phase-conductivity laws `lambda_i(T)`; T-feedback, the Arrhenius effective clock on the unchanged source-free CH), the ABI v2 case matrix with the T0 preservation requirement, the admissibility and transactional-refusal discipline, the lagged schedule with the frozen-coefficient tangent and the k = 1 resolve cadence, the dual-clock restart contract with heterogeneous per-point clocks, the physical scale-separation screen with its committed artifact and mechanical mechanism-only label, the nine proposed gates, the claim-to-gate matrix and the S3a/S3b staging. | **EXECUTED** (S3a 2026-10-26, S3b 2026-10-25; exit records in `DESIGN_SLOTH_COUPLING.md` §6); supersedes the temperature-independence of `DESIGN_SLOTH_COUPLING.md` sections 1.1/3.2-3.3/3.5/3.7/4/6 for its cases; T0 remains the baseline |
| [`AUDIT_FFT_AND_PHYSICS.md`](AUDIT_FFT_AND_PHYSICS.md) | Physics / FFT / deployment audit. Reproduced baseline, the FFT conventions, and the F1–F5 findings. | F1–F5 closed |
| [`AUDIT_2026-11-09.md`](AUDIT_2026-11-09.md) | Independent code audit against commit `8903118`, written as an implementation brief: twelve findings (A01 to A12) with location, mechanism, measured evidence, required fix and the check that must pin it, plus the implementation order and the coverage limits. Every finding was missed by the suite at the baseline commit. | **findings implemented** in `c40f79d` through `3648270`; see the resolution ledger and coverage plan rows below |
| [`PLAN_AUDIT_2026-11-09_COVERAGE.md`](PLAN_AUDIT_2026-11-09_COVERAGE.md) | Action plan for audit §16: evidence reconciliation, real-MGIS MPI failures, local versus external coupling coverage, independent fission-gas reference review, controlled performance measurements, hardware blockers and documentation accuracy. Records the post-fix evidence and the stale audit status above. | **executed 2026-11-10**; P0/P1/P3/P4 closed with durable evidence, P2 partial (ABI and runtime pass, exact scalar goldens blocked at last ulp), P5 hardware-blocked |
| [`PLAN_AUDIT_2026-11-09_REMAINING_WORK.md`](PLAN_AUDIT_2026-11-09_REMAINING_WORK.md) | Handover plan for the remaining locally feasible work after the first verification pass: P4 protocol and timing triage, P2 guepier revision-pair validation, final-suite chronology. | **executed 2026-11-10**; outcomes in the audit execution update and the evidence tree |
| [`AUDIT_2026-11-09_RESOLUTION.md`](AUDIT_2026-11-09_RESOLUTION.md) | Dated resolution ledger for A01–A12: closure commits, recorded regression checks, saved post-fix suite totals with their volatile-log limits, P1 verification, P2 local claim map and external result, P3 reference and review records, P4 performance report, and remaining qualifications. | recorded 2026-11-10; final post-fix suites 204/204 default and 216/216 MGIS; P2 partial; does not rewrite the historical audit |
| [`evidence/audit_2026-11-09/MANIFEST.md`](evidence/audit_2026-11-09/MANIFEST.md) | Durable index of the audit evidence logs and lane manifests (`p4/`, `p2/`, `final_postfix/`) with sha256 pins. | current 2026-11-10; uncommitted with the rest of the audit work |

## How the documentation is organised

The [non-periodic BC implementation handoff](HANDOFF_NONPERIODIC_BC.md)
specifies the opt-in mixed-boundary heat and pore solver: cell-centred
finite volumes, DCT-II/DST-II reference inverse, distributed transforms,
boundary heat budgets, coupled histories, regression gates, and source-audit
blockers. Grid, transforms, steady heat and the staggered coupled pore driver
with CLI/checkpoint/output are implemented. Native Python bindings and
[example 18](../examples/18_boundary_pore/README.md) are specified by
[`DESIGN_BOUNDARY_PORE_PYTHON.md`](DESIGN_BOUNDARY_PORE_PYTHON.md), implemented
and checked at np=1/2/3/4 (45 focused checks pass; no overnight run); physical
reference validation remains open. The [2026-11-16 status and reference-branch comparison](
STATUS_NONPERIODIC_BC_2026-11-16.md) records the distributed implementation checks,
the updated PoroMigration `dev-ci-11_26` target, and what is not yet equivalent.
The [SLOTH pore-alignment roadmap](ROADMAP_PORE_SLOTH_ALIGNMENT.md) gives the
remaining dependency-ordered work packages, deliverables and acceptance gates:
reference freeze, initialization, implicit evolution, diagnostics, cross-code
comparison, convergence, measured performance and user-facing delivery.
The [discrete-match audit](DESIGN_PORE_TEST5_DISCRETE_MATCH.md) is its W02
deliverable: the reference's assembled residuals and evaluation states, the
term-by-term comparison with the boundary driver, the `theta` trial-`psi`
finding, and the fixture decisions (`rhos_tilde`, mobility, geometry) that
block the first comparison run. Its verification record (§9) corrects the
first report's sign, linearity and boundary claims; reproducible evidence
is in `evidence/pore_sloth_alignment/w02_verify/`. It is a source/algebra
audit, not a numerical cross-code result, and the assembly-path sweep remains
  unexecuted.

The user subsequently selected **test6**, not test5, as the reference.
[`DESIGN_PORE_TEST6_DISCRETE_MATCH.md`](DESIGN_PORE_TEST6_DISCRETE_MATCH.md)
is the corresponding source/algebra audit: joint `(phi,psi)` residual and
four Jacobian blocks, accepted-phi capacity, previous-heat temperature history,
runtime defaults and unresolved fixture decisions. Reproducible source
identity/symbolic evidence is in
[`evidence/pore_sloth_alignment/test6_verify/`](evidence/pore_sloth_alignment/test6_verify/).
This is not an executed reference comparison or an implemented monolithic
alouette solver. SLOTH builds/runs remain prohibited by user instruction.
The W03 first slice, `pore_migration.test6_terms`, checks the pointwise
test6 coefficients and local Jacobian terms against the model; its evidence
is in [`evidence/pore_sloth_alignment/w03_terms/`](
evidence/pore_sloth_alignment/w03_terms/).
The completed alouette-only spatial probe/export/comparator tooling is
specified by [`DESIGN_W03_TEST6_PROBE.md`](DESIGN_W03_TEST6_PROBE.md), with
four-case/four-block verification and 26 negative controls recorded in
[`evidence/pore_sloth_alignment/w03_step/`](evidence/pore_sloth_alignment/w03_step/).
Cross-code acceptance still requires reference-run data, and the production
joint Newton solver remains separate W04 work.

W04 is now implemented as the opt-in `BoundaryPoreScheme::JointTest6` path
specified by [`DESIGN_W04_TEST6_JOINT_NEWTON.md`](DESIGN_W04_TEST6_JOINT_NEWTON.md):
increment-based damped Newton, right-preconditioned flexible GMRES, all four
Jacobian blocks, accepted-phi capacity, previous-heat history and raw-rho
reconstruction. `LaggedV1` stays the byte-identical default. Verification and
the fixed-time timestep/rank/cost study are in
[`evidence/pore_sloth_alignment/w04_joint/`](evidence/pore_sloth_alignment/w04_joint/).
The long moving-pore demonstration is exploratory and is specified separately
by [`DESIGN_PORE_JOINT_DEMONSTRATION.md`](DESIGN_PORE_JOINT_DEMONSTRATION.md);
it is not a reference or physical validation. The executed 200×400 run
(24×2, `dt=2.5e-9`, 20,000 steps to `5e-5 s`) moved the reflected contour
`14.15 µm` downward with area `-0.156%`, circularity `-1.52e-3` and
width/height `-2.32e-2`; record and movie are in
[`evidence/pore_sloth_alignment/joint_demo_2026-11-16/`](evidence/pore_sloth_alignment/joint_demo_2026-11-16/).

A second, longer-in-y run used a 50×200 µm box with the pore centered at
`y=100 µm`, `dt=5e-9`, 20,000 steps to `1e-4 s`, 24×2. It moved `31.79 µm`
downward (1.27 radii); width/height went `1.000 -> 0.905` (height
`52.57 µm` vs width `47.57 µm`), circularity `0.99999 -> 0.99294`, area
`-0.413%`. Record and movie:
[`evidence/pore_sloth_alignment/joint_demo_200um_2026-11-16/`](evidence/pore_sloth_alignment/joint_demo_200um_2026-11-16/).
The 50×300 µm geometry was refused by the steady-heat PCG at the verified
`1e-12` tolerance.

On 2026-11-17 the user requested extending the current y domain by 2–3×.
The selected full-pore box is **100×600 µm**, grid 400×2400. The preflight
passed at unchanged tolerances; 32×1 was faster than 24×2 with roundoff-level
field agreement. The exploratory run targets `1e-4 s` in 10,000 steps.
Current job status, pilot evidence and exact command are in
[`evidence/pore_sloth_alignment/joint_demo_tally_2026-11-17/`](evidence/pore_sloth_alignment/joint_demo_tally_2026-11-17/).
Pilot success does not imply completion of that long run.

The user then confirmed **25 µm diameter**, not radius. The 50 µm-diameter
600 µm-height run was interrupted and retained; the replacement uses radius
12.5 µm on the same 100×600 µm / 400×2400 full-domain grid. Smaller-pore
pilots passed at unchanged tolerances, with 0.121% startup displacement
sensitivity between dt `1e-8` and `5e-9`. The new job's state and evidence:
[`evidence/pore_sloth_alignment/joint_demo_d25_y600_2026-11-17/`](evidence/pore_sloth_alignment/joint_demo_d25_y600_2026-11-17/).

The [AMR test5 alignment assessment](DESIGN_PORE_TEST5_ALIGNMENT.md) records
the 2026-11-13 source inspection of PoroMigration's latest AMR test: steady
thermal solves, held-end loading, the half-pore script geometry, and the
thermal-history and periodic-source compatibility requirements. It is a
proposed verification sequence, not an implemented test5 reproduction.

The working [SI pore-onset investigation and potential-primary integration
record](PORE_ONSET_2026-11-12.md) records the example-17 long-run refusal, the
common-time timestep comparison, the initial projection discrepancy, and the
promotion of the tested alternative into `PoreMigration` as
`PoreMigrationParams::evolve_potential` (2D, frozen periodic `T`, `q_order=5`).
The formulation itself is specified by `DESIGN_PORE_MIGRATION.md`, which carries
the 2026-11-13 amendment; this note is the measurement record: what was
refused, what was measured on two meshes, what the promotion checks pin, and
what remains OPEN (long-window temporal refinement, a third spatial level, the
two displacement diagnostics that disagree, and the physical cross-validation).

Since 2026-11-09 every `.h`, `.cxx`, `.py` and `.sh` file opens with the two
SPDX/copyright lines and a minimal Doxygen header (`\file`, a one-line `\brief`,
`\author Tommaso Barani`). The design rationale lives in the `docs/` notes mapped in
this file, not in the file header. Function-level doc comments keep their full
`\param` documentation. That split is deliberate: the header is the stable record,
the notes carry why a decision was made and what was measured, and the function
docs let a reader who has only the code tell a guard apart from an accident.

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
  precisely because a comment asserted something the code no longer did.
- **History** (what was tried, what was wrong, what was retracted) is kept, and marked as history
  edited paragraph.
