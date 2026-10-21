# The two-round council review of the SLOTH / alouette coupling plan (2026-10-21)

Status: **closed**. Every blocking item is folded into `docs/DESIGN_SLOTH_COUPLING.md` (commit
`b913f1e`); stage S0 is approved to start under the amended contract, with the C ABI unfrozen
until S0's exit criteria are green. This record follows the house pattern of
`COUNCIL_REVIEW_FISSION_GAS_2026-10-19.md`: the question, the setup, the verdict, the resolution
log, the errata, and the seat reports VERBATIM (so a later reader can see which seat said what).

---

## 1. The setup

- **The object under review.** `docs/DESIGN_SLOTH_COUPLING.md` on branch `sloth-coupling`, at
  commit `148d487` (the plan as first written; the note itself is unchanged since). The plan
  proposes the FE² coupling: alouette called in-process at SLOTH's material points through a
  C ABI, Lane T (thermal homogenization of an evolving spinodal micro cell) and Lane F
  (intragranular fission gas against SLOTH's intergranular `test1`).
- **The preset.** Balanced: luna (OpenAI), zai-glm-5-3, mistral-large-4, deepseek-v4-pro,
  qwen3.8-max and the free seat (nemotron), each dispatched read-only with the same neutral
  question and the same reading list; a `council` synthesizer agent produced each round's
  synthesis from the six verbatim responses (the synthesizer cannot read files).
- **Round 1.** The seats could read the alouette tree but the sandbox refused every access to
  `/home/tommy/projects/sloth_trials` (`Permission denied: external_directory`). Round 1
  therefore source-verified the alouette side and correctly flagged every SLOTH-side citation
  of the plan's section 2.1 as unverified-by-it.
- **Between the rounds.** The user enabled SLOTH readability; the chair probed it with an
  explorer read (`FunctionCoefficient.hpp:45-59`; `test1`'s `TestParameters`: 5 bubbles, 44 nm
  radius, dx = 5 nm, lx = 600 nm, l_gb = 224 nm -> a 120 x 224 mesh) and re-ran the council.
- **Round 2.** The same six seats, the same neutral question plus the SLOTH-side verification
  tasks the plan's own open questions demand. The seats were NOT shown round 1's findings, so
  the two rounds are independent evidence. All six round-2 seats confirm they read both trees.
- **The chair's own verification, before adoption.** The round-1 headline finding (the
  `MPI_COMM_WORLD` hardwiring in `StabilizedSemiImplicit` and `FissionGas::guarded_cells`) was
  verified in source by the chair during round 1; after round 2 the chair spot-checked three
  of its new load-bearing claims -- the MFEM build without exceptions (so `Mpi::Init`'
  `MFEM_VERIFY(!IsInitialized())` aborts, it does not throw), the `Coefficients` by-value
  storage (the slicing constraint), and test1's swapped switching-function output names --
  and all three held.

## 2. The verdicts

- **Round 1: unanimous APPROVE WITH CHANGES, S0 only.**
- **Round 2: unanimous APPROVE WITH CHANGES, S0 only.**
- No round-1 blocker was refuted by round 2; every one was confirmed or sharpened. Two of
  round 1's open questions resolved POSITIVELY: the R2 hook chain reaches both the thermal
  residual and its Jacobian (`FourierNLFormIntegrator` derives from
  `DiffusionNLFormIntegrator` and overrides only `get_coefficients()`), and a kernel-free
  per-step interposition EXISTS (a property-shaped problem declared first in the `Coupling`).
- Round 2 also retired one round-1 risk (the dual OpenMP runtime: SLOTH's MFEM is built
  without OpenMP and links no Kokkos) and added new SLOTH-side findings round 1 could not
  make: the by-value coefficient storage, the shared Fick base, the MFEM-init abort ordering,
  test1's exact numbers and its AMR, the nondimensional macro units, the swapped output names,
  and the `spack.yaml` compiler discrepancy.

## 3. The resolution log (the amendments folded into the design note, commit `b913f1e`)

1. **Communicator isolation** (all six seats, both rounds) -> note 2.2 (the truth:
   `StabilizedSemiImplicit.cxx:90-91,527,598,614` and `FissionGas.cxx:66-70` hardwire
   `Runtime::mpi_comm()` = `MPI_COMM_WORLD`; only `ThermalCell`/`PhaseFieldMap` take a comm),
   3.2 (the corrected collective-discipline contract), 3.9 (the conditional contract), 6/S0
   (the budgeted, default-preserving plumb as an explicit alouette task), 4.5 (the new
   `t.communicator_isolation` and `t.coordinated_refusal` gates).
2. **The SLOTH integration contract** -> 2.1 (the traced chain, the by-value storage, the
   shared Fick base, the frozen tangent, test1's numbers/AMR/swapped names), 3.5 (the
   first-declared `Coupling` member as the manager; the alternatives recorded and rejected),
   3.6 (the `FunctionCoefficient` provider, `grad_diffu = 0` pinned, the Fick/Fourier
   bit-identity regressions), 3.10 (the skeleton through the REAL `Coupling` loop).
3. **The Lane T map, clock and time indices** -> 1.1 (the honesty block: one-way, the clock
   only; `lambda*` is gradient-independent), 3.2 (the config's coexistence pair, `clock_scale`,
   the seed, `n_sub`, the dt stated once), 3.3 (the clock mapping), 3.5 (the lagged pseudocode:
   freeze `lambda*(t^n)`, solve the macro, then advance), 3.7 (the mapped clock), 4.2 (the
   lever-rule map; never `h(phi)`), 4.3 (the pre-registered anisotropy bound).
4. **The analytic gates** -> 4.1 (the redefinition: the macro layered gate layers HOMOGENEOUS
   cells; the harmonic anchor stays on the micro side with `m4.laminate_2d`; the anchor is the
   flux, never the lambda-blind steady profile; the tensor promotion is an explicit named
   decision), 4.5 (`t.layered_macro`, `t.micro_laminate`, the split rank-invariance row, the
   cost row with memory).
5. **Lane F** -> 1.2 (the corrected numbers: 600 x 1120 nm at dx = 5 nm, the ctest 600 x 224;
   the RVE re-scope), 5.2 (the GB-free sub-grain RVE with an intragranular population; the
   multi-grain macro, or the labelled mechanism-only prototype), 5.3 (the sign fixed to
   opposite-sign inventory equations, volume-weighted, production counted once, the
   MassSource functional, the reservoir term as new model code with the non-uniform-state and
   NaN-prefill gates, the k-vs-dt stability gate), 5.4 (AMR disabled on the first prototype or
   a state transfer; the swapped names), 5.6 (`f.quantity_mapping`; the one-equation
   conservation row), 3.8 (the nondimensional-macro vs SI-micro mapping as an S4 deliverable),
   6/S4 (BLOCKED until the re-scope lands).
6. **The reuse promise** -> 3.2 (`set_microstructure` REBUILDS in v1; the `set_lambda`-style
   update is the recorded optimization), 8 (the warm start as the first lever; the measured
   rebuild cost; "reuse of the FFT plans" removed as a phantom lever), 3.2 (the ABI's
   `set_microstructure` semantics stated).
7. **The lifecycle and the toolchain** -> 2.4 (`py-sympy` pinned, fftw 3.3.10 pinned, the
   gcc@14-vs-cache reconciliation, the cxxstd note, the codegen interpreter), 3.2 (the explicit
   `alouette_micro_init`/`finalize`, `last_error`), 3.9 (the MFEM-first abort order, the
   `MPI_Query_thread` print, the dual-runtime retirement), 3.10 (the shared-library build, the
   MPI-labelled suite entries as the S0 gate, the `ldd` record), 6/S0 (the expanded exit
   criteria).
8. **The eight decisions** -> section 11 of the note (rewritten as the adopted answers), 2.5
   (the licence decision, the section 4 conditions, the shared-library means, the deepseek
   dissent recorded), 9 (the risks table), 10 (the not-claimed list).
9. **The corrected claims** are fixed in place at each site (the 240-600 nm figure, the
   `h(phi)` formula, the MPI surface list, the H1-only finding's scope, the "threads" claim,
   the MPI_COMM_SELF promise, the bit-exact macro claim); the residual errata are in section 4
   below.

## 4. Errata and reading notes

- **The free seat's round-2 layered arithmetic is wrong** (`diag(2, 21)`, the projection 11.5,
  the 5.75x/1.83x factors): the correct equal-fraction 2/40 values are harmonic 3.81,
  arithmetic 21, `trace/2` 12.4 -- a 3.26x error. The synthesis caught it; the note uses the
  five-seat values.
- **The seats disagree on `Coupling::execute`'s visibility** (mistral/deepseek read it
  public, openai private). The adopted manager route -- a first-declared coupling member --
  does not depend on the answer; the disagreement is recorded, not resolved.
- **Round 1's qwen seat**: its report was delivered and used in the round-1 synthesis; the
  session was cancelled afterward as superseded by the round-2 redo (lifecycle bookkeeping,
  not a defect).
- **Both syntheses** were produced by the `council` synthesizer agent, which cannot read
  files: every file:line citation below is a seat's own. The chair's spot-checks (section 1)
  are the adoption gate for the claims the amendments rest on.
- **What no seat could verify**: MFEM's `default_thread_required` value (defined in the
  compiled library, not the installed headers; S0 prints `MPI_Query_thread`), the git hashes,
  and the spack install itself (the plan's section 2.4 dry run is the concretization only).

---

# Round 1 (2026-10-21, morning; the SLOTH tree unreadable to the seats)

## Round 1: the synthesis (verbatim)

## Council Response

### 1. Consensus level and headline verdict

**Unanimous: approve with changes, for S0 only.** No seat approved the full implementation plan unchanged.

Amend the note before starting S0. Then proceed with the MPI-5 build, embedding tests, and minimal thermal ABI. Do not freeze the broad ABI or treat Lane F as ready for implementation.

The most serious finding is **deepseek and qwen's communicator bug**. The evolving micro solvers currently use `MPI_COMM_WORLD`, despite the plan promising isolated `MPI_COMM_SELF` handles. A symmetric demonstration could pass and an asymmetric material-point workload could deadlock.

### 2. Blocking findings, ranked by severity

#### 1. Micro evolution is not communicator-isolated

**Found by deepseek and qwen.** zai identified the communicator-leak risk; openai and zai independently required macro-level failure coordination.

`ThermalCell` accepts a communicator. `StabilizedSemiImplicit` does not. It constructs its FFT backend and performs reductions through `Runtime::mpi_comm()`, which returns `MPI_COMM_WORLD`. `FissionGas::guarded_cells` also uses that communicator.

Consequently, different material points can accidentally participate in the same distributed FFT or enter different numbers of collectives. A refusal can hang inside MPI before the C ABI can return an error.

**When it bites:** S3 and S4. Static M4-only tests in S2 do not establish safety.

**Required fix:**
- Thread a communicator through the integrator, FFT, reductions, checkpoints, and FissionGas validation paths.
- Preserve the existing default communicator so native callers retain their pinned behavior.
- Separately coordinate micro failures across the macro communicator before subsequent macro collectives.
- Test unequal micro-call counts and a refusal confined to one macro rank.

Deepseek would require implementation before S3; qwen would establish it during S0. **Follow qwen for S0 closure.** Communicator isolation is an architectural prerequisite, and the planned static stub cannot prove it.

This source-level call-chain evidence overrides zai's broad statement that no alouette-side claim was false and the other seats' more optimistic embedding assessments.

#### 2. Lane F's RVE definition invalidates the proposed scale split

**Found by all six seats.**

The proposed 1200 × 1120 nm example contains two grain boundaries and ten 44 nm grain-boundary bubbles. It is neither a grain-interior RVE nor smaller than the plan's stated 240–600 nm macro extent. Reusing it would also duplicate grain-boundary physics already resolved by macro test1.

**When it bites:** S4. Correct the contract now.

The seats proposed different repairs:

- **Smaller, GB-free intragranular RVE:** openai, zai, deepseek, qwen, and free.
- **A material point representing a cluster of macro elements:** mistral, because elements resolving a 30 nm interface may be too small to contain a representative bubble RVE.
- **A larger, genuinely separated multigrain macro problem:** mistral's alternative, with greater scope.

**The council's majority direction is a new GB-free intragranular RVE.** But shrinking the geometry is not proof of representativeness. Require actual RVE, mesh, and macro-variation lengths before approving S4. Mistral's objection remains open: if the hierarchy cannot be achieved on test1, redesign the macro problem or formulate the cluster coupling explicitly. Do not retain the FE² label by assertion.

The existing example remains useful for parameter provenance and implementation checks, not as the proposed geometry.

#### 3. Lane F exchange is new model work, with incomplete conservation bookkeeping

**Found by openai, zai, mistral, deepseek, qwen, and free.** qwen and free identified the missing external-source implementation.

The note does not yet define:
- Whether the exchange return value is an amount, rate, or volume-normalized rate.
- The conversion between micro site fractions, number density, and SLOTH's variables.
- The represented macro volume and quadrature weighting.
- An unambiguous sign convention.
- How production is separated from exchange.

Positive micro uptake must produce a macro sink. Production must appear once in the combined budget.

The existing FissionGas model does not supply the proposed reservoir interface. Free and qwen correctly classify this as a state-dependent density-path change, not ABI plumbing.

**When it bites:** S4.

**Required fix:** specify the PDE term and units before coding. Gate the assembled source on a non-uniform state, not merely a helper callable. Require conservation with production accounted for separately, exchange normalization, chemical-potential consistency, and a measured `k`-versus-`dt` stability study.

#### 4. Lane T has both a wrong phase map and an incompatible analytic gate

**Phase-map error found by openai.**

`spinodal_ch` has wells at −1 and +1. Applying `h(phi)` directly in the stated conductivity interpolation does not recover the intended pure-phase conductivities.

Use the coexistence-normalized fraction, `f = (phi + 1)/2`, through the existing M6 mapping contract. Threshold at `phi = 0`.

**Layered-gate contradiction found by zai, mistral, deepseek, and free.**

For the stated 50/50 laminate with conductivities 2 and 40:
- Harmonic conductivity ≈ 3.81.
- Arithmetic conductivity = 21.
- Trace projection ≈ 12.4.

The proposed scalar coefficient therefore misses the series conductivity by about **3.26×**. Time-step refinement cannot fix that.

The proposed repairs were:
- Promote the tensor branch into the analytic gate path: mistral's recommendation, also an option from zai and deepseek.
- Use a prescribed directional component for the aligned strip: free's recommendation and an option from deepseek.
- Keep the laminate micro-only and give the scalar macro problem its own consistent reference: zai, mistral, and deepseek offered variants.

**Recommend promoting the tensor path for the layered analytic tests.** Keep trace projection only for the bounded-anisotropy demonstration, with a pre-registered acceptance criterion.

Free's directional projection is valid for the prescribed aligned 1D test, but it is not a general replacement for the tensor constitutive law. It captures the longitudinal response, not necessarily the full flux vector.

Mistral also found that a source-free steady strip with fixed endpoint temperatures has a linear temperature profile independent of conductivity. **Check flux or a conductivity-sensitive transient, not the steady profile alone.**

**When it bites:** S1/S2. Fix both definitions before those stages.

#### 5. Time ordering and the SLOTH hook are not yet executable specifications

**Time-index contradiction found by openai. Hook-path concern found by openai, with re-verification required by every seat.**

The note describes both advancing the micro before macro assembly and using the old micro response during that macro step.

**Follow openai's stated lagged scheme:** freeze `lambda*^n`, solve the macro step, then advance the micro and prepare the next response. A different ordering is possible, but it must be named and tested consistently.

R2 must reach the conductivity evaluation used by the actual thermal residual and Jacobian. The note must connect its `DiffusionNLFormIntegrator` proposal to the cited `Fourier` and `HeatTimeDerivative` path.

**When it bites:** S0 integration proof and S3 evolution.

#### 6. The S0 build environment and acceptance rules are incomplete

**Python/SymPy omission found by zai and qwen. FFTW pinning raised by zai, mistral, deepseek, qwen, and free.**

Disabling Python bindings does not remove build-time code generation.

Before S0:
- Include a suitable Python and pin `py-sympy@1.14.0`.
- Pin `fftw@3.3.10` to avoid introducing an unrelated backend change.
- Record the Kokkos version, OpenMP configuration, and C++ standard explicitly. Free noted that the dry run selected C++17.
- Include both codegen baseline gates in S0 acceptance.

Concretization is not compilation or runtime validation. heFFTe 2.4.1 against OpenMPI 5.0.10 remains an experiment.

Existing exact gates must not be weakened to accommodate unexplained changes. Any intended codegen baseline update needs its own explanation.

#### 7. ABI scope and M4 update ownership need correction

**ABI concerns raised by openai, mistral, and qwen. Missing M4 update path found by openai and reinforced by deepseek, qwen, free, and others.**

`ThermalCell` has no conductivity-update setter. Construction computes material-dependent face data. The note cannot simultaneously claim unchanged M4 reuse and assume reinitializable precomputation.

For S3, choose explicitly:
- Reconstruct the cell and measure the cost, or
- Design and gate a complete update/reset API.

Start with reconstruction as the correctness baseline. Warm starts and plan reuse can follow measurements.

The thermal ABI must define ownership, copied strings, array layout, capacities, errors, seed, substeps, and timing.

There is direct dissent on communicator exposure:
- Openai prefers keeping MPI out of the public ABI for SELF-only handles.
- Qwen prefers an opaque communicator argument immediately.

**Follow qwen's explicit-communicator direction for this embedding design**, with a documented representation and lifetime. The implementation already requires communicator ownership to be explicit. Keep the ABI provisional during S0 and defer unsettled Lane F calls.

#### 8. Macro bit-exact rank invariance is not a credible acceptance gate

**Found by qwen and free.** zai and mistral also emphasized fixed-schedule reproducibility limits.

Split the requirement:
- Micro responses must match exactly where deterministic serial execution, inputs, seeds, and schedules justify it.
- Macro FEM fields must satisfy a stated numerical tolerance.

Do not transfer alouette's fixed-schedule FFT invariance claim to MFEM/hypre assembly and reductions.

**When it bites:** the rank-invariance acceptance stage. Rewrite the gate before implementation.

### 3. Answers to the eight open questions

| Question | Council answer |
|---|---|
| **1. First micro model?** | **Unanimous: spinodal CH.** Fix the phase mapping. Describe it as autonomous coarsening driving macro conductivity, not thermal-history-driven evolution. |
| **2. R1 or R2?** | **Five seats favor R2 directly; free favors R1 first, then R2.** Choose R2 as the target after verifying the real thermal call path. Retain R1 as an explicitly smoothed fallback. Build-only S0 need not wait for kernel-patch approval. |
| **3. SLOTH branch?** | **Unanimous: `fissiongas-uo2`.** Pin its revision. Mistral recommends keeping the additive R2 hook separately upstreamable. |
| **4. In-process licensing?** | **All accept it in principle.** Record the coupled executable's GPL-3.0-or-later distribution terms, preserve component notices and LGPL obligations, and keep standalone SLOTH optional and separable. Follow openai's request for owner approval before committing to this distribution model. A process boundary remains the fallback. |
| **5. First demonstration?** | **Unanimous: 2D thermal slab.** Start with null/homogeneous micro, then a conductivity-sensitive analytic test. |
| **6. Periodic reservoir?** | **Conditional agreement only.** Accept it after the RVE redesign, source specification, units, conservation, and stiffness gates. It is not approved as currently written. Defer the non-periodic grain cut. |
| **7. Size envelope?** | **Lane T:** 400 points at 64² is a measurement target, not a demonstrated runtime claim. Most seats suggest designing for roughly 10²–10³ points per macro rank. **Lane F:** follow deepseek's separate budget, initially order 10–100 micro cells pending measurements. Its cited example has 240 × 224 × 5, roughly 270,000 field DOFs per cell. Do not transfer the thermal envelope to it. |
| **8. Geometry?** | **Unanimous: rectangle first.** Add the camembert after analytic and coupling checks pass. |

### 4. Consolidated missed risks

- **Runtime ownership and threading.** Deepseek and free highlighted possible Kokkos initialization/link conflicts; zai and mistral requested early threaded tests. Record MPI's provided thread level. Keep micro calls outside threaded macro regions unless support is established.
- **Actual linked libraries.** Mistral requested `ldd` evidence. Qwen and free added single-source `libstdc++`/`libgomp` checks. Confirm one MPI implementation and compatible FFTW/Kokkos dependencies.
- **OpenMPI-5 execution behavior.** Zai and mistral noted that the native suite and its slot-management discipline have not been validated under PRRTE.
- **Per-handle memory and construction cost.** Deepseek, qwen, and free emphasized FFT-plan ownership. A Lane T handle can own both a phase-field backend and a thermal-cell backend. Measure construction, reconstruction, solve time, and peak memory separately.
- **Cold starts.** Zai, mistral, qwen, and free noted that `set_applied_gradient` resets the iterate and Anderson history. Count that cost before promising reuse benefits.
- **Deterministic placement.** Deepseek and qwen require seeds based on stable global material-point identifiers, not rank-local traversal order. Pin solver tolerances and schedules for reproducibility.
- **Time and unit scales.** Zai requested an explicit micro-to-macro clock scale. Free identified the SI mapping needed for SLOTH's nondimensional reference data. Mistral requested measured FissionGas substep/stability limits for the actual macro schedule.
- **Checkpoint volume.** Openai, zai, and mistral warned against per-material-point file proliferation. Plan aggregation.
- **Weak evolving-conductivity signal.** Deepseek noted that self-similar coarsening at fixed fraction need not change effective conductivity appreciably. Measure the signal; do not promise it. This does not prove that all transient morphology changes leave conductivity unchanged.
- **Fork ownership.** Free correctly identified approval and maintenance of the SLOTH hook as an assigned responsibility, not merely a technical choice.

### 5. False or overstated claims to correct

| Claim | Correction and reported source evidence |
|---|---|
| All micro calls stay on SELF. | **False currently.** `StabilizedSemiImplicit.cxx:90–91, 527, 598, 614`; `Runtime.cxx:154–158`; `FissionGas.cxx:66–70`. Deepseek and qwen traced the WORLD path. |
| The phase-field solver already accepts an opaque communicator. | **False as a general statement.** It applies to `ThermalCell`; the integrator constructor at `StabilizedSemiImplicit.h:108-109` has no communicator argument. |
| Direct `h(phi)` gives the intended spinodal phase properties. | **False.** `free_energies/spinodal_ch.json:10` has ±1 wells. M6 normalizes first in `PhaseFieldMap.cxx:397-448, 552-575`. Openai found this. |
| Trace-projected conductivity satisfies the laminate series reference. | **False.** The harmonic and arithmetic responses differ, as pinned by `test_m4_laminate_2d.cxx:304-330`. |
| Lane F's scale separation is established. | **False as specified.** The example's verified geometry is 1200 × 1120 nm and includes GB planes; see `examples/15_fission_gas/README.md:42-80`. |
| M4 already supports changing the conductivity field. | **False or internally inconsistent.** No setter appears in `ThermalCell.h`; M6 explicitly reconstructs the cell in `DESIGN_M6_PIPELINE.md:460-467`. |
| Spinodal morphology evolves under macro thermal history. | **Overstated.** The cited `spinodal_ch.json:4-13` supplies no temperature input. |
| Macro fields will be bit-exact across rank counts. | **Unsupported acceptance promise.** Replace with justified tolerances. |
| The listed environment is sufficient. | **Incomplete.** Both codegen paths require SymPy even without bindings. |
| `MPI_Comm_split` is part of the implemented MPI usage. | **Incorrect according to the source searches.** Remove it. |

One source disagreement needs explicit resolution. Mistral reported that `MPI_Gatherv` appeared only in comments; **follow free's concrete counterexample in `src/python/solver.cxx`**. Keep `MPI_Gatherv` in a whole-project inventory, and include the actual Send/Recv/Sendrecv usage.

### 6. What was verified, and what was not

The seats checked the alouette source directly. Their concrete findings establish the communicator paths, ±1 spinodal wells, missing thermal update API, tensor/unit-load behavior, codegen requirements, example geometry, and FissionGas source-work requirement.

**None of the seats could read SLOTH because their sandbox denied external-directory access.** That is not evidence that the SLOTH citations are wrong.

The chair did inspect the cited SLOTH sources before writing the plan. The remaining requirement is **S0 re-verification against the pinned coupling revision**, especially:
- Callback context and the actual thermal coefficient call chain.
- Residual/Jacobian coverage of R2.
- The real time-loop insertion point.
- Runtime ownership, build configuration, and license files.

### 7. Decision requested and S0 exit criteria

**Requested decision:** authorize a revised, infrastructure-only S0, with R2 as the target and Lane F formulation explicitly deferred.

Before starting, amend the note to:
- Record communicator threading and macro failure coordination.
- Correct the thermal mapping, laminate gate, and time ordering.
- Replace Lane F's geometry claim with a required redesign.
- Budget reservoir implementation as model work.
- Pin the codegen environment and FFTW version.
- Narrow the provisional ABI and correct reproducibility claims.
- Separate measured targets from unmeasured performance promises.

**S0 should close only with:**
1. A successful MPI-5 build and prescribed non-Python suite, including both codegen baselines.
2. Recorded runtime library resolution, MPI thread level, and initialization/finalization ownership.
3. Communicator-isolation evidence using asymmetric phase-field workloads, plus macro-coordinated refusal testing.
4. Source verification of the pinned SLOTH thermal call chain.
5. A null/homogeneous-micro run through the real SLOTH time loop, not only a mock.
6. ABI tests for ownership, errors, buffer contracts, and teardown before host MPI finalization.
7. Recorded construction and memory costs. No unsupported "minutes" claim.

## Per-Councillor Details

### openai — luna

**Verdict:** approve S0 with changes.

**Must fix:** phase-fraction mapping, inconsistent time indices, actual thermal hook placement, absent M4 update API, macro failure coordination, and scalarization acceptance.

**Distinct contribution:** found the direct `h(phi)` error and the contradictory time ordering. Also identified exchange-sign ambiguity and clearly separated autonomous coarsening from thermal-history-driven evolution.

### zai — zai-glm-5-3

**Verdict:** approve S0 with changes.

**Must fix:** Python/SymPy environment, codegen version discipline, scalar/laminate contradiction, cross-code failure semantics, and Lane F geometry.

**Distinct contribution:** identified the build dependency most likely to stop S0 immediately and connected it to SHA-pinned generated output. Proposed explicit clock scaling and checkpoint aggregation. Its blanket "no false claim" conclusion does not survive deepseek/qwen's communicator evidence.

### mistral — mistral-large-4

**Verdict:** approve S0 with changes.

**Must fix:** layered-gate design, Lane F scale hierarchy, and real SLOTH integration proof.

**Distinct contribution:** found the conductivity-blind steady-profile test. Made the strongest physical objection to simply shrinking the RVE and proposed clustered support or a larger macro problem. Preferred tensor promotion. Its `MPI_Gatherv` inventory claim is contradicted by free's source location.

### deepseek — deepseek-v4-pro

**Verdict:** approve infrastructure-only S0.

**Must fix:** integrator/model communicator threading, incompatible layered references, and Lane F placement/RVE formulation.

**Distinct contribution:** traced the WORLD communicator through evolution, diagnostics, checkpoints, and FissionGas refusals. Separated the two lanes' cost envelopes and challenged the promised conductivity evolution. Added MPI thread-level and stable-global-seed requirements.

### qwen — qwen3.8-max

**Verdict:** approve S0 after amendments.

**Must fix:** communicator isolation, SymPy environment, Lane F geometry, macro rank-invariance criteria, and ABI contracts.

**Distinct contribution:** explained why symmetric multi-rank tests can conceal the deadlock. Requested deliberately asymmetric tests. Identified missing ABI error/seed/substep details, and emphasized that reservoir coupling needs a new model source and a `k`-versus-`dt` stability gate.

### free — nemotron

**Verdict:** approve S0 after amendments.

**Must fix:** layered/scalar contradiction, macro reproducibility gate, Lane F geometry, and dependency pins.

**Distinct contribution:** dissented in favor of R1-first, proposed directional projection for the strip, and supplied the concrete `MPI_Gatherv` counterexample. Added source-assembly testing, SI-reference mapping, FFT-plan caching, and fork ownership. Its assumed SELF isolation must be corrected by the deepseek/qwen findings.

## Summary

**Unanimous conditional approval for S0.** The decisive defect is the hard-wired WORLD communicator in evolving micro paths. The thermal references also need correction, and Lane F lacks a defensible RVE and exchange formulation.

R2 has majority support. Tensor promotion is the recommended analytic-test repair. Lane F's physical scale hierarchy remains unresolved; S0 approval must not imply otherwise.

---

## Round 1: the seat reports (verbatim)

### openai (luna, OpenAI)

## Verdict: approve with changes

Start S0's **MPI-5 build and lifecycle feasibility work**. Do not freeze the C ABI, add the SLOTH kernel hook, or close S0 until the design fixes below are recorded. The thermal lane can be a useful coupling demonstration, but the current plan has a coefficient-mapping error and does not yet define a consistent time split. Lane F needs a separate formulation pass before implementation.

**Verification limit:** I could read the alouette tree, but reads of the requested SLOTH tree were rejected with `Permission denied: external_directory`. I therefore cannot independently confirm the SLOTH callback, integrator, property-space, build, or license claims. Treat those claims in the design note as unverified until someone checks the cited files directly. One important question to resolve is whether the proposed R2 hook reaches the actual thermal form.

## Changes required

1. **Fix Lane T's phase mapping.** The plan writes `lambda = lambda_1 + h(phi)(lambda_2-lambda_1)` for `spinodal_ch` (plan lines 510-513). That model has wells at `-1` and `+1`, not `0` and `1` (`free_energies/spinodal_ch.json:10`). The existing M6 path normalizes by the coexistence pair, then applies its interpolation to the resulting fraction (`src/homogenization/composite/PhaseFieldMap.cxx:397-448, 552-575`). For this model use `f=(phi+1)/2`, then apply the chosen map to `f`; threshold at the midpoint `phi=0`. As written, the interpolation does not reproduce the pure-phase conductivities.

2. **Make the time indices agree.** Section 3.5 advances the micro cell and computes `lambda*` before macro assembly (plan lines 353-368), while the text says the macro uses `lambda*(t^n)` and the micro advances to `t^{n+1}` (lines 375-377). Those are different schemes. Specify one ordering and use it throughout. For the stated lagged scheme, assemble with the old response, solve the macro step, then advance the micro state and compute the response for the next step.

3. **Describe what the thermal lane actually couples.** The existing spinodal model has fixed `kappa`, `M`, and `S`, and no temperature input (`free_energies/spinodal_ch.json:4-13`). So this microstructure coarsens on its own clock; macro temperature does not drive its evolution. Either call the first case a prescribed/autonomous coarsening demonstration, or design and gate a temperature-dependent micro law. Do not call the current setup thermal-history-driven FE².

4. **Verify the SLOTH hook against the thermal assembly path before coding it.** The plan proposes branching in `DiffusionNLFormIntegrator` (lines 396-405), but identifies the thermal problem's forms as `Fourier` plus `HeatTimeDerivative` (lines 139-142 and 505-506). The plan does not establish that the former is where the latter consumes conductivity. R2 is my recommendation, but put it at the actual conductivity evaluation point in the thermal residual and Jacobian. Check that ordinary coefficient behavior remains unchanged.

5. **Do not promise M4 reuse that the API does not provide.** The plan says a `set_microstructure` reuse path exists and suggests making the M4 face precompute re-initializable (lines 315-318). `ThermalCell` currently has a constructor taking the conductivity field, but no update method (`include/alouette/homogenization/thermal/ThermalCell.h:88-93, 191-262`). The M6 design explicitly says it rebuilds the cell because there is no field-update path (`docs/DESIGN_M6_PIPELINE.md:460-467`). Either budget reconstruction and measure it, or design and test a complete reset/update API; do not assume that refreshing face data alone is sufficient.

6. **Add macro-rank failure coordination.** The planned micro calls use `MPI_COMM_SELF` (plan lines 311-314), so a local handle error is not coordinated across SLOTH ranks. The manager must turn a failure on any rank into a coordinated macro-level refusal before ranks enter later collective assembly. Alouette's collective validation on `MPI_COMM_SELF` cannot provide that coordination.

7. **Put a quantitative acceptance gate on scalarizing the tensor.** M4 produces a conductivity tensor by sweeping unit loads (`ThermalCell.h:110-123, 147-163`). The proposed `trace(lambda*)/d` projection is an approximation, not the exact FE² response. "Measure anisotropy and sensitivity" (plan lines 522-531) is not yet a pass criterion. Pre-register an acceptable anisotropy or macro-response error, and use the same RVE across otherwise identical material points unless spatial microstructure variation is intentional.

## Answers to the eight questions

1. **Spinodal CH first**, after fixing the phase-fraction mapping. It reuses the existing M6 path and avoids adding a new micro model; describe its evolution as autonomous unless temperature dependence is added.
2. **R2**, attached to the thermal form's actual coefficient call site. R1's nodal interpolation would change the elementwise response; keep it as a prototype fallback, not the preferred exact path.
3. **Base the SLOTH branch on `fissiongas-uo2`**, as the plan recommends, so the eventual Lane F work retains `test1`; pin the base revision and review that branch before the hook work.
4. **Accept a GPL-3.0-or-later combined binary only with explicit project-owner approval.** If SLOTH must be distributed as an LGPL-only binary, use a process boundary. I could not verify either license file here, so this is conditional on the stated licenses, not an independent legal conclusion.
5. **Start with the 2D thermal slab**, first the homogeneous/null-micro check, then the layered analytic case. It isolates the interface and gives a defensible reference before evolving microstructure.
6. **Accept the periodic reservoir for Lane F v1 and defer the non-periodic grain cut**, but only after fixing exchange bookkeeping. With the stated `s_ex = -k(mu_micro-mu_macro)h_m`, positive uptake by the micro cell must correspond to a macro sink. The plan says to return the integral of `s_ex` and add `+ exchange` to the macro while also saying the macro loses what the micro gains (lines 589-603). Define the sign and units, normalize the micro rate to a macro volumetric source, and account for production so the two models do not count it twice.
7. **Use the proposed 400 material points with 64x64 cells as a measured demo target, not a production claim.** Benchmark memory and wall time before promising it; the plan's "minutes" target is not yet demonstrated.
8. **Use a rectangle for the analytic gates.** Add the camembert geometry after the coefficient and time-split checks pass.

## Other risks and claims to correct

- Lane F's scale description is not yet convincing. The plan gives a 240-600 nm macro cell and points to a 1200x1120 nm periodic example as the micro RVE (plan lines 96-99). Define a smaller, representative intragranular RVE and show scale separation before calling it FE². The existing alouette example is a periodic bicrystal with bubbles on grain boundaries, not a demonstration of the proposed intragranular population (`examples/15_fission_gas/README.md:42-80`). Lane F needs a new microstructure fixture and validation.
- The plan should not freeze its broad C ABI in S0. The sketch has ambiguous ownership and buffer-capacity conventions, duplicates `dt` across state-setting and advance calls, and covers Lane F before that lane's source terms are settled (plan lines 269-320). Start with the smallest thermal interface, specify array layout and lifetimes, and keep MPI communicators out of the C ABI if all micro solves are self-communicator solves.
- Runtime embedding looks plausible, not automatic. `Runtime` detects externally initialized MPI and tracks whether it owns Kokkos/MPI (`src/core/Runtime.cxx:72-115, 123-144`). The adapter still needs a tested teardown order: destroy alouette handles before SLOTH finalizes MPI, and do not call a locally successful micro step "globally safe" without the manager-level error reduction.
- **False as written:** the Lane T H-interpolation formula applies `h` directly to `phi` (plan lines 510-513). M6 instead computes a coexistence-normalized fraction and applies its interpolation to that fraction (`PhaseFieldMap.cxx:397-448, 552-575`). This must be corrected before the thermal map is implemented.
- **Not present in the current M4 API:** a `ThermalCell::set_microstructure`/conductivity-update path. The C ABI sketch proposes a setter, but that does not make it an existing M4 capability. The plan should label it as new work or budget reconstruction.
- **Unresolved hook claim:** the design's R2 discussion points to `DiffusionNLFormIntegrator`, while its thermal application points to `Fourier` and `HeatTimeDerivative`. Because I could not access SLOTH's sources, I cannot say these are definitely separate code paths. The plan must show the actual call chain before claiming the hook will work.

---

### zai (zai-glm-5-3)

## Verification record first: what I could and could not check

**I could not read the SLOTH tree.** Every `read`/`grep`/`glob` against `/home/tommy/projects/sloth_trials/` returns `Permission denied: external_directory`. All of the plan's section 2.1 claims are **unverified by me**. Everything below marked "verified" is alouette-side only, checked in source.

What I verified in alouette, all TRUE: ThermalCell unit-loads-only (`include/alouette/homogenization/thermal/ThermalCell.h:111-123`); Runtime host-owned MPI (`src/core/Runtime.cxx:72-115, 123-144`); MPI-3 only (a full grep shows only MPI_Allreduce, MPI_Allgather, MPI_Gatherv, MPI_Sendrecv, MPI_Send/Recv, MPI_Bcast, MPI_Barrier, MPI_Comm_split usage [in comments], MPI_IN_PLACE, and the init/finalize probes — no deprecated MPI-1 calls); no coupling code exists (`src/coupling/`, `include/alouette/coupling/` empty); the example as described (1200x1120 nm, two GBs, ten 44 nm bubbles, SI mix); `free_energies/spinodal_ch.json` and `docs/DESIGN_M6_PIPELINE.md` exist as cited. I found **no false claim** in the plan on the alouette side. The problems are omissions and one internal contradiction, below.

## 1. Verdict

**APPROVE WITH CHANGES to start S0.** The architecture (C ABI, in-process, `MPI_COMM_SELF` micro handles, pre-step manager instead of an in-assembly micro solve, offline S1 before in-process S2) is sound and matches both codes' measured contracts. S0 as scoped can start once the two S0-blocking changes land. Two further changes block later stages and must go into the note now so nobody codes against them.

**Blocking:**

- **B1 (S0): the coupling spack environment is missing Python and sympy.** Section 2.4's spec table lists heffte, fftw, kokkos, hdf5, nlohmann-json and nothing else. But alouette's build runs sympy codegen for *both* lanes: `src/CMakeLists.txt:85-92` generates every free energy (Lane T's `spinodal_ch`), and `:132-155` generates the fission-gas thermodynamics and interpolation headers (Lane F's micro). Without `py-sympy` in the environment, configure fails or codegen fails, and the S0 exit gate "non-Python suite green" cannot be reached. Pin `py-sympy@1.14.0` to match the native tree, because of B2.
- **B2 (S0): the codegen baseline gate can fail spuriously on a sympy version change.** The generated sources are pinned by sha256 (`tests/reference/codegen_baseline.txt`, ctest `codegen.baseline_identical`; the fission-gas headers have their own baseline gate). A different sympy in the coupling environment could change the emitted text and fail the suite for no physics reason. The plan must state: same sympy version as the native tree, and if the baseline must move, that is an intended-change commit with a stated reason, never a tolerance loosening.
- **B3 (S1, fix the text now): section 4.3 contradicts the gates in 4.5.** The v1 macro coefficient is the isotropic projection `trace(lambda*)/d`, but `t.layered_steady` and `t.layered_transient` demand "the 1D series solution", whose exact effective conductivity is the harmonic mean across the layers. A layered micro cell gives `lambda* = diag(k_harm, k_arith)`; at the plan's own 20x contrast (2 vs 40), `trace/2 = 12.4` against the exact `k_harm = 3.8`, a 3.3x error. **The isotropic projection cannot pass the plan's own first analytic gate for any layered microstructure.** Fix: either the layered gates run on the v2 tensor branch (pulled forward for those two gates only), or the layered gate is redefined as a micro-side tensor check and the macro analytic gates use a genuinely isotropic micro (fine-grained random spinodal, exact by symmetry up to a stated tolerance). Choose one and rewrite 4.3/4.5 consistently.
- **B4 (S0, in the ABI contract): cross-code failure semantics.** A micro refusal on one macro rank while its peers sit inside an MFEM collective is alouette's F07 hang pattern one level up, and neither code's existing discipline covers it: `core::collective_failure` coordinates *inside* alouette's own communicator, and MFEM knows nothing about the micro. The ABI's error protocol (3.2) says "a refusal must leave the handle usable or terminally destroyed" but says nothing about the *macro* side. Declare the policy in S0: a micro failure aborts the macro step on all ranks (an all-rank flag reduce in the manager, before the next macro collective), or the manager validates every macro state on every rank before any micro call.
- **B5 (before S4, fix the text now): the Lane F RVE definition is incoherent as written.** Section 5.2 sets the micro RVE to "the same numerical configuration as `examples/15_fission_gas`": 1200x1120 nm **including its two grain boundaries**, while section 1.2 says the macro test1 cell is 240-600 nm across. Three defects: the micro cell is 2-5x *larger* than the macro domain (scale separation inverted); the micro RVE resolves intergranular GB physics that the macro test1 also resolves (double counting); and "grain interior" is not what that cell is. Fix the note: the v1 RVE is a grain interior *without* GB planes (matrix plus intragranular bubbles), smaller than a macro element. The example remains the parameter and codegen source, not the geometry.

**Nice-to-have:** warm-start the M4 solve between macro steps (`ThermalCell::set_applied_gradient` resets the iterate to eps = E and the Anderson history; the non-const `gradient(axis)` supports seeding with the previous step's eps — the biggest cost lever the section 8 list omits); name the Lane T micro/macro time scale (a declared scale parameter, not implicit unity); per-material-point checkpoints aggregate to one file per macro rank; guard against `MPI_COMM_WORLD` leaking into a micro handle (`Runtime::mpi_comm()` returns `MPI_COMM_WORLD` — the ABI should take the communicator explicitly and the stub should assert size 1 on it, gated in `t.abi`); the M4 rank-invariance precedent carries its fixed-schedule caveat and the macro-field bit-exactness claim must pin the macro schedule.

## 2. Answers to the eight questions

1. **Spinodal CH first** (reuses the gated M6 pipeline end to end, no new model).
2. **R2**, conditional on S0 re-verifying the cited integrator lines on the actual branch.
3. **`fissiongas-uo2`** (the f.test1 non-regression gate requires test1 on the coupling branch).
4. **Accept the GPL-3.0-or-later combined binary** for internal research and the coupled test executables, with the SLOTH kernel patch LGPLv3 and separable. Go process-level only if a distributable LGPLv3-only SLOTH binary becomes a hard requirement.
5. **The 2D thermal slab** (analytic references on day one, exercises every part of the ABI except `exchange`).
6. **Yes, accept the reservoir formulation**, with the true grain cut deferred to its own note; conditions: the `k`-independence gate and `f.mu_continuity` mandatory, the exchange normalization pinned, and B5 fixed first.
7. **Design for 10^2-10^3 material points per macro rank at 64-128^2 cells.** The demo's 400 points sits inside it; anything past ~10^4 per rank changes the memory story and should be out of scope.
8. **The rectangle** (the layered 1D analytic gates need a strip; the camembert has no analytic reference).

## 3. Risks the plan misses

- The py-sympy omission and the baseline gate interaction is the one that will actually stop S0.
- heFFTe 2.4.1 building against OpenMPI 5 is unmeasured (2.4.1 predates OpenMPI 5's PRRTE runtime); treat the install as the experiment it is.
- FFTW 3.3.11 vs 3.3.10: pin 3.3.10 to match the native tree, or record the version change deliberately.
- Thread collision: the S0 gate should include one threaded-assembly run early rather than at S5.
- Stale line references on the SLOTH side: S0 should re-verify each one and record the hash it verified against.

---

### mistral (mistral-large-4)

## 0. What I could and could not verify

I read the alouette tree directly and verified every alouette-side claim the plan makes. **I could not open a single SLOTH file.** Every SLOTH-side citation is **unverified by me**. The R1/R2 decision and the whole hook design rest on the callback-signature claim, so verifying it is a condition of approval.

## 1. Verdict

**APPROVE WITH CHANGES to start S0.** The blocking findings are in the gate schedule (B1) and Lane F's formulation (B2); they do not block S0, but they must be amended into the note now, because the note is the contract, and fixed before the stages they affect.

**Blocking changes:**

- **B1 (before S1/S2 gate definitions).** The layered analytic gate is incompatible with v1's isotropic projection. A laminate is the canonical *anisotropic* microstructure, and alouette's own gate pins that (`tests/test_m4_laminate_2d.cxx:304-330`: series load -> harmonic mean, parallel load -> arithmetic mean). With the plan's own demo numbers (`lambda_1 = 2`, `lambda_2 = 40`, 50/50): harmonic = 3.81, arithmetic = 21, so `lambda_iso` = 12.4. Heat flowing in the layer direction sees 3.26x the analytic homogenized conductivity. The transient gate would fail by that factor, which no dt-convergence tolerance absorbs. Worse, the *steady* half of the gate is vacuous: a source-free strip with Dirichlet ends has a linear profile independent of `lambda`, so "reproduce the analytic steady profile" passes regardless and cannot anchor anything. **Fix (recommended):** promote the tensor coefficient branch into the S2 gate path so the layered gate runs with the full `lambda*`. Fallback: re-scope the layered gate as micro-only (already pinned by `m4.laminate_2d` at 8.7e-12) and make the macro layered reference the *projected* conductivity, recorded as the scheme's own bookkeeping.
- **B2 (before S4).** Lane F's material point cannot be a macro element; the scale separation as specified is inverted. The verified numbers: the SLOTH reference cell is 600 x 1120 nm with the GB at the middle and 5 intergranular bubbles; the periodic mirror is 1200 x 1120 nm; bubbles 44 nm, interface 30 nm, dx = 5 nm; the macro must resolve a 30 nm diffuse interface, so its elements are at most ~10-15 nm; the RVE must contain intragranular 44 nm bubbles with 30 nm interfaces and be "statistically representative", so it is at least ~150-300 nm, and section 5.2 keeps the two GB planes in the RVE, making it a full grain (~600 nm). So the RVE is 15-60x **larger** than the material point. **Fix (before S4):** define the Lane F material point as a *cluster* of macro elements (a grain-interior block whose side is at least ~3x the RVE), with the `h_m >= h_min` threshold evaluated at the cluster centre and the exchange source distributed over the cluster volume. A third option, re-scoping Lane F's macro to a multi-grain domain, is the physically standard FE² but a bigger SLOTH problem than test1; record it as the v2 path.
- **B3 (inside S0).** S0 must include a source verification of the SLOTH callback-signature claim (the R1/R2 crux) and a demonstration that the pre-step manager can interpose on SLOTH's real time loop, not a mock — the planned homogeneous-micro heat test reproducing SLOTH's standalone test is exactly that proof, and it should be an explicit exit criterion.

**The seven areas checked and found not blocking:** the FE² formulation/time split (a declared, standard explicit FE²; the frozen-lambda* Jacobian is exact); MPI/Kokkos embedding (verified in source: Runtime ownership tracking; ThermalCell takes an opaque comm, its halo exchange is a no-op at np=1, Anderson over COMM_SELF is trivial); the C ABI (sound; the by-name model factory `alouette::generated::make_model` is PUBLIC on alouette_core, so the ABI's `model` field is implementable; minor S0 pinning: `create` must copy the `const char* model` string, and the `dims` in/out semantics need one line each); licensing (the legal analysis is sound; conditions: the SLOTH-side adapter must be optional in SLOTH's build so the standalone LGPLv3 build is unaffected); R2 vs R1 (R2 is right conditional on B3's verification; prefer a virtual on the coefficient base with a default fallback over a dynamic_cast in the hot loop); isotropic projection (fine for the spinodal demo with the anisotropy measured and gated; only the laminate gate is incompatible).

**Nice-to-have (N1-N8):** fix the MPI surface list in section 2.2 (names MPI_Gatherv and MPI_Comm_split which the code does not call [comments only], omits MPI_Send/Recv and MPI_Sendrecv); state that Lane T's micro is one-way (clock only) and the first true two-way FE² is Lane F; decide the handle policy in S2 with the t.cost measurement (per-point handles at 400 points x 64^2 cost roughly 1-2 MB each, affordable; the "reuse" framing conflates plan-creation cost with solve cost; `set_applied_gradient` resets the iterate and Anderson history so every per-step micro solve starts cold — count it; warm start is an S5 optimization); pin the Lane F exchange normalization; state that the RVE's own GB planes must not carry the intragranular bubble population; licensing conditions (optional SLOTH-side adapter, distribution constraint recorded, R2 hook commit kept master-clean for upstreaming); choose h_min at S4 with a sensitivity note; checkpoint aggregation at S5.

## 2. Answers to the eight questions

1. **Spinodal CH first.** 2. **R2**, after S0 verifies the callback-signature claim; R1 stays the documented fallback. 3. **`fissiongas-uo2`** (require the R2 hook as a single additive commit that applies cleanly to master so it can be upstreamed). 4. **Accept the in-process link for internal use**; record that any distribution of the coupled binary is GPL-3.0-or-later; keep the process-level fallback designed in; make the SLOTH-side adapter optional in SLOTH's build. 5. **The 2D thermal slab.** 6. **Accept the periodic reservoir**, conditions: f.reservoir_k and f.mu_continuity mandatory, the exchange normalization pinned, and B2 fixed first; record that the reservoir makes the micro a well-stirred reactor — intragranular mu gradients within the RVE are not represented in v1. 7. **The demo envelope, designed with measured headroom**: 400 material points, 64^2 micro cells, "minutes" as a measurement; size the map and handle list for 10^2-10^3 points per rank; commit to no production envelope until S2 measures the per-cell cost; note Lane F's micro grid is set by the physics (dx = 5 nm), not freely choosable, and its envelope is clusters x RVE cells after B2. 8. **Rectangle.**

## 3. Risks the plan misses

- The OpenMPI 5 suite has never run (the mpirun entries are measured on 4.1.8; PRRTE slot behavior differs; the two-phase run-ctest discipline must be re-checked on OpenMPI 5).
- heFFTe 2.4.1 (2024) has never compiled against OpenMPI 5.0.10 (2025). The dry run concretized; nothing built.
- RPATH/view discipline: record `ldd` of the coupled binary in S0 (which libmpi, libfftw, libkokkos resolve).
- Threading: make the threaded path an explicit S2 gate.
- Lane F micro ceilings: the example README is explicit that the FissionGas stability ceilings must be measured, not predicted (`L m dt = 2.3e-3`, ~214 s nonlinear ceiling at dx = 5 nm); the macro test1 schedule (dt = 0.5 s) must be checked against the RVE's ceilings in S4, including the substep count.
- The steady layered gate is lambda-blind (source-free strip -> linear profile), so it anchors nothing; only the transient/flux check can.
- Cold-start Anderson per step and the per-point checkpoint file volume are cost items the section 8 model should count explicitly.

## 4. Claims found false or inaccurate

- **F1 (false).** Section 1.2, lines 96-99: "The scale separation is explicit." The plan's own numbers invert it. Cited: plan sections 1.2/3.4/5.2; `examples/15_fission_gas/README.md:44-72`.
- **F2 (false as scheduled).** Section 4.1 read with 4.3: the first gate is not runnable under v1's isotropic projection (harmonic 3.81, arithmetic 21, lambda_iso 12.4 — a 3.26x error in the flux direction). The anisotropy is pinned by alouette's own gold samples (`tests/test_m4_laminate_2d.cxx:304-330`).
- **F3 (minor citation inaccuracy).** Section 2.2: the MPI surface list names MPI_Gatherv and MPI_Comm_split which the code does not call (comments only), and omits MPI_Send/Recv and MPI_Sendrecv. The substantive claim (no deprecated MPI-1 calls; OpenMPI 5 compatible) holds.
- **F4 (unverifiable, not false).** Every SLOTH-side citation. B3 makes the verification an S0 task.

---

### deepseek (deepseek-v4-pro)

## Verdict

**APPROVE WITH CHANGES — approve S0 (no physics) only.** But the note contains three blocking design flaws that would each fail *late* (S1/S2, S3, S4 respectively), and one of them contradicts a claim the note states as a verified source fact. Those must be corrected in the note — and one requires an alouette-side code change the plan does not list — before the relevant stages start.

## Blocking design flaws

**1. The "MPI_COMM_SELF, no cross-rank collectives" claim is FALSE for the phase-field solver (fails at S3/S4, hangs the F07 way).** The plan's sections 3.2 and 3.9 assert every micro handle runs on `MPI_COMM_SELF` and "no micro call is a cross-rank collective." That is only true for the M4 `ThermalCell`, which takes a communicator (`ThermalCell.h:88`). The phase-field path — used for **Lane T's CH micro advance** and **all of Lane F's `FissionGas`** — does not: `StabilizedSemiImplicit(const SpectralGrid2D&, const Model&, double dt)` takes no communicator (`include/alouette/time/StabilizedSemiImplicit.h:108-109`); it builds its FFT backend with `Runtime::mpi_comm()` and reduces over it (`src/time/StabilizedSemiImplicit.cxx:90-91` backend, `:527` and `:581-582` lyapunov Allreduce, `:598` and `:614` checkpoint); `Runtime::mpi_comm()` returns `MPI_COMM_WORLD`, not `MPI_COMM_SELF` (`src/core/Runtime.cxx:154-158`); the FissionGas model's `guarded_cells` refusal path also reduces over `Runtime::mpi_comm()` (`src/models/FissionGas.cxx:66-70`). Consequences, concretely: the micro FFT would decompose each micro cell across **all** macro ranks (the "multi-rank-per-micro" layout the plan explicitly defers, section 3.9), and every `lyapunov()`/cell-refusal becomes an `MPI_COMM_WORLD` collective. With phase-selective placement (section 3.4: a rank's active set depends on its local elements' `h_m`), ranks would enter those collectives **different numbers of times** and deadlock. Worse, a per-cell refusal inside `guarded_cells` performs the `MPI_Allreduce` *before* throwing, so the job hangs inside MPI before the C ABI's "no exception crosses, return an error code" contract (section 3.2) is even reachable. This is exactly the F07 hang class. **Required change:** thread a communicator through `StabilizedSemiImplicit` (constructor -> FFT backend -> lyapunov -> checkpoint) and through `FissionGas::guarded_cells` (which currently reads `Runtime::mpi_comm()`), so a micro handle can run on `MPI_COMM_SELF`. This is an alouette-side change the plan does not list anywhere. It blocks S3 and S4 (not S0-S2, which are M4-only).

**2. The Lane T analytic layered gates contradict the v1 isotropic projection (fails at S1/S2).** For a two-phase laminate normal to x, `lambda* = diag(harm, arith)`, so `trace/2` matches **neither** component; the gate cannot pass under the isotropic projection, at any layer orientation. The plan's flagship analytic anchor is unreachable in v1 as specified. **Required change (pick one, before S1):** promote the tensor/directional branch into v1 for these two gates; or use the directional conductivity `lambda*_xx` in the strip (works only for the 1-D-aligned case); or drop the layered gate to the tensor stage and make the v1 analytic anchor `t.homogeneous` plus a bounded-anisotropy gate.

**3. Lane F has the scale separation inverted (fails at S4).** Section 1.2 gives the macro test1 cell as 240-600 nm and the micro RVE as the example's 1200 x 1120 nm cell (confirmed larger than the macro cell — `examples/15_fission_gas/README.md:42-51` builds the 1200 nm periodic mirror of the 600 nm half-cell). Section 3.4 then says "one RVE per macro element." A 1200 nm RVE attached to a macro element that must resolve 44 nm bubbles on a 30 nm interface (macro elements ~5-10 nm) is backwards: the micro RVE spans ~100+ macro elements. The plan only gestures at "or a smaller grain RVE" (section 1.2) and never states a scale-separation requirement. Lane F is really a coarse/fine decomposition, not classical FE², and the "one RVE per material point" framing from Lane T does not transfer. **Required change before S4:** define the micro RVE as a small grain-interior patch (order 100-300 nm), and re-derive the placement/active-set from that, not from "one RVE per element."

**Unverifiable claims (access blocked — must be re-verified in S0):** everything in section 2.1 about SLOTH. The entire R1/R2 decision rests on "the SLOTH coefficient callback does not see the element or the quadrature point." That single claim must be re-verified line-by-line as the first S0 task, because if it is wrong, R2 shrinks or disappears.

**Answers to the eight questions:** 1. **Spinodal CH first** (but fix the narrative — see risk 4: the spinodal's lambda*(t) is nearly constant under coarsening, so this lane validates *machinery*, not an "evolving conductivity"; bubble porosity is the real evolving lambda* but needs Lane F's model; keep it at T4). 2. **R2** (R1 only if fork policy forbids kernel edits; one extra option to note: R1 plus an L2/element-wise coefficient path in SLOTH is exact without an integrator edit — but that is itself a SLOTH change). 3. **Off `fissiongas-uo2`** (it carries test1, which Lane F and the f.test1 non-regression gate both need). 4. **In-process is acceptable for internal/research use** (the combined binary is GPL-3.0-or-later, which alouette already forces while FFTW is linked, so nothing is lost; one addition: license the shared ABI header permissively/dual, so the LGPL SLOTH sources can include it without pulling a GPL header into an LGPL translation unit). 5. **2D thermal slab + spinodal** (it exercises the entire machinery at the lowest risk). 6. **Periodic reservoir acceptable as v1, but only after flaw 3 is fixed** (the reservoir is only *meaningful* if the micro RVE is much smaller than the macro cell). 7. **Split per lane**: Lane T 100-400 material points at 64^2; Lane F **order 10-100 micro cells maximum** (the FissionGas example is 240x224 x 5 fields = ~270k DOF per cell, so 400 cells is infeasible on 4 cores; the RVE must be smaller); the interface stays material-point-count-agnostic; the envelope is a per-lane measured budget, not one number. 8. **Rectangle.**

**Risks the plan misses:** MPI thread level (if SLOTH initializes with THREAD_SINGLE while the threaded path needs FUNNELED/MULTIPLE, the embed is unsafe — S0 must record SLOTH's init level); Kokkos double-init (if SLOTH's MFEM is built with a Kokkos backend, Kokkos::initialize in Runtime::init collides — S0 should confirm); FFTW 3.3.11 default vs pinned 3.3.10 (pin and re-run the suite); memory: 400 simultaneous heFFTe plans (each ThermalCell owns its own backend; the lever is a small pool or construct-per-update, not holding many plans); determinism vs chaotic coarsening (the seed must be keyed to the **global element index**, not rank-local iteration order); Lane F exchange bookkeeping (the micro FissionGas cell has its own production source; the f.conservation gate must separate *micro production* from *reservoir exchange*, and the "macro loses what micro gains" sign must be net of production, or the gate will silently balance two different quantities).

**False or overstated claims found (with citations):**
- "The micro communicator is MPI_COMM_SELF ... no micro call is a cross-rank collective" (sections 3.9, 3.2) — **FALSE** for the phase-field Solver and the FissionGas model, which hardwire `Runtime::mpi_comm()` = `MPI_COMM_WORLD` (`src/time/StabilizedSemiImplicit.cxx:90-91,527,581-582,598,614`; `src/models/FissionGas.cxx:66-70`; `src/core/Runtime.cxx:154-158`). This is the single most dangerous overclaim in the note.
- "The solver also takes the MPI communicator as an opaque void*" (section 2.2) — **true only for ThermalCell**, not for StabilizedSemiImplicit (no communicator parameter). The note reads as if this is a general fact and then over-applies it.
- "its coarsening gives a measurable lambda*(t)" (sections 1.1, 4.4) — **physically weak**, and contradicted by the note's own t.rve gate: for a two-phase composite at fixed volume fraction, the effective conductivity is scale-invariant under self-similar coarsening; the t.rve gate (2x2 vs 4x4 periods -> same lambda*) *asserts* that invariance. So lambda*(t) for a CH spinodal is near-constant after the early transient. The "evolving conductivity" story is hollow; bubble porosity (which changes the volume fraction) is the genuine lambda*(t).
- "a microstructure that evolves under the thermal history" (section 1.1) — **loose/overstated**: the v1 spinodal coarsens autonomously; the macro T field does not drive the morphology (the coupling is one-way). Restate it.
- "no M4 API change is required for v1" (section 2.2) vs "the M4 face precompute is the part to make re-initializable" (section 3.2) — **internal inconsistency**: S2 (static micro) needs no change, but S3 (evolving micro) needs either a lambda_voxels setter on ThermalCell or per-update reconstruction (new FFT plan), since face conductances are computed at construction. Clarify which applies where.

**Bottom line:** the plan is a competent, house-consistent design for the *infrastructure*. Approve S0. Before S1 fix flaw 2; before S3 fix flaw 1 (thread a communicator through the Solver/model — an alouette change the note must add); before S4 fix flaw 3. Re-verify the SLOTH line citations as S0's first task.

---

### qwen (qwen3.8-max)

## 1. Verdict: APPROVE WITH CHANGES (start S0 after the blocking items are folded into the note)

The architecture is sound: the pre-step manager instead of an in-assembly micro solve is the right call and correctly differentiated from MFEM #4406; the staggered time split is declared rather than hidden; the C ABI seam keeps alouette MFEM-free; the licensing analysis is right; the stage gates follow house culture. But one load-bearing claim is **false against the current alouette source**, and a few S0 details will fail the S0 exit gate as written.

### Blocking changes

**B1. The "MPI_COMM_SELF, no cross-rank collective" claim is false for the time layer and for FissionGas.** Plan section 3.2 says "no micro call is a cross-rank collective" and section 3.9 says the micro communicator "is the only one that needs no sub-communicator allocator." That holds only for `ThermalCell`, which takes an explicit `void* mpi_comm` (`ThermalCell.h:88`). The phase-field solver does not: `StabilizedSemiImplicit` builds its FFT backend with `Runtime::mpi_comm()` (`src/time/StabilizedSemiImplicit.cxx:90-91`), and `Runtime::mpi_comm()` returns hard-coded `MPI_COMM_WORLD` (`src/core/Runtime.cxx:157`). Same for the Lyapunov reduction (`:527`) and save/load checkpoint (`:598`, `:614`). `FissionGas`'s `guarded_cells` reduces refusals through `Runtime::mpi_comm()` on every cell loop (`src/models/FissionGas.cxx:70`, used at `:278, :340, :408, :454`). **Consequence:** both lanes' micro evolution runs collectives on COMM_WORLD. With np>=2 macro ranks holding different material points, the heFFTe transforms and refusal reductions of rank 0's cell interleave with rank 1's: mismatched collectives, the measured F07 hang class. Worse, it can pass a symmetric demo (identical cells, identical iteration counts on every rank) and hang on the first asymmetric configuration. **S0 must add:** a comm-threading change (an optional ctor comm on the integrator defaulting to `Runtime::mpi_comm()`, so the pinned paths stay byte-identical, plus a comm for the model hooks), and a negative-control gate where two ranks run deliberately different micro call sequences. This is a framework change in a heavily pinned area; the note currently claims it is not needed.

**B2. The coupling environment is missing py-sympy, and the baseline question is unaddressed.** Codegen runs at build time and requires sympy (`src/CMakeLists.txt:105-109`; AGENTS.md records the configure-time sympy smoke check). The section 2.4 spec table lists heffte, fftw, kokkos, hdf5, nlohmann-json only. Add `py-sympy`, pinned to the native version (1.14.0 per AGENTS.md), and make `codegen.baseline_identical` part of the S0 exit. Also decide up front whether build-sloth gold numbers must be bit-identical to native: FFTW 3.3.11 vs 3.3.10 can shift roundoff, so the exit criterion should say "bit-identical or documented-tolerance", not leave it implicit.

**B3. Lane F's micro RVE as written double-counts grain-boundary physics and has no scale separation.** Section 1.2/5.2 keep the `examples/15_fission_gas` cell: a 1200 x 1120 nm bicrystal with two GBs and ten 44 nm GB bubbles. Two problems. (a) A material point passes the `h_m >= h_min` filter precisely because it is grain interior, yet its RVE carries its own GB planes and GB bubbles, duplicating the GB sinks and inventory the macro test1 resolves at that location. (b) The macro cell is 240-600 nm across; a 1200 nm RVE is larger than the macro domain, so homogenization has nothing to homogenize. **Fix before S4:** a GB-free grain-interior RVE (matrix plus intragranular bubbles only), sized well below the macro element. Does not block S0-S3.

**B4. `t.rank_invariance` as written is probably unpassable.** "Bit-exact on the macro fields" across np for an MFEM parallel assembly plus hypre solve is not realistic: parallel partial assembly and solver reduction orders change with np. The micro responses are bit-exact (serial per rank, fixed schedule); the macro fields need a stated tolerance. Rewrite the gate row.

**B5. ABI sketch fixes before the S0 freeze.** (a) `alouette_micro_create` should take the communicator as `void*` now (COMM_SELF passed by the caller); hard-coding it and adding sub-comms later is an ABI version bump. (b) The contract says every call returns codes but only `create` has an err buffer; add `alouette_micro_last_error(handle, buf, len)`. (c) The config has no substep count and no seed field, both of which sections 3.4/3.7 depend on ("seeded from the material-point index", "n_sub is a declared parameter").

**Nice-to-have:** warm start is missing from the section 8 cost levers and is likely the biggest single win (`ThermalCell::gradient(axis)` non-const is public for exactly this; the microstructure barely changes between macro steps); handle-reuse needs more than the note admits (the FFT backend is built inside the ThermalCell constructor, and each Lane T handle owns **two** FFT backends — the CH Solver's plus the cell's; plan reuse requires decoupling plan construction from cell construction); the section 1.1 "evolves under the thermal history" wording; determinism of lambda* under Anderson-plus-tolerance (pin per-cell tol and iteration budget, or use the plain scheme at fixed iterations for the reproducibility gates); the section 3.7 "the macro heat problem is linear" wording (linear only while lambda* is frozen); compiler hygiene (keep libstdc++/libgomp single-sourced in the final link — the AGENTS.md libgomp shadowing hazard).

**Answers to the eight questions:** 1. **Spinodal CH first.** 2. **R2**, caveat: the callback-signature facts are SLOTH-side and unverifiable from this seat. 3. **`fissiongas-uo2`.** 4. **The GPL-3.0-or-later combined binary is legally acceptable** (LGPLv3 lets the library be conveyed under GPLv3, and GPLv3 satisfies LGPLv3 section 4's combined-work conditions); the open part is institutional, not legal; proceed in-process, record the distribution decision as an S5 exit item, do not let it block S0. 5. **The 2D thermal slab.** 6. **Lane F v1 reservoir: yes in principle, no as written** — conditions: B3's GB-free, scale-separated RVE; a specification of *where* `s_ex` enters the FissionGas PDE (today the model has no external-source path; production is state-dependent and sits in the density path, `FissionGas.h:64-73`), including the site-fraction-to-number-density unit map into SLOTH's mu-based equations; and a k-vs-dt stability gate, because the explicit partitioned penalty coupling puts a stiffness ceiling on the macro dt that no listed gate measures. 7. **Design for 400 material points at 64^2, serial per rank; let 10^4 points inform the ABI but not the gates.** 8. **The rectangle.**

**Missed risks:** the reservoir term is a new PDE ingredient in a hand-written model whose four cell loops are collective, so Lane F v1 is model work, not plumbing, and S4's scope understates it; per-handle double FFT-backend ownership and memory; lambda* determinism under Anderson-plus-tolerance; the exchange's unit conversion (mu conjugate to c/Va, `examples/15_fission_gas/README.md:38-40`) as a classic silent-error site needing its own gold sample.

**Claims checked and found FALSE (against alouette sources):** section 3.2 "no micro call is a cross-rank collective" and section 3.9 "No heFFTe collective crosses ranks... the only one that needs no sub-communicator allocator" — false for the time layer and FissionGas (`src/time/StabilizedSemiImplicit.cxx:90-91, 527, 598, 614`; `src/core/Runtime.cxx:157`; `src/models/FissionGas.cxx:70`). True only for ThermalCell. Section 4.5 `t.rank_invariance` "bit-exact on the macro fields" — not credible for a parallel FEM solve; unpassable as written. Section 2.4's environment table — incomplete, missing the py-sympy build requirement.

**Bottom line:** approve S0 once the note carries B1-B5. B1 is the one that would otherwise cost the most: it is invisible at np=1, can pass a symmetric np=2 demo, and then hangs an asymmetric run in exactly the way this project has already paid for once.

---

### free (nemotron)

## 1. Verdict: APPROVE WITH CHANGES. S0 may start once B1-B4 below are in the note; they are cheap and none touches code.

## 2. Blocking changes

**B1. The isotropic projection and the layered analytic gate contradict each other.** Section 4.3 fixes the v1 macro scalar as `trace(lambda*)/d`, and section 4.5's `t.layered_steady` gate claims the exact 1D series solution. These cannot both hold. For a 2D voxel-aligned laminate, lambda* is `diag(lambda_arith, lambda_harm)`; `trace/2 = (lambda_a+lambda_h)/2` matches **neither** component, so the homogenized strip reproduces neither the series nor the parallel profile and the layered gate measures the wrong reference. **Define the macro scalar as the flux-direction projection `n.lambda*.n` with `n` the applied gradient direction** (that is the quantity the constitutive relation `J = lambda*.E` actually uses). Then a laminate normal to the gradient gives the exact harmonic mean and the layered gate closes exactly, while the statistically isotropic spinodal demo still justifies a trace/2-style average with the directional spread gated. Cheap text fix; do it before S0 freezes the ABI (is `lambda_star` even returned, or only the scalar?).

**B2. `t.rank_invariance` as written is unachievable.** The gate promises "np = 1, 2, 4 give the same **macro** fields ... bit-exact". The micro side is genuinely bit-exact across np (serial COMM_SELF handles, deterministic, seeded per element index). The macro side is SLOTH's parallel FEM solve through hypre; different partitions give different summation orders, and neither SLOTH nor alouette controls that. **Split the gate:** micro responses bit-exact, macro fields at a stated tolerance.

**B3. Lane F micro RVE vs macro element is scale-inverted as written.** Section 1.2 offers "the example's 1200 x 1120 nm periodic cell" as the grain-interior RVE against a 240-600 nm macro cell, and section 5.2 keeps the two GB planes of that cell in the micro v1. Both wrong for the split being designed. The macro (test1) exists precisely to resolve grain boundaries and GB bubbles; a micro RVE containing GB planes with intergranular bubbles **double-counts** the macro's physics and puts gas exchange in the micro where section 5.3's reservoir then pumps it. The RVE of "a grain interior" is matrix plus *small intragranular* bubbles, one order-parameter configuration the FissionGas model supports (pure grain, no GB planes), sized <= the macro element by the FE² criterion. Write the RVE-length <= element-length / named-factor rule into the plan and gate the representativity.

**B4. Pin `fftw@3.3.10` in the coupling spack environment.** The dry run left the FFTW version unpinned (3.3.11 default). The native tree's pinned anchors were recorded under 3.3.10; a different FFT version shifts roundoff and muddies exactly the S0 evidence the plan's fallback decision rests on. Pin 3.3.10, add `kokkos@4.7 +openmp cxxstd=20` explicitly (the dry run shows cxxstd 17), and record the install time.

**Direction-of-travel items to add to the note (blocking at their stage, not at S0):**

- **Lane F exchange needs a volume weighting, or `f.conservation` cannot close.** `alouette_micro_exchange` returns a per-RVE-volume integral; the macro source at a material point must be it times the grain-interior volume fraction of that element (and x RVE-volume/element-volume as the clustering defines). Section 5.3 says "the macro loses what the micro gains" without any amplitude. State the normalization in the ABI and the manager.
- **The reservoir term is a state-dependent source, hence a density-path change to `FissionGas`.** The model has no hook for it (entire FissionGasParams) and the framework's `source` hook takes space and time only — exactly why production moved into the density path. Design the exchange there, with the branch's own lesson applied: gate the assembled model's exchange against an independent closed form on a non-uniform state with unequal entries, and NaN-prefill the buffer the kernel writes. Budget it as its own S4 sub-item, not a line.
- **Lane T wording:** "a microstructure that evolves under the thermal history" — the spinodal CH micro dynamics do not depend on T at all in v1, so the coupling is micro->macro only; either reword or declare a temperature-dependent mobility as the v2 extension.

**Answers to the eight questions:** 1. **Spinodal CH first** (the ring-fenced M6 path). 2. **R2 target, R1 first**: ship the manager with R1 in S0 (kernel-free, no fork-policy exposure), land R2 in S2; both sit behind the same C ABI; R1 stays the permanent gated fallback; a seat should not hold S0 hostage to a kernel-edit approval. 3. **Branch from `fissiongas-uo2`** (one branch serves both lanes; no second rebase). 4. **Combined GPL-3.0-or-later binary: acceptable** (LGPLv3 section 4 explicitly allows conveying a Combined Work under terms that permit modification and reverse engineering for debugging; GPLv3 grants both); condition: keep the SLOTH-side patch strictly additive so SLOTH-minus-alouette remains distributable under LGPLv3 alone; leave the process-level variant a standing fallback. 5. **The 2D thermal slab.** 6. **Yes, with the two corrections in B3** (the GB-free grain-interior RVE, the volume-weighted source) and the stability bound on `k` stated as measured, not assumed. 7. **Design the contract for ~10^3 material points per rank; demo at 400.** This forces the two things that actually matter: the handle-reuse path with an FFT-plan cache keyed on grid size, and the memory bound; one RVE per macro element, COMM_SELF SPMD layout, no sub-communicators until a measured need. 8. **The rectangle** (add the camembert later as a geometry-gate, not as the first demo).

**Risks the plan misses:** two Kokkos runtimes in one process (if SLOTH's link line pulls any Kokkos library, one process gets two Kokkos instances — add an S0 check: SLOTH's link line carries no Kokkos, one libgomp.so resolves, Kokkos initializes exactly once); word mismatches of the micro against the nondimensional SLOTH ctest (the example README documents that SLOTH's ref/*.csv are nondimensional, `t = 100` is 10 s; the f.test1 regression gate needs the SI mapping stated in the gate, not assumed from column labels); `t.thermal_cell` bit-identity should be demonstrated as the m8.serial_equivalence gate was, not asserted; micro cell reconstruction per update (with a coarsening microstructure, lambda(x) changes every macro step, and the face precompute plus halo are construction-time, and the FFT plans are owned by the cell's backend — the reuse path is needed per-update, not merely per-material-point, and its realization is part of S2's cost model); no micro call from inside a threaded macro region (put the rule in the ABI contract header, a contract line like "no exception crosses the ABI"); SLOTH fork policy is an unowned risk (Q2's outcome — R1-first — removes the dependency from the critical path).

**False claim found (verified):** plan section 2.2 lists `MPI_Comm_split` in alouette's MPI API surface. A whole-tree grep finds `MPI_Comm_split` nowhere in alouette source — only in the plan's own sentence. Trivial to correct, but this is the section claiming source verification, so the correction matters. The rest of that list checks out (MPI_Allgather in `src/io/pvti.cxx:191`, MPI_Gatherv in `src/python/solver.cxx`, MPI_Barrier in `pvti.cxx:353`/`Output.cxx:132`, MPI_Bcast in `src/core/Collective.cxx`, MPI_Initialized/Finalized in `Runtime.cxx`).

---

# Round 2 (2026-10-21, afternoon; both trees readable to the seats)

## Round 2: the synthesis (verbatim)

## Council Response

### 1. Consensus level and headline verdict

**Round 2 is unanimous: APPROVE WITH CHANGES, for S0 only.** This matches round 1. SLOTH access strengthens the architecture's factual basis, but also exposes integration constraints that must enter the plan before the ABI freezes.

The council authorizes the separate OpenMPI 5 build and lifecycle experiments. It does **not** authorize freezing the current ABI, claiming rank-local evolving micro cells already work, or implementing Lane F as specified.

The preferred path is:

- Lane T first, with spinodal CH and a rectangular macro domain.
- Explicit per-handle communicator plumbing in alouette.
- R2 for material-point coefficient lookup, corrected for SLOTH's by-value storage.
- A manager placed first in `Coupling`, using the verified custom-problem/property-problem route.
- Scalar conductivity in v1, with gates that test that scalar approximation honestly.
- Lane F deferred until its scale separation, units and inventory exchange are redesigned.

All six seats support R2 as the destination. There is **not** unanimity on staging, tensor promotion, production size or process-level coupling.

Source citations below reproduce the seats' inspections. This synthesis did not independently read or execute either tree.

### 2. The delta: what SLOTH access changed

#### Round-1 blockers revisited

| Round-1 blocker | Round-2 status | Independent evidence and consequence |
|---|---|---|
| **1. Phase-field and FissionGas collectives hardwire WORLD.** | **CONFIRMED AND SHARPENED** | All six seats independently identify `StabilizedSemiImplicit.cxx:90-91,527,598,614`, `Runtime.cxx:154-158`, and `FissionGas.cxx:66-70`. `ThermalCell` and `PhaseFieldMap` accept communicators; evolution does not. FissionGas guards execute collectives during ordinary calls, including `derived_field`, not only after failures. |
| **2. Lane F's RVE is larger than the macro problem and duplicates GB physics.** | **CONFIRMED AND SHARPENED** | SLOTH test1 defaults to **600 x 1120 nm**, `dx = 5 nm`, approximately **27,000 elements**. Its ctest uses `-nb 1`, giving **600 x 224 nm**. Alouette's example is **1200 x 1120 nm**, with two GB planes and ten GB bubbles. |
| **3. Reservoir exchange is new model work, with unspecified inventory bookkeeping.** | **SHARPENED** | Openai identifies an actual sign contradiction. Zai and qwen establish nondimensional macro variables versus SI micro variables. Free identifies the macro's explicit-density/MassSource functional. Current `FissionGas::explicit_rhs` contains production, not a macro reservoir input. |
| **4. Wrong CH conductivity map and incompatible layered gates.** | **CONFIRMED** | The +/-1 wells and M6 lever-rule mapping are independently checked. The SLOTH diffusion assembly is scalar. Five seats support the correct layered values: approximately **3.81**, **21**, and projected **12.4 W/(m K)**. Round 1's warning that a steady homogeneous Dirichlet profile is conductivity-blind remains valid; round 2 supplies no contrary evidence. |
| **5. Inconsistent micro/macro time indices.** | **CONFIRMED** | Openai again contrasts the advance-then-homogenize pseudocode with the stated lagged scheme. Round 2 adds the missing nondimensional-to-SI micro clock mapping. |
| **6. Coupling environment lacks a complete reproducible codegen/toolchain contract.** | **UNCHANGED, WITH NEW BUILD EVIDENCE** | Free reiterates the `ALOUETTE_CODEGEN_PYTHON`/SymPy requirement. No seat reports completing the coupling installation. Round-1 `py-sympy`, FFTW pin and Kokkos C++ standard checks remain open. Openai additionally finds `%gcc@14` in the SLOTH `spack.yaml` versus `/usr/bin/g++` in the existing build cache. |
| **7. No M4 conductivity-update setter despite promised reuse.** | **CONFIRMED** | `ThermalCell.h:69-190` exposes no setter. M6 explicitly rebuilds the cell per snapshot. `set_microstructure` is proposed adapter functionality, not an existing reuse capability. |
| **8. Bit-exact macro rank invariance is an invalid general gate.** | **UNCHANGED; COMMUNICATOR TEST SHARPENED** | Round 2 does not establish bit-exact macro FEM/MPI invariance. Qwen adds the necessary isolation test: distinct micro cells on different macro ranks, compared per persistent cell identity across np = 1,2,4. Keep exact micro checks separate from tolerance-based macro comparisons. |
| **9. SLOTH coefficient path and manager insertion were unverified.** | **SHARPENED AND PARTLY RESOLVED** | The Fourier-to-diffusion call chain is now verified. R2 reaches both residual and Jacobian. There is no native application pre-step callback, but zai, qwen and free verify a kernel-free first-`Coupling`-member route. By-value coefficient slicing is a newly identified obstacle. |

**No substantive round-1 blocker was refuted.** Two uncertainties were resolved positively: the proposed R2 location reaches the heat problem, and a kernel-free manager trigger exists. Neither resolution makes the current implementation sketch correct without amendment.

#### New findings enabled by SLOTH access

**a. The cited SLOTH mechanisms are real.** Openai, zai, mistral, qwen and free verify the relevant section 2.1 locations, including callback signatures, coefficient consumption, property examples, C++20 and licensing. This validates the cited mechanisms, not every conclusion drawn from them. The broad "no L2" statement and the proposed subclass insertion still need correction.

**b. R2 reaches both thermal assembly paths, but has two new constraints.** The traced path is: `TransientOPE({"Fourier"})` -> `FourierNLFormIntegrator` -> `DiffusionNLFormIntegrator` -> conductivity evaluation in residual and Jacobian. Relevant locations are `OperatorBase.tpp:944`, `FourierNLFormIntegrator.hpp:54`, its `.tpp:85-91`, and `DiffusionNLFormIntegrator.tpp:158,230-247`. **Slicing:** `Coefficients.hpp:43-64` stores `Coefficient` values. Other interfaces also copy coefficients by value. Openai and mistral show that the proposed derived coefficient cannot survive this route as written. **Shared base:** zai shows that this modification also touches Fick's diffusion machinery. Existing Fick and Fourier behavior therefore needs explicit regression coverage.

**c. A kernel-free manager insertion exists.** There is no native pre-step user callback in `TimeDiscretization::solve`, at `Time.tpp:404-451`. But `Coupling::execute` processes members in declaration order, at `Coupling.tpp:270-298`. Zai, qwen and free verify the worked `PB_PROPERTY` pattern in `tests/Diffusion/2D/test4/main.cpp:183-196`; zai additionally traces `Property_problem::execute` to `compute()` at `PropertyProblem.tpp:444-447`. That is the preferred manager trigger. It does not provide quadrature-point coefficient lookup by itself.

**d. MPI initialization order can abort.** Zai finds that the installed MFEM build lacks exceptions. Calling `mfem::Mpi::Init` after alouette has initialized MPI can hit `MFEM_VERIFY(!IsInitialized())` and abort. Initialize MFEM/MPI first, then alouette's runtime.

**e. The alleged current dual-OpenMP-runtime problem is retired.** The inspected MFEM configuration has OpenMP disabled, and SLOTH has no Kokkos dependency. Openai, zai, mistral and free provide the installed-build evidence. Deepseek's broader runtime caution remains sensible for future configurations, but does not override those concrete findings. S0 should still inspect the final link and loaded libraries, including hypre.

**f. Lane F's dimensions and AMR create concrete ownership problems.** The proposed RVE spans **240 macro element widths in x** and **224 in y**. Openai also finds AMR attached to test1's order-parameter problem, applied through `Coupling.tpp:324-330`. A fixed element-index-to-handle table becomes stale after refinement.

**g. Lane F requires quantity conversion.** Zai and qwen establish that test1 is nondimensional, with its conventions declared in its main.cpp, while the alouette example is SI. The example README explicitly warns against a naive per-parameter conversion table. "The interface does not convert units" cannot coexist with this pairing without an adapter-side quantity mapping.

**h. Switching-function output names are swapped.** Mistral finds `SwitchingFunctionBubble` saved as `h_g1` and `SwitchingFunctionGrain1` as `h_b`. Select the matrix phase through the actual field definitions, not these output labels.

**i. The compiler recipe is inconsistent.** Openai finds `%gcc@14` in the SLOTH `spack.yaml`, while the existing cache names `/usr/bin/g++`. S0 must resolve the actual compiler and matching runtime rather than treating the YAML as the installed-build record.

**j. The reservoir sign is wrong, and the macro source functional matters.** Openai identifies the same-sign inventory update. Free traces production through `MassSource` and the explicit `FgDensityGas` bookkeeping. A source must enter that inventory balance with the opposite physical transfer sign, not merely appear in a chemical-potential RHS.

**k. MFEM's requested default MPI thread level remains unverified.** The installed header declares `default_thread_required` but does not define its value. S0 must print `MPI_Query_thread` and verify that MPI calls remain on the initializing/main thread.

### 3. Consolidated blocking findings, ranked

#### B1. Per-handle communicator isolation is missing

**Found by:** all six seats. **Bites:** S0 ABI freeze; Lane T S3 and all evolving Lane F work.

Different macro ranks will advance different cells and potentially different cell counts. WORLD-based FFTs, reductions, checkpoints and model guards then mix unrelated cells or deadlock.

**Council recommendation:** follow openai, zai, mistral, deepseek and free's explicit communicator plumbing. Add a default-preserving communicator path through `StabilizedSemiImplicit` and ABM construction; FFT creation, reductions and checkpoint I/O; FissionGas guards and derived-field calls. The handle must define communicator ownership and lifetime. Default native behavior must remain unchanged.

Alternatives are not equivalent: qwen's Runtime override is smaller but introduces global mutable state (the council does not choose it for a per-handle contract); deepseek's np=1 scope is an acceptable temporary spike, not completion of the proposed multi-rank S0 contract; openai/zai's collective replicated layout could work with matching calls but changes the intended ownership and cost model.

After true SELF isolation, ranks do not need matching material-point traversal. Free's remaining same-order warning applies only if shared collectives survive. Macro-wide error coordination must occur at a common manager boundary, not inside each rank's unequal point loop.

#### B2. The SLOTH integration contract is incomplete

**Found by:** all seats for insertion; openai and mistral for slicing; zai for shared-base effects. **Bites:** S0 skeleton and ABI/provider freeze.

**Council recommendation:** (1) put an `AlouetteManagerProblem`, or suitable property-problem wrapper, first in `Coupling`. (2) Keep micro advancement outside residual/Jacobian assembly. (3) Implement R2 through a context-aware provider/sidecar that survives current value storage. Mistral's existing `shared_ptr<FunctionCoefficient>` route is one concrete candidate. (4) Pass element/transformation and quadrature-point context to lookup. (5) Set the derivative of the frozen coefficient with respect to the current macro unknown to zero. (6) Regression-test the shared Fick/Fourier base.

The council follows zai, qwen and free on the manager trigger rather than adding the time-loop callback proposed by openai/mistral. Their verified problem-slot route avoids duplicating time stepping, ramps and output handling. The reports disagree over `Coupling::execute` visibility (mistral and deepseek cite a public entry; openai calls it private). This does not affect the selected problem-slot route, which does not require an application-driven replacement loop.

#### B3. Lane T's map, clock and time indices are not defined consistently

**Found by:** all seats for the map; zai, qwen and free for the clock; openai for indexing. **Bites:** configuration freeze and S3.

Use the M6 mapping explicitly: the coexistence pair (-1, +1), the lever fraction, and the interpolation over that fraction. Use M6's validated treatment of fractions and its interpolation, rather than independently reproducing the formula. Gate both wells and the interface band.

The plan must also declare the conversion between macro seconds and nondimensional CH time; which micro state supplies the coefficient for each macro step; when micro advancement commits. For the stated lagged scheme, retain `lambda*(t^n)` for the macro step. Computing a response after advancing the micro state and using it immediately defines a different scheme.

Finally, CH is isothermal and M4's linear response does not depend on the applied gradient magnitude. V1 is an **evolving-morphology/property demonstration**, not microstructure evolving under macro thermal history.

#### B4. The analytic and rank-invariance gates test claims v1 does not make

**Found by:** all seats for the layered contradiction; round 1 qwen/free for macro exactness. **Bites:** S1/S2 acceptance and later MPI gates.

At equal fractions with conductivities 2 and 40: across layers approximately **3.81 W/(m K)**; along layers **21 W/(m K)**; scalar projection approximately **12.4 W/(m K)**. The projection is approximately **3.26 times** the normal conductivity, about **226% too high**. Free's reported `diag(2,21)` and projection `11.5` are arithmetic errors; the council follows the other five seats.

Options offered were: tensor/directional promotion (free, supported as an option by the others); scalar-special-case or macro-layering redefinition (zai, deepseek, qwen); comparison against the projected single-scale model (deepseek/free, compatible with openai's isotropic-gate proposal).

**Council weight:** retain scalar v1 and repair its gates. Keep the microscopic laminate tensor anchor in M4, already reported at 8.7e-12 accuracy. Use macro layering of homogeneous cells or a projected-coefficient reference for the scalar integration gate. If exact transmission of micro-laminate anisotropy is required, promote the tensor branch explicitly.

Making the macro geometry a thin strip does not, by itself, repair trace projection.

Also: a steady homogeneous Dirichlet temperature profile alone cannot identify conductivity (check flux or transient response); require exact per-cell micro comparisons only where supported; compare macro solutions across rank counts with justified tolerances, not an unsupported byte-equality requirement.

#### B5. Lane F is not the stated intragranular FE2 problem

**Found by:** all six seats. **Bites:** S4 design approval.

The example is the periodic mirror of the intergranular reference problem. It is not a calibrated intragranular RVE. Its inclusion would duplicate the macro's GB population. Mistral estimates that assigning its 53,760 voxels to each of approximately 27,000 macro elements would create roughly 1.45 billion micro voxels, approximately 50,000 times the macro element count. These are workload estimates, not timings.

**Council weight:** require a GB-free intragranular configuration and a macro problem with a defensible larger-scale interpretation before calling Lane F FE2. Define representative-volume weights and the ownership of gas populations.

The alternatives remain distinct: openai, zai, deepseek and qwen redesign the intragranular RVE and macro scale; qwen prefers a handful of grain-owned RVEs over test1's per-element assignment; free requires an explicit material-point clustering/scale map; mistral considers a partition/domain coupling rather than FE2; qwen/openai permit a clearly labelled mechanism-only prototype without a validation claim.

Clustering can reduce cost. It cannot, alone, cure duplicated physics or establish scale separation.

For the first fixed-mesh prototype, disabling AMR is acceptable. Otherwise define micro-state transfer under refinement and repartitioning before activation.

The seats disagree about the origin of "240 nm." Zai cites a sensitivity case in the SLOTH `IMPLEMENTATION.md`; others suggest confusion with 224 nm spacing. Follow zai's explicit citation, and replace the ambiguous range with the actual default and ctest dimensions.

#### B6. Lane F exchange has wrong signs, incompatible units and no implementation

**Found by:** openai for the sign; zai/qwen for units; all seats for the model extension; free for the density functional. **Bites:** S4 model and conservation gates.

If `exchange` denotes inventory added to the micro system, the macro must lose that inventory after the appropriate representative-volume and unit conversion. It cannot receive the same signed source.

**Required before implementation:** name the two species' inventories and source terms; define chemical potential, composition/density, time, volume and exchange mappings; state whether the API returns an instantaneous rate or an integrated transfer; derive the opposite-sign macro/micro balance with representative-volume weights; count production exactly once; implement and gate the reservoir term in `FissionGas`; match SLOTH's explicit-density/MassSource bookkeeping.

Qwen identifies an existing coordinate/time source callback; zai proposes an additive source integrator registration. The council does not yet require the latter. First prove that the existing callback can supply the correct lookup and density normalization. A convenient source entry point does not settle conservation.

#### B7. The repeated-homogenization reuse promise has no backing API

**Found by:** all six seats. **Bites:** S0 semantics; S2/S3 cost.

**Council recommendation:** specify rebuild-per-update semantics for the first implementation, and measure them. Treat an in-place conductivity update as a separate optimization unless construction cost prevents the demo. The ABI may expose `set_microstructure` while rebuilding internally, provided that behavior is stated. Do not advertise FFT-plan reuse that does not exist.

Zai's **40,000 constructions** assumes 400 points and 100 updates. Qwen's approximately **8,000** corresponds to fewer updates. They are schedule-dependent estimates, not conflicting measurements.

#### B8. Runtime, toolchain and lifecycle gates are incomplete

**Found by:** openai, zai, mistral, deepseek, qwen and free, with different emphasis. **Bites:** S0.

Add explicit ABI initialization/finalization and ownership rules: (1) MFEM initializes MPI; (2) alouette initializes its runtime/Kokkos without taking ownership of host MPI; (3) all handles are destroyed; (4) alouette tears down its owned runtime; (5) the host finalizes MPI. Do not rely on silent first-handle initialization or static-destructor ordering. Kokkos reinitialization is not supported after owned teardown.

Resolve the compiler discrepancy, codegen interpreter and dependencies. A successful concretization does not establish that heFFTe, FFTW and the existing MPI gates work against OpenMPI 5.0.10.

### 4. Final answers to the eight open questions

| Question | Final answer | Movement since round 1 |
|---|---|---|
| **1. First Lane T microphysics?** | **Spinodal CH**, using the M6 lever-rule mapping and an explicit clock scale. | Unchanged, unanimous. Round 2 qualifies the thermal-feedback claim. |
| **2. SLOTH hook?** | **R2**, corrected for slicing, shared-base regressions and frozen tangents. Trigger the manager through the first `Coupling` member. | Round 1 was **5-1**, with free favoring R1-first. Round 2 is **unanimous on R2 as the target**. Zai still favors an R1 S0/S1 runnable, so rollout is not unanimous. |
| **3. SLOTH branch base?** | **`fissiongas-uo2`**, preserving its additive changes and references. | Unchanged, unanimous. Actual commit hashes remain unverified. |
| **4. Licensing?** | Accept an in-process **GPL-3.0-or-later combined binary**, subject to user policy and LGPLv3 section 4 compliance if conveyed. | Broad agreement unchanged. Deepseek prefers process-level coupling by default; the council follows the other seats' in-process preference for this research prototype. |
| **5. First demonstration?** | **2D thermal slab**, with corrected scalar gates. | Unchanged, unanimous. |
| **6. Periodic reservoir for Lane F?** | **Conditionally yes**, after scale redesign, quantity mapping, opposite-sign inventory accounting and new model gates. | More restrictive than round 1 because round 2 establishes concrete sign and unit defects. |
| **7. Target envelope?** | Start end-to-end with **4-16 points**; measure the stated **400 points x 64^2** demo at S2, on np <= 4. Avoid encoding that count as an ABI limit. | No numerical consensus on a production envelope. Zai proposes capacity for approximately 10^4 points; qwen/free approximately 10^3 handles per rank; others defer to measurement. Lane F requires a separate ownership/cost design. |
| **8. Geometry?** | **Rectangle** for analytic gates; camembert later as an integration regression. | Unchanged, unanimous. SLOTH access confirms that the existing heat example uses camembert, not a rectangle. |

On licensing, deepseek's suggestion that available headers alone settle relinking obligations is not the council's compliance conclusion. Follow openai's fuller reading: notices, licenses, modification/debugging rights and applicable source/relinking or shared-library requirements still need attention. A C ABI does not change the linked work's license.

### 5. Missed risks, consolidated

- **Macro-wide failure handling.** SELF-local failures must not leave peers entering macro collectives. Coordinate once all ranks reach a common manager boundary.
- **Memory and construction cost.** Hundreds of live integrators, thermal cells and FFT plans may dominate memory. Qwen warns that hundreds of **128^2** cells can reach GB-scale storage. Measure footprint as well as time.
- **Load imbalance.** Unequal active cells or homogenization iteration counts turn into macro-rank idle time.
- **Checkpoint completeness.** SLOTH restart capability is not established. A coupled restart must retain the material-point map, micro states, clocks and frozen responses. Macro bit identity remains a separate claim requiring evidence.
- **AMR and repartitioning.** Element indices are not durable state identities. Disable these operations initially or define transfer and ownership.
- **Source-field misidentification.** The swapped switching-function output labels can silently select the wrong population.
- **Reservoir stiffness and cadence.** Specify the `k` sweep and micro-update cadence before interpreting reservoir results.
- **Shared diffusion regressions.** R2 can affect both Fourier and Fick, including Lane F's transport.
- **OpenMPI 5 runtime compatibility.** Run numerical and MPI tests; a configure/build pass is insufficient.
- **Test-launch constraints.** The current PRRTE allocation has four slots. Coupled np = 1,2,4 tests fit; existing higher-rank alouette gates need explicit oversubscription where applicable. Keep the strong-scaling gate on a quiet machine.
- **Build reproducibility.** Preserve the codegen baseline, pin the interpreter with SymPy, reconcile compiler/runtime versions, and retain the existing FFTW/Kokkos checks.
- **ABI ambiguities.** Zai identifies conflated lane/model `kind`, missing dimensional information for `set_microstructure`, and the need for a two-species exchange result. Pair these with explicit runtime and communicator lifetime rules.

The current dual-OpenMP-runtime allegation is **not** carried forward as an established defect. Future build changes still require a new link/runtime check.

### 6. False or overstated plan claims

| Claim | Correction and source evidence |
|---|---|
| All evolving micro work is already rank-local on SELF. | False. `Runtime.cxx:154-158`; `StabilizedSemiImplicit.cxx:90-91,527,598,614`; `FissionGas.cxx:66-70`. |
| "The solver" accepts an opaque communicator. | True for `ThermalCell` and `PhaseFieldMap`, not the current phase-field integrator. |
| A derived `MultiscaleCoefficient` can enter the existing collection unchanged. | False under value storage/copies. `Coefficients.hpp:43-64`; `SlothNLFormIntegrator.hpp:89-93`; its `.tpp:206-220`. |
| The application can interpose directly around each `time.solve()` step. | False as written. `Time.tpp:404-451` owns the loop. Use the verified first-problem route. |
| Raw `h(phi)` is M6's HInterpolation for spinodal CH. | False. Wells are +/-1; M6 maps the lever fraction. |
| Scalar trace projection reproduces exact layered transport. | False. The laminate tensor is anisotropic; SLOTH's current diffusion multiplication is scalar. |
| The advance-then-homogenize pseudocode implements the stated lagged response. | Internally inconsistent. |
| CH evolves under macro thermal history. | Overstated. `spinodal_ch.json` has no temperature dependence; current M4 is linear. |
| The macro clock can directly advance nondimensional CH. | Undefined until a time-scale mapping is declared. |
| Test1's default is "240-600 nm across." | Replace with **600 x 1120 nm**, `dx = 5 nm`; ctest **600 x 224 nm**. |
| The example is a grain-interior RVE. | False. It is a **1200 x 1120 nm** periodic bicrystal mirror with GB bubbles. |
| Lane F quantities are already compatible SI values. | False. The macro test is nondimensional; the alouette example is SI. |
| Adding the same signed exchange to both systems conserves inventory. | False under the plan's definition of `exchange`. |
| Reservoir coupling is just an ABI setter/query. | False. `FissionGas.cxx:309-315` contains production, not the proposed reservoir input. |
| Repeated M4 updates already reuse plans/precomputed faces. | False. `ThermalCell.h:69-190`; `DESIGN_M6_PIPELINE.md:460-467`. |
| SLOTH contains no L2 collections. | Too broad. Primary solution aliases are H1; AMR uses L2/RT in `SlothErrorEstimators.cpp:74-101`. |
| Both inspected assemblies currently want OpenMP threads. | Unsupported by the installed MFEM configuration, which has OpenMP disabled. |
| LGPLv3 section 4 makes distribution automatically compliant. | Overstated. It permits combined works subject to conditions. |
| Macro rank invariance can generally require bit equality. | Unestablished. Retain the round-1 correction to tolerance-based macro checks. |

### 7. Verification limits and S0 measurements

The following remain **unverified**, not failed:

- **MFEM's actual `default_thread_required` value.** The inspected headers omit its definition. Print the provided thread level.
- **Git commit hashes and intended branch bases.** Reports identify branches/configuration, but do not establish all hashes.
- **Completion of the coupling Spack installation.** The concretization is chair-reported evidence, not a completed build/test result.
- **The final compiler/runtime combination.** Resolve YAML versus existing-cache differences.
- **heFFTe/FFTW behavior over OpenMPI 5.0.10.** Run the tests.
- **Coupled restart support and performance.** Neither is established by the source inspection.
- **Lane F's physical scale and conversions.** These require design and gates, not further citation checking alone.

No S0 result should be recorded as passed merely because the source suggests it should work.

### 8. Decision request to the user

**Approve the following note amendments before S0 begins:**

1. Scope approval to S0; leave S1 onward subject to their corrected gates.
2. Add explicit, default-preserving per-handle communicator plumbing.
3. Replace the assumed application pre-step hook with the first-`Coupling`-member manager.
4. Replace the sliced subclass sketch with a context-aware R2 provider.
5. Declare the coexistence pair, CH clock scale and exact staggered time indices.
6. Retain scalar v1 and rewrite its gates, or explicitly authorize tensor promotion.
7. State rebuild-per-update semantics until a reuse API is implemented and measured.
8. Mark Lane F blocked on scale redesign, AMR policy, quantity mapping and signed inventory equations.
9. Add explicit runtime lifecycle and conditional distribution obligations.
10. Correct the source claims and numerical descriptions listed above.

**S0 exit criteria should require evidence for:**

- A reproducible, separate OpenMPI 5 build with resolved compiler/runtime and codegen dependencies.
- Applicable native alouette tests, including MPI entries, with codegen/default-path regressions checked.
- MFEM-first initialization, printed MPI thread level, main-thread MPI use, and safe teardown.
- Actual communicator-isolation tests using distinct cells and unequal cell counts per macro rank. Include the FissionGas guard/query path, not just static M4.
- A coordinated failure test proving no macro-rank hang after a local micro refusal.
- A null/static-micro SLOTH test proving manager ordering, persistent lookup identity, frozen residual/Jacobian behavior and unchanged legacy coefficient paths.
- Fick/Fourier regressions for any shared-base modification.
- An ABI contract covering communicator lifetime, runtime ownership, map/clock configuration, update semantics and exchange representation.
- An inventory of coupled-checkpoint requirements and a defined S2 timing/memory measurement protocol.

**Do not freeze the ABI before these contract decisions.** On this point the council follows openai, zai and mistral's stricter dependency ordering rather than qwen's opening suggestion that the freeze is mostly untouched.

## Per-Councillor Details

### Openai, luna

**Verdict:** Approve the rebuild/lifecycle spike, not the current ABI or SLOTH integration freeze.

**Must fix:** Communicators, provider storage, manager insertion, time indices, thermal mapping/gates, Lane F scale/sign/AMR, and M4 update semantics.

**Distinct contributions:** The explicit exchange-sign contradiction; test1 AMR staling the handle map; `%gcc@14` versus cached compiler; recommendation to start with **4-16 points**. Its proposed new pre-step callback is superseded by the verified problem-slot route.

### Zai, zai-glm-5-3

**Verdict:** Build-tree work may begin; ABI and skeleton require amendments.

**Must fix:** Communicators, scale separation, scalar gates, insertion mechanism, quantity mapping, M4 reuse and the CH clock.

**Distinct contributions:** The complete Fourier construction chain; verified property-problem trigger; MFEM initialization abort ordering; shared Fick-base exposure; restart uncertainty; source-registration and ABI details. It proposes approximately **10^4-point** capacity with a **400-point** demo. The council treats that capacity as optional, not a validated target.

### Mistral, mistral-large-4

**Verdict:** Conditional S0 approval; Lane F must be rescoped before S4.

**Must fix:** Communicator plumbing, coefficient slicing, insertion, thermal map/gates, scale separation, reservoir model work and reuse claims.

**Distinct contributions:** A concrete shared-`FunctionCoefficient` implementation route; swapped switching-function output names; approximately **1.45 x 10^9 micro voxels** for the naive per-element Lane F assignment. Its preferred time callback is not selected because the existing coupling slot is sufficient.

### Deepseek, deepseek-v4-pro

**Verdict:** Start S0 with amendments before exit.

**Must fix:** Communicators, Lane F scale, normalized mapping and gate consistency; name the insertion/reuse choices.

**Distinct contributions:** Host-owned MPI does not imply use of the host's chosen communicator; np=1 is a valid restricted fallback; preference for process-level coupling. The council chooses explicit communicator injection and majority-supported in-process coupling. Its dual-runtime caution is narrowed by the installed-build evidence.

### Qwen, qwen3.8-max

**Verdict:** Approve with staged corrections.

**Must fix:** Communicators, Lane F scale/units, thermal map/gates, manager route, clock, update semantics and explicit lifecycle.

**Distinct contributions:** Distinct per-cell isolation assertions; quantity-mapping gates; memory and straggler costs; grain-owned rather than per-element Lane F cells; an existing coordinate/time source callback. Its approximately **10^3 live cells per rank** is a planning suggestion, not demonstrated capacity.

### Free, nemotron

**Verdict:** Approve S0 after the blocking decisions enter the note.

**Must fix:** Communicators, scalar/tensor gate mismatch, Lane F scale map, coexistence pair/clock, frozen tangent and density-consistent exchange.

**Distinct contributions:** Independent confirmation of the problem-slot trigger; explicit MassSource/density-functional alignment; reservoir `k` sweep; codegen-interpreter reminder. Free changes from round-1 R1-first to round-2 R2, preferring tensor promotion.

Its layered figures **2, 21, 11.5**, and associated factors **5.75/1.83**, are not the correct equal-fraction 2/40 calculation. Its cross-rank traversal warning also ceases to apply once every micro collective genuinely uses SELF.

## Summary

**Unanimous conditional approval, S0 only.** SLOTH access confirms the R2 call sites and reveals a usable kernel-free manager trigger. It also exposes coefficient slicing, shared Fick regressions, MPI initialization ordering, AMR ownership and incompatible Lane F units.

The decisive unresolved contract is communicator isolation. Lane F additionally needs a different scale definition and a derived inventory exchange. The council favors scalar Lane T first, corrected gates, measured rebuild costs and no ABI freeze on unsupported promises.

---

## Round 2: the seat reports (verbatim)

### openai (luna, OpenAI)

## Verdict

**APPROVE WITH CHANGES.** Allow the OpenMPI 5 rebuild and a basic ABI lifecycle spike in S0. Do not freeze the ABI or approve S0's SLOTH integration gate as written. Before that, resolve the communicator model, define the actual SLOTH pre-step hook, and correct the thermal map and analytic gates. Lane F should remain out of implementation scope until its scale, exchange sign, and AMR handling are redesigned.

## Blocking design flaws

1. **The proposed per-rank serial micro calls are not supported by the phase-field solver.** `ThermalCell` does accept an opaque communicator (`ThermalCell.h:74-93`), so a standalone M4 solve can use `MPI_COMM_SELF`. But `StabilizedSemiImplicit` has no communicator argument and constructs its FFT backend with `Runtime::mpi_comm()` (`StabilizedSemiImplicit.h:108-109`; `StabilizedSemiImplicit.cxx:55-91`). `Runtime::mpi_comm()` always returns `MPI_COMM_WORLD` (`Runtime.cxx:154-157`). Solver reductions and checkpoint I/O also use that world communicator (`StabilizedSemiImplicit.cxx:527-582, 591-614`).

   Lane F has the same problem inside the model: `FissionGas` calls `collective_failure` through `Runtime::mpi_comm()` on each guarded cell loop, including `explicit_rhs`, `flux_density`, `bulk_density`, and `derived_field` (`FissionGas.cxx:57-72, 278-279, 340, 408, 454`). These are actual collectives, not merely error-path checks. If macro ranks own different numbers of material points, they will call different numbers of world collectives and can hang.

   **Change required:** pass and use a per-handle communicator through the solver, FFT, reductions, checkpoint calls, and FissionGas refusal path. Or choose a genuinely collective micro layout in which all macro ranks participate in matching calls. The current C ABI's `MPI_COMM_SELF` promise at `DESIGN_SLOTH_COUPLING.md:311-314` is false for these solvers.

2. **The proposed R2 type does not fit SLOTH's current coefficient storage.** The callback signature has only value spans and a dimension, not an element or quadrature point (`FunctionCoefficient.hpp:48-59`). `MfemCoefficient` wraps a SLOTH coefficient *as* an `mfem::Coefficient`; it uses `T` and `ip` to interpolate values, but does not pass that context into the SLOTH callback (`MfemCoefficient.hpp:35-56, 91-118`).

   The proposed call site is otherwise right: `FourierNLFormIntegrator` derives from `DiffusionNLFormIntegrator` and supplies the conductivity coefficient (`FourierNLFormIntegrator.hpp:53-64`; `.tpp:61-90`). The inherited diffusion assembler evaluates conductivity in both residual and Jacobian (`DiffusionNLFormIntegrator.tpp:141-167, 214-247`). That reaches the `Fourier` RHS used by the heat test; `HeatTimeDerivative` is a separate LHS integrator (`HeatTransfer/2D/test1/main.cpp:111-117`).

   But a `MultiscaleCoefficient` subclass cannot simply be inserted into the existing collection. `Coefficients` stores `std::vector<Coefficient>` and constrains its constructor to that exact type (`Coefficients.hpp:43-64`). The coefficient is also passed by value to `compute_coefficient` (`SlothNLFormIntegrator.tpp:206-220`). **Change required:** add a context-aware provider/sidecar path or revise the coefficient type-erasure and collection. Pass `Tr` and `ip` into the provider. For a frozen coefficient, make its Jacobian contribution with respect to the solved temperature zero.

3. **SLOTH has no existing once-per-step insertion point.** `TimeDiscretization` owns the loop; its `execute` is private and calls each `Coupling::execute` once per step (`Time.hpp:52-93`; `Time.tpp:403-435`). `Coupling::execute` then executes and updates each problem in declaration order (`Coupling.tpp:270-298`). A manager cannot simply wrap calls to `time.solve()` from the test application. Add one explicit pre-step callback at the start of `Coupling::execute`, before residual/Jacobian assembly, or supply a custom driver.

   The plan's timing is also inconsistent. Its pseudocode advances the micro field and then computes `lambda*` (`DESIGN_SLOTH_COUPLING.md:359-368`), while the text says the macro uses `lambda*(t^n)` (`:375-377, 418-423`). Pick one. To match the stated lagged scheme, compute and retain the response from the micro state at t^n, then advance that micro state using macro data at t^n. Do not feed the just-advanced response to the same macro step without changing the scheme and its gates.

4. **The thermal interpolation formula is wrong for the chosen free energy.** The plan writes `lambda = lambda_1 + h(phi)(lambda_2-lambda_1)` (`DESIGN_SLOTH_COUPLING.md:511-513`). The spinodal free energy has wells at -1,+1 (`spinodal_ch.json:10`), while the M6 HInterpolation applies the quintic to the normalized lever fraction f_2=(phi-c_1)/(c_2-c_1), not to raw phi (`PhaseFieldMap.cxx:408-423, 564-567`; `PhaseFieldMap.h:63-73`). At phi=-1, applying the M6 quintic directly to phi is far outside its [0,1] domain and can yield a nonphysical conductivity.

   **Change required:** define the coexistence pair and map through f_2, then apply the quintic h(f_2). Add a gate at both pure wells and across the interface band.

5. **The layered macro gate contradicts the v1 scalar projection.** The plan asks for the exact layered 1D response, including the harmonic conductivity normal to the layers (`DESIGN_SLOTH_COUPLING.md:497-503`), but v1 replaces the full M4 tensor with `trace(lambda*)/d` (`:522-530`). A layered cell has distinct normal and tangential entries, harmonic and arithmetic respectively. Their trace average is not the exact normal conductivity. That macro gate will fail for the proposed scalar projection.

   **Change required:** either use a tensor macro coefficient for the layered gate, or keep the scalar v1 macro gate isotropic and test the anisotropic M4 tensor separately. Do not claim the scalar projection reproduces the exact layered transient.

6. **Lane F is not scale-separated as specified.** SLOTH test1 defaults to a 600 x 1120 nm domain, five bubbles at 224 nm spacing, and 5 nm elements (`tests/Studies/fissiongas/test1/main.cpp:121-143, 236-249`; `IMPLEMENTATION.md:122-143`). The alouette example cell is 1200 x 1120 nm and contains two grain-boundary planes and ten bubbles (`examples/15_fission_gas/README.md:44-70, 72-75`). So the proposed "grain RVE" is twice the macro width, equal in the other dimension, has the same 30 nm interface width, and includes grain boundaries. It is not a small intragranular RVE and duplicates the intergranular physics that the plan assigns to SLOTH.

   The macro test also attaches AMR to its order-parameter problem (`test1/main.cpp:489-504`); SLOTH applies AMR during post-processing (`Coupling.tpp:324-330`). A fixed `element index -> micro cell id` map will become stale when the mesh changes.

   **Change required:** defer material-point Lane F until the RVE is defined at a physically smaller intragranular scale, excludes the duplicated grain-boundary population, and has a mesh-refinement/state-transfer policy. Alternatively, disable AMR for a clearly labelled fixed-mesh prototype.

7. **Lane F's stated exchange sign violates its own conservation claim.** The plan defines the micro source as s_ex = -k(mu_micro - mu_macro)h_m, defines `exchange` as integral of s_ex, then says to add `+exchange` to the macro equation (`DESIGN_SLOTH_COUPLING.md:591-595`). If the micro RHS receives +integral(s_ex), conservation requires the macro RHS to receive -integral(s_ex), with consistent inventory units. The plan currently adds the same physical source to both systems.

   **Change required:** define whether the API reports source into the micro or transfer out of the micro, set opposite signs in the two inventory equations, and derive the conversion for SLOTH's chemical-potential variables. Alouette's current `FissionGas::explicit_rhs` only adds its configured production terms; it does not consume a macro reservoir state (`FissionGas.cxx:309-315`). This requires model work, not just a C ABI setter.

8. **M4 has no conductivity-update setter.** `ThermalCell` takes `lambda_voxels` in its constructor and exposes no update method (`ThermalCell.h:69-190`). The constructor builds the backend and face-conductance data from that field (`ThermalCell.cxx:217-281`). The M6 design explicitly says it reconstructs `ThermalCell` for each changing property field because there is no update path (`DESIGN_M6_PIPELINE.md:460-467`). The coupling plan's `set_microstructure` is a proposed C ABI, not an existing M4 capability.

   This is a performance blocker for the stated repeated per-point, per-step M4 work. Either budget for rebuilding the solver and measure it early, or design an update path that refreshes face data and handles its reference conductivity and halo exchange.

## SLOTH source checks and environment

- **The property route is not a quadrature-point FE2 mechanism.** `PropertyBase` computes from and writes to `mfem::Vector` objects (`PropertyBase.hpp:62-86`); test4 wires `PB_PROPERTY<InterDiffusionCoefficient>` into a coupling (`tests/Diffusion/2D/test4/main.cpp:183-197`). This is useful for property fields, but does not give the property code the element/quadrature-point context needed for an exact material-point lookup.
- The plan's "H1 only, no L2 anywhere" conclusion is too broad. SLOTH's solution-variable aliases use `H1_FECollection` (`kernel/include/Sloth/tests.hpp:37-52`), and the examined tests do not use an L2 solution collection. But the kernel constructs L2 and RT spaces for AMR flux estimators (`kernel/src/AMR/SlothErrorEstimators.cpp:74-101`). This does not make an elementwise R1 coefficient available; it does mean "no L2 collection in the kernel" is false.
- `HeatTransfer/2D/test1` really uses `Fourier` with `HeatTimeDerivative`, but its mesh is `camembert2D.msh`, not the plan's rectangle (`main.cpp:46-54, 111-117`). A rectangle remains the right geometry for analytic gates.
- The C++20 claim is correct (`SLOTH/CMakeLists.txt:8-10`). `CLAUDE.md:9` still says C++17 and is stale. The current MFEM config has OpenMP disabled (`include/mfem/config/_config.hpp:80-84`; installed `share/mfem/config.mk` reports `MFEM_USE_OPENMP = NO`). SLOTH's link target lists MFEM, MPI, HYPRE, zlib, SuiteSparse, and METIS, not Kokkos (`kernel/CMakeLists.txt:47`); the inspected test link line likewise shows no Kokkos or OpenMP runtime. The coupling adds alouette's Kokkos runtime, but I found no evidence of a second OpenMP runtime in this SLOTH build. So the plan's statement that both current assemblies want threads is not supported by the installed configuration.
- SLOTH's MFEM 4.9 header makes `Mpi::Init` default to `default_thread_required`, calling `MPI_Init` for `MPI_THREAD_SINGLE` and `MPI_Init_thread` otherwise (`communication.hpp:43-65`). The installed header only declares that static value at line 107; I could not verify its definition from the installed headers. The test calls `mfem::Mpi::Init(argc, argv)` without an explicit level (`test1/main.cpp:205`). Query the actual provided level in S0 rather than assuming `MPI_THREAD_MULTIPLE`.
- The LGPLv3 combined-work permission is conditional, not automatic: section 4 allows conveying a combined work under other terms if the library remains modifiable, reverse engineering for debugging is permitted, and the notices, licenses, source/relink or suitable shared-library requirements are met (`SLOTH/LICENSE:79-126`). An in-process binary linked with GPL alouette will be distributed under GPL terms; a C ABI does not change that. If SLOTH must remain distributable as LGPL-only, use process-level coupling.
- The SLOTH workspace instructions say to use the existing build, preserve the `fissiongas-uo2` branch's additive changes, set `HYPRE_DIR` if reconfiguration loses it, use the spack Python, and respect the four-slot PRRTE limit (`sloth_trials/AGENTS.md:8-39`). One S0 concern: checked-in `SLOTH/spack.yaml:3` pins `%gcc@14`, while the current build cache names `/usr/bin/g++` and OpenMPI 5.0.10 (`SLOTH/build/CMakeCache.txt:34, 292-316`). Reconcile the compiler in the new lock/build recipe. No permission-denied reads occurred.

## Eight open questions

1. **Lane T microphysics:** Spinodal CH first. It reuses the gated M6 path; normalize through the (-1,+1) coexistence pair and describe it as an evolving-property demonstration, not microstructure responding to thermal history.
2. **SLOTH hook:** R2, but implement it as a context-aware provider/sidecar, not the proposed coefficient subclass stored in today's value-only `Coefficients` container.
3. **Branch base:** `fissiongas-uo2`, since the eventual combined branch needs test1 and its references; keep all coupling changes additive.
4. **Licence:** Permit the in-process GPL combined binary only with explicit acceptance of the LGPLv3 section 4 obligations. Otherwise choose process-level coupling.
5. **First demo:** The 2D thermal slab. It has fewer physics and data-transfer unknowns than Lane F; first repair the layered-gate versus isotropic-projection contradiction.
6. **Lane F v1:** Accept a periodic reservoir only as a clearly labelled prototype, not as a validated grain-interior FE2 model. Fix the source sign and units before any conservation claim; keep the true grain-cut problem deferred.
7. **Target envelope:** Keep the proposed 400 macro points x 64^2 cell as a measured demo target, not an API cap or runtime promise. Start with 4-16 points for the first end-to-end run; S2 must measure the full target.
8. **Macro geometry:** Rectangle for analytic gates, then add the camembert as an integration smoke test.

The thermal CH model itself has no temperature dependence in its free-energy declaration (`spinodal_ch.json:5-13`), and M4's linear conductivity response does not depend on the applied gradient once the tensor is computed. Unless that changes, macro temperature does not drive microstructure evolution. Revise the "thermal history" and FE2 claims accordingly.

---

### zai (zai-glm-5-3)

## Read access note
Every file I requested in both trees was readable, including the whole SLOTH tree and its spack install. One item could not be verified from source and is flagged where it occurs (MFEM's `Mpi::default_thread_required`). Nothing else was assumed.

## 1. Verdict
**APPROVE WITH CHANGES.** The architecture is sound where it matters most -- the R2 hook location is real and correctly traced, the C-ABI seam is the right shape, the licence reading is correct, the MPI-stack unification plan is the right one, and Lane T is a well-precedented demo. But the plan contains **one internally contradictory gate design, one inverted scale separation, and one false implementability claim about alouette's communicator plumbing**, and all three sit inside the ABI/design contract that S0 is supposed to *freeze*. S0's build-tree half (spack install, build-sloth, non-Python suite) is independent of all of it and can start immediately. The ABI freeze and the SLOTH-side skeleton must wait for the amendments below.

Blocking changes are B1-B7; everything else is nice-to-have.

## 2. Verification of the plan's section 2.1 / 2.2 claims
Verified TRUE, with citations:
- **C++20**: `SLOTH/CMakeLists.txt:8-9`. LGPLv3: `SLOTH/LICENSE:1`. Apps link `Sloth`: `tests/Studies/fissiongas/test1/CMakeLists.txt:7`.
- **Coefficient callback blind to element/qp**: `kernel/include/Coefficients/FunctionCoefficient.hpp:48-59`, consumed in `DiffusionNLFormIntegrator.tpp:158` (residual) and `:230-247` (Jacobian, including the `grad_diffu` term at `:232-234` -- which is zero for a frozen lambda*, so the plan's frozen-Jacobian claim is right).
- **MfemCoefficient wraps the other way**: `MfemCoefficient.hpp:39-56` is an `mfem::Coefficient` evaluating a SLOTH coefficient at `(T, ip)` -- the wrapping code sees the element/qp, not a SLOTH coefficient. Correct.
- **Property mechanism**: `PropertyBase.hpp:76-86`, `PB_PROPERTY` at `Sloth/tests.hpp:129`, use at `tests/Diffusion/2D/test4/main.cpp:183-196`. Correct, and (see B4) more important than the plan knows.
- **H1-only finding**: `Sloth/tests.hpp:40,58,75,92` hardwire `mfem::H1_FECollection` for all solution spaces. Correct in scope, but imprecise as worded: `L2_FECollection` **does** exist in the kernel, at `kernel/src/AMR/SlothErrorEstimators.cpp:80,96` (AMR flux spaces, not solution spaces). State the finding as "no L2 primary-variable space", which is the load-bearing version.
- **Thermal machinery**: `tests/HeatTransfer/2D/test1/main.cpp:111-112` uses exactly `{"Fourier"}` + `"HeatTimeDerivative"`; conductivity is `Coefficient(Glossary::Conductivity, cond)` at `:69`; camembert mesh at `:47`.
- **The call chain for the R2 hook is exactly as the plan needs**: `TransientOPE({"Fourier"})` -> `OperatorBase.tpp:944` constructs `FourierNLFormIntegrator` -> `FourierNLFormIntegrator.hpp:54` derives from `DiffusionNLFormIntegrator` -> `FourierNLFormIntegrator.tpp:85-91` pulls `GlossaryType::Conductivity` into the base's `diffusion` store -> the base's `AssembleElementVector/Grad` are the only conductivity call sites. **The plan's hook location is right**, for the residual and the Jacobian both.
- **test1 intergranular reference**: three staggered problems (`OrderParameters`, `MuVac`, `MuGas`) at `test1/main.cpp:484-507`, `mpirun -np 2` in the ctest (`CMakeLists.txt:20`).
- **alouette Runtime**: `src/core/Runtime.cxx:72-115` detects host-owned MPI and tears down only what it owns; `Runtime::mpi_comm()` returns `MPI_COMM_WORLD` (`:154-158`). The 2.2 "host-owns-MPI" consequence is correct.
- **ThermalCell**: `include/alouette/homogenization/thermal/ThermalCell.h:88` takes the communicator as opaque `void*`; `:110-123` confirms unit loads only, caller sweeps the tensor. Correct.
- **MPI/LGPL/GPL reading** (2.5): correct -- a linked binary containing a GPL-3.0-or-later library is GPL-3.0-or-later; SLOTH sources stay LGPLv3.

## 3. Blocking design flaws (would fail late)

**B1 -- Lane F's scale separation is inverted, not merely "explicit" (sections 1.2, 5.2).** From the sources: the macro `test1` default domain is **600 x 1120 nm** with **dx = 5 nm** and a 30 nm interface (`test1/main.cpp:136,143`, `TestParameters`), and the macro mesh resolves 44 nm intergranular bubbles. The plan's micro cell is `examples/15_fission_gas`: **1200 x 1120 nm**, dx = 5 nm, **the same 30 nm interface width**, 44 nm bubbles **on the GB planes the plan proposes to keep** (`examples/15_fission_gas/README.md:72-75`, plan 5.2). So the micro RVE is *larger than the entire macro domain*, the micro and macro discretizations are identical, and the micro duplicates the macro's own physics (GBs, GB bubbles) -- the gas-exchange bookkeeping would double-count the same population. This is not FE2; it is the same problem twice at the same scale. The plan's parenthetical "or a smaller grain RVE" is the actual requirement: the Lane F micro cell must be a **grain-interior-only** periodic cell (no GB planes) with intragranular bubbles at a micro-scale size and interface width, and that configuration's stability ceilings (mobility, dt -- the README records the `1/L` ceilings must be *measured*, never predicted) must be measured before S4. Alternatively the macro domain must be upscaled to many grains. As written, S4 cannot start from the plan's numbers. (The "240-600 nm" figure in 1.2 is also imprecise: 240 nm is a sensitivity-study cell, `IMPLEMENTATION.md:348-353`; the default is 600 nm.)

**B2 -- "The micro communicator is MPI_COMM_SELF" is not implementable today for the micro *evolution* (section 3.9).** Verified: `ThermalCell` accepts a communicator (`ThermalCell.h:88`), but the phase-field evolution does not -- `StabilizedSemiImplicit` hardwires `Runtime::mpi_comm()` (= `MPI_COMM_WORLD`) in its constructor (`src/time/StabilizedSemiImplicit.cxx:91`) and in every reduction (`:527`), `FissionGas`'s refusal path reduces over `Runtime::mpi_comm()` (`src/models/FissionGas.cxx:66-70`), and the M8 Solver does the same (`src/python/solver.cxx:127-188`). Consequences: (a) Lane T S3 (evolving micro) and all of Lane F cannot run "serial per macro rank" -- each micro solver would pencil-decompose over the *whole* world; (b) it is worse than inefficiency: ranks owning *different numbers* of micro cells calling WORLD-reduction paths per cell is the F07 collective-mismatch deadlock, not slowness. The plan must choose, before the ABI freezes the handle semantics: comm-parameterized overloads in alouette (a small, additive API change the plan must explicitly budget -- it currently claims none is needed), or a *replicated-collective* micro layout (every rank co-owns every cell; no API change; costs the plan's SPMD shape and serializes cell solves). S2 would pass (static microstructure needs only ThermalCell-on-SELF); this fails at S3, which is exactly "late".

**B3 -- The layered analytic gate contradicts the isotropic projection (4.1/4.5 vs 3.6/4.3).** A layered micro cell has lambda* = diag(harmonic across layers, arithmetic along). The v1 scalar coefficient is trace/d, which is *neither*: at the plan's lambda_1 = 2, lambda_2 = 40, trace/2 = (3.81 + 21)/2 = 12.4 W/(m K) against the required harmonic 3.81 -- a factor 3.3. `t.layered_steady` and `t.layered_transient` **cannot pass** under v1's isotropic projection, and SLOTH's integrator is scalar-only anyway (`DiffusionNLFormIntegrator.tpp:166`, `gradU *= diffu`). Fix the gate table: either the layered gate uses macro-scale layering of *homogeneous* cells (and says so -- it then tests the macro assembly, with the micro laminate already pinned by `m4.laminate_2d`), or the tensor branch is promoted to v1 for that gate.

**B4 -- The pre-step manager has no stated interposition point; the framework owns the time loop.** SLOTH applications do not drive the loop: `TimeDiscretization::solve()` does (`kernel/include/Time/Time.tpp:404-451`), and neither `TimeDiscretization` nor `Coupling` (`Coupling.hpp:60-90`) exposes a per-step user callback -- `execute`/`update` are private. The plan's 3.5 pseudocode assumes an application-owned loop that does not exist. The kernel-free answer is already in the tree and the plan should adopt it explicitly: **a `Property_problem`-shaped problem declared first in the `Coupling` runs once per macro step before the thermal problem** -- verified: `Coupling::execute` staggers problems in declaration order (`Coupling.tpp:280-297`), `Property_problem::execute` calls the property's `compute()` once per step with times set (`PropertyProblem.tpp:444-447`), and the worked example takes other problems' variables as inputs (`tests/Diffusion/2D/test4/main.cpp:183-196`). This gives R1 *including the manager* fully kernel-free, and gives R2 its manager trigger without a `TimeDiscretization` edit. The alternative (lazy first-eval trigger inside the R2 coefficient) works but hides a side effect inside assembly; reject it in favor of the problem-slot.

**B5 -- Lane F units: the macro is nondimensional, the micro is SI, and the plan forbids the conversion (3.8 vs reality).** `test1/main.cpp:24-27` declares the macro nondimensional (nm, 0.1 s, 64e9 J/m^3); `examples/15_fission_gas` is SI (J, m, s; mu values ~1e-23 J, README:122). The reservoir exchange `s_ex = -k(mu_micro - mu_macro)` requires both potentials in one system, and 3.8's "the interface does not convert units" is unimplementable as spec'ed. Moreover the example README explicitly warns against a per-parameter nondimensional-to-SI table ("map the quantities instead", README:179-183). Decide before S4: run both sides in the test1 nondimensionalization (the alouette `FissionGas` parameters re-expressed through the mapped quantities -- width, decay, `sqrt(kappa m)`, `L kappa`, D, production), or vice versa. This is a design item, not a parameter item.

**B6 -- `ThermalCell` has no conductivity-update path; the plan claims both that none is needed and that reuse is required.** Section 2.2 says "no M4 API change is required for v1" (true only for the *unit-load* restriction), while 3.2 requires "the M4 face precompute re-initializable" and section 8 lists "reuse of the FFT plans across material points (`set_microstructure`)" as a cost lever. The record is otherwise: `ThermalCell` takes lambda at construction, no update path; M6 **rebuilds the cell per snapshot** and calls that decision R14c (`docs/DESIGN_M6_PIPELINE.md:460-467`). At 400 points x every-step updates x 100 steps, rebuild-per-update is ~4e4 backend constructions -- likely the dominant cost. Decide in the plan: budget a `set_lambda`-style M4 API in S0, or adopt rebuild-per-update as v1 with the cost measured in S2. Do not leave both statements in.

**B7 -- Lane T's micro clock has no time scale.** `spinodal_ch` is nondimensional (kappa = 0.125, M = 1, `free_energies/spinodal_ch.json`); the macro clock is SI seconds. `alouette_micro_advance(dt)` with a SI dt on a nondimensional model is a category error unless a declared time-scale factor exists in the config. Related honesty item the plan should state plainly: in v1 the micro sees **only the clock** -- the CH is isothermal and, by linearity of the M4 problem, lambda* does not depend on E at all (the gathered macro gradient is needed only for flux diagnostics). Section 1.1 step 1 implies E drives the cell; it doesn't, in v1. Also: the conductivity map needs the coexistence pair `(c1, c2) = (-1, +1)` for this model -- M6's `PhaseFieldMap(grid, comm, c1, c2)` carries it for exactly the reason AGENTS.md records ("a naive reading produces smooth, plausible-looking, WRONG composites"), and the ABI config sketch has `parameters` (lambda_1, lambda_2) but **no c1/c2**. Add it or make it a loud model-aware refusal; a silent default here is the M3-kernel class of bug.

## 4. Claims found false or imprecise (with citations)
1. "The micro communicator is MPI_COMM_SELF ... the micro FFT is serial" (3.9) -- false for the evolution components today; true only for `ThermalCell`. See B2.
2. "No M4 API change is required for v1" (2.2) -- true for unit loads, false for the conductivity-update/reuse paths the plan itself requires (B6).
3. "The macro test1 cell is 240-600 nm across" (1.2) -- the default is 600 x 1120 nm (`test1/main.cpp:136,143`); 240 nm is a sensitivity cell (`IMPLEMENTATION.md:348-353`). The imprecision hides B1.
4. Lane F scale separation (1.2, 5.2) -- false with the plan's own numbers (B1).
5. `t.layered_*` vs the isotropic projection (4.3 vs 4.5) -- internally contradictory (B3).
6. "no L2 collection in kernel/include" (2.1) -- true as scoped, but `L2_FECollection` exists at `kernel/src/AMR/SlothErrorEstimators.cpp:80,96`. State the precise version.
Everything else in 2.1/2.2 checked out, including every line citation re-derived.

## Environment facts additionally verified
MFEM 4.9.0 installed with `MFEM_USE_MPI`, **without** OpenMP (`config/_config.hpp:47,81,84` -- so Kokkos' OpenMP backend is the *only* OpenMP runtime in the coupled process; no dual-runtime hazard), and **no Kokkos anywhere** in SLOTH's cmake modules (grep: only conditional `find_package(OpenMP)` in `MFEM4SLOTH.cmake:15-31`). `mfem::Mpi::Init(argc, argv)` uses `required = default_thread_required`, a static defined in the compiled libmfem (not in the installed headers -- value unverifiable from this tree); when it equals `MPI_THREAD_SINGLE` it calls plain `MPI_Init`, else `MPI_Init_thread` (`communication.hpp:44-66`). One ordering trap it exposes: this MFEM is built **without exceptions**, so `Mpi::Init`'s `MFEM_VERIFY(!IsInitialized())` *aborts* if MPI is already up -- the coupled main must call `mfem::Mpi::Init` before any `alouette::Runtime::init`. Make that an explicit S0 gate.

## 5. The eight open questions
1. **Spinodal CH first.** It reuses the gated M6 pipeline end to end; bubble porosity needs Lane F's model, its unmeasured stability ceilings, and couples the two lanes before either is gated -- the plan's own 4.6 argument.
2. **R2 as target, R1 as the S0-S1 runnable -- with B4's amendment.** R2 is correctly located (verified call chain), but the manager needs the property-problem interposition point stated, and the R2 type branch sits in the *shared* `DiffusionNLFormIntegrator` base that also carries Fick -- i.e. Lane F's own mu-transport -- so the branch must be gated bit-identical on every existing Fick/Fourier test. R1 (with the manager as a `Property_problem`) is fully kernel-free including the trigger; it is the right first gate.
3. **Base `alouette-multiscale` off `fissiongas-uo2`.** Lane F's macro reference (test1, its ctest, its CSV references) lives there; the hook is additive per the house rule ("keep changes additive", `sloth_trials/AGENTS.md:9`); master would strand the fission-gas lane behind a rebase.
4. **Accept the GPL-3.0-or-later combined binary.** GPL obligations attach on *distribution*; internal CEA research use of the in-process link carries none. Defer the distribution question (it only bites if Collab4Sloth ever conveys the coupled demo), keep the process-level fallback recorded, and never convey the linked binary without GPL notice. The plan's legal reading is verified correct; only the policy is open, and it does not block S0.
5. **The 2D thermal slab first.** Every Lane F prerequisite (B1 scale, B5 units, RVE configuration, reservoir stability) is open; Lane T alone can be gated green through S3.
6. **Reservoir formulation: yes -- but only after the RVE is redefined per B1 and the unit mapping per B5.** Keeping the periodic contract via a reservoir (rather than a Dirichlet cut) is the right call and the non-periodic extension is correctly deferred to its own design; as currently configured (GB planes kept in the micro, 30 nm interface in both) the formulation is right but the *cell* is wrong.
7. **Design the interface for ~10^4 material points (a 100x100-element 2D macro mesh), 64^2 micro cells; gate the demo at 400.** The manager's data structures, the update-cadence parameter, and above all the macro+micro checkpoint format must not bake in 400; the ABI handle pool and the map are the parts that are expensive to change later.
8. **Rectangle.** The analytic 1D gates need it; `camembert2D.msh` is a curved pellet sector with no 1D profile -- use it as a later, non-analytic "realistic geometry" gate.

## 6. Risks the plan misses
- **The MPI-init ordering abort**: a coupled main that touches `Runtime::init` before `mfem::Mpi::Init` dies by `MFEM_VERIFY` abort, not an exception. S0 gate.
- **SLOTH-side restart machinery is unverified for `t.checkpoint`.** `TimeDiscretization` has an `initial_iteration` parameter and `Saves/` output, but I found no demonstrated restart-a-macro-simulation path; the macro+micro bit-identical restart gate may require building SLOTH-side restart first. Inventory in S0.
- **400 heFFTe backend instances in one process** (one per micro handle, or per reconstruction under B6): memory and construction cost are S2 measurements, but the per-instance plan construction is the specific number to record.
- **The R2 branch perturbing the shared base**: `DiffusionNLFormIntegrator` also serves `FickNLFormIntegrator` -- Lane F's mu transport. The type branch must leave existing paths bit-identical, gated.
- **The coexistence pair in the ABI config** (B7): without `(c1, c2)`, the conductivity map silently invites the raw-[0,1] reading AGENTS.md explicitly forbids.
- **Lane F's macro source injection**: the mu problems use `{"Fourier","PhaseChangeSource","MassSource"}` (`test1/main.cpp:466-476`); the micro exchange arrives as a MassSource-like term, which is an *additive integrator registration* (the four touch points in `sloth_trials/AGENTS.md`) -- cheap, but it is a second SLOTH-side change the plan doesn't list.
- **ABI hygiene (non-blocking)**: `kind` conflates the model with the lane -- Lane T needs a phase-field model *and* the thermal cell in one handle, so make `model` + the query functions carry the semantics; `set_microstructure` needs a dims count; `exchange` must be a species array (2 values); the spinodal time-scale factor needs a config slot (B7).

**Bottom line.** Amend B1-B7 in the note (they are plan edits, not code), then start S0. The build-tree half can start today.

---

### mistral (mistral-large-4)

All verification is done. I have read the plan in full, the alouette sources it relies on, and the SLOTH tree (coefficients, integrators, time/coupling loop, both test applications, build files, MFEM headers in the SLOTH spack, and the workspace docs). Here is the review.

## 1. Verdict

**APPROVE WITH CHANGES.** Stage S0 (contract, two build trees, ABI stub, SLOTH skeleton, homogeneous-micro heat test) may start once the blocking changes below are made to the plan text, the frozen C ABI, and a small additive alouette API. Lane T's architecture is sound and its micro side is genuinely reusable. **Lane F as specified is not buildable** -- its scale separation is inverted with the plan's own numbers -- and must be re-scoped before S4 is designed (this does not block S0). The plan's central MPI claim ("micro handles are created on `MPI_COMM_SELF`, rank-local") is **false for the phase-field path with the current alouette API**, and S0 freezes the ABI, so the communicator plumbing must land in S0.

## 2. What I verified before disagreeing

Verified TRUE in the sources: the coefficient callback sees no element/quadrature point (`FunctionCoefficient.hpp:48-59`); `MfemCoefficient` wraps SLOTH to MFEM, the opposite direction (`MfemCoefficient.hpp:39,91-119`); `FourierNLFormIntegrator : DiffusionNLFormIntegrator` and overrides **only** `get_coefficients()` (`FourierNLFormIntegrator.hpp:54-56`, `.tpp:68,85-91`), so the thermal residual (`DiffusionNLFormIntegrator.tpp:156-167`, coefficient call at `:158`) **and** Jacobian (`:230-247`, calls at `:230` and `:232-234`) both flow through the base's call sites -- the plan's hook location does reach the heat problem; the frozen-`lambda*` tangent claim is consistent with the Jacobian structure (it differentiates the coefficient w.r.t. `u` at `:247`, not w.r.t. `gradU`, so a frozen coefficient is exactly the existing tangent). `PropertyBase` is vector-in/vector-out (`PropertyBase.hpp:45-90`), `PB_PROPERTY` is `tests.hpp:129`, used in `test4/main.cpp:183-196`. FE spaces are H1-only for problems (`tests.hpp:40`; the only L2/RT uses are AMR flux smoothing in `kernel/src/AMR/SlothErrorEstimators.cpp:80-96`). `HeatTransfer/2D/test1` is as described (camembert GMSH mesh, `{"Fourier"}`+`"HeatTimeDerivative"`, `Coupling`, `TimeDiscretization`, direct `MPI_Finalize`). `test1` is the three-problem staggered coupling, ctest `mpirun -np 2 -fi -nb 1` (`test1/CMakeLists.txt:18-22`). SLOTH is C++20 (`CMakeLists.txt:8`), LGPLv3 (`LICENSE:1-2`), built with `/usr/bin/g++` over spack MFEM 4.9.0 / hypre 3.1.0 / OpenMPI 5.0.10 (`build/CMakeCache.txt:34,269`; `config.mk:18,29-30,74`). `Runtime` host-owns-MPI detection is exactly as claimed (`Runtime.cxx:87-115,123-144`). `ThermalCell` takes an opaque `void*` comm, accepts unit loads only, and the caller sweeps (`ThermalCell.h:88-93,111-123`; `ThermalCell.cxx:412-420`). `PhaseFieldMap` takes `(grid, void* comm, c1, c2)` (`PhaseFieldMap.h:126`). M6 rebuilds a fresh `ThermalCell` per snapshot and records `set_lambda` as a *future* optimization (`examples/14_effective_properties/README.md:125-130`). The fork remote is `tbarani/SLOTH` (`SLOTH/.git/config:15-17`); alouette HEAD is `sloth-coupling`.

## 3. Blocking design flaws

**B1 -- The plan's MPI claim is false for the phase-field micro path (blocks S0's ABI freeze).** `StabilizedSemiImplicit` takes **no communicator** (`StabilizedSemiImplicit.h:108-109`: `(grid, model, dt)`) and hardwires `Runtime::mpi_comm()`, which returns `MPI_COMM_WORLD` unconditionally (`Runtime.cxx:154-158`): the FFT backend is built over WORLD (`StabilizedSemiImplicit.cxx:90-91`), `lyapunov()` reduces over WORLD (`:527,581-582`), and `save/load_checkpoint` pass WORLD (`:597-598,613-614`). `FissionGas`'s `guarded_cells` calls `core::collective_failure` over `Runtime::mpi_comm()` **on every model call** (`FissionGas.cxx:57-74`, comm at `:66-70`). Consequences at macro np>1: each rank's micro heFFTe plan decomposes its cell across the whole world while the other ranks are transforming *their* cells -- mismatched collectives, wrong data or hang; `lyapunov`/checkpoint reduce across cells; and `guarded_cells`' unconditional WORLD reduction **deadlocks whenever ranks own different numbers of material points**. Only `ThermalCell` and `PhaseFieldMap` are comm-parameterized -- the M4/M6 half of Lane T is fine; the evolving-micro half (Lane T S3) and all of Lane F are not. The plan's 2.2 sentence "The solver also takes the MPI communicator as an opaque `void*`" is true of `ThermalCell` only. **Fix (small, additive, default-preserving):** an optional communicator on `StabilizedSemiImplicit` (inherited by `AdamsBashforthMoulton`, which overrides only `apply_update`), defaulting to today's WORLD behaviour so every pinned number stays byte-identical, plumbed to the backend, `lyapunov` and the checkpoint; plus a comm path for `FissionGas`'s `guarded_cells`/`derived_field` (a per-handle serial-comm setter on the model is the least invasive; the `Model` interface has no comm today). The ABI must carry the caller's communicator choice (default `MPI_COMM_SELF`). This belongs in S0: the ABI is frozen there and the serial-comm behaviour is part of its contract.

**B2 -- Lane F's scale separation is inverted (blocks S4's design, and the plan text now).** test1's domain is lx = 600 nm across the boundary, ly = l_gb*nb = 224*5 = 1120 nm along it, dx = 5 nm -> 120x225 elements, ~27,000 macro elements (`test1/main.cpp:70-146,241-243`; the ctest is `-nb 1` -> 600x224 nm). The example's micro cell is 1200x1120 nm = 240x224 voxels (`examples/15_fission_gas/README.md:44-53,72`) -- it is, in the README's own words, the *periodic mirror of the whole reference domain*, not a grain-interior RVE. So the "micro" cell is **2x the macro domain's x-extent, equal to its y-extent, and 240x224 macro elements**. One RVE per macro element would mean ~27,000 cells of 53,760 voxels each ~= 1.45e9 micro voxels per step against 27,000 macro DOFs -- the micro work would be ~50,000x the macro work. "240" also matches nothing in test1 (lx=600, ly=224*nb). This is not scale separation; it is the same simulation twice at the same scale. **Fix:** re-scope Lane F before S4 -- either a genuinely coarse macro problem (elements >= RVE, which for a 30 nm interface means a different macro model than test1), or re-cast Lane F as a domain-decomposition/partition coupling rather than FE2. Also note the plan's own section 1.2 concedes the micro cell "with intragranular bubbles" does not exist yet -- `examples/15_fission_gas` carries *intergranular* bubbles on its two GB planes; the intragranular population needs a new IC, gates, and representativeness argument.

**B3 -- The Lane T conductivity map formula is the house's own M3-kernel-class error (blocks the ABI config freeze).** M6's `HInterpolation` is `h(f_2)*lambda_2 + (1-h(f_2))*lambda_1` with the **quintic** `h(x) = x^3(6x^2-15x+10)` applied to the **lever-rule fraction** `f_2 = (phi-c1)/(c2-c1)` (`PhaseFieldMap.h:63-74`), and `spinodal_ch` has wells at **+-1** (`free_energies/spinodal_ch.json:10`). Example 14 states the rule verbatim: "coexistence pair (-1, +1) -- the wells; never a [0,1] reading" (`README.md:102-106`). Passing raw phi into the quintic gives h(-1) = -31. **Fix:** plan text + ABI config must declare the coexistence pair `(c1,c2)` and the map must be the M6 lever-rule map.

**B4 -- The first analytic gate contradicts the v1 isotropic projection (blocks the S1/S2 gate design).** A layered microstructure is maximally anisotropic: at the plan's own lambda_1=2, lambda_2=40, the series value is 2/(1/2+1/40) = **3.81**, the parallel value is **21**, and the projection is **12.4** -- the projected conductivity is 3.26x the exact series value, so a strip loaded across the layers fails the gate by ~226%. **Fix:** either pull the tensor branch (v2) forward for the layered gate, or build the analytic gates on a statistically isotropic microstructure and measure the laminate anisotropy as the plan already intends.

**B5 -- The pre-step manager has no interposition point as the plan describes (blocks the S0 SLOTH skeleton).** `TimeDiscretization::solve()` drives the loop and `execute`/`update`/`time_management` are **private** (`Time.hpp:53-81`, loop at `Time.tpp:415-441`); the application cannot interpose. `Coupling::execute/update/post_processing` are public (`Coupling.hpp:77-82`), so the driver *can* drive the loop itself -- at the cost of re-implementing the dt ramp (trivial, it is a `std::function<double(double)>`), the convergence early-exit and unified VTK saves, which test1 needs. **Fix:** name the point -- either one additive pre-step callback in `TimeDiscretization::solve()` (recommended; Lane F needs the ramp and the saves), or the driver-driven `Coupling` loop (kernel-free).

**B6 -- R2's hook sketch does not survive SLOTH's by-value coefficient storage (blocks the hook design).** `Coefficients` stores `std::vector<Coefficient>` **by value** (`Coefficients.hpp:52`, `add` at `:63`), `get_coefficient` returns `std::optional<Coefficient>` by value (`SlothNLFormIntegrator.hpp:89-90`), and `compute_coefficient` takes `Coefficient` by value (`:92-93`) -- a derived virtual is sliced at every one of those. The `std::shared_ptr<FunctionCoefficient>` inside `SlothBaseCoefficient` (`SlothBaseCoefficient.hpp:49`) **does** survive slicing. **Fix:** the multiscale state lives in a `FunctionCoefficient` subclass; the type test is a `dynamic_cast` on the held `shared_ptr` (reachable through a small non-virtual predicate on the base); the `eval_at(Tr, ip, ...)` branch sits at the two call sites in `DiffusionNLFormIntegrator.tpp` (`:158` and `:230`), which have `Tr` and `ip` in scope. Still additive; the plan should record the slicing constraint.

**B7 -- Lane F's reservoir exchange is a model extension, not plumbing (must be stated for S4).** `s_ex = -k(mu_micro - mu_macro)h_m` does not exist in `FissionGas` -- its only inventory-changers are the production `Va*s_s0*(1-h)` and the flux divergence. Adding an externally-driven source changes the conservation identity the existing `fission_gas.*` gates pin (inventory change = integrated production). **Fix:** S4 must scope new model code + new bookkeeping gates, not just the ABI's `exchange` query.

**B8 -- The FFT-plan-reuse cost lever does not exist (required for S2/S3, must be a named deliverable).** Today each `ThermalCell` owns its `unique_ptr<FftBackend>` (`ThermalCell.h:207`), the voxel conductivity has no update member and the face precompute runs once at construction (`ThermalCell.cxx:47-51,382-389`), and the house's own record is "a fresh `ThermalCell` per snapshot... a `set_lambda`-style API is a recorded optimization" (`examples/14.../README.md:125-130`). **Fix:** scope the `set_lambda`-style in-place update (re-running the face precompute, and the halo if ever np>1 per handle) as an explicit S2 deliverable, or accept rebuild-per-update and drop plan reuse from the levers until a shared-backend API exists.

## 4. The eight open questions

1. **Spinodal CH first.** (Reuses the fully gated, fully comm-parameterized M6 stack; needs no new model.)
2. **R2, with two corrections.** Verified the hook reaches both the thermal residual and Jacobian (B6's slicing fix applies). But R2 alone gives no per-step manager call -- pair it with the named pre-step interposition (B5). R1 stays the kernel-free fallback for the coefficient only.
3. **`fissiongas-uo2`.** (Carries test1 and the study reports; the branch is already the sanctioned local-divergence channel.)
4. **Accept the GPL-3.0-or-later combined binary for this coupling.** LGPLv3 section 4 permits conveying a Combined Work under terms that allow modification of the Library portions and reverse engineering for debugging, which GPL-3.0-or-later does; alouette is already GPL-3.0-or-later (FFTW GPLv2+ is the binding constraint), and the SLOTH-side patch stays LGPLv3 in the SLOTH repo.
5. **The 2D thermal slab (Lane T).** Its micro side is gated and comm-parameterized and its macro side has analytic gates; Lane F is blocked by B2 and needs a model extension (B7).
6. **Accept the periodic reservoir formulation, but re-scope the macro problem first.** The reservoir is the only formulation that keeps alouette's periodic contract. But on test1's 5 nm mesh the RVE is 240x the macro element (B2), so "one RVE per macro element" is an inversion; and the reservoir term is new model code (B7). Do not start S4 until the macro problem is re-specified.
7. **Design the ABI for one handle per material point with a reuse path; demo at 400 points (20x20), 64^2 cells, np <= 4.** The layout is serial-micro-per-rank; the PRRTE 4-slot limit caps np at 4 without oversubscribe. Do not commit to a production envelope before the S2 cost measurement -- and drop FFT-plan reuse from the levers until B8's API exists.
8. **Rectangle first.** The camembert GMSH mesh has no analytic solution; add it only as the `t.homogeneous` regression against the standalone test's reference.

## 5. Risks the plan misses

- Handle-construction cost and footprint (400 handles x heFFTe plan + Kokkos views + ThermalCell buffers); S0's stub should measure it.
- heFFTe 2.4.1 (2024) over OpenMPI 5.0.10 (2025) is unmeasured; a failure would likely be a hang or wrong result in the MPI tests, not a build failure -- so the S0 gate must run the `mpi`-labelled suite entries, not merely configure and build.
- PRRTE slot limit vs the suite: np <= 4 fits; `m2.strong_scale` needs a quiet machine; record the environment in the S0 results.
- MFEM's MPI thread level is unverifiable from the installed tree (the static lives in `communication.cpp`, not shipped); alouette keeps all MPI calls on the main thread (verified at every call site), so SINGLE and FUNNELED both work; the S0 gate should assert "no MPI from Kokkos worker threads" and print the provided level.
- Kokkos/MFEM threading: MFEM is built `MFEM_USE_OPENMP = NO` (`config.mk:29-30`); the only OpenMP runtime in the coupled process is libgomp 13.3 -- one runtime, no conflict; the real risk is oversubscription, which `OMP_NUM_THREADS=1` addresses.
- **SLOTH test1's saved switching-function names are swapped.** `SwitchingFunctionBubble` is saved under the name `"h_g1"`, and `SwitchingFunctionGrain1` under `"h_b"` (`test1/main.cpp:339-344`). Lane F's phase selection reads the matrix switching function -- the adapter must read the correct fields (h_m = h_m1 + h_m2), not the mislabeled ones.
- Micro checkpoint at np>1 needs the B1 comm fix; gate `t.checkpoint` accordingly.
- `sloth_trials/CLAUDE.md` says SLOTH is C++17 (line 9); `SLOTH/CMakeLists.txt:8` sets C++20. The plan is right; the workspace doc is stale -- fix it so the next reviewer doesn't trip on it.

## 6. Claims found FALSE or unverifiable

FALSE: the MPI_COMM_SELF/rank-local claims (3.2, 3.9) for the phase-field path; "The solver also takes the MPI communicator as an opaque void*" (2.2, true only of ThermalCell); "the macro test1 cell is 240-600 nm across" (1.2 -- test1 is 600x1120 nm at dx=5 nm); the Lane F scale separation (1.2, 5.2); the section 4.2 HInterpolation formula as written (the raw-field reading M6 explicitly rejects); `t.layered_steady` vs the isotropic projection (mutually inconsistent); section 3.6's "a SlothBaseCoefficient subclass whose virtual eval_at is called when the coefficient is of that type" (sliced by value storage); section 3.5's "manager owned by the coupling driver, before the macro assembly" (the driver cannot interpose); section 8's "reuse of the FFT plans across material points" (no such API exists).

Unverifiable from the trees (not contradicted): the spack version string and the gcc 9.5/11.5 compiler list (chair-measured, accepted); the commit hashes (no git access); MFEM's `default_thread_required` value (defined in `communication.cpp`, not installed); the section 2.4 concretization table (chair dry-ran it; heffte/fftw/kokkos/hdf5/nlohmann-json are indeed absent from the SLOTH spack view).

---

### deepseek (deepseek-v4-pro)

I've read the design plan fully and verified its claims against both source trees. Here is my assessment.

## 1. Verdict

**APPROVE WITH CHANGES -- start S0, but amend the plan before S0 exits.** S0 itself is low-risk (install the coupling spack env, rebuild alouette over OpenMPI 5.0.10, run the suite, freeze the C ABI, a null-micro SLOTH test). But four blocking design flaws are currently embedded in the plan and will surface as late, hard-to-diagnose failures in S2/S3 (Lane T) and S4 (Lane F). Two of them -- the MPI/communicator story and the Lane F scale separation -- are severe enough that S1/S2/S4 as written would be built on false premises.

## 2. Blocking design flaws

### B1. The MPI/communicator story is false for the phase-field micro solvers.

`StabilizedSemiImplicit` has no communicator parameter (`StabilizedSemiImplicit.h:108`: `(grid, model, dt)`), builds the FFT as `make_heffte_backend_c2c(..., Runtime::mpi_comm())` at `StabilizedSemiImplicit.cxx:90-91`, reduces over it in `lyapunov()` (`:527`) and uses it in the checkpoint path (`:598`, `:614`). `FissionGas`'s refusal path does the same: `guarded_cells` -> `core::collective_failure(..., Runtime::mpi_comm())` (`src/models/FissionGas.cxx:66-70`). `Runtime::mpi_comm()` hardwires `MPI_COMM_WORLD` (`src/core/Runtime.cxx:154-158`). At macro np>1, each rank's micro solver builds a heFFTe plan over the whole world -- mismatched collectives, the exact F07 hang class; `guarded_cells`' unconditional WORLD reduction deadlocks whenever ranks own different numbers of material points. Only `ThermalCell` and `PhaseFieldMap` are comm-parameterized. **Fix:** either (a) thread a communicator through `StabilizedSemiImplicit` (constructor, backend factory, `lyapunov`, checkpoint) and `FissionGas` -- a real time-layer and model API change the plan never lists -- or (b) scope v1 to a `np=1` macro (where `MPI_COMM_WORLD` is trivially `MPI_COMM_SELF`) and defer the `t.rank_invariance np=1,2,4` gate to a later re-design. The plan must pick one explicitly; today it asserts (a) as already true.

### B2. Lane F's scale separation is inverted and the "micro RVE" is the wrong microstructure.

The macro test1 domain is 600 nm across (`control_lx`, `test1/main.cpp:136`) x 1120 nm along (`ly = l_gb*nb_bubbles = 224*5`, `:128`, `:85`, `:241`) at `dx = 5 nm` (`:143`). The plan's "240-600 nm across" is wrong: 600 is the across dimension; "240" is a conflation of `l_gb = 224 nm` (per-bubble spacing along the boundary, `:128`). The proposed micro RVE is the example cell, 1200 x 1120 nm (`examples/15_fission_gas/README.md:72`) -- twice the macro grain size -- and it is the **bicrystal** (two grain boundaries, ten 44 nm GB bubbles; `README.md:44-70`), i.e. the *intergranular* structure the macro already resolves. The macro element (5 nm) and the micro voxel (5 nm) are the **same resolution**, so there is no sub-macro-element physics to homogenize. This is a re-scoping, not a tweak: a genuine intragranular micro cell must be a sub-grain volume (<< 600 nm) with intragranular bubbles, and the macro mesh must be coarsened -- or the plan must state that test1 at dx=5 nm already resolves everything and Lane F has no scale to exploit as designed.

### B3. The conductivity map formula in section 4.2 is the exact bug M6 records and fixed.

`spinodal_ch` has wells at **+/-1** (`free_energies/spinodal_ch.json:10`, `(phi^2-1)^2/4`), and `PhaseFieldMap`'s `HInterpolation` uses the **lever-rule fraction** `f_2 = (phi-c1)/(c2-c1)` with the Moelans quintic, not the raw field (`PhaseFieldMap.h:63-74`, `:126`). The M6 note's R1/D2 explicitly records that a raw `[0,1]` reading on this model produces "a smooth, self-consistent, plausible-looking WRONG composite." The plan must say it uses `PhaseFieldMap(grid, comm, -1.0, +1.0)`, not `h(phi)`.

### B4. The `t.layered_steady` gate contradicts the v1 isotropic projection.

A 2D layered cell gives `lambda* = diag(lambda_harmonic, lambda_arithmetic)`; the isotropic projection is `(lambda_h + lambda_a)/2`, which is **not** the harmonic mean, so the gate as specified cannot pass under v1's scalar assembly. Fix: make the layered gate genuinely 1D, or make the tensor branch v1 for that gate, or change the reference to the isotropic-projected value (the house rule "the reference must be derived from the same bookkeeping as the thing measured").

### B5 (non-blocking but must be stated). Two under-specified prerequisites.

- **No conductivity-update path.** `ThermalCell` takes `lambda_voxels` at construction and has **no setter**; M6's own note records per-snapshot rebuild as the v1 form and `set_lambda` as the recorded optimization (`DESIGN_M6_PIPELINE.md:460-467`). The plan's section 3.2 "the `set_microstructure` path exists for that reuse" and section 8's "reuse of the FFT plans across material points" lever do not exist.
- **No interposition point.** SLOTH's `TimeDiscretization::solve()` owns the loop (`Time.hpp:93`; `Time.tpp:415-425`, no application hook). The "pre-step manager ... exactly one interposition point per macro step" (section 3.5) has no place to hook today. Either a kernel hook (like R2) or driving `Coupling::execute()` manually per step (`Coupling.hpp:77`) is required; the plan doesn't say which.

## 3. Answers to the eight open questions

1. **Spinodal CH first.** (Reuses the gated M6 pipeline end to end; matches the house 2D-first rule.) 2. **R2.** Verified: the conductivity is consumed in `DiffusionNLFormIntegrator::AssembleElementVector/Grad` (`DiffusionNLFormIntegrator.tpp:156-167` residual, `:230-247` Jacobian), and `FourierNLFormIntegrator` derives from it (`FourierNLFormIntegrator.hpp:53-54`, `:68`), so a hook there reaches the heat problem exactly. `Tr` (hence the element) is in scope at both call sites, and `gradU` is computed before `compute_coefficient` (`:157-158`). R1's nodal H1 smoothing of an element-wise `lambda*` is a real accuracy loss, and the "H1 only, no L2" finding is confirmed (`Sloth/tests.hpp:40`). 3. **`fissiongas-uo2`.** 4. **In-process GPL-3.0-or-later is legally fine; prefer process-level by default.** LGPLv3 section 4 permits conveying the Combined Work under GPLv3; one nuance: SLOTH's kernel is header-only (templated), so the LGPLv3 section 4(d)(1) "relinking" condition is satisfied by the headers themselves -- not a blocker. 5. **2D thermal slab + spinodal.** 6. **Periodic reservoir is acceptable, but only after B2's re-scope.** 7. **The demo envelope, stated** (one RVE per macro element on a 20x20 mesh, 400 material points, 64^2 micro, np<=4; don't design for production; revisit after the S2 cost measurement). 8. **Rectangle.**

## 4. Risks the plan misses, and false claims found

FALSE: section 3.9/2.2 "micro communicator is `MPI_COMM_SELF`"/"the solver takes the communicator as opaque `void*`" (false for the phase-field integrator and `FissionGas`; only `ThermalCell` accepts one); section 1.2 "the macro test1 cell is 240-600 nm across" (false; it is 600x1120 nm); section 1.2/5.2 "the micro RVE is a grain interior (the example's 1200x1120 nm cell)" (false; that cell is the full bicrystal with two GBs and ten GB bubbles, larger than the macro grain); section 4.2 the conductivity formula `h(phi)` (contradicts the actual `PhaseFieldMap` lever-rule `h(f_2)` and the **+/-1** wells; the M6 R1 trap); section 3.2 "`set_microstructure` path exists" (false; `ThermalCell` has no update path, and M6 records per-snapshot rebuild as the v1 form).

Verified-correct claims: the coefficient callback does not see the element/qp; the bridge wraps the other way; the thermal call chain is `FourierNLFormIntegrator -> DiffusionNLFormIntegrator` with the conductivity consumed via `compute_coefficient` on value spans only (`DiffusionNLFormIntegrator.tpp:158,230`); H1-only collections; SLOTH is C++20 and LGPLv3; the test1 framework drives the time loop with no per-step hook (`Time.tpp:415-425`).

RISKS MISSED: (1) `Runtime::mpi_comm()` ignores the host communicator entirely -- even the host-owns-MPI detection only avoids double `MPI_Init`; it does not make alouette *use* SLOTH's communicator, so if SLOTH ever splits `MPI_COMM_WORLD`, alouette still reduces over the world. B1's fix must answer "which communicator do alouette's collectives reduce over". (2) Kokkos init is explicit and terminal (Kokkos 4.7 refuses re-init after an owned teardown) -- the coupling glue must call `Runtime::init()` before the first micro solve and must not tear down a runtime SLOTH needs. (3) MPI thread level: `mfem::Mpi::Init` requests `default_thread_required` (value lives in the compiled library; treat as to-be-verified); compatible because alouette performs its collectives on the main thread outside Kokkos `parallel_for` regions. Worth an explicit S0 assertion. (4) Second OpenMP runtime: SLOTH itself has **no Kokkos dependency** (grep of the SLOTH tree is empty). The risk is alouette's Kokkos `+openmp` vs MFEM/hypre's OpenMP; both are GCC 13.3 `libgomp`, benign today, but it is the same ABI hazard the alouette AGENTS.md flags; pin both sides to the same `gcc-runtime` 13.3. (5) The tensor-vs-scalar assembly is deeper than section 4.3 admits: the layered gate -- the plan's own first analytic gate -- already needs the tensor branch. (6) `FissionGas::derived_field` is collective (via `guarded_cells` -> `Runtime::mpi_comm()`, `FissionGas.cxx:454`): the plan's "micro calls are rank-local, no cross-rank collective" is already violated by any micro query that touches `derived_field` (e.g. reading `mu_g` for the Lane F exchange), independently of B1.

**Bottom line:** start S0, but only after the plan text is corrected (B2, B3, B4), the ABI is frozen with the communicator choice and the coexistence pair (B1, B3), the S0 scope is amended to include the additive communicator plumbing with a serial-comm smoke test (B1), the SLOTH skeleton names its interposition point and the R2 hook is redesigned around the slicing constraint (B5, B6), and S4 is explicitly gated on a Lane F re-scope plus the reservoir model extension (B2, B7).

---

### qwen (qwen3.8-max)

I have read the design plan in full and verified its claims against both source trees. All source checks are done. Here is my assessment.

## 1. Verdict: APPROVE WITH CHANGES

S0 may start. The build-tree work, the ABI freeze, and the SLOTH skeleton are sound and mostly untouched by the flaws below. But five items are blocking before the stages that depend on them, and the plan text must be corrected first, because two of its load-bearing claims are false as written against the sources it cites. The plan's SLOTH-side source verification is, to its credit, accurate: I checked every line citation in section 2.1 (CMakeLists.txt:8-9, FunctionCoefficient.hpp:48-59, Coefficient.hpp:62-74, DiffusionNLFormIntegrator.tpp:156-167 and :230-247, MfemCoefficient.hpp:39-124, tests.hpp:129, test4 main.cpp:183-205) and all are exact. The failures are on the alouette side and in the Lane F physics.

### Blocking changes

**B1. The MPI_COMM_SELF design does not work today, and the plan implies it does.** (`Runtime::mpi_comm()` hardcoded WORLD, `Runtime.cxx:154-158`; `ThermalCell.h:88` takes an opaque comm so the M4 cell is fine; `StabilizedSemiImplicit.cxx:90-91` backend, `:527` lyapunov, `:598`/`:614` checkpoints; `FissionGas.cxx:66-70` guarded_cells, which also covers its collective `derived_field`.) In a macro run at np=4 where each rank advances its own material points, every micro `advance()`, `lyapunov()` and refusal reduction becomes a cross-rank collective mixing different cells: garbage results at best, deadlock when the per-rank cell counts differ. **Required: a communicator-injection change in alouette, scoped in S0.** Either a comm parameter threaded through `StabilizedSemiImplicit` (constructor, lyapunov, both checkpoint paths), its ABM subclass, and `FissionGas`, or a `Runtime`-level comm override defaulting to WORLD (set once by the adapter to `MPI_COMM_SELF`). The override is fewer touch points but is global mutable state; either way it must be pinned by a rank-invariance gate with np>1 macro ranks and per-rank-distinct micro cells, which is precisely the configuration that breaks today. The `t.rank_invariance` gate as written would not catch this unless it asserts the micro responses are per-cell identical across macro np, so say that explicitly.

**B2. Lane F's scale separation is inverted, and the exchange double-counts.** SLOTH test1's macro domain is 600 nm across by 1120 nm along the boundary, at dx = 5 nm (`test1/main.cpp:132` "default is the 0.6 um edge-to-edge distance", `:141-143` "a 600 x 1120 nm cell is 27e3 elements", `control_dx = 5.` at `:143`); the ctest shape is 600 x 224 (`-nb 1`, CMakeLists.txt:20). The plan's proposed micro RVE is alouette's example cell, 1200 x 1120 nm (`alouette/examples/15_fission_gas/README.md:44-51,72`), which the README states is the periodic mirror of test1 itself: same bubbles, same grain boundaries, same grain size. So the "micro" cell is twice the macro domain in x and equal in y, and it contains the very intergranular bubbles and GB planes the macro problem resolves. Also note the README's own warning (:67-70): shrinking the cell to 600 nm "is a different microstructure", so the hedge "or a smaller grain RVE" cannot be discharged by rescaling the example. **Required: Lane F v1 must be re-specified.** The coherent options: (a) a pure grain-interior RVE with no GB planes and an intragranular bubble population (new initial condition, and the micro production term either off or accounted once), with the macro domain grown to a multi-grain cell much larger than one grain; or (b) keep test1 as macro and demote Lane F v1 to a mechanism demonstration with no physics claim. What the plan may not do is present option (b)'s configuration with option (a)'s language.

**B3. Lane F's units claim is wrong on the macro side.** Plan section 3.8 says "Lane F: SI for the dimensional quantities". test1 is not SI: "Units are those of the non-dimensionalisation used in the reference: lengths in nm, times in [tau*]" (`SLOTH/tests/Studies/fissiongas/test1/main.cpp:24`), and alouette's own example README (:173-183) records that the reference CSV columns are labeled `Time[s]`/`Density[J.m-3]` while the values are nondimensional, and warns "Do not build a per-parameter nondimensional-to-SI table (their nondimensionalization is not one coherent system for every parameter); map the quantities instead." The exchange term subtracts a macro chemical potential in SLOTH's units from a micro one in joules. **Required: an explicit quantity-mapping table (mu, c, time, length, source density, exchange) as an S4 deliverable, with a gate that pins the conversion both ways before any exchange number is computed.**

**B4. The isotropic projection contradicts the plan's own first analytic gate.** For the layered micro cell at the demo's 20x contrast, lambda*_xx = harmonic ~= 3.81, lambda*_yy = arithmetic ~= 21, and the v1 isotropic projection trace/d ~= 12.4. `t.layered_steady` demands the analytic 1D series profile, which needs the harmonic value in the flow direction; with the projection the gate fails by ~3x, not by discretisation error. **Required: either the layered gates run with the directional/tensor coefficient (pulling the R2 tensor branch into S1/S2), or they are redefined as scalar-coefficient 1D special cases and the isotropic projection is scoped to the statistically isotropic spinodal demo only.**

**B5. The section 4.2 conductivity formula is the raw-[0,1] trap on the plan's own model.** `spinodal_ch` has wells at phi = **+/-1** (`free_energies/spinodal_ch.json:10`), and `h(phi) = phi^2(3-2phi)` is meaningless on [-1,1] (h(-1) = 5). M6's note flags precisely this. **Required: section 4.2 must specify `PhaseFieldMap(c1=-1, c2=+1)` + `scalar_property` (the lever fraction (phi+1)/2), which is what "the M6 HInterpolation" actually means.** One sentence fix, but it is the house's most expensive bug class and the plan currently prints the wrong formula.

### Must-fix before S2 (not S0-blocking)

**C1. Name the interposition mechanism.** `TimeDiscretization::solve()` is a monolithic loop (`Time.tpp:404-451`); no per-step callback and no public single-step entry. The working kernel-free mechanism is the duck-typed problem slot: `Coupling::execute` calls `problem.execute(...)` over its template args in declaration order (`Coupling.tpp:270-297`), and test4 proves the pattern with `PB_PROPERTY` declared ahead of the transport problem (`tests/Diffusion/2D/test4/main.cpp:183-196`). So an application-level `AlouetteManagerProblem` (or a `PropertyBase` subclass behind `PB_PROPERTY`) placed first in the Coupling is exactly one interposition per macro step, no kernel edit. R1's "no SLOTH kernel change" is true only via this route, and the plan never says so. Write it into sections 3.5/3.6.

**C2. Decide the reuse path before freezing the ABI.** `ThermalCell` has no conductivity setter; the face precompute, halo and FFT backend are construction-time (`ThermalCell.h:88-93,256-257`; M6's R14c record). The ABI's `set_microstructure` and section 8's "reuse of the FFT plans" are therefore new alouette API, not existing levers. Since S0 freezes the ABI, decide in S0 whether v1 semantics are rebuild-per-call (cheap to ship, per-point per-step heFFTe plan creation ~8000 times in the demo) or a re-initializable cell (the recorded M4 optimization). Freezing `set_microstructure` with rebuild semantics behind it is acceptable if stated.

**C3. Declare the Lane T micro time scale.** The macro clock is SI; the `spinodal_ch` model is nondimensional. "The micro phase field is advanced by the macro clock" needs a declared time-scale factor, or S3's "same physical time" is undefined. Relatedly, section 1.1's "evolves under the thermal history" oversells v1: temperature never enters the CH micro; the coupling is morphology-only. Section 3.3 admits this ("the v1 models are isothermal"); make section 1.1 agree.

**C4. ABI init/finalize entry points.** The sketch has no `alouette_micro_init/finalize`. Someone must call `Runtime::init` after `mfem::Mpi::Init` (the host-owns-MPI path works exactly as section 2.2 says) and must tear Kokkos down before SLOTH's `MPI_Finalize` (heat test1 calls it at main.cpp:141) and before MFEM's `Mpi` singleton destructor (communication.hpp:116). Add explicit init/finalize to the ABI rather than letting `create` do a silent first-init.

### Nice-to-have

Build alouette as a shared library in build-sloth (eases LGPLv3 section 4 re-link means if the combined binary is ever conveyed). Note that L2 does exist in the SLOTH tree, in the AMR error estimator, so an element-wise lambda* field has precedent if R1's nodal smoothing ever needs fixing properly. Probe `MPI_Query_thread` in S0: MFEM 4.9's `Mpi::Init(argc,argv)` requests `default_thread_required`, which is `MPI_THREAD_SINGLE` in the MFEM 4.9 source (the static's definition is not in the installed headers, so I flag this as source-knowledge, not tree-verified); that is fine while no MPI call is made from an OpenMP worker thread, which holds at `OMP_NUM_THREADS=1` and because `guarded_cells` reduces outside the parallel region.

## 2. The eight open questions

1. **Spinodal CH first.** 2. **Hook: R2.** Both call sites are verified and sufficient (residual `DiffusionNLFormIntegrator.tpp:156-167`, Jacobian :230-247; `FourierNLFormIntegrator` overrides only `get_coefficients()` (.tpp:84-91), so both paths reach the heat problem; test1 runs NEWTON, `HeatTransfer/2D/test1/main.cpp:114-116`, so the Jacobian branch is live), `Tr` is in scope at both sites so element-index lookup works, and R1's nodal smoothing would corrupt the element-wise layered structure that B4's gate depends on. 3. **fissiongas-uo2.** 4. **GPL-3.0-or-later combined binary is acceptable** (LGPLv3 section 4 permits conveying a Combined Work under GPL terms; the plan's section 2.5 reading is correct); record the section 4 notice obligations and prefer shared linking. 5. **The 2D thermal slab.** 6. **Lane F v1 reservoir: acceptable only under B2's re-specification** (no GB planes in the micro RVE, an intragranular-only bubble population, the production term counted exactly once across the two scales, and the f.conservation gate's bookkeeping written as one equation over named terms before code exists). 7. **Envelope: design for <= ~10^3 live micro cells per rank (demo: 400 points x 64^2), one RVE per macro element in Lane T. Lane F must never be per-element: test1's mesh is 27k elements at 5 nm, so per-element material points there are a cost cliff the plan never prices; Lane F needs one RVE per grain (a handful), which is another reason its macro domain must be multi-grain.** 8. **The rectangle.**

## 3. Risks the plan misses

- Memory, unpriced: per material point a live `StabilizedSemiImplicit` (state, band-limited copies, densities, gradients, ~10 spectral buffers) plus a `ThermalCell` (operator symbols, d residual fields, iterates, spectral copies); at 128^2 and hundreds of points per rank this is GB-scale; section 8 budgets wall time only.
- FFTW/heFFTe plan churn: with rebuild-per-step (C2), the demo creates thousands of plans; FFTW wisdom is not persisted anywhere in the stack today.
- Teardown ordering (C4): MFEM's `Mpi` singleton finalizes MPI from a static destructor; any alouette handle alive at that point touches a dead comm.
- Straggler sync: micro work per rank scales with that rank's active set; the macro solve's collectives turn micro imbalance into idle time.
- PRRTE's 4-slot limit caps coupled ctest at np=4; `t.rank_invariance`'s "np = 1, 2, 4" fits, but say why 8 is absent.
- **The exchange-as-source path exists and is cheap**: SLOTH sources are `std::function<double(const mfem::Vector& vcoord, double time)` (heat test1 main.cpp:78-84), so the Lane F volumetric source can look up the per-element exchange by coordinate with no kernel change. The plan doesn't mention this and it de-risks S4.

## 4. Claims checked and found false

Section 1.2 "The scale separation is explicit: the macro test1 cell is 240-600 nm across, the micro RVE is... the example's 1200 x 1120 nm periodic cell" (micro >= macro: test1 is 600x1120 at dx=5 vs the example 1200x1120, the periodic mirror of that same microstructure, GB bubbles included); section 3.8 "Lane F: SI for the dimensional quantities" (test1 is nondimensional: `test1/main.cpp:24`; the README: "the VALUES are nondimensional... not one coherent system... map the quantities"); section 3.9/2.2 micro handles on MPI_COMM_SELF / "no sub-communicator allocator needed" / no alouette change implied (`Runtime.cxx:154-158` hardwires WORLD; `StabilizedSemiImplicit.cxx:90-91,527,598,614` and `FissionGas.cxx:66-70` consume it); section 4.2 `lambda = lambda_1 + h(phi)(lambda_2 - lambda_1)` (wells at **+/-1**; h on [-1,1] is invalid; the DESIGN_M6 note names this exact trap); section 4.5 `t.layered_steady` passes under section 4.3's isotropic projection (harmonic 3.81 vs projection 12.4 at the plan's own 20x contrast; `m4.laminate_2d` pins the harmonic limit); section 3.6 R1 "No SLOTH kernel change" as a complete route (true for the coefficient, but the per-step manager needs the custom-Problem slot, `Coupling.tpp:270-297`, `Time.tpp:404-451` is monolithic; the plan never names the interposition point); section 2.1 "no L2 collection in kernel/include or the tests examined" (true in scope; L2/RT exist at `kernel/src/AMR/SlothErrorEstimators.cpp:80-96`).

Not verifiable here: the git bases (no shell access in this session; read/grep/glob only; no read was refused by either tree) and `Mpi::default_thread_required`'s value (definition lives in MFEM's compiled source, not the installed headers).

---

### free (nemotron)

I have read the design plan in full, the alouette sources it relies on, and the SLOTH tree (readable; no refusal on any read). Deliverable follows. Everything below is verified against the sources except where marked "not verifiable here".

## 1. Verdict: **APPROVE WITH CHANGES** -- S0 may start after four blocking changes are written into the plan (not implemented, decided)

The plan is unusually well-sourced. I checked every load-bearing section 2.1 claim and nearly all are right, including exact line references: the coefficient callback signature with no element and no qp is at `FunctionCoefficient.hpp:48-59`; the residual's `compute_coefficient` call and flux multiply at `DiffusionNLFormIntegrator.tpp:158-166`; the Jacobian's dual call at `:230-234`; `FourierNLFormIntegrator : public DiffusionNLFormIntegrator<VARS>` overriding only `get_coefficients` with `expected_list_ = Glossary::Conductivity` (`FourierNLFormIntegrator.hpp:54`, `.tpp:67-68, 85-91`) -- so a hook at the base's two call sites reaches BOTH the thermal residual and its Jacobian, and reaches test1's `MuVac`/`MuGas` `Fourier` integrators too. C++20 is right (the tree-CLAUDE.md's "C++17" is stale). LGPLv3 confirmed. ctest `-np 2` confirmed. Runtime's host-owns-MPI detection confirmed. MFEM's `Mpi::Init` calls `MPI_Init_thread` with a configurable `required` defaulting to `default_thread_required`; its value is not verifiable from the installed tree (defined in MFEM's compiled library), so S0 should print `provided` once -- a one-line S0 measurement.

## 2. Blocking changes

**B1 -- "micro handles are rank-local" is false for every evolving micro cell.** Verified true for `ThermalCell` (`ThermalCell.h:88-93`) and `PhaseFieldMap` (`composite/PhaseFieldMap.h:126`). Verified FALSE for the phase-field solver and the fission-gas model: `StabilizedSemiImplicit`'s constructor takes no communicator and builds its FFT backend over `Runtime::mpi_comm()` (`StabilizedSemiImplicit.cxx:91`), and its checkpoint/collective-failure reductions hardwire the same (`:527, :598, :614`); `FissionGas`'s refusal path reduces over `Runtime::mpi_comm()` (`FissionGas.cxx:70`); and `Runtime::mpi_comm()` is unconditionally `MPI_COMM_WORLD` (`Runtime.cxx:157`). Consequence: the micro CH solver (Lane T S3) and `FissionGas` (Lane F S4) would decompose every 64^2 micro cell over the MACRO communicator, put a joint collective at every material point, and deadlock the moment two macro ranks walk different active sets. **Fix: plumb a communicator through `StabilizedSemiImplicit` (constructor -> backend, save/load_checkpoint, collective_failure) and through `FissionGas`'s `guarded_cells`, defaulting to `Runtime::mpi_comm()` so every pinned number is untouched; add the plumb-and-gate as an explicit S0/S1 alouette-side task: a rank-invariance gate + a bit-identity check against the native tree.**

**B2 -- the isotropic projection contradicts the plan's own analytic gates.** At the 20x demo contrast the layered cell gives `lambda* = diag(2, 21)` (harmonic across, arithmetic along); `trace/d = 11.5`, wrong by 5.75x against the harmonic anchor and 1.83x against the arithmetic one. No choice of cell orientation fixes `trace/d`. Either (a) pull the directional/tensor coefficient branch forward into S2 as v1's gate-carrying path, or (b) redefine the layered gates to compare the coupled run against the scheme's own single-scale homogenized solve -- the house rule "the reference must be derived from the same bookkeeping as the thing measured" -- and keep the analytic harmonic gate on the M4 side where `m4.laminate_2d` already pins it at 8.7e-12. Either is honest; the current pairing is not.

**B3 -- Lane F's scale separation is inverted; sections 1.2 and 5.2 must be re-scoped.** test1's macro mesh is dx = 5 nm Q1 elements (`main.cpp:143`), a periodic cell lx = 600 nm (grain size, `:136`, Neumann symmetry faces at `:129-135`) by ly = 5 x 224 = 1120 nm (`:128, :241`). The plan's micro RVE is the example's 1200 x 1120 nm cell -- larger than the whole macro domain in x, and 224x the macro element in y. A material point is a 5 nm element; a "grain interior RVE with its grain-boundary planes" (section 5.2) re-describes features the macro test1 already resolves, and Aagesen's model has no intragranular bubble population to calibrate a micro cell against. FE2 requires macro element >> RVE; here it is <<. Section 1.2's "240-600 nm" is also wrong (224 nm is the per-bubble spacing along the boundary, not a cell dimension). **Required: reject S4 as gated by section 5.6 until a scale map (RVE footprint in macro elements per material point, and where the macro's 30 nm interfaces live relative to micro resolution) is written and a gate pins the block clustering.** S0-S2 are unaffected.

**B4 -- the ABI's conductivity map and clock must be pinned before the header freezes.** (i) `spinodal_ch` has wells at **+/-1**, and M6's `HInterpolation` is `h(f2)` over the lever fraction with the explicit coexistence pair `(c1, c2) = (-1, +1)` -- NOT `h(phi)` on the raw field (`PhaseFieldMap.h:16-24, 63-74`; the M3-kernel failure class is exactly a raw-[0,1] reading). The ABI config must carry `(c1, c2)` explicitly. (ii) `spinodal_ch` is nondimensional (kappa 0.125, M = 1), so "the micro phase field is advanced by the macro clock" has no meaning until a dimensionless-to-SI clock mapping is a named parameter in the config with its own gate. Also: the fast `set_microstructure` reuse path is new code -- today the M6 precedent re-creates the `ThermalCell` per snapshot, and the face precompute is construction-time. Either promise a re-init API or v1 just re-creates (and say so in section 8's cost model).

## 3. Non-blocking findings

- **The per-step interposition point exists without a kernel change**: `TimeDiscretization::solve` is the loop (`Time.tpp:404-451`), `Coupling::execute` staggers its problems in declaration order, and a `Property_problem` (the `PB_PROPERTY` of test4) is itself a coupling member executed per step. The pre-step manager can be a Coupling member ordered first. Write this into section 3.5 -- it makes open question 2 cheaper than the plan assumes, and it means R2's kernel branch is only about the coefficient call sites, not the manager.
- The R2 Jacobian branch must pin `grad_diffu = 0` for the frozen `lambda*` (the staggered tangent drops `AddMult_a_VWt`). If the branch forgets it, the Newton matrix carries a stale derivative of a quantity that is not a function of the macro unknown.
- Lane F's exchange lives in the MassSource/production path, not the Fourier hook: test1's production enters `MassSource` restricted by `h_m` (`test1/main.cpp:466-467, 322, 334`). The exchange term is a source in a *chemical-potential* equation whose density bookkeeping is `FgDensityGas` declared `Explicit` (telescoping conservation, `test1/main.cpp:317-327`). The micro exchange must use the same functional or the Lane F conservation gate measures noise.
- No OpenMP runtime conflict: SLOTH's MFEM is `+mpi` only (no `+openmp`, no Kokkos -- `SLOTH/spack.yaml:3`), so the coupled process has exactly one libgomp. MT-safe-verify hypre threading in S0.
- The plan's envelope numbers are plausible only because the manager re-creates cells serially; with B4(i) settled as "re-create," measure first, promise nothing.
- H1-only finding: right for variable spaces; L2/RT collections exist only inside the AMR error estimator, which is not a variables space. The plan's finding stands, with that exception worth one line.

## 4. The eight open questions

1. **Spinodal CH first.** (The micro clock mapping of B4 is the one thing that must be added before S3.) 2. **R2, with the tensor/directional branch pulled into S2.** The coefficient callback provably cannot see the element, so R1's nodal field is a real fallback -- but the analytic gates need direction-aware lambda*, which only the flux branch gives; R1 cannot. If the SLOTH fork policy later forbids kernel edits, the gates must be redefined to the scheme's-own-bookkeeping form (B2 option b), not dropped. 3. **Branch base `fissiongas-uo2`.** (Lane F's test1 exists only there, and both lanes share the R2 hook.) 4. **In-process is legally fine; the distribution question goes to the user with a default.** LGPLv3 section 4 conveys the Combined Work under terms "your choosing" that satisfy the license of the Library, secure modification of the Library for the work's own use and reverse engineering for debugging; GPLv3 provides all three. Default: in-process, record the combined-work licence in both repos; escalate only if a distributable LGPL SLOTH binary is required. Note: SLOTH main ends with `MPI_Finalize` (`test1/main.cpp:142`) -- the adapter's teardown ordering is an S0 gate. 5. **The 2D thermal slab.** (The S0 exit already contains the decisive regression; straight-to-fission-gas would spend the debugging budget on the un-fixed scale problem.) 6. **Reservoir v1: yes, with two additions:** the exchange's density bookkeeping must mirror the macro `MassSource` functional, and the (c1,c2)/unit-mapping items go into the config and the F-gates' headers respectively. The `f.reservoir_k` gate is a good pin; add its `k` sweep range now. 7. **Envelope: design for ~10^3 handles per macro rank, demo 400.** State the 128^2 fallback as a switch. 8. **Rectangle for the analytic gates.** (The camembert has no closed-form homogenized reference.)

## 5. Risks the plan does not list

- heFFTe 2.4.1 against OpenMPI 5.0.10 is a *build* risk the dry run cannot clear; S0 records it; the out-of-process fallback stands.
- The alouette coupling build inherits the `ALOUETTE_CODEGEN_PYTHON` requirement; SLOTH's spack Python (3.14, sympy) is the natural interpreter -- write it into the S0 recipe, or the configure-time sympy smoke check fires on the wrong python.
- `FissionGas`'s collective guard fires a `collective_failure` inside every model call; even after B1, if the manager per-rank loop order ever diverges, it mismatches. The B1 plumb must route the *guard* through the micro communicator too, and the manager must prove same-order traversal or hoist refusals out of the loop.
- PRRTE 4-slot limit bounds `t.rank_invariance` at np in {1,2,4} runtime -- SLOTH's mpirun, not alouette's, sets it.

## 6. Claims checked FALSE (with citations)

"micro handle rank-local on MPI_COMM_SELF" for all micro work (`Runtime.cxx:157` world, `StabilizedSemiImplicit.cxx:91,527,598,614`, `FissionGas.cxx:70` -- false for the solver and the fission-gas pieces); "the macro test1 cell is 240-600 nm across" (`test1/main.cpp:128,136,241`: the periodic cell is 600 x 1120 nm; 224 nm is per-bubble spacing); the Lane F scale separation as FE2 (inverted; the RVE is larger than the macro domain); the section 4.2 HInterpolation formula (it is `h(f2)` of the LEVER fraction over (c1,c2); wells **+/-1** -- as written it is the raw-field reading M6 explicitly rejects); "no L2 collection in kernel/include or tests" (true for variable spaces; unmentioned exception at `SlothErrorEstimators.cpp:80-81`).

Verified TRUE (spot list): the coefficient-callback signature and its call sites; `FourierNLFormIntegrator`'s derivation and expected `Conductivity`; test1's three-problem staggered coupling and `-np 2`; C++20; LGPLv3; `Runtime` host-owns-MPI; M4 unit-loads-only; the M6 analogue re-creating cells per snapshot; the `FissionGas` example config, the 10-bubble 1200x1120 nm rationale, the 4 s serial cost, and the no-growth-in-20-steps statement; test1's `-nb 1 -t 100 -dtmin 5`, `-fi` schedule matching the README's ctest reading.

**Bottom line.** The embedding analysis is solid and the plan can start S0 once the four blocking decisions are written down: the micro-communicator plumb (B1), the gate/projection resolution (B2), the Lane F scale-map replacement (B3, gates re-derived before S4), and the ABI's pair/clock/c1c2 pinning (B4). None of them touches the S0 exit gate itself, so approval to start S0 with those changes recorded in the note is the right call.

---

*End of the record. The amendments these reports drove are folded into `docs/DESIGN_SLOTH_COUPLING.md` (commit `b913f1e`); the plan's status and S0's exit criteria are the contract going forward.*


