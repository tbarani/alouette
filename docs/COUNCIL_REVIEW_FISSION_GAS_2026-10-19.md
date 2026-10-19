# Council review: fission gas, stages 1 to 3 (2026-10-19)

> **ERRATUM (2026-10-19, stage 4).** Two of the findings this review
> accepted as sound were WRONG, and the seats were not at fault: they
> reviewed against the branch's own recorded equations. The source re-read
> of stage 4 (`docs/DESIGN_STAGE4_INTERFACE.md`) shows that the barrier is
> ONE scalar `m` multiplying the whole bracket (pair terms and the 1/4
> included), that `kappa` is a scalar, and that the grain-grain `gamma` is
> 1.5 in both papers (no factor 2). Statements below that describe a
> per-phase barrier, a pure-phase offset `1/4 - m_i/4`, or an open
> factor-2 question are superseded by that note. The seat reports are kept
> verbatim as the historical record of what was reviewed, not as the
> current contract.

Base: `tbarani/alouette`, branch `aagesen-uo2`. Preset: `code-review`
(bugs, design, perf, spec, free), the five seats dispatched in parallel on
the models the preset names, then a synthesis over the persisted reports.
This file IS the record: the seat reports below are the seats' own replies,
kept verbatim so a later reader can see where the verdict came from and
which seat said what.

The question put to the council, in one sentence: should the fission-gas
stage 1 to 3 implementation be accepted as the basis for the remaining
stages (planar interface and interface energies, bubble on a grain
boundary, 3D/MPI, the original-paper verification), and what must be fixed
before stage 4 starts?

The answer: ACCEPT-WITH-FIXES, unanimously. The critical defect the seats
found (three of them independently, before the fix was in the tree) is
recorded here with its measurements, and the resolution log at the end says
what was done about each item.

## The verdict

**ACCEPT-WITH-FIXES.** The physics, the generator discipline, the transport
assembly and the architecture were verified sound by all five seats, and the
working tree already contained a correct fix for the one critical defect, but
that fix with its regression pins, the falsifiable stage-3 gate reshape, the
re-measured stage-3 record, the collective-safety wiring on the other three
hooks and the generator-provenance pins had to land before stage 4 opened.

## The consensus

**Unanimous on the verdict.** All five seats returned accept-with-fixes;
none dissented from it.

The consensus on the critical defect is real and independently reproduced.
All five seats found it; three measured it on the pre-fix committed code
before the fix was in the tree: the perf seat with a machine-level probe
(a running sum over the cells a thread had visited: -0.2346 correct against
-1327 at cell 4096 on a uniform state), the spec seat by build-level
measurement (-591.872 after 4096 cells against the correct -0.1445 at
-O0/-O1, and a correct value at -O2 only by compiler accident), and the
bugs seat by machine verification of the committed binary (cell 1 reading a
denormal, cell 4096 reading -8.59 where the true value is about -0.0019).
The design seat confirmed the mechanism statically, and the free seat with
a standalone poisoned-buffer probe (force 12344.89 against -0.110).

The one genuine minority position was the perf seat's SEQUENCING of the
performance work (a disagreement about when, not whether): it scheduled two
items at the start of stage 4 and one before stage-4 production runs, where
no other seat required any of them. The chair adopted perf's ordering
inside stage 4 rather than as a gate on opening it.

## The critical defect, and why the gates missed it

The generated interpolation kernel ACCUMULATED into an output buffer the
model never initialized. The generator emitted
`dbarrier_deta[i] += @SINGLE_D@;` while every other output was assigned and
the kernel's own Doxygen called the argument an OUTPUT; the model passed it
`double dbarrier[max_phases];`, raw and uninitialized, at four call sites,
and the polluted value was used to build the order-parameter force. The
production force was therefore garbage plus a running sum of the previous
cells' barrier derivatives.

Six compounding reasons let it through, and they are the part worth keeping:

1. Every analytic stage-3 gate froze the order parameters with
   `mobility = 0`, so the one contaminated quantity was multiplied by zero
   in every gate that had a reference.
2. The only moving-eta gate was a one-sided "net decrease over the run"
   inequality, which a roughly doubled, one-cell-lagged force still passes.
3. The stage-2 gate that did exercise the kernel pre-zeroed its buffers, so
   the kernel was pinned under a precondition the production caller did not
   hold: the house's own "a callable that mirrors a kernel is not a test of
   the kernel" pattern, one level up.
4. The gate that would have caught it, the coupled dissipation rate against
   the continuum, is exactly the item the design recorded as STILL OPEN.
5. The promised dt-halving order gate did not exist, the "2D" gates ran on a
   degenerate 64x1 grid, and the vacancy check integrated the same final
   state twice.
6. At -O2 the compiler exploited the undefined behaviour and produced the
   correct value, so a green Release suite certified nothing about this
   class of defect.

**Classification: the approach was right; one emitted operator plus the
gate shapes around it were wrong.** No seat disputed the physics, the
algebra, the generator architecture, the transport assembly or the
reference split. The implication for stage 4 is that the framework and the
generators carry forward unchanged, but the planar-interface stage sits
directly on the eta force and the Helmholtz density, and every stage-3
number measured with a non-zero mobility had to be re-derived because it
was measured through the undefined behaviour.

## What the seats established as sound

- The physics, re-derived at equation level by three seats: `h = eta_b^2/Q`
  with the bubble inside Q, per-phase barrier coefficients with the pair
  terms carrying their own gamma, per-phase kappa, the force at fixed mu,
  the conservative inventory as a flux divergence, production switched by
  the matrix weight, a diagonal per-species susceptibility, and mu
  conjugate to number density. The sign structure closes.
- Stage 1: 2180 checks, every plan item present, `mu = 12/17` and
  `mu_h = -1216/289` re-derived by hand and correct, the species kernel
  re-derived, the SI defaults matching the recorded Kim table.
- The generator discipline: the stage-2 self-proofs are real algebra, the
  references are genuinely hand-transcribed, the fixtures are asymmetric,
  the negative control no longer reduces to a tautology, with margins
  6.6e-11 against 5.3e8.
- The conservation argument: the frozen-eta collapse
  `Va D chi mu_c = D`, the discrete amplification pinned to 1e-11 across
  five `D_ref` values including anti-diffusive ones, the flux-slab contract,
  and the G2 budget integrating the PRESCRIBED switching weight.
- The reference split: the default `D_ref = D` is exactly the drag-only
  flux, and the off-default sweep is checked against the correct closed
  form.
- The functional: `lyapunov()` assembles exactly the functional the force
  descends, the continuum dissipation was re-derived by hand, and gating
  the Helmholtz rather than the grand potential is right.

## The dissent and what no seat could settle

Three disagreements were resolved by the chair: the performance sequencing
(adopted inside stage 4), the collective-wiring deadline (before stage 4,
not before stage 5), and the fix SHAPE (the generator assigns, rather than
the kernel zeroing on entry, because it makes the emitted code match its
documented contract).

No seat could settle the Eq. (1) versus Eq. (23) tension inside the 2019
paper itself, the c-form versus mu-form equivalence (which has no gate,
because at a frozen uniform switching weight the two forms are the same
equation by construction), the production's dealiasing, or the grain-grain
gamma factor-2 question. Those are stage-4 and stage-6 items.

## Resolution log

Every blocking item was closed before stage 4, in the branch's commits:

1. The kernel's single-term pass ASSIGNS, so the buffer is fully written and
   a caller may pass uninitialized storage; the stage-2 gate gained the
   NaN-prefill regression (it fails on the old kernel, passes on the new);
   the model validates the interaction table at construction; and a
   model-level ASSEMBLY gate compares the model's force, density, symbols,
   stabilization and gradient coefficients against the kernel on a
   non-uniform state with unequal per-phase coefficients. The assembly gate
   was verified to have teeth: with the accumulating kernel it fails.
2. The collective-failure pattern now covers ALL FOUR cell loops through one
   shared helper.
3. The stage-3 gate became genuinely 2D, measures the observed order by
   halving the timestep (ratio 1.99227 against the first-order 2), checks
   the vacancy budgets as well as the gas ones, runs the production budget
   at the physical atomic volume, and asserts the coupled functional's
   per-step decrease.
4. The stage-3 record was re-measured on the fixed kernel: the functional
   decreases at every step at dt = 5e-3 (6.554 -> 4.877) and at dt = 5e-4,
   so the recorded turn-around was the defect, not the reference split.
5. The stage-1 and stage-2 gates moved into the DEFAULT suite, and a sha256
   baseline pins the two generated headers, re-recorded in the commit that
   changed the interpolation header and for that reason.
6. The plan's Eq. (23) transcription was corrected (the code was right, the
   document was not) and the discrepancy became a stage-6 item; the SI
   mapping is recorded in one place; the stale units section is fixed.
7. The pure-grain barrier with a DISTINCT coefficient is now pinned (the
   per-phase offset stage 4 carries), and so are the per-phase symbols and
   the stabilization.
8. The performance pass: the `grad_h` hoist is done (-30% of the flux
   path); the density-to-flux fusion cache and the `Field::host()`
   hoisting are recorded as stage-4 work with their measured numbers.

---

## The seat reports

## Seat: bugs

# Council seat: bugs

Model: opencode-go/deepseek-v4-pro (role seat "bugs" in the code-review preset).
Reviewed the committed branch (8 commits) and the working tree as it moved.

VERDICT: accept-with-fixes

MUST-FIX (the seat's own list):

1. `tools/codegen_fission_gas_interpolation.py:454` (emitted as
   `build/src/generated/fission_gas_interpolation.h:165`): the kernel's first
   write to the caller's `dbarrier_deta` is `+=`, an accumulate onto whatever
   the caller passed; the kernel doc calls the argument "Output". The model
   (`src/models/FissionGas.cxx:237, 304, 367, 413`) passes uninitialized
   stack arrays, so the production order-parameter force is
   `garbage + sum of previous cells' forces` -- machine-verified in the
   committed binary (cell 1 reads a denormal, cell 4096 reads -8.59 where
   the true value is about -0.0019). Fix: emit
   `dbarrier_deta[i] = @SINGLE_D@;` in the single-term loop (keep `+=` in
   the pair loop), regenerate, keep a defence-in-depth zeroing of the
   model's arrays; add the stage-2 regression that pre-fills the buffers
   with NaN and requires the written values.
2. `src/models/FissionGas.cxx:278-449`: the F07 collective-failure wiring
   exists only in `explicit_rhs`. `bulk_density` (called from `lyapunov()`,
   immediately before its `MPI_Allreduce` at
   `src/time/StabilizedSemiImplicit.cxx:540->581`), `derived_field` (the
   output path) and `flux_density` still call the throwing kernels with no
   per-cell catch and no collective; `run_3d` is a Kokkos `parallel_for`, so
   a refusal there terminates the process (np=1) or hangs the job in the
   next collective (np>=2) instead of refusing. Route all four hooks through
   the same guarded-cells pattern; the refusal message should keep naming
   the hook.
3. `tests/test_fission_gas.cxx`: the gate cannot falsify the eta equation.
   Every analytic gate runs `mobility = 0` (lines 204, 257, 342, 416, 468)
   and the only moving-eta check is a net decrease; the G3 comment
   (lines 398-400) promises a dt-halving order gate that does not exist;
   the grid at line 185 is `SpectralGrid(64, 1, ...)`, so the "2D" gate is
   1D. Fix: the 64x64 grid, a real halving gate with ratio bounds, the
   per-step monotonicity, one analytic `mobility > 0` case so the eta
   assembly has a reference, and correct the vacancy check, which currently
   integrates field 3 twice AFTER the run and can never fail.
4. `docs/DESIGN_FISSION_GAS_PDE.md` (the "Stage-3 outcome" and "THE
   ARTEFACT, MEASURED" sections) plus `docs/DESIGN_AAGESEN_UO2.md`
   ("Reproduce stage 3"): after items 1-3 land, re-run the gates and
   re-record every number. The committed stage-3 evidence (34 checks, the
   lyapunov trajectory, the dt=5e-3 turnaround) was measured with the
   uninitialized force live, so the O(dt) attribution is unproven; the
   re-measurement decides whether the split artefact or the UB caused the
   turnaround, and the doc must say which.
5. `scripts/check_codegen_baseline.sh` / `tests/reference/codegen_baseline.txt`
   (absent entries) + `src/CMakeLists.txt:119-155`: the two fission-gas
   generated headers have no sha256 pin, unlike every free-energy codegen
   output. Extend the baseline (or add an equivalent hash gate) to
   `fission_gas_thermodynamics.h` and `fission_gas_interpolation.h`, and
   record the item-1 change in the commit message as the baseline
   discipline requires.

WHAT THE SEAT VERIFIED AS SOUND: stage 1 (re-derived the species kernel by
hand: `mu = va (c - c_eq)/H`, `chi = H/va^2`, `mu_c = 1/(va chi)`); stage 2
(the generator's self-proofs are real algebra, the hand-transcribed
references, the negative control's predicted gap, the 6.6e-11 vs 5.3e8
margins); the transport assembly (the frozen-eta collapse `va D chi mu_c =
D` and the discrete amplification pinned to 1e-11 across five `D_ref`
values INCLUDING anti-diffusive ones); the flux-slab contract (the model
writes only the two inventory fields' slabs, and the integrator skips the
others); the `ksq` global-offset usage; `kim_parameters`' constants; the
CMake dependency chain.

MINOR: the per-cell re-validation of the whole interaction table is
wasteful (the constructor now checks it once); the kernel's dead `force`
array in `flux_density`; the model's `source()` ignores the callback's bool
(the pre-initialized 0.0 is written, which is benign as used); the doc's
G6b initial lyapunov (6.509) does not match the binary's (6.55403).

---

## Seat: design

# Council seat: design

Model: opencode-go/gemini-4-argon-contributor (role seat "design").
Reviewed the committed branch (8 commits).

VERDICT: accept-with-fixes

MUST-FIX (the seat's own list):

1. The model reads uninitialized memory into the order-parameter force. The
   generated kernel ACCUMULATES into `dbarrier_deta` (the template at
   `tools/codegen_fission_gas_interpolation.py:454` emits
   `dbarrier_deta[i] += @SINGLE_D@;`, confirmed in the built header line
   165), while every other output is assigned, and the kernel's own Doxygen
   says `dbarrier_deta` is "Output: the partial derivative dB/deta_k" -- the
   code contradicts its documented contract; the caller must pre-zero. The
   standalone stage-2 gate knows this and zeroes
   (`test_interpolation.cxx:184-185, 197-199`), so the KERNEL is pinned
   under a precondition the PRODUCTION caller does not hold. The model does
   not: `FissionGas.cxx:237, 304, 367, 413` pass raw uninitialized stack
   arrays (`double dbarrier[max_phases];`), and in `explicit_rhs` the
   polluted value is then USED at lines 254-255:
   `N[p] = -mobility * (dbarrier[p] + h_eta[p] * omega_gap)`.
   Why the gates are green: every stage-3 gate with an analytic reference
   freezes the order parameters with `mobility = 0` (G1, G2, G3, G5, G6a),
   and the only gate with moving order parameters, G6(b), is a one-sided
   "net decrease over the run" inequality, which a roughly doubled,
   one-cell-lagged force still passes. The gate that would have caught it --
   the coupled dissipation RATE against the continuum -- is exactly the item
   recorded as "STILL OPEN". Fix in the GENERATOR (emit `=` for the single
   term, keep `+=` for the pair loop; no baseline churn, since
   `codegen_baseline.txt` covers only free energies), then pin it: a
   stage-2 case that pre-fills the buffers with NaN and requires correct
   output (it fails today via the non-finite refusal, passes after).
   Fixing the model side alone would leave the landmine for stage-4 code.
2. Add a model-level assembly gate to `tests/test_fission_gas.cxx`: compare
   the model's `explicit_rhs` output against `evaluate_composite` called
   directly on the same nonuniform state -- the `m3.constitutive` pattern.
   A uniform-state version catches item 1 outright (the model would return
   about twice the kernel force). Without it, item 1 can regress silently,
   and stage 4's interface profiles would sit on unpinned eta dynamics.
3. The collective-safety discipline is applied to ONE of four loops.
   `explicit_rhs` (`FissionGas.cxx:227-275`) catches per-cell refusals
   inside the Kokkos loop, counts atomically, and reduces through
   `core::collective_failure` -- correct per house rule 9. But
   `flux_density` (line 298), `bulk_density` (line 361) and `derived_field`
   (line 407) call the same throwing kernels with no guard. Two
   consequences: an exception escaping a Kokkos `parallel_for` lambda is
   terminate, and these paths precede collectives -- `lyapunov()` follows
   with an `MPI_Allreduce`, `derived_field` feeds `OutputSeries` writes. A
   `Q = 0` state is reachable from a plausible user IC (all order parameters
   zero -- "untransformed fuel"), and `lyapunov()` on the initial state,
   which the stage-3 gate itself does before stepping, would kill or hang
   the process. Extract the catch-count-reduce pattern into one private
   helper and use it in all four loops.
4. Fold the stage-1/2 gates into the main tree; delete the standalone
   project. `tests/fission_gas/CMakeLists.txt` was justified at stage 1
   ("deliberately no production registry or solver changes"). That reason
   is gone: the generators are wired into the main build and the model
   consumes the headers. What remains is pure liability: a second
   interpreter discovery with different failure modes, a second copy of the
   generated headers, and -- the real cost -- `fission_gas.thermodynamics`
   and `fission_gas.interpolation`, the ONLY exact-value pins on the
   kernels the model runs, are NOT in the default suite (`tests/CMakeLists.txt`
   registers only `fission_gas.gates`). Stage 4 will modify or re-derive
   against these kernels; a generator regression would ship unverified. The
   migration is cheap: the generated dir is PUBLIC on `alouette_core` and the
   two tests use no Kokkos/MPI. End state: three `fission_gas.*` entries in
   the default suite, one codegen wiring, one interpreter,
   `build-fission-gas/` dropped from `.gitignore`, and the two "Reproduce
   stage 1/2" sections replaced with `ctest -R fission_gas`.

WHAT THE SEAT VERIFIED AS SOUND: the boundary is right (the JSON schema
cannot express a two-phase parabolic inversion plus a switching weight over
a RUNTIME phase count, `free_energies/` and `codegen_baseline.txt` are
untouched, and "adding a kind of PDE is a class behind the interface" is
exactly what `models/FissionGas` follows); the stage-2 generator reusing
`species_expressions()` instead of transcribing the thermodynamics twice;
the CMake duplication is ~20 lines of boilerplate, not machinery; the
pointer/count/caller-owned-buffer API is defensible (a std::vector member
would allocate per cell) and the `Field`/`Model` boundary is respected (the
translation happens in one file, no public header includes the generated
headers); `max_phases = 64` is sound, not a smell (the kernel is unbounded;
the cap exists only because the per-cell scratch must be fixed-size stack
memory to be thread-safe and allocation-free, it is loudly refused above the
cap, and 64 is generous against the 2019's five order parameters); the SI
versus nondimensional split is coherent and worth keeping (the model must
produce DIMENSIONAL interface energies in stage 4; the gates test the
assembly with hand-scaled O(1) configurations; `kim_parameters()` is a
single factory for Kim's set -- do not let a 2019 twin grow beside it
silently); the `max_phases` scratch, the pointer API and the two-generator
layout all survive stages 4-6 unchanged.

NITS: the design note's "Units" section says the nondimensional time is
`l^2/D_ref` while the review-outcome section says the scale must use `D_s`
-- one is stale; before stage 4, centralize the SI-to-scaled mapping in one
helper so each new gate does not hand-roll it (the stage-1 execution record
already caught a missing-`Va`-factor bug in a hand-rolled golden value);
`FissionGas.cxx:255` re-derives `dbarrier[p] + h_eta[p]*omega_gap` by hand
when `composite.eta_force[p]` already holds it; `flux_density`'s `force`
array is dead; `docs/README.md` -- the house's own map -- does not list
either new design document as authoritative.

WHAT STAGES 4-6 COST THIS STRUCTURE: stage 4 (planar interface, interface
energies) sits directly on the eta force and `bulk_density`, i.e. exactly
the paths items 1 and 3 corrupt, so both BLOCK stage 4 rather than
following it. The recorded stage-4 items (the grain-grain gamma factor-2
question, the per-phase `1/4 - m_i/4` barrier offset the generated header
already documents at `kBarrierConstant`) need no restructuring -- they are
parameter-table and analysis work on a sound kernel. Stage 5 needs
registration (CLI/Python) and restart coverage: nothing pins
checkpoint/restart for a many-field hand-written model; record that as the
stage-5 gate list rather than improvising it then. Stage 6 swaps parameter
sets; the factory discipline covers it.

---

## Seat: perf

# Council seat: perf

Model: opencode-go/deepseek-v4-pro (the code-review preset's perf seat).
Measured against the built tree at 512^2, 5 phases (the 2019
configuration), 2D, np=1, `OMP_NUM_THREADS=1`, Release -O3
-march=skylake, best-of-20, unless stated. The working tree changed under
the seat mid-review (the correctness fix landed while the council sat); the
seat verified BOTH states empirically: the committed branch is broken, the
working tree fixes it correctly. Every number is from a clean relink (the
seat corrected one of its own measurement errors, a stale local copy of the
generated header shadowing the build tree).

VERDICT: accept-with-fixes

MUST-FIX (the seat's own list):

1. `tools/codegen_fission_gas_interpolation.py:454` /
   `src/models/FissionGas.cxx:287-290` (and 346, 409, 455) -- the committed
   generator emits `dbarrier_deta[i] += @SINGLE_D@` while the model passes
   uninitialized stack arrays, so the order-parameter force carries a
   running sum of previous cells' barrier derivatives (measured: -0.2346
   correct -> -1327 at cell 4096 on a uniform state; the coupled lyapunov
   non-monotone at both tested dts). Commit the working-tree fix (kernel
   assigns in the single pass; pair pass accumulates on assigned values)
   together with its G1b NaN-prefill and G7 model-vs-kernel gates, and
   re-run the full suite. This is the blocker.
2. `docs/DESIGN_FISSION_GAS_PDE.md:293-302` and the G6 comment block in
   `tests/test_fission_gas.cxx` -- the "THE ARTEFACT, MEASURED" section
   attributes the dt=5e-3 turnaround to the reference split's O(dt)
   residual; that measurement was the uninitialized buffer, and with the
   fix the functional decreases at every step at both dt=5e-3 and 5e-4
   (measured 6.554 -> 4.877 and 6.554 -> 6.314). Re-measure and rewrite
   both before stage 4, or the dt calibration for the 2019 reproduction
   inherits a false constraint. The strengthened per-step monotonicity gate
   is correct -- keep it, fix its comment.
3. `src/models/FissionGas.cxx:366-385` (`flux_density`) -- `grad_h` is
   recomputed inside the species loop but is species-independent: 2*dim*N
   gradient reads plus out-of-line `d.d(p,c).host()` calls per cell where
   dim*N suffice. Measured -30% of the flux path. Hoist the `grad_h[dim]`
   computation above the `which` loop (five lines).
4. `src/models/FissionGas.cxx`, the density/flux pair -- the flux path
   re-runs the interpolation and both species solves that the density path
   computed from the same band-limited fields one call earlier (2
   interpolations + 4 species per cell per stage where 1 + 2 suffice,
   barrier and validation included). Measured -37% of the pointwise path
   for a per-stage cache of 13 doubles/cell (the hooks are `const`, so
   `mutable` members or model-owned scratch; `compute_nhat` guarantees the
   call order). Do this at the start of stage 4, before the interface-energy
   terms make the per-cell state heavier.
5. `src/models/FissionGas.cxx`, all four hooks (before stage-4 production
   runs) -- every field access is an out-of-line `Field::host()` PLT call
   with a guard branch and index arithmetic; ~49 calls/cell/stage at 2D/5
   phases, measured ~78% of the fused pointwise path (~10 ns/call). Hoist
   `host_data()` slab pointers once per hook invocation so the accessibility
   guard fires once per slab; do not change `Field`'s public contract.
6. `tools/codegen_fission_gas_interpolation.py`, the `INTERPOLATION_BODY`
   validation loops -- the interaction table's symmetry/zero-diagonal/
   finiteness and the barrier coefficients' finiteness are re-checked per
   cell per call (measured 43% of the kernel call, ~7% of the pointwise
   stage) although they are domain-constant and now also checked once in
   the constructor. Add a hot variant that takes pre-validated parameters,
   and route the model through it; keep the checked form for the standalone
   API the tests exercise.

MEASURED PERFORMANCE OF THE CURRENT (FIXED) MODEL. Full step at 512^2,
7 fields: 1314.8 ms, of which the model's pointwise hooks are 282.1 ms
(21%) -- density 81.8 ms, flux 200.2 ms -- and the FFT plumbing owns the
rest. Redundant kernel evaluations per stage (the headline waste):
`compute_nhat` calls `explicit_rhs` then `flux_density` on the SAME
band-limited fields; the flux path re-runs the full interpolation plus both
species solves the density path just computed, and within that it recomputes
the barrier (single + O(N^2) pair loops) and `dbarrier`, which the flux
never reads. Per cell per stage at 5 phases: 2 full interpolations + 4
species solves where 1 + 2 suffice, plus ~45 per-call validation branches
and ~160 flops of barrier arithmetic the flux discards. The alternative --
evaluate the composite once in the density path, cache the 13 doubles the
flux needs (h_eta, mu_c, mu_h, chi per species), consume in the flux --
measures 178.3 ms versus 282.1 ms (-37% of the pointwise path, -8% of the
whole step). The cache costs ~104 B/cell of write+read traffic (~55 MB/rank
at 512^2), cheap against the 104 ms saved.

`grad_h` recomputed per species: the reduction sits inside the `which` loop,
so the N-term gradient reduce ran 2*dim times per cell instead of dim times;
hoisting it is -60.8 ms of the 200.2 ms flux path (-30%) for a five-line
change, the single cheapest win in the model.

The `Field::host()` accessor is the dominant cost: an out-of-line PLT call
(explicit instantiation in `Field.cxx`, invisible to the model TU) with a
guard branch and index arithmetic per access, ~49 such calls per cell per
stage at 2D/5 phases (~63 at 3D). Fused-with-`host()` versus
fused-with-raw-pointers: 178.3 versus 38.9 ms -- the accessor is ~78% of
the pointwise path, ~10 ns per call against ~0.5 ns for a raw pointer. This
is a framework-level cost the thermal model also pays (~16 calls/cell),
amplified here by N phases x 2 species x dim axes. The fix that respects
the public contract: hoist `host_data()` slab pointers once per hook
invocation.

Kernel validation of domain-constant data, per call: 35.8 ns of the 84.2 ns
kernel call (43%), ~7% of the pointwise stage at 2 calls/cell. Since the
kernel is also the standalone gated API, the fix is a checked-parameters hot
variant, not deletion.

Per-cell scratch (4x64 doubles): the compiler does not hoist it (the
arrays' addresses escape into the out-of-line call, a measured 0x8a8-byte
frame per cell), but only the first `n_eta` entries are ever touched: ~160 B
of real traffic per cell, not 2 KB. The `max_phases=64` cap costs no runtime
traffic; its cost is that no register promotion happens across the kernel's
loops, roughly an order of magnitude below the accessor overhead. No change
needed. The address-escape is the price of the pointer-based kernel API,
which is the right API (it is what keeps the heap out of the innermost loop).

`core::collective_failure` in the density path: happy path measured at
0.030 microseconds per call at np=1, once per guarded hook -- about 2 calls
per stage against a 1315 ms step, 2e-8 of the stage. Even at 1024 ranks with
~50 microseconds of allreduce latency it stays orders of magnitude below the
stage's ~46 FFT collectives. And the per-stage placement is not a cost
choice, it is the correctness requirement: a Q=0 can develop mid-sweep and
must be reduced BEFORE the next FFT collective, so a once-per-step
pre-validation cannot catch it. No change warranted; the `guarded_cells`
factoring is sound and keeps the F07 semantics.

Flux write pattern (cell-outer, axis-inner) versus the thermal model's
axis-outer: the comment's defense is correct for this model -- the per-cell
state here is a kernel call plus two species solves, and the thermal model's
axis-outer pattern would re-derive that state dim times (~+170 ns/cell of
kernel+species work at 3D, against 84 ns/call for the kernel alone), which
dwarfs the cache penalty of the interleaved streams. Keep cell-outer; the
waste is the recompute, not the order.

MINOR: the species kernel recomputes domain-constant subexpressions
(`kb km`, `cb kb`, `cm km`, `va^2`) and performs 3 divisions per species per
call (12/cell/stage at 2 species x 2 calls), ~5-10% of the pointwise
budget; a reciprocal-based emission would help but changes generated bytes,
so it belongs in a stage-4 codegen pass with the baseline re-recorded, not
in this fix. The `J[a*dim+c]` layout allocates `n_fields*dim` slabs while
only `2*dim` are written (10 dead slabs, ~21 MB/rank at 512^2/5 phases) --
the documented D3 uniform-indexing tradeoff, accepted. `pow(x,2)` is expanded
by GCC at -O3 (zero pow relocations in the compiled model); no action. Build
hygiene: `libalouette_core.a` carries two members named
`GreenOperator.cxx.o` (thermal and mechanics share a basename; benign under
ranlib but it caused archive staleness during linking diagnostics) -- worth
a rename someday, not urgent.

VERDICT REASONING: the architecture is sound and idiomatic for this house:
generated kernels, flux-divergence transport with the structurally-exact
conservation, the reference split, collective-safe refusals, and now the
right regression-gate shapes. The committed branch is not acceptable -- its
moving-order-parameter dynamics are meaningless -- but the working tree
already fixes that correctly, and the seat verified the fix end to end
(NaN-prefilled buffers produce finite correct output; the uniform-state
probe is exact, spread 0; shipped and pre-zeroed trajectories agree to the
last digit; G6 is strengthened to per-step monotonicity). Performance is
acceptable to start stage 4 and worth one cheap pass before production runs:
the three measured wins (fusion -37%, `grad_h` hoist -30% of the flux,
accessor hoisting -78% of the fused path) total roughly -18% of whole-step
time at 512^2 and a larger fraction at 3D, where the pointwise path scales
linearly against the FFT's N log N.

---

## Seat: spec

# Council seat: spec

Model: mistral/mistral-large-4 (role seat "spec").
Reviewed the committed branch (8 commits) and re-derived the algebra.

VERDICT: accept-with-fixes

MUST-FIX (the seat's own list):

1. `src/models/FissionGas.cxx:237, 304, 367, 413` with
   `tools/codegen_fission_gas_interpolation.py` (the `dbarrier_deta[i] +=
   @SINGLE_D@` / `+= @PAIR_DX@` lines): the generated kernel accumulates
   into a buffer documented as an OUTPUT, and the model passes uninitialized
   `double dbarrier[max_phases];` -- the value flows into the eta force at
   `:255`. Measured: at -O0/-O1 the value is a running sum across cells
   (-591.872 after 4096 cells vs the correct -0.1445); at -O2 the compiler
   exploited the UB and the value came out correct. That is the definition
   of undefined behavior: correct only by compiler accident. Fix by making
   the kernel zero its documented OUTPUT buffer at entry (preferred; the
   header says "Output" and the stage-2 test already pre-zeroes, so no gate
   moves), or zero the four call-site arrays; regenerate, rebuild, re-run
   `fission_gas.gates`.
2. `docs/DESIGN_FISSION_GAS_PDE.md:293-302`: the stage-3 dissipation
   artefact (the dt=5e-3 turnaround 6.554 -> 5.917 -> 7.435, the
   6.509 -> 6.103 run, the "S=0 vs S=1 to five digits" and "identical with
   one thread and in four" controls, and the O(dt) reference-split
   attribution) was measured on the undefined-behavior path of fix 1,
   because G6(b) is the only mobility>0 gate. Re-measure on fixed code and
   re-record, including the G6 gold line; if the attribution survives, say
   so with the new numbers.
3. `src/models/FissionGas.cxx:278` (`flux_density`), `:350`
   (`bulk_density`), `:388` (`derived_field`): these call the refusing
   kernel with no try/catch and no `core::collective_failure`, so a
   rank-local refusal unwinds one rank while its peers enter the next
   collective, the measured F07 hang the design itself cites. The claim at
   `docs/DESIGN_FISSION_GAS_PDE.md:241-246` that "the model catches the
   refusal inside the cell loop ... and reduces it through
   core::collective_failure" is implemented in `explicit_rhs` only. Wire the
   same pattern into the other three loops, or document why those paths
   cannot refuse (they can: the kernel's finiteness checks are
   unconditional), and correct the design note; the MPI half must land
   before stage 5.
4. `docs/DESIGN_AAGESEN_UO2.md:200`: the stated kernel partial
   `dB/deta_k = m_k(3 eta_k^2 - eta_k)/2 + ...` is neither what the kernel
   returns (`m_k(eta_k^3 - eta_k) + ...`) nor the derivative of the `B` the
   plan writes at its own lines 193/274. The `(3phi^2-phi)/2` form is the
   plan's transcription of the 2019's Eq. (23) and it contradicts the 2019's
   own Eq. (1). Correct line 200 to the implemented form, and record the
   Eq. (1) versus Eq. (23) tension as a stage-6 verification item; the claim
   at line 111 that Eq. (23) "REDUCES EXACTLY to the plan's form" is
   unproven for the barrier term and must stop being stated without that
   caveat.
5. `tests/test_fission_gas.cxx:398-402`: the comment promises a "dt
   HALVING (the order gate)" that does not exist in the code, and
   `close(worst, 0.0, 1.0, "G3 manufactured error is finite")` is vacuous
   (its scale is `|worst|` itself, so it can never fail for any finite
   value). Add the dt-halving observed-order check on the MMS error, replace
   the vacuous close with a finiteness require, and either deliver the
   design's gate 4 dt axis ("the observed order") or add its absence to the
   STILL OPEN list, which currently records only the mesh half.
6. `tests/test_fission_gas.cxx` G1 and G2 (lines 279-311): only the gas
   field (field(2)) is checked; the design's gate 2 says "the gas and
   vacancy budgets". Add the field(3) conservation and production checks;
   with the identical gate parameters this is nearly free.
7. `docs/DESIGN_FISSION_GAS_PDE.md:124` versus
   `tests/test_fission_gas.cxx:13-14`: the nondimensional-to-SI mapping is
   circular (the design says it is recorded in the gate, the gate says it
   is in the design doc; it is in neither), and the gate's "a 4x contrast,
   the same order as Kim's 35x" is false. Record the actual mapping in one
   place and correct the contrast remark.
8. Ungated per-phase wiring: the per-phase `kappa` and per-phase barrier
   are implemented (`src/models/FissionGas.cxx:149, 184-186`) but no test
   uses unequal per-phase values, and `test_interpolation.cxx` G2 pins the
   pure-phase barrier `1/4 - m_i/4` only at the bubble with a uniform
   coefficient. Add one check with unequal `kappa_i` (against the discrete
   amplification) and one pure-grain barrier check with a distinct `m_g`;
   stage 4's interface energies depend on exactly this per-phase offset.

SHOULD-FIX (before stage 4, not blocking): record a hash for the "byte for
byte" stage-1 header claim (`DESIGN_AAGESEN_UO2.md:569`) or drop it; reword
the mu-form MMS claim (`DESIGN_FISSION_GAS_PDE.md:279-283`) to what the
gate actually shows, since the mu form reduces to the c form by
construction at frozen uniform `h`; answer the design's own dealiasing
question (the production `(1-h)` is not band-limited; only its mean is
exact, which is why G2 works); note in `FissionGas.h:119-121` that
`equilibrium_matrix{0.0}` is the small-concentration stand-in, not Kim's
tabulated value.

THE SEAT'S STAGE-BY-STAGE WALK: stage 1 delivered and gated (2180 checks;
`mu = 12/17` and `mu_h = -1216/289` both re-derived and correct; every
item of the plan's list present). Stage 2: all nine gates exist and the
references are genuinely hand-transcribed; the generator's four proofs are
real algebra, not tautologies; the pure-phase barrier is pinned only
PARTIALLY (at the bubble, with a uniform coefficient, and the pure-grain
barrier is never checked). Stage 3: diffusion_rate delivered; inventory HALF
delivered (both budgets read only field(2)); mms delivered but WEAKER than
specified (the order parameters are frozen and no eta source is
manufactured, and the "mu-form claim" is examined below); convergence NOT
delivered (the mesh axis is dropped with a reason, but the dt axis does not
exist anywhere, while the code comment claims it does); reference_split
delivered (five values, correct closed form, verified analytically);
dissipation delivered as two parts, with the artefact honestly recorded but
measured on the UB path. Stage 4, 5 and 6 not started, as expected; stage 5
has one landmine to clear now (the F07 wiring).

THE CLAIMS AUDIT: the MMS "mu form" agrees with the c form BY CONSTRUCTION
-- at frozen, uniform `h`, `Va chi mu_c = 1` makes the conversion the
identity, and the only term that distinguishes the mu form, the
`sum_i drho_s/dphi_i dphi_i/dt` coupling, vanishes because the order
parameters are frozen, which the gate's own comment admits. So the
design's claim that the gate "shows the equivalence of the two forms as
well as the solution" is not backed, and the plan's promise that the
c-form versus mu-form "equivalence is a stage-3 gate to state" has no gate.
The Eq. (23) transcription contradicts the code and the plan's own Eq. (1) (see
MUST-FIX 4). Quantitative claims not backed by a check or measurement:
"reproduces the stage-1 header byte for byte" (no hash, no baseline gate);
the circular nondimensional-to-SI mapping; the artefact paragraph's numbers
(measured through the UB path); and "a 4x contrast, the same order as Kim's
35x" (4 is an order of magnitude below 35). Backed and verified good: the
gold lines and check counts, the G1 rate 0.987705 (equal to
log(1.025)/0.025), the exact fixtures re-derived by hand, and the SI
defaults in `FissionGasParams` (all matching the recorded Kim table).

THE STILL OPEN LIST IS NOT COMPLETE: it misses the dt-order axis, the
dealiasing question the design itself posed (the production `(1-h)` is a
non-band-limited rational function of eta, whose high modes the 2/3 rule
removes; only its mean, hence G2, is exact), and everything that follows
from the bug.

---

## Seat: free

# Council seat: free (the breaker lane)

Model: opencode/nemotron-3.5-super-vl-free.
Reviewed the committed branch (8 commits, 13 files, +3953), regenerated both
headers into /tmp, and compiled a standalone probe against the generated
kernel to test a suspicion.

VERDICT: accept-with-fixes

MUST-FIX (the seat's own list):

1. `src/models/FissionGas.cxx:237` (also `:304`, `:367`, `:413`) with
   `tools/codegen_fission_gas_interpolation.py` `INTERPOLATION_BODY` (the
   `dbarrier_deta[i] += @SINGLE_D@` / `+= @PAIR_DX@` lines): the generated
   kernel accumulates into a buffer documented as an Output, and the model
   passes uninitialized `double dbarrier[max_phases];` -- the value flows
   into the eta force at `FissionGas.cxx:255`. Confirmed UB by probe (force
   `12344.89` versus `-0.110` with a poisoned buffer). Zero the buffer at
   kernel entry (matching the documented contract) and initialize the
   model's arrays with `= {}`; add a regression note that the stage-2 gates
   pre-zero and so cannot catch this.
2. `tests/test_fission_gas.cxx:314` and `:399-402`: the block is labeled
   "G3 and G4: the manufactured solution and the dt convergence" and the
   comment claims "a dt HALVING (the order gate)", but no halving or order
   measurement exists; `DESIGN_FISSION_GAS_PDE.md` gate list item 4
   (`fission_gas.convergence`, "the observed order") is silently dropped and
   the STILL-OPEN list omits it. Implement the dt-halving order check (MMS
   at dt and dt/2, error ratio about 2) or strike the comment and record the
   axis as open in the design. Prefer implementing it.
3. `src/models/FissionGas.cxx:350` (`bulk_density`), `:388`
   (`derived_field`), `:278` (`flux_density`), against the claim in
   `DESIGN_FISSION_GAS_PDE.md` "Review outcome": only `explicit_rhs` has
   the catch-count-`collective_failure` wiring. `bulk_density` precedes
   `lyapunov()`'s `MPI_Allreduce` (the F07 hang at np>1), none of the three
   keeps exceptions inside the Kokkos region (terminate at any np), and
   `flux_density`'s safety rests on an undocumented invariant. Apply the
   same pattern (or document the flux invariant), and correct the design
   note; the MPI half must land before stage 5.
4. `tests/test_fission_gas.cxx:185`: the "2D PDE" gates run on a degenerate
   `64x1` grid, undeclared -- no transverse mode, y-flux, or 2D dealiasing is
   exercised. Use 64x64 or state the degeneracy in the test header.
5. `include/alouette/models/FissionGas.h:196-199`: the constructor doc
   claims a "malformed interaction table" is refused at construction, but
   only its size is checked; a typo'd table surfaces at the first step
   misreported as a cell refusal. Validate symmetry and the zero diagonal in
   the constructor (fail-fast) or fix the doc.
6. `tools/codegen_fission_gas_{thermodynamics,interpolation}.py`: the
   generated headers have no sha256 baseline pin, unlike the house's
   free-energy codegen. Add a pin in the `codegen_baseline` style for
   provenance.

SMALLER ITEMS (should-fix, none block the architecture): the generated
fission-gas headers have no sha256 pin (as above); performance, no
correctness impact: `flux_density` re-evaluates the interpolation kernel per
cell, duplicating `explicit_rhs`'s work from the same stage -- two full
kernel evaluations per cell per stage.

WHAT THE SEAT VERIFIED AS SOUND, at the equation level and not by reading
the docs' claims about themselves: the implemented equations are the
Aagesen/Kim model as the source-verification describes it (h = eta_b^2/Q
with the bubble inside Q, per-phase barrier coefficients with the pair terms
carrying their own gamma, per-phase kappa, the force at fixed mu, the
conservative inventory form as a flux divergence, production switched by the
matrix weight, a diagonal per-species susceptibility, mu conjugate to number
density). The SIGNS: the framework's eta symbol `-L kappa k^2` is `+L kappa
lap` in real space and `N = -L(dB + h_eta omega_gap)`, whose sum is exactly
the 2019's Eq. (23) form; the flux signs reproduce the reference-split
amplification that G1/G5 pin to 1e-11 against the scheme's own discrete map
-- the correct "scheme's own quantity" style, not a false-failing continuum
comparison. The Helmholtz-versus-grand-potential choice holds together, and
the seat re-derived why: `d(helmholtz_s)/dc = mu/va` and the mixture
identity by hand, so the claimed continuum dissipation `-L sum (dF/deta)^2 -
sum D chi |grad mu|^2 <= 0` is correct and `lyapunov()` assembles exactly
the functional the force descends; using the Helmholtz, never Omega, as the
gated functional is right, and the docs say so. The reference split default
`D_ref = D` is exactly the drag-only flux (`va chi mu_c = 1` for any h), i.e.
no explicit Laplacian, and G5 sweeps off-default values against the correct
closed form. The UNITS: `va D chi grad mu` and `D_ref grad c` come out both
in site-fraction flux units, and the production conversion `va s0 (1-h)` is
consistent with the G2 budget (which integrates the PRESCRIBED switching
weight -- the right bookkeeping). The thermodynamics and interpolation gates
are the genuinely independent kind: hand-transcribed references, asymmetric
fixtures, the pair-counting anchor, exact-zero semantics for Q = 0, and the
negative control fixed so it no longer reduces to a tautology.

WHAT IS HONESTLY OPEN (verified, no gloss found): the four STILL-OPEN items
in the stage-3 outcome are real and accurately described; the Kim-versus-2019
parameter divergence, the grain-grain gamma factor-2 question, and the
per-phase kappa wiring are correctly deferred with the right owners; the
production-in-density-path choice is right; `conserves_mass` is indeed
reporting-only (verified in the tree).
