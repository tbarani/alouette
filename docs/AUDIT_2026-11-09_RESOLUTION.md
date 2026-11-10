# Resolution ledger for the 2026-11-09 audit

Added 2026-11-10. This ledger records what happened after the audit at
`8903118`; it does not rewrite the original findings. The audit document remains
the historical record of the defects at its baseline revision.

## Evidence manifest

| Item | Value at ledger creation | Evidence limit |
|---|---|---|
| Branch / HEAD | `main` @ `3648270c9f61e2a8ed54347c4b500116802d2e4c` | Working tree additionally contained the coverage plan and this ledger |
| Audit baseline | `8903118` | Stated by `docs/AUDIT_2026-11-09.md` |
| Closure commits | `c40f79d`, `4391de1`, `27c8f89`, `2b68c80`, `056e628`, `3648270` | Commit messages inspected for this ledger |
| Default-tree suite after closures | 138 serial + 65 MPI = 203/203 passed | Durable copy `docs/evidence/audit_2026-11-09/ctest_p6_default_postfix.log` (sha256 `7e605abc80b99705f05b3211fd5a9802f8709de7a84ead3ec11ec18251a32e4b`); not independently re-run for this ledger |
| MGIS-tree suite after closures | 144 serial + 65 MPI = 209/209 passed | Durable copy `docs/evidence/audit_2026-11-09/ctest_mgis_p6_postfix.log` (sha256 `421ea60145d876b858bd9e9383496bd96048139d96c1187049e4633957c427f5`); not independently re-run for this ledger |
| Local coupling entries in those logs | `t.abi`, `t.abi_v2`, `t.abi_guard_pairing`, `t.communicator_isolation`, `t.coordinated_refusal`, `t.monotone_schedule`, `t.offline_batch` | Passing locally does not validate the separate guepier application |
| MGIS entries in MGIS log | `mgis.adapter_contract`, `m5.mgis_elastic`, `m5.mgis_conductivity`, plus the other MGIS-labeled entries | Ordinary success does not reproduce A03's real-adapter rank-local failure path |

The two saved logs were reported by the prior verification lane. Their timing and
content match the closure campaign, but the repository does not record their full
provenance, so this ledger treats them as historical evidence rather than as a
fresh certification of a later HEAD.

## Finding dispositions

| Id | Fix commit | Main regression checks recorded in the commit | Remaining qualification |
|---|---|---|---|
| A01 | `4391de1` | `m4.iterate_mean_guard`, `m4.iterate_curl_guard`, `m5.iterate_mean_guard`, and the Newton leg | A genuinely converged seed may cost one extra iteration; the converged answer is unchanged |
| A02 | `4391de1` | `m5.mean_stress_consistent` for `solve`, `solve_newton`, one-iteration and zero-iteration budgets | Thermal non-converged `residual_` remains the pre-update monitor value, documented rather than changed |
| A03 | `c40f79d` | `runtime.mechanics_nan_coordinated`, `runtime.mechanics_property_coordinated`, `runtime.output_provider_throw`, `m8.output_provider_throw` | The recorded checks use the built-in law/callbacks; a real `MgisLaw` rank-local failure still needs the P1 fixture |
| A04 | `c40f79d` | `m8.binding_contract`, `io.derived_field` | Generated grand-potential kernels and the two hand-written models got entry checks; the codegen baseline was deliberately re-recorded and is additive-only |
| A05 | `27c8f89` | `m4.rejects_negative_lambda`, `m4.rejects_zero_lambda`, `m4.rejects_nan_lambda`, `m4.rejects_nan_lambda_mpi`, Python surfaces | Applies after slab-shape validation and before reference resolution |
| A06 | `27c8f89` | `advance.contract`, `m8.binding_contract` | `advance` is the low-level stage primitive and does not move the clock; `step()` does |
| A07 | `056e628` | `scripts/check_codegen_refusals.sh`, `codegen.baseline_identical`, `ctest -R codegen` | `--check` and emission now share the render path; the generated text for existing declarations is unchanged |
| A08 | `3648270` | `test_dealiasing_alias_pin`, with `t.monotone_schedule` and PFHub checks confirming pinned behavior | The 2/3 filter is documented as a quadratic rule; the cubic alias remains measurable and pinned, not removed |
| A09 | `2b68c80` | `test_checkpoint` overwrite/self cases, transactional malformed-file workers | No crash injection was performed; interrupted-write recovery is not proven by successful overwrite/reload alone |
| A10 | `2b68c80` | `scripts/check_phase_field_cli.sh` (`cli.phase_field_run`) | Unknown flag and dangling value now exit non-zero with usage |
| A11 | `2b68c80` | `test_m2_pvti` collector/piece precision comparison | `.vti` already used 17 digits; the fix aligns the `.pvti` collector |
| A12 | `2b68c80` | `io.output_3d_*` refusal at `OutputSeries::add` | z extent is compared at registration, naming `add()` |

## Documentation discrepancies known at ledger creation

- `docs/README.md` still described A01–A12 as unimplemented before the coverage
  plan row was added; that historical row is now accompanied by
  `PLAN_AUDIT_2026-11-09_COVERAGE.md`.
- The audit introduction still says the suite did not contain checks for the
  findings. That was true at the audit baseline; the closure commits added them.
- The audit's status-label note says MGIS needs a configuration this box cannot
  build. Later `build-mgis` configurations and 209/209 runs contradict that
  wording and it needs a dated correction.
- `AGENTS.md` still carried pre-audit suite totals as current totals.
- Confirmed P6 targets from a 2026-11-10 grep: `AGENTS.md:35` and `AGENTS.md:45`
  still state 188/188 and 194/194; `docs/DEVELOPMENT_PLAN.md:46-47` still list
  8 cores and the deleted `project_bis` spack 1.0.1 path, and lines 63-67 keep
  the superseded sample specs. The `docs/README.md` organisation section was
  corrected in this pass to the 2026-11-09 minimal-header split, so rationale now
  lives in these `docs/` notes while function-level comments keep `\param` docs.

These are P6 reconciliation items. They are recorded here so the ledger is not
mistaken for a claim that the documentation was already consistent.

## P2 local recon (2026-11-10)

A read-only mapping of the seven local coupling entries (`t.communicator_isolation`,
`t.coordinated_refusal`, `t.abi`, `t.abi_v2`, `t.abi_guard_pairing`,
`t.monotone_schedule`, `t.offline_batch`) found all seven passed in both saved
post-fix logs. The current stamp is `ALOUETTE_MICRO_ABI_VERSION 2`. The public
header's preprocessed surface is byte-identical to the guepier pin `d6a8790`
(`deps.lock` records `ALOUETTE_ABI=2`); the source hash differs by one
comment-only hunk from the minimal-header policy, so hash-the-file checks would
false-positive while compile-time ABI checks remain valid.

What the local entries establish is the ABI mechanics and the S0/S1 surface, plus
the generator of the ALOUETTE-MONO-1 archive. They do not establish the
manager-side S2, S3, S3a or S3b claims that live in the separate guepier
application: per-element tables, rank invariance, cost model, energy balance,
RVE gap, temperature laws and the feedback acceptance checks. Those remain
external-validation items.

Local gaps worth a follow-up: no test drives an ABI handle per step and memcmps
its `u0` against the archive (suggested `t.abi_t0_archive`), checkpoint
configuration persistence across differently configured handles is unspecified,
the case-3 pin labels skip 6, and `AGENTS.md` suite totals are stale.

## P1 implementation record (2026-11-10)

P1 core was implemented in the working tree: four `mgis.collective_failure_*`
checks (`direct`, `newton`, `direct_np2`, `newton_np2`) in
`tests/test_mgis_collective_failures.cxx` plus their registrations in
`tests/CMakeLists.txt`. They drive the real `MgisLaw` with the shipped
`Elasticity` behaviour through `MechanicsCell`. No production source was changed;
the A03 coordination already covers the real adapter path. The independent
verificator returned PASS on 2026-11-10: the four checks pass in `build-mgis`
(4/4, about 1 s total), the named MGIS regression set passes 4/4, the OFF tree
lists zero `mgis.collective_failure` tests, `git diff --check` is clean,
`git ls-files '*.cpp' '*.hpp'` is empty, and `git diff --stat HEAD -- src/
include/` is empty for this change. The scratch negative control (guards
bypassed in an isolated worktree, since removed) hit the deadlock or
collective-abort signatures and was never applied to this tree.

P1 follow-up was implemented after the core PASS: the test file now has six
`mgis.collective_failure_*` checks, adding `direct_3d_np2` and
`newton_3d_np2` on an `8x8x4` r2c grid at np=2, asserting a genuine distributed
pencil (`8x8x2 of 8x8x4`), a rank-1-only poisoned local strain, coordinated
byte-identical `MgisLaw` diagnostics, `caught_ranks=2`, and a completed world
barrier on both the direct and Newton drivers. The independent verificator
returned PASS for this follow-up on 2026-11-10: six of six
`mgis.collective_failure_*` checks pass in `build-mgis`, the named MGIS
regression set passes 4/4, the OFF tree lists zero such tests, no `src/` or
`include/` change is present, and the file-convention checks are clean. The
`exit_status != 1` investigation scanned the shipped behaviours and
found no deterministic finite-input case: Norton's `-1` is an unphysical
large-strain numerical breakdown with an empty MFront message, which the plan
excludes, so that branch is documented as untested with the reason rather than
forced with a fake behaviour.

Remaining untested MGIS branches, now inventoried in the test header: an
integration `exit_status` 0/-1 on finite input through cell coordination, an
MGIS-thrown exception on finite input through `MechanicsCell` coordination, the
PlaneStrain anti-plane refusal through a distributed cell, and the Newton
tangent-spread and singular-pivot refusals through coordination.

## P3 external reference verification (2026-11-10)

The librarian lane verified the bibliographic records through Crossref and the
publisher pages. Aagesen, Schwen, Tonks and Zhang, Computational Materials
Science 161 (2019) 35-45, DOI 10.1016/j.commatsci.2019.01.019, and Kim et al.,
Materials Theory 6, article 7 (2022), DOI 10.1186/s41313-021-00030-8, are both
correct as cited. The related grand-potential reference Aagesen et al., Phys.
Rev. E 98, 023309 (2018), DOI 10.1103/PhysRevE.98.023309, was also verified.

Kim 2022 was read from the open-access typeset PDF. It confirms the one scalar
`m` multiplying the whole barrier bracket including the `1/4`, the ordered-pair
`gamma_ij/2` form equivalent to the repo's unordered-once form for symmetric
`gamma`, the switching weights with the bubble in the denominator, the
grand-potential thermodynamics, `gamma_mimj = 1.5`, `gamma_mib0 = 0.922`, the
`kappa` and `m` relations, and Table 1 including `c_g,b,eq + c_v,b,eq =
0.454 + 0.546 = 1.000`. The stage-4 `gamma = 3/2` kink and energy
`(sqrt(2)/3) sqrt(kappa m)` are analytically exact, and the dihedral and
Gibbs-Thomson closures are consistent with the model's own equations.

Corrections applied from this verification: `docs/DESIGN_STAGE4_INTERFACE.md` no
longer states the intermediate barrier as `(m/2) sin^2(2 theta)`; the straight
path gives `B = 2 m eta_1^2 eta_2^2 = (m/8) sin^4(2 theta)`. The Kim page range
in `docs/DESIGN_AAGESEN_UO2.md` is corrected to pp. 7-9, and the note now records
that Kim Table 1 prints `L` in `m/(J s)` while this repo uses the dimensionally
consistent `m^3/(J s)`.

Limit recorded honestly: in the librarian session the 2019 ScienceDirect full
text was not accessible, so the 2019 equation forms were corroborated by
INL/EXT-20-59746, DOI 10.2172/1909193, which reproduces the 2019 model almost
verbatim and cites the 2019 paper. The repo's own
`docs/DESIGN_AAGESEN_UO2.md` records a 2026-10-19 retrieval of the 2019 typeset
pages, and that remains the primary source record for the 2019-specific Table 1
entries. The independent numerical claim-by-claim review of stages 4 and 5 is
still P3 work, not closed by this reference check.

## P3 independent review (2026-11-10)

The oracle lane reviewed the stage-4/5 design notes against the implementation
and tests. Verdict: the load-bearing stage-4 source claims are established, each
backed by an analytic, externally tabulated or independently computed reference
rather than a kernel mirror: one scalar `m` over the whole bracket including the
`1/4`, the pair term inside `m`, the bubble-in-denominator switching weight, the
no-offset Legendre thermodynamics, the exact `gamma = 3/2` energy
`(sqrt(2)/3) sqrt(kappa m)`, the width convention, Young's dihedral convention,
the Gibbs-Thomson sign, and the Kim factory provenance. Stage-5's 3D MMS, rank
invariance, checkpoint, CLI, Python binding and codegen baseline are established
as regression evidence, with bit-exactness confined to quantities that are
bit-exact by construction and the single documented 1e-12 `MPI_Allreduce`
Lyapunov exception.

Honestly limited spots: the frozen `g(gamma)` constants are not regenerable
inside CI because the reference script needs scipy outside the env Python; the
2D lens angle carries a recorded about-1-degree diffuse-triple-line bias inside
a 2-degree tolerance; and the 3D CLI `bubble_gb` initial condition reuses the
2D one-curvature `1/R` closure without a note.

Corrections applied in docs from this review: the stage-4 intermediate barrier
line, the Kim page range, the printed-versus-used `L` unit, a dated erratum in
`DESIGN_FISSION_GAS_PDE.md` that `kappa` is one scalar rather than per phase, and
the layering of the 2019 retrieval note in `DESIGN_AAGESEN_UO2.md`. Also applied
after the P1 verification gate closed: a comment in
`src/cli/fission_gas_run.cxx` noting the 3D IC's 2D `1/R` closure, the stale
SCOPE comment in `tests/python/fission_gas_equivalence.py`, the per-phase comment
in `tests/test_fission_gas.cxx`, and one CI-limitation sentence in
`tools/fission_gas_interface_reference.py`.

## Final validation (2026-11-10)

The two-phase suites below were run after the initial P1 follow-up and the
comment-level fixes, before the final nonzero-z P1 adjustment. They are not
full-suite evidence for that later source state. Default `build/`: 138 serial + 65 MPI =
203/203 passed (526.23 s + 309.65 s), durable log
`docs/evidence/audit_2026-11-09/final_default_2026-11-10.log` (sha256
`85463378dbb3bab1a467fd40b9e58000839ced1cfe06f3acedf8fad71ec2d170`).
MGIS `build-mgis/`: 146 serial + 69 MPI = 215/215 passed (561.64 s + 313.20 s),
durable log `docs/evidence/audit_2026-11-09/final_mgis_2026-11-10.log` (sha256
`3d4179dd93894dc61378a8f2fab27cc37904ef04bf2d9b5086fcbaaf7e0cbfd0`); all six
`mgis.collective_failure_*` entries passed. `./scripts/check_docs.sh` printed
PASS (doxygen warning-clean), `git diff --check` is clean, and
`git ls-files '*.cpp' '*.hpp'` is empty. The log manifest is
`docs/evidence/audit_2026-11-09/MANIFEST.md`.

## Post-fix execution update (2026-11-10, later)

P4 is complete against coverage plan §8 after the review addendum. The full
frozen matrix ran at baseline `8903118` versus the P4-frozen candidate, with
warm-up plus five alternating samples per configuration, numerical validation
before timing, per-rank RSS, checkpoint I/O conditions and the inapplicable
cells stated before timing. Report and 1212-file hash manifest:
`docs/evidence/audit_2026-11-09/p4/` (manifest sha256
`2a4270a0b15e0196c45b067c22ea075f7f60543ee19722dd027abec3dbe8ecdf`). The
preliminary six-entry logs in the root manifest remain preliminary evidence and
are superseded for P4 closure by `p4/`. Review addendum:
`docs/evidence/audit_2026-11-09/review_addendum/` (manifest sha256
`7c94cf9054089ecc02f95622fd75af55a354819d5e68d1608c7ba861ec07a651`) closes the
correct equilibrium-seed measurement (uniform lambda seed, baseline 1 iteration,
candidate 2 iterations, same converged answer), archives the hang negative
control, and records that W5a `test_checkpoint` is mixed workload (12 baseline
workers versus 13 candidate workers), so the controlled checkpoint evidence is
the identical-workload W5b CLI variants. Triage: `fft.roundtrip` and
`m4.anderson` preliminary deltas were non-repeatable. `test_checkpoint` was not
confirmed as a repeatable >10% slowdown on comparable work, and the A09
temporary-file/rename hypothesis is not supported by W5b. One repeatable change
remains: `examples/mechanics_cell` at np=4, +12.6% pooled with identical
iteration counts; the A03 collective guard is the suspected cause, attribution
unresolved, not a correctness failure. The P4 timing tree predates the two CLI
fixes, so r2c/c2c rows used measurement-only patched CLI instruments.

P2 external guepier validation ran for guepier `fc43998` clean against alouette
`3648270` plus the uncommitted post-fix tree. ABI v2, preprocessed header
equality, loaded candidate library proof, one MPI runtime, rank behaviour,
same-np restart, config refusals and SLOTH pin checks pass. Exact scalar goldens
fail at last ulp: `t.one_point` max relative 4.031e-16, and the parity logs
include about 6.37e-16. The four named final output files in the parity runs
hash-match their goldens; that does not prove every internal field over the whole
trajectory. Pinned `d6a8790` controls pass, isolating the drift to the committed
alouette arithmetic between `d6a8790` and `3648270`. Evidence:
`docs/evidence/audit_2026-11-09/p2/` (manifest sha256
`b8aab00233c78f8c19d523bd1471b92b7350cd8e8712edc5569510cda4b9e343`). The
resolution of the scalar-golden mismatch belongs to guepier (re-pin, documented
tolerance, or bit-identical requirement); strong external T0 frozen revalidation
is not claimed.

Execution found and fixed two new production defects, pinned by
`cli.fft_selection` (`scripts/check_cli_fft_selection.sh`): `--fft c2c` was not
assigned in `src/cli/main.cxx` and `src/cli/fission_gas_run.cxx`, and
`fission_gas_run` called the per-field mean `MPI_Allreduce` inside
`if (rank == 0)`, hanging np>1 runs. Default r2c and the unknown-value refusal
are unchanged. Pre-fix negative controls for both defects are archived in
`review_addendum/`; the permanent script regression exercises the c2c selection
control, and the hang control is the archived timeout experiment in
`review_addendum/hang_negative_control/`.

Final post-fix full suites at the current uncommitted source state:
204/204 default (138 serial + 66 MPI) and 216/216 MGIS (146 serial + 70 MPI),
archived in `docs/evidence/audit_2026-11-09/final_postfix/` (manifest sha256
`52169490c9fddb410009244f509b1d026326119ab844db5ff57273730fe74905`). These
supersede the `final_*` logs above for current-state claims.
`./scripts/check_docs.sh` PASS, `git diff --check` clean, and
`git ls-files '*.cpp' '*.hpp'` is empty. Auxiliary `bench_r2c.sh` np=4 RSS
ratios are launcher-command measurements, not per-rank job memory. Still open:
the guepier scalar-golden decision, strong external T0 revalidation, and P5 GPU
plus >=1024-rank hardware validation, which remains hardware-blocked and is not
claimed.
