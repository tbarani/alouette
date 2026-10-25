# The temperature-amendment council review (2026-10-25)

Status: **closed**. Every must-fix is folded into `docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md`
(this commit); S3a opens under the amended contract, with the ABI v1->v2 bump as its first
lane. This record follows the house pattern of `COUNCIL_REVIEW_SLOTH_COUPLING_2026-10-21.md`:
the question, the setup, the verdict, the resolution log, the reading notes, and the council
record VERBATIM (so a later reader can see which seat said what). The working record it
preserves lived in an ignored deepwork directory; this document is its committed home.

---

## 1. The setup

- **The object under review.** `docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md` (2026-10-22, commit
  `e25253b`): the Lane T amendment -- T-lambda (declared phase-conductivity laws `lambda_i(T)`)
  and T-feedback (the Arrhenius effective clock on the unchanged source-free CH) against the
  T0 baseline. Design-only since it was written and never council-reviewed; the project's
  records require the review before S3a opens (the S3/T0 exit record,
  `DESIGN_SLOTH_COUPLING.md` section 6).
- **The question.** Should the amendment be approved as the S3a/S3b contract as written?
- **The preset.** MAX -- the user's "expensive tier" directive for this review; the council
  `default_preset` was switched from balanced (backup `oh-my-opencode-slim.json.bak-pre-council-max`,
  `opencode reload` run). Five seats dispatched in parallel with the same neutral question and
  the same reading list: kimi (`opencode-go/kimi-k3`, max), grok (`opencode-go/grok-4.7`,
  xhigh), qwen (`opencode-go/qwen3.8-max`, xhigh), zai (`mistral/zai-glm-5-3`, max), mistral
  (`mistral/mistral-large-4`, high). All five returned; none empty; no retry needed.
- **The evidence base.** T0 was CLOSED and gated before the review ran, so the seats argued
  from measurements, not proposals: the 11/11 family, the archive FNV `0x4170ce4ef95557a7`,
  the k-scan (1145.4 / 583.4 / 302.6 s at k = 1/2/4), the frozen fixture and its three derived
  windows. The seats read the amendment, the original design note (including the S3/T0 exit
  record) and the alouette tree.

## 2. The verdict

**Unanimous: APPROVE WITH MUST-FIXES.** No seat approved the amendment as written; S3a stays
closed until the nine must-fixes are incorporated. All five seats accept the restricted
continuous-time clock reduction, the lagged frozen-coefficient schedule, and the limits on
physical claims; the blockers concern execution details, preservation of T0, and tests that
could otherwise pass while exercising the wrong calculation. The must-fixes are folded as of
this commit; S3a may open under the amended contract.

## 3. The resolution log (the nine must-fixes folded into the amendment)

1. **Cadence k = 1 and accepted-temperature sampling** -> amendment section 5 (the k = 1
   resolve cadence with its cost evidence and the three cadence-extension conditions; the
   watch-first risk on reusing T0's morphology-only bound `1.6366405708448113`) and section 3
   (`T_q^n` the element-average accepted temperature, sampled before assembly, neither a
   Newton trial value nor a corrector fluctuation).
2. **The production map inside alouette + the ABI v2 property-field query** -> amendment
   section 3: `PhaseFieldMap::compute` + `scalar_property` evaluated from the single accepted
   `T_q^n`, served through a new ABI v2 property-field query (array shape, ownership,
   lifetime, collective behavior, M6 band/fallback count transfer); `set_microstructure`
   semantics kept for S1; the SLOTH-side re-expression and the second core-linked
   implementation rejected with the reason; kimi's independent diffuse-interface comparison
   retained as a gate obligation; the VoigtMixture selection recorded with its measured
   non-universality (13.99 vs 4.69 at 64^2; 8.50 vs 7.78 at 128^2; Reuss 0.705).
3. **The ABI v2 validity/preservation matrix** -> amendment section 2.1: the version string
   `alouette-micro/2`, the four-case table (T0 / T-lambda / T-feedback / existing Lane F
   handles), the stabilized-scheme-only rule, the `parameters[]` / `n_parameters` /
   `exchange` non-reinterpretation; the selector dissent resolved in grok's favor (0 =
   unset/invalid, refused; T0 explicit nonzero) with mistral's migration concern honored
   through explicit caller edits; the S1/T0 family re-run green and the archive FNV
   `0x4170ce4ef95557a7` byte-identical made S3a EXIT items.
4. **Executable, transactional restrictions** -> amendment section 4 (the refusal matrix, the
   interval-validity definition with the monotonicity argument for these laws, the
   transactional `set_macro_state` placement, the live per-point clock readback, the
   `h_tau_max` pin at maximum `r` = exp(4/7) at 700 K, the deliberately triggered resource
   refusal, the `S = 2` statement) and section 8 (`t.mobility_clock` strengthened: both
   endpoints, the T-lambda and `A = 0` clock checks, the transcribed-law comparisons).
5. **A genuinely new temperature fixture** -> amendment section 3 (the old 700/800 K window
   excluded with its arithmetic; the new freeze's required content; the anisotropy bound kept
   at 0.10 with T0's worst as prior evidence only; the prohibition on comparing Voigt results
   to T0's threshold record).
6. **The scale-separation screen with a committed owner** -> amendment section 6 (the named
   committed artifact with its recorded quantities, the sensitivity asymmetry, the mechanical
   "mechanism-only prototype" label) and section 9 (S3b's conditional deliverable).
7. **The gates strengthened around the served calculation** -> amendment section 8: the
   frozen-assembly and end-to-end served-tensor checks (`t.temperature_law`,
   `t.temperature_macro_anchor`), the clock controls (`t.mobility_clock`), the
   same-final-time convergence rule (`t.temperature_convergence`), the replay-based
   attribution (`t.temperature_feedback`), the pre-registered signal criterion, the new
   claim-to-gate matrix, and the retained one-rank invalid-temperature timeout
   (`t.temperature_parallel`).
8. **Restart metadata for heterogeneous per-point clocks** -> amendment section 7 (the
   actual `tau` persisted, the cached-tensor temperature/morphology version, the
   missing-field-is-a-mismatch rule, the shared-clock equalities declared T0-only, the
   mid-cadence applicability under k = 1) and `t.temperature_restart`.
9. **Tolerance sources** -> amendment section 8 (the binding-term rule with grok's
   macro-balance correction -- the Q1 flux term binds, not the cell residual; the
   fixture-freeze-derived tolerances; the closed T0 pins standing; the old RVE window not
   inherited after the map change) plus the status reconciliation: the amendment's stale
   "integration edits remain outstanding" line replaced (section 9), and the design note's and
   README's "not council-reviewed" status lines updated in the same commit.

## 4. Reading notes

- **The selector dissent** was the council's one disputed remedy: mistral preferred `0 = T0`
  for migration convenience; the verdict follows grok (0 = unset/invalid, a refusal), and
  mistral's concern is preserved through explicit caller migration plus the numerical
  preservation proof -- v1 callers cannot safely consume a changed v2 structure without
  migration anyway.
- **The map execution location** follows grok and mistral (the alouette-side production map)
  over kimi's permitted mirrored re-expression backed by archived kernel equivalence; kimi's
  map-ranking evidence and its kernel-comparison requirement are retained in the contract.
- **The watch-first risks** the council named, now carried by the amendment: temperature-stale
  served tables (the cadence machinery exists today; a prominently recorded morphology-only
  bound could appear to justify reuse under temperature dependence) and the map mirror (the
  same wrong lever rule passes common-`b` scaling at both temperatures -- this repo's most
  expensive historical bug class).
- **What remains an empirical question**: physical scale separation, the detectability of
  morphology feedback, and temperature-aware cadence accuracy. They must produce measured
  decisions in the freeze and results artifacts, not assumptions in the contract.

---

# The council record (verbatim)

## The temperature-amendment council review — the record, 2026-10-25

Provenance: five seats on the MAX preset (the user's "expensive tier" directive; the council default_preset was switched from balanced, backup `oh-my-opencode-slim.json.bak-pre-council-max`, `opencode reload` run), dispatched in parallel, all five returned, none empty: kimi (opencode-go/kimi-k3, max), grok (opencode-go/grok-4.7, xhigh), qwen (opencode-go/qwen3.8-max, xhigh), zai (mistral/zai-glm-5-3, max), mistral (mistral/mistral-large-4, high). The question: should docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md be approved as the S3a/S3b contract as written? Every seat verdict: APPROVE WITH MUST-FIXES. The synthesis below is the council's consolidated output; the next session folds it into the amendment and composes the formal committed review doc (the docs/ COUNCIL_REVIEW_* pattern of the 2026-10-21 SLOTH-coupling review) in the same commit.

---

## Council Response

**APPROVE WITH MUST-FIXES, unanimously.** The amendment is not approved as written, and S3a must remain closed until the contract incorporates the changes below.

All five seats accept the restricted continuous-time clock reduction, the lagged frozen-coefficient schedule, and the limits on physical claims. The blockers concern execution details, preservation of T0, and tests that could otherwise pass while exercising the wrong calculation.

Support counts below distinguish agreement on an issue from agreement on its remedy. Some fixes that individual seats called non-blocking become blocking in this verdict.

### Ordered must-fix list

#### 1. Specify cadence and accepted-temperature sampling

**Support: 5/5 on cadence. Kimi, Grok and Mistral explicitly request the temperature sampling rule.**

For the initial S3a/S3b contract, require **resolve cadence `k = 1`**. Follow Grok's recommendation rather than leaving both cadence options available at opening.

The cost evidence permits this choice. At the frozen 400-point T0 scale, every-step resolution measured `1145.4 s`, within the `1800 s` budget reading. Cadence `k = 4` measured `302.6 s`, but its temperature-dependent accuracy is unestablished.

A later cadence extension must:

- Replace the morphology-only staleness bound with one that includes the direct `d lambda*/dT · dT/dt` contribution and temperature-accelerated morphology.
- Derive both observable-staleness and served-table-deviation windows in a newly committed freeze artifact.
- Amend the cache prohibition explicitly rather than silently serving a table evaluated at another temperature.

Do not reuse T0's bound `1.6366405708448113`, derived from morphology slope `0.54554685694827043`, for either temperature case. Common-`b` exact rescaling may be sanctioned separately. It does not apply to the changing-contrast fixture with `b_1 = 0.5`, `b_2 = 1`, whose contrast Qwen reports as `21.74` at `500 K` and `18.40` at `700 K`.

Define `T_q^n` as the **element-average accepted macro temperature at `t^n`**, sampled before assembly. It is neither a Newton trial value nor a corrector fluctuation. Retain the closed T0 order: resolve, successful macro step, then micro advance. Assembly callbacks must not mutate microstate.

#### 2. Put the production map inside alouette and specify its ABI query

**Support: 4/5 explicitly identify the execution-location gap. All five require separation from T0's threshold-map results.**

The temperature cases must construct the conductivity field inside alouette through the existing `PhaseFieldMap::compute` and `scalar_property`. Evaluate the phase laws there from the single accepted `T_q`.

Specify a new property-field query through ABI v2, including array shape, ownership, lifetime, collective behavior, and transfer of M6's band/fallback counts. Keep the thermal handle's existing `set_microstructure` semantics for S1. Do not broadly enable phase-field `solve/effective/flux` operations merely to obtain the mapped field.

This follows Grok's remedy and Mistral's preferred remedy. Kimi permits a SLOTH-side restatement backed by archived kernel equivalence. Mistral's supplied account also permits a core-linked comparison alternative. The council rejects that production alternative because M6 already owns the spectral gradient, `1e-10` floor, nearest-well fallback and midpoint tie. A second implementation adds avoidable failure modes.

Retain Kimi's independent-comparison requirement as a test:

- Use a nonuniform diffuse-interface field with wells at `±1`.
- Include values where a raw `[0,1]` interpretation differs from the lever rule.
- Plant a sub-floor band voxel and check M6's own count, nearest-well result and midpoint tie.
- Compare the actual field entering `ThermalCell`, not two helper functions.
- Retain the NaN-prefill output check.

Keep T0's SLOTH-side threshold path and `map=threshold` fingerprint unchanged. State why VoigtMixture is selected for this fixture. It is not universally best: Kimi reports HInterpolation versus Voigt factors of `13.99` versus `4.69` at `64^2`, and Voigt versus HInterpolation of `8.50` versus `7.78` at `128^2`. Reuss measured `0.705` at `64^2`.

#### 3. Freeze an explicit ABI v2 validity and preservation matrix

**Support: Kimi, Grok, Qwen and Mistral require this explicitly. Zai independently requires unchanged T0 regression paths. The selector remedy is disputed.**

Bump both the ABI integer and version string to `alouette-micro/2`. Specify required fields, neutral values and refusals per case:

| Case | Required behavior |
|---|---|
| T0 | Preserve the v1 advance path, threshold map and configured `n_sub`. Keep `Delta_tau = clock_scale * dt`. Do not apply `h_tau_max`. Continue refusing nonzero temperature. Define neutral values for all new temperature-only fields. |
| T-lambda | Require the declared law, interval and map on `spinodal_ch`. Temperature must not change the micro clock or substep schedule. Refuse nonzero `A`; do not require feedback-only cap fields. |
| T-feedback | Require the law, interval, map, finite `A >= 0`, positive `h_tau_max`, substep policy and explicit resource cap. `A = 0` remains valid. |
| Existing Lane F handles | Retain their isothermal behavior and refusals. Do not acquire temperature acceptance or the effective clock. |

Keep the scheme explicitly stabilized. If a scheme identifier is exposed, refuse ABM and unsupported identifiers.

Do not reinterpret `parameters[]` or `n_parameters`. The phase-field kind continues requiring `n_parameters == 0`; that reservation belongs to S4. Keep `exchange` refused.

**Selector dissent resolved in Grok's favor.** Reserve selector `0` for unset/invalid and refuse a zero-initialized v2 configuration. Give T0 an explicit nonzero identifier.

Mistral's migration concern is valid: existing zero-initializing callers need edits. But v1 callers cannot safely consume a changed v2 structure without migration anyway. Update those callers to select T0 explicitly, then prove numerical preservation. This preserves results without silently interpreting an incomplete configuration as T0.

Make S3a exit conditional on rerunning the S1/T0 regression gates, including the closed `11/11` family and byte-identical reproduction of archive FNV `0x4170ce4ef95557a7`. T0's archived energy sequence remains `15.2109514714` to `11.1669572011`.

#### 4. Make clock and law restrictions executable, transactional and independently tested

**Support: Grok, Qwen, Zai and Mistral explicitly demand refusal tests. Kimi supports the restrictions and requests stronger clock controls.**

Add a refusal matrix covering every documented restriction:

- Unsupported models, source-bearing configurations and ABM.
- Invalid `clock_scale`, nonfinite or negative `A`, invalid law parameters and phase conductivities.
- Invalid intervals, out-of-range temperatures, nonfinite or nonpositive `r` and effective increments, including underflow to zero.
- Invalid `h_tau_max`, resource-cap violations and overflow in effective-substep calculation.

Define interval validity as finite `0 < T_min < T_max`, with `T_ref` inside the interval. State how full-interval validation works for these particular laws.

Follow Qwen on refusal placement. Detect predictable step and resource failures transactionally in `set_macro_state`, before mutation, not for the first time inside terminal `advance`. Coordinate failures before subsequent collectives.

Add live per-point micro-clock readback. Validate actual solver `tau`, not only the manager's commanded accumulation. Compare it with an independently transcribed clock law integrated over the accepted history.

Strengthen `t.mobility_clock`:

- Test constant temperatures away from `T_ref`, preferably both endpoints.
- Check the T-lambda clock against T0 and T-feedback with `A = 0` against T0.
- Pin `h_tau_max` by refinement at maximum `r`, which is `exp(4/7)` at `700 K` for the synthetic law.
- Deliberately trigger the resource refusal. Qwen notes that ordinary fixture increments in `[0.00351, 0.01384]` will not exercise a reasonable cap.
- State that `S = 2` follows the effective numerical step. It is not another physical coefficient.

#### 5. Freeze a genuinely new temperature fixture

**Support: Kimi, Grok, Zai and Mistral request temperature-range eligibility checks. Qwen treats T0's margin as prior evidence, not a replacement for a new freeze.**

Do not reuse the old thermal window. Its boundaries are `700 K` and `800 K`, and its smooth initial condition `700 + 100x + 20 sin(pi x)` reaches `800 K`, outside `[500,700] K`.

The new freeze must contain:

- In-interval boundary values, a smooth compatible initial condition, and trajectory range checks.
- Map-specific RVE/size eligibility.
- Anisotropy measurements over the declared temperature range and evolving trajectory.
- Expected fallback counts and the temperature-dependent cost measurement.

Keep the anisotropy bound at `0.10`. T0's reported worst `4.232950e-2` is useful prior evidence, not a certificate under another map and changing contrast. Preserve disclosure that the existing diagonal screen is not a full-tensor anisotropy certificate.

Voigt results must not be compared as if they were continuations of T0's threshold-map conductivity record, `33.44696227577705` to `36.58917667310354`.

#### 6. Give the scale-separation screen an owner and make it control claim wording

**Support: 5/5 request an owned artifact. Four seats make this blocking; Kimi calls it a should-fix. The council makes it blocking.**

Commit a named screen artifact with the fixture before acceptance runs. Record:

- Physical RVE size and macro variation length.
- Volumetric heat capacity.
- RVE temperature variation, including corrector amplification.
- Induced relative variations of both phase conductivities and `r`.
- Pre-registered acceptance tolerances.

The numerical cell length `12.0` and macro slab length `1.0` do not establish physical scale separation by themselves.

A failed screen must mechanically produce the **mechanism-only prototype** label in results JSON and close-out text. S3b's deliverable sentence must cite this decision and remain conditional on measured attribution. It promises a selectable path and an assessment, not a guaranteed detectable morphology contribution.

Retain the exclusions: no micro heat source, no claimed joint energy/entropy closure, and no invented combined Lyapunov functional.

#### 7. Strengthen the nine gates around the actual served calculation

**Support: all five identify missing checks; their specific additions differ.**

Keep an explicit claim-to-gate matrix. The existing gate names alone do not establish coverage.

Require:

- **Frozen assembly behavior.** Changing the Newton unknown within a macro step must not change the served coefficient.
- **S3a end-to-end assembly.** The served tensor at accepted `(phi_q^n, T_q^n)` must match an independent law-plus-M6-plus-cell calculation.
- **Clock controls.** Moving temperature in T-lambda must leave `phi` identical to the matched T0-clock reference.
- **Meaningful convergence.** Use the same final time, smooth compatible initial data, and fixed micro substep when claiming macro order. Grok's reminder matters: T0's `0.48`-order result exposed different final times, not convergence.
- **Controlled feedback attribution.** Use prescribed-history replay legs and verify their served tables against the coupled calculation. Mistral correctly rejects a simple paired-run difference as controlled attribution, because the two runs develop different temperature histories.
- **Signal discipline.** Pre-register uncertainty and the criterion for a morphology claim. Follow Qwen's conditional-deliverable alternative rather than imposing a universal `5%` signal requirement. An honest weak-signal result is allowed; an unsupported positive claim is not.

Retain the one-rank invalid-temperature test with timeout and all collective-failure checks.

#### 8. Extend restart metadata for heterogeneous per-point clocks

**Support: Grok explicitly requires the schema change; Qwen independently requires persisted per-point `tau`. Kimi requests actual clock readback, and Mistral requests explicit mid-cadence coverage.**

Persist and validate:

- The complete new case/law/map/policy configuration.
- Each point's actual `tau`.
- The temperature and morphology version associated with a cached tensor.
- The scheduling state needed to identify that accepted bundle.

A missing new field is a mismatch, not an implicit T0 default.

Do not carry forward a shared `metas.front().micro_time`, `micro_time_ += clock_scale * dt`, or the S3b assertion `micro_time_final == steps * clock_scale * dt`. That equality remains T0-only.

Keep transactional rejection tests and cross-rank restart coverage. Under the opening `k = 1` policy, mid-cadence restart is not applicable to the new cases. It becomes mandatory if a later cadence extension is admitted.

#### 9. Specify tolerance sources and freeze them before acceptance

**Support: 5/5 support committed pre-registration. Grok identifies the substantive correction to the proposed universal cell-residual rule.**

Follow Grok: each tolerance must name its binding error term.

- Cell checks use the cell residual and relevant discretisation error.
- Macro balance uses the macro discretisation budget.
- Clock and attribution comparisons use their independently established numerical uncertainty.
- Analytic antiderivative and laminate anchors are independently hard-coded in the gates.

T0's macro balance measured `1.081e-1` against `1.5e-1`, despite a Newton floor of `1e-8`. A cell-residual-only prescription would therefore be wrong.

Replace "pre-registered in implementation" with "derived in committed fixture-freeze artifacts and gate scripts before acceptance runs." Do not weaken closed T0 tolerances, including conserved mean `<= 1e-12`, archive memcmp, or the dt-ratio band `[1.7, 2.3]`. Do not inherit the old RVE window `2.5852297633677024` after changing the map.

Finally, reconcile the status text. Remove the stale statement that integration cross-links remain outstanding. Record this review, the remaining conditions, and the gate/reporting obligations without adding duplicate links.

### Watch-first risk

**Temperature-stale served tables are the first operational risk.** Zai and Kimi identify the dangerous combination: the cadence machinery already exists, and a prominently recorded morphology-only bound could appear to justify using it under temperature dependence.

The next risk is the map. Grok and Qwen correctly warn that the same wrong lever rule can pass common-`b` scaling at both temperatures. That is why the production map must remain M6's calculation and the test must inspect the actual diffuse-interface field.

## Per-Councillor Details

### Kimi

**Verdict: approve with must-fixes.** Blocking list: resolve cadence versus caching, add the per-case ABI preservation matrix and clock readback, and compare diffuse-interface mapping against the real M6 kernel. Kimi uniquely supplies the detailed map-ranking evidence (HInterpolation 13.99 vs Voigt 4.69 at 64^2; Voigt 8.50 vs h 7.78 at 128^2; Reuss 0.705) and explains why all proposed pure-phase, common-scaling and sharp-laminate checks can miss the diffuse-interface error. Kimi also verifies the schedule against the delivered manager and identifies the old harness's out-of-interval temperatures (700/800 K). The council accepts these findings but chooses alouette-side production mapping rather than Kimi's permitted mirrored implementation.

### Grok

**Verdict: approve with must-fixes.** Blocking list: alouette-side mapping, explicit ABI preservation, tested clock refusals, cadence and sampling rules, a new temperature fixture, stronger gates, binding-term tolerances, per-point restart metadata, and conditional claims. Grok uniquely makes the tolerance contradiction concrete through the macro balance measurements (1.081e-1 vs the 1e-8 Newton floor — the Q1 flux term binds, not the cell residual) and spells out the shared-clock restart failure (micro_time_ += clock_scale*dt must not survive). Grok also identifies the untested frozen-Newton-coefficient behavior and the stale "integration edits remain outstanding" cross-link status. The council follows Grok on selector zero refusal, initial `k = 1`, production mapping, and tolerance sources.

### Qwen

**Verdict: approve with must-fixes.** Blocking list: choose the map execution location and ABI query, preserve T0 explicitly, define cadence, place refusals transactionally, own the scale screen, repair clock and served-table tests, condition the S3b signal claim, and strengthen freeze wording. Qwen's distinctive contribution is refusal placement: predictable cap failures belong in transactional `set_macro_state`, not terminal `advance` (the handle-terminal rule at alouette_micro.h:340-349). Qwen also notes that the ordinary increment range `[0.00351, 0.01384]` will not exercise the resource limit (the fission-gas frozen-path lesson) and requires reading persisted per-point `tau`. Qwen computed the changing-contrast fixture (21.74 at 500 K to 18.40 at 700 K) and the common-b rescaling's inapplicability to it. The council adopts both points and Qwen's conditional-deliverable option.

### Zai

**Verdict: approve with must-fixes.** Blocking list: own the scale-separation screen, prohibit reuse of the morphology-only cadence bound, independently verify the clock law and refusals, and distinguish Voigt results from T0's threshold results. Zai identifies cadence as the most likely first mistaken optimization ("the machinery to commit the error exists today"). Zai also highlights the screen's sensitivity: the conductivity sensitivity is ~1e-3/K while the clock sensitivity is A/T^2 = 6.7e-3/K, so the clock can dominate the screen. The council adopts Zai's warning against treating unchanged T0 gates as evidence for temperature-dependent staleness, and Zai's requirement that r(T) be pinned against an independently transcribed closed form in t.mobility_clock.

### Mistral

**Verdict: approve with must-fixes.** Blocking list: specify the map execution location and ABI query, exercise every refusal, rerun T0/S1 with defined case semantics, gate the scale screen, and freeze temperature-range eligibility plus cadence. Mistral uniquely emphasizes that paired coupled runs are not controlled feedback experiments because their temperature histories diverge (different lambda*(t) → different T(t)); the replay legs must be bit-identical to the served tables, and the honest outcome may be "weak signal", which the amendment licenses. Mistral prefers selector `0 = T0` for migration convenience; the council rejects that default while preserving the concern through explicit caller migration and unchanged numerical regression requirements.

## Summary

**Unanimous conditional approval.** No seat approves the amendment as written.

The decisive changes are explicit cadence, one production M6 implementation, preserved T0 behavior, transactional refusals, actual per-point clocks, and committed fixture/error budgets.

The known selector dissent is resolved in Grok's favor. The map implementation choice also follows Grok, while retaining Kimi's independent kernel-comparison requirement.

Physical scale separation, detectable morphology feedback, and temperature-aware cadence accuracy remain empirical questions. They must produce measured decisions in the freeze and results artifacts, not assumptions in the contract.
