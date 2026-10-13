# M3 conformance audit: grand-potential against an external specification

**Scope:** the M3 grand-potential implementation, checked against an independent integration
specification (inspection → plan → model spec → state representation → thermodynamics → FFT
reuse → integrator → config/output/restart → diagnostics → tests → execution paths →
completion).

**Verdict: partially conformant.** The thermodynamic core is correct and verified at exact
values; the model is selectable and runs end-to-end; composition conservation is now resolved
(finding O1: exact to machine precision for well-resolved states, with the state-dependent
degradation mechanism identified and measured); the variable-mobility path is implemented and
gated (finding O2, below); output/restart is resolved (O4). What remains open is test coverage
(O3) and the residual diagnostics (O5).

**Baseline at the time of the audit:** 53/53 ctest (~300 s), zero build warnings, Doxygen
clean, codegen baseline byte-identical for all 10 declarations, physics baseline
`F = 6.27723884696` unchanged.

---

## 1. Conformant

### 1.1 Inspection and baseline (spec §1)
Done before any code, and recorded rather than recalled: `AGENTS.md` (environment facts,
build/test commands, measured gotchas), `docs/AUDIT_FFT_AND_PHYSICS.md` (physics, FFT roles,
reproduced baseline), `docs/DEVELOPMENT_PLAN.md` (the contract), `docs/HEFFTE_LIMITATION.md`
(the rank ceiling). We built and ran the unmodified baseline and recorded its numbers
(`F = 6.27723884696` at np = 1, 2, 4).

The specification's questions are all answered in `docs/DESIGN_M3_GRAND_POTENTIAL.md` §4:
which quantities live in real vs Fourier space (real: the fields; Fourier: only the
integrator's scratch), which are authoritative (φ and μ are fields; `c` is derived),
whether RHS callbacks see stage or timestep states (timestep state, once per step), how
implicit operators are represented (spectral multipliers, `linear_symbol`), how scratch is
managed (integrator-owned, reused), and how conservation is enforced and tested (`∇·(M∇μ)`
is a divergence; see finding O1, which is *not* yet tested to a tolerance).

### 1.2 Reuse of the existing architecture (spec §2, §6, §7, §11)
One additive virtual on `Model` (`derived_field`, defaulted to `false`) and a generated
registry. No new FFT solver, no change to the integrator, no new field container, no duplicate
spectral operator, no new indexing logic. The equations map onto the existing hooks:

| spec term | existing hook |
|---|---|
| `L_phi kappa lap(phi)` | `linear_symbol[phi] = -L kappa k^2` (spectral, implicit) |
| `div(M grad mu)` | `linear_symbol[mu] = -(M/chi) k^2` |
| `-L[W g' + h'(omega_a - omega_b)]` | `explicit_rhs[phi]` |
| `-c_phi dphi/dt` | `explicit_rhs[mu]` |
| `F` | `bulk_density` + `gradient_coeff` (κ=0 for μ), assembled spectrally |

**The μ operator was derived, not inherited.** The specification warns against assuming a
Cahn-Hilliard denominator is appropriate for grand-potential transport; it is not, and the
code writes `-(M/χ)k²` explicitly rather than reusing `-Mκk⁴`.

### 1.3 Model specification (spec §3)
The implemented equations are the specification's, term for term. The two parameterizations
are the same up to a shift of the μ origin, which is easy to mistake for a discrepancy:

```
spec:  omega_p(mu) = A_p - c_p_eq (mu - mu_eq) - 0.5 chi_p (mu - mu_eq)^2
       c_p(mu)    = c_p_eq + chi_p (mu - mu_eq)

here:  f_p(c) = (c - ca)^2 / (2 chi) + K_p        (parabolic, declared in JSON)
       =>  c_p(mu) = ca + chi mu,  omega_p(mu) = K_p - ca mu - chi mu^2 / 2
```

Substituting `c_p_eq = ca + chi mu_eq` into the specification's form reproduces this one
with `A_p = K_p - chi mu_eq^2/2 - ca mu_eq`. So `mu_eq` is folded into the parameters rather
than named. The consequence: the coexistence condition the specification writes as
`A_alpha = A_beta` appears here as `omega_alpha(mu*) = omega_beta(mu*)` for a `mu*`
determined by the parameters, `1/2` for the shipped declaration and not zero, because the
offsets differ. That is deliberate: `mu* = 0` is the degenerate equal-offset case and would
not exercise the offset handling.

Interpolation `h(phi) = phi^3(10 - 15phi + 6phi^2)` is declared in the JSON and differentiated
symbolically, so `h'` cannot drift from `h`. Units: **non-dimensional by convention**
(approved decision; real units are a prerequisite for the application layer).

### 1.4 Thermodynamics through the existing interface (spec §5)
`bulk_density`, `gradient_coeff`, `linear_symbol`, `nonlinear_symbol`, `explicit_rhs`,
`stabilization`, `conserves_mass`: all existing virtuals. `chi_p > 0` is enforced implicitly
by the requirement that `1/f''` be a positive constant. No silent clipping and no global
correction anywhere. The inversion is closed form, and the codegen refuses to emit when
`f'(c) = mu` has no single closed form, rather than burying a Newton solve in the inner loop.

### 1.5 Verification tests that exist (spec §10)
**Test I (existing-model regression): PASS.** 52/52, physics baseline unchanged.

**Test A (thermodynamics): partial.** `tests/test_m3_grand_potential.cxx` checks, at values
derived independently in sympy and not read off a run: both components of the RHS vanish at
the common-tangent equilibrium `(phi, mu) = (1/2, 1/2)`; `c = 3/4`; `bulk = 11/40`; the μ
symbol is `-2k^2`; and **off equilibrium** `-9/16` and `-81/64`, because a test that only
checks zeros passes for a model that always returns zero. Missing from test A: a direct
check that `c_p(mu) = -d omega_p/dmu`, and the susceptibility.

### 1.6 Diagnostics (spec §9), partial
Helmholtz `F` is reconstructed by the framework's spectral Lyapunov and **decreases
monotonically** in the run above (11.8463462 → 11.8435484). Ω is not gated on, and the code
says why: it is the functional of an *open* system (Zhang, Warren & Voorhees, *PRE* 111,
L022104 (2025)).

---

## 2. Open findings

### O1: Composition conservation. **RESOLVED: exact by construction (Option A).**

**Superseded by the move to Option A.** The table below was measured with Option B
(evolve phi and mu); Option A has since been implemented, and it conserves composition to
**machine precision regardless of the initial condition**: the noisy case that gave 5.75e-5
under Option B now gives 4.45e-16. The mechanism: Option A's equation has no `dphi/dt`
term, and `dc/dt = (M/chi) lap c - (M/chi) lap c_eq(phi)` is two constant-coefficient
Laplacians, so the k = 0 mode is untouched by construction. The Option B measurement is kept
below because it is what motivated the change.

Resolved by `tests/test_m3_transport.cxx` (`m3.transport_conservation`), which replaces the
confounded measurement with two controlled configurations plus the audit's own.

| configuration | relative mass drift | what it isolates |
|---|---|---|
| single phase, `phi = 0` uniform (so `h'(0) = 0`, coupling identically off) | **4.9e-15** | the transport alone |
| coupled, `phi = 1/2` uniform, smooth mode | **0.0** and 1.5e-16 at two `dt` | the transport + the coupling |
| coupled, **the audit's noise IC** | **5.75e-5** | the same, with high-frequency content |

**The transport is exactly conservative.** `dc/dt = div(M grad mu)` is a divergence, the
k = 0 mode is never touched, and the measured drift is machine precision. There is no bug.

**The coupling cancels exactly for smooth states** (drift 0.0), and the audit's 6.4e-7
appears only with a white-noise initial condition. The mechanism is a **dealiasing
asymmetry**: the φ update's *implicit* part is applied to every mode by the spectral linear
symbol, while the *explicit* sources (including the `dφ/dt` fed into the μ equation) are
2/3-dealiased. The cancellation `Δc = c_φ Δφ + χ Δμ` therefore requires the two rates to
agree, and they agree exactly only for states whose energy sits below the cutoff.

**What this means, stated as a limitation rather than a pass:** composition is conserved to
machine precision for well-resolved states and degrades with energy near the 2/3 cutoff,
reaching ~6e-5 relative for white noise on a 32² grid. A white-noise IC is an extreme case,
but it is not a *safe* one to ignore: a physical run that develops sharp interfaces has
high-k content too. The honest position is that the tolerance depends on the state, and the
state-dependent number is now measured rather than assumed.

**Consequential for the Option A/B choice (O7).** Option A (evolve φ and c) conserves
composition *by construction*, independent of dealiasing. If a future configuration needs a
guaranteed mass budget rather than a state-dependent one, Option A is the answer and this
measurement is the argument for it.

We also verified the decay rate: `rate(dt) -> D k^2` with an error ratio of 0.547 when
`dt` halves, i.e. first order as expected. Gating on an absolute closeness to the analytic
rate would have failed a correct first-order scheme; the gate is on the convergence ratio.

### O9: The generated `c_eq(phi)` was missing a parenthesis. **FIXED.**

Found by test F, and it caused three symptoms at once:

* `c_eq = h_a*ca + h_b*cb` was emitted as `A*ca + 1 + (-B)*cb` instead of
  `A*ca + (1-B)*cb`, because the substituted `h_b` (a SUM) was not parenthesised. That is a
  `+0.2` error in `c_eq`, i.e. `mu` recovered 0.4 away from its true value.
* the interface test: `mu` drifted by 0.407 and an equilibrium interface collapsed;
* the transport test's coupled case: `explicit_rhs[phi]` had a constant `+2.25` offset, so
  the phase driving force was wrong and `phi` did not move at all.

After the fix: `mu` deviation 7.7e-8 (was 0.407), `sigma` holds at 0.33334 (analytic
1/3), `c` no longer redistributes, and `phi` moves as it should. The residual 7.7e-8 is a
discretisation artefact of the test's initial condition, not a structural failure: it does
not grow and it shrinks as the profile settles.

**Lesson worth keeping:** the parenthesisation bug was invisible to every test that used a
UNIFORM state, because there `c_eq` is constant and a constant offset in `c_eq` shifts `mu`
uniformly, which is still a uniform `mu`. Only a NON-uniform configuration exposed it. That
is the argument for test F in one sentence.

### O2: Variable mobility. **RESOLVED: implemented, gated, and reported.**

The transport is emitted on TWO paths, chosen by the declaration itself:

  * a number, or a declared parameter NAME, keeps the M3b emission byte for byte:
    `L_c = -Dref k^2`, `n_c = M mu - Dref c`, `P_c = -k^2`, exact for any constant `M`;
  * an expression that MENTIONS the order parameter selects the POINTWISE path:
    `P_c = 1`, `needs_gradients()` true, and

    ```
    n_c = M(phi) lap mu + grad M . grad mu - Dref lap c
    ```

    with the chain-rule partials of `mu(phi, c)` supplying `lap mu` and `grad mu`
    from the framework's spectral derivatives. The correction `grad M . grad mu`
    CANNOT ride in the old density: `P_c = -k^2` is applied to the WHOLE density, so
    it would compute `lap(grad M . grad mu)`.

The design is `docs/DESIGN_M3_VARIABLE_MOBILITY.md`, including why the two paths are
NOT unified: they agree exactly in the continuum but only to the DISCRETISATION level on
the grid (`mu(phi, c)` is not band-limited), so unifying would move every pinned M3
number and force re-deriving closed results. The gate is `m3.varmob`
(`tests/test_m3_varmob.cxx`); the specification's test D is its core: the kernel's
`n_c` against an INDEPENDENTLY TRANSCRIBED `div(M(phi) grad mu) - Dref lap c`, on a
non-uniform `(phi, c)` state with the fixture's unequal susceptibilities, to roundoff
(measured 1.1e-16 on a scale of 0.13).

Three things the gate pins, and each is worth recording:

  * the chi-partials in the chain rule are the exact shape of the constant-chi bug this
    suite already paid for. Dropping them changes the answer by 1.0e-1 here, against a
    tolerance of 1.3e-13;
  * CONSERVATION IS NOT BY CONSTRUCTION on the variable path. `P_c(0) = 1`, so the
    k = 0 mode moves by exactly the MEAN of the density, and that mean is the aliasing
    of the chain-rule assembly: 4.2e-6 on the deliberately near-cut test state (~3e-5
    of the density scale), against 2.4e-2 for the wrong (constant-M) operator. The
    one-step identity `mean(c)^1 - mean(c)^0 = dt * mean(n_c)` holds to the roundoff of
    the mean, and it is what caught a wrong hand-transcribed `lap c` (3.7e-6) that the
    pointwise comparison could not see -- both sides consumed the same derivative input;
  * the declaration used to be DECORATIVE. `main()` read `gp.get("mobility", ...)` from
    the DERIVED dict, which does not carry the key, so it always fell through to
    `params["M"]`. The variable path reads it from the spec; the fixture
    `free_energies/gp_varmob.json` declares `M * (1 - 0.5 h(phi))`.

Historical note, kept because it is the lesson: this is the treatment M3b was *wrongly*
scoped to need. M3b needed nothing (`docs/DESIGN_M3_GRAND_POTENTIAL.md` §7), because the
constant-`M` operator is exact through the diagonal symbol; SP-03 is where the structural
limit actually bites, and it is the same extension `ThermalPhaseField` already exercises.

### O3: The specification's tests. **C, D and E exist; the rest is tracked in §7.**
**C and E are now implemented** (`m3.transport_conservation`): single-phase diffusion with
`D = M/chi` and first-order rate convergence (ratio 0.547), and coupled closed-system
conservation. **D is now implemented** (`m3.varmob`, see O2): the variable-mobility operator
against an independently transcribed closed form. The remaining specification surface is the
one §7 lists (CO-01/CO-03, TI-04's spatial half, the §12 CI tiers), with every unimplemented
item recorded `untested` with its reason in `build/m3_results.json`.

### O4: Derived fields in output; restart. **RESOLVED.**

Restart IS now tested for this model (`m3.io_pa`, spec IO-01/02): np=1 restart is
bit-for-bit identical to the uninterrupted run, a checkpoint written on 1 rank
reads back on 2, the derived `mu` reconstructs identically after the reload, and
a checkpoint from a different model is refused.

The CLI now reports the derived `mu`. It previously hardcoded `"c"` and printed NOTHING for
every grand-potential model. That is the one quantity such a run most needs to see, and it
was silently absent. It also guards its diagnostics by rank; at np=2 every line used to print
twice.

**D2 is now done.** `OutputSeries::add_derived(name, model, u)` writes a computed field
into the SAME frames, and the CLI registers `mu` for any model that provides it. Verified
with the real `vtkXMLPDataReader`: `mu` comes back from both the `.vti` and the `.pvti`
mosaic alongside `u0`/`u1`.

The series **owns the buffer and refills it inside `write()`**. Registering a
caller-owned buffer would work until someone forgot to refill it, and a
**stale array is indistinguishable from a physical one** in ParaView. `io.derived_field`
pins the freshness: frame 1's `mu` is checked against frame 1's state (and against an
independent constitutive inversion, to roundoff), and the test reports that a stale
frame-0 buffer would differ from the truth by 5.6e-2, so the check has teeth.

We also extended `scripts/verify_vti.sh`: it checked only `GetScalars()`, so it would have
**passed a frame that silently dropped the other arrays**, which is exactly what a
multi-array frame is for. It now requires every declared `DataArray` to come back from the
real reader.
`derived_field("c")` now feeds a CLI diagnostic, but `OutputSeries` writes fields only, so a
grand-potential run's ParaView output has φ and μ and no composition. Restart stores φ and μ
and reconstructs `c` correctly by construction, but that is an argument, not a test.

### O5: Diagnostics are incomplete. **Open.**
Present: `c` mean, `F`. Missing from spec §9: max constitutive residual `|c - c(phi,mu)|`,
min/max of φ, c, μ, minimum susceptibility and mobility, non-finite detection, and a
*scaled* mass-drift measure.

### O6: The conserved/non-conserved classification is INERT. **Documentation fix.**
`n_nonconserved`, `n_conserved` and `conserves_mass` are consumed only by the CLI's printed
label and by tests, but **the integrator never reads them**, because a model writes both
symbols explicitly. So declaring μ "non-conserved" has no functional consequence at all.
`DESIGN_M3_GRAND_POTENTIAL.md` §5.4 says the classification "only selects the L/P shape",
which understates it. The design note should say the classification is *descriptive*.

### O7: Deviations from the specification's assumptions. **Documentation only.**
- **State representation: Option B was chosen** (evolve φ and μ), where the specification
  prefers Option A (evolve φ and c) "when the framework already has suitable conserved-field
  infrastructure and thermodynamic inversion is well posed". Both conditions arguably hold
  here. Option B was chosen because the matched-susceptibility restriction makes the μ
  operator **constant-coefficient and exactly diagonal**, whereas Option A puts a
  composition-dependent inversion and the transport in the way of that property. This is a
  defensible choice but it is a **deviation from the stated preference** and the specification
  asks for the choice to be documented. It is, but it should also be revisited if O1 proves
  to be a real conservation defect, since Option A conserves `c` by construction.
- **The framework is c2c, not r2c.** The specification assumes r2c/Hermitian storage; there
  is no half spectrum and no Nyquist column here. Not a defect, but the spec's §6 checklist
  does not map one-to-one.
- **The specification says "do not store phi, c and mu as three independently updated state
  variables."** Only φ and μ are stored; `c` is derived, and the constitutive relation
  `c = c(phi,mu)` holds by construction at every evaluation. Conformant.
- `--check` mode exists so declarations can be validated without emitting.

### O8: Not verifiable here. **Unclaimed.**
No GPU (M7 unclaimed, no device path exercised). No multi-node or ≥1024-rank run. No
experimental data and no BISON coupling. The model uses the same host execution path as the
existing models and adds no host/device transfer, but that is a statement about the code, not
a GPU test.

---

## 3. What this audit changed

1. **The model was not selectable.** `make_model` in `src/cli/main.cxx` was a hand-written
   if-chain, and five of nine declarations were unreachable, including both cross-validation
   benchmarks. Pre-existing, not introduced by M3; M3 added a sixth. Fixed
   as a class: `tools/codegen_registry.py` generates the registry from the declarations, and
   the "unknown model name" message now lists what is available. All 10 now run.
2. **`c` is now reported.** The CLI prints the mean of a model's `derived_field("c")` when it
   provides one. Without it there was no way to see composition at all, which is how O1
   stayed invisible.
3. Reintroduced and re-fixed a `-Wcomment` (`free_energies/*.json` inside a generated
   comment).

---

## 4. The thermal dt scan: CLOSED

An external review chased this to a close over three rounds, and the account is
worth keeping because two of the three errors were mine and the third was a
sign.

**What was claimed.** That the measured growth exceeded the scheme's amplification
`R(dt)`, by 2.5e-4 at `dt = 1e-3` rising to 1.8e-2 at `dt = 6.4e-2`, with the
conclusion "the loop sets no dt limit" withheld.

**What it actually was.**

1. **A functional mismatch in my own table.** `measured` is a PER-STEP rate,
   `(final/initial)^(1/N)`. `|R^N v0|` is a TOTAL. I compared the two directly.
   `measured^N` equals `|R^N v0|` to ~1e-9 at every `dt`, the scheme *is* `R`.
   The review's candidate "the observable" was the answer.
2. **A sign error in `A11`.** `n_phi = -L_phi[...]`, so
   `dn_phi/dphi|_H = -L_phi (S_L/T_m) h' dT/dphi|_H = -0.6 * (-0.6) = +0.36`.
   I wrote it as `-0.36`, giving `A11 = -0.38` where it is `+0.34`. The continuum
   eigenvalues are `-0.0245` and `-1.6355`, **stable, but marginally**, so the
   sign error flipped the rate and very nearly the stability.
3. **A wrong criterion, corrected by the review.** The first version called the
   base state unstable because `max|lambda| > 1`; the criterion is `Re(lambda) >
   0`. (The `A11` error above meant the review's own corrected value was also
   off; both are now fixed and agree with the trajectory.)

**The instrument that closed it**: dump the complex `(phi_hat, H_hat)` amplitudes
every step and overlay `R^n v0`. Step 1 matches to 5e-9, and the agreement holds
to `n = 25`:

```text
n=1   run phi=+1.0054382549e+00  R^n phi=+1.0054382598e+00
n=25  run phi=+1.0988222138e+00  R^n phi=+1.0988222202e+00
```

**The operator is EXONERATED.** The like-for-like comparison is the trajectory
against the exact exponential over the same final time:

| dt | \|R^N v0\| | \|expm(JT) v0\| | ratio |
|---|---|---|---|
| 1e-3 | 1.09681707 | 1.09668161 | **1.000124** |
| 4e-3 | 1.09722210 | 1.09668161 | 1.000493 |
| 1.6e-2 | 1.09882222 | 1.09668161 | 1.001952 |
| 6.4e-2 | 1.10192017 | 1.09668161 | 1.004777 |

**The design number**: the scheme departs from its own continuum by **0.012% at
`dt = 1e-3`**, rising to **0.48% at `dt = 6.4e-2`**. The explicit `phi <-> T`
coupling's error, and the `dt` the model should be run at, are now both
quantified.

**THESE RATIOS ARE `T_f`-SPECIFIC.** The near-neutral eigenvalue is
`lambda_1 = -0.02445671`, a relaxation time of ~41 in these units, so over
`T_f = 0.4` that mode has barely decayed and is still in its transient. The
comparison is like-for-like at each `dt`, which is what the `dt` trend needs, but
the *quoted* number belongs to this `T_f`. Running the same scan at `10 T_f` will
give a different ratio, not because the scheme changed but because the functional
did.

**The claim the numbers now support**, replacing the prohibited "no dt limit":

> AT THE SCAN STATE (`W = 0`, `T_0 = T_m`, `phi_0 = 1/2`, `alpha` matched,
> `k = 1`), the explicit `phi <-> T` coupling contributes <= 0.5% amplitude error
> per `T_f`, measured against the scheme's own continuum.

Not "no limit". A bounded error, at a stated `T_f`, against a derived reference.
**Scoped to the scan state deliberately**: a Stefan interface has a larger driving
force and different local eigenvalues, so this is not a model-wide bound and must
not be quoted as one.

**The fifth pre-registered Stefan diagnostic: the Stefan condition as an integral
energy audit.** The four design decisions above are stated in advance; this is the
fifth, and it is the most discriminating one available because it is INTEGRAL and
therefore bypasses the interface-band question entirely.

At each output time, compute

- (a) the latent term `S_L d mean(h(phi))/dt` (its SIGN follows the H
  convention: `H = c_p T - S_L h`, so the term enters with the sign shown here
  only in the corrected model -- see docs/DESIGN_THERMAL_LATENT_SIGN.md), and
- (b) the conductive flux `int alpha(phi) d_n T ds` across the band boundary,

and check `(a) - (b)` against `v_interface * latent heat` as the similarity
solution predicts. Every quantity is a callable the model already exposes
(`temperature`, `conductivity`, `interpolation`), so it is cheap.

It partitions the failure modes, which is why it is worth pre-registering:

- **sqrt(t) prefactor wrong but the energy audit closes** -> the error is in the
  interface physics (mobility `L_phi`, arithmetic-mean conductivity);
- **the energy audit fails too** -> the error is in the `H <-> T` machinery itself.

That is exactly the partition between the two open caveats, decided by data rather
than by guessing which to attack first.

**The linearisation now has a regression gate.** The `A11` sign error moved an
eigenvalue from `-0.38` to `+0.34`: a stability flip, not a drift. That makes the
linearisation load-bearing for every stability conclusion drawn from it, and it
had no gate; three review rounds were spent finding it. `thermal.phase_field`
now asserts the independently computed `Re lambda_max`, `trace(J)` and `det(J)`,
plus the `trace = sum` / `det = product` invariants, against hard-coded documented
values. It also asserts that the margin is thin (`|Re lambda| < 0.05`), so the
next person to touch `A11` is told why it matters.

The review's prediction held on both counts: the departure would move *down* from
the earlier spectral-radius figure, and the flat-in-`dt` structure of the table
would identify the answer as a different functional rather than as scheme != R.

**Also eliminated along the way**: k=0 contamination (the perturbation has zero
mean in both fields by construction, and `h''(1/2) = 0` keeps `mean(T)` on `T_m`);
finite amplitude (halving `eps` leaves the growth identical to 1e-8, so it is not
the quadratic term); and the conjugate-pair phase concern (a real linear operator
in Fourier space has `uhat_{-k} = conj(uhat_k)` exactly, and the amplitude test
shows nothing couples them).

---

## 5. Stefan validation: case 1, pre-registered

The problem formulation was handed over as a spec and reviewed before execution.
**Three corrections were made to the comparison target**, all verified, and they
are recorded here rather than left in a conversation because the next reader would
otherwise re-derive them.

### 5.1 The target, derived

One phase, interface at `x = s(t)`, growing into an **undercooled** phase which is
held at `T_m` and is flat. Nothing diffuses in the growing phase, so **its
diffusivity never enters the target**. All conduction is in the undercooled phase
with `alpha_l`. (The other one-phase convention, cold solid, liquid at `T_m`,
puts the profile in the solid and `alpha_s` is then the right symbol. Mixing the
two is the first error the reference script exists to prevent.)

```text
eta = x / (2 sqrt(alpha_l t)),   s(t) = 2 lam sqrt(alpha_l t)

T(x,t) = T_0 + (T_m - T_0) erfc(eta) / erfc(lam)
```

The `1/erfc(lam)` is not optional: it is what makes `T(s(t),t) = T_m`. Without it
the interface boundary condition of the target is violated by construction and
every downstream error absorbs a spurious driving offset: `erfc(0.43275) =
0.5405`, i.e. 46% at `St = 0.5`.

From `rho L ds/dt = -k_l dT/dx|_s`, with `k_l = rho c_p alpha_l`, `S_L = L/c_p`:

```text
sqrt(pi) lam erfc(lam) exp(lam^2) = St
```

**The LHS is bounded by 1 from below**, since `lam exp(lam^2) erfc(lam) -> 1/sqrt(pi)`
as `lam -> infinity`. The equation has a solution **iff `St < 1`**, and that is
the **hypercooling limit**, not a numerical preference: `St = 1` means
`c_p dT = S_L`, the undercooling exactly equals the latent heat. Beyond it the melt
is hypercooled, planar diffusive growth does not exist, and recalescence takes over.
An inverted or `erf`-based form is unbounded, admits a root at any `St`, and would
have returned a prefactor for a solution that does not exist.

**For the two-phase case (1b/2):** `erf` does appear in the two-phase Neumann
solution, on the *growing-phase* side, with `erfc` on the undercooled side. The
split is **per side**, not a global `erfc`. Do not carry this single-sided form over.

### 5.2 The reference, computed

`scripts/stefan_reference.py` is independent, calls nothing in the model, and
self-checks the Stefan condition from both sides independently. Output at the
operating point, hard-coded into the test with the same provenance discipline as
the eigenvalue constants (commit `0474b77`):

```text
St                                = 0.5
lambda                            = 0.4327515994
dlambda/dSt                       = 1.3838041149
lambda^-1 dlambda/dSt             = 3.1976868875   <- calibration sensitivity
erfc(lambda)                      = 0.5405356530
Stefan-condition relative gap     = 4.553e-16      <- the self-check
```

**The sensitivity is the number that sets `St`.** A 1% error in `St` (i.e. in
`S_L` or `dT`) is a **3.2%** error in `lambda`, and hence in the prefactor. The
table makes the divergence explicit, which is why `St = 0.5` rather than "close
to 1":

```text
St = 0.25 -> lambda = 0.1689990425
St = 0.50 -> lambda = 0.4327515994
St = 0.75 -> lambda = 0.9718502826
St = 0.95 -> lambda = 2.9372780101
St = 1.00 -> REFUSED (hypercooling)
```

### 5.3 Calibration note

- **`St = 0.5`**, `lambda = 0.4327515994`. Chosen so the interface is
  heat-flow-limited and the sensitivity is modest.
- **Latent-heat integral identity: verified, no rescaling needed.** `H = c_p T +
  S_L h(phi)` releases latent heat `∝ h'(phi)`, and across an interface sweeping
  `phi: 0 -> 1` monotonically the total is `S_L [h(1) - h(0)] = S_L` since
  `h(1) = 1`, `h(0) = 0`. `h'_max = 1.5` is a red herring for the *integral*. It
  shapes the release *profile*, which is what makes the release interfacial. The
  identity is asserted in the test setup, not assumed; if regularization ever
  clips `phi` short of the equilibria, the clipped integral is the effective
  latent heat and `S_L` must be corrected by the ratio.
- **Band `phi in [0.1, 0.9]`**, pre-registered, with the band width reported in
  cells alongside. `h'_max = 1.5` means the release profile is narrower than the
  band suggests.
- **`L_phi`: derived before measuring, D4 as confirmation not discovery.** The
  scan-state relaxation eigenvalue (`-0.02445671`, a relaxation time of ~41) does
  NOT transfer. A Stefan interface has a larger driving force. The criterion is
  the local relaxation rate at the *initial* Stefan state, from the same
  linearisation the eigenvalue gate protects.

### 5.4 Pre-registered diagnostics

Unchanged from the formulation, and untouched by the three corrections. That is
the check that the corrections were in the target rather than in the run's design.

| # | diagnostic | rule |
|---|---|---|
| D1 | RMS T-error inside `phi in [0.1,0.9]` vs outside, vs time | inside-band offset quantifies the arithmetic-mean conductivity; outside-band error must converge with resolution |
| D2 | max thermal penetration vs domain half-width | **half-width >= 5 * max over t_f of [2 sqrt(alpha t_f) + 2 lambda sqrt(alpha_l t_f)]**; state the margin. If violated the target is not a semi-infinite Stefan solution and **the run is invalid by pre-registration** |
| D3 | `s(t)` vs `2 lambda sqrt(alpha_l t)`: prefactor and exponent | exponent = 0.5 within measured error; prefactor is the headline result |
| D4 | early-run interface tracking: does `s(t)` follow the thermal front from small t | lag implies mis-scaled `L_phi`; **stop and recalibrate before interpreting anything else** |
| D5 | **integral Stefan energy audit** | see 5.5 |

**D2's resolution companion**, recorded with it so it is not chosen after the fact:
>= 8 cells per interface width, and enough cells across the thermal profile near
the interface; **record both ratios** in the report.

**D5 in full.** At each output time compute (a) the latent term
`S_L d mean(h(phi))/dt` (its SIGN follows the H convention; see
docs/DESIGN_THERMAL_LATENT_SIGN.md) and (b) the conductive flux
`int alpha(phi) d_n T ds`
across the band boundary, and check their sum against `v_interface * latent heat`
from the similarity solution. Every quantity is a callable the model already
exposes (`temperature`, `conductivity`, `interpolation`), so it is cheap. It is
**integral**, so it bypasses the interface-band question entirely.

### 5.5 Failure partition, decided now rather than post hoc

- **D3 prefactor off AND D5 closes** -> interface physics: quantify against the
  arithmetic-mean/orientation caveat. The perpendicular/parallel pair (case 2) is
  the follow-up that decomposes it.
- **D5 fails** -> machinery bug. The run measured a bug, which is exactly what the
  sequencing discipline exists to prevent. File it, fix it, re-run. **Do not
  interpret D1-D4 until D5 closes.**
- **D3 and D5 both close** -> the model passes its first physical validation;
  record the prefactor error with its resolution scaling and close the Stefan item.

### 5.6 Exclusions and sequencing gate

**Excluded, deliberately.** Recorded so they are not quietly added later:

- dendritic growth, solutal cases, and two-phase Stefan (case 1b/2 territory);
  **one-phase first**;
- **retuning `W` or `kappa` to improve the match.** They are pre-registered
  parameters. If the comparison fails the diagnosis route is the partition above,
  **never parameter fiddling**.

**Sequencing gate.** Case 1 (1D, one-phase) **must close D5 before case 2**
(two-interface parallel cell, the orientation-dependence measurement) is attempted.
If case 1 surfaces a machinery bug, case 2 would be measuring the bug. That is the
same principle as holding the whole Stefan run until the dt scan closed, one level down.

### 5.7 Results and findings

Executed: `tests/test_stefan.cxx` (ctest `stefan.validation`, 13/13), with
`tests/test_stefan_probe.cxx` as the stability diagnostic that isolated the
headline finding. All variants were run concurrently.

#### What CLOSED (gated)

| gate | result |
|---|---|
| lambda by two independent routes (Stefan condition; integral energy balance) | agree to 7.8e-11 |
| the mobility relation `v = 3 eps L_phi (S_L/T_m) dT` (CASE 1, controlled) | 0.090136 vs 0.090588, rel 4.98e-3 |
| D2 domain margin (two-interface form) | 6.32x, minimum 5 |
| **D5 machinery**: `d/dt int_V H = [alpha dT/dx]` in the quasi-steady window, peak-normalised | **3.95e-5** (limit 5e-2) |
| D5 bookkeeping: `int_V H` vs the same integral from the target's own fields | rel 8.39e-2, RECORDED (was 5.03e-4 pre-fix: an accidental cancellation, see the resolution below) |
| C3 dt convergence (residual does not grow at dt/2; s at t=8) | 5.4e-3 |
| fields bounded over the full window (stability) | ok |

The H <-> T machinery is CORRECT. That is what D5 was for, and it closes with
three orders of margin.

#### The headline finding: the MOBILITY CEILING -- RESOLVED, it was a sign error

**RESOLUTION (latent-sign fix).** Everything below was measured correctly and
diagnosed wrongly. The model's enthalpy carried the latent term as
`H = c_p T + S_L h(phi)` where the internal energy requires
`H = c_p T - S_L h(phi)`; freezing therefore COOLED the system, which is the
positive feedback the sections below chase as a model property. With the sign
fixed (`docs/DESIGN_THERMAL_LATENT_SIGN.md`): the anti-damping entry becomes
DAMPING, the probe runs `L_phi = 3, 10, 30, 100` all stable to `t = 12` (NaN at
`t ~ 5.4-8.0` before), and `latent_stability` pins the corrected algebra -- the
trace is negative for every `k`, the determinant is unchanged. The
pre-registered `L_phi = 100` is therefore REACHABLE, and the case was
re-attempted at it: kinetics at the pre-registered <= 1% of `dT` and the front
tracking the similarity velocity at first, but the interface band then thickens
(11 -> 45 cells) and the front stalls at `t ~ 5.5`. That stall -- not the old
"ceiling" -- is the case's open item, and it is why the shipped configuration
remains `L_phi = 3` (machinery validation; physical comparisons recorded). The
text below is kept as the record of what was measured and argued.

The pre-registered calibration wanted `L_phi = 100` (kinetic undercooling <= 1%
of dT). The committed scheme cannot run it. The probe isolated it, one knob at
a time, all variants concurrent:

```text
L_phi=100, S_L=0    plain Allen-Cahn, mobility 100      STABLE to t=12
L_phi=0,   S_L=1    thermal machinery alone             STABLE
L_phi=3,   S_L=1    coupled, small mobility              STABLE
L_phi=100, S_L=1    coupled, large mobility              BLOW-UP (t~5.4)
  + S_phi = 5000, or S_H = 5000, or dt 4x smaller        BLOW-UP
  boundary measured: L_phi <= 3 stable, L_phi >= 10 unstable, per unit time
```

Each part ALONE is stable, and the growth is per-unit-time: no stabilization and
no dt reaches it.

**The MECHANISM IS NOW ESTABLISHED (E1, design note section 8).** This section first read the result as the
explicit latent-heat feedback loop with a gain scaling in `L_phi`. That reading
is neither confirmed nor refuted: the saturation of the blow-up time at `t ~ 5.4`
does NOT argue against it, because a two-leg loop gain saturates at the
infinite-mobility limit -- an argument to the contrary in an earlier draft of the
design note has been WITHDRAWN. The two observations were separated and
resolved: the `L_phi = 3` racing is the INITIAL CONDITION (a kinetically-consistent
IC removes it entirely -- stable, proper 5-cell profile, overshoot 1e-6), and the
NaN at `L_phi >= 10` is NOT (the same consistent IC still blows up, with a delay
that scales with the seed and vanishes as the seed does, so the instability is
seed-independent). Turning the 2/3 dealiasing OFF changes the blow-up time by
nothing and the growth is interface-localised (`d2out/d2in` 0.67-0.73), which
excludes aliasing. So the NaN IS an instability of the explicitly coupled system.
`docs/DESIGN_MOBILITY_CEILING.md` (rev 3) records the experiments and the numbers.

#### Why case 1 therefore CANNOT CLOSE with the committed model

The Stefan regime needs the interface heat-flow-limited. The criterion is
restated in 5.8 below -- the first version of it ("needs L_phi >= 63") was wrong
as stated, in a way that matters. The scheme's stability ceiling is **~3**. At
the largest stable mobility the run is KINETICS-DOMINATED and the recorded
diagnostics measure the regime, not the model:

- D4: the interface RACES (s = 13.3 at t_f vs target 3.0); the kinetic
  undercooling reaches 280% of dT (wanted <= 1%).
- D3: the fitted exponent is 2.09 (target 0.5) -- a near-linear racing law,
  not a sqrt(t) Stefan law.
- D1: at the racing speed the profile sharpens to `~kappa/v = 0.008 < dx` --
  the band is physically unresolvable in this regime.

Recorded, not gated, and never presented as passed. **Case 1 stays OPEN with
this reason.** The case-2 sequencing gate (5.6) follows: case 2 is blocked
until case 1 closes D5 in the Stefan regime.

#### 5.8 The L_phi criterion, restated -- and what the literature changes

The number first quoted ("the Stefan regime needs `L_phi >= 63`") was WRONG AS
STATED in two ways. Both are recorded, because the second is the substantive one.

**1. It is time-dependent, and the time was omitted.** The kinetic undercooling
is `dT_kin(t) = v(t) T_m / (3 eps L_phi S_L)` with `v = lam sqrt(alpha/t)`, so
`v` is LARGEST at the START of the window and that is the binding time:

```text
dT_kin/dT = 0.7094 / L_phi  at t = t_0 = 4.135   ->  L_phi >= 71 for 1%
            the quoted 63 corresponds to t = 5.24, which was never stated
```

Same discipline as the dt scan: quote the time with the number.

**2. It is the BARE criterion.** The relation `v = 3 eps L_phi dF` was measured
with `alpha = 0` (CASE 1) -- no diffusion inside the interface. With diffusion
ON, the thin-interface analysis of Karma & Rappel (PRE 53, R3017, 1996; PRE 57,
4323, 1998) shows the interface kinetic coefficient is **RENORMALISED** by the
diffusional resistance of the interface region:

```text
beta = a1 (tau / (lambda W)) [ 1 - a2 lambda W^2 / (tau D) ]
```

and -- the point that matters here -- that renormalisation makes it possible "to
make the kinetic undercooling of the interface arbitrarily small even for
mesoscopic values of both the interface thickness and the phase-field relaxation
time". There is a parameter COMBINATION giving a zero kinetic coefficient at ANY
interface width; it is not a matter of driving `L_phi -> infinity`.

So "the Stefan regime needs `L_phi >= 71`" is the naive criterion, and the ~3
ceiling measured above is a real numerical constraint, but the two are **not** in
the factor-20 conflict this section first implied: the published route to a
diffusion-limited interface is to pick the combination that CANCELS the kinetic
coefficient, not to outrun the feedback loop with a huge mobility.

What that combination is FOR THIS MODEL is derived in 5.9 below -- and the answer
is that it does NOT rescue the pre-registered parameter set.

**The prefactor `3 eps` is the model-specific one and is MEASURED, not assumed.**
The sharp-interface mobility is `v = M dF / int(phi'^2) dx` -- a pure number
times the interface width, with the number set by the double-well normalisation
(`3W/(2 sqrt 2)` for the `(1-phi^2)^2/2` convention, `3 eps` here for
`phi^2 (1-phi)^2`). CASE 1 pins it in situ to 0.5%, which is why it is measured
rather than taken from a paper.

#### 5.9 Thin-interface analysis for THIS model: the cancellation needs L_phi ~ 80

Derived here, because 5.8's optimism ("the published route is to cancel the
coefficient") has to be checked against this model's own numbers rather than
assumed. It does not survive.

**The mapping.** Scaling length by `eps = sqrt(2 kappa/W)` and time by the
interface relaxation `1/(L_phi W)`, and using `kappa = W eps^2/2`:

```text
tau_tilde d_t phi = (1/2) lap phi - g'(phi) - lambda_tilde h'(phi) u
  tau_tilde    = 1/(L_phi W)          dimensionless relaxation time
  lambda_tilde = S_L dT / (W T_m)     dimensionless coupling
  interface thermal diffusion time = eps^2 / alpha
```

That is the Karma-Rappel structure, so their bracket applies with the ratio of
the interface diffusion time to the relaxation time:

```text
bracket = 1 - a2 lambda_tilde eps^2 L_phi / alpha
bracket = 0  <=>  L_phi* = alpha / (a2 lambda_tilde eps^2)
```

**The number.** With the pre-registered set (`alpha = 1`, `S_L = 1`, `dT = 0.5`,
`T_m = 1`, `W = 1`, `eps = 0.2`) and `a2 = 0.6267` borrowed from KR as a proxy:

```text
lambda_tilde = 0.5
L_phi*  = 1 / (0.6267 x 0.5 x 0.04) = 79.8
naive criterion at t_0 = 4.135     = 70.9
measured stability ceiling         = ~3
```

**So the renormalisation RAISES the requirement (71 -> 80); it does not lower it.
5.8's "the published route cancels the coefficient" is true as a statement about
the model family and FALSE as a rescue for this parameter set.** And the effect
is negligible where we can run: the bracket is 0.9937 / 0.9875 / 0.9749 / 0.9624
at `L_phi = 0.5 / 1 / 2 / 3` -- a 0.6-3.8% correction. The 30% deviation seen in
the racing run was the non-equilibrium profile, not this.

**The lever, and why it is out of bounds.** `L_phi* = alpha T_m / (a2 S_L dT
eps^2)`, i.e. it scales as `1/eps^2 = W/(2 kappa)`:

```text
kappa = 0.02 -> eps = 0.20  -> L_phi* = 79.8     <- pre-registered
kappa = 0.10 -> eps = 0.45  -> L_phi* = 16.0
kappa = 0.50 -> eps = 1.00  -> L_phi* =  3.2
```

So a wider interface WOULD bring the cancellation into reach -- but `eps = 1.0`
is 5x wider and no longer thin against the thermal length (`2 sqrt(alpha t_f) ~
7-9`), which is the assumption the whole comparison rests on. `kappa` is
pre-registered and must not be retuned to make the match work (5.6).

**Robustness of the conclusion.** `a2` is O(1) and model-specific -- it is a
normalised moment of the interface profile for KR's potential and interpolation,
not ours, and using it is a PROXY, flagged as such. The conclusion does not
depend on its exact value: `L_phi*` scales as `1/a2`, so any O(1) `a2` leaves
`L_phi*` in the 25-100 range, i.e. 8-30x above the measured ceiling. Deriving
`a2` exactly for `g = phi^2(1-phi)^2` with `h = phi^2(3-2phi)` would refine a
number that is already decisive.

**What this changes.** The requirement is computed and stands: `L_phi* ~ 80`, and
no choice of the pre-registered parameters reaches the diffusion-limited regime at
`L_phi ~ 3`. What does NOT follow is the remedy. E1 AND E2 RAN. `L_phi ~ 80` is NOT reachable -- but NOT because
of the scheme. The local linearisation at the interface (ctest `latent_stability`)
puts the unstable eigenvalue in the SEMI-DISCRETE OPERATOR: the anti-damping
`beta h'^2` cancels exactly from the determinant and appears only in the TRACE, so
it is a dynamical instability of the at-fixed-enthalpy feedback, with no dt or
scheme constant in it. The trace band edge saturates as `L_phi -> infinity`,
matching the measured saturation, and the heuristic onset (~9 at the interface
scale `k ~ 1/eps`) is bracketed by the measured boundary (stable at 3, unstable
at 10). The coupled-block treatment is therefore WITHDRAWN: it would lift
nothing.

**But the eigenvalue being the operator's does not mean no scheme can help**
(design note section 10). At fixed H, `phi = 1/2` is a MAXIMUM of the local free
energy (`F'' = -5.5`), so the dynamics are BOUNDED: the flow leaves the barrier top
and lands in a well. An explicit treatment amplifies the positive eigenvalue
without bound -- which is what the runs measured -- while a LOCAL IMPLICIT or
closed-form solve follows the flow. That is exactly what the solidification
literature does: split off the local latent-heat coupling and solve it implicitly
(crystal-growth operator splitting: "the third step, a nonlinear equation, is
evaluated using a closed-form solution"; enthalpy methods: a quadratic for the
phase fraction plus a converged inner iteration). The proposed next experiment was
a probe with an implicit local `phi` relaxation at `L_phi = 10/30/100`. IT RAN
AND IT WAS MIS-SPECIFIED (design note section 11): the fixed-H local relaxation
is ill-posed for this model, because `f` carries `-(c_p/2T_m)(T-T_m)^2` and at
fixed H the colder well always wins -- at the interface's own enthalpy the
fixed-H minimum is `phi = 1`, so the split solidifies the whole domain and
DESTROYS the interface (measured: `d2in = d2out = 0`, phi uniform). The correct
version (fixed T) does not remove the anti-damping either, which comes from T's
phi-dependence. Three routes are now closed and the remaining item is a MODEL
thermodynamics change: the quadratic heat-capacity term, whose entropy is linear
in T, against the exact `s ∝ ln T` -- the omission AGENTS.md already names. A usable
by-product: `L_phi = 3` with a kinetically-consistent IC is stable with a proper
interface, so a WEAK Stefan validation (a 14.6% quasi-steady kinetic correction in
the target) is available now.

#### The separate change that would unlock it

Per the spec's own rule (5.8: no new model code; anything the run reveals goes
through the audit first, then a separate change), the candidate is a
semi-implicit treatment of the latent-heat feedback -- the loop is explicit end
to end, and that is what the ceiling measures. Options include lagging the
`h(phi)` source in the H symbol, or a predictor for the T-coupling in `dfdphi`.
Design and review first; it is NOT in this commit.

#### Three initial-condition corrections, recorded because each was a real bug

1. PHASE IDENTITY. The free energy forces `T < T_m => phi -> 1`, so the SOLID
   is `phi = 1` and the conductivity assignment is `alpha_alpha = alpha_solid`.
   The first run grew the wrong phase, at the right speed.
2. PERIODICITY. A periodic domain with a growing solid NECESSARILY has TWO
   interfaces -- the liquid arc has two boundary points. The first IC ignored
   the second and put a STEP in phi and T at the wrap; the spectral Laplacian
   of a step is delta-like and the run went NaN. The IC now builds both
   interfaces with periodic-distance ramps, exactly periodic, and the T field
   as the max of each interface's similarity profile (both are T_0 to machine
   precision in the middle, so the max has no kink).
3. The D5 measure. A per-frame relative residual blows up where the flux
   crosses zero; the peak-normalised absolute residual over the quasi-steady
   window is the honest measure and is what is gated.

#### Disposition: PARKED as OPEN-with-reason

Case 1 is parked (2026-10-12). The machinery is validated and gated; the physical
validation cannot reach the diffusion-limited regime with the committed model, and
the reason is derived, not guessed: the at-fixed-`H` thermodynamics of a quadratic
free energy (`docs/DESIGN_MOBILITY_CEILING.md` sections 9-11). Four routes were
tested and closed: no-scheme-change (E1b), the coupled-block scheme (E2), resolution
(E1c), and the local implicit solve (mis-specified, section 11).

A WEAK validation is available and documented (`L_phi = 3`, kinetically-consistent
IC, a 14.6% quasi-steady kinetic correction in the target) but was NOT wired into
the gated test -- the consistent IC currently lives only in the probe. Taking it is
a self-contained piece of work, recorded here so it is not re-derived. Case 2
remains blocked by the 5.6 sequencing gate. The only remaining route to the strong
validation is the model thermodynamics change AGENTS.md already names
(`s ∝ ln T`); it needs its own design and review, and its payoff is a hypothesis.

---

## 6. What the specification's fixture found

The fixture uses **unequal susceptibilities**, deliberately, "to expose coupling
mistakes". It exposed one, and it is the most serious defect this audit has
recorded.

**The generated kernels recovered the chemical potential with a CONSTANT chi.**
`explicit_rhs`, `bulk_density` and `derived_field("mu")` all computed
`(c - c_eq(phi)) / chi_alpha`, where the constitutive inversion is
`mu_eq + (c - c_eq(phi)) / chi(phi)` with `chi(phi) = h chi_a + (1-h) chi_b`.
With `chi_a = 0.8, chi_b = 1.2` that is wrong by up to 20% of the deviation, and
since the transport is `div(M grad mu)` the composition evolved under the WRONG
chemical potential.

It survived every test because the CALLABLE `chemical_potential(phi, c)` always
used the pointwise chi, and TH-04's round-trip test exercises the callable. **The
kernel is what runs.** This is the same failure mode as O9, a test that
validated a re-derivation rather than the code path in production, and it is
worth stating as a pattern: *a callable that mirrors a kernel is not a test of
the kernel until something compares them.*

Fixed by emitting `chi(phi)` pointwise in all three kernels (one general form, no
matched-chi special case). Regression: `m3.coupling` CASE 0 sweeps 441 `(phi, c)`
states and pins the kernel's mu, recovered from its own composition source,
against the specification's inversion, to roundoff.

---

## 7. Recommended order

1. ~~**O1**~~, ~~**O2**~~, ~~**O3**~~, ~~**O4 (restart)**~~: **done**. Spec CP-01/02/03/04,
   TI-01/02/03, EQ-01/02, TH-01..05, CO-02, IO-01/02, PA-01/02 all have evidence, and
   SP-03 is implemented and gated by `m3.varmob`.
2. ~~**O2/SP-03**~~: **done**. Variable mobility is emitted on the pointwise path
   (`P_c = 1`, chain-rule partials of `mu(phi, c)`), additive to the pinned constant path;
   see O2 above and `docs/DESIGN_M3_VARIABLE_MOBILITY.md`.
3. ~~**O4**~~: **done** (D2: `add_derived`).
4. **O5**: the remaining diagnostics (non-finite scan, min/max, the
   constitutive residual as a first-class CLI diagnostic rather than only a test).
5. **Spec CO-01/CO-03 and TI-04's spatial half**: a closed coupled run with
   monitored drift/refinement, and the dissipation inequality in the converged
   regime.
