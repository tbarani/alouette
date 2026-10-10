# M3 conformance audit — grand-potential against an external specification

**Scope:** the M3 grand-potential implementation, checked against an independent integration
specification (inspection → plan → model spec → state representation → thermodynamics → FFT
reuse → integrator → config/output/restart → diagnostics → tests → execution paths →
completion).

**Verdict: partially conformant.** The thermodynamic core is correct and verified at exact
values; the model is selectable and runs end-to-end; **composition conservation is NOT
established**, and that is the specification's central completion criterion. Details below,
with the open findings numbered so they can be tracked.

**Baseline at the time of the audit:** 52/52 ctest (~300 s), zero build warnings, Doxygen
clean, codegen baseline byte-identical for all 10 declarations, physics baseline
`F = 6.27723884696` unchanged.

---

## 1. Conformant

### 1.1 Inspection and baseline (spec §1)
Done before any code, and recorded rather than recalled: `AGENTS.md` (environment facts,
build/test commands, measured gotchas), `docs/AUDIT_FFT_AND_PHYSICS.md` (physics, FFT roles,
reproduced baseline), `docs/DEVELOPMENT_PLAN.md` (the contract), `docs/HEFFTE_LIMITATION.md`
(the rank ceiling). The unmodified baseline was built and run and its numbers recorded
(`F = 6.27723884696` at np = 1, 2, 4).

The specification's questions are all answered in `docs/DESIGN_M3_GRAND_POTENTIAL.md` §4:
which quantities live in real vs Fourier space (real: the fields; Fourier: only the
integrator's scratch), which are authoritative (φ and μ are fields; **c is derived**),
whether RHS callbacks see stage or timestep states (timestep state, once per step),
how implicit operators are represented (**spectral multipliers**, `linear_symbol`),
scratch management (integrator-owned, reused), and how conservation is enforced and tested
(`∇·(M∇μ)` is a divergence; see finding **O1** — it is *not* yet tested to a tolerance).

### 1.2 Reuse of the existing architecture (spec §2, §6, §7, §11)
One additive virtual on `Model` (`derived_field`, defaulted to `false`) and a generated
registry. **No** new FFT solver, **no** change to the integrator, **no** new field container,
**no** duplicate spectral operator, **no** new indexing logic. The equations map onto the
existing hooks:

| spec term | existing hook |
|---|---|
| `L_phi kappa lap(phi)` | `linear_symbol[phi] = -L kappa k^2` (spectral, implicit) |
| `div(M grad mu)` | `linear_symbol[mu] = -(M/chi) k^2` |
| `-L[W g' + h'(omega_a - omega_b)]` | `explicit_rhs[phi]` |
| `-c_phi dphi/dt` | `explicit_rhs[mu]` |
| `F` | `bulk_density` + `gradient_coeff` (κ=0 for μ), assembled spectrally |

**The μ operator was derived, not inherited.** The specification warns against assuming a
Cahn–Hilliard denominator is appropriate for grand-potential transport; it is not, and the
code writes `-(M/χ)k²` explicitly rather than reusing `-Mκk⁴`.

### 1.3 Model specification (spec §3)
The implemented equations are the specification's, term for term. **The two
parameterizations are the same up to a shift of the μ origin**, which is worth stating
explicitly because it is easy to mistake for a discrepancy:

```
spec:  omega_p(mu) = A_p - c_p_eq (mu - mu_eq) - 0.5 chi_p (mu - mu_eq)^2
       c_p(mu)    = c_p_eq + chi_p (mu - mu_eq)

here:  f_p(c) = (c - ca)^2 / (2 chi) + K_p        (parabolic, declared in JSON)
       =>  c_p(mu) = ca + chi mu,  omega_p(mu) = K_p - ca mu - chi mu^2 / 2
```

Substituting `c_p_eq = ca + chi mu_eq` into the specification's form reproduces this one
with `A_p = K_p - chi mu_eq^2/2 - ca mu_eq`. So `mu_eq` is **folded into the parameters**
rather than named. The consequence to remember: the coexistence condition the specification
writes as `A_alpha = A_beta` appears here as `omega_alpha(mu*) = omega_beta(mu*)` for a
`mu*` determined by the parameters — `1/2` for the shipped declaration, **not** zero, because
the offsets differ. That is deliberate: `mu* = 0` is the degenerate equal-offset case and
would not exercise the offset handling.

Interpolation `h(phi) = phi^3(10 - 15phi + 6phi^2)` is **declared** in the JSON and
differentiated symbolically, so `h'` cannot drift from `h`. Units: **non-dimensional by
convention** (approved decision; real units are a prerequisite for the application layer).

### 1.4 Thermodynamics through the existing interface (spec §5)
`bulk_density`, `gradient_coeff`, `linear_symbol`, `nonlinear_symbol`, `explicit_rhs`,
`stabilization`, `conserves_mass` — all existing virtuals. `chi_p > 0` is enforced
implicitly by the requirement that `1/f''` be a positive constant. **No silent clipping and
no global correction anywhere.** The inversion is closed form, and the codegen **refuses**
to emit when `f'(c) = mu` has no single closed form, rather than burying a Newton solve in
the inner loop.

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

### O1 — Composition conservation is NOT established. **BLOCKING.**

The specification's completion criterion is "composition conservation meets justified
tolerances". It does not, yet, because **no valid measurement exists**.

Measured, 64², IC = the CLI's noise:

| steps | `c` mean |
|---|---|
| 1 | 0.800766053557 |
| 10 | 0.800765545037 |
| 50 … 500 | 0.800765545037 |

`c` drifts ~5e-7 (relative ~6.4e-7) during the transient, then is **exactly** constant once
the system stops moving — consistent with the drift being a coupling error that vanishes
when `dphi/dt = 0`.

**A dt-refinement study was attempted and is INVALID.** Running to fixed `t = 5` at
`dt = 0.05, 0.025, 0.0125, 0.00625` gives `c` = 0.800765545037, 0.800564457227,
0.800449163182, 0.80038726037 — *diverging* rather than converging. The reason is not the
scheme: `init_noise` in the CLI fills **every** field, μ included, so each run relaxes from
noise along a different trajectory. The measurement is confounded, not the physics.

**The mechanism to test.** The μ source uses the pointwise Allen–Cahn rate for `dphi/dt`,
while the *actual* φ update also contains the implicit Laplacian and the stabilized `S`
term. The continuum cancellation
`dc/dt = c_phi dphi/dt + chi dmu/dt = div(M grad mu)`
therefore holds only to the extent that the rate used in the μ source matches the rate
actually applied to φ. Within the framework's single-pass structure it cannot match exactly.

**What would settle it** (spec tests C and E, neither implemented):
1. **Single-phase diffusion** — constant `M` and `chi`, sinusoidal `mu`, no φ motion:
   verify decay at `D = M/chi` and that `c` is conserved to machine precision.
2. **A controlled coupled run** with a *uniform or equilibrium* IC rather than noise in
   every field, so the transient does not confound the measurement.
3. If the drift is real, the fix is a **two-stage update** (advance φ, then use its *actual*
   `Delta phi / dt` in the μ source), not a global correction — which the specification
   forbids and this project forbids.

### O2 — Variable mobility is not implemented. **Open.**
The specification requires `J = -M grad(mu)` with real-space multiplication and explicitly
forbids `M*laplacian(mu)` for spatially varying `M`. The shipped model has **constant** `M`,
so its symbol is legitimately constant-coefficient — but the variable-`M` path does not
exist, and test D does not exist. This is the same class as M3b (the variable-coefficient μ
operator) and belongs with it.

### O3 — Tests B, C, D, E, F, G, H do not exist. **Open.**
Only A (partial) and I (pass) are implemented. Specifically missing: homogeneous coupled
evolution against a local ODE; single-phase diffusion; the variable-mobility operator;
coupled closed-system behaviour under refinement; the equilibrium interface profile and
σ = √(2κW)/6; MPI consistency for this model; restart for this model.

### O4 — `c` is not written to output; restart is untested for this model. **Open.**
`derived_field("c")` now feeds a CLI diagnostic, but `OutputSeries` writes fields only, so a
grand-potential run's ParaView output has φ and μ and no composition. Restart stores φ and μ
and reconstructs `c` correctly by construction — but that is an argument, not a test.

### O5 — Diagnostics are incomplete. **Open.**
Present: `c` mean, `F`. Missing from spec §9: max constitutive residual `|c - c(phi,mu)|`,
min/max of φ, c, μ, minimum susceptibility and mobility, non-finite detection, and a
*scaled* mass-drift measure.

### O6 — The conserved/non-conserved classification is INERT. **Documentation fix.**
`n_nonconserved`, `n_conserved` and `conserves_mass` are consumed only by the CLI's printed
label and by tests — **the integrator never reads them**, because a model writes both
symbols explicitly. So declaring μ "non-conserved" has no functional consequence at all.
`DESIGN_M3_GRAND_POTENTIAL.md` §5.4 says the classification "only selects the L/P shape",
which understates it. The design note should say the classification is *descriptive*.

### O7 — Deviations from the specification's assumptions. **Documentation only.**
- **State representation: Option B was chosen** (evolve φ and μ), where the specification
  prefers Option A (evolve φ and c) "when the framework already has suitable conserved-field
  infrastructure and thermodynamic inversion is well posed". Both conditions arguably hold
  here. Option B was chosen because the matched-susceptibility restriction makes the μ
  operator **constant-coefficient and exactly diagonal**, whereas Option A puts a
  composition-dependent inversion and the transport in the way of that property. This is a
  defensible choice but it is a **deviation from the stated preference** and the specification
  asks for the choice to be documented — it is, but it should also be revisited if O1 proves
  to be a real conservation defect, since Option A conserves `c` by construction.
- **The framework is c2c, not r2c.** The specification assumes r2c/Hermitian storage; there
  is no half spectrum and no Nyquist column here. Not a defect, but the spec's §6 checklist
  does not map one-to-one.
- **The specification says "do not store phi, c and mu as three independently updated state
  variables."** Only φ and μ are stored; `c` is derived, and the constitutive relation
  `c = c(phi,mu)` holds by construction at every evaluation. Conformant.
- **`--check` mode** exists so declarations can be validated without emitting.

### O8 — Not verifiable here. **Unclaimed.**
No GPU (M7 unclaimed, no device path exercised). No multi-node or ≥1024-rank run. No
experimental data and no BISON coupling. The model uses the same host execution path as the
existing models and adds no host/device transfer, but that is a statement about the code, not
a GPU test.

---

## 3. What this audit changed

1. **The model was not selectable.** `make_model` in `src/cli/main.cxx` was a hand-written
   if-chain, and **five of nine** declarations were unreachable — including both
   cross-validation benchmarks. Pre-existing, not introduced by M3; M3 added a sixth. Fixed
   as a class: `tools/codegen_registry.py` generates the registry from the declarations, and
   the "unknown model name" message now lists what is available. All 10 now run.
2. **`c` is now reported.** The CLI prints the mean of a model's `derived_field("c")` when it
   provides one. Without it there was no way to see composition at all — which is how O1
   stayed invisible.
3. Reintroduced and re-fixed a `-Wcomment` (`free_energies/*.json` inside a generated
   comment).

---

## 4. Recommended order

1. **O1** — build test C (single-phase diffusion, `D = M/chi`, `c` conserved to machine
   precision) and a controlled coupled run. This is the blocking criterion and everything
   else is downstream of knowing whether the coupling is right.
2. **O3 test F** — the equilibrium interface, which is gate 1's remaining half and needs no
   new machinery.
3. **O4** — write `c` to output; then restart and MPI tests (H, G).
4. **O2/O5** with M3b, where the variable-coefficient operator is already scoped.
