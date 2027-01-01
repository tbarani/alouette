# Phase-field models: theory and numerics

**Audience:** someone who knows what a phase field is and wants how alouette
formulates and integrates it.
**Status:** live. Code: `include/alouette/models/`, `src/models/`,
`src/time/`, codegen in `tools/codegen_free_energy.py` + `free_energies/*.json`.

---

## 1. The gradient-flow structure

Closed CH and AC use `∂_t u_a = -K_a δF/δu_a`, with positive kinetic
operator `K_a = −∇·(M_a∇)` for CH and `K_a = M_a` for AC. This is distinct
from the nonpositive implicit time-step symbol `L̂(k)`. Coupled models with
production, heat transport or external forcing need separate budgets.
The free energy splits into a local bulk density `f(u)` (codegen'd
from the JSON declarations; derivatives are **never hand-coded**) plus a
gradient term `Σ_a (κ_a/2)|∇u_a|²`. The Lyapunov functional
`F = ∫f dV + Σ_a (κ_a/2)∫|∇u_a|² dV` is evaluated **spectrally and exactly**
(`StabilizedSemiImplicit::lyapunov()`), which is what makes energy-decay checks
meaningful. Note Ω (grand potential) is NOT monotone in the grand-potential
formulation; judge the decay by the declared Lyapunov/Helmholtz functional, never by Ω.

Models in the tree:

- **Cahn–Hilliard** (`L(k) = -M κ k⁴`): conserved spinodal decomposition.
- **Multi-order-parameter Allen–Cahn** (`L_i(k) = -M_i κ_i k²`): grain growth,
  multi-OP; teeth for the energy checks come from AC (S=0 increases F; S ≥ 0.10
  is monotone).
- **Grand-potential (KKS/Plapp)** (`free_energies/gp_*.json`): evolves the
  composition `c` and recovers `μ` from local equilibrium; the reference split
  `L_c = -D_ref k²`, `n_c = M·μ - D_ref·c` makes `∇·(M∇μ)` exact for any
  constant per-phase χ (matched and unmatched χ are one code path,
  `m3.reference_split`). Variable mobility `M(φ)` uses the flux-divergence
  hook (`m3.varmob`); conservation is structural (|Δ mean(c)| ≤ 1e-14).
- **Coupled thermal/phase-field** (`ThermalPhaseField`): evolves
  the enthalpy `H = c_p T - S_L h(φ)` (note the MINUS: the solid has the lower
  energy, freezing releases heat; the wrong sign was a documented "mobility
  ceiling" that was really a sign error), `h(φ) = φ²(3-2φ)` (Moelans'
  interpolation, zero slope at the wells), `α(φ)` the arithmetic interpolation
  of the phase conductivities, transport in flux-divergence form
  `div(α(φ)∇T)` (discretely conservative). The order parameter relaxes at fixed
  **temperature** (`df/dφ|_T`), not fixed enthalpy. An optional
  `ThermalInterpolation::Quintic` polynomial
  `h(φ) = φ³(10 - 15φ + 6φ²)` satisfies `h'(0) = h'(1) = h''(0) = h''(1) = 0`,
  eliminating the spinodal shift of undercooled pure phases so high
  thin-interface mobilities remain stable. `thinInterfaceConstant(alpha_ratio, kind)`
  and `thinInterfaceMobility(params)` compute the matched-asymptotic constant
  `|C_TI|` (`19/60` cubic and `209/840` quintic at matched diffusivity) and the
  calibrated mobility `L_phi* = (T_m alpha_beta) / (3 eps^2 S_L^2 |C_TI|)` that
  cancels first-order kinetic undercooling (`effectiveKineticCoeff() == 0`).
- **Fission gas** (Aagesen et al. 2019 / Kim et al. 2022, stages 1-5): five fields (bubble + two grain order
  parameters, gas and vacancy inventories), a hand-written model (a new KIND of
  PDE is a class behind `Model`, not a JSON), its own codegen path for the
  thermodynamics, barrier with ONE scalar `m` multiplying the whole bracket,
  grand-potential μ=0 bookkeeping in the interface checks.

## 2. Time integration

Default: **stabilized semi-implicit** (`StabilizedSemiImplicit`):

```
ûⁿ⁺¹ = [(1 + S dt) ûⁿ + dt N̂ⁿ] / [1 + dt (S - L̂)],   L̂ ≤ 0
```

`S` damps the **nonlinear** term, not the linear one (`G−1 = -dt λ/(1+dt(S+λ))`
weakens as S grows); S is a heuristic, not a stability switch, and the scheme
must never be called "unconditionally stable". CH needs no S at all; AC needs
S ≥ 0.10 empirically for monotone decay. `AdamsBashforthMoulton` (Marlin's
scheme) is available but is first order regardless of `predictor_order` (the
backward-Euler linear term caps it) and discards its history whenever `dt` or
the substep count changes.

**Variable-step stabilized IMEX-BDF2 (`ImexBdf2`)** provides second-order
L-stable integration for stiff periodic phase-field problems. The first step
(and any step with `h / h_prev > maxStepRatio()`) starts with ARS(2,2,2);
subsequent steps apply:

\verbatim
(alpha0 + h*(S - L)) u^{n+1}
  = (1 + omega)*(1 + h*S) u^n
    - omega*(omega/(1 + omega) + h*S) u^{n-1}
    + h*(1 + omega) N^n - h*omega N^{n-1}
\endverbatim

where `omega = h / h_prev` and `alpha0 = (1 + 2*omega)/(1 + omega)`. Because
the stabilization term `S*(u^{n+1} - (1+omega)*u^n + omega*u^{n-1})` is
second-order, global order 2 is preserved for any `S >= 0` and variable step
sequences. Each update computes a zero-extra-FFT embedded first-order SSI
difference in spectral space (with Parseval Hermitian weighting) to drive the
collective PI controller `AdaptiveTimeController` and coupled driver
`AdaptiveCoupling`.
`setDt`/`setSubsteps` exist so benchmark runners can mirror another code's
schedule. The default legacy two-thirds filter is not exact cubic
dealiasing; see [FFT filter details](THEORY_FFT.md#5-dealiasing).

Variable coefficients (see `THEORY_FFT.md` §2) use the reference split; the
flux hook (`Model::hasFlux`/`fluxDensity`) carries the conservative transport.

## 3. Time stepping is a choice, not physics

`setDt` changes dt between steps; `setSubsteps(n)` makes each `step()` take
`n` inner updates of `dt/n`. A fixed effective dt and a substepped adaptive
schedule agree to the discretisation level (measured 7e-4 on PFHub BM1a). The
benchmarks in `benchmarks/` (Marlin's 01 = PFHub BM1a, 02 Ostwald) are
cross-validation, not checks.

## 4. Where to read more

`THEORY_ALOUETTE.md` (solver overview), `THEORY_FFT.md` (spectral operators and
dealiasing), `IMPLEMENTATION.md` (how models plug into the integrator and
codegen contract), and `../src/models/AGENTS.md` (subsystem invariants).
