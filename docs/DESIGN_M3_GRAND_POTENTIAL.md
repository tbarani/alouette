# M3 design note: grand-potential, and the `Model` / schema extension it needs

**Status:** approved. See §7 for the five decisions and their consequences. M3 is
unblocked; the unmatched-susceptibility case is now the named milestone M3b
(recorded in the private pre-split archive).
**Author:** Tommaso Barani.
**Contract:** milestone M3 (contract archived in the private pre-split tree). This note does not change the contract; it proposes
how to satisfy it.
**References:** KKS 1999, Plapp 2011, Aagesen et al. 2018 (see §1).

---

## 1. What each reference contributes

**KKS (Kim, Kim & Suzuki 1999, *PRE* 60, 7186)** identifies the defect that motivates the
whole family. In the WBM formulation the interface carries a *single* intermediate
composition, so the partition coefficient `k = c_s/c_l` depends on the interface width δ.
Since δ must be ≫ the physical width to be affordable, `k` comes out wrong: **artificial
solute trapping**. KKS instead treats the interface as a **mixture of two phases, each
retaining its own composition**, tied by equal chemical potential:

```
mu_alpha(c_alpha) = mu_beta(c_beta) = mu ,      c = h(phi) c_alpha + (1 - h(phi)) c_beta
```

The spurious WBM potential disappears, and `k` becomes δ-independent. The price is a
**per-point nonlinear solve** for `(c_alpha, c_beta)` given `(phi, c)`.

**Plapp 2011 (*PRE* 84, 031601)** gives the Legendre transform. Start from the
grand-potential functional `Omega = F - sum_i mu_i c_i` instead of `F`; the dynamical
variable becomes **μ, not c**. This unifies both families above under one variational
derivation. The computationally decisive consequence is in §3.

**Aagesen, Gao, Schwen & Ahmed 2018 (*PRE* 98, 023309)** is the multiphase / multicomponent
extension, i.e. the practical formulation for grains plus bubbles. It motivates itself
explicitly on preventing **spurious third-phase formation** at interfaces, which is a
failure mode to test for, not to assume away.

**Aagesen, Schwen & Tonks 2019 (*Comput. Mater. Sci.* 161, 35–45)** covers
intergranular fission gas bubbles on grain boundaries and triple junctions in UO₂. This is
an **application and validation target, not a formulation source**: the group's
grand-potential formulation is the 2018 paper, and their U-(Pu)-Zr bubble paper states that
it uses Cahn–Hilliard. Its value here is the physics it pins down: lenticular bubbles,
vacancy-limited growth, percolation → release, and one analytic anchor (§6, layer H).

### 1.1 What implementations actually do (checked, not assumed)

**MOOSE's phase-field module is the closest prior art**, and it answers three of the four
questions in §7:

* *"A free energy expression has to be provided for each individual phase."* The module's
  own documentation. Per-phase free energies are not a design choice we are inventing; they
  are a requirement of the formulation, and §5.1 matches it.
* `DerivativeParsedMaterial` *"does everything the ParsedMaterial does, plus automatic
  symbolic differentiation of the function expression"*. So the standard practice is
  **declare f as an expression, get its derivatives symbolically, never hand-code them**,
  which is what `tools/codegen_free_energy.py` already does with sympy. The schema extension
  widens an approach the project already has; it does not introduce a new one.
* MOOSE's `GrandPotentialPFM` test declares its phases as `(0.1-cm)^2`, `(0.9-cd)^2 + 0.5`,
  `(0.9-cs)^2`, i.e. equal curvature, unequal offset. That is the matched-susceptibility
  case of §3, and it is what a mature implementation actually ships. It is also what
  corrected this note (§3).
* MOOSE keeps both routes: `KKSPhaseChemicalPotential` enforces the pointwise equality
  `dF_a/dc_a = dF_b/dc_b` with `c_a` as a *nonlinear variable* (a per-point Newton solve),
  while the grand-potential kernels avoid that solve. Having both is also the two-method
  cross-check the NIST guide recommends (§6).

**Zhang, Warren & Voorhees 2025 (*PRE* 111, L022104)** answers the Ω-vs-F question, now
published. The reason Ω must not be checked on is not a subtlety, it is an **ensemble**:
*"Minimizing the grand potential implies a different problem where a system can exchange
mass with its surroundings at every point, leading to a condition of isochemical potential
and invalidating mass conservation of the system."* A closed phase-field system is
canonical, not grand-canonical, so Ω is the wrong functional for the problem we are
solving, and the Helmholtz F is the right one. The same paper states the case for the
formulation itself: the KKS local-equilibrium constraint *"is a nonlinear equation for
general free energies and must be solved at each grid point and each timestep, a
computationally expensive undertaking. To avoid this, carefully crafted free energy
densities can be used"*. The grand-potential route exists precisely to skip that solve,
which is what §3 exploits.

**NIST / CHiMaD community practice**: there is a *Phase Field Method Recommended Practices*
guide (pages.nist.gov/pf-recommended-practices, contributors include Aagesen, Warren, Schwen,
Guyer, Keller), whose chapters are Model Formulation, Numerical Implementation, Data
Generation and Curation, Software Development, Problem Set-Up and Result Dissemination. Its
verification taxonomy is adopted in §6. It also names Doxygen as the de facto
standard for C++ API documentation, which is what this repository now uses throughout.

## 2. The model M3 targets

Two phases, isothermal, one composition, parabolic free energies:

```
f_alpha(c) = (c - ca)^2 / (2 chi_alpha)          (per phase, a function of c alone)
Omega      = int [ W g(phi) + (kappa/2)|grad phi|^2 + sum_alpha h_alpha(phi) omega_alpha(mu) ]
omega_alpha(mu) = f_alpha(c_alpha(mu)) - mu c_alpha(mu) ,   f_alpha'(c_alpha(mu)) = mu
```

The evolution equations are the Allen–Cahn equation for φ and mass conservation for c:

```
dphi/dt = -L_phi [ W g'(phi) - kappa lap phi + sum_alpha h_alpha'(phi) omega_alpha(mu) ]
dc/dt   = div( M grad mu ) ,        c = sum_alpha h_alpha(phi) c_alpha(mu)
```

which, expanded in μ, is

```
chi_bar dmu/dt = div( M grad mu ) - sum_alpha c_alpha h_alpha'(phi) dphi/dt ,
chi_bar = sum_alpha h_alpha chi_alpha ,     chi_alpha = dc_alpha/dmu = 1 / f_alpha''(c_alpha)
```

## 3. The decisive numerical fact

**The operator the FFT sees is constant-coefficient if and only if the phases have equal
susceptibility `chi_alpha = chi_beta`.**

That is not a detail, it is the design. Two regimes:

| | `chi_alpha = chi_beta = chi` | `chi_alpha != chi_beta` |
|---|---|---|
| `chi_bar` | constant | varies across the interface only |
| μ operator | `-(M/chi) k^2`, **exactly diagonal in Fourier space** | `(1/chi_bar) div(M grad mu)`, variable-coefficient |
| Fits the existing `linear_symbol` split? | **yes, exactly** | no, needs a lagged coefficient or an operator split |
| Inversion `c_alpha(mu)` | analytic (below) | analytic (below) |

For parabolic `f_alpha`, the inversion is closed-form and the transform is trivial:

```
f_alpha'(c) = (c - ca)/chi_alpha = mu   =>   c_alpha(mu) = ca + chi_alpha mu
omega_alpha(mu) = K_alpha - ca mu - chi_alpha mu^2 / 2
```

so **no root find is needed at all**. The "local-equilibrium solve" degenerates to
evaluating two quadratics. The common-tangent condition `omega_alpha(mu) = omega_beta(mu)`
has, in general, two roots

```
mu = 0      and      mu = 2 (cb - ca) / (chi_alpha - chi_beta)
```

the second of which **diverges when the susceptibilities match**, leaving

```
mu* = (K_alpha - K_beta) / (ca - cb)          (matched chi)
```

**Corrected after checking the literature.** An earlier revision of this note claimed the
matched case forces `mu* = 0`. That is true only if the two phases have equal *offsets*
`K_alpha = K_beta`. The standard practical choice does not: MOOSE's `GrandPotentialPFM`
test declares `(0.1-cm)^2` and `(0.9-cd)^2 + 0.5`, i.e. **equal curvature, unequal offset**,
for which `mu*` is the non-zero constant above. (Verified symbolically, both cases.) This is
a *better* target than `mu = 0`: it is a non-trivial exact number, and a test at `mu = 0`
would never exercise the offset handling at all.

The Allen–Cahn driving force is then

```
sum_alpha h_alpha'(phi) omega_alpha(mu) = h_alpha'(phi) [ (K_alpha - K_beta) + (cb - ca) mu ]
```

which **vanishes exactly at `mu*`** and is linear in `mu - mu*`. That is the correct physics:
the interface moves in response to the chemical-potential difference and stops when it is
zero.

**Contrast with Cahn–Hilliard**, which is what makes this worth stating: CH puts its
nonlinearity *inside* a differential operator (`div(M grad f'(c))`), which is why it needs
the stabilized semi-implicit scheme and why `S` is a heuristic rather than a stability
switch. Grand-potential moves the nonlinearity to a pointwise evaluation and leaves the
operator constant-coefficient. It should integrate *more* cleanly than CH, not less.

## 4. Gap analysis: what the current code does not have

### 4.1 The `Model` interface (`include/alouette/models/Model.h`)

The integrator composes `du_a/dt = L_a u_a + P_a[FT(n_a(u))]` and the model supplies
`linear_symbol`, `explicit_rhs`, `nonlinear_symbol`, `stabilization`, `bulk_density`,
`gradient_coeff`, `conserves_mass`.

**Good news: the μ equation needs no interface change.** Every piece maps onto an existing
virtual, and the model is free to write *any* symbol into `L`:

| grand-potential term | existing hook |
|---|---|
| `L_mu = -(M/chi) k^2` | `linear_symbol`; the model writes it directly |
| `P_mu = 1` | `nonlinear_symbol` |
| `n_mu = (1/chi_bar) [ -sum_alpha c_alpha h_alpha'(phi) dphi/dt ]` | `explicit_rhs` |
| `L_phi = -L_phi kappa k^2`, `P_phi = 1`, `n_phi = -L_phi [ W g' + sum h_alpha' omega_alpha ]` | as for grain-growth AC today |
| `F = int [ W g(phi) + (kappa/2)|grad phi|^2 ]` | `bulk_density` + `gradient_coeff` |

**One real gap: there is no way to ask the model for a *derived* physical field.** Every
validation layer in §6 needs `c = sum_alpha h_alpha(phi) c_alpha(mu)`, which is neither an
order parameter nor the bulk density. Mass conservation, the partition coefficient `k`, and
the common-tangent check are all expressed in `c`. Without it the model cannot be validated
at all.

### 4.2 The JSON schema (`free_energies/*.json`)

Current top-level keys, unioned over all declarations:
`name, nonconserved, conserved, parameters, helmholtz, gradient_coeff, mobility, stabilization, source`.

`helmholtz` is one expression of all fields. Grand-potential needs:

1. **per-phase free energies** `f_alpha(c)`, each a function of the composition alone. The
   Legendre transform is per phase and cannot be taken of a lumped `helmholtz`;
2. **a composition variable** and its conjugate μ, neither of which exists in the schema;
3. **interpolation functions** `h_alpha(phi)` declared explicitly, because `h_alpha'` appears
   in *both* evolution equations. Today the interpolation is buried inside the `helmholtz`
   expression, where it cannot be differentiated or reused.

### 4.3 Codegen (`tools/codegen_free_energy.py`)

The generator resolves declared symbols, rejects unknown ones, and emits `bulk_density` /
`gradient_coeff` / the symbols. It has no notion of phases, of a conjugate pair, or of an
inverse. It already refuses unknown symbols loudly, which is the right precedent for §5.2.

## 5. Proposed design

### 5.1 Schema v2: additive, not a rewrite

Keep every existing key working unchanged (all nine current declarations must keep
generating identical code, and that is a check). Add a `grand_potential` block:

```json
{
  "name": "kks_two_phase",
  "nonconserved": ["phi"],
  "conserved": [],
  "parameters": { "chi": 0.5, "ca": 0.2, "cb": 0.8, "W": 1.0, "kappa": 2.0, "L": 5.0, "M": 1.0 },
  "helmholtz": "W * phi**2 * (1 - phi)**2",
  "gradient_coeff": { "phi": "kappa" },
  "mobility": { "phi": "L" },
  "stabilization": { "phi": "S" },

  "grand_potential": {
    "composition_field": "mu",
    "phases": {
      "alpha": { "f": "(c - ca)**2 / (2*chi)" },
      "beta":  { "f": "(c - cb)**2 / (2*chi)" }
    },
    "interpolation": { "alpha": "phi**3*(10 - 15*phi + 6*phi**2)",
                       "beta":  "1 - phi**3*(10 - 15*phi + 6*phi**2)" },
    "mobility": "M"
  }
}
```

Notes on the shape:

- `phases` is a map, not a list, so a third phase is additive (Aagesen 2018) and the
  generated code can name them.
- `interpolation` is declared, not inferred, so `h_alpha'` is a generated symbol.
- The composition variable is a **dummy** in the phase expressions: `f` is a function of `c`
  only, and the codegen substitutes. That keeps the expressions readable and makes the
  Legendre transform unambiguous.
- `chi_alpha` is *derived* from `f` (`1/f''`), never declared. A declared susceptibility
  could silently disagree with `f`, which is exactly the class of bug this project keeps
  finding.

### 5.2 Codegen

1. Parse `f_alpha(c)`, take `f'` and `f''` symbolically.
2. **Symbolically invert `f'(c) = mu`.** Emit `c_alpha(mu)` and `omega_alpha(mu)` only if
   sympy returns a closed form; otherwise **refuse to generate**, naming the phase and
   saying the inversion has no closed form. (A parabolic `f` inverts trivially; a quartic
   generally does not, and silently falling back to a runtime root find would hide a
   performance cliff inside a hot loop.)
3. Emit `h_alpha'` from the declared interpolation.
4. Emit the pointwise helpers as private members of the generated subclass, so the
   local-equilibrium evaluation stays *inside* the model and the public interface does not
   grow a "solve" verb.

### 5.3 Interface: one addition

Add a single narrow virtual to `Model`:

```cpp
/// A named physical field derived from the order parameters, for validation and I/O.
/// Returns false if `name` is not one this model provides.
virtual bool derived_field(const std::string& name, const ConstFields& u,
                           Field<double>& out) const { return false; }
```

Defaulted to false, so every existing model is unaffected. The grand-potential subclass
answers `"c"` (and, usefully, `"omega"`). This is deliberately a *string-keyed diagnostic*
rather than a typed `composition()` accessor: the validation layers need several derived
quantities (`c`, `omega_alpha`, `chi_bar`), and a string key keeps the interface from
growing a virtual per diagnostic. It is also the natural place for the checkpoint and the
`.vti` writer to find something worth writing.

### 5.4 Field layout

`phi` is non-conserved (AC). `mu` is declared **non-conserved** as well: the integrator's
classification only selects the `L`/`P` *shape*, and the model writes both symbols
explicitly, so the classification is bookkeeping. `conserves_mass(mu) = false` is correct: μ
is not conserved; `c` is, and `c` is not a field. The mass-conservation check therefore runs
on `derived_field("c")`, which is precisely why §5.3 is required.

### 5.5 Deliberate non-goals

Out of scope for M3, each with its own reason:

- **Unmatched susceptibilities** (`chi_alpha != chi_beta`) makes the μ operator
  variable-coefficient. Needs a numerical study (lagged coefficient vs operator splitting vs
  a real-space correction) *before* it is implemented, and that study is a milestone, not a
  patch. **M3 is checked only on the matched case.**
- **Non-parabolic `f`** needs a runtime root find; blocked on the same study plus a
  performance budget.
- **More than two phases, or more than one composition** (Aagesen 2018). The schema above is
  shaped to admit them; the M3 checks do not require them.
- **Vacancy transport and the gas source term** (Aagesen 2019). That is the *application*
  layer, and it needs the physics from §6 layer H to be validated first.

## 6. Validation strategy

Aligned with the NIST/CHiMaD *Recommended Practices* taxonomy, which names three code
verification approaches: **comparison to analytic solutions**, **the method of manufactured
solutions**, and **scaling laws** (coarsening rate vs time, convergence rate vs
discretisation). It also warns that *"regression tests only guarantee to maintain the status
quo, they do not guarantee the correctness of the simulation results"*. That is precisely
why the layers below carry analytic references rather than stored outputs, and why the
project's gold-sample rule forbids "what the code printed last time".

Its Numerical Implementation chapter further recommends starting simple and using the simpler
implementation as a reference: *"Solutions obtained with the simpler method can be used as
reference solutions as part of your code verification strategy. Obtaining the same solution
with two methods is no guarantee that both are correct, but it is an encouraging sign."* That
is the same argument as the negative control below, and MOOSE's parallel KKS kernel (§1.1)
gives us a concrete second method to compare against.

Each layer has a reference that can be **defended**: an analytic result, a community
benchmark, or an independently recomputed number.

| # | Layer | Reference | Failure caught |
|---|---|---|---|
| A | Bulk thermodynamics (unit, no PDE) | `f_alpha'(c_alpha) = mu` and `omega_alpha(mu) = omega_beta(mu)` from sympy, checked at machine precision | Wrong Legendre transform; wrong branch |
| B | **δ-independence of `k`** | `k` must be δ-independent and equal the common-tangent value | **The entire point of KKS** |
| C | Equilibrium interface, 1D | Analytic `sigma = sqrt(2 kappa W) int_0^1 sqrt(g) dphi`. For the standard `g = phi^2 (1-phi)^2` this is **`sqrt(2 kappa W) / 6`** exactly (sympy-verified), a single number to check on. Plus the analytic profile and **μ uniform** | Wrong κ/W calibration; a non-uniform μ breaks local equilibrium |
| D | Steady-state growth, 1D | The classical sharp-interface 1D solution, what KKS themselves validate against | Wrong mobility/kinetics; residual trapping |
| E | Conservation and the right functional | Mass on `derived_field("c")` to machine precision; **Helmholtz `F` non-increasing** | Gating on Ω, see below |
| F | Convergence | Spectral in space; first order in dt | Reuses `spectral_grid_convergence` / `pf_dt_halving` |
| G | 3D reproduces 2D statistics | The contract's check 4 | Reuses the np-invariance machinery |
| H | Application anchor | GB bubble dihedral angle: `gamma_GB = 2 gamma_s cos(theta)`, a classic analytic result | Wrong GB/bubble energetics; spurious third phase |
| I | Classical nucleation | The Recommended Practices guide gives exact numbers for a simple nucleus: driving force `Delta f = sqrt(2)/30`, interface energy `gamma = (1/3) sqrt(2)`, hence critical radius `r_c = gamma / Delta f = 10` in 2D (`2 gamma / Delta f = 20` in 3D). *"Ideally, the radius would remain constant with time."* | Interface-energy calibration; curvature-driven kinetics; a nucleus that shrinks or grows instead of holding |
| J | Manufactured solutions | The project already has MMS for CH and AC; PFHub BM7 is the community's MMS-for-Allen–Cahn benchmark | Order of accuracy of the discretisation |

Layer I is worth calling out because it is the cheapest *physically meaningful* check in the
set: two exact constants (`Delta f`, `gamma`), one derived radius, and a property to hold
(a nucleus at `r_c` stays put) rather than a value to match. It also tests the curvature
term, which no other layer here exercises.

**Layer B needs a negative control, and it is the strongest test in the set.** Keep the
single-composition (WBM-style) variant as a *deliberately wrong* model and require it to
**fail** δ-independence. Without it, a broken KKS that also happens to be δ-insensitive
passes everything else silently. Same shape as the CH `S=0` negative control.

**Layer E: Ω is the trap, and the contract is already right.** The milestone contract says
"Ω explicitly **not** required to decrease (document, don't check on it)". There is a 2024
paper, *Nonequilibrium thermodynamic foundation of the grand-potential phase field model*
(arXiv:2409.18864), arguing exactly this: the Helmholtz free energy (or the
grand-potential *functional*) is the quantity that decreases, and treating Ω itself as the
Lyapunov functional leads to substantive errors. **Read it before writing the check.** E must
print both and check only on `F`.

## 7. Decisions taken

All five were approved as recommended. Recorded here and, where they bind the contract, in
the private pre-split archive.

| # | Decision | Consequence |
|---|---|---|
| 1 | **Matched susceptibilities for M3**; the unmatched case becomes the named milestone **M3b** | M3's μ operator is exactly diagonal and needs no root find. M3b is written into the contract with its own check, so M3 cannot close green while the variable-coefficient operator has never been exercised |
| 2 | **`derived_field` approved** as the single interface addition | String-keyed, defaulted to `false`, so no existing model changes. Every validation layer gets `c`; so do the checkpoint and the writers |
| 3 | **The `grand_potential` schema block approved** as proposed | Additive. **Check: all nine existing declarations must keep generating byte-identical code** |
| 4 | **Option B for the negative control**. Implement the KKS Newton route as a second method | More work than a deliberately-wrong variant, but it is the two-method cross-check the NIST guide recommends, it gives layer B something that can genuinely fail, and it quantifies what grand-potential buys in accuracy and cost |
| 5 | **`f` and `kappa` are non-dimensional by convention**; units are a prerequisite for the application layer | Keeps M3 simple. Real units (J/m², m²/s) are a schema-wide change and must be planned as one. Recorded as a prerequisite, since the application layer is not currently a milestone |

Nothing here changes the governing equations as approved; decision 1 *restricts* them and
decision 5 *defers* a convention question rather than answering it. Both are recorded in the
contract.

## 8. Risks

- **The negative control is the expensive part, but the literature offers two ways to pay
  for it.** Option A is the deliberately-wrong single-composition (WBM-style) variant. Option
  B is the *honest* second method: implement the KKS route as MOOSE does (a per-point Newton
  solve on `c_a` via a kernel) and cross-check the two, which is the comparison the NIST
  guide recommends and which also tells us what the grand-potential formulation actually
  buys in accuracy and cost. Option B is more work but produces something reusable; Option A
  produces only a control. **If neither is built, layer B loses most of its value**: a
  δ-insensitivity test with nothing that fails it proves very little.
- **Matched χ hides the hard case.** M3 will pass its checks without ever exercising a
  variable-coefficient μ operator, so the general case must not be assumed to be "nearly
  done" once M3 closes.
- **Layer D is the one most likely to be mis-specified.** The 1D sharp-interface solution
  needs a careful statement of what is being compared (interface velocity vs undercooling,
  at fixed δ) before it can be checked; expect one iteration to get the comparison right.
- **Layer H has a convention trap.** `gamma_GB = 2 gamma_s cos(theta)` fixes the *magnitude*
  of the dihedral angle but not which side θ is measured on, and the lenticular bubble's
  aspect ratio depends on that choice. Pin the convention in the test (state which phase the
  angle opens into) or the check will be right by accident or wrong by sign.
- **Nothing here is verifiable on a GPU or at ≥1024 ranks**, and no experimental data or
  BISON coupling exists. The note does not claim otherwise.
