# Aagesen UO2: stage-1 thermodynamics and integration contract

Base: tbarani/alouette, 87a7e2457ac5dd61b0bbd46cdc966afc57105cda.
Branch: aagesen-uo2. Date: 2026-10-18. Status: standalone kernel only.

## Source and scope

Target: Aagesen, Schwen, Tonks and Zhang, Computational Materials Science 161
(2019), 35–45, Phase-field modeling of fission gas bubble growth on grain
boundaries and triple junctions in UO2 nuclear fuel.

Verified equation source: Kim et al., Materials Theory 6:7 (2022),
https://doi.org/10.1186/s41313-021-00030-8, pp. 7–9, Eqs. (6)–(12), which
explicitly summarizes the Aagesen model. At the time this section was written the
original 2019 full article had not been retrieved; the dated 2026-10-19 section
below records its retrieval and source verification.
Do not silently import Kim's Xolotl coupling or source assumptions into 2019.

## Source verification (2026-10-19, this branch)

The Kim et al. (2022) PDF was retrieved (open access, 28 pp) and the equations
this plan uses were read off the typeset pages 7–9, not from a secondary
summary. What the reading confirmed, and what it changed:

* Eq. (7) writes the interaction term as a double sum over ORDERED pairs,
  `sum_{i=0}^{N} sum_{j != i} (gamma_ij/2) phi_i^2 phi_j^2`. For symmetric
  gamma that equals this plan's unordered-once `sum_{i<j} gamma_ij phi_i^2
  phi_j^2` (each unordered pair occurs twice with a 1/2). Kim's values are
  symmetric (`gamma_ij = 1.5` grain-grain, `gamma_0i = gamma_i0 = 0.922`
  bubble-grain, Eqs. 12a-b), so the two forms agree exactly and the unordered
  form is cheaper. This plan's convention is kept, and the generator must take
  gamma as a SYMMETRIC table.
* Eq. (8) gives TWO switching functions: `h_UO2 = sum_{i=1}^{N} phi_i^2 / Q`
  and `h_b = phi_0^2 / Q`, with `Q = sum_{i=0}^{N} phi_i^2`. The index set is
  exactly {0} U {1..N}, so `h_UO2 = 1 - h_b` IDENTICALLY. This plan's single
  `h` is the bubble weight `h_b`; the matrix weight is `1 - h`. They are never
  independent inputs and no kernel may accept both.
* The bubble is index 0 in Kim (`phi_0` is the void), the grains are 1..N, so
  this plan's `eta_b` is Kim's `phi_0`. The stage-1 kernel's `h` is the bubble
  weight, which agrees with the plan's `F_bulk = (1-h) omega_m + h omega_b`.
* The variational sign was re-derived from Eqs. (6a) and (7) rather than taken
  on trust. `Omega` depends on `phi` through `g` and the switching functions
  only, and `omega_p` does not depend on `phi` at all when `mu_g, mu_v` are
  held fixed, so
  `dOmega/dphi_i = m g_i - kappa lap phi_i + (dh/dphi_i)(omega_b - omega_UO2)`
  and therefore
  `dphi_i/dt = L kappa lap phi_i - L [m g_i + h_i (omega_b - omega_m)]`,
  which is the plan's equation. The fixed-`mu` statement is load-bearing: the
  grand potential is `f_p - sum_s mu_s rho_s` and `rho_s` is a function of the
  switching functions, so re-deriving `omega` as a function of the site
  fractions and differentiating THAT at fixed `c` adds spurious terms.
* Eq. (6b,c) in the conservative inventory form was re-derived. The `h`-motion
  term of the `mu` equation (`- sum_i d rho_s/d phi_i d phi_i/dt`) CANCELS
  exactly against the `dh/dt` term of `dc_s/dt` when `c_s` is written as a
  function of `(mu_s, h)`, leaving
  `dc_s/dt = div(Va D_s chi_s grad mu_s) + Va S_s`. The plan's conservative
  form is therefore exact, not an approximation.
* Kim's state variables are `(phi_i, mu_g, mu_v)`: the `mu` are evolved and the
  concentrations are recovered from them. This plan instead evolves the site
  fractions `c_g, c_v`. That is the same dynamics under a smooth change of
  variable, and it is the conservative one, so the plan's choice stands; the
  equivalence is a stage-3 check to state, not an assumption to inherit.
* Table 1's parameters reproduce the stage-1 fixtures already in the tree:
  `Va = 0.0409 nm^3`, `k_UO2 = 2.57e9 J/m^3`, `k_b = 9.0e10 J/m^3`,
  `c_g,b,eq = 0.454`, `c_v,b,eq = 0.546`, while the matrix gas and vacancy
  equilibrium concentrations are `exp(-3 eV / k_B T)`, i.e. TINY (the
  fixture's `cm = 0` is the small-concentration stand-in, not the tabulated
  value). Also `sigma_GB = 1.5 J/m^2`, `l = 480 nm`, `kappa = (3/4) sigma_GB
  l`, `m = (6 sigma_GB)/l`, `Dg = 0.0064 nm^2/s` and `L = 1.254e-16 m^3/(J s)`
  at 1000 K. Kim Table 1 prints `L` in `m/(J s)`; the dimensionally consistent
  unit used here is `m^3/(J s)`.

Historical note, superseded by the 2026-10-19 section below: at the time this
line was written the 2019 article had not been retrieved. That dated section
records the retrieval and source verification, and stage 6 covers the original's
simulations.

## Source verification of the 2019 original (2026-10-19, this branch)

The 2019 article was retrieved (Aagesen, Schwen, Tonks, Zhang, Comput. Mater.
Sci. 161 (2019) 35-45) and read off the typeset pages. It is the ORIGINAL this
plan targets, so it outranks Kim's summary wherever the two differ. Kim's
equations are, with the exceptions listed below, a faithful summary, and the
exceptions are exactly the ones the plan warned about.

What the 2019 original confirms, and what it changes:

* The switching function is CONFIRMED, with the reading the oracle
  recommended. Eq. (2) is the general multi-phase form
  `h_alpha = (sum of the squares of the order parameters of phase alpha) /
  (sum of the squares of ALL order parameters)`, and Eqs. (3)-(4) reduce it for
  the two thermodynamic phases to `h_m = (sum_i m_i^2)/(b0^2 + sum_i m_i^2)`
  and `h_b = b0^2/(b0^2 + sum_i m_i^2)`. The denominator includes the bubble,
  so `h_m = 1 - h_b` holds IDENTICALLY, and the bubble is Kim's `phi_0` /
  the plan's `eta_b`. The oracle's reading was right.
* The Helmholtz energies have NO additive per-phase offsets. Eq. (10) is
  `f_m,chem = k_vm (c_v - c_vm,eq)^2/2 + k_gm (c_g - c_gm,eq)^2/2` and
  Eq. (14) is the same shape for the bubble, `f_b,chem = k_vb (c_v -
  c_vb,eq)^2/2 + k_gb (c_g - c_gb,eq)^2/2`. The van der Waals offset `f0 =
  2.22e9 J/m^3` of Eq. (13) is ABSORBED into that fit: `f0` is chosen so the
  two phases' minima are equal, and the final parabolic form carries no
  offset. The plan's no-offset assumption is therefore CORRECT for the 2019
  model, which settles the oracle's first must-pin.
* The pair-interaction form is CONFIRMED, with the same convention as the
  plan. Eq. (1) writes `sum_i sum_{j != i} (m_ij/2) phi_i^2 phi_j^2`, the
  ORDERED double sum with a 1/2, and the plan's unordered-once form is
  equivalent to it for a symmetric table, with the plan's `gamma_ij`
  corresponding to the 2019's `m_ij`.
* **(Corrected 2026-10-19, stage 4, the sentence that stood here was
  wrong.)** The barrier coefficient is a SINGLE SCALAR `m`, not per phase.
  Eq. (1) prints one `m` outside the whole bracket, pair terms and `1/4`
  included, and Eq. (23) differentiates exactly that bracket:
  `m (eta^3 - eta + 2 eta sum gamma eta^2)`. Kim's Eq. (7) has the same
  single "scalar weight". The typeset pages, read at 450 dpi, settle it;
  `docs/DESIGN_STAGE4_INTERFACE.md` has the evidence and the three
  independent checks (Eq. (23), the exact `gamma = 3/2` interface solution,
  and the Table-1 angle correspondence). `kappa` is a single scalar too.
* The order-parameter equation of Eq. (23) REDUCES EXACTLY to the plan's
  form, and the reduction is worth recording because it is not obvious. The
  2019's h-term is the general `sum_alpha h_alpha d omega_alpha / d phi_i`
  over the phases, and with
  `d h_alpha / d phi_i = (2 phi_i / Q)(delta_{i in alpha} - h_alpha)` it
  collapses, for the two thermodynamic phases, to
  `h_eta_k (omega_b - omega_m)` with `h_eta_k = 2 eta_k (delta_{k,b} - h)/Q`.
  The plan's equation is the 2019's equation.
* The evolution equations for the chemical potentials, Eqs. (28)-(29), are
  IDENTICAL to Kim's Eqs. (6b,c), including the `sum_i d rho_s / d phi_i
  d phi_i / dt` term, so the conservative inventory form this plan uses is
  the exact image of the 2019's equations and not an approximation.
* The susceptibilities, Eqs. (31)-(32), are
  `chi_s = h_m/(Va^2 k_sm) + h_b/(Va^2 k_sb)`, which is the stage-1 kernel's
  `chi_s = H_s/Va^2` with `H_s = (1-h)/k_ms + h/k_bs` and `h = h_b` exactly.
* The source terms are SWITCHED BY THE MATRIX WEIGHT, and this is a finding
  that changes the stage-3 contract. The 2019 has `s_g = s_g0 h_m` and
  `s_v = s_v0 h_m`: gas and vacancy production happen in the MATRIX, not in
  the bubbles, and the switching function is a function of the state. The
  house's `Model::source(field, grid, t, out)` takes space and time only, so
  it cannot express this source. Stage 3 must either fold the h_m-weighted
  production into the density path or extend the source contract, and the
  choice must be recorded before the PDE is written.
* There is no chemical reaction between gas and vacancies in the 2019 model:
  the two source terms are independent and the susceptibility is diagonal.
  The plan's "no off-diagonal susceptibility" is correct.
* The bubble phase lies on the Vac-Xe edge of the Gibbs triangle, where
  `c_v + c_g = 1`, and the bubble parabola was fitted along that edge. The
  plan's independent-species treatment is an approximation of that, and the
  plan's refusal to impose `c_g + c_v = 1` is the right call for a local
  kernel; the constraint is a property of the 2019's bubble chemistry, not
  of the equations.
* The 2019's own simulation is 3D with FOUR grains (`m1..m4`) plus the
  bubble (`b0`), that is FIVE order parameters, in a periodic hexagonal
  arrangement, with a 30 nm interface width, T = 1200 K, and no gas release
  through the periodic boundary. That is the concrete stage-4 and stage-6
  fixture.

### The 2019 parameters, and why this plan still uses Kim's

The 2019's Table 1 and Kim's Table 1 give DIFFERENT numbers for the same
model, and the differences are large:

| quantity | 2019 original | Kim 2022 | note |
|---|---|---|---|
| `T` | 1200 K | 1000 / 1800 K | |
| `k_gm = k_vm` | 4.81e11 J/m^3 | 2.57e9 J/m^3 | |
| `k_gb = k_vb` | 9.0e10 J/m^3 | 9.0e10 J/m^3 | the same |
| `c_gb,eq` / `c_vb,eq` | 0.454 / 0.546 | 0.454 / 0.546 | the same |
| `m` (barrier) | 3.00e8 J/m^3 | `6 sigma_GB / l` | |
| `kappa` | 3.38e-8 J/m | `(3/4) sigma_GB l` | |
| interface width | 30 nm | 480 nm | |
| `Dg = Dv` | 0.1 nm^2/s | 0.0064 nm^2/s (1000 K) | |
| `L` | 1.56e-11 m^3/(J s) | 1.254e-16 m^3/(J s) (1000 K) | |

(The two entries above once read `3.38e8` and `1.56e11`: the superscript
MINUS SIGNS were lost to the pdftotext extraction, the same class as the
Eq. (22) leading minus this branch already documented. The anchors that
set them: the paper's own Eqs. (16)-(17) with `l_int = 30 nm` give
`kappa = 3.375e-8`, and the reference implementation's nondimensional
conversion gives `L = 1.5625e-11`; the printed values are those rounded.)

Direction for this branch: use KIM's coefficients, as this plan already did
and as the stage-1 fixtures already do (`Va = 4.09e-29 m^3`,
`k_gm = k_vm = 2.57e9 J/m^3`, `k_gb = k_vb = 9.0e10 J/m^3`,
`c_gb,eq = 0.454`, `c_vb,eq = 0.546`, `sigma_GB = 1.5 J/m^2`,
`l = 480 nm`, `Dg = 0.0064 nm^2/s`, `L = 1.254e-16 m^3/(J s)` at 1000 K).
The 2019's numbers are recorded here so that stage 6 can run the original's
own configuration, and so that the difference is never mistaken for a
transcription error.

**The grain-grain factor-2 question is settled: there is none.**
(Corrected 2026-10-19, stage 4.) The 2019's Table 1 lists
`gamma_mimj = 1.5`, not `m_ij/2 = 1.5`: the row above it is
`theta/2 = 50, 60, 70`, and the `/2` that text extraction attached to the
gamma row belongs to that next row's semi-dihedral angle. Kim's Eq. (12a)
gives the same `gamma_ij = 1.5`, and the bubble-grain value 0.922 agrees in
both. The stage-4 interface check confirms the correspondence numerically:
with `gamma = 0.922, 1.5, 11.2` the model's interface energies give
semi-dihedral angles 50.01, 60.00 and 70.09 degrees against the table's
50, 60 and 70. Evidence: `docs/DESIGN_STAGE4_INTERFACE.md`.

### The barrier form: this plan's original transcription was RIGHT

(Corrected 2026-10-19, stage 4. The section that stood here said the plan's
`m g` was wrong and replaced it with a per-phase coefficient on the
single-term sum. THAT REPLACEMENT WAS A MISREADING of both sources, and the
code, the stage-2 check and the stage-3 assembly check carried it until
stage 4. The plan's original transcription was right.)

The 2019 Eq. (1) and Kim Eq. (7) both print

    B = m [ sum_i (eta_i^4/4 - eta_i^2/2)
            + sum_{i<j} gamma_ij eta_i^2 eta_j^2 + 1/4 ]

with ONE scalar `m` [J/m^3] multiplying the whole bracket, pair terms and
the `1/4` included, and a dimensionless `gamma`. The 2019 Eq. (23) is its
derivative:

    dB/deta_k = m ( eta_k^3 - eta_k + 2 eta_k sum_{j != k} gamma_kj eta_j^2 ).

Three independent facts make this certain beyond the bracket glyphs:

* Eq. (23) as printed is Eq. (1) as printed differentiated. The branch's
  former form does not reproduce it.
* With `m` outside the pair terms the pure phases are SADDLES in the
  physical regime: the transverse Hessian at a pure phase is `2 gamma - m`,
  which is `2 gamma - 1.875e7 < 0`. No interface then exists to have an
  energy, and the interface checks could not pass.
* With the source form, the `gamma = 3/2` two-order-parameter
  Euler-Lagrange system has the exact solution `eta_1 + eta_2 = 1` with a
  logistic profile and energy `(sqrt(2)/3) sqrt(kappa m)`, which is Eq.
  (15); and the independently solved `g(gamma)` reproduces Table 1's three
  semi-dihedral angles (50.01, 60.00, 70.09 against 50, 60, 70).

Consequences, all implemented in stage 4: the barrier is zero at every
pure phase for any interaction table (`m` multiplies the `1/4` too); the
pair term carries `m gamma`; `kappa` is a single scalar; and the kernel's
signature takes `double barrier_coeff`, not a vector. The stage-2 check's
pure-phase pin is `B = 0` exactly, its G3 anchor is the `m gamma` product,
and the stage-3 dissipation check runs at `m = 1`, where the two readings
coincide, so its recorded numbers stand (re-measured: unchanged).

The stage-2 force is `eta_force_k = dB/deta_k + h_eta_k (omega_b - omega_m)`
with that `dB/deta_k`.

### The source terms, and what they cost stage 3

The 2019's production terms are `s_g = s_g0 h_m` and `s_v = s_v0 h_m`: both
are switched by the MATRIX weight, so gas and vacancies are produced in the
fuel matrix and not inside the bubbles. The house's `Model::source(field,
grid, t, out)` receives space and time only, so it cannot express a source
weighted by a state variable. Stage 3 has to either fold the `h_m`-weighted
production into the density path, or extend the source contract to a
state-dependent one. The choice must be recorded before the PDE is written,
and the stage-3 checks must show the production going where the 2019 puts it.

### The 2019's initial conditions

The 2019's simulations are 3D, periodic, with FOUR grains (`m1..m4`) and the
bubble (`b0`), that is FIVE order parameters, in a periodic hexagonal
arrangement, 1200 K, a 30 nm interface width, and mesh refinement. The gas
and vacancy diffusivities are equal (`Dg = Dv = 0.1 nm^2/s`) and the
vacancy production rate is varied parametrically over `5 s_g0` to `20 s_g0`.
This is the concrete fixture for stage 4 (a bubble on a grain boundary) and
stage 6 (the original's own configuration), and it is the reason the order
parameter count `P = 5` is worth having in a fixture.

This slice provides a SymPy-generated local kernel and independent C++ tests.
It is NOT a registered Model, a PDE implementation or a calibrated UO2 run.
It adds no sources, release, nucleation, grain tracking, MPI or Python binding.

## Thermodynamics and units

Proposed PDE state: [eta_b, eta_1, ..., eta_N, c_g, c_v]. Evolve total site
fractions; derive densities rho_s=c_s/Va with constant atomic volume Va.
For phase p and species s, using separable parabolas without energy offsets:

    f_p = sum_s k_ps*(c_ps-c_ps_eq)^2/2
    mu_s = Va*df_p/dc_ps
    c_ps = c_ps_eq + mu_s/(Va*k_ps)
    omega_ps = -mu_s*c_ps_eq/Va - mu_s^2/(2*Va^2*k_ps)
    H_s = (1-h)/k_ms+h/k_bs
    c_eq_s = (1-h)*c_ms_eq+h*c_bs_eq
    mu_s = Va*(c_s-c_eq_s)/H_s
    chi_s = H_s/Va^2
    F_bulk = sum_s [(1-h)*omega_ms+h*omega_bs+mu_s*c_s/Va]

SI: Va [m^3], k/f/omega [J/m^3], mu [J/defect], chi [1/(J m^3)],
D [m^2/s], L [m^3/(J s)], kappa [J/m], m [J/m^3]. Site fractions are
dimensionless. mu is conjugate to NUMBER DENSITY, not site fraction.
Define explicit reference scales before production time integration; this
slice does not change the existing Alouette nondimensional convention.

The generator symbolically derives inverses, Legendre transforms, chi, mu_c
and mu_h. Evaluate the same species kernel separately for gas and vacancy.
There is no off-diagonal susceptibility in this approximation. Generated
headers belong in the build directory, not the source tree. Inputs and outputs
must be finite, h in [0,1], Va and curvatures positive. Never silently clip c
or impose c_g+c_v=1; physical admissibility needs an explicit later policy.

## Next equation-to-code mapping

Kim Eq. (8): Q=sum_i eta_i^2; h=eta_b^2/Q. Generate all derivatives and reject
Q=0 collectively. Do not hide it with undocumented denominator regularization.

Kim Eq. (7), counting unordered pairs ONCE:

    B=m*[sum_i(eta_i^4/4-eta_i^2/2)+sum_(i<j)gamma_ij*eta_i^2*eta_j^2+1/4]
    Omega=int[B+(kappa/2)*sum_i|grad eta_i|^2+(1-h)*omega_m+h*omega_b]dV
    eta_dot_i=L*kappa*lap eta_i-L*[dB/deta_i+h_eta_i*(omega_b-omega_m)]

  (Corrected 2026-10-19, stage 4. The plan's original "m g" was RIGHT: one
  scalar m multiplies the whole bracket, pair terms and 1/4 included, and
  kappa is one scalar. The stage-2 "correction" that moved the pair terms
  outside m and made them per-phase was a misreading; see the section "The
  barrier form: this plan's original transcription was RIGHT" above and
  docs/DESIGN_STAGE4_INTERFACE.md.)
omega_p sums both species. The eta variation is at FIXED mu; differentiating
recovered omega(eta,c) at fixed c would give a different, incorrect force.
Cross-check against the fixed-c Helmholtz variation.

Kim Eqs. (6b,c), rewritten in the conservative inventory representation:

    c_dot_s=div(Va*D_s*chi_s*grad mu_s)+Va*S_rho_s
    grad mu_s=mu_c_s*grad c_s+mu_h_s*grad h

Use D_s*chi_s, NOT D_s alone. Convert a number-density source exactly once.
Existing Model hooks suffice for the proposed constant-kappa/mobility eta case:

* eta linear_symbol=-L*kappa*k^2; nonlinear_symbol=1; generated local force.
* c_s linear_symbol=-Dref_s*k^2; nonlinear_symbol=1.
* needs_gradients=true; has_flux enabled for both conserved fields.
* flux_density(c_s)=Va*D_s*chi_s*grad mu_s-Dref_s*grad c_s.
* The flux divergence is added AFTER the density multiplier by the integrator.
* bulk_density=F_bulk+B; gradient_coeff(eta)=kappa (one scalar, per the
  2019); gradient_coeff(c_s)=0.
* derived_field: mu_g, mu_v, chi_g, chi_v, h, rho_g, rho_v.

The reference diffusion cancels at the PDE level; finite-step dependence must
converge away as dt decreases. Use flux divergence, not its pointwise expanded
form, to preserve both zero modes. Prescribed space/time sources fit source();
state-local reactions require explicit_rhs or a separately specified contract.

## Checks and implementation sequence

1. Local kernel: exact nonzero fixture, equal/unequal curvature, inventory round
   trip, common mu, Legendre identity, chi, finite-difference step sweeps,
   atomic-volume scaling, and refusal tests. Implemented in this slice.
2. Generated interpolation/barrier: pair counting, pure phases, Q=0 refusal,
   derivatives, kernel-versus-callable comparisons. Scoped in detail by the
   stage-2 amendments below, which add the eta force and the two energy
   densities, both of which turned out to be local algebra.
3. 2D PDE: frozen-eta analytic diffusion rates, gas/vacancy inventory budgets,
   manufactured coupled solution, mesh/dt convergence, reference-split study,
   source-free Helmholtz dissipation with its numerical assumptions stated.
4. Planar interface, interface energies, bubble on GB, dihedral convention,
   width convergence, and third-phase check.
5. 3D/MPI decomposition equivalence, one-plane local slabs, restart/output.
6. Original 2019 equation/parameter verification and coverage/saturation cases.

Do not pass a red check. Later MPI CTest entries require LABELS mpi. No GPU,
HPC scaling, experimental validation or original-paper reproduction is claimed.
Periodic connectivity does not itself release gas from a periodic cell.

## Stage 2 amendments (oracle review, 2026-10-19)

Reviewed before implementation. The equations above survive; four points
needed precision, and the stage-2 scope grew by the pieces that turned out to
be local algebra.

### The fixed-mu cross-check, stated so it cannot be misread

The plan says the eta force is taken at fixed `mu` and warns that
"differentiating recovered omega(eta,c) at fixed c would give a different,
incorrect force". The warning is right, but the phrasing invites a
misreading, because there are THREE routes and only one of them is wrong:

1. Fixed-`mu` grand-potential variation, the correct one:
   `dOmega/deta_k = m g_eta_k - kappa lap eta_k + h_eta_k (omega_b - omega_m)`.
2. Fixed-`c` HELMHOLDZ variation, with the `mu` composed from the stage-1
   inversion: `dF/deta_k` with
   `F = m g + sum_s [(1-h) omega_ms + h omega_bs + mu_s c_s/va]`. This one
   EQUALS route 1 exactly. The proof is one line:
   `dF_s/dh|_c = (omega_bs - omega_ms) + [-(1-h) c_ms/va - h c_bs/va + c/va]
   mu_h,s`, and the bracket is zero by the stage-1 mixture identity
   `c = (1-h) c_ms + h c_bs`. The `mu`-coupling cancels.
3. Fixed-`c` derivative of the composed GRAND potential, with no Legendre
   term: `d/dh [(1-h) omega_ms(mu(h,c)) + h omega_bs(mu(h,c))]|_c =
   (omega_bs - omega_ms) - (c_s/va) mu_h,s` per species. THIS is the wrong
   one, and the spurious term is `- sum_s (c_s/va) mu_h,s` times `h_eta_k`.

So the cross-check the plan asks for must compare route 1 with route 2 (they
agree), and the negative control must be route 3 (it disagrees by a
predictable amount). An implementer who builds the cross-check expecting a
disagreement between routes 1 and 2 will "fix" the correct kernel. The
generator pins the identity symbolically: the difference of routes 1 and 2 is
simplified to zero at GENERATION time, and the generator refuses to emit if it
is not.

### Conventions the code must not re-invent

* The bubble is Kim's `phi_0` and the grains are `phi_1..phi_N`. The bubble
  index is baked into the generated header as index 0 and named in its doc
  comment. The state is therefore `[eta_b, eta_1, ..., eta_N]`, that is
  `P = N+1` order parameters, and the number of unordered interaction pairs is
  `P(P-1)/2 = N(N+1)/2`. Two phases means ONE pair; bubble plus two grains
  means THREE. The "N phases" wording elsewhere in this plan means N GRAINS,
  and the two conventions differ by one, so a generator written against the
  wrong one miscounts pairs silently.
* `Q` sums over ALL order parameters, the bubble included. That is the only
  implementable reading of Eq. (8): it makes `h` structurally lie in `[0,1]`
  and makes the pure-bubble limit `h = 1` and the pure-grain limit `h = 0`
  exactly. With the bubble excluded, `h` could exceed 1 and the pure-bubble
  limit would be undefined.
* `gamma` is a symmetric table with an unused diagonal. The kernel REFUSES an
  asymmetric table and a nonzero diagonal: a transposed or mis-indexed pair is
  a typo, and the refusal is cheaper than a wrong interface energy in stage 4.
* The composite has ONE entry point that takes the raw `eta` and the raw
  `c_s`, computes `h` once, and calls the stage-1 kernel internally. The
  alternative, a caller passing a precomputed `h` or a precomputed species
  state taken at a different `h`, makes the mismatch between the three places
  `h` is used structurally possible.
* Each species is evaluated at its OWN `mu_s`. "Common `mu`" means common
  across the PHASES within one species, never shared between gas and vacancy.
  Wiring `mu_g` into the vacancy evaluation is a real bug class, and the check
  list makes it detectable.
* The `+1/4` in `g` is kept exactly as Kim writes it. It is an additive
  constant: it drops out of every `g_eta_k` and it shifts `m g` as a whole, so
  it is a convention rather than physics. It is pinned at the pure phases,
  where `g = 0`, because that pins the transcription.
* No second derivatives are generated. Nothing in stages 2 or 3 needs them.

### The refusal surface, exhaustively

Stage 2 refuses, and nothing else: a non-finite input; an invalid species
coefficient (stage 1's own); `Q == 0`; an asymmetric `gamma`; a nonzero
diagonal in `gamma`; a non-finite result; a lost positive susceptibility
(stage 1's own).

`Q == 0` means EXACTLY zero. No epsilon, no subnormal cutoff, no
"undocumented denominator regularization": the plan forbids it, and a
threshold would be exactly the ad-hoc clip the house rules reject. An `eta`
of magnitude 1e-150 is not refused; an `eta` whose squares underflow to
exactly zero is refused because `Q` is then exactly zero.

There is no `eta` bound. Negative order parameters are fine, since everything
depends on squares, and imposing `eta` in `[0,1]` or `[-1,1]` would be the
clip the house rules reject. There is no `c` bound either: stage 1 evaluates
parabolas, which are defined beyond physical site fractions, and
admissibility stays an application-level policy.

`Q == 0` is a RANK-LOCAL validation that precedes a collective. When the
kernel enters the PDE (stage 3), it must go through `core::collective_failure`
so that every rank throws the same exception BEFORE the next collective, or
the failing rank unwinds while its peers block. That was a measured hang once
already (house rule 9, the F07 fix). Recorded now so stage 3 does not
rediscover it.

### Stage-2 scope, grown

The stage-2 check list needs the eta FORCE and the two energy densities, and
both turned out to be local algebra, so they are built now rather than inside
the PDE where a mistake would be hard to attribute:

* `eta_force_k = m g_eta_k + h_eta_k (omega_b - omega_m)`, with
  `omega_b - omega_m = sum_s [ -(mu_s/va)(c_bs^eq - c_ms^eq) -
  (mu_s^2/(2 va^2))(1/k_bs - 1/k_ms) ]`;
* `omega_density = m g + (1-h) omega_m + h omega_b`, the omegas summed over
  species;
* `helmholtz_density = m g + sum_s helmholtz_s`.

Their Legendre identity `helmholtz_density - omega_density = (mu_g c_g +
mu_v c_v)/va` is a free check that catches sign and `Va` errors in the
assembly.

### The stage-2 check list

No published numbers exist at stage 2 (the 2019 parameter table is
unretrieved), so every reference is analytic-exact or independently
recomputed. The references are transcribed BY HAND from Kim's equations in
the test, never generated from the same SymPy source as the kernel: a
callable that mirrors a kernel is not a test of the kernel.

* G1, exact rational fixtures for `h`, `h_eta`, `g`, `g_eta`, at `P = 2` and
  `P = 3`. The fixtures are ASYMMETRIC on purpose: at an all-equal `eta`,
  `h = 1/P` whichever index is the bubble, so a wrong bubble index is
  invisible there.
* G2, pure phases: `h == 1` or `0` exactly, and `eta_force == 0` exactly
  even though `omega_b - omega_m` is generally nonzero. Gating the FORCE is
  what catches a force that drops the `h_eta` factor or uses a wrong delta
  index. The BARRIER at a pure phase is ZERO, exactly, for every interaction
  table: with the source's single `m`, `m` multiplies the `1/4` too, and
  `1/4 + (1/4 - 1/2) = 0`. (Corrected 2026-10-19, stage 4: the section that
  stood here claimed `1/4 - m_i/4` and a per-phase offset. There is no
  per-phase coefficient and no offset; the stage-2 check now pins `B = 0`.)
* G3, the pair-counting anchor: at `eta = (1,1,1)` with three DIFFERENT
  `gamma` values, the exact `g` and `g_eta`. Pure phases cannot do this job,
  because a pair needs two nonzero etas: the all-equal-nonzero state is the
  only fixture that counts pairs, and it also discriminates double counting.
* G4, the homogeneity identity `sum_k eta_k h_eta_k == 0` (h is degree zero
  in `eta`) plus central-difference sweeps of `h_eta` and `g_eta` with the
  stage-1 epsilon pattern.
* G5, the centrepiece: the kernel's `eta_force_k` against the finite
  difference of the HAND-ASSEMBLED energy `m g + sum_s helmholtz_s` with
  respect to `eta_k` at fixed `c`. The measured thing is a force and the
  reference is the derivative of the energy it must dissipate: same
  variables, same functional.
* G6, the negative control: the wrong route (route 3 above) differs from the
  kernel by the predicted spurious term on an asymmetric fixture, and the
  difference is printed and checked above a margin.
* G7, species structure: the kernel's `omega_b - omega_m` equals the sum of
  two independent stage-1 differences, and a swapped-`mu` wiring changes the
  force measurably.
* G8, the composite Legendre identity, and the `mu_s == 0` case where
  `omega_b - omega_m == 0` exactly and the thermodynamic force vanishes at
  any `h`. That is a consequence of the NO-OFFSET parabolas, and it is the
  canary for the offsets question below.
* G9, the refusals above, with the exact-zero `Q` semantics pinned.

### Must be pinned from the 2019 source: now answered

The 2019 original was retrieved on 2026-10-19 and settles the list the
oracle compiled. The answers, with the part of this plan each one changes:

1. Per-phase energy OFFSETS in `f_p`: NONE. Both phases are per-species
   parabolas with no additive offset, so the plan's no-offset assumption is
   correct and the G8 "mu = 0 gives a zero thermodynamic force" canary
   stands. The `f0` of the van der Waals form is absorbed into the fit.
2. The index set of Eq. (8)'s sum: the denominator covers ALL order
   parameters, bubble included, and `h_m = 1 - h_b` holds identically. The
   oracle's reading is confirmed.
3. One shared `m` versus per-phase: ONE SCALAR `m`, "a constant free
   energy barrier coefficient" (2019 p. 36), "a scalar weight" (Kim).
   (Corrected 2026-10-19, stage 4; the earlier answer above was wrong.)
4. One shared `kappa` versus per-pair: ONE SCALAR `kappa`, as Eq. (1) prints
   it. (Corrected 2026-10-19, stage 4.)
5. The exact pair-interaction form and the `+1/4`: CONFIRMED, the ordered
   double sum with a 1/2 over unordered pairs once, and the `+1/4` is in
   Eq. (1) as written.
6. The `gamma` symmetry convention and the parameter values: the table is
   symmetric in the 2019 original, and the values used here are Kim's, per
   the direction above. The grain-grain value is 1.5 in BOTH papers; the
   "factor-2 question" was a text-extraction artefact (the `/2` belongs to
   the next table row, `theta/2`), settled in stage 4.
7. The species set: exactly two (gas atoms and uranium vacancies) in the
   2019 original.
8. That the 2019 eta variation is at fixed `mu`: CONFIRMED. Eq. (23) is
   `-L dOmega/dphi_i` with the grand potential of Eq. (1), and the
   `mu`-coupling enters only through the phase grand potentials.

Still open after the 2019 reading:

* The `h_m`-weighted source terms, a stage-3 contract item (RESOLVED in
  stage 3: the production sits in the density path).
* The 2019's own parameter set, a stage-6 item: this branch runs Kim's.

(The grain-grain interaction and the per-phase `kappa` were listed here as
open; both are settled: `gamma_mimj = 1.5` in both papers, and `kappa` is a
single scalar. Corrected 2026-10-19, stage 4.)

## Reproduce stages 1 and 2

Both checks are now in the MAIN tree. They used to live in a standalone
CMake project, which put the only exact-value pins on the kernels the model
runs OUTSIDE the default suite: a generator regression would have shipped
unverified.

    cmake --build build -j8
    ctest --test-dir build -R fission_gas --output-on-failure

Sandbox evidence: symbolic generation succeeded; direct g++ -std=c++20 -O2
-Wall -Wextra -Wpedantic compilation produced no diagnostics; 2180 C++ checks
passed. Max absolute inventory round-trip error: 1.44329e-15. Max reported
relative derivative error: 1.88367e-10. The initial hand-computed golden mu
contained an incorrect Va factor; the independent derivation exposed it and
the fixture was corrected before acceptance. Retain the dimensional checks.

EXECUTED 2026-10-19 in the project environment (CMake 3.28.6, g++ 13.3.0,
Python 3.14.5 with SymPy 1.14.0 from the spack-env view): the configure, the
build (no diagnostics under -Wall -Wextra -Wpedantic) and the check all
succeed. `fission_gas.thermodynamics` PASSES with 2180 checks, the gold line
`GOLD fission_gas.mu computed=0.705882 reference=0.705882`, max inventory
round-trip error 1.44329e-15 and max reported relative derivative error
1.88367e-10. The sandbox numbers above are reproduced here unchanged, which
is the point: the same generator, the same fixture, the same tolerances.

Production Alouette, Doxygen, the full regression suite, MPI and restart have
NOT been built/run for this slice. No existing source or model baseline is
changed. Main-suite registration is deferred to integration.

`fission_gas.thermodynamics` is the stage-1 check and
`fission_gas.interpolation` the stage-2 one. The stage-2 check uses the generators
`tools/codegen_fission_gas_thermodynamics.py` (stage 1, unchanged in its
OUTPUT: the refactor that exposed `species_expressions()` for reuse
reproduces the stage-1 header byte for byte) and the new
`tools/codegen_fission_gas_interpolation.py`.

What the stage-2 generator derives, and proves before it emits:

* the switching derivatives by TWO routes, the sum rule on Q and the chain
  rule through h(eta_b, Q), which must agree identically or the generator
  refuses to emit;
* the homogeneity of the switching weight (degree zero), checked on a
  concrete three-phase configuration;
* the pure-phase values, h = 1 in the bubble and h = 0 in a grain, with no
  switching derivative;
* the fixed-c HELMHOLDZ route against the fixed-mu grand-potential force,
  checked on a three-phase configuration with the stage-1 thermodynamics
  REUSED rather than transcribed a second time. The two routes are EQUAL;
* the factorisation of the switching derivative, which is what makes the
  tiny-order-parameter case work (see below).

EXECUTED 2026-10-19 in the project environment: the configure, the build
(no diagnostics under -Wall -Wextra -Wpedantic) and both checks succeed.
`fission_gas.interpolation` PASSES with 71 checks and the gold lines
`GOLD fission_gas.h computed=0.692308 reference=0.692308` and
`GOLD fission_gas.max_force_error=6.56751e-11 control_gap=5.25716e+08`.
The force agrees with the finite difference of the INDEPENDENTLY assembled
energy to 6.6e-11, and the negative control's gap is 5.3e8, so the wrong
route is excluded by a wide margin rather than by a hair.

### Two things the stage-2 implementation found, worth keeping

* **A finite-difference check must compare the SIGNED difference over a
  magnitude scale.** The first version of the derivative sweep compared
  `fd/scale` against 1, and every negative derivative read as a 100% error:
  the ratio of a negative quantity and a positive scale is -1, and |-1 - 1|
  is 2. The check was wrong, not the kernel. Any stage-3 check of the same
  shape has to compare `fd - value` over `|value|`.
* **The switching derivative must not square Q.** The derived form
  2 eta_b (Q - eta_b^2) / Q^2 underflows for order parameters of 1e-150:
  Q is then 1e-300 and Q*Q is zero, so the derivative is an infinity and
  the kernel refuses a perfectly finite state. The emitted form is the
  factorised one, (2 eta_b/Q)(1 - h) and -(2 eta_k/Q) h, and the generator
  PROVES the two forms identical rather than assuming it.

## Reproduce stage 3

The model is in the MAIN tree (the integration stage): the generated headers
come from the main build's codegen commands, the model is
`models/FissionGas`, and the check is a ctest entry.

    cmake --build build -j8
    ctest --test-dir build -R fission_gas --output-on-failure

`fission_gas.gates` runs the stage-3 check: the frozen-order-parameter
diffusion rate against the scheme's own discrete amplification, the gas and
vacancy inventory budgets, the manufactured solution with its source in the
mu form, the reference-split sweep, and the source-free dissipation. The
design, the review outcome and the measured numbers are in
`docs/DESIGN_FISSION_GAS_PDE.md`; the check runs NONDIMENSIONAL, with the
scales stated in its header.

EXECUTED 2026-10-19: the check passes (34 checks), the build is
diagnostic-free, and Doxygen is warning-clean.

WHAT STAGE 3 DOES NOT CLOSE, recorded rather than glossed: the coupled
dissipation RATE against the continuum's analytic rate, the spatially
varying manufactured source (the check's source uses a uniform switching
weight, and the reason is recorded), the mesh-convergence axis (the method
is spectral, so the axis is ill-posed and is dropped with that reason), and
the model's registration in the CLI and the Python binding.
