# The pore-migration port: M-a design note

**Status:** M-a implemented (gates G0, G1 and G2 green); M-b implemented (G3 and G4 green);
M-c to M-d open. §9 is the gate table, §10 the file map and the milestone plan, §11 the open
items.
**Author:** Tommaso Barani.
**Contract:** `AGENTS.md` ("adding a free energy is a JSON; adding a *kind* of PDE is a class
behind the interface", "periodic BCs only", the reference split, the flux-divergence
conservation rule) and `docs/DEVELOPMENT_PLAN.md` §5 (the stabilized scheme and what S does and
does not do).
**Sources read for this note.** The target is `/home/tommy/projects/PoroMigration` (citations
below are against that checkout) and the SLOTH kernel it is built over, read at
`/home/tommy/projects/sloth_trials/SLOTH` (a separate repository, so line numbers can move; the
file paths and the expressions are the fact). The house notes this note builds on are
`docs/DESIGN_THERMAL_FLUX_TRANSPORT.md` (the flux hook), `docs/DESIGN_M3_VARIABLE_MOBILITY.md`
(the kernel-vs-callable discipline and the pointwise assembly) and `AGENTS.md`'s "The two bugs
that cost the most".

---

## 1. Objective and scope

The target is `tests/ThermalCoupling/2D_amr/test1` of PoroMigration, the 2D thermally coupled
pore-migration case (`tests/tests_description.md`: "2D_amr / test1"). A gas-filled pore sits in
a UO2 matrix under an imposed temperature gradient; the pore migrates up the gradient by
evaporation on its hot face and condensation on its cold face, and the model carries the
vapour concentration, the order parameter and the temperature.

The port reproduces that test in alouette's spectral framework. The framework is periodic-only,
one diagonal symbol per field, and the free energy is either a JSON declaration or a
hand-written `Model`. This milestone family is not a free-energy port: the constitutive law is a
two-parabola grand-potential law with an algebraic inversion, the temperature is frozen for M-a
and M-b, and the latent source appears with two different concentration differences. It is
therefore a new *kind* of PDE, a hand-written class on the `FissionGas` precedent, not a JSON.

The stages, in the order they are gated:

- **M-a (this note's implementation).** The `PoreMigration` model class, the thermodynamics and
  its exact inverse, and pure `rho` diffusion with a frozen `(phi, T)` background: gates **G0**
  (constitutive), **G1** (kernel vs independently transcribed callable), **G2** (diffusion vs the
  scheme's own amplification factor and against the continuum).
- **M-b.** The coupled `phi`-`rho` relaxation at uniform `T`: gates **G3** (mass-conservation
  bookkeeping) and **G4** (equilibrium and no-drift control).
- **M-c.** Migration with the frozen periodic `T0(y)` profile, MPI rank invariance, the example
  and the Python binding: gate **G6**.
- **M-d.** Transient temperature: gate **G5** (conduction slope ratio).

What is deliberately out of scope: 3D (2D first at every milestone), AMR (alouette has none; §6),
and any claim about the SLOTH result itself. The port's job is to reproduce the *model*, and to
say at which level each comparison is made.

## 2. The PDE system as `test1` implements it, in alouette's convention

### 2.1 The source inventory

| Source | What it says | Where it lands |
|---|---|---|
| `tests/ThermalCoupling/2D_amr/test1/main.cpp:338-339` | `lambda = 3*sigma*epsilon/2`, `omega = 12*sigma/epsilon` | the ported `lambda`, `omega` |
| `main.cpp:341-347` | `GradientEnergy(lambda)`, `W(omega)`, `capillary(lambda)`, `mobility(mob/T)`, `H()` (the interpolation) | `W`, the AC terms, `p(phi)` |
| `main.cpp:430-441` | the transient AC operator is `{"AllenCahn","SolidGas"}`, Euler implicit | the `phi` equation's two terms |
| `main.cpp:448-460` | `Susceptibility(1,k)`, `LatentConcentration(1,rhos_tilde,xi,k,false)`, `PotentialMobility(1,xi,5,false)`, `ThetaPsi(1,k,false)`, operator `{"PotentialDiffusion","LatentPotential","TemperatureTimePotential"}` | the `rho` equation via `psi` |
| `main.cpp:373-379` | `density=1`, `TwoPhaseHeatCapacity()` (defaults), `TwoPhaseConductivity(1,xi)`, `latent_heat = -dH*rhos_tilde*xi` | the `T` equation (M-d) |
| `main.cpp:479-481` | `ConcUpdate` recomputes `rho` from `(phi, psi, T)` every step | why `rho` is a *derived* quantity in SLOTH |
| `main.cpp:152-200` | boundary data: `T` Dirichlet `T_hot`/`T_cold` at `y=0`/`ly`, `psi` Dirichlet `psi_eq(T)`, `rho` Dirichlet `rho_s_tilde`, Neumann in `x` everywhere | §5 |
| `main.cpp:321-330` | Kelly AMR on `phi`, `max_level` 4, `pre_cycles` 4, `elem_error` 1e-10 | §6 |
| `src/TestParameters/TestParameters.hpp:30-36,48-51,54-57,62-68,88-97` | the defaults: `dt=1e-9` s, `lx=5e-5`, `ly=1e-4`, `R=2.5e-5`, `eps=1e-6`, `sigma=0.57`, `rhos=3.91e4`, `k=1e4`, `diffu=1e-3`, `temp=2000 K`, `gradt=1e5 K/m`, `k_s=2.25`, `k_g=0.63`, `c_s=3.87e6`, `c_g=1.41e2`, `nx=10`, `ny=20` | §6, §7 |
| `src/Coefficients/CommonCoefficients.cpp:46` (SLOTH) | `W::F` is `pow(x,2)*pow(1-x,2)`, **no 1/4** | §8 D-4 |
| `src/Coefficients/CommonCoefficients.cpp:313` (SLOTH) | `GradientEnergy::F` is `0.5*dot(x,x)`, so the energy term is `lambda/2` times the squared gradient norm | §8 D-4 |
| `src/Coefficients/CommonCoefficients.cpp:178` (SLOTH) | `H::F` is `pow(x,3)*(6 x^2 - 15 x + 10)` | `p(phi)` |
| `kernel/include/Integrators/AllenCahnNLFormIntegrator.tpp:178-187` (SLOTH) | the weak form `int M lambda grad(phi).grad(psi) + M W'(phi) psi` | the `phi` equation |
| `kernel/include/Integrators/MeltingBaseNLFormIntegrator.tpp:156-166` (SLOTH) | the phase-change source enters multiplied by the interpolation derivative `p'(phi)` | the AC source |
| `src/Integrators/SolidGasPhaseChangeNLFormIntegrator.tpp:107-135` | `get_phase_change_at_ip = -d_rho_eq*(psi - psi_eq)*T`, `d_rho_eq = rho_0_s` when `real_delta_rho=false` (`:129`) | the AC source |
| `src/Coefficients/Susceptibility.hpp:64-84` | `F = [(1-p)/a_v + p/a_s] * T`, `a_v = RT/rho_v_eq`, `a_s = k a_v` | `T chi(phi,T)` |
| `src/Coefficients/LatentConcentration.hpp:104-128` | `p'(phi) * xi*rho_s_tilde`, `p'(phi) = 30 phi^2 (phi-1)^2` | the `rho` source |
| `src/Coefficients/PotentialMobility.hpp:95-127` | `M_psi = (1-q(phi)) D_v rho_v_eq / R` with `D_v = xi*1e-3`, `q = p` at `q_order = 5` | `M_psi(phi,T)` |
| `src/Coefficients/ThetaPsi.hpp:87-116` | the `d rho/dT` at fixed `psi` coefficient | M-d |
| `src/Coefficients/TwoPhaseConductivity.hpp:95-99` | `k(phi) = (p k_s + (1-p) k_g) * xi` | M-d |
| `src/Coefficients/TwoPhaseHeatCapacity.hpp:57-60,87-91` | `c(phi) = p c_s + (1-p) c_g`, defaults `3.87e6` and **`1.42e2`** | M-d, §8 D-8 |
| `src/Property/ConcUpdate.hpp:147-201` | `rho = p rho_sol + (1-p) rho_vap`, `rho_vap = rho_v_eq + T(psi-psi_eq)/a_v`, `rho_sol = rho_s + T(psi-psi_eq)/a_s` | §3 |

Two defaults are worth separating from the rest because they change what the committed tree
actually runs:

- `TestParameters.hpp:48` sets `mob = 0.0`, so the *default* configuration freezes `phi`
  entirely. Every statement about coupled dynamics refers to the run line in
  `main.cpp:48-49` (`-mob 250 -rhos_tilde 5.0e-6 -eps 1e-6 -nx 400 -tend 1e-6`).
- `main.cpp:374` constructs `TwoPhaseHeatCapacity()` with its **defaults**, so the run uses
  `c_g = 1.42e2`, while `TestParameters.hpp:68`'s `c_g = 1.41e2` never reaches the coefficient.
  §8 D-8 records which one the port takes.

### 2.2 The equations, restated

SLOTH assembles a residual `r(u) = 0`; alouette evolves `du/dt = L u + N`. Flipping the sign of
the assembled spatial terms gives the port's form. With `p(phi) = phi^3(6 phi^2 - 15 phi + 10)`,
`W(phi) = omega phi^2 (1-phi)^2`, `lambda = 3 sigma eps/2`, `omega = 12 sigma/eps`:

**Field 0, the order parameter** (`AllenCahn` + `SolidGas`):

```text
dphi/dt = M_phi [ lambda lap(phi) - W'(phi) + p'(phi) rho_s T (psi - psi_eq(T)) ]
```

so

```text
L_0 = -M_phi lambda k^2
N_0 = M_phi [ -W'(phi) + p'(phi) rho_s T (psi - psi_eq(T)) ]
P_0 = 1
```

with `M_phi = mob/T` (`main.cpp:337`; `mob = 250` on the run line gives `M_phi = 0.125`). The
source sign was checked against the physical sense and against the assembly, not copied: the
strong form is `M(lambda lap phi - W' - alpha p')` with `alpha = -d_rho_eq (psi - psi_eq) T`
(`SolidGasPhaseChangeNLFormIntegrator.tpp:132`), so `-alpha p'` is `+p' rho_s T (psi - psi_eq)`.
A vapour potential above `psi_eq` therefore grows the solid, which is what condensation means.

**Field 2, the conserved density** (`PotentialDiffusion` + `LatentPotential` + `ConcUpdate`):

```text
drho/dt = div( M_psi(phi,T) grad psi ) + p'(phi) xi rho_s_tilde (dphi/dt)
```

so

```text
L_2 = -D_ref k^2
N_2 = -D_ref lap(rho) + p'(phi) xi rho_s_tilde (dphi/dt lagged)
P_2 = 1
flux J_rho,c = M_psi (d psi / d x_c)
```

with `psi = psi(phi, rho, T)` from §3, and `dphi/dt` the *lagged* rate (§8 D-2). `M_psi` is
`(1-p(phi)) D_v rho_v_eq(T) / R` with `D_v = xi * 1e-3 m^2/s`, which is exactly
`D_v * d rho_v / d psi` for the two-parabola law, i.e. the coefficient is not an extra modelling
choice: it follows from the law.

**Field 1, the temperature** (M-d only, frozen in M-a and M-b):

```text
c(phi) dT/dt = div( k(phi) grad T ) + dH xi rho_s_tilde p'(phi) dphi/dt
c(phi) = p c_s + (1-p) c_g,   k(phi) = (p k_s + (1-p) k_g) xi
```

The latent sign is the physical one (freezing releases heat), which is a different bookkeeping
from `ThermalPhaseField`'s enthalpy: there the latent term sits inside the conserved variable
with a minus (`AGENTS.md`, "the latent part of H is h(phi), NOT phi, and its sign is MINUS");
here it is a source in a temperature equation and carries a plus. The two agree because the
conserved variable differs (enthalpy versus temperature), and the note records it so that
nobody "harmonises" the signs later.

### 2.3 Source verification of the latent signs (2026-11-10, public-master cross-check)

Checked online against the public SLOTH repo `github.com/Collab4Sloth/SLOTH`, default branch
`master` @ `c9b8235` (2026-11-10), and against the local checkout
(`/home/tommy/projects/sloth_trials/SLOTH`, branch `fissiongas-uo2` @ `48dbc7f`), plus
PoroMigration `main` @ `e284db7`:

- **No master-vs-local divergence on the latent kernels.** `LatentHeatNLFormIntegrator.tpp`
  (master :259-282, local :273-279) computes `-(1/M)((phi-phi_old)/dt)^2` in the residual, i.e.
  the physical source `+(1/M)(dphi/dt)^2 >= 0`, in both trees; pinned by the public unit test
  `tests/Unit/Integrators/test_NLFormIntegrators.cpp:484-503` and issue #123. Note what this term
  IS: a non-negative dissipation that heats for both melting and freezing. It is NOT a signed
  latent enthalpy, so there is no "wrong sign" to fix in it; if the intent is latent heat of phase
  change, that functional is structurally the wrong one, sign aside.
- **One real code-vs-documentation inconsistency, present in both trees:** `MeltingBase` adds
  `+M*alpha*p'(phi)` to the residual (master `MeltingBaseNLFormIntegrator.tpp:149-162`), which
  under SLOTH's residual convention (`du/dt = -M^-1 RHS`) is `-M alpha p'` in the PDE, while the
  public manual (`Collab4Sloth/Documentation`, `PDEs/index.md:243-264`,
  `HowTo/Simple/index.md:369-377`) prints `+M alpha p'`. The two reconcile only via opposite phase
  conventions. With **phi = 1 = solid** (PoroMigration's convention: the tanh IC gives phi = 0
  inside the pore), the code's sign is physically right (hot => phi decreases => melting) and the
  manual's printed equation has the wrong sign.
- **PoroMigration's own T-equation latent term is physically correct.** The (since-deleted)
  `LatentPotential` integrator (recovered from `git show 2e1d49c^`, lines 346-371) computed
  `C (phi-phi_old)/dt` with `C = -dH_vap * rhos_tilde * xi` (`2D_amr/test1/main.cpp:377`), so the
  physical source is `S = +dH_vap * rhos_tilde * xi * dphi/dt`: evaporation (dphi/dt < 0, phi = 1 =
  solid) cools, condensation warms. Correct sign. Caveat recorded, not a sign error: the T-term
  coefficient lacks the `p'(phi)` weight that the mu-equation's `LatentConcentration` carries
  (`LatentConcentration.hpp:105`) -- a magnitude/interface-weighting simplification. The port's M-d
  source will carry the `p'(phi)` weight and say so.
- **Operational finding:** PoroMigration `main` @ `e284db7` still `#include`s the deleted
  `LatentPotential` integrator in every `tests/ThermalCoupling/*` main, so those tests do not
  compile as checked out, and its `src/` targets the post-#193 public-master API, not the local
  `sloth_trials` tree. The physics above was read from the git history (`2e1d49c^`) and the local
  sources; nothing in this port depends on the stale references.

The sign frozen into the port's `N_0` -- `+M p'(phi) rhos T (psi - psi_eq(T))` -- is the one the
local sources implement and the one that is physically right for phi = 1 = solid: on the hot side
`psi - psi_eq(T_hot) < 0`, so `dphi/dt < 0` (evaporation, the solid recedes); on the cold side
condensation; the pore migrates toward the hot face (G6).

## 3. Field layout, and why `rho` is evolved rather than `psi`

The solver carries three fields, in the framework's order (non-conserved first):

| index | field | kind | evolved in |
|---|---|---|---|
| 0 | `phi` | non-conserved | M-b onward |
| 1 | `T` | non-conserved, frozen | M-d (M-a/b: `L=N=0`) |
| 2 | `rho` | conserved | M-a onward |

`psi` is **not** a field. It is recovered algebraically from `(phi, rho, T)`, exactly as the
grand-potential models evolved `c` and recover `mu`, and it is exposed as
`derived_field("psi")` so the I/O layer can write it (`AGENTS.md`, "Derived fields go in the
same frames").

The alternative, evolving `psi` with the pointwise mass coefficient `1/(T chi(phi,T))` in front
of the time derivative, is not expressible here and would cost conservation:

1. `d psi/dt = (1/(T chi)) div(M_psi grad psi) + ...` is a time derivative multiplied by a
   pointwise function. The framework's diagonal symbols act on one field's own transform and the
   update is `A(k) uhat_{n+1} = ...`; there is no slot for a pointwise mask on the *state*, and
   putting `1/(T chi)` into a density would make it a spatial operator instead.
2. Conserving `psi` is not the same as conserving mass. The conserved quantity is
   `rho = rho(phi, psi, T)`; `psi`'s mean is not conserved even when mass is, because
   `rho_eq(phi,T)` moves. A scheme that conserves the wrong functional has to be checked on an
   integral it does not control.
3. The framework already has the precedent and the machinery: a conserved density with a flux
   hook (`DESIGN_THERMAL_FLUX_TRANSPORT.md`), and the flux's `k = 0` symbol is exactly zero, so
   conservation is structural rather than measured.

### 3.1 The constitutive law and its exact inverse

```text
rho(phi, psi, T) = p [ rho_s + T (psi - psi_eq(T)) / a_s ]
                 + (1-p) [ rho_v_eq(T) + T (psi - psi_eq(T)) / a_v ]
psi(phi, rho, T) = psi_eq(T) + (rho - rho_eq(phi,T)) / (T chi(phi,T))

a_v = R T / rho_v_eq(T)          a_s = k a_v          k = 1e4
chi = p/a_s + (1-p)/a_v
rho_eq(phi,T) = p rho_s + (1-p) rho_v_eq(T)
rho_v_eq(T)  = (p0 / RT) exp(-dH / RT)      p0 = exp(32.5081) Pa, dH = 6.17e5 J/mol
```

The inverse is exact, not linearised: the two branches are linear in `psi` with the same
`(psi - psi_eq)` factor, so `d rho/d psi = T chi` and `psi` follows in one division. This is the
whole reason the layout works, and G0 pins the round trip (in the non-dimensional set, where the
round trip is conditioned; see §9).

`psi_eq(T)` is the ideal-gas equilibrium potential / temperature,
`psi_eq = R [ ln(rho_v_eq N_A) + (3/2) ln(h^2 / (2 pi m k_B T)) ]`, evaluated the way
`PotUpdate.hpp:145-157` and `SolidGasPhaseChangeNLFormIntegrator.tpp:120-125` do (both write
`(...) * RT / T`, which is `R * [...]`; §11 records why that spelling is a trap).

### 3.2 The asymmetry the port preserves on purpose, and the one it creates

The AC source uses `d_rho = rho_s = 3.91e4` while the `rho` and `T` latent sources use
`d_rho = xi rho_s_tilde`, which the run line sets to `5e-6`
(`LatentConcentration(1, p.rhos_tilde, p.xi, ...)`, `main.cpp:450`, and
`latent_heat = -dH * p.rhos_tilde * p.xi`, `main.cpp:377`). The source file is explicit about why
the two are different: the AC's `rho_s` is physical, and `TestParameters.hpp:56` annotates
`rhos_tilde` as "fake rhos entering the mu eqn source". The mechanism that implements the split
is a **key collision**: both the AC parameters (`main.cpp:138`, `rho_0_s = p.rhos`) and the
concentration update's (`main.cpp:143`, `rho_vap_s = p.rhos_tilde`) are built with the key
`solid_phase_concentration`, so `ConcUpdate` reads `rhos_tilde` and the `SolidGas` integrator
reads `rhos` (`ConcUpdate.hpp:66-70`, `SolidGasPhaseChangeNLFormIntegrator.hpp:40-47`).
SLOTH is self-consistent in the scaled inventory: its concentration law and its `psi` source both
use `rho_s_tilde`, so the interface's jump in `rho` and the source that feeds it are the same
number.

The port keeps the AC's `rho_s` and the latent sources' `xi rho_s_tilde` (the run line's
inventory), which is the asymmetry the reference run has. It gives the two names distinct ones
(`rhos` for the AC source only, `rhos_tilde` for the mass/energy latent sources AND the
constitutive law's solid branch), because on the alouette side a shared key would be a silent
default rather than a loud one. RESOLVED (M-a close): the port's `rho_eq`/`rho_of` use
`rhos_tilde`, exactly what SLOTH's `ConcUpdate` reads through the key collision and what the
rho IC uses (`vapor_in_solid = rhos_tilde`, `main.cpp:141,300`), so the port's law and source
agree on the scaled inventory, like SLOTH's. The physical `rhos = 3.91e4` survives only in the
Allen-Cahn SolidGas driving force, as in the reference run. This also removes the double-precision
dynamic-range exposure: the `rho` field now spans `[rho_v_eq, rhos_tilde]`, about `8`, not `6e10`.
§11 item 1 is closed by this paragraph; G4's drift leg and G6's rate comparison remain the referees.

The `rhos_tilde = 5e-6` choice is also what makes the migration observable on a microsecond
window, and saying so keeps G6 honest. The mass sink at the interface is `xi rho_s_tilde`, an
order of magnitude above `rho_v_eq(2000 K) = 6.07e-7 mol/m^3`, so the quasi-steady
`v = J/(xi rho_s_tilde)` crosses the pore's radius in about `1.2e-4 s`; at the physical `rho_s`
the same bookkeeping gives about `1e6 s`. §9's G6 therefore compares a *ratio* of velocities
computed from the same bookkeeping, and an absolute Nichols-Sens comparison is a separate
configuration with its own dynamic-range decision.

## 4. Term-by-term spectral mapping

Every field gets `P_a = 1`, because `needs_gradients()` is true: the transport is a
variable-coefficient divergence, and `Model.h`'s `FieldDerivatives` block is the structural
reason (a product of two derivatives is a convolution). With `P = 1` the density path is a pure
pointwise assembly and the only implicit part is the diagonal `L`.

| field | term | hook | what it computes | reference split |
|---|---|---|---|---|
| `phi` | `lambda lap(phi)` | `linear_symbol(0)` | `L_0 = -M_phi lambda k^2` | none needed: this is the exact diagonal symbol of the AC operator |
| `phi` | `-W'(phi)` | `explicit_rhs` density | `-M_phi 2 omega phi(1-phi)(1-2phi)` | `P_0 = 1` |
| `phi` | `+M_phi p'(phi) rho_s T (psi - psi_eq)` | `explicit_rhs` density | pointwise in the three fields | `P_0 = 1` |
| `rho` | `div(M_psi grad psi)` | `has_flux(2)` + `flux_density` | `J_c = M_psi (psi_rho d_c rho + psi_phi d_c phi + psi_T d_c T)`, `d_c` from `d.d(a,c)` | `L_2 = -D_ref k^2` |
| `rho` | the split's explicit half | `explicit_rhs` density | `-D_ref lap(rho)`, which cancels `L_2` term by term | `P_2 = 1` |
| `rho` | latent source | `explicit_rhs` density | `p'(phi) xi rho_s_tilde (dphi/dt)` at the lagged rate | `P_2 = 1` |
| `T` | nothing (M-a, M-b) | none | `L_1 = 0`, `N_1 = 0`, `has_flux(1) = false` | none |
| `T` | `div(k grad T)` (M-d) | `has_flux(1)` | `J_T = k(phi) grad T` | `L_1 = -A k^2`, `A = (k_s+k_g) xi/(2 c)` style, to be fixed in M-d |
| `T` | `dH xi rho_s_tilde p' dphi/dt` (M-d) | `explicit_rhs` density | pointwise | as above |

Three details carry the design:

- **`D_ref = D_v/2 = xi * 5e-4 m^2/s`.** The effective diffusivity of the `rho` equation is
  `M_psi/(T chi)`, which runs from `0` (solid, `chi = 1/a_s`) to `D_v` (gas, `chi = 1/a_v`).
  The reference split's stability condition is `A >= a_max/2` (the mode amplification
  `(1 - dt k^2(a-A))/(1 + dt k^2 A)`, `AGENTS.md`), so the midpoint `D_v/2` is the *smallest*
  admissible `A` for this range. Any `A >= D_v/2` is safe; larger `A` buys margin at the price
  of more implicit dissipation. The midpoint is recorded as the choice because it is the
  documented one (Zhu/Chen/Shen/Tikare, and the M3b derivation), and G2 measures what the choice
  actually does.
- **The chain rule is the physics, not an implementation detail.** `psi_T grad T` is the term
  that carries the migration driving force: the equilibrium vapour concentration varies with
  `T`, so a frozen but non-uniform `T0(y)` produces a `grad psi` even when `rho` is uniform. It
  is therefore part of M-a, not an M-d item. `psi_rho = 1/(T chi)` and `psi_phi` follow from
  differentiating the declared law; they are written by hand once, in the model, and G1 compares
  the assembly against an independently transcribed closed form on a state where all three
  gradients are non-zero.
- **Dealiasing.** Every density and every flux component is transformed and 2/3-filtered before
  the `i k_c` multiply, per `DESIGN_THERMAL_FLUX_TRANSPORT.md` D3. The flux form does not need
  the filter for conservation (the `k = 0` symbol is zero for any flux), but it needs it for the
  accuracy of the pointwise product.

## 5. Periodic boundary conditions: the FEM to spectral translation

alouette is periodic-only, so `test1`'s boundary data is re-expressed rather than imposed. Each
piece has an exact periodic representation:

1. **`phi`, Neumann everywhere.** A no-flux condition is what periodicity gives. No change.
2. **`T`, Dirichlet `T_hot` at `y = 0` and `T_cold` at `y = ly`** (`main.cpp:164-166`), with the
   linear initial profile `T = T_ref - gradT (y - ly/2)`. This becomes a **frozen, smooth,
   exactly periodic `T0(y)` carried as field 1**: linear with slope `-gradT` across the pore
   region, and turned around by a `C^2` blend inside the solid collar so that `T0(0) = T0(ly)`
   and `T0'(0) = T0'(ly)`.
   The blend is not cosmetic. A sawtooth ramp (linear with a jump at the seam) has `1/k` Fourier
   coefficients; the spectral derivative at `y = 0 == ly` then spikes at `O(N)` (a Gibbs ring),
   and the 2/3 filter makes the spike *wider* rather than removing it. `T0` is used in M-c for
   `psi_eq(T0(y))` and in M-d for `grad T0` in the flux, so a seam artifact would contaminate
   exactly the quantity the gate measures.
   A useful consequence: the SLOTH boundary data on `psi` (`psi_eq(T_hot)` and `psi_eq(T_cold)`,
   `main.cpp:189-191`) and on `rho` (`rho_s_tilde`, `main.cpp:196-198`) is *exactly*
   `psi_eq(T0(y))` and `rho_eq(phi=1, T0(y))`. With a periodic `T0` the whole Dirichlet data set
   becomes a periodic field, so the port changes the representation and not the state the run
   starts from. The collar must therefore be pure solid (`phi = 1`) all the way to the seam, and
   the pore is centred at `(Lx/2, Ly/2)` with at least `R` of collar on each side.
3. **`x`, Neumann.** Becomes periodic. The geometry note follows from
   `TestParameters.hpp:33` (`center_x = 5.0e-5 = lx`) with Neumann in `x`: SLOTH's box holds a
   *half* pore whose centre plane is the right boundary. The periodic port uses a **centred**
   pore, with `2R <= Lx/2` so the collar between the pore and its periodic image is at least
   `R` (at `Lx = Ly = 1e-4`, `R = 2.5e-5`, the collar is exactly `R = 2.5e-5` on every side).
4. **The imposed-gradient alternative is reserved for M-d.** The M4 cell-problem mechanism,
   `J = k (grad T + E)` with the `k = 0` mode pinned to `E`, is the other way to hold a mean
   gradient in a periodic box. It is not used in M-a or M-b for two reasons: `T` does not move
   there, so a frozen profile is both cheaper and exactly the SLOTH state; and the `E` mechanism
   makes the mean gradient a *constraint* on the fluctuation, which changes the meaning of the
   mean temperature that the latent source feeds back into. M-d chooses between
   `T = T0(y) + theta(x,y,t)` (periodic `theta`, free mean) and the `E` form, and records why.

## 6. From AMR to a uniform grid

SLOTH resolves the interface with Kelly AMR on `phi`: `max_level = 4`, `nc_limit = 0`,
`pre_cycles = 4`, `elem_error = 1e-10` (`main.cpp:321-330`, `TestParameters.hpp:93-97`). The base
mesh is `nx = 10`, `ny = 20` over `lx = 5e-5`, `ly = 1e-4` (`TestParameters.hpp:88-91`), and the
diagnostics define the spacing as `lx/nx` (`TestParameters.cpp:196`), so `dx_base = 5e-6 m` and
four levels give

```text
dx_finest = 5e-6 / 2^4 = 3.125e-7 m,   eps / dx = 3.2
```

which is the "three cells across the interface" criterion the SLOTH runs rely on. alouette has
no AMR, so the port runs a uniform grid at that spacing and compares at the discretisation
level: SLOTH's far field is up to 16x coarser (the base mesh against the finest AMR level), and
that difference is numerical, not physical.

**Recommendation for the full SI case** (`Lx = Ly = 1e-4 m`, `R = 2.5e-5`, `eps = 1e-6`):

| grid | spacing | `eps/dx` | role |
|---|---|---|---|
| 320 x 640 | `dx = 3.125e-7`, `dy = 1.5625e-7` | 3.2 | production: `x` from the `eps/3` criterion, `y` (the gradient direction, where G5 measures a slope) at twice the resolution |
| 320 x 320 | `dx = dy = 3.125e-7` | 3.2 | smoke grid, square cells |
| 448 x 896 | `dx = 2.232e-7` | 4.5 | the grid-convergence partner |

Two r2c facts apply, both from `docs/DESIGN_R2C.md`, and they are the reason the numbers above
are quoted per axis:

- the stored half spectrum is `Nx/2 + 1 = 161` modes along `x`, so a 320 x 640 grid is
  `161 x 640` in spectral space and the spectral L2 weights are 1 at `kx = 0` and at the Nyquist
  column `kx = 160`, 2 elsewhere (never double the Nyquist column);
- the 2D rank ceiling is `min(Ny, Nx/2 + 1) = 161`, so `np <= 161` here. A decomposition that
  tries more is refused before any plan is built (`m2.rank_ceiling_refused`).

One resolution risk is recorded rather than hidden. At `Nx = 320` the 2/3 dealias keeps
`k <= (2/3) pi/dx = 6.70e6 m^-1`, i.e. the shortest retained wavelength is `9.4e-7 m = 0.94 eps`.
The relaxed `tanh(2x/eps)` profile still carries about one percent of its spectral amplitude at
that cut, so the interface energy is expected to move slightly between 320 and 448; §9's G4
records it as a gold sample on both grids instead of a single number on one.

## 7. Time stepping and the stability numbers

The committed SLOTH step is `dt = 1e-9 s` (`TestParameters.hpp:30`), with `tend` equal to `dt`
by default (a one-step smoke test) and `1e-6 s` on the run line.

**The `phi`-`rho` pair is stiff, and the linearisation says in what way.** At a uniform state
`(phi, rho = rho_eq(phi,T))` the two equations linearise to

```text
d(dphi)/dt = -a c dphi + a drho
d(drho)/dt = b d(dphi)

a = M_phi p' rho_s / chi          (the AC's response to rho)
c = p' (rho_s - rho_v_eq)         (the slope of the declared rho_eq, about p' rho_s)
b = p' xi rho_s_tilde             (the rho source's d_rho)
```

The determinant is zero for every `(a,b,c)`, because the second equation is the first's rate
multiplied by `b`: one eigenvalue is `0`, so `phi` has no independent dynamics and relaxes to the
quasi-steady `dphi = drho/c`. The other eigenvalue is `-a(c - b)`, and it is the `phi`
self-relaxation at fixed `rho`:

```text
|a c|    = M_phi p'(phi)^2 rho_s (rho_s - rho_v_eq) / chi
loop gain a b = M_phi p'(phi)^2 rho_s (xi rho_s_tilde) / chi
```

Evaluated at `phi = 1/2` (`p' = 1.875`) in the gas (`chi = 1/a_v`, `a_v = 2.74e10`,
`chi = 3.65e-11`) with `M_phi = 0.125`:

```text
|a c|   = 0.125 * 1.875^2 * 3.91e4 * 3.91e4 / 3.65e-11 = 1.8e19 s^-1
a b     = 0.125 * 1.875^2 * 3.91e4 * 5e-6   / 3.65e-11 = 2.35e9 s^-1   (1/ab = 4.3e-10 s)
```

The two numbers are different objects and the difference is the whole point of §3.2. `1.8e19` is
the rate at which `phi` snaps to the local equilibrium at fixed `rho` **when the law's solid
concentration is the physical `rho_s`**: at `dt = 1e-9` the product `dt |a c|` is `1.8e10`, so no
explicit treatment of that self-term can work and substepping does not rescue it. `2.35e9` is the
*loop gain*, the rate at which the `rho` source feeds back into `phi`, and `4.3e-10 s` is its
inverse. It is also exactly the relaxation rate of a law whose solid concentration is
`rho_s_tilde` (then `c = b`, the pair is nilpotent, and the only rate is `|a c| = a b`), which is
SLOTH's configuration (its `ConcUpdate` reads `rho_s_tilde` through the shared key) and the
configuration in which `4.3e-10 s` is the right explicit limit. RESOLVED at the M-a close: the
port's law uses `rhos_tilde` (§3.2), so the port's stiffness IS the loop gain `2.35e9 s^-1`, and
at the reference `dt = 1e-9 s` about four substeps (`set_substeps(4)`) bring the explicit mode back
inside the Euler bound. The remaining M-b treatment options, in case a stiffer configuration is
ever wanted:

- **a constant negative shift in `L_0`** (the reference-split trick: add `-A phi` to the density
  and `-A` to the symbol), with `A` of the order of the local `|a c|`, which makes the
  relaxation implicit while leaving the residual explicit. This is the cheapest option and the
  first to try for a `rho_s`-in-the-law variant.
- **a local `phi`-`rho` equilibrium solve** inside the density path, which is the physical
  statement that `phi` is slaved.

`S_phi` cannot help with either rate, and the record is worth keeping. The house's own algebra
(`docs/DEVELOPMENT_PLAN.md` §5, `G - 1 = -dt lambda / (1 + dt (S + lambda))`) says `S` shrinks
the nonlinear term's *relative* weight. For a decaying explicit mode the per-step factor is
`1 - dt lambda/(1 + dt S)`, which approaches 1 from below as `S -> inf`: `S` removes damping and
never adds any. `AGENTS.md` says the same in one line; this note records it here so that nobody
reaches for `S` as a switch on this model.

The linearisation, with its sign, trace and determinant checks, is the first M-b deliverable;
`AGENTS.md`'s thermal section records a sign error in an `A11` that nearly flipped a verdict.

**Thermal relaxation times** (M-d, and the justification for the frozen `T`):

```text
alpha_s = k_s / c_s = 2.25 / 3.87e6 = 5.8e-7 m^2/s
alpha_g = k_g / c_g = 0.63 / 1.42e2 = 4.4e-3 m^2/s   (4.5e-3 at 1.41e2; see D-8)
```

The Fourier number over the run separates the two phases cleanly. At `t = 1e-6 s` and `R =
2.5e-5 m`:

```text
solid:  Fo = alpha_s t / R^2 = 9.3e-4
gas:    Fo = alpha_g t / R^2 = 7.1
```

The solid's thermal field is static over the whole run (a tenth of a percent), while the gas
equilibrates seven times over. Freezing `T` in M-a and M-b is therefore a physical statement
about this configuration, not a numerical dodge, and it is the same statement SLOTH's tests 2
and 4 make by solving `T` in steady state (`tests/tests_description.md`). It also sets M-d's
real content: the gas diffusion time across one cell at `dx = 3.125e-7 m` is
`dx^2/alpha_g = 2.2e-11 s`, so a transient `T` at `dt = 1e-9 s` must be implicit by a factor of
about 45, and that is the M-d design question.

## 8. Decisions log

**D-1. `p(phi)` is not clamped.** `p` is a polynomial with `p(0)=0`, `p(1)=1` and
`p'(0)=p'(1)=0`, so it leaves `[0,1]` only where `phi` does. SLOTH clamps it in most places
(`Susceptibility.hpp:78`, `PotentialMobility.hpp:113`, `ThetaPsi.hpp:88`,
`TwoPhaseConductivity.hpp:96`, `TwoPhaseHeatCapacity.hpp:88`, `ConcUpdate.hpp:176`) and *not* in
others (`ConcUpdate.hpp:199` uses the unclamped `p_phi` for the mixture weights), which is
SLOTH's own inconsistency. A clamp breaks `C^1` at the crossing, and the model differentiates
`p` twice (the `psi_phi` chain rule), so a clamp kink becomes a spectral spike. The port uses
`p` unclamped everywhere. The consequence is nil inside `[0,1]`, and outside it the run has a
different problem than a clamp can hide.

**D-2. The latent rate is lagged.** The `rho` source is `p'(phi) xi rho_s_tilde (dphi/dt)`, and
the model interface has no `u_old` (`Model::explicit_rhs` sees the current fields and their
derivatives), so the lag is structural, not a choice: the model reuses its own `N_0` evaluated
at the same stage, i.e. `dphi/dt = L_0 phi + N_0`, which is the rate the scheme is about to
apply. This is exact in the limit of small `dt` and first-order otherwise; G3's bookkeeping
identity is written against this same lagged rate so the check and the code agree by
construction (`AGENTS.md`: "the reference must be derived from the same bookkeeping as the thing
measured").

**D-3. `evolve_temperature` is refused in M-a.** The model exposes no on/off switch for `T`.
Field 1 exists with `L_1 = N_1 = 0` and `has_flux(1) = false`, so the update is the identity to
roundoff (the forward and inverse transforms do not cancel bit-exactly) and the field is carried
for output, checkpoint, and the M-d layout without a change in field indices. A switch that
silently turned the `T` equation on would make every M-a and M-b gold number depend on a flag.
Transient `T` is M-d, with its own design paragraph (§5 item 4, §7's Fourier numbers).

**D-4. `W(omega)` carries no 1/4, and the `(lambda, omega)` pair is ported verbatim.** Verified
at the source: `W::F` is `pow(x,2) * pow(1-x,2)`
(`kernel/src/Coefficients/CommonCoefficients.cpp:46`), the gradient energy is
`0.5*dot(x,x)` (`:313`), and the AC weak form takes `lambda` from `GlossaryType::Capillary`
together with `W'` from `GlossaryType::FreeEnergy`
(`kernel/include/Integrators/AllenCahnNLFormIntegrator.tpp:178-187`, `:368-380`). The
consequence, derived from that same bookkeeping and not from a textbook pairing: for
`F = integral [ W + (lambda/2)|grad phi|^2 ]` with `(lambda, omega) = (3 sigma eps/2,
12 sigma/eps)`, the equilibrium profile is exactly the coded initial condition
`phi = 1/2 (1 + tanh(2(r-R)/eps))`, the two energy halves are equal (`integral W dx =
integral (lambda/2) phi'^2 dx = sigma/2`), and the interface energy is **`sigma`** per unit
area (the model header records the same pairing,
`include/alouette/models/PoreMigration.h:114-116`). The `1/4` well, which is what the house's own
JSON fixtures use (`free_energies/double_well_ch.json`: `(phi**2 - 1)**2 / 4`), would give
`sigma/2` at the same `omega`; doubling `lambda` would give `2 sigma`. Both slips are one
character wide, which is why the number is written here and measured in G4. The port takes the
pair verbatim and does **not** renormalise `sigma`.

**D-5. `rho` is evolved and `psi` is inverted.** Argued in §3.

**D-6. The frozen `T` profile is smooth and exactly periodic.** Argued in §5.

**D-7. The two concentration differences get different names.** Argued in §3.2. The port's
parameters are `rhos` (AC SolidGas driving force only, `3.91e4`) and `rhos_tilde` (constitutive
law's solid branch AND the mass/energy latent sources, `5e-6` on the run line), matching what
SLOTH's key collision actually wires up.

**D-8. The operative `c_g` is `1.42e2`, not `1.41e2`.** `test1` builds `TwoPhaseHeatCapacity()`
with its defaults (`main.cpp:374`), so the coefficient in force in the reference run is `1.42e2`
(`TwoPhaseHeatCapacity.hpp:59`); `TestParameters.hpp:68`'s `1.41e2` is never read by any SLOTH
coefficient. The port's parameter struct therefore defaults `cp_g` to `1.42e2` (changed from the
`TestParameters` spelling at the M-a close); a silent choice here would move `alpha_g` by 0.7
percent and nobody would look.

## 9. Gates

Names are the ctest entries. "Roundoff" means a bound at `1e-14` relative unless the state's
own scale makes a different one defensible, and each check prints a `GOLD` line with the
computed and reference numbers (`AGENTS.md`, "Gold samples").

| gate | stage | the check | the reference | the tolerance | status |
|---|---|---|---|---|---|
| **G0** `pore_migration.constitutive` | M-a | the callables at the SLOTH coefficient set (`rho_vap_eq(2000 K)`, `a_vap`, `psi_eq`, `dpsi_eq/dT`, `omega`, `lambda`, `W(0.3)`, `rho_eq(0.3, 2000)`, `chi(0.3, 2000)`), then the `rho -> psi -> rho` round trip in BOTH the non-dimensional and the SI sets, then the three `psi` partials against central differences, then the constructor's refusals | closed forms of §3.1 transcribed by hand from the source expressions, not generated; the SLOTH numbers recomputed from `p0`, `dH`, `T_ref` | the factory values at roundoff; the non-dimensional round trip at `1e-12`; the SI round trip RECORDED as a max error and bounded one-sided (`d rho/d psi = T chi ~ 1e-8` against `rho ~ 1e4` loses a dozen digits, so pinning it would test the arithmetic, not the algebra); the partials at the finite-difference truncation | **green** |
| **G1** `pore_migration.kernel_vs_callable` | M-a | the model's `explicit_rhs` (`N_0`, `N_1`, `N_2`) and `flux_density` on a NON-UNIFORM state (a `phi` ramp crossed with a `rho` ramp and a `T` ramp, so `psi_rho`, `psi_phi` and `psi_T` are all live) against a hand-transcribed `div(M_psi grad psi)`; then the flux's teeth: drop `psi_phi` and `psi_T` in turn and require the flux to move | the closed form, transcribed by hand from §2.2 and §3.1, not generated | the densities and the flux components to roundoff on their own scale; each dropped chain-rule term must move the flux by at least one percent (the check records both shares, so a state that made one term negligible cannot pass silently) | **green** |
| **G2** `pore_migration.psi_diffusion` | M-a | the `rho` diffusion in the frozen-`phi` limit: the scheme's per-step factor against `R(k) = (1 - dt k^2 (D_eff - A))/(1 + dt k^2 A)`, then a `dt`-halving convergence leg, then the same step against the continuum at `dt/2` | the scheme's OWN amplification factor (same bookkeeping, `AGENTS.md`) and the analytic decay | `R(k)` at `1e-12`; the convergence ratio near 1 order; the continuum leg RECORDED as a gap and bounded two-sided (no mode anti-damps above 1) | **green** |
| **G3** `pore_migration.conservation` | M-b | 100 steps of the coupled relaxation: the one-step identity `mean(rho)^{n+1} - mean(rho)^n = dt * mean(source)` with the flux term structurally zero; the integral of the latent source against `d_rho * (phi^{n+1} - phi^n)` | the model's own bookkeeping (D-2's lagged rate), plus the structural `k = 0` property of the flux divergence | `1e-14` relative to the mean for the transported half; the source bookkeeping exact to the same order | **green** (2026-11-10: with the reference half disabled the flux divergence is the only surviving term, and the frozen-`phi` k = 0 drift is 0.0 over 100 steps; the coupled drift `-7.52e-5` is accounted for by the accumulated source `-7.5196e-5` to `1.5e-12` relative, and the source against `d_rho Delta phi` agrees to `1.9e-5`) |
| **G4** `pore_migration.equilibrium` | M-b | three legs: (i) a uniform state with `rho = rho_eq(phi,T)` and `psi = psi_eq(T)` does not move over 100 steps; (ii) a relaxed `tanh(2x/eps)` interface with `psi = psi_eq` does not drift; (iii) the relaxed profile's interface energy is sampled on 320 and 448 as a `GOLD` line | (i) the initial state; (ii) translation invariance + symmetry about `Ly/2` in a single 200-step window; (iii) the `sigma` derived in D-4 from the ported functional | (i) `1e-12` relative; (ii) drift and offset `<= 1e-13`; (iii) 2% at 320, tightened to 2e-3 at 448, the refinement trend asserted (448 error < 320 error), the two-grid spread recorded, and the value defended against D-4's `sigma` (the factor-2 slips of D-4 are the expected failure modes) | **green** (2026-11-10: the uniform state is bit-frozen; the laminate centroid drift is exactly `0` at the `1e-13` pin -- the first run's apparent `1.055e-6` shift was an unpaired-endpoint artifact of the centroid quadrature (the periodic seam node `gj == 0` weighted at `y = 0` instead of the trapezoidal `Ly/2`; fixed in `strip_centroid`, oracle-reviewed); the flux at `psi = psi_eq` is `4.0e-16`; the interface energy is `12.6146` at 320 (`3.8e-3`) and `12.5690` at 448 (`2.1e-4`) against `2 sigma Lx = 4 pi = 12.5664`) |
| **G5** `pore_migration.conduction` | M-d | a frozen quasi-steady `T` across a two-phase slab, then across the pore: the slope ratio between the gas and the solid on either side of the interface | `k_s/k_g = 2.25/0.63 = 3.571`, from flux continuity `k_s grad T_s = k_g grad T_g` | 2 percent at the finest grid, with the convergence trend from the coarser grid recorded (the diffuse interface and the spectral discontinuity both contribute) | open |
| **G6** `pore_migration.migration` | M-c | the pore's centre-of-mass displacement per unit time under the frozen `T0(y)`, its direction, and its ratio to the quasi-steady evaporation/condensation velocity `v* = J/d_rho_mass` computed from the same constitutive law | the direction: up the gradient, i.e. toward the hot face (evaporation on the hot face, condensation on the cold face); the rate: `v*` from the model's own bookkeeping, with the Nichols-Sens closed form as the envelope | direction exact (a sign, no tolerance); the ratio to `v*` pre-registered in M-c, and the absolute Nichols-Sens comparison only in the physical `rho_s` configuration (§3.2, §11) | open |

G0, G1 and G2 are the M-a set and are green; G3 and G4 are the M-b set and are green. G6
closes M-c, G5 closes M-d. Nothing in this table is recorded as passed without a check behind
it.

## 10. File map and milestone plan

**M-a, implemented:**

| file | content |
|---|---|
| `include/alouette/models/PoreMigration.h` | `PoreMigrationParams` (the SI set of §2.1, the two constants `gas_constant`/`avogadro`/`planck`/`molar_mass_uo2`, `thickness`, `sigma`, `mobility`, `stabilization`, `diffusivity_vapor`, `xi`, `curvature_ratio`, `rhos`, `rhos_tilde`, `p0`, `evap_enthalpy`, `q_order`, the M-d thermal block, `evolve_temperature` and the `reference_diffusivity_rho` sentinel) and the `PoreMigration` class: fields `(phi, T, rho)`, `needs_gradients() == true`, `has_flux(2)`, the derived-field keys `psi`, `mu`, `T`, `rho_eq`, `chi`, and the two factories `sloth_parameters()` and `nondim_parameters()` |
| `src/models/PoreMigration.cxx` | the pointwise thermodynamics (`rho_of`, `psi_of`, the three `psi` partials by the implicit function theorem, `psi_eq`, `dpsi_eq/dT`, `a_vap`, `a_sol`, `chi`, `rho_eq`, `potential_mobility`, `reference_diffusivity_rho`), the symbols, the density path, the flux path, the `p` and `W` callables, and the collective-safe per-cell refusals |
| `src/CMakeLists.txt` | the new source in the hand-written list (`models/ThermalPhaseField.cxx` style) |
| `tests/test_pore_migration.cxx` | the three M-a gates in one binary; `argv[1]` selects `constitutive`, `kernel_vs_callable` or `psi_diffusion` (default: all three) |
| `tests/CMakeLists.txt` | the three ctest entries `pore_migration.constitutive`, `pore_migration.kernel_vs_callable`, `pore_migration.psi_diffusion` |

**M-b, implemented (2026-11-10):**

| file | content |
|---|---|
| `tests/test_pore_migration_relax.cxx` | the three M-b gates in one binary; `argv[1]` selects `conservation`, `equilibrium` or `linearisation` (default: all three) |
| `tests/CMakeLists.txt` | the three serial ctest entries `pore_migration.conservation`, `pore_migration.equilibrium`, `pore_migration.linearisation` (`TIMEOUT 600`) |

The measured outcomes, every one of them reproduced as a `GOLD` line by the gates (the numbers
below are the design-time measurements; the `GOLD` lines printed by a run are the authoritative
ones):

- **G3.** The frozen-`phi` structural leg disables the reference diffusivity so the flux
  divergence is the only surviving term, and moves `mean(rho)` by `0.0` over 100 steps (the
  divergence's `k = 0` is exactly zero, with no roundoff path from the density to hide behind).
  The coupled leg's drift `-7.52e-5` is accounted for by the accumulated model
  source `-7.5196e-5` to `1.5e-12` relative, and the source against `d_rho Delta phi` agrees to
  `1.9e-5` relative (D-2's lag is first order, as stated there).
- **G4.** The uniform `(phi, rho) = (1/2, rho_eq)` state is bit-frozen over 100 steps. The flat
  laminate's centroid drift over 200 steps is exactly `0` at the `1e-13` pin -- the first run's
  apparent `1.055e-6 Ly` shift was an unpaired-endpoint artifact of the centroid quadrature
  (the periodic seam node `gj == 0` was weighted at `y = 0` instead of the trapezoidal
  `Ly/2`), fixed in `strip_centroid` and oracle-reviewed 2026-11-10; no migration without a
  gradient. The concentration flux on the initial state, with analytic derivatives, is
  `4.0e-16` -- the implicit-function cancellation
  `dpsi_drho d rho_eq/d phi + dpsi_dphi = 0`, which no M-a gate exercised. The interface energy
  after 300 steps is `12.6146` at 320 (`3.8e-3`, tol 2%) and `12.5690` at 448 (`2.1e-4`, tol
  2e-3) against `2 sigma Lx = 4 pi = 12.5664`, with the refinement trend asserted (448 error <
  320 error); the two-grid spread `3.62e-3` is DESIGN section 6's dealias-band prediction.
- **The linearisation.** At `phi = 0.1` (the gas well, `p' = 0.243`, so the coupling is live)
  the finite-difference Jacobian of the model's own `explicit_rhs` matches the closed forms
  built from the model's callables to `1e-8`, with `lambda = -4.508e-4` and `-220.62`: stable,
  and it pins the sign, the trace and the determinant. At `phi = 1/2` the state is stationary
  but UNSTABLE: `lambda = +247.41` and `0` (`p''(1/2) = 0` makes the pair nilpotent), recorded
  as the positive control. Both invariants (`trace = sum lambda`, `det = product lambda`) are
  checked.

Three decisions were forced by measurement, and they are recorded here as well as in the code.

- **`dt = 0.02` is outside the stability bound.** The `phi` equation treats `-M W'(phi)`
  explicitly and `max W'' = 2 omega = 480` in the non-dimensional set, so the explicit bound is
  `dt < 2/(M 2 omega) = 4.2e-3`. The gates use `dt = 1e-3` for the coupled relaxation and
  `1e-4`/`5e-5` for the interfaces. No `S` is added: `S` weakens the linear damping and cannot
  raise this bound (section 7).
- **G3's coupled leg runs a smooth, band-limited state, not a pore.** The solver evaluates the
  model on the DEALIASED state copy. At the factory `thickness = 0.05` an interface is
  under-resolved on every affordable grid, the 2/3 filter moves `phi` by up to `9.6e-2`
  (measured at 128^2), and `1/chi` amplifies that into `|psi - psi_eq| ~ 659` with a spurious
  flux `|J| ~ 3.7`. The coupled explicit system with an interface is then stable only for small
  `dt`, and the window narrows as the grid refines (measured: a 128^2 laminate blows up inside
  200 steps at `dt = 2e-5`; a 256^2 pore survives `dt = 2e-4` for 100 steps but not `5e-4`),
  while `rho` leaves its physical range on the way. The bookkeeping identity needs a state the
  model sees unchanged, so G3 uses a smooth wave inside the gas well (all modes far inside the
  2/3 band); the interface is G4's object. Section 11 item 9 records the interaction as OPEN for
  M-c.
- **The uniform barrier state is stationary, not stable.** `W'(1/2) = 0` freezes it (G4 leg i),
  but `W''(1/2) = -omega` makes its linearisation positive. Section 7's 2x2 kept only the
  coupling terms and omits the `-M W''` entry; the linearisation gate pins both signs so the
  omission cannot turn into a stability claim.

**M-c, migration:** the periodic `T0(y)` builder (a small header, or a function on the model),
`tests/test_pore_migration_migration.cxx` (G6),
`tests/test_pore_migration_rank_invariance.cxx` (`np` 1, 2, 4, bit-exact per the M4/M5 pattern),
`examples/16_pore_migration/{README.md,pore_migration.cxx,pore_migration.py}`, a
`pore_migration_run` CLI command in its own TU (the `fission_gas_run` precedent), and the Python
binding. The example writer follows `OutputSeries` and inherits the two traps `AGENTS.md` names:
the heFFTe r2c forward clobbers a live real input (the backend stages it, and the example must
not bypass the backend), and `Field::host(i,j)` throws on a 3D field, so a 2D example with
`Nz = 1` is the only place the 2-argument form is legal.

**M-d, transient temperature:** `tests/test_pore_migration_thermal.cxx` (G5), the `T` equation's
symbols and flux on field 1, and the stability decision for `c(phi) dT/dt`. The flux form is the
one to reach for (`J_T = k(phi) grad T`), with `A` from the reference split and `k(phi)`
interpolated by `p`, which is the same interpolation that carries the
`ThermalPhaseField` conductivity, so the machinery exists.

## 11. Open items and risks

1. **RESOLVED at the M-a close: the law's solid concentration is `rhos_tilde`, not `rho_s`.** §3.2.
   SLOTH's `ConcUpdate` receives `rho_s_tilde` through the shared `solid_phase_concentration` key
   (`main.cpp:143`), and the rho IC uses `vapor_in_solid = rhos_tilde`, so SLOTH's law and its
   latent source agree on the scaled inventory; the port now transcribes that exactly
   (`rho_eq`/`rho_of` use `rhos_tilde`; the physical `rhos = 3.91e4` survives only in the AC
   SolidGas driving force, as in the reference run). This also removes the double-precision
   exposure: `rho` spans `[rho_v_eq, rhos_tilde]`, about `8`, not `6e10`, and the §7 stiffness
   drops from `1.8e19` to the loop gain `2.35e9 s^-1`. G4's drift leg and G6's rate comparison
   remain the physical referees.
2. **The `mu`-versus-`psi` bookkeeping.** SLOTH's `psi` field stores `mu/T`, and three
   expressions spell the equilibrium value as `(...) * RT / T`
   (`ConcUpdate.hpp:193`, `PotUpdate.hpp:155`, `LatentConcentration.hpp:119`,
   `SolidGasPhaseChangeNLFormIntegrator.tpp:123-125`). That evaluates to `R * [...] = mu_eq/T`,
   which is correct, but it *reads* as `mu_eq`; a port that copies it as `mu_eq` and then divides
   by `T` again produces a `T^2` error in the driving force, which is a plausible-looking factor
   rather than a crash. The port defines `psi_eq(T)` once, names it `psi`, and states in the
   header that no `mu` exists in the model. Separately, the `mu_dep_*` branches (all off by
   default) are inconsistent among themselves: `PotentialMobility::F` divides by `R` in the
   `mu`-independent branch (`:125`) and by `RT` in the dependent one (`:123`). The port refuses
   to enable them, and if a `mu`-dependent variant is ever wanted it gets its own derivation.
3. **The `psi_T grad T` term is the migration mechanism, not a correction.** A reader who defers
   it to M-d will find M-c has no driving force. It is written in M-a and pinned by G1's
   non-vacuity measure.
4. **The r2c and `host(i,j)` traps reach the example directly.** The example writer in M-c must
   go through `OutputSeries` and the backend, never a raw `forward` on a live field (the heFFTe
   2.4.1 clobber, `fft.r2c_input_preserved`) and never `host(i,j)` on a field with `Nz > 1`.
5. **Periodic images set a floor on G6's rate comparison.** With the pore at `Lx/2` and
   `2R = Lx/2`, the pore is `R` away from its own image, and the vapour field around it sees the
   periodic lattice. The rate comparison therefore needs either a ratio between two box sizes or
   a pre-registered tolerance that accommodates the image; a single-box absolute number is not
   defensible.
6. **The interface energy has a zero margin in the dealias band.** §6's numbers (`k_cut` at
   `0.94 eps`) mean the G4 gold sample is expected to move a little between 320 and 448. It is
   recorded on both grids for that reason, and a single-grid value is not a pin.
7. **RESOLVED at the M-a close (item 1): the port's stiffness is the `2.35e9 s^-1` loop gain.**
   §7. With the law on `rhos_tilde`, `set_substeps(4)` at `dt = 1e-9 s` suffices for the explicit
   `phi`-`rho` mode. A `rhos`-in-the-law variant would instead need a constant negative shift in
   `L_0` or a local equilibrium solve; substepping closes neither at `1.8e19`. The
   linearisation's sign, trace and determinant checks remain the gate (`AGENTS.md`: a sign error
   in `A11` nearly flipped a verdict). `S_phi` cannot help either rate (§7): `S` shrinks the
   damping factor, it never adds it.
8. **The `c_g` number has two values in the source tree.** §8 D-8 records which one is in force.
   The port's parameter struct makes the choice explicit, which is the only durable fix.
9. **OPEN (2026-11-10, from the M-b gates): the dealiased state and the constitutive
   inversion.** The solver evaluates the model on the 2/3-filtered state, and the two-parabola
   inversion amplifies the filter's error by `1/chi` (up to `1e4` near `phi = 1`): at the
   factory `thickness = 0.05` the filtered state sits `~176` (320^2) to `~659` (128^2) off
   `psi = psi_eq`, with a spurious flux `|J| ~ 1.6-3.9` at the interface. It does not move the
   M-b gates (G3 runs a band-limited state; G4's centroid is symmetry-protected and the energy
   is recorded on two grids), but M-c's migration rate lives on exactly this flux and must
   quantify it before G6 is pre-registered. Related: §7's linearisation omits the `-M W''`
   term; the M-b linearisation gate pins both of its signs (the gas well stable, the barrier
   top unstable), so the omission cannot become a stability claim.
