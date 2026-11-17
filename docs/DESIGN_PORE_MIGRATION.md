# The pore-migration port: M-a design note

**2026-11-13 amendment — potential-primary frozen-temperature path.** By user
direction the formulation investigated in
[`PORE_ONSET_2026-11-12.md`](PORE_ONSET_2026-11-12.md) is integrated into
`PoreMigration.cxx`. `PoreMigrationParams.evolve_potential=true` selects
phi/T/psi (2D, frozen periodic T, q_order=5 only); false preserves phi/T/rho and the
original arithmetic. The reference equation is used directly:
`C psi_t + b phi_t = div(M grad psi)`, with `C=T chi` and unchanged `b`.
Its split is `div((M/C) grad psi) + M grad C.grad psi/C^2 - (b/C) phi_t`,
plus the existing implicit reference and its explicit subtraction. Filtering
is unchanged. Transient/affine T and global 3D are refused; rho is derived.
The supplied model communicator coordinates refusals. Checkpoints use the
distinct name `pore_migration_potential`; old rho checkpoints are not
reinterpreted. Example 17 defaults to this mode and offers
`--formulation density` for the old path; other callers keep their defaults.
The linked note records the two-mesh 200 ns evidence, the measured balance
defect, early temporal refinement, remaining long-time temporal/physical
validation gaps, and the bit-exact core-vs-prototype promotion checks. The
historical status/limitations below apply to the original density-primary
path unless explicitly stated otherwise.

**Status:** M-a implemented (gates G0, G1 and G2 green); M-b implemented (G3 and G4 green);
M-c implemented and closed after the fix-9 review round: G6 (the migration direction in both
signs of `d psi_eq/dT`, the gradient-flipped parity control, the recorded kinetic-rate signal,
the np 1/2/4 rank invariance, the CLI, `pore_migration.si_stability` and the new
`pore_migration.transform` gate) is green. fix-9 corrected the `psi`->`rho` transformation (the
source is now `(rho_phi - b) d_t phi` with the full phase rate including `M lambda lap phi`, and
`M_psi` clamps `q`), which makes the `phi`-`rho` coupling restoring instead of growing (§11 item
9); the SI drivers are re-pinned to `dt = 1e-12 s` / 4 substeps because the residual refusal is
a fixed-time IC transient, not a step bound (§11 item 9). Verified 2026-11-10 at `d3de8b4`: all
13 `pore_migration.*` gates green and the full default suite 217/217. **fix-10 (committed as
`a4c6725`)** replaces the source's equilibrium-only slope with
the FULL fixed-`psi` derivative `rho_phi = rho_eq_phi + C_phi (psi - psi_eq)`, exposed as the
model's `rho_phi` callable; the `C_phi (psi - psi_eq)` term is not optional, and §11 item 9
records what it moves. The ora-7 review of `a4c6725` accepted the implementation (the source is
the exact faithful transform; transform gate residual 1e-16 relative) and its five
documentation corrections are applied in this commit. **M-d (transient temperature) is
implemented and oracle-reviewed (2026-11-11)**: the design review (ora-1, two rounds,
APPROVE-WITH-CHANGES both times, every amendment folded before any code moved) and the
implementation review (ora-2). The `T` equation carries the reference split, the flux hook
and the latent source; the concentration equation gains the `(rho_T - theta_ref) d_t T`
source of the reference's `TemperatureTimePotential` — the term the first M-d design draft
MISSED and the design review caught. **The affine held-gradient mode (§11 item 10) is
implemented and measured (2026-11-11)**: the caller-owned `PoreGeometryLayout` lets a COUPLED
run hold a mean gradient, with every thermodynamic quantity evaluated at the physical
`Theta = T_periodic - imposed_gradient (y - Ly/2)` and the `psi_T E` term in the concentration
flux; the frozen and `E = 0` paths are byte-identical. The `pore_migration.*` family is 33
entries, all green (20 serial + 13 mpi), and the full default suite was 226/226 (154 serial +
72 mpi) at the M-d close, before phase 1 and the subsequent eleven additions (refined
filter, SI window scan, loading, and the eight affine entries); G5's laminate slope ratio is
measured at 1.1e-7 relative against `k_s/k_g`. The seam gate's original full-interface budget
CLAIM is UNRESOLVED (its matched-time numbers are explicitly amended regression checks, §9
G9); the affine refusals include the GLOBAL dimension rule and are pinned by two MPI
regressions (§11 item 10). §9 is the gate table, §10 the file map and the milestone
plan, §11 the open items.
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
| `src/Coefficients/LatentConcentration.hpp:104-128` | `p'(phi) * xi*rho_s_tilde`, `p'(phi) = 30 phi^2 (phi-1)^2` | `b`, the latent source of the reference's potential equation |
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
drho/dt = div( M_psi(phi,T) grad psi ) + (rho_phi - b) (dphi/dt)
rho_phi = d rho / d phi at FIXED psi = rho_eq_phi + C_phi (psi - psi_eq)
rho_eq_phi = p'(phi) (rhos_tilde - rho_v_eq(T))     (the clamped law's equilibrium slope)
C_phi       = T d chi/d phi = T p'(phi) (1/a_s - 1/a_v) = p' rho_v (1/k - 1)/R < 0
b           = p'(phi) xi rho_s_tilde
```

so

```text
L_2 = -D_ref k^2
N_2 = -D_ref lap(rho) + (rho_phi - b) (dphi/dt lagged)
P_2 = 1
flux J_rho,c = M_psi (d psi / d x_c)
```

with `psi = psi(phi, rho, T)` from §3, and `dphi/dt` the *lagged* rate (§8 D-2). `M_psi` is
`(1-q(phi)) D_v rho_v_eq(T) / R` with `q` the clamped `PotentialMobility` interpolation and
`D_v = xi * 1e-3 m^2/s`, which is exactly `D_v * d rho_v / d psi` for the two-parabola law, i.e.
the coefficient is not an extra modelling choice: it follows from the law.

**Where the source comes from, and the one approximation kept (fix-9, fix-10).** SLOTH evolves
the potential, `C d_t psi + b d_t phi = div(M_psi grad psi)` with `C = T chi`. The framework
evolves `rho`, and the constitutive law `rho = rho_eq(phi,T) + C (psi - psi_eq(T))` ties the two:
differentiating at frozen `T` and substituting the potential equation gives
`d_t rho = C d_t psi + rho_phi d_t phi = div(M_psi grad psi) + (rho_phi - b) d_t phi`. The
`rho_phi d_t phi` half is the constitutive law's own concentration at fixed `psi` moving with
`phi`: the equilibrium branch `rho_eq_phi` PLUS the susceptibility term `C_phi (psi - psi_eq)`
(`C = T chi(phi,T)` depends on `phi`, so the second term is part of the same derivative, not an
extra coupling). The `-b d_t phi` half is the reference's phase-change term. `b` is
PoroMigration's APPROXIMATE latent coefficient (`LatentConcentration(1, rhos_tilde, xi, ...)`),
not the exact `rho_phi`, so the two do not cancel: for `xi = 1` and at `psi = psi_eq`,
`rho_phi - b = -p'(phi) rho_v_eq(T)`, and away from `psi = psi_eq` the `C_phi (psi - psi_eq)`
term stays in the difference. The port keeps `b` on purpose (the faithful-reproduction decision):
total `rho` therefore is NOT exactly conserved away from the equilibrium law, while the
transport half stays structurally conservative (the flux divergence's `k = 0` is exactly zero).
The pre-fix-9 model added `+b d_t phi` instead, which double-counted the phase change (the law
already carries `rho_phi`) and produced a spurious growing mode; the transformation above is the
fix (§11 item 9, `fix-9`). fix-10 closed the remaining half-approximation: until it the model's
source carried `rho_eq_phi` alone, i.e. `rho_phi` evaluated at `psi = psi_eq`, which under-counts
the derivative wherever the state sits off its own equilibrium; the `rho_phi` callable now
returns the full fixed-`psi` derivative, and §11 item 9 records what its `C_phi (psi - psi_eq)`
share moves.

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
condensation; the pore migrates toward the hot face (G6). That statement is about the SI
coefficient set, where `d psi_eq/dT = +0.1439 > 0`; the gate's non-dimensional set has the
opposite sign of that derivative (§9, G6), and G6 pins BOTH regimes rather than assuming the
SI one.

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
   integral it does not control. The transformation's bookkeeping is §2.2's:
   `d_t rho = div(M_psi grad psi) + (rho_phi - b) d_t phi`, so the transported half is conserved
   by construction while the source carries the exact fixed-`psi` derivative `rho_phi` against
   the reference's APPROXIMATE latent coefficient `b` (they do not cancel; §2.2).
3. The framework already has the precedent and the machinery: a conserved density with a flux
   hook (`DESIGN_THERMAL_FLUX_TRANSPORT.md`), and the flux's `k = 0` symbol is exactly zero, so
   conservation is structural rather than measured.

### 3.1 The constitutive law and its exact inverse

```text
rho(phi, psi, T) = p [ rhos_tilde + T (psi - psi_eq(T)) / a_s ]
                 + (1-p) [ rho_v_eq(T) + T (psi - psi_eq(T)) / a_v ]
psi(phi, rho, T) = psi_eq(T) + (rho - rho_eq(phi,T)) / (T chi(phi,T))

a_v = R T / rho_v_eq(T)          a_s = k a_v          k = 1e4
chi = p/a_s + (1-p)/a_v
rho_eq(phi,T) = p rhos_tilde + (1-p) rho_v_eq(T)
rho_v_eq(T)  = (p0 / RT) exp(-dH / RT)      p0 = exp(32.5081) Pa, dH = 6.17e5 J/mol
```

`p` here is the clamped law's solid fraction (§3.2), and the solid branch is `rhos_tilde`, not
the AC's physical `rhos` (§3.2, D-7); `rho_s` appears only in `N_0`'s SolidGas driving force.

The inverse is exact, not linearised: the two branches are linear in `psi` with the same
`(psi - psi_eq)` factor, so `d rho/d psi = T chi` and `psi` follows in one division. This is the
whole reason the layout works, and G0 pins the round trip (in the non-dimensional set, where the
round trip is conditioned; see §9).

`psi_eq(T)` is the ideal-gas equilibrium potential / temperature,
`psi_eq = R [ ln(rho_v_eq N_A) + (3/2) ln(h^2 / (2 pi m k_B T)) ]`, evaluated the way
`PotUpdate.hpp:145-157` and `SolidGasPhaseChangeNLFormIntegrator.tpp:120-125` do (both write
`(...) * RT / T`, which is `R * [...]`; §11 records why that spelling is a trap).

### 3.2 The asymmetry the port preserves on purpose, and the one it creates

The AC source uses `d_rho = rho_s = 3.91e4` while the `rho` equation's `b` and the `T` latent
source use `xi rho_s_tilde`, which the run line sets to `5e-6`
(`LatentConcentration(1, p.rhos_tilde, p.xi, ...)`, `main.cpp:450`, and
`latent_heat = -dH * p.rhos_tilde * p.xi`, `main.cpp:377`). The source file is explicit about why
the two are different: the AC's `rho_s` is physical, and `TestParameters.hpp:56` annotates
`rhos_tilde` as "fake rhos entering the mu eqn source". The mechanism that implements the split
is a **key collision**: both the AC parameters (`main.cpp:138`, `rho_0_s = p.rhos`) and the
concentration update's (`main.cpp:143`, `rho_vap_s = p.rhos_tilde`) are built with the key
`solid_phase_concentration`, so `ConcUpdate` reads `rhos_tilde` and the `SolidGas` integrator
reads `rhos` (`ConcUpdate.hpp:66-70`, `SolidGasPhaseChangeNLFormIntegrator.hpp:40-47`).
SLOTH is self-consistent in the scaled inventory: its concentration law and the potential
equation's source coefficient `b` both use `rho_s_tilde`, so the interface's jump in `rho` and
the coefficient that feeds the potential equation are the same number.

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
§11 item 1 is closed by this paragraph; G4's drift leg is the referee, and G6's rate is RECORDED
(a signal, not a referee: §9's paragraph after the table).

**The clamp policy (2026-11-10).** Three scopes, and they are separate on purpose.

- The CONSTITUTIVE law uses the clamped `p`: `interpolation_clamped(phi) = clamp(p(phi), 0, 1)`
  in `susceptibility`, `rho_eq`, `rho_eq_phi`, `rho_phi`, `rho_of` and the three `psi` partials.
  This matches SLOTH's `Susceptibility.hpp:78`.
- The TRANSPORT mobility uses its own clamped interpolation `q`:
  `M_psi = (1 - clamp(q(phi), 0, 1)) xi D_v rho_v_eq(T)/R`, matching `PotentialMobility.hpp:113`.
  SLOTH clamps `q` separately from the law's `p`; the port keeps them separate (at `q_order = 5`
  they are the same polynomial at two clamp sites).
- The DYNAMICS keep the unclamped polynomials: the double well `W'`, the SolidGas `p'`, and the
  latent coefficient `b = p' xi rho_s_tilde`.

Nothing changes inside `[0, 1]`: `p` and `q` are already in `[0, 1]` and monotone there, so the
physical range is unchanged and G0's round trip is untouched. The clamp is C^2 at the crossing
(`p'(0) = p'(1) = 0` and `p''(0) = p''(1) = 0`), so it adds no spectral kink. Outside, the two
clamps do the two jobs the SI set needs: the law stays on the phase's own branch (`chi` never
crosses zero, and `psi - psi_eq` is the physical solid-branch value) and `M_psi` stays
NONNEGATIVE where the unclamped `q(phi)` exceeds 1 for `phi > 1`. The reason the law's clamp is
not cosmetic is the SI set's stiffness. With the unclamped `p`, an explicit-scheme
overshoot past `phi = 1` gives `p - 1 = 10 (phi-1)^3 + O((phi-1)^4)`, and once
`p - 1 > a_v/a_s = 1/k` the susceptibility `chi = p/a_s + (1-p)/a_v` crosses ZERO.
`psi = psi_eq + (rho - rho_eq)/(T chi)` then returns the gas-susceptibility image of a solid
concentration, `R(rho_s_tilde - rho_v)/rho_v = +60.18` in `psi` units at 2000 K, independent of
the overshoot size, and the SolidGas source `M p' rho_s T (psi - psi_eq)` (with the physical
`rho_s = 3.91e4`) grows like the overshoot squared against a restoring `-M W'` that grows only
linearly, so any overshoot runs away. The clamped law pins `rho_eq` and `chi` to the phase's own
branch there, which makes `psi - psi_eq` the physical solid-branch value, and `dpsi_dphi` /
`dpsi_dT` are differentiated from the clamped law (both are flat outside `[0, 1]`). G0's clamp
block pins the identity, the no-op on `[0, 1]`, the phase pinning and the negative control (the
unclamped `chi(1.44) = -5.52e-11` and its spurious `+60.19`). The clamp alone does NOT close the
SI set's explicit instability; the second mechanism was the double-counted `rho` source, and
`fix-9` corrects that (§11 item 9).

The `rhos_tilde = 5e-6` choice is also what makes the migration observable on a microsecond
window, and saying so keeps G6 honest. The interface mass balance is `J = xi rho_s_tilde v`
(integrating the corrected source across a translating interface shifts the jump condition by
`rho_v v`, and the two combine to exactly this coefficient), and `xi rho_s_tilde` is an
order of magnitude above `rho_v_eq(2000 K) = 6.07e-7 mol/m^3`, so the quasi-steady
`v = J/(xi rho_s_tilde)` crosses the pore's radius in about `1.2e-4 s`; at the physical `rho_s`
the same bookkeeping gives about `1e6 s`. §9's G6 therefore RECORDS a ratio of velocities
computed from the same bookkeeping (the rate is a signal, not a pin: §9), and an absolute
Nichols-Sens comparison is a separate configuration with its own dynamic-range decision.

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
| `rho` | the phase-change source | `explicit_rhs` density | `(rho_phi - b) (dphi/dt)` at the lagged rate, with `rho_phi = d rho/d phi` at fixed `psi` `= rho_eq_phi + C_phi (psi - psi_eq)`; at `psi = psi_eq` and `xi = 1` the coefficient reduces to `-p'(phi) rho_v_eq(T)` | `P_2 = 1` |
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

   **M-c amendment (2026-11-10): the implemented `T0` is the SINGLE SINE**
   `T0(y) = T_ref - (dT/2) sin(2 pi (y - Ly/2)/Ly)`, not the cubic-collared ramp above. The sine
   is C-infinity, exactly ONE spectral mode, so its spectral gradient carries no aliasing at the
   seam at all -- the property the blend was there to buy -- and it is the form both G6 and
   `examples/16_pore_migration` carry. The cost is that its gradient is not constant over the
   pore: `dT0/dy = -(pi dT/Ly) cos(2 pi (y - Ly/2)/Ly)`. The geometry decides how much of it the
   pore sees. In the gate's non-dimensional box (`Ly = 2 pi`, `R = 1`) the faces at
   `|y - Ly/2| = R` sit at `2 pi R/Ly = 1` rad, so the face gradient is `cos(1) = 0.54` of the
   centre value (a factor 1.85 across the pore). In the SI example (`Ly = 1e-4`,
   `R = 2.5e-5 = Ly/4`) the faces sit on the sine's turnarounds at `Ly/4` and `3 Ly/4`, so the
   LOCAL gradient at the pore tips is exactly ZERO (`cos(pi/2) = 0`) and only the chord average
   across the pore is nonzero (`2/pi = 0.64` of the centre). G6 fixes the non-dimensional
   geometry and states and uses the CENTRE gradient `G = -pi dT/Ly`; the example sets
   `dT = gradT Ly/pi` so that the centre slope is exactly `-gradT` (the reference run's). A rate
   comparison against a *uniform* gradient would be a factor-1.85 statement at the gate's pore
   faces, and undefined at the SI example's tips; the ramp remains the form to use if a constant
   gradient ever has to be imposed without the M4 `E` mechanism.

   **The ramp alternative, implemented (2026-11-11, the oracle advice pass's loading finding,
   `pore_migration.loading`).** `PoreMigration::initial_temperature` now builds both forms and the
   CLI selects between them with the JSON key `t_profile` (`"sine"`, the default, is the M-c
   profile above and stays byte-identical; `"ramp"` is this section's blend). The ramp is

   ```text
   T0(y) = T_ref - grad_temp (y - Ly/2) (1 - W(s)),
   s = (|y - Ly/2| - R)/(Ly/2 - R) in [0, 1],   W = 6 s^5 - 15 s^4 + 10 s^3,
   ```

   i.e. the exact linear ramp across the pore (`|y - Ly/2| <= R`, `W = 0` there) and a quintic
   smoothstep return to `T_ref` across the whole outer solid collar (`R` to the seam). The
   blend region is the COLLAR, not a fixed `R`-wide strip: at the drivers' default geometry
   `R = Ly/4` the two descriptions coincide, and for a smaller `R` the wider collar keeps the
   turnaround bounded (`max |dT0/dy| = 1.53 grad_temp` at the gate's `R = 1`, `Ly = 2 pi`, and
   `2.46 grad_temp` at `R = Ly/4`). Four properties are exact, not asymptotic:
   `T0(0) = T0(Ly) = T_ref` with `T0'(0) = T0'(Ly) = 0` (the seam is a STATIONARY CROSSING of
   `T_ref`: the profile passes through it with zero slope, from above on the hot side to below
   on the cold side, not an extremum and not a sawtooth; and `W' = W'' = 0` at both ends makes
   the profile C^2 across the periodic identification); the pole-to-pole contrast across the pore
   faces is `2 R grad_temp`; the mean over the period is `T_ref` (the blend is mirror-symmetric
   about the seam, `T0(Ly - y) + T0(y) = 2 T_ref`, so the sampled field's mean is `T_ref` to
   roundoff, which the gate checks on the built profile); and the pore sees the imposed slope
   exactly. The turnaround overshoot is a property of THIS construction, not a universal one:
   each collar must return the ramp's whole drop `grad_temp R` over its width `Ly/2 - R`, an
   average return slope of `grad_temp R/(Ly/2 - R)` (`0.467 grad_temp` at the gate's
   `Ly = 2 pi`, `R = 1`, so the width alone forbids no profile that stays within
   `grad_temp`; at the drivers' default `R = Ly/4` that average IS `grad_temp`, and the
   smoothstep's smooth endpoint transitions do force the overshoot). The gate therefore pins
   what each construction actually asserts: the imposed slope INSIDE the pore, this profile's
   global peak against its own analytic derivative (`1.53 grad_temp`, a `6.0e-7` relative
   agreement), and the seam behaviour separately, against zero (`1.1e-5 grad_temp`) -- a
   sawtooth would measure `O(N) grad_temp` at the seam, and that is what the bounds have teeth
   against.

   The measured loading (from the helper, at the two coefficient sets; `|d psi_eq/dT|` is the
   model's own callable, `1.5` at the nondim set and `0.14386` at the SI set):

   | set | profile | pole-to-pole across `y = Ly/2 +- R` | `|d psi_eq/dT| * Delta T` |
   |---|---|---|---|
   | nondim (`Ly = 2 pi`, `R = 1`, `grad_temp = 1`) | ramp | `2.0` | `3.000` |
   | | sine | `1.6829` (`= 2 sin 1`) | `2.5244` |
   | SI (`Ly = 1e-4 m`, `R = 2.5e-5 m`, `grad_temp = 1e5 K/m`) | ramp | `5.0 K` | `0.71928` |
   | | sine | `3.1831 K` (`= grad_temp Ly/pi`, the sine's turnarounds are at the pore tips) | `0.45791` |

   So the sine under-delivers the SI loading by 36.3% (its `psi` contrast is `1/1.571` of the
   ramp's), which is the advice pass's number, now measured through the production helper. The
   gate's migration readout at the nondim stock set, same 400-step window, the ramp given the
   sine's own CENTRE slope (`grad_temp = dT/2 = 0.05`, NOT the same range: the ramp's excursion
   is `1.37984994 grad_temp = 0.0689925`, so it spans `T_ref +- 0.0689925` against the sine's
   `T_ref +- 0.05`): `v_y = 7.292e-3` (sine) against `8.561e-3` (ramp), ratio `1.174` against the
   two profiles' loading ratio `1.188` -- a consistency record, not a pin (the two legs impose
   different spatial profiles, so a rate band would be a choice made after the fact). The sine
   stays the default of every pinned gate and of `examples/16_pore_migration`; the ramp is an
   ALTERNATIVE initial condition, and no G6 or M-d number moves.
3. **`x`, Neumann.** Becomes periodic. The geometry note follows from
   `TestParameters.hpp:33` (`center_x = 5.0e-5 = lx`) with Neumann in `x`: SLOTH's box holds a
   *half* pore whose centre plane is the right boundary. The periodic port uses a **centred**
   pore, with `2R <= Lx/2` so the collar between the pore and its periodic image is at least
   `R` (at `Lx = Ly = 1e-4`, `R = 2.5e-5`, the collar is exactly `R = 2.5e-5` on every side).
4. **The imposed-gradient alternative is now the AFFINE MODE (M-d chose it for the
   conduction problem; §11 item 10 built the coupled half).** The M4 cell-problem mechanism,
   `J = k (grad T + E)` with the `k = 0` mode pinned to `E`, is the other way to hold a mean
   gradient in a periodic box. It was not used in M-a or M-b because `T` does not move there,
   so a frozen profile is both cheaper and exactly the SLOTH state, and because the `E`
   mechanism makes the mean gradient a *constraint* on the fluctuation. M-d chose the `E` form
   for the conduction problem and recorded why (D-Md-3). §11 item 10 has since lifted the
   conduction-only restriction: the caller-owned
   `PoreGeometryLayout` lets the model form `Theta = T_periodic - imposed_gradient (y - Ly/2)`
   per cell, evaluates the thermodynamics at `Theta`, and adds the `psi_T E` term to the
   `rho` flux, so `imposed_gradient != 0` with live `mobility` and `diffusivity_vapor` is the
   coupled held-gradient mode (2D, y-directed only). The free-mean form
   (`T = T0(y) + theta(x,y,t)`, `E = 0`) remains the default of every pinned gate and of the
   example; the ramp (§5 item 2) is its loading alternative, and the seam-isolation gate
   (`pore_migration.affine_seam`, §9) compares the two formulations at a matched time.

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

Two r2c facts apply, both from `docs/DESIGN_R2C.md`, and both are worth stating next to the
per-axis numbers:

- the stored half spectrum is `Nx/2 + 1 = 161` modes along `x`, so a 320 x 640 grid is
  `161 x 640` in spectral space and the spectral L2 weights are 1 at `kx = 0` and at the Nyquist
  column `kx = 160`, 2 elsewhere (never double the Nyquist column). The half spectrum is a
  STORAGE form: the Hermitian symmetry reconstructs the same real-space resolution along `x`
  that the c2c path carries, so r2c does NOT coarsen `x`. The `x`/`y` asymmetry in the grid
  table above comes from the `eps/3` interface criterion, not from the transform;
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
d(drho)/dt = (rho_phi - b) d(dphi)/dt

a   = M_phi p' rho_s / chi                    (the AC's response to rho)
c   = p' (rhos_tilde - rho_v_eq) = rho_eq_phi (the slope of the DECLARED rho_eq)
b   = p' xi rho_s_tilde                       (the reference's approximate latent coefficient)
```

The determinant is NOT zero for every `(a,b,c)` once the source coefficient depends on `rho`
(through `psi`): with `s = rho_phi - b`, `N_rho = s N_phi` at a uniform state, so the second
Jacobian row is `s` times the first PLUS `f grad(s)`, and `det J = f (j00 s_rho - j01 s_phi)`.
It vanishes only at a STATIONARY state (`f = N_phi = 0`), where the eigenvalues are `{0, trace}`
structurally. At this section's base state (`phi = 0.1`, `rho = rho_eq`, hence `psi = psi_eq`)
the state is NOT stationary (`f = -M W'(0.1) != 0`), and the full pair's eigenvalues are
`+8.63` and `-220.96` (measured), not a structural zero. The FIXED-`rho` self-relaxation is a
DIFFERENT object, `dN_phi/dphi = -M W'' - a c`, and that is what the linearisation gate pins as
the well's restoring sign (measured `-220.74`); `a c` is a rate inside the pair, not an
eigenvalue of the pair.

Away from `psi = psi_eq` the same coefficient keeps its `C_phi (psi - psi_eq)` share, but that
share is NOT what makes the coupled equilibrium positive. At the gate's coupled equilibrium
(`N_phi = 0`, `psi - psi_eq = +142.2`) the trace is
`M[-W'' + p'' rho_s T (psi - psi_eq)] - f_rho b = 393.6 - 1.6e-4`: the positive rate comes from
the PHASE-FORCE derivative `M p'' rho_s T (psi - psi_eq)` (`+614.4` at `psi - psi_eq = +142.2`)
exceeding `-M W''` (`-220.8`); the susceptibility-chain share enters only through
`-f_rho C_phi (psi - psi_eq) ~ -1.6e-4`. The trace of that pair is `+402.07` at fix-9 and
`+393.60` under fix-10's full derivative, and the gate checks
it against the documented value
(`pore_migration.linearisation.trace_near_gas_well_documented`, §11 item 9). The two states are
separate objects and the numbers belong to their own states; neither is a pair-stability claim,
and the positive one is the demonstration that the pair at `N_phi = 0` is a saddle.

```text
loop gain a b    = M_phi p'(phi)^2 rho_s (xi rho_s_tilde) / chi     (the coupling-only eigenvalue at psi = psi_eq, -)
|a c|, rho_s law = M_phi p'(phi)^2 rho_s (rho_s - rho_v_eq) / chi   (not the port's law)
pre-fix-9 a(b-c) = M_phi p'(phi)^2 rho_s rho_v / chi = 8.77568e8 s^-1 at the phi ~ 0.7263 peak
```

Evaluated at `phi = 1/2` (`p' = 1.875`, `p = 1/2`, so `chi = p/a_s + (1-p)/a_v = 1.83e-11` -- the
gas term dominates and the mixture weight halves it; the gas limit `1/a_v = 3.65e-11` is the
value a previous revision quoted) with `M_phi = 0.125`:

```text
a b   = 0.125 * 1.875^2 * 3.91e4 * 5e-6 / 1.83e-11 = 4.71e9 s^-1   (1/ab = 2.1e-10 s)
```

`4.71e9` is the *loop gain*, the rate at which the `rho` source feeds back into `phi`, and
`2.1e-10 s` is its inverse. It is the coupling-only eigenvalue of section 7's 2x2 (negative,
restoring at this base state) because the source carries `rho_phi - b`: the law's own
`rho_phi d_t phi` is already inside `d_t rho`, so adding `b d_t phi` on top would count the phase
change twice and give the eigenvalue `a(b - c) = a p' rho_v`, which is POSITIVE. Note which
quantity changes sign between the two coefficient sets: `c = p'(rhos_tilde - rho_v)` does
(`1e-3 - 0.368 < 0` non-dimensionally, `5e-6 - 6.07e-7 > 0` in SI), but
`b - c = p'((xi-1) rhos_tilde + rho_v) = p' rho_v` does not, for `xi = 1`, in either set. The
pre-fix-9 `+b` form was therefore a growing mode in BOTH sets, and the earlier reading that the
non-dimensional set was damped and the SI sign unexercised was wrong (§11 item 9, fix-9). The
`6.35177e9 s^-1` a previous revision reported as the positive eigenvalue is `a c` at that same
peak, not `a(b - c)`.

The `rho_s`-in-the-law variant (the physical solid concentration, which the port does NOT use:
§3.2) instead gives `|a c| = M_phi p'^2 rho_s (rho_s - rho_v_eq)/chi = 3.7e19 s^-1` at
`phi = 1/2`; at `dt = 1e-9` the product `dt |a c|` is `3.7e10`, so no explicit treatment of that
self-term can work and substepping does not rescue it. RESOLVED at the M-a close: the port's law
uses `rhos_tilde` (§3.2), so the port's stiffness is the restoring loop gain `4.71e9 s^-1`, and
the pair-rate arithmetic at `dt = 1e-9 s` with four substeps (`set_substeps(4)`) is inside the
`dt lambda < 2` Euler bound: `dt_sub a b = 1.2` at `phi = 1/2` and `1.8` at the `phi ~ 0.726`
peak, inside but with little margin. That bound is NOT what the SI drivers run against, and the
correction is fix-9's own measurement: on the SI grid the refusal is a fixed TIME (~`1.3e-10 s`
at 320 x 640 in the `d3de8b4`-era scan; `4.0e-11 s` at this HEAD, §11 item 9), independent of
`dt` and of the substep count, so no `dt`/substep pair
makes the design window reachable there and the SI drivers are pinned at `dt = 1e-12 s` with 4
substeps. The pair rate bounded above is one mechanism; the measured one is the IC's resolution
transient at `eps/dx = 3.2`. The remaining M-b treatment options, in case a stiffer
configuration is ever wanted:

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

**D-1. The clamp is scoped: the law and `M_psi` clamp, the dynamics do not.** `p` is a
polynomial with `p(0)=0`, `p(1)=1` and `p'(0)=p'(1)=0`, so it leaves `[0,1]` only where `phi`
does. The constitutive law uses `clamp(p, 0, 1)` (SLOTH's `Susceptibility.hpp:78`); the transport
mobility uses its own `clamp(q, 0, 1)`, which `PotentialMobility.hpp:113` applies and which keeps
`1 - q`, and hence `M_psi`, NONNEGATIVE for `phi > 1`; the dynamics (the double well, the
SolidGas `p'`, `b`) keep the unclamped polynomials, because a clamp would freeze the barrier's
and the source's response outside the physical range and those are the terms an overshoot has to
fight. The clamp is C^2 at the crossing (`p'` and `p''` both vanish at 0 and 1), so it adds no
spectral kink to the differentiated law. The consequence is nil inside `[0,1]`; outside, the law
stays on the phase's own branch instead of reading a solid concentration through the gas
susceptibility (§3.2). SLOTH clamps in most places (`Susceptibility.hpp:78`,
`PotentialMobility.hpp:113`, `ThetaPsi.hpp:88`, `TwoPhaseConductivity.hpp:96`,
`TwoPhaseHeatCapacity.hpp:88`, `ConcUpdate.hpp:176`) and *not* in all of them
(`ConcUpdate.hpp:199` uses the unclamped `p_phi` for the mixture weights), which is SLOTH's own
inconsistency; the port's three-scope rule above is the deliberate version of it.

**D-2. The latent rate is lagged.** The `rho` source is `(rho_phi - b) (dphi/dt)` with the
FULL fixed-`psi` derivative `rho_phi` (§2.2), and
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
12 sigma/eps)`, the PLANAR equilibrium profile is exactly
`phi = 1/2 (1 + tanh(2x/eps))`, the two energy halves are equal (`integral W dx =
integral (lambda/2) phi'^2 dx = sigma/2`), and the interface energy is **`sigma`** per unit
area (the model header records the same pairing,
`include/alouette/models/PoreMigration.h:114-116`). The coded circular initial condition
`phi = 1/2 (1 + tanh(2(r-R)/eps))` is that profile along the radius and is NOT an exact
stationary equilibrium: curvature adds the Gibbs-Thomson drive `sigma/R`, which is why the G6
pore dissolves and why G4's no-drift leg uses the FLAT laminate rather than a circle. The `1/4`
well, which is what the house's own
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
| **G0-clamp** `pore_migration.constitutive` (the clamp block) | M-c | the clamp identity `interpolation_clamped = clamp(p, 0, 1)` over `phi in [-2, 2.5]`, the no-op on `[0, 1]`, and the phase pinning of `rho_eq`, `chi`, `psi_of` and `dpsi_dphi` at `phi = 1.0056, 1.44, -0.0044`; the negative control records the unclamped `chi(1.44) = -5.52e-11 < 0` and its spurious `psi - psi_eq = +60.19` | the clamp definition, the phase values `1/a_s`, `1/a_v`, `rho_s_tilde`, `rho_v_eq`, and the asymptotic `R(rho_s_tilde - rho_v)/rho_v = 60.179` | exact (`0.0`) for the clamp and phase pins; `1e-3` relative for the `+60` control (phi = 1.44 is not yet asymptotic) | **green** (2026-11-10) |
| **G1** `pore_migration.kernel_vs_callable` | M-a | the model's `explicit_rhs` (`N_0`, `N_1`, `N_2`) and `flux_density` on a NON-UNIFORM state (a `phi` ramp crossed with a `rho` ramp and a `T` ramp, so `psi_rho`, `psi_phi` and `psi_T` are all live) against a hand-transcribed `div(M_psi grad psi)`; then the flux's teeth: drop `psi_phi` and `psi_T` in turn and require the flux to move | the closed form, transcribed by hand from §2.2 and §3.1, not generated | the densities and the flux components to roundoff on their own scale; each dropped chain-rule term must move the flux by at least one percent (the check records both shares, so a state that made one term negligible cannot pass silently) | **green** |
| **G2** `pore_migration.psi_diffusion` | M-a | the `rho` diffusion in the frozen-`phi` limit: the scheme's per-step factor against `R(k) = (1 - dt k^2 (D_eff - A))/(1 + dt k^2 A)`, then a `dt`-halving convergence leg, then the same step against the continuum at `dt/2` | the scheme's OWN amplification factor (same bookkeeping, `AGENTS.md`) and the analytic decay | `R(k)` at `1e-12`; the convergence ratio near 1 order; the continuum leg RECORDED as a gap and bounded two-sided (no mode anti-damps above 1) | **green** |
| **G3** `pore_migration.conservation` | M-b | 100 steps of the coupled relaxation: the one-step identity `mean(rho)^{n+1} - mean(rho)^n = dt * mean(source)` with the flux term structurally zero; the integral of the source against `(rho_phi - b) * (phi^{n+1} - phi^n)` | the model's own bookkeeping (D-2's lagged rate), plus the structural `k = 0` property of the flux divergence | `1e-14` relative to the mean for the transported half; the source bookkeeping exact to the same order | **green** (2026-11-10, re-run post-fix-9: with the reference half disabled the flux divergence is the only surviving term, and the frozen-`phi` k = 0 drift is 0.0 over 100 steps; the coupled drift `-7.52e-5` is accounted for by the accumulated source `-7.5196e-5` to `1.5e-12` relative, and the source against `(rho_phi - b) Delta phi` agrees to `1.9e-5`) |
| **G4** `pore_migration.equilibrium` | M-b | three legs: (i) a uniform state with `rho = rho_eq(phi,T)` and `psi = psi_eq(T)` does not move over 100 steps; (ii) a relaxed `tanh(2x/eps)` interface with `psi = psi_eq` does not drift; (iii) the relaxed profile's interface energy is sampled on 320 and 448 as a `GOLD` line | (i) the initial state; (ii) translation invariance + symmetry about `Ly/2` in a single 200-step window; (iii) the `sigma` derived in D-4 from the ported functional | (i) `1e-12` relative; (ii) drift and offset `<= 1e-13`; (iii) 2% at 320, tightened to 2e-3 at 448, the refinement trend asserted (448 error < 320 error), the two-grid spread recorded, and the value defended against D-4's `sigma` (the factor-2 slips of D-4 are the expected failure modes) | **green** (2026-11-10: the uniform state is bit-frozen; the laminate centroid drift is exactly `0` at the `1e-13` pin -- the first run's apparent `1.055e-6` shift was an unpaired-endpoint artifact of the centroid quadrature (the periodic seam node `gj == 0` weighted at `y = 0` instead of the trapezoidal `Ly/2`; fixed in `strip_centroid`, oracle-reviewed); the flux at `psi = psi_eq` is `4.0e-16`; the interface energy is `12.6146` at 320 (`3.8e-3`) and `12.5690` at 448 (`2.1e-4`) against `2 sigma Lx = 4 pi = 12.5664`) |
| **G5** `pore_migration.conduction` | M-d | three legs: (i) the laminate slope leg — the E-form steady state (`imposed_gradient` 0.05, the half-gas laminate, `thickness` 0.3, `cp` 2:1, `T_periodic = temp_ref`), the least-squares `Theta`-slopes over pure-phase windows plus the local physical-flux variation; (ii) the pore leg — the same measurement on the circular pore; (iii) the high-contrast transient (`cp` 27/1e-3, 40 steps at `dt` 0.01, finiteness and no-refusal only) | (i) flux continuity: the gas/solid slope ratio `k_s/k_g = 2.25/0.63 = 3.571`; (ii) NO pin — the isolated-inclusion gas-centre/far-field ratio is `2k_s/(k_s+k_g) = 1.5625` and periodic images alter it, so the measurement is a geometry-inclusive diagnostic, recorded (the pre-M-d row's 3.571 pore claim is corrected here, per the design review, not widened after the fact); (iii) none — `dt·A ~ 3.15` is not an asymptotic regime, the order evidence lives in `thermal_scheme` | (i) 2% at 256², 128² recorded, the refinement trend asserted above a noise floor; MEASURED 1.09e-7 relative (3.57142818056 vs 3.57142857; the review round moved the fitting windows to the pre-registered `>= 3 eps`, which moved the last digits), 361 settling steps, the doubled-time confirmation at 8x margin, flux variation 6.12e-6; (ii) recorded (ratio 1.806 measured through `x = Lx/2` — the first record's 1.372 was an x-averaged strip and its "pole" flux the domain's left edge, both corrected in the review round; pole/far flux mismatch 2.1e-1); (iii) bounded | **green** (2026-11-11) |
| **G6** `pore_migration.migration` | M-c | three migration legs on 256^2 at `eps/dx = 6.11`: the non-dimensional set with `thickness = 0.15` at `dT = +0.1`, the same set at `dT = -0.1` (the parity control), and a leg whose `d psi_eq/dT` has the SI sign (`dH = 5 R T_ref`), plus the stock leg with the 2/3 filter switched OFF (the resolution control); plus `pore_migration.rank_invariance_{1,2,4}` (np 1/2/4 bit-exact, a small migration state) | the direction: toward the side where `psi_eq` is HIGHER, i.e. the hot face when `d psi_eq/dT > 0` (the SI set: `d psi_eq/dT = +0.1439`) and the COLD face at the nondim set, where `dH = R T_ref` makes `d psi_eq/dT(T_ref) = -1.5 R/T_ref` (small in magnitude, and NOT zero: the chain term does not vanish); the rate: `v*` from the model's own bookkeeping, and the gate's recorded `v_kin` (the Allen-Cahn series-resistance form WITH the translating-profile integral `I = 2/(3 eps)` -- a RECORDED signal, not a physical reference; see the paragraph after this table) | direction exact (a sign; the floor `1e-4` against the recorded `v_y`); `abs(v_x) <= 1e-12 Lx`; the flipped-gradient leg's parity `<= 1e-6`; the rate RECORDED, not banded (`gold::record` on `v_star`, `v_kin`, `kinetic_ratio`, `ratio_to_v_star`, `ratio_to_v_kin` and `vy_endpoint`: a window chosen after seeing the value is not a check); the mass bookkeeping `<= 1e-6` relative; and the filter-OFF leg's DIRECTION consistent with the stock leg's (same sign, and `abs(v_no_filter - v_stock) <= 0.5 abs(v_stock)` -- an order-of-magnitude pin; the sensitivity itself is RECORDED at 15.3%, its old 2% band RETRACTED, section 11 item 9) | **green** (2026-11-10, re-run post-fix-9: stock `v_y > 0`, i.e. toward the cold side, `v_x` at roundoff against the `1e-12 Lx` pin; the flipped leg's `v_y` mirror-symmetric to the parity tolerance; the SI-sign leg `v_y < 0`, toward the hot face. The rate is a RECORDED signal with the corrected `I = 2/(3 eps)` normalisation: the kinetic ratio is 1635 at the stock set (`v_kin = v*/1636`) and the measured `v_y/v_kin` is `0.559` (stock) and `-0.523` (hotside, signed) at the pre-fix-10 binary (the current committed gate records `0.43237` / `-0.21528`; `v_kin` itself is unchanged at 1635x), every one of them a `gold::record` line. The absolute `v_y` is a recorded GOLD value too, not a pin. The pore is not in a settled steady state: its area falls `3.156 -> 2.63` over the window (the Gibbs-Thomson drive `sigma/R` is 7x the gradient drive), so the gate pins signs and records the rate, not a plateau. `mean(rho)` moves by exactly the accumulated latent source (`+7.553e-6`, residual `3.8e-8` of it on the live state). At `eps/dx = 6.11` switching the 2/3 filter OFF moves `v_y` by `15.3%` under the faithful full-`rho_phi` source (`0.00729 -> 0.00841`; `0.22%` at HEAD under the fix-9 coefficient, `17%` at 128^2 `eps/dx = 3.05`), so the dealiasing is NOT a sub-percent effect here and the 2% band is RETRACTED: the control is a CHECK of the filter-independent DIRECTION and of order-of-magnitude agreement, with the sensitivity a `gold::record` line, not a design-time note) |
| **G6-refined** `pore_migration.refined_filter` | M-c (the §11 item 9 refined-grid deferral, closed 2026-11-11) | the stock G6 leg's exact configuration at 512^2 (`thickness = 0.15`, `eps/dx = 12.22`, `R/eps = 6.7`, `dT = +0.1`, `dt = 1e-3`, 400 steps, the steps-100..400 window) with the 2/3 filter ON and OFF, both inside ONE `mpirun -np 4` invocation (np=4 is for wall time, not invariance: the rank invariance is `pore_migration.rank_invariance`'s; the 2D r2c ceiling at 512^2 is `min(512, 257) = 257`) | the pre-registered dealias-sensitivity band at the grid that can support it: `abs(v_off - v_on)/abs(v_on) <= 2%` | the 2% band as a HARD assertion -- a miss FAILS the gate and REOPENS §11 item 9, with no runtime fallback (a reviewed change to the gate is the only way to relax it); plus the filter-independent direction, and the stock leg's transverse (`1e-12 Lx`) and mass-bookkeeping (`1e-6` relative) pins on BOTH legs; both velocities and the sensitivity are `GOLD` lines | **green** (2026-11-11: `v_y` 0.00840603711 ON against 0.00840603774 OFF, sensitivity 7.50e-8 (`refined_dealias_band`), five decades inside the band; bookkeeping 1.3e-12 and 2.0e-15 relative; `v_x` at 2.3e-16/8.6e-16; 249 s at np=4 against the entry's 2400 s timeout) |
| **G6-loading** `pore_migration.loading` | M-c (the §11 item 10 loading finding, closed 2026-11-11) | the ramp profile the §5 amendment specifies, at the gate's nondim box (`Ly = 2 pi`, `R = 1`, `grad_temp = 1`): the pole-to-pole contrast across the pore faces, both forms' seam continuity, the sampled field mean against `T_ref`, the `psi_eq` contrasts, the sampled spectral derivative on 256^2 against the profile's own analytic peak (the no-seam-spike pin), the sampled pore-region slope against `-grad_temp`, and the seam-node value against zero; then one migration leg with the ramp `T0` at the stock nondim set (256^2, `thickness = 0.15`, `dt = 1e-3`, the SAME 400 steps and steps-100..400 window as G6's stock leg, `grad_temp = dT/2` = the sine leg's centre slope, which makes the ramp span `T_ref +- 0.0689925` against the sine's `T_ref +- 0.05`) against a same-window sine reference leg (no source accumulation) | the ramp's exact identities (`2 R grad_temp`, `T0(0) = T0(Ly)`, mean `T_ref`) and the profile's own analytic peak slope, transcribed by hand from the smoothstep and cross-checked against a central difference of the helper; the sine's analytic peak is `grad_temp` exactly; the migration: the stock leg's own direction (`+y` at the nondim set) and the sine leg's measured sign | `2 R grad_temp` at roundoff (`1e-14`); seam continuity at `1e-15 T_ref`; the sampled mean at `1e-14 T_ref` (roundoff of the mirror-symmetric sample pairing); the sine's spectral peak `<= grad_temp (1+1e-9)`; the ramp's `<=` its own analytic peak at 1% (measured `6.0e-7`), the seam node `<= 1e-3 grad_temp` (measured `1.1e-5`), the pore region within `1e-3 grad_temp` of `-grad_temp` (measured `9.0e-6`); and the ramp leg's full G6 pin set (direction floor `1e-4`, `abs(v_x) <= 1e-12 Lx`, bookkeeping `<= 1e-6` relative), with the rate RECORDED | **green** (2026-11-11: pole-to-pole `2.0` exactly, sampled mean `1.0` exactly, sine `1.6829`, `|d psi|` `3.000` vs `2.5244`; `v_y` `8.561e-3` (ramp) against `7.292e-3` (sine), both `+y`, ratio `1.174` against the loading ratio `1.188`; bookkeeping `3.7e-7`; 104 s serial against the entry's 900 s timeout) |
| **G7** `pore_migration.affine_kernel` | the affine mode, M-d phase 4 (§11 item 10; 2026-11-11) | `explicit_rhs`/`flux_density`/`derived_field("Theta")` against an INDEPENDENT hand transcription of the affine thermodynamics, on a NON-UNIFORM `(phi, rho, T_periodic)` state with a NON-ZERO global y offset (`local_y0 = 7`, `origin_y = 0.25`) and live coupling (`mobility = D_v = 1`, `evolve_temperature`, `imposed_gradient = 0.05`, geometry set); two negative controls (the thermodynamics at `T_periodic` instead of `Theta`; the `psi_T E` term omitted from `J_rho`), and the refusals (missing geometry, 3D, `set_geometry` validation, a second different layout) | the closed forms transcribed by hand (the G1/G0 pattern), with the affine `Theta` built from the layout's own coordinates and the `psi_T (grad T + E)` chain rule; the T equation's `N_T` from its unchanged density but the latent source's `d_t phi` | the densities/fluxes at `1e-12` of their own scales and `Theta` at `1e-13`; the teeth are POINTWISE relative moves `>= 1%` (a global-max share would be barrier-dominated and vacuous here): `N_phi` `19.9%`, `N_rho` `20.2%`, `N_T` `21.5%`, and `J_rho` `59.1%` without the `E` term; `set_geometry`'s `ly`/`dy`/`ny <= 0` and second-different-layout refusals exact | **green** (2026-11-11: max errors `3.6e-15`/`1.4e-17`/`1.4e-14` on `N_phi`/`N_T`/`N_rho`, `1.1e-16` on `J`, `0` on `Theta`; both refusals and all layout refusals pinned) |
| **G8** `pore_migration.affine_migration` | the affine mode, M-d phase 4 (§11 item 10) | the pore's centroid velocity under a HELD mean gradient, at the warm nondim set (`dH = 5 R T_ref`, so `d psi_eq/dT = +2.5`), 256², `thickness = 0.15`, `dt = 1e-3`, 400 steps, the G6 steps-100..400 window, uniform `T_periodic = T_ref` and `rho = rho_eq(phi, Theta)`: `E = +0.05`, `E = -0.05` (the mirror control) and `E = 0` (the free-mean control) | the direction from the model's own `d psi_eq/dT` and the affine convention `E = (0, -G, 0)`, `Theta = T_periodic - G(y - Ly/2)` (so `+G` puts the hot face at `-y`); the mirror is `y -> Ly - y`; the free control has no drive | direction exact with the G6 floor (`1e-4`); the mirror parity `<= 1e-6`; `abs(v_x) <= 1e-12 Lx`; the free control `<= 20%` of the driven velocity; mass bookkeeping `<= 1e-6` relative; the rates and areas are `gold::record`s, never bands | **green** (2026-11-11: `+E` `v_y = -2.1617965e-2` toward the hot `-y` face, `-E` `+2.1617965e-2`, parity `7.4e-11`, `|v_x|` `2.7e-14`/`8.5e-15`, free control `1.95e-14`, bookkeeping `3.05e-7`/`3.05e-7`, area `3.156 -> 2.841`) |
| **G9** `pore_migration.affine_seam` | the affine mode, M-d phase 4 (the §11 item 10 seam-isolation comparison) | the affine run against the FREE-MEAN run (`E = 0`, evolving `T`) whose `T0` is the phase-3 ramp with the SAME centre slope and its linear segment widened by `3 eps` (so the physical temperatures agree through the pore and the surrounding solid): the interface-band potential difference, the chemical-flux difference, the centroid velocity, the pore area, and the seam collar's maximum mobility and normal flux, all at the matched snapshot time `t = 60 dt`; the long window (`t = 0.4`) is recorded | **AMENDED (post-review): the original FULL-INTERFACE seam-budget CLAIM is UNRESOLVED.** The metric was CHOSEN AFTER the measurement (which band, which snapshot), so the oracle's two numbers are kept only as EXPLICITLY AMENDED REGRESSION CHECKS at the matched time: potential difference `<= 1%` of the imposed contrast `|d psi_eq/dT| 2 R |G| = 0.25` (so `2.5e-3`) on the GAS SIDE of the band (the solid-side `1/chi` amplifies by `1e4`), velocity difference `<= 5%`. The `30.7%` long-window difference is CONSISTENT WITH, not proven to be, the free-mean loading decay: a seam error predicts a growing difference too | the two numbers as hard REGRESSION assertions at the matched time (relabelled, no widening); the collar mobility and normal flux at `1e-12` of their scales; everything else `gold::record`, and the long window is a record only | **green** (2026-11-11, with the flux diagnostic REPAIRED in the same pass: the diagnostic had differentiated the non-periodic `Theta` and handed it to `flux_density`, which subtracted the affine offset a second time. Corrected: velocity difference `3.28%` (bound 5%), gas-side potential difference `1.956e-3` = `0.78%` of the contrast (bound `1%`), flux difference `2.40e-4` vs a `1.59e-2` scale (was `1.55e-3`), area difference `9.0e-7`, collar mobility `2.3e-17`/`1.4e-17`, collar normal flux `1.0e-14`/`8.6e-15`; the long window's `30.7%` velocity difference is recorded as consistent-with, not proof of, the loading decay) |
| **G7-rank** `pore_migration.affine_rank_invariance_{1,2,4}` | the affine mode, M-d phase 4 (§11 item 10) | np 1/2/4 on a 64² affine migration state (`thickness = 0.5`, 20 steps, live thermodynamics, `E = 0.05`), with each rank's layout built from its own `local_y0`: np=1 writes the HDF5 anchor + the hexfloat Lyapunov, np=2/4 `memcmp` their slabs against it, x never split, and SOME rank's `local_y0` must be `> 0` | the np=1 anchor (the global fields and the report), the `MPI_Allreduce` Lyapunov at `1e-12`, and the decomposition's own offset | fields bit-exact, Lyapunov `1e-12` relative, x never split, the offset assertion exact | **green** (2026-11-11: fields bit-exact at np 2/4; Lyapunov `0x1.2b98f07806235p+3` at np 1/2 and three ulp from it at np 4; `local_y0 > 0` asserted) |
| **G0-si** `pore_migration.si_stability` | M-c | a SMOKE / no-refusal gate, not a stability proof: the SI initial state (64 x 128, `R/eps = 2.5`, `eps/dx = eps/dy = 6.4`) evolved for 20 steps at `dt = 1e-11` with eight substeps, asserting no refusal, finite fields and `phi` in `[-0.05, 1.05]` | nothing physical: 20 steps at `dt = 1e-11` span `2e-10 s`, about `0.18` e-folds of the pre-fix-9 `8.78e8 s^-1` mode, so the window cannot tell a cured mode from a slow one. The stability claim comes from the corrected transformation (§11 item 9, fix-9), not from this gate | bounded, with the GOLD lines `phi in [-5.65e-4, 1.00054]` recorded | **green** (2026-11-10, as a finiteness/no-refusal smoke; pre-fix-9 record) |
| **G0-window** `pore_migration.si_window_scan` | M-c (the §11 item 9 SI-window question, answered 2026-11-11) | the production SI initial state at 320 x 640 (`eps/dx = 3.2`), 448 x 896 (4.48) and 600 x 1200 (6.0), `dt = 1e-12 s` with four substeps, stepped to the model's coordinated refusal, the first non-finite state or the 400-step cap, all three in ONE `mpirun -np 4` (the widest grid's r2c rank ceiling is `min(1200, 301) = 301`) | the reachable WINDOW against the coarser-axis resolution (the resolution signature) -- NOT a migration rate | the window is STRICTLY monotone (floor `5e-12 s` = five `dt`), the two coarse grids are not censored by the cap (the FINEST grid is the censored one), every state in the counted window is finite, and x is never split; the windows, the end-state diagnostics (`mean(phi)`, `phi` min/max, `max abs(rho-rho_eq)`), the pore centroid and the wall times are GOLD records | **green** (2026-11-11: windows 4.0e-11 / 1.34e-10 / `>= 4.0e-10` s, `eps/dx` 3.20/4.48/6.00; two UNCENSORED last-finite times (320 x 640, 448 x 896) and one HEALTHY CENSORED run (600 x 1200, still finite at the 400-step cap, so that window is a lower bound); the best window is 6.4e-4 of the vapour SPECIES diffusion time `R^2/(xi D_v) = 6.25e-7 s` (the temperature is frozen, so `alpha_g` is not this clock; §11 item 9), so the scan establishes NO production SI migration rate within its budget; wall 24 / 205 / 1236 s per leg at np=4 in the earlier batch run (~1465 s total; a second batch run 1445 s), the final-source rerun 1216 s total) |

G0, G1 and G2 are the M-a set and are green; G3 and G4 are the M-b set and are green. G6
closes M-c, G5 closes M-d. G7/G8/G9/G7-rank are the affine held-gradient mode (§11 item 10,
2026-11-11) and are green, together with the two MPI refusal regressions
(`affine_global_3d`, `affine_collective`) added by the implementation review; the frozen and
`E = 0` paths they sit beside are unchanged (their `GOLD` lines re-print the same values).
Nothing in this table is recorded as passed without a check behind it, and G9's original
full-interface BUDGET claim is marked UNRESOLVED in its row.

The M-b and M-c records above are the POST-`fix-9` re-run values (§11 item 9): the gate re-run
happened on 2026-11-10 at `d3de8b4`, all 13 `pore_migration.*` entries green and the full default
suite 217/217, and the `GOLD` lines of that committed binary are the ones quoted. `fix-9` changed
the `rho` source from `+b d_t phi` to `(rho_phi - b) d_t phi`, so every number whose state
carries a nonzero `d_t phi` (G3's coupled leg, G6's velocities and rate ratios) moved, and the
pre-fix values are history. `fix-10` (committed as `a4c6725`) changed the source coefficient to
the full `rho_phi` derivative, which moves the post-fix-9 numbers again wherever the state sits
off `psi = psi_eq`; the `GOLD` lines a run prints are always the authority.

G6's rate column needs one paragraph of orientation, because it is the one place where the
milestone's headline claim and the gate's configuration part company. `v*` is the
DIFFUSION-limited quasi-steady velocity (interface at local equilibrium, all the resistance in
the vapour transport). At the gate's configuration the interface reaction is the slower step.
The correct series resistance comes from the translating-planar-interface balance: multiplying
the AC equation by `phi'` and integrating gives `|v| I = M_phi rho_s T |Delta psi|` with
`I = integral (phi')^2 dx = 2/(3 eps)`, so the Allen-Cahn kinetics and the mass balance
`J = xi rho_s_tilde v` put `M_psi I/(R M_phi rho_s T)` in front of `xi rho_s_tilde`. The
committed gate carries that normalisation (`tests/test_pore_migration_migration.cxx` computes
`I` by quadrature of the profile and cross-checks the closed form), and at the stock set the
ratio is 1635, i.e. `v_kin = v*/1636`. The rate is nevertheless a RECORDED signal, not a pin,
for two structural reasons: the window is NOT a settled steady state (the pore dissolves under
the Gibbs-Thomson drive, so the centroid velocity is the odd part of a transient that is still
growing when the window closes), and the series-resistance reference is a leading-order scaling
argument (it drops the curvature and concentration corrections of the interface chemical
potential and the finite-`R` Laplace terms past the monopole). So every rate line (`v_star`,
`v_kin`, `kinetic_ratio`, `ratio_to_v_star`, `ratio_to_v_kin`, `vy_endpoint`) is a
`gold::record`, the measured `v_y/v_kin = 0.559` (stock) and `-0.523` (hotside, signed) at the pre-fix-10 binary (current gate: `0.43237` / `-0.21528`)
included. An earlier revision pre-registered a `[0.01, 0.5] v_kin` band around a reference that
omitted `I`; that band is gone, because a band re-chosen around the observation is a window
picked after seeing the result, not a check. Reconciling the absolute velocity with a
Nichols-Sens closed form also needs the physical `rho_s` and `rho_s_tilde` inventory
(§3.2, §11 item 1) and a `rho_s`-in-the-law configuration, whose `3.7e19 s^-1` stiffness §7
already scopes as a separate design.

## 10. File map and milestone plan

**M-a, implemented:**

| file | content |
|---|---|
| `include/alouette/models/PoreMigration.h` | `PoreMigrationParams` (the SI set of §2.1, the two constants `gas_constant`/`avogadro`/`planck`/`molar_mass_uo2`, `thickness`, `sigma`, `mobility`, `stabilization`, `diffusivity_vapor`, `xi`, `curvature_ratio`, `rhos`, `rhos_tilde`, `p0`, `evap_enthalpy`, `q_order`, the M-d thermal block, `evolve_temperature` and the `reference_diffusivity_rho` sentinel) and the `PoreMigration` class: fields `(phi, T, rho)`, `needs_gradients() == true`, `has_flux(2)`, the derived-field keys `psi`, `mu`, `T`, `rho_eq`, `chi`, the two factories `sloth_parameters()` and `nondim_parameters()`, and the temperature-profile pair (`enum class TemperatureProfile {Sine, Ramp}` + the static `initial_temperature(y, ly, radius, params, profile)`, §5's two `T0` forms) |
| `src/models/PoreMigration.cxx` | the pointwise thermodynamics (`rho_of`, `psi_of`, the three `psi` partials by the implicit function theorem, `psi_eq`, `dpsi_eq/dT`, `a_vap`, `a_sol`, `chi`, `rho_eq`, `rho_eq_phi`, `rho_phi` (the FULL fixed-`psi` derivative, `rho_eq_phi + C_phi (psi - psi_eq)`), `potential_mobility`, `reference_diffusivity_rho`), the two `T0` forms (`initial_temperature`, §5), the symbols, the density path, the flux path, the `p` and `W` callables, and the collective-safe per-cell refusals |
| `src/CMakeLists.txt` | the new source in the hand-written list (`models/ThermalPhaseField.cxx` style) |
| `tests/test_pore_migration.cxx` | the three M-a gates in one binary; `argv[1]` selects `constitutive`, `kernel_vs_callable` or `psi_diffusion` (default: all three) |
| `tests/CMakeLists.txt` | the three ctest entries `pore_migration.constitutive`, `pore_migration.kernel_vs_callable`, `pore_migration.psi_diffusion` |

**M-b, implemented (2026-11-10):**

| file | content |
|---|---|
| `tests/test_pore_migration_relax.cxx` | the three M-b gates in one binary; `argv[1]` selects `conservation`, `equilibrium` or `linearisation` (default: all three) |
| `tests/CMakeLists.txt` | the three serial ctest entries `pore_migration.conservation`, `pore_migration.equilibrium`, `pore_migration.linearisation` (`TIMEOUT 600`) |

The measured outcomes, every one of them reproduced as a `GOLD` line by the gates (the numbers
below are the POST-`fix-9` re-run values, measured 2026-11-10 at `d3de8b4`; `fix-9`, §11 item 9,
changed the `rho` source to `(rho_phi - b) d_t phi`, and `fix-10` (committed as `a4c6725`) changed
the source coefficient to the full `rho_phi` derivative, so the `GOLD` lines a run prints are
always the authoritative ones):

- **G3.** The frozen-`phi` structural leg disables the reference diffusivity so the flux
  divergence is the only surviving term, and moves `mean(rho)` by `0.0` over 100 steps (the
  divergence's `k = 0` is exactly zero, with no roundoff path from the density to hide behind).
  The coupled leg's drift `-7.52e-5` is accounted for by the accumulated model
  source `-7.5196e-5` to `1.5e-12` relative, and the source against `(rho_phi - b) Delta phi`
  agrees to `1.9e-5` relative (D-2's lag is first order, as stated there).
- **G4.** The uniform `(phi, rho) = (1/2, rho_eq)` state is bit-frozen over 100 steps. The flat
  laminate's centroid drift over 200 steps is exactly `0` at the `1e-13` pin -- the first run's
  apparent `1.055e-6 Ly` shift was an unpaired-endpoint artifact of the centroid quadrature
  (the periodic seam node `gj == 0` was weighted at `y = 0` instead of the trapezoidal
  `Ly/2`), fixed in `strip_centroid` and oracle-reviewed 2026-11-10; no migration without a
  gradient. The concentration flux on the initial state, with analytic derivatives, is
  `4.0e-16` -- the implicit-function cancellation
  `dpsi_drho d rho_eq/d phi + dpsi_dphi = 0` at `psi = psi_eq` (where the full `rho_phi`
  reduces to `rho_eq_phi`), which no M-a gate exercised. The interface energy
  after 300 steps is `12.6146` at 320 (`3.8e-3`, tol 2%) and `12.5690` at 448 (`2.1e-4`, tol
  2e-3) against `2 sigma Lx = 4 pi = 12.5664`, with the refinement trend asserted (448 error <
  320 error); the two-grid spread `3.62e-3` is DESIGN section 6's dealias-band prediction.
- **The linearisation.** At `phi = 0.1` (the gas well, `p' = 0.243`, so the coupling is live)
  the finite-difference Jacobian of the model's own `explicit_rhs` matches the closed forms
  built from the model's callables to `1e-8`, and the gate keeps TWO objects apart.
  (i) The constitutive point (`rho = rho_eq`, so `psi = psi_eq`): the fixed-`rho`
  self-relaxation `dN_phi/dphi = -M W'' - a c` is `-220.74`, the restoring sign §7 means, and
  `det = 0` is structural (`rho_phi = c` at that state, so the `rho` row is proportional to the
  `phi` row). (ii) The coupled equilibrium (`N_phi = 0`, at `psi - psi_eq = +142.2`): the
  nonzero eigenvalue is the trace and it is POSITIVE -- a saddle, `+393.60` at fix-10
  (`+402.07` at fix-9), checked against the documented value by
  `trace_near_gas_well_documented` -- because the `C_phi (psi - psi_eq)` share of the derivative
  dominates `-b` there. The gate therefore pins (i) as the design's restoring sign and (ii) as
  the documented saddle value, so neither can drift silently, and it makes no pair-stability
  claim about either. At `phi = 1/2` the state is stationary but UNSTABLE:
  `lambda = +240.36`, the barrier top (`-M W''(1/2) = +M omega`), recorded as the positive
  control. The pair is NOT nilpotent -- nilpotence would need `c = b`, which the `rho_v` term
  breaks (`b - c = p' rho_v`, §7). Both invariants (`trace = sum lambda`, `det = product
  lambda`) are checked.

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
  2/3 band); the interface is G4's object. Section 11 item 9 records the interaction as a
  measured resolution limit (its instability half is fixed in `fix-9`).
- **The uniform barrier state is stationary, not stable.** `W'(1/2) = 0` freezes it (G4 leg i),
  but `W''(1/2) = -omega` makes its linearisation positive. Section 7's 2x2 kept only the
  coupling terms and omits the `-M W''` entry; the linearisation gate pins both signs so the
  omission cannot turn into a stability claim.

**M-c, implemented (2026-11-10):**

| file | content |
|---|---|
| `tests/test_pore_migration_migration.cxx` | G6 in one binary; `argv[1]` selects `migration`, `refined_filter` or `loading`. Three direction legs (stock `dT = +0.1`, stock `dT = -0.1`, the SI-sign `dH = 5 R T_ref` leg) plus the stock leg with the filter off, the 2D seam-correct centroid quadrature (the M-b `strip_centroid` convention on BOTH axes), the least-squares window velocity, the live-state source integral, and the kinetic-limited reference velocity from the model's own callables; and the `loading` gate (§5's ramp alternative, G6-loading in §9): the ramp's exact identities, the sampled spectral-derivative pins on 256^2 (the sine against `grad_temp`, the ramp against its own analytic peak and its seam node against zero), and one ramp `T0` migration leg against a same-window sine reference. The bare binary runs ALL gates; each ctest entry passes its gate explicitly so the others do not add to its runtime |
| `tests/test_pore_migration_rank_invariance.cxx` | `np` 1/2/4 on a small migration state (64^2, `thickness = 0.5`, `eps/dx = 5.1`, 20 steps): the np=1 entry writes the HDF5 anchor (the GLOBAL fields plus the hexfloat Lyapunov), np=2/4 load it on their own decomposition and `memcmp` the slabs; the Lyapunov at `1e-12` (the one non-bit comparison) |
| `tests/test_pore_migration_si_stability.cxx` | `pore_migration.si_stability` (argv-selected): the SI initial state (64 x 128) for 20 steps at `dt = 1e-11` (eight substeps), a SMOKE / no-refusal gate at a window too short to decide stability (20 steps is `2e-10 s`, `0.18` e-folds of the pre-fix-9 mode); and `pore_migration.si_window_scan`: the production SI state at 320 x 640 / 448 x 896 / 600 x 1200 at `dt = 1e-12` (four substeps, 400-step cap), the reachable-window scan of §11 item 9 (§9 G0-window). The clamp block of `test_pore_migration.cxx` is the clamp's own regression gate |
| `tests/CMakeLists.txt` | `pore_migration.migration` (`TIMEOUT 600`), `pore_migration.refined_filter` (`mpirun -np 4`, `TIMEOUT 2400`, `LABELS mpi`, the 2026-11-11 refined-grid leg, G6-refined in §9), `pore_migration.loading` (`TIMEOUT 900`, the argv-selected §5 ramp gate, G6-loading in §9), `pore_migration.rank_invariance_{1,2,4}` (the fixture pattern, `LABELS mpi`), `pore_migration.si_stability` (`TIMEOUT 300`, the argv-selected 64 x 128 smoke), `pore_migration.si_window_scan` (`mpirun -np 4`, `TIMEOUT 2400`, `LABELS mpi`, the §11 item 9 window scan, G0-window in §9), `pore_migration.cli` (`TIMEOUT 300`, the script the CLI lane owns; green on `fix-9`, and the script pins the SI configuration at `dt = 1e-12 s` with 4 substeps, §11 item 9) |
| `examples/16_pore_migration/{README.md,pore_migration.cxx,pore_migration.py}`, `src/cli/pore_migration_run.cxx`, `src/python/pore_migration.cxx`, `scripts/check_pore_migration_cli.sh` | the rest of M-c, implemented in the same round (the CLI check is `pore_migration.cli`; the example's Python mirror is covered by `examples.python_smoke`). All three SI drivers share the `dt = 1e-12 s` / 4-substep pin and the 40-step (`4e-11 s`) window of §11 item 9, and the CLI's DEFAULT grid is the 320 x 640 production one: the square 320 x 320 smoke grid has a shorter explicit window (measured clean at 35 steps, divergent at 40 at `dt = 1e-12`, since its `eps/dy` drops to 3.2). The CLI builds field 1 from `PoreMigration::initial_temperature` and selects the profile with the JSON key `t_profile` (`"sine"`, the default and byte-identical to the pre-key IC, or `"ramp"`, §5's alternative; an unknown value is refused with exit 2, like an unknown key). The example follows `OutputSeries` and inherits the two traps `AGENTS.md` names: the heFFTe r2c forward clobbers a live real input (the backend stages it, and the example must not bypass the backend), and `Field::host(i,j)` throws on a 3D field, so a 2D example with `Nz = 1` is the only place the 2-argument form is legal |

The G6 numbers, every one of them a `GOLD` line the gate re-prints (the values below are the
POST-`fix-9` re-run measurements at `d3de8b4`; `fix-9` changed the `rho` source and `fix-10`'s
full `rho_phi` derivative committed as `a4c6725`, so the `GOLD` lines of a run are the
authoritative ones):

- **The direction, in both signs of `d psi_eq/dT`.** At the stock non-dimensional set
  `d psi_eq/dT(T_ref) = dH/T_ref^2 - 2.5 R/T_ref = -1.5 R/T_ref` because the set takes
  `dH = R T_ref` (the SI set has `+0.1439`, `dH/T^2 = 0.154` against `2.5 R/T = 0.0104`). The
  non-dimensional slope is small in magnitude, and NOT zero: it is exactly `-1.5 R/T_ref` at
  `T_ref = 1`, since the chain term `dH/T^2 = 1` is outweighed by the `-2.5 R/T = -2.5 R` term by
  a factor 2.5, not cancelled by it. The
  pore migrates toward the side where `psi_eq` is higher: measured `v_y > 0` (toward the
  cold side, `+y`, since `dT = +0.1` puts the hot face at `y < Ly/2`), and `v_y < 0` with the
  gradient flipped, mirror-symmetric to the parity pin. The SI-sign leg
  (`evap_enthalpy = 5 R T_ref`, `d psi_eq/dT = +2.5 R/T_ref`) migrates the OTHER way, toward the
  hot face: that is section 2.2's physical statement, measured end to end, and the pair is what
  referees `dpsi_dT` and the SolidGas sign (a zero-gradient state cannot: a parity-preserving
  sign error moves nothing there). The absolute velocities are `gold::record` lines, not pins.
- **The transverse drift.** `v_x` at roundoff; the `1e-12 Lx` pin is decades above it.
- **The rate, a RECORDED signal.** `v*` (diffusion-limited) comes from the model's own
  bookkeeping and the kinetic reference from the translating-profile integral,
  `v_kin = v*/(1 + M_psi I/(R xi rho_s_tilde M_phi rho_s T))` with `I = 2/(3 eps)` computed by
  quadrature of the discrete profile. At the stock set the resistance ratio is 1635, so
  `v_kin = v*/1636`; the measured `v_y/v_kin` at the pre-fix-10 binary was `0.559` (stock) and `-0.523` (hotside, signed; current gate: `0.43237` / `-0.21528`),
  and `v_y/v*` is recorded alongside. No band exists: the window is not a settled steady state
  and the kinetic reference is leading-order (the paragraph after §9's table), so every rate
  line is a `gold::record`. An earlier revision's `[0.01, 0.5] v_kin` band was calibrated against
  the unnormalised reference and is gone.
- **No settled steady state, stated rather than implied.** The pore's area falls
  `3.156 -> 2.63` over the 400-step window: the Gibbs-Thomson drive `sigma/R = 1` is seven
  times the gradient drive `|d psi_eq/dT| 2R|G| = 0.15` at the nondim set, so the pore dissolves
  while it migrates and the centroid velocity (the odd part of the response) is still growing
  when the window closes. The pins are one-sided signs at that tolerance, and the rate is
  recorded.
- **The mass bookkeeping.** The transport's `k = 0` is structurally zero, so `mean(rho)` must
  move by exactly the accumulated latent source: measured `+7.553e-6` against `+7.553e-6`,
  residual `3.8e-8` of it (the live-state evaluation against the solver's band-limited copy;
  the dealiased-state evaluation agrees to `7e-12`). The `bookkeeping` pin is `1e-6` relative,
  with the residual measured at `2.7e-9`/`3.4e-9` of the source.
- **Rank invariance.** np 1/2/4: every field bit-exact against the np=1 anchor, the Lyapunov at
  `1e-12` (the `MPI_Allreduce` summation order), and the x axis never split (asserted).

**M-d, implemented (2026-11-11):**

| file | content |
|---|---|
| `tests/test_pore_migration_thermal.cxx` | the five serial legs in one binary (`argv[1]` selects; default all): `kernel` (the G1 pattern on `N_1`, `J_T` and `N_2`'s thermal term — independent transcriptions, two fixtures, the drop-one-term teeth, the `theta_ref` dual-form pin, the `rho_T` finite difference at fixed `psi`), `scheme` (the G2 pattern at both phase diffusivities), `conduction` (G5: the laminate pin, the pore record, the high-contrast transient), `bookkeeping` (the weighted-heat drift, the latent isolation, the mean transformation residual), `checkpoint` (the evolving-`T` bit-identical continuation) |
| `tests/test_pore_migration_thermal_rank_invariance.cxx` | np 1/2/4 with `evolve_temperature=true`: the field-1 flux indexing and the field-2 thermal source live under decomposition, the np=1 HDF5 anchor + the np=2/4 `memcmp`, and the ACTIVITY proof (`rho` moves by 1.4e-2 and `mean(rho)`'s move is accounted for by the accumulated source to 0.14% — positive coefficients alone do not prove the path runs) |
| `tests/CMakeLists.txt` | the eight phase-2 entries plus phase 1's `thermal_smoke` |

**The affine held-gradient mode ("M-d phase 4", implemented 2026-11-11, §11 item 10):**

| file | content |
|---|---|
| `include/alouette/models/PoreMigration.h` + `src/models/PoreMigration.cxx` | `PoreGeometryLayout` (origin, spacing, global length, the rank's `local_y0` and `ny`) and `set_geometry`/`has_geometry`; the affine mode's per-cell `Theta`, its kernel-evaluation preconditions (missing geometry, 3D refusal, positivity of both temperatures), the thermodynamics at `Theta` in `explicit_rhs`/`flux_density`, the `psi_T E` term in the `rho` flux, and `derived_field("Theta")`. The constructor's `mobility`/`diffusivity_vapor` refusals are GONE; the `evolve_temperature` requirement stays |
| `src/cli/pore_migration_run.cxx` | builds the layout from the grid (per-rank `local_y0`) before stepping when `evolve_temperature && imposed_gradient != 0`, prints the affine mode, and adds `Theta` to the derived-frame candidates (it appears only in the affine mode). JSON keys unchanged |
| `tests/test_pore_migration_affine.cxx` | the affine gates: `kernel` (the independent affine transcription, the non-zero y offset, the two negative controls and the refusals, the `dim == 2` control and the `layout.ny` extent refusal), `migration` (`+E`/`-E`/free control, 256², the G6 window), `seam` (the AMENDED regression numbers at the matched snapshot time, the long-window record explicitly unresolved as a seam-budget claim), `rank_invariance` (the np 1/2/4 anchor fixture, per-rank geometry), and the two MPI refusal regressions `global_3d` (a 3D global grid in one-plane slabs) and `collective` (a rank-asymmetric missing layout) |
| `tests/test_pore_migration.cxx` (refusals block) | the constructor's two removed refusals are replaced by the kernel-evaluation behaviour: the live `E != 0` model constructs, refuses its first step WITHOUT a geometry, and steps with one |
| `tests/test_pore_migration_thermal.cxx` (the held-gradient fixtures) | the two E-form fixtures (`thermal_kernel`'s conduction fixture and G5) now hand the model the SERIAL layout, and the kernel fixture's hand transcription evaluates the thermodynamics at `Theta` (the G5 T fields are unaffected: `k(phi)`/`c(phi)` do not depend on `T`) |
| `tests/CMakeLists.txt` | the eight new entries: `pore_migration.affine_kernel` (900 s), `affine_migration` (1200 s), `affine_seam` (1200 s), the `affine_rank_invariance_{1,2,4}` fixture trio (`LABELS mpi`, 900 s), and the two MPI refusal regressions `affine_global_3d` / `affine_collective` (`LABELS mpi`, 300 s) |
| `scripts/check_pore_migration_cli.sh` | the affine CLI probe: a small O(1)-coefficient 2D box, two steps, the banner, a reader-verified frame and the derived `Theta` array; the existing legs unchanged |

The equations (§2.2's field-1 block, now implemented):

```text
c(phi) d_t T = div( k(phi) (grad T + E) ) + S_lat
c(phi)  = p c_s + (1-p) c_g                     (p clamped; TwoPhaseHeatCapacity)
k(phi)  = (p k_s + (1-p) k_g) xi                (p clamped; TwoPhaseConductivity)
S_lat   = dH xi rho_s_tilde p'(phi) d_t phi     (p' UNCLAMPED; + sign: condensation warms;
                                                 the p' weight is a port addition, the
                                                 reference's source lacks it, §2.3)
E       = (0, -imposed_gradient, 0)             (0 = the free-mean form)
```

and the concentration equation gains the thermal source the reference's
`TemperatureTimePotential` carries (`ThetaPsi.hpp:87-116`; the residual gains
`+theta_ref (T-T_old)/dt`, `TemperatureTimePotentialNLFormIntegrator.tpp:293-304`) —
the term the first M-d design draft MISSED and the oracle's design review caught:

```text
d_t rho = div(M_psi grad psi) + (rho_phi - b) d_t phi + (rho_T - theta_ref) d_t T
rho_T     = d rho/dT at fixed (phi, psi) = -T chi dpsi_dT    (the implicit-function
            theorem on the model's own psi_of; dpsi_dT already carries the rho_eq_T
            and C_T (psi-psi_eq) shares, so the source and the inversion cannot drift)
theta_ref = (1-p) rho_v_eq/T (1.5 - psi/R) + psi chi         (the reference's OWN
            approximate coefficient, transcribed verbatim, NOT rho_T; the mu_dep
            branch refused, the item-2 stance)
```

The decisions, each oracle-adjudicated (ora-1, two rounds, APPROVE-WITH-CHANGES both
times; every amendment folded before implementation):

- **D-Md-1 (the split).** The framework adds `div(J)` undivided, so the flux carries the effective diffusivity and the density carries the exact correction: `L_1 = -A_T k^2`, `J_T = (k/c)(grad T + E)`, `N_1 = -A_T lap T + (F.grad c)/c^2 + S_lat/c` with `F = k(grad T + E)` (the identity `div(F)/c = div(F/c) + (F.grad c)/c^2`). The unfiltered differential expressions are algebraically equivalent; the implemented filtered operator APPROXIMATES the equation with a measured spatial residual (the `1/c` and `k(phi)` products are not band-limited and the 2/3 mask is not exact dealiasing for them) — measured, not claimed.
- **D-Md-2 (the reference diffusivity).** `A_T` defaults to the midpoint `half(k_s xi/c_s + k_g xi/c_g)` (`reference_diffusivity_T < 0` the sentinel; 0 fully explicit; a positive override documented as losing the homogeneous guarantee below `a_max/2`), superseding §4's table sketch `A = (k_s+k_g)xi/(2c)` (not a diffusivity midpoint unless `c` is one phase's). The homogeneous-constant-coefficient proof gives `|R| <= 1` for every dt iff `A >= a_max/2`; with `a_min ~ 0` (SI) the midpoint sits exactly at the bound — stable, weakly damped at the worst high-frequency mode, documented, no arbitrary margin added. The proof covers homogeneous coefficients only; the heterogeneous operator's stability is EVIDENCE (the high-contrast transient leg), not a theorem.
- **D-Md-3 (the held gradient, §5 item 4's choice, made and recorded).** A free-mean periodic `T` decays to uniform, so G5's flux-continuity reference is unreachable in that form; the E form reaches it, and the dynamics finds the steady state BY ITSELF (the E term continuously drives it; no k=0 pin, which is an M4 fixed-point-iteration device, not a dynamics device). AT M-D THE E FORM WAS CONDUCTION-ONLY: `imposed_gradient != 0` was refused unless `evolve_temperature` with `mobility == 0` and `diffusivity_vapor == 0`, because the model's thermodynamics evaluates on the periodic field while the physical temperature is `Theta = T_periodic - imposed_gradient (y - Ly/2)`, which the model could not form (no coordinates in the density path). §11 item 10 has since built that hook, so the CONSTRUCTION REFUSALS ARE GONE: the geometry is enforced at kernel evaluation instead, the thermodynamics is evaluated at `Theta` in every coupled path, and the coupled held-gradient mode is the affine mode (`pore_migration.affine_{kernel,migration,seam}`). Field 1 in held-gradient mode is still `T_periodic`, a POSITIVE reference plus the periodic correction (the kernels require both `T_periodic > 0` and `Theta > 0`); `derived_field("Theta")` now exposes the physical temperature, and the derived thermodynamic arrays (`rho_eq`, `chi`, `M_psi`, `psi`, `mu`) are evaluated at `Theta` too. The conduction-only configuration remains a legal special case (`mobility = diffusivity_vapor = 0`), with the same passive-`rho` semantics as before.
- **D-Md-4 (the passive rho).** With the thermal source, `mobility = 0` and `D_v = 0` no longer imply frozen `rho`: the conduction-only configuration still moves `rho` passively through `(rho_T - theta_ref) d_t T`. The term is NOT suppressed in held-gradient mode; `rho` and its thermodynamic derived arrays are documented as passive auxiliary quantities there (they do not feed back into conduction because the phase mobility is zero).
- **D-Md-5 (the lagged thermal rate).** `rate_T_full = [k lap T + grad k.(grad T + E) + S_lat]/c` is the full continuum rate assembled pointwise, the D-2 discipline, and an INDEPENDENT pointwise assembly of what the framework computes spectrally: a spatial discretisation discrepancy in addition to the D-2 temporal lag. On the smooth mean-level fixture the discrepancy share shows NO SPATIAL DEPENDENCE RESOLVED BY THAT DIAGNOSTIC (grid-independent to 1.2e-8 relative there, halving exactly with dt — the temporal lag); the review round added the general evidence, an INSTANTANEOUS pointwise comparison with unequal capacities, a max-norm residual and spatial refinement with a positive control, so the claim no longer rests on one diagnostic.

The measured outcomes, every one a `GOLD` line the gates re-print:

- **G5's laminate pin.** The slope ratio `3.57142818056` against `k_s/k_g = 3.57142857`, **1.09e-7 relative** (tolerance 2%), 361 settling steps at both grids, the doubled-time confirmation (`1.71e-9`/`2.49e-9` against the `2e-8` budget), the flux variation `6.12e-6`, the solid-side symmetry `1.57e-13`/`7.0e-9`, the steady fluctuation amplitude `0.0434` (the design review's `|E|(k_s-k_g)/(k_s+k_g) pi/2 = 0.0442` prediction). The 128² error `1.66e-5` against the 256² `3.91e-7`; the refinement trend asserted above the noise floor. The fitting windows follow the pre-registered `>= 3 eps` rule (the review round moved them; the conductivity deficit at `3 eps` is `~2e-15`).
- **The pore leg, recorded.** Measured through the axial line `x = Lx/2` (the review round caught the first record sampling an x-averaged strip and, for the flux, the domain's left edge — both corrected): gas-centre `-0.0767`, far-field solid `-0.0424`, ratio `1.806` (the isolated sharp-inclusion REFERENCE is `2k_s/(k_s+k_g) = 1.5625`; the difference from it mixes the diffuse interface, the finite pore and the periodic images, and is not decomposed here), the pole flux `-0.0787` against the far `-0.0970`, the local pole mismatch `2.1e-1` — a geometry-inclusive diagnostic, no pin.
- **The kernel leg.** `N_1`/`N_2`/`J_T` against the independent transcriptions at `2.8e-16`-`3.2e-15` (scaled); `theta_ref` exact against the ThetaPsi transcription with the two algebraic forms agreeing to `6.9e-16` (the implementation uses the DIRECT form; the cancellation-avoiding form is pinned equivalent, not assumed); `rho_T` against the fixed-`psi` finite difference at `8.9e-11`; the clamp pins exact at the `phi = -0.05/1.05` overshoots; every drop-one-term tooth above 1% (the `rho_T - theta_ref` difference driven to 14.5%, not each coefficient separately).
- **The scheme leg.** The signed one-step amplitude against the exact `R(k)` at `1.6e-15`-`9.5e-15` over `dt = 1e-3`-`1e3` (the solid's sign flip at `dt >= 1e2` included), `|R| <= 1` throughout, first order at three levels (`0.9991`-`0.9996`), the numerical/continuum ratio `1.0000708` RECORDED (backward Euler decays slower than the exact exponential; no `<= 1` assertion).
- **The bookkeeping leg.** The weighted-heat drift halves exactly with dt (64²: `-2.34e-7/-1.17e-7/-5.84e-8`) and is grid-independent to `3.8e-9` relative (the residue is temporal): `mean(c T)` is NOT structurally conserved — the split's `hA <c, Delta Delta T>` term survives for variable `c` — measured, not claimed. The latent-isolation identity at `4.24e-3` relative with the D-2 lag halving (ratio `1.99`). The mean transformation residual `1.0e-14` (pin `1e-9`). The INSTANTANEOUS spatial-residual comparison (unequal capacities, the pointwise `rate_T_full` against the framework's filtered spectral rate, max and L2 norms, no time step) measures `5.34e-14`-`3.24e-12` across 64/128/256² on the smooth state (bound `1e-9` relative). Its POSITIVE CONTROL is the GENUINE framework-rate one (the closure round replaced the first construction, which evaluated the nonlinear expressions from the UNFILTERED input and so demonstrated only output projection): `phi` and `T` each carry a `k = 11` mode, RETAINED at every grid used (`3*11 <= 64`), whose PRODUCTS (`k(phi) grad T`, the `1/c` coefficients) land at `k = 22+`, above the coarse cut; both sides evaluate from the 2/3-masked input, exactly the band-limited copy the integrator shows the model. Measured `2.93e-2` at 64², `2.85e-5` at 128², `9.90e-12` at 256² (each refinement shrink asserted `>= 100x`): the diagnostic demonstrably sees the per-component truncation of the products and loses it under refinement.
- **The checkpoint.** The fixture now runs `evolve_temperature=true` (the review round caught the first version testing frozen-`T` restart while claiming the evolving path — the exact "a check that passes while the named path is frozen" pattern this note's §10 M-a record warns about): `T_move = 7.66e-4` (floor `1e-4`) before the restart, then the continuation BIT-IDENTICAL (`memcmp` over all three fields); the checkpoint metadata does NOT verify model parameters and no claim says it does.
- **Rank invariance.** np 1/2/4: the fields bit-exact against the anchor, the Lyapunov at `1e-12`, the x axis never split, and the THERMAL-SPECIFIC activity proof (the review round caught the first version's total-`rho` assertions, which phase kinetics and vapor transport satisfy with no temperature evolution at all): `T_change = 2.20e-2` (floor `1e-4`), the ABSOLUTE thermal-source integral `1.09e-4` (floor `1e-5`; the assertion's quantity — the SIGNED integral `9.07e-5` is recorded alongside, `2.7%` of the total source `-4.03e-3`), all reproduced bit-identically across np.
- **The refusal coverage.** The three computed-value refusals (a non-finite `A_T` at the symbol; a non-finite computed density; a non-finite computed thermal flux) are pinned by fixtures that ISOLATE their guard: the flux fixture calls `flux_density()` directly on a finite hand-built state (a subnormal heat capacity makes `k/c` overflow; the density path never runs, so the exception can only come from the flux guard), and its NEGATIVE CONTROL — the guard commented out in a throwaway edit, the check FAILS, the model restored byte-identical — proves the test tests the guard. A test that cannot fail when its guard is removed is not a test of the guard.

One fixture deviation from the pre-registered protocol remains, measured and reported by the
implementer (recorded here, not silently widened): the settling criterion was tightened one
decade (`1e-9` -> `1e-10` per-step) because a slow residual mode survived the looser test (the
doubled-time gas slope moved `2.5e-8`, 25% over its budget; at `1e-10` both doubled-time checks
pass with 8x margin at the SAME 361 steps). The first record also carried a fitting-window
deviation (`1.75 eps`, claimed unattainable at `3 eps`); the review round corrected the
geometry (the solid connects across the periodic seam, so up to `Ly/4 = 5.24 eps` is
available) and the windows were MOVED to satisfy the `>= 3 eps` rule, resolving that
deviation rather than re-labelling it.

The stability record (§7's "implicit by a factor of about 45" question, answered): the gas
diffusivity `a_g = k_g xi/c_g = 4.43e-3 xi` m²/s against `dx = 3.125e-7` gives
`dt a_g (pi/dx)^2 ~ 4.5e2` at `dt = 1e-9` on the single-axis full-Nyquist convention
(`~2e2` under the 2/3 filter; §7's own "factor of about 45" is the same arithmetic at
`dt a_g/dx^2`) — the implicit `A_T` handles it (the homogeneous proof is
dt-unconditional). The latent scale is `dH xi rho_s_tilde = 3.085 J/m³` (the characteristic
`Delta T` scales `7.97e-7 K` in the solid, `2.17e-2 K` in the gas; per-step heating depends on
the phase rate). The free-mean form's honest behaviour, correcting the first design draft's
claim: a periodic field has ZERO mean gradient; what survives the SLOTH window is the
sine-mode amplitude (the homogeneous-solid lowest mode loses ~0.23% over `1e-6 s`), while the
GAS equilibrates repeatedly (`Fo ~ 7.1`, §7) — so a coupled free-mean run's interface drive
differs from the frozen-`T` run's once the gas equilibrates. The M-c pins stay
`evolve_temperature=false`; the SI drivers are unchanged.

## 11. Open items and risks

Hardware scope note: the MPI evidence in this note covers only the recorded rank counts
(np 1/2/4 fixtures); it establishes neither GPU support nor >=1024-rank weak scaling
(AGENTS.md's standing non-claims — there is no GPU on this machine and only 4 physical
cores).


1. **RESOLVED at the M-a close: the law's solid concentration is `rhos_tilde`, not `rho_s`.** §3.2.
   SLOTH's `ConcUpdate` receives `rho_s_tilde` through the shared `solid_phase_concentration` key
   (`main.cpp:143`), and the rho IC uses `vapor_in_solid = rhos_tilde`, so SLOTH's law and its
   latent source agree on the scaled inventory; the port now transcribes that exactly
   (`rho_eq`/`rho_of` use `rhos_tilde`; the physical `rhos = 3.91e4` survives only in the AC
   SolidGas driving force, as in the reference run). This also removes the double-precision
   exposure: `rho` spans `[rho_v_eq, rhos_tilde]`, about `8`, not `6e10`, and the §7 stiffness
   drops from `3.7e19` to the loop gain `4.71e9 s^-1`. G4's drift leg and G6's rate comparison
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
4. **RESOLVED in M-c: the r2c and `host(i,j)` traps reach the example directly.** The example
   goes through `OutputSeries` and the backend, never a raw `forward` on a live field (the heFFTe
   2.4.1 clobber, `fft.r2c_input_preserved`), and it uses the 2-argument `host(i,j)` only because
   the model is 2D (`Nz = 1`); a field with `Nz > 1` refuses it (`field.access_contract`). The
   same two rules are what the M-c gate's own centroid quadrature follows.
5. **Periodic images set a floor on G6's rate comparison.** With the pore at `Lx/2` and
   `2R = Lx/2`, the pore is `R` away from its own image, and the vapour field around it sees the
   periodic lattice. The rate comparison therefore needs either a ratio between two box sizes or
   a registered tolerance that accommodates the image; a single-box absolute number is not
   defensible. MEASURED (M-c): the image is not what limits the comparison, and the rate is a
   RECORDED signal, not a pinned one (§9). The kinetic series resistance is 1635x
   `xi rho_s_tilde` at the stock set, with the profile integral `I = 2/(3 eps)` in the
   normalisation (the committed gate's form, §9's paragraph after the table), and the pore
   dissolves over the window (area `3.156 -> 2.63` at the pre-fix-10 binary), so the measured velocity was `0.559 v_kin` then (current gate: `0.43237 v_kin`)
   and is recorded against `v*` as well. Two box sizes
   would not have moved either number to `O(1)`.
6. **The interface energy has a zero margin in the dealias band.** §6's numbers (`k_cut` at
   `0.94 eps`) mean the G4 gold sample is expected to move a little between 320 and 448. It is
   recorded on both grids for that reason, and a single-grid value is not a pin.
7. **RESOLVED at the M-a close (item 1): the port's stiffness is the `4.71e9 s^-1` loop gain.**
   §7. With the law on `rhos_tilde` the pair rate at `psi = psi_eq` is the `4.71e9 s^-1` loop
   gain, and the arithmetic at `dt = 1e-9 s` with four substeps is inside `dt lambda < 2`
   (`dt_sub a b = 1.8` at the `phi ~ 0.726` peak). That is NOT the bound the SI drivers hit:
   their refusal is a fixed TIME, independent of `dt` and of the substep count (the 2026-11-10
   measurement in item 9), so they are pinned at `dt = 1e-12 s` with 4 substeps. A
   `rhos`-in-the-law
   variant would instead need a constant negative shift in `L_0` or a local equilibrium solve;
   substepping closes neither at `3.7e19`. The linearisation's sign, trace and determinant checks
   remain the gate (`AGENTS.md`: a sign error in `A11` nearly flipped a verdict). `S_phi` cannot
   help either rate (§7): `S` shrinks the damping factor, it never adds it.
8. **The `c_g` number has two values in the source tree.** §8 D-8 records which one is in force.
   The port's parameter struct makes the choice explicit, which is the only durable fix.
9. **RESOLVED in `fix-9` (2026-11-10): the double-counted `rho` source, the clamp, and the
   `phi`-`rho` growing mode; the source coefficient's remaining half-approximation was closed in
   `fix-10` (below). What stays a recorded limitation is the SI example's resolution.**
   **The dealiased state and the constitutive inversion.** The solver evaluates the model
   on the 2/3-filtered state, and the two-parabola inversion amplifies the filter's error by
   `1/chi` (up to `1e4` near `phi = 1`): at the factory `thickness = 0.05` the filtered state
   sits `~176` (320^2) to `~659` (128^2) off `psi = psi_eq`, with a spurious flux `|J| ~ 1.6-3.9`
   at the interface. It does not move the M-b gates (G3 runs a band-limited state; G4's centroid
   is symmetry-protected and the energy is recorded on two grids), and **G6 quantifies it
   instead of assuming it away**: the gate runs at `eps/dx = 6.11` (256^2, `thickness = 0.15`,
   `R/eps = 6.7`), where switching the 2/3 filter OFF moves the measured migration velocity by
   `15.3%` (`v_y` `0.00729 -> 0.00841`; the `dealias_sensitivity_recorded` GOLD line) under the
   faithful full-`rho_phi` source of `fix-10`, against `0.22%` at HEAD under the `fix-9`
   equilibrium-only coefficient and `17%` at 128^2 (`eps/dx = 3.05`). **The pre-registered 2%
   band is RETRACTED, not widened.** It rested on this item's premise that at `eps/dx = 6.11`
   the 2/3 filter is a sub-percent effect, and that premise was measured under the incomplete
   coefficient. With the faithful source the premise is FALSE at this grid: on the gate's
   off-equilibrium interface (`psi_departure` = 200..370) the `T (psi - psi_eq) chi_phi` share of
   `rho_phi` is ~200x `rho_eq_phi`, so the filter's interface error is amplified into the `rho`
   source rather than carried only by `1/chi`. What the filter control still PINS is the
   filter-independence of the migration DIRECTION (the no-filter `v_y` keeps its sign) and
   order-of-magnitude agreement (`|v_no_filter - v_stock| <= 0.5 |v_stock|`, a POST-REVIEW replacement criterion, not pre-registered; the
   measured 15.3% sits a factor 3.3 inside it). The sub-percent claim is deferred, not abandoned:
   a refined grid at `eps/dx ~ 12` (512^2 at `thickness = 0.15`) is where it would be
   re-established. **RE-ESTABLISHED at that grid (2026-11-11), by the measurement this
   sentence asked for.** ctest `pore_migration.refined_filter` runs the stock G6 leg's exact
   configuration at 512^2 (`thickness = 0.15`, `eps/dx = 12.22`, `R/eps = 6.7`, `dT = +0.1`,
   `dt = 1e-3`, 400 steps, the same steps-100..400 window) with the 2/3 filter ON and OFF in
   one `mpirun -np 4` invocation (np=4 for wall time, not invariance: rank invariance is
   `pore_migration.rank_invariance`'s; measured 249 s in the 23-entry suite run, against the
   entry's 2400 s timeout).
   MEASURED: `v_y` = 0.00840603711 (filter ON) against 0.00840603774 (OFF), a relative
   sensitivity of **7.50e-8** (`refined_dealias_sensitivity_recorded` GOLD line), five decades
   inside the original 2% band, which the gate now CHECKS at this grid
   (`refined_dealias_band`). The two legs are not accidentally the same run: their
   `mean_rho_drift` differs by 1.0e-7 relative, and each carries the stock leg's direction,
   transverse and mass-bookkeeping pins (bookkeeping 1.3e-12 and 2.0e-15 relative). The two
   legs' `psi_departure` maxima differ (0.188 vs 0.143) and COEXIST with the negligible
   measured velocity sensitivity (7.50e-8); the diagnostic is a global maximum that records
   neither its location nor the local mobility, so no causality is claimed for that spread.
   So the 15.3% at `eps/dx = 6.11`, consistent with the mechanism recorded above (the filter's
   interface error amplified into the `rho` source through `T (psi - psi_eq) chi_phi`), is a
   resolution effect of THAT grid; at 12.22 the filter no longer moves this observable. The
   17% at 128^2 was measured under the incomplete coefficient and no error law is claimed
   across the three. The 2% band is a
   HARD assertion at this grid: a sensitivity above it **FAILS** `pore_migration.refined_filter`
   and **REOPENS this item**, which stays open until a reviewed change to the gate (the 256^2
   control's 50% order-of-magnitude pin is not an alternative acceptance). There is no runtime
   fallback and the band is never widened around an observation; `FILTER_BAND_NOT_REESTABLISHED`
   is a diagnostic printed after the failure is recorded.
   What stays a RECORDED LIMITATION is the SI example's side of the same question: it runs
   320 x 640 at `eps/dx = 3.2`, `eps/dy = 6.4`, `dt = 1e-12 s` with four
   substeps for 40 steps (`4e-11 s`, its README's table). Its coarser axis, `eps/dx = 3.2`, sits
   between the under-resolved M-b configurations above and G6's 6.11, so G6's measured filter
   sensitivity is
   NOT a statement about the example's resolution; the example is a demonstration of the coupled
   fields and the production budget, not a validation, and a production-resolution SI migration
   rate needs either the refined `eps/dx ~ 6` grid or a spectral-interface treatment.

   **The refined-grid SI window scan (2026-11-11): the `eps/dx ~ 6` grid was measured, and it
   does NOT reach a migration-meaningful window within its 400-step budget.** Gate
   `pore_migration.si_window_scan`
   (`mpirun -np 4`, one invocation for all three grids) runs the production SI initial state
   (`sloth_parameters`, eps = 1e-6 m, R = 2.5e-5 m, the 1e-4 m square box, the single-sine T0
   with `grad_temp = 1e5`, `mobility` = 0.125, the frozen temperature), at `dt = 1e-12 s` with
   four substeps, stepped until the model's coordinated refusal, the first NON-FINITE state
   (the same event one step earlier: the model refuses a non-finite input) or the 400-step cap
   (4e-10 s). The WINDOW is the time of the last verified-finite state. Measured (GOLD lines
   `pore_migration.si_window_scan.<grid>.*`):

   | grid | `eps/dx` | `eps/dy` | steps | window `t` [s] | end | `phi` at the end | `mean(phi)` | `max abs(rho-rho_eq)` | wall at np=4 (earlier batch run) |
   |---|---|---|---|---|---|---|---|---|---|
   | 320 x 640 | 3.20 | 6.40 | 40 | 4.0e-11 | non-finite at step 41 | `[-2.65e-2, 1.798]` | 0.8035 | 2.9e-5 | 24 s |
   | 448 x 896 | 4.48 | 8.96 | 134 | 1.34e-10 | refused at step 135 | `[-1.09e6, 2.16e5]` | -16.35 | 1.2e5 | 205 s |
   | 600 x 1200 | 6.00 | 12.00 | 400 | 4.0e-10 (CAP: censored) | cap | `[-8.1e-4, 1.0053]` | 0.8036 | 4.8e-8 | 1236 s |

   The window is strictly monotone in the coarser-axis resolution (`window(b) - window(a)` =
   9.4e-11 s, `window(c) - window(b)` = 2.66e-10 s, floor 5e-12 s = five `dt`), which confirms
   the resolution signature recorded above. The endpoints establish exactly this: two UNCENSORED
   last-finite times, 4.0e-11 s (320 x 640, non-finite at step 41) and 1.34e-10 s (448 x 896,
   refused at step 135), plus one HEALTHY CENSORED run, 600 x 1200, still finite at the 400-step
   cap with `phi` in `[-8.1e-4, 1.0053]` and `rho` 4.8e-8 off equilibrium, so its `>= 4.0e-10 s`
   is a LOWER BOUND, not a refusal time. The scan records last-finite times, NOT
   first-health-exit times: no claim is made here about how long either coarse state stayed
   inside a physical envelope (their endpoint values, `phi_max` = 1.80 and 2.2e5, are endpoint
   diagnostics only). The wall column is the earlier batch run's per-leg GOLD record (that run's
   total was ~1465 s; a second batch run measured 1445 s), and the final-source rerun measured
   1216 s total (41 / 239 / 935 s per leg).

   **The 2026-11-10 anchor does not reproduce at this HEAD and is superseded (measured
   2026-11-11 at 49f540f+).** The earlier record ("`~1.3e-10 s` at 320 x 640, i.e. 137 steps at
   `dt = 1e-12`") is the `d3de8b4`-era scan; the same grid at this HEAD ends at 40 steps
   (non-finite at 41), confirmed three ways: this scan, the committed example binary (40 steps
   survive, a 45-step request refuses) and an independent np=1 Python probe (refused at step 42
   at `dt = 1e-12`). The SI drivers' 40-step window is therefore AT its grid's edge, not at the
   documented 3.3x margin. The anchor predates `fix-10` (`a4c6725`, the full `rho_phi` source),
   which is the HYPOTHESISED cause; no bisect was run, so causality is not established. The
   AGENTS.md note and the example's own comments now carry the new measurement with this
   attribution.

   **Conclusion: this scan establishes NO production SI migration rate within its budget, and
   it does not reach a migration-meaningful window.** "Migration-meaningful" means a window
   comparable to the time for the vapour COMPOSITION (the potential field) to settle across the
   pore. With the temperature FROZEN in this run, that clock is the SPECIES diffusion of the
   `rho`/`psi` equation, `M_psi/(T chi)`, not the thermal diffusivity `alpha_g`. The chain of
   factors is the model's own: the constitutive law `rho = rho_eq + T chi (psi - psi_eq)` maps
   the potential flux `M_psi grad psi` to a `rho` flux with `dpsi/drho = 1/(T chi)`;
   `M_psi = (1 - q(phi)) xi D_v rho_vap_eq(T)/R` (src/models/PoreMigration.cxx:394-401, with
   `D_v` the header's `diffusivity_vapor` = 1e-3 m^2/s and `xi` = 1 in the SI set,
   include/alouette/models/PoreMigration.h:50-53), and in the gas branch `chi = 1/a_vap` with
   `a_vap = R T/rho_vap_eq(T)` (src/models/PoreMigration.cxx:248-249), so `T chi =
   rho_vap_eq(T)/R` and `M_psi/(T chi) = (1 - q) xi D_v`, i.e. `xi D_v = 1e-3 m^2/s` at `q = 0`.
   The settling time is therefore `R^2/(xi D_v) = (2.5e-5)^2/1e-3 = 6.25e-7 s`: the quasi-steady
   `v*` assumes the vapour field has settled into its Laplace profile, which takes order one
   such diffusion time. The longest window this scan reaches is 4.0e-10 s (a censored lower
   bound), 6.4e-4 of it, i.e. ~1563x short; reaching 6.25e-7 s at `dt = 1e-12 s` needs 6.25e5
   outer steps, ~1563x the 600 x 1200 window. The thermal diffusivity
   `alpha_g = k_g/c_g = 4.43e-3 m^2/s` (`R^2/alpha_g = 1.41e-7 s`) is a DIFFERENT clock and
   belongs to the M-d evolving-temperature equation (the conduction equation's own diffusion);
   in this frozen-`T` scan `T` never evolves, so it cannot set the vapour-settling time. What
   this measurement does NOT establish is that `eps/dx = 6` cannot reach the required time: the
   finest run was HEALTHY but CENSORED at the 400-step cap, so its window is a lower bound, and
   no refinement forecast is drawn from these endpoints. The remaining routes are the
   spectral-interface treatment or an implicit Newton scheme as SLOTH uses at `dt = 1e-9 s`;
   the cases tested here do not reach a migration window with explicit stepping. The centroid
   diagnostic points the same way: over the 600 x 1200 window the pore centroid moves
   6.4e-12 m, 3.8e-5 of a cell, so the scan records NO settled pore-centroid motion and claims
   no migration rate. Related:
   §7's linearisation omits the `-M W''` term; the M-b linearisation gate pins both of its signs
   (the gas well stable, the barrier top unstable), so the omission cannot become a stability
   claim.

   **2026-11-10 update, from the SI drivers' refusal: two mechanisms, both now fixed.** The SI
   drivers (`pore_migration_run`, the 320 x 640 example and its Python mirror) refused after a few
   steps. Two distinct mechanisms were measured, and `fix-9` addresses the second.

   (a) FIXED: the `phi > 1` branch. The closed form of §3.2's clamp paragraph: the unclamped
   `chi` crosses zero once `p - 1 > 1/k`, the inversion returns `+60.18` for a solid
   concentration, and the SolidGas term beats `-M W'`. Measured post-clamp at 64 x 128: step 1 is
   unchanged (`phi in [-0.0044, 1.0056]`, `max|rho-rho_eq| = 3.2e-8`) and step 2 moves from
   `[-10.08, 3.43]` (unclamped, step 3 NaN) to `[-0.021, 1.039]` (clamped; the refusal then
   arrived at step 4, from item (b)). G0's clamp block is the regression gate
   (`pore_migration.constitutive`).

   (b) FIXED in `fix-9`: the `rho` source counted the phase change TWICE, and the "growing mode"
   was the double count's. `rho` is the law `rho_eq(phi,T) + C(psi - psi_eq)`, so its own
   equilibrium part already contributes `rho_phi d_t phi` to `d_t rho`; the faithful transform of
   SLOTH's potential equation therefore adds only `(rho_phi - b) d_t phi` (§2.2), which for
   `xi = 1` and at `psi = psi_eq` is `-p' rho_v d_t phi`. The pre-fix code added `+b d_t phi`,
   i.e. `rho_phi + b`, and
   the linearised pair `[[-ac, a], [-abc, ab]]` (`a = M p' rho_s/chi`,
   `c = p'(rhos_tilde - rho_v)`, `b = p' xi rho_s_tilde`) then had the eigenvalues `0` and
   `a(b - c) = a p' rho_v`. Mind the object: `6.35177e9 s^-1` at 2000 K (`phi ~ 0.7263`) is
   `a c`, NOT the eigenvalue. The actual positive eigenvalue is `a(b - c) = 8.77568e8 s^-1`, also
   peaking at `phi ~ 0.7263`, and `dt_sub = 2.5e-10` gives `0.22` of it per substep (substepping
   cannot help a growing mode anyway: the step factor tends to `exp(lambda dt)`). With the
   corrected source the coupling-only eigenvalue at `psi = psi_eq` (where the full `rho_phi`
   reduces to `c`) is `a(rho_phi - b - c) = -a b = -4.70629e9 s^-1` at
   `phi = 1/2` (the `phi = 1/2` mixture `chi = 1.83e-11`): the coupling is RESTORING THERE (the
   `-M W''` entry sits outside this 2x2, §7). The sign
   story is corrected too: `c = p'(rhos_tilde - rho_v)` does change sign between the sets
   (`1e-3 - 0.368 < 0` non-dimensionally, `5e-6 - 6.07e-7 > 0` in SI), but
   `b - c = p'((xi-1) rhos_tilde + rho_v) = p' rho_v` does not, for `xi = 1`, so the pre-fix
   eigenvalue was positive in BOTH sets and the earlier reading ("the nondim gates are damped,
   the SI sign is unexercised") was wrong.

   (c) FIXED in `fix-10` (committed as `a4c6725`): the source
   coefficient's `rho_phi` was the EQUILIBRIUM-only slope, `rho_eq_phi`. The fixed-`psi`
   derivative the transform of SLOTH's potential equation requires is
   `rho_phi = rho_eq_phi + C_phi (psi - psi_eq)` with `C_phi = T d chi/d phi = p' rho_v (1/k - 1)/R < 0`,
   so the equilibrium-only form is exact at `psi = psi_eq` and under-counts the coefficient by
   `C_phi (psi - psi_eq)` wherever the state sits off its own equilibrium. The
   `rho_phi` callable is the single source of that coefficient (`dpsi_dphi` differentiates it, so
   the transformed source and the implicit-function theorem cannot drift apart). It moves the
   coupled-equilibrium trace of the linearisation from `+402.07` to `+393.60`, pinned by
   `pore_migration.linearisation.trace_near_gas_well_documented`, and it leaves every
   `psi = psi_eq` number in §7 unchanged, since the added share
   vanishes there.

   The observed refusals, all PRE-FIX: `--steps 3` passes and `--steps 4` refuses (64 x 128); the
   320 x 640 example is unbounded after ONE step (mean `phi` = `-5.2e6` at `t = 1e-9`) and its
   second step refuses; the Python mirror fails inside five steps; `dt = 1e-10` with four substeps
   blows inside 10 steps; `dt = 1e-11` with eight substeps runs 20 steps with
   `phi in [-0.00057, 1.00054]`. The reference-split remedy (§7 option 1) was probed and is NOT
   viable in this framework: the `+A phi` density is evaluated on the 2/3-dealiased state, so the
   implicit and explicit halves differ by `A * delta-phi` with `delta-phi = 1.6e-5` (measured),
   and `A = 6.4e9..2e10` injects `1e5..3e5` of density; the probe delayed the blow-up by a step or
   two and then diverged.

   Status post-fix-9 (measured 2026-11-10, gates re-run green): the transformation is
   corrected and the `phi`-`rho` coupling is restoring, but the SI drivers still refuse at
   `dt = 1e-9 s` -- for a NEW reason the fix-9 re-measurement isolated: the refusal is a fixed
   TIME, not a step bound. At a fixed grid the blow-up time is ~`1.3e-10 s` regardless of `dt`
   (320x640: `1.25e-10` at `5e-12`, `1.26e-10` at `3e-12`, `1.37e-10` at `1e-12`) and of the
   substep count (`1e-11` with 32 substeps still refuses at step 13), so smaller `dt` only packs
   more steps inside the same window. The trigger is the IC's discretisation transient at
   `eps/dx = 3.2`, not the migration drive: the 320x640 case still refuses with
   `grad_temp = 0`, and it survives 60 steps at `dt = 1e-11` when `eps` is raised to `2e-6`
   (`eps/dx = 6.4`) on the same grid. The mechanism is consistent with the ported formulation
   keeping SLOTH's unclamped `p'(phi)` in the dynamics outside `[0, 1]`: an overshoot is
   amplified, not restored. Consequence: no explicit `dt` makes the design's `t = 2e-7 s`
   window reachable, and SLOTH's reference run uses implicit Newton at `dt = 1e-9 s`, so the
   time integrators legitimately differ. The three SI drivers (`pore_migration_run` via
   `pore_migration.cli`, the 320x640 example and its Python mirror) are therefore pinned at
   `dt = 1e-12 s` with 4 substeps (the long-window refusal scans behind the "200x / 3.3x" time
   margins are FIX-9 measurements, kept here as history; post-fix-10 what is established is the
   clean 40-step window at `dt = 1e-12` on both grids, not a re-measured refusal margin), and
   the example is documented as a machinery window: its printed
   excursion is the sub-cell IC transient, not an established migration sign. `pore_migration.cli`
   and `examples.python_smoke` are green on `fix-9`. `fix-10`'s full `rho_phi` derivative
   (committed as `a4c6725`) leaves every `psi = psi_eq` number unchanged (§7) and
   moves the source coefficient only off equilibrium; the suite was re-run with it
   (217/217 at `a4c6725`).

   **The window's resolution dependence, measured 2026-11-10.** The refusal time is not a
   constant: it tracks the interface resolution on the COARSER axis. At 320 x 640
   (`eps/dx = 3.2`, `eps/dy = 6.4`) it is ~`1.3e-10 s`; the square 320 x 320 smoke grid
   (`eps/dx = eps/dy = 3.2`) is clean at 35 steps (`3.5e-11 s`) and divergent at 40
   (`4e-11 s`), so its window is ~`3.7e-11 s`. The CLI's default grid was therefore moved to
   the production 320 x 640 for its default 40 steps, which run clean (measured: `mean phi`
   `0.80345` at `t = 4e-11 s`, 78 s serial). A square grid is still available as a JSON
   override; it needs a shorter window, not a smaller `dt`.
10. **The coupled-held-ends run: IMPLEMENTED as the AFFINE MODE (2026-11-11; nondim
    scope, 2D y-directed only), with the seam-isolation comparison measured and its
    full-interface budget claim left UNRESOLVED (see `seam` below).** The item was
    deferred at the M-d close on the time-window argument, with a design sketch (the oracle
    advice pass): a caller-owned layout descriptor, NOT a coordinate field and NOT a
    solver-plumbed setter (the solver borrows `const Model&`), 2D y-directed only, with the
    `psi_T E` flux term and every thermodynamic temperature argument updated together. That
    sketch is now built. The INTERFACE is `PoreGeometryLayout {origin_y, dy, ly, local_y0,
    ny}` plus `PoreMigration::set_geometry`/`has_geometry`; the layout is copied by value, a
    second DIFFERENT layout is refused (same-layout re-setting is idempotent), and
    `ly`/`dy`/`ny` must be positive with a finite origin and a non-negative `local_y0`. The
    cell coordinate is `y(j) = origin_y + (local_y0 + j) dy` (the GLOBAL index, so every rank
    evaluates the same physical temperature), and `Theta = T_periodic -
    imposed_gradient (y - Ly/2)`. The CONSTRUCTOR'S old `mobility == 0` /
    `diffusivity_vapor == 0` refusals are GONE (the `evolve_temperature` requirement and the
    finiteness checks stay); the geometry is enforced AT KERNEL EVALUATION instead, through a
    COLLECTIVE pre-check (`require_affine_kernel`, built on `core::collective_failure`, the
    same reduction the `guarded_cells` cell loops use): a live `imposed_gradient != 0` model
    without a layout refuses its first kernel call uniformly across ranks, a local `nz > 1`
    and -- the 2026-11-11 review's catch -- a 3D GLOBAL grid (`FieldDerivatives::dim != 2`,
    which a z-split of one plane per rank does NOT reveal locally) are refused the same way,
    and a layout whose `ny` disagrees with THIS rank's field extent likewise (the model cannot
    compare ranks; the mismatch is caught at kernel evaluation, against the caller's own
    slab). Both `T_periodic` and `Theta` must be positive per cell. The THERMODYNAMICS is
    evaluated at `Theta` in `explicit_rhs` and `flux_density`: `psi_of`, `psi_eq`,
    `rho_v_eq`/`a_v`/`a_s`/`chi` (through `rho_eq`/`rho_phi`), the transport
    `potential_mobility`, the SolidGas `rho_s T` factor, `rho_T` and `theta_ref`. The `rho`
    flux's chain rule gains the affine term (`grad psi = psi_rho grad rho + psi_phi grad phi
    + psi_T (grad T_periodic + E_y)`). The `T` equation's own coefficients `k(phi)`/`c(phi)`,
    its flux `J_T = a(phi)(grad T_periodic + E)` and its density are UNCHANGED: the affine
    offset is time-independent, so `d_t Theta == d_t T_periodic` and `rate_T_full` carries
    over. `derived_field("Theta")` exposes the physical temperature and the other derived
    thermodynamic arrays are evaluated at `Theta` too (`T` still answers with the PERIODIC
    field); in the affine mode `derived_field` is COLLECTIVE (its affine validation and its
    per-cell temperature refusal reduce across ranks, so a rank without a layout cannot
    unwind into the next collective), while the free path keeps its rank-local loop. The
    frozen and `E = 0` paths are BYTE-IDENTICAL: the affine branch is behind one runtime
    predicate, and the `E = 0` flux keeps the old expression (no `+ 0.0`, which would flip a
    `-0.0` gradient's sign). The CLI (`pore_migration_run`) builds the layout from the grid,
    per rank (`solver.local_y0()`), before stepping and prints the mode; it lays `rho` on
    `rho_eq(phi, Theta)` (the affine IC; the old `rho_eq(phi, T_periodic)` left every
    recovered `psi` offset by the held gradient) and prints the frame-zero
    `IC departure = max |psi - psi_eq|`, which `pore_migration.cli` pins at roundoff in the
    frozen, free-mean, affine and ramp runs. `t_profile` (`sine`/`ramp`) is always the
    PERIODIC part of field 1, i.e. in the affine mode it is SUPERPOSED on the held gradient,
    not a substitute for it. The JSON keys are unchanged. The PYTHON binding is NOT extended in this phase: it exposes the
    parameters, but `set_geometry` is C++/CLI-only, so a Python run with
    `evolve_temperature=True` and a non-zero `imposed_gradient` constructs and then refuses
    at the first kernel call (the binding's constructor docstring still describes the old
    conduction-only refusal until that phase lands). The REFUSAL SURFACE, stated precisely
    (the review's correction): a missing geometry, an affine 3D grid (LOCAL `nz > 1` OR the
    GLOBAL `dim != 2`), a layout `ny` that disagrees with the rank's own field, and a
    non-positive `T_periodic`/`Theta` are refused at kernel evaluation (and in
    `derived_field`) through the collective reduction, uniform on every rank. `set_geometry`
    ITSELF is NOT collective: its argument validation (`ly`/`dy`/`ny` positive, finite
    `origin_y`, non-negative `local_y0`, and a second DIFFERENT layout on the same model)
    throws LOCALLY, and coordinating a per-rank setter failure is the CALLER's job; the setter
    also cannot detect a disagreement BETWEEN ranks (it sees one model's own state), only a
    second different assignment on that model.
    THE GATES (§9 G7/G8/G9/G7-rank; `pore_migration.affine_{kernel,migration,seam}` +
    `affine_rank_invariance_{1,2,4}` + the two MPI refusal regressions
    `affine_{global_3d,collective}`):
    - `kernel`: `N_phi`, `N_T`, `N_rho`, `J_rho`, `J_T` and the derived `Theta` against an
      independent hand transcription of the affine thermodynamics on a NON-UNIFORM state
      with a NON-ZERO global y offset (`local_y0 = 7`, `origin_y = 0.25`), live coupling
      (`mobility = D_v = 1`), `imposed_gradient = 0.05`. MEASURED max errors: `3.6e-15`
      (`N_phi`), `1.4e-17` (`N_T`), `1.4e-14` (`N_rho`), `1.1e-16` (`J`), `0` (`Theta`).
      Negative controls: the thermodynamics at `T_periodic` instead of `Theta` moves
      `N_phi`/`N_rho`/`N_T` by `19.9%`/`20.2%`/`21.5%` pointwise; dropping the `psi_T E`
      term moves `J_rho` by `59.1%` of its scale. The missing-geometry refusal, the LOCAL
      and GLOBAL 3D refusals (with the `dim == 2` control that the same one-plane state is
      accepted), the `layout.ny` extent refusal and the layout-argument refusals are pinned.
    - `migration`: the warm set (`dH = 5 R T_ref`, `d psi_eq/dT = +2.5`), 256²,
      `thickness = 0.15`, `dt = 1e-3`, 400 steps, the G6 steps-100..400 window, uniform
      `T_periodic = T_ref`, `rho = rho_eq(phi, Theta)`. MEASURED: `+E` gives
      `v_y = -2.1617965e-2` (toward the hot `-y` face; `E = (0, -0.05, 0)` makes
      `Theta` decrease with `y`, so the hot face is at `-y`), `-E` gives
      `+2.1617965e-2`, the mirror parity `7.4e-11`, `|v_x| = 2.7e-14`/`8.5e-15`, the
      `E = 0` free control `1.95e-14` (no drive, no migration), the mass bookkeeping
      `3.05e-7` relative on both legs, and the pore dissolving `3.156 -> 2.841` (the
      Gibbs-Thomson drive, as at G6).
    - `seam`: the seam-isolation comparison the advice pass asked for. THE FREE-MEAN RUN IS
      THE EVOLVING FORM: a FROZEN profile is a different physical model (no latent source,
      no interface thermal correction) and was MEASURED to migrate `3.7x` slower at this set
      (frozen sine `-5.859e-3`, the committed G6 hotside value; frozen narrow ramp
      `-3.60e-4`; evolving narrow ramp `-1.26e-2`; affine `-2.16e-2`), so it cannot referee
      a seam treatment. The free leg therefore evolves `T` with `E = 0` and starts from the
      phase-3 ramp with the same centre slope and its LINEAR SEGMENT WIDENED BY `3 eps`, so
      the two physical temperatures agree throughout the pore AND the surrounding solid (the
      interface band's outer tail included); the comparison is taken at the matched snapshot
      time `t = 60 dt`, where the two formulations describe the same physical state.
      MEASURED at the matched time (with the FLUX DIAGNOSTIC REPAIRED in the review pass:
      it differentiated the NON-PERIODIC `Theta` spectrally and handed that to
      `flux_density`, which subtracts the affine offset and adds `E` again -- a
      double-counting artefact of the diagnostic. The diagnostic now differentiates
      `T_periodic`, exactly the field the solver holds, and forms `Theta` only for the
      pointwise potential/mobility calls): velocity difference `3.28%`, gas-side potential
      difference `1.956e-3` against the imposed contrast `0.25` (i.e. `0.78%`), chemical-flux
      difference `2.40e-4` against a band flux scale `1.59e-2` (was `1.55e-3` before the
      repair; recorded), pore-area difference `9.0e-7` (recorded), collar mobility
      `2.3e-17`/`1.4e-17` and collar normal flux `1.0e-14`/`8.6e-15` (the pure solid's
      `M_psi = 0`, so the seam's potential jump is dynamically inert). The potential metric
      is the gas side of the band (`phi <= 0.5` in both runs): `chi` collapses towards
      `1/a_s` in the solid (`1e4` below the vapour value), so a solid-side psi difference
      measures the inversion's conditioning, not the seam (the all-cells numbers are
      recorded: `0.97` at the matched time, `171.6` at the long one). The LONG window
      (`t = 0.4`) is recorded too: the velocities differ by `30.7%` (`-2.16e-2` against
      `-1.50e-2`) and the free-mean loading DOES decay towards a uniform temperature
      (`a_solid = 2.25` gives ~0.9 e-folds; §5 item 4/D-Md-3), but the record cannot
      separate that from a seam error: both predict a growing difference. THE CLAIM IS
      THEREFORE SPLIT (the review's amendment): the two numbers above are EXPLICITLY AMENDED
      REGRESSION CHECKS at the matched time (they pin that a change does not move them, and
      they were chosen after the measurement), and the original FULL-INTERFACE SEAM-BUDGET
      CLAIM IS UNRESOLVED: the long-window divergence is CONSISTENT WITH the loading decay,
      not proof of it.
    - `global_3d` / `collective` (the review's two MPI regressions, np = 2): a 3D GLOBAL
      grid decomposed into one-plane slabs (`local nz == 1` on every rank,
      `FieldDerivatives::dim == 3`) REFUSES in affine mode on every rank, and the same run
      with `E = 0` steps (the refusal is the affine rule, not 3D support); and a
      rank-asymmetric missing layout (rank 0 sets its geometry, rank 1 does not) makes BOTH
      `derived_field` and the affine step fail on EVERY rank through the reduction, instead
      of unwinding one rank into the next collective (the F07 hang).
    - `rank_invariance`: np 1/2/4 on a 64² affine migration state (20 steps, live
      thermodynamics, `E = 0.05`), with the layout built from each rank's own `local_y0`:
      the np=1 HDF5 anchor, np=2/4 `memcmp` bit-exact fields, the Lyapunov at `1e-12`
      (hexfloat `0x1.2b98f07806235p+3` at np=1/2, three ulp at np=4: the `MPI_Allreduce`
      summation order), x never split, and the assertion that SOME rank's `local_y0 > 0`
      (the offset arithmetic is exercised, not assumed).
    THE ITEM'S REMAINING SCOPE, stated rather than hidden: the demonstration is NONDIM
    (the SI coupled windows stay `4e-11 s`, so the time-window argument that deferred the
    hook at M-d still stands for a production SI held-ends run: at that window one species
    diffusion time across the pore is `15625x` longer (4e-11 s vs 6.25e-7 s; the `1563x`
    factor belongs to the 4e-10 s refined window)); 3D affine runs are refused (2D
    y-directed only; the GLOBAL `dim != 2` rule is what makes that hold under a z-split);
    the Python surface is not bound; the seam isolation is demonstrated against a periodic
    proxy whose collar necessarily differs, not against the true boundary problem; and the
    ORIGINAL SEAM-BUDGET CLAIM IS UNRESOLVED (see `seam` above: the matched-time numbers are
    regression pins, and the long-window divergence is consistent with, not proof of, the
    free-mean loading decay).
