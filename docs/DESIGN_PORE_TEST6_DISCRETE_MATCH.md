# Pore migration: test6 source audit and next implementation contract

**Reference selected by the user: test6.** This is a source/algebra audit,
not a reference execution or a claim of numerical equivalence. No SLOTH
build/run was performed. The existing test5/lagged alouette paths remain
unchanged.

## 1. Provenance and verification

- PoroMigration: `026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f`.
- Matched SLOTH: `46e7b1179f9652074ec12a23a149221ae4f07929`, inspected in
  `/tmp/opencode/sloth-audit-46e7b11`, not the local SLOTH HEAD.
- `evidence/pore_sloth_alignment/test6_verify/verify.py` compared **21
  inspected files** byte-for-byte against these git objects. All matched.
- **10/10 checks passed:** four test5/test6 coefficient-law comparisons,
  four symbolic Jacobian-block identities and two theta identities.
- The symbolic checks differentiate a transcription of the interior-branch
  quadrature-point weak residual. They do **not** execute the C++ integrators,
  the generated coefficients, FE assembly, Newton or a time step.

### Exact file map

Paths in citations below are relative to these roots:

- PoroMigration: `/home/tb263902/projects/PoroMigration`.
- SLOTH: `/tmp/opencode/sloth-audit-46e7b11`.

| Short name below | Relative path |
|---|---|
| `main.cpp` | PoroMigration `tests/ThermalCoupling/2D_amr/test6/main.cpp` |
| `coefficients.json` | PoroMigration `tests/ThermalCoupling/2D_amr/test6/coefficients.json` |
| `PoreMigrationNLFormIntegrator.tpp` | PoroMigration `src/Integrators/PoreMigrationNLFormIntegrator.tpp` |
| `LatentConcentrationNLFormIntegrator.tpp` | PoroMigration `src/Integrators/LatentConcentrationNLFormIntegrator.tpp` |
| `ConcUpdate.hpp` | PoroMigration `src/Property/ConcUpdate.hpp` |
| `TestParameters.hpp` | PoroMigration `src/TestParameters/TestParameters.hpp` |
| `TwoPhaseConductivity.hpp` | PoroMigration `src/Coefficients/TwoPhaseConductivity.hpp` |
| `SlothNLFormIntegrator.tpp` | SLOTH `kernel/include/Integrators/SlothNLFormIntegrator.tpp` |
| `TimeNLFormIntegrator.tpp` | SLOTH `kernel/include/Integrators/TimeNLFormIntegrator.tpp` |
| `OperatorBase.tpp` | SLOTH `kernel/include/Operators/OperatorBase.tpp` |
| `TransientOperator.tpp` | SLOTH `kernel/include/Operators/TransientOperator.tpp` |
| `ReducedOperator.cpp` | SLOTH `kernel/src/Operators/ReducedOperator.cpp` |
| `Coupling.tpp` | SLOTH `kernel/include/Couplings/Coupling.tpp` |
| `Time.tpp` | SLOTH `kernel/include/Time/Time.tpp` |
| `Variable.tpp` | SLOTH `kernel/include/Variables/Variable.tpp` |
| `ProblemBase.tpp` | SLOTH `kernel/include/Problems/ProblemBase.tpp` |
| `PropertyProblem.tpp` | SLOTH `kernel/include/Problems/PropertyProblem.tpp` |

Per-file SHA-256 and git-object equality are saved in
`evidence/pore_sloth_alignment/test6_verify/sources.json`. This does not
identify an executable, installation or generated header: none was built
as part of this audit.

## 2. Actual schedule and histories

`test6/main.cpp:284–334` creates `pm_vars = VARS(phi_vars[0], mu_vars[0])`
after pre-calculation and executes:

1. Joint backward-Euler Newton solve for `(phi, psi)`, with temperature
   auxiliary and fixed throughout this subsolve.
2. Steady heat solve, with the just-accepted joint fields as auxiliaries.
3. Algebraic concentration reconstruction.

`Time.tpp:305–329` executes couplings in their declared order.
`Coupling.tpp:274–301` calls each problem's `update()` immediately after
its solve. `ProblemBase.tpp:352–360` updates its owned variables;
`Variable.tpp:942–951,1151–1158` shifts their histories before replacement.

Define the state at entry to the joint solve as:

```text
accepted primary fields: phi_n, psi_n
temperature auxiliary:   T_a = current stored temperature
temperature history:    T_b = second-to-last stored temperature
```

During normal full-coupling progression these are `T_a = T^n` and
`T_b = T^(n-1)`, because heat has not yet been solved for this step.
The thermal source in the joint problem therefore uses **the previous
heat solve's increment**, `(T_a-T_b)/dt`, not `(T_new-T_a)/dt`.

The first full step must import the actual histories left by pre-calculation.
In particular, do not silently set `T_b=T_a`: the pre-calculation itself
updates temperature from the analytic IC. Restart history equivalence is
not established by this audit.

After accepting the joint solve, heat sees
`phi=phi_new`, `phi_old=phi_n`. After heat, rho uses
`phi_new, psi_new, T_new`. There is no second joint solve using `T_new`.

## 3. Coefficients and evaluation states

Let `h(phi)=phi^3(6phi^2-15phi+10)` be the raw interpolation polynomial,
`p` its pure-phase continuation (`0` below phi=0, `1` above phi=1 in the
declared piecewise ranges), and

```text
rho_v(T) = exp(32.5081 - 617000/(R T)) / (R T)
C(phi,T) = rho_v(T)/R * (1-p+p/k) = T chi(phi,T)
m(phi,T) = xi D_v (1-p) rho_v(T)/R
L(phi) = xi rho_scaled h'(phi)
theta(phi,psi,T) = 1.5 (1-p) rho_v(T)/T
                   + psi p rho_v(T)/(k R T)
alpha(psi,T) = -rho_s T [psi-psi_eq(T)]
W(phi) = omega phi^2(1-phi)^2
lambda = 1.5 sigma epsilon
omega = 12 sigma / epsilon
```

`test6/coefficients.json` fixes `k=1e4` and the fifth-order interpolation.
The runtime `q_order` does not select another generated mobility law.
Runtime `p.k` is still used by rho reconstruction, so a changed runtime `k`
can make that law inconsistent with the generated block coefficients.

| Term | Source declaration | State in the joint solve |
|---|---|---|
| Phi capacity | default time coefficients | 1 |
| Psi capacity `C` | `Scheme::Explicit`, variables `phi,psi` | **`C(phi_n,T_a)`** |
| `W'`, `h'` | implicit, single-variable | trial phi |
| `alpha` | implicit, variables `phi,psi` | trial psi, fixed `T_a` |
| `m`, `L`, `theta` | implicit, variables `phi,psi` | trial phi and psi, fixed `T_a` |
| Temperature increment | explicit auxiliary histories | `(T_a-T_b)/dt` |

This is the crucial difference from test5 despite identical JSON laws:
in test6 phi is a **primary variable** of the explicit capacity, so it is
lagged. In test5 phi is auxiliary and is not lagged by that coefficient tag.

Evidence: `main.cpp:109–119`;
`SlothNLFormIntegrator.tpp:309–360,462–476` chooses accepted primary inputs
for explicit coefficients and suppresses their trial derivatives, without
replacing auxiliary inputs. `TimeNLFormIntegrator.tpp:147–152,185–195`
provides default coefficients and adds capacity times the rate.

## 4. Joint residual and all four Jacobian blocks

For test6's constant phase mobility `M`, fixed auxiliaries, backward Euler
and Cartesian geometry, the strong-form shorthand is:

```text
R_phi = (phi-phi_n)/dt
        + M [-lambda lap(phi) + W'(phi) + h'(phi) alpha(psi,T_a)]

R_psi = C_n (psi-psi_n)/dt - div(m(phi,T_a) grad(psi))
        + L(phi) (phi-phi_n)/dt
        + theta(phi,psi,T_a) (T_a-T_b)/dt

C_n = C(phi_n,T_a)
```

These stand for weak FE residuals: diffusion contributes positive
`grad(unknown).grad(test)`. Source evidence:
`PoreMigrationNLFormIntegrator.tpp:128–190`, plus the separate time integrator.

Write `dphi=(phi-phi_n)/dt`, `dT=(T_a-T_b)/dt`.
For perturbations `a=delta phi`, `b=delta psi`:

```text
J00 a = a/dt + M[-lambda lap(a) + (W'' + h'' alpha) a]
J01 b = -M h' rho_s T_a b

J10 a = -div(m_phi a grad(psi))
        + [L/dt + L_phi dphi + theta_phi dT] a

J11 b = C_n b/dt - div(m grad(b)) + theta_psi dT b
```

There is **no `C_phi * dpsi` term**: the reference freezes capacity's
primary inputs. `m_psi=L_psi=alpha_phi=0` for these declarations, while
`theta_psi=p rho_v/(k R T_a)`. At piecewise boundaries, derivatives must
follow the generated branch convention; the symbolic check covers the
interior branch only.

`PoreMigrationNLFormIntegrator.tpp:250–293` assembles the spatial Jacobian:
`J01` driving-force derivative, `J10` diffusion-mobility derivative,
`L/dt`, `L_phi dphi`, and both theta derivatives are all present.
The time derivative adds `1/dt` and `C_n/dt` in state-variable notation.
Internally SLOTH solves for rates: `ReducedOperator.cpp:75–78` forms
`z=u_n+dt*rate`, evaluates the spatial residual at `z`, and adds the time
residual. Lines 96–123 form the time Jacobian plus `dt` times the spatial
Jacobian. `TransientOperator.tpp:952–1006` sets stage boundary data and
parameters before Newton. The equations above use state variables, so their
Jacobian equals the rate-variable Jacobian divided by `dt` for this fixed
capacity, constant-mobility test6 declaration.

**This is not an SPD two-scalar problem.** `J01` and `J10` are generally
different and the phase barrier is nonconvex. The existing independent
PCG solves cannot implement this block Newton system. The earlier test5
trial-theta SPD argument also does not transfer: test6 freezes capacity at
old phi while evaluating theta at trial phi.

Reference solver selection (`main.cpp:288–295`): Newton, GMRES
(`tol=1e-10`, `iter_max=300`), BoomerAMG. Newton absolute/relative tolerances
come from `ac_abs_tol/ac_rel_tol` (defaults `1e-17`); this audit does not
establish the effective Newton iteration/backtracking defaults.

## 5. Heat and concentration

`main.cpp:121–130,299–317` and
`LatentConcentrationNLFormIntegrator.tpp:280–294` give:

```text
-div(kappa(phi_new) grad(T_new))
  - H_evap rho_scaled xi (phi_new-phi_n)/dt = 0

kappa = xi [p kappa_s + (1-p) kappa_g]
```

The heat source is the **plain phase increment**, not `h'(phi) dphi`.
The temperature problem is steady; there is no heat-capacity time term.

`ConcUpdate.hpp:176–192` reconstructs the two parabolic phase
concentrations at `psi_new,T_new` and mixes them with **raw `h(phi_new)`**,
despite computing an unused clamped fraction. This remains different from
alouette outside the physical phi interval. Declaring rho Dirichlet data
in main does not prove the property-update path enforces it.

## 6. Source defaults are not yet a frozen runtime fixture

`TestParameters.hpp:28–109` supplies the defaults below.
`main.cpp:57–61,66–82,91–125` supplies the derived coefficients and BCs.
These are source values, not recovered `Simulation_params` from a run.

| Input | Source default | Consequence |
|---|---|---|
| Domain, mesh | `lx=5e-5 m`, `ly=1e-4 m`, `nx=10`, `ny=20` | 5 µm initial cells; does not resolve a 1 µm interface |
| FE order | 1, uniform refinement level 0 | quadrilateral H1 problem, not alouette FV |
| Pore | center `(5e-5,5e-5) m`, radius `2.5e-5 m`, `ax=ay=1` | half-pore at the right wall |
| `epsilon`, `sigma` | `1e-6 m`, `0.57 J/m²` | `lambda=8.55e-7 J/m`, `omega=6.84e6 J/m³` |
| `rho_s`, `rhos_tilde`, `rho_scaling` | `3.91e4 mol/m³`, `3.91e4 mol/m³`, `1` | `rho_scaled=rhos_tilde` |
| `mob` | 0 | use `D_v/[1.5 epsilon² a_v(T_ref) rho_s rho_scaled]`, fixed during the solve |
| `D_v`, `xi` | `1e-3 m²/s`, `1` | prefactor `xi D_v` multiplies the generated mobility |
| `T_ref`, gradient | `2000 K`, `1e5 K/m` | hot bottom `2005 K`, cold top `1995 K` |
| `kappa_s`, `kappa_g` | `2.25`, `0.63 W/(m K)` | conductivity includes the `xi` prefactor |
| `dt`, `tend`, `tin` | `1e-9 s`, `1e-9 s`, `0` | nominal one-step full-coupling window |
| `amr_phi`, `amr_pot` | true, false | uniform-grid comparison requires an explicit change |
| `ac_abs_tol`, `ac_rel_tol` | `1e-17`, `1e-17` | used for the joint Newton solve |
| `td_abs_tol`, `td_rel_tol` | `1e-8`, `1e-8` | used for steady heat |

The density selection is exactly
`rho_scaled = (rho_scaling == 1) ? rhos_tilde : rho_s*rho_scaling`
(`main.cpp:69–70`); do not treat `rhos_tilde` as unconditionally active.
Pre-calculation AC tolerances are multiplied by
`1000*rho_s/rho_scaled` (`main.cpp:241–245`).

Phase has zero Neumann conditions on all four faces. Heat and psi have
Dirichlet bottom/top values (`T_hot/T_cold`, `psi_eq(T_hot/T_cold)`),
with zero Neumann on left/right. Rho bottom/top values are *declared*
as `rho_scaled`; enforcement by the algebraic property update remains
unproven. That update reads current auxiliary unknowns in
`PropertyProblem.tpp:495–503`.

### Selected W03 verification fixture: `test6-uniform-defaults-v1`

After the user delegated runtime selection, the fixture is selected as
follows. This freezes an **alouette-only verification input**, not a claim
about the reference author's intended production command or a completed
cross-code run.

| Choice | Frozen value / policy | Reason |
|---|---|---|
| Target | test6 at the revisions in §1 | user-selected reference |
| Density | `rho_s=rhos_tilde=3.91e4 mol/m³`, `rho_scaling=1` | source defaults; no borrowed test2/test4 script overrides |
| Phase mobility | computed with `mob=0`, using §6's formula at `T_ref=2000 K` | source default; do not substitute `250` |
| Geometry | `50 x 100 µm`, `10 x 20` cells; pore center `(50,50) µm`, radius `25 µm`, `ax=ay=1` | test6 source geometry |
| Thermodynamic/transport inputs | `epsilon=1e-6 m`, `sigma=0.57 J/m²`, `D_v=1e-3 m²/s`, `xi=1`, `k=1e4` | source defaults and matching generated curvature |
| Temperature | `T_ref=2000 K`, gradient `1e5 K/m`, bottom/top `2005/1995 K` | source defaults |
| Conductivity | `kappa_s=2.25`, `kappa_g=0.63 W/(m K)` | source defaults |
| Time | fixed `dt=1e-9 s`; one joint/heat/rho step | source-default step; no trajectory claim |
| AMR | both phase and potential AMR **off** | deliberate numerical override for controlled uniform-grid verification |
| Joint coefficients | accepted-phi capacity; trial `(phi,psi)` mobility/history coefficients | §3 evaluation semantics, not a separate selectable theta approximation |
| Thermal history | explicit input arrays `T_a,T_b`, held fixed during the joint solve | §2; never silently reset `T_b=T_a` |
| Rho reference oracle | raw `h(phi)` mixture, including out-of-range characterization probes | §5 reference law; do not change the production alouette clamp silently |
| Existing paths | unchanged | a fixture is not authorization to alter v1 arithmetic |

The `10 x 20` mesh has `epsilon/dx=0.2`; it is deliberately only an assembly/
bookkeeping probe, not an interface-resolved migration benchmark. Refinement,
AMR sensitivity, the script-density alternative (`5e-6`) and fixed mobility
`250` are separate future cases, not ways to adjust this fixture after seeing
results.

W03 will prescribe its accepted/trial fields and auxiliary histories
explicitly. It will **not** claim to reproduce the reference pre-calculation:
that requires a separate initialization comparison. Exact probe arrays/
functions and acceptance criteria must be recorded before running acceptance
measurements. The parameter choices above no longer block W03 design.

## 7. Revised next work

**W03 spatial extension implemented (2026-11-16).**
The prescribed-endpoint exporter and independent face-flux/symbolic oracle
are specified in `DESIGN_W03_TEST6_PROBE.md`. CTest
`pore_migration.test6_step` probes all four cases, checks each joint
residual term and all four local/spatial Jacobian blocks, executes the
production heat stage, verifies rho, and refuses 26 deliberate errors.
Evidence: `evidence/pore_sloth_alignment/w03_step/`.
This completes the alouette-only probing/import tooling, not a nonlinear
joint solver or the deferred cross-code reference comparison.

**W03 first slice implemented and reviewed (2026-11-16).**
`pore_migration.test6_terms` (`tests/test_pore_test6_terms.cxx`) compares
pointwise reference-law transcriptions with `PoreMigration` callables and
checks selected self-transcribed local-source/history derivatives.
The review corrected unit-floor SI comparisons, raw-reference rho outside
the physical interval, and the missing `L/dt` coverage. The worst current
coefficient relative error is `3.2e-15`; the worst local derivative relative
error is `7.5e-7`. The original `2.1e-16`/`4.9e-10` claims used a unit
denominator floor and were not genuine relative-error bounds.
Version 2 exports 81 coefficient samples, five derivative samples and an
explicit history probe. See exact metrics, tolerances and limitations in
`evidence/pore_sloth_alignment/w03_terms/REVIEW.md`.

This is a **pointwise** probe. It does not assemble an FE residual, test the
spatial diffusion Jacobian or executed history schedule, exercise
Newton/Krylov, or compare against a reference executable.

1. Use `test6-uniform-defaults-v1` from §6. Specify the probe fields,
   accepted/old histories, export schema and acceptance criteria before
   implementing the checks; do not reopen density/mobility/geometry selection
   simply because a probe fails.
2. W03: export/probe the **joint residual and four Jacobian blocks** in an
   alouette-only tiny Cartesian harness. Include separate `phi_n,psi_n,T_a,T_b`
   inputs and expose `C_n` explicitly. Probe heat and rho after the block
   state, rather than exporting the old phase/heat/potential order.
3. Verify directional derivatives and negative controls: omit `J01`,
   diffusion's `m_phi` term, `L/dt`, `L_phi dphi`, theta derivatives; replace
   accepted capacity with trial capacity; replace the previous heat increment
   with a new heat increment. Each must be distinguishable on a chosen state.
4. Only after reviewing these checks, design/implement the opt-in block
   Newton/Krylov driver, transactional history handling and fingerprinted
   restart. Keep existing v1/test5 paths and arithmetic unchanged.

No production derivative is authorized to be hand-coded by this audit:
use the project's symbolic code-generation policy for new constitutive
derivatives.

**Stop before W04 for review.** A monolithic alouette evolution solver,
reference FE assembly execution, reference trajectories and physical
agreement are not established. No external sources were edited and no
reference executable was built or run.
