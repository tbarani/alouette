# Pore migration: alignment with PoroMigration AMR test5

**Status: source assessment and proposed verification sequence, not implemented.**
Recorded 2026-11-13 after the user's request to use the latest AMR case as
the physical reference. The existing model contract remains
`DESIGN_PORE_MIGRATION.md`. This note does not authorize non-periodic boundary
conditions or claim that another frozen-temperature run reproduces test5.

## 1. Reference and provenance

Source checkout: `/home/tb263902/projects/PoroMigration`, clean when inspected,
commit `10990304c14e2d3d77303c6aaea7df37060a31ac`.

The newest test is `tests/ThermalCoupling/2D_amr/test5/main.cpp`, introduced
by `e284db7`. It uses an interface indicator with the region mask
`0.0001 <= phi <= 0.9999` for refinement, including pre-initialization.
The latest commit changes load balancing during pre-initialization.
AMR changes spatial resolution and cost; it is not a new driving mechanism.

The checked-in `clusters/run_example_{pleiades,topaze}.sh` scripts still
select **test4**, not test5. Their inputs are a useful candidate fixture,
not evidence of a completed test5 run. No test5 output or actual run-specific
`Simulation_params` file was identified in this inspection.

## 2. What the source establishes

In test5's `main.cpp`:

- `phi=1` is solid; `phi=0` is vapor. The initial pore uses the signed-distance
  ellipse from `src/PoreGeometry/PoreGeometry.hpp`.
- The initial temperature is `T_ref - gradt (y - center_y)`.
- Bottom and top temperatures are held at
  `T_hot = T_ref + gradt center_y` and
  `T_cold = T_ref - gradt (Ly - center_y)` respectively. The intended lateral
  temperature conditions are insulating. The source spells the final lateral
  boundary's name `right` with attribute 3; the boundary-name/attribute mapping
  must be checked against the SLOTH runtime before claiming its interpretation.
- Potential `psi=mu/T` has equilibrium Dirichlet values at the hot and cold
  ends, with lateral Neumann conditions. Phase has Neumann conditions.
- Pre-initialization solves steady Allen--Cahn, then steady Fourier
  conduction, then updates equilibrium potential. This is not the unrelaxed
  tanh plus sine initial state of example 17.
- During evolution, phase and potential are transient, but temperature uses
  **`SteadyOPE` with `Fourier` and `LatentConcentration`**. There is no thermal
  heat-capacity time derivative in this equation. Conductivity is interpolated
  between solid and gas and includes `xi`.
- The potential equation includes `PotentialDiffusion`, `LatentConcentration`,
  and **`TemperatureTimePotential`**, with `PotentialTimeDerivative`.
  The temperature-time integrator explicitly evaluates
  `theta_ref (T_new - T_old)/dt`. A sequence of steady temperature solutions
  generally changes with time: **steady conduction does not imply T_t=0 in
  the potential equation**.
- The declared coupling order is phase, temperature, potential. The exact
  auxiliary-field/history semantics must be verified in SLOTH's coupling
  implementation before transcribing a discrete schedule.

The source assigns the thermal latent coefficient
`-DeltaH xi rho_s_tilde`. The existing alouette transient model additionally
weights its thermal latent source by `p'(phi)` (already documented as a port
approximation). Do not silently reuse that source and call it test5-exact.
The SLOTH thermal latent integrator's residual sign and interpolation must
be read before specifying the new steady thermal equation in production.

## 3. Candidate fixture versus the completed alouette run

The candidate below is taken from the launch scripts targeting test4 plus
unchanged defaults in `src/TestParameters/TestParameters.hpp`, not a measured
test5 result.

| Quantity | Script/default candidate | Completed example-17 run |
|---|---:|---:|
| Box | 50 x 300 micrometres | 15 x 30 micrometres |
| Radius | 25 micrometres | 3 micrometres |
| Centre | (50, 250) micrometres | (7.5, 15) micrometres |
| Interface thickness | 1 micrometre | 1 micrometre |
| Phase mobility | 250 | 0.125 |
| Initial centre temperature | 2000 K | 2000 K |
| Nominal initial gradient | 1e5 K/m | 1e5 K/m at box centre only |
| Thermal loading | held-end conduction | frozen periodic sine |
| End time | 500 microseconds | 2 microseconds |
| Timestep | default 1e-9 s | 1e-12 s |
| Scaled solid density | 5e-6 mol/m^3 | 5e-6 mol/m^3 |

Two geometry consequences are essential:

1. The candidate centre is at **x=Lx**, on a lateral Neumann boundary, so
   only a half-pore lies in the computational rectangle. A full-circle
   comparison needs a reflected geometry, not direct moment comparisons on
   the half-pore output. This is not evidence of axisymmetry.
2. The centre is 50 micrometres below the cold upper boundary, or two radii.
   At the initial centre, T is still 2000 K by construction. The end
   temperatures would be **2025 K and 1995 K**. Moving `center_y` with these
   formulas also changes the end temperatures to retain the prescribed
   centre temperature. It is not equivalent to shifting a pore within a fixed
   sine profile.

The pore's initial diameter spans 5 K in the candidate linear loading,
versus approximately 0.56 K across the 3-micrometre pore in our frozen sine.
Neither the candidate's greater mobility nor its longer time alone proves
that it must deform. Conductivity-induced temperature redistribution,
interface width/radius, geometry, and the potential transport all differ.

## 4. Physical interpretation and what was actually measured

Evaporation on the hot face creates pore volume there; condensation on the
cold face removes pore volume there. Vapor transport connects these processes,
so the pore migrates toward the hot side. Capillarity resists deformation.
Translation does not require a measurable departure from circularity.

The completed frozen-sine run reached 2 microseconds with a threshold-centroid
shift of -314.18 nm. Circularity, using area and perimeter from the SAME
piecewise-linear phi=0.5 contour, was 0.99991675 initially and 0.99986301
finally. That small change is not established physical deformation without
a resolution comparison. Using thresholded area with diffuse total-variation
perimeter instead gives values above one and is not an adequate shape test.

These measurements do not validate the reference case, a steady-conduction
extension, or a quantitative migration rate.

## 5. Implementation constraints and proposed sequence

1. **Freeze the actual reference fixture.** Distinguish test5 source defaults
   from test4 script overrides and, if available, actual test5 diagnostics.
   Verify the SLOTH thermal latent residual and coupling/history semantics.
2. **Choose the boundary translation explicitly.** Alouette's contract is
   periodic only. Affine mean-gradient loading plus a periodic temperature
   correction is a possible *different* cell problem; it is not identical to
   finite-distance Dirichlet reservoirs. The source-driven steady periodic
   equation also requires a compatible zero mode: a nonzero mean latent source
   cannot be inverted by just discarding k=0. Record the thermal reservoir or
   mean-energy treatment before implementation. Do not manufacture agreement
   by silently subtracting the source mean.
3. **Design the coupled potential-primary step.** Its continuum equation
   must retain `C psi_t + b phi_t + theta_ref T_t = div(M grad psi)`.
   The existing potential-primary mode supports frozen periodic T only.
   Removing that guard without implementing the thermal increment is wrong.
   A steady solve at each phase step belongs in an explicit coupled driver
   with defined history and checkpoint state, not in a pointwise model kernel.
4. **Verify the thermal subproblem first.** Homogeneous and laminate analytic
   limits, nonuniform conductivity around a stationary pore, physical residual,
   load/mean constraint, latent-source balance and an incompatible-source
   negative control. The existing M4 source-free unit-load cell API is not
   automatically a source-driven temperature solver.
5. **Verify the coupling before a long run.** Kernel-versus-independent
   reference comparisons with nonuniform fields and nonzero temperature
   increments; source/flux balance; timestep refinement; spatial refinement;
   collective refusals; rank invariance; transactional restart; unchanged
   frozen-mode promotion anchors. No coefficient change, clipping or filter
   removal to obtain stability.
6. **Then compare observables.** Identical physical windows and a documented
   reflected/periodic geometry; contour displacement, area, circularity,
   thermal distortion and source budgets. Do not compare an analytic rate
   functional against a different centroid definition.

No production source changes or new long run are made by this assessment.
The next concrete step is item 1, followed by resolving item 2 before choosing
the steady thermal solver and its coupled-step API.

## 6. Periodic translation: source verification and mean balance

The user accepted retaining periodic thermal boundaries on 2026-11-13.
An imposed mean gradient still requires an affine temperature plus a periodic
correction; a purely periodic, source-free steady temperature would become
uniform, not maintain the original sine profile.

The thermal source has now been checked against the reference integrator:
`src/Integrators/LatentConcentrationNLFormIntegrator.tpp`,
`get_latent_concentration_at_ip`, evaluates the supplied coefficient times
`(phi - phi_old)/dt`. Test5 supplies the constant
`-DeltaH xi rho_s_tilde` to this integrator in the Fourier equation. Thus the
weak residual has the positive Fourier stiffness and the negative latent
contribution, giving the strong equation

```text
div(k(phi) (grad theta + E)) + S = 0,
S = DeltaH xi rho_s_tilde (phi_new - phi_old)/dt.
```

There is **no p'(phi)** in this thermal source. The coefficient `b` in the
potential equation is a separate, interpolated coefficient and retains its
own p' factor. TemperatureTimePotential explicitly uses the nonzero
temperature increment between successive steady solutions.

Integrating the thermal equation over a periodic cell gives `<S>=0`, even
with affine mean-gradient loading (k and the flux are periodic). Holding a
mean gradient is not a means of removing net latent heat. A change in mean
phi makes this condition fail; it is not only a hypothetical concern.
Reassembling the complete, non-double-counted phi mosaics of the completed
2-microsecond frozen-sine run gives

```text
mean(phi_initial) = 0.9357326765684877
mean(phi_final)   = 0.9359268031110074
DeltaH xi rho_s_tilde Delta mean(phi) / (2e-6 s) = 299.4401918366566 W/m^3
```

This is the TIME-AVERAGED source that the reference's unweighted thermal
latent expression would assign to that particular trajectory, not a measured
temperature or the source of a new coupled run. It demonstrates why setting
the periodic Poisson zero mode to zero without reporting the missing heat
balance would be wrong.

Two explicit options exist: a fixed-mean-temperature reservoir that removes
`<S>` (solve with `S - <S>` and report the exchanged heat), or a mean thermal
energy evolution combined with a quasi-steady spatial correction (not test5's
strictly steady thermal equation). The first is the closest periodic analogue
to fixed-temperature reservoirs, but the reservoir choice must be stated,
not inferred from permission to use periodic boundaries. No production
temperature solver is changed pending this choice.
