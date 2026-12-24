# 03: Grand potential (KKS/Plapp) two-phase model

**Teaches:** a model whose most interesting quantity (`mu`) is **not an evolved
field**, storing derived quantities without history in `FieldState` while
`SpectralEvolutionProblem::writes()` stays `{"phi", "c"}`, and why the mean
composition is physics.

## The physics

In the grand-potential formulation each phase $\alpha,\beta$ carries its own
free energy as a function of composition, and the two are tied at a common
chemical potential $\mu$, the common-tangent condition. This example uses the
conformance fixture's parabolas

$$f_p(c) = \frac{(c-c_p^{\rm eq})^2}{2\chi_p} + \mu_{\rm eq}\,c ,
\qquad p \in \{\alpha,\beta\},$$

with **unequal susceptibilities** $\chi_\alpha = 0.8$, $\chi_\beta = 1.2$;
deliberately unequal, "to expose coupling mistakes": with matched $\chi$ the
interpolation $\chi(\phi) = h\chi_\alpha + (1-h)\chi_\beta$ is invisible.

The fields are $(\phi, c)$: the order parameter and the **conserved
composition**. The chemical potential is recovered from them, pointwise,

$$\mu(\phi,c) = \mu_{\rm eq} + \frac{c - c_{\rm eq}(\phi)}{\chi(\phi)},
\qquad c_{\rm eq} = h_a c_\alpha^{\rm eq} + h_b c_\beta^{\rm eq},
\qquad \chi = h_a \chi_\alpha + h_b \chi_\beta ,$$

and the evolution is

$$\frac{\partial \phi}{\partial t} = -L\left[\kappa\nabla^2\phi - W g'(\phi)
  - \left(h_a'(\phi)\,\omega_\alpha(\mu) + h_b'(\phi)\,\omega_\beta(\mu)\right)\right],
\qquad
\frac{\partial c}{\partial t} = \nabla\!\cdot\!\left(M \nabla \mu\right),$$

where $\omega_p(\mu) = f_p(c_p(\mu)) - \mu\,c_p(\mu)$ is each phase's grand
potential. The composition equation is implemented **exactly** as two
constant-coefficient Laplacians; $L_c = -D_{\rm ref}k^2$,
$n_c = M\mu - D_{\rm ref}c$, $P_c = -k^2$, so
$\partial_t c = -k^2\,\widehat{M\mu} = \nabla\!\cdot\!(M\nabla\mu)$ for any
constant per-phase $\chi$, with $D_{\rm ref}$ a numerical choice that cancels
identically. The $k = 0$ mode is untouched by both terms: **composition is
conserved by construction**.

### The mean composition is physics

At the common-tangent potential ($\mu^\* = \mu_{\rm eq} = 0.1$ for this fixture)
the phases sit at

$$c_\alpha = 0.70, \qquad c_\beta = 0.20,$$

so the **two-phase window is $0.20 < c < 0.70$**. This example starts at
$c = 0.45$, the middle of the window (equal phase fractions). Starting at
$c = 0.75$ instead, *outside* the window, makes the whole domain the $\alpha$
phase: the run converges, $F$ stops moving, and nothing is simulated.

## The workflow in `grand_potential.cxx`

1. **grid & state**: `SpectralGrid2D(128, 128, 8, 8)` with
   `alouette_examples::make_periodic_state(...)`. Register `"phi"` and `"c"`
   with history, and `"mu"` with `with_history = false`.
2. **initial state**: `NoiseCoefficient(0.5, 0.05, 31u)` for `"phi"`, and
   `ConstantCoefficient(0.45)` for `"c"`.
3. **model & problem**: `FreeEnergy_gp_fixture` bound to
   `SpectralEvolutionProblem("gp_fixture", grid, ...)` with
   `set_model(model, {"phi", "c"})` — verified so `problem.writes()` only
   contains `{"phi", "c"}` and never overwrites `"mu"`.
4. **post-processing**: `VtiPostProcessing` writes `{"phi", "c", "mu"}`
   (`every = 1`). Before each write, `model->derived_field("mu", ...)` refreshes
   `state.current("mu")`.
5. **explicit time loop**: 1000 steps of $\Delta t = 0.05$, calling
   `problem.solve(state, t, kDt)` and `state.update()`, with a snapshot every 50
   steps.
6. **final report**: $F$, the mean-$c$ drift, and the `.pvd` path.

## Run it

```bash
./build/examples/grand_potential [out_dir] [steps]
# defaults: out_grand_potential, 1000 steps
paraview out_grand_potential/grand_potential.pvd
```

Measured (`... out_grand_potential 1000`):

```
  F: 7.772 -> 4.205   (decreased, monotone at frame resolution)
  mean c = 0.45 at every frame   (drift ~ 1e-13 over the run)
  mean mu ~ 0.100-0.111, i.e. near the common-tangent value mu* = 0.1
```

**What to look at in ParaView:** `mu` should be nearly UNIFORM at equilibrium.
Equal $\mu$ in both phases is the whole point of the formulation; if your run
shows $\mu$ jumping across the interface at equilibrium, the coupling is wrong.
`c` should separate into ~0.70 and ~0.20 domains.

## Python mirror

`grand_potential.py` runs the same composable workflow inside
`with alouette.session():`, using `FieldState.periodic`, `NoiseCoefficient`,
`ConstantCoefficient`, `SpectralEvolutionProblem`, and `VtiPostProcessing`
(`argv[1]` overrides the step count). Because Python's `Model.derived_field()`
currently accepts only the legacy `Solver`, `_refresh_mu(state)` transcribes
the `gp_fixture.json` recovery formula onto each rank's local slab before
`VtiPostProcessing` writes. Run from the repository root with the spack-env
Python:

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python examples/03_grand_potential/grand_potential.py [steps]
# defaults: out_grand_potential, 1000 steps of dt = 0.05
paraview out_grand_potential/grand_potential.pvd
```

## Adapt it

* **A different alloy**: the two-phase window, the susceptibilities and the
  common-tangent $\mu$ all come from the JSON's `grand_potential` block; the
  recovery formula is generated from it.
* **Variable mobility**: make the mobility an expression of `phi` in the
  declaration (see `free_energies/gp_varmob.json`): the codegen then takes the
  **flux-divergence** path (`has_flux()` / `flux_density()`).
* **Conserved composition from a file**: replace `ConstantCoefficient(0.45)`
  with `VoxelCoefficient` or `NoiseCoefficient`.

## Go deeper

* `docs/DESIGN_M3_GRAND_POTENTIAL.md`; why the evolved variable is $c$ and not
  $\mu$ (the $\partial_t\phi$ mismatch, measured).
* `docs/DESIGN_M3_VARIABLE_MOBILITY.md`, the two mobility paths and why they
  are not unified.
* `tests/test_m3_coupling.cxx`, `tests/test_m3_grand_potential.cxx`,
  `tests/test_m3_transport.cxx`, the checked conformance tests.
