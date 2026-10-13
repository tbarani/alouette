# 03 — Grand potential (KKS/Plapp) two-phase model

**Teaches:** a model whose most interesting quantity is **not a field** — the
chemical potential is recovered pointwise, and goes into the frames as a derived
array; and why the mean composition is physics.

## The physics

In the grand-potential formulation each phase $\alpha,\beta$ carries its own
free energy as a function of composition, and the two are tied at a common
chemical potential $\mu$ — the common-tangent condition. This example uses the
conformance fixture's parabolas

$$f_p(c) = \frac{(c-c_p^{\rm eq})^2}{2\chi_p} + \mu_{\rm eq}\,c ,
\qquad p \in \{\alpha,\beta\},$$

with **unequal susceptibilities** $\chi_\alpha = 0.8$, $\chi_\beta = 1.2$ —
deliberately unequal, "to expose coupling mistakes": with matched $\chi$ the
interpolation $\chi(\phi) = h\chi_\alpha + (1-h)\chi_\beta$ is invisible.

The fields are $(\phi, c)$: the order parameter and the **conserved
composition**. The chemical potential is recovered from them, pointwise,

$$\mu(\phi,c) = \frac{c - c_{\rm eq}(\phi)}{\chi(\phi)},
\qquad c_{\rm eq} = h_a c_\alpha^{\rm eq} + h_b c_\beta^{\rm eq},
\qquad \chi = h_a \chi_\alpha + h_b \chi_\beta ,$$

and the evolution is

$$\frac{\partial \phi}{\partial t} = -L\left[\kappa\nabla^2\phi - W g'(\phi)
  - \left(h_a'(\phi)\,\omega_\alpha(\mu) + h_b'(\phi)\,\omega_\beta(\mu)\right)\right],
\qquad
\frac{\partial c}{\partial t} = \nabla\!\cdot\!\left(M \nabla \mu\right),$$

where $\omega_p(\mu) = f_p(c_p(\mu)) - \mu\,c_p(\mu)$ is each phase's grand
potential. The composition equation is implemented **exactly** as two
constant-coefficient Laplacians — $L_c = -D_{\rm ref}k^2$,
$n_c = M\mu - D_{\rm ref}c$, $P_c = -k^2$ — so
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
$c = 0.75$ instead — *outside* the window — makes the whole domain the $\alpha$
phase: the run converges, $F$ stops moving, and nothing is simulated. The initial
condition belongs with the physics, which is why declarations can carry an
`initial_condition` block (see `free_energies/kks_two_phase.json`).

## The seven steps in `grand_potential.cxx`

1. **model** — `FreeEnergy_gp_fixture`; field layout `0 = phi`, `1 = c`.
2. **grid** — `128²` on `[0, 8)²`; the interface width $\sqrt{2\kappa/W} = 0.2$
   is 3.2 cells, and the box spans 40 widths.
3. **solver** — `StabilizedSemiImplicit`, $\Delta t = 0.05$.
4. **initial state** — $\phi = 0.5 + \text{noise}(0.05)$, $c = 0.45$ uniform.
5. **output** — `phi` and `c` as fields; **`mu` via
   `add_derived("mu", model, us)`**: the model-aware form, which refuses a name
   it does not provide instead of writing an empty array for the whole run.
6. **time loop** — 1000 steps, a frame every 50; the progress line prints the
   mean $c$ (conserved) and the mean $\mu$.
7. **final report** — $F$, the mean-$c$ drift, the frame count.

## Run it

```bash
./build/examples/grand_potential [out_dir] [steps]
# defaults: out_grand_potential, 1000 steps
paraview out_grand_potential/grand_potential.pvd
```

Measured (`... out_grand_potential 1000`):

```
  F: 7.772 -> 4.205   (decreased, monotone at frame resolution)
  mean c = 0.45 at every frame   (drift 1.2e-13 over the run)
  mean mu ~ 0.100-0.111, i.e. near the common-tangent value mu* = 0.1
```

**What to look at in ParaView:** `mu` should be nearly UNIFORM at equilibrium.
Equal $\mu$ in both phases is the whole point of the formulation; if your run
shows $\mu$ jumping across the interface at equilibrium, the coupling is wrong.
`c` should separate into ~0.70 and ~0.20 domains.

## Python mirror

`grand_potential.py` reproduces this example through the Python binding —
same fixture, grid, dt, initial state and diagnostics, with `mu` in the
frames via the model-aware `out.add_derived("mu", model)` (`argv[1]`
overrides the step count). It needs the spack-env Python and is rank-safe
as written, so `mpirun` works on it too. Run from the repository root so
`out_grand_potential/` lands there:

```bash
source /tmp/alouette_env.sh                      # see AGENTS.md "Build / test"
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/03_grand_potential/grand_potential.py [steps]
# defaults: out_grand_potential, 1000 steps of dt = 0.05
paraview out_grand_potential/grand_potential.pvd
```

## Adapt it

* **A different alloy** — the two-phase window, the susceptibilities and the
  common-tangent $\mu$ all come from the JSON's `grand_potential` block; the
  recovery formula is generated from it.
* **Variable mobility** — make the mobility an expression of `phi` in the
  declaration (see `free_energies/gp_varmob.json`): the codegen then takes the
  **pointwise** path ($P_c = 1$, `needs_gradients()`), and the model's own
  conservation caveat is documented in `docs/DESIGN_M3_VARIABLE_MOBILITY.md`.
* **Conserved composition from a file** — the field is `c`; fill it with
  `fill_noise` (or any profile) over the local slab with global coordinates.

## Go deeper

* `docs/DESIGN_M3_GRAND_POTENTIAL.md` — why the evolved variable is $c$ and not
  $\mu$ (the $\partial_t\phi$ mismatch, measured).
* `docs/DESIGN_M3_VARIABLE_MOBILITY.md` — the two mobility paths and why they
  are not unified.
* `tests/test_m3_coupling.cxx`, `tests/test_m3_grand_potential.cxx`,
  `tests/test_m3_transport.cxx` — the gated conformance tests (kernel vs the
  specification's inversion over 441 states, the common tangent, transport
  exactness).
