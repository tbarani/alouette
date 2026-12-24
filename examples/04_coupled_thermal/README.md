# 04: Coupled thermal / phase-field (solidification)

**Teaches:** two coupled physics in one `ThermalPhaseField` model on the
composable `FieldState` + `SpectralEvolutionProblem` API; derived `T` and
`alpha` stored without history and refreshed before `VtiPostProcessing` writes;
and a genuine result — a seed grows or melts depending on whether it is bigger
than the **Gibbs–Thomson critical radius**.

## The physics

A solid seed (order parameter $\phi = 1$) sits in an undercooled liquid
($\phi = 0$, $T < T_m$). The free energy is

$$f(\phi,T) = W g(\phi) + \frac{S_L}{T_m}(T-T_m)\,h(\phi)
  - \frac{c_p}{2T_m}(T-T_m)^2,$$

$$g = \phi^2(1-\phi)^2, \qquad h = \phi^2(3-2\phi),$$

where $h$ is the two-phase member of the Moelans interpolation family, its
defining property is a **zero slope at both equilibria** ($h'(0)=h'(1)=0$), which
is what lets a property be interpolated without shifting the free-energy minima.
The evolution is

$$\frac{\partial \phi}{\partial t} = L_\phi\left[\kappa\nabla^2\phi
  - \left.\frac{\partial f}{\partial \phi}\right|_T\right],
\qquad
\frac{\partial H}{\partial t} = \nabla\!\cdot\!\big(\alpha(\phi)\nabla T\big),$$

$$\alpha(\phi) = h(\phi)\,\alpha_a + [1-h(\phi)]\,\alpha_b ,
\qquad
H = c_p T - S_L h(\phi), \qquad T = \frac{H + S_L h(\phi)}{c_p}.$$

### Why the evolved variable is the enthalpy

The textbook form, $\partial_t T = \alpha\nabla^2T + S_L\,\partial_t\phi$, needs
**two** diagonal symbols on one field (a Laplacian on $T$ *and* one on $\phi$),
and the interface offers one symbol per field. Evolving $H$ makes $T$ pointwise
and the equation expressible with a phase-dependent $\alpha$, which is exactly
the case the textbook form's own assumption ("equal thermal conductivities")
excludes.

### The latent sign is load-bearing

$H$ must be the internal energy,

$$e = f - T\frac{\partial f}{\partial T}
   = W g(\phi) - S_L h(\phi) + \frac{c_p}{2T_m}\left(T^2-T_m^2\right),$$

whose latent term is **minus**: the solid has the lower energy, so freezing
**releases** latent heat. With the correct sign the interface warms as it
freezes — look at `T` in ParaView.

### The critical radius (what this example is really about)

Curvature depresses the interface temperature (Gibbs–Thomson), so a circular
seed melts unless the undercooling beats the curvature penalty:

$$R_c = \frac{\Gamma}{\Delta T}, \qquad \Gamma = \frac{\sigma T_m}{S_L},$$

with $\sigma \approx 0.24$ the interface energy of this double well, so the
sharp-interface estimate is $\Gamma \approx 0.59$. **Measured, for this seed**
(radius $0.3L = 2.4$, effective $\approx 2.6$):

| $\Delta T$ | `mean phi` over 4000 steps | verdict |
|---|---|---|
| 0.50 | 0.366 → 0.988 | grows |
| 0.30 | grows | grows |
| 0.20 | 0.344 → 0.395 | grows, slowly |
| 0.15 | 0.340 → 0.263 | MELTS |
| 0.10 | 0.336 → 0.158 | melts, faster |

## The workflow in `coupled_thermal.cxx`

1. **model**: `alouette::ThermalPhaseField` with $\alpha_a = 3$, $\alpha_b = 1$,
   $S_L = 0.4$, $T_m = 1$, $c_p = 1$, $W = \kappa = L_\phi = 1$, $S = 0.1$.
2. **grid & state**: `SpectralGrid2D(64, 64, 8, 8)` with
   `alouette_examples::make_periodic_state(...)`. Register `"phi"` and `"H"`
   with history, and derived `"T"` and `"alpha"` with `with_history = false`.
3. **initial state**: `alouette::TanhCircleCoefficient` for `"phi"`, and `"H"`
   initialized via `model.enthalpy(phi, t0)` and mirrored into `previous("H")`.
4. **problem**: `SpectralEvolutionProblem("coupled_thermal", grid, ...)` with
   `set_model(model, {"phi", "H"})` — verified so `writes()` excludes `"T"` and
   `"alpha"`.
5. **post-processing**: `VtiPostProcessing` writes `{"phi", "H", "T", "alpha"}`
   (`every = 1`), called every 200 steps after refreshing `"T"` and `"alpha"`
   via `model.derived_field(...)`.
6. **explicit time loop**: 2000 steps of $\Delta t = 10^{-3}$, calling
   `problem.solve(state, t, kDt)` and `state.update()`.
7. **final report**: mean-$H$ drift (the conservation check; **`lyapunov()` is
   NOT this system's Lyapunov**).

## Run it

```bash
./build/examples/coupled_thermal [out_dir] [steps] [undercooling]
# defaults: out_coupled_thermal, 2000 steps of dt = 1e-3, dT = 0.5

# the two regimes:
./build/examples/coupled_thermal out_grow 2000 0.5    # R_c ~ 1.2 < 2.4: grows
./build/examples/coupled_thermal out_melt 4000 0.15   # melts
```

Measured (`... out_grow 4000 0.5`):

```
  mean phi  0.366 -> 0.988     (the seed grows until most of the box is solid)
  T range   [0.501, 0.517] -> [0.755, 0.801]   <- the latent heat WARMS it
  mean H = 0.375058340522      constant to all 12 digits  (the check)
```

## Python mirror

[`coupled_thermal.py`](coupled_thermal.py) runs the same composable workflow
inside `with alouette.session():`, using `FieldState.periodic`,
`TanhCircleCoefficient`, `SpectralEvolutionProblem`, and `VtiPostProcessing`
(`argv[1]` = steps, `argv[2]` = undercooling). Because Python's
`Model.derived_field()` currently accepts only the legacy `Solver`, `H` is
initialized from the transcribed `enthalpy()` formula and `_refresh_derived()`
updates `"T"` and `"alpha"` on each rank's local slab before writing VTI
frames. Run from the repository root with the spack-env Python:

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python examples/04_coupled_thermal/coupled_thermal.py [steps] [undercooling]
# defaults: 2000 steps of dt = 1e-3, dT = 0.5; frames in out_coupled_thermal/
OMP_NUM_THREADS=1 python examples/04_coupled_thermal/coupled_thermal.py 4000 0.15   # the melting regime
```

## Adapt it

* **A different material**: conductivities, latent heat, $T_m$, and $c_p$ are
  all constructor arguments on `ThermalPhaseField`.
* **Latent heat off**: set `p.latent = 0`: $T$ is then a passive diffuser and
  the model degenerates to Allen–Cahn plus diffusion.
* **A real two-phase front**: the 1D Stefan case lives in `tests/test_stefan.cxx`.

## Go deeper

* `include/alouette/models/ThermalPhaseField.h`, the enthalpy-form derivation.
* `docs/DESIGN_THERMAL_LATENT_SIGN.md`, the latent-sign defect and fix.
* `tests/test_thermal_phase_field.cxx`, the checked identities.
