# 04 — Coupled thermal / phase-field (solidification)

**Teaches:** two coupled physics in one model; derived `T` and `alpha`; and a
genuine result — a seed grows or melts depending on whether it is bigger than
the **Gibbs–Thomson critical radius**.

## The physics

A solid seed (order parameter $\phi = 1$) sits in an undercooled liquid
($\phi = 0$, $T < T_m$). The free energy is

$$f(\phi,T) = W g(\phi) + \frac{S_L}{T_m}(T-T_m)\,h(\phi)
  - \frac{c_p}{2T_m}(T-T_m)^2,$$

$$g = \phi^2(1-\phi)^2, \qquad h = \phi^2(3-2\phi),$$

where $h$ is the two-phase member of the Moelans interpolation family — its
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
and the equation expressible with a phase-dependent $\alpha$ — which is exactly
the case the textbook form's own assumption ("equal thermal conductivities")
excludes.

### The latent sign is load-bearing

$H$ must be the internal energy,

$$e = f - T\frac{\partial f}{\partial T}
   = W g(\phi) - S_L h(\phi) + \frac{c_p}{2T_m}\left(T^2-T_m^2\right),$$

whose latent term is **minus**: the solid has the lower energy, so freezing
**releases** latent heat. The committed model carried `+S_L h(φ)` here until the
fix in `docs/DESIGN_THERMAL_LATENT_SIGN.md`; the flipped sign made freezing
*cool* the system, which closed a positive feedback (the documented "mobility
ceiling", now resolved). With the correct sign the interface warms as it freezes
— look at `T` in ParaView.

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

So the transition sits between $0.15$ and $0.20$, while the sharp-interface
estimate puts it at $\approx 0.23$ — **~25% high**: for this *diffuse* interface
the interface energy at $T < T_m$ is below its $T = T_m$ value. Measure the
threshold; do not trust the closed form to the last digit.

## The seven steps in `coupled_thermal.cxx`

1. **model** — `alouette::ThermalPhaseField`, the library's **hand-written**
   model (a different *kind* of PDE, so a class behind `Model`; example 05 shows
   how to write yours): $\alpha_a = 3$, $\alpha_b = 1$ (a 3× contrast),
   $S_L = 0.4$, $T_m = 1$, $c_p = 1$, $W = \kappa = L_\phi = 1$,
   $S = 0.1$.
2. **grid** — `64²` on `[0, 8)²`; the interface width $\sqrt{2\kappa/W} = 1.41$
   is 11 cells.
3. **solver** — `StabilizedSemiImplicit`, $\Delta t = 10^{-3}$.
4. **initial state** — a `tanh` seed, and $H$ set from the model's own
   `enthalpy(phi, T)`: writing $H = c_pT$ would silently drop the latent part.
5. **output** — `phi`, `H`, and the derived **`T`** and **`alpha`** (neither is
   a field).
6. **time loop** — 2000 steps; the progress line prints `mean phi`, the `T`
   range and the mean $H$.
7. **final report** — the mean-$H$ drift, which is this model's gate: the
   enthalpy's equation is a divergence, so it is conserved to roundoff.
   **`lyapunov()` is NOT this system's Lyapunov** — the temperature equation is
   a diffusion, not a gradient flow — so do not gate on it.

## Run it

```bash
./build/examples/coupled_thermal [out_dir] [steps] [undercooling]
# defaults: out_coupled_thermal, 2000 steps of dt = 1e-3, dT = 0.5

# the two regimes:
./build/examples/coupled_thermal out_grow 2000 0.5    # R_c ~ 1.2 < 2.4: grows
./build/examples/coupled_thermal out_melt 4000 0.15   # the transition sits between 0.15 and 0.20: melts
```

Measured (`... out_grow 4000 0.5`):

```
  mean phi  0.366 -> 0.988     (the seed grows until most of the box is solid)
  T range   [0.501, 0.517] -> [0.755, 0.801]   <- the latent heat WARMS it
  mean H = 0.375058340522      constant to all 12 digits  (the gate)
```

The warming is the falsifiable consequence of the latent sign
(`docs/DESIGN_THERMAL_LATENT_SIGN.md` §3.1): with the committed `+S_L h` the same
run COOLED (T fell to 0.22), which was the defect.

## Python mirror

[`coupled_thermal.py`](coupled_thermal.py) runs the same workflow through the
Python binding. It needs the **spack-env Python** (the system Python 3.12 has
no numpy and is unsupported), with the env activated, from the repo root:

```bash
source /tmp/alouette_env.sh
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/04_coupled_thermal/coupled_thermal.py [steps] [undercooling]
# defaults: 2000 steps of dt = 1e-3, dT = 0.5; frames in out_coupled_thermal/
OMP_NUM_THREADS=1 python examples/04_coupled_thermal/coupled_thermal.py 4000 0.15   # the melting regime
```

Same model parameters, grid, dt, tanh seed and printed diagnostics — the
default run reproduces the C++ numbers above to every printed digit — with `T`
and `alpha` in the frames as derived arrays. Two translations are called out
in the script: the seed's `H` is **transcribed** from the model's own
`enthalpy()` because the binding does not expose it, and the printed `T` range
is computed on rank 0 from `gather()`ed fields, because the binding has no
global reduction over an arbitrary array.

## Adapt it

* **A different material** — the params struct is filled by the caller: the
  conductivities, the latent heat, $T_m$ and $c_p$ are all constructor arguments.
* **Latent heat off** — set `p.latent = 0`: $T$ is then a passive diffuser and
  the model degenerates to Allen–Cahn plus diffusion.
* **A real two-phase front** — the 1D Stefan case, its pre-registered diagnostics
  and its (now precisely measured) open item live in
  `tests/test_stefan.cxx` and `docs/M3_CONFORMANCE_AUDIT.md` §5.7.

## Go deeper

* `include/alouette/models/ThermalPhaseField.h` — the model's own derivation of
  the enthalpy form, the interpolation choice and the chain-rule consequences.
* `docs/DESIGN_THERMAL_LATENT_SIGN.md` — the latent-sign defect, its evidence,
  the fix, and the post-mortem of the "mobility ceiling" it explained.
* `tests/test_thermal_phase_field.cxx` — the gated identities: the operator vs an
  independently transcribed $\nabla\!\cdot(\alpha\nabla T)$, the enthalpy budget,
  the free-energy/heat-equation consistency, and the linearisation.
