# 02 — Multi-phase grain growth (four-field Allen–Cahn)

**Teaches:** a multi-field model; a `tanh` initial condition built from global
coordinates; non-conserved (Allen–Cahn) dynamics; why the stabilization `S`
exists.

## The physics

Each grain is one order parameter $\phi_a$, and the free energy

$$f(\phi) = \sum_a \frac{(\phi_a^2-1)^2}{4} + \sum_{a<b} \phi_a^2 \phi_b^2$$

has its minima at "exactly one $\phi_a = \pm1$, all others zero" — one grain per
field. That is a **multi-well**, not a double well: a point belongs to grain $a$
or to the matrix, never to two grains at once.

The fields are **non-conserved** (grain boundaries move by curvature, and a grain
can shrink to nothing), so each evolves by an Allen–Cahn equation,

$$\frac{\partial \phi_a}{\partial t} = -L_a \frac{\delta F}{\delta \phi_a}
= -M_a\!\left(\kappa_a \nabla^2 \phi_a - W \frac{\partial g}{\partial \phi_a}\right),$$

with $\delta F/\delta\phi_a$ carrying the full multi-well derivative
$g_a' = \partial f/\partial\phi_a$. Interfaces move by curvature, so small grains
shrink and disappear and the mean grain area grows: that is grain growth.

As the code solves it (`free_energies/grain_growth.json` declares
$\kappa = M = 1$, $S = 4$):

| piece | value |
|---|---|
| linear symbol $L_a(k)$ (implicit) | $-M_a\kappa_a k^2$ — **not** $k^4$ |
| local density $n_a$ (explicit) | $-M_a\, g_a'(\phi)$ |
| nonlinear symbol $P_a(k)$ | $1$ — no Laplacian, nothing conserved |
| stabilization $S_a$ | $4.0$ |

### About `S`

`S` damps the explicit nonlinear term. It is a **heuristic, not a stability
switch**: it *weakens* the implicit linear damping as it grows, so "more `S`" is
not "safer" (`docs/DEVELOPMENT_PLAN.md` §5). The measured minimum for this model
is `S = 0.10`; the declaration's `4.0` sits comfortably above it.

## The seven steps in `grain_growth.cxx`

1. **model** — `FreeEnergy_grain_growth`: four non-conserved fields, `phi0..phi3`.
2. **grid** — `128²` on `[0, 64)²`, so the interface width $\sqrt{2\kappa/W} =
   \sqrt2$ is ~3 cells.
3. **solver** — `StabilizedSemiImplicit`; the Allen–Cahn symbols come from the
   model.
4. **initial state** — four circular grains (radius `0.18 L`) at the quadrant
   centres, each field a `tanh` profile, `0.5(1 − tanh((r−R)/w))`, evaluated at
   **global** coordinates.
5. **output** — the four fields plus a derived `sumsq` $= \sum_a \phi_a^2$: about
   `1` inside any grain and `0` in the matrix, the cheapest "is there still a
   grain here" indicator.
6. **time loop** — 600 steps of $\Delta t = 0.1$, a frame every 30.
7. **final report** — $F$ before/after, and where the frames are.

## Run it

```bash
./build/examples/grain_growth [out_dir] [steps]
# defaults: out_grain_growth, 600 steps
paraview out_grain_growth/grain_growth.pvd
```

Measured (`... out_grain_growth 120`):

```
  F(0) = 3719.70  ->  F(120) = 3168.34   (decreased)
  the four grains shrink; `sumsq` contracts towards the grain centres
```

## Python mirror

`grain_growth.py` reproduces this example through the Python binding — the
same circular `tanh` grains built in numpy over the global grid, same
knobs, same `F`/frame diagnostics and the same `sumsq` array in the frames
(`argv[1]` overrides the step count; the binding does not expose the
declared `S`, so the header line omits it). It needs the spack-env Python
and is rank-safe as written, so `mpirun` works on it too. Run from the
repository root so `out_grain_growth/` lands there:

```bash
source /tmp/alouette_env.sh                      # see AGENTS.md "Build / test"
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/02_grain_growth/grain_growth.py [steps]
# defaults: out_grain_growth, 600 steps of dt = 0.1
paraview out_grain_growth/grain_growth.pvd
```

## Adapt it

* **A real polycrystal** — replace the four circles with a Voronoi tessellation
  or a read-in microstructure; the layout (one field per grain) is the same.
* **More grains** — declare more fields in the JSON: the field count, the
  registry and the driver follow the declaration (example 10).
* **A different interface width** — `kappa` sets it
  ($w = \sqrt{2\kappa/W}$); keep it above ~3 cells or the spectral derivatives
  under-resolve the profile.

## Go deeper

* `tests/test_ac_grain_shrinkage.cxx` — the gated curvature-driven shrinkage
  ($R^2$ decreasing at the analytic rate).
* `tests/test_regression_mms_ac.cxx` — the manufactured-solution gate for the
  Allen–Cahn path.
* `tests/test_m2_3d_ac.cxx` — the same physics in 3D, before and after the
  MPI decomposition.
