# 01 — Spinodal decomposition (binary Cahn–Hilliard)

**Teaches:** the minimal complete workflow — model → grid → solver → initial
state → output → loop → report — and the two ways to put data in a frame.

## The physics

A binary mixture whose homogeneous state is unstable. The free energy is a
symmetric double well,

$$f(\phi) = \tfrac14(\phi^2-1)^2 ,$$

and the composition $\phi$ evolves by **conserved** (Cahn–Hilliard) dynamics,

$$\frac{\partial \phi}{\partial t} = M \nabla^2 \frac{\delta F}{\delta \phi},
\qquad F[\phi] = \int \left[ f(\phi) + \frac{\kappa}{2}|\nabla\phi|^2 \right] dV ,$$

i.e.

$$\frac{\partial \phi}{\partial t} = M \nabla^2\!\left(\phi^3 - \phi\right)
= M \nabla^2 f'(\phi) .$$

The homogeneous state $\phi \equiv 0$ has $f''(0) = -1 < 0$: it is inside the
**spinodal**, so every Fourier mode with $k^2 < 1/(2\kappa)$ grows at

$$\sigma(k) = -M k^2 \left(f''(0) + \kappa k^2\right) ,$$

fastest at $k^\* = \sqrt{1/(2\kappa)} = 2$ (a wavelength of $\pi$), after which
nonlinear saturation and coarsening take over. Two invariants are worth
watching: $F$ must decrease monotonically (the system is a gradient flow of
$F$), and the mean of $\phi$ must not move at all (the flux is a divergence).

## The equations as the code solves them

`free_energies/spinodal_ch.json` declares ($\kappa = 0.125$, $M = 1$,
$S = 2$) and the code generator turns that into

| piece | value |
|---|---|
| linear symbol $L(k)$ (implicit) | $-M\kappa k^4$ |
| local density $n(\phi)$ (explicit) | $f'(\phi) = \phi^3-\phi$ |
| nonlinear symbol $P(k)$ (applied to $n$) | $-M k^2$ — the Laplacian |
| stabilization $S$ | $2$ (CH needs none; the declaration sets it) |

so that $L\hat\phi + P\hat n$ is exactly $M\nabla^2 f'(\phi)$ in Fourier space.

## The seven steps in `spinodal_decomposition.cxx`

1. **model** — `alouette::generated::FreeEnergy_spinodal_ch`, the class the
   codegen builds from the JSON.
2. **grid** — `SpectralGrid2D(128, 128, 64, 64)`: the global box. $\kappa=0.125$
   gives a spinodal wavelength of $\pi$, so the box holds ~20 wavelengths.
3. **solver** — `StabilizedSemiImplicit solver(grid, model, 0.05)`.
4. **initial state** — $\phi = 0 + \text{noise}(0.05)$ over this rank's slab,
   with the noise a function of the GLOBAL index (`examples/support.h`).
5. **output** — one `OutputSeries` writing `phi`, plus a derived `f` (the local
   free-energy density) computed by the model inside every `write()`.
6. **time loop** — 1000 steps of $\Delta t = 0.05$, a frame every 50.
7. **final report** — $F$, the mean $\phi$, the frame count, the `.pvd` path.

## Run it

```bash
./build/examples/spinodal_decomposition [out_dir] [steps]
# defaults: out_spinodal, 1000 steps
paraview out_spinodal/spinodal.pvd
```

Measured (`./build/examples/spinodal_decomposition out_spinodal 300`):

```
  F(0)   = 1027.948739           F(300) = 569.4710488   (decreased)
  mean phi drift = -1.17e-17     (conserved to roundoff)
  max|phi| grows from 0.05 towards 1.0 as the phases separate
```

At the default 1000 steps the pattern coarsens further; the SHAPE is the check,
not the digits (they move with the step count).

## Python mirror

`spinodal_decomposition.py` runs the same workflow through the Python
binding — same model, grid, dt, 50-step frame cadence and printed
diagnostics; `argv[1]` overrides the step count. It needs the spack-env
Python (the system Python has no numpy or `alouette` module) and is
rank-safe as written, so `mpirun` works on it too. Run from the repository
root so `out_spinodal/` lands there:

```bash
source /tmp/alouette_env.sh                      # see AGENTS.md "Build / test"
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/01_spinodal_decomposition/spinodal_decomposition.py [steps]
# defaults: out_spinodal, 1000 steps of dt = 0.05
paraview out_spinodal/spinodal.pvd
```

## Adapt it

* **Different physics parameters** — edit `free_energies/spinodal_ch.json` and
  rebuild; the class, the symbols and the registry all follow. See example 10.
* **A different initial condition** — replace `fill_noise` (a smooth analytic
  profile is what example 07 uses; a `tanh` interface is example 02).
* **More diagnostics in the frames** — `add_derived` takes any callable
  returning `bool(Field<double>&)`; the series owns the buffer and refills it at
  every write, so a frame cannot carry a stale array.
* **Parallel** — run it under `mpirun` as-is: nothing here branches on `np`.
  Read example 07 first for the three rules that then apply.

## Go deeper

* `tests/test_ch_spinodal_decomposition.cxx`, `tests/test_ch_linear_mode.cxx`,
  `tests/test_pf_lyapunov.cxx` — the gated versions (growth rate vs the analytic
  $\sigma(k)$, mass conservation, monotone $F$).
* `benchmarks/01_spinodal_decomposition/` — the PFHub BM1(a) cross-validation.
* `AGENTS.md` §"Numerics gotchas" — why CH needs no stabilization, and the
  spectral Lyapunov.
