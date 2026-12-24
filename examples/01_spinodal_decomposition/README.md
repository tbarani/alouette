# 01: Spinodal decomposition (binary Cahn–Hilliard)

**Teaches:** the minimal composable workflow: `FieldState` → `NoiseCoefficient`
→ `SpectralEvolutionProblem` → `VtiPostProcessing` /
`CsvDiagnosticsPostProcessing` → explicit `solve()` + `state.update()` loop.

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
| nonlinear symbol $P(k)$ (applied to $n$) | $-M k^2$, the Laplacian |
| stabilization $S$ | $2$ (CH needs none; the declaration sets it) |

so that $L\hat\phi + P\hat n$ is exactly $M\nabla^2 f'(\phi)$ in Fourier space.

## The workflow in `spinodal_decomposition.cxx`

1. **grid & state**: `SpectralGrid2D(128, 128, 64, 64)` paired with
   `alouette_examples::make_periodic_state(...)` so `FieldState` owns the exact
   heFFTe r2c pencil slab; register `"phi"` with history.
2. **initial state**: `alouette::NoiseCoefficient(0.0, 0.05, 20261013u)` via
   `state.initialize_field("phi", ic, 0.0)`. The hash depends on the global
   index `(ox0 + i, oy0 + j, oz0 + k)`, so the IC is MPI-invariant.
3. **model & problem**: `alouette::generated::FreeEnergy_spinodal_ch` bound to
   `SpectralEvolutionProblem("spinodal_ch", grid, ...)` via
   `set_model(model, {"phi"})` and `StabilizedSemiImplicit` (`fft = "r2c"`).
4. **post-processing**: `VtiPostProcessing` writes `.vti`/`.pvti` snapshots and
   `spinodal.pvd`; `CsvDiagnosticsPostProcessing` writes `diagnostics.csv` with
   globally reduced `phi_mass`, `phi_min`, `phi_max`, and `lyapunov`. Both use
   cadence `kSnapEvery = 50` (writing on calls `0, 50, 100, ...`).
5. **explicit time loop**: 1000 steps of $\Delta t = 0.05$, calling
   `problem.solve(state, t, kDt)`, `state.update()`, and
   `problem.execute_post_processings(state, t, kDt)`.
6. **final report**: $F$, the mean-$\phi$ drift, and the `.pvd` / `.csv` paths.

## Run it

```bash
./build/examples/spinodal_decomposition [out_dir] [steps]
# defaults: out_spinodal, 1000 steps
paraview out_spinodal/spinodal.pvd
```

Measured invariants (`./build/examples/spinodal_decomposition out_spinodal 300`):

```
  F(0)   = 1027.948739           F(300) = 569.4710488   (decreased)
  mean phi drift ~ 1e-17         (conserved to roundoff)
  max|phi| grows from 0.05 towards 1.0 as the phases separate
```

At the default 1000 steps the pattern coarsens further; the SHAPE is the check,
not the digits (they move with the step count).

## Python mirror

`spinodal_decomposition.py` runs the same composable workflow through Python:
`with alouette.session():` manages runtime lifetime, `FieldState.periodic`
matches heFFTe's r2c slab, `NoiseCoefficient` builds the identical MPI-invariant
initial condition, and `SpectralEvolutionProblem` + `VtiPostProcessing` +
`CsvDiagnosticsPostProcessing` drive the explicit `solve()` + `state.update()`
loop. `argv[1]` overrides the step count. Run from the repository root with the
spack-env Python:

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python examples/01_spinodal_decomposition/spinodal_decomposition.py [steps]
# defaults: out_spinodal, 1000 steps of dt = 0.05
paraview out_spinodal/spinodal.pvd
```

## Adapt it

* **Different physics parameters**: edit `free_energies/spinodal_ch.json` and
  rebuild; the class, the symbols and the registry all follow. See example 10.
* **A different initial condition**: swap `NoiseCoefficient` for
  `TanhCircleCoefficient`, `SineCoefficient`, or `ExprCoefficient`.
* **Add another observer**: attach `CheckpointPostProcessing` for periodic
  parallel-HDF5 `FieldState` checkpoints alongside VTI and CSV output.
* **Parallel**: run it under `mpirun` as-is: `make_periodic_state` /
  `FieldState.periodic`, `NoiseCoefficient`, `VtiPostProcessing`, and
  `CsvDiagnosticsPostProcessing` are all decomposition-safe.

## Go deeper

* `examples/16_composable_multiphysics/`, coupling evolution with periodic
  homogenization on the same `FieldState`.
* `tests/test_ch_spinodal_decomposition.cxx`, `tests/test_ch_linear_mode.cxx`,
  `tests/test_pf_lyapunov.cxx`, the checked versions (growth rate vs the analytic
  $\sigma(k)$, mass conservation, monotone $F$).
* `benchmarks/01_spinodal_decomposition/`, the PFHub BM1(a) cross-validation.
