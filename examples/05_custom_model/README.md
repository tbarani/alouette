# 05: Writing your own model

**Teaches:** the whole `Model` contract, implemented by hand for a physics the
JSON schema is not meant to express, wired into the composable `FieldState` +
`SpectralEvolutionProblem` + `VtiPostProcessing` workflow. This is the file to
copy when you bring your own equations.

## When to hand-write a model (vs. `ComposedModel` and JSON)

Most models should be **declared** in JSON and code-generated (example 10), that
is the supported path, and it regenerates the derivatives, the symbols and the
registry for you. For assembling standard multiphysics terms (Allen–Cahn,
Cahn–Hilliard, grand-potential, flux transport, latent-heat sources, compiled
reaction expressions) directly in C++ without writing a custom `Model` subclass
or JSON file, see **`alouette::ComposedModel`**
(`include/alouette/physics/ComposedModel.h`).

Hand-write a `Model` subclass when neither JSON nor `ComposedModel` can express
what you need: a logarithmic free energy with custom domain semantics, a linear
operator that is not a power of $k$, or coupling to state outside the standard
terms. `alouette::ThermalPhaseField` (example 04) is the library's own case of
that decision.

## The physics

A Cahn–Hilliard model with the **regular-solution** (logarithmic) free energy,
defined on $0 < \phi < 1$:

$$f(\phi) = T\left[\phi\ln\phi + (1-\phi)\ln(1-\phi)\right] + \Omega\,\phi(1-\phi),$$

$$f'(\phi) = T\ln\frac{\phi}{1-\phi} + \Omega(1-2\phi), \qquad
f''(\phi) = \frac{T}{\phi} + \frac{T}{1-\phi} - 2\Omega .$$

Its spinodal is $f'' < 0$, which at $\phi = 1/2$ is $T < \Omega/2$. With the
example's $T = 0.4$, $\Omega = 1.2$ the state is inside the spinodal: the
linearised CH operator

$$\sigma(k) = -Mk^2\left(f''(1/2) + \kappa k^2\right)$$

is positive for $k < \sqrt{-f''/\kappa}$, fastest at
$k^\* = \sqrt{-f''/(2\kappa)}$, giving $\lambda^\* = 2\pi/k^\* = 7.025$ and
$\sigma^\* = M f''^2/(4\kappa) = 0.320$. The example prints those analytic
values **before** running, derived from the parameters, not from the model,
because a reference that shares an implementation with the thing it checks is
not a reference.

## The contract, piece by piece

The evolution PDE for a field $u_a$ is
$\partial_t u_a = L_a u_a + P_a[n_a(u)]$, where the integrator owns $L_a$ and
$P_a$ as **diagonal spectral symbols** and the model owns the pointwise density
$n_a$. For this model (one conserved field):

| override | what it is here |
|---|---|
| `n_conserved()` / `n_nonconserved()` | `1` / `0`, the field layout |
| `field_name(0)` | `"phi"`, resolved automatically by `SpectralEvolutionProblem::set_model(model)` |
| `field_capabilities(0)` | `needs_gradient = true` (selective per-field capability hook; allocates gradient buffers without Laplacians or fluxes) |
| `linear_symbol` | $L = -M\kappa k^4$ (conserved ⇒ $k^4$) |
| `explicit_rhs` | $n = f'(\phi)$, the density |
| `nonlinear_symbol` | $P = -Mk^2$, the Laplacian applied to $n$ |
| `stabilization` | $S = 0$ (CH needs none) |
| `bulk_density` | $f(\phi)$, for the Lyapunov functional |
| `gradient_coeff` | $\kappa$ |
| `conserves_mass` | `true` |
| `derived_field("mu")` | $f'(\phi)$, the chemical potential, stored into `FieldState`'s `"mu"` field before `VtiPostProcessing` writes |

Two design points worth copying:

* **the kernels call the same callables the diagnostics do.** `f_density()` and
  `dfdphi()` are the single implementation used by the evolution kernels *and* by
  `derived_field("mu")`, so a frame's `mu` and the dynamics cannot disagree;
* **the model refuses instead of clamping.** $f$ diverges at $\phi = 0,1$, so the
  domain is documented and the example's IC stays well inside it. A silent clamp
  would change the physics.

## The composable driver

1. `alouette_examples::make_periodic_state(grid, ExecutionKind::Host, FftKind::R2C, comm)` builds a `FieldState` matched to heFFTe's pencil slab.
2. `"phi"` is registered with history (`with_history = true`), and `"mu"` without history (`with_history = false`) to carry the derived chemical potential for VTI output.
3. `NoiseCoefficient(0.5, 0.05, kSeed)` initializes `"phi"` via `state.initialize_field(...)` using the MPI-invariant global-index hash.
4. `SpectralEvolutionProblem` wraps `StabilizedSemiImplicit` (`r2c`); leaving `field_names` empty in `set_model(model)` automatically resolves `"phi"` from `RegularSolutionCH::field_name(0)`.
5. On snapshot steps, `model->derived_field("mu", ...)` refreshes `"mu"` in `FieldState` before `VtiPostProcessing` writes both `phi` and `mu`.

## Run it

```bash
./build/examples/custom_model [out_dir] [steps]
# defaults: out_custom_model, 1000 steps of dt = 0.05 on 128^2 over [0,32)^2
paraview out_custom_model/custom_model.pvd
```

Measured (`... out_custom_model 300`), printed by the example itself:

```
  field_name(0)='phi'  needs_gradient=true
  analytic: f''(1/2) = 4T - 2 Omega = -0.8 < 0  -> spinodal
  analytic: fastest mode lambda* = 7.025, growth rate sigma* = 0.320
  F(0) = 45.45000371, F(300) = 19.51805975
  mean phi = 0.500302113024  (drift -2.55e-15 vs t=0; conserved)
  max|phi-1/2| grows 0.0168 -> 0.3592 as the pattern develops
```

## Python mirror

[`custom_model.py`](custom_model.py) runs inside `with alouette.session():`
(with all live handles inside `_run_body` so they are released before
`finalize()`), using `FieldState.periodic`, `NoiseCoefficient`,
`SpectralEvolutionProblem`, and `VtiPostProcessing`. It states the limit
plainly: **Python cannot hand-write a `Model`** (M8 ships no model
trampolines). The supported route to "your own model" in Python is a JSON
declaration plus build-time codegen, constructed by name from
`alouette.model_names()`. Needs the **spack-env Python**, with the env
activated, from the repo root:

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python examples/05_custom_model/custom_model.py [steps]
# defaults: 1000 steps of dt = 0.05 on 128^2 over [0,32)^2; frames in out_custom_model/
```

The mirror runs `spinodal_ch`, read from `free_energies/spinodal_ch.json`, and
prints the refusal for the C++ example's hand-written name
(`alouette.Model("regular_solution_ch")` raises `ValueError` listing the
declared names). Generated Cahn–Hilliard models expose **no** derived fields,
so the frames carry `phi` alone (grand-potential models emit `mu`, example 03).

Measured (`... custom_model.py 300`):

```
  F(0) = 149.403824, F(300) = 143.8742248
  mean phi = 0.500302113024  (drift 2.22e-16 vs t=0; conserved)
  max|phi-1/2| grows 0.0141 -> 0.0530
```

## Adapt it

* **Standard multiphysics terms**: try `alouette::ComposedModel` before
  hand-writing a `Model` subclass.
* **Your free energy**: replace `f_density()` and `dfdphi()`; transcribe the
  derivative by hand and add a finite-difference check in your own driver
  (`tests/test_thermal_phase_field.cxx` CASE 2).
* **Your parameters**: `RegularSolutionParams` is filled by the caller; a
  hand-written model's parameters do not have to live in a JSON.
* **A non-conserved field**: set `n_nonconserved() = 1`, `L = -M\kappa k^2`,
  `P = 1`, and flip the sign of the density (`n = -M f'`). That is Allen–Cahn.

## Go deeper

* `include/alouette/models/Model.h`, the `Model` interface and
  `FieldCapabilities`.
* `include/alouette/physics/ComposedModel.h`, explicit multiphysics term
  assembly over `Model`.
* `tools/codegen_free_energy.py`, what the generated models emit.
