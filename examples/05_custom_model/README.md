# 05 — Writing your own model

**Teaches:** the whole `Model` contract, implemented by hand for a physics the
JSON schema is not meant to express. This is the file to copy when you bring your
own equations.

## When to hand-write a model

Most models should be **declared** in JSON and code-generated (example 10) — that
is the supported path, and it regenerates the derivatives, the symbols and the
registry for you. Hand-write a `Model` when the declaration cannot express what
you need: parameters that come from your code rather than a file, a linear
operator that is not a power of $k$, coupling to a state the declaration has no
way to name. `alouette::ThermalPhaseField` (example 04) is the library's own case
of that decision.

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
$k^\* = \sqrt{-f''/(2\kappa)}$, giving $\lambda^\* = 2\pi/k^\* = 7.02$ and
$\sigma^\* = M f''^2/(4\kappa) = 0.32$. The example prints those analytic values
**before** running — derived from the parameters, not from the model, because a
reference that shares an implementation with the thing it checks is not a
reference.

## The contract, piece by piece

The evolution PDE for a field $u_a$ is
$\partial_t u_a = L_a u_a + P_a[n_a(u)]$, where the integrator owns $L_a$ and
$P_a$ as **diagonal spectral symbols** and the model owns the pointwise density
$n_a$. For this model (one conserved field):

| override | what it is here |
|---|---|
| `n_conserved()` / `n_nonconserved()` | `1` / `0` — the field layout |
| `linear_symbol` | $L = -M\kappa k^4$ (conserved ⇒ $k^4$) |
| `explicit_rhs` | $n = f'(\phi)$ — the density |
| `nonlinear_symbol` | $P = -Mk^2$ — the Laplacian applied to $n$ |
| `stabilization` | $S = 0$ (CH needs none) |
| `bulk_density` | $f(\phi)$, for the Lyapunov functional |
| `gradient_coeff` | $\kappa$ |
| `conserves_mass` | `true` |
| `derived_field("mu")` | $f'(\phi)$ — the chemical potential, as a diagnostic |

Two design points worth copying:

* **the kernels call the same callables the diagnostics do.** `f_density()` and
  `dfdphi()` are the single implementation used by the evolution kernels *and* by
  `derived_field("mu")`, so a frame's `mu` and the dynamics cannot disagree;
* **the model refuses instead of clamping.** $f$ diverges at $\phi = 0,1$, so the
  domain is documented and the example's IC stays well inside it. A silent clamp
  would change the physics.

## Run it

```bash
./build/examples/custom_model [out_dir] [steps]
# defaults: out_custom_model, 1000 steps of dt = 0.05 on 128^2 over [0,32)^2
paraview out_custom_model/custom_model.pvd
```

Measured (`... out_custom_model 300`), printed by the example itself:

```
  analytic: f''(1/2) = 4T - 2 Omega = -0.8 < 0  -> spinodal
  analytic: fastest mode lambda* = 7.025, growth rate sigma* = 0.320
  F(0) = 45.450, F(300) = 19.518
  mean phi = 0.500302113   (drift -3.2e-15 vs t = 0; conserved)
  max|phi - 1/2| grows 0.24 -> 0.36 as the pattern develops
```

## Python mirror

[`custom_model.py`](custom_model.py) is the closest Python route — and it
states the limit plainly: **Python cannot hand-write a `Model`** (M8 ships no
model trampolines, deliberately: a Python-defined model would be a kernel no
reference is compared against, the failure mode `AGENTS.md` documents twice).
The supported route to "your own model" is the same in both front-ends — a
JSON declaration plus build-time codegen, constructed by name from
`alouette.model_names()`. Needs the **spack-env Python**, with the env
activated, from the repo root:

```bash
source /tmp/alouette_env.sh
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/05_custom_model/custom_model.py [steps]
# defaults: 1000 steps of dt = 0.05 on 128^2 over [0,32)^2; frames in out_custom_model/
```

The mirror runs `spinodal_ch`, read from `free_energies/spinodal_ch.json` (name
and parameters come from the declaration, not from a copy in the script), and
keeps the same shape of diagnostics: the analytic reference derived from the
declaration's parameters, `F(t)`, the conserved mean, `max |phi - 1/2|`. It
prints the refusal for the C++ example's hand-written name
(`alouette.Model("regular_solution_ch")` raises `ValueError` listing the
declared names), and it says which diagnostic has no counterpart: generated
Cahn–Hilliard models expose **no** derived fields, so there is no `mu` for the
frames (only the grand-potential models emit `mu` — example 03). The
regular-solution free energy itself *would* be declarable — the codegen runs
sympy, logarithms included — what is missing is the file, which this example
cannot add without changing the registry and the pinned codegen baseline. The
one hand-written model Python *can* construct is `alouette.ThermalPhaseField`,
because the binding exposes that constructor (example 04).

## Adapt it

* **Your free energy** — replace `f_density()` and `dfdphi()`; **transcribe the
  derivative by hand and add a finite-difference check** in your own driver (the
  gated version of that discipline is `tests/test_thermal_phase_field.cxx`
  CASE 2). A kernel and a callable that mirror each other are not a test until
  something compares them.
* **Your parameters** — the `RegularSolutionParams` struct is filled by the
  caller; a hand-written model's parameters do not have to live in a JSON.
* **A non-conserved field** — set `n_nonconserved() = 1`, `L = -M\kappa k^2`,
  `P = 1`, and flip the sign of the density (`n = -M f'`). That is Allen–Cahn.
* **Derivatives of the fields** — a model with a variable coefficient wants
  `needs_gradients()` and the derivative-taking `explicit_rhs`; see
  `src/models/ThermalPhaseField.cxx` for the pattern.

## Go deeper

* `include/alouette/models/Model.h` — the interface with the split derived in
  the header block; this is the contract's own documentation.
* `tools/codegen_free_energy.py` — what the generated models do, i.e. what you
  are re-implementing by hand and should keep equivalent.
* `AGENTS.md` §"Code patterns" — the rules every file here is held to.
