# Models & Time Integrators Rules (`src/models/`, `src/time/`)

- **New physics:** Free energies are JSON files in `free_energies/` or
  `physics/` (see `.agents/skills/alouette-codegen/SKILL.md`); new PDE kinds
  are `Model` subclasses. Never hand-code free-energy derivatives.
- **Grand potential (M3 / M3b / Variable Mobility):**
  - Constant per-phase `chi` (matched or unmatched) uses one diagonal path:
    `L_c = -D_ref k^2`, `n_c = M mu - D_ref c`, `P_c = -k^2`.
  - Variable mobility `M(phi)` uses flux-divergence (`Model::hasFlux()` /
    `fluxDensity()`, `J_c = M(phi) grad mu`). Keep constant-`M` separate to
    preserve pinned numbers.
  - **Kernel vs callable rule:** Never test only a mirror callable on uniform
    states. `m3.coupling` (`m3.constitutive`) checks the generated kernel's
    recovered `mu` across 441 non-uniform `(phi, c)` states with unequal `chi`.
- **`ThermalPhaseField`:** Enthalpy `H = c_p T - S_L h(phi)` (minus sign,
  `h(phi) = phi^2(3 - 2phi)`); `div(alpha grad T)` via flux-divergence; implicit
  `A lap H`; `df/dphi|_T` (not `|_H`). `lyapunov()` is NOT monotone for thermal
  diffusion.
- **`FissionGas`:** Single `kimParameters()` factory;
  `B = m [sum(eta^4/4 - eta^2/2) + sum gamma eta^2 eta^2 + 1/4]`;
  `derivedField` is **collective** (`guarded_cells` + `core::collectiveFailure`).
- **Integrators (`time/`):**
  - `StabilizedSemiImplicit` is default (`S` damps the nonlinear term; NOT
    unconditionally stable; CH `S = 0`, grain-growth AC `S >= 0.10`).
  - `AdamsBashforthMoulton` overrides `applyUpdate`, is **1st order overall**
    (backward-Euler linear term caps order), and discards history on `dt` or
    substep change.
  - **2/3 dealiasing** is mandatory on nonlinear terms.
  - `lyapunov()` is spectral (Parseval) and collective; check grand-potential
    models on Helmholtz/Lyapunov, never Ω.
- **Assembly & NVCC:** `ComposedModel` / `FieldCapabilities` allocate selective
  per-field spectral gradient/Laplacian/flux buffers. Override or forward all
  sibling virtual overloads in `Model` subclasses (e.g. `explicitRhs`) to avoid
  `nvcc #611-D` warnings. Inside `KOKKOS_LAMBDA`, pass literals (`0.0`/`1.0`)
  to `Kokkos::complex<double>(...)`.
