# Alouette: unified theory of the models and numerical methods

**Audience:** a user or contributor who wants the *what and why* of the whole
code before picking an entry point. The detailed per-area theory lives in
[`THEORY_FFT.md`](THEORY_FFT.md), [`THEORY_PHASE_FIELD.md`](THEORY_PHASE_FIELD.md)
and [`THEORY_HOMOGENIZATION.md`](THEORY_HOMOGENIZATION.md); the operational
instructions are in [`USER_MANUAL.md`](USER_MANUAL.md). **Status:** live.

Alouette has two numerical families that must not be confused:

1. the **periodic Fourier-spectral solver** for phase-field microstructure
   evolution and FFT-based homogenization; and
2. the **separate cell-centred finite-volume solver** for 2D mixed-boundary
   heat conduction and the boundary-pore driver.

They share `core` (`Field`, `Runtime`, collectives, grids), `io`, and the
verification philosophy, but not the derivative operators or the boundary
contract.

---

## 1. Scope and non-goals

In scope:

- 2D and 3D periodic phase-field evolution: Cahn–Hilliard, multi-order-parameter
  Allen–Cahn, grand-potential (KKS/Plapp), coupled thermal/phase-field,
  fission-gas, and periodic pore migration.
- Steady periodic homogenization: scalar thermal (`M4`), tensor elastic (`M5`,
  built-in laws and optional MFront/MGIS), and the microstructure →
  effective-properties pipeline (`M6`).
- Opt-in Cartesian 2D mixed-boundary steady heat and the `BoundaryPoreSolver`
  pore driver, including the `JointTest6` schedule.
- C++ CLI, C++ API, and the spack-env Python module.

Explicit non-goals: fracture/damage; arbitrary Robin or curved boundaries;
axisymmetric pore physics (the Cartesian test6 path is not cylindrical);
AMR; MGIS in the default build; multi-GPU or inter-node scaling claims; the
≥1024-rank weak-scaling check remains unestablished and must not be claimed.

---

## 2. Mathematical models

### 2.1 Periodic phase-field models

The periodic solver evolves mixed conserved/non-conserved fields with a
gradient-flow structure `∂_t u_a = -L_a δF/δu_a`. Free energies are declared in
`free_energies/*.json` and differentiated by sympy at build time; derivatives
are never hand-coded for those models.

| Model | Equation | Notes |
|---|---|---|
| Cahn–Hilliard | `∂c/∂t = ∇·(M ∇(f′(c) − κ∇²c))`, `L(k) = −Mκk⁴` | conserved; Helmholtz `F` decreases for closed gradient flows |
| Multi-OP Allen–Cahn | `∂φ_a/∂t = −M_a(∂f/∂φ_a − κ_a∇²φ_a)`, `L_a(k)=−M_aκ_ak²` | grain growth; teeth for energy checks come from AC |
| Grand-potential KKS | conserved `c`/potential variable with `μ = ∂f/∂c`, `c = −∂ω/∂μ` | Ω is **not** the monotone functional; check the declared Helmholtz/Lyapunov functional |
| Coupled thermal/phase-field | `dφ/dt = −L_φ(df/dφ\|_T − κ∇²φ)`, `dH/dt = div(α(φ)∇T)`, `T=(H+S_L h(φ))/c_p` | `h(φ)=φ²(3−2φ)`; latent sign is `H = c_p T − S_L h(φ)` (`DESIGN_THERMAL_LATENT_SIGN.md`) |
| Fission gas | hand-written 5-field Aagesen/Kim model | own codegen path for thermodynamics; SI drivers; stages 1–5 gated |
| Periodic pore migration | `PoreMigration` `(φ,T,ρ)` rho-primary spectral port | SI; periodic translation of the reference's Dirichlet data; affine held-gradient mode is 2D-only |

The Lyapunov functional is assembled spectrally from the model's
`bulk_density` and `gradient_coeff`: `F = ∫f dV + Σ_a (κ_a/2)∫|∇u_a|²dV`, exact
by Parseval for the backend's unnormalised forward transform. Do not judge a
coupled or externally forced system by an undeclared functional.

### 2.2 Mixed-boundary heat and pore

The non-periodic path uses a **cell-centred** rectangle
(`core::BoundaryGrid`): cell centres are `x_i=x0+(i+1/2)hx`,
`y_j=y0+(j+1/2)hy`; boundary data live on faces half a cell outside the samples.
The steady heat problem is

```text
-div(k(x) grad T) = S(x),
T = T_face on Dirichlet faces,   k grad T . n = 0 on insulated faces.
```

Both faces of an axis share one kind; the v1 lift is one-dimensional, so
Dirichlet data on both axes is refused. The finite-volume operator uses
harmonic interior face conductances `2 k_c k_n/(k_c+k_n)` (the exact series of
two half-cell resistances) and half-cell Dirichlet closures `2 k_c/h²`. The
solve is for `T = ell + theta`, where `ell` is the linear Dirichlet lift and
`A_hom(theta) = S + b_bc − A_hom(ell)`; for variable `k` the lift residual is
kept, it is not dropped. The preconditioner is the constant-coefficient operator
`P = k0 A_unit` with `k0` the global midpoint of the conductivity extremes,
inverted with DCT-II/DST-II real transforms; PCG accepts on the true
unpreconditioned volume-weighted residual.

The `BoundaryPoreSolver` driver keeps seven state fields — accepted
`phi,T,psi,rho` and histories `phi_old,T_old,psi_old` — and is transactional:
a failed subsolve changes nothing. `JointTest6` solves the `(phi,psi)`
increment system with damped Newton (Armijo `1e-4`) and right-preconditioned
flexible GMRES (two-pass MGS by default, opt-in packed CGS2; true-residual
acceptance), using the sympy-generated four-block Jacobian from
`tools/codegen_pore_test6.py` + `tools/pore_test6_laws.json`. It then solves
steady heat with latent source `H_evap xi rho_s_tilde (phi_new−phi_n)/dt`
(no `p'`), and reconstructs raw-mixture `rho`. The legacy `LaggedV1` scheme
remains available and is the default enum value; its arithmetic is unchanged.

### 2.3 Homogenization

Both periodic cell solvers solve `div σ = 0` with `⟨ε⟩ = E` on a voxel grid by
the direct Lippmann–Schwinger fixed point with the WillotFD Green operator (the
exact inverse of the 5/7-point scheme; the classical Moulinec–Suquet operator
is kept only as a checked negative control that diverges at high contrast).
Anderson AA(5) accelerates with **global** `MPI_Allreduce` inner products. The
mean mode `k=0` carries the load: `ε̂(0)=N·E` is pinned after every operator
application, so `⟨ε⟩=E` exactly. The M6 pipeline is post-hoc: phase field →
property map → cell solvers; interface voxels use the rank-one laminate rule
with the lever rule over the coexistence pair and the spectral normal.

---

## 3. Numerical methods in one place

- **Space, periodic path:** FFT spectral derivatives; default r2c half spectrum
  with x never split and the Nyquist column never doubled (`THEORY_FFT.md`);
  2/3-rule dealiasing on nonlinear terms.
- **Time, periodic path:** default stabilized semi-implicit
  `ûⁿ⁺¹ = [(1+S dt)ûⁿ + dt N̂ⁿ]/[1+dt(S−L̂)]`. `S` damps the nonlinear term and
  is a heuristic, not an unconditional stability switch. ABM is available and
  first-order in practice; it discards history when `dt`/substeps change.
- **Variable coefficients:** a diagonal spectral operator cannot express
  `∇·(a(u)∇v)`; the framework computes gradients spectrally and applies the
  pointwise operator with the Zhu/Chen/Shen/Tikare reference split, or uses the
  flux-divergence hook for exactly conservative transport.
- **Mixed boundary:** cell-centred FV stencils, non-wrapping halos, DCT-II/DST-II
  reference inverse, distributed Alltoallv transposes with global mode offsets,
  PCG for heat, FGMRES + block Schur preconditioner for the joint system.
- **Codegen:** JSON free energies → sympy → C++ (`tools/codegen_free_energy.py`),
  pinned by `tests/reference/codegen_baseline.txt`; test6 laws via
  `tools/codegen_pore_test6.py` so host and CUDA compile the same laws.

## 4. Data layout, MPI and collectives

`Field<T>` owns local slab storage behind a backend-free interface. Periodic
fields are pencils of the global spectral grid; ask the solver for
`local_x0/y0/z0` and fill ICs from **global** indices. The boundary grid has
two block layouts: rows `(nx, local_ny)` for fields/stencils and columns
`(local_nx, ny)` for transform lines; neither wraps and `np <= min(nx, ny)`.

Every reduction, norm and solve is global (`MPI_Allreduce`), never a per-rank
sum. A rank-local refusal that precedes a collective goes through
`core::collective_failure`/`collective_guard`, so every rank throws the same
message instead of deadlocking. Under `mpirun`, set `OMP_NUM_THREADS=1`.

## 5. Execution backends

Host is the default everywhere. CUDA is opt-in via an `ALOUETTE_WITH_GPU=ON`
build (`build-gpu`) and explicit selection (`--execution cuda`,
`device="cuda"`). Qualified on one Quadro GV100: periodic stabilized/ABM
families and Python surface (G8–G10) plus the mixed-boundary `JointTest6` path
and Example 18 (G12); see `docs/evidence/gpu_2026-11-18/G*.md`. Multi-rank CUDA
on one device is a correctness mode (`--cuda-share-device` /
`--cuda-allow-shared`), not a scaling result. MGIS laws explicitly reject CUDA
execution. No multi-GPU claim is made.

## 6. How correctness is established

Checks are the contract: ctest entries per gate, independent dense oracles for
tiny systems, finite-difference Jacobian sweeps, analytic transform modes,
real-VTK-reader output checks, transactional restart/refusal checks, and gold
samples that print computed versus reference. A check that only prints PASS is
not enough. The recurring rules: compare kernels against independent
references, derive references from the same bookkeeping as the measurement, and
never turn an untested surface into `passed`.
