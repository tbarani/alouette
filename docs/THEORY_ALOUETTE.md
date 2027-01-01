# Alouette theory manual

This chapter explains what the solvers approximate, how to interpret their
outputs, and which checks support those interpretations. Use the
[user manual](USER_MANUAL.md) to run them and the [documentation index](README.md)
for derivations and historical evidence.

## 1. Choose the mathematical problem before the solver

| Problem | Unknowns | Spatial discretization | What to measure |
|---|---|---|---|
| Periodic microstructure evolution | A model-specific vector of phase, composition, or thermal variables | Fourier pseudospectral on a uniform box | Mass where conserved; energy only for the applicable closed gradient flow; model-specific observables |
| Periodic homogenization | A zero-mean fluctuation about an imposed macroscopic load | FFT-accelerated discrete cell problem on a voxel grid | Mean response and load-by-load convergence |
| Mixed-boundary conduction | Cell temperature | Conservative finite volumes on a 2D rectangle | True linear residual and outward heat balance |

The FFTs have different roles. In periodic phase field they differentiate the
solution. In homogenization they apply a discrete reference Green operator.
In mixed-boundary heat they invert a **constant-coefficient preconditioner**;
the variable-coefficient operator itself is a face-flux stencil. Selecting
another transform does not turn a periodic model into a boundary solver.

## 2. Periodic spatial discretization

### Grid, normalization, and differentiation

Along an axis of length `L`, the periodic samples are `x_j=j L/N` for
`j=0,…,N−1`. The endpoint at `L` is not an extra sample. A periodic 2D problem
is stored with `Nz=1`; there is no derivative in that direction.

For the forward transform `û_k = Σ_j u_j exp(−2πijk/N)`, the inverse carries
`1/N` (in 3D, the inverse uses the product of the three lengths in **samples**).
The signed integer mode `m` corresponds to a physical wavenumber `2πm/L`.
For example, if `u(x)=cos(2πmx/L)`, then `∇²u=−(2πm/L)²u`. A spectral
Laplacian thus multiplies by `−|k|²`; a fourth-order diffusion operator
multiplies by `−|k|⁴` times its physical coefficient. For an odd derivative on an
even grid, the Nyquist mode needs the real-sample convention; a naive complex
multiplier can violate Hermitian symmetry.

The default `r2c` stores only `Nx/2+1` x modes (integer division). `c2c` stores
the whole complex box. Both represent the same sampled real fields. In a
Parseval sum for `r2c`, weight the x zero column and, for even `Nx`, the x
Nyquist column by one. Weight the others by two to account for their omitted
partners. For example, the squared gradient integral is
`(ΔV/Ntotal) Σ_k w_k |k|² |û_k|²`. This computes the periodic discrete
functional, not the energy of an arbitrary continuum field between samples.
A nonperiodic initial profile can have a jump across the periodic seam.

On MPI ranks, the storage box is local but every wavenumber and coordinate is
computed from its **global** index. The transform reshapes pencils to complete
whole lines along each axis; the phase-field stencil does not exchange
finite-volume halos. See [Fourier theory](THEORY_FFT.md) and
[rank limits](HEFFTE_LIMITATION.md).

### Nonlinear products and fluxes

Products formed on the collocation grid create modes above its resolution.
Those modes can fold back into the retained band. The legacy two-thirds
truncation/filtering limits this effect; it is **not an alias-free evaluation
of cubic products**. For cubic products of band-limited inputs, `half_band`
avoids aliases in the retained band by requiring `4|m| < N` on each axis.
`padded` instead evaluates products on a doubled grid, retaining more base
modes at higher memory cost. Neither guarantees exact evaluation of arbitrary
non-polynomial laws. Compare [filter policies](THEORY_FFT.md#5-dealiasing)
and repeat sensitive results at finer resolution; a small spectral tail
cannot rule out aliases already folded into low modes.

For constant mobility, applying `−|k|²` to the transform of `M μ` implements
`∇·(M∇μ)`. For spatially variable mobility,
`∇²(Mμ) ≠ ∇·(M∇μ)`. The conservative route forms `J = M∇μ` pointwise and
then transforms the flux and takes its divergence. A spectral divergence
has zero mean regardless of aliasing in the flux. This says nothing about
conservation if the equation also has production or other density sources.

## 3. Periodic model equations

### Closed gradient flows

For local bulk density `f(u)` and gradient coefficients `κ_a`, write

```text
F[u] = ∫ [ f(u) + Σ_a (κ_a/2) |∇u_a|² ] dV .
μ_a  = δF/δu_a = ∂f/∂u_a − κ_a ∇²u_a .
```

- **Cahn–Hilliard:** `∂_t c = ∇·(M∇μ)`. The periodic boundary eliminates the
  net flux and, for `M ≥ 0`, the continuous energy rate is
  `−∫ M |∇μ|² dV`. Constant `M` gives the implicit spectral contribution
  `−Mκ|k|⁴`. The mean composition should be conserved in a source-free run.
- **Allen–Cahn:** `∂_t φ_a = −M_a μ_a`. The continuous energy rate is
  `−Σ_a ∫ M_a μ_a² dV`; there is no independent conservation law for each
  order parameter. The implicit contribution is `−M_aκ_a|k|²`.

The JSON input specifies `f`, field types, and coefficients. SymPy emits the
local derivatives at build time; the solver supplies the gradients. The two
energy laws above do **not** prove that any time step is monotone.

### Composable multi-group equations

The C++ `EquationSystem` interface expresses each evolved target in normalized
form `C_a ∂_t u_a = Σ RHS_a`, dividing every linear and nonlinear contribution
by the positive constant `C_a` once during resolution. Compatible real-space
contributions that share the exact same spectral multiplier are grouped before
transforming:

```text
N̂_a(k) = Σ_g M_{a,g}(k) · R( FT_eval[ n_{a,g}(u_eval) ] )(k) .
```

For the default two-thirds rule and the strict half-band rule, `u_eval`
is the filtered state on the base grid and `R` applies the same mask to
the product. With `none`, neither step filters. With `padded`, `u_eval`
is interpolated onto the doubled grid without even-grid Nyquist planes;
`R` restricts the result to the corresponding base modes and rescales
the transform for the change in grid size.

- **Closed Allen–Cahn recipe:** `L_φ κ Δφ − L_φ ∂f/∂φ` lowers to diagonal
  implicit `−(L_φ κ / C)|k|²` plus one identity group (`M = 1`).
- **Constant-mobility Cahn–Hilliard recipe:** `−M κ Δ²c + M Δ(∂f/∂c)` lowers
  to diagonal implicit `−(M κ / C)|k|⁴` plus one scaled-Laplacian group
  (`M = −(M_mob / C)|k|²`).
- **Driven Cahn–Hilliard:** appending a local reaction/production term
  `+r(c, T)` adds a separate identity group (`M = 1`) rather than placing `r`
  inside the `−M |k|²` multiplier. In one SSI update, `r` shifts the mean composition
  according to `Δ⟨c⟩ = h ⟨r_filtered⟩ / (1 + h S)` instead of being annulled at
  `k = 0`. Compatible reactions sharing the same multiplier share a single
  forward FFT.

Verified bulk-energy laws (`DoubleWell`, `MultiPhaseBarrier`, and the symmetric
double-well specialization `MultiPhaseBarrier(scale, 1, 0)`) are declared once
per system so fields sharing one potential never double-count bulk energy.
Systems with declared bulk laws default to `EnergyPolicy::Dissipation` when
closed and `EnergyPolicy::Diagnostic` when any local reaction/source is present;
dissipation tests are never asserted on driven systems.

### Grand potential and local equilibrium

Each phase has its own free energy and composition, but local equilibrium
shares `μ = ∂f_i/∂c_i`. The Legendre transform is
`ω_i(μ)=f_i(c_i)−μc_i`, with `c_i=−∂ω_i/∂μ`. For parabolas at constant
per-phase susceptibility, `c_i=c_i,eq+χ_i μ` for the zero-reference-potential
convention. The weighted mixture gives `c=c_eq(φ)+χ(φ) μ`. The solver evolves
`c` and inverts this *pointwise*; unequal `χ_i` do not require a separate
spatial solver. `mu` is a derived field. The grand potential is not the
closed-system monotonicity check: use the model's declared functional.

For constant `M`, `L_c=−D_ref |k|²` and `N_c=−|k|² FT(Mμ−D_ref c)`
sum to the desired diffusion independently of `D_ref`. Changing `D_ref`
can change time-discretization error even though the unsplit spatial
equation is unchanged. Variable `M` instead requires the flux hook described
above. See [phase-field theory](THEORY_PHASE_FIELD.md).

### Coupled models

- **`ThermalPhaseField`:** evolve phase at fixed-temperature
  `∂f/∂φ|_T` and transport the conserved enthalpy
  `H=c_pT−S_L h(φ)` with `∂_tH=∇·(α(φ)∇T)`.
  Here `h=φ²(3−2φ)` and `T=(H+S_L h)/c_p`. For positive `S_L`,
  increasing solid fraction at fixed enthalpy raises temperature. This sign
  matters dynamically. Neither the thermal evolution nor fixed-temperature
  relaxation implies that the reported phase-field energy is a Lyapunov
  functional for the combined system. See [phase-field theory](THEORY_PHASE_FIELD.md).
- **`FissionGas`:** let `h=η_b²/Σ_i η_i²` be the bubble weight (`Σ_i η_i²`
  must be positive), `B` the multi-order-parameter barrier, and `ω_b,ω_m`
  the species-summed bubble and matrix grand potentials. The phase force
  gives `∂_tη_i = L[κ∇²η_i − ∂_iB − ∂_ih (ω_b−ω_m)]` with one shared `κ`.
  For gas and vacancies `s`, let `c_s, μ_s, χ_s` be inventory, potential,
  and susceptibility. Transport is
  `∂_tc_s = ∇·(V_a D_s χ_s ∇μ_s) + V_a s_s0 (1−h)`.
  `V_a` is the atomic volume and `s_s0` the production coefficient.
  Compare the inventory change to the integrated source, not to zero.
  A separate generator supplies the parabolas and interpolation derivatives;
  see the [fission-gas example](../examples/15_fission_gas/README.md).

## 4. Time integration and error control

The default periodic scheme splits each mode into `L û + N̂(u)` and treats
only `L` and the stabilizing increment implicitly:

```text
û_new = [(1 + dt S) û_old + dt N̂(u_old)] / [1 + dt (S − L)] .
```

For `L = −λ`, pure linear amplification is
`1 − dt λ/[1 + dt (S+λ)]`. Thus increasing `S` weakens linear damping, even
though it restrains nonlinear increments. This is not a proof of
unconditional nonlinear stability. The optional Adams–Bashforth–Moulton
scheme uses multistep explicit-source history but backward Euler for the
linear part; the checked scheme is first order. A change to the effective
inner timestep resets that history; direct solver checkpoints and assembled
`FieldState` v2 checkpoints (`alouette_field_state` `format_version = 2`)
persist and restore exact ABM history for matching inner timesteps. A direct
restart with changed `dt` or substeps requires explicit permission both to
change the timestep and to reset history. Non-assembled models use direct
checkpoints, not `FieldState`.

The optional **variable-step stabilized IMEX-BDF2** scheme (`ImexBdf2`)
achieves global second-order accuracy for both constant and variable timesteps
and any stabilization `S >= 0`, starting with L-stable ARS(2,2,2) and
continuing with single-stage variable-step BDF2 using a second-order
stabilization difference. Each update evaluates a zero-extra-FFT embedded
first-order SSI error estimate via spectral Parseval sums to drive the
collective PI controller (`AdaptiveTimeController` and `AdaptiveCoupling`).
Direct checkpoints (`Checkpoint` v5) and assembled `FieldState` v2 checkpoints
save the two real-space history slots (`u_prev`, `N_prev`) and previous
inner step size. For direct restarts, `allow_timestep_change=true` permits
changing `dt` without discarding IMEX-BDF2 history. If the next step ratio
exceeds `maxStepRatio`, the solver uses ARS(2,2,2) again. Changing the
dealiasing policy during a run discards history for both multistep schemes:
the stored explicit terms were evaluated with the old policy.

An outer step of size `dt` with `n` substeps uses an inner step `dt/n`.
Compare discretizations at the **same physical final time**, not the same
step count. First vary the time step at fixed geometry and mesh, then vary
the grid at fixed physical interface width and a sufficiently small time
step. A Krylov or Newton tolerance tests an algebraic equation at a given
resolution; tighter tolerances alone do not refine a trajectory.

## 5. Mixed-boundary heat conduction

On `BoundaryGrid`, `x_i=x_0+(i+½)h_x` and `y_j=y_0+(j+½)h_y`.
Temperatures are sampled at centres; prescribed data live at faces.
`BoundaryConduction` solves `−∇·(k∇T)=S` with one insulated axis and one
Dirichlet axis. Conductivities must be positive. An ungauged all-insulated
box is singular and not supported; this API also does not solve
both-Dirichlet-axis or arbitrary face-type problems.

For an interior face the resistance per unit face measure is
`(h/2)/k_c+(h/2)/k_n`. Dividing the resulting flux by cell measure yields a
stencil term `k_face(T_c−T_n)/h²` with `k_face=2 k_c k_n/(k_c+k_n)`.
A Dirichlet face is only `h/2` away, giving `2 k_c(T_c−T_face)/h²`.
An insulated face contributes zero. Interior face contributions cancel when
summing over cells, including between ranks. With flux positive outward,
`∑_faces q_out A = ∑_cells S ΔV` is the discrete heat balance, up to the
linear solve residual. In this 2D formulation integrated heat is per unit
out-of-plane depth (`W/m`). No mean source is subtracted.

The homogeneous operator `A` is positive definite for these boundaries.
With a cell-centred linear lift `ℓ` matching the reservoirs, PCG solves
`Aθ=S+b_bc−Aℓ` and recovers `T=ℓ+θ`. Constant conductivity and zero source
make the lift exact; variable conductivity requires keeping `b_bc−Aℓ`.
The preconditioner uses frozen `k_ref=(k_min+k_max)/2` over the global grid.
For axis size `N`, the unit operator's modes are cosine (insulated) and
sine (Dirichlet), with eigenvalues
`4 sin²(π m/(2N))/h²` for `m=0,…,N−1` and `m=1,…,N`, respectively.
The inverse divides by `k_ref` times the sum of the two axis eigenvalues.
These are finite-volume eigenvalues, not squared continuum Fourier
wavenumbers. Host uses vendored PocketFFT by default (FFTW only under
`ALOUETTE_ALLOW_FFTW=ON`); CUDA uses cuFFT even/odd extensions. MPI
transposes physical row slabs to coefficient column slabs and back;
finite-volume face exchanges do **not** wrap at the physical ends.

For transient 2D evolution (`BoundaryEvolutionProblem` /
`FVEvolution2D<Exec>`), backward Euler solves
`(c/dt) u^{n+1} - ∇·(D ∇u^{n+1}) = (c/dt) u^n + R` across all four
matching-axis face combinations (`Insulated` or `Dirichlet` per axis,
`D ≥ 0`) on Host and resident Device (zero bulk H2D/D2H transfers on warmed
steps) using Jacobi-preconditioned PCG. Outward fluxes satisfy the discrete
conservation law
`(c/dt) ∫(u^{n+1} − u^n) dA + ∑_{f=0}^{3} Q_out(f) − ∫R dA = 0`.

A Host constant-coefficient 3D Cartesian FV prototype (`BoundaryGrid3D` /
`FVOperator3D`) extends the face convention to six faces (`zmin`/`zmax`,
`ymin`/`ymax`, `xmin`/`xmax`, eight axis-kind combinations) over non-wrapping
z-slab MPI partitions (`size ≤ nz`, supporting `local_nz == 1`). It satisfies
the 3D discrete conservation law
`mass ∫u dV + ∑_{f=0}^{5} Q_out(f) − ∫rhs dV = 0` and explicitly refuses
singular steady solves (`mass == 0` when `D == 0` or all three axes are
`Insulated`). 3D transforms, variable coefficients, CLI/Python frontends, and
Device execution are deferred.

## 6. Composable coupling and transactional rollback

`StaggeredCoupling` and `PicardCoupling` coordinate multiple `Problem`
instances over a shared `FieldState` and record a `SolveReport` containing
`converged`, `iterations`, `residual`, `tolerance`, and `failing_problem`
(exposed via `CouplingBase::lastReport()` on both accepted and rejected
attempts). Reductions guard against `NaN`/`Inf` residuals and field norms, and
rank-local exceptions propagate collectively before rollback. Each coupled step
is transactional via `beginTrial()`, `update()`, and `revert()`: on failure or
non-convergence, accepted fields, multistep history, homogenization tensor
state, and `Problem::lastReport()` are restored before returning control.

## 7. Periodic homogenization and property mapping

In the thermal cell problem, impose a mean gradient `E` and compute a
zero-mean periodic correction `∇θ`, so
`∇·[k(x)(E+∇θ)]=0`. With the solver's positive-gradient convention, the
column of effective conductivity for `E=e_j` is `⟨k(E+∇θ)⟩`. Physical heat
flux is the negative of that quantity. For an aligned laminate the
parallel response is the arithmetic mean and the through-layer response is
the harmonic mean. The harmonic face rule represents two half-voxel
resistances in series and preserves this discrete benchmark.

The mechanics analog imposes mean strain `E`, enforces
`∇·σ=0`, and averages the resulting stress. With a linear law the mean stress
is a column of `C*` for each unit loading; for a history-dependent law it
is a response to the prescribed loading path, not automatically a constant
elastic tensor. Check the component convention before interpreting shear.

The FFT applies a reference Green operator to a discrete residual. The
constant mode carries the applied mean load; reference choices affect
convergence. The thermal discrete operator uses the finite-difference
network; mechanics uses the Willot HEX1 construction. The classical
continuum symbols are not interchangeable diagnostics for these discrete
systems. Anderson acceleration uses global reductions. The
[homogenization chapter](THEORY_HOMOGENIZATION.md) describes each operator,
load sweep and reference test.

The effective-properties pipeline is **one-way**: evolve phase, construct
voxel properties, then solve the cell problem at each chosen snapshot. At
an interface the phase fraction can be inferred by the lever rule on the
coexistence interval `(c1,c2)`; it is not automatically the raw field clipped
to `[0,1]`. The laminate approximation uses that fraction and a spectral
normal to model subvoxel layering. It changes the material assignment, not
the equilibrium solver or the phase trajectory.

## 8. What execution and verification can change

MPI partitions and CUDA execution are computational choices, not physical
parameters. Reductions, transform implementations and tolerance crossings
can shift floating-point rounding, so distinguish bit-identical checkpoints
from trajectories that agree within tolerance. A small-grid dense oracle
tests assembly; a refinement study tests discretization; a matching
reference experiment or calculation tests physics. None is a substitute for
the others. For example:

| Evidence | What it answers | What it does not answer |
|---|---|---|
| `fft.spectralDerivative`, `fft.roundtrip` | Signed modes, normalization, and a sampled derivative | Accuracy of a nonlinear interface trajectory |
| `m3.reference_split`, `m3.varmob` | Cancellation of the reference split; transport at variable mobility and conservation | Whether an arbitrary mobility law or grid is physically appropriate |
| `m4.laminate_2d`, `m4.anisotropic_monitor` | Discrete series/parallel response and a physically consistent stopping monitor | Accuracy of any unresolved voxel geometry |
| `bc.*` and `wave3.generic_boundary_fv` | Mixed-boundary FV operator assembly, harmonic face fluxes, heat balance, and MPI parity on checked fixtures | Mesh-converged transient physics outside the checked 2D Cartesian rectangle |

Practical next steps: [build and run](USER_MANUAL.md), follow the
[examples](../examples/README.md), or consult the
[implementation guide](IMPLEMENTATION.md) for extension points.

## References and benchmarks

- S. G. Kim, W. T. Kim and T. Suzuki, *Phase-field model for binary alloys*,
  Phys. Rev. E **60**, 7186 (1999).
- M. Plapp, *Unified derivation of phase-field models for alloy
  solidification from a grand-potential functional*, Phys. Rev. E **84**,
  031601 (2011).
- L. K. Aagesen et al., *Grand-potential-based phase-field model for multiple
  phases, grains, and chemical components*, Phys. Rev. E **98**, 023309 (2018).
- Aagesen, Schwen and Tonks, *Phase-field modeling of fission gas bubble
  growth on grain boundaries and triple junctions in UO₂ nuclear fuel*,
  Comput. Mater. Sci. **161**, 35 (2019).
- Zhang, Warren and Voorhees, *Nonequilibrium thermodynamic foundation of
  the grand-potential phase field model*, Phys. Rev. E **111**, L022104 (2025).
- [Cross-code benchmarks](../benchmarks/README.md): PFHub/CHiMaD and Marlin
  (formerly Swift). Marlin supplies reference cases and the ABM scheme, not
  a runtime dependency.
