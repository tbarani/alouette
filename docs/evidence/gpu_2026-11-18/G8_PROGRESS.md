# G8 exit record — periodic CUDA model families

Constant- and variable-mobility grand potential, `ThermalPhaseField`,
`FissionGas` and rho-primary `PoreMigration` have validated, opt-in CUDA
companions for periodic stabilized stepping. G8 is closed within the
configuration and evidence bounds below; this is not M7 closure.

## What changed

- `CudaThermodynamics` gained an optional device `symbols(a,k2,L,P)` hook and an
  optional device `derived` hook. Existing CH/AC companions keep the old symbol
  convention; grand-potential companions emit `L_phi=-L*kappa*k^2, P_phi=1` and
  `L_c=-Dref*k^2, P_c=-k^2`.
- `tools/codegen_free_energy.py` emits real CUDA companions for every
  constant-mobility grand-potential declaration (`gp_fixture*`, `gp_mms`,
  `kks_two_phase`): pointwise density with the pointwise `chi(phi)` inversion,
   Helmholtz bulk, recovered `mu`, and MMS sources. `gp_varmob` uses the
   derivative and flux hooks described below.
- CLI `phase_field_run --execution cuda` now registers derived `mu` in frames for
  grand-potential models; the derived array is recomputed per frame from the same
  staged state.

## Evidence (build-gpu, 2026-11-19)

- `gpu.thermodynamics_2d/3d`: PASS. GP case compares device density, Helmholtz
  bulk, symbols, and recovered `mu` against the CPU kernel and the independent
  `chemical_potential(phi,c)` callable on non-uniform states with unequal
  `chi_a=0.8`, `chi_b=1.2`.
- `gpu.step_assembly_2d/3d`: PASS with a `gp_fixture` single-step Host-vs-CUDA
  case added.
- `gpu.gp_cli_io_{2d,3d}_{r2c,c2c}`: **4/4 PASS**. Real VTK frames carry
  `u0,u1,mu`; frame `mu` matches `(c-c_eq(phi))/chi(phi)` to `<1e-12`; HDF5
  checkpoints restart bit-exactly on Host and CUDA.
- CLI refusal and distributed model-preflight checks passed in the targeted
  regressions; `gp_varmob` is no longer an unsupported model.
- `codegen.baseline_identical`: PASS after re-recording the baseline for the
  intended additive CUDA companion emission (CPU `free_energy_*` hashes are in the
  same baseline and unchanged in content; the recorded set now includes the new
  non-null GP companions).
- `docs.doxygen_clean`: PASS.

### Item 2 — variable mobility (`gp_varmob`)

- Device `CudaStep` metadata now carries signed `kx,ky,kz`; `laplacian_symbol`,
  `derivative_symbol` and `multiply_ik_inplace` implement the spectral
  operators, and the solver allocates resident gradient/Laplacian/flux buffers.
- **Bug found and fixed while closing this item:** the first device `flux` and
  `density3` kernels captured `std::vector` objects, which cannot cross into a
  device lambda; the gradient array read as zeros, so the flux was identically
  zero and `Nhat` was off by ~4%. The captures are now fixed-size
  `Kokkos::Array`s (pinned by the flux comparison below).
- `gpu.step_assembly_2d/3d` now also compares every gradient slab and every
  flux slab against Host, and bounds the global k = 0 coefficient of the
  complete composition `Nhat` to roundoff. This includes the FFT of the
  reference density and is not a check of exact zero for the divergence
  alone. Measured: `nhat=7.55e-15` (2D),
  `1.32e-13` (3D); `flux=1.34e-17`/`1.47e-17`; `grad=2.78e-16`/`5.00e-16`;
  `zero_mode=0`/`3.33e-16`.
- `gpu.gp_cli_io_{2d,3d}_{r2c,c2c}` now run `gp_fixture` AND `gp_varmob`:
  **4/4 PASS**, Host-vs-CUDA six-step trajectory `<= 2.36e-16`, bit-exact
  Host/CUDA restarts, and every frame's `mu` within `2.8e-17` of the
  constitutive inversion.
- `gpu.step_assembly_2d/3d` independently checks the composition operator on
  resolved periodic modes: uniform coexistence `mu=0.1` on a nonuniform phase
  state, the same non-equilibrium state at two constant reference diffusivities
  (`0.0625` and `0.5`), and variable mobility against the analytic
  `M lap(mu) + grad(M) . grad(mu)`. Every assembled spectral coefficient agrees
  with the independently sampled reference to `1.00e-15` in 2D and `4.38e-16`
  in 3D, with both FFTs.

### Item 3 — periodic ThermalPhaseField

- The hand-written companion owns immutable runtime parameters and passes
  typed values into CUDA kernels. Its fixed-T force, `-A lap H` reference
  density, and `alpha(phi) grad T` flux run on resident fields in 2D and 3D.
  As on Host, the bulk diagnostic is the barrier density, not the complete
  thermodynamic free energy.
- `gpu.step_assembly_2d/3d`: both FFT kinds compare symbols, complete
  gradients/densities/fluxes and complete short trajectories against Host.
  Device `T` and `alpha` agree within `1.51e-15` scaled; six-step relative
  enthalpy drift is at most `4.06e-16`. The independent linearized discrete
  trajectory is within `3.58e-13` absolute over 20 steps; the fixture uses
  nonzero latent heat and unequal conductivity. The device stages and
  diagnostics do not transfer field buffers.
- `gpu.thermal_distributed_2d/3d`: 2D at np=2 and 3D at np=4 (one z plane
  per rank), both FFT kinds and both transport selections, on one GV100.
  Eight-step complete fields agree with serial Host within `1.71e-15`
  scaled. Staged CUDA-to-Host HDF5 readback is bit-exact. The real parallel
  VTK reader checks that both frames carry the current `T` and `alpha` and
  that the assembled final `phi` and `H` match the HDF5 arrays exactly.
  Derived frame arrays are computed from staged Host fields; residency is
  checked separately via the device derived hooks.
- `gpu.distributed_failures_np2` checks a rank-local parameter mismatch:
  all ranks refuse before creating the FFT plan. Open MPI emitted a
  `cuMemHostRegister` warning in aware-mode tests; correctness passed,
  which is not evidence of registered-buffer transport or speedup.
- The targeted GPU-tree regression passed 16 runtime/codegen checks and
  the warning-clean Doxygen check (rerun after documenting the internal
  launchers). The CPU-only tree passed `thermal.phase_field`,
  `m3.grand_potential_equilibrium`, `m3.varmob` and the codegen baseline.
  Only the CUDA registry and the `gp_varmob` companion hashes changed
  (value-owned dispatch and unused flux temporary cleanup, respectively).

### FissionGas — assembly, status and staged I/O

- `gpu.thermodynamics_2d/3d` exercise the generated species and interpolation
  device kernels, including factory values, nonuniform inputs, overwrite
  and failing-cell statuses. `gpu.step_assembly_2d/3d` check the coupled
  three-phase state, including separate production-off and production-on
  trajectories and all seven resident derived fields, for both FFT kinds.
- `gpu.distributed_failures_np2/np4` trigger a zero switching denominator
  on only the last rank during the CUDA bulk evaluation; all ranks report
  that rank before continuing into the FFT. Host-only manufactured source
  callbacks are refused at CUDA construction.
- `gpu.fission_io_2d/3d` pass for both FFT types. The real VTK reader
  verified the five evolved and seven fresh derived arrays and exact final
  frame agreement with HDF5. Derived device output matches the same-state
  Host callable within `3.20e-16` scaled. The staged file restores Host and
  CUDA fields and clock bit-exactly; CUDA continuation is bit-exact.

### FissionGas and PoreMigration — independent discrete operator checks

`gpu.step_assembly_2d/3d` checks a resolved cosine in a uniform phase for
both FFTs. It compares **all** stored explicit spectral coefficients to the
known spectrum and every cell after each of five steps to the exact
discrete amplification `(1 + dt (Dref - D) k²)/(1 + dt Dref k²)`. The
reference diffusivities differ from the physical values to exercise the
split. The mode is along `y` in 2D and `z` in 3D. For frozen pure-vapour
PoreMigration `D = xi D_v`; the transient heat leg uses `D = xi k_g/c_g`.
For each FissionGas species at uniform phase `Va chi d(mu)/dc = 1`, so
`D` is the specified species diffusivity. Phase mobility is zero in these
isolated limits; separate coupled fixtures have live phase dynamics and
nonuniform multi-field states.

| Maximum scaled error (spectrum or trajectory) | 2D | 3D |
| --- | ---: | ---: |
| PoreMigration concentration | `3.49e-15` | `1.47e-14` |
| PoreMigration temperature | `1.99e-14` | `9.83e-15` |
| FissionGas gas inventory | `1.67e-16` | `5.59e-16` |
| FissionGas vacancy inventory | `1.04e-15` | `1.15e-15` |

### PoreMigration — coupled CUDA configurations

The rebuilt `gpu.step_assembly_2d` passes affine density, flux, spectral
assembly, derived-field and short-trajectory comparisons for both FFT
kinds. Frozen and free transient cases also pass in 3D with nonzero z
gradients and concentration flux. These cases exercise both dealiasing
settings, the clamp with out-of-well phase values, then use a separate stable
state for five steps of complete-field comparisons. The test checks the
closed-form `Theta` against the staged device array. `gpu.step_assembly_3d`
passes the serial affine refusal, and
`gpu.distributed_failures_np2/np4` pass the one-rank missing-layout and
wrong-extent refusals and the global-3D refusal with exactly one local z
plane per rank. The extent and 3D refusal legs exercise both FFT kinds.

`gpu.pore_distributed_2d_np2`, `gpu.pore_distributed_2d_np4` and
`gpu.pore_distributed_3d_np4` pass on one GV100. The 2D runs use uneven
y slabs and a nonzero physical origin. All supported modes and both FFT
kinds and transport selections compare complete fields after eight steps
against a serial Host solver (not the distributed Host partition used for
layout). Worst across both transports: frozen `1.33e-15` (2D) /
`2.28e-15` (3D), free transient `2.17e-15` / `1.78e-15`, affine
`1.33e-15` (2D). Resident `Theta` is within `2.23e-16` of the global-row
formula. Field transfer counters show no field staging by the stepping or
derived hooks; they do not count the FFT backend's transport.

The staged runs also pass the real parallel VTK reader: the file's own
evolved arrays reproduce `psi`, `mu`, `rho_eq`, `chi`, `M_psi` and (affine
only) `Theta` at both snapshots to `2e-13` absolute or better. This oracle
uses closed forms, not the model's Host callback that produces the frame.
The final `phi`, periodic `T` and `rho` match the HDF5 datasets byte for
byte. The checkpoints restore all fields and the clock bit-exactly to Host
and CUDA on the same partition, and a CUDA restart step matches its
uninterrupted CUDA continuation bit-exactly.

### Frozen PoreMigration — Host overflow recheck

The original Host overshoot fixture was rerun with and without **only** the
frozen-density result guard, using the same GPU-capable build's Host executor
and matching parameters, fields and numerics. This is a 16×12 periodic r2c
case with `dt=0.017`, initial `t=0.61`, `S=0`, mobility `1`, and dealiasing
off. On `[0, 2π)²`, the inputs are
`phi=0.5+0.62 cos(x)+0.38 sin(y)`, `T=0.8+0.12 cos(y)+0.05 sin(x)` and
`rho=rho_eq(phi,T)*(1+0.05 cos(2x) sin(y))`.

| Completed step | `max(abs(phi))` without guard | Finite `rho` | NaN `rho` |
| ---: | ---: | ---: | ---: |
| 1 | 11.6731 | 192 | 0 |
| 2 | 2.63221e7 | 192 | 0 |
| 3 | 5.59517e43 | 192 | 0 |
| 4 | 7.14518e246 | 0 | 192 |

No `rho` infinities were observed in those outputs. All `phi` and `T` cells
were still finite after step 4. The unguarded path refused step 5, after
committing the non-finite state; the guarded path matched the reported
finite diagnostics through step 3 and refused step 4. The earlier
`std::max` probe could not count NaNs. This rerun establishes runaway and
guard timing **for this fixture**, not a signed recurrence, a general
stability limit, or the impossibility of stabilizing the trajectory.

The permanent `pore_migration.nonfinite_result_refusal` gate uses a separate
uniform finite input: the phase rate and concentration source coefficient
are finite, but their product overflows. The guarded step refuses without
changing any evolved field bytes or advancing time. Relinking the same
test with only the result guard removed fails all three assertions
(refusal, field bytes, and clock).

## Exit regression

- GPU-enabled tree: **24/24** in the selected G8 regression (including the
  G7 fixture prerequisite). It covers both thermodynamics and assembly
  dimensions, MPI refusals at two and four ranks, GP CLI I/O (4 entries),
  FissionGas I/O (2), ThermalPhaseField distributed I/O (2), PoreMigration
  distributed I/O (3), both codegen baselines and four Host pore checks.
- GPU-option-OFF tree: **11/11** in the selected Host regression: the two
  codegen baselines, constant/variable-mobility GP, `thermal.phase_field`,
  FissionGas gates and 3D, and the same four Host pore checks. This was the
  build option check with the CUDA-capable dependency environment, not a
  test of GPU-independent deployment.
- `./scripts/check_docs.sh`: warning-clean with Doxygen 1.9.1.

## Not established

The equilibrium leg checks local equilibrium recovery and stationary
composition transport; it is not an interface-profile validation. The
reference-split leg checks cancellation in the spatial operator, not a
finite-dt convergence study.

The periodic affine mode is 2D-only. Potential-primary and mixed-boundary
CUDA were outside G8; the separate mixed-boundary solver later gained
[CUDA JointTest6](G12_PROGRESS.md). These nondimensional checks do not establish a
production SI migration rate. Shared-device correctness does not establish
separate-GPU, inter-node, GPUDirect or scaling behavior.
