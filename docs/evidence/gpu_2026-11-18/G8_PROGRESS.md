# G8 progress — periodic CUDA model families

Constant- and variable-mobility grand potential and `ThermalPhaseField` have
CUDA implementations. G8 remains open: see the remaining gates below.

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

## Not established

The equilibrium leg checks local equilibrium recovery and stationary
composition transport; it is not an interface-profile validation. The
reference-split leg checks cancellation in the spatial operator, not a
finite-dt convergence study.

FissionGas and periodic PoreMigration remain unported and refuse CUDA
construction (`gpu.distributed_failures_*` pins a coordinated refusal).
