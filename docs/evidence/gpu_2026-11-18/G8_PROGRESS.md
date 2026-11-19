# G8 progress — grand-potential constant mobility on CUDA

G8 items 1 (grand potential, constant mobility) and 2 (generated variable
mobility) are implemented and checked. The remaining families (ThermalPhaseField,
FissionGas, periodic PoreMigration) are still open and still refuse CUDA
execution.

## What changed

- `CudaThermodynamics` gained an optional device `symbols(a,k2,L,P)` hook and an
  optional device `derived` hook. Existing CH/AC companions keep the old symbol
  convention; grand-potential companions emit `L_phi=-L*kappa*k^2, P_phi=1` and
  `L_c=-Dref*k^2, P_c=-k^2`.
- `tools/codegen_free_energy.py` emits real CUDA companions for every
  constant-mobility grand-potential declaration (`gp_fixture*`, `gp_mms`,
  `kks_two_phase`): pointwise density with the pointwise `chi(phi)` inversion,
  Helmholtz bulk, recovered `mu`, and MMS sources. `gp_varmob` still emits the
  unsupported stub because it needs device gradients/flux.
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
- `gpu.distributed_failures_np2` and `gpu.cli_refusals`: PASS with `gp_varmob`
  as the coordinated unsupported-model refusal.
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
  flux slab against Host, and asserts the global k = 0 coefficient of a
  flux field's `Nhat` is exactly zero. Measured: `nhat=7.55e-15` (2D),
  `1.32e-13` (3D); `flux=1.34e-17`/`1.47e-17`; `grad=2.78e-16`/`5.00e-16`;
  `zero_mode=0`/`3.33e-16`.
- `gpu.gp_cli_io_{2d,3d}_{r2c,c2c}` now run `gp_fixture` AND `gp_varmob`:
  **4/4 PASS**, Host-vs-CUDA six-step trajectory `<= 2.36e-16`, bit-exact
  Host/CUDA restarts, and every frame's `mu` within `2.8e-17` of the
  constitutive inversion.

## Not established

ThermalPhaseField, FissionGas and periodic PoreMigration remain unported and
refuse CUDA construction (`gpu.distributed_failures_*` pins the coordinated
refusal of a hand-written model).
