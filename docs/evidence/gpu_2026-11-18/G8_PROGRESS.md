# G8 progress — grand-potential constant mobility on CUDA

G8 item 1 (grand potential, constant mobility) is implemented and checked. The
remaining G8 families (variable mobility, ThermalPhaseField, FissionGas, periodic
PoreMigration) are still open and still refuse CUDA execution.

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

## Not established

Variable mobility (`gp_varmob`), device derivative/flux machinery, and every
hand-written model family remain unported and refuse CUDA construction.
