# G10 exit record — Python CUDA surface

G10 is closed for the periodic CUDA `Solver`/`OutputSeries` Python surface.
Host remains the default. New module functions are `cuda_available()`,
`cuda_capabilities()` and `configure_cuda(allow_shared=...)` (the latter before
`alouette.init()` so Kokkos adopts the selected device). `Solver` gains trailing
`device="host"|"cuda"` and `transport="staged"|"aware"` arguments and an
`execution()` query.

CUDA semantics: `field(a)` refuses a live device view and names `snapshot(a)`;
`snapshot(a)` returns an owned C-contiguous `(Nz,Ny,Nx)` float64 array;
`set_field`, `set_field_local` and `gather` stage through Host buffers while
keeping the byte-exact transfer contract and coordinated one-rank refusals;
`Model.derived_field` stages CUDA state before the Host callback; `OutputSeries`
uses the solver's own communicator and the C++ series' staged CUDA frame path.
Strict `finalize()` still refuses while a CUDA solver is alive.

## Evidence (build-gpu, 2026-11-19)

- `gpu.python_cuda_binding` (serial), `gpu.python_cuda_binding_np2` (shared
  GV100) and `gpu.python_cuda_subcomm_np4` (two 2-rank `Comm.Split`
  subcommunicators on the shared GV100): **3/3 PASS**. The binding tests cover
  r2c and c2c, Host zero-copy write-through, CUDA live-view refusal, snapshot
  ownership, byte-exact `set_field`/`gather` and `set_field_local` round trips,
  a one-rank bad-shape `set_field` refusal, a bad `gather` index refusal, a
  raising output provider refused during `OutputSeries.write`, an explicit
  no-CuPy-import assertion, stabilized and ABM Host/CUDA trajectories (worst
  scaled error `2.172e-16`), real-VTK-verified staged frames, checkpoint
  transfer between Host and CUDA with unchanged bytes, and a CUDA CLI
  checkpoint reloaded through Python (serial entry; np>1 skips only the
  singleton CLI subprocess, not a supported launch mode under `mpirun`).
  The subcommunicator entry passes `comm=` into Host and CUDA solvers and
  checks byte-exact gather, staged `.pvti` output, checkpoint and Host/CUDA
  trajectories per split color (worst `2.776e-16`).
- Host regression, GPU option OFF: `m8.binding_contract`,
  `m8.serial_equivalence`, `m8.rank_invariance_1`, `m8.embedding_contract`,
  `m8.io_from_python_1`: **5/5 PASS**.
- GPU regression around the binding: `gpu.abm_2d`, `gpu.abm_3d`,
  `gpu.step_assembly_2d`: **3/3 PASS**. Doxygen warning-clean.

## Not established

No CuPy or device-array API is provided or required (the checks assert that
`alouette` imports no `cupy` module); CUDA fields are never exposed as live
numpy views. ThermalCell, MGIS, homogenization and the mixed-boundary pore
solver were Host-only at G10 (mixed-boundary JointTest6 is now covered by
[G12](G12_PROGRESS.md)). No multi-GPU, separate-device, inter-node or scaling
claim is made; np=2 and np=4 here are one shared device.
