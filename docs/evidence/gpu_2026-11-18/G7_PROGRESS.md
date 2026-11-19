# G7 exit record — distributed CUDA correctness on a shared device

G7 adds explicit rank-to-device placement, distributed heFFTe cuFFT plans built
from the **same external pencil routine** as the Host backend (`detail::pencil_boxes`
in `src/fft/PencilBoxes.h`), staged/aware transport selection, collective plan and
step guards, and CLI/output/checkpoint checks at `np=2,4`. All runs below used the
single Quadro GV100 (`GPU-0a6e28a6-5229-5072-d8f7-b69ecacebacd`) in the explicit
shared-device correctness mode (`--cuda-share-device` / `configure_cuda(..., true)`).
**No scaling, multi-GPU, inter-node, or GPUDirect claim is made.**

## Implementation

- `Runtime::configure_cuda(comm, allow_shared)` runs after MPI is up and before
  Kokkos initialization. It forms a `MPI_COMM_TYPE_SHARED` node communicator,
  maps node-local rank to a visible-device ordinal, verifies the device UUID on
  every local rank, rejects accidental duplicate assignment unless sharing is
  explicit, calls `cudaSetDevice`, and initializes Kokkos with that device id.
  Rank 0 logs ordinal/local rank/UUID; the CLI manifest records all of them per rank.
- `CudaFft` now accepts a communicator and a `CudaTransport`. The boxes come from
  the shared Host/CUDA `pencil_boxes`, so 2D uneven y slabs, 3D one-z-plane-per-rank,
  and the two-axis 3D y/z fallback have the same origins, extents, and rank ceilings
  as Host. `Staged` keeps `use_gpu_aware=false`; `Aware` sets it only after
  `MPIX_Query_cuda_support()` reports support.
- Distributed plan construction, scratch allocation, and every forward/inverse are
  wrapped in `core::collective_guard` when the solver communicator has more than one
  rank, so one rank's bad model/grid/transport/shape becomes the same exception on
  every rank before the next collective.
- `OutputSeries` stages each rank's CUDA slab through the existing reusable Host
  buffers and then runs the unchanged `.pvti` halo exchange; snapshots therefore work
  at `np>1`. Checkpoint save/restart remains Host-staged and transactional, so files
  cross rank count and execution backend.
- CLI: `--execution cuda` is no longer single-rank-only. `--cuda-transport staged|aware`
  (default staged) and `--cuda-share-device` are CUDA-only options; all ranks must pass
  identical arguments, checked collectively before Runtime init.

## Measured results (2026-11-19, build-gpu)

`ctest --test-dir build-gpu -R '^gpu\.distributed_' -V` passed **14/14**:

| Gate leg | Cases | Result |
|---|---|---|
| 2D uneven slabs | 34x18x1, np=2,4, r2c+c2c, staged+aware vs serial CUDA | worst field error `3.05311e-16`, worst energy `2.07184e-16` |
| 3D one z-plane/rank | 16x10x4, np=2,4, r2c+c2c | worst field error `3.33067e-16`, energy `0` |
| 3D two-axis split | 12x6x2, np=2,4, r2c+c2c | worst field error `2.77556e-16`, energy `0` |
| Collective refusals | unsupported model / mismatched grid / bad transport / bad shape, np=2,4 | coordinated refusal on every rank |
| Split communicators | even/odd `MPI_Comm_split`, np=2,4 | each subcommunicator matches its serial CUDA reference, field error `0` |
| CLI I/O and restart | 2D CH and 3D AC, np=4 CUDA staged+aware, np=1/2/Host crossings, r2c+c2c | 4/4 passed; see below |

Complete reassembled fields were compared, not means. The CLI verifier (system VTK/h5py)
reported for all four CLI cases: the np=4 saved state was **bit-exact** when read at
np=1, np=2, and by the CPU-only Host binary; serial-vs-np=4 field error was at most
`5.551e-16`; restarted continuations at the same final clock were at most
`4.441e-16` (CUDA) and `1.110e-15` (Host); both frames per run were real
`.pvti` mosaics accepted by `vtkXMLPImageDataReader` with complete arrays.

Targeted regressions: **23/23** CPU-only checks (CLI, checkpoint, manifest, workload,
I/O incl. `.pvti`, physics identity, M2 np invariance) and the CUDA build's
G0/G1/G2/G3/G4/G6 non-periodic entries plus `codegen.baseline_identical` and
`docs.doxygen_clean` all passed. Single-rank Compute Sanitizer memcheck remained
0 errors (G6 record); a sanitizer-wrapped `mpirun` run is not claimed because the
sanitizer itself faulted inside OpenMPI's Alltoallv, not in an alouette kernel.

## Reproduction

```bash
source envAlouette.sh build-gpu   # ALOUETTE_G6_HOST_CLI points at a CPU-only build
cmake --build build-gpu --target alouette test_cuda_distributed -j12
ctest --test-dir build-gpu -R '^gpu\.distributed_' -V
# CLI distributed run (shared-GPU correctness mode only):
.spack-env/view/bin/mpiexec -np 4 build-gpu/src/alouette phase_field_run \
  --model free_energies/spinodal_ch.json --execution cuda --cuda-share-device \
  --cuda-transport staged --steps 4 --dt 0.025 --snapshot-every 2 \
  --checkpoint state.h5 --out out_cuda_np4
```

## Not established here

Separate-GPU execution, inter-node transport, GPUDirect RDMA, multi-GPU weak/strong
scaling, and any `np` beyond the shared-device tests above.
