# G6 exit record — single-rank CUDA CLI and staged I/O

`phase_field_run --execution cuda` selects the stabilized generated CH/AC
CUDA path. Omitting the option leaves execution on Host, even in a
CUDA-capable build. CUDA help reports compiled capability without starting MPI
or Kokkos. The standalone CUDA CLI initializes MPI first but refuses a
multi-rank launch or a missing device before Kokkos and before creating
output. CPU-only builds, unknown execution values, and unsupported models
also refuse. This does not change the GPU-free deployment restriction of a
CUDA-enabled Kokkos dependency when running an ordinary Host job.

- **C++ and CLI initialization:** `Field::copy_from` explicitly uploads
  Host-built fields. The CLI accepts `grid.Nz` and `grid.Lz`; noise is
  indexed by global x/y/z, with the old 2D values preserved. The grain IC
  is a circle in 2D and a sphere in 3D.
- **Snapshots:** `OutputSeries::add` takes CUDA fields on one rank and
  owns one reusable Host buffer per ordinary device field. `write` stages
  once, then computes derived arrays and invokes the unchanged VTK writer.
  `--snapshot-bulk-energy` asks the compiled model to fill a derived bulk
  energy density from the same current frame values. The ordinary CLI
  does not stage any CUDA frame if its schedule cannot produce one.
- **Checkpoint:** Save stages live CUDA data to Host and uses the existing
  atomic HDF5 writer (format 4, `(Nz, Ny, Nx)` FP64 datasets). Restart uses
  the same validated Host reader, checks staged CUDA restart values for
  finiteness, and transfers all fields to separate CUDA candidates. Only
  after allocation, transfer and metadata preparation have succeeded
  does it swap in the candidates and update time and provenance. Borrowed
  `Field` handles keep their addresses, and active staging leases refuse
  the restart. Execution isn't checkpoint physics identity. The existing
  checkpoint timestep and ABM history policies are unchanged; ABM itself
  remains Host-only.
- **Accounting:** `run_manifest.json` records actual execution, residency,
  FFT backend and layout, plus compiled CUDA capability. The completed
  CUDA CLI manifest records explicit post-construction Field upload and
  download bytes and the retained ordinary-frame Host staging size.
  `--report` lists the explicit CUDA FFT buffer sizes and checkpoint
  payloads separately from the existing solver-owned byte total. A save or
  one frame transfers one state payload; restart uploads one and can
  require up to two additional state payloads on Host and one candidate
  on device. These are logical payloads, not process/device peak memory
  or an opaque MPI/runtime traffic measurement.

## Exit checks

Run a CUDA build and, for a comparison against an independent binary, set
`-DALOUETTE_G6_HOST_CLI=/absolute/path/to/cpu-build/src/alouette` when
configuring it. The CPU-only worker runs with devices hidden. Without that
option the same CUDA-capable executable is used in its default Host mode.
The CLI verifier uses system Python with real VTK, NumPy and h5py, outside
the Spack library/Python paths.

```bash
source envAlouette.sh build-gpu
cmake --build build-gpu --target alouette test_cuda_restart_transaction -j8
ctest --test-dir build-gpu -R '^gpu\.(cli_io_|restart_transaction_|cli_refusals)' -V
```

The 2D CH and 3D four-field AC CLI fixtures run for both FFT kinds. Each
checks independent VTK geometry and array values at two times, HDF5 format,
shape, type and contents, bit-exact CPU↔CUDA checkpoint transfer at zero
steps, and a bit-exact CUDA split versus uninterrupted continuation.
Cross-execution continuation checks every value in both directions with
an absolute `<1e-10` bound. The four-field C++ transaction fixture corrupts
the **last** dataset so earlier valid datasets contain different values
from the accepted CUDA state, then checks every live field, time,
manifest, transfer count, and the next step after refusal.

## Measured results

On the Quadro GV100, the **nine G6 tests passed**, closing 2D before 3D.
Host comparisons used an independent Release CPU-only build with CUDA
devices hidden. VTK 9.1 and h5py 3.6 independently read the files.

| Case | Max CUDA→Host continuation error | Max Host→CUDA continuation error | Max bulk energy error / inter-frame change |
|---|---:|---:|---:|
| 2D CH r2c | 6.939e-17 | 5.876e-17 | 0 / 8.194e-4 |
| 2D CH c2c | 5.031e-17 | 6.939e-17 | 0 / 8.194e-4 |
| 3D AC r2c | 1.332e-15 | 8.882e-16 | 1.110e-16 / 6.337e-3 |
| 3D AC c2c | 1.554e-15 | 1.554e-15 | 1.110e-16 / 6.337e-3 |

Both transfer directions preserved every saved bit, and all CUDA split
runs were bit-identical to their uninterrupted peers. In each matrix
case both snapshots survived real VTK readback; the final frame's state
arrays also matched HDF5 byte-for-byte. The manifest counted exactly four
state downloads for two frames and two periodic checkpoint writes
(1,632 bytes per state for CH, 32,640 for AC). A continuation with no
scheduled frame reported zero retained snapshot staging and only the
restart upload and checkpoint download.

Each transaction test rejected a missing last dataset, a NaN in the last
dataset, and an active Host edit lease. The malformed inputs uploaded
zero bytes and changed neither field bytes nor time. Compute Sanitizer
reported **zero errors** in all four transaction runs when OpenMPI CUDA
buffer probing was disabled for this single-rank tool invocation
(`OMPI_MCA_opal_cuda_support=false`). Targeted regressions passed: **16**
CUDA-free CLI, I/O, workload and identity checks; **11** earlier CUDA,
codegen and documentation checks; and **2** Python Host binding/CLI
checks in the CUDA-capable build.

This does not establish distributed CUDA correctness, GPU-aware MPI
transport, multi-GPU scaling or end-to-end I/O speed. Those are outside G6.
