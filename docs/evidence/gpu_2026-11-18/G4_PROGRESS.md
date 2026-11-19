# G4 exit record — one resident periodic stabilized step

The existing `StabilizedSemiImplicit::advance` still drives
`forward_state → compute_nhat → apply_update → inverse_state`. The new C++
constructor overload takes `ExecutionKind::Cuda`; the existing constructor
continues to select Host. CUDA selects the single-rank Field-aware cuFFT
plan and the corresponding G3 companion. It does not expose a CUDA option in
ABM, the CLI or Python. Unsupported models, multi-rank CUDA plans and CUDA
requests in capability-OFF builds refuse. The existing C ABI is unchanged.
CUDA checkpoint and run-manifest operations refuse before I/O rather than
passing a device field to a Host-only path.

The G4 C++ call is
`StabilizedSemiImplicit(grid, model, dt, comm, FftKind::R2C, ExecutionKind::Cuda)`.
Load a Host initial condition with `solver.field(a).copy_from(host_field)`;
do not replace the solver-owned field by assignment. The default constructor
overload still follows the original Host path, including for GPU-capable
builds.

The solver resolves the FFT box before uploading squared wavenumbers and a
two-thirds mask once, generates L and P once, and zeroes the live state on
device. Initialization and readback can use `Field::copy_from` without
replacing owned storage. The stage reuses its CUDA buffers, performs four
transforms per field (plus a source forward for source-enabled models),
and keeps the source outside the nonlinear filter, as on Host. Both
executions use the same filter predicate and scalar numerator/denominator.
Finite-state, mass and Helmholtz diagnostics reduce locally on the device and
only pass scalars to MPI; the diagnostic reductions are not timed as part of
`step()`. Host's serial summation order remains unchanged.

## Assembly gate

`gpu.step_assembly_2d` then `gpu.step_assembly_3d` compare a stage on
deterministic identical fields. Both FFT kinds, odd and even x, zero and
nonzero stabilization, filter enabled and disabled, and an MMS source and
four-field AC case are covered. On the CH fixtures, the independent Fourier
mode band-limit reference matches the actual state; an intentionally strict
cut (`3|m| < N` rather than `≤`) misses by at least the predeclared `0.05`.
The grid is supplied with deliberately nonzero initial origins; the solver
must resolve them to its actual single-rank layout. The initial Helmholtz
reference includes an even-x Nyquist mode (weight 1, not 2).

The tests check mass and finite-state results (including one injected NaN or
infinity), time advancement, no bulk `Field` host/device transfer during
the resident stage or the diagnostics, and no new `Field` allocation during
the warmed stage. The allocation check is not a claim about opaque cuFFT
or MPI allocations. `gpu.step_refuses_mpi` runs on two ranks and both
refuse (it is not a CUDA-aware MPI data-motion test).

### Measured correctness

Maximum `abs(CUDA − Host) / max(1, abs(Host))`, acceptance limit `1e-11`:

| Dimension | State FFT | Band-limited state | Density | Explicit spectrum | Final state |
|---|---:|---:|---:|---:|---:|
| 2D | 1.70e-15 | 3.33e-16 | 2.36e-16 | 7.55e-15 | 3.33e-16 |
| 3D | 1.15e-14 | 4.44e-16 | 8.88e-16 | 1.32e-13 | 5.55e-16 |

The largest scaled discrepancies in mass and Helmholtz energy across the
two dimensions were `1.58e-15` and `1.54e-15`, respectively. CUDA-free
regressions passed **13/13** with GPUs hidden, covering Host defaults and
CUDA refusal, serial and MPI CH anchors, ABM, dealiasing, MMS, workload
accounting, checkpoint/manifest, advance validation and portable
`t.monotone_schedule`.

The final CUDA selection passed **9/9** (17.16 s), including Host default,
the G2/G3 regressions, codegen hashes and warning-clean Doxygen. Compute
Sanitizer memcheck reported **zero errors** in 2D and in 3D with OpenMPI CUDA
buffer probing disabled for the single-rank test
(`OMPI_MCA_opal_cuda_support=false`).

## Full-step timing

`gpu_step_benchmark` compares complete single-rank spinodal CH calls to
`step()` on the same Release CUDA-capable binary, with the same deterministic
Host-generated initial conditions. CPU and CUDA trials alternate order.
The timing starts after construction, reset/upload and three warmup steps;
each trial times 12 resident steps, with five trials per case. It includes
all FFTs, filtering, the model and the spectral update. It excludes startup,
diagnostics, I/O and the post-trial readback used to verify the result.
The benchmark refuses to report a case if its final fields disagree by
`1e-10` or more, or if the timed interval records a bulk Host/device Field
transfer.
Both representations are measured separately. The comparison uses one
MPI rank on each path and varies OpenMP thread count only; it is not a
comparison to a tuned multi-rank CPU deployment.

Measured on a Quadro GV100 (32 GiB, driver 580.173.02) versus the Host solver
on two Xeon Silver 4214R sockets (24 physical cores). Median milliseconds per
step are shown as **Host → CUDA**; speedup uses the same FFT representation.

| Grid | FFT | 1 Host thread | 4 Host threads | 24 Host threads | Speedup vs 24 threads |
|---|---|---:|---:|---:|---:|
| 256² | r2c | 9.367 → 0.154 | 6.459 → 0.165 | 5.011 → 0.166 | 30.25× |
| 256² | c2c | 17.585 → 0.159 | 10.246 → 0.171 | 8.498 → 0.174 | 48.87× |
| 1024² | r2c | 230.585 → 0.870 | 171.272 → 0.887 | 116.696 → 0.886 | 131.74× |
| 1024² | c2c | 408.241 → 1.602 | 252.460 → 1.619 | 181.135 → 1.618 | 111.93× |
| 128³ | r2c | 467.200 → 5.098 | 336.779 → 5.494 | 238.475 → 5.467 | 43.62× |
| 128³ | c2c | 890.005 → 3.364 | 586.810 → 3.363 | 461.592 → 3.363 | 137.26× |

The fastest measured Host configuration was 24 threads in each row. All
timed comparisons ended with a maximum absolute field difference below
`1.84e-15`, with no bulk Host/device Field transfer in the timed loop. The
default FFT representation remains r2c. CUDA c2c was faster than CUDA r2c
at 128³ on this card with these plans; that observation is not a general
backend ranking. The benchmark prints min/max alongside medians; for example,
at 1024² r2c with 24 Host threads the five trial means span 116.348–117.514 ms
on Host and 0.885101–0.888762 ms on CUDA.

```bash
source envAlouette.sh build-gpu
cmake --build build-gpu --target gpu_step_benchmark -j8
for threads in 1 4 24; do
  OMP_NUM_THREADS=$threads OMP_PROC_BIND=spread OMP_PLACES=cores \
    build-gpu/benchmarks/gpu_step_benchmark
done
```

This closes G4 assembly, not G5 physics closure. It is an output-free
single-rank `step()` result on the tested hardware, not an end-to-end
application, restart, or scaling result.
