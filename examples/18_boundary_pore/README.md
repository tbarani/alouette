# 18 — Mixed-boundary pore migration (native Python)

This example drives the **same C++ `BoundaryPoreSolver`** as
`alouette boundary_pore_run`, through in-process bindings. It does not launch
the CLI or rewrite the equations in Python.

The demonstration is a full **25 µm-diameter** pore in a **100×600 µm Cartesian**
rectangle, initially at `(50,500) µm`, nearer the cold face. Bottom/top
temperatures are **2030/1970 K**, corresponding to `1e5 K/m`. The x faces
are insulated; the y faces are temperature and equilibrium-potential
reservoirs; the phase has zero normal flux. The explicit `JointTest6` schedule
solves `(phi,psi)` together, then steady heat with latent heat, then raw-mixture
rho. All seven accepted/history fields are preserved in checkpoints.

This is an **adapted script-density demonstration**, using `rhos_tilde=5e-6`
and computed mobility (about `0.124466`), NOT the frozen source-default-density
reference fixture. Test6 is Cartesian; test7 is axisymmetric. A doubled
Cartesian domain is not cylindrical physics. The reference source default
is 25 µm **radius**, unlike the user-requested diameter here. The initial
profile follows the current alouette CLI, `tanh(distance/epsilon)`; the
reference uses `tanh(2*distance/thickness)`. Preparation is zero-source steady
heat, not the reference's phase pre-relaxation. No SLOTH execution, cross-code
agreement or physical validation is claimed.

## Quick run

Use the native Spack environment Python and built bindings:

```bash
export PATH="$PWD/.spack-env/view/bin:$PATH"
export PYTHONPATH="$PWD/build/python"
export OMP_NUM_THREADS=1
python3 examples/18_boundary_pore/boundary_pore.py
```

Default: **40×240, five steps, dt=1e-10 s**. This is intentionally a coarse
plumbing smoke, not a resolved migration calculation. A positional count or
`--steps N` overrides the step count. `--out` must name a **new** directory;
existing output is never overwritten.

## One GPU

Select the CUDA build explicitly and run **one process** on a single GPU; no
`mpirun` or `-np` is needed:

```bash
source envAlouette.sh build-gpu
OMP_NUM_THREADS=1 OMP_PROC_BIND=false \
  python examples/18_boundary_pore/boundary_pore.py \
  --device cuda --preset long --steps 20 --out out_pore_cuda_pilot
```

`--device host` remains the default (`--device device` or `--device cuda`
selects GPU). The GPU path runs the same mixed-boundary JointTest6 schedule,
including the initial heat solve, both physical y reservoirs, steady heat after
each joint step, and the seven-field restart contract. Python snapshots,
ParaView frames and checkpoints explicitly stage to host. With MPI, `staged`
is the default transport (works without GPU-aware MPI) and `aware` is opt-in
(`--transport aware`). `--device-allow-shared` (alias `--cuda-allow-shared`) is
for testing several ranks on one GPU, not a performance recommendation.

Remove `--steps 20` to request the full run. On one GV100, the full
400×2400, 10,000-step preset completed in **1:22:39** with 41 readable
frames. See the [G12 run record and matched short pilot](../../docs/evidence/gpu_2026-11-18/G12_PROGRESS.md)
for measurements and their limits. There is no matched full-length Host timing.

## Overnight configuration (Host)

```bash
OMP_NUM_THREADS=1 OMP_PLACES=cores OMP_PROC_BIND=close \
mpirun --map-by ppr:16:socket --bind-to core -np 32 \
  python3 examples/18_boundary_pore/boundary_pore.py \
  --preset long --out out_pore_python_cold
```

This selects **400×2400**, `dt=1e-8 s`, **10000 steps** to `1e-4 s`, snapshots
every 250 and checkpoints every 1000, plus a final checkpoint. No long run
is launched by the example checks. The approximately 4.6-hour Host projection
comes from centred-pore C++ pilots, not a measured 32-rank cold-side Python run.

All native calls that communicate must run on **every rank**. NumPy IC arrays
are **local**, shaped `(1, grid.local_ny, grid.nx)`, using `grid.local_y0` for
global coordinates. `field(name)` and `snapshot_local()` return **owned copies**,
not writable live solver views. Use `set_initial_state_local` or transactional
`restore_state_local` to change state. `gather(name)` is an explicit analysis
operation returning a global array only on rank zero; the example never
gathers production fields.

## Restart and inspect

```bash
# Additional steps; new output segment, no repeated preparation.
python3 examples/18_boundary_pore/boundary_pore.py --preset long \
  --restart out_pore_python_cold/checkpoint.h5 \
  --steps 1000 --out out_pore_python_continuation

./scripts/verify_vti.sh out_boundary_pore_python
paraview out_boundary_pore_python/pore_bc.pvd
```

Restart requires matching grid/model/step controls: their full fingerprint is
checked, including dt. Native C++ checkpoints with that same configuration
are accepted too. Corrected finite-volume `JointTest6` checkpoints written
before Schur controls were recorded can restart with the original two-pass
MGS and Jacobi settings (100 iterations, relative tolerance `1e-2`) if the
rest of the configuration matches. Run restart with the intended MPI rank
count as above.
The CSV's displacement is relative to the start of **this segment**.

Outputs: native `phi/T/psi/rho` VTI/PVTI frames and PVD, `diagnostics.csv`,
resolved `run_manifest.json`, and atomic HDF5 `checkpoint.h5`. Threshold-cell
area and diffuse-weight centroid are quick diagnostics, not contour metrics;
use `scripts/pore_joint_report.py --no-reflect` for full-pore contours.
Drop output/solver objects before strict `alouette.finalize()`.
