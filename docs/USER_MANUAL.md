# Alouette user manual

This is the workflow reference for running Alouette. For the equations and
discretizations, see the [theory manual](THEORY_ALOUETTE.md). For individual
drivers, start with the [runnable examples](../examples/README.md).

## 1. Select the workflow

| Goal | Use | Do not confuse it with |
|---|---|---|
| Evolve a periodic microstructure | `phase_field_run`, Python `Solver`, or a periodic example | A box with imposed face values |
| Run a coupled SI fission-gas or periodic pore model | `fission_gas_run` / `pore_migration_run`, examples 15–17 | The mixed-boundary pore case; periodic thermal profiles have different boundary semantics |
| Apply physical thermal and potential reservoirs to a pore | `boundary_pore_run` (Host; `JointTest6` also accepts `--execution device` / `cuda` with `--device-transport staged\|aware`) or Python Example 18 (`JointTest6`, Host or `device`/`cuda`) | Periodic `PoreMigration` or an axisymmetric solver |
| Measure effective material properties | `thermal_cell`, `mechanics_cell`, `effective_properties`, or Python `ThermalCell` | Advancing the microstructure inside the cell solve |

Use the model's units throughout. Generated examples usually use
nondimensional parameters; the fission-gas and pore application examples
use SI. Keep a copy of the inputs, the actual command, and the resolved
manifest alongside data from any run you intend to reproduce.

## 2. Install, configure, and build

Run these commands from the checkout root. Use the repository's
[Spack environment](../spack.yaml); if `spack` is not on `PATH`, point
`ALOUETTE_SPACK_ROOT` at the installation root for the repository scripts.
Install dependencies from a terminal: the CUDA runfile in the supplied
environment needs a tty. The [environment notes](../AGENTS.md) document the
toolchain, cuFFT/Kokkos requirements, and MGIS package discovery.

```bash
# One-time dependency installation:
spack -e . install

# Configure and build the Host tree:
./configureAlouette.sh
source ./envAlouette.sh build
cmake --build build -j8
./build/src/alouette --version
```

`envAlouette.sh` sets the dependency paths, `PYTHONPATH`, and default
`OMP_NUM_THREADS=1`; it does not compile. Source it again in every new shell.
Use the matching environment's MPI launcher and Python. Do not mix activation
scripts from different dependency environments in one shell.

| Build | Configuration | What to remember |
|---|---|---|
| Host | `./configureAlouette.sh` | `ALOUETTE_WITH_GPU=OFF` by default. A truly GPU-independent installation also needs CPU-only **dependencies**. |
| CUDA | `./configureAlouette.sh build-gpu --gpu` | Selects the CUDA toolchain; build in a fresh directory when changing compilers. Use `source ./envAlouette.sh build-gpu` in the run shell. |
| MFront/MGIS | `./configureAlouette.sh build-mgis --mgis` | Enable/install TFEL and MGIS in the dependency environment first. This is a separate Host workflow. |
| C++ only | `./configureAlouette.sh build -- -DALOUETTE_BUILD_PYTHON=OFF` | Disables pybind11, not SymPy code generation. `ALOUETTE_CODEGEN_PYTHON` selects the interpreter used by the generator. |

The wrapper passes arguments after `--` to CMake. Reconfigure when adding a
target or changing build options. `cmake --build build --target run-ctest`
runs the two-phase suite; for a focused check use, for example,
`ctest --test-dir build -R '^bc\.' --output-on-failure`.

## 3. First periodic run: CLI, output, restart

```bash
./build/src/alouette phase_field_run --help
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
  --steps 100 --dt 0.05 --snapshot-every 20 --out out_ch \
  --checkpoint out_ch/state.h5
./scripts/verify_vti.sh out_ch
paraview out_ch/spinodal_ch.pvd
```

The model file identifies a **compiled** free-energy law and can include
run inputs such as `grid` and `initial_condition`. For 3D, use `Nz` and `Lz`
in the grid declaration. Changing a compiled physical parameter, field list
or energy formula requires a rebuild; it is not a run-time override. To add
one, follow [Example 10](../examples/10_new_free_energy/README.md), validate
the declaration with `python tools/codegen_free_energy.py path.json --check`,
put it in `free_energies/`, and rebuild. `alouette.model_names()` lists
compiled names from Python. The handwritten coupled models are not selected
by adding a free-energy JSON.

To continue the run, keep the model, grid and step size and give the next
segment its own output directory:

```bash
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
  --restart out_ch/state.h5 --steps 40 --dt 0.05 \
  --snapshot-every 20 --out out_ch_next
```

`--fft r2c` is the default; `--fft c2c` requests the full complex spectrum.
`--report` displays solver buffer and transform counts. Even `--report-only`
constructs the solver, so it is not an allocation-free memory check.
`--snapshot-bulk-energy` adds the local bulk density to frames, not the
gradient contribution to the total energy. The
[workload report contract](DESIGN_WORKLOAD_REPORT.md) lists exclusions.

Use the dedicated commands for SI application models:

```bash
./build/src/alouette fission_gas_run --help
./build/src/alouette pore_migration_run --help
./build/examples/fission_gas
./build/examples/pore_migration
```

The commands take a model-specific `--params` JSON, not a free-energy
declaration. The [fission-gas](../examples/15_fission_gas/README.md) and
[periodic pore](../examples/16_pore_migration/README.md) examples explain
the coefficients and initialization. For a CLI fixture see
[`scripts/check_fission_gas_cli.sh`](../scripts/check_fission_gas_cli.sh) or
[`scripts/check_pore_migration_cli.sh`](../scripts/check_pore_migration_cli.sh).
The example timesteps and windows are purpose-specific; do not extrapolate
a short machinery demonstration into a validated migration rate.

For an explicit single-device periodic smoke run, activate `build-gpu`
in its own shell and add `--execution cuda`:

```bash
./build-gpu/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
  --execution cuda --steps 20 --dt 0.05 --snapshot-every 10 --out out_ch_cuda
```

For published cross-code cases rather than workflow examples, see the
[benchmarks](../benchmarks/README.md) and their comparison criteria.

## 4. Python: shapes, ownership, and stepping

Use the Python interpreter from the environment that built the extension.
Run this example serially, or save it and launch the same script on each
rank with MPI:

```python
import alouette
import numpy as np

def run():
    model = alouette.Model("spinodal_ch")
    grid = alouette.Grid(nx=64, ny=64, lx=2*np.pi, ly=2*np.pi)
    solver = alouette.Solver(grid, model, dt=0.05)
    axis = np.arange(64) * (2*np.pi / 64)
    # First index below is y, last index is x.
    c = 0.25 + 0.02 * np.cos(axis[:, None]) * np.cos(2*axis[None, :])
    solver.set_field(0, c[None, :, :])
    out = alouette.OutputSeries("out_py_ch", "spinodal", solver)
    out.add("phi", 0)
    out.write(solver.time())
    for _ in range(20):
        solver.step()
    energy = solver.lyapunov()  # collective, including on non-root ranks
    if alouette.rank() == 0:
        print(solver.time(), energy)
    out.write(solver.time())

alouette.init()
run()  # release writer, solver, and views before finalization
alouette.finalize()
```

| API | Data contract |
|---|---|
| Periodic `set_field(a, array)` | Same global `(Nz, Ny, Nx)` array on every rank; `Nz=1` in 2D |
| Periodic `set_field_local(a, array)` | Local `(lnz, lny, lnx)` only; calculate coordinates using `local_x0()`, `local_y0()`, `local_z0()` |
| Periodic `field(a)` / `snapshot(a)` | `field` is a live local **Host** view and refuses CUDA; `snapshot` is an owned local copy |
| Mixed-boundary `set_initial_state_local(phi,T,psi)` | Local `(1, local_ny, nx)` arrays, evaluated at cell centres with `grid.local_y0` |
| Mixed-boundary `field(name)` / `snapshot_local()` | Owned copies on both backends. The latter includes histories and time. Restore reconstructs concentration. |
| `gather(...)` | Explicit global array on rank zero, `None` elsewhere; collective and requires global memory on root |

Use `OutputSeries.add_derived("mu", model)` when the **model supplies**
that derived field (for instance `gp_fixture`). Derived arrays are recomputed
when the frame is written; a caller-owned buffer updated on a different
schedule can silently show stale values. `BoundaryPoreOutput` is the
mixed-boundary writer and registers `phi`, `T`, `psi`, and `rho`.

`alouette.init()` initializes MPI and Kokkos; do not wrap it in a root-only
guard. If mpi4py already owns MPI, Alouette borrows it. `finalize()` refuses
while runtime-owning objects or their views remain alive; an owned teardown
cannot be followed by another initialization in the same process. See
[Example 11](../examples/11_python_bindings/README.md).

The periodic `Solver` defaults to `scheme="stabilized"` and `device="host"`;
`scheme="abm"` opts into ABM. A checkpoint records scheme and filter. Python
`load_checkpoint` returns stored integration settings and flags for any
permitted change. `allow_timestep_change`, `allow_history_reset`, and
`allow_unverified_integration` are separate permissions; none bypasses
physics, scheme, or filter verification. ABM restart resets omitted history,
so identical primary fields at the restart boundary do not establish an
identical ABM continuation. See [checkpoint identity](DESIGN_PHYSICS_IDENTITY.md).

## 5. Mixed-boundary workflow

### Python Example 18 (Host and CUDA)

```bash
source ./envAlouette.sh build
python examples/18_boundary_pore/boundary_pore.py --out out_bp_smoke
```

The default `40×240`, five-step case checks the workflow, not spatial
convergence. The long preset selects `400×2400`, `dt=1e-8 s`, 10,000 steps,
frames every 250 and checkpoints every 1000. It is a 25 µm-diameter **full**
pore in a 100×600 µm Cartesian rectangle with fixed 2030/1970 K ends.
The initial analytic temperature is followed by a steady fixed-phase
heat initialization. This changes temperature and potential but does not
advance time or perform phase relaxation.

On one GPU, launch one process (no `mpirun`):

```bash
source ./envAlouette.sh build-gpu
OMP_NUM_THREADS=1 OMP_PROC_BIND=false \
  python examples/18_boundary_pore/boundary_pore.py \
  --device cuda --preset long --steps 20 --out out_bp_cuda_pilot
```

After checking the pilot, use a new directory and omit `--steps 20` to run
the full preset. The [measured full run](evidence/gpu_2026-11-18/G12_PROGRESS.md)
is a reference for approximate disk use and elapsed time on the GV100, not
a guarantee on other hardware. For a custom script use `BoundaryGrid`,
`BoundaryPoreStepParams` with `scheme=BoundaryPoreScheme.JointTest6`, and
`BoundaryPoreSolver(grid, model, params, device="cuda")`. Use `prepare_heat()`
only for fresh initial state when that preparation is wanted.

### Host CLI: explicit geometry and numerics

```bash
./build/src/alouette boundary_pore_run --scheme joint-test6 \
  --nx 40 --ny 240 --lx 1e-4 --ly 6e-4 --radius 1.25e-5 \
  --center-x-frac 0.5 --center-y-frac 0.8333333333333333 \
  --temp 2000 --gradt 1e5 --rhos-tilde 5e-6 \
  --prepare-heat 1 --newton-atol 1e-16 --steps 5 --dt 1e-10 \
  --out out_boundary_host --checkpoint out_boundary_host/checkpoint.h5
```

Lengths are in metres. The CLI takes **radius**, Example 18 **diameter**.
`--temp` refers to the box midpoint; `--gradt` sets the two ends to
`temp ± gradt Ly/2`. The defaults of the Host CLI are a right-wall **half-pore**
(`--center-x-frac 1`), the legacy `lagged-v1` schedule, and no heat
preparation. In joint mode, omitting `--rhos-tilde` uses the solid density,
not Example 18's script-density value. Omitted joint phase mobility is
computed from density and thickness. Do not compare the default CLI and
Example 18 as if they had identical inputs.

Use `--initialization-frames 1` with a fresh run to inspect preparation
stages. `test5-precalc` is currently refused. `--max-iter`, `--rtol`, `--atol`
control PCG; `--newton-*` and `--krylov-*` control the joint solve. Scalar
stabilization and `--potential-theta` concern the legacy path. Keep the
default two-pass MGS and Jacobi inner Schur solve for baseline comparisons;
`--fgmres-cgs2 1` and `--schur-pc spectral` are study options, not guaranteed
speedups. See the [mixed-boundary equations](THEORY_ALOUETTE.md#6-mixed-boundary-pore-evolution).

### Resume and analyze

```bash
# Same long-preset inputs and timestep, with a new output directory.
python examples/18_boundary_pore/boundary_pore.py \
  --device cuda --preset long --steps 250 \
  --restart out_bp_cuda_pilot/checkpoint.h5 --out out_bp_cuda_next
./scripts/verify_vti.sh out_bp_cuda_next
/usr/bin/python3 -E scripts/pore_joint_report.py out_bp_cuda_next --no-reflect
```

`--steps` means additional accepted steps, not an absolute target. Keep grid,
material and step controls matching the checkpoint fingerprint. Restart
loads past temperatures and potentials; it does not repeat initialization.
Displacement in `diagnostics.csv` is relative to the start of each segment,
so join runs using their absolute centroid and time. Do not use a periodic
checkpoint for this solver.

The contour command uses a Python installation with VTK, NumPy and
Matplotlib. On this machine that is `/usr/bin/python3`; `-E` keeps it from
loading the activated Spack Python's packages via `PYTHONPATH`.
`--no-reflect` is for full pores. The default contour reflection is for
a wall-attached half-pore. With one closed contour per frame, omit `--seed`;
a fixed seed can stop selecting a translated pore once it leaves the loop.
Compare like diagnostics: threshold-cell area is not contour area, and a
diffuse-weight centroid is not a contour centroid.

## 6. Homogenization and voxel data

```bash
./build/examples/thermal_cell
./build/examples/mechanics_cell
./build/examples/effective_properties --help
```

1. For [thermal homogenization](../examples/12_thermal_cell/README.md), supply
   a periodic voxel cell or use the built-in fixture. Mérope VTK legacy and
   grayscale PNG inputs carry **phase IDs**, not conductivities. Map each ID
   with `PhaseMap` to its conductivity; check dimensions, spacing and phase
   fractions before solving. The Python thermal binding exposes
   `read_structure`, `read_png_gray`, and `ThermalCell`; the cell accepts
   `device="cuda"` in a GPU build (see below).
2. Sweep unit loads and record one effective-tensor **column per load**. Report
   the residual and iteration count for each column. Compare an aligned
   laminate to arithmetic (parallel) and harmonic (normal) limits.
3. Use the [C++ mechanics example](../examples/13_mechanics_cell/README.md)
   for elastic response. Optional MFront/MGIS laws require the MGIS Host tree;
   the elastic cell does not have a matching Python binding.
4. Use [Example 14](../examples/14_effective_properties/README.md) to map phase
   snapshots to properties either in-process or from checkpoints. Give the
   map the actual coexistence values of your model. A phase field ranging
   between `−1` and `+1` is not a `[0,1]` fraction.

See [voxel input](DESIGN_VOXEL_INPUT.md) and
[homogenization theory](THEORY_HOMOGENIZATION.md) for formats, load conventions,
and limitations of the cell solvers.

For a short CUDA property-tracking run, activate `build-gpu` and use:

```bash
./build-gpu/examples/effective_properties --execution cuda --steps 4 \
  --snapshot-every 2 --checkpoint-every 4 --out out_props_cuda
./scripts/verify_vti.sh out_props_cuda
./build-gpu/examples/effective_properties --execution cuda \
  --from-checkpoint out_props_cuda/effective_properties_000004.h5
```

In C++, pass trailing `ExecutionKind::Cuda` after the FFT kind when
constructing `ThermalCell`, `MechanicsCell` or `PhaseFieldMap`. For a CUDA
map, pass a CUDA phase field and use the returned CUDA property field
directly in the cell. `LaminateLaw` follows the geometry's residency;
it must match the mechanics cell. `gradient()` and `strain()` return
CUDA fields with explicit `Field::read_host()`/`copy_from()` access, not
Host pointers. In Python, `ThermalCell(..., device="cuda")` uploads the
replicated global lambda once per rank; use `gradient_snapshot(axis)` and
`set_gradient(axis, values)` instead of a live view on CUDA. MGIS laws and
`solve_newton()` remain Host-only. The thermal face precompute still
requires one split axis at most. See the
[G11 test scope](evidence/gpu_2026-11-18/G11_PROGRESS.md).

## 7. MPI, CUDA and output conventions

- **MPI:** Start with `OMP_NUM_THREADS=1 mpirun -np 4 ...`. Every rank makes
  the collective calls (`step`, `gather`, `lyapunov`, checkpoint I/O, frame
  writes). Guard printing and the use of results—not the calls themselves.
- **Periodic rank limit:** Set `X=Nx` for `c2c`, `X=floor(Nx/2)+1` for `r2c`.
  The reshape bound is `np ≤ min(Ny*Nz, X*Nz, X*Ny)`; in 2D this is
  `min(Ny,X)`. Mixed-boundary grids instead require `np ≤ min(nx,ny)`.
  These are legal-layout constraints, not recommended job sizes.
- **Periodic and mixed-boundary GPU execution:** Use `Solver(..., device="device")`
  (or `"cuda"`) for qualified periodic models, or `--execution device` (alias
  `--execution cuda`) on `phase_field_run`, `fission_gas_run`,
  `pore_migration_run`, and `boundary_pore_run` (`--scheme joint-test6` with
  `--device-transport staged|aware`, alias `--cuda-transport`).
  `device_capabilities()` (alias `cuda_capabilities()`) queries availability
  without selecting a GPU. For explicit distributed Python placement, bring
  up MPI (e.g. through mpi4py), call `configure_device(...)` (alias
  `configure_cuda(...)`) collectively, then call `alouette.init()`.
- **Distributed GPU:** Shared-device multi-rank runs are correctness checks.
  For periodic heFFTe transposes and mixed-boundary GPU transposes/physical face
  exchanges, the default MPI policy stages through Host (`staged`);
  `transport="aware"` (CLI `--device-transport aware`, alias `--cuda-transport aware`)
  uses GPU-aware MPI. Do not infer multi-GPU scaling.
- **Files:** Use a fresh output directory; not all frontends protect existing
  files. `.pvd` indexes the time series; `.vti` stores serial frames and
  `.pvti` indexes distributed pieces. Supported one- and two-axis pieces
  overlap on boundary layers; use the VTK reader instead of concatenating
  arrays and double-counting cells. HDF5 is for restart, VTK for analysis.
- **Provenance:** `run_manifest.json`, where emitted, records resolved
  inputs, not a reproducible-build certificate. The boundary CLI also
  writes `initialization.json`; Example 18 records solver-step wall times
  separately from initialization, diagnostics, and output.

## 8. Troubleshooting and checking results

| Symptom | First check |
|---|---|
| `import alouette` fails or loads an old build | Source `envAlouette.sh` with the intended tree; check `python -c 'import alouette; print(alouette.__file__)'`. |
| CUDA refused | Check the build and device visibility, then the model and frontend support in the [GPU design](DESIGN_M7_GPU.md). |
| MPI hangs or every process reports rank zero | Check launcher/library consistency and whether all ranks enter the same collective calls. |
| VTK loads pieces but the image has seams | Open the `.pvti` or `.pvd` collector and use `scripts/verify_vti.sh`; confirm coverage and shared layers. |
| Restart refused | Compare resolved physics, grid, scheme/filter, and timestep; do not edit the fingerprint to force acceptance. |
| Newton/PCG fails or the field becomes nonfinite | Keep the last accepted checkpoint and log. Reproduce on a short segment and check initial state, physical coefficients, mesh/step resolution and true residual before changing tolerances. |
| Unexpected movement or effective property | Check SI vs nondimensional inputs, initial/boundary coordinates, phase-ID mapping and observable definitions. Repeat a refinement comparison at the same physical time. |

Start with a small check before a long run, inspect model-appropriate
balances, and compare solver time separately from end-to-end time. Open the
[verification and evidence index](README.md) before citing a performance or
physical validation claim.
