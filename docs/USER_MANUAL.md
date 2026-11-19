# Alouette user manual

**Audience:** someone who wants to build alouette, run a model, inspect output,
restart a run, or use the Python module. For the *why* of the equations and
schemes see [`THEORY_ALOUETTE.md`](THEORY_ALOUETTE.md) and the per-area
`THEORY_*.md` notes; for design decisions and measured outcomes see
`docs/README.md`. **Status:** live.

---

## 1. What you are running

Alouette is a C++20 toolkit with an optional Python module. It simulates
microstructure evolution and computes effective properties:

| Workflow | Entry points | Docs |
|---|---|---|
| Periodic phase-field evolution (CH, multi-OP AC, grand-potential, thermal, fission-gas, periodic pore) | `alouette phase_field_run`, `pore_migration_run`, `fission_gas_run`, `examples/01..17`, Python `Solver` | `README.md`, `examples/README.md`, `THEORY_PHASE_FIELD.md` |
| Periodic homogenization (thermal/elastic cells, M6 pipeline, voxel input) | `examples/12..14`, Python `ThermalCell`, `voxel` functions | `THEORY_HOMOGENIZATION.md`, `DESIGN_VOXEL_INPUT.md` |
| Mixed-boundary 2D heat/pore (`BoundaryPoreSolver`, `JointTest6`) | `alouette boundary_pore_run`, `examples/18_boundary_pore/boundary_pore.py`, Python `BoundaryPoreSolver` | `examples/18_boundary_pore/README.md`, `STATUS_NONPERIODIC_BC_2026-11-16.md` |

Run everything from the repository root unless a command says otherwise.

## 2. Environment and build

Dependencies are managed by Spack; never plan on `apt`. On this host spack is at
`~/projects/spack` and on `PATH`; elsewhere set `ALOUETTE_SPACK_ROOT`.

```bash
# one-time per checkout
spack -e . install

# each shell: activate env, view-first dependency paths, build-tree Python
source ./envAlouette.sh            # or: source ./envAlouette.sh build-gpu

# one-command configure wrappers (they source envAlouette.sh and run cmake)
./configureAlouette.sh             # host build/          (ALOUETTE_WITH_GPU=OFF)
./configureAlouette.sh build-gpu --gpu    # CUDA build build-gpu/
./configureAlouette.sh build-mgis --mgis  # separate MGIS tree (ALOUETTE_WITH_MGIS=ON)
# extra args after -- go to cmake; ALOUETTE_BUILD_TYPE sets the build type

cmake --build build -j8
cmake --build build --target run-ctest        # serial bulk, then MPI-labelled entries
ctest --test-dir build -R '^m3\.' --output-on-failure   # one family
./scripts/check_docs.sh                # Doxygen must be warning-clean
```

Build options that matter:

- `ALOUETTE_WITH_GPU` (default **OFF**): CUDA build. ON requires a `+cuda`
  Kokkos/CUDA toolchain and links `CUDA::cudart`/`CUDA::cufft`.
- `ALOUETTE_WITH_MGIS` (default **OFF**, separate tree): MFront/MGIS adapter.
  OFF means nothing MGIS-related exists.
- `ALOUETTE_BUILD_PYTHON` (default **ON**): pybind11 module; needs the env
  Python/pybind11/numpy. `-DALOUETTE_BUILD_PYTHON=OFF` is the C++-only build.
- `ALOUETTE_CODEGEN_PYTHON`: interpreter for build-time sympy codegen.

After editing any `CMakeLists.txt`, re-run the configure step before building a
new target.

## 3. CLI

```bash
./build/src/alouette --help
./build/src/alouette --version
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --steps 2000 --dt 0.05 --snapshot-every 50 --out out
./scripts/verify_vti.sh out
paraview out/spinodal_ch.pvd
```

Commands:

| Command | Purpose | Minimal example |
|---|---|---|
| `phase_field_run` | periodic generated/hand-written models from a JSON declaration | above; `--fft r2c|c2c` (default r2c), `--execution host|cuda`, `--checkpoint`, `--restart`, `--report` |
| `fission_gas_run` | SI fission-gas driver from a params JSON | `alouette fission_gas_run --params examples/15_fission_gas/...json --steps 20 --dt ... --out out_fg` |
| `pore_migration_run` | periodic SI pore migration | `alouette pore_migration_run --params <json> --steps N --dt dt --substeps n --out out_pm` |
| `boundary_pore_run` | mixed-boundary 2D heat/pore | `alouette boundary_pore_run --scheme joint-test6 --nx 40 --ny 240 --lx 1e-4 --ly 6e-4 --radius 1.25e-5 --steps 5 --dt 1e-10 --out out_pore` |

`boundary_pore_run` has the largest flag set: geometry (`--nx/--ny/--lx/--ly/--x0/--y0/--radius/--center-x-frac/--center-y-frac/--temp/--gradt`), run (`--steps/--dt/--snapshot-every/--out/--checkpoint/--checkpoint-every/--restart`), solver (`--scheme lagged-v1|joint-test6`, `--max-iter/--rtol/--atol`, joint `--newton-*`, `--krylov-*`, `--fgmres-cgs2`, `--line-search-max-backtracks`, `--schur-*`), initialization (`--initialization analytic` only today; `test5-precalc` refuses, `--prepare-heat 0|1`, `--initialization-frames`), and physics (`--mobility`, `--thickness`, `--rhos-tilde`). Run `alouette boundary_pore_run --help` for the exact list.

CLI rules: numeric flags consume the whole token and refuse trailing junk,
overflow, NaN/Inf; usage/config errors exit `2`, a failed run exits `1`. All
three drivers write `<out>/run_manifest.json`. Under MPI put `mpirun -np N`
before the executable and keep `OMP_NUM_THREADS=1`; use a new `--out` directory
per run (existing output is refused).

## 4. Examples

`examples/` is the readable suite; each directory has a `README.md` and usually
a Python mirror. They are **examples, not checks**. Start with
`examples/README.md`, then e.g.:

```bash
./build/examples/spinodal_decomposition out_try 300
OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/parallel_output out_np4 600
./scripts/verify_vti.sh out_np4
export PYTHONPATH=$PWD/build/python
python examples/01_spinodal_decomposition/spinodal_decomposition.py
```

Example 18 is the mixed-boundary pore driver:

```bash
# Host smoke
OMP_NUM_THREADS=1 python examples/18_boundary_pore/boundary_pore.py --out out_bp_smoke

# One GPU, one process (no mpirun): select the CUDA build and --device cuda
source envAlouette.sh build-gpu
OMP_NUM_THREADS=1 OMP_PROC_BIND=false \
  python examples/18_boundary_pore/boundary_pore.py \
  --device cuda --preset long --steps 20 --out out_bp_cuda_pilot
```

`--preset long` is `400×2400`, `dt=1e-8 s`, 10,000 steps to `1e-4 s`, frames
every 250, checkpoints every 1000. On the measured GV100 pilot this cost about
`0.484 s/step`; remove `--steps 20` for the full run. `--device host` is the
default; `--cuda-allow-shared` is only for multi-rank tests on one GPU.

## 5. Python module

Use the spack-env Python and the built module:

```bash
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/11_python_bindings/run.py
```

Core pattern:

```python
import alouette, numpy as np
alouette.init()                                   # MPI (no-op if mpi4py owns it), then Kokkos
model  = alouette.Model("spinodal_ch")            # generated registry; or ThermalPhaseField/FissionGas/PoreMigration
grid   = alouette.Grid(nx=64, ny=64, lx=2*np.pi, ly=2*np.pi)
solver = alouette.Solver(grid, model, dt=0.05)    # scheme="stabilized" default; device="host" default
solver.set_field(0, np.full((1, 64, 64), 0.3))    # GLOBAL (Nz, Ny, Nx), same array on every rank
view   = solver.field(0)                          # live view on Host; owned snapshot on CUDA
for _ in range(100): solver.step()
print(solver.lyapunov())                          # collective
out = alouette.OutputSeries("out_py", "run", solver)
out.add("phi", 0).add_derived("mu", model)        # model-derived arrays refresh per frame
out.write(solver.time())
del out, solver, model, grid
alouette.finalize()                               # strict: refuses while objects are alive
```

Rules that cost time when missed:

- **SPMD exactly like the C++ tests.** `mpirun -x OMP_NUM_THREADS=1 -np 4 python
  script.py` runs one interpreter per rank; `step`, `lyapunov`, `gather`,
  `write`, `save_checkpoint` are collective. Branch only around the *use* of
  results, never around the calls.
- **One periodic array convention `(Nz, Ny, Nx)`** for `field()` views,
  `set_field`, `gather`, and checkpoints; 2D is `Nz=1`. `gather` returns the
  global array on rank 0 and `None` elsewhere; `set_field_local` takes this
  rank's slab.
- The **boundary pore** path is different on purpose: arrays are LOCAL
  `(1, local_ny, nx)`, `field(name)`/`snapshot_local()` are owned copies, and
  `set_initial_state_local`/`restore_state_local`/`prepare_heat`/
  `save_checkpoint`/`load_checkpoint` are collective. Use
  `alouette.BoundaryGrid(nx, ny, lx, ly[, x0, y0])`,
  `alouette.BoundaryPoreStepParams`,
  `alouette.BoundaryPoreSolver(grid, model, params[, device="cuda"])`.
- CUDA from Python: `alouette.cuda_available()`/`cuda_capabilities()` are
  query-only; call `alouette.configure_cuda(allow_shared=...)` after MPI is up
  and **before** `alouette.init()` for explicit placement; then pass
  `device="cuda"` to `Solver`/`BoundaryPoreSolver`. On CUDA there is no live
  numpy view of a periodic solver field: use `snapshot(a)`; boundary-pore
  `field()` is always an owned copy.
- Never hand Python a raw device pointer; use the bound accessors.

## 6. Inputs

- **Free energies:** drop a JSON in `free_energies/` and rebuild; CMake globs
  the directory and regenerates the model registry. Validate without building
  with `python3 tools/codegen_free_energy.py free_energies/<name>.json --check`.
  The codegen output is pinned by sha256
  (`scripts/check_codegen_baseline.sh`); an intended change re-records the
  baseline with `--update` and says why in the commit.
- **Params JSON:** `fission_gas_run` and `pore_migration_run` take a params
  JSON; see `examples/15_fission_gas` and `examples/16_pore_migration` for
  complete, provenance-labelled files.
- **Voxel microstructures:** `read_structure` (VTK legacy, Mérope semantics)
  and `read_png_gray` (grayscale label image), `PhaseMap`, then
  `ThermalCell`/cell solvers. Formats and refusals are specified in
  `DESIGN_VOXEL_INPUT.md`.

## 7. Outputs, inspection, restart

Each run writes an `out_*` directory (gitignored; never overwrite):

- `.vti` serial or `.pvti` mosaic + per-rank `.vti` pieces, plus one `.pvd`
  collector. ASCII `.vti` only; `.pvti` pieces share one point layer.
- fields registered with `OutputSeries::add` / `add_derived`; the boundary
  drivers write `phi/T/psi/rho` frames.
- `diagnostics.csv` for the pore drivers (time, centroid, area, residuals,
  latent heat, heat balance, potential budget, Newton/FGMRES counts, step wall).
- `run_manifest.json` (resolved settings; not a reproducible-build
  certificate), and for boundary initialization `initialization.json`.
- `checkpoint.h5`: one parallel-HDF5 file. Boundary-pore checkpoints carry all
  seven fields plus time and a full physics/control fingerprint; loads are
  transactional and refuse mismatched identity before mutating state.

Inspect:

```bash
./scripts/verify_vti.sh out                 # the REAL VTK reader, not a text scan
paraview out/spinodal_ch.pvd
scripts/pore_joint_report.py out_boundary_pore --no-reflect   # full-pore contour metrics
scripts/compare_pore_joint_checkpoints.py a/checkpoint.h5 b/checkpoint.h5
h5dump -H out/state.h5                       # spack env ships h5dump
```

Restart requires matching model/physics/scheme/timestep identity unless an
explicit `--restart-allow-*` permission applies; ABM history reset is a separate
acknowledged policy. Boundary-pore restart: use the same grid/model/controls
and a **new** output directory; never repeat `--prepare-heat` on restart.

## 8. Parallel and GPU notes

- Periodic 2D rank ceiling: `np <= min(Nx, Ny)`; 3D is `np <= min(Ny·Nz,
  Nx·Nz, Nx·Ny)` (heFFTe reshape bound; `docs/HEFFTE_LIMITATION.md`). Never let
  a decomposition create an empty pencil.
- Always `OMP_NUM_THREADS=1` under `mpirun`; Kokkos' OpenMP backend otherwise
  spawns `nproc` threads in every rank.
- The distributed writers need a one-axis split for `.pvti`; a two-axis 3D
  decomposition currently refuses rather than writing a mosaic with a hole.
- CUDA: build `build-gpu` with `ALOUETTE_WITH_GPU=ON`, select explicitly
  (`--execution cuda` / `device="cuda"`), keep Host as default. Qualified
  surfaces on one GV100 are the periodic G8–G10 families and the
  mixed-boundary `JointTest6`/Example 18 G12 path (see
  `docs/evidence/gpu_2026-11-18/`). Multi-rank on one GPU is a shared-device
  correctness mode only. MGIS rejects CUDA. No multi-GPU/inter-node claim.

## 9. Tests and developer checks

```bash
cmake --build build --target run-ctest                 # default two-phase suite
ctest --test-dir build -R '^bc\.' --output-on-failure  # focused family
ctest --test-dir build-gpu -R '^gpu\.bc_' --output-on-failure
./scripts/check_docs.sh                                # Doxygen warning-clean
git diff --check && git ls-files '*.cpp' '*.hpp'       # must be empty
python3 tools/codegen_free_energy.py free_energies/<name>.json --check
```

MPI-labelled ctest entries run sequentially by default in `run-ctest`; adding an
MPI test means adding `LABELS mpi`. GPU entries use `RESOURCE_LOCK alouette_gpu`
and must not run concurrently with other GPU jobs. Examples have
`examples.python_smoke` as a rot alarm, not a physics check.

## 10. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Hang under `mpirun` | A rank-local throw before a collective, or a collective called inside `if (rank==0)`. Use `core::collective_failure`/`collective_guard`; every rank must call collectives. |
| Slow/oversubscribed MPI run | Forgot `OMP_NUM_THREADS=1`; Kokkos spawns threads per rank. |
| `np` refusal | Periodic 2D `np<=min(Nx,Ny)`; boundary grid `np<=min(nx,ny)`; empty pencils are not transformable. |
| Unknown model / CLI flag | Model registry is generated from `free_energies/`; run `alouette --help`; numeric flags refuse trailing junk. |
| Output directory refused | Examples never overwrite; choose a new `--out`. |
| Restart refused | Fingerprint mismatch (model, grid, dt, scheme, controls). Boundary checkpoints also carry all histories; pre-Schur files only load with the documented original settings. |
| CUDA refused | Build is `ALOUETTE_WITH_GPU=OFF`, no device, or the surface is not in the qualified list; check `alouette.cuda_capabilities()` / build configuration. |
| VTK reader rejects output | Always verify with `scripts/verify_vti.sh`; `.pvti` pieces must share one layer and use bare relative filenames. |
| Codegen changed unexpectedly | `codegen.baseline_identical` failed; an intended change must re-record `tests/reference/codegen_baseline.txt` with `--update` and a reason in the commit. |
