# Alouette user manual

This is the workflow reference for running Alouette. For the equations and
discretizations, see the [theory manual](THEORY_ALOUETTE.md). For individual
drivers, start with the [runnable examples](../examples/README.md).

## 1. Select the workflow

| Goal | Use | Do not confuse it with |
|---|---|---|
| Evolve a periodic microstructure | `phase_field_run`, Python `Solver`, or a periodic example | A box with imposed face values |
| Run a coupled multiphysics workflow | `alouette run <config.json>`, `Problem`/`Coupling` C++ API, or Example 16 | Hard-coding parameter overrides into compiled v1 models |
| Run a coupled SI fission-gas model | `fission_gas_run`, example 15 | Periodic thermal profiles have different boundary semantics |
| Measure effective material properties | `thermal_cell`, `mechanics_cell`, `effective_properties`, or Python `ThermalCell` | Advancing the microstructure inside the cell solve |

Use the model's units throughout. Generated examples usually use
nondimensional parameters; the fission-gas application example
uses SI. Keep a copy of the inputs, the actual command, and the resolved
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
| Host FFT backend | `./configureAlouette.sh build -- -DALOUETTE_HOST_FFT_BACKEND=FFTW` | Direct host transforms default to the vendored PocketFFT header; this flag restores the FFTW direct path. Independent of heFFTe's own CPU backend — see `docs/THEORY_FFT.md` §6. |
| FFTW-free build | `./configureAlouette.sh build-stock --nofftw` | One-command FFTW-free configure: selects the matching heFFTe (the env's own when it is already `~fftw`, otherwise an installed `~fftw` heFFTe discovered in the spack store, preferring AVX-512 stock) — no libfftw3 linked, periodic path on heFFTe stock. |
| FFTW opt-in build | `./configureAlouette.sh build-fftw --fftw=on` | Opts in (`ALOUETTE_ALLOW_FFTW=ON`) and selects the matching `+fftw` heFFTe the same way (env's own when it carries FFTW, else store discovery). Binaries link GPL-2.0-or-later FFTW3 — see NOTICE. Without either flag, `ALOUETTE_ALLOW_FFTW` defaults OFF and a configure against an FFTW-carrying heFFTe fails with opt-in instructions. |

The wrapper passes arguments after `--` to CMake. Reconfigure when adding a
target or changing build options. `cmake --build build --target run-ctest`
runs the two-phase suite; for a focused check use, for example,
`ctest --test-dir build -R '^bc\.' --output-on-failure`.

`m2.strong_scale` checks the MPI world size and final energy at 1, 2, 4 and
8 ranks on a fixed 256×256 grid. It reports the median of five 40-step
windows, using the slowest rank in each window. Timing targets are advisory
on shared machines. To require 1.3× speedup at two ranks and 1.8× at four
relative to one rank, run on dedicated cores:

```bash
ALOUETTE_STRICT_SCALING=1 ctest --test-dir build -R '^m2\.strong_scale$' -V
```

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
run inputs such as `grid` and `initialCondition`. For 3D, use `Nz` and `Lz`
in the grid declaration. Changing a compiled physical parameter, field list
or energy formula requires a rebuild; it is not a run-time override. To add
one, follow [Example 10](../examples/10_new_free_energy/README.md), validate
the declaration with `python tools/codegen_free_energy.py path.json --check`,
put it in `free_energies/`, and rebuild. `alouette.modelNames()` lists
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
gradient contribution to the total energy. `workloadReport()` / `--report` /
`--report-only` counts solver-owned host buffers and per-step FFT transform
counts as a lower bound (excluding heFFTe workspace, MPI buffers, allocator
overhead, I/O staging, and model-owned storage; host-only, not an
allocation-free dry run).

Integer and floating CLI flags (`--steps`, `--snapshot-every`,
`--checkpoint-every`, `--seed`, `--dt`) use strict, locale-independent
whole-token parsing. Invalid numbers or an unknown `--format` token cause
exit `2` before output directories or manifests are created. `--help` and
`--version` exit `0` before MPI/Kokkos initialization.
`runManifest.json` (schema `alouette-run-manifest` v1) is written collectively
with `driver.status="configured"` and updated atomically to `"completed"` on
finish; it records resolved configuration and build provenance, not a
checkpoint or reproducible-build certificate.

Both periodic CLI drivers also accept `--format ascii|binary|hdf5` (default
`ascii`). `ascii` and `binary` write `.vti` frames (`.pvti` pieces under MPI)
indexed by `.pvd`; `binary` uses inline base64 with UInt64 length headers.
`hdf5` writes collective `.h5` frames indexed by `.xmf` (XDMF 3.0). The selected
token is added as `driver.output_format` in `runManifest.json`; the manifest
schema/version and existing keys are unchanged. Invalid or missing values exit
2 before output directories are created. The fission-gas JSON `output` block is
unchanged.

Use the dedicated commands for SI application models:

```bash
./build/src/alouette fission_gas_run --help
./build/examples/fission_gas
```

The command takes a model-specific `--params` JSON, not a free-energy
declaration. The [fission-gas](../examples/15_fission_gas/README.md) example
explains the coefficients and initialization. For a CLI fixture see
[`scripts/check_fission_gas_cli.sh`](../scripts/check_fission_gas_cli.sh).
The example timesteps and windows are purpose-specific; do not extrapolate
a short machinery demonstration into a validated physical rate or mesh-converged prediction.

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
    solver.setField(0, c[None, :, :])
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
| Periodic `setField(a, array)` | Same global `(Nz, Ny, Nx)` array on every rank; `Nz=1` in 2D |
| Periodic `setFieldLocal(a, array)` | Local `(lnz, lny, lnx)` only; calculate coordinates using `localX0()`, `localY0()`, `localZ0()` |
| Periodic `field(a)` / `snapshot(a)` | `field` is a live local **Host** view and refuses CUDA; `snapshot` is an owned local copy |
| Mixed-boundary `FieldState.setFieldLocal(name, values)` | Register the field with `addField(name)` first. Use `(1, grid.localNy(), grid.localNx())` arrays and `grid.localX0()`, `grid.localY0()` for cell-centre coordinates. |
| Mixed-boundary `FieldState.fieldSnapshot(name)` | Owned local NumPy copy on either backend. Pass `previous=True` to read the previous values of a field with history. |
| `gather(...)` | Explicit global array on rank zero, `None` elsewhere; collective and requires global memory on root |

Python `OutputSeries` has the exact signature
`OutputSeries(directory, label, solver, format="ascii", append=False,
restart_time=float("nan"))`. `format=` accepts the same exact tokens:
`"ascii"` (the default), `"binary"`, or `"hdf5"`; omitting the trailing
keywords preserves the legacy construction and ASCII bytes, and invalid
`format` values raise `ValueError` before creating the requested directory.
ASCII/binary frames use `.vti` (or `.pvti` under MPI) and `.pvd`; HDF5 uses
`.h5` and `.xmf`. Construction and frame writes are collective on every
rank.

`append=False` (the default) truncates/resets an existing collector and
ignores `restart_time`. With `append=True`, a missing collector starts a new
series and a structurally valid empty collector resumes at frame zero; a
finite `restart_time` drops prior entries with `time >= restart_time`, while
non-finite values (NaN, inf) impose no cutoff. The resumed frame index is
broadcast to every rank, and `frameCount()` is the next frame index. An
arbitrary or truncated existing collector is refused **before** any
truncation: the file bytes remain unchanged and the failure is coordinated
across all MPI ranks (no hang, no partial rewrite). Default construction and
explicit `append=False, restart_time=NaN` produce identical ASCII frame and
collector bytes, and identical decoded binary/HDF5 values and collector
entries; raw `.h5` container bytes are timing-dependent (HDF5 object track
times), so raw `.h5` byte stability is not claimed.

Use `OutputSeries.addDerived("mu", model)` when the **model supplies**
that derived field (for instance `gp_fixture`). Derived arrays are recomputed
when the frame is written; a caller-owned buffer updated on a different
schedule can silently show stale values.

`alouette.init()` initializes MPI and Kokkos; do not wrap it in a root-only
guard. If mpi4py already owns MPI, Alouette borrows it. `finalize()` refuses
while runtime-owning objects or their views remain alive; an owned teardown
cannot be followed by another initialization in the same process. See
[Example 11](../examples/11_python_bindings/README.md).

The periodic `Solver` defaults to `scheme="stabilized"` and `device="host"`;
`scheme="abm"` opts into ABM, and `scheme="imex_bdf2"` opts into the
variable-step second-order stabilized IMEX-BDF2 scheme (ARS(2,2,2) startup +
embedded zero-extra-FFT error estimate). On `scheme="imex_bdf2"`, `Solver`
exposes `hasErrorEstimate()`, `normalizedError(rtol, atol)`,
`lastFieldErrorRms()`, `lastFieldScaleRms()`, `lastUpdateFinite()`,
`hasHistory()`, `previousDt()`, `maxStepRatio()`, and `setMaxStepRatio(ratio)`
(calling IMEX-BDF2 controls on another scheme raises `RuntimeError` containing
`scheme="imex_bdf2"`). For adaptive stepping, use `AdaptiveTimeOptions`,
`AdaptiveTimeController` (`stepAdaptive`, `advanceTo`), and
`AdaptiveCoupling` (`stepAdaptive`, `advanceTo` over `StaggeredCoupling` or
`PicardCoupling`). In `alouette run`, set `"scheme": "ImexBdf2"` on a
`spectral_evolution` problem and supply `"coupling.tEnd"` plus
`"coupling.adaptive"` (with optional `rtol`, `atol`, `dtMin`, `dtMax`, `safety`,
`minShrink`, `maxGrowth`, `rejectShrink`, `deadbandLow`, `deadbandHigh`,
`maxRejections`, `maxSteps`, `usePi`); `runManifest.json` records the adaptive
step summary under `coupling.adaptive`.

**Dealiasing policies and spectral-tail diagnostics.** Periodic solvers default
to `two_thirds` (`legacy_two_thirds_v1`) and also support `none`, `half_band`
(`half_band_v1`, exact for cubic terms via `4|m| < N`), and `padded`
(`padded_2x_v1`, 2× zero-padded pseudospectral evaluation). Configure them via
`setDealiasingPolicy(...)` / `dealiasingPolicy()` (C++ and Python),
`"dealiasingPolicy"` in `SpectralEvolutionProblem` / `alouette run`
`integratorParams`, or `SpectralFilter::HalfBand` on `SpectralOperators`.
For example, set `"integratorParams": {"dealiasingPolicy": "padded"}` on
the spectral problem, or call `solver.setDealiasingPolicy("padded")` in
Python. In C++ pass `DealiasingPolicy::Padded`. Make the same choice on
every rank. Padding doubles each nontrivial axis and drops even-grid Nyquist
planes for nonlinear evaluation. The solver retains its padded buffers for
reuse even after switching away.

Changing the policy clears ABM and IMEX-BDF2 history; selecting the current
policy again preserves it. The legacy `setDealiasing(true)` selects
`two_thirds`, not the previous policy. Checkpoints record the active policy
and refuse filter mismatches on restart.
Use `spectralDiagnostics(field_index)` (C++ and Python) to inspect collective
Parseval energy, top-1/3 and half-band tail ratios, Nyquist energy, and
finiteness.

**Thermal thin-interface controls.** `ThermalPhaseField` accepts
`interpolation="cubic"` (default) or `interpolation="quintic"` (C++
`ThermalInterpolation::Quintic`), and exposes `interfaceWidth()`,
`effectiveKineticCoeff()`, `thinInterfaceConstant(alpha_ratio, interpolation)`,
and `thinInterfaceMobility(...)` for sharp-interface Stefan calibration.

The six ABM controls are
`setPredictorOrder(order)` / `predictorOrder()`,
`setCorrectorOrder(order)` / `correctorOrder()`, and
`setCorrectorSteps(steps)` / `correctorSteps()`. Defaults are predictor
order 2, corrector order 2, and 0 corrector steps; orders must be in `1..5`
and steps `>= 0`. Invalid values raise `ValueError` without changing the
current values, and every control on a non-ABM scheme raises `RuntimeError`
containing `scheme="abm"`. Validation, history, and checkpoint policy remain
in C++. A checkpoint records scheme and filter. Python
`loadCheckpoint` returns stored integration settings and flags for any
permitted change. `allow_timestep_change`, `allow_history_reset`, and
`allow_unverified_integration` are separate permissions. The last accepts
legacy files **missing** integration metadata only after you independently
verify the settings; it cannot override a recorded mismatch.
For ABM, leave `allow_history_reset`
false to restore compatible saved history. Setting it true starts from AB1
even when history is available. Missing history or a change in timestep or
substeps requires this reset; a timestep or substep change also requires
`allow_timestep_change`.

For IMEX-BDF2, `allow_timestep_change=True` retains the caller's `dt` and
substeps while restoring both saved history slots. The next update uses
ARS(2,2,2) startup if the new inner step exceeds `maxStepRatio()` times
the previous one. Set `allow_history_reset=True` to discard history and
restart with ARS(2,2,2); this is required if history was not saved.

The output-resume arguments and ABM controls above are the Track C C1 slice.
C1 changes neither the GIL policy (the GIL remains held through `step()`,
`lyapunov()`, and `write()`) nor any other Track C slice.

## 6. Homogenization and voxel data

```bash
./build/examples/thermal_cell
./build/examples/mechanics_cell
./build/examples/effective_properties --help
```

1. For [thermal homogenization](../examples/12_thermal_cell/README.md), supply
   a periodic voxel cell or use the built-in fixture. Mérope VTK legacy and
   grayscale or indexed PNG inputs carry **phase IDs**, not conductivities. Map each ID
   with `PhaseMap` to its conductivity; check dimensions, spacing and phase
   fractions before solving. The Python thermal binding exposes
   `readStructure`, `readPngGray`, and `ThermalCell`; the cell accepts
   `device="cuda"` in a GPU build (see below).
2. Sweep unit loads and record one effective-tensor **column per load**. Report
   the residual and iteration count for each column. Compare an aligned
   laminate to arithmetic (parallel) and harmonic (normal) limits.
3. For elastic response, follow the [mechanics example](../examples/13_mechanics_cell/README.md)
   or its [Python driver](../examples/13_mechanics_cell/mechanics_cell.py).
   The driver constructs an `IsotropicLaw` and calls
   `MechanicsCell.effectiveStiffness()`. Optional MFront/MGIS laws require
   the MGIS Host tree.
4. Use [Example 14](../examples/14_effective_properties/README.md) to map phase
   snapshots to properties either in-process or from checkpoints. Give the
   map the actual coexistence values of your model. A phase field ranging
   between `−1` and `+1` is not a `[0,1]` fraction.

Mérope VTK legacy files use node-count `DIMENSIONS = voxels + 1`, `CELL_DATA`
counts, big-endian binary or ASCII payloads, and x-fastest order.
`readPngGray` accepts grayscale (1/2/4/8/16-bit) and indexed (1/2/4/8-bit)
PNGs. The raw sample or palette index is the phase ID, without rescaling
or color lookup. Unmapped IDs throw. See
[homogenization theory](THEORY_HOMOGENIZATION.md) for formats, load
conventions, and limitations of the cell solvers.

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
CUDA fields with explicit `Field::readHost()`/`copyFrom()` access, not
Host pointers. In Python, `ThermalCell(..., device="cuda")` uploads the
replicated global lambda once per rank; use `gradientSnapshot(axis)` and
`setGradient(axis, values)` instead of a live view on CUDA. MGIS laws and
`solveNewton()` remain Host-only. The thermal face precompute still
requires one split axis at most; the current test scope is summarized in
[the documentation index](README.md#current-scope-and-evidence).

## 7. MPI, CUDA and output conventions

- **MPI:** Start with `OMP_NUM_THREADS=1 mpirun -np 4 ...`. Every rank makes
  the collective calls (`step`, `gather`, `lyapunov`, checkpoint I/O, frame
  writes). Guard printing and the use of results—not the calls themselves.
- **Periodic rank limit:** Set `X=Nx` for `c2c`, `X=floor(Nx/2)+1` for `r2c`.
  The reshape bound is `np ≤ min(Ny*Nz, X*Nz, X*Ny)`; in 2D this is
  `min(Ny,X)`. Mixed-boundary grids instead require `np ≤ min(nx,ny)`.
  These are legal-layout constraints, not recommended job sizes.
- **Periodic GPU execution:** Use `Solver(..., device="device")`
  (or `"cuda"`) for qualified periodic models, or `--execution device` (alias
  `--execution cuda`) on `phase_field_run` and `fission_gas_run`.
  `deviceCapabilities()` (alias `cuda_capabilities()`) queries availability
  without selecting a GPU. For explicit distributed Python placement, bring
  up MPI (e.g. through mpi4py), call `configureDevice(...)` (alias
  `configureCuda(...)`) collectively, then call `alouette.init()`.
- **Distributed GPU:** Shared-device multi-rank runs are correctness checks.
  For periodic heFFTe transposes and mixed-boundary GPU transposes/physical face
  exchanges, the default MPI policy stages through Host (`staged`);
  `transport="aware"` (CLI `--device-transport aware`, alias `--cuda-transport aware`)
  uses GPU-aware MPI. Do not infer multi-GPU scaling.
- **Files:** Use a fresh output directory; not all frontends protect existing
  files. `.pvd` indexes ASCII/binary VTK series; `.vti` stores serial frames and
  `.pvti` indexes distributed pieces. `.xmf` indexes collective HDF5 `.h5`
  frames. Supported one- and two-axis pieces overlap on boundary layers; use
  the VTK reader instead of concatenating arrays and double-counting cells.
  HDF5 checkpoints are for restart; HDF5/XDMF snapshot series are for analysis.
- **Provenance:** `runManifest.json`, where emitted, records resolved
  inputs, including the CLI-selected `driver.output_format`, not a
  reproducible-build certificate.

## 8. Troubleshooting and checking results

| Symptom | First check |
|---|---|
| `import alouette` fails or loads an old build | Source `envAlouette.sh` with the intended tree; check `python -c 'import alouette; print(alouette.__file__)'`. |
| CUDA refused | Check the build and device visibility, then the model and frontend support in [the documentation index](README.md#current-scope-and-evidence). |
| MPI hangs or every process reports rank zero | Check launcher/library consistency and whether all ranks enter the same collective calls. |
| VTK loads pieces but the image has seams | Open the `.pvti` or `.pvd` collector and use `scripts/verify_vti.sh`; confirm coverage and shared layers. |
| Restart refused | Compare resolved physics, grid, scheme/filter, and timestep; do not edit the fingerprint to force acceptance. |
| Newton/PCG fails or the field becomes nonfinite | Keep the last accepted checkpoint and log. Reproduce on a short segment and check initial state, physical coefficients, mesh/step resolution and true residual before changing tolerances. |
| Unexpected movement or effective property | Check SI vs nondimensional inputs, initial/boundary coordinates, phase-ID mapping and observable definitions. Repeat a refinement comparison at the same physical time. |

Start with a small check before a long run, inspect model-appropriate
balances, and compare solver time separately from end-to-end time. Open the
[verification and evidence index](README.md) before citing a performance or
physical validation claim.

## 9. Composable multiphysics, unified CLI, and plugins

In addition to the dedicated `phase_field_run` and `fission_gas_run` drivers
(which remain supported), Alouette provides a composable MFEM/MGIS-style layer
and a unified declarative CLI. See
[Example 16](../examples/16_composable_multiphysics/README.md) for runnable
C++, CLI, Python, and out-of-tree plugin demonstrations.

### 9.1 Unified `alouette run` CLI and discovery

```bash
./build/src/alouette --list-physics
./build/src/alouette --describe spinodal_ch
./build/src/alouette run examples/16_composable_multiphysics/config.json --dry-run
OMP_NUM_THREADS=1 ./build/src/alouette run \
  examples/16_composable_multiphysics/config.json --set coupling.steps=10
```

| Flag | Purpose |
|---|---|
| `--set <key.path=value>` | Repeatable dotted JSON override applied before validation |
| `--dry-run` | Validate config, fields, problems, and outputs without stepping or creating directories |
| `--execution host\|device\|cuda` | Select execution backend (default `host`) |
| `--jit` | Opt in to compiling inline `jit_spec` physics definitions into the local plugin cache |
| `--restart <file.h5>` | Restart `FieldState` from a parallel HDF5 checkpoint before stepping |
| `--list-physics` | List built-in, generated, and registered physics models |
| `--describe <name>` | Emit canonical JSON metadata (fields, capabilities, fingerprint) for a physics model |

`alouette run` reads `name`, `parameters`, `domain` (`periodic` or
`boundary_2d`), `fields`, `problems` (`spectral_evolution`,
`boundary_evolution`, `steady_conduction`, or `homogenization`), `coupling`
(`staggered` or `picard`), and `outputs` (`vti`, `checkpoint`, `csv`).

#### Runtime equations for periodic evolution

[Example 17](../examples/17_composable_equations/README.md) pairs direct C++
builders with two executable JSON files and a Python driver. Start with
`alouette run examples/17_composable_equations/driven.json --dry-run`.
Dry-run may construct grids and plans; it does not advance time or write output.

Use `problems[i].model.equationSystem` **instead of** a named model, plugin
or `jit_spec`. This is a versioned runtime description, not a Schema v2
code generator input. The system's `fields` declare layouts and roles; the
outer `fields` object owns initial conditions and history. Bind by name, not
by array position. Input fields are read but not advanced by the equation.
Define expression constants locally in `equationSystem.parameters`. For
example, `--set problems.0.model.equationSystem.parameters.rate=0.04`
overrides the existing scalar used by the driven reaction.

To rename a state field, give the problem a complete map, for example
`"fields": {"T": "temperature", "c": "composition"}`. Both values must
name distinct entries in the outer `fields` object. Positional lists are
not accepted for runtime equations. `outputs.vti.initial: true` adds a
snapshot at the starting time without consuming a periodic output slot.

Equation checkpoints require exactly one assembled spectral problem and no
other field writer. `StabilizedSemiImplicit` uses `equationProblemVersion: 1`;
`AdamsBashforthMoulton` and `ImexBdf2` use version 2. Both multistep schemes
store history in the `abm_history` group of `alouette_field_state` v2.
ABM continuation requires matching inner step spacing (`dt/substeps`).
IMEX-BDF2 saves the previous step size with the previous state and explicit
term; `maxStepRatio` is part of the problem identity.
On restart, **input fields come from the new configuration**, not the checkpoint.
A changed equation or mapping is rejected before replacing the evolved state.
Dry-run validates the checkpoint configuration but does not open a restart file.

`cahn_hilliard` expands into RHS contributions, **not** an additional time
derivative. The symmetric double well is `scale × (c²−1)²/4`. A separate
`reaction` contributes directly, outside the Laplacian. Compare the resolved
physics definition in `runManifest.json` rather than the spelling or order
of the input JSON.

See [Runtime.h](../include/alouette/equations/Runtime.h) for version 1
term names, coefficients, derived expressions and bulk laws. The thermal
and grand-potential system factories are available in C++ and Python;
they are not RHS shorthands in JSON v1.

In Python, inside an active `alouette.session()`, pass the inner object to
the same converter:

```python
system = alouette.equationSystemFromJson(json.dumps(problem["model"]["equationSystem"]))
model = alouette.assembleSpectral(system)
solver = alouette.Solver(grid, model, 0.01)
solver.setField(model.fieldSlot("c"), initial_c)
solver.setField(model.fieldSlot("T"), temperature)
solver.step()
result = solver.gather(model.fieldSlot("c"))
```

Run this in a function so the solver is released before session teardown.
Every rank calls `gather`; only rank zero receives the `(Nz, Ny, Nx)` array.

#### Indexed fields and uniform barriers

The spectral equation system accepts up to **64 fields**, counting both
evolved fields and inputs. This inner `equationSystem` defines 30 Allen–Cahn
equations sharing one uniform barrier:

```json
{
  "version": 1,
  "name": "grains",
  "energyPolicy": "dissipation",
  "fields": [
    {"for": {"i": [0, 29]}, "name": "phi_{i}", "layout": "nonconserved",
     "stabilization": 25.0, "gradientCoeff": 0.1}
  ],
  "bulkLaws": [
    {"id": "B", "kind": "multi_phase_barrier", "fields": ["phi_{0..29}"],
     "scale": 1.0, "gamma": 2.0}
  ],
  "equations": [
    {"for": {"i": [0, 29]}, "target": "phi_{i}",
     "rhs": [{"kind": "allen_cahn", "mobility": 5.0, "kappa": 0.1, "bulkLaw": "B"}]}
  ]
}
```

`for` expands entries in `fields` and `equations` in ascending order.
The range notation in `fields` lists of named or inline bulk laws also
works in RHS `deps` lists. In a derived or RHS `expr`, use
`sum(i=0..3: phi_{i}*phi_{i})` to add four squared fields. Sums cannot
nest. Each expression still has a **16-variable limit**; use a bulk law
rather than a single scalar expression for the 30-field barrier.

All bounds are inclusive integers from 0 to 1,000,000. The start must not
exceed the end. Expansion precedes model validation; `normalizeEquationJson`
returns the expanded form. The outer initial conditions are not expanded.

The runtime barrier uses one `gamma` for every pair. The separate C++
`MultiPhaseBarrier` with a pair-specific interaction matrix still supports
at most eight phases.

#### Runtime equations for 2D mixed-boundary FV

For 2D non-periodic Cartesian domains (`domain.kind: "boundary_2d"`), a
scalar subset of `EquationSystem` lowers to `BoundaryEvolutionProblem` via
`lowerBoundaryFv` and `assembleBoundaryFv`:

```text
C * dt(u) = div(D grad u) + Q
```

Unlike the spectral path, `C`, `D`, and `Q` keep their **original,
un-normalized** values (`setMassScale(C)`, `setDiffusivity(D)` or lagged
`setDiffusivityFn(D(u^n))`, and `setReaction(ConstantCoefficient(Q))`) so
harmonic interior face conductances, the SPD operator contract, and PCG
tolerances are preserved. All four domain faces must be covered by explicit
boundary conditions with matching kind (`Insulated` or `Dirichlet`) per axis.
Specify each face exactly once. The assembled FV solver supports one constant
Dirichlet value per face, not spatial or temporal expressions. For example,
use `"x": [0.0, 1.0]` without also specifying `"xmin"` or `"xmax"`.

The published capability table (source of truth:
`boundaryFvCapabilityTable()` in
[BoundaryFvLowering.h](../include/alouette/assembly/BoundaryFvLowering.h)) is:

| Feature | Status | Lowering / rationale |
|---|---|---|
| Scalar target count | supported | Exactly one evolved scalar field (no frozen inputs) |
| Time coefficient `C > 0` | supported | Mapped un-normalized to `BoundaryEvolutionProblem::setMassScale(C)` |
| Self diffusion `+D * lap(u)` | supported | Mapped un-normalized to `setDiffusivity(D)` with `D >= 0` and harmonic faces |
| Conservative transport `+div(D(u) grad u)` | supported | Constant `D >= 0` summed into `setDiffusivity(D)`; target-only lagged `D(u^n) >= 0` (including expression derived values of `u`) mapped to `setDiffusivityFn`; reference split must be zero |
| Constant reaction/source `+Q` | supported | Constant expressions (and constant derived values) mapped un-normalized to `setReaction(ConstantCoefficient(Q))` |
| Prescribed source `Coefficient` | supported | Opt-in C++ assembly option added to any constant reaction |
| Explicit boundary conditions | supported | Declare each face exactly once, with matching kinds per axis: `Insulated` or constant `Dirichlet`. `SteadyConductionProblem` stays distinct |
| Execution & residency | host-only | Host-only C++ diffusivity callbacks (`setDiffusivityFn`) and lowered lagged target-state expressions run on Host slabs; constant-diffusivity FV evolution supports resident Device execution when built with `ALOUETTE_WITH_GPU=ON` |
| State-dependent reaction `r(u)` | refused | Not representable by `BoundaryEvolutionProblem::setReaction(Coefficient)` |
| Frozen inputs / multi-field coupling | refused | `setDiffusivityFn` takes only the scalar target value; extra read names do not supply a general coupled evaluator |
| Biharmonic / Cahn-Hilliard / Allen-Cahn / GP | refused | Fourth-order, scaled-Laplacian, bulk-derivative, and grand-potential operators are outside the 2D FV subset |
| Periodic spectral flags & energy laws | refused | Nonzero stabilization, `gradient_coeff`, transport reference, `bulkLaws`, non-`None` `energyPolicy`, and periodic `solver_params` keys are refused |
| 3D / periodic domain | refused | `BoundaryGrid` is strictly 2D non-periodic Cartesian |
| Finite-element / SLOTH FE routing | out-of-scope | Alouette is not an FE solver; SLOTH must not route FE problems through this 2D FV backend |

**Transfer boundary and scope.** `boundary_evolution` supports resident Host
and Device execution (`ALOUETTE_WITH_GPU=ON`, requiring Device-resident
`FieldState` with zero silent Host staging) for constant diffusivity (both
direct and `model.equationSystem` lowering) and direct portable 1-var
`setDiffusivityExpr(ScalarExpr)` `D(u^n)`. Host-only `setDiffusivityFn`
callbacks and lowered lagged target-state `D(u^n)` remain Host-only and refuse
Device execution (`device` or `cuda`). Copying fields through Host buffers does
not constitute a Device solve. `steady_conduction` (`SteadyConductionProblem`)
has a separate Device solver in GPU builds, with Host staging for inputs and
results. Alouette is **not** a finite-element solver, and SLOTH must **not**
route finite-element problems through this 2D FV backend.

In `alouette run`, pair `domain.kind: "boundary_2d"` with a
`boundary_evolution` problem supplying `model.equationSystem` (instead of
explicit `diffusivity`/`mass_scale`/`reaction` keys) and explicit `bcs`:

```json
{
  "name": "mixed_bc_heat",
  "domain": {"kind": "boundary_2d", "nx": 16, "ny": 16, "lx": 1.0, "ly": 1.0},
  "fields": {
    "T": {"history": true, "initialCondition": {"kind": "uniform", "value": 0.0}}
  },
  "problems": [{
    "kind": "boundary_evolution",
    "name": "heat",
    "model": {"equationSystem": {
      "version": 1,
      "name": "heat_2d",
      "fields": [{"name": "T", "role": "evolved", "layout": "nonconserved"}],
      "equations": [{"target": "T", "timeCoefficient": 2.0, "rhs": [
        {"kind": "self_diffusion", "coefficient": 0.5},
        {"kind": "reaction", "expr": "1.0"}
      ]}]
    }},
    "bcs": {"x": [0.0, 1.0], "y": "insulated"},
    "solver_params": {"max_iter": 200, "rtol": 1e-10, "atol": 1e-12}
  }],
  "coupling": {"scheme": "staggered", "dt": 0.05, "steps": 4},
  "outputs": {"dir": "out_mixed_bc", "vti": {"every": 1, "initial": true}}
}
```

In Python, inspect the plan with `lowerBoundaryFv` and construct the problem
with `assembleBoundaryFv` inside `alouette.session()`:

```python
with alouette.session():
    grid = alouette.BoundaryGrid(16, 16, 1.0, 1.0)
    state = alouette.FieldState(grid)
    state.addField("T")
    bcs = [
        alouette.BoundaryCondition.dirichlet(alouette.BoundarySide.XMin, 0.0),
        alouette.BoundaryCondition.dirichlet(alouette.BoundarySide.XMax, 1.0),
        alouette.BoundaryCondition.insulated(alouette.BoundarySide.YBoth),
    ]
    system = alouette.equationSystemFromJson(json.dumps(eq_json))
    plan = alouette.lowerBoundaryFv(system)
    prob = alouette.assembleBoundaryFv(system, grid, bcs)
    prob.initialize(state)
    prob.solve(state, 0.0, 0.05)
```

As with the periodic snippet above, run this inside a helper function (or
release `prob`, `state`, and `grid`) before exiting `alouette.session()`.

#### Execution, transport, and hardware capability matrix

The tables below summarize supported execution spaces, integrator/checkpoint
combinations, transfer boundaries, and qualification status for runtime
equations and composable solvers. Fresh qualification evidence comes from the
current test suite (CPU-only: `eq.host_{2d,3d}_qualification`; GPU builds:
`eq.device_2d_qualification`, `eq.device_3d_qualification`,
`eq.device_residency_{2d,3d}_qualification`, and
`eq.device_mpi_{2d,3d}_qualification`).

**Per-operator & lowering matrix**

| Surface / operators | Execution | Residency & boundary notes |
|---|---|---|
| Spectral runtime operators (`self_diffusion`, `biharmonic`, `reaction`, `scaled_laplacian`, `bulk_derivative`, `scaled_laplacian_bulk_derivative`, `transport`, `derived` expressions & laws, `allen_cahn`, `cahn_hilliard`, `double_well_zero_one`, `symmetric_double_well`, `multi_phase_barrier`) | Host + Device (portable Kokkos) | Resident warmed steps |
| Spectral C++/Python recipes (`thermalPhaseField`, constant/variable/multi-OP `grandPotential`) | Host + Device (portable Kokkos) | Warmed steps are resident. Assembled C++ models can evaluate `derivedField` on Device. Python stages the input fields on Host and returns an owned NumPy array. |
| 2D mixed-boundary FV lowering (`lowerBoundaryFv` / `assembleBoundaryFv`, `boundary_evolution`) | Host + resident Device for constant diffusivity (`ALOUETTE_WITH_GPU=ON`); Host-only for lowered lagged target-state `D(u^n)` | Device execution requires Device-resident `FieldState` (zero silent Host staging). Host-only `std::function` callbacks are refused on Device. |
| Direct `boundary_evolution` without equation lowering | Host + resident Device (`ALOUETTE_WITH_GPU=ON`) | Supports constant, `Coefficient`, and portable 1-var `setDiffusivityExpr(ScalarExpr)` on Device with zero bulk H2D/D2H transfers on warmed steps; `setDiffusivityFn` and Host `FieldState` are refused on Device. |
| 3D Cartesian FV prototype (`BoundaryGrid3D`, `FVOperator3D`) | Host-only constant-coefficient prototype (P5.4) | Six faces, non-wrapping z-slab MPI (`size <= nz`, `local_nz == 1` supported), steady all-Insulated null-space refusal. Transforms, variable coefficients, CLI/Python frontends, and Device support are deferred pending design review ([THEORY_ALOUETTE.md](THEORY_ALOUETTE.md#5-mixed-boundary-heat-conduction)). |
| `steady_conduction` (`SteadyConductionProblem`) | Host or Device | Device solve uses Host staging; not an end-to-end Device-resident path |
| Legacy arbitrary Host callbacks and MFront/MGIS (`materials/`) | Host-only | Explicit exemption; MGIS requires `ALOUETTE_WITH_MGIS=ON` |

**FFT kind, integrator & checkpoint matrix**

| Feature | Supported combinations / behavior | Refusals & limits |
|---|---|---|
| FFT kind × integrator | `R2C` (default) or `C2C` with `StabilizedSemiImplicit` (SSI), `AdamsBashforthMoulton` (ABM), or `ImexBdf2` | ABM supports repeated correctors and caches prescribed sources. Adaptive error estimates require IMEX-BDF2. |
| Direct solver HDF5 checkpoints (`saveCheckpoint` / `loadCheckpoint`) | SSI, ABM and IMEX-BDF2; Host↔Host, Device↔Device and Host↔Device | Incompatible model/options are refused transactionally. Changing step size requires permission; ABM also requires a history reset. |
| Problem `FieldState` checkpoints (`SpectralEvolutionProblem::saveStateCheckpoint` / `loadStateCheckpoint`) | Assembled SSI (problem version 1), ABM and IMEX-BDF2 (problem version 2). SSI and ABM support Host↔Host, Device↔Device and Host↔Device continuation. | Non-assembled models must use direct solver checkpoints. Active trials, stripped history, incompatible problem identity and non-finite payloads are refused before mutation. |
| `FieldState` HDF5 (`saveFieldStateH5` / `loadFieldStateH5`) | Writes `alouette_field_state` v2 (`cell_centered`, global origins, optional `abm_history`); reads v1 and v2 transactionally | Validates geometry, centering, origins, schema version (`1` or `2`), dataset shapes, and finiteness of all staged buffers before commit |
| `HomogenizationProblem` cadence restart | `stepCount()` / `setStepCount()` let callers persist and restore the accepted cadence counter via checkpoint `metrics` | Negative values or calls during an active trial are refused |
| Energy policy (`lyapunov()`) | Supported when an energy law is attached (`Dissipation` or `Diagnostic`) | Refused when `EnergyPolicy::None` (e.g., heat or reaction–diffusion) |

**Build, execution, transport & transfer boundaries**

| Dimension | Contract |
|---|---|
| CPU-only build (`ALOUETTE_WITH_GPU=OFF`) | Host only; `device` execution is refused cleanly; `host` + `aware` transport is refused cleanly |
| GPU build (`ALOUETTE_WITH_GPU=ON`) | `host` remains default; opt-in `device` (`"cuda"` is accepted as an input alias only; reporting uses `"host"` / `"device"`) |
| MPI transport (`DeviceTransport`) | `Staged` (default) vs `Aware` (requires verified GPU-aware MPI; refused on Host or non-GPU-aware MPI without silent downgrade) |
| Explicit transfer boundaries | Warmed, output-free, single-rank periodic steps perform **0** explicit full-field H2D/D2H transfers. Transfers can occur at initialization, host staging leases (`editHost`/`readHost`), Python snapshots and derived-field queries, output, checkpoints, and staged distributed MPI FFT/halo exchange. |

**Source portability vs hardware qualification**

| Category | Status | Scope & notes |
|---|---|---|
| Source portability | CUDA, HIP, SYCL (source-level) | Portable Kokkos kernels; vendor GPU APIs remain isolated inside `src/core/DeviceRuntime.cxx`, `src/fft/BatchedR2C.cxx`, and `src/fft/FieldFft.cxx` |
| Hardware-qualified | Single-GPU NVIDIA CUDA | Includes shared-GPU multi-rank MPI correctness. `cuda_arch` must match the installed GPU; `spack-gpu.yaml` defaults to `sm_70` (GV100) |
| Unqualified / out of scope | Not qualified | HIP/SYCL hardware execution, separate-device / multi-GPU / inter-node GPU scaling, `>=1024`-rank weak scaling, MGIS on GPU, and SLOTH GPU coupling |

### 9.2 Composable C++ API

- **Foundation (`include/alouette/core/`):** `Parameters` (typed hierarchical
  configuration), `ScalarExpr` (portable expression compiler for Host and
  Device), `Coefficient` (`ConstantCoefficient`, `ExprCoefficient`,
  `TanhCircleCoefficient`, `NoiseCoefficient`, combinators, `VoxelCoefficient`),
  and `FieldState` (named two-state `current`/`previous` storage with
  `update()`, `revert()`, and collective `checkFinite()`).
- **Problems & coupling (`include/alouette/problems/`):** `Problem` defines
  `reads()`, `writes()`, `initialize()`, `beginTrial()`, `solve()`, `update()`,
  and `revert()` (with default `last_report_` snapshot/restore on rollback).
  `SolveReport` records `converged`, `iterations`, `residual`, `tolerance`,
  `failing_problem`, and `metrics`. Concrete problems are
  `SpectralEvolutionProblem`, `BoundaryEvolutionProblem`,
  `SteadyConductionProblem`, and `HomogenizationProblem`.
  `StaggeredCoupling` and `PicardCoupling` expose `lastReport()` (updated on
  both accepted and rejected/thrown attempts), guard against non-finite
  residuals/norms, execute problems transactionally with collective failure
  rollback (restoring accepted fields, multistep history, tensor state, and
  `Problem::lastReport()`), and refuse non-convergence inside `alouette run`
  (recording `coupling.lastReport` in `runManifest.json` on completed runs).
- **Post-processing & persistence:** `VtiPostProcessing`,
  `CheckpointPostProcessing` (backed by `saveFieldStateH5` /
  `loadFieldStateH5`), `CsvDiagnosticsPostProcessing`, and
  `FunctionPostProcessing`.
- **Assembly (`include/alouette/physics/`):** `MaterialLaw` and
  `ComposedModel` combine explicit multiphysics terms on top of `Model`.

### 9.3 Schema v2 codegen, JIT plugins, and out-of-tree consumers

Schema v2 specifications (`"schemaVersion": 2`, e.g.,
`physics/thermal_phase_field.json`) are processed by
`tools/codegen_physics.py` and generate portable Kokkos C++ models with
runtime-overridable `Params`.

- **Opt-in JIT cache:** `compilePhysics(json_spec, overrides, mpi_comm, opts)`
  compiles on rank 0 only, caches the `.so` keyed by the canonical AST
  (excluding numeric values under `"parameters"` so parameter sweeps hit the
  cache) and ABI stamp, and loads collectively with `loadPhysics()`.
- **Out-of-tree CMake integration:** Install Alouette, then consume it via
  `find_package(Alouette REQUIRED)` and `alouetteCodegenPhysics()`:

```cmake
find_package(Alouette REQUIRED)
add_library(custom_ch_plugin SHARED)
target_link_libraries(custom_ch_plugin PRIVATE alouette::core)
alouetteCodegenPhysics(custom_ch_plugin physics/custom_ch.json PLUGIN)
```

### 9.4 Python `session()`, `problems`, and `mechanics`

The composable Python workflow uses `with alouette.session():` to manage
runtime lifetime cleanly alongside `Grid`, `FieldState`,
`SpectralEvolutionProblem`, `HomogenizationProblem`, `StaggeredCoupling`,
`PicardCoupling` (including `SolveReport.tolerance`,
`SolveReport.failing_problem`, and `lastReport()`), and the
`mechanics` bindings (see
`examples/16_composable_multiphysics/composable_multiphysics.py` and
`examples/18_coupling_diagnostics_rollback/coupling_diagnostics_rollback.py`).
