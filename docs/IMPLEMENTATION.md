# Implementation guide: architecture, build, and verification

**Audience:** a new contributor who has read `AGENTS.md` and wants the map of
*how the code is put together and how it is proven to work*. The environment
facts and gotchas are in `AGENTS.md`;
this note is the orientation layer above them. **Status:** live.

---

## 1. Module map

```
core
 ├── fft ── homogenization{thermal, mechanics, composite} ── materials (MGIS ON)
 │    └── thermal (2D mixed-boundary FV)
 ├── models ── physics ── equations ── assembly
 └── (above) ── time <-> io ── problems ── cli ── python
```

- `core/`: `Runtime` (MPI+Kokkos lifecycle, the guarded `usable()` surface),
  `Field<T>` (Kokkos::View inside, backend-free interface, `host(i,j,k)` local
  slab indexing, `host(i,j)` throws on 3D), `SpectralGrid` (extents, signed
  wave-number tables, offsets), `Anderson` (AA(5), global reductions),
  `Collective.h` (`collectiveFailure`: rank-local refusals are coordinated
  before the next collective, never thrown locally; a local throw deadlocks),
  and the Host constant-coefficient 3D Cartesian FV prototype
  (`BoundaryGrid3D`, `FVOperator3D`).
- `fft/`: `FftBackend` (backend-free interface: inbox/outbox boxes, real-in
  `forward`, `inverse` with the global 1/N, `halfAxis()`), `HeffteBackendC2C`
  and `HeffteBackendR2C` (default; see `THEORY_FFT.md`). The plan object must be
  destroyed before `MPI_Finalize`.
- `models/`: generated models from `free_energies/*.json` via sympy
  (`tools/codegen_free_energy.py`, output pinned by sha256 in
  `tests/reference/codegen_baseline.txt`), plus hand-written `Model` subclasses
  for new kinds of PDE (`ThermalPhaseField`, `FissionGas`). Adding a free energy
  is adding a JSON; adding a kind of PDE is a new class behind the interface.
  Never touch the integrator or the FFT layer to add a model.
- `physics/`: Schema v2 physics codegen runtime (`Params`, `PhysicsPlugin`,
  `loadPhysics`, `makePhysics`, opt-in cached `compilePhysics` JIT),
  `MaterialLaw`, and `ComposedModel`.
- `equations/` and `assembly/`: declarative runtime `EquationSystem`,
  multi-group lowering, backend assembly over spectral evolution, and
  `BoundaryFvLowering` for the 2D mixed-boundary FV scalar subset (Host +
  resident Device under `ALOUETTE_WITH_GPU=ON` for constant diffusivity;
  Host-only for lowered lagged target-state `D(u^n)`).
- `thermal/`: separate 2D Cartesian mixed-boundary finite-volume conduction
  (`BoundaryGrid`, `BoundaryConduction`) and portable Host/Device 2D transient
  FV evolution (`DeviceFVEvolution2D`, `FVEvolution2D<Exec>`); does not use
  periodic Fourier differentiation.
- `homogenization/`: `thermal/` (M4), `mechanics/` (M5), `composite/` (M6,
  depends on core+fft only). `materials/` (MGIS adapter) compiles only under
  `ALOUETTE_WITH_MGIS=ON` (OFF means nothing; recorded so nobody flips it).
- `time/`: `StabilizedSemiImplicit` (default; holds the FFT plumbing,
  dealiasing, source, exact spectral Lyapunov; step driver
  `forwardState → computeNhat → applyUpdate → inverseState` with
  `applyUpdate` a protected virtual hook). `AdamsBashforthMoulton` (Marlin's
  scheme) and `ImexBdf2` reuse that driver. `ImexBdf2` starts with ARS(2,2,2)
  and supplies the embedded error estimate used by `AdaptiveTimeController`.
  The base solver owns the filter masks, optional padded FFT context and
  collective spectral diagnostics. Changing the dealiasing policy invalidates
  either multistep scheme's explicit history.
- `problems/`: composable `Problem` interface (`SpectralEvolutionProblem`,
  `BoundaryEvolutionProblem`, `SteadyConductionProblem`,
  `HomogenizationProblem`), `BoundaryAssembly` (`assembleBoundaryFv`),
  transactional `StaggeredCoupling`/`PicardCoupling` (`SolveReport` with
  `tolerance` and `failing_problem`, `CouplingBase::lastReport()`,
  `beginTrial()`/`update()`/`revert()` rollback), `AdaptiveCoupling` for
  error-controlled coupled trials, `PostProcessing` adapters
  (`alouette_field_state` format v2 with assembled ABM or IMEX-BDF2 history
  and v1 read compatibility), and `HomogenizationProblem::stepCount()`/`setStepCount()`.
- CUDA paths are opt-in and use typed device storage, device kernels and FFT
  plans. Periodic and mixed-boundary paths have separate operator assembly
  and qualification records. See [GPU support and evidence](README.md#current-scope-and-evidence).
- `io/`: hand-written ParaView `.vti`/`.pvti`/`.pvd` (ASCII default and inline
  base64 binary; supported one- and two-axis `.pvti` pieces share a point layer
  along split axes), collective parallel HDF5 + XDMF 3.0 snapshot series
  (`.h5`/`.xmf`), HDF5 checkpoint/restart (one parallel HDF5 file, global
  `(nz,ny,nx)` datasets, transactional validation on read), and voxel/PNG input.
  The user-facing post-processing API is `OutputSeries` (`add`/`addDerived`:
  the series owns the buffer and refills it in `write()`, so no stale arrays).
- `cli/`, `python/` (M8: a leaf that links the whole core, never the reverse;
  pybind11, no `pybind11.h` outside `src/python/`, no Heffte in the module).
  SLOTH couples directly in-process (it links `alouette::core`); the former
  `coupling/` C ABI v2 and the `offline/` batch program are retired.

For the periodic solver, 2D uses `Nz = 1`. The full mixed-boundary solver is
2D (`BoundaryGrid`), alongside the Host constant-coefficient 3D FV prototype
(`BoundaryGrid3D`, `FVOperator3D`) whose transforms, variable coefficients,
frontends, and Device path are deferred.

## 2. File and license conventions (enforced before any commit)

- SPDX `BSD-3-Clause` + copyright line on every tracked source file (permissive
  license approved by the sole copyright holder 2026-12; compatible with the
  Apache-2.0/BSD-3 dependency stack; builds still linking FFTW carry its
  GPL-2.0-or-later obligations — see `NOTICE`).
- Every file opens with a **minimal** Doxygen header (`\file`, one-line `\brief`,
  `\author`); the rationale lives in `docs/`, not in the file header (policy
  change 2026-11: headers are bare minimum, theory in `docs/THEORY_*.md` etc.).
  Function-level doc comments keep their full `\param` docs
  (`WARN_NO_PARAMDOC=YES`; `./scripts/check_docs.sh` must print PASS).
- Headers `.h`, sources `.cxx` (`.tpp` for header-only templates), public
  headers under `include/alouette/...`, project includes with the
  `alouette/...` prefix. `git ls-files '*.cpp' '*.hpp'` must be empty.
- RAII for all resources; `const` correctness is a hard check; no
  `using namespace` in headers; virtual destructors on polymorphic bases; no
  C-style casts (except the sanctioned `MPI_Comm ↔ void*` boundary); no magic
  numbers in production paths (named `constexpr`, checks included); errors via
  exceptions or `Result<T>`, `assert` only for "cannot happen"; MPI code uses
  global reductions; collective-safe refusals via `core::collectiveFailure`.
- File-header blocks are minimal by policy since 2026-11-09; the long rationale
  moved to the `docs/` notes (see `docs/README.md`).

## 3. Build and test

- Follow the [build recipes](USER_MANUAL.md#2-install-configure-and-build).
  `run-ctest` runs the non-MPI phase in parallel, then the MPI phase
  sequentially by default. Adding an MPI test means adding `LABELS mpi`.
  Use `OMP_NUM_THREADS=1` for the whole suite.
- Free-energy codegen runs at build time (py-sympy); output pinned by sha256
  (`scripts/check_codegen_baseline.sh`; an intended change re-records with
  `--update` and says why in the commit).
- Examples live in `examples/`; some are Python-only or C++-only.
  `examples.python_smoke` exercises the registered Python workflows.
  Use `ctest --test-dir build -N` for the configured inventory; historical
  pass counts belong in dated evidence, not in setup instructions.

## 4. Verification philosophy (the checks)

- A check that only prints PASS/FAIL hides *what* was computed: the significant
  tests also sample quantities at defined points against stored references
  (`GOLD ... computed= reference= rel= ok`, `tests/reference/gold.h`). The
  reference must be defensible (analytic, independently recomputed, published),
  never "what the code printed last time", and when it is, the comment says so
  and the tolerance is tied to the discretisation error.
- A callable that mirrors a kernel is not a test of the kernel until something
  compares them (the M3 c_eq/χ bugs survived exactly that). When you add a
  callable, add the comparison to the kernel in the same commit.
- The reference must be derived from the same bookkeeping as the measurement
  (same variables, units, functional, normalisation), the recurring review
  catch. Compare like functionals.
- Verify VTK output with the real reader (`scripts/verify_vti.sh`, itself
  self-tested), voxel/PNG fixtures against the real VTK reader and PIL.
- Name the backend, solver, configuration and check supporting a claim.
  Multi-GPU scaling and ≥1024-rank weak scaling remain unestablished.

## 5. I/O, checkpoint, Python, coupling in one paragraph each

ParaView output is hand-written ASCII `.vti` (+ `.pvti` mosaics sharing one
point layer, + `.pvd` collectors) through `OutputSeries`; checkpoints are one
parallel-HDF5 file with transactional validation on read (a rejected restart
leaves the solver byte-identical); the Python binding is SPMD exactly like the
C++ tests (`mpirun -np 4 python script.py`, collective calls on every rank,
`(Nz,Ny,Nx)` arrays, strict `finalize()`); SLOTH couples directly in-process
over `MPI_COMM_WORLD` (it links `alouette::core` via
`-DSLOTH_USE_ALOUETTE=ON -DAlouette_DIR=<install>/lib/cmake/Alouette`) and
drives the full-field cell API (`MechanicsCell::setMacroStrain` /
`setReferenceModuli`, `ThermalCell::setMacroGradient` / `updateConductivity` /
`flux`, `localLow`/`localHigh`). The former frozen C ABI v2
(`include/alouette/coupling/alouette_micro.h`) and the `alouette_offline_batch`
binary were retired on 2026-12-24; `t.monotone_schedule` remains the
byte-stable c2c pin.

## 6. Where to read more

`AGENTS.md` (environment facts, measured gotchas, enforced patterns),
`docs/README.md` (the
docs map), `THEORY_FFT.md` / `THEORY_PHASE_FIELD.md` / `THEORY_HOMOGENIZATION.md`
(the theory), `PHILOSOPHY.md` (why the project is built this way).
