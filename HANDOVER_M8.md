# HANDOVER — implement M8, the Python interface

**This is a work order, not an authority.** The contract is `docs/DEVELOPMENT_PLAN.md` §M8
(amended 2026-10; M8 is the next active milestone, after M3, before M4). The design is
`docs/DESIGN_M8_PYTHON.md`, **approved as written** — you implement its §6 decisions 3–6,
and at close-out you flip its status from *proposed* and add an executed-outcome section.
If this work order and the contract/design disagree, the contract/design win and you stop
and ask. `AGENTS.md` applies to every file you create.

Decisions already taken by the owner (do not re-litigate):

1. **Phased execution with review stops.** M8.0 → user review → M8.1 → user review →
   M8.2 + close-out → user review. Do not start a phase before the previous one is
   reviewed.
2. **Check C fixture:** a `uniform` `initial_condition` block is added to
   `free_energies/mms_ch.json` (the manufactured source drives non-trivial, dt-sensitive
   dynamics from a uniform state, which a plain-CH uniform IC cannot).
3. **You run the spack env mutation yourself** (exact commands below).
4. **M8b stays out of scope:** no Python-defined models (trampolines), no pip/PyPI
   packaging, no stubs, no unifying the CLI's `init_from_spec` into the library.

---

## 1. Ground truth, measured on this box (do not re-derive)

Everything below was verified in the planning session (2026-10-13). Re-check anything that
may have moved, but do not rebuild this knowledge from scratch.

- **Interpreter:** the spack-env view Python is 3.14.5 (`.spack-env/view/bin/python`),
  and it imports `numpy` 2.5.1 and `pybind11` 3.0.4 cleanly. The system Python (3.12, no
  numpy) is explicitly unsupported; never target it.
- **Env state is HALF-DONE and that is a hazard:** `py-pybind11` and `py-numpy` are in the
  env only as **dependencies of `mgis@3`** (its `python:true` variant). `spack.yaml` lists
  neither, and **`py-mpi4py` is absent entirely**. A future re-concretization could drop
  the binding's dependencies silently. M8.0 exists to close exactly this.
- **Build environment:** `spack.yaml` is tracked; `spack.lock` is NOT (fresh machines
  re-concretize). Env activation + `CMAKE_PREFIX_PATH` flow per AGENTS.md;
  `/tmp/alouette_env.sh` is cleared by reboot — regenerate it.
- **CMake target collision (measured, must respect):** `add_executable(alouette ...)` is
  the CLI (`src/CMakeLists.txt`). The module **target** must be named something else
  (use `alouette_py`) with `OUTPUT_NAME alouette`, and the TU defines
  `PYBIND11_MODULE(alouette, m)` — the import name and the file name come from those, not
  from the target name.
- **ctest patterns:** `tests/CMakeLists.txt:102` defines
  `ALOUETTE_MPIRUN = "${MPIEXEC_EXECUTABLE} -x OMP_NUM_THREADS=1"` guarded by
  `if(MPIEXEC_EXECUTABLE)`. Mirror it verbatim for Python entries. `-np 8` needs
  `--oversubscribe`. Export `OMP_NUM_THREADS=1` for the whole suite run (AGENTS.md).
- **Doxygen:** `INPUT` includes `src`, `FILE_PATTERNS = *.h *.cxx`, `RECURSIVE = YES` —
  so `src/python/*.cxx` **is parsed and must be warning-clean** (`./scripts/check_docs.sh`).
  `*.py` is **not** parsed; still open every `.py` with the house header
  (`\file`, `\brief`, `\author Tommaso Barani` in a docstring, after the SPDX lines).
- **`scripts/verify_vti.sh` is self-contained:** it uses `/usr/bin/python3` with the
  system VTK, NOT the spack env. Check E just shells out to it.
- **The two C++ contract tests you extend exist:**
  `tests/test_runtime_contract.cxx` (ctest `runtime.init_contract`),
  `tests/test_field_contract.cxx` (ctest `field.access_contract`).
- **Codegen tolerates extra JSON keys:** `gp_fixture.json` carries a `_comment` block no
  generator reads. The `mms_ch.json` `initial_condition` you will add is the same kind of
  CLI-consumed key — but verify with
  `python3 tools/codegen_free_energy.py free_energies/mms_ch.json --check` and confirm the
  **codegen baseline diff is EMPTY** before committing (the block must not change generated
  code at all).
- **No declaration has a `grid` block either:** the CLI's defaults (64×64, L = 2π·2π)
  apply everywhere. For `mms_ch` the default domain is also the natural one for its
  `sin(x)sin(y)` source.
- **Commit identity:** plain `git commit` as `tbarani <tommaso.barani@cea.fr>` (repo-local
  config is set). Never pass `-c user.name`/`-c user.email`.

## 2. The target surface (from the contract; do not improvise)

```python
import alouette
alouette.init()                                  # MPI+Kokkos; no-op if already up
alouette.rank(), alouette.size()
alouette.model_names()
model  = alouette.Model("spinodal_ch")            # compiled registry (build-time codegen)
grid   = alouette.Grid(nx=64, ny=64, lx=..., ly=...)   # nz=1 default; 3D via nz
solver = alouette.Solver(grid, model, dt=0.01)    # scheme="stabilized" (default) | "abm"
view   = solver.field(0)      # LIVE zero-copy numpy view, shape (nz, ny, nx) ALWAYS
solver.set_field(0, u)        # scatter a GLOBAL array (same on every rank) into slabs
u      = solver.gather(0)     # global array on rank 0, None elsewhere
for _ in range(n): solver.step()
F      = solver.lyapunov()    # COLLECTIVE
mu     = model.derived_field("mu", solver)         # owned local-slab array, or None
solver.save_checkpoint(path)   # COLLECTIVE; load_checkpoint likewise
out    = alouette.OutputSeries("out", "run", solver)  # .add / .add_derived / .write
alouette.finalize()           # strict; finalises only what init() actually started
```

Full detail (rationale included): `docs/DESIGN_M8_PYTHON.md` §4.2. Read it before writing a
single line of the binding.

## 3. Phase M8.0 — environment + build wiring

**3.1 spack env (do this first; it is the only wall-time unknown).**

```bash
SPACK=/home/tommy/project_bis/spack/bin/spack
cd /home/tommy/projects/alouette
$SPACK add py-pybind11@3 py-numpy py-mpi4py
$SPACK concretize     # pybind11/numpy should REUSE the store hashes mgis already pulled
$SPACK install -j8    # mpi4py builds against the env openmpi@4.1
```

spack 1.0 gotchas (AGENTS.md): no trailing colon on a spec; hyphenated names. Confirm after:
`python -c "import numpy, pybind11, mpi4py"`. The commit (spack.yaml only; the lock is
untracked) states **why the first two were promoted from transitive deps to root specs**:
a re-concretization must not be able to drop the binding's dependencies.

**3.2 probe before wiring (fail early, nothing to revert).** In `/tmp/opencode/m8probe/`:
a 20-line pybind11 module (`add(int,int)` plus a numpy round-trip) with a mini CMakeLists
using `find_package(pybind11 CONFIG)` + `find_package(Python3 COMPONENTS Interpreter
Development.Module)`, configured inside the env activation with `CMAKE_PREFIX_PATH` set to
`.spack-env/view`. Build, import, round-trip. This is the measurement of the
pybind11 3.0.4 × Python 3.14.5 × gcc 13.3 pairing. **If it fails, fix the spack pin, never
work around it** (design note §7).

**3.3 real wiring.** Root `CMakeLists.txt` + new `src/python/CMakeLists.txt`:

- `option(ALOUETTE_BUILD_PYTHON "Build the Python bindings" ON)`.
- `find_package(Python3 COMPONENTS Interpreter Development.Module)` and
  `find_package(pybind11 CONFIG)`.
- **Degrade semantics are the check's point:** option default ON + pybind11 absent →
  `STATUS` message + Python tests not registered (a C++-only checkout stays green);
  explicit `-DALOUETTE_BUILD_PYTHON=ON` + absent → `FATAL_ERROR`. "Silently skipped" can
  never masquerade as "passed". Verify BOTH branches: configure a second build dir with
  `OFF`, and configure once with `pybind11_DIR` pointing nowhere + `ON` expecting the
  hard error. Record both runs in the commit message.
- `pybind11_add_module(alouette_py src/python/module.cxx)` (v0: a stub that exports
  `init`/`finalize`/`rank`/`size` no-ops), `set_target_properties(alouette_py PROPERTIES
  OUTPUT_NAME alouette LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python)`. Link
  `alouette_core`; the TU includes public headers plus `"free_energy_registry.h"` (its
  include dir is PUBLIC on `alouette_core`).
- **Containment (design §4.1):** `pybind11.h` appears in `src/python/` TUs only;
  `alouette_core` is untouched; the module never includes `HeffteBackend.h`.
- Permanent cheap ctest `m8.env_pairing` (keep it forever; it catches ABI drift on env
  changes):
  ```cmake
  add_test(NAME m8.env_pairing
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_BINARY_DIR}/python"
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/env_pairing.py)
  ```
  registered only when the option is ON and the dependencies were found.

**M8.0 exit (then STOP for review):** probe module imports and numpy-round-trips under the
env Python; the full pre-M8 suite (78 tests) green with the option OFF and in the primary
build with it ON; the hard-error branch verified; stub TU carries SPDX + Doxygen header;
zero warnings; `check_docs.sh` PASS.

## 4. Core-side additive changes (the only two; own commit each)

If the binding ever seems to need a physics, FFT or integrator change, **that is a design
smell, not a to-do** (contract wording). Stop and ask.

**4.1 `Runtime::init()` no-argument overload** — synthesizes `argc = 0, argv = nullptr`
(a Python process has no argv to forward; legal MPI; the ownership logic is untouched)
and calls the existing implementation. Declared in `Runtime.h` (documented), defined in
`Runtime.cxx`. C++ behaviour unchanged. Extend `tests/test_runtime_contract.cxx`:
`init()` brings MPI up exactly once; a second call is a no-op; ownership still tracked
(`finalize()` finalises what `init()` started, and only that).

**4.2 `Field::host_data()`** — a guarded raw-pointer accessor (`T*` + `const T*`
overloads) applying the same refusal `host()` applies (`check_host_accessible()`), then
returning `data()`. `data()` is a device pointer on a device build; the binding must never
hand Python one (design Fact 2). Extend `tests/test_field_contract.cxx`:
`host_data()` returns the base pointer consistent with `&host(0,0,0)` on a normal field.
The non-host-accessible throw path **cannot be exercised on this CPU build** — document
that as the M7 gap in the test; do not fake it.

## 5. Phase M8.1 — serial bindings

**Layout:** `src/python/module.cxx` (the `PYBIND11_MODULE`, module-level functions,
docstring) plus per-class TUs (`Grid.cxx`, `Model.cxx`, `Solver.cxx`, `Transfer.cxx`,
`Output.cxx` — the last moves to M8.2), each with a Doxygen header carrying its rationale.
An internal `src/python/bindings.h` may hold shared helpers (the same pattern as
`examples/support.h`; it is not a public header and must not leak `pybind11.h` — include
that only in the `.cxx` files). Test scripts in `tests/python/`, **stdlib `unittest` only,
no pytest** (numpy is already a module dependency and is fine).

**Type surface, concretely (design §4.2 is the rationale; this is the shape):**

- `alouette.init()` / `finalize()` / `rank()` / `size()`. `rank`/`size` read
  `MPI_COMM_WORLD` in the module TU (the sanctioned `mpi.h`-in-`.cxx` pattern).
- **Init-required rule (this work order's addition):** every entry point that needs
  MPI/Kokkos (`rank`, `size`, `Model`, `Grid`, `Solver`, `OutputSeries`) raises
  `RuntimeError("alouette.init() was not called")` until `init()` has run. One rule,
  stated in the docstring, prevents the worst crash class (Kokkos use before
  initialization).
- `model_names()` → the registry names. `Model(name)`: unknown name → `ValueError`
  **listing the available names** (mirror the CLI's refusal so both front-ends fail the
  same way). Methods: `name()`, `n_fields()`, `n_nonconserved()`, `n_conserved()`,
  `derived_field(name, solver)` → a fresh owned array of the local slab, `None` when the
  model does not answer to the name (asking is not an error; the CLI probes `"mu"`/`"c"`
  the same way).
- `Grid(nx, ny, lx, ly, nz=1, lz=1)`, keyword args; read-only properties; the C++
  constructor's refusals arrive as `ValueError` (pybind maps `std::invalid_argument`
  natively — verify in the contract test rather than assuming).
- `Solver(grid, model, dt, scheme="stabilized")` — ONE Python class holding
  `std::unique_ptr<StabilizedSemiImplicit>`; the factory makes
  `AdamsBashforthMoulton` for `scheme="abm"` (same constructor shape; the override of
  `apply_update` makes a base pointer fully functional). Anything else → `ValueError`.
  **`keep_alive` on the constructor: the model must outlive the solver** (it is borrowed
  in C++).
- Methods: `field(a)` → live view; `set_field(a, u)`; `gather(a)`; `step()`;
  `advance(h, t)`; `time`/`dt` properties; `set_dt`; `set_substeps`/`substeps`;
  `set_dealiasing`/`dealiasing`; `n_fields()`; `lyapunov()`; `save_checkpoint(path)`;
  `load_checkpoint(path)`; local slab origin/extents (`local_x0()` … and local extents)
  for advanced use.
- **Live zero-copy view (design Fact 2):** storage is LayoutLeft with offset
  `i + Nx*(j + Ny*k)`, i.e. exactly a **C-order** `double` array of shape `(nz, ny, nx)`
  — always 3-shaped even when `Nz == 1` (this designs the `host(i,j)`-on-3D hazard class
  out of the API). Build it with `py::array_t<double>(shape, host_data(), /*base=*/solver)`
  — the base object is the keep-alive: **the view cannot outlive the solver**. No `Field`
  type is ever exposed to Python.
- **Transfer layer (design §4.3):**
  - `set_field(a, u)`: the caller passes the **same global array on every rank**
    (shape `(nz, ny, nx)` global, dtype float64, checked on every rank; a mismatch is
    refused naming BOTH shapes — never truncate, never resample). Each rank copies its
    own box `[oz0:oz0+lnz, oy0:oy0+lny, ox0:ox0+lnx]` out of it. No communication, no
    rank branch in the common path. Origins come from **`solver.grid()`**, never the
    caller's grid (the integrator works on a copy — the M2 gotcha).
  - `gather(a)`: every rank sends its box; rank 0 assembles the global array, everyone
    else gets `None` (a user calling `.mean()` on `None` gets a loud `AttributeError`).
    `MPI_Gatherv` with counts/displacements from each rank's box mirrors the checkpoint's
    hyperslab pattern; point-to-point sends are acceptable at research scale if simpler —
    say which in the docstring. State the replication cost (`np × grid` doubles) in the
    `set_field` docstring.
- **Live-object counter + shutdown (design §4.4):** a plain static counter of live
  `Solver`/`OutputSeries` instances (GIL-protected, documented). `finalize()` **refuses**
  while any is alive, naming what is alive. The `atexit` hook is best-effort: finalises
  only when the counter is zero, otherwise prints a clear warning naming the objects and
  skips (the alternative is Kokkos-view-after-finalize UB). Ownership does the heavy
  lifting: mpi4py-first means alouette owns nothing and finalises nothing.
- **GIL: held everywhere; no `gil_scoped_release` anywhere** (design §4.5 — in SPMD there
  is no second Python thread; releasing would let a user's background thread race the
  solver).
- **Module docstring must state loudly (design §4.6):** *every rank runs the same calls;
  branch only around the use of return values, never around the calls* — the collective
  methods are named; and `OMP_NUM_THREADS=1` under `mpirun`.

**Checks (design §5 gives each check's defensible reference; A and B/C here, D–G in M8.2):**

1. **`m8.binding_contract`** — import; `model_names()` equals the `name` fields of
   `free_energies/*.json` (read the source dir); unknown model raises AND lists;
   Grid refusals; **the view is genuinely zero-copy: writing through it changes the solver
   state** (the negative control is built in — a copy would leave the state unchanged);
   shape/dtype/strides of the view; `set_field` → `gather` round-trip **bit-exact**
   (`np.array_equal` + dtype); wrong-shape `set_field` refused naming both shapes;
   keep-alive: drop the model, keep using the solver; drop the solver, keep using the view
   (the base object keeps it alive); the init-required rule; `finalize()` refuses while
   objects are live, naming them; exception mapping behaves (ValueError/IndexError).
2. **`m8.serial_equivalence`** — a purpose-built C++ anchor driver
   (`tests/test_m8_anchor.cxx`, a normal target but NOT its own check — the comparison is
   the check, and it lives in the Python test): spinodal_ch AND gp_fixture, 64×64, L = 2π,
   small dt, a fixed step count, **uniform IC written via `host(i,j)`**, printing final
   mean, L2, Lyapunov and a **position-sensitive moment** `m1 = Σ u·(i + j·Nx)` as `%a`
   hexfloat. The Python test subprocess-runs the anchor, drives the identical problem
   (`set_field` uniform), and compares **hex-identically** (`float.hex()`; print both
   values on failure, house style). The binding adds no arithmetic — anything looser than
   bit-exact hides a transfer bug (design Fact 3). The position-sensitive moment is the
   offset-bug catcher (the `m2.np_match_serial` anchor pattern, deliberately reused).
3. **`m8.cli_reproduction`** — first the fixture edit:
   `free_energies/mms_ch.json` gains
   `"initial_condition": {"phi": {"kind": "uniform", "value": 0.3}}`.
   Before committing: run `tools/codegen_free_energy.py --check` on it and confirm the
   codegen baseline diff is **EMPTY** (this key is CLI-consumed, like `_comment`); the
   commit message says so. The test: run the CLI
   (`build/src/alouette phase_field_run --model free_energies/mms_ch.json --steps N --dt D`)
   as a subprocess, capture stdout; drive the identical problem from Python (default
   grid 64×64 / 2π, uniform 0.3 via `set_field`); compare the final Lyapunov and field
   means against the CLI's printed `%.12g` values **to print precision (rel ≤ 1e-11,
   no looser)**; record the Python energy curve at sampled steps as a CSV artifact (the
   live CLI comparison is the check; matplotlib stays an optional demo). Add a
   **non-stationarity guard**: assert the state actually moved, so the check cannot
   silently degenerate to a stationary-IC vacuous pass.

ctest wiring pattern for all Python tests (registered only when the option is ON and
deps found): `COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_BINARY_DIR}/python"
${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/<script>.py`, with
`WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}` when the script reads `free_energies/`. Tests
write scratch via `tempfile` (keeps the tree clean). Timeouts like their C++ neighbours.

**M8.1 exit (STOP for review):** checks 1–3 green at np=1; the full suite green with the
option ON and OFF; Doxygen warning-clean; zero warnings; the two core-side changes merged
earlier and pinned.

## 6. Phase M8.2 — parallel, persistence, close-out

- **`OutputSeries` binding:** `OutputSeries(directory, label, solver)` — the binding
  derives `output_grid(solver.grid())` and `Runtime::mpi_comm()` from the solver, so the
  user cannot pass the wrong grid (the header's own warning, made unexpressable).
  `add(name, index)` (an index, not a view — a numpy view cannot be turned back into the
  `Field&` it wraps; design §4.2 names this the one deliberate surface difference),
  `add_derived(name, model)`, `add_derived(name, callable)` (the Python-callable maps
  one-to-one onto `FieldProvider`; v1 holds the GIL through `write()`, so the provider is
  invoked with the GIL held — safe by construction, say so in the TU comment),
  `write(t)`, `frame_path(f)`, `collector_path()`. `keep_alive`: the series keeps the
  solver alive (it borrows the solver's fields) and any model registered via
  `add_derived(name, model)`.

- **Check 4 `m8.rank_invariance_{1,2,4}`** — ctest gives no ordering guarantee, so wire
  the np=1 entry with `FIXTURES_SETUP(m8_np1_anchor)` (it writes the global field `.npy`
  + the anchor scalars under `build/tests/m8_np1/`), and the np=2/4 entries with
  `FIXTURES_REQUIRED(m8_np1_anchor)`, all through `${ALOUETTE_MPIRUN}`. In the np>1
  entries: `set_field` → `gather` identity **bit-exact**; `gather` equals the stored np=1
  global field **bit-for-bit**; lyapunov **invariant** across np. Note the wording
  difference is deliberate: fields are bit-exact; `lyapunov()` crosses an
  `MPI_Allreduce` whose summation order changes with np, so compare it with a small
  **documented** tolerance (rel ≤ 1e-12) and a comment naming the reduction-ordering
  reason — this is the one non-bit comparison in M8, and the comment is mandatory.
  Grid 64×64 at np=4 is legal (2D ceiling `min(Nx, Ny)`); `OMP_NUM_THREADS=1` comes
  inside `ALOUETTE_MPIRUN`.

- **Check 5 `m8.io_from_python`** — np=1 and np=4: gp_fixture, a series with the solver
  fields plus `add_derived("mu", model)`, frames at sampled steps; assert the derived
  `mu` is **fresh in every frame** (frame 1's `mu` against frame 1's state — mirrors
  `io.derived_field`); then run `scripts/verify_vti.sh` on the output directory
  (subprocess; it brings its own system Python + VTK). np=4 writes the `.pvti` mosaic;
  the script picks the reader — that is precisely its tested job.

- **Check 6 `m8.checkpoint_from_python`** — np=1: save, continue, **identical continuation**
  (hex); then the cross-np leg mirroring `tests/test_checkpoint.cxx`: the script
  subprocess-runs `${MPIEXEC_EXECUTABLE} -x OMP_NUM_THREADS=1 -np 4 cmake -E env
  PYTHONPATH=... python <self> --save` (shelling out to mpirun is the established
  pattern), then loads that np=4 file at np=1 and compares against the np=1-saved
  reference. Refusals: a checkpoint holding a different model is refused — assert the
  mapped exception.

- **Check 7 `m8.embedding_contract`** — the four exit paths of design §4.4, each in a
  subprocess (`python -c` snippets) so exit behavior is observable: (a) mpi4py
  initialises MPI, then `alouette.init()` no-ops and a following `finalize()` tears down
  nothing it does not own; (b) interpreter exit with nothing live → clean (no hang, no
  double-finalize); (c) exit with live objects → warning naming them, finalize skipped,
  clean exit code; (d) `init → finalize → init` cycles cleanly. This is the Python-side
  end-to-end of `runtime.init_contract`.

**Close-out (docs are part of the milestone, not an afterthought):**

- `docs/DESIGN_M8_PYTHON.md`: flip the status line; add an **executed outcome** section
  (measured facts: the version pairing outcome from M8.0, any deviations — none
  expected — and the check results), matching the house convention of
  `DESIGN_THERMAL_LATENT_SIGN.md` §10.
- `docs/DEVELOPMENT_PLAN.md` §M8: mark executed per the house convention (check how M3's
  closure is recorded); exit check confirmed.
- `docs/README.md`: flip the `DESIGN_M8_PYTHON.md` row from *proposed* to its new status.
- `README.md`: a Python section — what ships, the SPMD `mpirun` idiom, `PYTHONPATH=
  build/python`, env Python only, system Python unsupported, no pip.
- `AGENTS.md`: the tree gains `src/python` + `tests/python`; the build/test section gains
  the Python workflow (env activation, PYTHONPATH, `OMP_NUM_THREADS=1` for Python
  mpirun entries, `m8.*` ctest names); state the SPMD/collective idiom once.
- `examples/11_python_bindings/`: a rank-safe `run.py` (init → model → grid → solver →
  IC via `set_field` → steps → `OutputSeries` with a derived field → finalize) + a
  `README.md` following the seven-step skeleton of `examples/README.md`, which gains the
  index row. **No CMake target** — it is a script example; say that in its README, and
  keep the examples disclaimer (they print, they do not check; the checked equivalents live
  in `tests/python/`). Every shipped example script must be rank-safe by construction
  (design §7): the copy-paste default must be correct.
- `docs/M3_CONFORMANCE_AUDIT.md` is **untouched** — M8 is not in its surface. The
  ≥1024-rank and GPU items stay `untested`; **never claim scaling or GPU anything
  anywhere** (no binding-overhead claims either — design §5: that would measure the
  script, not the solver).

**M8 exit check (contract wording):** all `m8.*` green with the option ON; the full pre-M8
suite green with the option OFF **and** ON; Doxygen warning-clean via `docs.doxygen_clean`;
a Python script reproduces one C++ CLI run (check 3).

## 7. Suggested commit sequence (one logical change each; review stops between phases)

1. spack env: the three py-* roots (message states the transitive-dep hazard)
2. M8.0 wiring: option + stub module + `m8.env_pairing` + degrade semantics (both
   branches verified, recorded in the message)
3. `Runtime::init()` overload + contract-test extension
4. `Field::host_data()` + contract-test extension
5. M8.1 binding core + `m8.binding_contract`
6. anchor driver + `m8.serial_equivalence`
7. `mms_ch` uniform IC (with `--check` evidence + empty baseline diff in the message) +
   `m8.cli_reproduction`
8. M8.2: `OutputSeries` binding + `m8.io_from_python`
9. `m8.rank_invariance` (+ FIXTURES wiring)
10. `m8.checkpoint_from_python`
11. `m8.embedding_contract`
12. docs close-out + example 11 + AGENTS/README updates

## 8. House-rules checklist for every new file

- `SPDX-License-Identifier: GPL-3.0-or-later` + `Copyright 2026 Tommaso Barani` above the
  Doxygen block (`\file`, `\brief`, `\author Tommaso Barani` + **rationale** — the
  rationale is the point). `.py` too (docstring form, after any shebang). pybind
  docstrings with formulas need `\verbatim`, the known trap.
- `.cxx`, never `.cpp`; `git ls-files '*.cpp' '*.hpp'` must stay empty.
- No `using namespace` in any header; `src/python` internal headers included.
- RAII and `const` correctness; the module owns nothing raw; the sanctioned
  `MPI_Comm`↔`void*` boundary pattern already lives in `Runtime.cxx` — follow it for the
  module TU's `mpi.h` usage.
- No magic numbers in the binding TUs (production paths): named `constexpr`.
- Exceptions only; pybind maps them — verify, don't assume.
- Zero warnings under `-Wall -Wextra`; Doxygen warning-clean.
- **Never weaken a tolerance.** The M8 checks are bit-exact by design; the only non-bit
  comparisons are the CLI-print comparison (12 significant digits — the print's own
  precision) and lyapunov-across-np (Allreduce ordering, documented in a comment).
- Intended codegen changes re-record the baseline with `--update` **and say why**; for
  this milestone the expected baseline diff is EMPTY (the `mms_ch` edit must not reach
  generated code).
- Anything not implemented is recorded as `untested` with its reason.

## 9. Risks and tripwires (design §7 plus this plan's)

| Risk | Tripwire / response |
|---|---|
| pybind11 3.0.4 × Python 3.14 ABI | M8.0 probe; if it fails, fix the spack pin, never work around |
| keep_alive mistakes (borrowed `Model`, views outliving the solver) | `m8.binding_contract` drop-the-reference cases |
| Shutdown UB (Kokkos view after finalize) | `m8.embedding_contract` four exit paths |
| Deadlock foot-gun (rank-branched collective) | Cannot be detected — document loudly; every shipped script rank-safe |
| CMake target collision | Resolved here: target `alouette_py`, `OUTPUT_NAME alouette` |
| A silently-dropped env dependency | Resolved here: promote to root specs, commit spack.yaml with the reason |
| M7 coupling (zero-copy dies with the `Field` rewrite) | `host_data()` refusal = loud error at M7, not a wrong number |
| Live-object counter under free-threading | GIL-protected, documented; free-threaded builds unclaimed |
| Two solvers in one process | Serialised by the GIL, untested, documented as such |

## 10. Explicitly out of scope (M8b; recorded, not silently absorbed)

Python-defined models via `Model` trampolines (the kernel-vs-callable comparison rule
attaches before anyone writes one); pip/PyPI packaging (scikit-build-core); type stubs;
moving the CLI's `init_from_spec` into the library; wrapping the FFT backend, heFFTe
internals, Kokkos, or `Runtime::for_each`; any new C++ physics; any CLI refactor. M8
closes green without them.

**Estimated effort:** M8.0 ≈ half a session (the mpi4py build is the only wall-time
unknown); M8.1 ≈ 1–2 sessions; M8.2 + close-out ≈ 1–2 sessions. Three review stops.

---

## 11. Addendum (owner request, 2026-10-13): Python mirrors of the C++ examples

**Task: give every C++ example in `examples/01_*` … `examples/10_*` a Python mirror.**
The C++ examples are user-facing documentation that prints (not checks); the mirrors make
the same workflows runnable through the binding, so the two front-ends stay in sight of
each other. Example `11_python_bindings/` (already in the close-out list below) defines
the Python example style; the mirrors follow it.

**Definition of "mirror":** read the example's `README.md` and `.cxx`; reproduce the
SAME workflow through the binding (same physics, same knobs, same kinds of printed
diagnostics). Name the script after the example (`examples/NN_*/<name>.py`), one script
per directory; extend the example's `README.md` with a "Python" run block that mirrors
its "Run it" block; update the `examples/README.md` index. No CMake target (scripts are
not built); run from the repo root so `out_*` dirs land there (gitignored).

**Constraints:** rank-safe by construction (the SPMD copy-paste default must be correct —
`mpirun -np 4 python …` works for every mirror); env Python only; stdlib + numpy; house
file headers (SPDX + `\file`/`\brief`/`\author` docstring); no pytest; no tolerance
claims — mirrors print, they do not assert.

**Per-example mapping notes (verify against the sources, do not trust this table):**

| # | C++ example | Python mirror |
|---|---|---|
| 01 | spinodal decomposition | CH run + frames via `OutputSeries`, F at sampled steps |
| 02 | grain growth | multi-OP AC; numpy tanh grain IC via `set_field` |
| 03 | grand potential | `gp_fixture`; `mu` via `add_derived("mu", model)` |
| 04 | coupled thermal | **DECIDED and implemented**: `alouette.ThermalPhaseField(**params)` is bound in `src/python/thermal.cxx` (the model is hand-written, not in the JSON registry, so it needed its own constructor binding). Fields `(phi, H)`; recover `T`/`alpha` via `derived_field`. |
| 05 | custom model | Python's equivalent of "define a model" is a JSON declaration; mirror the run of the example's declaration by name |
| 06 | checkpoint restart | `save_checkpoint` / `load_checkpoint` legs |
| 07 | parallel output | run under `mpirun`; `.pvti` mosaic |
| 08 | three-dimensional | `Grid(nz>1)` run |
| 09 | data-driven run | same declaration-driven run from Python |
| 10 | new free energy | `model_names()` + a run of the declaration the example adds |

**Anti-rot (this is the one new check):** C++ examples cannot rot because they are
*build* targets; a Python script can rot silently. Add a single cheap ctest entry
`examples.python_smoke` — registered only when `ALOUETTE_HAS_PYTHON`, working directory
the repo root, running every mirror with its smallest knobs (short step counts, tiny
grids via argv/env the mirrors already accept for their README examples) and asserting
only exit codes. It is a rot alarm, not a physics check; the mirrors keep printing rather
than asserting. If a mirror cannot be made cheap, exclude it from the smoke and say so
in a comment.
