# M8 design note: the Python interface, and the embedding contract it needs

> This note records the original Host binding. For CUDA ownership and
> placement semantics see the
> [user manual](USER_MANUAL.md#4-python-shapes-ownership-and-stepping);
> pre-split GPU qualification records are archived outside this repository
> (see the provenance note in [the docs index](README.md)).

**Status:** implemented and checked (2026-10-13). §8 records the executed outcome: the four
defects the checks caught, the one measured amendment to §4.4, and the FMA fence the anchor
forced. See §6 for the six decisions and their consequences. The milestone itself is already
in the contract: milestone M8 was amended (2026-10) to pull the Python
interface forward to the next active milestone (contract archived in the private pre-split tree).
**Author:** Tommaso Barani.
**Contract:** milestone M8 (archived in the private pre-split tree). This note does not change the contract; it proposes
how to satisfy it and adds the design decisions the contract deliberately left open (the
shutdown contract, the transfer layer, the exact type surface).
**References:** pybind11, pyAMReX/WarpX, FEniCS/dolfinx, AMITEX_FFTP, µSpectre, mpi4py (see §1).

---

## 1. What each reference contributes

### 1.1 What parallel solvers actually ship (checked, not assumed)

The prior art splits on exactly one axis, and it is the axis the embedding decision lives on:

* **In-process SPMD bindings**: the Python module is imported by *every rank* of the same
  `mpirun` job, and the heavy work happens in the C++ layer underneath.
  pyAMReX (WarpX) is the strongest production example: pybind11 bindings of an
  MPI-parallel block-structured AMR code, numpy views over distributed data, SPMD under
  `mpirun`. The fact that matters most to us: **the GIL does not stand in the way of
  multi-rank parallelism**. The ranks are processes and the solver work is in C++, and the
  GIL only serialises the thin script layer on each rank.
  FEniCS/dolfinx is the API-shape reference: every rank constructs the same objects over
  its own piece of the distributed problem, data access is local-by-default with an explicit
  gather idiom, and the rank-0-only output pattern is the documented norm. Its bindings also
  moved pybind11 → nanobind without changing the user-facing API, evidence for keeping the
  Python surface small and stable, so the binding technology remains a replaceable detail.
* **Out-of-process drivers**: Python writes an input file, launches the solver binary, and
  reads results back from files. AMITEX_FFTP works this way (Python scripts drive the
  solver), and Marlin is effectively in this camp too: a MOOSE app driven by input files,
  with Python used around the run for post-processing published outputs. This model makes MPI
  invisible, which is genuinely friendlier, and it forecloses the one thing M8 exists for:
  *live* numpy access to the fields, ICs computed in numpy, per-step analysis without a
  round-trip through disk or a C++ rebuild. That is the trade this note decides (§6,
  decision 1), not an oversight on AMITEX's part.
* **Python-first research codes.** µSpectre (already in this project's prior-art list as a
  cross-validation target for the mechanics path) is designed Python-first: the user-facing
  API is Python, the numerics are C++. It is the strongest evidence for the *timing* decision:
  for a research code, the Python surface tends to become the primary interface, which is
  an argument for building it while the core is closed rather than last.

mpi4py plays two specific roles here, neither of them "the way users do MPI":

* it is the **embedding-ownership test case**: it initialises MPI *before* our `init()` runs,
  which is precisely the scenario `Runtime`'s ownership tracking was built for
  (the code audit §2.3, closed and pinned by `runtime.init_contract`), and M8 turns that C++
  guard into an end-to-end Python check (§5 G);
* it is the **documented escape hatch** for a user who needs MPI beyond alouette's surface,
  same `MPI_COMM_WORLD`, so mixing is legal and supported by the ownership rule.

pybind11 itself contributes three mechanisms this design leans on, plus one version fact.
The mechanisms: `py::array_t` numpy integration with a **base object** (zero-copy views that
keep their owner alive), `py::keep_alive<Nurse, Patient>()` (exactly the "must outlive"
discipline our headers already document for `Model`/`OutputSeries`), and GIL policies (which
v1 deliberately does **not** use, see §4.5). The version fact is a measured constraint, not a
choice: the spack env Python is 3.14.5, and the pybind11 2.13.x line supports at most
Python 3.13, so the binding is built against the **3.x line** (`py-pybind11@3`); the exact
minimum workable version is an M8.0 measurement, not an assumption. numpy is the 2.x line
(spack `py-numpy`); its C-API break from 1.x is another reason to pin versions through spack.

## 2. The decisive technical facts

Four facts determine the design. Each is either measured already or is pinned by a check.

**Fact 1: the version pairing is a constraint.** Env Python 3.14.5 → pybind11 3.x (above);
numpy 2.x. M8.0's hello-world module build *is* the measurement, and it precedes any binding
code, the same "fail early on dependencies" pattern M0 used for heFFTe/MGIS.

**Fact 2: zero-copy is possible today, and it is temporary.** `Field` storage is a
host-accessible Kokkos view, LayoutLeft, offset `i + Nx*(j + Ny*k)`, axis 0 contiguous, so
a local slab *is* a C-order `double` array of shape `(nz, ny, nx)`, and `py::array_t` can wrap
it with no copy. But `data()` is a **device pointer** on a device build (that is why `host()`
refuses non-host-accessible storage), so the binding must go through a *guarded* accessor
that refuses loudly, and the M7 `Field` host-mirror rewrite will change this story. The
binding is therefore written against a `host_data()`-style accessor and its refusal, never
against `data()` pointer arithmetic. At M7 the binding's failure mode is a clear error, not a
wrong number.

**Fact 3: the binding adds no arithmetic, so bit-for-bit is the check.** Every double that
crosses the Python boundary is a `memcpy` (view wrap, scatter, gather). The solver, model and
FFT layers are the same C++ objects driven in the same sequence. Therefore: np=1 Python vs the
same call sequence in C++ must agree **hex-identically**, and `gather()` at np>1 must reproduce
the np=1 global field exactly. A tolerance here is not caution, it is a hole: anything looser
hides a transfer bug (dtype, stride, offset, stale buffer). Same reasoning as
`m2.np_match_serial` ("bit-for-bit, not merely close"), and the same reason this project's
rule exists: *a callable that mirrors a kernel is not a test of the kernel until something
compares them.* The comparison, not the mirror, is the check (§5 B/D).

**Fact 4: the collective contract is inherited, not designed away.** `step()`,
`lyapunov()`, `OutputSeries::write()`, `save_checkpoint()` are collective over the solver's
communicator. That is the physics and I/O architecture, and Python cannot change it. So the
binding's job is to make the contract visible and easy to keep, not to hide it: `rank()`
and `size()` are exposed, the collective methods are documented as collective, and the two
API decisions that remove the common rank-branches are taken in §4.3.

## 3. Gap analysis: what the current code does not have

Four gaps, each mapped to its minimal additive fix. Nothing here touches physics, the FFT
layer, or the integrator. If the binding ever seems to need such a change, that is a design
smell, not a to-do.

1. **`Runtime::init` needs `argc`/`argv`; a Python process has neither.**
   Fix: a no-argument overload synthesising `argc = 0, argv = nullptr` and calling the
   existing implementation (legal MPI; the ownership logic is untouched). C++ behaviour is
   unchanged. Pinned by extending `tests/test_runtime_contract.cxx`.
2. **`Field::data()` is unguarded.** The host-accessible guard lives in `host()`; `data()`
   hands out a raw pointer that is a device pointer on a device build (Fact 2).
   Fix: a guarded accessor (e.g. `host_data()`) applying the same refusal `host()` does.
   Pinned by extending `tests/test_field_contract.cxx`.
3. **No global↔slab transfer exists in the library.** The closest thing is the checkpoint's
   per-rank hyperslab selection into the global-shape HDF5 dataset (`io/Checkpoint.cxx`).
   The binding needs the in-memory version: `scatter` (global → slabs) and `gather`
   (slabs → global), designed in §4.3. The M2 gotcha is load-bearing here: the **solver's**
   `grid()` is the only authority for slab origins, never the grid passed to the
   constructor, which carries no decomposition information because the integrator works on a
   copy.
4. **Everything else needed is already public and already documented.** The generated model
   registry (`make_model` / `model_names`), the full `StabilizedSemiImplicit` lifecycle,
   `OutputSeries`, `derived_field`, checkpoints. The ownership rules ("must outlive the
   solver" / "the model and fields are borrowed") are written in the headers, and the binding
   *enforces* them with `keep_alive` instead of hoping.

Deliberately **not** moved: the CLI's `init_from_spec` (ICs from the declaration) stays in
the CLI for v1. Python's IC path is `set_field` with a numpy array, which is the point of
the milestone. Unifying the two is M8b, so the CLI does not grow a second master.

## 4. Proposed design

### 4.1 Module layout and build

Sources in `src/python/` (module TU plus per-class TUs), tests in `tests/python/`, under the
house file rules: Doxygen headers with rationale, `.cxx` never `.cpp`, `m8.*` ctest names.
The module target is `alouette`, copied to `build/python/` and imported via `PYTHONPATH`;
packaging is M8b. Build integration follows the contract: `ALOUETTE_BUILD_PYTHON` ON by
default, graceful STATUS + skip when pybind11 is absent (a C++-only checkout stays green),
**hard error** when the option was explicitly requested and the dependency is missing, so
"silently skipped" can never masquerade as "passed".

Two containment rules. `pybind11.h` appears in `src/python/` TUs **only**. No library
target sees it, `alouette_core` is untouched, and the public C++ headers gain only the two
additive items of §3. And the module never includes `HeffteBackend.h` (the code audit §2.5): the
solver owns the backend behind `FftBackend`, so the heFFTe header leak stays confined to the
one existing public header instead of reaching the Python surface.

### 4.2 The type surface

One decision shapes everything here: **numpy views are the only field representation.** A
`Field<double>` is never exposed as a separate opaque Python type. Data comes back as a live
`py::array_t<double>` view of shape `(nz, ny, nx)`, **always 3-shaped even when `Nz == 1`**,
which designs the `host(i, j)`-on-3D hazard class out of the API entirely (there is no 2D
accessor to misuse). The consequence for `OutputSeries::add`, which takes a `Field&` in C++:
a numpy view cannot be turned back into the `Field&` it wraps, so the Python series is
constructed with the solver and `add` takes a field *index*. That is the one place the
Python surface deliberately differs from the C++ one, and the reason is structural, not
stylistic.

- `alouette.init() / finalize() / rank() / size()` is the Runtime surface; `rank`/`size`
  read `MPI_COMM_WORLD` inside the module TU (the sanctioned `mpi.h`-in-`.cxx` pattern).
- `Grid(nx, ny, lx, ly, nz=1, lz=1)` wraps the two `SpectralGrid` constructors; validation
  (positive extents, positive finite lengths) is the C++ constructor's, so the refusals are
  already written and already tested.
- `Model(name)` comes from the generated registry. An unknown name raises **listing the
  available names**, mirroring the CLI's refusal so the two front-ends fail the same way.
- `Solver(grid, model, dt, scheme="stabilized")` is **one** Python class over the two C++
  schemes: `AdamsBashforthMoulton` derives from `StabilizedSemiImplicit` and overrides only
  `apply_update`, so a base pointer is fully functional, and a validated factory hides the
  C++ hierarchy. An unknown `scheme` is refused up front (same pattern as unknown models).
  Methods: `field(a)` (live view), `set_field(a, u)`, `set_field_local(a, u)`,
  `gather(a)`, `step()`, `advance(h, t)`,
  `time` / `dt` / `set_dt` / `set_substeps`, `lyapunov()`, `save_checkpoint(path)` /
  `load_checkpoint(path)`, the six ABM controls `set_predictor_order(order)` /
  `predictor_order()`, `set_corrector_order(order)` / `corrector_order()`,
  `set_corrector_steps(steps)` / `corrector_steps()` (C1 amendment, §8),
  `n_fields()`, `workload_report()`, and the local-slab
  origin/extent for advanced use.
- `model.derived_field(name, solver)` → a fresh owned array of the local slab (`"mu"`, `"c"`
  on grand-potential models), `None` when the model does not answer to the name. The C++
  `return false` contract, mapped to Python's "not provided" rather than an exception,
  because *asking* is not an error (the CLI probes `"mu"` and `"c"` the same way).
- `OutputSeries(directory, label, solver, format="ascii", append=False,
  restart_time=float("nan"))`: the binding derives
  `output_grid(solver.grid())` and the solver's communicator, so the user cannot pass the
  wrong grid. `format` accepts exactly `"ascii"`, `"binary"`, or `"hdf5"`;
  omitting the trailing keywords preserves the legacy three-argument construction and
  ASCII bytes. Invalid `format` values raise `ValueError` before creating the requested
  directory. `append` / `restart_time` forward directly to the existing collective C++
  constructor (C1 amendment, §8); no collector parsing or frame-index logic is
  duplicated in Python. `append=False` truncates/resets and ignores the cutoff; with
  `append=True` a missing or structurally valid empty collector resumes at frame zero,
  a finite `restart_time` drops entries with `time >= restart_time`, non-finite values
  impose no cutoff, and the resumed frame index is broadcast. Arbitrary or truncated
  existing collectors are refused before truncation, with unchanged bytes and a
  coordinated MPI failure. The solver remains
  constructor argument 4 for `keep_alive`.
- ASCII and binary selection write `.vti` serial / `.pvti` MPI frames with a `.pvd`
  collector; binary uses inline base64 with a UInt64 byte count. HDF5 selection writes
  collective `.h5` frames with an `.xmf` XDMF 3.0 collector and `(nz, ny, nx)` C-order
  datasets. `frame_path(f)` / `collector_path()` report the selected suffixes.
- `add(name, index)`, `add_derived(name, model)`, and `write(t)` retain their existing
  contracts. The C++ API's third registration form, `add_derived(name, FieldProvider)`,
  maps one-to-one onto a Python callable taking the numpy view and returning `bool`, and
  is included in v1 for the same reason it exists in C++: it is the escape hatch for a
  per-frame diagnostic that is neither a field nor model-derived, and it costs one
  `std::function` wrap.

### 4.3 The transfer layer

- **`set_field(a, u)`: the same global array on every rank.** Each rank copies *its own box*
  out of `u` using `solver.grid()`'s origin and extents. No communication, no collective,
  no rank branch in the common path: the data is replicated, so the operation is embarrassingly
  correct. Shape/dtype are checked on every rank and a mismatch is **refused with a message
  naming both shapes**, never truncated, never resampled. The replication costs
  `np × grid` doubles, acceptable at research grids, and stated in the docstring.
- **`set_field_local(a, u)`: this rank's own slab only.** `u` has the shape `field(a)`
  returns, `(lnz, lny, lnx)`, so the global array is not replicated. The copy itself has no
  communication, but the index and shape are validated through `core::collective_guard`:
  a rank-local mismatch becomes a `RuntimeError` naming the first failing rank on every rank,
  before the next FFT/collective, and the field is untouched. This is the scalable IC path;
  `set_field` remains the replicated-global convenience.
- **`gather(a)`: the global array on rank 0, `None` elsewhere.** Every rank publishes its
  box header with one `MPI_Allgather`; every rank validates the partition (bounds and total
  cell count) before the root allocates or any payload moves. The index is validated through
  `core::collective_guard`, and the root's allocation is reduced with
  `core::collective_failure`, so a rank-local bad index or a root allocation failure refuses
  uniformly instead of stranding senders. The payload is then sent to rank 0, which places
  each box. The box-copy pattern mirrors the checkpoint's hyperslab selection. It is a
  collective: every rank calls it. Returning on all ranks (a `Bcast`) was considered and
  rejected for v1: it multiplies memory by `np` and adds a case with no check needing it;
  the rank-0 idiom is the scalable default. Root still holds the global array, so this is a
  small-data analysis path, not a distributed reduction. A user who calls `.mean()` on `None`
  gets an immediate `AttributeError`, loud rather than silent.
- **The offset discipline is the check's business.** Origins come from `solver.grid()`, never
  the caller's grid (§3, item 3). `m8.rank_invariance` compares against the np=1 anchor *with a
  position-sensitive moment*, so an origin bug cannot pass the check: at np=4, a gather that
  placed every slab at origin 0 cannot reproduce the np=1 global field, which means the
  comparison itself is the negative control; no deliberately-broken variant is needed.

### 4.4 The shutdown contract

This is the part embedding codes get wrong, and it is why M8 owns a small piece of design
beyond wrapping functions. The hazard: a Kokkos `View` destructor running after
`Kokkos::finalize()` is undefined behaviour, and a Python interpreter tears down module
objects *after* `atexit` hooks run, so a naive "finalize at exit" module ships a
crash-on-exit that only fires with a live solver.

Three rules, all pinned by the embedding check:

1. **`alouette.finalize()` is strict.** It refuses while any `Solver` or `OutputSeries` is
   alive, naming what is still alive: mid-script teardown with live views is a real bug class
   and must not be papered over.
2. **The module's `atexit` hook is best-effort.** It finalises only when the live-object
   counter is zero; otherwise it prints a clear warning naming the objects and skips. At
   process exit, silently destroying objects the interpreter still owns would be surprising
   and ordering-fragile; skipping costs at worst an OpenMPI "MPI_Finalize was not called"
   warning, which is benign, instead of UB.
3. **Ownership does the heavy lifting.** If mpi4py or a launcher brought MPI up, alouette
   owns nothing and finalises nothing (the code audit §2.3). The counter itself is a plain static
   incremented in constructors and destructors, single-threaded under the GIL, which v1
   documents rather than locks.

The four exit paths: explicit `finalize()` clean; exit with nothing live (hook finalises);
exit with live objects (warned, skipped); mpi4py-owned MPI (no-op). These are four cases of
`m8.embedding_contract`, plus `import → init → finalize → init` cycling.

> **Amended 2026-10-13 (measured).** The cycling claim does not hold: Kokkos 4.7 refuses a
> second `initialize()` ("Kokkos can be initialized at most once"), so the "clean cycle"
> failed with a SIGABRT *inside Kokkos*, precisely the crash-instead-of-refusal the
> contract's philosophy rejects. `Runtime::init` now REFUSES a re-init after an OWNED
> teardown with a clear `std::runtime_error` (never a Kokkos abort); cycling remains legal
> only when the host owns the runtime and nothing was torn down. Pinned by the extended
> `runtime.init_contract` and by `m8.embedding_contract` case (d). See §8.

### 4.5 Threading and the GIL

- **The GIL is held through `step()`/`lyapunov()`/`write()`.** In the SPMD model there is no
  second Python thread, and `gil_scoped_release` would let a user's background thread race
  the solver. Releasing it is not a measured need, so it is not done (this project does not
  presume performance claims). pyAMReX is the precedent that the held GIL does not limit
  multi-rank scaling (§1.1).
- **`OMP_NUM_THREADS=1` under `mpirun`**, exactly as the C++ tests: Kokkos' OpenMP backend
  otherwise runs `nproc` threads in every rank. The `m8` ctest entries mirror
  `ALOUETTE_MPIRUN` verbatim.
- Free-threaded (3.14t) builds are **not supported and not claimed**; the spack env ships
  the standard GIL build.
- Two solvers in one process: serialised by the GIL, untested, documented as such. This
  also keeps the code audit §2.4 (backend re-entrancy) exactly where it is: latent, not new.

### 4.6 The error surface

C++ exceptions map directly: `std::invalid_argument` / `std::out_of_range` → `ValueError` /
`IndexError` with the message preserved; everything else → `RuntimeError`. The house rule
(errors are exceptions, never silent fallthrough) therefore carries into Python unchanged,
and every refusal the CLI has acquired a test for (unknown model, bad IC kind, bad shape)
gains its Python twin in `m8.binding_contract`.

The one thing that cannot be made safe: a rank-branched script that calls a collective on
only some ranks **deadlocks**, and no binding can detect this at a price worth paying. So it
is documented, loudly, in the module docstring: *every rank runs the same calls; branch only
around the use of return values, never around the calls.* Honest limitation, stated up
front.

### 4.7 Deliberate non-goals (v1)

From the contract (FFT/heFFTe/Kokkos/`for_each` unwrapped; models stay build-time codegen;
no pip; no GPU awareness: the binding refuses non-host-accessible storage; no new C++
physics), plus two this note makes explicit:

- **A numpy-free, buffer-protocol-only module is rejected.** `memoryview`-only would avoid
  the numpy dependency but re-implement numpy's stride/dtype handling with no consumer,
  numpy *is* the array boundary the contract chose.
- **`pybind11` trampolines over `Model` (Python-defined models) are M8b, not v1**, with the
  kernel-vs-callable rule attached: anything callable defined in Python must be compared
  against the compiled kernel in the same commit, the lesson of the two grand-potential
  bugs. Same for packaging, stubs, and unifying `init_from_spec` (all named in the
  contract's M8b so they cannot be silently absorbed).

## 5. Validation strategy

This table gives each check a **defensible reference** and what it catches, in the M3
note's format. The over principle is Fact 3: the binding adds no arithmetic, so the
strongest available equivalence is also the correct one.

| # | ctest | Reference (defensible, not "last Tuesday's output") | Failure caught |
|---|---|---|---|
| A | `m8.binding_contract` | The documented C++ contracts: `Field` layout (`include/alouette/core/Field.h` header block), the headers' ownership rules, `model_names()` vs `free_energies/` | dtype/stride/shape bugs; a "zero-copy" that is secretly a copy (write-through must change solver state); keep-alive violations (drop the model, keep using the solver); wrong-shape `set_field` accepted |
| B | `m8.serial_equivalence` | A purpose-built C++ anchor driver: same model, grid, dt, steps, same uniform IC, same call sequence | Any transfer bug: final mean, L2 and Lyapunov **hex-identical**; a position-sensitive moment catches offset bugs (the `m2.np_match_serial` anchor pattern, deliberately reused) |
| C | `m8.cli_reproduction` | The CLI itself, plus `gold::check` values; same declaration with a deterministic uniform `initial_condition` | Front-end divergence (dt/grid/steps plumbed differently); the energy curve CSV vs gold at sampled points |
| D | `m8.rank_invariance_{2,4}` | The np=1 Python result (itself anchored by B/C) | Scatter/gather origin bugs, the `oy0` class: a gather that ignores origins cannot match the np=1 global field, so the comparison is its own negative control; the collective path from Python |
| E | `m8.io_from_python` | `scripts/verify_vti.sh`, the real VTK reader, and a verifier that is itself tested (`io.verify_vti_script`) | Writer regressions; a stale derived `mu` in a frame (frame 1's `mu` checked against frame 1's state, per `io.derived_field`) |
| F | `m8.checkpoint_from_python` | `tests/test_checkpoint.cxx`'s cross-np pattern (the test shells out to mpirun) | np=4 Python save → np=1 Python load; continuation identity at np=1 |
| G | `m8.embedding_contract` | the code audit §2.3 + `runtime.init_contract`; the four exit paths of §4.4 | Double-init; tearing down foreign MPI; shutdown ordering (live objects at exit); init/finalize cycling |
| H | `m8.transfer_local_{1,2}` | The global-index formula applied to each rank's own slab; the np=1 anchor and the coordinated-refusal contract | A local scatter that ignores the slab origin; a rank-local bad index/shape that strands peers; a gather that allocates before validating or sends before the root is ready |
| I | `m8.io_formats_{1,2}` | Independent ASCII/base64/`h5dump` decoders, a serial C++ anchor, and rank-0 gathered state | Format plumbing, byte stability, base64 chunk/tail errors, HDF5 dataset order, and collective PVTI halo/extent mismatches |

All Python checks are single-rank runnable first; the mpirun entries reuse
`${ALOUETTE_MPIRUN}` with `OMP_NUM_THREADS=1`. The pre-M8 suite must stay green with the
option OFF **and** ON (that is the contract's exit check, not this note's addition). Doxygen
applies to the new `.cxx` files through the existing `docs.doxygen_clean` check, and the
known trap travels with it: pybind11 docstrings containing formulas need the same
`\verbatim` care as any other comment block.

**What is deliberately *not* a check:** performance. No binding-overhead or scaling claim is
made or tested beyond "multi-rank runs". Multi-rank *scaling* is mpirun's and the C++
layer's business, already checked by `m2.strong_scale`, and re-measuring it through the binding
would measure the script, not the solver.

## 6. Decisions taken

Decisions 1, 2 and the phasing are the contract's (§M8, 2026-10 amendment); they are listed
for completeness. Decisions 3–6 are this note's proposals, recorded here and implemented as
such.

| # | Decision | Consequence |
|---|---|---|
| 1 | **SPMD in-process embedding; no master/slave launcher** | Scripts look exactly like the C++ tests; the collective contract is inherited and documented, not hidden (Fact 4); `mpirun` is the launcher; the GIL is a non-issue for scaling (pyAMReX precedent) |
| 2 | **pybind11 3.x + numpy 2.x, spack-env Python only** | One interpreter in the story (the codegen one); the system 3.12 is unsupported; M8.0's hello-world is the version measurement |
| 3 | **One `Solver` class (validated scheme factory); live zero-copy views, always `(nz, ny, nx)`; `keep_alive` everywhere something is borrowed** | No C++ inheritance or `Field` type leaks to Python; the 2D-accessor hazard class cannot be expressed; ownership rules are enforced, not hoped for |
| 4 | **`set_field` replicated-global; `gather` rank-0-or-None** | No rank branch in the common path; the scalable default; the wrong-idiom failure is a loud `AttributeError`, not a silent wrong array |
| 5 | **The shutdown contract: strict explicit `finalize()`, best-effort `atexit`, ownership-based** | The four exit paths are all checked; no Kokkos-view-after-finalize UB; foreign MPI is never torn down |
| 6 | **Python-defined models, packaging, stubs, IC unification stay in M8b** | M8 closes green without them; the kernel-vs-callable rule is attached to trampoline models before anyone writes one |

## 7. Risks

- **pybind11 2.x → 3.x is a major-version hop**, and numpy 2.x broke the 1.x C API. The M8.0
  hello-world exists precisely to hit both before any real code does; if either proves
  incompatible with the env, the answer is to fix the spack pin, not to work around it.
- **The deadlock foot-gun cannot be detected, only documented.** A rank-branched script
  hangs with no useful message; the module docstring states the idiom, and every shipped
  example script is rank-safe so the copy-paste default is correct.
- **M7 coupling is real.** The zero-copy story depends on host-accessible storage, which M7's
  `Field` rewrite replaces; the guarded accessor makes that future failure a loud refusal
  (and the M7 milestone inherits a binding to revisit). The note does not claim GPU support.
- **The live-object counter is GIL-protected, not lock-protected.** Correct under the
  supported (GIL) builds; free-threaded builds are unsupported and unclaimed (§4.5).
- **Two solvers in one process** is serialised by the GIL and untested; the code audit §2.4
  (backend re-entrancy) stays latent rather than becoming a new promise.
- **Nothing here is verifiable on a GPU or at ≥1024 ranks**, and no performance claim is
  made. The note does not claim otherwise.

## 8. Executed outcome (2026-10-13)

**Status: implemented and checked.** All contract checks are green: the `m8.*` ctest entries
(binding contract, serial equivalence, CLI reproduction, np-invariance 1/2/4, io 1/4,
checkpoint, embedding), plus `examples.python_smoke` for the example mirrors. The full
suite is 90/90 with the option ON and stays green with `-DALOUETTE_BUILD_PYTHON=OFF`.

Measured facts:

- **Version pairing**: pybind11 3.0.4 × Python 3.14.5 × gcc 13.3, first as a throwaway
  probe (`/tmp/opencode/m8probe/`), then in-tree. `py-pybind11@3`, `py-numpy` and
  `py-mpi4py` were promoted from incidental `mgis` dependencies to root specs. A
  re-concretization could otherwise have dropped the binding's toolchain silently.
- **The checks caught four defects before release; none was physics:**
  1. `keep_alive<1, 2>` on the Solver constructor kept the GRID alive, not the model
     (the model is argument 3). Caught in check 3's review; pinned by check 1's
     drop-the-model case.
  2. `set_field` was written against an `(Nx, Ny, Nz)` axis order while `field()`,
     `gather()` and checkpoint datasets use `(Nz, Ny, Nx)`, `set_field(a, gather(a))`
     could not round-trip. The convention is now one everywhere.
  3. `add_derived(name, callable)` built the numpy view WITHOUT a base object, so
     pybind11 made the array own its data, a silent COPY: every callable write was
     discarded and the frames carried zeros. Check 5's tau identity caught it by
     parsing the FILES.
  4. the live-object counter was an anonymous-namespace variable in a shared header,
     one copy per translation unit once inlined, so the strict `finalize()` and the
     atexit hook always saw zero; the hook then finalised Kokkos under a live solver
     (the exact UB §4.4 forbids). Check 7 caught it in a subprocess.
- **One amendment to §4.4** (in the section, above): init after an OWNED teardown
  refuses with a clear exception, because Kokkos 4.7 cannot re-initialise.
- **One hardening the anchor forced**: at `-O3 -march=skylake` GCC contracts `sum += v*w`
  into an FMA (one rounding) while Python rounds twice, a measured 1-ulp `m1` mismatch.
  Check 2's anchor routes every product through a volatile `rounded_product()` fence
  (0 `vfmadd` in the object, measured); the full-field byte comparison remains the
  primary artifact and the scalar reductions are the second line.
- **Mirrors**: all C++ examples have Python mirrors beside them (twelve since the
  voxel input landed), rot-checked by the one `examples.python_smoke` ctest. The
  only bindings added for them beyond the M8 surface are
  `alouette.ThermalPhaseField(**params)`. The hand-written model is not in the
  JSON registry, so it needed its own constructor binding.

**Amendment (2026-10-16): the voxel input and `alouette.ThermalCell`.** By user
direction the module grew the Mérope pipeline: `read_structure`,
`VoxelStructure` (owned `ids`/`values` arrays), `PhaseMap`, `to_lambda`, and
`ThermalCell` itself (global-array constructor with internal single-axis
slicing, live `gradient` views, counted by the live-object counter so the
strict `finalize()` covers it), and, later the same day, the grayscale-PNG
reader `read_png_gray` (same `VoxelStructure` contract; gray value = phase
id). The design authority for that surface is
`docs/DESIGN_VOXEL_INPUT.md` §10 (decisions D9–D12) and §12 (the PNG
amendment); its checks (`voxel.python_binding`, extended with the PNG case,
and `voxel.python_rank_invariance_{1,2,4}`, the binding's slice proof) are
recorded there (§11), not here. The finalize/atexit messages
and this module's docstring were updated to name `ThermalCell` among the
counted classes.

Still open, as scoped: M8b (Python-defined models, packaging, stubs, `init_from_spec`
unification) and the M7 coupling. **G10 amendment (2026-11-19):** the periodic
CUDA `Solver`/`OutputSeries` surface is bound with explicit `device=` selection,
capability/placement queries, owned CUDA snapshots and staged setters/gather;
Host keeps the zero-copy view and remains the default; the historical G10 record is archived outside this repository.

**Amendment (2026-12-21): Track C C1 — Python output resume and ABM controls.**
The first Track C slice landed on this surface. `OutputSeries` gained the
trailing `append=False` / `restart_time=float("nan")` arguments, forwarded
directly to the existing collective C++ constructor: `append=False`
truncates/resets and ignores the cutoff; with `append=True` a missing or
structurally valid empty collector resumes at frame zero, a finite
`restart_time` drops entries with `time >= restart_time`, non-finite values
impose no cutoff, and the resumed frame index is broadcast (`frame_count()`
is the next frame index). The C++ PVD/XDMF collectors gained root-and-
collection validation, so arbitrary or truncated existing collectors are
refused before truncation with unchanged bytes and a coordinated MPI
failure; no collector or frame-index logic is duplicated in Python. `Solver`
gained the six ABM controls `set_predictor_order` / `predictor_order` /
`set_corrector_order` / `corrector_order` / `set_corrector_steps` /
`corrector_steps`: defaults `2/2/0`, orders `1..5`, steps `>= 0`; invalid
values propagate as `ValueError` without changing state, and every control on
a non-ABM scheme raises `RuntimeError` containing `scheme="abm"`.
Validation, history, and checkpoint policy remain in C++. Default-identity
testing follows the approved Track C C1 plan as authoritative: ASCII frame
and collector bytes are identical between default and explicit-default
construction, and binary/HDF5 decoded values and collector entries are
identical; raw `.h5` container bytes are timing-dependent (HDF5 object track
times), so no raw `.h5` byte stability is claimed. C1 changes neither the
GIL policy of §4.5 nor any other Track C slice; later slices require their
own design approval. Checks: `io.resume_pvd_{1,2}`, `io.resume_xdmf_{1,2}`,
`m8.io_resume_{1,2}`, `m8.abm_controls`.
