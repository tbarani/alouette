# Code audit — `alouette`

**Scope:** all of `include/`, `src/`, `tools/`, `cmake/`, `tests/` at the M2 close.
**Method:** read every production file end to end; compiled with `-Wall -Wextra` (they
were not on before this audit); ran the full suite; reproduced each suspected defect
before writing it down. Findings marked **[fixed]** were fixed during the audit.
**Size:** ~4.4k lines of production code (`include` 1.3k, `src` 2.5k, `tools` 0.66k),
~4.9k lines of tests — a test:code ratio above 1:1.

---

## 0. Summary

The code is in good shape. It is small, consistently structured, exception-based,
RAII-clean, and unusually well covered for its size. The audit found **no memory-safety
or correctness defect in the current build**, and the only critical bug it did find (a
heap overrun in the CLI at `np > 1`) is fixed.

The real risks are **not** bugs; they are three structural facts:

1. `Field` is a leaky abstraction that will have to be rewritten for M7 (GPU), not
   "made device-aware" as its comment claims.
2. The `np` ceiling is an upstream heFFTe defect (`docs/HEFFTE_LIMITATION.md`), and it
   caps the scaling goal well below the target.
3. Two documents (`DEVELOPMENT_PLAN.md` §5, and several header comments) state things
   the code does not do. Doc-vs-code drift is the most common defect class here.

---

## 1. Defects found and fixed

| # | Defect | Evidence | Severity |
|---|---|---|---|
| 1 | **CLI heap corruption at `np > 1`.** `init_grain`/`init_noise` looped to the caller's *global* `Nx/Ny` and wrote into the *local* slab; the end-of-run field means read past it the same way. | `mpirun -np 4` produced a different answer from `np=1` **and** `double free or corruption (out)` | critical |
| 2 | **Codegen silently accepted a typo in `helmholtz`.** `sympify` takes `phii` as a free symbol and `diff(expr, phi)` returns **0** — a model with no driving force, no error. | `sp.diff(sp.sympify('(phii**2-1)**2/4', locals={'phi':phi}), phi) == 0` | critical |
| 3 | **`.pvd` was invalid XML until `close()`**, contradicting its own comment that a killed run leaves a usable series. | the closing tags were only written in `close()` | high |
| 4 | **`np > split-axis` aborted with `Field: extents must be positive`** from inside the integrator, and `AGENTS.md` claimed those ranks were "silent, not an error". | measured: Ny=2, np=4 | high |
| 5 | **CLI ignored its own Output API** — one `OutputSeries` per field, so a 4-field model wrote 4 `.pvd` + 4 `.vti` per frame. | 160 files for a 40-frame run instead of 40 | high |
| 6 | `SpectralGrid` had **no validation**: `Nx=0` gave `dx = Lx/0` and an empty wavenumber table. | code | medium |
| 7 | **Null-deref before the null-check** in `check_slab`/`write_pvti_mosaic` (`fields.front().data->extent(...)` precedes the guard). | code | medium |
| 8 | **Malformed printf format** `"...within 2%)\n"` — `%)` is an invalid conversion (UB). | `-Wformat` | medium |
| 9 | **No `-Wall -Wextra` anywhere.** Turning them on found #8 plus 5 unused-variable/parameter warnings in generated code. | build | medium |
| 10 | Generated code emitted **unused locals** (`k2`, `z`, `grid`) depending on the model. | `-Wunused-*` | low |
| 11 | Stale `// comment` with a trailing `\`, flagged by `-Wcomment`. | build | low |

The build is now **warning-clean** under `-Wall -Wextra`, and 43/43 ctest pass.

## 2. Open findings

> **Status as of the documentation pass.** Findings 2.2, 2.3 and 2.9 are **closed**, and
> the parts of 2.1 and 2.8 that were reachable without a GPU are closed too. The rest are
> open and unchanged; each says so below. Closing notes name the test that pins the fix, so
> a regression is a failure rather than a re-reading.
>
> | Finding | Status |
> |---|---|
> | 2.1 `Field` not device-ready | **partly** — contract corrected, `host()` now refuses non-host-accessible storage, `FieldImpl` duplication removed; the mirror itself is still an M7 prerequisite (no GPU here to verify against) |
> | 2.2 Silent-wrong-answer footguns | **closed** — `host(i,j)` throws on a 3D field, and the dead 2D API (`transform`, `Field.tpp`, `for_each_2d`, `run_2d`, `Index2D`, `Kernel2D`) is deleted. Pinned by `field.access_contract` |
> | 2.3 `Runtime` init/finalize | **closed** — idempotent, with ownership tracking so MPI we did not initialise is not finalised. Pinned by `runtime.init_contract` |
> | 2.4 `HeffteBackendC2C` re-entrancy | open |
> | 2.5 heFFTe in a public header | open, now stated accurately in `AGENTS.md` |
> | 2.6 Duplicated sources of truth | open |
> | 2.7 I/O costs and limits | open |
> | 2.8 Test coverage gaps | **partly** — `np > Nz` IS now testable and tested (`m2.multiaxis`); the CLI smoke test is still missing |
> | 2.9 Contract vs code drift | **closed** — both stale claims fixed (`DEVELOPMENT_PLAN.md:22` and the CH minimum-S figure) |

### 2.1 `Field` is not device-ready, despite its comment — HIGH (for M7) — PARTLY CLOSED

**Closed here:** the comment was the actual defect in this finding, and it is fixed — the
header now states the real contract (hand-computed `LayoutLeft` offset, `data()` is a device
pointer on a device build, no host mirror). `host()` now refuses storage that is not
host-accessible instead of dereferencing device memory, and `FieldImpl`'s duplicate
`Nx/Ny/Nz` are gone.

**Still open:** the mirror itself. M7 remains a `Field` rewrite (mirror +
`Kokkos::deep_copy` + a real host/device split), not a tweak, and it is **unverifiable on
this machine** — there is no GPU.

The original text follows.


`include/alouette/core/Field.h` says *"M0 is CPU-only ... The M7 GPU milestone will make
this device-aware."* That understates the work:

* `host(i,j,k)` **does not use Kokkos indexing at all** — it hand-computes
  `i + Nx*(j + Ny*k)` and indexes the raw pointer. That is correct only while the
  backing view is host-accessible *and* `LayoutLeft`.
* `data()` returns `v->data()`, which on a device view is a **device** pointer.
* `sync_host()` / `sync_device()` are **no-ops**, and there is no host mirror.

So on a CUDA/HIP build, `host()` and every `for_each_3d` kernel that writes through it
would dereference device memory on the host. M7 is a `Field` rewrite (mirror + `Kokkos::deep_copy` + a real host/device split), not a tweak. Worth recording before M7 is
scheduled.

Also: `detail::FieldImpl` stores `Nx/Ny/Nz` **in addition to** `Field::Nx_/Ny_/Nz_` —
redundant state that can only ever disagree.

### 2.2 Silent-wrong-answer footguns in the field API — MEDIUM — CLOSED

**Closed.** `host(i, j)` on a field with `Nz > 1` now **throws** (naming the plane and
pointing at the 3-argument form) on both the mutable and const overloads, and the dead 2D
API is **deleted**: `Field::transform`, `Field.tpp`, `Runtime::for_each_2d`,
`detail::run_2d`, `Index2D` and `Kernel2D` all had zero call sites. Pinned by
`tests/test_field_contract.cxx` (`field.access_contract`).

Deliberately a `throw` and not an `assert`: asserts are compiled out in the Release build
that is actually tested, which is exactly how this hazard survived.

The original text follows.

* `host(i, j)` (2-arg) on a **3D** field silently addresses the `k = 0` plane. A 2D loop
  written against a 3D field therefore looks correct and touches one plane.
* `Field::transform` with a 2-arg (or `Index2D`) lambda, on a 3D field, invokes the
  kernel **`Nz` times per `(i,j)` with the same `Index2D`** — it re-does the `k=0` plane
  and never touches the rest.

`transform` and `Runtime::for_each_2d` have **zero call sites** — they are dead code kept
for M0/M1 compatibility. Deleting them removes both footguns at once.

### 2.3 `Runtime` init/finalize are not idempotent — MEDIUM (for M8) — CLOSED

**Closed.** Both are guarded (`MPI_Initialized`, `Kokkos::is_initialized`) and the library
now tracks **ownership**: if a host application already brought MPI up, we do not finalise
it on the way out. Pinned by `tests/test_runtime_contract.cxx` (`runtime.init_contract`),
which brings MPI up itself to simulate exactly that embedding.

The original text follows.

`Runtime::init` calls `MPI_Init` and `Kokkos::initialize` unconditionally; `finalize`
calls both unconditionally. There is no `MPI_Initialized` / `Kokkos::is_initialized`
guard. The M8 pybind11 milestone embeds the library in a Python process that may already
have MPI up, and a second `init` is an error. Cheap to fix, expensive to discover late.

### 2.4 `HeffteBackendC2C` is not re-entrant — MEDIUM (latent)

`forward()` and `inverse()` write through the **member** scratch buffers `workspace_` and
`real_scratch_`. Correct today because the integrator calls them sequentially per field;
a data race the moment the per-field loop is threaded or one backend is shared. Either
document it as single-threaded or make the scratch call-local.

### 2.5 heFFTe leaks into a public header — MEDIUM

`include/alouette/fft/HeffteBackend.h` includes `<heffte.h>` and defines
`heffte_backend_t` at namespace scope. The member type needs a complete type (legitimate),
but it means the "public API is backend-agnostic" claim holds only for `FftBackend`, and
every TU that includes the concrete class pays the heFFTe include cost. Consider moving
`HeffteBackendC2C` behind the factory so the header is not part of the public surface.

### 2.6 Duplicated sources of truth — MEDIUM

* **Geometry:** `SpectralGrid` and `OutputGrid` both carry `Nx/Ny/Nz`, `Lx/Ly/Lz`,
  `dx/dy/dz`, origin and local offsets; `output_grid()` copies one to the other. They can
  drift, and they already differ in convenience API (`is_2d()` vs `is_3d()`).
* **The FFT wavenumber convention** is implemented twice: inline in
  `SpectralGrid.cxx`'s `fft_wavenumbers` and again as `signed_mode` in
  `StabilizedSemiImplicit.cxx` for dealiasing. These must agree, and nothing enforces it.

### 2.7 I/O costs and limits — MEDIUM

* `write_pvti_mosaic` allocates a **full copy of every field per frame** (`ext`) to hold
  the halo layer. A snapshot therefore costs 2× the field memory. The halo is one row;
  writing it directly would avoid the copy.
* `OutputSeries::add` **refuses an empty field**, so the writer path cannot serve an idle
  rank even if heFFTe is ever fixed. This is the one place §3 of
  `docs/HEFFTE_LIMITATION.md` is incomplete.
* The `.vti` payload is ASCII (~2.5× the data). This is forced by the VTK reader on this
  stack (measured, `docs/`), not a choice — but it is worth knowing that a 1024³ 3-field
  snapshot is ~40 GB of text.

### 2.8 Test coverage gaps — MEDIUM — PARTLY CLOSED

**Partly closed.** The `np` gap is gone: the ceiling turned out to be heFFTe's reshape line
count rather than the empty pencil, so `np > Nz` **is** reachable and is now tested
end-to-end by `tests/test_m2_multiaxis.cxx` (`m2.multiaxis_np1`, `m2.multiaxis_np8`), which
also asserts that the two-axis path was actually taken. The CLI smoke test is still
missing.

Note for the first bullet: the codegen cross-check now covers **9** models, not 7 — the
checked-in `tests/reference/codegen_reference.h` had gone stale, because the generator
(`tools/gen_derivative_reference.py`) is not wired into the build. Regenerating it is a
manual step, and nothing currently enforces it.

The original text follows.

* The codegen cross-check validates `bulk_density` only on **uniform** fields (where the
  gradient term is identically zero), so the generated bulk density is checked at one
  value per model. The spectral *gradient* is covered through the integrator, but the
  generated `bulk_density` on a *non-uniform* field is not.
* Nothing tests `np > Ny` end-to-end (it cannot — see the heFFTe limit), so the
  empty-slab paths in `Field`, `run_2d/3d`, the writers and the checkpoint are
  **unreachable and therefore untested**.
* No test drives the CLI (the memory bug in finding #1 lived there). A single
  `mpirun -np 2` CLI smoke test would have caught it.

### 2.9 Contract vs code drift — MEDIUM — CLOSED

**Closed.** Both stale claims are fixed: the locked-decisions table at
`DEVELOPMENT_PLAN.md:22` now says S damps the nonlinear term and points at §5, and §5's
"minimum viable S is 4.0 for CH" is corrected to the measured `CH=0.00, AC=0.10` (the old
figure was the central-difference Lyapunov's wrap-around seam, not physics). The same stale
CH figure was corrected in `AGENTS.md`.

The retraction below is kept deliberately: a silently edited paragraph teaches nothing.

* **CORRECTED (this bullet was wrong as first written).** `docs/DEVELOPMENT_PLAN.md` §5
  (lines 176-188) **already** corrects the stability claim in detail — it states that
  increasing S *weakens* the linear damping, that S damps the nonlinear term, and that
  "unconditionally stable when S meets the curvature bound" is imprecise. The residual
  inconsistency is only the locked-decisions table at `DEVELOPMENT_PLAN.md:22`, which
  still reads "unconditionally stable". The audit originally claimed §5 itself was
  uncorrected; that was a misreading and is retracted here.
* Several header comments describe the M0/M1 state (`HeffteBackend.h` still frames
  everything as "M2 replaced it"; `AlouetteCodegen.cmake` says the codegen emits
  `{h,cpp}` when it emits `{h,cxx}`; `Runtime.h` says "2D elementwise kernels" while
  `for_each_3d` is the one actually used).
* The CLI is **2D-only** (`Nx/Ny` from the JSON; no `Nz`), so the 3D capability cannot be
  driven from the command line.

### 2.10 Minor — LOW

* `Field` copy/`host` on a **moved-from** `Field` dereferences a null `impl_`.
* `PvdWriter::count_` is incremented and never read — dead state.
* `main.cxx` calls `std::exit(2)` inside `next()`, bypassing `Runtime::finalize()`.
* `lyapunov()` uses **serial nested loops** for its reductions (correct — a parallel
  `for_each_3d` would race on the accumulator) while every elementwise op uses
  `parallel_for`. Consistent-by-necessity, but the "Kokkos-native" claim is partial.
* `spack.yaml` now requires `hdf5`, but the build recipe in `AGENTS.md`/`README.md` does
  not mention it (it is only needed at configure time via `FindHDF5`).

### 2.11 `gen_derivative_reference.py` cannot regenerate against the current declarations — MEDIUM — OPEN

**Found 2026-10, while regenerating the header to add SPDX lines.** The failure is in
*table evaluation*, not the header patch — the defect predates it.

Measured with a per-file probe (one declaration per run of the generator):

- All six **grand-potential** declarations (`gp_fixture`, `gp_fixture_dref`,
  `gp_fixture_l0`, `gp_fixture_m0`, `gp_mms`, `kks_two_phase`) fail with
  `TypeError: Cannot convert expression to float` — the generator predates the M3
  `grand_potential` schema and cannot evaluate the bulk density of a phase-mixture
  declaration. The other nine declarations regenerate cleanly.
- The checked-in `tests/reference/codegen_reference.h` lists **8** models
  (`grain_growth`, `mms_ac`, `mms_ch`, `ostwald_ripening`, `pfhub_bm1`, `pfhub_bm1_m1`,
  `pfhub_bm1_nograd`, `spinodal_ch`); `double_well_ch` and the six grand-potential
  declarations are absent — 8 listed where `free_energies/` has 15.

**Consequence:** `codegen.sympy_crosscheck` passes, but its independent-sympy-path
cross-check covers only the pre-M3 model set. The grand-potential models — the very
models whose generated kernels produced the two costliest bugs of the project
(AGENTS.md, "the two bugs that cost the most") — have **no** cross-check at all.
A passing green test is here masking uncovered declarations, not covering them.

**Fix:** extend the generator to evaluate the `grand_potential` block's mixture bulk
density per sample tuple, regenerate, and pin the model count against
`ls free_energies/*.json | wc -l` so the header cannot silently shrink again.
Deliberately **not** done in the license commit that found it — it is M3-scope work.

## 3. What is genuinely good (do not regress)

* **No raw `new`/`delete`/`malloc` anywhere**; every resource is RAII. No `assert` in
  production; no `using namespace` in headers; polymorphic bases have virtual
  destructors; `reinterpret_cast` only at the two documented boundaries.
* **Verification culture.** Gold samples print the computed value, negative controls prove
  the gates have teeth, and VTK output is checked with the real `vtkXMLPImageDataReader`
  rather than a regex. Several of this audit's findings came from *disbelieving* a passing
  test and reproducing by hand — the tests are good enough that this is how defects
  surface.
* **Honest scope.** The unmeasurable gates (≥1024 ranks, GPU) are explicitly unclaimed,
  and limitations are written down with numbers rather than hand-waved.
* **Test:code ratio > 1**, no TODOs, warning-clean.

## 4. Recommended order of work

1. **Resolve the plan/code conflict on S** (§2.9) — it is a contract document; leaving a
   false stability claim in it is the highest-value cheap fix.
2. **Delete the dead 2D API** (`Field::transform`, `for_each_2d`) (§2.2) — removes two
   silent-wrong-answer footguns.
3. **Add the CLI smoke test** at `np=2` (§2.8) — the only critical bug of this audit
   lived in code with no coverage at all.
4. **Guard `Runtime::init/finalize`** (§2.3) — cheap now, blocking at M8.
5. **Decide the `np` ceiling strategy** (§2.5 of `HEFFTE_LIMITATION.md`) — multi-axis
   split or a new backend. This gates the scaling goal, so it wants a decision before M3
   work fills the schedule.
6. **Plan the `Field` rewrite as an M7 prerequisite**, not as part of M7 (§2.1).
