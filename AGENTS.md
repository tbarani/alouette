# AGENTS.md

`alouette` — Fourier-spectral solver for **phase-field microstructure evolution** and
**FFT-based homogenization**, with MFront/MGIS constitutive behaviours.

Stack: **C++20 · MPI (pencil decomposition, target: thousands of cores) · Kokkos** for
portability · **heFFTe + FFTW3** (FFT) · **sympy** (free-energy codegen) · MFront/MGIS
(behaviours). Free energies are **declared in JSON and code-generated** — derivatives are
never hand-coded.

**The implementation contract is `docs/DEVELOPMENT_PLAN.md`** (milestones M0–M8 with
numbered exit gates). Do not start coding without reading it.
`docs/PLAN_REVIEW.md` is the closed review/history, not the contract.

Scope: Cahn–Hilliard, multi-phase grain growth (multi-OP Allen–Cahn), grand-potential
(KKS/Plapp) — microstructure only, no fracture/damage. Steady thermal homogenization,
then elastic. **Periodic BCs only.** 2D gated before 3D at every milestone.

## Status
**M2 gates green — `ctest` is 26/26 (~192s).** The heFFTe pencil decomposition is in:
the global grid is split along y into one pencil per rank, and **np ∈ {1,2,4,8}
reproduce the M1 serial result bit-for-bit** (verified against fixed anchors, with
a negative control that fails when the y-offset is broken). Parallel `.pvti`
mosaics load in a real VTK reader with no seams. Strong scaling on this box:
1.84× at 2 ranks, 2.90× at 4 (its 4 physical cores), degrading at 8
(hyperthreads). **Not yet done in M2: 3D CH/AC and checkpoint/restart** — see
`docs/DEVELOPMENT_PLAN.md` §6 M2.

**M1 closed** (was: 2D serial Cahn–Hilliard + multi-OP Allen–Cahn, stabilized
semi-implicit, codegen free energies, 17/17 ctest). PFHub BM1(a) runs two
mobility cases (M=1 tight vs published; M=5 documents a benchmark
inconsistency) — see `docs/DEVELOPMENT_PLAN.md` §9.

**Next: 3D CH/AC, then checkpoint/restart, to finish M2; M3 (grand-potential) after.**

## M1 — launch brief
**Scope.** 2D serial (single-rank) phase-field: **binary Cahn–Hilliard** + **multi-phase
Allen–Cahn (grain growth)**, integrated with **stabilized semi-implicit** on
codegen-driven free energies. No mechanics, no grand-potential yet (those are
M3+).

**Re-engage the reusable session `fix-2`** (it knows the public API and the
spack toolchain); pass it the M1 spec below.

**What to build.**
- Extend the `Model` interface with the multi-field / per-component bits the
  current single-scalar interface doesn't carry: `n_nonconserved`, `n_conserved`,
  per-field spectral linear operator `L(k)`, `explicit_rhs(Fields)`, `stabilization()`,
  `lyapunov(Fields)`, `conserves_mass(field)`. Keep it Kokkos-free in the header.
- Implement `time/StabilizedSemiImplicit.cxx` — spectral IMEX with the stabilization
  constant `S` in the `1/(1 + dt·(S − L̂))` denominator. Iterate via the existing
  `Runtime::for_each_2d`. Dealiasing (2/3 rule) on the nonlinear term is mandatory.
- Wire a `cli` command `phase_field_run --model <json> --steps N --dt dt --out out/`.
- Add two more free energies under `free_energies/`: a multi-OP grain-growth
  `json` (Fan–Chen) and a second CH variant for the spinodal decomposition test
  (e.g.
  different κ or non-symmetric well).

**Gates (all must pass before M2).**
1. CH mass conservation < 1e-12 relative over 10k steps.
2. **Declared Lyapunov functional monotonically non-increasing every step.**
   S damps the nonlinear term (not the linear one); the inner loop is a single rhs
   evaluation, so an S that is too small is the most likely failure mode — the
   negative-control test pins the minimum viable S at CH 4.0 / AC 0.10.
3. CH early spinodal growth matches analytic `σ(k) = −Mk²(f''(φ₀) + κk²)` to within
   2% on the peak wavenumber and peak rate.
4. **Multi-OP AC: shrinking circular grain** — `R²(t) = R₀² − 2Mκt` to within
   discretization error; flat interface stays flat (zero normal velocity
   modulo round-off).
5. **dt-halving** gives first-order convergence (stabilized semi-implicit is
   1st-order; ratio ≈ 2.0 ± 0.1).
6. **Regression anchors:** add a CH test that loads the PFHub BM1 setup
   (single-Fourier-mode IC, exact analytic answer) and check the L2 at the
   published sample times; add an MMS Allen–Cahn regression (MMS source term
   injected by the codegen). Both tolerances should be set from the PFHub /
   Church–Promislow reference, not guessed.

**Forbidden in M1.** Mechanics, MGIS, MPI pencils, 3D, grand-potential,
GPU. All four of those are downstream milestones; this is 2D serial.

**Where to look.**
- Full design + locked decisions: `docs/DEVELOPMENT_PLAN.md` (M1 spec is §6 M1).
- PFHub / Church–Promislow regression references: `docs/DEVELOPMENT_PLAN.md` §9.
- Gotchas (energy-decay-is-per-model, mass-conservation-is-a-test, r2c vs c2c,
  Nyquist column, 1/N normalization): the existing AGENTS.md sections below.

## Environment facts — measured, do not re-derive
- `libfftw3-dev` is **absent** and `sudo` needs a password. **spack is the dependency
  manager**; never plan on apt.
- spack 1.0.1 lives at `/home/tommy/project_bis/spack` (not on PATH). Its builtin repo is
  at `/home/tommy/.spack/package_repos/fncqgg4/repos/spack_repo/builtin`. Envs are created
  under `spack/var/spack/environments/`.
- **spack 1.0 YAML gotchas** (both cost time): a trailing colon makes a spec
  `{'cmake@3.28': None}` and fails schema validation — write `- cmake@3.28`, no colon.
  Package names use **hyphens** (`nlohmann-json`, `py-sympy`) even though the repo
  directories are underscored.
- `kokkos` variants are `+openmp ~cuda ~rocm ~sycl` — there is **no `hip` variant**
  (ROCm is `rocm`). An invalid variant fails concretization, not just the build.
- Verified concretizable: `cmake@3.28`, `openmpi@4.1`, `kokkos@4 +openmp`,
  `fftw@3.3.10 +mpi +openmp`, `heffte@2.4.1 +fftw ~cuda ~mkl`, `tfel@5`, `mgis@3`,
  `nlohmann-json`, `py-sympy`. **`kokkos-fft` and `kokkos-kernels` are NOT in spack** —
  FetchContent if ever needed.
- MKL single-node FFTW3 works but exports **zero `fftw_mpi_*` symbols**. MKL is **not**
  needed (heFFTe + spack FFTW3 is the FFT stack); it is an optional heFFTe backend only.
- `tfel` / `mgis` are installed (M4 dep, not M0); Fortran bindings make `tfel` slow
  to build but they are not on the M0 critical path.
- **No GPU of any kind** on this machine; **only 8 cores**; the thousands-of-cores
  scaling gate and the GPU gate (M7) both stay open until hardware exists — never
  claim them.
- `/opt/moose` is a legacy MOOSE/Trilinos tree (Kokkos far too old). Ignore it.
- OpenMPI 4.1.6, g++ 13.3, cmake 3.28.3, Python 3.12.

## Build / test (verified, M0)
The spack env is the source of truth for include paths. `spack build-env --`
on spack 1.0.1 here errors with "spack build-env requires a spec"; use
`env activate --sh` to get a sourced PATH, then **also export `CMAKE_PREFIX_PATH`
to the env view** — the activate script does not set it, and a fresh
configure (no cached `build/`) needs it to find Kokkos, heFFTe, MPI,
nlohmann_json, etc. The flow is:
```bash
# One-time per shell: write the env-activation script.
SPACK=/home/tommy/project_bis/spack/bin/spack
# Note: the `-e -d <dir> env activate --sh` form errors on spack 1.0.1
# ("argument -e/--env: expected one argument"); the working form is
# `env activate -d <dir> --sh` (notice the flag order).
$SPACK env activate -d /home/tommy/projects/alouette --sh \
    > /tmp/alouette_env.sh

# In each build/test shell, source it AND export CMAKE_PREFIX_PATH to the
# env view. The view path is stable regardless of which spack invocation
# form works in the current version.
source /tmp/alouette_env.sh
export CMAKE_PREFIX_PATH=/home/tommy/projects/alouette/.spack-env/view:$CMAKE_PREFIX_PATH

# Configure, build, test (current M0 single-rank). Use a fresh build dir
# if the previous one is stale (e.g. after a toolchain change).
rm -rf build   # only when re-configuring
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
# One test:  ctest --test-dir build -R <name> -V
```
- Free-energy codegen runs at **build time** (needs `py-sympy`); generated
  sources land under `build/generated/`. To add a free energy, drop a JSON in
  `free_energies/` and add one line in `src/CMakeLists.txt` via
  `alouette_codegen_free_energy(<json>)` (see `cmake/AlouetteCodegen.cmake`).
- `compile_commands.json` is auto-generated at `build/compile_commands.json`
  (CMake `CMAKE_EXPORT_COMPILE_COMMANDS=ON`); `.clangd` points clangd at it for
  VSCodium.
- M0 tests are single-rank (`mpirun -np 1`); M2 will run scaling under
  `mpirun -np 4` and higher.

## Licensing
Project is **GPL** → FFTW3 (GPLv2+) as the default heFFTe backend is consistent. If it
ever changes to permissive, switch heFFTe to `stock`/`+mkl` and drop FFTW.

## Architecture
- `core → fft → models|thermal|mechanics → time → io → cli`; codegen in
  `tools/codegen_free_energy.py`, free-energy declarations in `free_energies/*.json`.
- `Model` carries **mixed conserved + non-conserved** fields; implementations are
  **generated** from JSON by sympy. Adding a free energy = adding a JSON. Adding a *kind*
  of PDE (e.g. grand-potential's local-equilibrium solve) = a new class behind the
  interface — never touch the integrator or FFT layer.
- All field containers are `Kokkos::View` **from M0** (the price of GPU pluggability).
- **No ghost layers** for spectral operators. Halos appear **only** if a real-space
  stencil or neighbor-based composite voxel is added (M6) — scope this, don't assume.

## Code patterns and best practices (enforced)
Every new file in `include/`, `src/`, and `tests/` is held to these rules. The
oracle review and the M0 baseline audit use this list as the rubric.

1. **RAII for all resources.** No naked `new`/`malloc`/`fftw_malloc` outside a
   constructor; no manual free in anything other than a destructor. heFFTe plans,
   MPI communicators, file handles, and any future resource must be owned by an
   RAII wrapper.
2. **`const` correctness.** Member functions that don't mutate state are `const`.
   Function arguments that aren't modified are `const T&` or `const T*` (or
   by-value for primitives). `const`-correctness is a hard gate, not a style
   preference.
3. **No `using namespace` in headers.** Allowed in `.cxx` (tests, main, internal
   files) but **never** in `include/alouette/...`. Every public symbol is
   qualified.
4. **Polymorphic bases have a `virtual` destructor.** `Model`, `FftBackend`, and
   any future abstract base use `virtual ~Foo() = default;` inline. Inline
   `= default` is enough — no companion `.cxx` is needed for the vtable.
5. **No C-style casts in new code.** Use `static_cast` for value conversion and
   `reinterpret_cast` **only** with a justifying comment, and only for the two
   sanctioned cases: (a) `Kokkos::complex<double>*` ↔ `std::complex<double>*` (the
   layout-compat case in the FFT backend), and (b) the documented
   `MPI_Comm` ↔ `void*` boundary in the FFT interface. No `const_cast` for
   const-correctness workarounds.
6. **No magic numbers in production paths.** Constants in named `constexpr`
   (e.g. `kCurvatureBound`, `k2pi`). Inline literals are allowed in `tests/` but
   should be promoted to a named constant when reused or when they're a *gate*
   (mass-conservation tolerance, spinodal growth-rate 2%, dt-convergence 0.1, etc.).
7. **Errors via exceptions or explicit `Result<T>`.** No silent fallthrough; no
   `assert` for user-recoverable conditions. `assert` is reserved for
   "this cannot happen" preconditions and is stripped in release builds by
   default.
8. **MPI-distributed code uses global reductions, not per-rank.** Every inner
   product, norm, and Anderson-least-squares weight is a `MPI_Allreduce` over
   the full grid. Per-rank sums are a correctness bug.

### Gold samples (`tests/reference/gold.h`)

A gate that only prints PASS/FAIL hides *what* was computed, so a slow drift or a sign
error can sit behind a loose tolerance. The physically significant tests therefore sample
one or more quantities at a defined point and check them against a stored reference,
printing both:

```
GOLD spinodal.peak_rate_sigma   computed=1.99900044847  reference=2  rel=5.00e-04 ok
GOLD ac_shrink.r2_slope         computed=-2.03615437241 reference=-2 rel=1.81e-02 ok
GOLD pfhub_bm1.F_at_t5_M5       computed=316.431334113  reference=316.434 rel=8.42e-06 ok
```

`gold::check` is relative, `gold::check_abs` absolute, `gold::record` prints without
gating. Rules: the reference must be something you can **defend** (an analytic result, an
independently recomputed number, or a published benchmark value) — not merely "what the
code printed last time". Where it is the latter, say so in a comment and tie the tolerance
to the discretisation error that justifies it. A gold sample is an *addition* to the
test's own assertion, never a replacement for it.

### Current audit (M0 baseline, verified)
- **No `using namespace` in `include/` or `src/`** — every symbol is qualified.
- **No raw `new` / `delete`** anywhere in `include/` or `src/`. Every resource is
  RAII or stack-allocated.
- **No `assert` in production** — `include/` and `src/` are clean.
- **`reinterpret_cast` (4 callsites, all sanctioned):**
  - `src/fft/HeffteBackend.cxx:34` and `src/core/Runtime.cxx:37`: the
    `MPI_Comm` ↔ `void*` boundary (keeps `mpi.h` out of the public surface).
  - `src/io/vti.cxx:55,57`: writing raw `double` bytes for the VTI binary spec.
  All four should carry a one-line `// reinterpreting because ...` comment so a
  future reader sees the policy immediately; add those during M1 cleanup.
- **M0 public API is Kokkos-free** and the file layout matches the
  "File layout convention" section below.

## File layout convention
- **Headers are `.h`.** Source files are **`.cxx`**. **No `.cpp` / `.hpp` anywhere.**
- **Public headers live under `include/alouette/...`** mirroring their
  subdirectory: `include/alouette/core/Field.h`, `include/alouette/fft/HeffteBackend.h`,
  `include/alouette/io/vti.h`, `include/alouette/models/Model.h`. Source files
  (`.cxx`) stay under `src/...`. The `include/` root is exposed via
  `target_include_directories(alouette_core PUBLIC ${CMAKE_SOURCE_DIR}/include)`;
  **never** add `${CMAKE_SOURCE_DIR}/src` to that list.
- Project-internal includes use the `alouette/...` prefix:
  `#include "alouette/core/Field.h"`, `#include "alouette/fft/FftBackend.h"`, etc.
  The generated free-energy header is the one exception: it is co-located with
  its `.cxx` in `build/generated/`, so the test and the generated source include
  it without a prefix as `#include "free_energy_<name>.h"`.
- Template implementations that must live in a header go in a **`.tpp`** file
  (e.g. `include/alouette/core/Field.tpp`), `#include`-d at the end of the
  corresponding `.h`. `.tpp` is include-only; do **not** list it in
  `target_sources` or in `add_library`.
- Every `.h` has a **companion `.cxx`**, *unless* the header is a pure-virtual
  interface whose destructor is `= default` inline (then no companion is needed —
  the inline destructor provides the vtable anchor). Concrete subclasses do need
  their own `.cxx`.
- Concrete classes whose members depend on heFFTe types must include `<heffte.h>`
  in the **header** (not just the `.cxx`), so the member type is complete at every
  TU that instantiates the class. This is why `include/alouette/fft/HeffteBackend.h`
  includes `<heffte.h>` directly.
- The codegen script (`tools/codegen_free_energy.py`) emits
  `build/generated/free_energy_<name>.h` and `..._.cxx`; the codegen CMake glue
  (`cmake/AlouetteCodegen.cmake`) lists the `.cxx` in `target_sources`. The
  generated header writes `#include "alouette/..."` for project headers and
  `#include "free_energy_{name}.h"` (no prefix) for the same-generated header.
- **Enforce** the rule with these checks before any commit:
  ```bash
  git ls-files 'src/**/*.cpp' 'src/**/*.hpp' 'tests/**/*.cpp' 'tests/**/*.hpp' \
              'include/**/*.cpp' 'include/**/*.hpp'   # must be empty
  # and any project-internal #include without the alouette/ prefix (besides
  # generated free_energy_*) must be a rebase mistake.
  ```

## FFT gotchas (these actually bite)
- r2c/c2r Hermitian storage has `Nx/2+1` columns; do **not** double the Nyquist column.
- Normalize every inverse by `1/(Nx·Ny·Nz)`. Verify heFFTe's layout in the M0 gate;
  pin the spack version.

## M2 MPI / pencil gotchas (measured; each one cost real time)
- **Do not construct `heffte::fft2d` with the full global box on every rank.** That is a
  *replicated* transform: numerically correct at any np, but every rank holds the whole
  grid and nothing scales. M1 passed with it, which is why it went unnoticed.
- **Use `heffte::split_world(world, {1, np, 1})` directly.** The tempting
  `make_pencils(world, make_procgrid(np), 0, source, order)` is a **no-op** here:
  `is_pencils()` is already true for a y-split source, so it short-circuits to a plain
  reorder and its `make_procgrid` argument is inert.
- **The feasibility guard is `np <= Nx`, not `np <= Ny`.** The pencils span x, and
  heFFTe reshapes them into y-pencils (splitting x across all ranks) to run the
  x-direction transforms. `np <= Nx` but `np > Ny` is legal and silently leaves `np - Ny`
  ranks with **zero-size boxes** (idle, not an error). `make_pencils` does **not** throw
  on any of this; the `fft2d` constructor does.
- **Thread the GLOBAL index offset through every spectral quantity.** A rank holding
  local `j` owns global mode `oy0 + j`, so `ksq`, `L(k)`, the source's `x`/`y`, and the
  2/3-rule dealiasing must all use `grid.ox0 + i` / `grid.oy0 + j`. A local-index-only
  `ksq` silently collapses everything to `k = 0` at `np = Ny`. This is the single most
  dangerous M2 bug class and it produces plausible-looking output.
- **`StabilizedSemiImplicit` works on a COPY of the grid**, so the `SpectralGrid2D` you
  pass in is never updated. Ask the solver where your slab is: `solver.grid()`,
  `solver.local_x0()`, `solver.local_y0()`. Filling an IC from your own `grid.oy0` (always
  0) gives every rank the same rows — a wrong IC that still looks self-consistent.
- **Time stepping is a choice, not physics.** `set_dt` changes dt between steps, and
  `set_substeps(n)` makes each `step()` take `n` inner updates of `dt/n` while advancing the
  clock by `dt` (this is Marlin's `spectral_solve_substeps`). Both default to off/1 and are
  bit-identical to before. They exist so the benchmark runners can mirror another code's
  schedule; a fixed effective dt and a substepped adaptive schedule agree to the
  discretisation level (measured 7e-4 on PFHub BM1a).
- **Anything with collectives must be called on ALL ranks.** `lyapunov()` gathers across
  the communicator; calling it from a single rank (e.g. inside `if (rank == 0)`) deadlocks.
  Idle ranks must take part too, with a zero-length send.
- **Set `OMP_NUM_THREADS=1` for multi-rank runs.** Kokkos' OpenMP backend otherwise runs
  `nproc` threads in *every* rank, so `-np 4` puts 32 threads on 8 cores and the run
  thrashes instead of scaling. The M2 ctest entries pass `-x OMP_NUM_THREADS=1`.
- **This box has 4 physical cores (8 hyperthreads).** `mpirun -np 8` needs
  `--oversubscribe`, and any "8-core scaling" claim is really hyperthread contention.
  Never claim the ≥1024-rank gate.
- **Verify VTK output with the real reader** (`scripts/verify_vti.sh`), never with a
  marker/regex check. Two writer bugs shipped past marker-only tests: a malformed `.vti`
  appended block, and a `.pvti` whose pieces did not overlap.
- **`.pvti` pieces must SHARE one point layer.** VTK's `vtkXMLPImageDataReader` rejects a
  disjoint partition ("No available piece provides data for the following extents") and
  requires adjacent pieces to overlap by one row, so a piece for rows `[y0, y1]` must also
  carry row `y1 + 1` — i.e. a one-row halo exchange. `write_pvti_mosaic` does this; the
  recorded `Source` must also be a bare filename (VTK resolves it relative to the `.pvti`).

## Numerics gotchas
- **Integrator: stabilized semi-implicit** (not plain IMEX-1, not convex splitting):
  `φ̂ⁿ⁺¹ = [(1+S·dt)φ̂ⁿ + dt·N̂ⁿ] / [1 + dt·(S − L̂)]`, `L̂≤0`. Note S damps the
  **nonlinear** term, not the linear one (`G−1 = −dtλ/(1+dt(S+λ))` weakens as S
  grows) — see `docs/DEVELOPMENT_PLAN.md` §5. Empirically minimum viable S: **CH
  4.0, grain-growth AC 0.10** (negative-control tests).
- Cahn–Hilliard: `L(k)=−Mκk⁴`. Allen–Cahn (grain growth): `Lᵢ(k)=−Mᵢκᵢk²`.
- **2/3-rule dealiasing is mandatory** on nonlinear terms (cubic aliases otherwise).
- **Energy-decay gate is per-model**: CH/AC in a closed system → Helmholtz F decreases.
  **Grand-potential: Ω is NOT monotone** — gate on the declared Lyapunov/Helmholtz
  functional, never on Ω.
- Mechanics uses a **finite-difference Green operator** (Willot HEX1), not the classical
  Moulinec–Suquet one (rings at sharp interfaces, fails at high contrast). Acceleration
  is **Anderson on `div τ`** with **global** `MPI_Allreduce` inner products (not per-rank).
- MGIS: integration points *are* voxels; borrow our buffers via `BehaviourDataView`/
  `StateView`, don't copy gradients/forces.

## Output
ParaView from M0: hand-written `.vti` + parallel `.pvti` + `.pvd`. No VTK dependency.
Microstructure input reads VTK legacy. At thousands of ranks, per-rank files bottleneck
— I/O sits behind an interface so an aggregated path (HDF5/ADIOS2) can be added.

### Snapshot API — use this, don't hand-roll file names
`io/Output.h` is the user-facing post-processing API. Describe **what** to save; the
writer handles the layout:

```cpp
alouette::OutputSeries out(out_dir, "spinodal",          // directory, label
                           alouette::output_grid(solver.grid()),
                           alouette::Runtime::mpi_comm());
out.add("phi", solver.field(0)).add("psi", solver.field(1));
for (...) { solver.step(); out.write(solver.time()); }
```

It creates the directory, names frames from the label (`spinodal_000000.vti`,
zero-padded so lexicographic order is chronological), writes several labelled arrays
into ONE frame, keeps one `.pvd` collector, and picks `.vti` (np=1) vs a `.pvti`
mosaic + per-rank pieces (np>1) by itself. `out.frame_path(f)` / `out.collector_path()`
give the paths so tests can assert on them.

Rules that come with it:
- **Take the grid from `output_grid(solver.grid())`**, never from your own
  `SpectralGrid2D`: the integrator works on a copy, so the caller's grid has no
  decomposition information (see the M2 gotchas above).
- Fields must be the solver's own (local-slab) fields, and all the same size.
- The lower-level `write_vti_2d*` / `write_pvti_*` functions are still there for the
  cases that genuinely need them; new code should go through `OutputSeries`.

### Visualization quick start
```bash
# Writes out_spinodal/spinodal_f0.pvd + 40 .vti frames (t=0..100):
#   homogeneous noise -> spinodal amplification -> phases separate -> coarsening.
./build/tests/spinodal_demo [out_dir] [steps] [snapshot_every]

# Independent check with the REAL VTK reader (use this, don't trust the writer):
./scripts/verify_vti.sh out_spinodal

# Then open in ParaView:
paraview out_spinodal/spinodal_f0.pvd
```
Run the demo *outside* the spack env (or from the project root) so output lands in
`./out_spinodal`; under ctest it lands in `build/tests/`. The CLI does the same with
`alouette phase_field_run --model free_energies/spinodal_ch.json --steps 2000 --dt 0.05
--snapshot-every 50 --out out`.

**`.vti` writer uses `format="ascii"` — do not switch to appended-binary.** An earlier
revision wrote an appended-binary block that ParaView *refused to open*, while the then
existing marker-only `test_vti` still passed. The binary form has several mutually
dependent pieces (file-format `version`, `header_type` UInt32/UInt64, the 8-byte length
prefix, the DataArray `offset`) and any error leaves the XML superficially well-formed.
ASCII has no such coupling, round-trips exactly (`.17g`), and costs ~2.5x size, which is
irrelevant for visualization. **Always verify output with `scripts/verify_vti.sh`** (real
`vtkXMLImageDataReader`) rather than with a marker/regex check.

## Related prior art (reference only — NOT a dependency)
- INL's **Marlin** (formerly **"Swift"**, `idaholab/swift` → `idaholab/marlin`): MOOSE +
  libTorch spectral solver; CH and Swift–Hohenberg examples. Dev: Daniel Schwen, LGPL-2.1.
- **AMITEX_FFTP** (Gélébart et al., CEA): closest reference for the mechanics path —
  2decomp pencils, FD Green operators, composite voxels, Anderson acceleration,
  UMAT/MFront behaviours, stationary diffusion.
- **Plapp 2011 / KKS 1999**: grand-potential formulation. **µSpectre**, **MFEM-MGIS**,
  **Cast3M**: cross-validation targets.
- This project is standalone. Do not pull in MOOSE or libTorch.