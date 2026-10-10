# Audit — physics, FFT path, and deployment readiness

**Phase:** audit and baseline only. No physics, operator, or architecture change was made.
**Commit:** `e70a3c3` (working tree clean at the start; no user changes were present or discarded).
**Evidence classes used throughout:** `[DOC]` documented intent, `[CODE]` inferred from
source, `[RUN]` observed by execution, `[OPEN]` unresolved ambiguity.

---

## 1. Physical model

### 1.1 Governing equations `[DOC]` `[CODE]`

Declared in `include/alouette/models/Model.h:15-43` and `docs/DEVELOPMENT_PLAN.md:157-168`:

```
du_a/dt = L_a u_a + N_a(u)
```

| Field class | Linear symbol `L_a` | Explicit term `N_a` | Equation |
|---|---|---|---|
| non-conserved (Allen–Cahn) | `-M_a κ_a k²` | `-M_a df/du_a` | `∂φᵢ/∂t = −Mᵢ(f'(φᵢ) − κᵢ∇²φᵢ)` |
| conserved (Cahn–Hilliard) | `-M_a κ_a k⁴` | `M_a ∇²(df/du_a)` | `∂φ/∂t = M∇²(f'(φ) − κ∇²φ)` |

Verified against the generated code: `FreeEnergy_double_well_ch::linear_symbol` emits
`s = -1.0 * 1.0 * k2 * k2` and `nonlinear_symbol` emits `s = -1.0 * k2`
(`build/src/generated/free_energy_double_well_ch.cxx:13-35`) `[RUN]`.

**Unknown fields:** real order parameters (dimensionless, non-dimensional phase-field
convention — `docs/DEVELOPMENT_PLAN.md` §7 states "phase field nondimensional"). Not
consumed by the CLI.
**Type:** scalar per field; the model is a *set* of scalar fields (multi-OP), not a vector
or tensor PDE. Homogenization (vector/tensor) is M4–M5 and **not implemented** `[CODE]` —
`src/` contains no `thermal/` or `mechanics/` directory.
**Material laws:** `κ_a`, `M_a`, `S_a` are declared per field in JSON
(`free_energies/*.json`) and compiled into the model `[DOC]`.
**Boundary conditions:** periodic only `[DOC]` (`DEVELOPMENT_PLAN.md:31`), enforced by the
Fourier discretization `[CODE]`.
**Initial conditions:** supplied by the caller; the CLI uses a hash-based noise field
(`src/cli/main.cxx:88-104`) or a tanh circular grain (`src/cli/main.cxx:106-133`) `[CODE]`.
**Sources:** optional manufactured source, per-field, code-generated from the JSON
`source` block; added inside `compute_nhat` `[CODE]`.
**Conserved quantities:** mass for conserved fields. Exact by construction: `L(0)=0` and
`P(0)=0`, so the zero mode is never touched by either term `[CODE]`. Confirmed by
`tests/test_ch_mass_conservation.cxx` and by the CLI reporting an unchanged mean `[RUN]`.
**Expected symmetry:** translational invariance (periodic), and for grain growth the
permutation symmetry of the order parameters.

### 1.2 Declared Lyapunov functional `[DOC]` `[CODE]`

`F = ∫ [ f(u) + Σ_a (κ_a/2)|∇u_a|² ] dV`, assembled by
`StabilizedSemiImplicit::lyapunov()` with a **spectral** gradient term. `Model` supplies
only `bulk_density` (generated `f(u)`) and `gradient_coeff` (`κ_a`)
(`include/alouette/models/Model.h:85-99`).

## 2. Numerical formulation

### 2.1 Discretization `[DOC]` `[CODE]`

Fourier pseudospectral on a uniform periodic grid; **no real-space stencil** for the PDE
(`AGENTS.md`, "No ghost layers"). Storage is 3D with `Nz = 1` for 2D
(`include/alouette/core/Field.h:8-13`). Wavenumbers follow the standard FFT ordering
`0,1,…,N/2−1,−N/2,…,−1` (`src/core/SpectralGrid.cxx:33-38`) `[CODE]`, and `ksq` reads
`kx[i+ox0]` — the **global** index (`src/core/SpectralGrid.h:62-75`) `[CODE]`.

### 2.2 What each FFT computes, and why `[CODE]`

Per field per step (`src/time/StabilizedSemiImplicit.cxx`):

| Call | Line | Purpose |
|---|---|---|
| `forward(u → uhat)` | `:173` | spectral state, for the diagonal linear operator |
| copy + `apply_dealias` + `inverse(→ ubl)` | `:186-190` | band-limited real field used to evaluate `n_a(u)` |
| `forward(nloc → nhat)` | `:203` | spectral nonlinear term |
| `apply_dealias(nhat)` | `:204` | 2/3 rule on the product |
| multiply by `Phat` | `:205-209` | applies `∇²` (`-M k²`) for conserved fields |
| optional `forward(source)` | `:219` | manufactured source |
| `inverse(uhat → u)` | `:231` | back to real space |
| `forward` in `lyapunov()` | `:327` | exact spectral gradient energy |

So the FFT is the *only* spatial operator: it provides differentiation, the dealiasing
filter, and the exact gradient energy. There is no other discretization to compare against.

### 2.3 Spectral operators actually implemented `[CODE]`

* `L_a = -M_a κ_a k²` (AC) / `-M_a κ_a k⁴` (CH) — diagonal, real.
* `P_a = 1` (AC) / `-M_a k²` (CH).
* `n_a = -M_a f'(u)` (AC) / `f'(u)` (CH).
* Dealiasing: zero modes with `3|m| > N` on each axis
  (`src/time/StabilizedSemiImplicit.cxx:20-21,138-141`).

**Sign and normalization audit.** Forward is unnormalized; the inverse uses heFFTe
`scale::full` = global `1/(Nx·Ny·Nz)` (`src/fft/HeffteBackend.cxx:147-149`) `[CODE]`.
This is independently pinned by `tests/test_fft_roundtrip.cxx:68-89`, which asserts both
the round trip and **Parseval** `Σ|φ|² == (1/N)Σ|φ̂|²` to `1e-13` `[RUN]`. The derivative
symbol is pinned against an analytic periodic function by
`tests/test_spectral_derivative.cxx` `[RUN]`. **No sign or normalization defect found.**

**Zero and Nyquist modes.** `L(0)=P(0)=0` for conserved fields → the mean is exactly
preserved `[CODE]` `[RUN]`. The Nyquist mode is a genuine mode of the c2c transform and is
not doubled; the dealiasing cut `3|m| > N` removes it from the nonlinear path `[CODE]`.

### 2.4 Time integration `[DOC]` `[CODE]`

`StabilizedSemiImplicit` (`include/alouette/time/StabilizedSemiImplicit.h:5-6`):

```
uhat^{n+1} = [ (1 + S·dt) uhat^n + dt·Nhat^n ] / [ 1 + dt·(S − Lhat) ]
```

`S` damps the nonlinear term; it does **not** strengthen the linear damping — the plan
already records this correctly (`DEVELOPMENT_PLAN.md:176-188`) and the negative control
measures it `[RUN]`. First order in `dt` (`tests/test_pf_dt_halving.cxx`) `[RUN]`.

An alternative scheme, `AdamsBashforthMoulton`, exists and is documented as first order
regardless of `predictor_order` (`include/alouette/time/AdamsBashforthMoulton.h`) `[RUN]`
(`tests/test_abm.cxx`). The default is the stabilized scheme.

### 2.5 Stopping and convergence `[CODE]`

There is **no in-solver convergence criterion**: the integrator runs a fixed number of
steps (`src/cli/main.cxx:245-248`). Convergence is assessed only by tests. Nothing to
audit for rank-local stopping decisions.

## 3. Execution model

* **Serial / MPI:** pencil decomposition, `split_world(world, {1,np,1})` for 2D and
  `{1,1,np}` for 3D (`src/fft/HeffteBackend.cxx:57-102`) `[CODE]`.
* **Threading:** Kokkos OpenMP for elementwise kernels only; FFTW/cuFFT threading is not
  configured. Multi-rank runs require `OMP_NUM_THREADS=1` or Kokkos oversubscribes
  (`AGENTS.md`) `[RUN]`.
* **GPU:** none. `Field::host()` is a raw host pointer and `sync_host`/`sync_device` are
  no-ops (`src/core/Field.cxx:151-155`) — see finding 3.
* **Collective operations:** every FFT, `lyapunov()`'s `MPI_Allreduce`, the checkpoint's
  collective HDF5 I/O, and the `.pvti` halo `MPI_Sendrecv` `[CODE]`.
* **Ownership:** `StabilizedSemiImplicit` owns *local-slab* copies of the fields and the
  FFT backend; the caller's `SpectralGrid` is never updated, so callers must ask
  `solver.grid()` (`AGENTS.md`) `[CODE]`.
* **Indexing:** global index = `local + grid.oX0`; every spectral quantity uses the global
  index (`src/core/SpectralGrid.h:68-75`) `[CODE]`.
* **Versions** `[RUN]`: g++ 13.3.0, CMake 3.28.6, OpenMPI 4.1.8, Python 3.14.5,
  sympy 1.14.0, HDF5 1.14.6, heFFTe 2.4.1 + FFTW 3.3.10, Kokkos 4.7.04 (spack view).

## 4. Representative case, traced end to end

`free_energies/spinodal_ch.json` — binary Cahn–Hilliard, one conserved field,
`κ=0.125, M=1, S=2`, `f = (φ²−1)²/4`:

1. `phase_field_run --model free_energies/spinodal_ch.json` parsed
   (`src/cli/main.cxx:150-176`).
2. `make_model("spinodal_ch")` → `FreeEnergy_spinodal_ch` (`:39-58`, `:196`).
3. The JSON has **no `grid` block**, so the CLI falls back to its own defaults
   `Nx=Ny=64`, `Lx=Ly=2π` (`:204-207`). *(The JSON is not self-describing here — see Q2.)*
4. `init_noise` fills the local slab from a hash of the **global** index and the seed
   (`:88-104`), so the IC is decomposition-independent `[CODE]`.
5. `StabilizedSemiImplicit solver(grid, *model, dt)` builds the pencil FFT, sets
   `grid.ox0/oy0/oz0` from the local box, and fills `Lhat`/`Phat`
   (`src/time/StabilizedSemiImplicit.cxx:47-119`).
6. `solver.step()` → `advance` → `forward_state` → `compute_nhat` → `apply_update` →
   `inverse_state` (`:162-252`).
7. Output via one `OutputSeries` with all fields in one frame; `.vti` at np=1, `.pvti`
   mosaic + per-rank pieces at np>1 (`src/io/Output.cxx`).
8. Diagnostics: global mean and `lyapunov()`.

## 5. Baseline — exact commands and observed results

### 5.1 Build (documented flow, reproduced from scratch) `[RUN]`

```bash
SPACK=/home/tommy/project_bis/spack/bin/spack
$SPACK env activate -d /home/tommy/projects/alouette --sh > /tmp/alouette_env.sh
source /tmp/alouette_env.sh
export CMAKE_PREFIX_PATH=/home/tommy/projects/alouette/.spack-env/view:$CMAKE_PREFIX_PATH
rm -rf build && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8          # 23 s wall, 0 warnings (-Wall -Wextra)
```

The documented instructions work. **One reproducible warning** on every configure (and
repeated once per target, ~40×):

```
runtime library [libgomp.so.1] in /usr/lib/gcc/x86_64-linux-gnu/13 may be hidden by
files in: /home/tommy/projects/alouette/.spack-env/view/lib
```

Investigated `[RUN]`: the view's `libgomp.so.1` is a symlink to spack `gcc-runtime-13.3.0`,
and `ldd` confirms the view's copy is what loads. The compiler is g++ 13.3.0, so the
versions match and this is **benign today** — but it is a latent ABI hazard if the
compiler and the spack `gcc-runtime` ever diverge. Reported, not changed (it is a
dependency-pinning decision).

### 5.2 Tests `[RUN]`

```bash
ctest --test-dir build
# 43/43 passed, 288 s wall (user 31m36s)
```

### 5.3 Representative case, 1 rank and 2 ranks `[RUN]`

```bash
./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json \
    --steps 200 --dt 0.05 --snapshot-every 100 --out /tmp/opencode/trace/np1
OMP_NUM_THREADS=1 mpirun -np 2 ./build/src/alouette phase_field_run \
    --model free_energies/spinodal_ch.json --steps 200 --dt 0.05 \
    --snapshot-every 100 --out /tmp/opencode/trace/np2
```

| np | Lyapunov `F` | mean(φ) | wall |
|---|---|---|---|
| 1 | 6.27723884696 | 0.000645090945182 | — |
| 2 | 6.27723884696 | 0.000645090945182 | — |
| 4 | 6.27723884696 | (same) | — |

Identical to 12 significant digits across rank counts, and the conserved mean is unchanged
by the dynamics. This is the baseline to preserve.

### 5.4 Output verification `[RUN]` — **this is where the audit found a real defect**

```bash
./scripts/verify_vti.sh /tmp/opencode/trace/np2b     # np=2 CLI output
#   READ ERROR spinodal_ch_000000.pvti
#   FAIL: 2 of 2 frames bad
```

The mosaic is **not** broken. Read with the correct reader:

```
vtkXMLPImageDataReader -> points=4096 dims=(64,64,1) scalars=u0     # 2D
vtkXMLPImageDataReader -> points=4096 dims=(16,16,16) scalars=u0    # 3D, np=4
```

The script is broken. See finding 1.

## 6. Five highest-risk correctness issues — ALL FIVE CLOSED

> **Status: F1–F5 are all fixed**, each with a test that pins it. The findings are kept in
> full because the *reasoning* is the durable part — several of them were initially
> misdiagnosed, and the corrections are recorded in place.
>
> | | Issue | Fixed by | Pinned by |
> |---|---|---|---|
> | F1 | the documented independent output check could not verify parallel output | reader chosen by extension; the mosaic's `<Piece Extent>` list is checked for coverage and for the shared layer | `io.verify_vti_script`, with a negative control |
> | F2 | `host(i, j)` on a 3D field silently addressed `k = 0` | it throws; the dead 2D API is deleted | `field.access_contract` |
> | F3 | `Field` cannot run on a GPU and the comments understated the work | the contract is now accurate and `host()` refuses non-host-accessible storage | `field.access_contract` (CPU side only — **the device path is unverified, there is no GPU here**) |
> | F4 | `Runtime::init`/`finalize` were not idempotent | guards plus ownership tracking | `runtime.init_contract` |
> | F5 | `.vti` wrote `Origin`/`Spacing` at 6 significant digits | full precision in the header stream | `test_vti` (exact round-trip of a non-representable spacing) |
>
> Two further stale numerical claims were found while fixing these and are also closed: the
> `DEVELOPMENT_PLAN.md:22` "unconditionally stable" row, and §5's "minimum viable S is 4.0
> for CH". See `CODE_AUDIT.md` §2.9.

### F1 — The documented independent output check cannot verify parallel output. **HIGH** — CLOSED


`scripts/verify_vti.sh:47` unconditionally instantiates `vtk.vtkXMLImageDataReader()`,
the **single-piece** reader. For a `.pvti` it returns 0 points, so the script reports
`READ ERROR` for every frame of every np>1 run — while the files are valid.

This matters more than a broken script normally would, because **three places claim this
script is the independent check for the parallel path**:

* `tests/test_m2_pvti.cxx:12` — "The independent check with a real VTK reader is scripts/verify_vti.sh";
* `tests/test_io_output_3d.cxx:13` — same claim;
* `AGENTS.md:343` — "**Verify VTK output with the real reader** (`scripts/verify_vti.sh`), never with a marker/regex check".

So the parallel mosaic was never actually validated through the path its own tests point
at; `test_m2_pvti.cxx` verifies by parsing XML (`:117`), not by reading with VTK. The
files happen to be correct (verified above by hand), but the *claim* is unbacked — which
is exactly the failure mode the script exists to prevent.

*Impact:* verification integrity for every multi-rank output, i.e. the deliverable that is
"first-class" per the README. A real mosaic regression would be reported as a script bug
and ignored.
*Proposed test:* select the reader by extension (`vtkXMLPImageDataReader` for `.pvti`,
`vtkXMLImageDataReader` otherwise), assert a non-zero point count **and** the expected
`GetDimensions()` against the `WholeExtent`, and wire it into ctest so the claim in the
test headers is backed by a running check.

### F2 — `Field::host(i, j)` on a 3D field silently addresses the `k = 0` plane. **HIGH**

`include/alouette/core/Field.h:56-59` declares 2- and 3-argument forms;
`src/core/Field.cxx:132-137` implements the 2-argument one as
`linear_index(Nx_, Ny_, i, j, 0)` — i.e. **k = 0, silently**. On a field with `Nz > 1` a
2D loop therefore looks correct and touches one plane. The same hazard exists in
`Field::transform` (`include/alouette/core/Field.tpp:19-29`, where a lambda taking
`Index2D` was invoked `Nz` times per `(i,j)` with the same indices). **Both are now
fixed**: the 2-argument `host(i,j)` throws on a field with `Nz > 1`, and `transform`,
`Field.tpp`, `for_each_2d` and `run_2d` were deleted as dead code (zero call sites).
Pinned by `tests/test_field_contract.cxx` (`field.access_contract`).

The CLI uses the 2-argument form throughout its initial conditions and its mean
diagnostic (`src/cli/main.cxx:88-133`, `:250-262`). Today the CLI is 2D-only (`:204`), so
this is latent — but the library is 3D-general (`tests/test_m2_3d.cxx`), and the moment
the CLI gains a `Nz` the IC would fill one plane and the run would start from a
degenerate state with no error.

*Impact:* silent wrong answer (not a crash) in any 3D caller that follows the 2D idiom.
*Proposed test:* construct a `Field<double>` with `Nz = 4`, write through the 2-argument
form in a 2D loop, then assert that the `k>0` planes are **unchanged** — pinning the
hazard. The fix (delete the 2-arg overload, or require `Nz == 1` for it) is a one-line
API change that needs approval because it touches a public header.

### F3 — `Field` cannot execute on a GPU, and the current comments understate the work. **HIGH for the target deployment**

`include/alouette/core/Field.h:15-17` says M7 "will make this device-aware". In fact:

* `host(i,j,k)` **does not use Kokkos indexing** — it hand-computes
  `i + Nx*(j + Ny*k)` and indexes the raw pointer (`src/core/Field.cxx:129-148`), correct
  only while the view is host-accessible and `LayoutLeft`;
* `data()` returns `v->data()` (`:171-179`), a **device** pointer on a CUDA/HIP build;
* `sync_host()` / `sync_device()` are **no-ops** (`:151-155`) and there is no host mirror.

On a GPU build every `for_each_3d` kernel writes through `host()`, so the physics kernels
would dereference device memory on the host — undefined behaviour, not a slow path. There
is also no mechanism (no mirror, no deep copy) to make it correct.

*Impact:* this is the single largest piece of work between the current state and the
stated NVIDIA target. It should be planned as an **M7 prerequisite**, and it is the reason
the GPU path cannot be "accelerate the FFT only".
*Proposed test:* an execution-space test that is meaningful on both builds — fill a field
through `transform`, `sync_host`, and read it back with a plain host accessor — which
fails today on a device build and passes on CPU. (Cannot be run here: **no GPU exists on
this machine**; this remains an unverified assumption until hardware is available.)

### F4 — `Runtime::init` / `finalize` are not idempotent. **MEDIUM**

`src/core/Runtime.cxx:32-42` calls `MPI_Init` and `Kokkos::initialize` unconditionally, and
`MPI_Finalize`/`Kokkos::finalize` unconditionally, with no `MPI_Initialized` /
`Kokkos::is_initialized` guard. A second `init` is an MPI error, and this is exactly the
situation for a library embedded in a Python process (M8 pybind11) or a process launched
by a GPU-aware runtime that has already initialised MPI.

*Impact:* hard failure at initialisation in the intended deployment scenarios; cheap to fix
now, expensive to diagnose later.
*Proposed test:* call `Runtime::init` twice, then `finalize` twice, and require no error
and a usable communicator afterwards.

### F5 — The `.vti` geometry is written with 6 significant digits while the data is exact. **MEDIUM**

The payload is written with `std::setprecision(17)` (`src/io/vti.cxx:115`) and
round-trips a double exactly, but `Origin`/`Spacing` are emitted through the header
`ostringstream` at **default precision** (`:92-101`). Observed `[RUN]`:

```
recorded: Spacing="0.0981748 0.0981748 1"
true:     0.098174770424681035        (2*pi/64)
```

Relative error ~3e-7. Any post-processing that reconstructs coordinates or computes a
gradient from the file's `Spacing` inherits it, and the error is invisible because the
field values themselves are exact.

*Impact:* silent loss of accuracy in derived quantities computed from snapshots — a data
contract defect, not a solver defect.
*Proposed test:* write a field, parse `Origin`/`Spacing` back out, and require agreement
with `grid.dx/dy/dz` to 1e-15 relative.

### Secondary findings (recorded, not in the top five)

* `tests/test_fft_roundtrip.cxx:45-46` uses `assert(...)`, which is a **no-op** in the
  Release build (`NDEBUG`), so those two shape checks never execute in the configuration
  that is actually tested. `[RUN]`
* The `.pvti` convention requires adjacent pieces to **share one point layer**
  (`src/io/pvti.cxx`), so the piece files overlap: `Piece Extent="0 63 0 32 0 0"` and
  `"0 63 32 63 0 0"` both contain row 32 `[RUN]`. VTK handles this correctly, but any
  consumer that concatenates piece files double-counts that row. Documented in `AGENTS.md`
  as a VTK requirement; worth an explicit warning in `pvti.h` since the pieces are
  individually readable and look independent.
* The decomposition cannot leave a rank empty — a heFFTe defect, capped and documented in
  `docs/HEFFTE_LIMITATION.md`. **Superseded**: the ceiling was re-measured and the empty
  pencil is NOT what bounds `np`. The real bound is heFFTe's reshape line count,
  `np <= min(Ny·Nz, Nx·Nz, Nx·Ny)`; the backend now splits two axes for 3D and the old
  `np <= Nz` figure is gone. Pinned by `tests/test_heffte_rank_ceiling.cxx` and
  `tests/test_m2_multiaxis.cxx`.
* `docs/CODE_AUDIT.md` §2.9 states that `DEVELOPMENT_PLAN.md` §5 "still claims
  unconditional stability". That is **wrong**: §5 (lines 176-188) already corrects it in
  detail. The residual inconsistency is only the locked-decisions table at
  `DEVELOPMENT_PLAN.md:22`, which still says "unconditionally stable". My earlier report
  overstated this and should be corrected.
* `README.md:20` says "ctest 40/40" and `README.md:26` says checkpoint/restart is "not yet
  done" — both stale (43/43; checkpoint is implemented on parallel HDF5). `[RUN]`

## 7. FFT backend recommendation: **retain** — do not migrate, do not wrap

The premise "preferred: heFFTe + FFTW for CPUs and heFFTe + cuFFT for GPUs, but do not
migrate merely to match" resolves cleanly here: **the repository already is that stack.**

* `docs/DEVELOPMENT_PLAN.md:20` locks heFFTe (`+fftw`) + FFTW3; `spack.yaml` installs
  `heffte@2.4.1 +fftw ~cuda ~mkl` and `fftw@3.3.10 +mpi +openmp` `[CODE]`.
* The GPU milestone already names heFFTe `+cuda` with cuFFT (`DEVELOPMENT_PLAN.md:306`).

Comparing the four options:

| Option | Assessment |
|---|---|
| **1. Keep** | Correct. Already heFFTe+FFTW; conventions verified by Parseval and an analytic derivative test. |
| **2. Add an adapter** | **Already exists.** `FftBackend` (`include/alouette/fft/FftBackend.h`) is a 6-method interface with no backend type in it; `HeffteBackendC2C` is one implementation behind a factory. This is the seam a cuFFT/Kokkos-FFT backend plugs into. **No new abstraction is justified.** |
| **3. Migrate** | Nothing to migrate to: heFFTe+FFTW *is* the preferred CPU stack, and heFFTe is already the GPU vehicle. A migration would be churn with no measurable benefit. |
| **4. Defer** | Not applicable — the backend is already the target one. |

**Recommendation: retain**, and keep the existing `FftBackend` seam. The concrete CPU work
is not a backend change at all; it is (a) plan/workspace reuse and removing per-frame
allocations (§2.7 of `docs/CODE_AUDIT.md`), and (b) the `Field` host/device split (F3)
before any GPU work. Any performance claim must come from the application-level benchmark
in §8 of the brief, not from isolated FFT timings.

One backend-adjacent item does need a decision: the **empty-pencil ceiling** (F-secondary).
Options are a multi-axis split or a different backend; that is a design decision, not an
audit finding, and it gates the scaling target.

## 8. Unresolved questions and ambiguities

**Q1 (affects physics).** `f(u)` is declared as the *Helmholtz* free energy and `κ_a` as
the gradient coefficient, but the JSON gives no units and no reference state. The phase
field is non-dimensional by convention. **Question:** is the intended convention
`f` dimensionless with `κ` carrying the length² scale (current behaviour), or are the
coefficients dimensional? This does not change the equations but it changes how any
future comparison to a dimensional experiment must be set up. Not blocking.

**Q2 (affects reproducibility, not physics).** `free_energies/spinodal_ch.json` has no
`grid` block, so the CLI silently substitutes `64×64, L = 2π` (`src/cli/main.cxx:204-207`).
The same JSON therefore means different things depending on who reads it. **Question:**
should the grid be mandatory in the JSON (or echoed into the output), so a run is
self-describing? This is a file-format change and needs approval.

**Q3 (affects the M3 plan).** The `Model` interface has no notion of a local-equilibrium
solve, which grand-potential (M3) needs. `docs/DEVELOPMENT_PLAN.md:164-168` describes the
formulation but not how it maps onto `explicit_rhs`/`linear_symbol`. **Question:** is M3
intended as a new `Model` subclass with an inner local-equilibrium solve, or as a new
integrator? This determines whether the `Model` interface must change before M3.

**Q4 (unverifiable here).** GPU and multi-node behaviour cannot be established on this
machine — there is no GPU and only 4 physical cores. Everything in F3 and any
`np ≥ 1024` claim is **unverified** and must not be reported as tested.

## 9. Prioritized next steps

Ordered by risk reduction per unit of work; all reversible and none touching the
governing equations.

1. **Fix `scripts/verify_vti.sh` to pick the reader by extension, and wire it into ctest.**
   Restores the independent check that three files currently claim. (F1)
2. **Correct `docs/CODE_AUDIT.md` §2.9** and the two stale `README.md` lines. My own
   report contains a wrong finding; that is worse than no report. (doc-only)
3. **Add the 3D `host(i,j)` hazard test**, then decide the API fix (delete the overload or
   assert `Nz == 1`). (F2) — *public header, needs approval for the fix, not the test.*
4. **Make `Runtime::init/finalize` idempotent.** (F4)
5. **Write `Origin`/`Spacing` at full precision.** (F5)
6. **Decide the `np` ceiling strategy** (`docs/HEFFTE_LIMITATION.md` §5) before M3 fills
   the schedule — it gates the scaling target.
7. **Plan the `Field` host/device split as an M7 prerequisite**, not as part of M7. (F3)
8. Only then: CPU performance work (plan/workspace reuse, removing per-frame allocations),
   with an application-level benchmark harness per §8 of the brief.

**Explicitly not recommended now:** any FFT backend migration (nothing to migrate to), any
change to the governing equations or operators, and any GPU implementation before F3 is
resolved.
