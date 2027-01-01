# The Fourier spectral layer: theory and conventions

**Audience:** someone who has read `AGENTS.md` and wants the *why* behind the FFT
conventions, not just the gotcha list. The authoritative gotcha list is
`AGENTS.md` ("FFT gotchas", "M2 MPI / pencil gotchas") and `HEFFTE_LIMITATION.md`;
this note explains the mathematics those rules encode.
**Status:** live. Code reference: `include/alouette/fft/`, `src/fft/`,
`include/alouette/core/SpectralGrid.h`.

---

## 1. The discrete Fourier transform and the signed-mode convention

On a periodic grid of `N` cells with spacing `dx = L/N`, the DFT pair used here is

```
f_n  = (1/N) sum_{k=0}^{N-1} fhat_k exp(+2 pi i k n / N)      (inverse)
fhat_k = sum_{n=0}^{N-1} f_n exp(-2 pi i k n / N)              (forward, UNNORMALISED)
```

The forward transform carries **no** `1/N`; the inverse carries the full
`1/(Nx Ny Nz)`. The round trip is then exact, and Parseval holds in the form
`sum_n |f_n|^2 = (1/N) sum_k |fhat_k|^2`, which is what the spectral Lyapunov
uses (`StabilizedSemiImplicit::lyapunov()`).

Because the DFT is periodic in `k` with period `N`, the stored index `k` and the
physical wave number differ by a sign for the upper half of the range:
`k > N/2` represents the negative mode `k - N`. The code never physically shifts
the array (no fftshift); instead `fftWavenumbers()` (`src/core/SpectralGrid.cxx`)
stores the **signed** wave number at each storage index,
`m = k` for `k < (N+1)/2`, else `m = k - N`, so `k_x[i] = 2 pi m / L_x`. Every
spectral quantity (`ksq`, `applyDx/dy/dz`, the dealias mask, the operator
symbols) is evaluated at the signed mode. The wave-number tables are always full
length `N`; under r2c only the first `Nx/2+1` entries are ever read (see §3).

## 2. Why diagonal operators are exact and what that does NOT cover

A linear, constant-coefficient operator is diagonal in Fourier space:
`lap u -> -k^2 uhat`, `d/dx u -> i k_x uhat`. Applied spectrally these are
**exact** for the discrete periodic grid (no discretisation error in the
derivative), which is why the Lyapunov functional can be evaluated exactly.

A **variable-coefficient** operator `∇·(a(u)∇v) = a∇²v + ∇a·∇v` is NOT diagonal:
`∇a·∇v` is a product of two derivatives, i.e. a convolution in Fourier space. No
diagonal symbol can express it. The framework therefore computes `∇u_a` and
`∇²u_a` spectrally once per stage (`Model::needsGradients()`) and hands them to
the model, whose operator becomes pointwise (`P_a = 1`); the implicit part comes
from the constant **reference split** (Zhu/Chen/Shen/Tikare, PRE 60, 3564):
`A = (max a + min a)/2`, `L_a = -A k^2`, correction explicit. The same split is
derived independently for the grand-potential mobility (see `m3.reference_split`).

## 3. The r2c half spectrum (default since 2026-11-09)

All evolved fields are real, so the Hermitian symmetry `fhat_{N-k} = conj(fhat_k)`
means only `Nx/2+1` columns along the fast x axis need to be stored. The default
backend (`FftKind::R2C`, `HeffteBackendR2C`) is a heFFTe `fft3d_r2c` with
`r2c_direction = 0`; the c2c backend (`FftKind::C2C`) remains one flag away.

Rules that come with it (all pinned by `tests/r2c_gates/`):

- **Never double the Nyquist column.** The stored half is `k = 0 .. N/2`; the
  self-conjugate modes (`k_x = 0`, and `k_x = Nx/2` for even `Nx`) are stored
  once and weighted 1, all other stored modes are weighted 2 in every spectral L2
  sum (Lyapunov, the cell monitors). In 3D the Nyquist *plane* is not real; only
  the single point `(Nx/2, 0, 0)` is self-conjugate.
- **x is never split** in the MPI decomposition, so each rank owns the full
  `[0, Nx/2]` outbox x-range and `outboxLow() == inboxLow()`; that is what lets
  `SpectralGrid` stay unchanged (its offsets and full-length tables index the
  stored half correctly).
- The rank ceiling tightens on x: `np <= min(Ny·Nz, (Nx/2+1)·Nz, (Nx/2+1)·Ny)`
  (2D: `min(Ny, Nx/2+1)`), measured in `HEFFTE_LIMITATION.md`.
- `scale::full` on the inverse is `1/(Nx·Ny·Nz)` of the **real** box for r2c too,
  so the normalisation convention is identical for both backends.
- **heFFTe 2.4.1 hazard:** the FFTW r2c executor may overwrite its real *input*
  when no reshape intervenes (np=1, `Ny==Nz==1` line grids; measured 2048/2048
  elements clobbered). The backends stage the input internally; never hand a live
  field to a raw heFFTe r2c `forward`. Pinned by `fft.r2c_input_preserved`.

The measured payoff: ~half the spectral memory and FFT work
on the x pass, 1.4-1.8x faster wall on FFT-dominated runs at OMP=4, 2.2-2.4x at
OMP=1 np=1/4, results identical at printed precision.

## 4. MPI pencil decomposition and the reshape ceiling

heFFTe runs the three 1-D transforms in turn and **reshapes** (an all-to-all
transpose) before each one so that every rank holds whole lines along the current
axis. A reshape to axis `a` must distribute the other two axes among the ranks,
so `np <= min(Ny·Nz, Nx·Nz, Nx·Ny)` (r2c: with `Nx/2+1` on the halved axis, §3).
This is the real rank ceiling, not `np <= Nz`: a two-axis split reaches
`np = 256` on a `64x64x4` grid (`chooseProcGrid` in `src/fft/HeffteBackend.cxx`).

Two measured hazards, both enforced by loud refusals in the backend:

- **Empty pencils segfault inside libheffte** (c2c, measured). The decomposition
  must never create a zero-cell box on either the real or the spectral side.
- **`heffte::make_pencils` is a no-op on an already-pencil source** (it
  short-circuits to a reorder), so the code calls `heffte::split_world` directly.

Every spectral quantity must use the **global** index
(`grid.ox0 + i`, `grid.oy0 + j`, ...): a local-index-only `ksq` silently
collapses everything to `k = 0` at `np = Ny` and produces plausible-looking
wrong output. Anything collective (`lyapunov()`, the transforms) must be called
on **all** ranks, including idle ones.

## 5. Dealiasing

Nonlinear terms (the cubic in the double well, the `∇a·∇v` corrections) alias:
products of band-limited functions have content beyond the stored band. By
default the solver applies the 2/3 rule per axis: zero every stored mode whose signed mode satisfies
`3|m| > N` (`StabilizedSemiImplicit::applyDealias`). The mask commutes with the
diagonal `i k_c` symbols, so dealiasing each flux component before the
`i k_c` multiply is exactly equivalent to dealiasing the assembled divergence,
which is what makes the flux-divergence form *structurally* conservative (the
`k = 0` coefficient of a divergence is zero for any aliasing).

**Scope of the rule** (A08 of the 2026-11-09 audit). With both operands
strictly within `|m| < N/3`, quadratic products cannot alias back into that
strict band. The legacy mask retains equality when `N` is divisible by
three, so `N/3 + N/3` can alias to `−N/3`. Filtering a product also cannot
undo aliases already created by unfiltered operands. The rule is **not**
exact Galerkin truncation for a cubic or non-polynomial nonlinearity. Three
retained modes reach `N`, and the sample-level alias folds back into the
retained band: on `N = 24`, `u = cos(7x)` puts `(1/4) cos(21x)` into a cubic
term, and `cos(21x)` samples as `cos(3x)` because `21 = -3 (mod 24)` and
cosine is even. Mode 3 is retained, so the filter cannot remove it; that
amplitude is a real discrete component, not roundoff. For non-polynomial terms
the rule is a high-wavenumber damper, not a truncation.
`test_dealiasing_alias_pin` pins the measured `N = 24` amplitude against the
closed form `-(1/4) k^2 h / [1 + h(S + M kappa k^4)]`. The filter itself is
pinned by `ALOUETTE-MONO-1` and the PFHub gold samples and must not be moved
silently.

**Selectable dealiasing policies (`DealiasingPolicy`).** Beyond the default
`TwoThirds` (`legacy_two_thirds_v1`) and `None` (`none`), spectral integrators
support two higher-accuracy cubic-capable options via
`StabilizedSemiImplicit::setDealiasingPolicy(...)`:

- **`HalfBand` (`half_band_v1`):** strict cubic truncation retaining signed modes
  satisfying `4|m| < N` (`|m| <= (N - 1) / 4`), so threefold products cannot
  alias back into the retained band. Available on `SpectralOperators` as
  `SpectralFilter::HalfBand` and `SpectralOperators::halfBandRejects`.
- **`Padded` (`padded_2x_v1`):** 2× zero-padded pseudospectral evaluation
  (lazy `PaddedContext` allocating a 2× FFT plan per non-degenerate axis).
  Retained base modes `|m| <= (N - 1) / 2` are prolonged onto the 2× grid
  (dropping even-grid Nyquist planes), nonlinear densities, recovered-potential
  gradients, and fluxes are evaluated on the padded grid, and spectra are
  restricted back to base modes before applying `i k_c` (preserving structural
  `k = 0` conservation) and exact all-modes linear compensation.

**Spectral-tail diagnostics.** `StabilizedSemiImplicit::spectralDiagnostics(a)`
computes collective Parseval energies (total, AC, top-1/3 tail, outside
half-band, and even-grid Nyquist planes), normalized RMS ratios relative to AC
energy, max tail amplitude, and finiteness across all ranks.

## 6. The FFT backends and the FFTW switch

Three controls, easily conflated:

- **`ALOUETTE_HOST_FFT_BACKEND`** (`POCKETFFT` default since 2026-12-24, `FFTW`
  opt-in) selects the backend of Alouette's OWN direct host transforms:
  `RealLineTransform` (DCT-II/DST-II line transforms, `src/fft/RealTransform.cxx`)
  and `BatchedR2C<HostExec>` (batched r2c/c2r, `src/fft/BatchedR2C.cxx`), which
  serve the mixed-boundary conduction path and `FieldRealTransform`.
- **heFFTe's own CPU backend** is a property of the resolved heFFTe
  installation (`Heffte_FFTW_FOUND` → `ALOUETTE_HEFFTE_HAS_FFTW`), not of any
  Alouette flag. The periodic spectral path (§3–§4) always runs on it:
  `heffte::backend::fftw` when the resolved heFFTe was built `+fftw`,
  `heffte::backend::stock` otherwise. The stock backend is header-only and its
  vectorisation is gated on the `Heffte_ENABLE_AVX`/`Heffte_ENABLE_AVX512`
  config macros plus PUBLIC compile flags (`-mfma -mavx`, plus `-mavx512f
  -mavx512dq` for AVX-512) — upstream defaults both options to OFF.
- **`ALOUETTE_ALLOW_FFTW`** (OFF default, licensing-clean builds) is the
  user-facing "build with FFTW or not" switch. OFF enforces a fully FFTW-free
  configure: the direct backend must be POCKETFFT and the resolved heFFTe must
  be `~fftw`, else FATAL_ERROR with opt-in instructions. ON opts in to FFTW.
  Pair the default with a no-FFTW spack env (e.g. `alouette-nofftw`: heffte
  `~fftw +avx +avx512`). `ALOUETTE_REQUIRE_NO_FFTW=ON` survives as a
  deprecated alias of OFF. Existing build trees keep their cached value across
  the default change; fresh configures default to FFTW-free.

**Decision record (2026-12-24), three data-driven steps:**

1. *PR 3 "middle rule".* The direct default flipped to PocketFFT:
   micro-benchmark (`scripts/bench_host_fft_backend.sh`) measured 2–6× faster
   line transforms, ~2000× cheaper plan construction, batched r2c mixed
   (0.65–2.3×), end-to-end neutral; examples A/B
   (`scripts/bench_examples_ab.sh`) measured the mixed-boundary conduction case
   1.3–2.4× FASTER with no FFTW at all.
2. *Opt-in-FFTW3 plan, Stage 1.* The first no-FFTW periodic measurement
   (heFFTe stock) showed a 1.0–3.5× slowdown vs heFFTe+FFTW — but Gate 0 found
   both heFFTe builds had `Heffte_ENABLE_AVX=OFF` (upstream default) on a host
   with AVX-512. Rebuilt with AVX enabled (spack env-scoped package override
   adding `+avx`/`+avx512` variants; stock is header-only, so the flags ride on
   the consumer's compile line), the gap collapsed:

   | stock vs heFFTe+fftw, B/A wall (median of 3 interleaved reps) | serial | np2 | np4 |
   |---|---|---|---|
   | phasefield 128²–1024², `+avx+avx512` | 1.06–1.22 | 1.04–1.19 | 0.96–1.19 |
   | homogenization 64²–512², `+avx+avx512` | 1.06–1.17 | 1.02–1.13 | 1.00–1.17 |
   | boundary (direct path, identical backend both sides — control) | 0.99–1.03 | 0.97–1.01 | 0.99–1.06 |
   | phasefield 512², `+avx` only | 1.345 | — | — |

   Worst case 1.221× (phasefield 512² serial, `+avx+avx512`); peak RSS
   0.83–0.99× (LOWER on stock); physics drift roundoff-only (Lyapunov ~1e-12
   relative, k_eff ~10 digits, PCG iteration counts identical), same-build
   determinism exact. Host: Xeon Gold 6226R (Cascade Lake, AVX-512), g++ 11.4,
   OpenMPI 4.1.8, `OMP_NUM_THREADS=1`.
3. *Decision.* Threshold ≤1.25× wall adopted; the plan's early-exit gate
   TRIGGERED — the ducc.fft evaluation is skipped. `ALOUETTE_ALLOW_FFTW`
   defaults to OFF (this changeset), so fresh configures are FFTW-free unless
   they opt in; the PR 4 CI lanes and install-tree verification landed with
   `scripts/check_fft_lanes.sh` (below), leaving the env-level default flip
   as the remaining step (the reference spack env still builds heFFTe
   `+fftw`, so opting in remains one flag away and default builds against it
   fail loudly with instructions). Builds that do link FFTW carry its
   GPL-2.0-or-later obligations in the combined binary (see `NOTICE`).

**Anchor hygiene.** Cross-backend roundoff moved two recorded pins under
stock: `cli.initial_condition`'s printed free-energy anchor is now compared at
1e-10 relative (observed cross-backend drift ~2e-12) instead of a literal
string match, and `tests/test_r2c_cells.cxx`'s outer-iteration budget went
2000 → 4000 (FFTW worst 1730, stock worst 2041 iterations on the reference
host; the budget guards against divergence, the physics assertion is
convergence to `kEtaTol`). The three other former stock failures
(`fission_gas.python`, `m3.coupling`, `m5.contrast_1e4`) pass under AVX-512
stock within their existing tolerances.

**PocketFFT provenance and contract.** Vendored header-only under
`include/internal/fft/third_party/pocketfft/` (upstream mreineck/pocketfft branch `cpp`,
commit `2b80f5e8f323e5c5f5aa8f4f579265d9c364728d`, BSD-3-Clause; pin table in
that directory's README). Normalisation matches the FFTW calls it replaces:
type-2/ortho=false/fct=1 equals REDFT10/RODFT10, type-3 the unnormalised
REDFT01/RODFT01, and the r2c/c2r pair is unnormalised (round trip = m), so the
2/3-dealias and Parseval conventions of §1/§5 are untouched. `data_in` is
const; arbitrary non-monotonic strides are supported. Pinned by
`fft.host_backend` (`tests/test_host_fft_backend.cxx`, backend-agnostic: the
same binary gates both backends) and by the round-trip/anchor suites, which
pass on both backends with only roundoff-level differences.

**Consumer guard and provenance.** `AlouetteConfig.cmake` records the choices
(`ALOUETTE_HOST_FFT_BACKEND`, `ALOUETTE_WITH_FFTW`, `ALOUETTE_HEFFTE_HAS_FFTW`,
`ALOUETTE_ALLOW_FFTW`, `ALOUETTE_HEFFTE_HAS_AVX`, `ALOUETTE_HEFFTE_HAS_AVX512`)
and refuses a consumer whose resolved heFFTe has a different FFTW state than
the build's — the public `heffte_backend_t` member types change with
`Heffte_ENABLE_FFTW`, so a silent mismatch is an ODR/ABI hazard. FFTW-backend
builds install `FindFFTW3.cmake` beside the config; PocketFFT builds install
none and add no FFTW dependency. Every run manifest's build provenance also
records the FFT stack (`buildInfoJson()` "fft" object: direct backend, FFTW
permission, periodic backend, heFFTe AVX/AVX-512 state), so benchmark and
physics numbers always state which FFT stack produced them.

**Lane verification (opt-in plan PR 4 §2–§3).** `scripts/check_fft_lanes.sh`
stage-installs the no-FFTW, opt-in-heFFTe and direct-FFTW build trees into a
scratch prefix and asserts, on the INSTALLED artifacts: zero libfftw3 linkage
(`readelf -d`, `ldd`, `nm -u`) with no `FindFFTW3.cmake`, no `FFTW3` target
reference and no `fftw3.h` in the public headers for the no-FFTW tree (versus
documented linkage and an installed `FindFFTW3.cmake` for the opt-in trees);
the recorded config values; an external `find_package(Alouette)` consumer
(example 16) configuring, building and RUNNING against each matching install;
the ODR/ABI guard REFUSING both mismatch directions (no-FFTW install with a
`+fftw` heFFTe, opt-in install with a `~fftw` heFFTe); a guard audit confining
every `fftw_`/`FFTW3`/`heffte::backend::fftw` reference to the reviewed
allowlist and the opt-in preprocessor/CMake guards; and a read-only parse of
the candidate no-FFTW spack env's concretized lock (heffte present, fftw
absent). Measured 2026-12-26 on the reference host: 47/47 checks pass. The
same script runs in CI (`.github/workflows/ci.yml`, job `fft-opt-in-lanes`,
which provisions Kokkos/heFFTe from source on hosted runners and also runs
the full serial suite on the no-FFTW tree); the MPI suites run on the
development host with the project test driver. The script is read-only
towards the spack envs and build trees; `LANES`, `DEPS_PREFIX`,
`FFTW_HEFFTE`, `STOCK_HEFFTE` and the build-tree variables adapt it to other
dependency layouts.

## 7. Where to read more

- Gotchas and rank ceilings: `src/fft/AGENTS.md`, `HEFFTE_LIMITATION.md`.
- r2c checks: `tests/r2c_gates/`.
- Host backend selector, decision record, benchmarks: §6 above,
  `scripts/bench_host_fft_backend.sh`, `scripts/bench_examples_ab.sh`.
- Install-tree lane verification (FFTW opt-in): `scripts/check_fft_lanes.sh`,
  CI job `fft-opt-in-lanes`.
- The integrator that consumes all of this: `THEORY_PHASE_FIELD.md` §2,
  `IMPLEMENTATION.md` §3.
