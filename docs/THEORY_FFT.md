# The Fourier spectral layer: theory and conventions

**Audience:** someone who has read `AGENTS.md` and wants the *why* behind the FFT
conventions, not just the gotcha list. The authoritative gotcha list is
`AGENTS.md` ("FFT gotchas", "M2 MPI / pencil gotchas") and `HEFFTE_LIMITATION.md`;
this note explains the mathematics those rules encode.
**Status:** live. Code reference: `include/alouette/fft/`, `src/fft/`,
`include/alouette/core/SpectralGrid.h`. Design record: `DESIGN_R2C.md`.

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
the array (no fftshift); instead `fft_wavenumbers()` (`src/core/SpectralGrid.cxx`)
stores the **signed** wave number at each storage index,
`m = k` for `k < (N+1)/2`, else `m = k - N`, so `k_x[i] = 2 pi m / L_x`. Every
spectral quantity (`ksq`, `apply_dx/dy/dz`, the dealias mask, the operator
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
`∇²u_a` spectrally once per stage (`Model::needs_gradients()`) and hands them to
the model, whose operator becomes pointwise (`P_a = 1`); the implicit part comes
from the constant **reference split** (Zhu/Chen/Shen/Tikare, PRE 60, 3564):
`A = (max a + min a)/2`, `L_a = -A k^2`, correction explicit. The same split is
derived independently for the grand-potential mobility (see `DESIGN_R2C.md` /
`m3.reference_split`).

## 3. The r2c half spectrum (default since 2026-11-09)

All evolved fields are real, so the Hermitian symmetry `fhat_{N-k} = conj(fhat_k)`
means only `Nx/2+1` columns along the fast x axis need to be stored. The default
backend (`FftKind::R2C`, `HeffteBackendR2C`) is a heFFTe `fft3d_r2c` with
`r2c_direction = 0`; the c2c backend (`FftKind::C2C`) remains one flag away.

Rules that come with it (all pinned by checks, see `DESIGN_R2C.md` §6):

- **Never double the Nyquist column.** The stored half is `k = 0 .. N/2`; the
  self-conjugate modes (`k_x = 0`, and `k_x = Nx/2` for even `Nx`) are stored
  once and weighted 1, all other stored modes are weighted 2 in every spectral L2
  sum (Lyapunov, the cell monitors). In 3D the Nyquist *plane* is not real; only
  the single point `(Nx/2, 0, 0)` is self-conjugate.
- **x is never split** in the MPI decomposition, so each rank owns the full
  `[0, Nx/2]` outbox x-range and `outbox_low() == inbox_low()`; that is what lets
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

The measured payoff (`DESIGN_R2C.md` §10): ~half the spectral memory and FFT work
on the x pass, 1.4-1.8x faster wall on FFT-dominated runs at OMP=4, 2.2-2.4x at
OMP=1 np=1/4, results identical at printed precision.

## 4. MPI pencil decomposition and the reshape ceiling

heFFTe runs the three 1-D transforms in turn and **reshapes** (an all-to-all
transpose) before each one so that every rank holds whole lines along the current
axis. A reshape to axis `a` must distribute the other two axes among the ranks,
so `np <= min(Ny·Nz, Nx·Nz, Nx·Ny)` (r2c: with `Nx/2+1` on the halved axis, §3).
This is the real rank ceiling, not `np <= Nz`: a two-axis split reaches
`np = 256` on a `64x64x4` grid (`choose_proc_grid` in `src/fft/HeffteBackend.cxx`).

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
products of band-limited functions have content beyond the stored band. The code
applies the 2/3 rule per axis: zero every stored mode whose signed mode satisfies
`3|m| > N` (`StabilizedSemiImplicit::apply_dealias`). The mask commutes with the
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

## 6. Where to read more

- Gotchas with measurements: `AGENTS.md` (FFT gotchas, M2 MPI gotchas),
  `HEFFTE_LIMITATION.md`, `AUDIT_FFT_AND_PHYSICS.md`.
- r2c design, checks, benchmark: `DESIGN_R2C.md`.
- The integrator that consumes all of this: `THEORY_PHASE_FIELD.md` §2,
  `IMPLEMENTATION.md` §3.
