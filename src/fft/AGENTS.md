# FFT Subsystem Rules (`src/fft/`)

- **r2c default:** `FftKind::R2C` (`Nx/2+1` along x) is default; `c2c` via
  `--fft c2c`, `fft="c2c"`, or `FftKind::C2C`. Byte-stable `t.monotone_schedule`
  (MONO-1 archive under `ALOUETTE_MONOTONE_STRICT=1`) pins `c2c`.
- **X is never split in r2c:** Each rank owns `[0, Nx/2]` so `outboxLow == inboxLow`.
- **Nyquist weighting (never double Nyquist):** In r2c spectral L2 sums
  (`halfAxis() == 0`), weight `kx = 0` and `kx = Nx/2` (even `Nx`) by `1`, and
  all other stored `kx` modes by `2`.
- **heFFTe 2.4.1 1D input clobber:** r2c `forward` clobbers real input on 1D
  line grids (`Ny == Nz == 1`, `np = 1`). Always stage input; never pass a live
  field directly to raw heFFTe r2c `forward`.
- **Normalization:** Forward is unnormalized; inverse scales by `1/(Nx*Ny*Nz)`.
- **MPI pencils & rank ceilings:** Use `heffte::split_world` directly (never
  `make_pencils`). heFFTe segfaults on empty pencils. Ceilings:
  - 3D c2c: `np <= min(Ny*Nz, Nx*Nz, Nx*Ny)`
  - 3D r2c: `np <= min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)`
  - 2D c2c / r2c: `min(Nx, Ny)` / `min(Ny, Nx/2+1)`
- **Vendor API isolation:** Keep cuFFT/rocFFT/oneMKL calls `PRIVATE` inside
  `src/fft/BatchedR2C.cxx` and `src/fft/FieldFft.cxx`.
- **Stock-plan NVCC guard:** Keep host stock-plan TUs (`HeffteBackend.cxx`,
  `FieldFftHostPlan.cxx`) free of `<Kokkos_Core.hpp>`, compile with
  `--host-only` under `nvcc_wrapper`, and guard `<heffte.h>` with
  `#if defined(__NVCC__) && !defined(HEFFTE_BACKEND_STOCK_FFT_H)`.
- **Direct host backend:** Vendored PocketFFT (`include/internal/fft/third_party/pocketfft/`)
  is default; `ALOUETTE_ALLOW_FFTW=OFF` enforces no FFTW linkage across both
  direct transforms and heFFTe (`~fftw`). See `docs/THEORY_FFT.md` §6 and
  `docs/HEFFTE_LIMITATION.md`.
