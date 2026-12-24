# PocketFFT (vendored, private to alouette_core)

`pocketfft_hdronly.h` is vendored here, strictly PRIVATE to the `alouette_core`
target (it is NOT installed and NOT under `include/alouette/`), as one of the
two selectable host FFT backends (`ALOUETTE_HOST_FFT_BACKEND=POCKETFFT`) for
`RealLineTransform` (`src/fft/RealTransform.cxx`) and `BatchedR2C<HostExec>`
(`src/fft/BatchedR2C.cxx`). See `docs/THEORY_FFT.md` and the FFTW3-removal
execution plan for the background.

## Pin

| Item | Value |
| --- | --- |
| Upstream repository | https://github.com/mreineck/pocketfft |
| Branch | `cpp` (the repository default branch) |
| Commit SHA | `2b80f5e8f323e5c5f5aa8f4f579265d9c364728d` |
| `pocketfft_hdronly.h` SHA-256 | `c24d4e4ad1bc3a4b58fe658b90f3675588d5cb73787fb728e439fa1135c1fe5d` |
| `LICENSE.md` SHA-256 | `a85ca13fdf90160b64a0698215868c13b74d835ad0a4e2ba44713b8c5058a056` |
| License | BSD-3-Clause (see `LICENSE.md`; copyright 2010-2018 Max-Planck-Society) |

Update procedure: fetch the new `pocketfft_hdronly.h` at the new commit, verify
the conventions pinned by `tests/test_host_fft_backend.cxx` (forward factor 2,
unnormalised type-3 inverse, `1/(2n)` round trip, r2c/c2r unnormalised pair,
arbitrary byte strides, read-only inputs), then update this table and the
`NOTICE` file in the same commit.

## Build integration

* Compiled only into the translation units that include it
  (`src/fft/RealTransform.cxx`, `src/fft/BatchedR2C.cxx`), with
  `POCKETFFT_NO_MULTITHREADING` defined privately, matching Alouette's
  single-thread-per-rank execution model (`OMP_NUM_THREADS=1`, no
  `libfftw3_threads`).
* Verified conventions at the pinned commit (empirically, against exact DFT
  sums, g++ 11.4 `-std=c++20 -Wall -Wextra`): `dct`/`dst` type 2 with
  `ortho=false, fct=1` reproduce FFTW `REDFT10`/`RODFT10` (factor 2, including
  `n = 1`); type 3 reproduces the unnormalised `REDFT01`/`RODFT01`; a
  type-2 → type-3 round trip with `fct = 1/(2n)` on the type-3 call is the
  identity; `r2c`/`c2r` are the unnormalised FFTW pair (round trip = `m`);
  arbitrary non-monotonic byte strides are accepted; `data_in` is `const` and
  never modified.
* Known cost, measured in the A/B benchmark rather than guessed: pocketfft
  allocates a per-call scratch buffer (`alloc_tmp`) and caches plans globally
  per length (`get_plan`). Do not fork the header to optimize this without a
  measurement.
