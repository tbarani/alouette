# heFFTe rank ceiling: the empty pencil, and the real bound

**Status:** ceiling LIFTED for 3D (two-axis split). One residual gap, §6.
**Affects:** the `np` upper bound of every distributed run on the periodic
spectral path. **Scope:** heFFTe only — the direct host transforms of the
mixed-boundary path default to the vendored PocketFFT backend and do not go
through heFFTe at all (`docs/THEORY_FFT.md` §6).
**Pinned by:** `tests/test_heffte_rank_ceiling.cxx` (`ctest -R m2.rank_ceiling_refused`)
and `tests/test_m2_multiaxis.cxx` (`ctest -R m2.multiaxis`).

> **This document previously gave the wrong reason for the ceiling.** It said np
> was capped by the split axis (`np <= Ny` in 2D, `np <= Nz` in 3D) because a
> larger np would need an empty pencil, and that heFFTe segfaults on one. The
> segfault is real and is reproduced in §3. It is not what caps np. The cap comes
> from heFFTe's **reshape** step (§2), which is much more permissive for 3D.
> `np <= Nz` was never the real bound there, and splitting a second axis reaches
> the real one. The old test asserted the refusal and passed for the wrong
> reason, which is why it was replaced rather than edited.

---

## 1. The real bound

heFFTe's pencils algorithm runs the three 1-D transforms in turn and **reshapes**
the data before each one, so that every rank holds whole lines along the axis
being transformed. A reshape to axis *a* must therefore distribute the other two
axes among np ranks, giving

```
np <= min( Ny·Nz , Nx·Nz , Nx·Ny )        (the x, y and z line counts)
```

`HeffteBackendC2C` enforces this and names the bound in the message. Measured:

| shape | bound | old guard | note |
|---|---|---|---|
| `64 × 2 × 1` | 2 | 2 | 2D: unchanged, and unavoidable; see below |
| `128 × 128 × 1` | 128 | 128 | np=64 constructs |
| `2 × 2 × 16` | 4 | 16 | np=8 is refused **without** any empty box |
| `64 × 64 × 4` | 256 | 4 | np=32 constructs with `{1,8,4}` |
| `16 × 16 × 16` | 256 | 16 | np=32 constructs with `{1,4,8}` |

For 2D (`Nz == 1`) the expression collapses to `min(Nx, Ny)`, which is exactly the old
guard. That is not a coincidence and there is nothing to recover. A single plane
offers only `Ny` lines to distribute along x, so no layout, not even one that
splits x *and* y, can exceed it. Measured: a `64 × 2` plane over 4 ranks
fails for `{1,4,1}`, `{4,1,1}` and `{2,2,1}`.

For 3D the old guard was the no-empty-box condition for the z-only split, not
the real bound, and the gap is large: a `64 × 64 × 4` grid went from 4 ranks to
256. `chooseProcGrid()` in `src/fft/HeffteBackend.cxx` exploits this. It keeps
the historical single-axis z-split whenever `np <= Nz`, so every M2 measurement
keeps its exact layout, and falls back to splitting y *and* z via heFFTe's own
`make_procgrid2d()` otherwise.

**r2c variant (2026-11-09, `docs/DESIGN_R2C.md`).** With `FftKind::R2C` the x pass
runs on the real box but the y and z passes reshape the HALVED spectral box
`(Nx/2+1, Ny, Nz)`, so the ceiling becomes

```
np <= min( Ny·Nz , (Nx/2+1)·Nz , (Nx/2+1)·Ny )
```

which for 2D collapses to `min(Ny, Nx/2+1)`, tighter than c2c's `min(Nx, Ny)`
whenever `Nx/2+1 < Ny`. The backend enforces it (with that formula in the
refusal message) on BOTH the real and the spectral box lists, refuses
`pgrid[0] != 1` (x is never split under r2c, so `outboxLow == inboxLow` and
the spectral origins stay valid), and refuses empty pencils on either list.
Measured and pinned by `fft.r2c_ceiling_2d_np4` / `fft.r2c_ceiling_2d_np40`
(`tests/test_heffte_rank_ceiling.cxx`): a `64×64` 2D grid accepts np=40 under
c2c (ceiling 64) and refuses it under r2c (ceiling 33).

## 2. What the two-axis split does NOT change

The offsets. `StabilizedSemiImplicit` reads `grid_.ox0/oy0/oz0` straight from
`fft_->inboxLow()`, so `ksq`, the 2/3-rule dealiasing, the source terms, the
writers and the HDF5 hyperslabs were already layout-agnostic. Nothing outside the
backend and the `.pvti` halo needed changing.

## 3. The empty pencil (still real, still the reason for no idle ranks)

A rank that owns **zero cells** cannot be transformed. heFFTe's
`compute_transform` **segfaults** on a pencil with 0 cells, and the transform is
collective, so an idle rank cannot simply skip it.

Grid `64 × 2`, `mpirun -np 4`, z-only split. Measured local boxes:

```
rank 0: oy0=0 local=(64,1,1)
rank 1: oy0=1 local=(64,1,1)
rank 2: oy0=2 local=(64,0,1)     <-- empty
rank 3: oy0=2 local=(64,0,1)     <-- empty
```

Construction succeeds; the first `forward()` crashes:

```
Signal: Segmentation fault (11)
[ 1] .../libheffte.so.2(_ZN6heffte17compute_transformINS_3tag3cpuEiSt7complexIdEEEv
     NS_7backend16data_manipulatorIT_E11stream_typeEiPKT1_PSA_SD_mmRKSt5arrayI
     St10unique_ptrINS_14reshape3d_baseIT0_EESt14default_deleteISI_EELm4EERKSE_I
     PNS_13executor_baseELm3EENS_9directionE+0x3d2)
[ 2] ./probe(+0x280e1)      <-- HeffteBackendC2C::forward
```

So the crash is inside heFFTe, on the empty rank, not in our code. The failure is
a segfault rather than an exception, which is why the decomposition must never
create one. Everything on our side can *represent* an idle rank: `Field` accepts a
zero extent, `for_each_*` is a no-op on an empty slab, `lyapunov()` reduces a zero
contribution, the writers and the checkpoint skip it. But representing one is not
the same as transforming one, and the fix is to not create one rather than to
accommodate it. The `64 × 2` case in §1 is refused by the line bound, which is
*stricter* than the empty-box rule, so that grid cannot be run at np=4 by any
layout.

## 4. Impact

* **Correctness:** none. The guard fires before anything can go wrong and names
  the cause. Runs that satisfy the bound are unaffected, verified by the M2
  np-invariance anchors, which still reproduce bit-for-bit.
* **Capability:** for 3D the ceiling is now the line-count bound, i.e.
  `Nx·Ny·Nz / max(Nx,Ny,Nz)`. For a `256³` grid that is 65536 ranks rather than
  256. For a *thin* grid, the case that actually hurt, `512 × 512 × 32` now
  admits 16384 ranks instead of 32.
* A two-axis physical split does not raise the 2D reshape ceiling;
  the bound is `min(Nx, Ny)` for `c2c`, lower for `r2c` as above.
* **The ≥1024-rank weak-scaling check** remains open for the hardware reason
  alone. It still must not be claimed: there is no machine here with that many
  cores, and this box has 4.

## 5. Options (updated)

1. ~~Split more than one axis.~~ **Done** for 3D, as described in §1.
2. **Give idle ranks a real (duplicated) box.** Fragile. The decomposition would
   no longer partition the grid, so it risks wrong results or a hang rather than a
   clean failure. **Not recommended**, and now unnecessary for 3D.
3. **Replace or upgrade the backend.** Still worth re-testing on a heFFTe bump:
   a version that reshapes without the line-count constraint would lift the 2D
   bound too, which is the only remaining structural limit.
4. ~~Accept it and document it.~~ Superseded.

## 6. Residual gaps

1. ~~**`.pvti` output refuses a two-axis decomposition.**~~ **Resolved
   (2026-11-16).** `writePvtiMosaic` now does two sequential face exchanges:
   z first, then y, with the y exchange carrying the z halo so the corner
   element arrives with the second. Neighbours come from the gathered box list,
   not `rank ± 1`; a non-Cartesian box list is refused rather than written with
   a hole. Pinned by `m2.pvti_multiaxis_np8` (32x32x4, np=8, read back by the
   real VTK reader; the piece extents show shared layers in both y and z).
2. 2D is still capped at `min(Nx, Ny)` for `c2c` and `min(floor(Nx/2)+1, Ny)`
   for the default `r2c`. No layout change can remove the whole-line bound. Only a
   backend that does not reshape into whole lines could.

## 7. How to know it changed

`tests/test_heffte_rank_ceiling.cxx` fails if the constructor starts **succeeding**
for `2 × 2 × 16` at `np=8`. That is the signal to relax the guard in
`src/fft/HeffteBackend.cxx` and re-measure.

## 8. Environment

heFFTe 2.4.1 (`heffte@2.4.1 +fftw ~cuda ~mkl`), spack, OpenMPI 4.1.8, g++ 13.3,
OpenMP Kokkos backend, Linux x86-64. The finding is about
`make_procgrid2d`/`make_pencils` in `heffte_geometry.h`; it has not been reported
upstream. The no-FFTW lanes (opt-in-FFTW3 plan) use `heffte@2.4.1 ~fftw ~cuda ~mkl`
with `+avx`/`+avx512` (spack envs `alouette-nofftw`, `alouette-nofftw-avx`); the
rank ceilings above are properties of heFFTe's reshape logic and apply to both.
