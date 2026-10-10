# heFFTe empty-pencil limitation

**Status:** open, external (upstream library), measured and reproducible.
**Affects:** the `np` upper bound of every distributed run.
**Blocks:** the ≥1024-rank weak-scaling gate (in addition to the missing hardware).
**Pinned by:** `tests/test_heffte_empty_pencil.cxx` (`ctest -R m2.empty_pencil_refused`).

---

## 1. Summary

A rank that owns **zero cells** cannot be transformed. heFFTe's
`compute_transform` **segfaults** on a pencil with 0 cells. The transform is a
collective operation, so an idle rank cannot simply skip it.

Consequence: the decomposition must never create an empty pencil, so

```
np <= Ny      (2D, split along y)
np <= Nz      (3D, split along z)
```

in addition to the pre-existing span bound (`np <= Nx` for 2D, `np <= Nx·Ny` for
3D). `HeffteBackendC2C` rejects a violating configuration up front with a message
that names the real cause.

This is a **library limitation, not a design choice**. Everything on our side
represents an empty rank correctly (§3); the only thing missing is a transform
that can run on one.

## 2. Symptom and reproduction

Grid `64 × 2`, `mpirun -np 4`. The y-split distributes 2 rows over 4 ranks, so
two ranks own no cells. Measured local boxes:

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

So the crash is inside heFFTe, on the empty rank, in the transform kernel —
**not** in our code. The failure is a segfault rather than an exception, which is
why the guard has to be in front of it.

Reproduce by temporarily lowering the guard: `tests/test_heffte_empty_pencil.cxx`
asserts the refusal, and its failure message says what to do if the constructor
ever starts succeeding.

## 3. What our side already supports

The whole stack below the transform is ready for an empty rank — this was
implemented and is not speculative:

| Layer | Behaviour on a rank with 0 cells |
|---|---|
| `Field` | accepts a **zero** extent (negative is still a bug) |
| `Runtime::run_2d` / `run_3d` | no-op, instead of a zero-extent `MDRangePolicy` |
| `lyapunov()` | one `MPI_Allreduce`; an idle rank contributes 0 and still takes part |
| `write_vti_slab_arrays` | refuses an empty slab with a message telling the caller to skip |
| `write_pvti_mosaic` | refuses to build a mosaic containing an empty piece |
| `io/Checkpoint` | writes/reads nothing for an empty rank (HDF5 `H5S_NULL`) |
| collectives generally | idle ranks must participate with zero-length sends |

The only missing piece is `FftBackend::forward` / `inverse`.

## 4. Impact

* **Correctness:** none. The guard fires before anything can go wrong, and the
  error names the cause. Runs that satisfy `np <= split-axis` are unaffected.
* **Capability:** a run cannot use more ranks than the split axis has points. For
  a 3D grid this means `np <= Nz` — e.g. a `256³` grid caps at 256 ranks with the
  current z-split. That is well short of the thousands-of-cores target.
* **The ≥1024-rank weak-scaling gate** therefore stays open for **two** reasons:
  no hardware on this machine, *and* this decomposition limit. Neither may be
  claimed.

## 5. Options

Ordered by cost.

1. **Split more than one axis.** A 3D decomposition could split x *and* z (or use
   a 2D process grid), so a rank owns a box in two axes and empty ranks are far
   harder to produce. This is the standard fix and the most likely to work
   without touching heFFTe; it needs a new pencil layout, `np <= Nx·Nz` becomes
   the bound, and every global-offset calculation must keep working.
2. **Give idle ranks a real (duplicated) box.** Have `split_world` return a
   1-cell box for ranks that would be empty, and discard their output. Fragile:
   the decomposition would no longer partition the grid, so it risks wrong
   results or a hang rather than a clean failure. **Not recommended.**
3. **Replace or upgrade the backend.** A different FFT backend (or a heFFTe
   version that handles empty pencils) removes the constraint at the source.
   Worth re-testing whenever heFFTe is bumped.
4. **Accept it and document it.** What is in place now: the guard, this document,
   the pinning test, and the notes in `AGENTS.md` and `DEVELOPMENT_PLAN.md`.

## 6. How to know it is fixed

`tests/test_heffte_empty_pencil.cxx` fails if the constructor **succeeds** for
`np=4` over a 2-row grid. That is the signal to:

1. delete the split-axis guard in `src/fft/HeffteBackend.cxx`;
2. invert the test into a real idle-rank run (construct, step, and check
   np-invariance at `np > Ny`);
3. re-measure strong scaling, since idle ranks change the parallel efficiency.

## 7. Environment

heFFTe 2.4.1 (`heffte@2.4.1 +fftw ~cuda ~mkl`), spack, OpenMPI 4.1.8, g++ 13.3,
OpenMP Kokkos backend, Linux x86-64. The finding is about `compute_transform` for
a `box3d` with `count() == 0`; it has not been reported upstream.
