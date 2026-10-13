# 07 — Running under mpirun (and the `.pvti` mosaic)

**Teaches:** the three rules that only bite in parallel, and how to verify the
output with a real VTK reader.

## The physics

The same binary Cahn–Hilliard spinodal as example 01, with one deliberate
difference: the initial condition is a **deterministic analytic wave**,

$$\phi_0(x,y) = 0.25\cos\frac{2\pi x}{L}\cos\frac{2\pi y}{L}
             + 0.25\cos\frac{4\pi x}{L}\cos\frac{4\pi y}{L},$$

with no noise at all. Two reasons: the two modes are both inside the spinodal
band ($k < \sqrt{1/2\kappa} = 2$), so the pattern grows deterministically; and
because it is noise-free, `np = 1` and `np = 4` start from **bit-identical**
states, which makes the decomposition-safety check unambiguous.

## The three rules

1. **The initial condition is a function of the GLOBAL cell index.**
   Each rank owns a different slab, so a local-index-only coordinate hands every
   rank the same wave and the run silently changes with `np`. In `init_wave()`
   the loops run over the field's LOCAL extents while the wave is evaluated at
   the GLOBAL position `(x0 + i) * dx`. Drop the offsets and nothing errors: the
   run just becomes `np`-dependent.

2. **Every collective call is called by EVERY rank.**
   `lyapunov()`, `write()` and `save_checkpoint()` reduce or communicate across
   ranks; calling one inside `if (rank == 0)` **deadlocks**. The shape to copy
   (used throughout this file): collectives first, `printf` in the rank guard
   afterwards.

3. **The writer picks `.vti` vs `.pvti` by itself.**
   One rank → one `.vti` per frame; more ranks → a `.pvti` mosaic plus per-rank
   piece files. Nothing in a driver branches on `np` for that. The mosaic's
   pieces **share one point layer** (VTK's `vtkXMLPImageDataReader` rejects a
   disjoint partition), so the piece files overlap — do not concatenate them.

## Run it

```bash
# the serial reference
./build/examples/parallel_output out_parallel_np1 600

# the same run on 4 ranks (OMP_NUM_THREADS=1 is NOT optional: Kokkos would run
# nproc threads in EVERY rank, thrashing a small box)
OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/parallel_output out_parallel_np4 600

# check the output with the REAL VTK reader, not a text scan
./scripts/verify_vti.sh out_parallel_np4
```

Measured (`... out_parallel_np1 120`):

```
  F(0) = 963.010531422     F(120) = 919.67993557
  mean phi = 2.27e-18      (conserved; the wave has zero mean)
  wrote 4 frames + out_parallel/parallel.pvd
```

and at 600 steps on `np = 1` vs `np = 4`:

```
  F(600) = 461.932452777   (np = 1)
  F(600) = 461.932452777   (np = 4)   <- identical to all 12 digits
```

The only difference between the two runs is in `mean phi` at the 1e-17 level
(the reduction's summation order).

**The check that matters:** the final `F` must be IDENTICAL across `np` (to
roundoff) for the same total time — the decomposition is a numerical device, not
physics. The M2 gates assert exactly that for `np ∈ {1,2,4,8}`. If it is not,
the first suspect is the initial condition, not the FFT.

Each rank also prints its own slab once — the one place where per-rank output is
the point:

```
  rank 0/4: slab = [0..63] x [0..31] (local 64x32)
  rank 1/4: slab = [0..63] x [32..63] (local 64x32)
  ...
```

## Python mirror

`parallel_output.py` is the same workflow through the Python binding:

```bash
source /tmp/alouette_env.sh          # the spack-env Python (see AGENTS.md)
export PYTHONPATH=$PWD/build/python

# the serial reference
OMP_NUM_THREADS=1 python examples/07_parallel_output/parallel_output.py 600

# the same run on 4 ranks (the same OMP_NUM_THREADS=1 rule as above)
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
    python examples/07_parallel_output/parallel_output.py 600

# check the output with the REAL VTK reader, not a text scan
./scripts/verify_vti.sh out_parallel_np4
```

Same grid, same wave, same diagnostics; the output directory follows `np`
(`out_parallel_np1` / `out_parallel_np4`), so the serial and parallel runs
can sit side by side. **Needs the spack-env Python** (source the env, then
export `PYTHONPATH=$PWD/build/python`); the system Python will not import
the module. `argv[1]` is the step count (default 600, the C++ default).

Two structural differences, both in the same direction — the binding makes
the rules harder to break:

* the IC is built once as a GLOBAL numpy array and scattered with
  `set_field` (`(Nz, Ny, Nx)`, the same array on every rank), so the
  global-index rule is the only expressible one;
* `gather(0)` returns the global array on rank 0, where the mean is taken.

Everything else is unchanged: the collectives are on every rank, and the
writer still picks `.vti` vs `.pvti` itself — at np = 4 the frames are the
`.pvti` mosaic plus the per-rank pieces (open `out_parallel_np4/parallel.pvd`
in ParaView). Measured (this box, 600 steps):

```
  F(0)   = 963.010531422   (np = 1 and np = 4, identical to 12 digits)
  F(600) = 461.932452778   (np = 1 and np = 4, identical to 12 digits)
```

The C++ run prints `461.932452777` for the same 600 steps: numpy's `cos`
and libm's `cos` round the IC differently at the last bit, and the pattern
is chaotic, so the two front-ends agree to ~1e-12 relative — while each
stays exact across `np`, which is the property this example checks.

## Limits to know

* **Rank ceiling (2D):** `np <= min(Nx, Ny)`. The empty-pencil case is worse:
  heFFTe segfaults on a pencil with 0 cells, which is why the decomposition never
  creates one (`docs/HEFFTE_LIMITATION.md`).
* **Two-axis decompositions cannot be written to `.pvti` yet** — the writer
  throws rather than emitting a mosaic with a hole.
* `-np 8` on this 4-physical-core box needs `--oversubscribe`, and any
  "8-core scaling" claim is really hyperthread contention.

## Go deeper

* `docs/HEFFTE_LIMITATION.md` — the measured ceiling, the reproduction, and what
  is still open.
* `tests/test_m2_np_invariance.cxx` — the np-invariance gate (with a negative
  control that fails when the offset is broken).
* `tests/test_m2_pvti.cxx`, `scripts/verify_vti_selftest.sh` — the writer and the
  verifier, each tested including its refusal paths.
