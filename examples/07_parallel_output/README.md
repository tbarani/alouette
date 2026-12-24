# 07: Running under mpirun (and the `.pvti` mosaic)

**Teaches:** the three rules that only bite in parallel, using the composable
`FieldState` + `NoiseCoefficient` + `SpectralEvolutionProblem` +
`VtiPostProcessing` stack, and how to verify the output with a real VTK reader.

## The physics

The same binary Cahn–Hilliard spinodal as example 01
(`free_energies/spinodal_ch.json`), on `128²` over `[0, 64)²` with
$\Delta t = 0.05$, initialized by `NoiseCoefficient(0.0, 0.05, 7)`. Because
`NoiseCoefficient` evaluates a deterministic hash of the **global** cell index
`(ox0 + i, oy0 + j, oz0 + k)`, `np = 1` and `np = 4` (and C++ and Python) all
start from **bit-identical** initial fields.

## The three rules

1. **The initial condition is a function of the GLOBAL cell index.**
   `alouette_examples::make_periodic_state` (C++) and
   `alouette.FieldState.periodic` (Python) query heFFTe for the exact pencil
   slab extents and global origin `(ox0, oy0, oz0)`. `NoiseCoefficient`
   evaluates at `(ox0 + i, oy0 + j, oz0 + k)`, so the initial state is
   independent of `np`.

2. **Every collective call is called by EVERY rank.**
   `lyapunov()`, `problem.solve()`, and `vti_pp.execute()` reduce or communicate
   across ranks; calling one inside `if (rank == 0)` **deadlocks**. Always call
   collectives first, then print inside the rank guard.

3. **The writer picks `.vti` vs `.pvti` by itself.**
   `VtiPostProcessing` wraps `OutputSeries`: one rank emits one `.vti` per
   frame; multiple ranks emit a `.pvti` mosaic plus per-rank piece files. The
   mosaic's pieces **share one point layer** (VTK's `vtkXMLPImageDataReader`
   rejects a disjoint partition), so the piece files overlap — do not
   concatenate them.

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

Measured (120 steps, `np = 1` vs `np = 4`):

```
  F(0)   = 1027.92193215         (np = 1 and np = 4, identical)
  F(120) = 753.515433807         (np = 1 and np = 4, identical)
  mean phi = -3.73053091607e-05  (conserved)
  verify_vti.sh: PASS: all 4 frames load in the real VTK reader
```

Each rank also reports its own slab once — the one place where per-rank output
is the point:

```
  rank 0/4: slab = [0..127] x [0..31] (local 128x32)
  rank 1/4: slab = [0..127] x [32..63] (local 128x32)
  rank 2/4: slab = [0..127] x [64..95] (local 128x32)
  rank 3/4: slab = [0..127] x [96..127] (local 128x32)
```

## Python mirror

[`parallel_output.py`](parallel_output.py) runs inside
`with alouette.session():` (with all live handles inside `_run_body` so they
die before `finalize()`), using `FieldState.periodic`, `NoiseCoefficient`,
`SpectralEvolutionProblem`, and `VtiPostProcessing`:

```bash
source ./envAlouette.sh build

# the serial reference
OMP_NUM_THREADS=1 python examples/07_parallel_output/parallel_output.py 600

# the same run on 4 ranks
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
    python examples/07_parallel_output/parallel_output.py 600

# check the output with the REAL VTK reader
./scripts/verify_vti.sh out_parallel_np4
```

Same grid, same seed (`7`), same `NoiseCoefficient`, same diagnostics; the
output directory follows `np` (`out_parallel_np1` / `out_parallel_np4`).
`argv[1]` is the optional step count (default 600). Global `mean phi` uses an
`mpi4py` `allreduce` when `alouette.size() > 1` (imported only after
`alouette.init()`).

Measured (120 steps, `np = 1` and `np = 4`):

```
  F(0)   = 1027.92193215         (matches C++ to all printed digits)
  F(120) = 753.515433807         (matches C++ to all printed digits)
  mean phi = -3.73053091607e-05  (conserved)
```

## Limits to know

* **Rank ceiling (2D r2c):** `np <= min(Ny, Nx/2 + 1)`. The empty-pencil case
  segfaults inside heFFTe, which is why the decomposition never creates one
  (`docs/HEFFTE_LIMITATION.md`).
* **Two-axis decompositions cannot be written to `.pvti` yet**: the writer
  throws rather than emitting a mosaic with a hole.

## Go deeper

* `docs/HEFFTE_LIMITATION.md`, the measured ceiling and open limits.
* `tests/test_m2_np_invariance.cxx`, the checked `np`-invariance suite.
* `tests/test_m2_pvti.cxx`, `scripts/verify_vti_selftest.sh`, the writer and
  verifier tests.
