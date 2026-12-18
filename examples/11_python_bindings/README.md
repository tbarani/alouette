# 11: The Python binding (a guided tour)

**Teaches:** the whole Python surface a driver needs: `init`, the model
registry, `Grid`/`Model`/`Solver`, `set_field`, stepping, `lyapunov`,
`gather`, an `OutputSeries` carrying a model-derived `mu`, and the strict
`finalize`. This is the **Python-style anchor**: every C++ example (01–10) has
a Python mirror in its own directory, and each of the mirrors is a variation
of this script.

## What it shows

`run.py` is deliberately short and every line is commented, because it doubles
as the reference for the binding's conventions. The tour, in order:

1. `alouette.init()`: MPI + backend up (idempotent, no argv);
2. `model_names()`, one name per JSON in `free_energies/`;
3. `Grid` (the global box) → `Model(name)` → `Solver(grid, model, dt)`;
4. `set_field` with a global IC array;
5. `step()` a few times;
6. `lyapunov()` and `gather()`: collectives; a rank-0 print around the
   *use* of `gather`'s return value;
7. an `OutputSeries` with `add_derived("mu", model)`, and a final
   `alouette.finalize()`.

The model is `gp_fixture` (KKS/Plapp, example 03): fields `(phi, c)`, with
`mu` **recovered** from them, so it is not a field, and only `add_derived`
can put it in a frame. Started from `phi = 0.5 + noise`, `c = 0.45` (the
middle of the two-phase window), 20 steps of `dt = 0.05`.

## The SPMD rule

One interpreter per MPI rank. **Every rank runs the SAME calls**; a collective
(`step()`, `lyapunov()`, `write()`, `gather()`, `save_checkpoint()`) called by
a subset of ranks **deadlocks**, and no binding can detect that. Branch only
around the USE of a return value:

```python
phi_global = solver.gather(0)     # every rank calls this
if alouette.rank() == 0:          # the branch is around the print,
    print(phi_global.shape)       # not around the gathered call
```

## The transfer layer, one line each

| call | direction | shape |
|---|---|---|
| `solver.field(a)` | this rank's slab → numpy, **live zero-copy** (writing it changes the solver state) | this rank's `(nz, ny, nx)` slab |
| `solver.set_field(a, u)` | numpy → every rank's slab | GLOBAL `(Nz, Ny, Nx)`, the SAME array on every rank |
| `solver.gather(a)` | every rank → rank 0 | GLOBAL `(Nz, Ny, Nx)` on rank 0, `None` elsewhere |

`set_field(a, gather(a))` round-trips. At np = 1 the slab *is* the global
array; at np > 1 it is not; that is the whole difference, and it is why the
IC above is built from the `Grid`, not from a field view.

## Requirements

The module is built against the **spack-env Python** (the system Python will
not import it), and `PYTHONPATH` must point at the build:

```bash
source /tmp/alouette_env.sh          # see AGENTS.md, "Build / test"
export PYTHONPATH=$PWD/build/python
```

## Run it

```bash
OMP_NUM_THREADS=1 python examples/11_python_bindings/run.py

# the same tour on 4 ranks (OMP_NUM_THREADS=1 is NOT optional: Kokkos'
# OpenMP backend otherwise starts one thread per core in EVERY rank)
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
    python examples/11_python_bindings/run.py
```

`argv[1]` is a step-count override (default 20). Output lands in
`out_python_bindings/`, one `.pvd`, `.vti` frames at np = 1 and a `.pvti`
mosaic at np > 1; the writer chooses, nothing in the script branches on `np`.

## Expected output

Measured (np = 1; the Kokkos `OMP_PROC_BIND` advisory at startup is harmless
and stripped):

```
python_bindings: 1 rank(s); 16 models in the registry
  e.g. double_well_ch, gp_fixture, gp_fixture_dref, gp_fixture_l0, ...
  t = 1.000
  F = 4.243701515  (collective: same value on every rank)
  gathered phi: shape (1, 64, 64) on rank 0, mean 0.499949
  derived mu: local slab (1, 64, 64), mean 0.100028
  wrote 2 frames + out_python_bindings/tour.pvd
  open in ParaView:  paraview out_python_bindings/tour.pvd
```

At np = 4 the `gather` line still prints `(1, 64, 64)` on rank 0, the global
box, while `solver.field(0)` on each rank is a `(1, 16, 64)` pencil (the y
axis is split here); the model's `mu` mean settles near its common-tangent
value `mu_eq = 0.1`, and the collective `F` prints the identical value.

## What to change

* **A different model**: any name from `model_names()`; the derived probe
  (`"mu"`, `"c"`, `"T"`, `"alpha"`) tells you which extras a frame can carry.
* **A different scheme**: `Solver(..., scheme="abm")` selects
  `AdamsBashforthMoulton` instead of the default stabilized scheme.
* **Restart instead of an IC**: `save_checkpoint(path)` /
  `load_checkpoint(path)` replace steps 4–5 (see example 06).
* **Anything the C++ examples do**: every C++ example (01–10) has a Python
  mirror in its own directory, one workflow each.

## Go deeper

* `examples/01_*/` … `10_*/`, the per-example mirrors, including the
  `mpirun` workflow (07), the 3D run (08) and the data-driven run (09).
* `tests/python/serial_equivalence.py`, the check that pins the binding to the
  C++ solver **bit-for-bit** on `spinodal_ch` and `gp_fixture`; the module adds
  no arithmetic, only transfers.
* The mirror task and its constraints (rank-safe, print-don't-assert, stdlib +
  numpy), enforced by `tests/python/examples_smoke.py`.
