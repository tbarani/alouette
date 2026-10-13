# 06 — Checkpoint and restart

**Teaches:** how to stop a long run and continue the **same** trajectory — the
exactness the checkpoint exists for.

## The physics

The same binary Cahn–Hilliard spinodal as example 01 (`free_energies/spinodal_ch.json`),
on `64²` over `[0, 32)²`, run for 400 steps of $\Delta t = 0.05$. Nothing here is
new physics: the point is the workflow, so the run is deliberately short.

## The equations (what is being restarted)

The integrator is single-step, so the **physical state is the whole state**:
every field plus the clock. There is no hidden history to reconstruct. (A
multistep scheme's extrapolation history is a numerical artifact, not physical
state, and is deliberately **not** stored — see
`AdamsBashforthMoulton::load_checkpoint`.)

## What the file is

A single HDF5 file written with **parallel** HDF5 (`H5Pset_fapl_mpio`):

* root attributes: `nx/ny/nz`, `lx/ly/lz`, `time`, `model`, `n_fields`,
  `field_name_<i>`;
* one dataset per field (`u0`, `u1`, …) with the GLOBAL shape `(nz, ny, nx)`;
* each rank selects its own hyperslab — which is what makes a checkpoint written
  on one rank count **readable on another**.

Validation on read covers the grid extents, the domain lengths, the field count,
the slab shape and the **model name**, so a mismatched restart is an error rather
than a silently wrong run. Inspect any file with `h5dump -H <file>`.

## The seven steps in `checkpoint_restart.cxx`

The example proves the exactness on itself, in one process:

1. **run A** — 400 steps uninterrupted: the reference trajectory;
2. **run B, first half** — 200 steps, then `save_checkpoint()`, and the solver is
   **destroyed** at the closing brace: after the save, the state exists only in
   the file;
3. **run B, second half** — a fresh solver `load_checkpoint()`s and finishes the
   remaining 200 steps (it is **not** re-initialised: the file *is* the initial
   condition);
4. **compare** — the two final fields elementwise, plus $F$ and the clock.

## Run it

```bash
./build/examples/checkpoint_restart [out_dir] [steps]
# defaults: out_checkpoint, 400 steps; the file lands in <out_dir>/state.h5
h5dump -H out_checkpoint/state.h5
```

Measured (`... out_checkpoint 200`):

```
  t: uninterrupted 10.000000000000007   restarted 10.000000000000007
  F: uninterrupted 164.58966187867352   restarted 164.58966187867352
  max |phi_A - phi_B| = 0  -> bit-for-bit identical
```

The zero is the point: `0` exactly, not "small". A restart that is merely
*close* would make a long run depend on where it was interrupted.

## Python mirror

[`checkpoint_restart.py`](checkpoint_restart.py) runs run A / run B / compare
through the binding — same 64²/[0,32)² grid, same dt = 0.05, same seed, and the
same `max |phi_A - phi_B| = 0` check. It needs the **spack-env Python** (the
system Python has no numpy and is unsupported), with the env activated, from
the repo root:

```bash
source /tmp/alouette_env.sh
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/06_checkpoint_restart/checkpoint_restart.py [steps]
# defaults: 400 steps; the file lands in out_checkpoint/state.h5
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 2 python examples/06_checkpoint_restart/checkpoint_restart.py
```

`save_checkpoint()` / `load_checkpoint()` are collective, and the file is
decomposition-independent — the same script runs under `mpirun` (the cross-np
leg, write on 4 ranks / read on 1, is gated in `tests/test_checkpoint.cxx`).
The C++ example destroys the first-half solver with a scope brace; the mirror
uses a function boundary and prints that the state then exists only in the
file. Its final report is the same three lines: the two clocks, the two `F`
values, and the bit-for-bit comparison.

## Adapt it

* **A long run in a queue** — call `save_checkpoint` every N steps and on
  signals; the CLI does this with `--checkpoint <f> --checkpoint-every N`.
* **A different np** — the file is decomposition-independent: write it on 4
  ranks, restart on 1 (gated in `tests/test_checkpoint.cxx`).
* **Your own metadata** — the model name in the file is checked on load; if your
  driver swaps models, that check is what refuses a nonsense restart.

## Go deeper

* `include/alouette/io/Checkpoint.h` — the format, the collective contract, and
  why the layout is canonical.
* `tests/test_checkpoint.cxx` — the gated version: np=1/np=4 restarts differ by
  exactly `0.0`, a 4-rank file reads back on 1 rank, a mismatched grid is
  refused.
* `docs/DESIGN_THERMAL_LATENT_SIGN.md` §6.5 — a checkpoint is only meaningful
  with the model that wrote it: the H convention is part of the state's meaning.
