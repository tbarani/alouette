# 06: Checkpoint and restart

**Teaches:** how to stop a long composable run and continue the **same**
trajectory using `FieldState` HDF5 persistence (`save_field_state_h5` /
`load_field_state_h5`).

## The physics

The same binary Cahn–Hilliard spinodal as example 01
(`free_energies/spinodal_ch.json`), on `64²` over `[0, 32)²`, initialized with
the MPI-invariant `NoiseCoefficient(0.0, 0.05, 11)` and run for 400 steps of
$\Delta t = 0.05$. Nothing here is new physics: the point is the exactness of
the checkpoint/restart workflow.

## What the file is

A single parallel HDF5 file (`H5Pset_fapl_mpio`), written atomically via
`path + ".tmp"` (parent directories are created automatically):

* root attributes: format version, `nx/ny/nz`, `lx/ly/lz`, `time`, `dt`,
  `field_names`, `history_fields`, `metrics_json`;
* datasets under `current/<name>` (and `previous/<name>` when the field carries
  history), each with GLOBAL shape `(nz, ny, nx)`;
* each rank selects its own hyperslab, so a checkpoint written on one rank
  count is **readable on another**.

On load, `load_field_state_h5` validates metadata, geometry, field names,
history presence, and dataset shapes **transactionally** before mutating
`state`. It returns a `FieldStateCheckpointInfo` carrying the restored `time`,
`dt`, and `metrics`. Inspect any file with `h5dump -H <file>`.

## The workflow in `checkpoint_restart.cxx`

The example proves restart exactness on itself, in one process:

1. **run A**: 400 steps uninterrupted via `SpectralEvolutionProblem` on
   `state_a` (the reference trajectory);
2. **run B, first half**: 200 steps on `first_state`, then
   `save_field_state_h5(ckpt, first_state, t_half, kDt, last_report.metrics, comm)`;
   the first-half `FieldState` and problem are **destroyed** at the closing
   brace so the state exists only in the file;
3. **run B, second half**: a fresh `state_b` calls
   `load_field_state_h5(ckpt, state_b, comm)` (it is **not** re-initialized
   from `ic`), and a fresh `SpectralEvolutionProblem` finishes the remaining
   `steps - half` steps starting from `info.time` with step `info.dt`;
4. **compare**: the two final fields elementwise (via global `MPI_Allreduce`),
   plus $F$ and the clock.

## Run it

```bash
./build/examples/checkpoint_restart [out_dir] [steps]
# defaults: out_checkpoint, 400 steps; the file lands in <out_dir>/state.h5
h5dump -H out_checkpoint/state.h5
```

Measured (`... out_checkpoint 200`):

```
  t: uninterrupted 10.000000000000007  restarted 10.000000000000007
  F: uninterrupted 164.5896618786735   restarted 164.5896618786735
  max |phi_A - phi_B| = 0  -> bit-for-bit identical
```

The zero is the point: `0` exactly, not "small".

## Python mirror

[`checkpoint_restart.py`](checkpoint_restart.py) runs inside
`with alouette.session():` (with all live handles in `_run_body` / `_first_half`
so they die before `finalize()`), using `FieldState.periodic`,
`NoiseCoefficient`, `SpectralEvolutionProblem`, `alouette.save_field_state_h5`,
and `alouette.load_field_state_h5`:

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python examples/06_checkpoint_restart/checkpoint_restart.py [steps]
# defaults: 400 steps; the file lands in out_checkpoint/state.h5
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 2 \
    python examples/06_checkpoint_restart/checkpoint_restart.py [steps]
```

Measured (`... checkpoint_restart.py 200`):

```
  np=1: t = 10.000000000000007  F = 164.5896618786735  max |phi_A - phi_B| = 0  -> bit-for-bit identical
  np=2: t = 10.000000000000007  F = 164.5896618786737  max |phi_A - phi_B| = 0  -> bit-for-bit identical
```

## Adapt it

* **Periodic checkpointing**: attach `alouette::CheckpointPostProcessing` (or
  `alouette.CheckpointPostProcessing`) with `every = N` to a `Problem` or call
  it directly in your time loop.
* **Different rank counts**: because datasets are stored in canonical global
  `(nz, ny, nx)` order, a checkpoint saved on `np = 4` loads cleanly on
  `np = 1`.

## Go deeper

* `include/alouette/problems/PostProcessing.h`, `save_field_state_h5`,
  `load_field_state_h5`, and `CheckpointPostProcessing`.
* `include/alouette/io/Checkpoint.h`, the lower-level solver checkpoint API.
* `tests/test_checkpoint.cxx`, the checked restart and cross-`np` tests.
