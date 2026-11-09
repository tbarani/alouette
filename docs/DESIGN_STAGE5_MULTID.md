# Fission gas stage 5: 3D, MPI, registration, restart and output

Base: tbarani/alouette, branch `aagesen-uo2`. Date: 2026-10-19. Status:
**implemented and checked (2026-10-30, branch `fission-gas-stage5`)**; the
landing record is at the end of this note.

The contract is `docs/DESIGN_AAGESEN_UO2.md`, whose stage 5 is "3D/MPI
decomposition equivalence, one-plane local slabs, restart/output", and
whose recorded stage-5 list (`docs/DESIGN_FISSION_GAS_PDE.md`) adds "the
CLI and Python registration" and "the checkpoint and restart coverage for a
many-field hand-written model". Stage 4 is implemented and checked (see
`docs/DESIGN_STAGE4_INTERFACE.md`); this note scopes what remains.

## Landing record (2026-10-19)

The Python registration and its check landed AHEAD of the rest of this
stage, because the stage-4 example's mirror needs the constructor and a
council review required the binding to be checked in the same change. The
model is bound as `alouette.FissionGas`; `tests/test_fission_gas_anchor.cxx`
writes the IC and the final five fields, and
`tests/python/fission_gas_equivalence.py` (ctest `fission_gas.python`)
compares a serial Python run byte for byte, pins the explicit
`reference_diffusivity_*` path and the refusals, and states that np > 1 is
NOT covered until the rank-invariance check below lands. The suite is 153
entries. The remaining stage-5 entries are `fission_gas.three_d`,
`fission_gas.rank_invariance_{1,2,4}`, `fission_gas.checkpoint` and
`fission_gas.cli`: six new entries, 159 in all.

## What stages 3 and 4 did not cover

The stage-1 and stage-2 checks are single-cell algebra. The stage-3 check
runs 2D at np = 1. The stage-4 interface check is one-dimensional (a
periodic two-kink cell) plus a 2D lens, both at np = 1. So the model has
never carried a genuine 3D state, and its fields have never crossed a rank
boundary. The checkpoints, the output path and the Python binding have
never seen the model at all. Each of those is a place where a bug is
invisible to every existing check, which is why they are the stage.

## The 3D path

Every hook is written for a general dimension (`Runtime::for_each_3d`, the
`FieldDerivatives` axis loop over `d.dim`, the `source` callback's z), but
"written for" is not "pinned". Two checks pin it:

1. **The 3D manufactured solution.** The stage-3 MMS is extended to the
   mode `c = c0 + A cos(kx x) cos(ky y) cos(kz z) exp(-lambda t)`, with the
   source constructed in the mu form and converted to the c form exactly as
   the 2D check does (`S_c = Va chi S_mu`, `S_mu = dmu/dt - D lap mu`, a
   uniform switching weight). The check runs 40 steps at `dt` and at
   `dt/2`, requires the maximum error below `5e-3` and the first-order
   ratio in `[1.6, 2.5]`, and reports both. This is the check that exercises
   the y and z chain-rule terms of the flux; a model that dropped one axis
   (the F01 class) fails it.
2. **The exact 3D planar interface.** The stage-4 exact gamma = 3/2 state
   on a 3D grid, the two interfaces along x, `Ny x Nz` transverse cells.
   The force against `kappa eta''` cell by cell, `lyapunov()/(Ly Lz) =
   sigma_GB = 1.5 J/m^2`, and one step stationary. This pins the 3D
   dealiasing of the eta force and the 3D gradient assembly of the
   functional at the one state whose value is analytic.

Both run at np = 1.

## The rank invariance, and the checkpoint as the gather

The rank-invariance check does not hand-reassemble slabs. It uses the
checkpoint's canonical GLOBAL layout as the gather:

* the np = 1 entry (a ctest fixture setup) evolves the pinned 3D problem
  for N steps and writes `fission_gas_anchor.h5` with
  `solver.save_checkpoint`, plus the Lyapunov and the field means as
  hexfloat (`%a`) in a text file;
* each np > 1 entry evolves the SAME deterministic problem (the IC is a
  function of the GLOBAL index, never of the local one), then constructs a
  second solver with the same model and grid, loads the np = 1 anchor into
  it, and compares the two solvers' LOCAL slabs byte for byte. Both
  solvers have the same decomposition, so the comparison is a `memcmp` of
  their own storage; the load is the gather.

Why this is bit-exact and why it is the right comparison. The FFT layer,
the model hooks and the integrator are the same objects in the same
sequence at every np; the only np-dependent input is the decomposition,
and the M2 checks pin the offset threading. The checkpoint read is itself
checked (the generic `checkpoint.*` entries), and using it as the gather
means the check exercises the cross-np distribution at the same time. A
tolerance here would hide the `ox0/oy0/oz0` class, which is the bug the
check exists for, so the fields are byte-identical.

The ONE non-bit comparison is `lyapunov()`, an `MPI_Allreduce` whose
summation order changes with np; it is compared to a relative `1e-12`
against the matrix's own scale, exactly as `m8.rank_invariance` and
`m4.rank_invariance` do.

**The pinned problem.** A 3D `32 x 32 x 4` grid, `L = (2 pi)^3`, the
nondimensional parameter set of the stage-3 check (Va = 1, curvatures 1/4,
equilibrium 0/1/2, D = 1, L = 1, kappa = 1, m = 1, gamma 0.922/1.5), a
deterministic order-parameter and composition IC, 20 steps at `dt = 1e-2`.
`Nz = 4` is deliberate: at np = 4 the backend's single-axis z-split gives
each rank ONE plane, the "one-plane local slab" the plan names, and the
test ASSERTS the local z extent is 1 at np = 4 (a decomposition that
instead split y would silently not test the case). The rank ceiling for
this grid is `min(Ny Nz, Nx Nz, Nx Ny) = 128 >= 4`.

Entries: `fission_gas.rank_invariance_1` (fixture setup, np = 1),
`fission_gas.rank_invariance_2`, `fission_gas.rank_invariance_4` (mpirun,
`LABELS mpi`, `FIXTURES_REQUIRED`), following the `m8.rank_invariance`
pattern.

## The checkpoint and restart, for the five-field model

The generic checkpoint is field-count-agnostic and model-name-checked, but
nothing has exercised it with a FIVE-field model, and the ABM history is
deliberately not stored (the model uses the single-step scheme, so that is
not a limitation here). The check:

* `fission_gas.checkpoint` (np = 1): run 10 steps, save A; from the same
  IC run 20 steps, load the 10-step state, run 10 more, and compare to the
  straight 20 bit for bit (the single-step scheme restarts exactly); the
  3D case runs the same leg on the rank-invariance grid. The
  write-np1/read-np>1 direction is covered by the rank-invariance check
  (the anchor is written at np = 1 and read at np = 2 and 4, with the
  five fields). The write-np>1/read-np1 direction is already checked
  generically by `checkpoint.*` on a two-field model and is recorded as
  NOT re-run for the five-field model; the reverse direction is the same
  HDF5 hyperslab code with a different count.

## The Python registration

`alouette.FissionGas` is added next to `alouette.ThermalPhaseField`, with
the same rule: the model is hand-written and not in the JSON registry, so
the constructor is exposed directly, with the parameter struct's fields as
keyword arguments. The surface:

    model = alouette.FissionGas(
        phases=3, barrier_coeff=1.0, kappa=1.0,
        interaction=[[0,0.922,0.922],[0.922,0,1.5],[0.922,1.5,0]],
        mobility=1.0, stabilization=0.0, atomic_volume=1.0,
        gas=..., vacancy=...,                # see below
        diffusivity_gas=1.0, diffusivity_vacancy=1.0,
        reference_diffusivity_gas=1.0, reference_diffusivity_vacancy=1.0,
        production_gas=0.0, production_vacancy=0.0)

`interaction` is a `phases x phases` list of lists: the binding checks the
shape, flattens it row-major, and the model's constructor keeps its
symmetry and zero-diagonal refusals (surface as `ValueError`). The species
parameters are FLAT keyword arguments (`gas_curvature_matrix`,
`gas_curvature_bubble`, `gas_equilibrium_matrix`,
`gas_equilibrium_bubble`, and the four `vacancy_*` twins): a nested dict
would add an unchecked shape to the transfer, and this is the same
argument that decided `ThermalPhaseField`'s flat surface. The derived
fields (`h`, `mu_g`, `mu_v`, `chi_g`, `chi_v`, `rho_g`, `rho_v`) go through
the existing `Model.derived_field(name, solver)` binding, so no new field
code is needed.

The check `fission_gas.python` is a C++ anchor plus a comparison script,
the `m8.serial_equivalence` pattern:
* `test_fission_gas_anchor` constructs the pinned nondimensional model,
  writes the IC as raw doubles, runs 20 steps, writes the five final
  fields and prints hexfloat diagnostics (`%a`): the Lyapunov, the field
  means, and `h`, `mu_g`, `chi_v` at two pinned cells;
* `tests/python/fission_gas_equivalence.py` loads the IC, constructs the
  same model through the binding, runs the same schedule, gathers, and
  compares the fields BYTE FOR BYTE and the diagnostics with
  `float.fromhex`. The binding adds no arithmetic, so a tolerance would
  hide the transfer bug (the interaction table's order, the species
  fields' pairing) that the check exists for;
* the refusals: a non-square or asymmetric table, a wrong phase count, a
  negative curvature, and an unknown derived name map to `ValueError`.

## The CLI registration

A dedicated command, in its own translation unit, rather than a branch
inside `phase_field_run`:

    alouette fission_gas_run --params <json> [--steps N] [--dt dt]
        [--out dir] [--snapshot-every N]
        [--checkpoint f] [--restart f] [--checkpoint-every N]

Why not extend `phase_field_run`: its JSON is a FREE-ENERGY declaration,
and the M8 `cli_reproduction` check compares its output bit for bit; a
branch that changes the shared driver would put that check at risk for no
physics. The new command reuses the pieces that are already generic
(`OutputSeries`, `Solver::save_checkpoint`/`load_checkpoint`, the
`Runtime`), and shares no code with the free-energy driver.

The params JSON, with every block optional except the grid:

    {
      "grid": {"Nx": 64, "Ny": 64, "Nz": 1, "Lx": 12, "Ly": 12, "Lz": 1},
      "params": {
        "grains": 2, "barrier_coeff": 6.0, "kappa": 0.75,
        "interaction_bubble": 0.922, "interaction_grain": 1.5,
        "mobility": 1.0, "stabilization": 2.0, "atomic_volume": 1.0,
        "gas_curvature_matrix": 1.0, "gas_curvature_bubble": 4.0,
        "gas_equilibrium_matrix": 0.0, "gas_equilibrium_bubble": 0.5,
        "vacancy_curvature_matrix": 1.0, ...,
        "diffusivity_gas": 0.0, ..., "production_gas": 0.0, ...
      },
      "initial_condition": {"kind": "bubble_gb", "radius": 1.5},
      "output": {"label": "fission_gas"}
    }

The defaults are `kim_parameters(grains)`; the JSON overrides what it
names, so the SI material and an O(1) nondimensional demo are the same
code path. Two initial conditions:

* `uniform`: `"values": [..]` in the fixed field order (the order
  parameters, then c_g, c_v);
* `bubble_gb`: a flat grain boundary at the middle of the last axis, two
  grains, and a bubble of radius `radius` in units of `l` centred on the
  boundary (a circle in 2D, a sphere in 3D). The species fields are set
  to the Gibbs-Thomson state of that radius, `c_s = c_eq(h) + mu H_s/Va`
  with `mu = sigma_mb Va / (R sum_s (c_bs - c_ms))`, the same closure the
  stage-4 bubble check uses.

The command writes the five fields plus every derived field the model
answers (`h`, `mu_g`, `mu_v`, `chi_g`, `chi_v`, `rho_g`, `rho_v`) into one
frame series, and prints the global means and the Lyapunov on rank 0 (the
collectives stay outside the guard).

The check `fission_gas.cli` runs the command on a small 2D grid and on a
small 3D grid, verifies the frames with the REAL VTK reader
(`scripts/verify_vti.sh`, which checks every declared array comes back),
requires the seven derived names in the reader's list, and checks the
restart path (run 5 steps, checkpoint, restart, run 5 more, compare the
final means to a straight 10-step run).

## The check list

| check | what it pins | np |
|---|---|---|
| `fission_gas.three_d` | the 3D MMS (all three axes, the source, the order) and the exact 3D interface | 1 |
| `fission_gas.rank_invariance_1` | the np = 1 anchor (fixture setup) | 1 |
| `fission_gas.rank_invariance_2/4` | fields BIT-EXACT against the anchor, `lyapunov` to 1e-12, the local z extent 1 at np = 4 | 2, 4 |
| `fission_gas.checkpoint` | the five-field restart, 2D and 3D, bit-identical; the generic cross-np leg is the rank check's anchor | 1 |
| `fission_gas.python` | the binding's transfer: byte-identical against the C++ anchor; the refusals | 1 |
| `fission_gas.cli` | the command's 2D and 3D frames through the real reader, the derived names, the restart | 1 |

The suite becomes 159 entries (153 + 6: three_d, the rank_invariance
trio, checkpoint, cli, the python check and the anchor landed early with
the binding, and the 153 already counts them).

## What this stage does not claim

No GPU, no 1024-rank weak scaling, no gas release through the periodic
boundary, no reproduction of the 2019's 3D polycrystal. The CLI is a
driver, not a calibrated dataset: its defaults are `kim_parameters`, and
the nondimensional demo numbers are a configuration, not a material. The
write-np>1/read-np1 direction is recorded as generically checked and not
re-run for the five-field model. The performance pass (the density-to-flux
fusion cache, the `Field::host()` slab hoist, the kernel hot variant)
remains recorded as follow-up work; 3D makes it more valuable, not less,
and it is not a stage-5 check.

## Open items carried past stage 5

* The coupled dissipation rate and the production's dealiasing (stage-3
  records).
* The spatially varying manufactured source.
* The performance pass above.
* Stage 6: the 2019's own parameter set, the coverage and saturation
  cases, and the Eq. (1) vs Eq. (23) question (resolved in stage 4: Eq.
  (23) is Eq. (1)'s derivative).

## Landing record (2026-10-30)

All six stage-5 entries are implemented and green on branch
`fission-gas-stage5`; the suite is 159/159 in the default tree (153 + 6).

- `fission_gas.three_d` (`tests/test_fission_gas_three_d.cxx`, np = 1): the
  3D MMS with the mode (1,1,1) on L = (2 pi)^3, source built in the mu form
  and converted exactly as the 2D check (S_c = Va chi S_mu), 40 steps at dt
  and dt/2, worst error and first-order ratio in [1.6, 2.5]; and the exact
  gamma = 3/2 two-kink state on a 2048x4x4 grid (the same x resolution as
  the 2D G1 check, dx = xi/12.8): force against kappa eta'' cell by cell at
  1e-10 relative, lyapunov/(2 Ly Lz) against (sqrt(2)/3) sqrt(kappa m) at
  1e-9, one step stationary at 1e-10.
- `fission_gas.rank_invariance_{1,2,4}`
  (`tests/test_fission_gas_rank_invariance.cxx`): the pinned 32x32x4 problem
  (the nondimensional set, phases 3 so five fields, the IC a function of the
  GLOBAL index), 20 steps at dt = 1e-2. The np = 1 entry writes
  `anchor.h5` plus a hexfloat report (FIXTURES_SETUP); the np = 2/4 entries
  load the anchor into a second solver and memcmp the local slabs (bit-exact
  passed on the first run), assert the local z extent is 1 at np = 4, and
  compare lyapunov to 1e-12 relative. One fix during landing: the anchor's
  hexfloat was parsed with stream extraction, which read 0, now strtod,
  which parses C99 hexfloats.
- `fission_gas.checkpoint` (`tests/test_fission_gas_checkpoint.cxx`, np = 1):
  10 steps + save against 20 straight and 10+load+10, memcmp bit-identical,
  on the 2D grid and on the 32x32x4 grid, clock and Lyapunov included.
- `fission_gas.cli` (`scripts/check_fission_gas_cli.sh` driving
  `alouette fission_gas_run`, `src/cli/fission_gas_run.cxx`, dispatched from
  `main.cxx` before its Runtime::init so the free-energy driver is
  untouched): 2D and 3D runs with the `bubble_gb` IC, frames verified with
  the real VTK reader, all five fields plus the seven derived arrays present
  in every frame, the restart leg (5 + checkpoint + 5 vs straight 10)
  compared exactly on the hexfloat report, and an unknown params key refused
  with exit 2. The params JSON defaults to `kim_parameters(grains)` with
  named overrides; unknown keys are refused at every level.
