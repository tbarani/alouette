# Native Python boundary-pore example — 2026-11-17

> Historical Host binding record. See the [G12 evidence](evidence/gpu_2026-11-18/G12_PROGRESS.md)
> for CUDA and the completed long preset, and the
> [user manual](USER_MANUAL.md#5-mixed-boundary-workflow) for current instructions.

User request: develop a Python version of the 25 µm-diameter, 100×600 µm
mixed-boundary test as an example. The long C++ run was subsequently stopped
at the user's request; implementation resumed on explicit authorization.
No long simulation is launched during the binding checks.

## Scope and API contract, frozen before tests

Add thin **in-process** bindings, not a subprocess-only CLI wrapper or a
Python rewrite of the equations. Leave the C++ solver, numerical arithmetic,
CLI executable and retained long-run output unchanged.

- `BoundaryGrid(nx,ny,lx,ly,x_origin=0,y_origin=0)`: the actual Cartesian
  boundary grid on Runtime's communicator; not a fake periodic Grid.
- `BoundaryPoreScheme`, `PotentialTheta`, `BoundaryPoreStepParams`: value
  types mirroring C++; default scheme remains legacy. The example explicitly
  selects `JointTest6` and SI controls matching its C++ command.
- `BoundaryPoreSolver(grid,model,params)`: owns the C++ solver, borrows the
  model with pybind11 keep-alive, and participates in strict runtime lifetime
  counting. Constructor/step/history restore/checkpoint I/O are collective.
- `set_initial_state_local(phi,T,psi)`: arrays shaped **(1,local_ny,nx)**,
  matching the local boundary slab. No implicit full-array replication or
  resampling. Shape, dtype conversion and finite-state errors are coordinated
  before the C++ transaction.
- `snapshot_local()` / `restore_state_local(dict)`: owned numpy copies of
  accepted fields and all histories (`phi,T,psi,rho,phi_old,T_old,psi_old`)
  plus time. Restore reconstructs rho using the scheme's law.
- `field(name)`: owned local **copy**, deliberately not a writable/live view
  of accepted transactional state. This prevents stale or dangling views and
  bypass of the joint history/rho invariants. Copies survive solver teardown.
  This is an explicit difference from periodic Solver's writable IC views.
- `gather(name)`: collective, global (1,ny,nx) array on rank 0, None elsewhere,
  reserved for explicit analysis/tests, not used in production stepping.
- `prepare_heat()`: explicit zero-source BoundaryConduction call at t=0,
  retains entry analytic T as T_b, recomputes psi_eq(T_a) and psi history.
  It is the same named preparation as CLI `--prepare-heat 1`, NOT reference
  phase preparation. Commit through `restore_state` only after success.
- `diagnostics()`: global diffuse-weight centroid/threshold area and accepted
  C++ residual/budget/iteration values. Coordinate root-only Python I/O
  failures with `check_collective(ok,message)`.
- `BoundaryPoreOutput(directory,label,solver)`: distinct thin wrapper around
  the real OutputSeries, automatically registering phi/T/psi/rho; owns its
  series and keeps the solver alive. No periodic output facade or raw pointer
  exposure. It participates in strict runtime lifetime counting.
- Binding guards require a live runtime. Destroy all solver/output wrappers
  before `finalize()`. Hold the GIL; no free-threaded/GPU claim.

## Example 18

`examples/18_boundary_pore/boundary_pore.py`, with the repository's seven-step
skeleton. Same full-pore size/domain/physics as the interrupted C++ job, explicit
diameter → radius conversion, computed mobility, numpy local ICs, preserved
thermal histories, VTK output, diagnostics CSV/manifest and checkpoint/restart.

Default/positional step override is a **coarse, quick plumbing smoke**, not
a resolved simulation. `--preset long` selects 400×2400, dt1e-8, 10000 steps
and the 25 µm diameter in the 100×600 µm box. No second long run is launched
as a test. Never overwrite an existing run directory; restart writes a new
output segment and does not repeat preparation.

## Verification before claims

- Native serial smoke and real-VTK output; example rot-check compatibility.
- C++/Python **bit-identical** evolution/checkpoints from identical C++-seeded
  state and controls (load the same initial checkpoint to avoid conflating
  numpy-versus-libm IC evaluation with transfer/stepping equivalence).
- Snapshot/restore round-trip, malformed shape/nonfinite history and forced
  Newton failure preserve accepted state. Strict finalize/model/output
  keep-alive and independent numpy-copy lifetime checks.
- Add bounded MPI tests for local-slab offsets, rank-local coordinated
  refusal, field gather and restart crossing. The long simulation is stopped;
  only these small multi-rank checks may run.
- Run existing serial binding regressions where feasible, build warning and
  Doxygen/whitespace checks. Never relabel the old 273/273 result as a new
  complete-suite result.

## Implementation update

`src/python/boundary_pore.cxx` binds the native driver, controls, real boundary
grid and output. The wrapper does not alter core arithmetic. Unlike periodic
Solver views, NumPy field/history arrays are independent copies; rho input is
ignored and reconstructed by the native restore transaction.

The example now defaults to **cold-side placement y/Ly=5/6**, preserving the
latest user request (y=500 µm in the 600 µm box), not the interrupted job's
centre. Smoke: 40×240, dt1e-10, 5 steps; long: 400×2400, dt1e-8, 10000 steps.
The latter is explicitly unrun. The approximate 4.6-hour projection is from
centred-pore C++ pilots. Geometry/source/profile differences from PoroMigration
are documented in the example README and machine-readable manifest.

`bc.pore_python_{1,2,3,4}` compare native Python/C++ complete state bit-for-bit
at the same rank count, using C++-seeded prepared/unprepared checkpoints.
They also check malformed local inputs, forced failure rollback, lifetime,
owned-copy safety, MPI gather offsets, fingerprint refusal, Python checkpoint
crossing back to serial, real-VTK frames, example smoke/restart and output
directory protection. Executed results are recorded below only after running.

## Verification notes

The serial check initially passed. Subsequent test development added rejection
of non-finite grid origins, valid non-contiguous/float32 conversion checks, and
rank-disagreeing history times. A regression pass accidentally overlapped a
module relink and is **not** acceptance evidence (workers observed a stale or
partially linked module). Builds and verification are now strictly sequenced.

The first clean MPI pass exposed a **test** assumption: the cold-side pore is
not present in every rank's slab, so unchanged far-field phi is valid. The
positive control now checks actual evolution on the globally gathered tiny
test field, and pins T_old against the previous accepted local T on every
rank. This changes no solver criterion. Prepared/unprepared C++/Python
comparisons use the **same** rank count; only the explicit cross-rank leg
allows reduction/solve roundoff.

Build: `cmake --build build --target alouette_py -j 4`, warning-free. The CLI
executable remains unchanged: SHA-256
`55c7e3a3673124acd7b8ee4a69557674ae63b368d722dbea1bfb96ffb7a4fe19`.
The new native module SHA-256 is
`79217ee4ebf6f96f54a9c0911d21dab6b5dca395b86e80acd6bd075353c45ea1`.
`scripts/check_docs.sh` passes with Doxygen 1.9.1; `git diff --check` is clean.

### Executed outcome — 2026-11-17

| Check | Result |
|---|---|
| `ctest --test-dir build -R '^(bc\.|m8\.|examples\.python_smoke$)' --output-on-failure -j 1`, `OMP_NUM_THREADS=1` | **45/45**, 234.05 s |
| New `bc.pore_python_{1,2,3,4}` re-run after strengthening exact-array comparisons to actual bytes (including signed zero) | **4/4**, 57.88 s |
| Same-rank C++/Python evolution, all fields and histories from shared C++ seed | **Byte-identical**, np=1/2/3/4 |
| C++/Python zero-source preparation from common unprepared state | **Byte-identical**, same np |
| Restart, malformed-array/history rollback, forced Newton failure, lifetime, NumPy-copy ownership, coordinated MPI refusals, full example smoke/restart | Passed within the four entries |
| Native Python VTI/PVTI frames and example frames | Accepted by the real VTK verifier, np=1/2/3/4 |
| Doxygen / whitespace / final module build | Clean |

Logs: `build/boundary_python_verification.log` and
`build/boundary_python_bytes_verification.log` (build-tree artifacts).
No full default-suite or MGIS-suite rerun is claimed. No 32-rank Python test,
production-resolution cold-side pilot, overnight run, SLOTH build/run or
physical/reference validation was performed. All bounded test jobs have ended.
