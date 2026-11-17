# Mixed-boundary implementation and updated PoroMigration comparison

> **2026-11-16 review correction:** the original mixed-boundary phase/potential
> operator dropped bonds crossing MPI slabs. The pre-review multi-rank pore
> trajectories below are invalid as simulations of the full-domain equations.
> Their discrepancies were incorrectly attributed to PCG reduction order.
> See the review correction section below; the historical measurements are
> retained, not silently replaced. The separate heat operator was not affected.

## Scope and revisions

Source inspection on 2026-11-16, not a numerical cross-validation:

- Alouette: `7cca2d2` plus the step-4 working changes described below.
- Original reference used by the handoff: PoroMigration `1099030`.
- Current reference checkout and remote branch tip: **`dev-ci-11_26`,
  `026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f`**, dated 2026-11-14.
  `git ls-remote --heads origin` confirmed the branch tip. The checkout was
  already on this branch; no checkout, reset, clean, build or reference run
  was performed. The checkout was clean.
- Local SLOTH checkout: `e5e39b00c4c4a8ae12c87f75138d7e23f052cdd7`, with
  unrelated user changes. Its installed headers under
  `/home/tb263902/projects/SlothInstall` are **older than the new PoroMigration
  branch**: they lack `CustomIntegrator`, `eval_coefficient` and
  `get_physical_time_step`.
- Exact audit pairing established on 2026-11-16, in `/tmp` only (no local
  checkout or install was modified): PoroMigration `026b99b` built against
  SLOTH upstream commit **`46e7b11`** (“Extension points for user-defined
  integrators, quantities and AMR estimators (#215)”). SLOTH `c577345`
  additionally builds but changes batch coefficient evaluation and does **not**
  compile test5's `get_phase_change_at_ip` override, so `46e7b11` is the
  matching extension-point revision. A tiny one-step test5 run
  (`nx=4, ny=8, lx=2e-5, ly=4e-5, dt=tend=1e-9, no AMR`) returned rc=0 and
  wrote `Simulation_params`, PreCalc and FullCoupling cycles under
  `/tmp/opencode/ref-test5-026b99b-46e7b11/Saves`.

The implementation contract remains `HANDOFF_NONPERIODIC_BC.md`. This note
records changes to the external target and the delivered implementation;
it does not retroactively change the fixture or declare source-audit gates
passed.

## Implementation status

| Layer | Status |
|---|---|
| Cell-centred 2D grid, serial DCT-II/DST-II, conservative mixed-BC heat operator and PCG | Implemented in `7cca2d2`, original two `bc.*` checks retained |
| Distributed real transforms and reference inverse | Implemented in the working tree: complete x rows → Alltoallv → complete y columns; global mode offsets; inverse reverses the sequence |
| Distributed conduction | Implemented in the working tree: uneven y slabs, non-wrapping halos, distributed PCG preconditioner; the old one-rank refusal is removed |
| Boundary-aware phase/potential residuals and coupled accepted histories | **v1 implemented and step-6 gated** as transactional `time::BoundaryPoreSolver` (audited phi→T→psi schedule; lagged phase source, SPD mass-plus-FV phase/potential solves, `BoundaryConduction` heat); `bc.pore_driver{,_mpi}` and `bc.pore_rank_invariance_{2,3,4}` green. Newton-equivalence to SLOTH is NOT claimed; steps 7–8 remain |
| New-path restart, ParaView, CLI | **Implemented**: cell-centred `OutputGrid` overload, `OutputSeries` frames, distinct `pore_migration_mixed_bc_v1` checkpoint with full state+histories, and the `boundary_pore_run` CLI command (`bc.pore_io{,_mpi}`, `bc.pore_cli{,_verify,_restart,_mpi,_mpi_verify}` green, real VTK reader). Python bindings for the new path remain |
| Test5 trajectory, convergence and migration-rate validation | **Not established** |
| Performance-optimal MPI/OpenMP configuration for the new solver | **Not measured**; old periodic-case timings do not transfer |

### Step-4 checks

`bc.distributed_{transform,conduction}_{1,2,3,4}` are eight MPI-labelled,
timeout-protected checks, in addition to the two serial boundary checks.
They cover:

- All four tensor-product sine/cosine basis combinations on uneven rectangles;
  intermediate coefficient layout, exact transpose reconstruction, full
  forward/inverse and serial reference-inverse comparison.
- A single high global x mode in the last rank block, with a deliberately
  incorrect local-index denominator as a negative control.
- Conduction in both boundary orientations on 7×11, 5×4 and 4×5 grids;
  the latter include one-row slabs at np=4. Operator and temperature are
  compared to the independent dense FV oracle, not just to their own residuals.
- Independently reconstructed true residual and integrated W/m heat balance;
  constant-conductivity linear lifts accepted with zero iterations.
- A deliberately added periodic end bond that measurably changes the operator.
- Rank-local bad conductivity, NaN source, wrong coefficient/source/operator
  shapes, aliased transform buffers, and invalid solve controls, coordinated
  before peers enter the next collective. MPI count overflow and ungauged
  insulated inverse refusals are also checked.
- Only rank zero runs a second solve on `MPI_COMM_SELF` while the other world
  ranks wait; any stray WORLD collective would hit the timeout.

Focused result before the final broad run: **10/10**. The scratch transform
probe at np=1/2/3/4 measured maximum absolute roundtrip error `1.42e-14`;
coefficients and inverse matched the serial implementation exactly on that
probe. In the conduction gates, the largest independently measured relative
true residual was `4.59e-15`, and the largest heat imbalance was `4.44e-11 W/m`.
These are small-grid machinery checks, not physical pore validation or
large-rank scaling evidence. The full default build completed without compiler
warnings and `scripts/check_docs.sh` passed before the final broad run.

### Step-6 coupling verification (2026-11-16)

`tests/test_boundary_pore.cxx` now carries the step-6 gates; `bc.*` focused
suite **15/15**, Doxygen warning-clean. The serial/`np=2` driver runs:

- uniform solid equilibrium, and analytic constant-phase increments for
  barrier-only (`phi=0.25`, `psi=psi_eq`) and potential-only (`phi=0.5`,
  `psi=psi_eq+0.02`) driving, where `A phi = 0` makes
  `phi_new = phi_old + dt*source` exact;
- latent sign reversal: opposite potential driving gives opposite actual
  `phi` increments and antisymmetric integrated latent heat;
- a nonuniform coupled step transcribed independently through the dense FV
  oracle (`tests/bc_dense_oracle.h`): measured relative residuals
  `phi=3.0e-15`, heat `1.1e-14`, psi `9.9e-10` (np=1), with the `b dphi` and
  `theta_ref dT` terms dropped in separate negative controls (they move the
  psi residual to `5.1e-3` and `7.1e-1`);
- potential reservoir budget (capacity + `b dphi` + `theta dT` + actual FV
  boundary flux) matching the independent residual integral, and the physical
  heat balance `source = q_bottom + q_top` (`1.1e-13 W/m` measured);
- same-final-time dt refinement (`dt = 2e-3, 1e-3, 5e-4`): measured error ratio
  `2.589`, inside the pre-registered first-order band `[1.2, 8]`;
- a three-level spatial study on a FIXED physical pore (`R=0.66`, `eps=0.125`,
  domain `3x4`, grids `24x32`/`48x64`/`96x128`, same final time `5e-3`):
  centroid shifts `8.844e-6 / 9.392e-6 / 9.702e-6`, level differences
   `d12=5.48e-7 > d23=3.10e-7`; grid-edge shape proxy `0.691 / 0.565 / 0.622`
   initially and unchanged to the printed digits at this short window (this
   uses threshold area and an axis-aligned crossing perimeter, NOT a shared
   piecewise-linear contour; contour-circularity convergence remains open; the
  displacement is sub-cell, so the `phi=0.5` crossing does not move yet).
  The first draft of this gate rescaled `eps` with `h`, violating the
  handoff's same-geometry rule and producing a non-monotone sequence
  (`8.07e-6 / 1.78e-5 / 8.05e-6`); it was redesigned, not re-toleranced;
- snapshot/restore, rank-local NaN refusal, iteration-cap exhaustion, and bad
  `dt` refusals, each leaving the accepted state and histories byte-identical.

`bc.pore_rank_invariance_{2,3,4}` embed an np=1 reference on a rank-zero-only
communicator, restart its two-step state onto the uneven np>1 slabs, and
continue one step. Measured max pointwise differences vs the np=1 reference:
np=2 `phi=1.06e-5 T=9.8e-7 psi=2.51e-5`, np=3 `1.17e-5 / 1.17e-6 / 3.19e-5`,
np=4 `1.17e-5 / 1.71e-6 / 3.33e-5`, with accepted subsolve residuals
`<= 4.7e-12`. This is bounded agreement, not bit identity, as the handoff
prescribes for tolerance-stopped PCG.

Two real defects were caught by these gates and fixed in the same pass: an
in-place `MPI_Allreduce` send/receive alias in the solver's extrema reduction
(UB that produced a negative preconditioner scale), and the potential mass
field being `C` instead of `C/dt` in `apply_fv` (the solve was internally
consistent but solved the wrong system; the dense oracle caught it). The
step commit was also moved after all three subsolves, so a failed heat or
potential solve no longer promotes the trial `phi`.

### Step-7 first slice: output and checkpoint (2026-11-16)

- `output_grid(const core::BoundaryGrid&)` builds the cell-centred
  `OutputGrid`: `Origin = (x0 + hx/2, y0 + hy/2)`, `Spacing = (hx, hy)`,
  row layout `local_x0 = 0`, `local_y0 = grid.local_y0()`. `OutputSeries`
  therefore writes the new path's frames without a fake periodic `Solver`;
  the existing one-axis `.pvti` shared-layer halo is exactly the row layout.
- `io/BoundaryPoreIO.{h,cxx}` adds `save/load_boundary_pore_checkpoint` with
  the distinct identity `pore_migration_mixed_bc_v1` plus a full-precision
  fingerprint of grid origins, step controls and every `PoreMigrationParams`
  field, stored as the checkpoint model attribute. The file carries all seven
  slabs (`phi,T,psi,rho` and the three histories); load is transactional
  through `BoundaryPoreSolver::restore_state`.
- Gates `bc.pore_io` and `bc.pore_io_mpi` (np=2): three frames through the
  REAL VTK reader (`scripts/verify_vti.sh`), byte-exact checkpoint round trip
  of all seven fields and time, same continuation after restart, and refusal
  of an identity mismatch (different `dt`) before mutation. Focused `bc.*`
  **17/17**, Doxygen warning-clean.

- `boundary_pore_run` (src/cli/boundary_pore_run.cxx) is the new path's own
  command: flags for grid/geometry/SI loading (`--temp`, `--gradt`, midpoint-
  referenced ends), steps/dt, snapshots, checkpoint/restart and solver controls;
  it builds the test5 half-pore on the reflecting right wall, the midpoint-
  referenced linear `T`, `psi = psi_eq(T)`, writes `phi/T/psi/rho` frames, and
  prints per-step residuals, latent heat, heat balance and potential budget.
  Gates `bc.pore_cli`, `bc.pore_cli_verify`, `bc.pore_cli_restart`,
  `bc.pore_cli_mpi`, `bc.pore_cli_mpi_verify` all green; focused `bc.*`
  **22/22**, Doxygen warning-clean. The CLI also writes `diagnostics.csv`
  (time, diffuse pore centroid/displacement, thresholded area, residuals,
  latent heat, heat balance, potential budget) via global reductions only.

Not in this slice: Python bindings for the new path, diagnostics arrays inside
frames, and performance measurement.

### First CLI smoke scan (2026-11-16; NOT physical validation)

`boundary_pore_run` on the small SI box `2e-5 x 4e-5 m`, half-pore
`R=1e-5 m` on the right wall, `temp=2000 K`, `gradt=1e5 K/m` (ends
`2002/1998 K`), `dt=1e-10 s`, final time `1e-8 s`, snapshots off, output under
`/tmp/opencode/bc_scan` only:

| run | grid | np | steps | wall [s] | RSS [kB] | displacement_y [m] | pore_area [m^2] |
|---|---:|---:|---:|---:|---:|---:|---:|
| dt=1e-10 | 40x80 | 1 | 100 | 9.40 | 20992 | -4.10401e-9 | 1.3975e-10 |
| dt=5e-11 (same t) | 40x80 | 1 | 200 | 14.34 | 22016 | -4.10748e-9 | 1.3975e-10 |
| grid refinement | 80x160 | 1 | 100 | 76.97 | 25040 | -4.22666e-9 | 1.40313e-10 |
| same as first | 40x80 | 2 | 100 | 5.75 | 22016 | -4.10401e-9 | 1.3975e-10 |
| same as first | 40x80 | 4 | 100 | 4.21 | 21504 | -3.71584e-9 | 1.3975e-10 |

Reading: the pore centroid moves toward the hot bottom (negative y) at every
setting; dt-halving changes the displacement by `3.5e-12 m` (0.08%), spatial
refinement by `1.2e-10 m` (3%). np=4 differs from np=1/2 by `3.9e-10 m`, i.e.
~1.2e-5 relative to the centroid, consistent with tolerance-stopped PCG
reduction order on a small displacement; area and residuals are stable. Heat
balance stays at `1e-11..1e-10 W/m`, potential budget at `1e-18`. These are
machinery smoke numbers on a tiny box; they are NOT a test5 displacement,
rate or shape validation, and the external reference diagnostics are still
not re-established.

### test5-scale smoke / cost scan (2026-11-16; NOT validation)

`boundary_pore_run` on the frozen-geometry scale `Lx=50e-6, Ly=300e-6`,
`R=25e-6`, centre at the right wall, `temp=2000 K`, `gradt=1e5 K/m` (ends
`2015/1985 K`), uniform `100x600` (`eps/dx = eps/dy = 2`), outputs only under
`/tmp/opencode/bc_scale`:

| run | np | steps | dt | final t | wall [s] | RSS [kB] | disp_y [m] |
|---|---:|---:|---:|---:|---:|---:|---:|
| s100 | 8 | 100 | 1e-10 | 1e-8 | 41.94 | 25600 | -1.39288e-8 |
| s100 | 16 | 100 | 1e-10 | 1e-8 | 25.73 | 25600 | -1.31443e-8 |
| s100 | 32 | 100 | 1e-10 | 1e-8 | 28.25 | 29696 | -1.09938e-8 |
| s100 | 64 (`--use-hwthread-cpus`) | 100 | 1e-10 | 1e-8 | 667.84 | 24576 | -1.02682e-8 |
| dt probe | 16 | 3 | 1e-9, `--max-iter 50000 --rtol 1e-10` | 3e-9 | 2.69 | 25088 | -1.45e-9 oscillatory per step |

Readings: at `dt=1e-10` the pore moves toward the hot bottom (negative y) at
every np; thresholded area (`9.825e-10 m^2`), heat balance (`~1e-10 W/m`) and
potential budget (`~1e-18`) are stable across np, but the tiny displacement is
NOT rank-invariant (np=8 vs np=64 differ by ~26%), consistent with
tolerance-stopped PCG reduction order amplified in a sub-1e-4-relative
observable. At the reference `dt=1e-9` the default `max_iter=2000` exhausts
PCG; with `--max-iter 50000 --rtol 1e-10` three steps run, but the per-step
displacement is oscillatory (`-4.5e-12, -6.1e-9, -1.4e-9 m`), so `dt=1e-9` is
not yet a trusted v1 setting at this resolution. Cost extrapolation: ~28 s per
100 steps at np=32 on 100x600, so the frozen 500,000-step candidate at
`dt=1e-9` would be order 40 h at this uniform resolution even before the
`dt=1e-9` convergence question — AMR (out of scope) or a justified
coarser/larger-dt study is required before any full test5 run. No reference
comparison is claimed.

### Opt-in phase stabilization and `dt=1e-9` probe (2026-11-16)

`BoundaryPoreStepParams::stabilization` (default 0, byte-identical v1) adds the
diagonal `S(phi_new-phi_old)` to the phase solve, with the analytic damped
uniform limit `phi_new = phi_old + dt*source/(1+S dt)` pinned by
`bc.pore_driver`. It is a labelled numerical knob, NOT the reference's
`PhaseChangeStabilizationNLFormIntegrator`, and it is not claimed to make the
run discrete-equivalent to non-stabilized test5. At 100x600 np=16/32, `dt=1e-9`
without stabilization blows up at step 6 (latent `-7.1`, then NaN); with
`--stabilization 1e10 --max-iter 5000`, 100 steps to `t=1e-7` are stable
(wall 56.6 s at np=32, disp_y monotonically `-1.37e-8 m`, area
`9.8325e-10 m^2`, heat balance `~1e-10 W/m`). The displacement still depends
on `S` (`S=1e9/1e10/1e11` give `-2.01e-8 / -3.60e-9 / -5.49e-10 m` at
`t=1e-8`), as any stabilization must; so `S` is recorded, never tuned to match
a reference. Cost at `dt=1e-9` remains ~79 h for the frozen 500k steps on this
uniform grid: full test5 still needs AMR or a justified coarser study.

### Final verification (2026-11-16)

- Default build: successful, zero compiler warnings.
- Serial phase (`ctest -j4 -LE mpi`): **161/162**, 518.80 s. The sole failure
  is the previously reproduced `t.monotone_schedule` archive mismatch:
  computed FNV `0x5fbafb5e32fcb6ca`, reference `0x4170ce4ef95557a7`. The
  computed checksum is unchanged from the pre-step-4 tree; no reference was
  modified. Doxygen's suite check passed.
- MPI phase (`ctest -L mpi`, sequential launches): **91/91**, 1021.99 s,
  including all eight new step-4 entries.
- Fresh **Python-OFF, shared-library** build at
  `/tmp/opencode/build-bc-shared-20261116`: core plus the boundary and frozen
  ABI test targets built successfully, zero compiler warnings. Focused checks
  `^bc\.|^t\.abi`: **13/13**, 4.40 s. This covers the ten boundary checks,
  `t.abi`, `t.abi_v2` and `t.abi_guard_pairing`; it is **not** a full-suite run
  of the shared-library configuration.

The default run logs are `/tmp/opencode/bc_serial_suite.log` and
`/tmp/opencode/bc_mpi_suite.log`; shared configure/build/test logs are
`/tmp/opencode/bc_shared_{configure,build,tests}.log`. These temporary logs
are session evidence, not a durable archive.

### Post-theta full default-tree regression (2026-11-16)

The final serial phase passed **166/167** in 515.84 s. The existing
`t.monotone_schedule` archive mismatch remains unchanged:
`0x5fbafb5e32fcb6ca` computed versus `0x4170ce4ef95557a7` frozen.
`run-ctest` consequently returned 2 before launching its MPI phase.
The separately launched MPI phase passed **99/99** in 1091.78 s.
Together these cover **265/266** tests, not a green full-suite target.
Doxygen and `git diff --check` passed. No frozen reference was changed.
The MONO-1 disposition below supersedes this result.

Durable logs, source snapshot/hashes, dirty diff and toolchain records are in
[`evidence/pore_sloth_alignment/baseline/MANIFEST.md`](
evidence/pore_sloth_alignment/baseline/MANIFEST.md). The capture was post-test,
not a pre-run freeze. W00 remains open; no new MGIS/shared-library result is
claimed. W01 is paused by user instruction: no SLOTH builds or runs.

### MONO-1 resolved as a same-toolchain contract (2026-11-16)

The `t.monotone_schedule` failure was investigated and is **not** a physics
regression. A verbatim standalone copy of the IC generator reproduces the
suite's hash exactly under the project flags, and moves only with FMA
contraction:

| Compilation | IC FNV-1a |
|---|---|
| no FMA (`-O0/-O2/-O3`, or `-ffp-contract=off`) | `0x0ece1489f4c990ca` |
| `-march=skylake-avx512` (the Kokkos target's flags) | `0x3d81f6d7d83b7500` |
| frozen reference | `0xde6827f8c9cb2e93` |

The mean (`0.68788254757342127`) and second-phase fraction
(`0.91265869140625`) are identical to 17 digits in every build, and the printed
Lyapunov sequence `15.2109514714 -> 11.1669572011` matches the reference's
recorded sequence. `git diff 5f8bd64 HEAD -- tests/test_monotone_schedule.cxx`
shows only comments and the explicit `FftKind::C2C` pin, which preserves the
pre-flip default. The reference hash matches no build available here (GCC
11.4.0, glibc 2.35); it was recorded on the reference toolchain.

The test now always checks the portable invariants (regenerable IC, per-advance
monotone Lyapunov, non-positive total drop, second-pass byte identity) and
prints the hashes with compiler/FMA/glibc as `RECORDED`. The frozen bytes are
enforced only under `ALOUETTE_MONOTONE_STRICT=1`, which still reports both
`MISMATCH` on this machine (the negative control). No reference value was
regenerated. The cross-repository `t.monotone_micro` memcmp is valid only when
both sides share the toolchain; the freeze record must state it.

### W03 first slice: test6 prescribed-state terms (2026-11-16)

The user selected **test6** as the reference. The source/algebra audit is
`DESIGN_PORE_TEST6_DISCRETE_MATCH.md`: joint `(phi,psi)` Newton, accepted-phi
capacity, previous-heat temperature history, and all four block-Jacobian
terms. `evidence/pore_sloth_alignment/test6_verify/` pins 21 source files and
10 symbolic checks.

The original W03 first slice was `pore_migration.test6_terms`
(`tests/test_pore_test6_terms.cxx`). It transcribes the test6 pointwise
coefficients independently and compares them with `PoreMigration`'s
callables, then checks the four **local** Jacobian terms by central
differences with each term isolated by its own rate. It passed **15/15**
checks, but its claimed coefficient error `2.1e-16` and local-Jacobian error
`4.9e-10` used a unit denominator floor, not a true relative metric.
These accuracy claims are superseded by the review below.
Negative controls: trial capacity adds a nonzero `J10` term
(`-5.47e3` vs `3.79e1`); trial and lagged theta differ (`2.270469e-1` vs
`2.269739e-1`). Evidence:
`evidence/pore_sloth_alignment/w03_terms/`.

This is a pointwise probe, not an FE/FV residual comparison, a monolithic
solver, or a reference execution. The selected fixture is
`test6-uniform-defaults-v1`: test6 source-default density and computed
mobility, test6 geometry and thermal inputs, AMR explicitly off. It is an
assembly-verification fixture, not a validated production case. No SLOTH
build or run was performed.

**W03 verification review:** the corrected test uses genuinely relative SI
comparisons, compares raw-reference rho only inside `[0,1]` and exposes the
out-of-range clamp difference. It now differentiates the complete local
phase-history term (including `L/dt`), exports individual states and values,
and rejects delayed output errors. Current maxima: `3.2e-15` coefficient
relative error, `7.5e-7` local derivative relative error. There are 17 checks;
the focused 5-test regression selection passed. It still does not test a
production monolithic assembly or executed temperature-history schedule.
Detailed findings and superseded evidence:
`evidence/pore_sloth_alignment/w03_terms/REVIEW.md`. The archived 267/267
full-suite result predates these test-only corrections.

### W03 spatial probe/export completion (2026-11-16)

`pore_migration.test6_step` implements the frozen
`DESIGN_W03_TEST6_PROBE.md` protocol: 10 x 20 prescribed-endpoint cases,
independent symbolic/face-once FV oracle, all four directional Jacobian
blocks, actual production steady-heat solve and raw/model rho exports.
All four cases pass: largest joint-term discrepancy `2.955e-14`, largest
per-term directional discrepancy `2.063e-5` against predeclared `2e-4`.
All 26 omission/history/coefficient/import negative controls are refused.
Evidence and reproduction:
`evidence/pore_sloth_alignment/w03_step/README.md`.

The final default build and one `run-ctest` invocation passed **268/268**
(169/169 serial, 225.31 s; 99/99 MPI, 990.10 s), including the reviewed
pointwise probe and spatial extension. No build warnings/errors;
Doxygen and whitespace checks passed. Logs are archived with SHA-256
identities in the W03 evidence README. MGIS was not rerun.

This completes **alouette-only W03 tooling**, not full cross-code
acceptance. Joint endpoints are prescribed, not solved. Test6 reference FE
assembly/execution, the W04 production monolithic solver and physical
agreement remain unestablished; SLOTH builds/runs remain prohibited.

### W04 joint test6 solver (2026-11-16)

`BoundaryPoreScheme::JointTest6` is implemented as an opt-in production path;
`LaggedV1` remains the default and its arithmetic is unchanged. The joint
`(phi,psi)` increment residual uses accepted-phi capacity, trial
mobility/history/theta, and the previous heat increment; a damped Newton with
right-preconditioned flexible GMRES solves it, followed by the actual steady
heat solve and raw-mixture rho. All four Jacobian blocks, differentiated
harmonic faces and Dirichlet RHS terms are included. Checkpoints carry a
joint-only fingerprint suffix; cross-scheme restart is refused.

Executed: `bc.joint_test6`, `bc.joint_test6_mpi_{2,3,4}` and
`bc.joint_test6_si_oracle` pass; the focused `bc.*` suite is **28/28**.
Production residual/Jacobian match the W03 independent oracle; the endpoint
matches an independent dense Newton at `1e-8`; heat matches dense heat at
`1e-10`; raw rho at `1e-12`; forced failures are transactional; same-rank
restart is bit-identical. At fixed `1e-7 s` on 200×400 the phase-field
differences are `3.686e-5` (`dt=1e-8` vs `5e-9`) and `1.840e-5`
(`5e-9` vs `2.5e-9`), ratio 2.00. At `dt=2.5e-9`, 24×2 versus 8×1 fields
agree to `phi 4.985e-14`, `T 2.274e-13`, `psi 2.274e-13`, `rho 2.600e-19`;
median step wall 0.079352 s versus 0.172092 s (2.17×). Evidence:
`evidence/pore_sloth_alignment/w04_joint/`.

The full default suite passed **273/273** (171/171 serial in 238.11 s,
102/102 MPI in 987.80 s); the build is warning/error-free, Doxygen and
whitespace checks pass. The MGIS tree was not re-run. The long moving-pore
demonstration is separate and exploratory; it is not a reference comparison
or physical validation.

The long demonstration completed: 200×400, `dt=2.5e-9`, 20,000 steps to
`5e-5 s` on 24×2, with Newton 3 / FGMRES 15 throughout. The reflected
`phi=0.5` contour moved `14.15 µm` downward; area changed `-0.156%`,
circularity `-1.52e-3`, width/height `-2.32e-2` (height `50.48 µm` vs width
`49.31 µm`). The final checkpoint restarted serially and on 24 ranks with
`phi` agreement `2.887e-15` and bit-identical histories. Record and movie:
`evidence/pore_sloth_alignment/joint_demo_2026-11-16/`. This is exploratory,
not a converged shape or physical validation.

A second, longer-in-y demonstration used a 50×200 µm box with the pore
centered at `y=100 µm`, `dt=5e-9`, 20,000 steps to `1e-4 s`, 24×2. It moved
`31.79 µm` downward (1.27 radii); width/height went `1.000 -> 0.905`
(height `52.57 µm` vs width `47.57 µm`), circularity `0.99999 -> 0.99294`,
area `-0.413%`. The final checkpoint restarted serially and on 24 ranks with
`phi` agreement `8.549e-15` and bit-identical histories. Record and movie:
`evidence/pore_sloth_alignment/joint_demo_200um_2026-11-16/`. The 50×300 µm
geometry was refused by the steady-heat PCG at the verified `1e-12`
tolerance (roundoff stagnation at `1e-6` against an `8.04e-7` stop), so it
was not run.


The full default-tree suite then passed **266/266 in one `run-ctest`
invocation**: 167/167 serial in 233.77 s and 99/99 MPI in 998.42 s. The serial
phase now uses the detected physical cores (`ALOUETTE_CTEST_JOBS=32` on this
32-core/64-thread host, replacing the hard-coded `-j4`); the MPI phase stays
sequential by default (`ALOUETTE_CTEST_MPI_JOBS=1`) to protect
`m2.strong_scale`. Log:
`evidence/pore_sloth_alignment/baseline/w00-green-j32-20261116.log`.

## Review correction: inter-rank FV bonds and accepted-state guards

Source review of `4bfb7f9` plus the existing potential-primary working changes
found that `BoundaryPoreSolver::apply_fv` tested `j > 0` and
`j < local_ny-1` after exchanging halos. Consequently, **neither halo was used**
at a slab edge: the phase and potential solves inserted insulating interfaces
at every MPI partition. Their own small residuals certified the wrong
operator. The steady heat solver has its own correct halo stencil.

The fix tests global row indices instead. Before the fix, tightening the
existing rank gates from `1e-3` to `1e-8` reproduced failures at np=2/3/4
(phase differences `1.06e-5..1.17e-5`, potential `2.51e-5..3.33e-5`).
After the stencil fix, all **22/22 `bc.*` checks passed**, with phase
differences `1.11e-16`, temperature differences zero and potential differences
`2.99e-12..5.22e-11` on that same restart fixture. The independent full-domain
residual gate is also tightened from `1e-2` to `2e-8`; it now tests the
equations rather than tolerating the slab-boundary defect.

Additional review fixes:

- Reconstructed concentration is staged and checked before initialization,
  restore or step commit. Finite positive inputs alone do not guarantee
  finite constitutive outputs. Trial temperature must be positive and finite
  before the potential laws are evaluated; failed trials preserve accepted
  fields, histories and time.
- Constructor refusals are coordinated and step controls must agree across
  ranks, preventing different stopping decisions from deadlocking a solve.
  Restore also checks that every rank supplies the same accepted time.
- Phase/potential PCG checks finite RHS/norms and recomputes the true residual
  before acceptance, restarting the recurrence if necessary.
- Checkpoint identity gains `|fv=2`: pre-fix checkpoints cannot silently
  claim exact continuation under the corrected operator.
- CLI CSV uses 17-digit precision and coordinates file-write failures.
  Six-digit centroids were inadequate for reconstructing tiny displacements.
- The small CLI default now uses `center_y_frac=0.5`: the previous `5/6`
  centre with `R=10 um, Ly=40 um` cut the pore with the top Dirichlet reservoir.
  The CLI refuses circles intersecting the other walls/reservoirs. The larger
  test5 candidate must explicitly use `--center-y-frac 0.8333333333333333`;
  its `R=25 um, Ly=300 um` geometry fits. Old small-box smoke geometry was
  therefore also not an isolated half-pore.
- The spatial test's threshold-area/axis-aligned-perimeter diagnostic is
  explicitly a **grid-edge proxy**, not contour circularity. A consistent
  piecewise-linear contour study, including half-pore reflection, remains open.

The np-dependent migration/cost scans above must be rerun before interpreting
their trajectories or extrapolating corrected-solver costs. Serial scans are
not invalidated by this missing inter-rank bond, but neither serial stability
nor the opt-in scalar stabilization establishes test5 equivalence. No physical
reference trajectory or migration rate is validated by this repair.

### Review return implemented: trial-`psi` theta (2026-11-16)

`BoundaryPoreStepParams::potential_theta` now selects the evaluation state of
the potential equation's thermal-history coefficient:

- `Lagged` (default) is the previous `theta(phi, psi^n, T)` arithmetic,
  byte-identical to v1.
- `Trial` is the reference-faithful state: SLOTH declares `StaggeredThetaPsi`
  `Scheme::Implicit` in `psi` and assembles the matching Jacobian entry.
  Because `theta = alpha + beta psi` is AFFINE (`beta = p/a_s`), this stays
  ONE LINEAR solve: the diagonal gains `beta (T_new - T_old)/dt` and the
  right-hand side keeps only `alpha (T_new - T_old)/dt`.

The CLI exposes `--potential-theta lagged|trial`; the checkpoint fingerprint
records the choice, so a lagged checkpoint cannot be restarted as a trial run.
`PoreMigration::dtheta_dpsi(phi, T)` is the single source of that derivative.

**SPD is a theorem, not a hope.** With `w = (p/k)/(p/k + 1-p) in [0,1]`,
`beta/C = w/T`, so `C + beta (T_new - T) = C[(1-w) + w T_new/T] > 0` whenever
both temperatures are positive. The solver's non-positive-mass guard is
therefore defensive and cannot fire on a physical state; the earlier note's
"strong cooling can violate it" was wrong.

Checks added to `bc.pore_driver` (all green):

- `theta_ref` is affine in `psi` and `dtheta_dpsi` is its derivative
  (relative errors `1.3e-23` and `5.3e-20`).
- The trial-theta mass is positive over `phi in [0,1]` and
  `T, T_new in [1, 4000] K` (`spd_min = 2.50e-11`).
- A prescribed 100 K step separates the two schemes by `4.88e-2` of the
  potential increment, and the trial linear solve satisfies the FULL
  nonlinear residual to `7.1e-15` relative.
- The coupled trial run matches its independent dense system
  (`1.67e-8` absolute on `|psi| ~ 3e2`, i.e. `5e-11` relative), and the
  lagged run still matches its own.

**Not implemented by this return:** the reference's nonlinear phase solve
(the barrier and SolidGas force at trial `phi`) remains the separate W04 work
order, and the reference's unclamped final concentration weight (F5) remains a
characterized difference pending a scope decision. No fixture was frozen.

Review verification: default full build successful, no compiler warnings;
**33/33 focused checks passed** (40.80 s), selecting all 23 `bc.*` entries
plus `pore_migration.potential_*`, `constitutive`, `kernel_vs_callable`,
`psi_diffusion`, `thermal_smoke`, `transform` and `morphology_example`.
This includes np=2/3/4 restart comparisons, constitutive transactional
refusals, legacy-checkpoint refusal, real VTK reads and the new
`bc.pore_cli_diagnostics` check (precision, clipped geometry and rank-zero
CSV-open failure). Doxygen is warning-clean; `git diff --check` passes.
The broader pore run was stopped during its long checks; this is **not**
a full-suite, MGIS-tree, shared-library or long SI trajectory result.
Session logs are `/tmp/opencode/pore-review-final-{build,tests,docs}.log`
(temporary, not a durable evidence archive).

## §3.3 audit findings against `026b99b` + SLOTH `46e7b11`

- **Mobility is not divided by temperature in the matched source.** At
  `46e7b11`, `AllenCahnNLFormIntegrator::get_mob_at_ip` returns
  `eval_coefficient(mobility[blk], values, aux_values, blk)`; a scalar
  `Mobility` coefficient ignores the auxiliary temperature. `TimeNLFormIntegrator`
  uses default `A = B = 1` unless explicit-time coefficients are supplied. So
  `-mob 250` is used as `250`, not `250/T`. The earlier “`250 / 2000 K`”
  normalization is **not present in this pairing**; do not quote it as a proven
  factor-2000 difference. Alouette's `mobility = 0.125` numerically equals the
  test5 **default** mobility formula
  `D_v/(1.5 eps² a_v(T) rho_s rho_s_tilde)` at 2000 K (`0.12446586378694859`),
  not the script's explicit `-mob 250`.
- **Schedule is strictly one-pass staggered, with per-problem immediate
  history promotion.** `Coupling::execute` runs each problem then calls
  `problem.update()` before the next problem (`Coupling.tpp:284–298` at
  `46e7b11`). Auxiliary fields handed to an operator are
  `get_second_to_last()` (`OperatorBase.tpp:81`), while `Variable::update`
  first shifts the history (`Variable.tpp:942–952`, `1151–1158`). Thus the
  effective references are lagged accepted states, and a coupled alouette step
  must write that schedule down explicitly rather than “current trial
  everywhere”.
- **Latent source has no `p'` in the heat equation:** the coefficient is
  `-H_EVAP * rhos_tilde * xi` and the integrator multiplies it by
  `(phi_aux - phi_aux_old)/physical_dt` (`a2d4ab7`; Euler makes physical and
  stage dt equal). The potential equation's latent coefficient does carry
  `p' = 30 phi²(1-phi)²` through `StaggeredLatentConcentration(xi rhos_tilde)`.
- **Physical vs stage dt:** `get_physical_time_step()` falls back to the stage
  step; for Euler implicit they coincide. Any future BDF2/SDIRK port must keep
  them separate.

Two dormant defects were caught before promotion: the draft transform skipped
the forward y pass, and the pre-existing unused MPI halo indexed an interior
row as the receive destination instead of the upper ghost row. The exchange
now sends the first interior row downward, receives above into row `local_ny+1`,
sends the last interior row upward, and receives below into row zero. Both
coefficient and iterate buffers follow this rule. The dense operator comparison
is the regression guard; mutually inverse transposes alone cannot catch the
first defect.

## What changed in PoroMigration

### 1. Test5 is now a stabilized staggered option

At `tests/ThermalCoupling/2D_amr/test5/main.cpp:297–320`, the order is still
phase → steady heat → potential (and an algebraic concentration update), but
`-semi_imp` adds `PhaseChangeStabilizationNLFormIntegrator`. The default
`semi_implicit` is false (`src/TestParameters/TestParameters.hpp`).

The stabilization evaluates a slope
`K = S L / (C + dt_stage M_psi / prediction_length²)` when the prediction
length is positive, and `K = S L / C` otherwise. Here the supplied prefactors
make `S = rho_s T`, `L = xi rho_s_tilde p'`, and `C = T chi`.
Its residual contribution is `M_phi h'(phi) K (phi-phi_old)`; it is not the
periodic solver's scalar stabilization `S`. See
`src/Integrators/PhaseChangeStabilizationNLFormIntegrator.tpp:109–138`.
The default negative `pred_length` option selects the interface thickness;
zero disables the diffusion-length contribution. Matching this option would
require a distinct, explicit design amendment and verification, not changing
the old periodic stabilization parameter.

### 2. Generated coefficients replace several runtime coefficient choices

Test5's `coefficients.json` supplies the potential capacity, mobility, thermal
history and phase-history coefficients. In particular:

- `StaggeredSusceptibility` supplies **`C = T chi`**, not chi alone.
- `StaggeredPotentialMobility` has runtime prefactor `xi D_v` and the fifth-order
  phase interpolation; it has no psi dependence in this declaration.
- `StaggeredLatentConcentration` is `p' = 30 phi²(1-phi)²`, with runtime
  prefactor `xi rho_s_tilde`.
- The curvature ratio in the generated capacity/history declarations is fixed
  at **`k=1e4` in JSON**, rather than universally governed by runtime `p.k`.
  A comparison must match the declaration, not assume every legacy CLI flag
  still controls this test.

The source no longer constructs the test5 coefficients using the old
`mu_dep_*` flags and runtime `q_order` arguments. This is not permission to
change alouette's existing paths: a new reference fixture must explicitly name
which declaration/options it matches.

### 3. The loading reference moved from the pore centre to the box midpoint

New test5 lines 69–70 and 152 use

```text
T_hot  = temp + gradt Ly/2
T_cold = temp - gradt Ly/2
T_IC(y) = temp - gradt (y-Ly/2)
```

The old source used `center_y` instead of `Ly/2`. For the **old proposed**
50×300 µm fixture with centre_y=250 µm, temp=2000 K and gradt=1e5 K/m:
the old endpoints were 2025/1995 K, whereas the new code gives **2015/1985 K**
and initial pore-centre temperature **1990 K**. This is a 10 K physical offset,
not a discretization difference. Neither input convention is silently selected
for alouette. The erroneous fourth thermal face name `right` is also corrected
to `left` in the new source.

The current cluster scripts are not authoritative test5 commands: the inspected
Pleiades script launches **test2**. No actual test5 command/diagnostics has been
recovered from the current checkout. The historical fixture stays proposed.

### 4. Physical versus stage time is now explicit

Commit `a2d4ab7` changes auxiliary phase and temperature derivatives to use
`get_physical_time_step()`, while implicit-stage diffusion in the stabilization
uses the stage step. For Euler implicit these coincide; the distinction matters
for SDIRK/BDF2. Alouette's planned backward-Euler accepted-history path is still
appropriate, but its history checks must distinguish a whole-step auxiliary
increment from a stage derivative before any higher-order scheme is added.

### 5. The branch contains stronger coupling alternatives

- **test6:** phi and psi are solved in one Newton problem, with a coupled
  Jacobian, GMRES and BoomerAMG; steady heat is still a separate subsequent
  problem. Thus this is **not** a monolithic phi/T/psi solve.
- **test7:** the axisymmetric counterpart. The present alouette extension is
  Cartesian 2D only; axisymmetry is outside its current scope.
- **test8:** explicit staggered Euler for phase and potential, lumped potential
  capacity, with the same steady heat problem. It is a useful future independent
  explicit-stability comparison, not proof that the current alouette timestep
  or scheme is equivalent.
- The branch adds `tests/Unit/MonolithicJacobian`. Its existence is a source
  fact, not a claim that we built or ran it.

## Next decision and remaining gates

The delivered heat solver matches the **class of boundary-value problem**
required by all these cases, not their complete coupled evolution. The next
target should be frozen as either unstabilized test5, stabilized test5 with an
explicit prediction-length choice, or monolithic test6. Do not blur those
schedules into one claimed reproduction.

Before step 5, complete handoff §3.3 against the chosen reference and an exact
installed SLOTH pairing: derive the cell-local residual with units, compare a
nonzero uniform phase increment in both barrier- and potential-driven states,
and trace auxiliary old-state promotion. The inspected SLOTH Allen–Cahn
integrator returns the supplied mobility directly; the inspected time integrator
uses default unit coefficients and does not visibly apply the old asserted
`1/T` mobility normalization. This is evidence requiring the one-step audit,
**not** a validated instruction to change mobility or a proven factor-2000
physical speed difference.

No numerical reference trajectory, migration-rate ratio, convergence order,
speedup, GPU support or large-rank result is established by this comparison.
