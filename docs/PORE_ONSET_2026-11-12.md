# SI pore instability: onset investigation (2026-11-12)

This is the investigation and integration record. The model contract remains
`DESIGN_PORE_MIGRATION.md`. The initial investigation did not change production
code; the final section records promotion of the tested formulation into
`PoreMigration`. No timestepper or FFT implementation is changed.

## Reproduction

Source baseline: `9c93f74e3a917d59d33b286c631bc1ba64c58787`.
The existing Python extension was used without rebuilding it; its SHA256 is
`27172133d5955e09f58e559622b2410b9021be7adff408d7dba6fc513213d67a`.
The reported command uses example 17, a circle of radius `3e-6 m`, a
`1.5e-5 × 3e-5 m` box, `192 × 288` cells, `eps = 1e-6 m`,
`dt = 1e-12 s`, one substep, 200000 requested steps, and 12 MPI ranks with
four OpenMP threads each. Temperature is frozen **in time**, but varies
spatially over approximately `[1999.523, 2000.477] K`.

The original driver reproduces the coordinated pointwise-kernel refusal
between steps 5000 and 6000 with the output cadence reduced to 1000 and a
separate output directory. The user's existing files were not overwritten.
The no-frame probe then reproduces it with one OpenMP thread per rank.
Therefore neither frequent snapshot writing nor four threads is necessary
for this failure.

The diagnostic runner is `scripts/diagnose_pore_onset.py`; example 17's
README documents its controls. It gathers the actual solver fields and the
actual C++ model's `psi`, rather than integrating a Python mirror. The
soft centroid and threshold centroid are recorded as diagnostics, not
accepted as migration measurements. A cap is a censored observation, not a
stability proof. The last saved sample is not necessarily the last finite
step.

## Measured temporal comparison

The first no-frame probes used an experimental script in
`/tmp/opencode/pore_onset_probe.py`, with the same initial fields, model and
solver. They sampled every `1e-10 s`. Their raw CSVs and status files are in
`/tmp/opencode/pore_probe_dt1/` and `/tmp/opencode/pore_probe_dt_half/`.
The six runs' configuration files, CSVs and available terminal status files
are archived under `evidence/pore_onset_2026-11-12/`. The temporary paths
below identify the original working outputs; rolling binary snapshots remain
there and are not included in the archive.

| step size [s] | attempted-step index at refusal | solver clock at refusal [s] |
|---|---:|---:|
| `1e-12` | 5366 | `5.366e-9` |
| `5e-13` | 11533 | `5.7665e-9` |

The refusal time moves by about 7.5%, not by a factor of two. This is **not**
an exactly timestep-independent failure, nor does one halving establish a
converged blow-up time. It does refute the suggestion that halving this step
alone makes the requested `2e-7 s` window reachable.

Comparison at the **same physical times**:

| time [s] | max `abs(psi - psi_eq(T))`, dt=`1e-12` | same, dt=`5e-13` |
|---|---:|---:|
| `1e-9` | 130.217 | 132.435 |
| `3e-9` | 352.062 | 315.818 |
| `5e-9` | 3064.358 | 2415.694 |

Potential units are `J/(mol K)`. At `5e-9 s` the baseline phase range is
only `[-0.0002765, 1.0010201]`. Inspecting phase extrema alone therefore
misses a large potential excursion. The baseline snapshot's largest
absolute potential at this time is on the solid-side interface tail
(`phi ≈ 0.999495`), where susceptibility is small. The inversion
`psi - psi_eq = (rho - rho_eq)/(T chi)` amplifies concentration errors there.
This locates an important symptom; it does not establish the causal term.

## Initial projection discrepancy

`StabilizedSemiImplicit::compute_nhat` applies the mandatory 2/3 truncation
to **each input field separately** before the model sees it. The unfiltered
initial state satisfies `rho = rho_eq(phi,T)` exactly. In general,

```text
P rho_eq(phi,T) != rho_eq(P phi, P T).
```

An independent numpy reconstruction of the filter and the model's
constitutive inversion from frame zero gives:

| refinement of both axes | maximum stage-zero potential departure [J/(mol K)] |
|---|---:|
| 1 (`192 × 288`) | `6.06033` |
| 2 (`384 × 576`) | `1.07382e-5` |
| 3 (`576 × 864`) | `5.62644e-6` |
| 4 (`768 × 1152`) | `3.23431e-6` |

On the original grid the concentration discrepancy is `9.5062e-11 mol/m^3`
and the largest potential discrepancy occurs at approximately `phi = 0.993839`.
This computation uses the source's clamped quintic interpolation and
`T chi = rho_v_eq/R * (1-p+p/curvature_ratio)`. It is a spatial consistency
diagnostic, **not yet a kernel-level regression test or proof that this
discrepancy causes the eventual refusal**. In particular, the finer initial
projection alone does not establish a stable refined trajectory.

## Next discriminating checks

1. Freeze phase evolution while retaining concentration transport. **Executed:**
   `scripts/diagnose_pore_onset.py --frozen-phi` reached the `1e-8 s` cap
   (10000 steps, 12 ranks, one thread each) without refusal. The phase extrema
   remained at their initial values to roundoff. The maximum potential
   departure still grew to `154.0699 J/(mol K)` on the solid-side tail at
   the cap. Thus removing phase feedback removes the observed rapid refusal
   within this window, but does not remove the potential excursion or prove
   that transport is accurate. Evidence:
   `/tmp/opencode/pore_probe_frozen_phi/`.
2. Remove the temperature gradient while retaining the curved interface.
   **Executed:** `--uniform-temperature` refused at attempted step 5464,
   with solver clock `5.464e-9 s` (last finite sample at `5.4e-9 s`).
   Thus thermal loading is not necessary for this failure. Curvature,
   phase evolution and the concentration transport remain enabled; this
   control does not separate those three effects. Evidence:
   `/tmp/opencode/pore_probe_uniform_T/`.
3. Refine both axes at the same timestep and final physical time.
   **Partially executed:** the `384 × 576`, `dt = 1e-12 s` probe was
   externally terminated at the 600-second wall-time limit. Its last
   completed sample is at `5e-9 s`; this is a BUDGET-CENSORED run, not a
   model refusal and not survival beyond the original onset. At that common
   time the maximum potential departure is `0.0324493 J/(mol K)` versus
   `3064.358` on the original grid (about 94435 times smaller). The refined
   phase range is `[7.12629e-6, 1.00000000167]`. The large resolution
   sensitivity is established; a complete refined migration trajectory is
   not. Evidence: `/tmp/opencode/pore_probe_refined/` (there is no terminal
   `status.json`, because the external SIGTERM did not execute cleanup).
   **Hybrid repeat completed:** a repeat used eight MPI ranks and four OpenMP threads per
   rank, `--map-by slot:PE=4 --bind-to core`, `OMP_PROC_BIND=spread`,
   `OMP_PLACES=cores`, and a 1200-second execution limit. The live worker
   affinities were checked in `/proc`: ranks occupy disjoint groups of
   four physical cores (including their SMT siblings), with the four
   OpenMP workers distributed over those cores. It reached `1e-8 s`
   (10000 steps) without refusal, with final phase range
   `[7.63770e-6, 1.00000000150]` and maximum potential departure
   `0.0562330 J/(mol K)`. All 51 CSV samples through `5e-9 s` are
   text-identical to the 12-rank, one-thread refined run. This checks those
   sampled quantities, not full-field bitwise equivalence. Evidence:
   `/tmp/opencode/pore_probe_refined_hybrid/`.

   File modification times bracket about 646.0 seconds between configuration
   recording and final status for the hybrid run, versus 591.8 seconds to the
   5000-step sample in the interrupted MPI-only run. The approximate per-step
   throughput ratio is 1.83. This is a single, differently sized observation
   using file timestamps (not a repeated, controlled scaling benchmark).
4. If the coupling remains implicated, compare a coupled new-time treatment
   or a potential-primary formulation against the current density-primary
   spatial operator. An implicit update cannot automatically be assumed to
   cure an inconsistent spatial operator.

Do not clip `phi`, change the constitutive coefficients, remove the mandatory
filter, or silently replace the original initial condition to obtain a
bounded picture. Any candidate fix must preserve the intended equations
and pass temporal, spatial and balance comparisons before a migration claim.

## Outcome and scope

The original mesh fails near `5.4e-9 s`, with or without thermal loading.
Halving the timestep does not cure it. Disabling phase evolution suppresses
the refusal through the tested cap but leaves a large potential excursion.
Doubling both grid dimensions suppresses that excursion by about five orders
of magnitude at the common `5e-9 s` sample and reaches `1e-8 s` without
refusal in the hybrid repeat. These controls strongly implicate spatial error
amplified by the low susceptibility and phase feedback. They do not yet
identify a single defective source line or prove an asymptotically converged
solution.

**No integrator rewrite is justified as the first fix by these results.** A
usable short-window density-primary configuration is now measured (`384 × 576`, eight ranks,
four threads, unchanged physical coefficients and `dt`). The original
requested `2e-7 s` window remains untested on that mesh; so do a production
migration rate, full-field spatial convergence and a well-balanced or
potential-primary reformulation. Initial projection errors and the smaller
susceptibility-driven scales should be addressed explicitly in any such
reformulation, rather than assuming that implicitness alone fixes them.

## Potential-primary experiment (continuation)

The experimental executable `build/tests/pore_potential_probe` is isolated in
`tests/pore_potential_probe.cxx`. It does not change `PoreMigration`, the time
integrator, the FFT, Python bindings, or example 17. Its third field is **psi,
not rho**, including in its experimental checkpoints. It refuses evolving
temperature and an imposed affine gradient. No production selector is added.

For frozen T the reference equation is used directly:

```text
C psi_t + b phi_t = div(M grad psi), C = T chi,
psi_t = div((M/C) grad psi) + M grad(C).grad(psi)/C^2 - (b/C) phi_t.
```

The positive correction sign follows from
`div(M grad psi / C) = div(M grad psi)/C - M grad(C).grad(psi)/C^2`.
The phase equation, b (including xi), C and M retain the original physical
parameters and clamps; the phase rate in the source remains the same lagged
continuum rate. `grad(C) = C_phi grad(phi) + C_T grad(T)` with
`C = rho_v_eq/R (1-p+p/k)`. The reference `A = xi Dv/2` is unchanged, since
`M/C` lies between 0 and xi Dv. The existing per-field 2/3 filtering remains.
Direct potential evolution avoids projecting rho independently and then
dividing its projection error by C, but is **not automatically conservative**:
the discrete derivative/product rules used above are not exact after
projection. Its balance defect and spatial convergence must be measured.

The runner reports accumulated mean
`sum_steps <rho_new-rho_old - (rho_phi_old-b_old)(phi_new-phi_old)>`,
where rho is reconstructed from the current potential for the candidate.
This is an increment-based balance diagnostic, not an exact identity of
either timestepper: it also includes the lagged-rate error, nonlinear
constitutive increment error and spatial projection error. A smaller dt
must reduce temporal contamination; a persistent grid-dependent part cannot
be called temporal error. The diagnostic uses actual increments rather than
silently asserting total rho conservation (which the faithful model lacks).

Reproduction (run from the repository root, in the native environment):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pore_potential_probe -j8
ctest --test-dir build -R 'pore_migration.potential_probe' --output-on-failure
mpirun --map-by slot:PE=4 --bind-to core \
  -x OMP_NUM_THREADS=4 -x OMP_PROC_BIND=spread -x OMP_PLACES=cores \
  -np 8 build/tests/pore_potential_probe potential 192 288 1e-12 200000 1000 NEW_DIR
```

The positional arguments after the kind are nx, ny, dt, steps, sampling
cadence and a **new** directory. `density` selects the unchanged original
model for a matched comparison. Both use the existing solver. A completed
run writes `final.h5` plus `final.bin` (native-endian float64,
`(4, ny, nx)`, phi/T/rho/psi in that order, reconstructed when necessary).
`command.txt` records arguments; `metrics.csv` and `status.txt` record the
trajectory and outcome. The bin format is a local analysis artifact, not a
new public I/O format. No overwritten directories are allowed.

Before adoption: check the actual kernel against the uniform-coefficient
Fourier update and heterogeneous constitutive/flux identities; compare at
common final times under timestep and grid refinement; compare reconstructed
rho and phi against the resolved density-primary path. A finite long run
alone does not meet these requirements. No tolerances will be retroactively
presented as pre-registered validation criteria.

Initial kernel checks passed: the heterogeneous kernel identity has relative
residual `7.23e-9` against a finite-difference derivative reference (tolerance
`1e-7`); the correction and latent terms are both live. The phase source is
compared against the original model's kernel on matching rho, and the
uniform Fourier update agrees with its closed discrete amplification to
`3.96e-15` (tolerance `1e-12`). A NaN planted on rank zero is refused on both
ranks in the two-rank contract run. These are kernel checks, not proof of
spatial accuracy at a sharp interface.

The first experimental 10 ns coarse-grid run completed with potential
departure `0.0201157` and phase range `[7.39719e-6, 1.00000000863]`.
Its accumulated increment-balance diagnostic was `-1.61138e-16 mol/m^3`.
This first runner had an incorrect refusal wrapper (it ignored the string
returned by `collective_failure` and inverted its Boolean). It was corrected,
a rank-local-NaN regression was added, and subsequent comparisons use the
corrected runner. The preliminary 200 ns launch using the old wrapper was
stopped by the investigator; it is not a model refusal or a completed run.
The preliminary finite 10 ns samples are retained as exploratory observations,
not as the acceptance evidence for the corrected implementation.

### Corrected-runner comparisons at 2 ns

All five runs completed using eight MPI ranks, four OpenMP threads per rank,
and explicit core binding. Their scalar evidence and full-field comparison
report are archived in
`evidence/pore_onset_2026-11-12/potential_validation_v2/`. Full-field binary
snapshots and checkpoints remain in `/tmp/opencode/potential_validation_v2/`.
The executable SHA256 is recorded in the comparison report. It links the
rebuilt, unchanged production core (not the earlier prebuilt Python module).

On the original `192 × 288` grid, using `dt`, `dt/2`, `dt/4` with
`dt = 1e-12 s`, full-field L2 difference ratios are:

| quantity | `norm(u_dt-u_half) / norm(u_half-u_quarter)` |
|---|---:|
| phi | 1.93698 |
| reconstructed rho | 1.93806 |
| psi | 1.90122 |

These are consistent with first-order convergence on this early window,
not a long-time convergence result. Frozen T is identical at all three dt.
The accumulated increment-balance defects are `-7.8853e-16`, `-3.9109e-16`
and `-1.9200e-16 mol/m^3`, respectively: approximately halving with dt.
At the same dt on the fine candidate grid the defect is `-7.9411e-16`;
the original density-primary fine run gives `-7.4315e-19`. Thus the
potential-primary update does introduce a measurable balance error, even
though its observed temporal component is small and decreases with dt.
No exact conservation claim is made.

Spatial comparisons use the **same physical sample points** (every second
fine-grid point; no cell-average reinterpretation):

| comparison at 2 ns | max abs phi difference | max abs rho difference [mol/m^3] | max abs psi difference [J/(mol K)] |
|---|---:|---:|---:|
| coarse vs fine candidate | `1.9011e-7` | `7.5190e-13` | `4.9526e-4` |
| fine candidate vs original density-primary | `4.7193e-7` | `2.6962e-12` | `2.6665e-2` |

The phi RMS differences are `4.3429e-9` and `4.4836e-8`; the psi RMS
differences are `3.3141e-5` and `4.0835e-4`. The potential difference between
formulations is still substantial relative to the candidate's maximum
departure (`0.0177928` on the fine grid), so agreement in phi alone is not
proof that the full coupled problem is resolved. A third spatial level and
later common-time comparisons remain open.

### Corrected-runner 200 ns result

The original-grid candidate run
`/tmp/opencode/potential_coarse_200ns_v2/` **completed all 200000 steps** at
`dt = 1e-12 s`, using eight ranks with four threads each. This is the user's
requested physical time (`2e-7 s`) on the original `192 × 288` mesh, without
changing the interface width, physical coefficients, initial pore or filter.
The recording interval was about 1538.5 seconds (25.6 minutes, file timestamp
measurement, not a controlled benchmark). Scalar evidence is archived in
`evidence/pore_onset_2026-11-12/potential_coarse_200ns_v2/`.

- Final phi range: `[1.45366e-5, 1.00000003291]`.
- Final maximum potential departure: `0.0213603 J/(mol K)`; maximum over
  the sampled trajectory: `0.0215209`. Every final field is finite.
- Final increment-balance defect: `4.10266e-16 mol/m^3`; largest absolute
  sampled defect: `1.13324e-15`, versus mean rho about `4.72e-6`.
- Frozen T retains its spatial range `[1999.522535, 2000.477465] K`.
- Soft-centroid shift: `-24.7406 nm` (toward the hot side).
- Independent centreline diagnostic: linear interpolation of the two
  phi=0.5 crossings on x=Lx/2 gives centre shift `-32.3249 nm`, also toward
  the hot side. Its initial crossing midpoint is exactly Ly/2. The gas-area
  proxy falls from `2.89203e-11` to `2.88951e-11 m^2`.

The two displacement functionals differ by about 31% relative to the soft
centroid displacement. They measure different aspects of a deforming diffuse
pore, and both shifts are below a y pixel (`104.17 nm`). This supports a
consistent direction of motion, **not** a rigid translation or validated
migration velocity. No displacement tolerance has been retrofitted to this
observation.

### Refined 200 ns result

The corrected fine-grid candidate repeat
`/tmp/opencode/potential_fine_200ns_v2/` also **completed all 200000 steps**:
`384 × 576`, the SAME dt and final time, eight ranks with four threads each.
The recording interval was about 5841.5 seconds (97.4 minutes). Scalar
evidence and the full-field comparison report are archived in
`evidence/pore_onset_2026-11-12/potential_fine_200ns_v2/`.

| full-field coarse/fine comparison at 200 ns | max abs difference | RMS difference |
|---|---:|---:|
| phi | `5.1620e-7` | `2.6478e-8` |
| reconstructed rho [mol/m^3] | `4.2806e-12` | `1.3563e-13` |
| psi [J/(mol K)] | `7.7118e-4` | `5.4414e-5` |

The comparison samples every second fine point, i.e. the same physical
coordinates. Both final full-field snapshots are finite. The fine-grid
maximum potential departure over sampled times is `0.0214821`; the final
value is `0.0213594`. The final fine-grid increment-balance defect is
`1.80328e-16 mol/m^3` (maximum sampled absolute value `1.13196e-15`).

| diagnostic displacement over 200 ns | original grid [nm] | fine grid [nm] |
|---|---:|---:|
| soft-centroid shift | `-24.74064398` | `-24.74064395` |
| centreline crossing-midpoint shift | `-32.32488` | `-32.38761` |

Both diagnostics retain the hot-side direction on refinement. Their mutual
discrepancy therefore persists after this grid refinement; it is not simply
a coarse-grid sampling error. They remain different functionals of a
deforming diffuse interface, not interchangeable measures of a single rigid
translation. The endpoint displacements are not a settled migration rate.

**Established for the isolated candidate:** the original 200 ns window is
reached on both meshes without refusal; early-time first-order temporal
behaviour and close two-mesh agreement in the phase trajectory are measured;
the two independent displacement diagnostics show refinement-insensitive
hot-side motion. **Still open:** long-window timestep refinement, a third
spatial level, quantitative physical cross-validation, and production
integration. The production density-primary model and Python example are
unchanged, so their original instability is not silently declared fixed.

## Core integration (2026-11-13)

By user direction the potential-primary equations are now implemented in
`src/models/PoreMigration.cxx`, not a workaround in the Python time loop.
`PoreMigrationParams.evolve_potential` explicitly selects the field layout:

- False (core default): the existing phi/T/rho path, unchanged arithmetic.
- True: phi/T/psi; frozen periodic T, q_order=5 and 2D only. The other q
  orders do not obey the checked M/C range and are refused. Transient or affine T is
  refused at construction, global 3D at kernel evaluation, uniformly across
  ranks. Cell refusals use the model's supplied communicator, not a hard-coded
  world communicator. `rho` is derived using the existing constitutive law.
- `reference_diffusivity_rho` applies to psi in the new mode, retaining the
  same midpoint default. The source retains its existing lagged phase rate;
  no claim of a coupled implicit update or unconditional stability is made.
- The checkpoint name is `pore_migration_potential`, distinct from both
  `pore_migration` and the frozen experiment's `experimental_pore_potential`.
  No silent reinterpretation or automatic conversion of checkpoints occurs.

Example 17 now selects the new core path by default and prints the field-2
meaning. `--formulation density` selects its old path. All eight physical
ParaView array names remain, with psi evolved and rho derived in the new
mode. The model's thickness now receives `--eps` too (previously this option
only changed initialization/resolution checks, leaving the model default).

The frozen test prototype is retained as an independent promotion anchor.
The contract tests require the core to reproduce its full phi/T/psi arrays
EXACTLY over a nonuniform 20-step trajectory. The research runner's `potential`
mode now uses the production core; the archived long trajectories above were
measured on the prototype. Promotion is verified explicitly rather than
silently relabelling those older executable runs as core runs.

In addition, a production-core replay on the original grid to 2 ns is
BYTE-IDENTICAL to the archived prototype's complete global phi/T/rho/psi
snapshot, not merely its summary metrics. Its scalar evidence and comparison
record are in `evidence/pore_onset_2026-11-12/potential_production_core_2ns/`.

New binding checks cover derived rho/psi, bit-exact checkpoint round trips,
transactional cross-formulation refusals in BOTH directions, a rank-local NaN
and a global-3D refusal, with one and two MPI ranks. The original core default
and non-pore models remain unchanged.

The final integration checks passed 5/5 (core promotion serial/MPI,
binding/checkpoint contracts at np=1/2, and the real-reader morphology
example), including q_order=1/3 refusals and an isolated MPI_COMM_SELF kernel
refusal. The first version of the latter test passed the address of an MPI
handle instead of its opaque value; that test-harness error was corrected
and the two core promotion entries re-passed. The implementation uses the
same communicator convention as the rest of the project.

The default two-phase regression target stopped after its serial phase:
**158/160 passed**. It did not reach the MPI phase. Failures:

- `docs.doxygen_clean`: the pre-existing unresolved `data()` link in
  `include/alouette/fft/FftBackend.h:32`, reproduced in the untouched baseline.
- `t.monotone_schedule`: computed FNV `0x5fbafb5e32fcb6ca`, pinned
  `0x4170ce4ef95557a7`. An untouched detached worktree of baseline
  `9c93f74e3a917d59d33b286c631bc1ba64c58787`, rebuilt against the same local
  dependencies, produces the SAME mismatch. Its entire 2622064-byte archive
  is byte-identical to the modified tree's. Thus this is not introduced by
  the pore-core change. The underlying build/baseline discrepancy is not
  diagnosed here and the pinned reference has NOT been changed.

Logs and the byte-comparison verdict are archived in
`evidence/pore_onset_2026-11-12/core_integration/`; the clean baseline
worktree/build is retained under `/tmp/opencode/alouette_potential_baseline/`.
The MPI-labelled suite ran separately, sequentially, with `OMP_NUM_THREADS=1`:
**83/83 passed** (987 s, log `core_integration/mpi_suite.log`). The two-phase
default target therefore stands at **241/243**, the two failures being exactly
the two pre-existing ones above. No all-green claim is made.

## Tooling checks

- `python3 -m py_compile scripts/diagnose_pore_onset.py`: passed.
- Example-17 analytic unittest discovery: 19/19 passed.
- Focused C++ checks after the candidate: 7/7 passed, the two
  `potential_probe_*` checks plus original `constitutive`,
  `kernel_vs_callable`, `psi_diffusion`, `thermal_smoke`, `transform`.
  This is not a full-suite run.
- The diagnostic script's 12-rank frozen-phase run completed and wrote the
  metrics, rolling finite snapshot and status record.
- Its two-rank, two-step smoke run completed with exit 0; repeating into the
  existing output directory refused collectively with exit 1 within a
  60-second timeout. The existing evidence was not overwritten.
- `scripts/check_docs.sh`: failed with one unresolved `data()` link in
  `include/alouette/fft/FftBackend.h:32`, outside the files changed here.
  No Doxygen-clean claim is made.
