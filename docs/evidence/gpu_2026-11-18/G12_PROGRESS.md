# G12 — mixed-boundary JointTest6 on CUDA

`BoundaryPoreSolver` and Example 18 select CUDA explicitly. `Host` remains the
default; the legacy `LaggedV1` scheme remains Host-only. G11 is not part of this
work. This path is not the periodic CUDA pore solver.

## Implementation and checks

- **G12a:** A resident finite-volume heat stencil keeps homogeneous operator
  application, the two inhomogeneous reservoir contributions, and subtraction
  of the linear lift separate. Harmonic interior bonds and half-cell Dirichlet
  faces use global row ownership. The host-staged physical exchange moves only
  the needed faces, with distinct coefficient and iterate halos. The grid
  continues to refuse empty physical or coefficient slabs.
- **G12b:** The explicitly named Jacobi bring-up passed independent dense and
  true physical residual checks. It is not the heat solver's production
  preconditioner. A heFFTe 2.4.1 probe of DCT-II and DST-II at `N=1,2,3,4,5,8,11`
  (three contiguous lines, all unit-input columns) matched the basis to
  `1.55e-14` absolute and recovered inputs to `8.89e-16` after `1/(4N)` inverse
  scaling. The installed executor requires the transform axis to be contiguous
  and launches pre/post work per line. The production CUDA reference inverse
  uses a batched length-`2N` cuFFT even/odd extension instead, with a half-mode
  phase rotation, natural strided y lines, and the Host coefficient layout.
  Distributed transposes use CUDA-aware MPI directly on device buffers.
- **G12c:** FGMRES keeps Arnoldi and preconditioned vectors on the device,
  retains the two-pass MGS default, and implements separately selected CGS2 with
  one packed reduction per pass. On the restarted, variable-preconditioner
  fixture, both used 266 Krylov steps, with 2120 Arnoldi reductions for MGS
  versus 798 for CGS2, and worst independently recomputed relative residual
  `9.86e-12` across the tested partitions. Only the small Hessenberg data and
  reduction results are on the host.
- **G12d:** Both backends compile `tools/pore_test6_laws.json` through the same
  generator for the local laws and Jacobian derivatives. CUDA keeps separate
  accepted and trial state, evaluates the potential flux with distinct accepted
  and increment pieces, and freezes the Jacobian and Schur data across trial
  residuals. The opt-in spectral Schur policy and the default Jacobi Schur
  policy are distinct; heat still uses the spectral reference inverse. The
  initial heat solve retains the analytic temperature as history. One accepted
  step publishes the joint phase/potential, steady latent heat, raw
  concentration and histories together. Contour moments and discrete budgets
  reduce on the device; array snapshots and file output stage explicitly.

`gpu.bc_stencil_{1,2,4}`, `gpu.bc_real_transform_{1,2,4}` and
`gpu.bc_fgmres_{1,2,4}` cover both Dirichlet orientations, one-cell axes
where the row/column layout permits them, single-row and uneven partitions,
anisotropic spacing, strided batches, transform endpoints, and independent
true residuals. Worst scaled stencil error was `8.26e-15` across both
iterate samples. The normalized transform round-trip and shifted reference
inverse differed from their references by at most `4.35e-16` and
`4.27e-16`, respectively, using `|error|/(1+|reference|)`.

`gpu.bc_joint_{1,2,4}` exercises dense residual and Newton comparisons,
finite-difference checks of all four Jacobian blocks, frozen-state cache
interleaving, previous-heat bookkeeping, initial preparation, both Schur
policies, balances and transactional caps/refusals. The SI residual and Jacobian
also run against the independent W03 oracle (`gpu.bc_joint_si_oracle`).
The step transfer gate checks that accepted steps make no explicit full
`Field` copies between Host and CUDA. `gpu.bc_example18` runs the actual
Python example on Host, serial CUDA and shared-device MPI, validates serial
and distributed output with VTK, and compares all checkpoint fields,
including same-backend byte-exact continuation and cross-backend loads.

Qualification commands (each with its own sourced build environment):

```sh
ctest --test-dir build-gpu -R '^(gpu\.bc_|bc\.|docs\.doxygen_clean)' --output-on-failure
ctest --test-dir build -R '^bc\.' --output-on-failure
```

## Application pilots

One Quadro GV100, one process, `OMP_NUM_THREADS=1`. The native Python example
used its long-preset physical input: `400×2400`, `dt=1e-8 s`, 25 µm diameter,
centre `(50,500) µm` in a `100×600 µm` rectangle, reservoirs `2030/1970 K`, and
the unmodified default MGS / Jacobi-Schur / spectral-heat policies.

```sh
source envAlouette.sh build-gpu
OMP_NUM_THREADS=1 OMP_PROC_BIND=false \
python examples/18_boundary_pore/boundary_pore.py \
  --device cuda --preset long --steps 20 --out out_pore_cuda_pilot
```

The 20-step pilot took **16.63 s** end to end (initialization, initial/final
ParaView frames, diagnostics and final checkpoint included). Its solver steps
took **9.340 s** total, median **0.469 s** (range **0.433–0.503 s**). This is the
actual mixed-boundary cold-side example.

| Cold-side production grid | Steps | Step total | Mean per step | End to end |
|---|---:|---:|---:|---:|
| CUDA, one GV100 | 20 | 9.340 s | 0.467 s | 16.63 s |
| Host, one process × one thread | 20 | 400.875 s | 20.044 s | 411.32 s |
| CUDA, one GV100 | 250 | 121.001 s | 0.484 s | 128.12 s |

The 20-step run compares all seven checkpoint fields at `t=2e-7 s` (same
physical problem and controls), exceeding the previously documented
`1e-7 s` production-grid preflight window. Maximum absolute differences:
`9.66e-14` phase, `2.27e-13 K` temperature, `2.85e-13` potential, `6.41e-19`
concentration, `9.45e-14` phase history, `2.27e-13 K` thermal history, and
`3.42e-13` potential history. The worst difference divided by the respective
global field magnitude was `1.29e-13`. Both gave a weighted y displacement
of approximately `−0.04888 µm`. The independent VTK contour centroid gave
`−0.05209 µm` for both, with relative contour area change `−6.57e-4`.

The 250-step CUDA pilot used the long preset's first scheduled frame at
`t=2.5e-6 s`; the real VTK reader checked both `400×2400` frames and all four
arrays. The weighted centroid shifted `−0.5818 µm`; peak absolute discrete
heat and potential budget residuals were `2.11e-10 W/m` and
`3.57e-26 mol/(m s)`, respectively. An independent full-domain VTK `phi=0.5`
contour check (`scripts/pore_joint_report.py --no-reflect`) measured
`−0.5881 µm` and a relative area change of `−2.78e-4`. These are exploratory
observations, not reference-physics validation. Median solver step was `0.485 s`, and the
last 50 averaged `0.490 s`. At the measured mean the full run would take about
**81 minutes of solver time plus output**, if Krylov work stays similar. This
is an extrapolation, not a completed-run timing or a scaling comparison
against the previously documented 32-rank centred-pore run.

The five-step `40×240` smoke comparison against Host gave final checkpoint
maximum absolute differences of `1.39e-16` in phase, `2.27e-13 K` in
temperature, `1.14e-13` in potential and `1.71e-19` in concentration; the three
history arrays were also compared. This coarse run is a workflow comparison,
not a physical validation.

## Completed single-GPU Example 18 run

```bash
python examples/18_boundary_pore/boundary_pore.py \
  --device cuda --preset long --out out_boundary_pore_cuda_full
/usr/bin/python3 -E scripts/pore_joint_report.py out_boundary_pore_cuda_full --no-reflect
```

One process on one Quadro GV100 completed **10,000 steps** on `400×2400`
at `dt=1e-8 s` to `t=1e-4 s` (exit 0). End-to-end wall time was
**1:22:39**; the mean solver-step wall time was **0.48386 s**. Peak **Host**
RSS was **414,848 kB** (not device memory). The output directory occupied
about **2.6 GiB** with 41 frames, diagnostics and the final checkpoint.

The real VTK reader opened **41/41** frames. In the unreflected `φ=0.5`
contour the net y displacement was **−22.5057 µm**, relative area change
**−0.1139%**, and final width/height **0.935206**. The diffuse centroid
instead moved **−22.4932 µm**. The maximum absolute heat balance error was
`2.33e-10 W/m`, and the maximum absolute potential budget error was
`4.37e-26 mol/(m s)`. Contour selection used no fixed seed: the pore moved
away from its original position. These quantities come from the local
`diagnostics.csv`, `contour_summary.json` and the process timing record.

The long run is a script-density demonstration, not validation against the
reference AMR physics or a spatial refinement study. The final checkpoint
was saved but not separately restarted for this run; restart qualification
comes from the shorter G12 tests. There is no matched full-length Host
timing. Multi-rank CUDA tests on this host share one device and establish
communication correctness, not multi-GPU scaling.
