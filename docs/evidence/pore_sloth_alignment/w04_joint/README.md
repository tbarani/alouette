# W04 joint test6 solver — implementation and pre-demo evidence

**Date:** 2026-11-16  
**Status:** alouette-only implementation verified; long demonstration separate.
No SLOTH build or run occurred. This is not cross-code acceptance, physical
validation, AMR equivalence, GPU, 3D or large-rank evidence.

## What was implemented

- `BoundaryPoreScheme::{LaggedV1,JointTest6}` in
  `include/alouette/time/BoundaryPoreSolver.h`; `LaggedV1` remains the default
  and its arithmetic is unchanged.
- `src/time/JointPoreOperator.{h,cxx}`: distributed test6 increment residual,
  all four Jacobian blocks, differentiated harmonic faces and Dirichlet
  boundary RHS, fixed per-equation row scaling, and an inexact block
  preconditioner.
- `src/time/BoundaryPoreJointStep.cxx`: damped Newton with Armijo
  backtracking, right-preconditioned flexible GMRES, then the actual
  `BoundaryConduction` steady-heat solve and raw-mixture rho reconstruction.
  One commit boundary; failed solves preserve all seven fields, histories,
  clock and diagnostics.
- `include/alouette/core/FlexibleGmres.h` +
  `src/core/FlexibleGmres.cxx`: two-pass Arnoldi FGMRES with global dot
  products and true-residual acceptance.
- `tools/codegen_pore_test6.py` + `tools/pore_test6_laws.json`: SymPy
  derivatives for the test6 local laws and harmonic face rule. No new
  hand-coded constitutive derivative.
- CLI `--scheme joint-test6`, `--rhos-tilde`, `--prepare-heat`,
  Newton/FGMRES/line-search controls, per-step timing and a resolved
  `run_manifest.json`.
- Checkpoint fingerprint gains a joint-only suffix (scheme, increment/rate
  convention, previous-heat history, raw-rho law, solver controls); the
  legacy fingerprint is unchanged and cross-scheme restart is refused.

### Evaluation and history semantics

At entry the accepted state is `phi_n, psi_n, T_a`; `T_b` is the explicit
temperature history. The joint residual is the audited test6 form:

```text
R_phi = u/dt + M[-lambda lap(phi) + W'(phi) + h'(phi) alpha(psi,T_a)]
R_psi = C(phi_n,T_a) v/dt - div(m(phi,T_a) grad(psi))
        + L(phi) u/dt + theta(phi,psi,T_a) (T_a-T_b)/dt
```

with `phi=phi_n+u`, `psi=psi_n+v`. Capacity is lagged at accepted `phi`;
mobility/history/theta coefficients use trial `(phi,psi)`; the thermal
history is the **previous** heat increment. After the joint solve, heat uses
the stored `phi_new-phi_n`, and rho is reconstructed with the reference's raw
`h(phi)` mixture.

## Verification executed

| Check | Result |
|---|---|
| `bc.joint_test6` serial | PASS |
| `bc.joint_test6_mpi_{2,3,4}` | PASS |
| `bc.joint_test6_si_oracle` | PASS |
| `bc.*` focused suite | **28/28 PASS** |
| Production residual vs independent dense FV | PASS |
| Four production Jacobian blocks vs central differences | PASS |
| Joint endpoint vs independent dense Newton | PASS at `1e-8` |
| Production heat vs independent dense heat | PASS at `1e-10` |
| Raw rho vs independent mixture | PASS at `1e-12` |
| Nonzero uniform implicit barrier increment | PASS |
| Forced Newton/Krylov/heat cap, Armijo and bad-history failures | PASS, transactional |
| Same-rank checkpoint continuation | PASS, bit-identical |
| Wrong-scheme restart | PASS, refused |
| Rank-disagreeing joint controls | PASS, refused |
| Near-solid mobility/capacity/derivative vs 80-digit oracle | PASS at `5e-13` |

The SI oracle compares the production operator against the W03 independent
face-once/symbolic oracle at the predeclared `2e-8` per-term bound. The
near-solid check specifically guards the two algebraic corrections below.

### Two numerical corrections found by the SI pilot

1. **Pure-solid cancellation.** Evaluating `1-h(phi)` as a subtraction of
   expanded fifth-order polynomials loses most digits near `phi=1`. The
   generated path now uses the exact identity `1-h(phi)=h(1-phi)` for the
   complement and evaluates the clamped fractions separately. The 80-digit
   oracle pins mobility, capacity and `dm/dphi` at `phi` values from `-0.1`
   to `1.1`, including `1-1e-12`.
2. **Affine psi splitting.** Adding a tiny increment to a large negative
   `psi_eq` and then differencing neighbours manufactures an O(ulp)
   staircase. The operator now evaluates the accepted `psi` and the increment
   separately, using exact affine identities for the local `phase`/`theta`
   terms. This is algebra, not coefficient retuning or tolerance relaxation.

Both failed pilot logs are retained in `logs/failed-pilot-{01,02}.log`; the
line-search diagnostic is in `logs/armijo-diagnostic.log`.

## Fixed-final-time timestep study

Configuration: 200×400, 50×100 µm, `rhos_tilde=5e-6`, computed mobility
`0.12446586378694859`, `--prepare-heat 1`, final time `1e-7 s`, 24×2 except
the last leg. Contours are reflected closed `phi=0.5` polygons read through
the real VTK reader.

| dt [s] | steps | displacement y [m] | relative area change | circularity change | width/height change |
|---:|---:|---:|---:|---:|---:|
| `1e-8` | 10 | `-3.244413e-8` | `-1.13957e-4` | `-1.65611e-6` | `-5.73365e-5` |
| `5e-9` | 20 | `-3.239820e-8` | `-1.14855e-4` | `-1.65761e-6` | `-5.64998e-5` |
| `2.5e-9` | 40 | `-3.237503e-8` | `-1.15291e-4` | `-1.66030e-6` | `-5.61360e-5` |

The phase-field differences at the common final time are `3.686e-5`
(`1e-8` vs `5e-9`) and `1.840e-5` (`5e-9` vs `2.5e-9`), a ratio of **2.00**:
consistent with first-order backward Euler. The displacement differences
shrink by 1.98. This is a short-window convergence check, not a long-trajectory
order claim.

At this window the pore is still almost circular: the area change is
`1.15e-4` relative and the circularity change is `1.66e-6`. The visible
deformation is therefore small; the long demonstration measures whether it
grows.

## Rank invariance and cost at production size

Same `dt=2.5e-9`, same 40 steps, same final time, 24 ranks × 2 threads versus
8 ranks × 1 thread:

| field | max absolute difference | relative |
|---|---:|---:|
| `phi` | `4.985e-14` | `4.985e-14` |
| `T` | `2.274e-13` | `1.134e-16` |
| `psi` | `2.274e-13` | `6.846e-16` |
| `rho` | `2.600e-19` | `5.201e-14` |

This is roundoff-level rank invariance, far inside the `1e-8` gate. Median
step wall: **0.079352 s** at 24×2 versus **0.172092 s** at 8×1, a measured
**2.17×** speedup. 24×2 uses 48 threads on 32 physical cores (SMT); it is not
48 physical cores. The 8×1 leg is a placement comparison, not a scaling law.

## Source-default versus script-density smoke

- `test6-source-default-density` (`rhos_tilde=39100`, computed mobility
  `1.591635086789624e-11`), 100×200, 5 steps at `dt=1e-9`: displacement
  `~1e-19 m`, i.e. no measurable motion in this window. This is the frozen
  W03 assembly fixture; it is not a moving-pore demonstration.
- `joint-script-density-demo-v1` (`rhos_tilde=5e-6`, computed mobility
  `0.12446586378694859`), 100×200, 10 steps at `dt=1e-10`: displacement
  `-2.054196e-10 m`, measurable and downward (hot bottom).

The `5e-6` value is the option in PoroMigration
`clusters/run_example_{topaze,pleiades}.sh` (lines 50/35), not a test6 source
default. Those scripts also select `-mob 250`; this demonstration keeps the
computed mobility formula, not that explicit override. The two configurations
are deliberately named apart and neither is a physical validation.

## Reproduction

From `/home/tb263902/projects/alouette`:

```bash
export PATH="$PWD/.spack-env/view/bin:$PATH"
cmake -S . -B build
cmake --build build --target test_joint_pore alouette -j16
OMP_NUM_THREADS=1 ctest --test-dir build -R '^bc\.joint_test6' --output-on-failure
OMP_NUM_THREADS=1 OMP_PROC_BIND=false ctest --test-dir build -R '^bc\.' --output-on-failure
```

The fixed-time study commands and logs are in `logs/dt{0,1,2,3}.command.txt`
and `logs/dt{0,1,2,3}.log`. Checkpoint comparisons were produced by
`scripts/compare_pore_joint_checkpoints.py`; contour metrics by
`scripts/pore_joint_report.py --self-test` and then the run directory.

## Final default-tree regression

One `run-ctest` invocation passed **273/273**: 171/171 serial in 238.11 s,
102/102 MPI in 987.80 s. The build is warning/error-free; Doxygen and
`git diff --check` pass. Durable logs:

| File | SHA-256 |
|---|---|
| `logs/full-suite.txt` | `10bde046f6290e957f98a19df6e0d708831fb304e2e1c62da02cd36824f1aabb` |
| `logs/final-build.txt` | `edb8bba7c95b5b7e404343ddf7f6936bf747c294ac1e881324537a01bc7b136e` |

The MGIS tree was not re-run.

## Long moving-pore demonstration

Separate from the frozen W03 fixture, a 200×400 exploratory run used
`rhos_tilde=5e-6` (the named script-density option, not a test6 source
default) and the computed mobility. At `dt=2.5e-9`, 24×2, it completed
20,000 steps to `5e-5 s` with Newton 3 / FGMRES 15 throughout. The reflected
`phi=0.5` contour moved **14.15 µm downward** (57% of the radius); area
changed by `-0.156%`, circularity by `-1.52e-3`, and width/height by
`-2.32e-2` (height `50.48 µm` vs width `49.31 µm`). The final checkpoint
restarted serially and on 24 ranks with `phi` agreement `2.887e-15` and
bit-identical histories. Full record, movie and limits:
[`../joint_demo_2026-11-16/README.md`](../joint_demo_2026-11-16/README.md).
This is an exploratory demonstration, not a converged shape or physical
validation.

A second run used a 50×200 µm box with the pore centered at `y=100 µm`,
`dt=5e-9`, 20,000 steps to `1e-4 s`, 24×2. It moved `31.79 µm` downward
(1.27 radii); width/height went `1.000 -> 0.905` (height `52.57 µm` vs width
`47.57 µm`), circularity `0.99999 -> 0.99294`, area `-0.413%`. The final
checkpoint restarted serially and on 24 ranks with `phi` agreement
`8.549e-15` and bit-identical histories. Record and movie:
[`../joint_demo_200um_2026-11-16/README.md`](../joint_demo_200um_2026-11-16/README.md).
The 50×300 µm geometry was refused by the steady-heat PCG at the verified
`1e-12` tolerance (roundoff stagnation at `1e-6` against an `8.04e-7` stop),
so it was not run.

## Limits

- No reference FE assembly/execution; no cross-code comparison.
- The 10×20 W03 fixture remains an assembly probe, not a resolved interface.
- The long run is exploratory; its shape change is measured, not validated
  against a converged reference.
- No AMR, GPU, 3D, large-rank, or physical UO2 validation claim.
- The full default suite is **273/273**; the MGIS tree was not re-run.
