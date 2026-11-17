# Residual difference investigation

**Date:** 2026-11-17. **Verdict:** acceptable in the cases checked; no
optimization-induced equation, cache or Jacobian defect found. This is not a
claim of bitwise trajectory equivalence or full-duration candidate validation.

The earlier claim that *only* residuals differ was incorrect. Also, attributing
P2/P4b differences to compiler contraction without an experiment was premature.

## 1. Compare fields, not just integral diagnostics

`compare_pilot_fields.py` compares the saved 50- and 200-step pilots, omitting
the duplicated output halo row. It checks all 480,000 physical cells for each
field. This is numerical analysis of existing output, not a VTK-format validator.
Full measurements: [RESIDUAL_FIELD_COMPARISON.json](RESIDUAL_FIELD_COMPARISON.json).

| Field | Max absolute difference after 200 steps | Relative to max field |
|---|---:|---:|
| phi | 1.28342e-13 | 1.28342e-13 |
| T | 2.27374e-13 K | 1.12007e-16 |
| psi | 2.27374e-13 | 6.77164e-16 |
| rho | 8.48727e-19 | 1.69745e-13 |

The maximum phi difference after 50 steps is 1.23235e-13, not evidence of
growth by a factor of four over the longer window. This alone does not bound
longer trajectories.

Across all 200 diagnostic rows, the maximum absolute differences are:

- phase scaled RMS: 3.33102e-17;
- potential scaled RMS: 2.69809e-18;
- heat residual: 5.99225e-9 (about 0.88% of that step's baseline residual);
- potential budget: 2.48438e-25;
- centroid: 7.58942e-19 m; area and heat-balance differences: zero.

A small **absolute** residual difference is not necessarily a small relative
one. In particular, neither the heat residual nor the near-zero potential
budget should be described as agreeing to machine precision relative to
themselves. Each residual is a cancellation of larger equation terms.

## 2. Controlled contraction experiment on identical inputs

`build_residual_probe.py` compiles the original main-worktree joint operator
and generated coefficients under renamed class/namespace symbols, alongside
the optimized operator. Both use the same compiler flags, shared model
implementation, communicator, input state, increments and directions. Neither
production build tree is modified. Input source hashes are in
[residual_audit/source_hashes.json](residual_audit/source_hashes.json).

It builds two variants:

1. normal Release flags (`-O3`, `-march=skylake-avx512`);
2. the same flags plus **`-ffp-contract=off`** for both operators.

The cases include nonuniform nondimensional and SI states, values on either
side of the phase clamps, uneven partitions, physical boundary rows, one row
per MPI rank, and a synthetic SI state on the actual 200x2400 grid.

| Check | Normal Release | Contraction disabled |
|---|---|---|
| Residual, Jacobian, Schur action; MPI 1/2/3/4/32 | Small differences | **Exactly identical** |
| Synthetic 200x2400 residual, MPI 32 | max diff 1.38778e-17 | **Exactly identical** |
| Synthetic 200x2400 Jacobian action, MPI 32 | max diff 7.10543e-15 | **Exactly identical** |
| Synthetic 200x2400 Schur action, MPI 32 | relative max diff 1.95099e-12 | **Exactly identical** |
| Re-linearized actions | Small differences | **Exactly identical** |
| Trial residual isolation / fresh-vs-reused cache | **Exactly identical** | **Exactly identical** |

The iterative Schur action can amplify a tiny arithmetic perturbation; its
output need not agree to a single ulp. The outer FGMRES still checks its true
linear residual. No solve tolerance, forcing term or equation was changed.

Thus contraction is an experimentally established cause of the tested
same-input operator differences, not merely a hypothesis. This does not
individually bisect each historical P2/P4b binary or prove the source of every
downstream heat diagnostic difference.

## 3. Actual late-time checkpoint and cross-evaluated Newton solutions

The same test loads, read-only:

```text
/home/tb263902/projects/alouette/out_pore_d25_y600_halfx_69h8rgda/checkpoint.h5
```

Its time is 9.9999999999987008e-5 s, the completed baseline's 10,000-step
endpoint. The grid, temperatures, density, CLI-derived mobility, timestep and
Newton/Krylov controls match that run. Each operator solves the next joint
Newton problem from the **same** state; each final increment is then tested
against **both** residual implementations.

Normal Release results (scaled per-equation RMS):

| Increment from | Candidate evaluator (phase, potential) | Baseline evaluator (phase, potential) |
|---|---|---|
| Candidate | 4.61115e-16, 4.17506e-18 | 4.61114e-16, 4.17495e-18 |
| Baseline | 4.65727e-16, 4.18011e-18 | 4.65727e-16, 4.18003e-18 |

Original stopping thresholds are **7.28715e-14** (phase) and **1.60799e-13**
(potential). Both solutions pass both evaluators with ample margin. The max
absolute increment difference is 1.23574e-13.

With contraction disabled, both Newton increments and cross-evaluated residuals
are **exactly identical**. This probe checks a joint solve from the late state;
it does not advance heat or constitute a full candidate 10,000-step run.

## 4. Regression and build checks

`tests/test_joint_pore.cxx` now explicitly checks:

- trial residuals cannot contaminate linearized Jacobian/Schur coefficients;
- re-linearization gives the same actions as a freshly constructed operator;
- public action outputs overwrite NaN-prefilled storage;
- a wholly NaN-poisoned reusable FGMRES workspace gives the fresh solve's answer.

The existing MPI tests also exercise a single local row. A complete default
build (including statically linked executables and Python module) preceded the
focused verification, avoiding the stale-executable gap in older suite records.
The final `bc.*` plus `pore_migration.test6_terms` run is **33/33 PASS
(46.32 s)**. See the saved build/test logs in [residual_audit/](residual_audit/);
candidate source/library/binary hashes are recorded in
[candidate_hashes.json](residual_audit/candidate_hashes.json).

## 5. Interpretation and limits

The observed differences are consistent with floating-point contraction,
cancellation near the residual floor, and slightly different inexact Krylov
paths. In the tested windows the state differences are tiny, both equation
implementations accept either Newton endpoint, and cache/reuse checks pass.
There is no evidence here that the measured speedup was purchased by loosening
the solves.

`phi_res` and `psi_res` are scaled RMS residuals of the increment problem,
not relative field errors. `T_res` is a volume-weighted true residual of the
heat correction problem and is accepted against `atol + rtol*||rhs||`.
It need not be numerically close to either scaled joint residual.
`potential_budget` is a separately summed, nearly cancelling integral, not
the Newton stopping criterion. Comparing its relative change near zero is
misleading.

No production compiler flags or numerical tolerances were changed. Exact
baseline bitwise reproducibility is **not** established under the normal
Release flags. Full-duration candidate evolution, time/grid refinement and
physical validation remain open.

## Reproduction

From the performance worktree, using the existing dependency view and
`OMP_NUM_THREADS=1 OMP_PLACES=cores OMP_PROC_BIND=close`:

```bash
python3 docs/evidence/performance_2026-11-17/build_residual_probe.py \
  /home/tb263902/projects/alouette /tmp/opencode/residual-audit-new
mpirun --bind-to core -np 32 /tmp/opencode/residual-audit-new/default large \
  /home/tb263902/projects/alouette/out_pore_d25_y600_halfx_69h8rgda/checkpoint.h5
mpirun --bind-to core -np 32 /tmp/opencode/residual-audit-new/no_contract large \
  /home/tb263902/projects/alouette/out_pore_d25_y600_halfx_69h8rgda/checkpoint.h5
python3 docs/evidence/performance_2026-11-17/compare_pilot_fields.py /tmp/opencode
```

The build script requires a new output directory and uses the recorded
baseline source files, not HEAD alone (joint sources were untracked).
