# Full 25 µm-diameter half-x case: candidate run completed

**Date:** 2026-11-17
**Case:** the recorded long case `joint_demo_d25_y600_halfx_2026-11-17`:
`200x2400`, `lx=5e-5`, `ly=6e-4`, radius `1.25e-5` (25 µm diameter), center
`(0.5, 0.8333333333333334)`, `rhos_tilde=5e-6`, `steps=10000`, `dt=1e-8`,
`--prepare-heat 1 --newton-atol 1e-16`, snapshots every 250, checkpoint every
1000, 32 MPI ranks x 1 thread, `ppr:16:socket --bind-to core`.

## Result

- Status: **completed**, `t = 1e-4`, 10,000 steps, no processes left.
- Candidate binary SHA-256: `0b14fd868a3bcf85a5b9558ddb14f2d8c3d0fbbef718d4463c2503b8654a428d`.
- Baseline binary SHA-256: `55c7e3a3673124acd7b8ee4a69557674ae63b368d722dbea1bfb96ffb7a4fe19`
  (the binary that completed the original run).
- Candidate median `step_wall`: **0.412469 s**, mean **0.419917 s**.
- Summed `step_wall` over all 10,000 steps: **4,199.17 s** candidate versus
  **6,200.28 s** baseline (original main-worktree log): **1.477x**, or **32.3%**
  less time inside `solver.step()` across these runs.
- The baseline launcher separately recorded **6,205.7 s** end-to-end. An
  equivalent candidate launcher duration was not recorded, so this is not an
  end-to-end speedup or a load-controlled A/B comparison. Multiplying the
  median by 10,000 understates the measured candidate step sum.

## Final-state comparison

At `t = 1e-4`, the saved endpoint observables agree closely:

| Quantity | Baseline | Candidate |
|---|---:|---:|
| centroid_y | 4.7560898345777879e-04 | 4.7560898345777906e-04 |
| displacement_y | -2.4391016542219489e-05 | -2.4391016542219218e-05 |
| pore_area | 4.9050000000004292e-10 | 4.9050000000004292e-10 |
| pore_weight | 3713.5130381055615 | 3713.5130381055596 |
| latent_heat | 2.9115235853375277e-08 | 2.9115235852164867e-08 |
| heat_balance | 1.3907097695664561e-11 | 1.3907097695664561e-11 |

Residuals and the budget also differ. These integral diagnostics do not
establish bitwise agreement of the full checkpoint fields.

The launched binary's hash matches the earlier quiet-run candidate, and the
later clean rebuild exposed a compile error in the committed P7 heat helper.
This run verifies the archived executable, not that it incorporated heat
reduction packing.

## Artifacts

- Output directory: `/tmp/opencode/full_d25_y600_halfx_cand_20261117/`
- Archived in this repo: [full_case_d25_halfx_20261117/](full_case_d25_halfx_20261117/)
  (`run.log`, `diagnostics.csv`, `run_manifest.json`). The 26 MB checkpoint and
  VTI frames remain in `/tmp/opencode/...` and are not committed.
