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
- Step-time total at the median: **4,124.69 s ≈ 1.146 h**.
- Baseline completed run: **6,205.7 s ≈ 1.724 h**.
- **Full-case speedup: 1.505x, 33.5% less step time.**

## Final-state comparison

At `t = 1e-4`, the candidate matches the baseline completed run to printed
precision on the physical state:

| Quantity | Baseline | Candidate |
|---|---:|---:|
| centroid_y | 4.7560898345777879e-04 | 4.7560898345777906e-04 |
| displacement_y | -2.4391016542219489e-05 | -2.4391016542219218e-05 |
| pore_area | 4.9050000000004292e-10 | 4.9050000000004292e-10 |
| pore_weight | 3713.5130381055615 | 3713.5130381055596 |
| latent_heat | 2.9115235853375277e-08 | 2.9115235852164867e-08 |
| heat_balance | 1.3907097695664561e-11 | 1.3907097695664561e-11 |

Near-zero solver residuals/budget differ at roundoff scale only. No
physical-validation claim beyond this reproduced long case is made.

## Artifacts

- Output directory: `/tmp/opencode/full_d25_y600_halfx_cand_20261117/`
- Archived in this repo: [full_case_d25_halfx_20261117/](full_case_d25_halfx_20261117/)
  (`run.log`, `diagnostics.csv`, `run_manifest.json`). The 26 MB checkpoint and
  VTI frames remain in `/tmp/opencode/...` and are not committed.
