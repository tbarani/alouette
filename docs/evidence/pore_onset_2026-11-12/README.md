# Pore-onset probe evidence

Interpretation, source/binary identification and limitations:
[`../../PORE_ONSET_2026-11-12.md`](../../PORE_ONSET_2026-11-12.md).

Each directory contains its original `config.json`, sampled `metrics.csv`
and, when cleanup completed, `status.json`.

- `pore_probe_dt1`: original grid and `dt = 1e-12 s`, no frame I/O.
- `pore_probe_dt_half`: original grid and `dt = 5e-13 s`.
- `pore_probe_frozen_phi`: zero phase mobility, original transport enabled.
- `pore_probe_uniform_T`: zero thermal gradient, phase evolution enabled.
- `pore_probe_refined`: twice the resolution in each direction, 12 ranks
  with one thread. Externally terminated at 600 seconds; **no terminal
  status file**. Last completed sample: `5e-9 s`.
- `pore_probe_refined_hybrid`: same refined problem, eight ranks with
  four threads, completed to `1e-8 s`.

The first two probes used a temporary experimental runner; the other four
used `scripts/diagnose_pore_onset.py`. Their CSV schemas therefore differ.
Both use the same C++ model and solver; neither integrates Python-transcribed
equations. The early runner's final `time` is the solver clock at refusal,
not a verified last-finite time. The late runner distinguishes its last
finite sampled step. Neither records every step as a CSV row.

Binary rolling snapshots and verbose logs remain in the original
`/tmp/opencode/` locations and are not archived here. The original six probes
do not establish a production SI migration rate or 200 ns trajectory.

## Potential-primary continuation

`potential_validation_v2/` contains five corrected-C++-runner comparisons at
the common final time 2 ns: three original-grid timestep levels, then the
twice-refined potential-primary and original density-primary runs. Their
`command.txt`, `metrics.csv`, `status.txt` and full-field `comparison.json`
are archived; binary fields remain under
`/tmp/opencode/potential_validation_v2/`. The report's spatial comparison
samples every second fine point (the same nodal coordinates as the coarse
grid). L2 temporal ratios are computed from full arrays, not CSV summaries.
These observations are not a validated long-time migration result.

`potential_coarse_200ns_v2/` records the completed 200 ns original-grid
candidate trajectory, including `shape_diagnostics.json` from the final
full-field binary. It does not turn the earlier experiments into production
validation: the candidate is isolated in a test runner, and the refined
200 ns repeat is a separate experiment. The final full-field binary
and checkpoint remain in `/tmp/opencode/potential_coarse_200ns_v2/`.

`potential_fine_200ns_v2/` records the completed 200 ns fine-grid candidate
trajectory. Its `comparison.json` compares both final full-field snapshots
at matching physical coordinates, and records the refined shape diagnostics.
Final binary fields and checkpoint remain in
`/tmp/opencode/potential_fine_200ns_v2/`. Two-mesh agreement is measured;
long-window timestep refinement and physical cross-validation are not.

`potential_production_core_2ns/` records the promotion replay using
`PoreMigration.cxx` with `evolve_potential=true`. Its complete global
phi/T/rho/psi snapshot is byte-identical to the archived prototype at the
same grid, dt and 2 ns final time; `comparison.json` records that verdict.
