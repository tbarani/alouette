# Documentation index

Start with the [user manual](USER_MANUAL.md) for running Alouette or the
[theory manual](THEORY_ALOUETTE.md) for choosing and understanding a solver.
The [examples](../examples/README.md) contain runnable inputs. The
[implementation guide](IMPLEMENTATION.md) and [contributor notes](../AGENTS.md)
cover extending and testing the code.

## Current scope and evidence

| Area | Current scope | Evidence and remaining limits |
|---|---|---|
| Periodic phase field | Host; specific model families and integrators also qualified on CUDA (including `PoreMigration` `evolve_potential`) | [Conformance audit](M3_CONFORMANCE_AUDIT.md), [G8 periodic models](evidence/gpu_2026-11-18/G8_PROGRESS.md), [G9 ABM](evidence/gpu_2026-11-18/G9_PROGRESS.md), [G13 qualification](evidence/gpu_2026-12-14/G13_QUALIFICATION.md) |
| Periodic homogenization and property mapping | Host default; opt-in GPU (`device`/`cuda`) for C++ thermal and built-in elastic fixed points, Python `ThermalCell`, and property mapping | [G11](evidence/gpu_2026-11-18/G11_PROGRESS.md), [thermal](DESIGN_M4_HOMOGENIZATION.md), [elastic](DESIGN_M5_ELASTICITY.md), [pipeline](DESIGN_M6_PIPELINE.md); MGIS and Newton remain Host-only |
| Mixed-boundary heat and pore | 2D Cartesian. Host legacy and joint schedules; opt-in GPU (`device`/`cuda`) `JointTest6` with `staged` (default) and `aware` MPI transport | [G12 checks and full Example 18 run](evidence/gpu_2026-11-18/G12_PROGRESS.md), [G13 qualification](evidence/gpu_2026-12-14/G13_QUALIFICATION.md). No AMR, arbitrary boundaries, or physical validation implied. |
| Python and output | Host and qualified GPU solver surfaces; owned copies on device; VTK (ASCII/binary) and parallel HDF5 + XDMF | [G10 Python](evidence/gpu_2026-11-18/G10_PROGRESS.md), [G12 boundary Python](evidence/gpu_2026-11-18/G12_PROGRESS.md); supported two-axis `.pvti` has a real-reader check |
| Scale and coupling | MPI decomposition, shared-device CUDA correctness, post-Phase-4/Track-B single-GPU G13 qualification, and frozen C coupling ABI v2 | [Rank bounds](HEFFTE_LIMITATION.md), [G7 distributed CUDA](evidence/gpu_2026-11-18/G7_PROGRESS.md), [G13 single-GPU qualification](evidence/gpu_2026-12-14/G13_QUALIFICATION.md) ([RESULTS.json](evidence/gpu_2026-12-14/RESULTS.json)), [coupling](DESIGN_SLOTH_COUPLING.md). HIP/SYCL hardware qualification, separate-device/inter-node GPU scaling, and ≥1024-rank weak scaling are unqualified. |

See the [branch recheck](evidence/gpu_2026-11-18/BRANCH_RECHECK.md) for the
targeted Host/CUDA regressions and the executed manual recipes.

## Methods and contracts

| Topic | Reference pages |
|---|---|
| Fourier methods and integration | [FFT theory](THEORY_FFT.md), [phase-field theory](THEORY_PHASE_FIELD.md), [r2c](DESIGN_R2C.md), [heFFTe limits](HEFFTE_LIMITATION.md) |
| Grand potential and variable coefficients | [Grand-potential design](DESIGN_M3_GRAND_POTENTIAL.md), [variable mobility](DESIGN_M3_VARIABLE_MOBILITY.md), [flux-divergence transport](DESIGN_THERMAL_FLUX_TRANSPORT.md), [thermal latent sign](DESIGN_THERMAL_LATENT_SIGN.md) |
| Fission gas | [Constitutive laws](DESIGN_AAGESEN_UO2.md), [transport PDE](DESIGN_FISSION_GAS_PDE.md), [interfaces](DESIGN_STAGE4_INTERFACE.md), [3D and persistence](DESIGN_STAGE5_MULTID.md) |
| Pore formulations | [Periodic pore migration](DESIGN_PORE_MIGRATION.md), [joint equations](DESIGN_PORE_TEST6_DISCRETE_MATCH.md), [joint solver](DESIGN_W04_TEST6_JOINT_NEWTON.md), [initialization](DESIGN_BOUNDARY_PORE_INITIALIZATION.md), [boundary Python](DESIGN_BOUNDARY_PORE_PYTHON.md) |
| Homogenization and inputs | [Homogenization theory](THEORY_HOMOGENIZATION.md), [thermal](DESIGN_M4_HOMOGENIZATION.md), [elastic/MGIS](DESIGN_M5_ELASTICITY.md), [mapping pipeline](DESIGN_M6_PIPELINE.md), [VTK/PNG input](DESIGN_VOXEL_INPUT.md) |
| Frontends and runtime | [CLI contract](DESIGN_CLI_CONTRACT.md), [Python design](DESIGN_M8_PYTHON.md), [GPU design and qualification](DESIGN_M7_GPU.md), [workload report](DESIGN_WORKLOAD_REPORT.md) |
| Run and restart identity | [Physics and numerical identity](DESIGN_PHYSICS_IDENTITY.md), [resolved run manifest](DESIGN_RUN_MANIFEST.md) |
| Project and coupling | [Development contract](DEVELOPMENT_PLAN.md), [verification philosophy](PHILOSOPHY.md), [codebase audit and roadmap](AUDIT_CODEBASE_AND_ROADMAP_2026-12-07.md), [SLOTH/guepier coupling ABI](DESIGN_SLOTH_COUPLING.md), [temperature-dependent coupling](DESIGN_SLOTH_COUPLING_TEMPERATURE.md) |

## Historical records

These preserve proposals, baselines, wrong turns and measured outcomes as
of their stated revisions. Do not use an old “not implemented,” suite count,
machine description, or scaling figure as a statement about a current build.

- **Audits:** [FFT and physics](AUDIT_FFT_AND_PHYSICS.md);
  [Nov 9 audit](AUDIT_2026-11-09.md), its [resolution](AUDIT_2026-11-09_RESOLUTION.md),
  [coverage plan](PLAN_AUDIT_2026-11-09_COVERAGE.md),
  [handover](PLAN_AUDIT_2026-11-09_REMAINING_WORK.md), and
  [evidence](evidence/audit_2026-11-09/MANIFEST.md);
  [Nov 13 usability/GPU audit](AUDIT_USABILITY_PERFORMANCE_GPU_2026-11-13.md);
  [Nov 16 validation](evidence/validation_2026-11-16/REPORT.md).
- **M8 handover archive:** [M8 Python interface handover](HANDOVER_M8.md).
- **Boundary and pore development:** [original handoff](HANDOFF_NONPERIODIC_BC.md),
  [staggered schedule](DESIGN_BC_PORE_SCHEDULE_2026-11-16.md),
  [Nov 16 status and corrections](STATUS_NONPERIODIC_BC_2026-11-16.md),
  [test5 alignment](DESIGN_PORE_TEST5_ALIGNMENT.md) and
  [discrete audit](DESIGN_PORE_TEST5_DISCRETE_MATCH.md),
  [test6 probe](DESIGN_W03_TEST6_PROBE.md),
  [alignment roadmap](ROADMAP_PORE_SLOTH_ALIGNMENT.md),
  [pore onset](PORE_ONSET_2026-11-12.md), and
  [joint demonstration protocol](DESIGN_PORE_JOINT_DEMONSTRATION.md).
- **Thermal investigation:** the [old mobility-ceiling hypothesis](DESIGN_MOBILITY_CEILING.md)
  was resolved by the [latent-sign correction](DESIGN_THERMAL_LATENT_SIGN.md).
- **Performance:** [pore/core plan](PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md)
  and [historical 32-rank comparison](evidence/performance_2026-11-17/FULL_CASE_C082C45_VALIDATION.md).
  This is not the matched configuration of the full CUDA Example 18 run.

Generate the API reference with `doxygen Doxyfile` (output:
`build/doxygen/html/`) and check warnings with `./scripts/check_docs.sh`.
Keep user instructions in the manual, method explanations in the theory
pages, and measured results with their inputs in evidence records.
