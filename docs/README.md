# Documentation index

Start with the [user manual](USER_MANUAL.md) for running Alouette or the
[theory manual](THEORY_ALOUETTE.md) for choosing and understanding a solver.
The [examples](../examples/README.md) contain runnable inputs. The
[implementation guide](IMPLEMENTATION.md) and [contributor notes](../AGENTS.md)
cover extending and testing the code.

## Current scope and evidence

| Area | Current scope | Evidence and remaining limits |
|---|---|---|
| Periodic phase field | Host; specific model families and integrators also qualified on CUDA | [Conformance audit](M3_CONFORMANCE_AUDIT.md), [G9 ABM](evidence/gpu_2026-11-18/G9_PROGRESS.md), [G5–G7 periodic GPU slices](evidence/gpu_2026-11-18/) |
| Periodic homogenization and property mapping | Host default; opt-in GPU (`device`/`cuda`) for C++ thermal and built-in elastic fixed points, Python `ThermalCell`, and property mapping | [G11](evidence/gpu_2026-11-18/G11_PROGRESS.md), [thermal](DESIGN_M4_HOMOGENIZATION.md), [elastic](DESIGN_M5_ELASTICITY.md), [pipeline](DESIGN_M6_PIPELINE.md); MGIS and Newton remain Host-only |
| Mixed-boundary heat conduction | Host-only 2D Cartesian finite-volume library path (`BoundaryGrid`, `BoundaryConduction`); no CLI workflow | Covered by unit tests (`test_boundary_conduction`, `bc.*`); no AMR, arbitrary boundaries, or physical validation implied |
| Python and output | Host and qualified GPU solver surfaces; owned copies on device; VTK (ASCII/binary) and parallel HDF5 + XDMF | [Python design](DESIGN_M8_PYTHON.md); supported two-axis `.pvti` has a real-reader check |
| Scale and coupling | MPI decomposition, shared-device CUDA correctness, and frozen C coupling ABI v2 | [Rank bounds](HEFFTE_LIMITATION.md), [G7 distributed CUDA](evidence/gpu_2026-11-18/G7_PROGRESS.md), [coupling](DESIGN_SLOTH_COUPLING.md). HIP/SYCL hardware qualification, separate-device/inter-node GPU scaling, and ≥1024-rank weak scaling are unqualified. |

> **Provenance note.** This repository was split from a larger pre-release
> tree. Qualification records that interleave the retained physics with the
> extracted workstream (G8, G10, G12, G13 and the 2026-11 validation and
> performance suites) are archived outside this repository; the records kept
> here cover only the current scope. Fresh qualification evidence is generated
> by the current test suite.

## Methods and contracts

| Topic | Reference pages |
|---|---|
| Fourier methods and integration | [FFT theory](THEORY_FFT.md), [phase-field theory](THEORY_PHASE_FIELD.md), [r2c](DESIGN_R2C.md), [heFFTe limits](HEFFTE_LIMITATION.md), [FFT and physics audit](AUDIT_FFT_AND_PHYSICS.md) |
| Grand potential and variable coefficients | [Grand-potential design](DESIGN_M3_GRAND_POTENTIAL.md), [variable mobility](DESIGN_M3_VARIABLE_MOBILITY.md), [flux-divergence transport](DESIGN_THERMAL_FLUX_TRANSPORT.md), [thermal latent sign](DESIGN_THERMAL_LATENT_SIGN.md), [resolved mobility-ceiling hypothesis](DESIGN_MOBILITY_CEILING.md) |
| Fission gas | [Constitutive laws](DESIGN_AAGESEN_UO2.md), [transport PDE](DESIGN_FISSION_GAS_PDE.md), [interfaces](DESIGN_STAGE4_INTERFACE.md), [3D and persistence](DESIGN_STAGE5_MULTID.md) |
| Homogenization and inputs | [Homogenization theory](THEORY_HOMOGENIZATION.md), [thermal](DESIGN_M4_HOMOGENIZATION.md), [elastic/MGIS](DESIGN_M5_ELASTICITY.md), [mapping pipeline](DESIGN_M6_PIPELINE.md), [VTK/PNG input](DESIGN_VOXEL_INPUT.md) |
| Frontends and runtime | [CLI contract](DESIGN_CLI_CONTRACT.md), [Python design](DESIGN_M8_PYTHON.md), [M8 handover](HANDOVER_M8.md), [GPU design and qualification](DESIGN_M7_GPU.md), [workload report](DESIGN_WORKLOAD_REPORT.md) |
| Run and restart identity | [Physics and numerical identity](DESIGN_PHYSICS_IDENTITY.md), [resolved run manifest](DESIGN_RUN_MANIFEST.md) |
| Project and coupling | [Development contract](DEVELOPMENT_PLAN.md), [verification philosophy](PHILOSOPHY.md), [SLOTH/guepier coupling ABI](DESIGN_SLOTH_COUPLING.md), [temperature-dependent coupling](DESIGN_SLOTH_COUPLING_TEMPERATURE.md) |

Generate the API reference with `doxygen Doxyfile` (output:
`build/doxygen/html/`) and check warnings with `./scripts/check_docs.sh`.
Keep user instructions in the manual, method explanations in the theory
pages, and measured results with their inputs in evidence records.
