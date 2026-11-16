# Workload report and memory preflight (2026-11-16)

## Scope

Branch `audit/physics-identity`, commit `bf9f3ac`. Same-machine,
same-toolchain result (GCC 11.4.0, OpenMPI 4.1.8, heFFTe 2.4.1, 4 physical
cores). The main pore-migration working tree was not modified.

This records the validation of the source-derived solver workload/memory report
(`docs/DESIGN_WORKLOAD_REPORT.md`): the C++/Python accounting, the
`phase_field_run --report` / `--report-only` CLI surface, and the
predicted-versus-measured peak-RSS gate. It is not a benchmark and supports no
speedup or GPU claim.

## Results

| Check | Result |
|---|---|
| Targeted slice (`solver.workload_report`, `cli.workload_report`, `cli.phase_field_run`, `m8.binding_contract`, `m8.transfer_local_{1,2}`) | **6/6** |
| Default suite (Release, Python ON, MGIS OFF) | **262/262** (173 serial + 89 MPI) |
| MGIS suite (Release, Python ON, MGIS ON) | **274/274** (181 serial + 93 MPI) |
| Doxygen | warning-clean |

The default suite was run at `bf9f3ac` after the feature commit; the MGIS tree
was re-configured and rebuilt from the same commit. The logs are the ctest
`--output-on-failure` output, so a passing run retains the per-test progress
lines and the final summary.

## Measured memory

`test_workload_report` compares two fresh processes at 128² and 256²
(`spinodal_ch`, r2c, stabilized). The predicted delta is the difference in the
report's solver-owned buffers; the measured delta is the difference in
`VmHWM` from `/proc/self/status`. The difference cancels the fixed
MPI/Kokkos/allocator baseline.

```text
measured/predicted delta = 1.397 (predicted 3.762 MiB, measured 5.254 MiB)
measured RSS delta is at least the predicted buffer delta      ok
measured RSS delta stays inside the documented envelope        ok
```

The lower bound is the gate: an estimate that undercounts the solver's own
buffers would defeat the preflight. The upper envelope is
`4 × predicted + 16 MiB`, deliberately loose; it catches gross over-allocation
or a leak, not a small regression. The ratio is the measured envelope for the
costs the report excludes (heFFTe plans/workspace, MPI buffers, allocator
overhead, output/checkpoint staging, model-owned storage) on this toolchain.
It is not a portable constant.

## Commands

```bash
cmake -S . -B build -Wno-dev
cmake --build build --target alouette alouette_py test_workload_report -j4
ctest --test-dir build -R '^(solver\.workload_report|cli\.workload_report|cli\.phase_field_run|m8\.binding_contract|m8\.transfer_local_[12])$' --output-on-failure
ctest --test-dir build -j4 --output-on-failure
cmake -S . -B build-mgis -Wno-dev
cmake --build build-mgis -j4
ctest --test-dir build-mgis -j4 --output-on-failure
./scripts/check_docs.sh
```

## Limits

- No GPU measurement; the report is host-memory only.
- The report is not an allocation-free dry run: `--report-only` constructs the
  solver, because that allocation is what it describes.
- The measured leg is a process peak, not a per-allocation trace; a transient
  allocation freed before the peak is invisible.
- The unit leg pins the accounting for `spinodal_ch` (r2c/c2c),
  `ThermalPhaseField` (2D/3D) and ABM; other models use the same source-derived
  categories but are not separately pinned.
- Anderson history and `LaminateLaw`'s dense stiffness fields are separate
  owners and are not covered here (audit items 5 and 8).

The logs are indexed with byte counts and SHA256 in `MANIFEST.md`.
