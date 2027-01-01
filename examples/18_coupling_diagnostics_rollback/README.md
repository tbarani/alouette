# 18: Coupling diagnostics, transactional rollback, and restart

**Teaches:** How to inspect `SolveReport` (`converged`, `iterations`,
`residual`, `tolerance`, `failing_problem`) and `CouplingBase::lastReport()`,
handle forced non-convergence with transactional rollback, verify bit-identical
retry parity against a clean reference, and resume from an HDF5 `FieldState`
checkpoint.

Both the C++ driver and its Python mirror couple `spinodal_ch`
(`SpectralEvolutionProblem`) with periodic thermal homogenization
(`HomogenizationProblem`) under `StaggeredCoupling`, force `thermal_hom` to
hit `max_iter=1` on step 1, verify rollback, restore `max_iter=500`, retry,
write `out_coupling_diag/state.h5`, reload into fresh objects, and finish the
run matching the uninterrupted clean reference.

## Build and run (C++)

```bash
cmake --build build --target coupling_diagnostics_rollback
OMP_NUM_THREADS=1 ./build/examples/coupling_diagnostics_rollback 4 out_coupling_diag
```

## Run (Python)

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python3 examples/18_coupling_diagnostics_rollback/coupling_diagnostics_rollback.py 4 out_coupling_diag
```
