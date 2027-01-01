# 19: Exact assembled ABM `FieldState` v2 checkpoint and restart

**Teaches:** How `SpectralEvolutionProblem::saveStateCheckpoint` and
`loadStateCheckpoint` persist exact multistep Adams–Bashforth–Moulton (ABM)
history under `alouette_field_state` format version 2, matching an
uninterrupted trajectory after splitting mid-run while keeping externally owned
inputs (`T`) supplied by the caller.

## Build and run (C++)

```bash
cmake --build build --target abm_fieldstate_restart
OMP_NUM_THREADS=1 ./build/examples/abm_fieldstate_restart 6 out_abm_restart
```

## Run (Python)

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python3 examples/19_abm_fieldstate_restart/abm_fieldstate_restart.py 6 out_abm_restart
```
