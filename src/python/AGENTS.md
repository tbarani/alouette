# Python Bindings & I/O Rules (`src/python/`, `src/io/`)

- **SPMD & array layout:** `alouette_py` -> `alouette` is SPMD with C-order
  `(Nz, Ny, Nx)` arrays. `gather` returns an array on rank 0 and `None`
  elsewhere. Call collectives (`step`, `lyapunov`, `gather`, checkpoint I/O,
  `OutputSeries` construction/write) on every rank.
- **Safety & lifecycle:** Never include `pybind11.h` outside `src/python/`, and
  never include `HeffteBackend.h` in Python bindings. Never expose `data()`; use
  guarded `hostData()`. `Field::host(i,j)` throws when `Nz > 1`. `finalize()`
  refuses while bindings/views stay alive; `init -> finalize -> init` refuses
  after owned teardown.
- **Numeric pybind11 overloads:** When a wrapper accepts Python `int`/`float`
  (e.g., `ScalarRef`), bind a `py::int_` overload before `double` that rejects
  `py::bool_` with `py::type_error`.
- **Execution strings:** Report `"host"` / `"device"` (`"cuda"` is input-alias
  only).
- **`OutputSeries` formats & resume contract:**
  - Signature: `OutputSeries(dir, label, solver, format="ascii", append=False, restart_time=NaN)`.
  - Exact tokens: `"ascii"` (default, 12/line, `setprecision(17)`, byte-stable
    `.vti`/`.pvti` + `.pvd`), `"binary"` (inline base64 `.vti`/`.pvti` + `.pvd`),
    `"hdf5"` (collective `.h5` + `.xmf` XDMF 3.0). Drivers record
    `driver.output_format`.
  - `append=False` truncates/resets and ignores `restart_time`. With
    `append=True`, missing or valid-empty collectors resume at frame zero;
    finite `restart_time` drops entries with `time >= restart_time`; non-finite
    values impose no cutoff; resumed frame index is broadcast; arbitrary or
    truncated collectors refuse **before** truncation with coordinated MPI
    failure (bytes unchanged).
  - `.pvti` pieces share 1 point layer; verify with `scripts/verify_vti.sh`.
  - Parallel HDF5 checkpoints use `(nz, ny, nx)` C-order and validate before
    mutating state (`h5dump -H`). Raw `.h5` container bytes are timing-dependent
    (HDF5 object track times); do not claim raw `.h5` byte stability.
- **ABM controls (`Solver`):** `setPredictorOrder`/`predictorOrder`,
  `setCorrectorOrder`/`correctorOrder`, `setCorrectorSteps`/`correctorSteps`
  (defaults `2/2/0`, orders `1..5`, steps `>= 0`). Invalid values raise
  `ValueError` without changing state; non-ABM schemes raise `RuntimeError`
  containing `scheme="abm"`.
