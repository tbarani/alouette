# Track C C1 Python I/O and ABM Controls Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose C++ output append/restart and ABM controls through Python, with malformed-collector refusal and independent serial/MPI evidence.

**Architecture:** Forward trailing Python arguments and Solver methods directly to the existing C++ APIs. Harden the two existing collector parsers only where reproduction proved arbitrary input is accepted and truncated; do not duplicate collector or integrator logic in Python.

**Tech Stack:** C++20, pybind11, Python 3 + NumPy, MPI/OpenMPI, parallel HDF5, PVD/XDMF, CTest.

**Spec:** `docs/superpowers/specs/2026-12-21-track-c-c1-python-io-abm-design.md` (approved, including the collector-validation amendment).

## Global Constraints

- Work in `/home/tb263902/projects/alouette/.worktrees/track-c-completion` on `2026-12-21-track-c-completion`. The base is public `main` at `4aed3f3`, followed by design commits `28ed072` and `45b1776`.
- This worktree has no `.spack-env`. Reuse the one existing environment without activating a second one:
  ```bash
  source /home/tb263902/projects/alouette/envAlouette.sh "$PWD/build"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DALOUETTE_WITH_GPU=OFF -DALOUETTE_WITH_MGIS=OFF \
    -DALOUETTE_BUILD_PYTHON=ON \
    -DALOUETTE_MPI_OVERSUBSCRIBE_FLAG=--oversubscribe
  ```
- Keep `OMP_NUM_THREADS=1`; re-run the configure command after every `tests/CMakeLists.txt` edit and before building a new target. Use a fresh build directory when changing compilers.
- Preserve exact `ascii`/`binary`/`hdf5` tokens, legacy ASCII bytes, manifest schema v1, the frozen C ABI, valid collector semantics, and strict `finalize()` behavior.
- C1 excludes GIL changes, `init_mpi`, other class bindings, packaging, new dependencies, and GPU/HIP/SYCL qualification. Commit only the paths listed in each task, preserve unrelated staged work, and include the required Mistral Vibe co-author trailer.
- Every MPI test carries `LABELS mpi`. All ranks construct/write collectively; rank 0 performs file checks only after collective operations. Release Python bindings before `finalize()`.
- Write focused tests first and record RED evidence. Do not weaken a test to match current behavior. Report only checks actually run after the final edit.
- Local commits are made only if separately authorized by the user. No push is authorized by this plan.

## Review Focus

1. **Legacy calls and `append=False` with a finite cutoff:** existing calls and default bytes must not change, and the cutoff must be ignored unless appending. Tasks 1–2 pin C++ truncation/reset behavior; Task 3 pins default/explicit-default identity and repeats truncation through Python.
2. **Arbitrary, truncated, missing, and valid-empty collectors:** arbitrary/truncated input must be refused before truncation; missing and valid-empty collectors resume at frame zero. Tasks 1–2 pin C++ behavior and unchanged malformed bytes; Task 3 repeats it through Python.
3. **Cutoff and frame-index boundaries:** entries with `time >= restart_time` are dropped, non-finite values impose no cutoff, and the next frame cannot collide with a retained suffix. Tasks 1–3 assert exact times and frame paths.
4. **Wrong scheme and invalid ABM values:** wrong-scheme calls raise named `RuntimeError`; invalid orders/steps raise `ValueError` without changing current values. Task 4 covers every setter/getter and checkpoint metadata.
5. **MPI stale files and rank-local parser failure:** stale outputs cannot satisfy the test, and a rank-0 malformed collector must produce a coordinated refusal rather than a hang or partial rewrite. Tasks 1–3 use stale-tree removal, a collective cleanup barrier, bounded CTest timeouts, and post-collective rank-0 checks.

---

### Task 1: Pin and harden PVD append/restart behavior

**Files:**
- Create: `tests/test_io_resume.cxx`
- Modify: `src/io/pvd.cxx`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: `OutputSeries(directory, label, OutputGrid, void*, OutputFormat, bool, double)`, `output_grid()`, and `Runtime::mpi_comm()`.
- Produces: `test_io_resume <pvd> <directory>` plus CTest entries `io.resume_pvd_1` and `io.resume_pvd_2`. Task 2 extends the same binary with `<xdmf>` mode and shared collector helpers.

- [ ] **Step 1: Write the PVD characterization and refusal tests**

  In `tests/test_io_resume.cxx`, define `CollectorEntry { double time; std::string file; }` and a rank-0 collector reader returning entries from `<DataSet timestep=... file=...>` tags. Use a small grid and one solver field. Rank 0 removes the stale test root before solver construction, followed by `MPI_Barrier`. Cover both `VtiAscii` and `VtiBinary` (they share PVD). Use independent subdirectories for independent scenarios; the first three cases below reopen the same collector in sequence:
  - Initial times `{0.0, 0.5, 1.0}`; reopen with `append=true, restart_time=NaN`: `frame_count()==3` before writing, then write `1.5` and require collector times `{0.0, 0.5, 1.0, 1.5}` and `frame_path(3)` to exist.
  - Reopen with `append=true, restart_time=0.5`: only time `0.0` remains, `frame_count()==1` before writing, and writing `0.75` uses `frame_path(1)`. The collector contains times `{0.0, 0.75}` and no entry at `0.5`, `1.0`, or `1.5`.
  - Reopen with `append=false, restart_time=0.0`: `frame_count()==0`; writing `2.0` leaves only time `2.0` at frame zero, proving truncation and that the cutoff is ignored.
  - A missing collector with `append=true` starts at frame zero.
  - A valid empty collector created without writes remains appendable at frame zero.
  - Arbitrary text `this is not a PVD collector\n` with `append=true` must throw `std::runtime_error` and leave the input bytes unchanged. This assertion is expected to fail before the fix.
  - Truncated `<DataSet timestep="0"` must also throw and remain unchanged.
  - On np=2, create the malformed file on rank 0, barrier, and require every rank to refuse collectively; do not allow a rank-local escape or deadlock.

- [ ] **Step 2: Register and build the anchor**

  Add `test_io_resume` linked to `alouette_test_free_energies` and `alouette_core`. Register `io.resume_pvd_1` and, under `ALOUETTE_MPIRUN`, `io.resume_pvd_2` with `-np 2`, `TIMEOUT 300`, and `LABELS mpi` on the np=2 test. Re-run the global configure command and build `test_io_resume`.

- [ ] **Step 3: Run the tests to verify the parser defect is RED**

  Run: `ctest --test-dir build -R '^io\.resume_pvd_(1|2)$' -V`.
  Expected: append/cutoff/default cases pass; arbitrary-text refusal fails because the current parser accepts zero entries and truncates the file. Truncated-entry refusal already passes. Preserve the complete log.

- [ ] **Step 4: Implement the minimal PVD validation fix**

  In `parse_existing_pvd`, before returning entries and before the constructor can open with `std::ios::trunc`, require the VTK root and collection open/close structure in the correct order. Missing or truncated structure throws `std::runtime_error` containing `PvdWriter`, `malformed collector`, and the path. Keep valid empty collections, existing entry parsing, cutoff, and frame-index rules unchanged. Do not add an XML dependency.

- [ ] **Step 5: Run the tests to verify the fix is GREEN**

  Rebuild `test_io_resume` and rerun `ctest --test-dir build -R '^(io\.resume_pvd_(1|2)|io\.output_series_(1|4)|io\.vti)$' -V`.
  Expected: all selected tests pass, arbitrary/truncated bytes remain untouched after refusal, and valid empty/missing collectors still resume at frame zero.

- [ ] **Step 6: Commit**

  ```bash
  git add tests/test_io_resume.cxx src/io/pvd.cxx tests/CMakeLists.txt
  git commit -F - -- tests/test_io_resume.cxx src/io/pvd.cxx tests/CMakeLists.txt <<'EOF'
Harden PVD append collector validation

Generated by Mistral Vibe.
Co-Authored-By: Mistral Vibe <vibe@mistral.ai>
EOF
  ```

### Task 2: Pin and harden XDMF append/restart behavior

**Files:**
- Modify: `tests/test_io_resume.cxx`
- Modify: `src/io/xdmf.cxx`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: Task 1's `test_io_resume` helpers and `OutputGrid`.
- Produces: `test_io_resume <xdmf> <directory>` plus CTest entries `io.resume_xdmf_1` and `io.resume_xdmf_2`.

- [ ] **Step 1: Extend the anchor to XDMF**

  Add `<xdmf>` mode using `Hdf5Xdmf` and an explicit valid `OutputGrid`. Read temporal entries from each Uniform `<Grid>` block's `<Time Value="...">` and HDF reference. Repeat Task 1's append, finite-cutoff, append-false, missing-collector, and valid-empty assertions with exact times and frame paths.
  - Arbitrary text `this is not an XDMF collector\n` must throw and remain byte-identical; this is expected to fail before the fix.
  - A truncated temporal collection or unclosed Uniform `<Grid>` must throw and remain unchanged.
  - A valid empty temporal collection remains appendable at frame zero.
  - Repeat the rank-0-created malformed-file case on np=2 and require coordinated refusal on every rank.

- [ ] **Step 2: Register and build the XDMF anchor**

  Add `io.resume_xdmf_1` and `io.resume_xdmf_2` with the same timeout/label rules as Task 1. Re-run configure and rebuild `test_io_resume`.

- [ ] **Step 3: Run the tests to verify the parser defect is RED**

  Run: `ctest --test-dir build -R '^io\.resume_xdmf_(1|2)$' -V`.
  Expected: valid append/cutoff cases pass; arbitrary-text refusal fails because the current parser accepts zero entries and truncates. Truncated-entry refusal already passes. Preserve the complete log.

- [ ] **Step 4: Implement the minimal XDMF validation fix**

  In `parse_existing_xdmf`, before any truncation, require the Xdmf root and a temporal collection with balanced Grid open/close depth through the collection's closing tag and the root closing tag. A simple marker-presence check is insufficient because nested Uniform grids also close with `</Grid>`. Missing/unbalanced structure throws `std::runtime_error` containing `XdmfWriter`, `malformed collector`, and the path. Preserve valid empty collections and all existing entry/cutoff/frame-index behavior; add no dependency.

- [ ] **Step 5: Run the tests to verify the fix is GREEN**

  Rebuild and run `ctest --test-dir build -R '^(io\.resume_(pvd|xdmf)_(1|2)|phase3\.io_(serial|mpi)|io\.output_series_(1|4))$' -V`.
  Expected: all selected tests pass, malformed bytes remain untouched, and valid empty/missing collectors still resume at frame zero.

- [ ] **Step 6: Commit**

  ```bash
  git add tests/test_io_resume.cxx src/io/xdmf.cxx tests/CMakeLists.txt
  git commit -F - -- tests/test_io_resume.cxx src/io/xdmf.cxx tests/CMakeLists.txt <<'EOF'
Harden XDMF append collector validation

Generated by Mistral Vibe.
Co-Authored-By: Mistral Vibe <vibe@mistral.ai>
EOF
  ```

### Task 3: Expose OutputSeries append/restart through Python

**Files:**
- Modify: `src/python/output.cxx`
- Create: `tests/python/io_resume.py`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: Tasks 1–2's verified C++ contract and the existing `PyOutputSeries` wrapper.
- Produces: `PyOutputSeries(directory, label, solver, format, append=false, restart_time=NaN)` and CTest entries `m8.io_resume_1` and `m8.io_resume_2`.

- [ ] **Step 1: Write the independent Python serial/MPI test**

  Create `tests/python/io_resume.py`, using small `mms_ch` solvers and independent PVD/XDMF entry parsing. The same script runs at np=1 and np=2:
  - Before solver construction, rank 0 creates a stale output tree containing a sentinel and then removes that tree; a collective `solver.gather(0)` cleanup barrier follows solver construction. Later rank-0 checks prove the sentinel is absent.
  - In independent directories, compare default construction versus explicit `append=False, restart_time=NaN`: ASCII frame and collector bytes are identical; binary/HDF5 decoded values and collector entries are identical.
  - `append=False` with finite `restart_time` truncates and resets to frame zero.
  - `append=True` with NaN and with `math.inf` preserves entries and resumes frame numbering; finite cutoff drops entries at or after the cutoff and resumes without colliding with retained suffixes.
  - Missing and valid-empty collectors resume at frame zero.
  - Arbitrary and truncated collectors raise `RuntimeError` on every rank and remain byte-identical; no new frame is written.
  - Cover all three formats and `.pvd`/`.xmf` plus `.vti`/`.pvti`/`.h5` suffixes. Rank 0 checks files only after collective writes and strict finalization; non-zero ranks return only after those collectives.

- [ ] **Step 2: Register the Python tests**

  Add `m8.io_resume_1` and `m8.io_resume_2` with `PYTHONPATH=${PROJECT_BINARY_DIR}/python`, `TIMEOUT 300`, and `SKIP_RETURN_CODE 77`; the np=2 test uses `${ALOUETTE_MPIRUN} -np 2` and `LABELS mpi`. Re-run configure.

- [ ] **Step 3: Run the serial test to verify the missing interface is RED**

  Run: `ctest --test-dir build -R '^m8\.io_resume_1$' -V`.
  Expected: FAIL with `TypeError` for unexpected `append`/`restart_time` constructor arguments. Preserve the log before editing the binding.

- [ ] **Step 4: Implement direct constructor forwarding**

  In `src/python/output.cxx`, include `<limits>` and extend `PyOutputSeries` with `bool append` and `double restart_time`, documenting both parameters. Pass them to the existing full C++ `OutputSeries` constructor after `output_format`.
  Extend `py::init` with `bool, double`, `py::arg("append") = false`, and `py::arg("restart_time") = std::numeric_limits<double>::quiet_NaN()`. Keep `py::keep_alive<1, 4>()`, member order, strict format parsing, and all existing methods unchanged. Document that the cutoff applies only when appending and that construction is collective.

- [ ] **Step 5: Run the tests to verify the binding is GREEN**

  Build `alouette_py` and run:
  ```bash
  ctest --test-dir build -R '^(m8\.io_resume_(1|2)|m8\.io_formats_(1|2)|m8\.binding_contract|m8\.embedding_contract|io\.resume_(pvd|xdmf)_(1|2))$' -V
  ```
  Expected: all selected tests pass, including stale-sentinel removal, coordinated malformed-collector refusal, default compatibility, and strict finalize.

- [ ] **Step 6: Commit**

  ```bash
  git add src/python/output.cxx tests/python/io_resume.py tests/CMakeLists.txt
  git commit -F - -- src/python/output.cxx tests/python/io_resume.py tests/CMakeLists.txt <<'EOF'
Expose output append and restart through Python

Generated by Mistral Vibe.
Co-Authored-By: Mistral Vibe <vibe@mistral.ai>
EOF
  ```

### Task 4: Expose ABM order and corrector controls

**Files:**
- Modify: `src/python/solver.cxx`
- Create: `tests/python/abm_controls.py`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: `PySolver::solver()` and the existing C++ ABM setters/getters.
- Produces: six Solver methods and CTest entry `m8.abm_controls`.

- [ ] **Step 1: Write the ABM contract test**

  Create `tests/python/abm_controls.py` with small stabilized and ABM solvers:
  - ABM getters initially return predictor order `2`, corrector order `2`, and corrector steps `0`.
  - Set/get predictor and corrector orders at `1`, `5`, and an intermediate value; set/get corrector steps at `0` and a positive value.
  - Orders `0` and `6`, and corrector steps `-1`, raise `ValueError` naming the corresponding control; current values remain unchanged after each refusal.
  - Every control on a stabilized solver raises `RuntimeError` containing `scheme="abm"`.
  - Set orders `3` and `4`, steps `2`, advance three steps so ABM history is saved, then save and reload the same solver's checkpoint. Require `stored_predictor_order==3`, `stored_corrector_order==4`, and `stored_corrector_steps==2` to agree with the getters.
  - Release all solvers, model, and grid before `alouette.finalize()`.

- [ ] **Step 2: Register the test**

  Add `m8.abm_controls` with `PYTHONPATH=${PROJECT_BINARY_DIR}/python`, `TIMEOUT 180`, and `SKIP_RETURN_CODE 77`. Re-run configure.

- [ ] **Step 3: Run the test to verify the missing methods are RED**

  Run: `ctest --test-dir build -R '^m8\.abm_controls$' -V`.
  Expected: FAIL with `AttributeError` for the missing ABM getter/setter. Preserve the log.

- [ ] **Step 4: Implement checked ABM forwarding**

  In `src/python/solver.cxx`, add mutable and const helpers with these signatures:
  ```cpp
  alouette::AdamsBashforthMoulton&
  abm_ref(alouette::StabilizedSemiImplicit& solver);
  const alouette::AdamsBashforthMoulton&
  abm_ref(const alouette::StabilizedSemiImplicit& solver);
  ```
  Each uses `dynamic_cast` and throws `std::runtime_error("Solver: ABM controls require scheme=\"abm\"")` on failure. Add the six `.def` methods near the other time-integration controls, forwarding directly to the C++ setters/getters with `py::arg("order")` or `py::arg("steps")`. Do not duplicate validation or history state.

- [ ] **Step 5: Run the tests to verify the controls are GREEN**

  Build `alouette_py` and run:
  ```bash
  ctest --test-dir build -R '^(m8\.abm_controls|m8\.checkpoint_integration|phase3\.abm_checkpoint_serial|test_abm.*)$' -V
  ```
  Expected: all selected tests pass, including defaults, boundaries, refusal atomicity, wrong-scheme errors, and checkpoint metadata.

- [ ] **Step 6: Commit**

  ```bash
  git add src/python/solver.cxx tests/python/abm_controls.py tests/CMakeLists.txt
  git commit -F - -- src/python/solver.cxx tests/python/abm_controls.py tests/CMakeLists.txt <<'EOF'
Expose ABM controls through Python Solver

Generated by Mistral Vibe.
Co-Authored-By: Mistral Vibe <vibe@mistral.ai>
EOF
  ```

### Task 5: Update documentation and run full verification

**Files:**
- Modify: `AGENTS.md`
- Modify: `docs/DESIGN_M8_PYTHON.md`
- Modify: `docs/USER_MANUAL.md`

**Interfaces:**
- Consumes: the verified C1 interfaces from Tasks 1–4.
- Produces: documentation matching the implemented surface and a fully verified branch.

- [ ] **Step 1: Update the user and design documentation**

  Document the exact `OutputSeries(..., format="ascii", append=False, restart_time=NaN)` signature, collective append/cutoff behavior, valid-empty/missing collector behavior, malformed-collector refusal, and all six ABM methods with defaults `2/2/0`, order range `1..5`, steps `>= 0`, and wrong-scheme `RuntimeError`. Remove the statement that Python `append`/`restart_time` remain C++-only. State explicitly that C1 does not change the GIL policy or other Track C slices.

- [ ] **Step 2: Run documentation and diff checks**

  Run: `./scripts/check_docs.sh && git diff --check && git diff --check public/main...HEAD`.
  Expected: Doxygen is warning-clean and no whitespace errors are reported.

- [ ] **Step 3: Run the complete final verification**

  Re-run configure if needed, then:
  ```bash
  cmake --build build -j8 && \
  cmake --build build --target run-ctest && \
  ./scripts/check_codegen_baseline.sh && \
  ./scripts/check_fission_gas_baseline.sh
  ```
  Expected: build and both CTest phases exit 0; record the actual serial/MPI counts. Both codegen baselines pass. Do not claim any count not present in the fresh log.

- [ ] **Step 4: Inspect and commit the final deliverable**

  Review `git diff --stat public/main...HEAD`, `git status --short`, and the final diff for unintended files or ABI changes. Then commit only the three documentation files:
  ```bash
  git add AGENTS.md docs/DESIGN_M8_PYTHON.md docs/USER_MANUAL.md
  git commit -F - -- AGENTS.md docs/DESIGN_M8_PYTHON.md docs/USER_MANUAL.md <<'EOF'
Document Python output resume and ABM controls

Generated by Mistral Vibe.
Co-Authored-By: Mistral Vibe <vibe@mistral.ai>
EOF
  ```
