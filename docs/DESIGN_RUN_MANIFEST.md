# Resolved run manifests and build provenance (2026-11-13)

## Contract

The two CLI drivers (`phase_field_run`, `fission_gas_run`)
write **`<output-directory>/runManifest.json`** after initialization/restart and
again after successful stepping, outputs and diagnostics. The first record has
`driver.status="configured"` and zero completed steps; only the final record is
marked `completed`. A failed/interrupted run can leave the configured record;
it is **not** a progress counter or a success certificate. The actual number of
successful steps is counted independently of the requested count. Both counts are
for this invocation, not the lifetime of a restarted simulation.

The file is a **configuration snapshot**, not a checkpoint, field digest, full
execution history, or proof that the scientific formulation is validated. It has
schema `alouette-run-manifest`, version **1**. A reused output directory replaces
the previous manifest; archive it separately if run history is required.

## Resolved facts versus caller context

The solver supplies:

- `snapshot_time`, global grid shape/length/spacing, periodic boundary condition,
  and z/y/x array convention (x-fastest).
- Model name, full canonical physics definition, diagnostic fingerprint and a
  `verified` flag meaning **identity available**, not scientifically validated.
  Custom models without identity explicitly report false/null. Unsupported
  FissionGas callbacks refuse as documented in
  [the physics identity contract](DESIGN_PHYSICS_IDENTITY.md).
- Integration version, actual scheme/filter/dt/substeps and ABM order/corrector/
  checkpoint-history policy; FFT implementation, c2c/r2c representation and
  transform normalization. No fields are transformed to make the manifest.
- Solver-communicator MPI size, each rank's real origin/shape, spectral shape and
  Kokkos execution concurrency; execution-space name and rank zero's MPI library
  string. This is not a measured CPU affinity, FFTW thread count, GPU capability
  check, or comparison of the dynamically loaded MPI libraries across ranks.
- Current embedded build information and the **latest successful load** on this
  solver: checkpoint path, restored time, stored numerical settings, requested
  permissions and accepted-change flags. Refused loads do not replace this
  record. Later `setDt`/`setSubsteps` changes appear in current integration
  settings, not retroactively in the restart report.

`driver` is a separate **caller-owned object**, never merged into solver facts.
CLI context includes command, requested/completed steps, resolved output cadence
and checkpoint settings where supported, and the **initializer actually used**.
Both CLI drivers also add `driver.output_format`, containing the exact selected
`ascii`, `binary`, or `hdf5` token (`ascii` when `--format` is omitted). This is
an additive caller-owned key: existing keys and manifest schema version 1 are
unchanged. It agrees with the frame/collector suffixes (`.vti`/`.pvti` + `.pvd`
for ASCII/binary, `.h5` + `.xmf` for HDF5); it does not alter the fission-gas
JSON `output` block or any checkpoint attribute.

The initializer record remains:

- Generic models: per-field resolved uniform/noise settings, default values and
  seed; the special grain initializer records its actual center/radius/width.
- Fission gas: uniform values, or resolved bubble radius, interface/profile width,
  center, grain-boundary axis and initial chemical potential. The existing
  one-curvature convention is explicitly recorded even in 3D, not changed.

On restart, unused initial-condition declarations/seeds are not presented as
applied: the initializer is simply `checkpoint` and its path. The path is **not a
content hash**, and the solver does not reconstruct that checkpoint's earlier run
history or originating build. No new HDF5 attribute or checkpoint format bump is
introduced in this slice.

## APIs and collective behavior

```cpp
const std::string json = solver.runManifest();
solver.writeRunManifest("out/runManifest.json", R"({"purpose":"comparison"})");
const std::string build = alouette::buildInfoJson(); // core/BuildInfo.h
```

```python
build = alouette.buildInfo()  # dict; no MPI/Kokkos initialization required
report = solver.runManifest({"purpose": "comparison"})
solver.writeRunManifest("out/runManifest.json", {"purpose": "comparison"})
```

Solver queries and writes are **collective over the solver's communicator**.
Common configuration/context and writer paths are compared in full against rank
zero; rank-local disagreement and JSON/identity errors refuse uniformly before
writing. Per-rank layout/concurrency are gathered explicitly. The returned report
is the same on every rank. Independent `MPI_COMM_SELF` solvers use their own rank
zero, not WORLD's rank-zero predicate.

The writer creates parent directories, writes/closes `path + ".tmp"` on rank zero,
then renames it to the destination and coordinates failures to all peers. A refused
validation leaves an existing manifest untouched. Failed filesystem writes can
leave the temporary file. This is atomic replacement on the local POSIX filesystem,
**not fsync-backed crash durability**; concurrent independent writers to the same
path are unsupported. No operation advances time, changes fields, or resets ABM
history. Caller context must be a JSON object; it is not independently verified.

## Build provenance: deliberately limited

A CMake build target snapshots tracked Git state **on every build**, generating a
private header only when its contents change. A commit between configure and build
is therefore reflected without requiring a manual reconfigure. Runtime queries
read embedded constants, never the source tree or Git executable.

`buildInfoJson()` / `alouette.buildInfo()` record project version, revision,
tracked-dirty status, compiler ID/version, build configuration, CMake version,
discovered Kokkos/heFFTe/HDF5 versions and requested Python/MGIS feature switches.
If Git is unavailable, revision is `unknown` and `tracked_dirty` is null. Missing
package-version information is `unknown`, not guessed. Builds work without Git.

Limitations are explicit in the record and/or this contract:

- The Git snapshot covers **tracked files only**. Untracked inputs are not captured.
  A dirty flag does not archive the patch. Source mutations during a build are
  unsupported; the snapshot is taken before compilation, not a source lock.
- No binary digest, full compiler/linker flags, dependency binary hashes, Spack
  lock, plugin identities, or reproducible-build certification are supplied.
  Configured package versions are not proofs of loaded-library identity.
- No arbitrary environment dump, source/build-directory path, hostname or secret
  configuration is harvested. Per-rank concurrency is observed through Kokkos.
- Builds and the new solver data members change the C++ ABI: rebuild consumers.
  The frozen C ABI header, numerical kernels and generated numerical baselines
  remain unchanged *for this slice* (the C ABI header was itself retired on
  2026-12-24, commit `4e2cff1`). No performance, GPU or large-rank validation
  claim is added.

## Gates

- `io.runManifest`, `io.run_manifest_np2`: 2D then 3D, c2c/r2c, resolved settings,
  layout coverage, atomic round trip, rank-local invalid context/settings/paths,
  preservation of an existing manifest on refusal, filesystem failure coordination,
  unchanged field bytes/clock, successful and refused restart recording, explicit
  ABM history reset reporting, and independent SELF writers on every WORLD rank.
- `m8.runManifest`: build query before init/after finalize, all three CLI files,
  resolved defaults and initializer/restart semantics, current versus stored dt,
  positive completed-step counts, configured status retained on a failed run,
  Python dict/context/query/write/refusal and ABM reset reporting.
- `cli.contract`: default and explicit `driver.output_format` tokens on both CLI
  drivers, collector/manifest agreement, and invalid or missing format values
  refused before output or manifest creation.
- `build.provenance_fallback`: Git-unavailable/unknown dependency versions, false
  feature flags and unchanged generated-header timestamp on an identical rebuild.

Full run-history capture, originating checkpoint build/field digests, dependency
binary provenance and cryptographic archival remain follow-ups, not implicit
guarantees of this first manifest schema.

## Executed verification

The default build completed. With `OMP_NUM_THREADS=1`, **51/51 targeted CTest
entries passed** (50.04 s): the four gates above plus the previous handwritten
identity slice's 47-entry regression matrix in
[DESIGN_PHYSICS_IDENTITY.md](DESIGN_PHYSICS_IDENTITY.md). The extended Python gate
was then re-run with positive-step and failed-run status assertions; all four
manifest/provenance gates passed again.

A fresh Release build with **`BUILD_SHARED_LIBS=ON` and
`ALOUETTE_BUILD_PYTHON=OFF`** also built the CLI and selected checks; **4/4 passed**:
`io.runManifest`, `io.run_manifest_np2`, `t.abi` and `t.abi_v2` (1.42 s; the two
`t.abi*` gates were retired on 2026-12-24, commit `4e2cff1`). This is
a compatibility check of that build configuration, not its full test suite.

Both generated-code baselines pass byte-identical, Doxygen 1.9.1 is warning-clean,
and no numerical golden/reference was changed. Neither the complete default
CTest suite nor MGIS was run for this slice. The previously reproduced
`t.monotone_schedule` archive-hash qualification remains unresolved and is not
reclassified as passed by these targeted results.
