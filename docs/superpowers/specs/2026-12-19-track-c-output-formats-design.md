# Track C: user-facing output formats

Date: 2026-12-19
Status: approved

## Intent

Expose the existing C++ `OutputFormat::VtiBinary` and `OutputFormat::Hdf5Xdmf` implementations through the CLI and Python so users can select binary VTI or parallel HDF5/XDMF output without writing C++.

## Goals

- Add `--format ascii|binary|hdf5` to both `phase_field_run` and `fission_gas_run`.
- Add `OutputSeries(..., format="ascii"|"binary"|"hdf5")` to Python.
- Keep `ascii` (`VtiAscii`) as the default everywhere.
- Record the selected format as an additive `output_format` key in the run manifest.
- Verify valid output, invalid-value refusals, CLI/Python behavior, and serial/MPI parity.

## Non-goals

- Change the default output format or existing ASCII bytes.
- Change the fission-gas JSON `output` block in this pass.
- Add Python `append` or `restart_time` arguments; those remain C++-only follow-ups.
- Add new HDF5 dependencies or `h5py`.
- Re-qualify GPU, HIP/SYCL, or multi-GPU behavior.

## Constraints

- `OutputFormat` and all three writers already exist in `include/alouette/io/Output.h` and `src/io/`.
- HDF5 is already a required parallel dependency of `alouette_core`.
- ASCII VTI is a byte-stability contract; existing Python and CLI tests depend on it.
- HDF5 writes are collective and use `(nz, ny, nx)` C-order datasets.
- The Spack Python environment has no `h5py`; Python-side HDF5 checks must use `h5dump` or a C++ anchor.
- MPI tests must carry `LABELS mpi` and keep `OMP_NUM_THREADS=1`.

## Approaches considered

1. **Shared strings at both frontends (selected).** One C++ string/enum conversion helper, CLI `--format ascii|binary|hdf5`, and Python string `format=`. One token table, minimal API churn, matches the existing `--fft` pattern. The Python surface is stringly typed.
2. **Bound Python enum.** Type-safe Python such as `alouette.OutputFormat.VtiBinary`, but more verbose and a larger binding surface; CLI still needs string tokens.
3. **Phase CLI before Python.** Smaller first step, but leaves the selected Track C scope incomplete.

## Selected design

- Add shared `OutputFormat` string conversion in `include/alouette/io/Output.h` / `src/io/Output.cxx` with strict whole-token parsing and named refusals.
- Parse `--format` in both CLI drivers, pass the enum to the explicit `OutputSeries` constructor, update usage/help, and add `output_format` to the manifest without changing existing keys.
- Add a Python `format=` keyword defaulting to `"ascii"`, translated through the same C++ helper; invalid strings throw a named `invalid_argument`/`ValueError` path consistent with existing bindings.
- Leave all existing constructors and call sites source-compatible and defaulting to `VtiAscii`.

## Acceptance evidence

- CLI help lists `--format`; each subcommand accepts all three tokens; unknown or missing values exit 2 and name `--format` without side effects.
- Python accepts all three strings, defaults to ASCII, and rejects unknown strings.
- Identical fields written through C++, CLI, and Python decode to the same values in all three formats; cover np=1 and an MPI case with the appropriate label.
- Existing `phase3.io_serial`, `phase3.io_mpi`, `io.vti`, `io.output_series_*`, CLI, and Python I/O tests remain green.
- Full Release serial/MPI suite, `scripts/check_docs.sh`, and codegen baseline pass after the final edit.
- Update `AGENTS.md`, `docs/USER_MANUAL.md`, `docs/DESIGN_CLI_CONTRACT.md`, `docs/DESIGN_M8_PYTHON.md`, and `docs/DESIGN_RUN_MANIFEST.md` to match the new surface.

## Builder-settled details

- Exact test placement and helper names follow existing project conventions.
- Binary VTI verification uses the existing C++ decoder/anchors; if `scripts/verify_vti.sh` accepts inline-base64 binary VTI, also run that independent reader check.
- Python HDF5 verification uses `h5dump` or the existing C++ read-back anchor rather than adding `h5py`.
