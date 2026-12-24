# CLI usability contract (2026-11-16)

This is the next usability slice after physics identity and resolved manifests.
It covers the three simulation commands (the separate offline batch program it
originally excluded was retired on 2026-12-24, commit `4e2cff1`).
It deliberately does not claim a full schema-validation or resource-preflight API.

## Numeric command-line values

All three drivers use `src/cli/Arguments.{h,cxx}` rather than independent
`atol`/`atof` or `strtol`/`strtod` paths. Integer and floating parsing use
locale-independent C++ `from_chars` and require **the whole token** to match.

| Option | Contract |
|---|---|
| `--steps`, `--snapshot-every`, `--checkpoint-every` where supported | Non-negative decimal integer fitting `long`; zero remains legal |
| `--seed` (generic driver) | Decimal integer in `[0, UINT_MAX]`, with no narrowing/wrapping |
| `--dt` | Positive finite representable decimal/scientific `double` |

Integers accept digits only, with no sign or whitespace. Floating syntax follows
`from_chars(general)` (e.g. `.5`, `1e-3`); leading plus, hexadecimal syntax,
whitespace, trailing characters, NaN/Inf, and overflow/underflow errors refuse.
This deliberately tightens the drivers' former acceptance of some `strtod`
spellings as well as fixing the generic/fission drivers' silent prefix parsing.

Usage errors name the option and exit **2**. Missing values at the end, or a long
option immediately followed by another long option, refuse consistently. A path
beginning with `--` can be supplied as `./--name`; an equals-form option syntax is
not added. Fission-gas missing-value errors now unwind through the normal runtime
finalization path instead of `std::exit` inside its parser. Repeated command-name
tokens are not accepted as options. Repeated valid value flags retain their
existing last-value-wins behavior.

Numeric refusals happen during argument parsing, before model/config-file access,
solver construction, output directories, manifests or checkpoints. Simulation
drivers still initialize MPI/Kokkos before their normal argument loop; this slice
does **not** claim all usage errors are allocation-free. JSON numeric/schema
coercion and cross-option validation remain separate follow-ups.

## Snapshot output formats (Track C, 2026-12-19)

`phase_field_run` and `fission_gas_run` both accept
`--format ascii|binary|hdf5`. The tokens are exact whole strings: no case
folding, whitespace trimming, or aliases are accepted.

| Token | Frame and collector | Encoding |
|---|---|---|
| `ascii` | `.vti` serial / `.pvti` MPI frames, `.pvd` collector | Legacy 17-digit ASCII; default and byte-stable |
| `binary` | `.vti` serial / `.pvti` MPI frames, `.pvd` collector | Inline base64, little-endian Float64 with UInt64 byte count |
| `hdf5` | `.h5` frames, `.xmf` XDMF 3.0 collector | Collective parallel HDF5, `(nz, ny, nx)` C-order datasets |

Unknown, empty, case-variant, or whitespace-padded values and missing values
exit **2**, name `--format`, and do not create the requested output directory.
Validation completes before model/JSON access, solver construction, and output
initialization; MPI may already have been initialized by the driver guard.
Both drivers add the selected token as additive caller-owned
`driver.output_format` context. Existing manifest keys and schema version 1 are
unchanged, and the fission-gas JSON `output` block is not extended.

## Informational commands

These requests return **0**, print to stdout and run before MPI/Kokkos init:

```text
alouette                     (global help)
alouette --help               (-h also supported)
alouette --version
alouette <command> --help
alouette <command> --version
```

Command help prints the corresponding supported flags. Version reports the
embedded project version, build-time revision and tracked-dirty status, with the
limits described in [DESIGN_RUN_MANIFEST.md](DESIGN_RUN_MANIFEST.md). Extra
arguments are not silently ignored just because `--help`/`--version` appears.
Unknown/missing command forms other than the no-argument help request exit 2.

There is **no `--dry-run` yet**. `phase_field_run --report` / `--report-only`
print the source-derived solver-owned workload and memory accounting
([DESIGN_WORKLOAD_REPORT.md](DESIGN_WORKLOAD_REPORT.md)), but they construct the
real solver: that is a measured preflight, not an allocation-free dry run. An
allocation-free preflight needs a separate validated resource/configuration
contract.

## README corrections and gates

README no longer advertises an obsolete suite count, a transient `/tmp`
activation prerequisite, elastic homogenization as future work, or the thermal cell
Python binding as absent. Its grand-potential description now identifies evolved
composition/recovered potential, and its Python snippet uses a supported array
and releases runtime-owning objects before strict finalization. The legacy cubic
alias, restart permissions, manifests and hardware-validation limits are explicit.

- `cli.arguments`: pure C++ parser boundaries (`LONG_MAX`, `INT_MAX`, `UINT_MAX`),
  overflow, signs/whitespace/trailing data, finite positive dt, scientific notation.
- `cli.contract`: all three commands; help/version with empty stderr and no
  runtime initialization diagnostics; malformed values/missing values with named
  exit-2 errors before config-file access/output; valid zero counts and scientific
  dt reflected in manifests. It also checks exact format tokens, side-effect-free
  refusals, collector suffixes, and default/explicit `driver.output_format` on
  both periodic drivers. This runs with the codegen Python even when bindings
  are disabled.
- `m8.io_formats_1` / `m8.io_formats_2`: independent ASCII/base64/HDF5 decoders
  compare C++, CLI, and Python values bit-for-bit, including both base64 tail
  residues and np=2 collective pieces against gathered solver state.
- `m8.readme_smoke`: executes the **actual README Python fenced snippet**, checks
  its output collector and clean finalization. The Spack activation/bootstrap
  procedure itself is not reinstalled or certified by this smoke test.

The first broader regression run passed 56/57 entries. An existing CLI
script had an exact diagnostic-fragment check for `expected an integer`, while
the unified parser initially used different wording. The common parser now
preserves that phrase and adds its representable-range/domain explanation. The
existing test script and all range/domain checks are unchanged; no numerical
reference was re-recorded to resolve that failure.

## Executed verification (2026-11-16)

The default build completed and **57/57 targeted CTest entries passed** with
`OMP_NUM_THREADS=1` (104.11 s). This is the manifest slice's 51-entry regression
matrix plus `cli.arguments`, `cli.contract`, `m8.readme_smoke` and the existing
`cli.initialCondition`, `cli.phase_field_run`, `cli.fft_selection` gates.

The shared-library build with Python bindings disabled also passes **5/5 selected
entries** (44.15 s): `cli.arguments`, `cli.contract`, `t.abi` and `t.abi_v2`. In particular, the CLI contract test has no binding dependency.

Both generated-code baselines remain byte-identical; Doxygen 1.9.1 is
warning-clean and `git diff --check` passes. No numerical kernel, frozen C ABI
header or numerical reference/golden changed. The complete default suite and
MGIS tree were not run. The pre-existing archive-hash qualification in
[DESIGN_PHYSICS_IDENTITY.md](DESIGN_PHYSICS_IDENTITY.md) remains unresolved; these
targeted results do not turn it into a passed check.

> *Retirement note (2026-12-24):* the `t.abi` / `t.abi_v2` gates and the frozen
> C ABI header mentioned in this section were retired in commit `4e2cff1`;
> this section is the historical record of the 2026-11-16 slice.
