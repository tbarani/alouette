# Solver workload and memory preflight

Status: implemented and gated. The C++ API is
`StabilizedSemiImplicit::workload_report()` (`include/alouette/time/WorkloadReport.h`),
the Python surface is `Solver.workload_report()`, and the `phase_field_run` CLI
exposes `--report` / `--report-only`. The gate is `solver.workload_report`
(`tests/test_workload_report.cxx`) plus `cli.workload_report`
(`tests/python/cli_workload_report.py`).

This note is the authority for what the report counts, what it deliberately
excludes, and what the predicted-versus-measured gate does and does not
establish. It implements item 4 of the 2026-11-13 usability/performance audit
("instrumentation and memory/transform preflight"); it does not close the
allocation-free dry-run item, the GPU memory item, or the Anderson-history
item.

## 1. Why it exists

The audit's performance findings P3 and P4 are about work the solver does and
storage it holds before the first kernel runs:

- derivative slabs and flux slabs are allocated from a coarse capability flag;
- the integrator holds four real and four complex buffers per field plus two
  shared spectral scratch fields;
- ABM adds a pre-allocated spectral history;
- a large run can exhaust memory before any physics is visible.

A run manifest records the resolved configuration, but not the resource
consequence of that configuration. The workload report is that consequence,
derived from the solver's actual allocations rather than from a separate
spreadsheet formula.

## 2. What is counted

Let

- `R` = this rank's real (inbox) cell count,
- `H` = this rank's stored spectral (outbox) mode count,
- `f` = number of evolved fields,
- `dim` = derivative dimension (2 for a 2D grid, 3 for a 3D grid).

The constructor's buffers are counted by category:

| Category | Bytes | When |
|---|---|---|
| `state_real` | `4 * f * R * 8` | always (`u`, band-limited copy, nonlinear density, source) |
| `state_spectral` | `4 * f * H * 16` | always (`uhat`, `nhat`, `Lhat`, `Phat`) |
| `shared_spectral` | `2 * H * 16` | always (`work_hat`, `in_cplx`) |
| `derivatives` | `(f * dim + f) * R * 8` | `needs_gradients()` |
| `flux` | `f * dim * R * 8` | any field declares `has_flux()` |
| `scheme_history` | ABM: `(kMaxOrder - 1 + 1) * f * H * 16` | ABM only |

The flux layout is the full `f * dim` even when only one field opts in. That
is the documented buffer contract (`docs/DESIGN_THERMAL_FLUX_TRANSPORT.md`
D3): uniform indexing, with the waste bounded at `dim` slabs per non-opting
field. The report shows that waste rather than hiding it.

The transform counts follow the same source:

| Category | Count per advance | When |
|---|---|---|
| `state_forward` | `f` | always |
| `band_limit_inverse` | `f` | always |
| `nonlinear_forward` | `f` | always |
| `state_inverse` | `f` | always |
| `derivative_inverse` | `f * (dim + 1)` | `needs_gradients()` |
| `flux_forward` | `n_flux * dim` | `n_flux` fields declare `has_flux()` |

`transforms_per_advance()` is the sum. `transforms_per_step()` multiplies by
`substeps` and by `(1 + corrector_steps)`: an ABM corrector iteration repeats
the whole advance (`inverse_state`, `forward_state`, `compute_nhat`), which is
the same transform count as one base advance.

These are counts, not timings. A transform's wall cost depends on the backend,
the grid, the decomposition and the machine; the report makes no performance
claim.

## 3. What is excluded

The report is a **solver-owned Field storage** estimate. It excludes, by
construction:

- heFFTe plans and internal workspace;
- MPI buffers and reduction scratch;
- allocator overhead and fragmentation;
- output and checkpoint staging buffers;
- model-owned storage (`LaminateLaw`'s dense stiffness fields, for example);
- any caller-owned array.

Those costs are real. The measured gate in section 5 reports the envelope they
add; the estimate is a lower bound on the process footprint, not a promise that
the process fits.

The report is also host-memory only. A device build needs a device allocator
report; reusing the host byte count as a device estimate would be exactly the
kind of unmeasured claim this project forbids.

## 4. Surfaces

### C++

`SolverWorkload` is a plain value with the fields above, plus:

- `total_bytes()`, `transforms_per_advance()`, `transforms_per_step()`;
- `format_workload_report(report)` — deterministic human-readable text;
- `workload_report_json(report)` — deterministic JSON, schema
  `alouette-solver-workload`, version 1.

The formatter uses the classic locale and fixed precision, so two identical
reports produce byte-identical text. The report itself is const and allocates
no solver buffers.

### Python

`Solver.workload_report()` returns a dict with the same schema, including the
`excluded` list. It is a preflight: it does not step the solver and does not
copy field data.

### CLI

`phase_field_run --report` prints the report after the solver is constructed
and then runs normally. `--report-only` prints it and exits before creating the
output directory or the run manifest.

Neither flag is a dry run. The solver has already allocated the buffers the
report describes; `--report-only` is allocation-light in the sense that it does
not step or write, not in the sense that it avoids the solver construction.
The allocation-free preflight remains deferred (`docs/DESIGN_CLI_CONTRACT.md`).

The CLI reduces the per-rank `total_bytes` with `MPI_MIN`/`MPI_MAX`/`MPI_SUM`
and prints the spread, so rank 0's slab is not presented as the whole job. The
report's `local_real_cells` and `local_spectral_modes` are explicitly "this
rank"; the global cell count and transform counts are decomposition-independent.

The run manifest is unchanged. The report is a separate preflight, not a new
manifest schema; embedding it would conflate a configuration snapshot with a
resource estimate and would force a schema bump for no user benefit.

## 5. Predicted versus measured

The gate is `solver.workload_report`. Its unit leg pins the accounting for:

- `spinodal_ch` 2D, r2c: the minimal four-transform path, the r2c half
  spectrum, and the exact byte categories;
- the same model with c2c: the full spectrum doubles the spectral categories;
- `ThermalPhaseField` 2D: derivative slabs, the full flux layout, and
  `4f + f(dim+1) + n_flux*dim` transforms;
- `ThermalPhaseField` 3D: `dim = 3`, the 3D derivative and flux counts;
- ABM: the scheme-owned history, predictor-only, corrector and substep
  multipliers;
- text and JSON determinism.

The measured leg runs two fresh processes at 128² and 256², constructs the same
model, and reads `VmHWM` from `/proc/self/status`. The **difference** of the
two peaks cancels the MPI/Kokkos/allocator baseline and isolates the
grid-dependent allocation. The driver compares that difference with the
report's predicted difference:

- **lower bound (the gate that matters):** measured delta ≥ predicted delta.
  An estimate that undercounts the solver's own buffers is the failure mode
  that defeats a preflight.
- **upper envelope:** measured delta ≤ 4 × predicted delta + 16 MiB. The
  envelope covers heFFTe workspace and allocator overhead; the measured ratio
  is printed, not hidden.

Measured on this 4-core machine (GCC 11.4.0, OpenMPI 4.1.8, heFFTe 2.4.1,
r2c, `spinodal_ch`, 128² → 256²): the predicted delta is 3.762 MiB and the
measured `VmHWM` delta is 5.254 MiB, a ratio of **1.397**. The test prints the
current values on every run; the ratio is a measurement of this toolchain, not
a portable constant.

Limits of the measured leg:

- `VmHWM` is a process peak, not a per-allocation trace. A transient
  allocation that is freed before the peak is invisible.
- The differential cancels a fixed baseline only if both workers initialise the
  same way; they do (same executable, same model, same scheme).
- The envelope is deliberately loose. It catches gross over-allocation or a
  leak, not a small regression; a tight per-category comparison is the unit
  leg's job.
- There is no GPU measurement here, and no claim about one.

## 6. What it does not establish

- It is not a benchmark and supports no speedup claim.
- It is not a dry run and does not avoid the solver allocation.
- It does not estimate heFFTe workspace, MPI buffers, allocator overhead,
  output/checkpoint staging or model-owned storage.
- It does not cover Anderson history or `LaminateLaw`'s dense stiffness
  fields; those owners must report their own storage (audit items 5 and 8).
- It does not count collectives per step (audit P6) or per-model capability
  metadata beyond `needs_gradients()` / `has_flux()` (audit P3).

## 7. Open items

1. A backend-provided FFT workspace estimate, so the predicted total can
   approach the process footprint instead of bounding it from below.
2. Collective counts per step and per iteration, attributed by call site
   (audit P6), with the one-rank-failure regressions preserved.
3. Per-field capability metadata and a stage dependency plan (audit P3), so
   frozen fields and unused derivative components stop paying.
4. Circular Anderson history and reusable scratch (audit item 5), with the
   same "no slab allocations after warm-up" gate.
5. A device-memory report for the GPU phases G0–G6; the host report is not a
   substitute.
