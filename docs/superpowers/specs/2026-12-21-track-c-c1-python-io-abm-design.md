# Track C C1: Python output resume and ABM controls

Date: 2026-12-21  
Status: approved, including the collector-validation amendment

## Intent

Complete the first vertical slice of the original Track C User Surface & Python Parity work: expose the existing C++ output-resume options and ABM controls through Python while preserving valid numerical and collector semantics and refusing malformed existing collectors before truncation.

This is one slice of approach A (vertical slices), selected by the user. Later Track C slices require their own design approval.

## Current state

- C++ `OutputSeries` already accepts `format`, `append`, and `restart_time`. Rank 0 parses an existing collector when appending, drops entries with `time >= restart_time` when that value is finite, determines the next frame index, and broadcasts it to all ranks.
- Throwaway reproductions during planning confirmed that both `parse_existing_pvd` and `parse_existing_xdmf` accept arbitrary non-collector text as an empty entry list, after which their constructors replace the file using `std::ios::trunc`. Root/collection validation is missing before that truncation.
- Python `OutputSeries` currently exposes only `directory`, `label`, `solver`, and `format="ascii"`; it always uses the C++ defaults `append=false` and `restart_time=NaN`.
- C++ `AdamsBashforthMoulton` already provides predictor/corrector order and corrector-step setters and getters. Orders are in `1..5`; corrector steps must be `>= 0`. Defaults are predictor order 2, corrector order 2, and zero corrector steps.
- Python `Solver` can already construct ABM with `scheme="abm"` and exposes checkpoint metadata, but not the six ABM control methods.

## Goals

- Add trailing Python arguments `append=False` and `restart_time=float("nan")` to `OutputSeries`, preserving every existing call and default byte sequence.
- Forward those values directly to the existing collective C++ constructor for ASCII, binary, and HDF5/XDMF outputs.
- Add minimal PVD/XDMF root-and-collection validation so arbitrary or truncated existing collectors are refused before truncation, while valid empty collectors remain appendable.
- Add Python Solver methods `set_predictor_order`, `predictor_order`, `set_corrector_order`, `corrector_order`, `set_corrector_steps`, and `corrector_steps`.
- Preserve C++ validation, history, checkpoint, MPI, and strict-finalize behavior.
- Add focused C++ anchor coverage where append/restart behavior is not already pinned, then independent Python serial and MPI tests.

## Non-goals and anti-goals

- No GIL-policy change, `init_mpi`, new class bindings, packaging, or other Track C slices in C1.
- No C++ numerical or frozen-ABI changes, and no valid/default collector behavior changes. The only C++ collector change is the malformed-input validation required by this amendment.
- No Python-side XML/XDMF editing, frame-index calculation, or ABM state duplication.
- No new dependencies and no GPU/HIP/SYCL qualification claim.
- No silent collector truncation when `append=True`, and no ABM control that bypasses C++ validation or history rules.

## Approaches

### Program approach

The user selected approach A, vertical slices, over binding-first and architecture-first delivery. C1 is deliberately small and independent; subsequent slices will be designed separately.

### C1 implementation approach

1. **Direct forwarding through the existing Python wrappers (selected).** Add trailing scalar arguments and Solver methods that call the existing C++ APIs. This is the smallest change and keeps one authoritative implementation.
2. **Python-side collector or ABM state management (rejected).** It would duplicate format-specific and numerical logic and could diverge under MPI or restart.
3. **New parallel C++ wrapper classes (rejected).** Additional ownership and ABI surface is unnecessary because the required C++ APIs already exist.

## Design

### OutputSeries

Use the trailing, positional-or-keyword signature:

```python
OutputSeries(
    directory,
    label,
    solver,
    format="ascii",
    append=False,
    restart_time=float("nan"),
)
```

- Trailing arguments preserve all existing positional and keyword calls; the solver remains argument 4, so the existing `keep_alive<1, 4>` relationship and member order remain unchanged.
- `append=False` retains the current create/truncate behavior, including when `restart_time` is supplied; the C++ cutoff applies only when appending.
- `append=True` forwards to the existing collective constructor. A missing collector starts a new series. An existing collector is parsed on rank 0; finite `restart_time` removes entries at or after the cutoff, and the resumed frame index is broadcast. Non-finite values impose no cutoff, matching `std::isfinite` in C++.
- Existing strict `ascii`/`binary`/`hdf5` parsing, collector suffixes, coordinated failures, and collective construction remain unchanged.
- Python must not catch and ignore collector-parse failures or perform its own frame-index calculations.

### Collector-validation amendment

- Before any existing file is opened with `std::ios::trunc`, validate enough document structure to distinguish a valid empty collector from arbitrary or truncated input. PVD requires its VTK root and collection structure; XDMF requires its Xdmf root and temporal collection structure, including the appropriate closing markers.
- Perform this validation in the existing parse path before the constructor opens the output stream. Arbitrary text and truncated roots/entries throw a named `std::runtime_error` containing the collector path; no partial rewrite occurs.
- A missing collector still starts a new series, and a valid collector with zero entries remains valid and resumes at frame zero. Do not add an XML dependency or change valid entry parsing, cutoff, or frame-index rules.

### ABM controls

Add the six snake-case methods to `Solver`, forwarding to `AdamsBashforthMoulton` after a checked `dynamic_cast`:

```text
set_predictor_order(order)   predictor_order()
set_corrector_order(order)   corrector_order()
set_corrector_steps(steps)   corrector_steps()
```

- A solver constructed with another scheme raises a named `RuntimeError` stating that ABM controls require `scheme="abm"`.
- Setter validation remains in C++: orders outside `1..5` and negative corrector steps propagate as `ValueError` through `std::invalid_argument`.
- Getters return the current C++ values. Defaults remain `2`, `2`, and `0`.
- The bindings do not alter history reset, order ramp-up, time-step, checkpoint, or restart policy.

## Verification

- Write focused tests first and observe them fail for the missing Python arguments/methods and for arbitrary non-collector input currently accepted by both C++ parsers.
- Parser validation: arbitrary text and truncated roots/entries are refused before truncation, while a valid empty collector and a missing collector still resume at frame zero. Verify the malformed input bytes remain untouched after refusal.
- Output: prove default construction and explicit `append=False, restart_time=NaN` are byte-identical; append preserves prior entries and resumes frame numbering; finite restart drops entries at or after the cutoff; a missing collector starts cleanly; malformed collectors fail collectively rather than silently truncating.
- Cover ASCII, binary, and HDF5/XDMF collectors and frame suffixes. Add an np=2 Python append/restart test tagged `LABELS mpi`, with rank-0 file checks only after collective writes and strict finalization.
- Add focused C++ anchor tests for any append/restart behavior not already pinned, so Python tests do not merely mirror an unverified assumption.
- ABM: verify defaults `2/2/0`, valid boundary and intermediate set/get values, invalid orders `0` and `6`, negative steps, wrong-scheme refusal, and checkpoint metadata agreement.
- After the final edit, run the affected targets, the full two-phase `run-ctest`, codegen baselines, `scripts/check_docs.sh`, and diff checks. Report only checks actually run.
