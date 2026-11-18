# Fresh `c082c45` build: full 25 µm half-x comparison

Run on 2026-11-17/18. The original baseline executable and a fresh Release
build of `c082c450e4cadc387d6e504deddbb249aeb5443c` ran sequentially on the
same host: 200×2400, 32 ranks × 1 thread, `ppr:16:socket --bind-to core`,
10,000 steps at `dt=1e-8`, snapshots every 250 and checkpoints every 1,000.
The candidate used the default MGS and Jacobi policies. Neither regression
suite ran during the benchmark.

| Time | Baseline (s) | Candidate (s) | Observed speedup |
|---|---:|---:|---:|
| Launcher elapsed, including I/O | 6978.47 | 4412.41 | 1.582× |
| Sum of the 10,000 `step_wall` entries | 6973.00 | 4408.00 | 1.582× |
| Median `step_wall` | 0.604345 | 0.438428 | |

Elapsed time dropped by 36.8% in this pair. This is a matched configuration,
not a matched-load experiment: 15-second `vmstat` samples show median/maximum
runnable counts of 33/64 for baseline and 32/34 for candidate, and minimum CPU
idle percentages of 12% and 48%, respectively. The baseline experienced more
contention, so the observed speedup may overstate the improvement.

Both checkpoints reached the same time (`9.999999999998701e-05 s`). Maximum
absolute differences were `4.90e-13` in phi, `2.27e-13 K` in T, `6.25e-13` in
psi and `4.12e-18` in rho. For all seven fields, including histories,
the maximum absolute difference divided by that field's baseline maximum
absolute value was at most `8.24e-13`. Final pore area and heat balance
matched exactly. This is numerical agreement, not bitwise identity.

Raw logs, commands, hashes, and the JSON results (`timing.json` and
`field-comparison.json`) are in
`/home/tb263902/projects/alouette/.worktrees/validation-c082c45.7LDsWZ`.
Candidate SHA-256:
`954b741b0f44b588d0ff9699c3df52c5cfa165dd45ec1fcea2e3cad970f3206e`.
Baseline SHA-256:
`55c7e3a3673124acd7b8ee4a69557674ae63b368d722dbea1bfb96ffb7a4fe19`.
The checkpoint reader needed system Python with `LD_LIBRARY_PATH` and
`PYTHONPATH` cleared; neither simulation needed to be repeated.

## Regression status

Both variants built successfully. The first serial test phases passed
163/172 (default) and 170/180 (MGIS). Failures were timeouts, two timed-out
examples reported by the Python smoke test, and a Doxygen warning on the
packed heat-reduction helper. Because the serial phase failed, the original
test target did not reach the MPI phases.

The retry passed in both trees after documenting the helper (comment only)
and removing benchmark pinning. Serial tests used four concurrent jobs; MPI
tests ran one at a time. The retries reused the existing test binaries.

| Build | Serial | MPI | Total |
|---|---:|---:|---:|
| Default | 172/172 | 105/105 | **277/277** |
| MGIS | 180/180 | 109/109 | **289/289** |

Retry logs are `test-{default,mgis}-retry-{serial,mpi}.log` in the validation
directory above.
