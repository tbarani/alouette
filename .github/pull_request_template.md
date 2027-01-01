<!-- Keep this short. Delete sections that don't apply. For docs-only changes,
     a summary and the checks you ran are enough. -->

## What changed and why?

<!-- Describe the problem, the previous behavior, and what users will see now.
     Link the issue or discussion if there is one (e.g. Closes #123). -->

## How was it verified?

<!-- Give reproducible commands or link a CI run. Include the relevant build
     options, Host/Device backend, MPI ranks and thread count. Say what you
     couldn't test, especially for code paths not covered by CI. -->

| Test or command | Configuration | Result |
| --- | --- | --- |
| | | |

## Numerical evidence

<!-- For solver or physics changes, name the observable and the analytic or
     independent reference. Report measured error and tolerance, not just PASS.
     Start with 2D (Nz = 1) before 3D where applicable. Explain any changes
     to reference values, conservation, stability or convergence order. -->

## Compatibility and performance

<!-- Note changes to defaults, CLI/Python/C++ APIs, input files, checkpoints
     or output formats. Give migration steps if needed. For performance claims,
     compare the same workload before and after on the same hardware. -->

## Before review

- [ ] I added or updated regression tests where behavior changed.
- [ ] I updated affected documentation, examples and built-in help.
- [ ] I explained any changes to generated files or verification baselines.
