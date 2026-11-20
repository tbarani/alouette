# M7 feature branch recheck for the documentation refresh

The local and remote `feature/m7-gpu` tip matched at `cb80ac4` before the
refresh. The numerical source under test was unchanged from that tip:
`3af4f7a` delivered G12, following the periodic CUDA and Python deliveries.
The refresh changes documentation and the test that runs its Python snippet,
not the solvers. Inspection covered physical-face staging, CUDA transform
transposes, true Krylov residuals, and the order of validation, history
update and publication in the G12 step. The executed checks are narrower
than a full branch qualification.

## Builds and targeted tests

Each tree used its own shell activation (`source envAlouette.sh build-gpu`
or `source envAlouette.sh build`) with `OMP_NUM_THREADS=1` and
`OMP_PROC_BIND=false`. `cmake --build build-gpu -j8` and
`cmake --build build -j8` both exited 0. The build caches select
`ALOUETTE_WITH_GPU=ON` and `OFF`, respectively. Both use the CUDA-capable
dependency environment; OFF is not a driver-free deployment check.

```sh
# Exit 8: 140/141 passed, including all 67 tests named gpu.*.
ctest --test-dir build-gpu -R '^(gpu\.|bc\.|codegen\.|m8\.|fission_gas\.)' --output-on-failure
# Exit 0: 2/2, after correcting the snippet test.
ctest --test-dir build-gpu -R '^(m8\.readme_smoke|docs\.doxygen_clean)$' --output-on-failure
# Exit 0: 87/87.
ctest --test-dir build -R '^(bc\.|m8\.|cli\.cuda_disabled|fft\.|fission_gas\.|codegen\.|docs\.doxygen_clean)' --output-on-failure
# Exit 0: 6/6.
ctest --test-dir build -R '^(m4\.(laminate_2d|anisotropic_monitor)|m2\.pvti_multiaxis_np8|m6\.scalar_maps|.*dealiasing.*)$' --output-on-failure
# Exit 0: Doxygen 1.9.1 ran and was warning-clean.
./scripts/check_docs.sh
```

The initial `m8.readme_smoke` failure was a documentation test mismatch:
it still looked for the now-relocated Python example in the root README.
The second command confirmed the test runs the manual's snippet.

## Manual recipes

- The Host periodic quick start saved a checkpoint at `t=5`; the real VTK
  reader opened all five frames. The separate continuation reached `t=7`
  with the same reported conserved mean.
- The explicit five-step mixed-boundary Host CLI command, the thermal and
  mechanics examples, and the effective-properties help command exited 0.
- The periodic single-device CUDA smoke run reached `t=1`. Example 18 ran
  20 CUDA steps on `400×2400`, then restarted its checkpoint in a fresh
  directory for **two** more steps (the manual gives a longer continuation).
  Both continuation frames loaded with the real VTK reader.
- Running the contour script with the system Python inside the activated
  shell initially failed because it imported Spack's incompatible NumPy.
  `/usr/bin/python3 -E scripts/pore_joint_report.py … --no-reflect` exited
  0 on the continuation and read both frames. The manual uses `-E`.

The [10,000-step Example 18 run](G12_PROGRESS.md#completed-single-gpu-example-18-run)
is a separate demonstration. No full-suite, fresh MGIS, multi-GPU,
≥1024-rank or physical-reference validation is claimed by this recheck.
