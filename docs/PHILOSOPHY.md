# Philosophy: how this project is built and why

**Audience:** anyone changing the code. These are the invariants that the
history below shows are load-bearing. **Status:** live. Companion:
`IMPLEMENTATION.md` (the how), `AGENTS.md` (the measured facts and enforced
patterns).

---

## 1. Checks over trust

A test that only prints PASS/FAIL hides what was computed, so a slow drift or a
sign error can sit behind a loose tolerance. The significant tests therefore
sample quantities at defined points against **defensible** references (analytic
results, independently recomputed numbers, published benchmarks, never "what
the code printed last time"; when it is the latter, the comment says so and the
tolerance is tied to the discretisation error). A gold sample is an addition to
a test's own assertion, never a replacement for it.

## 2. A callable that mirrors a kernel is not a test of the kernel

Until something compares them. The two most expensive bugs in this project's
history were both in generated kernels and both survived every test built on
them, because on a uniform state a constant offset in `c_eq` or `χ` shifts μ
uniformly and stays self-consistent. The guard: when you add a callable, add the
comparison to the kernel in the same commit (`m3.coupling` sweeps 441 states
against the specification's inversion; the fixture uses unequal χ on purpose).

## 3. The reference must come from the same bookkeeping as the measurement

Same variables, same units, same functional, same normalisation. Four rounds of
review on the thermal model closed by fixing exactly this in the comparison, not
in the code. When a result is stubbornly unexplained, the first suspect is the
boundary you drew around the problem, not the code inside it. Compare like
functionals; check the leading sign of every derivative you write down.

## 4. Refusals are loud, collective-safe, and transactional

- No silent defaults where a wrong value poisons silently (an unmapped voxel id
  throws; a mismatched restart file changes zero bytes).
- A validation that can fail on one rank goes through `core::collectiveFailure`:
  the first failing rank's message is broadcast and every rank throws the same
  exception BEFORE the next collective. A local throw deadlocks (measured).
- MPI code uses global reductions for every inner product and norm; anything
  collective is called on all ranks, including idle ones.

## 5. The contract binds; deviations are recorded, not silent

The milestone contract (archived in the private pre-split tree) is the implementation contract of record. Design notes
(`docs/DESIGN_*.md`) are approved before code and carry the executed outcome in
their §10, including the refuted predictions and the review catches. Never
claim an unrun check (such as ≥1024 ranks or multi-GPU scaling) or mark untested surface as passed; record
it as `untested` with its reason.

## 6. Documentation is the record of *why*

Since 2026-11-09 the source file headers are deliberately minimal (SPDX lines
plus `\file`/`\brief`/`\author`); the rationale, the failure that motivated a
decision, and the measured outcomes live in the `docs/` notes, which
`docs/README.md` maps. Doxygen stays warning-clean as a check
(`scripts/check_docs.sh`). When a formula is corrected, the correction needs its
own analytic anchor before the code moves. Twice in this project a source
claim rebuilt from a text extraction was wrong against the typeset equations.

## 7. Measure the environment, don't assume it

Every "gotcha" in `AGENTS.md` is measured on this machine and says so (spack
gotchas, heFFTe reshape ceiling and empty-pencil segfault, the view's zlib-ng
libz, the MKL zero-`fftw_mpi_*` fact, the 4-physical-core box). If the
environment changes, re-measure before planning on the old fact.

## 8. Licensing is a consequence, not a label

BSD-3-Clause is enacted (`LICENSE`, SPDX in every file) because the dependency
stack is permissive — Kokkos is Apache-2.0, heFFTe and PocketFFT are
BSD-3-Clause — and the sole copyright holder approved the permissive license
(2026-12). The earlier GPL-3.0-or-later choice was driven by FFTW (GPLv2+)
being linked; any build that still links FFTW (the `FFTW` host backend, or an
heFFTe built `+fftw`, including the SLOTH coupling environment) still carries
FFTW's GPL obligations in the combined binary — see `NOTICE`. No-FFTW
configurations (POCKETFFT backend with an heFFTe built `~fftw`) carry no
copyleft dependency.

## 9. The standing operational rules

- Commit with the repo-local git identity (already configured).
- alouette side: ask before pushing. SLOTH side: NEVER push, local commits
  only, ever.
- One spack env per shell: the native env and the coupling env must never be
  sourced into the same shell that runs a suite.
- 2D is checked before 3D at every milestone; periodic BCs only; microstructure
  only (no fracture/damage).
