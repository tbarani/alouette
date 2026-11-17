# W02 report verification — 2026-11-16

This evidence verifies and corrects `docs/DESIGN_PORE_TEST5_DISCRETE_MATCH.md`.
It does not implement W03 or modify a solver/reference checkout.

## Reproduce

From the alouette repository root, using the environment Python:

```bash
.spack-env/view/bin/python \
  docs/evidence/pore_sloth_alignment/w02_verify/verify_algebra.py \
  > docs/evidence/pore_sloth_alignment/w02_verify/algebra_results.json

.spack-env/view/bin/python \
  docs/evidence/pore_sloth_alignment/w02_verify/verify_sources.py \
  --poro /home/tb263902/projects/PoroMigration \
  --sloth-repo /home/tb263902/projects/SLOTH \
  --sloth-tree /tmp/opencode/sloth-audit-46e7b11 \
  > docs/evidence/pore_sloth_alignment/w02_verify/source_identity.json
```

The first command needs SymPy. The second needs the named git objects and the
matching extracted tree; it returns nonzero if any inspected file differs.
The temporary tree must be recovered from the frozen revision if removed;
do not substitute the current local SLOTH checkout.

## Results

- Eight symbolic/positivity checks passed; three analytic sign checks passed.
- All 23 inspected files matched their named git objects byte for byte.
- Default mobilities: `0.1244658637869486` and
  `1.591635086789624e-11 m^3/(J s)` for scaled solid concentrations `5e-6`
  and `3.91e4 mol/m^3`.
- Raw pre-calculation absolute/relative tolerance parameters: `7.82e-5`
  and `1e-14`; this does not measure actual relaxation.
- Counterexamples at phi=-0.1 and 1.1 confirm the effect of the reference's
  unclamped final concentration weight.

## Source evidence behind corrections

Paths below are relative to the matched repositories. SHA-256 identities are
in `source_identity.json`.

| Claim | Evidence |
|---|---|
| Barrier adds `+M W'` to residual | SLOTH `kernel/include/Integrators/AllenCahnNLFormIntegrator.tpp:163-166` |
| Diffusion adds positive stiffness | SLOTH `kernel/include/Integrators/DiffusionNLFormIntegrator.tpp:150-158` |
| Heat source sign after moving latent residual to RHS | PoroMigration `test5/main.cpp:127-128`, `src/Integrators/LatentConcentrationNLFormIntegrator.tpp:288-294` |
| Primary explicit/implicit choice does not replace auxiliaries | SLOTH `SlothNLFormIntegrator.tpp:309-326`, current auxiliary `get_gf()` at line 88 |
| Trial-psi theta and derivative contribution | PoroMigration `test5/main.cpp:138`, `TemperatureTimePotentialNLFormIntegrator.tpp:289-294,320-326`; theta JSON at lines 27-48 |
| Theta is affine, not nonlinear in psi | Symbolic simplification in `verify_algebra.py`, including zero second derivative |
| Reference concentration computes clamp but does not use it in mixture | PoroMigration `src/Property/ConcUpdate.hpp:176-192` |
| Declared rho BC is not proof of enforcement | PoroMigration `test5/main.cpp:85-87`; SLOTH `Problems/PropertyProblem.tpp:447` calls algebraic property directly |
| Pleiades test2 vs Topaze test4 | PoroMigration `clusters/run_example_pleiades.sh:32` and `run_example_topaze.sh:47` |
| `-end_iter` selects saving, not time horizon | PoroMigration `test5/main.cpp:242-249,353-354`; `TestParameters.cpp:31-32` defines dt/tend |

## Scope limits

Symbolic identities are independently reconstructed from the declared
expressions. They do **not** exercise the generated C++ coefficient kernel,
finite-element assembly, MPI execution or reference initialization.
Source identity checks do not prove that a previously built executable used
these sources. Neither command is a substitute for the still-required W02
assembly-path sweep, W00 full regression record or W01 reproducible run.
The prior long `w00-focused.log` test run is separate from this verification;
no completion/pass count for it is asserted by this evidence.
