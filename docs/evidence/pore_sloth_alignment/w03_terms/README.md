# W03 first slice: prescribed-state test6 terms

**Reviewed:** [REVIEW.md](REVIEW.md) supersedes the numerical interpretation
and coverage claims below. The original artifacts/table are retained as
historical evidence, not current relative-error measurements.

## What this is

`pore_migration.test6_terms` (`tests/test_pore_test6_terms.cxx`) is the first
W03 deliverable for the user-selected **test6** reference. It is
**alouette-only**: no SLOTH build, run, executable or external source edit.

It transcribes the test6 constitutive expressions independently from
`tests/ThermalCoupling/2D_amr/test6/coefficients.json` and compares them with
`PoreMigration`'s callables on a prescribed state. It then checks the four
**local** Jacobian terms by central differences, with each term isolated by
its own rate.

## Fixture

`test6-uniform-defaults-v1` (see
[`../../../DESIGN_PORE_TEST6_DISCRETE_MATCH.md`](../../../DESIGN_PORE_TEST6_DISCRETE_MATCH.md) §6):

- `rho_s = rhos_tilde = 3.91e4 mol/m^3`, `rho_scaling = 1`.
- Computed phase mobility (`mob=0`), `1.5916350867896237e-11` here.
- `epsilon = 1e-6 m`, `sigma = 0.57 J/m^2`, `D_v = 1e-3 m^2/s`, `xi = 1`,
  `k = 1e4`, `T_ref = 2000 K`.
- AMR off is a fixture policy; this test does not use a grid at all.

## Checks

| Check | Historical v1 error (`max(1,abs(a),abs(b))` denominator) |
|---|---|
| `C = T chi` matches the model's `susceptibility` | `2.65e-23` |
| mobility matches `potential_mobility` | `1.29e-26` |
| `theta` matches `theta_ref` | `1.19e-24` |
| rho mixture matches `rho_of` | `2.08e-16` |
| conductivity matches | `1.99e-16` |
| double-well energy matches | `0` |
| `J00` local phase term | `1.16e-11` |
| `J01` phase-to-potential term | `2.15e-15` |
| `J10` latent phase-history term | `2.22e-10` |
| `J10` theta phi-derivative | `4.94e-10` |
| `J11` theta psi-derivative | `3.36e-14` |
| `J11` accepted-phi capacity | `1.34e-12` |

Negative controls:

- Trial capacity adds a nonzero `J10` term (`-5.47e3` against the accepted
  diagonal `3.79e1`).
- Trial and lagged theta differ (`2.270469e-1` versus `2.269739e-1`).

The `J10` phase-history check differentiates `p'` and the prefactor
separately: `L = xi rho_s_tilde p'` carries `~4e11`, so differentiating `L`
directly at the stationary point `p''(0.5)=0` is roundoff-dominated.

## Reproduce

From `/home/tb263902/projects/alouette`:

```bash
export PATH="$PWD/.spack-env/view/bin:$PATH"
cmake -S . -B build
cmake --build build --target test_pore_test6_terms -j8
OMP_NUM_THREADS=1 OMP_PROC_BIND=false ctest --test-dir build \
  -R '^pore_migration\.test6_terms$' --output-on-failure
```

`terms.json` is the test's export (schema `pore-test6-terms-v1`), sha256
`bd0731b869a517c62ee2338b152764d7957d5d64a7d2a0965405db80b1f74f42`.
`ctest.log` is the recorded run.

## Limits

This is a **pointwise constitutive/local-Jacobian** probe. It does not
assemble an FE residual, compare against a reference executable, test the
spatial diffusion Jacobian, exercise Newton/Krylov convergence, or establish
a trajectory. Accepted-phi capacity is supplied explicitly; the executed
temperature-history schedule is **not tested**. W03's FE/FV residual comparison
still needs the (prohibited) reference run or a separately derived reference
oracle.
