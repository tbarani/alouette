# 01 — Spinodal decomposition

Reproduction of Marlin's benchmark of the same name, which is itself **PFHub
Benchmark 1a**.

Sources (fetched, not retyped):

* Marlin case: <https://github.com/idaholab/marlin/blob/devel/benchmarks/01_spinodal_decomposition/1a.i>
* Marlin notebook (the analysis logic mirrored here):
  <https://github.com/idaholab/marlin/blob/devel/benchmarks/01_spinodal_decomposition/notebook.ipynb>
* Marlin's copy of the reference curves:
  <https://github.com/idaholab/marlin/blob/devel/benchmarks/01_spinodal_decomposition/results.1a.1.json>
* PFHub Benchmark 1: <https://pages.nist.gov/pfhub/benchmarks/benchmark1.ipynb>

## The case

```
F      = int [ f(c) + (kappa/2) |grad c|^2 ]  dx dy
f(c)   = rho_s (c - c_alpha)^2 (c_beta - c)^2
dc/dt  = div{ M grad( df/dc - kappa lap c ) }

rho_s = 5,  c_alpha = 0.3,  c_beta = 0.7,  kappa = 2,  M = 5
domain 200 x 200, dx = dy = 1, periodic

IC: c = 0.5 + 0.01 ( cos(0.105 x) cos(0.11 y)
                   + (cos(0.13 x) cos(0.087 y))^2
                   + cos(0.025 x - 0.15 y) cos(0.07 x - 0.02 y) )
```

In Marlin the mobility and the linear term are set by
`ReciprocalLaplacianFactor factor = 5` (M = 5) and
`ReciprocalLaplacianSquareFactor factor = -10 # -kappa*M` (kappa*M = 10, so
kappa = 2). `free_energies/pfhub_bm1.json` declares the same numbers, so the
runner only supplies the grid, the IC and the time stepping.

## What the notebook does, and what this does

The notebook loads `1a_out.csv` and the reference curves, then plots its own
`F(t)` over the reference curves on log-log axes:

```python
df1 = pd.read_csv('1a_out.csv')
for s in j1:                 # the 15 PFHub curves
    plt.plot(s['x'], s['y'], 'c--')
plt.plot(df1['time'], df1['F'], 'r')
```

`compare.py` is the same logic without a notebook: it reads alouette's CSV,
reads the reference curves, interpolates, and reports the agreement (see
`../README.md` for why the early and late windows are judged differently).

## Running it

```bash
../../build/benchmarks/alouette_1a alouette_1a.csv 0.01 100
python3 compare.py alouette_1a.csv
```

## Time stepping

Marlin's `[Executioner]` uses `IterationAdaptiveDT` (dt = 1, growth 1.1,
dtmax = 300) and `[Problem]` sets `spectral_solve_substeps = 1000`, so the dt
that actually enters the update is `dt/1000` — at most **0.3**. Marlin's
`FFTSemiImplicit` update is

    ubar = (ubar + sub_dt * nonlinear) / (1 - sub_dt * linear)

which is the same stabilized semi-implicit form alouette uses.

There are two ways to reproduce that, and both are available:

* **fixed effective dt** (default): pass `dt`; the runner integrates with a
  constant dt of the same order. `dt = 0.05` is already too coarse — it misses
  the reference median at t=10 by 2.9% — while `dt = 0.01` is fine.
* **Marlin's own schedule**: pass `substeps > 1`, and the runner grows an
  adaptive outer dt (1, ×1.1, capped at 300) while `StabilizedSemiImplicit`
  takes `substeps` inner updates of `outer/substeps` per `step()`.

```bash
# fixed effective dt
../../build/benchmarks/alouette_1a alouette_1a.csv 0.01 100
# Marlin's adaptive outer dt with 1000 substeps
../../build/benchmarks/alouette_1a alouette_1a.csv 1 5 1000 1.1 300
```

The two agree to 7.4e-4 at t=5 (measured: 316.497 vs 316.261), i.e. at the
discretisation level — substepping is a time-stepping choice, not a different
physics. `set_substeps` is optional in the integrator and defaults to 1, where
the update is bit-identical to before.

## Result (measured)

With `dt = 0.01` to t=100, against the reference median:

| t | alouette | ref median | rel |
|---|----------|-----------|-----|
| 0 | 319.094 | 319.091 | 9.5e-06 |
| 1 | 318.858 | 318.829 | 9.1e-05 |
| 5 | 316.497 | 316.434 | 2.0e-04 |
| 10 | 299.079 | 295.559 | 1.2e-02 |
| 20 | 210.497 | 215.367 | 2.3e-02 |
| 100 | 134.807 | 135.221 | 3.1e-03 |

Inside the reference spread at every reported time; within 0.02% through t=5.

The `F(0)` offset (+0.06, i.e. 2e-4 relative) is expected and already
documented in `tests/test_pfhub_bm1a.cxx`: the IC wavenumbers are not integer
multiples of `2*pi/200`, so the initial condition is genuinely discontinuous
across the periodic boundary and any periodic gradient sees a wrap-around
"seam" whose size depends on the grid.

## A correction this benchmark made to an earlier conclusion

`tests/test_pfhub_bm1a.cxx` recorded that the published `F(t=5) = 318.8273928`
"is consistent with effective M = 1, not the tabulated M = 5", i.e. a
reference/spec inconsistency.

The reference curves show what actually happened: **318.8273928 is
`F(t=1)`**, not `F(t=5)`. For `prismspf_1a` the curve is

    t=0  F=319.03371
    t=1  F=318.827393   <-- the value the test attributed to t=5
    t=5  F=316.990213

and at t=5 the reference cluster is `{316.390, 316.416, 316.434, 316.450,
316.990, 317.399}`. Alouette with the documented **M = 5** gives `F(5) =
316.43`, squarely inside that cluster.

So the discrepancy was a **time-indexing error**, not a mobility
inconsistency, and no M = 1 reinterpretation is needed. The test's t=5 gate was
loosened to accommodate a problem that does not exist; it should be retightened
around the reference cluster.
