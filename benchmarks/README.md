# Benchmarks

Cross-validation cases reproduced from **other** codes, so alouette can be
compared against an independent reference rather than only against itself.

These are **not** gates. The gates live in `tests/` and are pinned to
analytically-derived or independently-recomputed values. A benchmark here is
different: the reference is another code's published output, which is exactly
what makes it worth having — and also what makes it noisy, because different
codes discretise differently.

## Cases

| # | Case | Source | Reference |
|---|------|--------|-----------|
| 01 | Spinodal decomposition | Marlin `benchmarks/01_spinodal_decomposition` (= PFHub Benchmark 1a) | 15 independent codes' F(t), shipped in that folder |
| 02 | Ostwald ripening | Marlin `benchmarks/02_oswald_ripening` (their spelling) | that folder's `results.2a.1.json` |

Case 01 is gated: its reference codes agree to 0.3% through the linear regime.
Case 02 is **not** gated, and its README explains why with measurements — its
published curves disagree by 63% at `F(0)`, where they should be identical, and
Marlin's own run of it uses a different time integrator (Adams–Bashforth–Moulton,
not the semi-implicit scheme). It is kept as a runnable coupled CH+AC case.

Marlin (formerly "Swift") is INL's MOOSE + libTorch spectral solver:
<https://github.com/idaholab/marlin>. It is a *reference*, not a dependency —
alouette does not link against it and shares no code with it. Its own benchmark
notebook is the thing being mirrored:

    benchmarks/01_spinodal_decomposition/notebook.ipynb

## How to run a case

```bash
# from the project root, with the spack env active and CMAKE_PREFIX_PATH set
# (see AGENTS.md "Build / test")
cmake --build build -j8

cd benchmarks/01_spinodal_decomposition
../../build/benchmarks/alouette_1a alouette_1a.csv 0.01 100
python3 compare.py alouette_1a.csv
```

`alouette_1a` takes `[out.csv] [dt] [tmax]`. `compare.py` prints the agreement
and exits non-zero if alouette is outside the reference.

## How agreement is judged

This matters more than the numbers. The reference curves come from 15
independent codes and they agree **only while the linear spinodal regime
lasts**. Once the morphology coarsens, the codes diverge — by ~5% at t=10 and
by more than 30% by t=1000 — because coarsening is chaotic and
resolution-dependent (the same reason `docs/DEVELOPMENT_PLAN.md` §6 M2 says
long-run pointwise comparison is not a valid gate).

So each case is judged in two windows:

* **early** (t ≲ 5): the reference is tight, and alouette must match the
  reference median to within ~1%;
* **later**: the honest question is only "is alouette inside the spread of the
  reference codes?", and that is what is reported.

A benchmark that demanded late-time pointwise agreement with one particular
code would be testing the wrong thing.

## Reproducing the reference data

The reference files here are copied from the Marlin repository at the URLs
recorded inside each file (`"_source"`). They were fetched, not retyped.
