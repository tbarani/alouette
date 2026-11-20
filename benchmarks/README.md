# Benchmarks

Cross-validation cases reproduced from other codes, so alouette can be
compared against an independent reference rather than only against itself.

These are **not** checks. The checks live in `tests/` and are pinned to
analytically-derived or independently-recomputed values. A benchmark here is
different. The reference is another code's published output, which is what
makes it worth having and also what makes it noisy, since different codes
discretise differently.

## Cases

| # | Case | Source | Reference |
|---|------|--------|-----------|
| 01 | Spinodal decomposition | Marlin `benchmarks/01_spinodal_decomposition` (= PFHub Benchmark 1a) | 15 independent codes' F(t), shipped in that folder |
| 02 | Ostwald ripening | Marlin `benchmarks/02_oswald_ripening` (their spelling) | that folder's `results.2a.1.json` |

## GPU hardware microbenchmark

`gpu_field_benchmark` (built only with `ALOUETTE_WITH_GPU=ON`) compares identical
FP64 field operations on CPU and CUDA, separately with resident data and with
upload/download costs. This is **not a solver benchmark or physics
cross-validation**. Commands, methodology and first measurements are in
[`FIELD_TIMING.md`](../docs/evidence/gpu_2026-11-18/FIELD_TIMING.md).
Run it on a quiet machine, not concurrently with tests/builds.

`gpu_step_benchmark` (also CUDA-build only) measures the entire resident
stabilized Cahn–Hilliard step, including its FFTs, against the same Host
step. Its [G4 measurement record](../docs/evidence/gpu_2026-11-18/G4_PROGRESS.md)
separates this output-free, single-rank result from production runtime.

## Cross-validation scope

Case 01 is checked: its reference codes agree to 0.3% through the linear regime.
Case 02 is **not** checked, and its README explains why with measurements. Its
published curves disagree by 63% at `F(0)`, where they should be identical, and
Marlin's own run of it uses a different time integrator (Adams–Bashforth–Moulton,
not the semi-implicit scheme). It is kept as a runnable coupled CH+AC case.

Marlin (formerly "Swift") is INL's MOOSE + libTorch spectral solver:
<https://github.com/idaholab/marlin>. It is a *reference*, not a dependency.
Alouette does not link against it and shares no code with it. The notebook
mirrored here is Marlin's:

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
independent codes, and they agree **only while the linear spinodal regime
lasts**. Once the morphology coarsens the codes diverge, by ~5% at t=10 and by
more than 30% by t=1000, because coarsening is chaotic and
resolution-dependent. That is also why `docs/DEVELOPMENT_PLAN.md` §6 M2 says
long-run pointwise comparison is not a valid check.

Each case is judged in two windows:

* **early** (t ≲ 5): the reference is tight, and alouette must match the
  reference median to within ~1%;
* **later**: the honest question is only "is alouette inside the spread of the
  reference codes?", and that is what is reported.

A benchmark that demanded late-time pointwise agreement with one particular
code would be testing the wrong thing.

## Reproducing the reference data

The reference files here are copied from the Marlin repository at the URLs
recorded inside each file (`"_source"`). They were fetched, not retyped.
## CUDA homogenization timing

`gpu_cell_benchmark` is built with `ALOUETTE_WITH_GPU=ON`. Use the same
binary for the Host and CUDA timings. It times two converged loads on a
voxel disk similar to Examples 12 and 13. Each process does one unreported
warm-up, then reports separate setup, load preparation, and solve times.
Rows include the iteration count, maximum residual and both responses; record
those before interpreting a speedup. Output and checkpointing are excluded.

```bash
source envAlouette.sh build-gpu
cmake --build build-gpu --target gpu_cell_benchmark
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
for physics in thermal elastic; do
  for n in 64 256 512; do
    for backend in host cuda; do
      ./build-gpu/benchmarks/gpu_cell_benchmark "$backend" "$physics" "$n" 3
    done
  done
done
```

Use an idle device and report the Host thread count, GPU model, build type,
and whether the quoted ratio is for solve-only or setup plus both loads.
