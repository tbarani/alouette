# G5 exit record — periodic CH and AC physics on one rank

G5 adds integration checks, not another solver path. The CUDA-capable build
registers `gpu.periodic_physics_{2,3}d_{r2c,c2c}`. CTest requires both 2D
results before it runs either 3D case. A Host worker writes deterministic
initial fields once per case; the Host and CUDA solver processes read those
same binary doubles. The comparator checks every returned field value,
including all four AC order parameters. By default both processes use the
GPU build's executable; set `ALOUETTE_G5_HOST_WORKER` to a worker from a
CPU-only build to compare independent builds with CUDA devices hidden for
the Host process.

## Checks and references

| Check | Fixture and acceptance |
|---|---|
| CH mass | `spinodal_ch`, nonzero analytic mean 0.2, three seeded waves, 10,000 steps at dt=0.001. Check finite state and relative mean error < `1e-12` every step. Follows the M1 mass contract, not the old fixture's near-zero mean. |
| CH growth | Separate small-amplitude single modes, k=1, 2, 3. Measure the Fourier projection on the seeded wave after 200 steps; require <2% relative error on `−k²(3c₀²−1+k²/8)`. The fastest tested mode is k=2; k=3 must decay. The 3D k=2 wave uses z. This is the M1 dispersion test, not a PFHub BM1a rerun. |
| AC planar interface | Two widely separated periodic walls using the analytic single-active-OP `tanh(s/√2)` profile (normal to y in 2D, z in 3D). After 100 steps, max profile change < `1e-4` and transverse deviation < `1e-10`. The distant tails and Fourier truncation prevent exact stationarity. |
| AC shrinkage | Two active order parameters in `grain_growth`, circular grain in 2D and spherical grain in 3D. Average squared radius from linearly interpolated crossings of the two order parameters on opposite sides along every axis. Between t=0.5 and 2.5, slope agrees within 5% with `−2(d−1) M κ` (M=κ=1), extending M1's curvature test. |
| AC time order | M1 manufactured solution `exp(−t) sin(x) sin(y)` (extruded in z for the 3D execution check). Compare L2 errors at t=0.2 for dt=0.002 and 0.001; ratio within `2 ± 0.1`. This is a manufactured check in the spirit of PFHub BM7, not a reproduction of its fixture. |
| Helmholtz | Check each step of unforced CH and AC, with a `1e-12` absolute per-volume roundoff allowance. CH and the shrinking grain must also show nontrivial net energy decline. No decay claim for the forced MMS. |
| CPU/CUDA equivalence | Strict max absolute field difference `<1e-10` on these O(1) states after 12 steps, or at the MMS fixed final time. Separate absolute `<1e-12` comparison for sampled volume-normalized mass and Helmholtz scalars. Long-run CH is checked for physics, not pointwise equality. |
| Residency | `field_transfers()` H2D and D2H byte counts do not move inside any output-free `step()`; initial upload and snapshots are explicitly outside that interval. This is Field instrumentation, not a measurement of opaque library transfers. |

For the growing/decaying CH modes, the acceptance compares the measured
rate against the continuum formula at the same base composition, not the
approximately linear time step against itself. For the AC planar and
curvature checks, which are unforced, energy is sampled separately from
the geometric observable. A passing energy curve cannot substitute for
stationarity, radius change or temporal order.

The first planar fixture was rejected by Host itself: the two-OP
`p,1−p` tanh initializer from the shrinkage setup is not an exact flat
solution for the declared cross coupling. Its profile moved by `5.40e-2`.
The independent single-active-OP reference above corrects the fixture
without relaxing the gate. With 96 samples along the normal, the
two-thirds truncation was still visible in the near-stationary energy
monitor; resolving the wall with 192 samples keeps the original
roundoff allowance. Shrinkage still exercises multi-OP coupling. Its
initial trial measured a single field's 0.5 contour and gave `−1.29744`
in 2D. Using the crossing of the two order parameters locates the
interface without assuming that the relaxing profiles stay complementary.

## Measured exit results

All four CTest cases passed in order, 2D before 3D (177.33 s total).
The CUDA worker ran on the Quadro GV100. The independently built
Release Host worker used the CUDA-free spack environment with devices
hidden. Each worker used one MPI rank and one OpenMP thread.

| Case | Values compared | Max absolute field difference | Max CH relative mean error, Host / CUDA | Max sampled Host/CUDA difference, mean / Helmholtz per volume |
|---|---:|---:|---:|---:|
| 2D r2c | 16,832 | 1.155e-14 | 1.927e-13 / 2.622e-13 | 1.111e-16 / 3.886e-15 |
| 2D c2c | 16,832 | 9.160e-15 | 1.989e-13 / 5.052e-14 | 8.327e-17 / 3.886e-15 |
| 3D r2c | 508,288 | 1.072e-14 | 1.216e-13 / 6.204e-14 | 6.384e-16 / 3.997e-14 |
| 3D c2c | 508,288 | 1.066e-14 | 1.367e-13 / 3.900e-14 | 6.384e-16 / 3.997e-14 |

All four cases gave growth rates `0.7548111`, `1.5192768`, `−2.2025723`
versus analytic `0.755`, `1.52`, `−2.205` (worst relative error 0.111%).
Flat profile motion was at most `1.372e-6`, with zero measured transverse
variation. The circle and sphere slopes were `−1.96021995` and
`−3.98150996` (analytic `−2` and `−4`). MMS L2 errors were `7.89087e-4`
and `3.96117e-4`, ratio `1.99205`. CH and shrinking-grain energies
decreased at every measured step; the largest positive roundoff change
was `4.697e-14` per volume on the stationary Host wall. No checked
`step()` changed the bulk transfer counters.

This closes the single-rank periodic physics gate only. No new timing,
multi-rank CUDA transport, CLI, checkpoint or end-to-end speed claim is
made. The prior [G4 output-free timings](G4_PROGRESS.md) are unchanged.

## Memory-safety and CPU regressions

Compute Sanitizer memcheck returned **0 errors** in all four short runs
(2D/3D × r2c/c2c). The CUDA-free build passed the six existing M1
CH mass, CH dispersion, AC grain, dt-halving, energy and negative-control
regressions with devices hidden, plus 13 previously built regression
targets covering Host defaults, serial/MPI anchors, ABM, dealiasing, MMS,
workload accounting, checkpoint/manifest, advance validation and portable
`t.monotone_schedule`. The codegen baseline and Doxygen checks also passed.
The selected pre-G5 GPU regression set (FFT contract, thermodynamics,
assembly, Host default and multi-rank refusal) passed **7/7**.
A manual comparator negative control perturbed the last 2D field value by
`1e-8`; the comparison rejected that exact index.
No production solver, generated free energy, code-generation baseline or
build default changes in this gate.

## Reproduce

Build the `test_periodic_physics` target in a CPU-only build and in the
CUDA build, each with its own dependency environment. Configure the CUDA
build with `-DALOUETTE_G5_HOST_WORKER=/absolute/path/to/cpu-build/tests/test_periodic_physics`,
then run:

```bash
source envAlouette.sh build-gpu
ctest --test-dir build-gpu -R '^gpu\.periodic_physics_' -V
```

For single-rank Compute Sanitizer, use the worker's `smoke` flag to run
the same fixtures and operator paths with shorter horizons. This is not
a substitute for the full CTest physics runs. The scoped OpenMPI setting
disables CUDA buffer probing for the sanitizer, not for distributed testing.

```bash
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
export OMPI_MCA_opal_cuda_support=false
for dim in 2 3; do
  for fft in r2c c2c; do
    fixture="$work/${dim}d-${fft}"
    build-gpu/tests/test_periodic_physics seed "$dim" "$fft" "$fixture"
    compute-sanitizer --tool memcheck --error-exitcode 99 \
      build-gpu/tests/test_periodic_physics cuda "$dim" "$fft" "$fixture" smoke
  done
done
```
