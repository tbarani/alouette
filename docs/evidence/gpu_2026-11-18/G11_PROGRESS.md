# G11 — CUDA homogenization and property mapping

G11 was deferred during G12 and then implemented on `feature/m7-gpu`. Host
remains the default. The opt-in C++ scope is periodic thermal homogenization,
mechanics fixed-point iteration with built-in isotropic or laminate laws,
and phase-field geometry and property mapping. Both periodic transform
kinds are supported. The C ABI, MGIS and mechanics Newton remain Host-only.
The Python `ThermalCell` also accepts `device="cuda"` in a GPU build.

## Residency and numerical contract

- `CellFft` uses the same global-to-local layout contract for both backends.
  CUDA iteration keeps FFT spectra, iterate, residual, stresses and currents,
  and AA history on device. With default staged MPI transport the FFT itself
  stages transpose buffers; no assertion of zero backend transfers is made.
- Anderson's local reductions and mixture are on device. Its MPI norm and
  Gram reductions and the small KKT solve use Host scalars. The history is
  circular and preallocated; `gpu.homogenization_anderson*` checks the
  analytic global weights, rank-local operand refusal, restart of the
  history after stagnation, and no Field allocation or full-Field upload or
  download inside the step.
- Thermal conductivity faces are built on device. Only a packed first
  face travels through Host MPI buffers at construction; the single-axis
  halo restriction is unchanged. The common Host symbol assembly runs at
  construction and uploads the coefficients once. The stopping monitor
  keeps physical spacings and the correct half-spectrum weights.
- Elasticity computes the same acoustic-tensor projection on Host and
  CUDA, with the three force rows (including anti-plane equilibrium in 2D)
  and true tensor shears. Non-CUDA laws are refused before constructing a
  CUDA cell. The built-in CUDA laws do not stage a full voxel buffer per
  constitutive call.
- CUDA geometry explicitly zeroes odd derivative Nyquist modes. It
  returns CUDA lever fractions, normals, and properties with globally
  reduced band/fallback counts. `LaminateLaw` uses the same per-voxel
  material rule as Host. There is no property-mediated feedback to CH.

## Executed Example 14 workflow

```sh
source envAlouette.sh build-gpu
./build-gpu/examples/effective_properties --execution cuda --steps 4 \
  --snapshot-every 2 --checkpoint-every 4 --out "$out"
./scripts/verify_vti.sh "$out"
./build-gpu/examples/effective_properties --execution cuda \
  --from-checkpoint "$out/effective_properties_000004.h5"
```

One process on a Quadro GV100 ran the 128×128 case to `t=0.2`. The real VTK
reader opened all three frames with `phi`, `lambda` and `f2`. The direct
and reloaded rows matched at the reported precision: `lambda*_xx =
1.8183615`, `lambda*_yy = 1.8183646`, six iterations per load. The first
restart attempt used a mistaken filename and was refused; the command
above uses the actual file. This is a workflow check, not a claim of
cross-backend bit identity or scaling.

## CUDA verification

`ctest --test-dir build-gpu -R '^gpu\.homogenization_' -V` passed all
13 tests in the run preceding registration of the Example 14 smoke.
The tests use the GV100 in one-rank and shared-device two-rank mode.

| Check | Result |
|---|---|
| Anderson | Analytic global residual norm and constrained mix checked at one and two ranks, including circular overwrite and the stagnation reset. |
| Thermal | Noisy anisotropic 2D disk and 3D contrast-`10^4` laminate; the real-space face divergence agrees with the spectral monitor. In 3D the parallel result is `5000.5`, the normal result `1.99980001995` at printed precision. Both transform kinds and the split face are exercised. |
| Mechanics | All supported loads on a noisy 2D disk and a 3D laminate, including anti-plane rows; the real-space stress divergence agrees with the reported monitor. The 3D true-shear parallel and normal results are `21` and `3.80952380952`. Reciprocity is tested in the true tensor metric. |
| Negative controls and layout | The thermal classical control does not reach the physical discrete tolerance in 350 steps; the elastic continuum control ends at about `0.0671` after 150 steps. Plain seven-step fields at `np=2` agree with a CUDA `MPI_COMM_SELF` solve to `1e-12` on the 2D test fixtures. |
| Mapping | Tilted analytic normal errors below `2e-13`; all four scalar rules and the exact Nyquist fallback are checked. The 2D tilted elastic fixture gives `C*[xy,xy] = 3.97327488372`. |
| M6 accuracy anchor | Repeated the 64² tilted graded laminate and symmetric control against the independent direct laminate stiffness: error reduction over threshold `6105×` and `63.8×`, respectively, both within the original M6 gates. |
| Python surface | `gpu.homogenization_thermal_python{,_np2}` build the bound `ThermalCell` with `device="cuda"`, refuse a live CUDA view, exercise `gradient_snapshot`/`set_gradient` with the noisy-iterate discipline, and solve the 32² laminate on one and two ranks. Worst Host/CUDA/analytic scaled error was `1.133e-11` at np=1 and `9.584e-12` at np=2. |

The CUDA solve/composite transfer checks count full-Field copies; these
are not MPI transfer measurements. No separate-device, inter-node, large
rank-count, MGIS, or driver-free deployment result follows from this work.

## Regression suites

- Before the Python surface landed, the broader selection
  `ctest --test-dir build-gpu -R '^(gpu\.|field\.residency$|anderson\.history$|docs\.doxygen_clean$)' --output-on-failure`
  passed **84/84** (80 GPU-named tests plus the Field residency, Host Anderson,
  and Doxygen entries). After adding the two Python thermal-cell entries,
  `ctest --test-dir build-gpu -R '^gpu\.homogenization_' --output-on-failure`
  passed **16/16**, including the Example 14 CUDA pipeline smoke.
- With `ALOUETTE_WITH_GPU=OFF`, the 50-test homogenization regression
  selection `^(anderson\.history|m[456]\.|voxel\.png_thermal_cell|voxel\.thermal_cell)`
  passed **50/50**.
- `./scripts/check_docs.sh` reports Doxygen 1.9.1 warning-clean, and the
  frozen `include/alouette/coupling/alouette_micro.h` has no diff.

## Measured Host/CUDA speedup

Timing used `benchmarks/gpu_cell_benchmark` from the Release `build-gpu`
tree, one MPI rank on an idle Quadro GV100 (32 GiB) with an Intel Xeon Silver
4214R host. Each cell type ran a noisy 25%-area voxel disk, two converged unit
loads, and three reported samples after one unreported warm-up. `solve_s` is
the median sum of the two `solve()` calls; `total_s` adds construction and the
deterministic load preparation. Host ran with `OMP_NUM_THREADS=1`; an
additional 512² Host row used `OMP_NUM_THREADS=8`. CUDA used the default `r2c`
transform and staged MPI transport. Responses below are the two load columns
and agree at printed precision with identical iteration counts.

| Problem | Grid | Host solve | CUDA solve | Solve speedup | Host total | CUDA total | Total speedup | Iterations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Thermal | 64² | 0.2605 s | 0.0871 s | 2.99× | 0.2629 s | 0.0901 s | 2.92× | 210/210 |
| Thermal | 256² | 4.6828 s | 0.1117 s | 41.9× | 4.7221 s | 0.1279 s | 36.9× | 216/216 |
| Thermal | 512², Host ×1 thread | 22.173 s | 0.1740 s | 127× | 22.367 s | 0.2385 s | 93.8× | 202/202 |
| Thermal | 512², Host ×8 threads | 14.877 s | 0.1740 s | 85.5× | 15.012 s | 0.2385 s | 63.0× | 202/202 |
| Elastic | 64² | 0.4783 s | 0.0928 s | 5.16× | 0.4838 s | 0.0975 s | 4.97× | 77/77 |
| Elastic | 256² | 8.4718 s | 0.1150 s | 73.7× | 8.5654 s | 0.1402 s | 61.1× | 72/72 |
| Elastic | 512², Host ×1 thread | 38.969 s | 0.1866 s | 209× | 39.403 s | 0.2735 s | 144× | 69/69 |
| Elastic | 512², Host ×8 threads | 20.944 s | 0.1866 s | 112× | 21.157 s | 0.2735 s | 77.3× | 69/69 |

The thermal responses are about `1.6505`, `1.6512`, and `1.6505` for 64²,
256², and 512²; the elastic responses are `(1.7241, 1.0861)`, `(1.7223,
1.0851)`, and `(1.7215, 1.0846)` for the xx and true-xy loads.

The full Example 14 CUDA pipeline (`--steps 20 --snapshot-every 5`, 128², no
output directory) had median walls 0.83 s Host and 0.54 s CUDA over three runs:
**1.54× end to end**. Its final `lambda*` columns were identical
(`1.8191597`, `1.8191805`) with seven iterations per load. At this small grid
the CH evolution, setup, and process overhead dominate, so the cell microbench
speedups do not transfer directly to the whole example.
