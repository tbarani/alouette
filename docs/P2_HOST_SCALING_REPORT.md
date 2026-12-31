# P2 Single-Node Host Scaling, Memory & I/O Report

**Revision:** `653bf67` (branch `docs/single-node-qualification-plan`)  
**Machine-readable dataset:** [p2_host_scaling.json](p2_host_scaling.json)  
**Qualification plan:** [SINGLE_NODE_QUALIFICATION_PLAN.md §5](SINGLE_NODE_QUALIFICATION_PLAN.md#5-p2--host-scaling-and-memory)

No solver optimizations were introduced during P2; this report establishes the
measured Host baseline, explains the first scaling limit for each workload, and
identifies the best rank count and placement policy on this workstation.

## 1. Machine Topology, Build & Placement Verification

- **CPU:** 2× Xeon Gold 6226R sockets, 16 physical cores/socket (**32 physical
  cores**, **64 logical CPUs**, SMT2), 2 NUMA nodes (Node 0: cores 0–15 / CPUs
  0–15, 32–47; Node 1: cores 16–31 / CPUs 16–31, 48–63). Allowed CPUs: `0–63`.
- **Memory:** 251 GiB total RAM (~245 GiB available before runs); `numactl` not
  installed.
- **Build & runtime:** Host Release (`ALOUETTE_WITH_GPU=OFF`,
  `ALOUETTE_WITH_MGIS=OFF`, `ALOUETTE_ALLOW_FFTW=OFF` PocketFFT default),
  GCC 11.4.0, Open MPI 4.1.8 (`mpiexec`), heFFTe 2.4.1, Kokkos 4.7.04,
  HDF5 1.14.6, `OMP_NUM_THREADS=1`, `OMP_PROC_BIND=false`.
- **Verified placement policies** (checked with `--report-bindings` prior to
  timing; exact rank counts confirmed: 4, 16, 4, 16, 32, 64):
  - `1socket` (`np ∈ {1, 2, 4, 8, 16}`): `mpiexec --map-by core --bind-to core -np <np>`
  - `2socket` (`np ∈ {2, 4, 8, 16, 32}`): `mpiexec --map-by ppr:<np/2>:socket --bind-to core -np <np>`
  - `smt64` (`np = 64`, separate SMT series): `mpiexec --use-hwthread-cpus --map-by hwthread --bind-to hwthread -np 64`

Every benchmark point executed **3 independent sequential launches** (zero
concurrent timing), reporting slowest-rank `MPI_Wtime` median and relative
spread `(max - min) / median`.

## 2. Best Placement & First Scaling Limit per Workload

| Workload | Grid (FFT) | Best config | Median cost | Speedup `S(1)` | `S(64/32)` | Primary scaling limit |
|---|---|---|---:|---:|---:|---|
| `ch_256x256` | `256²` (`r2c`) | `1socket np=16` | `0.412 ms/step` (`159.1 Mcells/s`) | `6.47×` | `0.42×` | L3-resident; inter-socket MPI latency hurts past 1 socket |
| `ac_256x256` | `256²` (`r2c`) | `1socket np=16` | `1.568 ms/step` (`41.8 Mcells/s`) | `6.53×` | `0.36×` | 16 FFTs/step; small-slab all-to-all latency across sockets |
| `ch_512x512` | `512²` (`r2c`) | `2socket np=32` | `1.257 ms/step` (`208.5 Mcells/s`) | `10.45×` | `0.52×` | FFT + redistribution (~100% equiv share); SMT contention |
| `ch_1024x1024` | `1024²` (`r2c`) | `2socket np=32` | `7.953 ms/step` (`131.8 Mcells/s`) | `9.49×` | `0.76×` | **1-socket DRAM BW wall** (`2socket np=16` is `2.01×` faster than `1socket np=16`) |
| `ch_128x128x128` | `128³` (`r2c`) | `2socket np=32` | `20.494 ms/step` (`102.3 Mcells/s`) | `8.64×` | `0.54×` | **1-socket DRAM BW wall** (`2socket np=16` is `1.89×` faster than `1socket np=16`) |
| `ch_256x256x256` | `256³` (`r2c`) | `smt64 np=64` | `279.4 ms/step` (`60.0 Mcells/s`) | `7.12×` | **`1.07×`** | DRAM latency bound (~1.3 GiB); only grid where SMT hides stalls |
| `fg_256x256` | `256²` (`r2c`) | `1socket np=16` | `4.010 ms/step` (`16.3 Mcells/s`) | `6.02×` | `0.33×` | 46 FFTs/step on small slab; cross-socket latency dominates |
| `fg_64x64x64` | `64³` (`r2c`) | `2socket np=32` | `15.218 ms/step` (`17.2 Mcells/s`) | `8.59×` | `0.51×` | FFT + redistribution (80% equiv share at `np=32`) |
| `m4_256x256` | `256²` (`r2c`) | `2socket np=32` | `0.952 ms/it` (76 it) | `8.93×` | `0.53×` | Small per-rank slab; global reduction + FFT latency |
| `m4_64x64x64` | `64³` (`r2c`) | `2socket np=32` | `5.324 ms/it` (77 it) | `11.77×`* | `0.54×` | *`10.92×` per-iter (`77` vs `83` it at `np=1`); 1-socket BW wall |
| `m5_256x256_r2c` | `256²` (`r2c`) | `2socket np=32` | `2.485 ms/it` (44 it) | `9.06×` | `0.40×` | `1.45×` faster than `c2c` at `np=32`; FFT latency past 32 ranks |
| `m5_256x256_c2c` | `256²` (`c2c`) | `2socket np=32` | `3.613 ms/it` (44 it) | `9.60×` | `0.47×` | 2× complex buffer traffic vs `r2c` |
| `m5_64x64x64_r2c` | `64³` (`r2c`) | `2socket np=32` | `11.678 ms/it` (44 it) | `8.89×` | `0.67×` | `1.62×` faster than `c2c` at `np=32`; 1-socket BW wall |
| `m5_64x64x64_c2c` | `64³` (`c2c`) | `2socket np=32` | `18.894 ms/it` (44 it) | `7.75×` | `0.79×` | DRAM BW + 2× FFT payload vs `r2c` |

## 3. NUMA (`1socket` vs `2socket`) & SMT (`64` vs `32`) Highlights

- **Small 2D grids (`ch_256x256`, `ac_256x256`, `fg_256x256`):** Keep runs on
  one socket (`1socket np=16`) — splitting across two sockets adds 8–12%
  inter-socket latency with no bandwidth payoff.
- **Large 2D & 3D grids (`ch_1024x1024`, `ch_128³`, `ch_256³`, `m4_64³`,
  `m5_64³`):** Always distribute evenly across sockets (`2socket`):
  - `ch_1024x1024` at `np=16`: `18.372 ms` (`1socket`) → **`9.152 ms`** (`2socket`, **`2.01×`**).
  - `ch_128³` at `np=16`: `48.383 ms` (`1socket`) → **`25.658 ms`** (`2socket`, **`1.89×`**).
  - `ch_256³` at `np=16`: `554.0 ms` (`1socket`) → **`319.2 ms`** (`2socket`, **`1.74×`**).
- **SMT (`np=64`):** Slower than `2socket np=32` on **13 of 14** workloads
  (`S(64/32) = 0.33×–0.79×`) due to shared core/L1/L2 execution and doubled
  all-to-all message counts. The lone exception is `ch_256³` (`1.07×` vs
  `np=32`, `1.4%` spread), where 16.8M cells keep DRAM latency exposed enough
  for SMT to overlap stalls.
- **M4 iteration-count honesty:** On `m4_64³`, `np=1` required `83` iterations
  (`58.144 ms/it`) while `np=32` required `77` iterations (`5.324 ms/it`). The
  wall-time speedup is `11.77×`, while the true per-iteration speedup is
  `10.92×` (the remaining ~7% is from floating-point reduction order). M5 held
  exactly `44` iterations across all ranks (`1..64`) and both FFT kinds.
- **P4 equation assembly (`bench_p4_phase_field`, `np=1`):** `--self-check-memory`,
  `--host`, `--host --sweep`, and `--host --restart-audit` all passed. At
  `64×64` R2C, assembled `spinodal_ch` ran at `0.0609 ms/step` vs generated
  `0.1414 ms/step` (paired ratio `0.435`, max field diff `8.33e-16`, zero
  unexpected transfers).

## 4. Phase Breakdown & Memory Accounting (`bench_p2_host_profile`)

Note: `fft_equiv` is an isolated `FftBackend` forward+inverse microbenchmark
scaled by `exactTransformsPerStep() / 2` run sequentially **after** stepping, so
it can slightly exceed 100% at `np=1` due to cache-state differences. It
cleanly separates FFT+redistribution cost from local `explicitRhs` physics.

| Workload | `np` / placement | `init+plan` | `step` | `fft_equiv` | `physics` | Solver buffers | Peak RSS `max` / `sum` | Node `Δ` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ch_512²` (4 ffts/st) | `1` / `1socket` | `27.2 ms` | `13.37 ms` | `150%` | `53%` | `20.0 MiB` | `62.5 / 62.5 MiB` | `4.1 MiB` |
| | `16` / `2socket` | `5.6 ms` | `1.81 ms` | `117%` | `21%` | `1.3 MiB` | `27.0 / 427.2 MiB` | `69.6 MiB` |
| | `32` / `2socket` | `4.3 ms` | `1.29 ms` | `109%` | `15%` | `0.6 MiB` | `29.2 / 905.1 MiB` | `150.3 MiB` |
| `ch_128³` (4 ffts/st) | `1` / `1socket` | `201.3 ms` | `179.29 ms` | `118%` | `50%` | `161.5 MiB` | `374.6 / 374.6 MiB` | `143.9 MiB` |
| | `16` / `2socket` | `29.5 ms` | `24.92 ms` | `93%` | `13%` | `10.1 MiB` | `54.8 / 870.5 MiB` | `313.8 MiB` |
| | `32` / `2socket` | `21.1 ms` | `20.14 ms` | `77%` | `9%` | `5.0 MiB` | `56.7 / 1790.6 MiB` | `499.2 MiB` |
| `ac_256²` (16 ffts/st) | `1` / `1socket` | `17.7 ms` | `10.67 ms` | `104%` | `53%` | `17.1 MiB` | `43.0 / 43.0 MiB` | `9.4 MiB` |
| | `16` / `1socket` | `4.2 ms` | `1.65 ms` | `104%` | `19%` | `1.1 MiB` | `23.3 / 369.5 MiB` | `58.6 MiB` |
| `fg_64³` (46 ffts/st) | `1` / `1socket` | `115.6 ms` | `130.34 ms` | `109%` | `17%` | `137.4 MiB` | `228.6 / 228.6 MiB` | `145.7 MiB` |
| | `32` / `2socket` | `12.0 ms` | `15.19 ms` | `80%` | `6%` | `4.3 MiB` | `34.3 / 1072.8 MiB` | `434.4 MiB` |

Per-rank `sum(VmHWM)` (`1790.6 MiB` on `ch_128³` at `np=32`) overstates
simultaneous physical node usage (`node_delta = 499.2 MiB`) by **>3.5×** due to
shared text/library pages and per-process allocator pools.

## 5. Parallel HDF5 Checkpoint I/O (`ext4`, warm local page cache)

Every cross-rank write→read verified `time()`, `lyapunov()`, and global
sum-of-squares checksum (`≤1e-12` relative). Cache condition: warm local
filesystem page cache (unprivileged; no `drop_caches`).

| Workload | `writer → reader` | Payload / file | Write+close (median) | Read+reopen (median) | Verified |
|---|---|---|---:|---:|---|
| 2D `512²` (4 fields) | `1 → 4` | `8.0 / 8.0 MiB` | `12.4 ms` (`643 MiB/s`) | `9.0 ms` (`889 MiB/s`) | yes |
| | `4 → 16` | `8.0 / 8.0 MiB` | `11.0 ms` (`730 MiB/s`) | `9.9 ms` (`810 MiB/s`) | yes |
| | `16 → 8` | `8.0 / 8.0 MiB` | `12.0 ms` (`669 MiB/s`) | `8.0 ms` (`1005 MiB/s`) | yes |
| | `32 → 16` | `8.0 / 8.0 MiB` | `17.4 ms` (`459 MiB/s`) | `9.8 ms` (`819 MiB/s`) | yes |
| 3D `128³` (4 fields) | `1 → 8` | `64.0 / 64.0 MiB` | `85.9 ms` (`745 MiB/s`) | `33.6 ms` (`1904 MiB/s`) | yes |
| | `4 → 16` | `64.0 / 64.0 MiB` | `56.8 ms` (`1128 MiB/s`) | `31.4 ms` (`2036 MiB/s`) | yes |
| | `16 → 8` | `64.0 / 64.0 MiB` | `54.6 ms` (`1172 MiB/s`) | `34.3 ms` (`1869 MiB/s`) | yes |
| | `32 → 16` | `64.0 / 64.0 MiB` | `58.8 ms` (`1088 MiB/s`) | `31.3 ms` (`2047 MiB/s`) | yes |

## 6. Reproduction Commands

```bash
export PATH="<host-spack-view>/bin:$PATH"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
cmake --build out/p03-host -j24 --target bench_p2_host_profile
python3 -u scripts/bench_p2_host.py --build out/p03-host \
  --evidence-dir out/qualification/p2-run1 --stage all --repeats 3 \
  --summary-out docs/p2_host_scaling.json
```

All raw samples, `lscpu.txt`, `bindings.json`, and `p4_*.log` remain in the
git-ignored directory `out/qualification/p2-run1/`.
