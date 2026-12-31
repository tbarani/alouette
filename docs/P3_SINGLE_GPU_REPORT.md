# P3 Single-GPU (NVIDIA T400) Qualification Report

This report records the single-GPU correctness, residency, transfer, memory
capacity, lifecycle, and performance qualification for `alouette` on branch
`docs/single-node-qualification-plan` (from commit `71d9127`), following the
[single-node qualification plan](SINGLE_NODE_QUALIFICATION_PLAN.md) §6.
Machine-readable evidence (path-free) is stored in
[p3_single_gpu.json](p3_single_gpu.json).

No solver source files under `src/` or `include/` were modified during P3.

## 1. Environment, Driver, Kokkos `sm_75` & Library Audit

| Item | Value |
|---|---|
| GPU | NVIDIA T400 4GB (`sm_75`, compute cap `7.5`, idle `P8`, `30 °C`) |
| VRAM | `4096 MiB` total, `224 MiB` used (display/desktop), `3458 MiB` free at idle |
| Driver / CUDA toolkit | `580.178.04` / CUDA `12.9.86` (`nvcc_wrapper`) |
| MPI / Python | Open MPI (`mpiexec` OpenRTE `4.1.8`), Python `3.14.5`, `OMP_NUM_THREADS=1` |
| Kokkos override | `kokkos-4.7.04-42hosrl` (`cuda_arch=75`) placed ahead of view `lib/` in `DT_RPATH` |
| FFTW policy | `ALOUETTE_ALLOW_FFTW=OFF` (`ldd`: **zero** `libfftw` linkage; device FFTs on `libcufft.so.11`) |

- `readelf -d` confirmed `DT_RPATH` (not `RUNPATH`) places the `sm_75` Kokkos
  prefix ahead of `<cuda-spack-view>/lib` on both `out/p03-cuda/src/alouette`
  and `out/p03-cuda/python/alouette/_alouette.cpython-314-x86_64-linux-gnu.so`.
- `ldd out/p03-cuda/src/alouette` resolved `libkokkoscore.so.4.7` to the
  `sm_75` prefix alongside `libcudart.so.12`, `libcufft.so.11`, `libheffte.so.2`,
  and `libmpi.so.40`, with zero `libfftw` dependencies.
- `gpu.runtime_smoke` and `eq.device_python_mpi` passed with **0**
  `Kokkos::Cuda::initialize WARNING` lines.

## 2. CUDA CTest Suites & Multi-Rank Refusals

All GPU suites ran sequentially (`-j1`, `OMP_NUM_THREADS=1`, `OMP_PROC_BIND=false`)
in the isolated CUDA Spack environment:

| Selection | Result | Wall Time | Kokkos CUDA Warnings |
|---|---|---:|---:|
| Serial GPU (`-L gpu -LE mpi`) | **65/65** passed | `217.35 s` | `0` |
| `eq.boundary_subset` (check #11 Device `FieldState` refusal) | **1/1** passed | `0.90 s` | `0` |
| Shared-T400 MPI GPU (`-L gpu -L mpi`, 2/4 ranks, `staged` + `aware` + refusals) | **49/49** passed | `190.56 s` | `0` |
| **Total** | **115/115** passed | `408.81 s` | **`0`** |

This covers `gpu.fft_field_contract`, `gpu.bc_{stencil,real_transform,fgmres}_{1,2,4}`,
all `eq.device_*` qualification matrices (2D/3D/residency/MPI), checkpoint and
Host↔Device restart transactions, `gpu.distributed_*` (staged and aware MPI
transport plus coordinated failures), and `gpu.homogenization_*` (serial and `np=2`).
No shared-device MPI speedups are claimed.

Single-rank `--device` scaling workers explicitly refused `mpiexec -np 2`
(`RC=1` with `"--device scaling mode is single-GPU (np=1) only"`):

- `test_m2_strong_scale worker 256x256 --device`
- `test_fission_gas_rank_invariance <dir> --scale-2d --device`
- `test_m4_rank_invariance --scale-2d --device`
- `test_m5_rank --scale-2d r2c --device`

## 3. Open P0.1 Verification Items: `FV-01` & `FV-02`

Host CLI (`out/p03-host`, `--execution host`) and CUDA CLI (`out/p03-cuda`,
`--execution device`) ran in separate shells on identical JSON configs:

| Item | Case | Host Exit / Exec | Device Exit / Exec | Parity & Flux Balance |
|---|---|---|---|---|
| `FV-01` | `steady_conduction` linear (`7×13×1`, `k=2.7`, `S=0`) | `0` / `host` | `0` / `device` | `L∞ abs = 2.27e-13`, `rel = 1.12e-16`, `it = 1/1`, `balance_err = 0.0 / -4.36e-12`, `q_out = ±22.0909090909 W/m` |
| `FV-01` | `steady_conduction` heterogeneous (`32×32×1`, `k(x,y)`, `S(x)`) | `0` / `host` | `0` / `device` | `L∞ abs = 5.68e-14`, `rel = 1.43e-16`, `it = 23/23`, `res = 4.821e-10 / 4.822e-10`, `balance_err = 3.52e-13 / -4.90e-13` |
| `FV-02` | `boundary_evolution` (`model.equationSystem`) | `0` / `host` | **`2` / refused** | Refused: `"2D mixed-boundary FV assembly is Host-only; no qualified resident device FV evolution solver exists (staged Host fallback is refused)"` |
| `FV-02` | `boundary_evolution` (direct config) | `0` / `host` | **`0` / `device` (gap)** | Completes silently with `manifest.execution = "device"` even though `BoundaryEvolutionProblem` executes via Host scratch (`copyFrom`). Tracked as a bounded follow-up candidate (P5); no `src/` edit made in P3. |

## 4. VRAM Preflight Model & Measured T400 Capacity Envelope

Using `nvidia-smi` polling (`50 ms` interval) with a **`512 MiB` headroom guard**
(`budget = free_mib - 512 = 2946 MiB`), `bench_p3_gpu_audit --capacity-probe`
mapped 34 progressive grids across Cahn-Hilliard (`ch`, 1 field),
`FreeEnergy_grain_growth` (`ac`, **4 fields**), and `FissionGas` (`fg`, 5 fields).
**26/34** grids fit and executed with `h2d_warmed = 0, d2h_warmed = 0`; the
remaining **8** stopped cleanly at `capacity_limited_preflight` / `skipped_after_limit`
with zero crashes or OOMs.

Measured scaling laws (`real_bytes = Nx·Ny·Nz·8`, `spec_bytes = (Nx/2+1)·Ny·Nz·16`):

- `ch` (1 field): `dev = 12.1 × real`, `fft_ws = 3.0 × spec` + `~125 MiB` CUDA context
- `ac` (4 fields): `dev = 36.3 × real`, `fft_ws = 11.0 × spec` (pow-2) / `15.0 × spec` (non-pow-2 `2560²`) + `~125 MiB`
- `fg` (5 fields): `dev = 63.2 × real` (2D) / `70.5 × real` (3D), `fft_ws = 13.0 × spec` (pow-2) / `15.0 × spec` (`1536²`) + `~125 MiB`

| Model | Dim | Largest Verified Grid | `field_dev` (MiB) | `fft_ws` (MiB) | Peak VRAM (MiB) | Min Free (MiB) | Step Time (ms) | Throughput | First Limit (`preflight`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `ch` (1f) | 2D | `4096×4096` | `1536.5` | `384.1` | `2239` | `1443` | `474.3` | `35.4 Mcells/s` | `5120×5120` (`3145 MiB > 2946`) |
| `ch` (1f) | 3D | `288×288×288` | `2197.1` | `549.3` | `3047` | `635` | `691.8` | `34.5 Mcells/s` | `320³` (`3905 MiB > 2946`) |
| `ac` (4f) | 2D | `2560×2560` | `1800.8` | `750.4` | `3015` | `667` | `656.2` | `10.0 Mcells/s` | `3072×3072` (`3531 MiB > 2946`) |
| `ac` (4f) | 3D | `192×192×192` | `1955.2` | `597.4` | `2901` | `781` | `705.7` | `10.0 Mcells/s` | `208³` (`3380 MiB > 2946`) |
| `fg` (5f) | 2D | `2048×2048` | `2016.8` | `416.2` | `2861` | `821` | `1206.3` | `3.5 Mcells/s` | — (largest tested; `2048²` leaves `821 MiB` free) |
| `fg` (5f) | 3D | `160×160×160` | `2196.9` | `409.0` | `2941` | `741` | `1478.4` | `2.8 Mcells/s` | `176³` (`3604 MiB > 2946`) |

## 5. Host-vs-Device Parity & Transfer Accounting

`bench_p3_gpu_audit --verify-device` compared Device runs (3 launches per
workload, fenced before/after every phase) against independent Host-build
anchors written by `out/p03-host`:

| Workload | `L∞` Field Err | Rel Energy Diff | Conserved Mass Drift / Rel Diff | Iters (H/D) | Warmed H2D/D2H | Init H2D (MiB) | Diag / CK / VTI D2H (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ch_256²` | `3.02e-16` | `0.00e+00` | `1.68e-16` / `1.03e-16` | — | **`0 / 0`** | `5` / `1.51` | `0.50` / `0.50` / `0.50` |
| `ch_512²` | `2.43e-16` | `0.00e+00` | `6.38e-17` / `1.47e-16` | — | **`0 / 0`** | `5` / `6.02` | `2.00` / `2.00` / `2.00` |
| `ch_128³` | `1.39e-16` | `0.00e+00` | `4.43e-17` / `1.84e-17` | — | **`0 / 0`** | `5` / `48.50` | `16.00` / `16.00` / `16.00` |
| `ac_256²` (4f, non-conserved) | `6.66e-16` | `0.00e+00` | non-conserved / `0.00e+00` | — | **`0 / 0`** | `8` / `3.01` | `0.50` / `2.00` / `2.00` |
| `fg_128²` (5f; `f3/f4` conserved) | `3.89e-16` | `0.00e+00` | `f3/f4`: `≤5.20e-16` vs Host | — | **`0 / 0`** | `9` / `0.88` | `0.12` / `0.62` / `0.62` |
| `fg_64³` (5f; `f3/f4` conserved) | `4.44e-16` | `1.85e-16` | `f3/f4`: `0.00e+00` vs Host | — | **`0 / 0`** | `9` / `14.12` | `2.00` / `10.00` / `10.00` |
| `thermal_128²` | `2.18e-10` | `relEff 5.02e-12` | — | `79 / 76` | **`0 / 0`** | `7` / `0.89` | — |
| `thermal_64³` | `1.27e-10` | `relEff 1.73e-11` | — | `83 / 78` | **`0 / 0`** | `13` / `26.75` | — |
| `mechanics_128²` | `3.55e-15` | `relEff 4.32e-15` | — | `36 / 36` | **`0 / 0`** | `2` / `0.25` | — |
| `mechanics_64³` | `4.00e-15` | `relEff 1.28e-13` | — | `37 / 37` | **`0 / 0`** | `2` / `4.00` | — |

### Python Device Access Probe (`alouette.Solver`, `spinodal_ch`, `256²`)

- Resolved `execution = "device"`, `transport = "staged"`.
- `s.field(0)` **explicitly refused** with: `"Solver.field: a live numpy view exposes Host storage only; a CUDA solver has no device-pointer view. Use snapshot(a) for an owned copy, setField(a, u) / setFieldLocal(a, u) to write."`
- Measured latencies: `init = 5.70 ms`, `setField = 0.42 ms`, `warmed_step = 2.78 ms`, `snapshot = 0.55 ms` (`512 KiB`), `gather = 0.72 ms`, `max |snapshot - gather| = 0.0`, `peak_vram_delta = 49 MiB`.

### Lifecycle Memory-Stability Check

`bench_p3_gpu_audit --lifecycle-check` executed **25** `StabilizedSemiImplicit`
(`ch`, `256²`), **15** `ThermalCell` (`128²`), and **15** `MechanicsCell`
(`128²`) create/solve/destroy cycles:

- `fieldStorageBytes()` returned **`device = 0, host = 0, staging = 0`** after
  **every** destroy.
- `nvidia-smi` VRAM: `224.0 MiB` before → `291.0 MiB` peak → **`224.0 MiB`** after.
- Process RSS stayed flat after warmup: `144.0 → 144.3 MiB` (CH cycles 5–25),
  `148.0 MiB` (thermal cycles 5–15), `149.5 MiB` (mechanics cycles 5–15).

## 6. T400 Performance vs P2 Host Reference (`2× Xeon Gold 6226R`)

All 1-rank `--device` workers ran 3 independent launches sequentially and were
matched against `docs/p2_host_scaling.json` (`kSteps=40` 2D / `kVolumeSteps=2` 3D
for `test_m2_strong_scale`). `bench_p4_phase_field` also passed `--device`,
`--device --sweep`, and `--device --restart-audit` (`rc=0`, peak VRAM
`481 / 825 / 549 MiB`).

| Workload | Unit | Host `np=1` | Host Best (P2) | T400 Device | `S` vs `np=1` | `S` vs Best Host | Peak VRAM | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ch_256²` | ms/step | `2.67` | `0.41` (`1socket np=16`) | `1.33` | `2.01×` | `0.31×` | `283 MiB` | `relE 0.00e+00` |
| `ac_256²` | ms/step | `10.25` | `1.57` (`1socket np=16`) | `5.03` | `2.04×` | `0.31×` | `309 MiB` | `relE 1.47e-16` |
| `ch_512²` | ms/step | `13.14` | `1.26` (`2socket np=32`) | `5.80` | `2.26×` | `0.22×` | `333 MiB` | `relE 1.11e-16` |
| `ch_1024²` | ms/step | `75.49` | `7.95` (`2socket np=32`) | `24.85` | `3.04×` | `0.32×` | `429 MiB` | `relE 0.00e+00` |
| `ch_128³` | ms/step | `177.03` | `20.49` (`2socket np=32`) | `51.73` | `3.42×` | `0.40×` | `585 MiB` | `relE 2.22e-16` |
| `ch_256³` | ms/step | `1989.29` | `279.42` (`smt64 np=64`) | `377.36` | **`5.27×`** | **`0.74×`** | `2499 MiB` | `relE 2.22e-16` |
| `fg_256²` | ms/step | `24.15` | `4.01` (`1socket np=16`) | `15.76` | `1.53×` | `0.25×` | `335 MiB` | `L∞ 6.66e-16` |
| `fg_64³` | ms/step | `130.65` | `15.22` (`2socket np=32`) | `102.53` | `1.27×` | `0.15×` | `599 MiB` | `L∞ 7.77e-16` |
| `m4_256²` | ms/solve | `645.94` | `72.34` (`2socket np=32`) | `171.89` | `3.76×` | `0.42×` | `307 MiB` | `it=76/76/76`, `relEff 8.32e-13` |
| `m4_64³` | ms/solve | `4825.96` | `409.95` (`2socket np=32`) | `891.89` | **`5.41×`** | `0.46×` | `559 MiB` | `it=83/77/78`, `relEff 1.73e-11` |
| `m5_256² r2c` | ms/solve | `990.24` | `109.32` (`2socket np=32`) | `322.55` | `3.07×` | `0.34×` | `359 MiB` | `it=44/44`, `relErr 2.26e-11` |
| `m5_256² c2c` | ms/solve | `1526.45` | `158.96` (`2socket np=32`) | `489.80` | `3.12×` | `0.32×` | `365 MiB` | `it=44/44`, `relErr 2.26e-11` |
| `m5_64³ r2c` | ms/solve | `4566.69` | `513.85` (`2socket np=32`) | `1227.25` | `3.72×` | `0.42×` | `763 MiB` | `it=44/44`, `relErr 7.29e-12` |
| `m5_64³ c2c` | ms/solve | `6444.46` | `831.33` (`2socket np=32`) | `1871.97` | `3.44×` | `0.44×` | `777 MiB` | `it=44/44`, `relErr 7.29e-12` |

The entry-level 4 GB T400 outperforms a single Xeon core on every workload
(`1.27×–5.41×`), while trailing the dual-socket 32-core Xeon Gold 6226R node
(`0.15×–0.74×`), reflecting the node's higher aggregate memory bandwidth.
No speculative solver optimizations were made in P3.

## 7. Reproduction Commands

Use two **separate** shells so Host and CUDA Spack MPI environments never mix:

```bash
# Shell 1: Host-only anchors and FV-01/FV-02 Host baselines
export PATH="<host-spack-view>/bin:$PATH" OMP_NUM_THREADS=1 OMP_PROC_BIND=false
cmake --build out/p03-host -j16 --target bench_p3_gpu_audit
python3 scripts/bench_p3_gpu.py --stage host-anchors --out out/qualification/p3-run1 --host-build out/p03-host

# Shell 2: CUDA-only CTest, audit, workers, capacity sweep, and merge
export PATH="<cuda-spack-view>/bin:$PATH" OMP_NUM_THREADS=1 OMP_PROC_BIND=false
cmake --build out/p03-cuda -j16 --target bench_p3_gpu_audit
ctest --test-dir out/p03-cuda -j1 -L gpu -LE mpi --no-tests=error --output-on-failure
ctest --test-dir out/p03-cuda -j1 -V -R '^eq\.boundary_subset$' --no-tests=error
ctest --test-dir out/p03-cuda -j1 -L gpu -L mpi --no-tests=error --output-on-failure
python3 scripts/bench_p3_gpu.py --stage gpu-audit    --out out/qualification/p3-run1 --cuda-build out/p03-cuda
python3 scripts/bench_p3_gpu.py --stage gpu-workers  --out out/qualification/p3-run1 --cuda-build out/p03-cuda
python3 scripts/bench_p3_gpu.py --stage gpu-capacity --out out/qualification/p3-run1 --cuda-build out/p03-cuda
python3 scripts/bench_p3_gpu.py --stage merge        --out out/qualification/p3-run1 --json-out docs/p3_single_gpu.json
```
