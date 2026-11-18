# First CPU/CUDA timing comparison

**Scope: field microbenchmark, NOT solver acceleration.**
Measured on `feature/m7-gpu`, based on `45e4102`, with the uncommitted G0 and
benchmark additions. The benchmark is `benchmarks/gpu_field_benchmark.cxx`.

## Method

- Same operation and FP64 input: `y = 1.25*x + 0.75*z`.
- Exact result comparison for every output element; both implementations passed.
- Explicit Kokkos Host and CUDA execution, same Release build/toolchain.
- Seven trials, median reported; five warm-up launches.
- Alternating Host/device-resident measurement order.
- 1000 repetitions per trial for 4096 entries; 20 for larger cases.
- Completed execution fenced before and after timing.
- Allocation/runtime initialization excluded from both timings.
- Transfer-inclusive path uploads both inputs and downloads the output on
  **every** operation, using pageable host memory and a completion fence.
- No solver/model/FFT/MPI/I/O work measured.
- Host baseline test process had completed before these runs; benchmarks ran
  sequentially, not alongside our test suite.

CPU: two Xeon Silver 4214R sockets, 24 physical cores in total, 48 logical CPUs.
GPU: Quadro GV100, sm_70, 32 GiB, driver 580.173.02.
Dependency hashes and GCC 11.4.0 toolchain: see `G0_PROGRESS.md`.
No explicit fast-math option added. CPU affinity uses OpenMP
`OMP_PROC_BIND=spread OMP_PLACES=cores`; thread counts are separate process runs.

No clock locking, continuous temperature/power sampling, NUMA interleaving or
independent OS-load monitoring was performed. These are preliminary observations,
not a tuned STREAM comparison, a guaranteed speedup, or a production benchmark.
The 24-thread large-case CPU range (8.10–11.47 ms) shows material variation.
OpenMP worker waiting and host-memory placement can also affect transfer timing.

## Median measurements

Times are milliseconds per operation; speedup is CPU time / GPU time.

| Entries | CPU threads | CPU ms | GPU resident ms | GPU with copies ms | Resident speedup | With-copies speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1 | 0.009615 | 0.003021 | 0.045054 | 3.18× | 0.213× |
| 1,048,576 | 1 | 2.372580 | 0.046170 | 5.093270 | 51.39× | 0.466× |
| 16,777,216 | 1 | 41.093744 | 0.666448 | 82.765090 | 61.66× | 0.497× |
| 4,096 | 4 | 0.011647 | 0.003362 | 0.043710 | 3.46× | 0.266× |
| 1,048,576 | 4 | 1.385926 | 0.046004 | 5.263720 | 30.13× | 0.263× |
| 16,777,216 | 4 | 14.303263 | 0.673960 | 85.063926 | 21.22× | 0.168× |
| 4,096 | 24 | 0.012902 | 0.003500 | 0.327853 | 3.69× | 0.039× |
| 1,048,576 | 24 | 0.351586 | 0.056391 | 5.352722 | 6.23× | 0.066× |
| 16,777,216 | 24 | 11.397062 | 0.930124 | 82.822900 | 12.25× | 0.138× |

For the 24-thread CPU comparison, observed min–max ranges:

| Entries | CPU ms | GPU resident ms | GPU with copies ms |
|---:|---:|---:|---:|
| 4,096 | 0.012355–0.013361 | 0.003352–0.003598 | 0.250640–0.453228 |
| 1,048,576 | 0.316044–0.444160 | 0.049234–0.062562 | 5.279215–5.518369 |
| 16,777,216 | 8.102484–11.470416 | 0.880957–0.949772 | 82.524531–85.489677 |

## Interpretation

For the largest tested array, resident GPU work was **12.25× faster** than this
24-thread CPU implementation. Transferring all arrays for every operation was
**7.27× slower** than CPU. Keeping evolving fields on the GPU is therefore
important; moving individual CPU loops to CUDA with full-state copies is not a
useful acceleration strategy here.

The large resident gains **cannot be applied to the entire solver**: FFTs,
reductions, synchronization, model complexity, MPI and output have different
costs. The next decisive result is a correctness-checked complete periodic CH
step with GPU transforms and no per-step bulk transfers. The CPU-selected solver
has not acquired any GPU speedup from the G0 infrastructure alone.

## Reproduce

```bash
source envAlouette.sh build-gpu
cmake -S . -B build-gpu -DALOUETTE_WITH_GPU=ON
cmake --build build-gpu --target gpu_field_benchmark -j8
OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=cores build-gpu/benchmarks/gpu_field_benchmark
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=cores build-gpu/benchmarks/gpu_field_benchmark
OMP_NUM_THREADS=24 OMP_PROC_BIND=spread OMP_PLACES=cores build-gpu/benchmarks/gpu_field_benchmark
```

Run without concurrent suite/build workloads. The output includes all seven-trial
min/median/max values and selected GPU/thread count.
