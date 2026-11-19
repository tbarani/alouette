# G2 exit record — single-rank CUDA transforms

G1 closed at `5320b5e`. The first standalone `CudaFft` backend uses heFFTe
2.4.1 with cuFFT and native `cufftDoubleComplex`. It accepts owning CUDA
Fields, not untyped raw pointers; the existing Host FFT factories and CPU
plan options are unchanged. It stages both inputs on device to preserve them,
shares a Kokkos CUDA stream with cuFFT, and fences at return. Plan workspace
and staging buffers are persistent. The inverse uses `scale::full`.

`gpu.fft_field_contract` compares every coefficient to an independent DFT
on `8×1×1`, `7×5×1`, and `8×5×3` for both transform kinds, plus weighted
Parseval and roundtrip checks. It snapshots device inputs via separate Host
Fields (no caching that could hide a write) and checks shape/residency refusals
and transfers across repeated resident calls. The initial CUDA selection
passed **4/4** (8.14 s). CUDA-free `field.residency` and `fft.roundtrip`
passed **2/2** (0.67 s) with GPUs hidden.

Compute Sanitizer initially reported 24 `CUDA_ERROR_INVALID_VALUE` driver
calls, all during OpenMPI host buffer classification in heFFTe box discovery
(`mca_common_cuda_is_gpu_buffer` in `MPI_Allgather`). The numerical test
completed in that run. Repeating with `OMPI_MCA_opal_cuda_support=false`
gave **0 errors**; this switches off MPI's CUDA probing, not CUDA compute, and
is scoped to this one-rank memcheck. It is not a result for CUDA-aware MPI.

The follow-up pins two-rank refusal and zero Kokkos allocations across warmed
calls (the allocation probe cannot see opaque cuFFT allocations). The final
CUDA selection passed **5/5** (5.06 s), with **0 errors** in the scoped
memcheck. This closes the serial G2 gate. Distributed plan layout and
staged/CUDA-aware MPI exchanges remain for G7; no transport or solver
performance claim follows from these tests.
