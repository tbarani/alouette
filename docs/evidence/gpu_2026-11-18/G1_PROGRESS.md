# G1 exit record — explicit field storage

G0 closed at `62645b8`. This first G1 slice does not change solver execution.
Existing constructors still select Host. Explicit CUDA construction supports
`Field<double>` with zero-initialized, flat CUDA storage. Legacy pointer and
scalar accessors refuse it. Synchronous `copy_from` requires the same local
shape and preserves destination storage and residency; deep copy preserves the
source residency. Logical backing-store counters retain their meaning. CUDA
complex fields refuse until the representation and conversion are qualified.

`field.residency` exercised asymmetric `7×5×1` and `7×5×3` allocations,
initialization, H2D/D2H value preservation, D2D copy independence, empty
fields, shape and unsupported-storage refusals, moved-from ownership and
allocation lifetime.

- `build-gpu`: `field.residency`, `field.access_contract`, `gpu.host_default`,
  and `docs.doxygen_clean` **4/4 passed** after correcting the move parameter
  and backing-store documentation (4.28 s).
- CUDA-free G0 matrix tree, GPUs hidden: `field.residency`,
  `field.access_contract`, and `runtime.host_default` **3/3 passed** (1.14 s).
  Here the residency check requires explicit CUDA allocation to fail.

## Scoped staging and transfer accounting

Real CUDA fields now provide exclusive host read and edit leases. Edits
publish only on explicit commit; overwrite performs no initial D2H copy,
and a host commit defers upload until device access is needed. A lease keeps
its backing allocation alive independently of the Field handle and must end
before Runtime finalization. Ordinary Host fields keep their legacy access.

`field.residency` now exercises rollback on exception, overlap refusals,
device writes invalidating the mirror, device copies observing the latest
committed edit, and repeated host reads avoiding redundant transfers.
Process-wide counters pin exact H2D, D2H and D2D calls and bytes for the
sequence; they exclude backend traffic and zero-size copies.

- CUDA build: residency, host default, access contract and Doxygen **4/4**
  (7.29 s).
- CUDA-free build with GPUs hidden: residency, host default and access
  contract **3/3** (1.07 s).

## CUDA real-field operations

Internal synchronous Kokkos CUDA kernels now fill, apply AXPY (including
self-aliasing), and reduce the local sum of squares. They respect active host
leases and update staging coherence. The 2D and 3D tests compare every updated
value and the exact sum of squares, check empty and mismatched shapes, and
pin one required upload with no bulk download or extra Field allocation before
explicit readback. This is not solver execution.

- CUDA build: residency, host default, access contract and Doxygen **4/4**
  (7.80 s).
- CUDA-free build with GPUs hidden: residency, host default and access
  contract **3/3** (1.15 s).

Compute Sanitizer 2025.2.1 memcheck on `build-gpu/tests/test_gpu_field_storage`
completed with **0 errors**. This covers the real-field tests, not the pending
complex path.

## Complex representation qualification

The installed heFFTe 2.4.1 declares `cufftDoubleComplex` as a supported
complex scalar. `gpu.fft_complex_storage` qualified native typed allocations
with its cuFFT backend on a `7×5×1` shifted impulse: independent forward
coefficients (both components), normalized inverse, and both r2c and c2c, with
Kokkos and cuFFT using the same stream. The probe and Doxygen passed **2/2**
(7.83 s). This does not qualify an alouette CUDA FFT backend.

The complex Field implementation uses that native type on CUDA and true
`std::complex<double>` values on Host. Synchronous cross-space copies convert
components explicitly with temporary Host buffers; D2D stays native. Field
staging, coherence and transfer accounting are shared with the real path.
The complex transfer test uses unequal coordinate-coded components on
`7×5×1` and `7×5×3`, checks staged edits and D2D freshness, and pins transfer
counts and payload bytes in each direction. CUDA selection **5/5 passed**
(4.92 s), CUDA-free selection with GPUs hidden **3/3 passed** (1.03 s),
and Compute Sanitizer memcheck of `test_gpu_field_storage` reported
**0 errors** with the complex path included.

Separate accounting now distinguishes live primary Host and CUDA payloads
from cached host staging for CUDA fields. The counters report logical payload
bytes, not allocator capacity, transactional scratch or conversion scratch.
The test checks that staging is lazy, uncommitted scratch is not counted,
moving storage preserves the accounting, and all counters return to their
initial values on destruction. Final targeted regressions: CUDA **5/5**
(5.30 s), CUDA-free with GPUs hidden **3/3** (1.18 s), and Compute Sanitizer
memcheck **0 errors**. This closes G1; the standalone CUDA FFT backend (G2)
and GPU solver execution remain separate.
