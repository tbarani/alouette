# G1 progress — explicit real-field storage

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

G1 remains open for complex storage and sanitizer qualification.
