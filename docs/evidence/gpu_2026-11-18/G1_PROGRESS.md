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

G1 remains open: scoped host staging and coherence, internal device access
and operations, transfer counts, complex storage and sanitizer qualification.
