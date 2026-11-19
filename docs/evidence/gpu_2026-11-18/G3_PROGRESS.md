# G3 exit record — generated device thermodynamics

G3 adds internal CUDA companions for periodic, constant-mobility CH and
multi-order-parameter AC, including mixed CH/AC declarations. The same
SymPy bulk expression, explicit densities and manufactured source parser feed
both emitters. The CUDA registry matches the concrete generated CPU type;
it refuses grand-potential (including constant and variable mobility) and
handwritten models instead of falling back to Host. The supported CPU
declarations have no derived fields; an unknown field returns false without
writing the output on either path.

The companion launches synchronous Kokkos CUDA kernels for explicit density,
bulk density, source and both spectral symbols. It uses fixed-size packs of
typed Field views and captures only those views and scalars, not host field
containers, polymorphic model objects or the spectral grid. The source computes
global coordinates from slab offsets and spacings. Symbols consume the local
device-resident `k²` field; the solver's upload and use of that field are
deferred to G4. No solver call site or execution default changed.

## Qualification

- `gpu.thermodynamics_2d` then `gpu.thermodynamics_3d` exercise real CUDA fields
  on a Quadro GV100. They compare the running kernels both to independent
  formulas and to the generated CPU hooks on nonuniform states. The fixtures
  include shipped spinodal CH and four-OP grain AC, plus a test-only mixed
  model with unequal mobilities, gradient coefficients and stabilization.
  Spectral checks cover full and half layouts and the zero mode. Manufactured
  sources cover anisotropic spacings, nonzero offsets on each active axis,
  different times, and a field with no source in a source-enabled model.
  The shipped CH and AC MMS sources are also evaluated against their exact
  residuals. The mixed model exercises elementary and non-integer power
  expressions; the guard tests refuse output aliasing and out-of-grid slabs.
  Tests prefill each output on device with NaNs and verify there are no bulk
  host transfers during the launches. Maximum pointwise scaled error
  (`abs(error)/max(1,abs(reference))`, limit `2e-13`) was `4.38481e-16` in
  2D and `6.66134e-16` in 3D.
- All 16 shipped declarations build in the CUDA configuration: nine have
  device companions and seven grand-potential declarations explicitly refuse.
  `cuobjdump --dump-elf-symbols` confirms CUDA device entry points for the
  generated pointwise launches.
- The codegen hash change is additive: 32 previous CPU hashes are unchanged
  and 17 CUDA translation unit hashes are appended. Both generated CPU
  registry files were also compared byte-for-byte to `c9478cd`.
- CUDA-free, with GPUs hidden: **8/8** targeted checks passed (131.59 s):
  CH spinodal, AC shrinkage and AC MMS regressions, Host runtime default,
  and all four free-energy codegen checks. The OFF configuration registered
  no CUDA thermodynamics tests and did not include the CUDA-generated sources.
- CUDA build: **6/6** targeted checks passed (15.99 s), including the two
  device thermodynamics tests, Host default, CUDA FFT Field contract, codegen
  hashes and warning-clean Doxygen. Compute Sanitizer memcheck reported
  **0 errors** in each dimension, with OpenMPI CUDA buffer probing disabled
  for these single-rank runs (`OMPI_MCA_opal_cuda_support=false`).

This closes G3 only. No production GPU time step, solver speedup or distributed
device transport was exercised.
