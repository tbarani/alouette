# AGENTS.md

`alouette` is a Fourier-spectral solver for phase-field microstructure evolution and
FFT-based homogenization, with MFront/MGIS constitutive behaviours.

Stack: C++20, MPI (pencil decomposition, target: thousands of cores), Kokkos for portability,
heFFTe + FFTW3 for the FFT, sympy for free-energy codegen, MFront/MGIS behaviours. Free
energies are **declared in JSON and code-generated**. Derivatives are never hand-coded.

The implementation contract is `docs/DEVELOPMENT_PLAN.md` (milestones M0–M8 with numbered exit
checks). Do not start coding without reading it. `docs/README.md` is the map: which document is
authoritative for what, and which findings are still open. The ones you will actually need:
`docs/M3_CONFORMANCE_AUDIT.md` (what is and is not established, every open item with its
reason), `docs/HEFFTE_LIMITATION.md` (the `np`
ceiling and its residual gaps) and `docs/AUDIT_FFT_AND_PHYSICS.md` (reproduced baseline plus the
FFT and physics conventions).

Scope: Cahn–Hilliard, multi-phase grain growth (multi-OP Allen–Cahn), grand-potential
(KKS/Plapp), thermally driven pore migration (`PoreMigration`, SI units). Microstructure only,
no fracture or damage. Steady thermal homogenization, then elastic. **Periodic BCs only.**
2D checked before 3D at every milestone.

## Status

M0–M2 are closed. M3 (grand-potential) is implemented and conformance-audited against the
external test-suite specification; the remaining surface is O5 (CLI diagnostics), CO-01/CO-03,
TI-04's spatial half and the §12 CI tiers (`docs/M3_CONFORMANCE_AUDIT.md` §7). M8 (the Python
interface) is implemented and checked (see "Python interface (M8)" below and
`docs/DESIGN_M8_PYTHON.md` §8). M4 (steady thermal homogenization) is implemented and checked
(see "M4 homogenization" below and `docs/DESIGN_M4_HOMOGENIZATION.md` §10). The voxelized
microstructure input (the Mérope path, pre-M5) is implemented, checked and bound to Python (see
"Voxel input" below and `docs/DESIGN_VOXEL_INPUT.md` §11). M5 (elastic homogenization, with
the OPTIONAL MFront/MGIS interface) is implemented and checked (see "M5 (elastic homogenization
+ MGIS)" below and `docs/DESIGN_M5_ELASTICITY.md` §10). M6 (the microstructure →
effective-properties pipeline) is implemented and checked (see "M6 (the pipeline)" below and
`docs/DESIGN_M6_PIPELINE.md` §10). The pore-migration port (CEA's `PoroMigration`
`tests/ThermalCoupling/2D_amr/test1`, a hand-written `PoreMigration` model) is implemented for
M-a through M-d and oracle-reviewed (see "Pore migration" below and
`docs/DESIGN_PORE_MIGRATION.md`). `ctest` is 188/188 in the default tree (the
two-phase default: the 135 base entries + the six M6 checks + the five 2026-10-18 audit-fix
checks + the seven fission-gas checks (merged from `aagesen-uo2`) + the seven SLOTH-coupling
checks, the S0 plumb pair `t.communicator_isolation`/`t.coordinated_refusal`, the S0 ABI pair
`t.abi`/`t.abi_guard_pairing`, the S1 `t.offline_batch`, the S3 `t.monotone_schedule`, the
S3a `t.abi_v2`, plus the six fission-gas stage-5 checks `three_d` /
`rank_invariance_{1,2,4}` / `checkpoint` / `cli`, plus the 22 r2c checks from 2026-11-09,
`docs/DESIGN_R2C.md`; the MGIS entries do not exist under
`ALOUETTE_WITH_MGIS=OFF`). The MGIS tree (`ALOUETTE_WITH_MGIS=ON`, a separate
`build-mgis/`) was re-configured, rebuilt and re-run after the r2c default flip:
**194/194** (134 serial + 60 mpi; the 188 plus the six MGIS checks). Zero
warnings under `-Wall -Wextra`, Doxygen warning-clean.

Post-audit note (2026-11-10): the 188/188 and 194/194 counts above are the
pre-audit totals at the 2026-11-09 baseline. After the A01-A12 closures, the
P1 `mgis.collective_failure_*` checks and the `cli.fft_selection` regression,
the final two-tree suites at the post-fix working tree were 204/204
default (138 serial + 66 mpi) and 216/216 MGIS (146 serial + 70 mpi), recorded
in `docs/AUDIT_2026-11-09_RESOLUTION.md` and archived in
`docs/evidence/audit_2026-11-09/final_postfix/`. After the pore-migration port
(commits `1d27baf`..`8df2ba7`, 13 `pore_migration.*` entries) the default tree
is **217/217** at `8df2ba7` (the MGIS tree has not been re-run since; do not
quote a number for it). After M-d (2026-11-11, the 9 new thermal entries, 22
`pore_migration.*` in all) the default tree was **226/226** (154 serial + 72 mpi,
12m20s). After the pore campaign (phases 1-4, 2026-11-11, 33 `pore_migration.*`
entries: refined filter leg, SI window scan, ramp loading gate, and the affine
held-gradient mode) the default tree is **237/237** (158 serial + 79 mpi, 42m13s)
and the MGIS tree — re-run after the port for the first time — is **249/249**
(166 serial + 83 mpi, 44m09s), both measured at `22cf3cc`.

- **2026-11-09: the FFT backend default is r2c** (the Hermitian half spectrum,
  `docs/DESIGN_R2C.md`, commits `b88e7be` + `ba0291b`). `FftKind::R2C` halves the spectral
  box along x (`Nx/2+1` stored modes); c2c is one flag away (`--fft c2c` / `fft="c2c"` /
  trailing `FftKind::C2C`). Measured on FFT-dominated runs: 1.4-1.8x faster wall at OMP=4
  and 2.2-2.4x at OMP=1 (np=1/4), RSS -10..-35%, results identical at printed precision.
  The byte-stable contracts (`t.monotone_schedule`'s ALOUETTE-MONO-1 archive, the frozen
  C ABI v2 coupling path) are pinned to c2c explicitly. The MONO-1 bytes are a
  **same-toolchain** contract: the IC/archive hashes move with FMA contraction
  (`-march` from the Kokkos target) and libm, so the byte comparison is enforced only
  under `ALOUETTE_MONOTONE_STRICT=1`; the portable invariants always run. See
  `docs/evidence/validation_2026-11-16/REPORT.md`. See the FFT gotchas below for the
  heFFTe r2c input-clobber warning.

- **The SLOTH multiscale coupling IS on this branch now**: merged from
  `sloth-coupling` on 2026-10-30 (`a82a077`). The frozen C ABI
  `include/alouette/coupling/alouette_micro.h` (v2), its `t.*` checks, and the design
  docs. The FE² driver app is NOT here: since 2026-10-29 it lives in the separate
  `guepier` repo (`/home/tommy/projects/guepier`), which pins alouette `d6a8790` /
  ABI v2 and builds `alouette_core` with `-DALOUETTE_BUILD_PYTHON=OFF
  -DBUILD_SHARED_LIBS=ON`, keep the ABI header byte-stable and that build working.
  Remaining multiscale work (Lane F, S5) is tracked in guepier's handoff.

- **M1.** 2D serial CH + multi-OP AC, stabilized semi-implicit, codegen free energies. All
  six checks closed, including the PFHub BM1(a) regression (`docs/DEVELOPMENT_PLAN.md` §9).
- **M2.** heFFTe pencil decomposition. `np ∈ {1,2,4,8}` reproduce the M1 serial anchors
  bit-for-bit, with a negative control that fails when the offset is broken. Parallel `.pvti`
  mosaics verified with the real `vtkXMLPImageDataReader`. Strong scaling on this box: 1.84×
  @2, 2.90× @4 (its 4 physical cores), degrading @8 (hyperthreads). 3D CH/AC, 3D ParaView
  output, HDF5 checkpoint/restart and a two-axis 3D decomposition are all done. That
  decomposition lifted the rank ceiling from `np <= Nz` to `np <= min(Ny·Nz, Nx·Nz, Nx·Ny)`.
- **M3 (grand-potential).** Design approved (`docs/DESIGN_M3_GRAND_POTENTIAL.md`), 2D checked
  first, and implemented. `f` and `kappa` are non-dimensional by convention; real units are a
  prerequisite for the application layer. Two things are worth not re-deriving.
  - **M3b needed nothing.** It was scoped as a numerical study (lagged coefficient vs
    operator splitting vs real-space correction) on the grounds that unequal χ makes
    `∇·(M∇μ)` variable-coefficient and the framework's operator split is diagonal. The split
    *is* diagonal, but the framework applies a **diagonal symbol to a pointwise function**,
    and `μ` is pointwise in the evolved fields. So `L_c = −D_ref k²`, `n_c = M·μ − D_ref·c`,
    `P_c = −k²` gives `−k²FT(Mμ) = ∇·(M∇μ)` exactly for any constant per-phase χ, and
    independently of `D_ref`: the added and subtracted reference operators cancel term by
    term. `D_ref` is a numerical choice, not a physical parameter. Matched and unmatched χ are
    now one code path. Pinned by `m3.reference_split` (spec TI-03) and
    `m3.grand_potential_equilibrium`.
  - **The matched-χ restriction in the contract is obsolete.** It was a consequence of the
    scoping error above. Variable mobility `M(x)` (spec SP-03) is where the structural limit
    actually bites: `−k²FT(Mμ) = ∇²(Mμ) ≠ ∇·(M∇μ)`, and the difference `∇M·∇μ` is a real-space
    product of two gradients, which no diagonal symbol expresses. **It is now implemented and
    checked** (`m3.varmob`), on the same flux-divergence mechanism as `ThermalPhaseField`: a
    mobility expression that mentions `phi` emits the flux hook `J_c = M(phi) grad mu(phi, c)`
    (density `-Dref lap c`), and a number or parameter name keeps the pinned constant-M path
    BYTE-IDENTICAL. The two paths are deliberately NOT unified (they agree only to the
    discretisation level, and unifying would move every pinned M3 number). Design and outcome:
    `docs/DESIGN_M3_VARIABLE_MOBILITY.md`; conservation is structural since the 2026-10-18
    audit (the flux divergence's k = 0 is zero by construction, checked by `m3.varmob` at
    `|delta mean(c)| <= 1e-14`), and the old "measured residual" caveat is history in that
    note.
- **M4 (thermal homogenization).** Implemented and checked: the steady scalar cell problem
  `div(lambda(x)(grad theta + E)) = 0` solved by the direct Lippmann–Schwinger fixed point
  with the WillotFD Green operator (the exact inverse of the 5/7-point scheme), the
  DERIVED harmonic face rule (the voxel-aligned laminate is exact, not second order), and
  `core::Anderson` (AA(5)) acceleration. Fourteen `m4.*` ctest entries, all green; the
  classical operator is kept behind a switch as the checked negative control and DIVERGES
  where WillotFD converges. The η₁ monitor's residual symbols are the PHYSICAL backward
  symbols. The pixel-unit form is a divergence only at isotropic h and stalled at the
  exact fixed point on anisotropic grids (found by the voxel example with real Mérope
  spacing, fixed, and checked by `m4.anisotropic_monitor` with disk teeth a laminate cannot
  provide: at the laminate fixed points the residual degenerates, so both forms converge).
  Design, measured outcome and the review catches:
  `docs/DESIGN_M4_HOMOGENIZATION.md` (§10).
- **The 2026-10-18 audit.** An independent code audit (twelve findings F01–F12) was
  triaged, source-verified, and fixed in one campaign: all twelve are CLOSED with pre-fix
  evidence in its resolution log (one recorded deferral: F09's model-parameter fingerprint).
  Headline fixes: the ABM order/
  coefficient/history/stage-time corrections, the 3D derivative dimensionality, the
  conservative flux-divergence thermal transport (plus the generated variable-mobility
  path, design and outcome in `docs/DESIGN_THERMAL_FLUX_TRANSPORT.md`), the
  collective-safe validation policy, the transactional checkpoint, the Python/runtime
  guards, the finiteness refusals and the CMake portability work.
- **Verification.** The specification's tests live in `tests/test_m3_*.cxx` plus
  `tests/test_io_derived_field.cxx`, with shell checks in `scripts/check_*.sh`.
  `scripts/report_m3.sh` writes `build/m3_results.json` in the spec §13 schema. Everything not
  implemented is recorded there as `untested` with its reason (PA-03/GPU, the
  ≥1024-rank check), never as passed. `docs/M3_CONFORMANCE_AUDIT.md` is the authority on what is
  and is not established.
- **Documentation.** Every `.h`/`.cxx`/`.py`/`.sh` file carries a Doxygen header (`\file`,
  `\brief`, `\author`), the public API is documented, and `doxygen Doxyfile` is warning-clean.
  `docs/README.md` maps which document is authoritative for what.

Never claim the ≥1024-rank weak-scaling check or GPU support. GPU hardware is present on
the current host (one Quadro GV100, measured 2026-11-18, see "Environment facts"), but the
solver does not run on it yet — never claim GPU support. The rank ceiling is no longer the
3D blocker it was, but a 2D run is still capped at `min(Nx, Ny)`; a two-axis 3D run writes
`.pvti` (two sequential face exchanges, pinned by `m2.pvti_multiaxis_np8`;
`docs/HEFFTE_LIMITATION.md`).

### The two bugs that cost the most, and the pattern behind them

Both were in the generated grand-potential kernels, and both survived a test that was supposed
to catch exactly them.

1. the generated `c_eq` was missing a parenthesis (`A*ca + 1 + (−B)*cb` for
   `A*ca + (1−B)*cb`), a `+0.2` error in `c_eq` that made μ wrong by 0.4;
2. the kernels recovered μ with a constant χ, `(c − c_eq)/χ_α`, where the constitutive
   inversion needs the pointwise `χ(φ) = hχ_α + (1−h)χ_β`.

The pattern: **a callable that mirrors a kernel is not a test of the kernel until something
compares them.** Both bugs were invisible to every test built on a uniform state, because a
constant `c_eq` or `χ` offset shifts μ uniformly, which is self-consistent. Bug 2 was
invisible to the round-trip test too, because that test exercises the callable, which always
used the pointwise χ. The kernel is what runs.

Guards now in place: `m3.coupling` CASE 0 (record id `m3.constitutive`) sweeps 441 `(φ, c)`
states and pins the kernel's μ, recovered from its own composition source, against the
specification's inversion. The specification's fixture uses unequal χ deliberately, "to expose
coupling mistakes". Keep it that way. When you add a callable, add the comparison to the kernel
in the same commit.

### When a verification result is stubbornly unexplained, suspect the framing first

Four rounds of external review on the thermal model closed by fixing, in order: the enthalpy
form, the linearisation, the comparison's functionals, and the absence of a check. Every one of
them was a defect in the comparison, not in the code, and the two that were argued against had
the same shape.

- *"The enthalpy form and the missing heat capacity are separate concerns."* They are one
  defect: the conserved variable and the coupling constant are **not independent choices**
  once you derive both from `e = f − T∂f/∂T`.
- *"The measured growth exceeds the scheme, so the operator must be at fault."* It was a
  per-step rate compared against a total. The reference and the measurement were not the same
  functional.

Both framings were reasonable and both contained a hidden assumption.

> When a result is stubbornly unexplained, the first suspect is the boundary you drew around
> the problem, not the code inside it.

The operational form of it, which is what actually caught these: **the reference must be
derived from the same bookkeeping as the thing measured.** Same variables, same units, same
functional, same normalisation. `m3.varcoeff`, `m3.reference_split` and `thermal.phase_field`
CASE 1 all compare against the scheme's own quantity rather than the continuum, for exactly
this reason.

## Environment facts, measured. Do not re-derive

- `libfftw3-dev` is absent and `sudo` needs a password. spack is the dependency manager; never
  plan on apt.
- spack lives at `/home/tommy/school_milano/spack` (1.1.0, not on PATH; set
  `ALOUETTE_SPACK_ROOT` or rely on `envAlouette.sh`'s fallback). The old
  `/home/tommy/project_bis/spack` was deleted on 2026-10-29 and the alouette env was
  reinstalled under `school_milano/spack` the same day; the old `.spack-env/view`
  symlinks pointed into the deleted store and were regenerated. Envs are created under
  `spack/var/spack/environments/`.
 - **2026-11-18, the current host is `tb263902`** (the `/home/tommy/...` paths above describe
   the original box): spack **1.2.2** is at `~/projects/spack` and **on PATH**
   (`command -v spack`), so `envAlouette.sh` finds it without `ALOUETTE_SPACK_ROOT`.
   Compilers detected: gcc 11.4.0 (default), gcc 12.3.0, clang 14. 24 physical cores
   (48 logical, 2 sockets × 12 cores), 62 GB RAM, 169 GB free on `/home`. **GPU, measured
   2026-11-18:** one NVIDIA **Quadro GV100** (compute capability 7.0 / sm_70, 32 GB) at
   `0000:d5:00.0`, driver 580.173.02 (runs CUDA up to 13.0), `/dev/nvidia0` present
   (`nvidia-smi`). The env (`spack.yaml`) now carries the GPU stack: `cuda@12.9.1`,
   `openmpi@4.1 +cuda ^cuda@12.9.1`, `kokkos@4 +openmp +cuda +wrapper cuda_arch=70
   ~rocm ~sycl`, `heffte@2.4.1 +fftw +cuda ~mkl ~rocm` (rationale in the `spack.yaml`
   header: heffte +cuda refuses non-CUDA-aware MPI, and the openmpi@4.1 recipe declares
   the cuda dependency only for @5, hence the explicit `^cuda`; kokkos +cuda with %gcc
   requires `+wrapper`). Solver GPU support is still NOT implemented — with +cuda,
   Kokkos' DefaultExecutionSpace is the CUDA backend, so the code-side milestone remains
   the `Field` host-mirror rewrite.
 - **2026-11-18: run this env's `spack install` under a pseudo-tty, not bare.** The NVIDIA
   runfile (`cuda_12.9.1_575.57.08_linux.run`) opens `/dev/tty` even with `--silent`
   (line 234: `cannot create /dev/tty: No such device or address` in a non-interactive
   shell); a headless attempt died mid-install (status 15 in the stage log). The working
   form, measured (cuda@12.9.1 installed in 3m24s, download cached from the failed attempt):
   `nohup script -qec "spack -e <repo> install -j16 >> spack-install.log 2>&1" /dev/null &`
 - **2026-11-18: env install DONE (90 packages), GPU stack verified end to end.** `cuda@12.9.1`
   (nvcc 12.9.86), `openmpi@4.1.8 +cuda` is CUDA-aware (`ompi_info`: `--with-cuda=<cuda
   prefix>`, `opal_built_with_cuda_support=true`, `btl: smcuda`, `coll: cuda`),
   `kokkos@4.7.04 +cuda +wrapper cuda_arch=70` (`KokkosCore_config.h`: `KOKKOS_ENABLE_CUDA`,
   `KOKKOS_ARCH_VOLTA70`), `heffte@2.4.1 +cuda` (`libheffte.so` links `libcufft.so.11` /
   `libcudart.so.12`). Smoke test measured on the GV100: a Kokkos `parallel_for/reduce`
   compiled with `view/bin/nvcc_wrapper --extended-lambda -gencode=arch=compute_70,code=sm_70`
   printed `num_devices=1`, `DefaultExecutionSpace=Kokkos::Cuda`, exact sum. Note for
   hand-compiled files: nvcc's default arch does NOT cover sm_70 — pass the `-gencode`
   explicitly (Kokkos' own build takes it from `cuda_arch=70`). `source envAlouette.sh`
   works on this host unchanged (spack on PATH, view-first `CMAKE_PREFIX_PATH`).
- **spack 1.0 YAML gotchas**, both of which cost time: a trailing colon makes a spec
  `{'cmake@3.28': None}` and fails schema validation. Write `- cmake@3.28`, no colon. Package
  names use hyphens (`nlohmann-json`, `py-sympy`) even though the repo directories are
  underscored.
- `kokkos` variants in `spack.yaml` are `+openmp +cuda +wrapper cuda_arch=70 ~rocm ~sycl`
  (GPU update 2026-11-18; before that `+openmp ~cuda ~rocm ~sycl`). With `+cuda` and `%gcc`
  (not `%clang`/`+cmake_lang`), `+wrapper` (kokkos-nvcc-wrapper) is **required**. There is
  **no `hip` variant** (ROCm is `rocm`). An invalid variant fails concretization, not just
  the build.
- Verified concretizable: `cmake@3.28`, `cuda@12.9.1`, `openmpi@4.1 +cuda ^cuda@12.9.1`,
  `kokkos@4 +openmp +cuda +wrapper cuda_arch=70`, `fftw@3.3.10 +mpi +openmp`,
  `heffte@2.4.1 +fftw +cuda ~mkl`, `hdf5@1.14 +mpi ~cxx ~fortran`,
  `tfel@master`, `mgis@master`, `nlohmann-json`, `py-sympy`. **`kokkos-fft` and `kokkos-kernels` are
  NOT in spack.** Use FetchContent if ever needed. HDF5 is required for the checkpoint; it
  ships no CMake config in the view, so `FindHDF5` locates it (`HDF5_PREFER_PARALLEL TRUE` →
  `HDF5_IS_PARALLEL=ON`).
- MKL single-node FFTW3 works but exports **zero `fftw_mpi_*` symbols**. MKL is not needed
  (heFFTe + spack FFTW3 is the FFT stack); it is an optional heFFTe backend only.
- **The view's `libz` is zlib-ng in compat mode** (`libz.so.1.3.1.zlib-ng` beside a
  standard `zlib.h`): the symbols the PNG reader uses (`crc32`, `inflate`,
  `inflateInit_`, `zlibVersion`) are present unmangled (measured), the opposite of the
  MKL case, so `find_package(ZLIB)` resolving inside the view is safe and expected
  (measured: it does). `/usr/include/zlib.h` also exists, so keep
  `CMAKE_PREFIX_PATH` view-first.
- **`tfel` / `mgis` are pinned to the DEVELOPMENT BRANCHES** (user direction, 2026-10-16;
  the spack recipe's `mgis@master -> tfel@master` lockstep is why they move together; the
  old `tfel@5.1.0`/`mgis@3.1.0` pair is uninstalled). **2026-11-18: both are commented
  out of `spack.yaml` on this host** — MGIS is not GPU-ready yet, so the GPU env skips
  them (nothing else depends on them); uncomment the two lines to build a `build-mgis`
  (`ALOUETTE_WITH_MGIS=ON`) tree here. Measured: `mfront` reports
  **5.2.0-dev (git `ff0959ece`)**; building tfel master took 11m33s here. The view's MGIS
  CMake config lives at **`share/mgis/cmake/`** (NOT `lib/cmake/`) and needs an explicit
  hint. The directory is `mgis`, the package is `MFrontGenericInterface`, so CMake's
  name-directory convention misses it (`MFrontGenericInterface_DIR` or
  `share/mgis/cmake` on the prefix path; both measured working). Exported target:
  `mgis::MFrontGenericInterface`. A behaviour compiled by this `mfront` loads in this
  MGIS; the integration conventions measured so far (`Temperature` required; true tensor
  shear components; the 6x6 tangent with `sigma_a = K_ab eps_b`) are pinned in
  `docs/DESIGN_M5_ELASTICITY.md` §3g. Compile a behaviour with
  `mfront --obuild --interface=generic <file>.mfront` (writes `src/libBehaviour.so`).
- `/opt/moose` is a legacy MOOSE/Trilinos tree (Kokkos far too old). Ignore it.
- Measured toolchain: **g++ 13.3.0, cmake 3.28.6, OpenMPI 4.1.8, Python 3.14.5, sympy 1.14.0,
  HDF5 1.14.6**.
- **CMake warns ~40× that the view's `libgomp.so.1` may shadow the compiler's.** It does load,
  but it is spack `gcc-runtime-13.3.0`, matching the compiler, so it is benign today. It
  becomes an ABI hazard the moment the compiler and that runtime diverge.

## Build / test (verified)

The spack env view is the source of truth for include paths. **`scripts/spack-env.sh` is NOT
sufficient for a fresh configure; it misses heFFTe** (measured: `find_package(Heffte 2.4)` fails
with it). **`source envAlouette.sh [build-dir]`** (checked in at the repo root) runs the
whole flow below for you, spack activation, the view-first `CMAKE_PREFIX_PATH`, `PYTHONPATH`
to the built Python module, and an `OMP_NUM_THREADS=1` default when the caller has not set
one; on a machine where spack is not on PATH, set `ALOUETTE_SPACK_ROOT` first. The manual
recipe below remains the record of what it does, and the fallback:

```bash
# One-time per shell: write the env-activation script.
SPACK=/home/tommy/school_milano/spack/bin/spack   # 1.1.0; was project_bis until 2026-10-29
# The working form is `env activate -d <dir> --sh` (notice the flag order).
$SPACK env activate -d /home/tommy/projects/alouette --sh > /tmp/alouette_env.sh

# In each build/test shell, source it AND export CMAKE_PREFIX_PATH to the env view.
# The activate script does not set CMAKE_PREFIX_PATH, and a fresh configure needs it
# to find Kokkos, heFFTe, MPI, nlohmann_json.
source /tmp/alouette_env.sh
export CMAKE_PREFIX_PATH=/home/tommy/projects/alouette/.spack-env/view:$CMAKE_PREFIX_PATH

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # rm -rf build only if stale
cmake --build build -j8
cmake --build build --target run-ctest           # the DEFAULT suite run: 159 tests, ~12 min
```

- **Configuring (2026-11-18): `./configureAlouette.sh`** wraps the above in one
  command — it sources `envAlouette.sh <build-dir>` (spack activation,
  view-first `CMAKE_PREFIX_PATH`, `PYTHONPATH`) and runs the cmake line with
  the options plumbed: `./configureAlouette.sh` → `build/` host-only (default),
  `./configureAlouette.sh build-gpu --gpu` → `build-gpu/` CUDA build,
  `./configureAlouette.sh build-mgis --mgis` → the MGIS tree. Extra args after
  `--` go to cmake verbatim; `ALOUETTE_BUILD_TYPE` sets the build type.
- **The GPU option: `ALOUETTE_WITH_GPU`, default OFF** (root `CMakeLists.txt`,
  next to `ALOUETTE_WITH_MGIS`). **M7 G0 follow-up, 2026-11-18:** ordinary
  Fields now explicitly own flat HostSpace storage, and host loops/manifests
  explicitly use DefaultHostExecutionSpace. The temporary global
  `KOKKOS_ENABLE_DEFAULT_DEVICE_TYPE_OPENMP` override has been removed; compiling
  GPU capability must not silently move existing solver fields to CUDA.
  ON defines `ALOUETTE_HAVE_GPU=1` (PUBLIC), links `CUDA::cudart`, and requires
  CUDAToolkit + a `+cuda` Kokkos (loud `FATAL_ERROR` otherwise). No extra nvcc
  flags are added: the `Kokkos::kokkos` target already exports
  `--extended-lambda` and `-arch=sm_<N>` from its own `cuda_arch` (a second
  `-gencode` makes nvcc error "ARCH is being set twice", measured). ON compile-tests
  an actual CUDA kernel through the effective compiler/launcher; `--gpu` selects
  `nvcc_wrapper` explicitly. The GPU tree must be a FRESH directory when changing
  compilers. Build-tree CUDA runtime search paths propagate to core consumers.
  CUDA-enabled Kokkos can launch nvcc even for an OFF build, so pybind11's optional
  LTO extras are disabled with that dependency (duplicate `fatbinData` link failure).
  **Host computation is not CUDA-independent deployment:** hiding CUDA devices
  makes this env's Kokkos initialization abort even with the option OFF. Use a
  separate CPU-only dependency environment for a GPU-independent binary.
  `gpu.runtime_smoke` and `gpu.host_default` qualify dependency execution and host
  defaults, not a GPU solver. `build-gpu/` is gitignored.

`run-ctest` is the two-phase default: the serial bulk runs on the detected
**physical cores** (`ALOUETTE_CTEST_JOBS`, default `NUMBER_OF_PHYSICAL_CORES`,
32 on the current host), then the `mpi`-labelled entries run sequentially by
default (`ALOUETTE_CTEST_MPI_JOBS=1`), because concurrent `mpirun` launches can
exhaust OpenMPI's slot count and the wall-time check `m2.strong_scale` needs a
quiet machine. The label contract is in `tests/CMakeLists.txt`:
**adding an MPI test means adding `LABELS mpi`**. The plain
`ctest --test-dir build --output-on-failure` also works.

- **The MGIS variant (M5, `ALOUETTE_WITH_MGIS`)**: a SEPARATE tree,
  `cmake -S . -B build-mgis -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=ON && cmake --build build-mgis -j8`,
  then the same two-phase suite there (165 entries: the 159 of the default tree plus
  the six MGIS checks; the four behaviours compile at build time; measured 165/165 at
  the stage-5 close, 2026-10-30). The default tree stays OFF (OFF means
  nothing, no materials/, no behaviours, no MGIS ctest entries).
  `./scripts/report_m5.sh [build-dir]` writes `m5_results.json` for either tree.

- **One test:** `ctest --test-dir build -R <name> -V` (names: `ctest -N`).
- **Examples live in `examples/`** (built by default, NOT ctest checks): one
  directory each with a `README.md`, and `examples/README.md` is the index plus
  the seven-step skeleton every example follows. Build one with
  `cmake --build build --target <name>`; run them from the repo root so their
  `out_*` directories land there (gitignored). Every example has a Python mirror
  (`<name>.py`, same directory); those run as
  `PYTHONPATH=$PWD/build/python python examples/NN_*/<name>.py` from the repo
  root, and the single `examples.python_smoke` ctest rot-checks them (it runs each
  mirror with its CWD in `build/tests/examples_smoke_scratch/<name>/`, so the smoke
  never litters the repo root with `out_*`; run a mirror by hand from the root for
  the documented `./out_*` location). `11_python_bindings` and
  `17_pore_morphology` are Python-only (the script IS the example, no C++
  program); `17`'s checked end-to-end entry is
  `pore_migration.morphology_example`.
- **Python (M8)**: the binding builds by default (`ALOUETTE_BUILD_PYTHON=ON`;
  a hard error when pybind11 is missing, a clean skip when the option is OFF).
  Its tests are the `m8.*` ctest entries plus `examples.python_smoke`; run a
  script directly with `PYTHONPATH=$PWD/build/python python <script>`. The
  env Python only, see the "Python interface (M8)" section below.
- **Export `OMP_NUM_THREADS=1` for the whole suite run**, not only for the `mpirun` entries
  (which already pass `-x OMP_NUM_THREADS=1`): a serial entry otherwise lets Kokkos spawn one
  thread per core, which thrashes this 4-core box and makes timing-sensitive entries flake.
  The `run-ctest` default bakes it in; the parallelism of the fast run is ctest's own `-j4`,
  never the tests' threads.
- Doxygen check: `./scripts/check_docs.sh` (must print PASS).
- `/tmp/alouette_env.sh` is cleared by reboot. Regenerate it. **Measured failure mode when
  it is missing (2026-10-17):** a `source /tmp/alouette_env.sh 2>/dev/null` swallows the
  failure, PATH keeps the system make 4.3 while the CMake cache's `CMAKE_MAKE_PROGRAM`
  is the view's gmake 4.4.1, and the `alouette_py` LTO link dies with
  `make: internal error: invalid --jobserver-auth string 'fifo:/tmp/GMfifo...'`,
  GCC's `lto-wrapper` invokes plain `make` from PATH, and make 4.3 rejects 4.4's FIFO
  jobserver auth. The env script puts the view's bin first, which makes both makes 4.4.1.
- Free-energy codegen runs at build time (needs `py-sympy`); generated sources land in
  `build/src/generated/`. The interpreter is `ALOUETTE_CODEGEN_PYTHON` (a cache variable;
  defaults to `python3` from PATH, the activated env's view python, with a configure-time
  sympy smoke check; set it explicitly on machines where the default is wrong, 2026-10-18
  audit F12). **Adding a free energy is only adding a JSON** in `free_energies/`:
  `src/CMakeLists.txt` globs the directory (`CONFIGURE_DEPENDS`) and the model registry is
  regenerated from it, so no CMake edit is needed.
- **The codegen output is pinned by sha256**: `tests/reference/codegen_baseline.txt`, checked by
  `scripts/check_codegen_baseline.sh` (ctest `codegen.baseline_identical`). An INTENDED codegen
  change re-records it with `--update` **and says why in the commit**; an unintended one is a
  regression. Adding a model must appear as added lines only. That is the proof a codegen
  change is additive.
- `python3 tools/codegen_free_energy.py <json> --check` validates a declaration and reports what
  it would derive (phases, chi, constant vs VARIABLE mobility) without emitting;
  `scripts/check_codegen_refusals.sh` checks the refusals.
- **After editing any `CMakeLists.txt`, re-run the configure step** (`cmake -S . -B build ...`)
  before building a NEW target: `cmake --build build --target <new-target>` fails with "No rule
  to make target" instead of auto-reconfiguring.
- `compile_commands.json` is at `build/compile_commands.json`; `.clangd` points clangd at it
  for VSCodium.
- Multi-rank ctest entries run through `mpirun -x OMP_NUM_THREADS=1` (np 2,3,4,8); `-np 8` needs
  `--oversubscribe` on this 4-physical-core box. See the M2 gotchas.

## Commits

Commit as **`tbarani <tommaso.barani@cea.fr>`**, the identity this repository's
history uses. The repo-local git config is set to exactly that, so a plain
`git commit` is correct: do NOT pass a `-c user.name`/`-c user.email` override.
This box's GLOBAL git config carries a different address, and agent sessions
that copied it instead stamped the wrong author on a run of commits.

## Licensing

**GPL-3.0-or-later**, enacted (`LICENSE` at the root, `SPDX-License-Identifier` in every
tracked source file) and not merely declared. Two facts pin the choice and the version.

- **FFTW3 is GPLv2+** and is the default heFFTe CPU backend. A linked GPL dependency makes the
  combined work GPL, so GPL is the only family available while FFTW is used.
- **Kokkos is Apache-2.0**, which is GPLv3-compatible but GPLv2-incompatible (the patent
  clause). GPLv2-only cannot exist with Kokkos linked, and the "or later" on FFTW is what lets
  a v2-era library meet an Apache-2.0 one inside a v3 binary. Never declare bare "GPL".

**The four `behaviours/*.mfront` sources are adaptations of the MFrontGenericInterface
(MGIS) test suite's files** (Thomas Helfer, CeCILL-C © CEA-CNRS-INRIA), carried with
their attribution in each file: the DSL/brick forms are the documented public usage, and
CeCILL-C (a weak copyleft) is GPL-3-compatible, so the combined work stays
GPL-3.0-or-later. `Elasticity.mfront` is near-verbatim (the smoke-test-proven form; the
measured conventions were verified against it); `Norton.mfront` and `J2.mfront` are the
same DSL/brick forms with our parameter documentation; `ThermalConductivity.mfront` is
original (the check anchors k(300 K) = 0.4 and k(350 K) = 4.0 are ours).

If the license ever changes to permissive, switch heFFTe to `stock`/`+mkl` and drop FFTW.

## Architecture

- `core → fft → models|homogenization{thermal,mechanics,composite}|materials → time → io → cli`;
  codegen in `tools/codegen_free_energy.py`, free-energy declarations in `free_energies/*.json`.
  `homogenization/thermal` is M4 (the steady scalar cell solver; see "M4 homogenization"
  below); `homogenization/mechanics` is M5 (the tensor cell solver + the `LocalLaw`
  seam); `homogenization/composite` is M6 (the phase-field → property precompute + the
  laminate law, the material-field construction both cell solvers consume; depends on
  `core` + `fft` only, never the solvers); `materials/` is M5's MFront/MGIS adapter,
  the constitutive interface shared by both cell solvers and the frontends, compiled
  only under `ALOUETTE_WITH_MGIS=ON` (absent from the default tree by design, D10).
  The umbrella is the 2026-10-17 move: both modules are one method family, and
  the physics subfolders are kept because a flat form would collide the two
  `GreenOperator` classes and the two public `GreenOperatorKind` enums. The recorded
  decision is the D1 amendment in `docs/DESIGN_M5_ELASTICITY.md`. The tree today is
  `core`, `fft`, `models`, `homogenization` (`thermal` + `mechanics` + `composite`),
  `materials` (ON only), `time`, `io`, `cli`, `python` (M8: a leaf that links the
  whole core, never the reverse, no `pybind11.h` outside `src/python/`, and the
  module never includes `HeffteBackend.h`).
- **3D is the general case; 2D is `Nz = 1`.** One integrator, one codegen and one FFT layer
  serve both. heFFTe models 2D as 3D with one plane, and for `Nz=1` the z-gradient and `kz`
  vanish, so 2D stays bit-identical.
- `Model` carries mixed conserved and non-conserved fields; implementations are generated from
  JSON by sympy. Adding a free energy is adding a JSON. Adding a *kind* of PDE (e.g.
  grand-potential's local-equilibrium solve) is a new class behind the interface. Never touch
  the integrator or the FFT layer.
- **Variable coefficients.** A diagonal spectral operator **cannot** express `∇·(a(u)∇v)`: it
  is `a∇²v + ∇a·∇v`, a product of two derivatives, and in Fourier space a product of
  derivatives is a convolution. No rearrangement escapes this. It is a structural limit, not a
  missing line of code. The framework therefore computes `∇u_a` and `∇²u_a` spectrally once per
  stage and hands them to a model that declares `Model::needs_gradients()`, and the operator
  becomes pointwise with `P_a = 1`. The implicit part comes from the constant reference split of
  Zhu/Chen/Shen/Tikare (PRE 60, 3564): `A = ½(max a + min a)`, `L_a = −Ak²`, correction
  explicit. That is the same reference split derived independently for M3b; see
  `m3.reference_split`. Pinned by `m3.varcoeff` (the operator vs an independently transcribed
  closed form, to roundoff) and `thermal.phase_field`.
- **Time integrators** (`time/`). `StabilizedSemiImplicit` is the default and also the base
  class. It holds the FFT plumbing, dealiasing, source term and the spectral Lyapunov, and its
  step driver is `forward_state → compute_nhat → apply_update → inverse_state` with
  `apply_update` a protected virtual hook. `AdamsBashforthMoulton` (Marlin's scheme) derives
  from it and overrides **only** `apply_update`.
- All field containers are `Kokkos::View` internally. The **interfaces** are backend-free
  (`FftBackend`, `Model`) and tests include no Kokkos headers, but
  `include/alouette/fft/HeffteBackend.h` includes `<heffte.h>` in the header (its member needs
  a complete type), so heFFTe does leak into that one public header.
- **No ghost layers** for spectral operators. Halos appear only if a real-space stencil or a
  neighbor-based composite voxel is added (M6). Scope this; don't assume.

## Code patterns and best practices (enforced)

Every new file in `include/`, `src/` and `tests/` is held to these rules.

1. **RAII for all resources.** No naked `new`/`malloc`/`fftw_malloc` outside a constructor; no
   manual free outside a destructor. heFFTe plans, MPI communicators, file handles and any
   future resource must be owned by an RAII wrapper.
2. **`const` correctness.** Member functions that don't mutate state are `const`. Function
   arguments that aren't modified are `const T&` or `const T*` (or by-value for primitives).
   This is a hard check, not a style preference.
3. **No `using namespace` in headers.** Allowed in `.cxx` (tests, main, internal files) but
   **never** in `include/alouette/...`. Every public symbol is qualified.
4. **Polymorphic bases have a `virtual` destructor.** `Model`, `FftBackend` and any future
   abstract base use `virtual ~Foo() = default;` inline, so no companion `.cxx` is needed.
5. **No C-style casts in new code.** `static_cast` for value conversion; `reinterpret_cast`
   only with a justifying comment and only for the sanctioned `MPI_Comm` ↔ `void*` boundary in
   the FFT/IO interfaces (keeps `mpi.h` out of the public surface). No `const_cast` for
   const-correctness workarounds.
6. **No magic numbers in production paths.** Use named `constexpr` (e.g. `kCurvatureBound`,
   `k2pi`). Inline literals are allowed in `tests/`, but promote them to a named constant when
   reused or when they are a *check* (mass-conservation tolerance, spinodal growth-rate 2%,
   dt-convergence 0.1, …).
7. **Errors via exceptions or explicit `Result<T>`.** No silent fallthrough; no `assert` for
   user-recoverable conditions. `assert` is reserved for "this cannot happen" preconditions and
   is stripped in release builds.
   **Corollary that cost real time:** never guard a programming error with `assert` if you want
   it to fire in the Release build. It will not, and the Release build is what the suite tests.
   The `Field::host(i,j)`-on-a-3D-field hazard survived for exactly that reason; the guard is
   now a `throw` (`field.access_contract` pins it).
8. **MPI-distributed code uses global reductions, not per-rank.** Every inner product, norm
   and Anderson-least-squares weight is an `MPI_Allreduce` over the full grid. Per-rank sums
   are a correctness bug.
9. **Rank-local refusals that precede a collective are coordinated, not thrown locally.**
   A validation that can fail on one rank (a bad voxel in that rank's own slab, a provider's
   per-rank Boolean, a rank-0 filesystem probe) goes through `core::collective_failure`
   (`include/alouette/core/Collective.h`): the failure flags are reduced, the FIRST failing
   rank's message is broadcast, and every rank throws the same exception BEFORE the next
   collective, otherwise the failing rank unwinds while its peers block (measured pre-fix:
   a hang). Post-collective I/O failures are MPI's business, outside this pattern (the
   boundary is documented in the header). Pinned by `runtime.collective_validation`
   (2026-10-18 audit, F07).

### Gold samples (`tests/reference/gold.h`)

A check that only prints PASS/FAIL hides *what* was computed, so a slow drift or a sign error
can sit behind a loose tolerance. The physically significant tests therefore sample one or
more quantities at a defined point and check them against a stored reference, printing both:

```
GOLD spinodal.peak_rate_sigma   computed=1.99900044847  reference=2  rel=5.00e-04 ok
GOLD ac_shrink.r2_slope         computed=-2.03615437241 reference=-2 rel=1.81e-02 ok
GOLD pfhub_bm1.F_at_t5_M5       computed=316.431334113  reference=316.434 rel=8.42e-06 ok
```

`gold::check` is relative, `gold::check_abs` absolute, `gold::check_le` one-sided
(`computed ≤ limit`, for properties like "the Lyapunov must not rise"), `gold::record` prints
without checking. Rules: the reference must be something you can **defend** (an analytic result,
an independently recomputed number, or a published benchmark value), not merely "what the code
printed last time". Where it is the latter, say so in a comment and tie the tolerance to the
discretisation error that justifies it. A gold sample is an *addition* to the test's own
assertion, never a replacement for it.

## File layout convention

- **Every source file opens with a MINIMAL Doxygen header** (policy since 2026-11-09): the
  two SPDX/copyright lines, then `\file`, a one-line `\brief`, `\author Tommaso Barani`, and
  nothing else. The design rationale lives in the `docs/` notes mapped by `docs/README.md`.
  Function-level doc comments inside the file keep their full `\param` docs.
- **Headers are `.h`.** Source files are `.cxx`. **No `.cpp` / `.hpp` anywhere.**
- **Public headers live under `include/alouette/...`** mirroring their subdirectory:
  `include/alouette/core/Field.h`, `include/alouette/fft/HeffteBackend.h`,
  `include/alouette/io/vti.h`, `include/alouette/models/Model.h`. Source files (`.cxx`) stay
  under `src/...`. The `include/` root is exposed via
  `target_include_directories(alouette_core PUBLIC ${CMAKE_SOURCE_DIR}/include)`; never add
  `${CMAKE_SOURCE_DIR}/src` to that list.
- Project-internal includes use the `alouette/...` prefix (`#include "alouette/core/Field.h"`).
  The generated free-energy header is the one exception: it is co-located with its `.cxx` in
  `build/src/generated/`, so it is included without a prefix as `#include "free_energy_<name>.h"`.
- Template implementations that must live in a header go in a **`.tpp`** file (e.g.
  `include/alouette/core/Runtime.tpp`), `#include`-d at the end of the corresponding `.h`.
  `.tpp` is include-only; do not list it in `target_sources` or `add_library`.
- Every `.h` has a **companion `.cxx`**, unless the header is a pure-virtual interface whose
  destructor is `= default` inline (then no companion is needed, because the inline destructor
  provides the vtable anchor). Concrete subclasses do need their own `.cxx`.
- Concrete classes whose members depend on heFFTe types must include `<heffte.h>` in the header
  (not just the `.cxx`), so the member type is complete at every TU that instantiates the
  class. Hence `include/alouette/fft/HeffteBackend.h` includes it.
- **Enforce before any commit:**
  ```bash
  git ls-files '*.cpp' '*.hpp'   # must be empty
  ```

## Documentation (Doxygen)

Every `.h`, `.cxx`, `.py` and `.sh` file opens with a MINIMAL header (policy since
2026-11-09): `\file`, a one-line `\brief`, `\author Tommaso Barani`. The design rationale is
NOT in the file header anymore; it lives in the `docs/` notes (see `docs/README.md`). Above the
Doxygen block, every tracked source file carries two comment lines,
`SPDX-License-Identifier: GPL-3.0-or-later` and `Copyright 2026 Tommaso Barani` (`//`
in C/C++, `#` elsewhere, after any shebang), and the two are deliberately separate: the SPDX
line is machine-read, the Doxygen block is the human record. `Doxyfile` at the repo
root drives the build. Function-level doc comments keep their full `\param` documentation.
That is where the human-readable detail now lives.

```bash
doxygen Doxyfile                          # writes build/doxygen/html/ (gitignored)
doxygen Doxyfile 2>&1 | grep -i warning   # the intent is ZERO
```

`WARN_NO_PARAMDOC=YES` is set, so a missing `\param` on a documented function is a warning.
Documenting a function means documenting all of it.

Traps that are easy to hit. Each of these produced warnings until fixed.

- **Comments only.** Never touch code while documenting; the suite must pass unchanged.
- **`tests/reference/codegen_reference.h` is AUTO-GENERATED** by
  `tools/gen_derivative_reference.py`, and editing it by hand is silently undone. Fix the
  generator and re-run it. The generator is not wired into the build, so the checked-in header
  can go stale (measured 2026-10, code audit §2.11): the header lists 8 models while
  `free_energies/` has 16, and the generator fails on all seven grand-potential declarations (it
  predates the M3 schema), so the sympy cross-check currently covers none of the
  grand-potential models.
- **Literal text needs `\verbatim`.** A formula continuation line starting with `+` or `-` is
  read as a Markdown list item, and `<json>` / `field_name_<i>` as HTML tags. Wrap formulas in
  `\verbatim` and put code-ish tokens in backticks.
- Doxygen has no shell parser, so `scripts/*.sh` keep the same header for human readers but are
  excluded from `INPUT`.

`docs/README.md` is the map: which document is authoritative for what, and which audits are
open versus closed.

## FFT gotchas (these actually bite)

- **Two transform kinds** (`docs/DESIGN_R2C.md`): r2c (`make_heffte_backend_r2c`, **the
  default** since 2026-11-09, the Hermitian half spectrum `(Nx/2+1, Ny, Nz)` along the fast
  x axis, `FftKind::R2C`) and c2c (`make_heffte_backend_c2c`, the full complex spectrum,
  `FftKind::C2C`). The r2c path keeps the structural
  invariant that **x is never split** (the backend throws otherwise), so `outbox_low ==
  inbox_low` on every rank and `SpectralGrid`'s offsets stay valid for spectral indexing.
  Spectral L2 sums (Lyapunov, the cell monitors) weight each mode 1 at `kx=0` and at
  `kx=Nx/2` (even `Nx`) and 2 elsewhere when `half_axis()==0`; **never double the Nyquist
  column** (pinned by `fft.r2c_nyquist_control`'s negative control). The r2c rank ceiling is
  `np <= min(Ny·Nz, (Nx/2+1)·Nz, (Nx/2+1)·Ny)` (2D: `min(Ny, Nx/2+1)`), pinned by
  `fft.r2c_ceiling_2d_np4/_np40`. Select the kind via the solver/cell trailing `FftKind`
  argument, CLI `--fft c2c|r2c` (default r2c), or Python `fft="c2c"|"r2c"` (default r2c).
- **heFFTe 2.4.1 r2c forward CLOBBERS its real input on line grids.** When no reshape
  stage intervenes (np=1, `Ny==Nz==1`), the FFTW r2c executor writes the caller's array
  (measured 2048/2048 elements on a 2048x1x1 plan; 0 on 64x64). The backends stage the
  input internally so `FftBackend::forward`'s read-only-input contract holds; pinned by
  `fft.r2c_input_preserved`. Never hand a live field to a raw heFFTe r2c `forward`.
- Forward is **unnormalised**; the inverse applies heFFTe `scale::full` = global
  `1/(Nx·Ny·Nz)`. Both conventions are pinned by `fft.roundtrip` (round trip **and** Parseval <
  1e-13) and `fft.spectral_derivative` (analytic periodic function).
- **`Field<T>::host(i,j,k)` indexes the field's own (local-slab) storage, not the global grid.**
  A distributed field's extent is its pencil, so `host` is a local index; the backend owns the
  slab layout and `data()` is what the FFT calls consume.
- **`host(i,j)` is the 2D form and THROWS on a field with `Nz > 1`.** It would otherwise
  silently address the `k = 0` plane, which is a wrong answer and not a crash. Use
  `host(i,j,k)` for anything 3D. Pinned by `field.access_contract`.
- **`Field` currently owns explicit host storage, even in a CUDA-capable build.**
  It uses a flat HostSpace View with x-fastest indexing, not an execution-space-dependent
  layout. Host complex Fields own actual `std::complex<double>` objects. There is no
  device residency or mirror yet: the next storage milestone requires explicit residency,
  guarded access and coherence, not a global allocation flip. `host()` retains its
  non-host-storage refusal contract. See `docs/DESIGN_M7_GPU.md`.

## M2 MPI / pencil gotchas (measured; each one cost real time)

- **Do not construct the transform with the full global box on every rank.** That is a
  *replicated* transform: numerically correct at any np, but every rank holds the whole grid
  and nothing scales. M1 passed with it, which is why it went unnoticed.
- **Use `heffte::split_world(world, {1, np, 1})` directly** for 2D (split y) and `{1, 1, np}`
  for 3D (split z). The tempting `make_pencils(world, make_procgrid(np), 0, source, order)` is
  a **no-op**: `is_pencils()` is already true for a split source, so it short-circuits to a
  plain reorder and its `make_procgrid` argument is inert.
- **The rank ceiling is heFFTe's RESHAPE, not the empty pencil.** Before each of the three 1-D
  transforms heFFTe reshapes so that every rank holds whole lines along the current axis, so
  `np <= min(Ny*Nz, Nx*Nz, Nx*Ny)`. For **3D** that is far weaker than the old `np <= Nz`
  guard: the backend keeps the historical single-axis z-split while it fits and otherwise splits
  y **and** z (`choose_proc_grid`), which took a `64x64x4` grid from 4 ranks to 256. For **2D it
  collapses to `min(Nx, Ny)`**, because a single plane offers only `Ny` lines and no layout can
  beat it (measured: `64x2` over 4 ranks fails for `{1,4,1}`, `{4,1,1}` and `{2,2,1}`). The empty
  pencil is a **separate, still-real** hazard: heFFTe's `compute_transform` **segfaults on a
  pencil with 0 cells** (measured: np=4 with Ny=2 gives ranks 2 and 3 `local=(64,0,1)` and the
  transform crashes inside `libheffte`), which is why the decomposition must never create one.
  Our side can *represent* an idle rank, but representing one is not transforming one. Full
  write-up in `docs/HEFFTE_LIMITATION.md` (reproduction, measured bounds, residual gaps); pinned
  by `m2.rank_ceiling_refused` and `m2.multiaxis_np1` / `m2.multiaxis_np8`.
- **Thread the GLOBAL index offset through every spectral quantity.** A rank holding local `j`
  owns global mode `oy0 + j`, so `ksq`, `L(k)`, the source's `x`/`y`/`z` and the 2/3-rule
  dealiasing must all use `grid.ox0 + i` / `grid.oy0 + j` / `grid.oz0 + k`. A local-index-only
  `ksq` silently collapses everything to `k = 0` at `np = Ny`. This is the single most dangerous
  M2 bug class and it produces plausible-looking output.
- **The integrator works on a COPY of the grid**, so the `SpectralGrid` you pass in is never
  updated. Ask the solver where your slab is: `solver.grid()`, `solver.local_x0()`,
  `solver.local_y0()`, `solver.local_z0()`. Filling an IC from your own `grid.oy0` (always 0)
  gives every rank the same rows: a wrong IC that still looks self-consistent.
- **Anything with collectives must be called on ALL ranks.** `lyapunov()` reduces across the
  communicator; calling it from a single rank (e.g. inside `if (rank == 0)`) deadlocks. Idle
  ranks must take part too, with a zero-length contribution.
- **Set `OMP_NUM_THREADS=1` for multi-rank runs.** Kokkos' OpenMP backend otherwise runs `nproc`
  threads in *every* rank, so `-np 4` puts 32 threads on 8 cores and the run thrashes instead
  of scaling. The ctest entries pass `-x OMP_NUM_THREADS=1`.
- **The current host has 32 physical cores (64 logical, 2×16 Xeon Gold 6226R) and
  251 GB RAM**; older notes in this file that say "4 physical cores" describe the
  machine the early scaling numbers were measured on. With 64 logical CPUs,
  `mpirun -np 8` no longer needs `--oversubscribe` here, but an "8-core scaling"
  claim is still hyperthread contention if it lands on siblings.

## Numerics gotchas

- **Default integrator: stabilized semi-implicit** (not plain IMEX-1, not convex splitting):
  `φ̂ⁿ⁺¹ = [(1+S·dt)φ̂ⁿ + dt·N̂ⁿ] / [1 + dt·(S − L̂)]`, `L̂≤0`. S damps the **nonlinear** term,
  not the linear one (`G−1 = −dtλ/(1+dt(S+λ))` weakens as S grows); see
  `docs/DEVELOPMENT_PLAN.md` §5. Empirically minimum viable S is **0.10 for grain-growth AC**.
  **CH needs no S at all.** The old "4.0 for CH" was the central-difference Lyapunov's
  wrap-around seam, not physics (see the Lyapunov bullet below).
- **`AdamsBashforthMoulton` is Marlin's scheme** (available, not the default). The stiff linear
  term is implicit (`/(1 − h·L̂)`) and the nonlinear term gets the standard AB/AM multistep
  weights. It is **first order regardless of `predictor_order`**, because the backward-Euler
  linear term caps the order (measured: AB1/AB2/AB3 dt-halving ratios all ≈ 2.0). That is why
  Marlin runs these cases with `substeps = 2000`. Keep the stabilized scheme as the default: it
  is self-starting, and ABM needs history and DISCARDS it whenever `dt` (or the substep count)
  changes, re-ramping from AB1 with new-spacing samples (a request of order k now selects ABk;
  both the selection and the discard are the 2026-10-18 audit fixes; the old code kept
  mixed-spacing history and ran one row too high). **Do not
  call the stabilized scheme "unconditionally stable".** §5 of the plan measures that S
  *weakens* the linear damping and damps only the nonlinear term, so S is a heuristic, not a
  stability switch.
- **Time stepping is a choice, not physics.** `set_dt` changes dt between steps, and
  `set_substeps(n)` makes each `step()` take `n` inner updates of `dt/n` while advancing the
  clock by `dt` (Marlin's `spectral_solve_substeps`). Both default to off/1. They exist so the
  benchmark runners can mirror another code's schedule; a fixed effective dt and a substepped
  adaptive schedule agree to the discretisation level (measured 7e-4 on PFHub BM1a).
- Cahn–Hilliard: `L(k)=−Mκk⁴`. Allen–Cahn (grain growth): `Lᵢ(k)=−Mᵢκᵢk²`.
- **2/3-rule dealiasing is mandatory** on nonlinear terms (cubic aliases otherwise).
- **The Lyapunov functional is evaluated SPECTRALLY and is exact.** `Model` declares only the
  local thermodynamics (`bulk_density` = the generated f(u), and `gradient_coeff` = κ_a);
  `StabilizedSemiImplicit::lyapunov()` assembles
  `F = ∫f(u)dV + Σ_a (κ_a/2)∫|∇u_a|²dV` with `∫|∇u|²dV = (dV/N)·Σ_k k²|û_k|²` (Parseval, for
  the backend's unnormalised forward transform). Verified exact, ratio 1.00000, on single
  periodic modes. The old generated `lyapunov` used a *periodic central difference*, which is
  O(dx²) and carried a wrap-around seam; that is gone, and with it the global gather
  (`lyapunov()` is now one packed `MPI_Allreduce` of the bulk and gradient scalars, no
  O(N) copy; the local sums remain serial so the last bits do not depend on the thread
  count). Consequence to remember: an exact
  periodic gradient sees a seam for a non-periodic IC. PFHub BM1's IC is not periodic on
  [0,200]² (cos(0.105x) completes 3.34 periods), so its F0 is seam-dominated; the seam vanishes
  after one step, so F(t) is unaffected.
- **The energy-decay check is per-model**: CH/AC in a closed system → Helmholtz F decreases.
  **Grand-potential: Ω is NOT monotone.** Check on the declared Lyapunov/Helmholtz functional,
  never on Ω. With the exact functional, `test_lyapunov_negative_control` shows **CH is monotone
  even at S=0** (to dt=1.0); the old "min viable S = 4.0" for CH was the FD seam, not physics.
  Teeth now come from Allen–Cahn (S=0 increases; S ≥ 0.10 monotone).
- Mechanics uses a **finite-difference Green operator** (Willot HEX1), not the classical
  Moulinec–Suquet one (rings at sharp interfaces, fails at high contrast). Acceleration is
  **Anderson on `div τ`** with **global** `MPI_Allreduce` inner products (not per-rank).
- MGIS: integration points *are* voxels; borrow our buffers via
  `BehaviourDataView`/`StateView`, don't copy gradients or forces.

## I/O: ParaView and checkpoints

ParaView is a first-class deliverable: hand-written `.vti`, parallel `.pvti` and `.pvd`, with no
VTK dependency. Microstructure input reads Mérope-style VTK legacy and
grayscale PNG images
(`io/voxel.h`, `io/png.h`; `docs/DESIGN_VOXEL_INPUT.md` is the authority,
both formats are specified byte-by-byte, and the fixtures are validated
against the real VTK reader and against PIL respectively). Checkpoints use
HDF5; the per-rank
snapshot path still writes files, so at thousands of ranks it would bottleneck. I/O sits behind
an interface so an aggregated snapshot path (HDF5/ADIOS2) can be added.

### Snapshot API: use this, don't hand-roll file names

`io/Output.h` is the user-facing post-processing API. Describe what to save; the writer handles
the layout:

```cpp
alouette::OutputSeries out(out_dir, "spinodal",          // directory, label
                           alouette::output_grid(solver.grid()),
                           alouette::Runtime::mpi_comm());
out.add("phi", solver.field(0)).add("psi", solver.field(1));
out.add_derived("mu", model, us);   // computed per frame; see below
for (...) { solver.step(); out.write(solver.time()); }
```

**Derived fields go in the same frames** with `add_derived`. Some of the most useful things to
look at are not fields. A grand-potential model evolves the composition and *recovers* `mu`
from it, so `add()` cannot take `mu` at all. Before `add_derived` it was absent from every
frame, and the one quantity such a run most needs to see was invisible in ParaView.

```cpp
out.add_derived("mu", model, us);          // by Model::derived_field name
out.add_derived("tau", [&](Field<double>& f) { ...; return true; });  // or any computation
```

The series **owns the buffer and refills it inside `write()`**, and that is the point. The
obvious alternative, register a caller-owned buffer, writes a **stale array** the moment anyone
forgets to refill it, and a stale array is indistinguishable from a physical one in ParaView.
`io.derived_field` pins this by checking frame 1's `mu` against frame 1's state.

Contract: an ordinary field must be registered first (that is what fixes the frame shape), a
name the model does not answer to is refused up front rather than writing an empty array for
the whole run, and the model and fields are borrowed, so they must outlive the series.

It creates the directory, names frames from the label (`spinodal_000000.vti`, zero-padded so
lexicographic order is chronological), writes several labelled arrays into ONE frame, keeps one
`.pvd` collector, and picks `.vti` (np=1) vs a `.pvti` mosaic + per-rank pieces (np>1) by
itself. `out.frame_path(f)` / `out.collector_path()` give the paths so tests can assert on them.

Rules that come with it:

- Fields must be the solver's own (local-slab) fields, and all the same size.
- The lower-level `write_vti_*` / `write_pvti_*` functions remain for the cases that genuinely
  need them; new code should go through `OutputSeries`.

### Visualization quick start

```bash
# Writes out_spinodal/spinodal_f0.pvd + 40 .vti frames (t=0..100):
./build/tests/spinodal_demo [out_dir] [steps] [snapshot_every]

# Independent check with the REAL VTK reader (use this, don't trust the writer):
./scripts/verify_vti.sh out_spinodal

# Then open in ParaView:
paraview out_spinodal/spinodal_f0.pvd
```

Run the demo *outside* the spack env (or from the project root) so output lands in
`./out_spinodal`; under ctest it lands in `build/tests/`. The CLI (built at
`build/src/alouette`) does the same with
`./build/src/alouette phase_field_run --model free_energies/spinodal_ch.json --steps 2000 --dt 0.05
--snapshot-every 50 --out out`. The hand-written fission-gas model has its own command
(stage 5, `src/cli/fission_gas_run.cxx`):
`./build/src/alouette fission_gas_run --params <json> --steps N --dt dt --out out`
(check `fission_gas.cli`).

A grand-potential run also writes `mu` into the same frames, so the recovered chemical
potential is visible in ParaView rather than only in the terminal:

```bash
./build/src/alouette phase_field_run --model free_energies/gp_fixture.json \
    --steps 200 --dt 0.05 --snapshot-every 20 --out out_gp
./scripts/verify_vti.sh out_gp     # requires u0, u1 AND mu to come back
paraview out_gp/gp_fixture.pvd
```

**`.vti` uses `format="ascii"`. MEASURED, not a precaution.** Every appended form was
implemented and tested against the real reader (VTK 9.2) and all failed, including
`vtkXMLImageDataWriter`'s **own** uncompressed appended output, which VTK's own reader cannot
read back. ASCII is the only form this reader accepts. The payload is **streamed and wrapped at
12 values per line** (an earlier revision built the whole file in an `ostringstream` as one
unbounded line: ~300 MB of text for 256³). Full evidence in `include/alouette/io/vti.h`.

- **Verify VTK output with the real reader** (`scripts/verify_vti.sh`), never with a
  marker/regex check. It picks the reader by extension (`.pvti` needs `vtkXMLPImageDataReader`,
  *not* the single-piece reader) and additionally checks the mosaic's `<Piece Extent>` list for
  coverage and for the shared layer. Two writer bugs shipped past marker-only tests: a malformed
  `.vti` appended block, and a `.pvti` whose pieces did not overlap.
- **The script is itself tested** (`scripts/verify_vti_selftest.sh` → `io.verify_vti_script`). It
  must accept a valid `.vti` *and* a valid `.pvti`, and must **reject** a corrupted mosaic. This
  exists because the script was silently broken for parallel output for a long time while three
  files named it as the independent check. A verifier that cries wolf gets ignored, and then a
  real regression looks like the usual noise.
- **`.pvti` pieces must SHARE one point layer.** VTK's `vtkXMLPImageDataReader` rejects a
  disjoint partition and requires adjacent pieces to overlap by one layer, so a piece for rows
  `[y0, y1]` must also carry row `y1 + 1`: a one-row halo exchange. `write_pvti_mosaic` does
  this; the recorded `Source` must be a bare filename (VTK resolves it relative to the `.pvti`).
  Note the consequence: the piece files **overlap**, so anything that concatenates them
  double-counts the shared row.
- **The writer supports a two-axis decomposition.** It does two sequential face exchanges:
  z first, then y; the y exchange carries the z halo, so the corner element arrives with the
  second. Neighbours come from the gathered box list, not `rank ± 1`; a non-Cartesian box
  list is refused rather than written with a hole. VTK requires the shared layer on every
  split axis, so the pieces overlap in both y and z; concatenating them double-counts the
  shared planes. Pinned by `m2.pvti_multiaxis_np8` (32x32x4, np=8, real VTK reader).
- **`.vti` records the geometry at full precision** (`setprecision(17)`, like the payload). It
  used to use the default 6 digits, which put ~3e-7 relative error into `Spacing` while the field
  values stayed exact: invisible until something reconstructed coordinates.

### Checkpoint / restart (`io/Checkpoint.h`)

A single **HDF5** file written with **parallel HDF5** (`H5Pset_fapl_mpio`): root attributes for
the metadata (`nx/ny/nz`, `lx/ly/lz`, `time`, `model`, `n_fields`, `field_name_<i>`), then one
dataset per field named `u0`, `u1`, … with the GLOBAL shape `(nz, ny, nx)` in C order (last
axis contiguous = the field's own storage order, so no transpose; in h5py a plane is `d[k]` with
shape `(ny, nx)`). Each rank selects its own hyperslab, which is what makes a checkpoint
**written on one rank count readable on another**.

- API: `solver.save_checkpoint(path)` / `solver.load_checkpoint(path)` (collective: every rank
  must call). CLI: `--restart <f>`, `--checkpoint <f>`, `--checkpoint-every N`.
- Validation on read runs BEFORE any mutation: attribute dataspace and type checked before
  every `H5Aread`, `n_fields` bounded, each dataset's rank/dims verified independently of
  the root attributes, non-finite lengths/times and non-positive extents refused, and the
  **model name** checked before any dataset is read; datasets stage into reader-owned
  buffers and commit in one copy, so a rejected restart leaves the solver byte-identical
  (the 2026-10-18 audit hardening; the ASAN pass closed the memory-safety side, see the
  F08 resolution entry).
- The ABM extrapolation history is deliberately **not** stored (see the override in
  `AdamsBashforthMoulton`); the default single-step scheme restarts bit-for-bit.
- `tests/test_checkpoint.cxx` shells out to mpirun: np=1/np=4 restarts are FULL-FIELD byte
  equal (memcmp, not just signatures), a file written on 4 ranks reads back on 1, a
  mismatched grid and a wrong-model file are refused with zero bytes changed, and five
  crafted malformed-file workers (multi-element and wrong-type attributes, +inf length,
  NaN time, missing dataset) pin the transactional refusals.
- Inspect with `h5dump -H <file>` (the spack env has it).

### Coupled thermal / phase-field (`models/ThermalPhaseField`)

`models/ThermalPhaseField` is the first **hand-written** model (AGENTS.md's own rule: adding a
free energy is a JSON, adding a *kind* of PDE is a class behind the interface). It solves

```
d_t phi = L_phi [ kappa lap phi - df/dphi|_T ]
d_t H   = div( alpha(phi) grad T ),      T = (H + S_L h(phi)) / c_p
alpha(phi) = h(phi) alpha_a + [1-h(phi)] alpha_b     h = phi^2(3-2phi)
```

(The sign of the latent term is load-bearing: it was INVERTED until
`docs/DESIGN_THERMAL_LATENT_SIGN.md`, and the bullet below derives the correct one.)

Seven things about it are load-bearing, and each cost time.

- **The enthalpy form is not optional.** The textbook `d_t T = alpha lap T + S_L d_t phi` needs
  *two* diagonal symbols on one field (one on `T`, a Laplacian on `phi`) and the interface offers
  one. Beckermann's derivation of that form states its assumption, *"equal thermal
  conductivities"*, which is exactly the case a phase-dependent `alpha` leaves behind. Evolving
  `H` makes `T` pointwise and the equation expressible.
- **The latent part of `H` is `h(φ)`, NOT `φ`, and its sign is MINUS.** Derive it and it is
  forced: the entropy is `s = −∂f/∂T ∝ h(φ)`, so `e = f − T∂f/∂T` carries `−S_L·h(φ)`, i.e. the
  solid has the LOWER energy and freezing RELEASES latent heat. The conserved variable the heat
  equation evolves has to be that energy, so `H = c_p·T − S_L·h(φ)` and
  `T = (H + S_L·h(φ))/c_p`. Both halves of that were wrong at different times: the linear `φ`
  form releases latent heat wherever `∂_tφ ≠ 0` (including far from equilibrium, the pathology
  `h` was chosen to avoid, since `h'(0) = h'(1) = 0`), and the `+S_L·h(φ)` sign inverts the
  feedback (freezing cools, which drives more freezing). That sign cost a documented "mobility
  ceiling" and four closed investigation routes; see `docs/DESIGN_THERMAL_LATENT_SIGN.md`.
  Consequence to remember: `∇²T` is then
  `(∇²H + S_L[h''|∇φ|² + h'∇²φ])/c_p`, **not** a constant multiple of `∇²H + S_L∇²φ`. It is
  still pointwise, so the extension covers it.
- **The free energy needs the heat-capacity term.** Without `−c_p(T−T_m)²/(2T_m)` the implied
  internal energy is *independent of T*, so the free energy and the heat equation are not from
  one potential. With it, `∂e/∂T = c_p·T/T_m > 0`.
- **The implicit part is `A·lap H`, not `A·lap T`.** A diagonal symbol can only act on the
  field's *own* transform, and the field is `H`. So the model's density is `div(α∇T) − A·lap H`.
  Writing `A·lap T` looks right and is wrong whenever `S_L ≠ 0`. With `S_L = 0` the two coincide,
  so a latent-heat-free test cannot catch it. As of the 2026-10-18 audit fix the `div(α∇T)`
  half is computed in FLUX-DIVERGENCE form (`J = α∇T`, spectral divergence, discretely
  conservative: a divergence's k = 0 is zero for ANY aliasing) through the optional
  `Model::has_flux`/`flux_density` hook; the `−A·lap H` reference half is unchanged. Design,
  demonstration and outcome: `docs/DESIGN_THERMAL_FLUX_TRANSPORT.md`.
- **`A = ½(α_α+α_β)/c_p`, and the diffusion part is UNCONDITIONALLY stable.** The mode
  amplification is `ρ = (1 − dt·k²(α/c_p − A))/(1 + dt·k²A)`, so `|ρ| ≤ 1` for every `dt`
  exactly when `A ≥ α_max/(2c_p)`; the midpoint maximises the margin. **The reference split is
  not the dt bottleneck.**
- **What the dt limit actually is.** Not the conductivity contrast: the explicit couplings are
  `∇α·∇T` (a mild CFL) and the two-way `φ↔T` loop. `thermal.phase_field` CASE 5 measures the
  scheme's TRAJECTORY against `expm(J·T)`, the exact 2×2 exponential of the linearised
  operator, same final time, and the ratio stays just BELOW 1, falling slowly from **0.999858
  at `dt=1e-3` to 0.994113 at `dt=6.4e-2`** (the departure grows to ~5.9e-3, the backward-Euler
  gap against the continuum; the check is two-sided, no dt may anti-damp above 1, and the
  departure is bounded at 1e-2, since the 2026-10-18 council review found the old one-sided
  form vacuous). The pre-latent-sign-fix scan was the opposite, 1.000124 rising to 1.004777,
  and is history. The operator is exonerated: the per-step trajectory matches `R` to 5e-9 at step
  1 and holds to `n=25`, and `R` matches `expm(J·dt)` to 0.012% at `dt=1e-3`.
  **The claim is scoped to the SCAN STATE** (`W=0`, `T_0=T_m`, `φ_0=½`, α matched, `k=1`): there
  the explicit `φ↔T` coupling contributes ≤ 0.6 % amplitude error per `T_f` (measured worst
  5.887e-3 at `dt=6.4e-2`), not model-wide (a
  Stefan interface has a larger driving force and different local eigenvalues). The ratios are
  `T_f`-specific: the near-neutral mode relaxes over ~41, still transient at `T_f = 0.4`, so
  quote the `T_f` with the number.
  **The scan was wrong three times before it was right**, and each error is worth not repeating:
  it called the base state unstable by testing `max|λ| > 1` (the criterion is `Re(λ) > 0`); it
  compared a **per-step rate** against a **total** (`measured^N` equals `|R^N v0|` to 1e-9, so
  the scheme *is* `R`); and its `A11` dropped the **leading minus** in `n_φ = −L_φ[...]`, giving
  `−0.38` where it is `+0.34`. The continuum eigenvalues are `−0.0245` and `−1.6355`, stable
  but marginally, so that sign error very nearly flipped the verdict. Compare *like
  functionals*; check the leading sign of every derivative you write down. The linearisation is
  checked (`Re λ_max`, `trace(J)`, `det(J)` and the `trace = Σλ` / `det = Πλ` invariants), because
  a sign error in `A11` is a stability flip, not a drift, and it cost three review rounds.
- **The order parameter relaxes at fixed TEMPERATURE**: `df/dφ|_T`, not `df/dφ|_H`.
  Differentiating the free energy as a function of the *evolved* fields `(φ, H)` gives the
  fixed-enthalpy derivative, which differs by exactly `−S_L ∂f/∂T`. That is the *adiabatic*
  relaxation, `O(L²/c_p)`, measured at **0.56** on the test's parameters. It runs, it conserves,
  and it has the wrong interface kinetics.

`h(φ) = φ²(3−2φ)` is the two-phase member of **Moelans**' interpolation family, whose defining
property is a zero slope at the equilibrium values (`h'(0) = h'(1) = 0`). That is what lets a
*property* be interpolated without shifting the free-energy minima. Her group's own thermal work
uses exactly this for a phase-dependent conductivity with a 10× contrast between phases.

`T` and `alpha` are **derived fields**, so they go straight into ParaView with
`OutputSeries::add_derived`, no extra machinery.

**`lyapunov()` is NOT this system's Lyapunov.** The temperature equation is a diffusion, not a
gradient flow of the free energy, so no single functional decreases. Check on the enthalpy
(conserved to roundoff) and on the reported temperature. With the `c_p` term in place, a
*fixed-enthalpy* relaxation would make a genuine Lyapunov test constructible, which is a reason
to revisit the fixed-T choice later, not now.

**Known omissions, stated rather than hidden:**

- **The barrier energy is not in the enthalpy.** `e` carries `W·g(φ)` as well as `−S_L·h(φ)`, and
  `H = c_p·T − S_L·h(φ)` keeps only the latent part (with the correct sign). Dropping the
  barrier's contribution is conventional, but it *is* a dropped term, and it shows up as a
  `W·g'(φ)∂_tφ` source the heat equation does not have.
- **The coupling constants are not yet Stefan-number nondimensionalised.** `S_L` appears as
  `L/c_p` in the heat equation and divided by `T_m` in the free energy. The next step is to
  write the model in the standard `St` / Karma–Rappel `λ` form, which makes the tie explicit
  rather than conventional.
- **`h(φ)` gives the ARITHMETIC (parallel) mean conductivity**, so at high contrast a diffuse
  interface's effective conductance is orientation-dependent. An interface normal to `∇T`
  behaves closer to the harmonic mean. This is a known property of diffuse-interface heat
  transport, not a bug, but it will show up against a sharp-interface Stefan profile.
- **Thin-interface analysis: DONE. The 1D Stefan case: MACHINERY VALIDATED; the physical
  closing is open for a NEW, measured reason.** The thin-interface analysis is audit 5.9 (the
  Karma–Rappel cancellation needs `L_phi* = α T_m/(a2 S_L dT ε²) ~ 79.8`). The case
  (`tests/test_stefan.cxx`, ctest `stefan.validation`) ships at `L_phi = 3` and closes as a
  machinery validation: D5's conservation audit at 3.95e-5, the integrated latent bookkeeping
  exact, the physical comparisons (D1/D3/D4 and the D5 window integral) RECORDED. The old
  blocker was the latent sign (bullet below), NOT kinetics: with it fixed, `L_phi = 100` runs,
  kinetics at the pre-registered ≤1% of `dT`, the front tracking the similarity velocity at
  first (0.213 vs 0.213), but the interface band then thickens (11 → 45 cells) and the front
  stalls at `t ≈ 5.5`. That stall is the case's precise new open item. Disposition:
  `docs/M3_CONFORMANCE_AUDIT.md` 5.7; derivation: `docs/DESIGN_THERMAL_LATENT_SIGN.md`.
- **The "mobility ceiling" was a SIGN ERROR, now fixed.** The committed model was stable at
  `L_phi = 3` and NaN at `>= 10`, documented as a MODEL property with four investigation routes
  closed. It was not: the enthalpy carried `+S_L·h(φ)` instead of `−S_L·h(φ)`, which made
  freezing cool the system and closed a positive feedback. In the corrected interface 2x2 the
  `βh'²` term (`β = S_L²/(T_m c_p)`) is DAMPING, the trace is negative for every `k` and every
  `L_phi` once `βh'² > |W g''|`, and the determinant is UNCHANGED (the `β`-cancellation survives
  the flip). Measured with `tests/test_stefan_probe.cxx`: `L_phi = 3, 10, 30, 100` all stable to
  `t = 12` (pre-fix: NaN at 8.0/5.4/5.4). Checked by ctest `latent_stability`; the route-by-route
  post-mortem is in `docs/DESIGN_THERMAL_LATENT_SIGN.md`.
- **`∂e/∂T = c_p·T/T_m` is linear in `T`, not constant.** That is the artifact of the quadratic
  `f_c = −c_p(T−T_m)²/(2T_m)`: it is `c_p` to first order near `T_m`, which is all a quadratic
  potential can give. The exact constant-`c_p` entropy is `s ∝ ln T`, and every Caginalp-family
  model with a quadratic potential has this. It bounds the `T`-range over which "one potential"
  is more than a local statement. (It was ALSO blamed for the mobility ceiling; that diagnosis
  was wrong, the ceiling was the latent sign. See `docs/DESIGN_THERMAL_LATENT_SIGN.md` §7.)

## Python interface (M8)

`import alouette` from the **spack-env Python** (3.14.5; the system Python 3.12 is
unsupported: it has no numpy). pybind11 3.0.4 + numpy 2.5.1 come from the env view;
there is no pip packaging and no Python-defined models (free energies stay JSON +
rebuild: that boundary is deliberate). The module target is `alouette_py` with
`OUTPUT_NAME alouette` (the target name avoids the CLI executable); import it with
`PYTHONPATH=$PWD/build/python`.

```python
import alouette, numpy as np
alouette.init()                                   # MPI, then Kokkos
model  = alouette.Model("spinodal_ch")            # generated registry (or ThermalPhaseField(**params))
grid   = alouette.Grid(nx=64, ny=64, lx=2*np.pi, ly=2*np.pi)
solver = alouette.Solver(grid, model, dt=0.05)    # scheme="stabilized" (default) | "abm"
solver.set_field(0, np.full((1, 64, 64), 0.3))    # GLOBAL (Nz, Ny, Nx); same array on every rank
view   = solver.field(0)                          # LIVE zero-copy (Nz, Ny, Nx) slab view
for _ in range(10): solver.step()
out = alouette.OutputSeries("out_py", "run", solver)
out.add("phi", 0).add_derived("mu", model)        # model-derived arrays, refreshed per frame
out.write(solver.time())
alouette.finalize()                               # STRICT: refuses while objects are live
```

Rules that cost time when missed:

- **SPMD, exactly like the C++ tests.** `mpirun -x OMP_NUM_THREADS=1 -np 4 python script.py`
  runs one interpreter per rank. `step`, `lyapunov`, `gather`, `write`, `save_checkpoint`
  are COLLECTIVE. Every rank calls them; branch only around the USE of results
  (`if alouette.rank() == 0: print(...)`).
- **One array convention, `(Nz, Ny, Nx)`.** `field()` views, `set_field` inputs, `gather`
  results and checkpoint datasets all use it (C order). `gather` returns the global array
  on rank 0 and `None` elsewhere; the same global array goes into `set_field` on every rank.
  For a scalable IC, `set_field_local(a, slab)` takes only this rank's `field(a)`-shaped
  `(lnz, lny, lnx)` slab. Its index/shape validation and `gather`'s index/root-allocation
  preflight are coordinated collectives: a rank-local error refuses on every rank instead
  of stranding peers. `gather` still needs root's global-memory allocation.
- **Workload preflight.** `solver.workload_report()` (C++ and Python) and
  `phase_field_run --report`/`--report-only` print the source-derived solver-owned buffer
  bytes and per-step transform counts. It is not a dry run: the solver has already
  allocated those buffers. It excludes heFFTe workspace, MPI buffers, allocator overhead,
  output/checkpoint staging and model-owned storage; see
  `docs/DESIGN_WORKLOAD_REPORT.md`.
- **`finalize()` is strict** (refuses while any Solver/OutputSeries/view is alive; drop
  them first). The atexit hook finalises only when nothing is live and warns otherwise.
  `init -> finalize -> init` after an OWNED teardown REFUSES with a clear exception
  (Kokkos 4.7 cannot re-initialise); when mpi4py owns MPI, `init()` no-ops and `finalize()`
  tears down nothing foreign. After any teardown the whole guarded surface refuses too
  (`Runtime::usable()` backs the guard; the message covers "never initialised" and
  "finalised" distinctly, the F11 fix).
- **The checks**: `m8.binding_contract` (refusals, zero-copy proof, keep-alive),
  `m8.serial_equivalence` (HEX-identical against a C++ anchor, the binding adds no
  arithmetic, so anything looser would hide a transfer bug), `m8.cli_reproduction`,
  `m8.rank_invariance_{1,2,4}` (fields bit-exact across np; `lyapunov` to 1e-12, the
  `MPI_Allreduce` summation order changes with np, the one documented non-bit comparison),
  `m8.io_from_python_{1,4}` (real VTK reader), `m8.checkpoint_from_python` (np=4 write,
  np=1 read), `m8.embedding_contract` (the eight exit paths (a)-(h), in subprocesses, the
  F11 lifecycle refusals included).
- **Never hand Python a raw `data()` pointer**: `host_data()` is the guarded accessor
  (device-pointer refusal on a future device build) and the M7 tripwire.
- Measured history, worth not repeating: the binding's first revision shipped three
  transfer bugs, all caught by checks before release, a wrong `keep_alive` index on the
  Solver constructor (it kept the grid, not the model), a `set_field` axis convention
  inconsistent with `field()`/`gather()`, and a pybind11 numpy view built without a base
  object (a silent COPY, so callable-derived frames carried zeros). Each fix has a
  comment at its site.

## M4 homogenization (`thermal/`, `core/Anderson`)

The steady scalar cell problem, `div(λ(x)(∇θ + E)) = 0` on a periodic voxel grid,
effective `λ*_{ij} = ⟨λ(∇θ_j + e_j)⟩_i`, solved by the direct Lippmann–Schwinger fixed
point with the **WillotFD Green operator** (the exact inverse of the 5/7-point scheme, so
the fixed point IS the discrete network). The classical Moulinec–Suquet operator stays
behind `GreenOperatorKind::Classical` as the checked negative control: it DIVERGES
(non-finite) at contrast 1e4 within 3× the FD budget, and even at contrast 100 plain,
Anderson does not rescue it, so the operator, not the accelerator, is the culprit.
The face rule is the **harmonic mean** of adjacent voxels, derived, not stylistic: it
makes the voxel-aligned laminate's series limit EXACT (`m4.laminate_2d` pins it at
8.7e-12; `m4.laminate_teeth` shows the arithmetic rule misses by 3.2e-2). Acceleration is
`alouette::core::Anderson` (AA(5), one `MPI_Allreduce` per step and per mix), the piece
M4 and M5 contractually share, hence in `core/`. Design and the measured outcome:
`docs/DESIGN_M4_HOMOGENIZATION.md` (§10).

- **The API**: `ThermalCell(grid, comm, lambda_voxels, kind, face_rule, lambda_ref,
  use_anderson)`; `set_applied_gradient` (unit loads only, v1) → `solve(max_iter,
  eta_tol)` → `effective(i,j)` (ONE column per load, sweep j to fill the matrix),
  `mean_current`, `iterations`, `residual`, `gradient(axis)` (non-const for noisy ICs:
  the checks start noisy so a solve must FIND the answer, not start on it). λ⁰ defaults
  to the midpoint of the field's extremes (unconditionally stable for two phases;
  stability is free, Anderson buys speed, measured 6.78× vs the plain scheme).
- **The history is circular and allocation-free in steady state.** The `m` slots are
  allocated once; a step overwrites the oldest instead of shifting rows, and the dense
  Gram/KKT scratch is preallocated. `Field<T>::total_allocations()` /
  `live_allocations()` are process-wide instrumentation for the `anderson.history`
  gate. The conditioning guard is a scale-aware backward-error check on the SOLVED
  KKT system; a Gram rank floor at 1e-12 was measured to reject 6308 legitimate
  high-contrast histories and destroy the acceleration. A singular solve or a
  backward error above 1e-10 falls back to the newest entry.
- **Two wave-number bookkeepings, stated separately**: the operator and λ* use PHYSICAL
  symbols (so the gradient and the effective conductivity come out in physical units);
  the stopping monitor (Willot's η₁, L2 form) uses PIXEL-UNIT symbols, so it is a
  dimensionless, literature-comparable number.
- **The first real-space stencil** lives here: the face precompute exchanges one ghost
  slice along the single split axis, at construction only. Multi-axis decompositions
  are REFUSED (a loud throw, not a partial halo). The exchange is a ring shift (send to
  one neighbour, receive from the other, same phase). The naive same-neighbour
  `MPI_Sendrecv` pairing is a circular-wait DEADLOCK (measured; the fixer that caught
  the orchestrator's spec bug is credited in the code).
- **k = 0 carries the load**: the operator's symbols vanish there, and the rank owning
  global mode (0,0,0) pins `ε̂(0) = N·E` after every operator application, so ⟨ε⟩ = E
  exactly at every iteration (`m4.mean_gradient`; 3.4e-15 worst measured). A writable
  iterate can leave the spectral copy stale, `solve()` re-forwards defensively.
- **Rank invariance is bit-exact only on the PLAIN scheme with a FIXED iteration count**
  (`use_anderson=false`, `eta_tol=0`, `max_iter=50`): Anderson's Gram matrix is an
  `MPI_SUM` whose order changes with np, and a tolerance stop could flip at the
  boundary. A fixed schedule removes the decision. The checks reassemble the global
  fields from per-rank slabs and `memcmp` against the np=1 anchor; λ\* (also an
  `MPI_SUM`) compares at 1e-12 against the MATRIX's magnitude scale. The structural
  zeros (cross terms ~1e-15) make a pure relative bound ill-posed (measured).
- **Checks** (13 `m4.*` ctest entries): laminate_2d, laminate_teeth, hs_bounds_2d (d=2
  bounds at the MEASURED voxel fraction; the dimension trap carries unit asserts),
  anderson, contrast_1e4 (297/128 = 2.32 ≤ 3, modest headroom, flagged), the classical
  negative control, symmetry (|λ\*yx−λ\*xy| = 1.5e-12), mean_gradient, three_d (+`_2`:
  the z-aligned laminate puts the interface ON the slab boundary, so the halo is
  genuinely exercised), rank_invariance_{1,2,4}.
- **The example** is `examples/12_thermal_cell` (target `thermal_cell`). It has a Python
  mirror (`thermal_cell.py`). The cell solver is bound (the voxel-input amendment,
  `docs/DESIGN_VOXEL_INPUT.md` §10); the mirror writes no frame because the Python
  `OutputSeries` binds Solver fields only.

## M5 (elastic homogenization + MGIS) (`homogenization/mechanics/`, `materials/`)

The steady tensor cell problem `div(C(x):eps) = 0`, `<eps> = E` on a periodic voxel grid,
by the direct Lippmann–Schwinger fixed point in strain form with the WillotFD HEX1 tensor
operator (the exact continuation of M4's scalar operator; the Continuum kind stays behind
the switch as the checked negative control; it DIVERGES at contrast 1e4, stalls at 100, and
Anderson does not rescue it). The constitutive seam is `LocalLaw` (strain in, stress out,
bulk over the slab's per-component `Field`s, no MGIS type in sight): the built-in
`IsotropicLaw` is the fast path every linear check uses; `materials::MgisLaw` (under
`ALOUETTE_WITH_MGIS=ON`) implements it over ONE 1:1 MGIS manager whose integration points
ARE the voxels, the plan's "borrow your buffers, no copying" taken literally, with the
s0/s1 restart discipline (every `stress()` call re-integrates from the step's s0;
`commit()` promotes between pseudo-steps) and the pointer-identity borrow proof checked
adapter-locally. `evaluate_property` produces `lambda(x)` for the thermal cell from MFront
material properties (the STRICT out-of-bounds policy, the per-call status check, the
compound `<Material>_<Law>` name).

- **The API**: `MechanicsCell(grid, comm, lambda_voxels, mu_voxels, kind, lambda_ref,
  mu_ref, use_anderson)` or `MechanicsCell(grid, comm, law, kind, lambda0, mu0,
  use_anderson)` (a law has no voxel fields to read a C0 midpoint from, D4, so the
  reference is explicit); `set_applied_strain` (unit loads only, the zz load refused in
  2D) → `solve(max_iter, eta_tol)` → `mean_stress(ij)` IS the C* column (sweep the loads
  to fill the matrix, the m4 `effective(i,j)` semantics); `solve_newton` is the D13
  Newton on the fixed-point equation, v1 is the HOMOGENEOUS scope (the tangent must be
  constant over the slab; the strain-dependent-tangent refusal is BY DESIGN, the note's
  D13 implementability record, and the operator's symbol carries the minus inside, the
  sign record, also in D13).
- **The MGIS option**: `ALOUETTE_WITH_MGIS` defaults OFF, OFF means NOTHING (no
  materials/, no behaviours, no MGIS ctest entries), because TFEL is this project's
  heaviest single build and no non-MGIS feature needs it (recorded so a
  consistency-fixer does not flip it). ON: the measured discovery recipe (the package
  config at `share/mgis/cmake/`, the view's directory is `mgis` while the package is
  `MFrontGenericInterface`, so the suffix form carries it), `materials/` compiles into
  `alouette_core`, `ALOUETTE_HAVE_MGIS=1` is an INTERFACE define (the frontends refuse
  their MGIS flags politely under OFF), the four `behaviours/*.mfront` compile at build
  time (mfront-globbed like `free_energies/`; behaviours → `libBehaviour.so`, MaterialLaw
  sources → `libGeneric<Material>.so`), and the six MGIS checks register. The exit check
  ran BOTH trees: 135/135 OFF, 141/141 ON.
- **The measured conventions** (all pinned by `mgis.adapter_contract`): the TFEL
  component order (xx,yy,zz,xy,xz,yz) with TRUE tensor shear components
  (`sigma_xy = 2 mu eps_xy`); `K` the 6x6 tangent with `sigma_a = K_ab eps_b` (`K[21] =
  2 mu`); `Temperature` required on every behaviour; `update()` promotes `s0 <- s1`
  (MGIS's own header comment claims the opposite, an upstream documentation defect,
  checked by measurement); the K array is lazily allocated (an empty span until the first
  consistent-tangent call); PlaneStrain is a 4-component world that CANNOT express the
  anti-plane. The 2D cell runs TRIDIMENSIONAL with `Nz = 1` (the cell pins
  `eps_zz = 0`; MGIS's PlaneStrain leaves ezz free).
- `scripts/report_m5.sh [build-dir]` writes `m5_results.json` in the M3 pattern for
  either tree (the MGIS entries record `not_configured` under OFF, the untested surface
  with its reasons in both).

## M6 (the pipeline) (`homogenization/composite/`)

The microstructure → effective-properties loop the plan's title states: a phase-field
microstructure evolves, and at each snapshot its effective properties are measured
(`lambda*(t)` through the M4 scalar cell; `C*` through the M5 tensor cell). The
coupling is POST-HOC, one-directional: the phase field drives the material-property
fields, never the reverse, and the solvers are unchanged as solvers: the composite
voxel is, in the literature's own words, ONLY a material property modification. The
interface-crossing voxels carry the rank-one LAMINATE rule (after
Lendvai–Kabel–Schneider 2026), not a mixture average, with the fraction by the LEVER
RULE over the model's coexistence pair `(c1, c2)`, **never the raw `[0,1]` reading**
(the house's check models have wells at ±1 and 0.3/0.7; a naive reading produces
smooth, plausible-looking, WRONG composites, the M3-kernel class), and the normal
from the SPECTRAL gradient (exact, NO halo; AGENTS.md's "no ghost layers for
spectral operators" stands unbroken). The sub-floor fallback voxels are loud and
counted (the results-JSON tripwire).

- **The API**: `PhaseFieldMap(grid, comm, c1, c2)` → `compute(phi)` → the
  `InterfaceGeometry` (the lever fraction + the spectral normal + the GLOBAL
  band/fallback counts) → `scalar_property(geometry, ScalarMap, lam1, lam2)` (the
  four maps: Threshold / HInterpolation / ReussMixture / VoigtMixture, the
  ranking MEASURED by `m6.scalar_maps`, never assumed) or the
  `LaminateLaw(geometry, lam1, mu1, lam2, mu2)` on the M5 `LocalLaw` seam (the
  anisotropic per-voxel `C*` assembled once at construction; the pure-phase voxels
  bitwise-identical to `IsotropicLaw`).
- **The checks** (six, all green): `m6.laminate_rule` (the three-way `C*` agreement
  at 1.5e-16, the implementation vs BOTH independent reference forms; the `+NNNN`
  sign trap as a refusing test), `m6.normal_spectral` (the R1 pin, the
  independent-transform anchors, the honest grid-limited analytic bounds),
  `m6.scalar_maps` (the derived order on the controlled fixture, measured on the
  cell values), `m6.pipeline_endtoend` (the CH spinodal → `lambda*(t)` with the
  per-map envelopes, the plateau, the bit-exact checkpoint round-trip),
  `m6.composite_vs_threshold` (the plan's claim: the factors 13.99 at 64² / 8.50
  at 128² against the ≥2× floor), `m6.elastic_composite` (the tilted-laminate
  factors 6105–97560 against the exact closed form).
- **The claim shape** (pre-registered per the literature, sec 3.2 of the note): the
  composite benefit is a CONSTANT-FACTOR error reduction (0.5–2 orders measured),
  NOT a higher convergence order and NOT fewer solver iterations, and the
  map-vs-map comparison can move the iteration counts (the R6 record: P3/P8's
  unchanged-iteration claim is the same-microstructure filter comparison, not the
  map comparison).
- `scripts/report_m6.sh [build-dir]` writes `m6_results.json` (the M3 pattern) for
  either tree. BM4 (the coupled elasto-chemical benchmark) is DEFERRED with its
  complete specification recorded in the note's appendix A (a future "M6b" with its
  own design note); the example is `examples/14_effective_properties` (both
  workflows: the in-process pipeline and the two-run checkpoint form).

## Voxel input (`io/voxel.h`, the Mérope path)

Voxelized microstructures load into the cell solver: `read_structure(path)` (VTK legacy,
BINARY big-endian or ASCII) → `PhaseMap` (`from_coeffs` = Mérope's `Coeffs.txt`, line i =
phase i, or `from_json` pairs) → `fill_local` (explicit box origin; the field IS the slab,
extents from `shape3()`) → `ThermalCell`. The authority is `docs/DESIGN_VOXEL_INPUT.md`:
the format is specified byte-by-byte from Mérope's source (commit `6aaaa00`, every fact
cited), the AMITEX workflow (`Zone.vtk` + `Coeffs.txt`) is the model. The Python surface
(§10): `read_structure`, `PhaseMap`, `to_lambda`, `alouette.ThermalCell`. The binding's
rank/size slicing is proven by `voxel.python_rank_invariance_{1,2,4}`.

- **The file's DIMENSIONS are NODE counts (voxels + 1)**; `CELL_DATA` is the authoritative
  voxel count and must equal `(DIM_x−1)·(DIM_y−1)·max(DIM_z−1, 1)` (the z-rule is the 2D
  case: a `DIMENSIONS x y 1` file is `(x, y, 1)` voxels). The payload is x-fastest C order,
  the same layout as `Field` storage, so no transpose, and BINARY is big-endian.
- **An unmapped id throws inside `fill_local`** (the production path), never a default: a
  silent λ would poison the cell solve invisibly. Same for a hand-built `VoxelStructure`
  whose payload length disagrees with its dims (UB turned into a named refusal).
- **The reader is serial and MPI-free** (D1): any rank reads; distribution is explicit.
  Every `voxel.*` check's fixture is hand-authored bytes with provenance comments, and
  `voxel.vtk_cross_read` validates them against the REAL VTK legacy reader
  (`scripts/verify_voxel_vtk.sh`, cell data not point data).
- **The checks** (13 `voxel.*` + the pipeline): read_binary/read_ascii (the two parsers
  compared on the same content), merope_semantics (the refusals), phase_map, fill_local
  (the offset teeth, non-degenerate fixtures; the physics check is offset-BLIND by design),
  fill_local_mpi_{2,4}, thermal_cell (file bytes → the pinned laminate values, both
  directions, noisy-iterate), vtk_cross_read, python_binding, python_rank_invariance.
- **Grayscale PNG input** (`io/png.h`, §12): a hand-written PNG decoder (chunks parsed
  directly; zlib for the deflate, the view's libz is zlib-ng compat, symbol-measured;
  the only new CMake dep) for 8/16-bit grayscale, non-interlaced. **The gray value IS
  the phase id**. A label image stays a label image; an intensity image refuses loudly
  through D2. All five PNG filters are checked (PIL only emits {1,2}; the generator plants
  0/3/4 itself), multi-IDAT and ancillary chunks are load-bearing fixtures, and the
  cross-read is PIL (`scripts/verify_png_gray.py`, self-tested: it must reject the
  corrupted fixture). The frontends print a **characteristics summary** after reading
  (dims, bit depth via `scalar_name` Gray8/Gray16, per-phase surface fractions
  decreasing). Checks: `voxel.png_read`, `voxel.png_thermal_cell` (the m4 laminate
  anchors through the PNG pipeline), plus the binding case in `voxel.python_binding`.
- **Exception mapping in Python**: value-shaped refusals (enums, shapes, non-physical
  values) → ValueError; index-shaped (a bad axis/field index) → IndexError;
  `std::out_of_range` → IndexError naming the id.

## Fission gas (merged from `aagesen-uo2`)

Stages 1-4 of the Aagesen et al. (2019) UO2 fission-gas model. The contract
is `docs/DESIGN_AAGESEN_UO2.md` (its "Source verification" section has the
equations and says which of Kim et al. 2022 and the 2019 original each one
came from); the stage-3 design and its open list are
`docs/DESIGN_FISSION_GAS_PDE.md`; the stage-4 interface design, its source
re-read and its measured numbers are `docs/DESIGN_STAGE4_INTERFACE.md`; the
five-seat council review (2026-10-19) found a live bug that five checks missed, and says why.

- The THERMODYNAMICS are a SECOND codegen path, not the JSON free-energy
  one: `tools/codegen_fission_gas_thermodynamics.py` (the species parabolas)
  and `tools/codegen_fission_gas_interpolation.py` (the switching weight,
  the barrier and the pointwise force) emit headers into
  `build/src/generated/` via `src/CMakeLists.txt`. The model is
  hand-written (`include/alouette/models/FissionGas.h` +
  `src/models/FissionGas.cxx`): a new KIND of PDE is a class, not a JSON.
  It is NOT in the free-energy registry; it is exposed from the CLI by its
  own `fission_gas_run` command and from Python (see the checks bullet below).
- The checks are `fission_gas.{thermodynamics,interpolation,gates,interface,bubble_gb,python,codegen_baseline}`
  (`ctest -R fission_gas`). Stages 4 AND 5 are implemented: stage 4 (the
  planar interface energy, the third phase, the width convergence, and the
  2D bubble on a grain boundary; `docs/DESIGN_STAGE4_INTERFACE.md` has the
  measured numbers and the open list) and stage 5 (2026-10-30,
  `docs/DESIGN_STAGE5_MULTID.md`): `fission_gas.three_d` (the 3D MMS and the
  exact 3D planar interface), `fission_gas.rank_invariance_{1,2,4}` (the
  pinned 32x32x4 problem, fields bit-exact against the np=1 checkpoint
  anchor, lyapunov to 1e-12, the local z extent asserted 1 at np=4),
  `fission_gas.checkpoint` (the five-field restart bit-identical, 2D and
  3D), and `fission_gas.cli` (the `alouette fission_gas_run --params <json>`
  command in its own TU, `src/cli/fission_gas_run.cxx`: 2D and 3D frames
  through the real VTK reader, the seven derived arrays, the bit-exact
  restart leg, the unknown-key refusal). The model is bound as
  `alouette.FissionGas` (the constructor's defaults ARE
  `kim_parameters(1)`, pinned by the C++ factory check G0);
  `fission_gas.python` compares a serial Python run BYTE for byte against
  `tests/test_fission_gas_anchor.cxx`. The model's `derived_field` is COLLECTIVE (it
  reduces through the `guarded_cells` helper on every call, unlike the
  generated models'): call it on every rank and branch only around the USE
  of the result, or the job hangs the F07 way.
  `scripts/check_fission_gas_baseline.sh` pins the two generated headers by
  sha256; an intended codegen change re-records it with `--update` and says
  why in the commit, as the free-energy baseline does.
- **The two lessons that cost the most.** (a) The generated kernel once
  ACCUMULATED into a buffer its own documentation called an output, while
  the model passed it an uninitialised stack array, so the
  order-parameter force carried the previous cell's derivative. Five checks
  missed it: five of the six stage-3 checks freeze the order parameters
  (`mobility = 0` multiplies the garbage by zero) and the sixth was
  one-sided, while the check that does call the kernel pre-zeroed the very
  buffer the model did not. The kernel now WRITES its outputs,
  `fission_gas.interpolation` pins that with a NaN-prefill case, and
  `fission_gas.gates` compares the model's assembly against the kernel on a
  NON-UNIFORM state with UNEQUAL interaction entries. When a check
  freezes a path, the path is untested: assert the assembly, not just the
  frozen limit. (b) The model's cell loops are Kokkos `parallel_for`, so
  the per-cell scratch is a stack array (no shared buffers, no
  `std::vector` per cell) and no exception may leave the parallel region:
  the per-cell refusals (`Q = 0`, a non-finite value) go through ONE
  `guarded_cells` helper that catches inside the loop and reduces through
  `core::collective_failure` BEFORE the next collective. All four cell
  loops use it; a refusal on one rank alone is the measured F07 hang.
- SI versus nondimensional: the model carries SI values (stage 4's interface
  energies are dimensional, and `kim_parameters()` is the single factory for
  Kim et al.'s coefficient set, do not let a 2019 twin grow beside it
  silently). The checks run a nondimensional O(1) configuration with the
  scales stated in their own header. The EXAMPLE
  (`examples/15_fission_gas`) is SI by design and is NOT `kim_parameters()`:
  it is the published reference's own mix (Kim's thermodynamics with the
  2019 interface width, transport and production), and its README states
  the provenance and the temperature mix.
- **The barrier is ONE scalar `m` multiplying the whole bracket**:
  `B = m [sum(eta^4/4 - eta^2/2) + sum gamma eta^2 eta^2 + 1/4]`, with one
  scalar `kappa` and a dimensionless symmetric interaction table. That is
  what both papers print (2019 Eq. (1), Kim Eq. (7); 2019 Eq. (23) is its
  derivative), and stage 4 corrected the branch's earlier per-phase reading
  against the typeset pages. Consequences: the pure-phase barrier is EXACTLY
  zero for any table (`m` multiplies the 1/4 too), the pair term carries
  `m gamma`, and the grain-grain `gamma` is 1.5 in both papers (the
  "factor-2 question" was a text-extraction artefact: the `/2` belongs to
  the next table row, `theta/2`). The stage-4 interface check pins all of it
  through the exact `gamma = 3/2` energy and the 2019 Table's 50/60/70
  degree correspondence. **The lesson**: this is the second time on this
  branch that a source claim was rebuilt from a text extraction; read the
  typeset equations (or the PDF's glyphs) before changing a kernel, and
  when a formula is corrected, the correction needs its own analytic
  anchor before the code moves. **A factory is a callable too**: the
  `kim_parameters()` regression (the vacancy bubble equilibrium was 0.454
  instead of Kim's 0.546 for two stages) survived every check because each
  one either set its own species or read a ratio that is
  `delta_c`-insensitive; G0 in `fission_gas.gates` now pins the factory
  against Kim's Table 1, including the `c_gb,eq + c_vb,eq == 1` edge.

- The example is `examples/15_fission_gas` (`fission_gas`): the coupled
  AC/CH grand-potential resolution on the periodic mirror of the SLOTH
  test1 microstructure (1200 x 1120 nm, two GBs with five 44 nm bubbles
  each, the 30 nm tanh IC, `mu = 0`, Kim's thermodynamics with the 2019
  interface/transport/production). Two frames, ~4 s, the Python mirror
  through the binding. It is a DEMONSTRATION, not a validation: the 20-step
  window shows the coupled fields and the production budget, not growth,
  and the reference comparison is qualitative (their ctest is one bubble in
  a 600 x 224 nm half-cell). It has no checkpoint option on purpose.

## Pore migration (`PoreMigration`, the CEA `PoroMigration` port)

Hand-written `Model` class porting `PoroMigration/tests/ThermalCoupling/2D_amr/test1`
(thermally driven UO2 pore migration, SI units). M-a..M-c implemented and oracle-reviewed
(commits `1d27baf`, `2097308`, `d3de8b4`, `a4c6725`, `8df2ba7`; reviews ora-6/ora-7).
**M-d (transient temperature) is implemented and oracle-reviewed** (2026-11-11; the design
review ora-1 in two rounds before any code moved, the implementation review ora-2): the `T`
equation `c(phi) d_t T = div(k(phi)(grad T + E)) + dH xi rho_s_tilde p'(phi) d_t phi` with
the clamped-`p` `k` (WITH the `xi` factor) and `c`, the reference split `A_T` = the
diffusivity midpoint, the flux `J_T = (k/c)(grad T + E)` and the density correction
`(F.grad c)/c^2` (the identity `div(F)/c = div(F/c) + (F.grad c)/c^2`); and the `rho`
equation gains `(rho_T - theta_ref) d_t T` — the reference's `TemperatureTimePotential`
(`theta_ref` transcribed verbatim from `ThetaPsi.hpp`; `rho_T = -T chi dpsi_dT` off the
model's own inversion), the term the first M-d design draft MISSED and the oracle's design
review caught. The `E` held-gradient form now has a COUPLED mode: the caller-owned
`PoreGeometryLayout` (`set_geometry`: global origin, spacing and length, the rank's
`local_y0` and `ny`; 2D y-directed only, NOT a coordinate field, NOT a solver-plumbed setter
because the solver borrows `const Model&`) lets the model form
`Theta = T_periodic - imposed_gradient (y - Ly/2)` per cell and evaluate EVERY
temperature-dependent thermodynamic quantity at it (`psi_of`, `psi_eq`, `rho_v_eq`/`a_v`/`a_s`/
`chi`, `rho_eq`/`rho_phi`, `potential_mobility`, the SolidGas `rho_s T` factor, `rho_T`,
`theta_ref`), and the concentration flux's chain rule gains `psi_T E_y`. The constructor's old
`mobility == 0` / `diffusivity_vapor == 0` refusals are GONE; the geometry requirement is
enforced at kernel evaluation through a COLLECTIVE pre-check (`require_affine_kernel`,
`core::collective_failure`): a live `E != 0` model without `set_geometry` refuses its first
kernel call uniformly across ranks, as do a local `nz > 1`, a 3D GLOBAL grid
(`FieldDerivatives::dim != 2`, which a z-split into one-plane slabs does not reveal locally)
and a layout `ny` that disagrees with the rank's own field extent; `derived_field` runs the
same validation and is COLLECTIVE in the affine mode (the free path stays rank-local).
`set_geometry` itself throws LOCALLY (not collective: coordinating a per-rank setter failure
is the caller's job) and cannot detect a disagreement BETWEEN ranks, only a second different
assignment on one model. Both `T_periodic` and `Theta` must be positive per cell, and
`derived_field("Theta")` exposes the physical temperature. The CLI builds the layout from the
grid (per-rank `local_y0`) before stepping, lays `rho` on `rho_eq(phi, Theta)` (the affine IC;
on `T_periodic` every recovered `psi` is offset) and prints a frame-zero
`IC departure = max |psi - psi_eq|` that `pore_migration.cli` pins at roundoff; `t_profile`
(`sine`/`ramp`) is always the PERIODIC part of field 1, i.e. superposed on the held gradient.
The Python binding exposes the params but `set_geometry` is C++/CLI-only for now. Field 1 in
that mode is still `T_periodic` (a POSITIVE reference plus the periodic correction), the `T`
equation's own `k(phi)`/`c(phi)`, `J_T` and density are unchanged (the affine offset is
time-independent, so `d_t Theta == d_t T_periodic`), and the E = 0 and frozen paths are
byte-identical. The gates are `pore_migration.affine_{kernel,migration,seam}` +
`affine_rank_invariance_{1,2,4}` plus the two MPI refusal regressions
`affine_{global_3d,collective}` (§11 item 10, §9). The seam gate's original FULL-INTERFACE
seam-budget CLAIM is UNRESOLVED: the metric was chosen after the measurement, its two numbers
are kept only as explicitly amended regression checks at the matched snapshot time, and the
30.7% long-window velocity difference is consistent with, not proof of, the free-mean loading
decay (the flux diagnostic itself was repaired in the same review pass: it had differentiated
the non-periodic `Theta` and double-counted the affine offset). The filtered discrete operator
APPROXIMATES the continuum identity (measured residual, not claimed) and the stability
proof is homogeneous-only (the heterogeneous evidence is the high-contrast transient leg).
The authority is `docs/DESIGN_PORE_MIGRATION.md`
(§9 gate table, §10's M-d record with every adjudication, §11 open items); `docs/README.md`
maps it.

- **Files**: `include/alouette/models/PoreMigration.h` + `src/models/PoreMigration.cxx`;
  CLI `pore_migration_run` (`src/cli/pore_migration_run.cxx`); Python `alouette.PoreMigration`
  (`src/python/pore_migration.cxx`); example `examples/16_pore_migration` (C++ + `.py` mirror);
  gates `pore_migration.*` (33 entries: `constitutive` incl. the clamp block,
  `kernel_vs_callable`, `psi_diffusion`, `conservation`, `equilibrium`, `linearisation`,
  `migration`, `refined_filter`, `loading`, `transform`, `rank_invariance_{1,2,4}`, `cli`,
  `si_stability`, `si_window_scan`, `thermal_smoke`, `thermal_kernel`, `thermal_scheme`,
  `conduction` (G5), `thermal_bookkeeping`, `thermal_checkpoint`,
  `thermal_rank_invariance_{1,2,4}`, `affine_{kernel,migration,seam}`,
  `affine_rank_invariance_{1,2,4}`, `affine_global_3d`, `affine_collective`).
  Run them with `ctest --test-dir build -R pore_migration --output-on-failure`.
- **Fields**: `phi` (non-conserved), `T` (field 1: frozen by default with `L=N=0`, a single
  periodic sine carried as the IC; with `evolve_temperature=true` it carries the M-d
  conduction equation (plus the affine mode's held gradient, below), and in held-gradient
  mode it is `T_periodic`, the positive reference plus the periodic correction — never label
  it `Theta`), `rho` (conserved, flux-divergence hook). `psi` is recovered algebraically
  (`psi_of`), never evolved. The IC
  is `PoreMigration::initial_temperature` and the CLI key `t_profile` picks its form:
  `"sine"` (default, byte-identical to every pinned driver) or `"ramp"`, the §5 linear ramp
  with a quintic-smoothstep collar that gives the reference's exact `2 R grad_temp`
  pole-to-pole loading (`pore_migration.loading`; §11 item 10's loading half, closed
  2026-11-11). The held-ends hook itself is now the AFFINE MODE (the paragraph above):
  `PoreGeometryLayout` + `set_geometry`, the thermodynamics at `Theta`, the `psi_T E` flux
  term, and the `pore_migration.affine_*` gates.
- **The faithful transform** (load-bearing; two review rounds got it wrong before it was
  right): the reference evolves `C d_t psi + b d_t phi + theta_ref d_t T = div(M_psi grad psi)`
  with `C = T chi`, `b = p' xi rhos_tilde` and `theta_ref` the reference's own approximate
  `TemperatureTimePotential` coefficient (the `+theta_ref d_t T` half is M-d; the first
  design draft missed it and the oracle's design review caught it); the law is
  `rho = rho_eq + C (psi - psi_eq)`, so the
  port evolves `d_t rho = div(M_psi grad psi) + (rho_phi - b) d_t phi + (rho_T - theta_ref) d_t T`
  where `rho_phi` is the
  FULL fixed-`psi` derivative `rho_eq_phi + C_phi (psi - psi_eq)`, exposed as the callable
  `PoreMigration::rho_phi(phi, rho, T)` with `dpsi_dphi = -rho_phi/(T chi)` (one source of
  truth), and `rho_T = -T chi dpsi_dT` is the same discipline off `dpsi_dT`. The source's
  rates are the continuum ones, `N[0] + M lambda lap(phi)` for `phi` and the pointwise
  `[k lap T + grad k.(grad T + E) + S_lat]/c` for `T` (a spatial discretisation discrepancy
  on top of the D-2 lag, measured by `thermal_bookkeeping`). `pore_migration.transform`
  reconstructs
  `d_t psi = dpsi_drho d_t rho + dpsi_dphi d_t phi` and pins the composition pointwise.
  Keeping `b` (not `rho_phi`) as the latent coefficient is the FAITHFUL choice: total `rho`
  is then not exactly conserved when `b != rho_phi`.
- **Clamps**: the constitutive law (`rho_eq`/`psi_of`/`chi`/`rho_eq_phi`) uses clamped `p`
  (SLOTH's Susceptibility.hpp); `potential_mobility` clamps `q` to [0,1]
  (PotentialMobility.hpp:113) so `M_psi` never goes negative for `phi > 1`; the dynamics
  (`W'`, `p'` in the AC force and in `b`) keep the unclamped polynomials. Nothing changes
  inside [0,1].
- **`rhos` vs `rhos_tilde`**: the law's solid branch uses `rhos_tilde` (SLOTH's shared
  `solid_phase_concentration` key collision); the physical `rhos = 3.91e4` enters only the
  AC SolidGas force.
- **SI drivers are pinned at `dt = 1e-12 s`, 4 substeps, 40 steps, default grid 320x640**:
  the residual refusal is a FIXED-TIME IC transient (measured 2026-11-11 at 49f540f+: last
  finite 4.0e-11 s at 320x640, `eps/dx = 3.2`, non-finite at step 41; this supersedes the
  `d3de8b4`-era ~1.3e-10 s record, so the 40-step window sits AT the grid's edge, not at the
  old 3.3x margin; `fix-10`'s full `rho_phi` source is the HYPOTHESISED cause, not established
  causality), independent of `dt` and substep count — not a step bound, and substepping does
  not widen the window. SLOTH's reference runs implicit Newton at `dt = 1e-9 s`, so the
  integrators legitimately differ; do not "fix" this by adding substeps. The example is a
  machinery demonstration, not a validation. **No production SI migration rate was
   established within the tested budget**: the vapour species settling time is
   `R^2/(xi D_v) = 6.25e-7 s`; the finest scan (600x1200, `eps/dx = 6`) remained healthy
   but was CENSORED at `4e-10 s` (6.4e-4 of the species time, ~1563x short) — this does
   not establish that a longer refined run would fail. Separately, the 512^2
   `pore_migration.refined_filter` gate re-established the unconditional 2% dealias band
   (measured 7.5e-8) at `eps/dx = 12.22`, closing the coarse-grid retraction of the design
   note's item 9.
- **Linearisation facts** (pinned): the fixed-`rho` self-relaxation at the gas well is
  `-220.74` (the restoring sign pin); the coupled `N_phi = 0` equilibrium has trace
  `+393.60` — a nonhyperbolic unstable equilibrium that is a property of the faithful
  formulation (phase-force derivative `M p'' rho_s T (psi-psi_eq)`), recorded as a
  documented GOLD pin, not a defect. `det J = f (j00 s_rho - j01 s_phi)` is structurally
  zero only at stationary states.
- **Dealiasing**: the pre-registered 2% filter band on `pore_migration.migration` is
  RETRACTED (measured 15.3% under the full `rho_phi`: the off-equilibrium
  `T (psi-psi_eq) chi_phi` term amplifies the filter's interface error ~200x); the gate pins
  filter-independent direction + a 50% order-of-magnitude bound (a post-review replacement
  criterion, not pre-registered) and records the sensitivity.

## Benchmarks (`benchmarks/`, separate from the checks in `tests/`)

Cross-validation cases reproduced from **other** codes: Marlin's `01_spinodal_decomposition`
(= PFHub Benchmark 1a) and `02_ostwald_ripening`. These are **not** checks. The reference is
another code's published output, which is exactly what makes them worth having and also what
makes them noisy. See `benchmarks/README.md` for how agreement is judged (early-time tight,
late-time "inside the spread of the reference codes", because coarsening is chaotic).

```bash
# 01a (checked): [out.csv] [dt] [tmax] [substeps] [growth] [dtmax]
./build/benchmarks/alouette_1a alouette_1a.csv 0.01 100
python3 benchmarks/01_spinodal_decomposition/compare.py alouette_1a.csv
# 02a (runnable, not checked): [out.csv] [dt] [tmax] [si|abm]
./build/benchmarks/alouette_2a alouette_2a.csv 0.005 10 abm
python3 benchmarks/02_ostwald_ripening/compare_2a.py alouette_2a.csv
```

## Related prior art. Reference only, NOT a dependency.

- INL's **Marlin** (formerly **"Swift"**, `idaholab/swift` → `idaholab/marlin`): MOOSE +
  libTorch spectral solver. Source of the benchmark cases and the ABM scheme. LGPL-2.1. **Do
  not pull in MOOSE or libTorch.**
- **AMITEX_FFTP** (Gélébart et al., CEA): closest reference for the mechanics path (2decomp
  pencils, FD Green operators, composite voxels, Anderson acceleration, UMAT/MFront behaviours,
  stationary diffusion).
- **Plapp 2011 / KKS 1999**: grand-potential formulation. **µSpectre**, **MFEM-MGIS**,
  **Cast3M**: cross-validation targets.
- This project is standalone.
## The SLOTH coupling (S0 closed)

`docs/DESIGN_SLOTH_COUPLING.md` is the contract (council-reviewed 2026-10-21, two rounds;
the temperature amendment
`docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md`, council-reviewed 2026-10-25). S0 is EXECUTED AND CLOSED (2026-10-23): the
coupling spack env `.spack-coupling/` over the SLOTH spack's OpenMPI 5.0.10 (two installs exist
in the store, SLOTH's own and the coupling env's; the one-runtime link contract and its
VERIFY list are in the note's 3.10 item 4), the shared-library build `build-sloth/` (the
non-Python suite 140/140; the native tree 157/157, the MGIS tree 163/163 at the S0-final HEAD),
the default-preserving communicator plumb (`t.communicator_isolation`,
`t.coordinated_refusal`), the C ABI FROZEN at `ALOUETTE_MICRO_ABI_VERSION 1`
(`include/alouette/coupling/alouette_micro.h`, any surface change bumps the integer), and the
SLOTH-side skeleton on branch `alouette-multiscale` (the R2 provider behind the predicate, the
manager as a first Coupling member, the null-micro test byte-identical to the standalone, the
family behind `SLOTH_BUILD_ALOUETTE_TESTS`, default OFF). OPERATIONAL RULE: ONE ENV PER SHELL.
The native env (envAlouette.sh) and the coupling env must never be sourced into the same
shell that runs a suite; the residue poisons the launcher's PMIx wiring (the singleton-worlds
signature: every proc reports as rank 0). OPERATIONAL RULE (standing, user, 2026-10-24):
NEVER PUSH FROM THE SLOTH REPO, no `git push` to any remote (`origin` Collab4Sloth/SLOTH,
the fork `tbarani/SLOTH`), on any branch, ever. The SLOTH side commits LOCALLY only; its
remotes are the user's alone. The alouette side keeps its weaker standing rule: ask before
pushing.

S1 is CLOSED (2026-10-23): the offline chain, the SLOTH dump app (`tests/Alouette/2D/test2`,
the rectangle with the layered homogeneous-cell layout) + the `alouette_offline_batch` (the
frozen ABI, the transactional table write) + the `t.layered_macro` check with the exact 4.1
anchors hard-coded independently (the harmonic 3.81, the arithmetic 21, the
conductivity-sensitive transient); the exchange format is the note's 3.10 S1 format block. The
S1 oracle check is CLOSED (2026-10-24): the exit record verified claim by claim, verdict
STANDS; three LOW findings (the unpinned moving-geometry refusal, now a green
`t.offline_batch` case, and two wording imprecisions) fixed in the closing commit; S2 may
proceed.

S2 is CLOSED (2026-10-24): the in-process thermal FE² chain, static microstructure, all
SLOTH-side code (the commits `a7aab34`, `7469d1c`, `398d33f` on `alouette-multiscale`, LOCAL
ONLY, never pushed per the standing rule; the alouette side carries NO S2 code, the ABI v1
frozen throughout). The adapter wrapper compares the ABI version at construction and coordinates
every refusal across the macro comm; the manager serves the per-element lambda* table through the
R2 provider (the fold refuses heterogeneous tables PERMANENTLY, the I1 obligation, and the
served value is the isotropic projection `trace(lambda*)/d` under the PRE-REGISTERED 0.10
anisotropy bound); the persistent cell identity is GEOMETRIC (MFEM's global element number is
partition order, measured; the code refuses a non-lattice mesh loudly). The checks:
`t.layered_macro_inprocess` (the in-process run reproduces S1, the per-element lambda*
bit-identical to the offline tables, the anchors to 17 digits), `t.homogeneous` (four real cells'
lambda*, compared bitwise with the constant, reproduce the standalone byte-identically),
`t.rank_invariance` (np 1/2/4: the micro bit-exact per identity, the macro at 1e-11 with the
measured rationale; the zero-element path exercised at np=41), `t.cost` (the measured cost AND
memory model: the construction free, the solve 99.99 percent of the step, the update cadence the
single lever, the warm start ABI-blocked, no iterate seed in v1; +2695 kB per handle; the
400-point 64² demo ~26 min, the budget CONFIRMED in the loose reading). Two load-bearing measured
findings: a 50/50 spinodal at 20x contrast and 64² FAILS the 0.10 anisotropy bound (the
percolation-threshold heavy tail). The demo's morphology is off-critical, the bound never
moved; and the note's sec 8 cost emphasis INVERTS (the solve dominates, not the backend
constructions). The authority: the S2 exit record in the note's sec 6 (the full evidence, the
deferred surface, the rotation-dependence note). Operational: `t.rank_invariance` launches 9
mpiruns, no concurrent MPI jobs, no `ctest -j` for the family. S3 is next (the evolving
microstructure; the temperature amendment design-only; the bound's meaning for evolving cells,
which pass through the critical composition, is the first S3 design question).

S3 (T0) is CLOSED (2026-10-24): the evolving thermal microstructure, all SLOTH-side code (eight
commits on `alouette-multiscale`, LOCAL ONLY per the standing rule; the alouette side carries ONE
tests-only commit, `5f8bd64`, `t.monotone_schedule`, and NO source change: the ABI v1 was frozen
throughout and nothing needed to move). The fixture is FROZEN before any check existed
(`tests/Alouette/2D/test4/fixture_freeze.json`: candidate E, `spinodal_ch`, the THRESHOLD map,
mean 0.70, band [3,5] on the 12.0-long 64^2 cell, clock_scale 1/128, n_sub 4, cadence 4, contrast
2/40, the fixed 8-seed set; worst trajectory anisotropy 4.233e-2, 2.36x margin; the three windows,
staleness 1.63664, RVE 2.58523, dt-ratio [1.7, 2.3], derived IN the artifact). The monotone
chain is closed with no unpinned link: the alouette test's per-advance Lyapunov is non-increasing
(20 GOLD lines, F 15.2109514714 -> 11.1669572011) and its trajectory is ARCHIVED (ALOUETTE-MONO-1,
FNV 0x4170ce4ef95557a7; the byte comparison is same-toolchain only, see
`docs/evidence/validation_2026-11-16/REPORT.md`), and `t.monotone_micro` memcmps the manager's
every per-step field against it (327 680 values, 0 mismatches) when both sides share the
toolchain. The family is 11/11 (258.98 s at the G3-remediation commit;
262.3 s on the final `7bb2cbd`): the four T0 checks add `t.monotone_micro`, `t.rve` (gap 0.40832
inside 2.58523, every sample under 0.10), `t.checkpoint` (bit-identical restarts at a cadence
boundary, mid-cadence, np 1 and 4, and across a rank count, with three transactional refusals) and
`t.evolving` (balance 1.081e-1 <= 1.5e-1, conserved 5.7e-15, dt ratio 2.086 in [1.7, 2.3],
staleness 0.1879 <= 1.6366 with the served-table deviation 0.4277 recorded, and a served lambda*
bit-identical to an independent map+solve). The convergence check's FIRST CATCH was a real bug:
`HeatSlab::step()` integrated its own default dt, so three "dt levels" were three final times and
the ratio read 0.48 order, the pre-registered band refused it; fixed, 1.06 order. The P4
measurements: the k-scan at the frozen 400-point demo scale runs 1145.4 / 583.4 / 302.6 s at k =
1/2/4 (the advance 3.17 ms per point-advance, 8.4 percent of the step at k = 4 and 2.2 percent at
k = 1; a resolve 0.139 s per point-resolve against the S2 anchor's 0.37, 2.7x conservative), BOTH
staleness halves inside their pre-registered bounds (the k = 4 probe error 1.910e-1 against
1.636641, 11.7 percent of it; the served-table deviation 0.6209234, 1.669 percent relative), the
demo 302.6 s and 1.37 GB peak RSS for 400 points (+2838.2 kB per point for BOTH handle kinds,
+2694.5 the S2 one-kind figure), the served lambda*(t) 33.44696227577705 -> 36.58917667310354. The
ABI decision: NO BUMP, condition (a) is FALSE (the every-step resolve measures 1145.4 s <= the
1800 s "in minutes" reading) and (b) is FALSE (the k = 4 staleness 0.1909514 is 11.7 percent of
its 1.636641 bound), so neither pre-registered condition holds and the cadence lever (3.79x)
suffices at the frozen scale. The authority is the S3 exit record in the note's sec 6 (the full
evidence, the ten-item quoting list, the deferred surface). Operational: the family runs serially,
no concurrent MPI jobs, ONE ENV PER SHELL; a script edit needs the re-configure (`configure_file`
COPYONLY) and a `cmp` of the copy.

S3a (T-lambda) is CLOSED (2026-10-26): the temperature-dependent phase conductivities under
the amended contract (`docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md`, council-reviewed 2026-10-25,
its nine must-fixes folded). P1 the ABI v1->v2 bump (`alouette-micro/2`, alouette `c0d33f0`;
SLOTH `cb9387c` + the stamp remediation `f3d33a1`): the case matrix, the property-field query
with M6's band/fallback counts transferred, the per-point tau readback, the zero-selector
refusal, ABM refused, T0 byte-identical (the archive FNV intact, the 11/11 family green under
v2). P2 the genuinely new fixture freeze + the named scale-separation screen, committed BEFORE
any acceptance check existed (candidate H: mean 0.60, band [4,7] at 64^2, k = 1, seeds 0-7,
VoigtMixture recorded with its non-universality numbers; the screen PASS at induced
4.35e-3/8.70e-3 vs the pre-registered 0.05; the k = 1 budget 393.5 s CONFIRMED vs the 1800 s
limit, quoted per-machine). Run 1 FAILED as pre-registered (all 8 candidates under T0's
inherited 5% drift floor) and the amendment removing the mis-scoped floor was reasoned and
recorded BEFORE the freeze was committed. The honest weak-signal record: the Voigt map
dilutes T0's threshold sensitivity to 1.26-2.93%, and the weak signal is recorded, never
attributed as microstructural feedback. P3 the manager's T-lambda mode (SLOTH `5aeb59b`,
local only): the case-branched resolve through the ABI property query (no `read_field`, no
SLOTH-side map), the coordinated whole-vector temperature refusal before mutation, the
fingerprint/sidecar v2 pinning case/law/map and the per-point ACTUAL tau, the separate
`gate_read_fixture_v2`, and the four checks `t.temperature_law/scaling/laminate/macro_anchor`,
all EXECUTED and independently reproduced at G3 (the anchor's through-flux
-8037.2515599238 against the transcribed antiderivative -8037.0885114008, rel 2.03e-5 <= 1e-3,
the error budget stated as quadrature + settle tail with the r/(1-r) ~ 25 amplification; the
frozen-assembly shim 168192 bitwise queries; the served table bit-equal to the app-direct
chain). The family is 15/15 (the 11 T0 checks + the four temperature checks, LABELS
"2D ALOUETTE"; 258.47 s committed, 297.03 s under the oracle's load). The whole suites re-ran
at close: native 160/160, `build-sloth` 143/143 (the coupling env), `build-mgis`
re-configured/rebuilt 166/166, each the S3-close count +1 (`t.abi_v2`). The authority is the
S3a exit record in the note's sec 6 (verified claim by claim at G4). S3b (T-feedback) opens
behind S3a green: the five checks, the effective clock `r(T)` with A = 2400 K, `h_tau_max` at
exp(4/7) @ 700 K, the replay-legs attribution, the heterogeneous-clock checkpoint metadata.

S3b (T-feedback) is CLOSED (2026-10-25): the temperature-dependent effective clock delivered
end to end behind the amended contract. The alouette side carries ONE tests-only commit
(d57c56c, the seven case-3 ABI pins) and ZERO source change, NO ABI bump; the v2 case-3
surface was already complete. P1 the pre-registration: the h_tau refinement study
first-order with NO plateau (C = 1.5707627846752479e-02, the 128-leg confirmation at a
0.023 percent move); the pin h_tau_max = Delta_tau(700)/32 = 8.6464597286872822e-04 (a stated
BUDGET choice), n_sub_max = 64; S = 2.0 recorded from the source; the schema-3 freeze COMPUTED
and byte-reproducible with ZERO add_test; the pre-G1 amendment measuring the rehearsal
control's taint (the original leg B at n_sub = 4 carried 46-59 percent of the signal; the
amended protocol: leg B at a fixed 32, the B-side refinement measured, the original numbers
preserved). P2 the manager mode: the case CARRIED never recomputed (the live point_tau
readback the authority, no mirror); the shared micro_time_ case-scoped with micro_time()
refusing under T_FEEDBACK; the fingerprint's clock tail (T0/T-lambda byte-identical); the
sidecar TAG 3 with the exact-key contract (a missing key a loud MISMATCH, must-fix 8
closed). P3 the five checks: the family 22/22 (1024.41 s); THE ATTRIBUTION CLAIMS at 3/3
comparison points (|D|/U = 1.133/1.620/1.643 at t = 20/40/60, the thin t=20 margin
SE-dominated and on record); the phi-invariance bit-exact WITH a positive control; the
resource cap deliberately triggered (96 > 64, transactional); the convergence order 0.974 at
the same final time; the restart cross-rank per the identical-inputs rule (the file crossing
bit-exact, the continuation at 1e-13); the parallel bit-exact at np 1/2/4 with the per-rank
diversity. The applicative demo (the user's standing request): tests/Alouette/2D/demo_multiscale,
the 128-point FE2 demonstration (the in-spinodal mean 0.30, the 2D patch IC, the .vti frames
reader-verified), OpenMP+MPI ready (the hybrid honestly measured: no threading benefit at
64^2), the t_feedback case at the scaled window (the hot end forms while the cold end lags
3.0x behind, the freeze's clock formula evaluated at the run's dt, the 9/19/32 ladder
invariant), the --checkpoint/--restart pair, two smoke entries. G1/G2/G3 all attempt 1, no
material findings; the suites at close unchanged (native 160/160, build-sloth 143/143,
build-mgis 166/166), the SLOTH family 22/22. The authority is the S3b exit record in
docs/DESIGN_SLOTH_COUPLING.md sec 6; S4 (Lane F) remains blocked on its re-scope.

2026-10-29/30 addendum: the SLOTH-side branch `alouette-multiscale` was deleted
(local and fork) after archiving (tag + 60 MB bundle, kept in the guepier repo), and
the coupling layer moved into the standalone `guepier` app
(`/home/tommy/projects/guepier`), which pins alouette `d6a8790` / ABI v2. On
2026-10-30 the alouette side of the coupling (ABI header, `t.*` checks, docs) was
merged into `main` from `sloth-coupling`; the remaining Lane F / S5 work is tracked
in guepier's handoff, not here.

## Session handoff (the `handoff` agent)

When a session ENDS (the user says so, or asks for the handoff), the orchestrator dispatches
the `handoff` agent in WRITE mode with an inlined summary of the session's work; it writes
`.opencode/HANDOFF.md` (gitignored session state, never committed). When a session STARTS (a
fresh session, or the user asks to resume), the orchestrator dispatches it in READ mode and
uses its briefing before planning any work. The handoff structure: the objective and
acceptance criteria; the current state (branches, trees, what is not ours); the decisions and
their rationale; the tests and their exact results; the failed approaches; the remaining work
and the NEXT CONCRETE STEP; the verified facts marked apart from the assumptions.
