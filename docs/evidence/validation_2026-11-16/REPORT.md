# Full-suite validation and the ALOUETTE-MONO-1 hash qualification (2026-11-16)

## Scope

This records the first full default and MGIS suite runs on branch
`audit/physics-identity` after the physics-identity, checkpoint-metadata,
run-manifest and CLI slices. It is a same-machine, same-toolchain result, not a
CI matrix. The main pore-migration working tree was not modified.

## Result

First run, before the byte-pin gate was made toolchain-aware:

| Tree | Configuration | Serial | MPI | Total |
|---|---|---|---:|---:|---:|
| Default | Release, Python ON, MGIS OFF | 169/170 | 88/88 | **257/258** |
| MGIS | Release, Python ON, MGIS ON | 177/178 | 92/92 | **269/270** |

The **only** failure in either tree was `t.monotone_schedule`, with the same
values in both:

| Value | Reference | Computed |
|---|---|---|
| IC FNV-1a | `0xde6827f8c9cb2e93` | `0x3d81f6d7d83b7500` |
| archive FNV-1a | `0x4170ce4ef95557a7` | `0x5fbafb5e32fcb6ca` |

Every other entry, including all 88/92 MPI entries, the MGIS adapter and
collective-failure checks, the frozen C ABI v1/v2 checks, the pore/fission-gas
families, the Python bindings and the manifest/identity gates, passed.

## Root cause: the byte pin is toolchain-dependent

The test source is unchanged since the reference was recorded (`5f8bd64`),
apart from comments and the explicit `FftKind::C2C` pin:

```text
git diff 5f8bd64 HEAD -- tests/test_monotone_schedule.cxx
```

shows only header/comment edits and that pin. The initial condition is built
from `splitmix64`, `std::sin`, `std::cos`, `std::tanh`, `std::sqrt` and
`std::llround`; the trajectory then runs through the compiled solver.

A verbatim copy of the generator, compiled outside the test, reproduces the
test's field exactly (mean `0.68788254757342127`, fraction
`0.91265869140625`) but changes its hash with the floating-point target:

| Compilation | IC FNV-1a |
|---|---|
| `-O3 -DNDEBUG -march=skylake-avx512 -mtune=skylake-avx512` (project flags) | `0x3d81f6d7d83b7500` |
| the same with `-ffp-contract=off` | `0x0ece1489f4c990ca` |
| recorded reference | `0xde6827f8c9cb2e93` |

The mean and second-phase fraction are identical to 17 digits in both builds,
so the difference is last-ulp arithmetic, not physics. The project's
`-march=skylake-avx512` is an INTERFACE option of the Kokkos target
(`KokkosTargets.cmake`), so the byte pin depends on the Kokkos build
architecture; GCC's default FP contraction then changes multiply-add results.
The reference hash matches neither local build, so it was recorded on a
different compiler/libm/target combination (the SLOTH-side freeze).

## Disposition

The byte-exact archive is a **same-toolchain** contract between alouette and
the SLOTH-side manager, not a portable regression pin. The test now:

- always checks the portable invariants: the initial state is reproducible
  from its parameters, the Lyapunov is non-increasing per advance, the total
  drop is non-positive, and a second full pass is byte-identical;
- records the computed and reference hashes by default, with the compiler, FMA
  availability and glibc version;
- enforces the reference hashes only when `ALOUETTE_MONOTONE_STRICT=1` is set
  on the reference environment.

No reference hash was regenerated. Strict mode still reports `MISMATCH` on
this machine, as it must; the portable checks pass. The SLOTH-side
`t.monotone_micro` memcmp is valid only when both sides share the toolchain,
which the freeze environment must state.

Post-fix rerun of the complete suites, same machine and configuration:

| Tree | Serial | MPI | Total |
|---|---:|---:|---:|
| Default | 170/170 | 88/88 | **258/258** |
| MGIS | 178/178 | 92/92 | **270/270** |

The rerun used the same command sequence; `t.monotone_schedule` reports the
hashes as `RECORDED` and passes its portable checks. The strict-mode negative
control is archived in `monotone-strict.txt` (exit 1, both hashes `MISMATCH`).

## Commands

```bash
export PATH=/home/tb263902/projects/alouette/.spack-env/view/bin:$PATH
export OMP_NUM_THREADS=1

# Default tree
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=OFF \
      -DALOUETTE_BUILD_PYTHON=ON \
      -DCMAKE_PREFIX_PATH=/home/tb263902/projects/alouette/.spack-env/view \
      -DALOUETTE_CODEGEN_PYTHON=/home/tb263902/projects/alouette/.spack-env/view/bin/python3
cmake --build build -j4
ctest --test-dir build -j4 -LE mpi --output-on-failure
ctest --test-dir build -j1 -L mpi --output-on-failure

# MGIS tree
cmake -S . -B build-mgis -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=ON \
      -DALOUETTE_BUILD_PYTHON=ON \
      -DCMAKE_PREFIX_PATH=/home/tb263902/projects/alouette/.spack-env/view \
      -DMFrontGenericInterface_DIR=/home/tb263902/projects/alouette/.spack-env/view/share/mgis/cmake \
      -DALOUETTE_CODEGEN_PYTHON=/home/tb263902/projects/alouette/.spack-env/view/bin/python3
cmake --build build-mgis -j4
ctest --test-dir build-mgis -j4 -LE mpi --output-on-failure
ctest --test-dir build-mgis -j1 -L mpi --output-on-failure
```

## Evidence limits

- The runs are on this four-physical-core box with OpenMPI 4.1.8 and the Spack
  view's Kokkos/FFTe/HDF5. The CMake-selected compiler was **GCC 11.4.0**
  (`/usr/bin/c++`), not the Spack view's GCC 13.3 that `AGENTS.md`'s older
  "measured toolchain" line names; the embedded build stamp reports 11.4.0. They
  do not establish behaviour on another MPI implementation, compiler,
  architecture or GPU.
- The default and MGIS trees were run sequentially to avoid launcher and
  timing contention; the wall times are not performance claims.
- The serial phase used CTest's `-j4`; the MPI phase used `-j1`, matching the
  repository's two-phase convention.
- The pre-existing `t.monotone_schedule` qualification is now explained; it is
  not a physics regression and not a passed byte-exact reference check on this
  machine.
