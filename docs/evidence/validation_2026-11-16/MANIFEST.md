# Validation evidence manifest (2026-11-16)

Branch `audit/physics-identity`, based on `3c07090` plus the uncommitted
`t.monotone_schedule` toolchain-gate fix recorded in this tree. The main
pore-migration working tree was not modified.

## What was run

- **Default tree**: Release, `ALOUETTE_WITH_MGIS=OFF`, Python ON.
  First run: 169/170 serial + 88/88 MPI = 257/258; the only failure was the
  ALOUETTE-MONO-1 byte pin. Post-fix rerun: **170/170 + 88/88 = 258/258**.
- **MGIS tree**: Release, `ALOUETTE_WITH_MGIS=ON`, Python ON.
  First run: 177/178 serial + 92/92 MPI = 269/270; the same single failure.
  Post-fix rerun: **178/178 + 92/92 = 270/270**.
- **Byte-pin controls**: `monotone-default.txt` (portable checks pass, hashes
  recorded) and `monotone-strict.txt` (`ALOUETTE_MONOTONE_STRICT=1`, exit 1,
  both hashes `MISMATCH` on this toolchain).

The first-run logs are kept alongside the reruns so the failure and its
disposition are auditable; they are not deleted or overwritten. The reruns
used the same configure/build/CTest sequence. The `--output-log` files contain
failures and summaries; the passing per-test output is not retained there.
The `.txt` logs are whitespace-normalized (trailing spaces removed, trailing
blank lines collapsed) so the repository's `git diff --check` gate stays
clean; their content is otherwise verbatim.

## Workload report slice (bf9f3ac)

The source-derived workload/memory preflight was validated separately at
`bf9f3ac`:

- Targeted slice: **6/6** (`solver.workload_report`, `cli.workload_report`,
  `cli.phase_field_run`, `m8.binding_contract`, `m8.transfer_local_{1,2}`).
- Default suite: **262/262** (173 serial + 89 MPI).
- MGIS suite: **274/274** (181 serial + 93 MPI).
- Measured memory: predicted 3.762 MiB, measured 5.254 MiB, ratio 1.397;
  the lower bound and the documented envelope pass.
- Doxygen: warning-clean.

Details: `WORKLOAD_REPORT.md`.

## Anderson history slice (11f6aa4)

The circular Anderson history, preallocated scratch and allocation gate were
validated separately at `11f6aa4`:

- `anderson.history`: **pass**; no `Field` allocation after warm-up, ordering
  and bounded rank-deficient history.
- `m4.anderson`: **pass**; AA 139 / plain 942 (6.777×), λ* rel 1.439e-10.
- M4/M5/M6 family: **47/47**.
- Default suite: **263/263** (174 serial + 89 MPI).
- MGIS suite: **274/275** first run; the only failure was the timing-sensitive
  `m2.strong_scale` (np=2 speedup 1.25 < 1.3), which **passes** on a quiet
  rerun. Both logs are kept.
- Doxygen: warning-clean.

The measured conditioning decision is recorded there: a relative Gram rank
floor at 1e-12 rejected 6308 legitimate high-contrast histories in
`m4.laminate_2d` and was replaced by a backward-error check on the solved KKT
system. Details: `ANDERSON_HISTORY.md`.

## Lyapunov reduction slice (1b13b66)

The P5 packed reduction was validated at `1b13b66`:

- Targeted `lyapunov` / `m3.*` / `m8.rank_invariance_1`: **16/16**.
- Default suite: **263/263** (174 serial + 89 MPI).
- MGIS tree rebuild + `mgis.*` surface: **7/7**; the last full MGIS suite is
  the `11f6aa4` run (274/275 + quiet `m2.strong_scale` rerun), and this
  bitwise-identical change does not touch the MGIS adapter.
- Doxygen: warning-clean.

Details: `LYAPUNOV_REDUCTION.md`.

## Two-axis `.pvti` slice (5478b8e)

The two-axis mosaic writer was validated at `5478b8e`:

- Targeted output surface: **7/7** (`m2.pvti_mosaic_{1,3,4}`,
  `m2.pvti_multiaxis_np8`, `io.output_3d_{1,4}`, `io.verify_vti_script`).
- Default suite: **264/264** (174 serial + 90 MPI).
- MGIS tree rebuild + output/MGIS surface: **14/14** (the MGIS tree has 276
  tests; the last full MGIS suite is the `11f6aa4` run, 274/275 + quiet
  `m2.strong_scale` rerun).
- The real VTK reader accepts the 32x32x4 np=8 frame: 8 pieces, 4096 points,
  y piece lengths sum to 132 > 32 and z to 14 > 4 (shared layers in both
  axes).
- Doxygen: warning-clean.

Details: `PVTI_MULTIAXIS.md`.

## Files

| File | Bytes | SHA256 |
|---|---:|---|
| `default-build.txt` | 32025 | `38dd104d11878d20a994ea42bb9c401badeb6b22feccf102b4c91ec76c84cb99` |
| `default-configure.txt` | 64763 | `cad3489e880f467d5d1c18606316a481d7e41c6da8dee848698297cd00381aab` |
| `default-mpi-rerun.txt` | 11327 | `2a49fc051ac2cc1bf386ed3a9e20da23483a54585f80c5d83bf8ec29b7265e50` |
| `default-mpi.txt` | 11327 | `7684e8c4ec3fa988005ed724af28c3b758db125a7f2b68b0a47029b6d2e44606` |
| `default-rebuild.txt` | 12336 | `88da3ca697c5abfa9f6cbfadb5e746cc2c4e44b04b8c67a1dfa8c9eb077e1fb8` |
| `default-reconfigure.txt` | 63889 | `0e4ea1183eda34a65effa70da6c67e2a7250566fd3a51fb94add3e7a77c7aef5` |
| `default-serial-rerun.txt` | 20475 | `4864b246304cd9cda16471016b6e0c0a55909958981d28a334779a9d4dd385ef` |
| `default-serial.txt` | 25422 | `03bb9c6ba4fa67fac0c996731ae413966fdb269e3a61ef93accc6d9b63f011d9` |
| `mgis-build.txt` | 34472 | `8ce350c77faf02bbf8b821cb6dfac30fd1311dcbc4676e0bd3e7e92e978c9bbf` |
| `mgis-configure.txt` | 88837 | `7d212daff3c35654697349e57864b34ed457b64c02365989595f748abce70602` |
| `mgis-mpi-rerun.txt` | 11883 | `308314a49a4cc11ea0d89d6ef048702ca039adf2855cefce702dd523dd80f0ec` |
| `mgis-mpi.txt` | 11883 | `418fa7ee73ed59798bbc0b4a1ade908b66e9f9a7ec300495d88e20a8d751c3d1` |
| `mgis-rebuild.txt` | 12834 | `c8e13606aedaf8dc3c413ecf99fcf5553c6360463504c92a1ff113cc68a79359` |
| `mgis-reconfigure.txt` | 87405 | `4d25dcb5153d12eb7471c943974886fea5ad775938a53831025a05dd424216ca` |
| `mgis-serial-rerun.txt` | 21447 | `6a27d62dfca4629a4ead50063ef247de066f60b75b173304521d6c2d02a0ae5f` |
| `mgis-serial.txt` | 26399 | `b243e04786bda22c71f7072e8bff6ce1f920d5f6379735249ffc6fcc2bda6291` |
| `monotone-default.txt` | 5103 | `0ef019deb6c633a82f719c6b23f399355d9bfad3591ca2df894c8713799bdf06` |
| `monotone-strict.txt` | 4875 | `6b4288a1ae6544f57bf5d131bfca51596c5d4f3f0bc86f1935aa39c54801ce1c` |
| `REPORT.md` | 5854 | `9b6ed1aa525b776cc9c8fab080f3d1d0c1b3d17c38421dfb4fd60eed9d47bba6` |
| `WORKLOAD_REPORT.md` | 3459 | `c9a2221e4bf6f487ba44683e4c1c243514a92a4583ab204e56297c3d3a444ecb` |
| `workload-default-suite.txt` | 33349 | `c39a13d2771feec2512e43b9190d8b06fda2c4894a1ac4cf65dd70aeab976a06` |
| `workload-doxygen.txt` | 39 | `a90f0331db101683b23d9ba2f561ba4f192fba43a10fc2b0b726de759c4e38f8` |
| `workload-mgis-suite.txt` | 34932 | `fd2526d62b3f02b090b53123379bad70056f7814a1fcd7ca1effdde68ffb7e96` |
| `workload-report.txt` | 3742 | `d5ae057363fcb95d55bfb31169c9d9a419c5ac4c3f31322fc74cd513ca436aa1` |
| `workload-targeted.txt` | 962 | `e5328f89e25594c8f48df93e6eda0b05cc2334a30e529de004cb4d8d9bda12ff` |
| `ANDERSON_HISTORY.md` | 5113 | `3fdbf8a5802c03f98db68f5eef029108c4ef00fa183af3101fca74c9a1ed4e47` |
| `anderson-default-suite.txt` | 33470 | `cf130c6ce7eb494f63cd356205bb9e135c295c68205aefc9921a235e38981ccd` |
| `anderson-doxygen.txt` | 39 | `a90f0331db101683b23d9ba2f561ba4f192fba43a10fc2b0b726de759c4e38f8` |
| `anderson-history.txt` | 1934 | `1a5064245bc0124addbe97fee59eaa1498627444ce62958a4827f6933a0c54f5` |
| `anderson-m456-family.txt` | 5448 | `b0c6b0734d05a09a51d8026459e3c9ebec34a2552ca694f0aba41f569e821fb5` |
| `anderson-m4-disk.txt` | 2093 | `d6c67bdc1d1ae9c031a8db831184aa041678bcf793c1c3f5843801204bb4fcb9` |
| `anderson-mgis-strong-scale-rerun.txt` | 433 | `3cfc3e7df3e8ed2fb912399699d7a7f567364668dea6ba3a295070494fdf0cff` |
| `anderson-mgis-suite.txt` | 35414 | `81d482ec70e3e34898e201abeb4bee132d1217a84903eb1e7d8e29b4ef85d249` |
| `LYAPUNOV_REDUCTION.md` | 2571 | `8b9d5cd97eed65aec6636b079567bab03654efc612a6233c69f56c2c4df8d54c` |
| `lyapunov-default-suite.txt` | 33470 | `92aab80a6b0d5a3047c7e3d49792c68a2ef29335ad98ff767b209864ef63e698` |
| `lyapunov-doxygen.txt` | 39 | `a90f0331db101683b23d9ba2f561ba4f192fba43a10fc2b0b726de759c4e38f8` |
| `lyapunov-targeted.txt` | 2052 | `8dce57106b27f7700a018f64ead7026d2f212613cfd3801a6e811ca778069cd0` |
| `PVTI_MULTIAXIS.md` | 3369 | `584323036810d2192315255bc35faf855601c42a8bdd40e0df3d7a7608518110` |
| `pvti-default-suite.txt` | 33597 | `4bc43cfd92b047cb2a6bb3f14b014c02b56004fb78ee02d1f06ceb3659a24bf6` |
| `pvti-doxygen.txt` | 39 | `a90f0331db101683b23d9ba2f561ba4f192fba43a10fc2b0b726de759c4e38f8` |
| `pvti-mgis-targeted.txt` | 2048 | `1ee4349ce79b195c93a71ff1bcb0e09c4c3f0016a9a267d9bd9c667a2dcbec54` |
| `pvti-multiaxis-output.txt` | 3563 | `ed5c23fcadb8599104d522619baaf4f21b98001ab5ee1d92e9a7d0d17e1c1e5f` |
| `pvti-targeted.txt` | 1036 | `a010e3fab1fa5fc541269ef42faaadcdf3e6eb7833501414638119256faa42e6` |

## Environment

- Four physical cores; OpenMPI 4.1.8; HDF5 1.14.6; Kokkos/heFFTe from the
  Spack view. CMake selected `/usr/bin/c++` = **GCC 11.4.0** (the embedded
  build stamp reports 11.4.0; `AGENTS.md`'s older 13.3.0 line names the Spack
  view compiler, not this build).
- The project's `-march=skylake-avx512 -mtune=skylake-avx512` comes from the
  Kokkos target's INTERFACE options. GCC's default FP contraction is therefore
  active, which is the demonstrated cause of the byte-pin drift.
- The serial phase used `ctest -j4`; the MPI phase used `ctest -j1`, per the
  repository's two-phase convention. `OMP_NUM_THREADS=1` throughout.

## Limits

These are same-machine, same-toolchain results. They do not establish
behaviour on another MPI implementation, compiler, architecture, GPU or rank
count beyond those exercised. The ALOUETTE-MONO-1 byte contract remains
same-toolchain only; the reference hash was not regenerated.
