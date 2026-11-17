# MONO-1 toolchain dependence — reproducible probe

## Question

`t.monotone_schedule` failed its frozen `ALOUETTE-MONO-1` hashes:

| Quantity | Frozen reference | Computed here |
|---|---|---|
| IC FNV-1a | `0xde6827f8c9cb2e93` | `0x3d81f6d7d83b7500` |
| Archive FNV-1a | `0x4170ce4ef95557a7` | `0x5fbafb5e32fcb6ca` |

Is this a physics/solver regression, or a toolchain-dependent byte pin?

## Method

`ic_probe.cxx` is a **verbatim** copy of `build_offcritical_state`, `splitmix64`,
`unit_interval` and `fnv1a64` from `tests/test_monotone_schedule.cxx`, with the
same constants and the same arithmetic order. It hashes the four frozen states
in point order, x fastest, exactly as the test does.

Rebuild and rerun:

```bash
cd docs/evidence/pore_sloth_alignment/mono1_toolchain
/usr/bin/c++ -O3 -DNDEBUG -march=skylake-avx512 -std=c++20 \
  -o /tmp/ic_probe ic_probe.cxx && /tmp/ic_probe
```

## Result

`results.txt` is the recorded output. The mean and second-phase fraction are
identical to 17 digits in every build; only the last-ulp bytes move.

| Build | IC FNV-1a |
|---|---|
| `-O0`, `-O2`, `-O3` (generic x86-64) | `0x0ece1489f4c990ca` |
| `-O3 -march=skylake-avx512` (the Kokkos target's flags) | `0x3d81f6d7d83b7500` |
| same + `-ffp-contract=off` | `0x0ece1489f4c990ca` |
| `-march=haswell` / `x86-64-v3` | `0x3d81f6d7d83b7500` |
| `-march=skylake-avx512 -ffast-math` | `0xfb18b4f4dfd79134` |
| frozen reference | `0xde6827f8c9cb2e93` |

The project flags reproduce the suite's computed hash exactly. The switch is
**FMA contraction**, which arrives through the Kokkos target's
`-march=skylake-avx512`, not through any test code. No locally available build
reproduces the reference: this tree uses GCC 11.4.0 and glibc 2.35, and the
reference was recorded on the SLOTH-side freeze toolchain.

## Cross-checks

- `git diff 5f8bd64 HEAD -- tests/test_monotone_schedule.cxx` contains only
  comments and the explicit `FftKind::C2C` pin, which preserves the pre-flip
  default. The generator arithmetic is unchanged since the reference was
  recorded.
- The printed Lyapunov sequence `15.2109514714 -> 11.1669572011` matches the
  reference's recorded sequence to all printed digits, so the dynamics is
  unchanged.
- The same mismatch is present in the 2026-11-12 archived log, before the
  current pore-migration work.

## Disposition

The byte pin is a **same-toolchain** contract, not a portable regression pin.
`t.monotone_schedule` now always checks the portable invariants (regenerable
IC, per-advance monotone Lyapunov, non-positive total drop, second-pass byte
identity) and prints the hashes as `RECORDED`. The frozen bytes are enforced
only under `ALOUETTE_MONOTONE_STRICT=1`, which still reports both `MISMATCH`
here (the negative control). No reference value was regenerated.

The SLOTH-side `t.monotone_micro` memcmp is valid only when both sides share
the toolchain; the freeze record must state compiler, target and libm.
