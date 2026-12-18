# The grayscale-PNG fixtures (`png/`)

Provenance: `docs/DESIGN_VOXEL_INPUT.md` §12 (the v1.3 amendment — the
grayscale PNG reader). `generate.py` (PIL 10.2.0, the system Python) writes
every file here; run it only to regenerate. Two kinds of valid fixtures exist
on purpose:

* **PIL-written** files — a real encoder, so the decoder meets real files;
* **hand-authored** files whose IDATs `generate.py` builds with an independent
  Python implementation of the spec's *forward* filters — PIL's encoder
  (measured) only ever uses filters 1 and 2, so None/Average/Paeth would
  otherwise ship unexercised.

The **malformed** variants are byte-level edits of valid files (CRCs
recomputed where the file must stay coherent), so each refusal path sees a
real-looking PNG.

| fixture | content / role |
|---|---|
| `lam2d_8bit.png` | 64×64 8-bit, gray 0 for x < 32 else 255 — the m4 laminate geometry (with `--lambdas 0=1.0,255=10.0`: series 1.8181818181818181, parallel 5.5) |
| `pattern_16bit.png` | 16×8 16-bit, gray = `[0x1234,0x2345,0x3456,0x4567,0x5678][(x+2y)%5]` — nonzero high AND low bytes (a dropped high byte cannot read it); the only fixture with y-flip teeth |
| `multi_idat.png` | the laminate byte-split into three IDAT chunks (one zero-length) — the concatenation contract (real libpng files are multi-IDAT) |
| `ancillary.png` | the laminate plus pHYs + tEXt — ancillary chunks must be skipped, never refused |
| `filters_planted.png` | 12×10 8-bit, rows cycling filters 0,1,2,3,4,0,1,2,3,4; gray = (3x+5y)%7 — all five filters |
| `filters_16bit.png` | 8×6 16-bit, every row Paeth with bpp = 2 (the reach-back-one-sample teeth); gray = 0x0100+(2x+y) |
| `bw_palette.png` | 8×8 palette `P` — the palette refusal |
| `bw_1bit.png` | 8×8 1-bit — the depth refusal |
| `rgb_color.png` | 8×8 RGB — the color refusal |
| `interlaced_ihdr.png` | the laminate with IHDR interlace = 1 (CRC recomputed) — the interlacing refusal |
| `corrupt_crc.png` | the laminate with one IHDR byte flipped, CRC stale — the checksum refusal; the verifier's self-test fixture |
| `truncated.png` | the laminate cut mid-IDAT — the chunk-framing refusal |
| `truncated_zlib.png` | well-framed, CRC-consistent, stream cut short — the corrupt-zlib refusal |
| `bad_filter.png` | filter byte 5 on the first row — the invalid-filter refusal |
| `zero_extents.png` | IHDR width 0 (CRC recomputed) — the extents refusal |

The gates live in `tests/test_voxel_png.cxx` (`voxel.png_read`,
`voxel.png_thermal_cell`); the independent cross-read is
`scripts/verify_png_gray.py` (system Python + PIL — Pillow implements its own
codec, it does not link libpng, so it is a genuinely different decoder; the
script is self-tested by the check, which requires it to reject
`corrupt_crc.png`). The semantics: **gray value = phase id**, directly — a
label image stays a label image; an intensity image refuses loudly through
the ordinary unmapped-id path.
