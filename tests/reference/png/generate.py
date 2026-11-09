#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""Generate the grayscale-PNG fixtures of tests/reference/png/.

Provenance: design note docs/DESIGN_VOXEL_INPUT.md section 12 (the v1.3
amendment). Two kinds of valid fixtures:

  * PIL-written files (PIL 10.2.0, the system Python) -- a real encoder, so
    the decoder is tested against real files;
  * hand-authored files whose IDATs are built HERE by an independent Python
    implementation of the spec's FORWARD filters (encode_row) -- so filters
    None/Sub/Up/Average/Paeth are all exercised even though PIL's encoder
    (measured) picks only {1, 2} adaptively. One 16-bit fixture carries a
    bpp = 2 filtered row (the reach-back-one-sample teeth).

The MALFORMED variants are byte-level edits of valid files (CRCs recomputed
where a coherent file is required) so each refusal path sees a real-looking
PNG. The check recomputes the expected arrays from the formulas documented
per fixture; scripts/verify_png_gray.py re-reads the valid files with PIL
for the independent cross-read. Run only to regenerate.

Fixture inventory (valid):
  lam2d_8bit.png          64x64 'L', gray = 0 if x < 32 else 255 (m4 geometry)
  pattern_16bit.png       16x8 'I;16', gray = LABELS[(x + 2*y) % 5] with
                          LABELS = [0x1234, 0x2345, 0x3456, 0x4567, 0x5678]
                          (nonzero high AND low bytes: a dropped high byte
                          cannot read this correctly)
  multi_idat.png          byte-split twin of lam2d_8bit (>= 2 IDATs, one of
                          them zero-length): must read identically
  ancillary.png           lam2d content + pHYs + tEXt chunks (must be
                          skipped, not refused)
  filters_planted.png     12x10 8-bit, hand-authored IDAT, rows cycle
                          filters 0,1,2,3,4,0,1,2,3,4; gray = (3*x + 5*y) % 7
  filters_16bit.png       8x6 16-bit, hand-authored, every row filter 4
                          (Paeth with bpp = 2); gray = 0x0100 + (2*x + y)
  bw_palette.png          8x8 palette 'P' (declared PLTE) -- a VALID PNG
                          the reader refuses (color type 3)



Malformed: bw_1bit.png (depth 1), rgb_color.png (type 2), interlaced_ihdr.png,
corrupt_crc.png, truncated.png (framing), truncated_zlib.png (framing OK,
stream short), bad_filter.png (filter byte 5), zero_extents.png (width 0).
"""
import struct
import zlib

from PIL import Image, PngImagePlugin

LABELS = [0x1234, 0x2345, 0x3456, 0x4567, 0x5678]

# ---- the spec's FORWARD filters (independent encoder) -----------------------


def paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def encode_row(raw: bytes, prior: bytes, filt: int, bpp: int) -> bytes:
    """Filt(x) = Raw(x) - predictor(Raw(x-bpp), prior...) mod 256."""
    out = bytearray(len(raw))
    for x in range(len(raw)):
        a = raw[x - bpp] if x >= bpp else 0
        b = prior[x] if prior is not None else 0
        c = prior[x - bpp] if (prior is not None and x >= bpp) else 0
        if filt == 0:
            pred = 0
        elif filt == 1:
            pred = a
        elif filt == 2:
            pred = b
        elif filt == 3:
            pred = (a + b) // 2
        elif filt == 4:
            pred = paeth(a, b, c)
        else:
            raise ValueError(filt)
        out[x] = (raw[x] - pred) & 0xFF
    return bytes(out)


def idat_from_rows(rows: list, filters: list, bpp: int) -> bytes:
    """rows: list of raw byte rows; filters: one filter byte per row."""
    stream = b""
    prior = None
    for raw, filt in zip(rows, filters):
        stream += bytes([filt]) + encode_row(raw, prior, filt, bpp)
        prior = raw
    return stream


def chunk(chunk_type: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + chunk_type + data +
            struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF))


def hand_png(width: int, height: int, depth: int, rows: list, filters: list,
             extra_pre: bytes = b"") -> bytes:
    """A complete hand-authored PNG: signature, IHDR, extras, one IDAT, IEND."""
    bpp = (depth + 7) // 8
    ihdr = struct.pack(">IIBBBBB", width, height, depth, 0, 0, 0, 0)
    stream = idat_from_rows(rows, filters, bpp)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + extra_pre +
            chunk(b"IDAT", zlib.compress(stream)) + chunk(b"IEND", b""))


# ---- valid fixtures --------------------------------------------------------


def lam2d_8bit() -> None:
    """64x64 8-bit 'L': gray 0 for x < 32, 255 else (a 50/50 laminate along x
    -- the m4.laminate_2d geometry, in gray levels)."""
    img = Image.new("L", (64, 64))
    img.putdata([0 if x < 32 else 255 for y in range(64) for x in range(64)])
    img.save("lam2d_8bit.png")


def pattern_16bit() -> None:
    """16x8 16-bit 'I;16': gray = LABELS[(x + 2*y) % 5] -- several phase ids
    with nonzero high AND low bytes (D7)."""
    values = [LABELS[(x + 2 * y) % 5] for y in range(8) for x in range(16)]
    img = Image.new("I;16", (16, 8))
    img.putdata(values)
    img.save("pattern_16bit.png")
    back = list(Image.open("pattern_16bit.png").getdata())
    assert back == values, f"PIL 16-bit round trip broken: {back[:8]}"


def multi_idat() -> None:
    """lam2d_8bit with its IDAT split into three chunks (the middle one
    zero-length): the concatenation contract's fixture. Parses the chunk
    structure properly (no hard-coded offsets: a regenerated PIL file with a
    different chunk order must not build the 'twin' from the wrong bytes)."""
    chunks = read_chunks("lam2d_8bit.png")
    out = []
    for ctype, data, _ in chunks:
        if ctype == b"IDAT":
            parts = [data[:len(data) // 3], b"", data[len(data) // 3:]]
            for part in parts:
                out.append((b"IDAT", part,
                            struct.pack(">I",
                                        zlib.crc32(b"IDAT" + part) & 0xFFFFFFFF)))
        else:
            out.append((ctype, data,
                        struct.pack(">I",
                                    zlib.crc32(ctype + data) & 0xFFFFFFFF)))
    write_chunks("multi_idat.png", out)


def ancillary() -> None:
    """lam2d content plus pHYs and tEXt: ancillary chunks must be skipped."""
    img = Image.new("L", (64, 64))
    img.putdata([0 if x < 32 else 255 for y in range(64) for x in range(64)])
    info = PngImagePlugin.PngInfo()
    info.add_text("software", "alouette fixture generator")
    img.save("ancillary.png", dpi=(300, 300), pnginfo=info)


def filters_planted() -> None:
    """12x10 8-bit, hand-authored IDAT: rows cycle filters 0..4 twice; gray =
    (3*x + 5*y) % 7."""
    rows = [bytes((3 * x + 5 * y) % 7 for x in range(12)) for y in range(10)]
    filters = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    with open("filters_planted.png", "wb") as f:
        f.write(hand_png(12, 10, 8, rows, filters))
    # Self-check: decode with PIL (an independent reader) and compare.
    got = list(Image.open("filters_planted.png").getdata())
    want = [(3 * x + 5 * y) % 7 for y in range(10) for x in range(12)]
    assert got == want, f"planted-filter fixture broken: {got[:12]}"


def filters_16bit() -> None:
    """8x6 16-bit, hand-authored: every row Paeth (bpp = 2); gray = 0x0100 +
    (2*x + y)."""
    rows = []
    for y in range(6):
        row = b""
        for x in range(8):
            v = 0x0100 + 2 * x + y
            row += struct.pack(">H", v)
        rows.append(row)
    with open("filters_16bit.png", "wb") as f:
        f.write(hand_png(8, 6, 16, rows, [4, 4, 4, 4, 4, 4]))
    got = list(Image.open("filters_16bit.png").getdata())
    want = [0x0100 + 2 * x + y for y in range(6) for x in range(8)]
    assert got == want, f"16-bit Paeth fixture broken: {got[:8]}"


def bw_palette() -> None:
    """8x8 palette 'P' with a 2-entry PLTE: the palette refusal fixture."""
    img = Image.new("P", (8, 8))
    img.putpalette([0, 0, 0, 255, 255, 255] + [0] * (256 * 3 - 6))
    img.putdata([(x + y) % 2 for y in range(8) for x in range(8)])
    img.save("bw_palette.png")


def bw_1bit() -> None:
    """8x8 1-bit '1': a genuine 1-bit file -- the refusal fixture."""
    img = Image.new("1", (8, 8))
    img.putdata([(x + y) % 2 for y in range(8) for x in range(8)])
    img.save("bw_1bit.png")


def rgb_color() -> None:
    """8x8 RGB: the color refusal fixture (convert to grayscale first)."""
    img = Image.new("RGB", (8, 8))
    img.putdata([(x * 16, y * 16, 128) for y in range(8) for x in range(8)])
    img.save("rgb_color.png")


# ---- malformed variants (byte-level edits of valid files) -------------------


def read_chunks(path: str) -> list:
    with open(path, "rb") as f:
        blob = f.read()
    assert blob[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    chunks = []
    off = 8
    while off < len(blob):
        length = struct.unpack(">I", blob[off:off + 4])[0]
        ctype = blob[off + 4:off + 8]
        data = blob[off + 8:off + 8 + length]
        crc = blob[off + 8 + length:off + 12 + length]
        chunks.append((ctype, data, crc))
        off += 12 + length
    return chunks


def write_chunks(path: str, chunks: list) -> None:
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        for ctype, data, crc in chunks:
            f.write(struct.pack(">I", len(data)) + ctype + data + crc)


def interlaced() -> None:
    """lam2d_8bit with the IHDR interlace byte set to 1 (Adam7), the IHDR
    CRC recomputed: a coherent file claiming interlacing."""
    chunks = read_chunks("lam2d_8bit.png")
    ctype, data, _ = chunks[0]
    patched = data[:12] + bytes([1])
    chunks[0] = (ctype, patched,
                 struct.pack(">I", zlib.crc32(ctype + patched) & 0xFFFFFFFF))
    write_chunks("interlaced_ihdr.png", chunks)


def corrupt_crc() -> None:
    """lam2d_8bit with one IHDR data byte flipped and the ORIGINAL CRC kept:
    a stale checksum, the classic silent-corruption shape."""
    chunks = read_chunks("lam2d_8bit.png")
    ctype, data, crc = chunks[0]
    patched = data[:4] + bytes([data[4] ^ 0x01]) + data[5:]
    chunks[0] = (ctype, patched, crc)
    write_chunks("corrupt_crc.png", chunks)


def truncated() -> None:
    """lam2d_8bit cut mid-IDAT: the chunk-FRAMING refusal."""
    with open("lam2d_8bit.png", "rb") as f:
        blob = f.read()
    with open("truncated.png", "wb") as f:
        f.write(blob[:len(blob) // 2])


def truncated_zlib() -> None:
    """Well-framed, CRC-consistent, but the deflate stream is cut short: the
    corrupt-zlib-stream refusal (distinct from the framing one)."""
    with open("lam2d_8bit.png", "rb") as f:
        blob = f.read()
    chunks = read_chunks("lam2d_8bit.png")
    out = []
    for ctype, data, _ in chunks:
        if ctype == b"IDAT":
            data = data[:max(1, len(data) // 2)]
        out.append((ctype, data,
                    struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)))
    write_chunks("truncated_zlib.png", out)
    assert len(blob) > 0


def bad_filter() -> None:
    """8x4 8-bit with filter byte 5 on the first row: the invalid-filter
    refusal (all other bytes coherent)."""
    rows = [bytes([(x + y) % 5 for x in range(8)]) for y in range(4)]
    bpp = 1
    stream = b""
    prior = None
    for y, raw in enumerate(rows):
        filt = 5 if y == 0 else 0
        stream += bytes([filt]) + encode_row(raw, prior, 0, bpp)
        prior = raw
    with open("bad_filter.png", "wb") as f:
        ihdr = struct.pack(">IIBBBBB", 8, 4, 8, 0, 0, 0, 0)
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) +
                chunk(b"IDAT", zlib.compress(stream)) + chunk(b"IEND", b""))


def zero_extents() -> None:
    """lam2d_8bit with IHDR width 0, the IHDR CRC recomputed."""
    chunks = read_chunks("lam2d_8bit.png")
    ctype, data, _ = chunks[0]
    patched = struct.pack(">I", 0) + data[4:]
    chunks[0] = (ctype, patched,
                 struct.pack(">I", zlib.crc32(ctype + patched) & 0xFFFFFFFF))
    write_chunks("zero_extents.png", chunks)


def main() -> None:
    lam2d_8bit()
    pattern_16bit()
    multi_idat()
    ancillary()
    filters_planted()
    filters_16bit()
    bw_palette()
    bw_1bit()
    rgb_color()
    interlaced()
    corrupt_crc()
    truncated()
    truncated_zlib()
    bad_filter()
    zero_extents()
    print("wrote 15 fixtures: 6 the reader accepts, 9 it refuses "
          "(4 valid PNGs it must reject: palette, 1-bit, RGB, interlace)")


if __name__ == "__main__":
    main()
