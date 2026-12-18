#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file verify_png_gray.py
# \brief Re-read a grayscale PNG with PIL -- an INDEPENDENT decoder -- and dump
#        it in a canonical text form.
# \author Tommaso Barani
#
# Usage:
#   scripts/verify_png_gray.py <file.png>
#
# WHY THIS EXISTS. include/alouette/io/png.h is a HAND-WRITTEN decoder (the PNG
# chunks are parsed directly, the IDAT stream is inflated with zlib, no image
# library is linked). A hand-written decoder is only worth what an INDEPENDENT
# reader makes of the same file: PIL (Pillow) reads through libpng and its own
# C extension, so an agreement between the two readers is evidence about the
# FILE rather than one implementation's opinion of it -- the
# scripts/verify_voxel_vtk.sh discipline (two independent readers, one file,
# full-array agreement, and a verifier that is itself known to be able to
# REJECT: tests/test_voxel_png.cxx runs it on corrupt_crc.png and requires the
# rejection, because a verifier that cries wolf gets ignored).
#
# ENV-SCRUB, re-exec form. The script re-executes ITSELF under
# /usr/bin/python3 with LD_LIBRARY_PATH / PYTHONPATH / PYTHONHOME removed,
# whenever the environment is dirty or the interpreter in hand cannot import
# PIL. Rationale, measured twice in this repository: the spack view's
# LD_LIBRARY_PATH breaks the system C extensions (for VTK it read as
# "libcrypto.so.3: version `OPENSSL_3.3.0' not found"), and the spack Python
# has no PIL. verify_voxel_vtk.sh achieves the same by being a bash wrapper
# around `exec env -u ... /usr/bin/python3 -`; this file is a .py (its shebang
# is the entry point the C++ check shells out to), so it re-execs instead of
# wrapping. A marker variable makes the re-exec happen at most once; if
# /usr/bin/python3 cannot be executed at all, the script reports the PIL
# failure it actually hit rather than masking it.
#
# WHAT THIS SCRIPT DOES AND DOES NOT DO. It checks the file-level structure
# itself (signature, chunk framing, every chunk's CRC, IHDR scope: grayscale at
# 8 or 16 bits, non-interlaced, nonzero extents; IDAT concatenation; the zlib
# stream's end and its exact inflated size) and it prints PIL's own decoded
# samples. It deliberately does NOT unfilter the PNG rows: unfiltering is the
# decoder under test's job, and doing it here would make this script a second
# copy of the same understanding instead of an independent reader. A stale CRC
# or a short stream is therefore rejected by OUR own framing checks (naming the
# reason), while a wrong filter byte or a wrong sample arrives through PIL as a
# decode error or as wrong VALUES in the dump.
#
# CANONICAL OUTPUT (fixed line order, so tests can parse it):
#
#   dims <nx> <ny>          the image's width and height, from the IHDR.
#   <i> <j> <value>         one line per pixel, x-fastest (row-major): PNG row
#                           0 is j = 0 (no flip -- the reader's own
#                           orientation, docs/DESIGN_VOXEL_INPUT.md section 12).
#   PASS: <file>: <W>x<H>, <N> values
#
# Exit status: 0 on PASS, 1 on any refusal (the FAIL line names the reason),
# 2 on misuse. Values are printed as integers: the gray value IS the id, and
# the id space is the uint16 one.
import os
import struct
import sys
import zlib

_MARKER = "ALOUETTE_PNG_VERIFY_SCRUBBED"
_SCRUBBED_VARS = ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")
_SYSTEM_PYTHON = "/usr/bin/python3"


class Refusal(Exception):
    """A named refusal: not a grayscale PNG this verifier accepts."""


def _pil_importable() -> bool:
    """Whether the CURRENT interpreter can import PIL (probe only).

    :return: True when ``import PIL`` succeeds.
    """
    try:
        import PIL  # noqa: F401  (a probe: the import is the question)
        return True
    except Exception:
        return False


def _reexec_if_needed() -> None:
    """Re-exec under the system python3 with the environment scrubbed.

    Runs at most once (the marker variable), and never loops: if the re-exec
    itself fails (no /usr/bin/python3), the caller continues in the current
    interpreter and the real failure -- the PIL import -- is reported below.
    """
    if os.environ.get(_MARKER) == "1":
        return  # already re-executed once: never loop
    dirty = any(name in os.environ for name in _SCRUBBED_VARS)
    if not dirty and _pil_importable():
        return
    env = {k: v for k, v in os.environ.items() if k not in _SCRUBBED_VARS}
    env[_MARKER] = "1"
    try:
        os.execve(_SYSTEM_PYTHON,
                  [_SYSTEM_PYTHON, os.path.abspath(__file__)] + sys.argv[1:],
                  env)
    except OSError:
        return


_reexec_if_needed()

try:
    from PIL import Image
except Exception as _exc:  # the environment has no usable PIL: say so
    print("FAIL: %s: cannot import PIL (Pillow): %s"
          % (sys.argv[1] if len(sys.argv) > 1 else "<no file>", _exc))
    sys.exit(1)

SIGNATURE = b"\x89PNG\r\n\x1a\n"
# The IHDR color types this verifier refuses, by the name the refusal uses.
COLOR_TYPE_NAMES = {2: "color (RGB)", 3: "palette", 4: "grayscale+alpha",
                    6: "color (RGBA)"}


def chunks_of(blob: bytes):
    """Walk the PNG chunks with the spec's framing and CRC rules.

    :param blob: The whole file.
    :return: A list of ``(type, data)`` pairs, ending at IEND.
    :raises Refusal: On a bad signature, a truncated/over-long chunk, a CRC
        mismatch, a missing IEND, or trailing bytes after IEND.
    """
    if blob[:8] != SIGNATURE:
        raise Refusal("not a PNG file (bad signature)")
    chunks = []
    off = 8
    while off < len(blob):
        if len(blob) - off < 12:
            raise Refusal("truncated chunk framing: %d trailing byte(s) cannot "
                          "hold a chunk header" % (len(blob) - off))
        length = struct.unpack(">I", blob[off:off + 4])[0]
        if length > 0x7FFFFFFF:
            raise Refusal("chunk length %d exceeds the PNG maximum 2^31-1"
                          % length)
        if len(blob) - off - 12 < length:
            raise Refusal("truncated chunk framing: declared length %d exceeds "
                          "the remaining %d byte(s)"
                          % (length, len(blob) - off - 12))
        ctype = blob[off + 4:off + 8]
        data = blob[off + 8:off + 8 + length]
        stored = struct.unpack(">I", blob[off + 8 + length:off + 12 + length])[0]
        computed = zlib.crc32(ctype + data) & 0xFFFFFFFF
        if stored != computed:
            raise Refusal("CRC mismatch in chunk %s: stored 0x%08x, computed "
                          "0x%08x" % (ctype.decode("latin-1"), stored, computed))
        chunks.append((ctype, data))
        off += 12 + length
        if ctype == b"IEND":
            break
    if not chunks or chunks[-1][0] != b"IEND":
        raise Refusal("the file has no IEND chunk")
    if off != len(blob):
        raise Refusal("trailing bytes after IEND: %d byte(s) contradict the "
                      "file" % (len(blob) - off))
    return chunks


def check_header(chunks):
    """The IHDR scope check: grayscale, 8/16 bits, non-interlaced, nonzero.

    :param chunks: The walked chunks (see chunks_of).
    :return: ``(width, height, bit_depth)``.
    :raises Refusal: On a missing/duplicate IHDR or an out-of-scope one.
    """
    n_ihdr = sum(1 for ctype, _ in chunks if ctype == b"IHDR")
    if chunks[0][0] != b"IHDR":
        raise Refusal("the first chunk is %s, not IHDR"
                      % chunks[0][0].decode("latin-1"))
    if n_ihdr != 1:
        raise Refusal("%d IHDR chunks: the header must be unique" % n_ihdr)
    data = chunks[0][1]
    if len(data) != 13:
        raise Refusal("IHDR is %d bytes, not 13" % len(data))
    width, height, depth, color_type, comp, filt, interlace = \
        struct.unpack(">IIBBBBB", data)
    if width == 0 or height == 0:
        raise Refusal("zero extents: the IHDR declares %dx%d" % (width, height))
    if color_type != 0:
        raise Refusal("%s images are not accepted (color type %d): convert to "
                      "grayscale first"
                      % (COLOR_TYPE_NAMES.get(color_type, "unknown color type"),
                         color_type))
    if depth not in (8, 16):
        raise Refusal("bit depth %d is not supported: only 8 or 16 (convert "
                      "first)" % depth)
    if comp != 0:
        raise Refusal("compression method %d is not 0" % comp)
    if filt != 0:
        raise Refusal("filter method %d is not 0" % filt)
    if interlace != 0:
        raise Refusal("interlaced (Adam7) PNGs are not accepted (interlace "
                      "method %d): deinterlace first" % interlace)
    return width, height, depth


def inflate_idat(chunks, width, height, depth):
    """Concatenate the IDAT chunks and inflate the RFC 1950 stream.

    The decoder's own contract (docs/DESIGN_VOXEL_INPUT.md section 12) is
    restated here as this verifier's structural check: the IDATs must be
    consecutive, the stream must END (a short stream is the
    truncated_zlib.png refusal), there must be no leftover input, and the
    output must be exactly ``(1 + rowbytes) * height`` bytes.

    :param chunks: The walked chunks.
    :param width: The IHDR width.
    :param height: The IHDR height.
    :param depth: The IHDR bit depth (8 or 16).
    :return: The bytes that passed.
    :raises Refusal: On any violation, with the reason named.
    """
    idats = []
    for ctype, data in chunks:
        if ctype == b"IDAT":
            idats.append(data)
        elif ctype == b"IEND":
            break
        elif idats:
            raise Refusal("non-consecutive IDAT: chunk %s interrupts the image "
                          "data" % ctype.decode("latin-1"))
    if not idats:
        raise Refusal("no IDAT chunk")
    stream = b"".join(idats)
    rowbytes = width * (1 if depth == 8 else 2)
    expected = (1 + rowbytes) * height
    dec = zlib.decompressobj()
    try:
        raw = dec.decompress(stream)
        raw += dec.flush()
    except zlib.error as exc:
        raise Refusal("corrupt zlib stream: %s" % exc)
    if not dec.eof:
        raise Refusal("truncated zlib stream: %d of %d expected byte(s) "
                      "inflated before the stream ended" % (len(raw), expected))
    if dec.unused_data or dec.unconsumed_tail:
        raise Refusal("the zlib stream has %d trailing byte(s) after its end"
                      % (len(dec.unused_data) + len(dec.unconsumed_tail)))
    if len(raw) != expected:
        raise Refusal("inflated size %d != (1 + rowbytes) * height = %d"
                      % (len(raw), expected))
    return raw


def verify(path: str, blob: bytes) -> int:
    """The whole check: structure, IDAT, then PIL's own decoded pixels.

    :param path: The file's path (PIL re-opens it by path).
    :param blob: The whole file (for the structural checks).
    :return: 0 on PASS.
    :raises Refusal: On any named refusal.
    """
    chunks = chunks_of(blob)
    width, height, depth = check_header(chunks)
    inflate_idat(chunks, width, height, depth)

    image = Image.open(path)
    image.load()  # eager: the lazy open() only reads the header
    if image.mode not in ("L", "I", "I;16"):
        raise Refusal("PIL read the file as mode %s, not a grayscale image"
                      % image.mode)
    nx, ny = image.size
    if (nx, ny) != (width, height):
        raise Refusal("PIL's size %dx%d differs from the IHDR's %dx%d"
                      % (nx, ny, width, height))
    values = [int(v) for v in image.getdata()]
    if len(values) != nx * ny:
        raise Refusal("PIL returned %d pixel(s) for a %dx%d image"
                      % (len(values), nx, ny))

    print("dims %d %d" % (nx, ny))
    for p, value in enumerate(values):
        print("%d %d %d" % (p % nx, p // nx, value))
    print("PASS: %s: %dx%d, %d values" % (path, nx, ny, len(values)))
    return 0


def main(argv) -> int:
    """Entry point: read the file, verify it, dump it.

    :param argv: ``sys.argv`` (argv[1] is the PNG to verify).
    :return: 0 on PASS, 1 on FAIL, 2 on misuse.
    """
    if len(argv) != 2:
        print("usage: verify_png_gray.py <file.png>")
        return 2
    path = argv[1]
    try:
        with open(path, "rb") as handle:
            blob = handle.read()
    except OSError as exc:
        print("FAIL: %s: cannot read the file: %s" % (path, exc))
        return 1
    try:
        return verify(path, blob)
    except Refusal as exc:
        print("FAIL: %s: %s" % (path, exc))
        return 1
    except Exception as exc:  # PIL's own decode refusals land here
        print("FAIL: %s: PIL could not decode the file: %s: %s"
              % (path, type(exc).__name__, exc))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
