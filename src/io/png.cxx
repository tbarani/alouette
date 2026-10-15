// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file png.cxx
 * \brief The hand-written 8/16-bit grayscale PNG decoder behind
 *        read_png_gray.
 * \author Tommaso Barani
 *
 * The design authority is docs/DESIGN_VOXEL_INPUT.md section 12 (the v1.3
 * amendment); include/alouette/io/png.h is the frozen API. The decode
 * contract is transcribed here because every clause of it is a decision a
 * later "simplification" could plausibly undo, and each of the five has a
 * silent failure mode attached.
 *
 * 1. THE FILE IS READ WHOLE AND THE CHUNK STREAM IS PARSED FROM IT. The
 *    framing refusals (a declared length beyond the bytes that are actually
 *    there; trailing bytes after IEND) are decidable only against the file's
 *    real extent -- exactly as read_structure read its binary payload whole,
 *    for the same reason. Every chunk's stored CRC is verified over
 *    `type || data` BEFORE the chunk is interpreted, so a corrupted IHDR is
 *    refused at its checksum (the corrupt_crc fixture) rather than
 *    misinterpreted downstream, where the symptom would look like a
 *    different bug. A chunk length above 2^31 - 1 is refused up front, and
 *    so is a length whose declared bytes plus its four CRC bytes do not fit
 *    what remains in the file.
 *
 * 2. IDAT CHUNKS ARE CONCATENATED BEFORE INFLATING AND MUST BE CONSECUTIVE.
 *    libpng's default 8-KB chunking makes every non-trivial real file
 *    multi-IDAT, so a decoder that assumes one chunk fails falsely on
 *    exactly the files users have; zero-length IDATs are legal filler and
 *    contribute nothing. An IDAT interrupted by any other chunk is refused
 *    rather than leniently concatenated: the spec requires consecutiveness,
 *    and accepting it would decode files every encoder rejects.
 *
 * 3. THE INFLATED SIZE IS KNOWN BEFORE INFLATING, AND THE BUFFER IS ALWAYS
 *    EXACTLY IT. rowbytes is w for 8-bit and 2w for 16-bit; the buffer is
 *    `(1 + rowbytes) * height` bytes, computed from IHDR with checked size_t
 *    products (an absurd extent refuses at the product, never wraps) and
 *    allocated once, before zlib sees any input. This is what makes the
 *    reader bomb-proof: a stream cannot make this reader allocate more than
 *    the image the file itself declares -- if it tries to produce more, the
 *    buffer fills and the attempt is refused (Z_BUF_ERROR with the output
 *    exhausted); if it produces less, the stream ending early is refused
 *    (Z_STREAM_END with a shortfall). Both messages report the two sizes. A
 *    preset dictionary (Z_NEED_DICT) is refused outright because the PNG
 *    spec forbids it. Z_STREAM_END with any IDAT byte unconsumed is refused
 *    -- the file contradicting itself. The inflate handle is owned by an
 *    RAII object, so every throw path below still ends it (house rule 1).
 *
 * 4. THE FILTER FORMULAS, transcribed from the spec (and repeated from
 *    section 12 so the implementation cannot drift). Filters operate on
 *    BYTES; bpp is bytes per pixel, which is 2 for 16-bit grayscale -- the
 *    classic bug is reaching back one byte instead of one sample. All
 *    arithmetic is int (never char) and is stored back mod 256; the
 *    reconstruction is in-place and streams within the row, so
 *    `cur[x - bpp]` is already unfiltered when it is read.
 *
 * \verbatim
 * bpp = (bit_depth + 7) / 8                  // 1 (8-bit), 2 (16-bit)
 * a = (x >= bpp) ? cur[x - bpp] : 0          // same row, one sample back
 * b = (row > 0)   ? prior[x]    : 0          // prior row, same column
 * c = (row > 0 && x >= bpp) ? prior[x - bpp] : 0
 * 0 None:     Raw(x) = Filt(x)
 * 1 Sub:      Raw(x) = Filt(x) + a                        (mod 256)
 * 2 Up:       Raw(x) = Filt(x) + b                        (mod 256)
 * 3 Average:  Raw(x) = Filt(x) + ((a + b) / 2)            (mod 256)  // FLOOR
 * 4 Paeth:    p  = a + b - c                  // signed, may be negative
 *             pa = |p-a|; pb = |p-b|; pc = |p-c|
 *             Pr = (pa <= pb && pa <= pc) ? a : (pb <= pc) ? b : c
 *             Raw(x) = Filt(x) + Pr                       (mod 256)
 * \endverbatim
 *
 *    The two silent-error traps: Average is FLOOR division with int
 *    promotion (summing in byte type wraps before the divide), and Paeth's
 *    tie-breaking is normative -- the spec's exact if-chain, `pa` tested
 *    first with `<=`, never "simplified". The first row has b = c = 0; the
 *    first bpp bytes of every row have a = c = 0. 16-bit samples are
 *    big-endian and are assembled from the UNFILTERED bytes: filtering is
 *    bytewise, so the sample boundary does not exist until after the row is
 *    reconstructed.
 *
 * 5. ANCILLARY CHUNKS ARE SKIPPED, UNKNOWN CRITICAL ONES ARE NOT. A chunk
 *    type whose first letter is lowercase (bit 0x20 set) is ancillary by
 *    the spec's own encoding; refusing one would break the user's first real
 *    export, since pHYs, gAMA, tEXt, tIME and eXIf are routine. tRNS on a
 *    grayscale image falls out of the same rule as a skip: it is not an
 *    alpha image, and the map assigns meaning (D5), not the decoder. An
 *    unknown uppercase type is refused by name, because the spec says a
 *    decoder must not proceed past it.
 *
 * Geometry (the header's contract): (nx, ny, 1) voxels, spacing
 * (1, 1, 1) -- pHYs is a display hint and is deliberately not a scale --
 * row 0 is j = 0 with no flip, payload x-fastest, gray value = phase id with
 * NO renumbering (a renumbering decoder would make the gate's {0, 1}-map
 * negative control pass vacuously).
 */
#include "alouette/io/png.h"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace voxel {

namespace {

// ---- constants -----------------------------------------------------------

/// The 8-byte PNG signature: fixed by the spec, checked whole.
constexpr std::array<unsigned char, 8> kSignature = {0x89, 0x50, 0x4E, 0x47,
                                                     0x0D, 0x0A, 0x1A, 0x0A};

/// Per-chunk framing: a 4-byte big-endian length, a 4-byte type, the data,
/// then a 4-byte big-endian CRC.
constexpr std::size_t kLengthSize = 4;
constexpr std::size_t kTypeSize = 4;
constexpr std::size_t kCrcSize = 4;
constexpr std::size_t kChunkHeaderSize = kLengthSize + kTypeSize;

/// The PNG spec caps a chunk at 2^31 - 1 bytes.
constexpr std::uint32_t kMaxChunkLength = 0x7FFFFFFFu;

/// IHDR's data is exactly 13 bytes.
constexpr std::size_t kIhdrDataSize = 13;

/// The color type this reader accepts (grayscale) and the two depths.
constexpr unsigned char kColorTypeGray = 0;
constexpr unsigned char kBitDepth8 = 8;
constexpr unsigned char kBitDepth16 = 16;

/// The filter bytes the spec defines; anything above is a corrupt row.
constexpr int kMaxFilter = 4;

/// The low-byte mask of the mod-256 store.
constexpr int kByteMask = 0xFF;

/// The largest slice handed to zlib's uInt-length interface; the
/// concatenated IDAT bytes and the pre-sized buffer are fed in slices, so no
/// single zlib call can overflow its 32-bit counts.
constexpr std::size_t kZlibBlockSize = std::size_t{1} << 30;

/// The largest image extent the frozen `int` structure fields can carry.
constexpr std::uint32_t kMaxIntExtent =
    static_cast<std::uint32_t>(std::numeric_limits<int>::max());

// ---- small helpers -------------------------------------------------------

/// One big-endian 32-bit field (chunk lengths, CRCs, IHDR extents).
std::uint32_t read_be_u32(const unsigned char* bytes) {
  return (static_cast<std::uint32_t>(bytes[0]) << 24) |
         (static_cast<std::uint32_t>(bytes[1]) << 16) |
         (static_cast<std::uint32_t>(bytes[2]) << 8) |
         static_cast<std::uint32_t>(bytes[3]);
}

/// A chunk type as printable text (a corrupt type could hold control bytes,
/// and an error message must not garble the terminal).
std::string chunk_type_text(const unsigned char* type) {
  std::string text;
  text.reserve(kTypeSize);
  for (std::size_t i = 0; i < kTypeSize; ++i) {
    const unsigned char c = type[i];
    text.push_back((c >= 0x20 && c <= 0x7E) ? static_cast<char>(c) : '?');
  }
  return text;
}

/// `0x` plus 8 hex digits, for the CRC-mismatch message.
std::string hex32(std::uint32_t value) {
  std::ostringstream out;
  out << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
  return out.str();
}

/// Whether a 4-byte chunk type equals one of the spec's names.
bool chunk_is(const unsigned char* type, const char (&name)[kTypeSize + 1]) {
  for (std::size_t i = 0; i < kTypeSize; ++i) {
    if (type[i] != static_cast<unsigned char>(name[i])) {
      return false;
    }
  }
  return true;
}

/// The message prefix every refusal carries: operation, then the file.
std::string file_context(const std::string& path) {
  return "read_png_gray: " + path;
}

/// The same prefix, located at the chunk whose length field starts at
/// `offset` (byte 0 is the first signature byte).
std::string chunk_context(const std::string& context, std::size_t offset,
                          const unsigned char* type) {
  return context + ": chunk at offset " + std::to_string(offset) + " (" +
         chunk_type_text(type) + ")";
}

/// A size_t product that must not wrap: the dimensions come from the file,
/// and a wrapped count would silently under-allocate.
std::size_t checked_mul(std::size_t a, std::size_t b,
                        const std::string& where, const char* what) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
    throw std::runtime_error(where + ": " + what +
                             " overflows the address space");
  }
  return a * b;
}

/// The spec's Paeth predictor; p is signed and may be negative, and the tie
/// breaking is normative (pa is tested first, with <=).
int paeth_predictor(int a, int b, int c) {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) {
    return a;
  }
  if (pb <= pc) {
    return b;
  }
  return c;
}

/// zlib's own description of a result code, with the numeric code.
std::string zlib_message(const z_stream& stream, int result) {
  const char* const detail =
      (stream.msg != nullptr) ? stream.msg : zError(result);
  return "zlib error " + std::to_string(result) + " (" + detail + ")";
}

/// RAII owner of the zlib inflate state (house rule 1: no manual cleanup on
/// any path, including the throws).
class InflateStream {
 public:
  InflateStream() = default;
  InflateStream(const InflateStream&) = delete;
  InflateStream& operator=(const InflateStream&) = delete;
  ~InflateStream() {
    if (initialized_) {
      inflateEnd(&stream_);
    }
  }

  /// inflateInit with the RFC 1950 (zlib) wrapper the PNG spec mandates --
  /// not raw deflate, not gzip.
  void init(const std::string& context) {
    if (inflateInit(&stream_) != Z_OK) {
      throw std::runtime_error(context +
                               ": inflateInit failed (zlib could not "
                               "allocate its state)");
    }
    initialized_ = true;
  }

  /// The zlib state, for the inflate loop.
  z_stream& get() { return stream_; }

 private:
  z_stream stream_{};
  bool initialized_ = false;
};

/// Inflate the concatenated IDAT bytes into EXACTLY `expected_size` bytes.
///
/// The output buffer is allocated once, at the size IHDR implies, and zlib
/// never receives a differently sized one -- a decompression bomb cannot
/// exceed the image it declares, because the image's own size is the
/// allocation. An over-long stream stalls on the full buffer
/// (Z_BUF_ERROR with the output exhausted); a short one ends with fewer
/// bytes produced; both refusals report the two sizes.
///
/// `idat` is taken by MUTABLE reference because z_stream exposes `next_in`
/// as `Bytef*` (non-const) even though inflate never writes through it; the
/// house rule forbids const_cast, so the constness is dropped at the
/// parameter, with this comment as the record.
std::vector<unsigned char> inflate_image(std::vector<unsigned char>& idat,
                                         std::size_t expected_size,
                                         const std::string& context) {
  if (idat.empty()) {
    throw std::runtime_error(
        context + ": the IDAT chunks carry no compressed data (a PNG image "
                  "needs at least one non-empty IDAT)");
  }
  std::vector<unsigned char> raw(expected_size);
  InflateStream inflater;
  inflater.init(context);
  z_stream& stream = inflater.get();

  std::size_t in_pos = 0;   // IDAT bytes handed to zlib so far
  std::size_t out_pos = 0;  // output bytes offered to zlib so far
  std::size_t produced = 0;  // output bytes zlib actually wrote
  while (true) {
    if (stream.avail_in == 0 && in_pos < idat.size()) {
      const std::size_t span = std::min(idat.size() - in_pos, kZlibBlockSize);
      stream.next_in = idat.data() + in_pos;
      stream.avail_in = static_cast<uInt>(span);
      in_pos += span;
    }
    if (stream.avail_out == 0 && out_pos < expected_size) {
      const std::size_t span =
          std::min(expected_size - out_pos, kZlibBlockSize);
      stream.next_out = raw.data() + out_pos;
      stream.avail_out = static_cast<uInt>(span);
      out_pos += span;
    }
    const int result = inflate(&stream, Z_NO_FLUSH);
    produced = out_pos - stream.avail_out;
    if (result == Z_STREAM_END) {
      break;
    }
    if (result == Z_OK) {
      continue;
    }
    if (result == Z_NEED_DICT) {
      throw std::runtime_error(
          context +
          ": the zlib stream asks for a preset dictionary, which the PNG "
          "spec forbids");
    }
    if (result == Z_BUF_ERROR) {
      // No progress is possible: either the input is exhausted (the stream
      // is truncated) or the output buffer is full (the stream wants to
      // write past what IHDR declares). Input first -- a stream cut short
      // is a truncated stream whether or not it had already filled the
      // buffer.
      if (stream.avail_in == 0 && in_pos == idat.size()) {
        throw std::runtime_error(
            context + ": the zlib stream is truncated: it ends after " +
            std::to_string(produced) + " of the " +
            std::to_string(expected_size) + " image bytes the IHDR size "
            "implies");
      }
      if (stream.avail_out == 0) {
        throw std::runtime_error(
            context + ": the inflated data is longer than the image: the "
            "stream has not ended after the " +
            std::to_string(expected_size) +
            " bytes the IHDR size implies");
      }
      throw std::runtime_error(context + ": zlib made no progress (" +
                               zlib_message(stream, result) + ")");
    }
    if (result == Z_DATA_ERROR) {
      throw std::runtime_error(context + ": corrupt zlib stream (" +
                               zlib_message(stream, result) + ")");
    }
    throw std::runtime_error(context + ": inflate failed (" +
                             zlib_message(stream, result) + ")");
  }

  // Z_STREAM_END: no leftover input, and exactly the declared size.
  if (stream.avail_in != 0 || in_pos != idat.size()) {
    throw std::runtime_error(
        context +
        ": trailing bytes after the end of the zlib stream (the IDAT chunks "
        "hold more data than the stream consumes)");
  }
  if (produced != expected_size) {
    throw std::runtime_error(
        context + ": the zlib stream decompressed to " +
        std::to_string(produced) + " bytes; the IHDR size implies exactly " +
        std::to_string(expected_size));
  }
  return raw;
}

/// Reconstruct the raw samples IN PLACE, per the formulas transcribed in the
/// file header; `rowbytes` is the row length in BYTES and `bpp` its
/// per-pixel stride, which is 2 for 16-bit grayscale.
void unfilter_rows(std::vector<unsigned char>& raw, int height,
                   std::size_t rowbytes, std::size_t bpp,
                   const std::string& context) {
  const std::size_t stride = rowbytes + 1;  // filter byte, then the row
  const std::size_t rows = static_cast<std::size_t>(height);
  for (std::size_t y = 0; y < rows; ++y) {
    const std::size_t base = stride * y;
    const int filter = raw[base];
    if (filter > kMaxFilter) {
      throw std::runtime_error(
          context + ": invalid filter byte " + std::to_string(filter) +
          " in row " + std::to_string(y) +
          " of the inflated image data (the spec defines 0..4)");
    }
    unsigned char* const cur = raw.data() + base + 1;
    const unsigned char* prior = nullptr;
    if (y > 0) {
      prior = raw.data() + base - stride + 1;
    }
    for (std::size_t x = 0; x < rowbytes; ++x) {
      // a is the reconstructed byte one SAMPLE back (already unfiltered:
      // this loop streams in place); b and c come from the unfiltered prior
      // row. The conditionals are the spec's first-bpp-bytes/first-row
      // zero rules.
      const int a = (x >= bpp) ? static_cast<int>(cur[x - bpp]) : 0;
      const int b = (prior != nullptr) ? static_cast<int>(prior[x]) : 0;
      const int c = (prior != nullptr && x >= bpp)
                        ? static_cast<int>(prior[x - bpp])
                        : 0;
      int predictor = 0;
      if (filter == 0) {
        predictor = 0;
      } else if (filter == 1) {
        predictor = a;
      } else if (filter == 2) {
        predictor = b;
      } else if (filter == 3) {
        // INT promotion before the divide: FLOOR division of the sum, and
        // the sum must not wrap in byte type (the classic silent error).
        predictor = (a + b) / 2;
      } else {
        predictor = paeth_predictor(a, b, c);
      }
      cur[x] = static_cast<unsigned char>(
          (static_cast<int>(cur[x]) + predictor) & kByteMask);
    }
  }
}

/// The gray payload as ids, x-fastest (`p = y * nx + x`). 16-bit samples are
/// BIG-ENDIAN (the high byte is the earlier byte) and are assembled from the
/// unfiltered bytes, as the sample boundary does not exist before
/// reconstruction.
std::vector<std::uint16_t> assemble_ids(const std::vector<unsigned char>& raw,
                                        int width, int height,
                                        std::size_t rowbytes,
                                        unsigned char depth,
                                        const std::string& where) {
  const std::size_t nx = static_cast<std::size_t>(width);
  const std::size_t rows = static_cast<std::size_t>(height);
  const std::size_t stride = rowbytes + 1;
  const std::size_t count =
      checked_mul(nx, rows, where, "the voxel count");
  std::vector<std::uint16_t> ids(count);
  for (std::size_t y = 0; y < rows; ++y) {
    const unsigned char* const row = raw.data() + stride * y + 1;
    for (std::size_t x = 0; x < nx; ++x) {
      if (depth == kBitDepth8) {
        ids[y * nx + x] = static_cast<std::uint16_t>(row[x]);
      } else {
        const std::uint16_t high = static_cast<std::uint16_t>(row[2 * x]);
        const std::uint16_t low = static_cast<std::uint16_t>(row[2 * x + 1]);
        ids[y * nx + x] = static_cast<std::uint16_t>((high << 8) | low);
      }
    }
  }
  return ids;
}

}  // namespace

// ---- the reader -----------------------------------------------------------

VoxelStructure read_png_gray(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("read_png_gray: cannot open " + path +
                             " for reading");
  }
  const std::string context = file_context(path);

  // The whole file in memory: the framing refusals (a length beyond the
  // bytes that are there, trailing bytes after IEND) are decidable only
  // against the file's real extent.
  const std::istreambuf_iterator<char> first(in);
  const std::istreambuf_iterator<char> last;
  const std::vector<unsigned char> bytes(first, last);
  if (in.bad()) {
    throw std::runtime_error("read_png_gray: read error on " + path);
  }

  if (bytes.size() < kSignature.size() ||
      !std::equal(kSignature.begin(), kSignature.end(), bytes.begin())) {
    throw std::runtime_error(
        context + ": not a PNG file (the 8-byte PNG signature is missing)");
  }

  // ---- the chunk stream ---------------------------------------------------
  std::size_t offset = kSignature.size();
  bool seen_ihdr = false;
  bool seen_idat = false;
  bool idat_ended = false;
  int width = 0;
  int height = 0;
  unsigned char depth = kBitDepth8;
  std::vector<unsigned char> idat;
  while (true) {
    if (offset == bytes.size()) {
      throw std::runtime_error(
          context + ": unexpected end of file: the IEND chunk is missing");
    }
    if (bytes.size() - offset < kChunkHeaderSize) {
      throw std::runtime_error(
          context + ": truncated chunk framing at offset " +
          std::to_string(offset) +
          " (fewer than 8 bytes remain for a length and a type)");
    }
    const std::uint32_t length32 = read_be_u32(bytes.data() + offset);
    if (length32 > kMaxChunkLength) {
      throw std::runtime_error(
          context + ": the declared chunk length " +
          std::to_string(length32) +
          " exceeds the PNG limit of 2^31-1 (at offset " +
          std::to_string(offset) + ")");
    }
    const std::size_t length = length32;
    const unsigned char* const type = bytes.data() + offset + kLengthSize;
    const std::string where = chunk_context(context, offset, type);
    const std::size_t data_offset = offset + kChunkHeaderSize;
    const std::size_t remaining = bytes.size() - data_offset;
    if (length > remaining || remaining - length < kCrcSize) {
      throw std::runtime_error(
          where + ": truncated chunk: the declared length " +
          std::to_string(length) +
          " plus its 4-byte CRC does not fit the " +
          std::to_string(remaining) + " bytes remaining in the file");
    }
    const unsigned char* const data = bytes.data() + data_offset;

    // The CRC covers type || data and is checked BEFORE the chunk is
    // interpreted: a corrupted IHDR must be refused at its checksum, not
    // misread downstream.
    uLong crc = crc32(0L, Z_NULL, 0);
    crc = crc32(crc, type, static_cast<uInt>(kTypeSize));
    crc = crc32(crc, data, static_cast<uInt>(length));
    const std::uint32_t stored = read_be_u32(data + length);
    const std::uint32_t computed = static_cast<std::uint32_t>(crc);
    if (computed != stored) {
      throw std::runtime_error(where + ": CRC mismatch (stored " +
                               hex32(stored) + ", computed " +
                               hex32(computed) + ")");
    }

    // Anything other than an IDAT after the first IDAT closes the image
    // data: the spec requires the IDATs to be consecutive, and a decoder
    // that concatenates across an interruption accepts a file the encoders
    // all reject.
    if (seen_idat && !chunk_is(type, "IDAT")) {
      idat_ended = true;
    }

    if (chunk_is(type, "IHDR")) {
      if (seen_ihdr || offset != kSignature.size()) {
        throw std::runtime_error(
            where + ": IHDR must be the first chunk and appear exactly once");
      }
      if (length != kIhdrDataSize) {
        throw std::runtime_error(
            where + ": IHDR must be exactly 13 bytes of data (got " +
            std::to_string(length) + ")");
      }
      const std::uint32_t width32 = read_be_u32(data);
      const std::uint32_t height32 = read_be_u32(data + kLengthSize);
      const unsigned char gray_depth = data[8];
      const unsigned char color_type = data[9];
      const unsigned char compression = data[10];
      const unsigned char filter_method = data[11];
      const unsigned char interlace = data[12];

      if (width32 == 0 || height32 == 0) {
        throw std::runtime_error(where + ": zero extents are refused (width " +
                                 std::to_string(width32) + ", height " +
                                 std::to_string(height32) + ")");
      }
      if (width32 > kMaxIntExtent || height32 > kMaxIntExtent) {
        throw std::runtime_error(
            where + ": the image extents exceed the supported int range "
            "(width " + std::to_string(width32) + ", height " +
            std::to_string(height32) + "; the structure stores int counts)");
      }
      if (color_type != kColorTypeGray) {
        const char* kind = "an undefined color type";
        if (color_type == 2) {
          kind = "an RGB color";
        } else if (color_type == 3) {
          kind = "a palette (indexed)";
        } else if (color_type == 4) {
          kind = "a grayscale+alpha";
        } else if (color_type == 6) {
          kind = "an RGBA color";
        }
        throw std::runtime_error(
            where + ": " + kind + " image is refused (color type " +
            std::to_string(color_type) +
            "; only grayscale, color type 0, is supported -- convert the "
            "image to 8- or 16-bit grayscale first)");
      }
      if (gray_depth != kBitDepth8 && gray_depth != kBitDepth16) {
        const std::string bits = std::to_string(gray_depth);
        if (gray_depth == 1 || gray_depth == 2 || gray_depth == 4) {
          throw std::runtime_error(
              where + ": bit depth " + bits +
              " (sub-byte grayscale) is refused: rows pack several samples "
              "per byte; convert the image to 8- or 16-bit grayscale first");
        }
        throw std::runtime_error(where + ": unknown bit depth " + bits +
                                 " (only 8 or 16 is defined for grayscale)");
      }
      if (compression != 0) {
        throw std::runtime_error(
            where + ": unsupported IHDR compression method " +
            std::to_string(compression) + " (only 0, deflate, is defined)");
      }
      if (filter_method != 0) {
        throw std::runtime_error(
            where + ": unsupported IHDR filter method " +
            std::to_string(filter_method) + " (only 0 is defined)");
      }
      if (interlace > 1) {
        throw std::runtime_error(where + ": invalid interlace byte " +
                                 std::to_string(interlace) +
                                 " (0 and 1 are the defined values)");
      }
      if (interlace == 1) {
        throw std::runtime_error(
            where + ": Adam7 interlacing is not supported (the IHDR interlace "
                    "byte is 1; write a non-interlaced PNG)");
      }

      width = static_cast<int>(width32);
      height = static_cast<int>(height32);
      depth = gray_depth;
      seen_ihdr = true;
    } else if (chunk_is(type, "IDAT")) {
      if (idat_ended) {
        throw std::runtime_error(
            where + ": IDAT chunks must be consecutive (a non-IDAT chunk "
                    "interrupted the image data)");
      }
      idat.insert(idat.end(), data, data + length);
      seen_idat = true;
    } else if (chunk_is(type, "IEND")) {
      if (length != 0) {
        throw std::runtime_error(where + ": IEND must be zero-length (got " +
                                 std::to_string(length) + " bytes)");
      }
      if (data_offset + length + kCrcSize != bytes.size()) {
        throw std::runtime_error(
            where + ": trailing bytes after IEND (" +
            std::to_string(bytes.size() - (data_offset + length + kCrcSize)) +
            " bytes; a PNG ends at IEND)");
      }
      break;
    } else if (chunk_is(type, "PLTE")) {
      throw std::runtime_error(
          where + ": palette (PLTE) images are refused; convert the image to "
                  "8- or 16-bit grayscale first");
    } else if ((type[0] & 0x20u) != 0) {
      // Ancillary by the spec's first-letter rule (pHYs, gAMA, tEXt, tIME,
      // eXIf, tRNS-on-gray ...): skipped silently. Refusing these would
      // break the user's first real export.
    } else {
      throw std::runtime_error(
          where + ": unknown critical chunk '" + chunk_type_text(type) +
          "' is refused (a decoder must not proceed past one)");
    }

    offset = data_offset + length + kCrcSize;
  }

  // ---- the two named absences, and the decode -----------------------------
  if (!seen_ihdr) {
    throw std::runtime_error(context + ": the IHDR chunk is missing");
  }
  if (!seen_idat) {
    throw std::runtime_error(context +
                             ": no IDAT chunk (the image data is missing)");
  }

  // The inflated size, computed from IHDR BEFORE inflating: bytes per sample
  // from the depth, checked size_t products, so an absurd extent refuses
  // here instead of wrapping into a small allocation.
  const std::size_t sample_bytes =
      (depth == kBitDepth16) ? std::size_t{2} : std::size_t{1};
  const std::size_t rowbytes =
      checked_mul(static_cast<std::size_t>(width), sample_bytes, context,
                  "the row byte count");
  const std::size_t inflated_size =
      checked_mul(rowbytes + 1, static_cast<std::size_t>(height), context,
                  "the inflated image size");

  std::vector<unsigned char> raw = inflate_image(idat, inflated_size, context);
  unfilter_rows(raw, height, rowbytes, sample_bytes, context);
  std::vector<std::uint16_t> ids =
      assemble_ids(raw, width, height, rowbytes, depth, context);

  VoxelStructure structure;
  structure.nx = width;
  structure.ny = height;
  structure.nz = 1;
  structure.dx = 1.0;
  structure.dy = 1.0;
  structure.dz = 1.0;
  structure.scalar_name = (depth == kBitDepth16) ? "Gray16" : "Gray8";
  structure.integral = true;
  structure.ids = std::move(ids);
  return structure;
}

}  // namespace voxel
}  // namespace alouette
