// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file png.cxx
 * \brief libpng-backed grayscale (1/2/4/8/16-bit) and indexed-palette PNG
 *        reader behind read_png_gray.
 * \author Tommaso Barani
 */
#include "alouette/io/png.h"

#include <png.h>

#include <bit>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace voxel {

namespace {

/// Largest input PNG file size accepted (guards before reading into memory).
constexpr std::size_t kMaxPngFileBytes = 256ULL * 1024 * 1024;

/// Largest inflated/unpacked image buffer accepted (guards crafted IHDR OOM bombs).
constexpr std::size_t kMaxPngInflatedBytes = 512ULL * 1024 * 1024;

/// Largest per-chunk memory allocation allowed inside libpng (ancillary chunks).
constexpr png_alloc_size_t kMaxPngChunkMalloc = 8ULL * 1024 * 1024;

/// Largest extent representable in VoxelStructure (`int`).
constexpr png_uint_32 kMaxIntExtent =
    static_cast<png_uint_32>(std::numeric_limits<int>::max());

std::string file_context(const std::string& path) {
  return "read_png_gray: " + path;
}

bool checked_mul_no_throw(std::size_t a, std::size_t b, std::size_t& out) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

struct PngDecodeState {
  const unsigned char* data{nullptr};
  std::size_t size{0};
  std::size_t offset{0};
  bool hit_eof{false};
  bool in_idat_phase{false};
  char error_msg[512]{};

  png_structp png_ptr{nullptr};
  png_infop info_ptr{nullptr};
  png_infop end_info{nullptr};

  int width{0};
  int height{0};
  int bit_depth{0};
  int color_type{0};
  std::vector<unsigned char>* raw_pixels{nullptr};
  std::vector<png_bytep>* row_ptrs{nullptr};
};

void set_error(PngDecodeState* state, const char* msg) {
  std::snprintf(state->error_msg, sizeof(state->error_msg), "%s", msg);
}

void libpng_read_cb(png_structp png_ptr, png_bytep out, png_size_t length) {
  auto* state = static_cast<PngDecodeState*>(png_get_io_ptr(png_ptr));
  if (state == nullptr || length > state->size - state->offset) {
    if (state != nullptr) {
      state->hit_eof = true;
    }
    png_error(png_ptr, "truncated chunk data (unexpected end of file)");
  }
  std::memcpy(out, state->data + state->offset, length);
  state->offset += length;
}

void libpng_error_cb(png_structp png_ptr, png_const_charp msg) {
  auto* state = static_cast<PngDecodeState*>(png_get_error_ptr(png_ptr));
  if (state != nullptr && msg != nullptr) {
    set_error(state, msg);
  }
  png_longjmp(png_ptr, 1);
}

void libpng_warning_cb(png_structp /*png_ptr*/, png_const_charp /*msg*/) {}

class PngReadGuard {
 public:
  PngReadGuard() = default;
  PngReadGuard(const PngReadGuard&) = delete;
  PngReadGuard& operator=(const PngReadGuard&) = delete;
  ~PngReadGuard() {
    if (png_ptr != nullptr) {
      png_destroy_read_struct(&png_ptr,
                              info_ptr != nullptr ? &info_ptr : nullptr,
                              end_info != nullptr ? &end_info : nullptr);
    }
  }
  png_structp png_ptr{nullptr};
  png_infop info_ptr{nullptr};
  png_infop end_info{nullptr};
};

// Isolated C-style helper holding setjmp() with NO non-trivial C++ locals so
// libpng's longjmp cannot bypass C++ destructors.
bool libpng_decode(PngDecodeState* s) {
  if (setjmp(png_jmpbuf(s->png_ptr)) != 0) {
    return false;
  }

  png_set_read_fn(s->png_ptr, s, libpng_read_cb);
  png_set_user_limits(s->png_ptr, kMaxIntExtent, kMaxIntExtent);
  png_set_chunk_malloc_max(s->png_ptr, kMaxPngChunkMalloc);

  png_read_info(s->png_ptr, s->info_ptr);

  png_uint_32 w = 0;
  png_uint_32 h = 0;
  int bd = 0;
  int ct = 0;
  int interlace = 0;
  int compression = 0;
  int filter_method = 0;
  png_get_IHDR(s->png_ptr, s->info_ptr, &w, &h, &bd, &ct, &interlace,
               &compression, &filter_method);

  if (w == 0 || h == 0) {
    set_error(s, "zero extents are refused");
    return false;
  }
  if (w > kMaxIntExtent || h > kMaxIntExtent) {
    set_error(s, "image extents exceed supported int range");
    return false;
  }

  if (ct != PNG_COLOR_TYPE_GRAY && ct != PNG_COLOR_TYPE_PALETTE) {
    if (ct == PNG_COLOR_TYPE_RGB) {
      set_error(s, "an RGB color image is refused (color type 2); only "
                   "grayscale or indexed-palette images are supported");
    } else if (ct == PNG_COLOR_TYPE_GRAY_ALPHA) {
      set_error(s, "a grayscale+alpha color image is refused (color type 4); "
                   "only grayscale or indexed-palette images are supported");
    } else if (ct == PNG_COLOR_TYPE_RGB_ALPHA) {
      set_error(s, "an RGBA color image is refused (color type 6); only "
                   "grayscale or indexed-palette images are supported");
    } else {
      set_error(s, "unsupported PNG color type");
    }
    return false;
  }

  if (ct == PNG_COLOR_TYPE_GRAY) {
    if (bd != 1 && bd != 2 && bd != 4 && bd != 8 && bd != 16) {
      set_error(s, "unsupported grayscale bit depth");
      return false;
    }
  } else {
    if (bd != 1 && bd != 2 && bd != 4 && bd != 8) {
      set_error(s, "unsupported palette bit depth");
      return false;
    }
  }

  // OOM-bomb protection BEFORE unpacking or allocating row buffers.
  const std::size_t packed_rowbytes = png_get_rowbytes(s->png_ptr, s->info_ptr);
  std::size_t inflated_size = 0;
  if (!checked_mul_no_throw(packed_rowbytes + 1, static_cast<std::size_t>(h),
                            inflated_size) ||
      inflated_size > kMaxPngInflatedBytes) {
    set_error(s, "inflated image size exceeds maximum allowed");
    return false;
  }

  const std::size_t sample_bytes = (bd == 16) ? std::size_t{2} : std::size_t{1};
  std::size_t unpacked_rowbytes = 0;
  std::size_t unpacked_bytes = 0;
  if (!checked_mul_no_throw(static_cast<std::size_t>(w), sample_bytes,
                            unpacked_rowbytes) ||
      !checked_mul_no_throw(unpacked_rowbytes, static_cast<std::size_t>(h),
                            unpacked_bytes) ||
      unpacked_bytes > kMaxPngInflatedBytes) {
    set_error(s, "inflated unpacked image size exceeds maximum allowed");
    return false;
  }

  // Unpack 1/2/4-bit samples to 1 byte per pixel WITHOUT scaling (0..1, 0..3,
  // 0..15) and keep palette images as raw indices (0..255).
  if (bd < 8) {
    png_set_packing(s->png_ptr);
  }
  if (bd == 16 && std::endian::native == std::endian::little) {
    png_set_swap(s->png_ptr);
  }

  png_read_update_info(s->png_ptr, s->info_ptr);
  if (png_get_channels(s->png_ptr, s->info_ptr) != 1 ||
      png_get_rowbytes(s->png_ptr, s->info_ptr) != unpacked_rowbytes) {
    set_error(s, "unexpected channel count or rowbytes after PNG transforms");
    return false;
  }

  s->width = static_cast<int>(w);
  s->height = static_cast<int>(h);
  s->bit_depth = bd;
  s->color_type = ct;

  s->raw_pixels->resize(unpacked_bytes);
  s->row_ptrs->resize(static_cast<std::size_t>(h));
  for (png_uint_32 y = 0; y < h; ++y) {
    (*s->row_ptrs)[static_cast<std::size_t>(y)] =
        s->raw_pixels->data() + static_cast<std::size_t>(y) * unpacked_rowbytes;
  }

  // png_read_image handles both sequential and Adam7 interlaced passes.
  s->in_idat_phase = true;
  png_read_image(s->png_ptr, s->row_ptrs->data());
  s->in_idat_phase = false;
  png_read_end(s->png_ptr, s->end_info);
  return true;
}

}  // namespace

VoxelStructure read_png_gray(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("read_png_gray: cannot open " + path +
                             " for reading");
  }
  const std::string context = file_context(path);

  const std::ifstream::pos_type end_pos = in.tellg();
  if (end_pos < 0) {
    throw std::runtime_error(context + ": cannot determine file size");
  }
  const std::uintmax_t file_bytes = static_cast<std::uintmax_t>(end_pos);
  if (file_bytes > kMaxPngFileBytes) {
    throw std::runtime_error(
        context + ": PNG file size (" + std::to_string(file_bytes) +
        " bytes) exceeds maximum allowed (" +
        std::to_string(kMaxPngFileBytes) + " bytes)");
  }
  in.seekg(0, std::ios::beg);
  if (!in) {
    throw std::runtime_error(context + ": seek error");
  }

  std::vector<unsigned char> bytes;
  bytes.reserve(static_cast<std::size_t>(file_bytes));
  const std::istreambuf_iterator<char> first(in);
  const std::istreambuf_iterator<char> last;
  bytes.assign(first, last);
  if (in.bad()) {
    throw std::runtime_error(context + ": read error");
  }
  if (bytes.size() > kMaxPngFileBytes) {
    throw std::runtime_error(
        context + ": PNG file size (" + std::to_string(bytes.size()) +
        " bytes) exceeds maximum allowed (" +
        std::to_string(kMaxPngFileBytes) + " bytes)");
  }

  if (bytes.size() < 8 || png_sig_cmp(bytes.data(), 0, 8) != 0) {
    throw std::runtime_error(
        context + ": not a PNG file (the 8-byte PNG signature is missing)");
  }

  PngReadGuard guard;
  std::vector<unsigned char> raw_pixels;
  std::vector<png_bytep> row_ptrs;
  PngDecodeState state;
  state.data = bytes.data();
  state.size = bytes.size();
  state.offset = 0;
  state.raw_pixels = &raw_pixels;
  state.row_ptrs = &row_ptrs;

  guard.png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, &state,
                                         libpng_error_cb, libpng_warning_cb);
  if (guard.png_ptr == nullptr) {
    throw std::runtime_error(context + ": libpng failed to allocate read struct");
  }
  guard.info_ptr = png_create_info_struct(guard.png_ptr);
  guard.end_info = png_create_info_struct(guard.png_ptr);
  if (guard.info_ptr == nullptr || guard.end_info == nullptr) {
    throw std::runtime_error(context + ": libpng failed to allocate info struct");
  }
  state.png_ptr = guard.png_ptr;
  state.info_ptr = guard.info_ptr;
  state.end_info = guard.end_info;

  if (!libpng_decode(&state)) {
    std::string detail = state.error_msg[0] != '\0'
                             ? std::string(state.error_msg)
                             : std::string("unknown libpng decode error");
    if (detail == "Invalid IHDR data" && bytes.size() >= 24 &&
        std::memcmp(bytes.data() + 12, "IHDR", 4) == 0) {
      const std::uint32_t raw_w =
          (static_cast<std::uint32_t>(bytes[16]) << 24) |
          (static_cast<std::uint32_t>(bytes[17]) << 16) |
          (static_cast<std::uint32_t>(bytes[18]) << 8) |
          static_cast<std::uint32_t>(bytes[19]);
      const std::uint32_t raw_h =
          (static_cast<std::uint32_t>(bytes[20]) << 24) |
          (static_cast<std::uint32_t>(bytes[21]) << 16) |
          (static_cast<std::uint32_t>(bytes[22]) << 8) |
          static_cast<std::uint32_t>(bytes[23]);
      if (raw_w == 0 || raw_h == 0) {
        detail += " (zero extent: width and height must be positive)";
      }
    }
    if (state.in_idat_phase && !state.hit_eof) {
      throw std::runtime_error(
          context + ": zlib/deflate stream error during IDAT decode (" +
          detail + ")");
    }
    throw std::runtime_error(context + ": " + detail);
  }

  if (state.offset != bytes.size()) {
    throw std::runtime_error(
        context + ": trailing bytes after IEND (" +
        std::to_string(bytes.size() - state.offset) +
        " bytes; a PNG ends at IEND)");
  }

  const std::size_t count =
      static_cast<std::size_t>(state.width) *
      static_cast<std::size_t>(state.height);
  std::vector<std::uint16_t> ids(count);
  if (state.bit_depth == 16) {
    std::memcpy(ids.data(), raw_pixels.data(), count * sizeof(std::uint16_t));
  } else {
    for (std::size_t p = 0; p < count; ++p) {
      ids[p] = static_cast<std::uint16_t>(raw_pixels[p]);
    }
  }

  VoxelStructure structure;
  structure.nx = state.width;
  structure.ny = state.height;
  structure.nz = 1;
  structure.dx = 1.0;
  structure.dy = 1.0;
  structure.dz = 1.0;
  structure.scalar_name =
      (state.color_type == PNG_COLOR_TYPE_PALETTE ? "Palette" : "Gray") +
      std::to_string(state.bit_depth);
  structure.integral = true;
  structure.ids = std::move(ids);
  return structure;
}

}  // namespace voxel
}  // namespace alouette
