// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_voxel_read.cxx
 * \brief The voxel-reader gates: byte-level BINARY round-trip, the ASCII parser
 *        compared against it, and the Mérope format's semantics and refusals.
 * \author Tommaso Barani
 *
 * The design authority is docs/DESIGN_VOXEL_INPUT.md. Its section 2 is the
 * byte-level format spec, extracted from Mérope's source at commit 6aaaa00
 * (VTKStream.cxx / VTK_adapter.ixx): a big-endian payload whose fastest axis is
 * x, DIMENSIONS one MORE than the voxel counts, CELL_DATA the voxel count, a
 * bare BINARY FORMAT token, and `ORIGIN  0. 0. 0.` with two spaces after the
 * keyword. Every fixture here is hand-authored to those bytes in this file
 * (reviewable hex and text, not a checked-in blob), because a fixture IS the
 * file and the file has to be readable where it is used.
 *
 * One binary, three modes dispatched on argv[1] -- one ctest entry per mode:
 *
 *   read_binary       the hand-authored BINARY uint16 fixture (8x6x4 voxels),
 *                     checked for EVERYTHING exact: voxel dims, spacing
 *                     (compared with ==; the text is authored here, so there is
 *                     no tolerance to justify), the scalar name, integral, the
 *                     FULL id array against the authored pattern (not samples),
 *                     the histogram, and probes. The fixture varies along x, y
 *                     AND z and carries ids on both sides of 256, so a wrong
 *                     offset, a transpose, a byte swap or a low-byte-only read
 *                     changes the array.
 *   read_ascii        the SAME structure as ASCII, read and then compared field
 *                     by field against the BINARY read -- a mirror is not a
 *                     test until something compares them. A second ASCII
 *                     fixture uses single spaces and CRLF line endings to pin
 *                     the TOKENIZER, not the layout.
 *   merope_semantics  the format's meaning, each as an exact check or an
 *                     expect-throw negative control: the +1 node/voxel trap,
 *                     the 2D z-rule, float and double payloads, CELL_DATA == 0,
 *                     LOOKUP_TABLE presence (and any table name), ORIGIN == 0,
 *                     finite SPACING, truncated and over-long payloads, an
 *                     unknown dtype token, and an empty title line.
 *
 * Refusals are verified as THROWN (the no-silent-fallthrough rule) and the
 * message must NAME the reason. A refusal with the wrong reason is a different
 * defect wearing the same crash, and a marker-only test hides it; every
 * attempt therefore prints the reader's own words.
 */
#include "alouette/core/Runtime.h"
#include "alouette/io/voxel.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

int failures = 0;

// ---------------------------------------------------------------------------
// The authored structure: 8x6x4 voxels of MaterialId.
// ---------------------------------------------------------------------------

constexpr int kNx = 8;
constexpr int kNy = 6;
constexpr int kNz = 4;
constexpr std::size_t kVoxelCount = static_cast<std::size_t>(kNx) * kNy * kNz;
constexpr double kDx = 0.125;
constexpr double kDy = 0.25;
constexpr double kDz = 0.5;

/// The authored id pattern: id = 100 + 37*((x + 2y + 3z) mod 7).
///
/// It varies along ALL THREE axes (design note section 5 rule a: a fixture that
/// is invariant along an axis makes a wrong-offset read on that axis look
/// right), and its ids straddle 256 -- 100 (0x0064) and 137 (0x0089) below,
/// 285 (0x011D) and 322 (0x0142) above -- so a byte swap (0x1D01 / 0x4201) and
/// a reader that only takes the payload's low byte both change the array. Ids
/// 1 and 2 would hide the second defect; 0 and 0x0101 would hide the first.
///
/// \param x Fastest voxel index.
/// \param y Middle voxel index.
/// \param z Slowest voxel index.
/// \return The id the payload holds at (x, y, z).
std::uint16_t expected_id(int x, int y, int z) {
  const int residue = (x + 2 * y + 3 * z) % 7;
  return static_cast<std::uint16_t>(100 + 37 * residue);
}

/// The authored histogram, DERIVED rather than recorded.
///
/// Each of the 24 (y, z) rows holds 8 consecutive residues, so per row the
/// row's own residue is hit twice (x = 0 and x = 7) and the others once. The
/// row bases are 2y + 3z; residues 2, 3 and 6 occur among those 24 bases four
/// times each, the rest three times, giving 24 + 4 = 28 for ids 174, 211, 322
/// and 24 + 3 = 27 for ids 100, 137, 248, 285.
constexpr int kHistogram[7] = {27, 27, 28, 28, 27, 27, 28};

// ---------------------------------------------------------------------------
// Printing and gating helpers (the house gold-sample style: computed vs
// reference in the same line, and the full-array result rather than a sample).
// ---------------------------------------------------------------------------

/// Print a boolean check.
/// \param what The check's name.
/// \param ok The outcome.
void check_true(const char* what, bool ok) {
  std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/// Print an exact integer comparison.
/// \param what The check's name.
/// \param got The computed value.
/// \param want The reference value.
void check_int(const char* what, long long got, long long want) {
  const bool ok = got == want;
  std::printf("  %-48s computed=%-16lld reference=%-16lld %s\n", what, got,
              want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

/// Print an EXACT double comparison. Exactness is the point wherever this is
/// used: the text (or the bytes) were authored in this file, so the parse must
/// reproduce the value bit for bit -- no tolerance is being justified here.
/// \param what The check's name.
/// \param got The computed value.
/// \param want The reference value.
void check_double_exact(const char* what, double got, double want) {
  const bool ok = got == want;
  std::printf("  %-48s computed=%-22.17g reference=%-22.17g %s\n", what, got,
              want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

/// One read attempt: whether it succeeded, and either way what the reader said.
struct ReadAttempt {
  bool ok = false;                                ///< true: the read returned.
  std::string message;                            ///< e.what() when it threw.
  alouette::voxel::VoxelStructure structure;      ///< valid when ok.
};

/// Run read_structure and capture both outcomes.
/// \param path The fixture to read.
/// \return The attempt.
ReadAttempt read_attempt(const std::string& path) {
  ReadAttempt a;
  try {
    a.structure = alouette::voxel::read_structure(path);
    a.ok = true;
  } catch (const std::exception& e) {
    a.message = e.what();
  }
  return a;
}

/// Gate a read that MUST succeed.
/// \param a The attempt.
/// \param what The check's name.
/// \return true when the read succeeded.
bool require_read(const ReadAttempt& a, const char* what) {
  std::printf("  READ    %-60s %s\n", what, a.ok ? "ok" : "FAIL");
  if (!a.ok) {
    std::printf("            threw: %s\n", a.message.c_str());
    ++failures;
  }
  return a.ok;
}

/// Gate a read that MUST throw, with a message that names the reason.
///
/// At least one of `reasons` must appear in the thrown message; the reader's
/// own words are printed either way, so a refusal for the WRONG reason is
/// visible instead of being counted as a pass. The fixture's own PATH is
/// stripped before matching: every message names the file, and a fixture
/// named `..._spacing_zero.vtk` would otherwise satisfy a `spacing` search
/// with the reader having said nothing about the spacing at all.
/// \param a The attempt.
/// \param path The fixture's path (stripped from the message before matching).
/// \param what The check's name.
/// \param reasons Acceptable spellings of the reason.
/// \return true when the read was refused for a named reason.
bool require_refusal(const ReadAttempt& a, const std::string& path,
                     const char* what,
                     std::initializer_list<const char*> reasons) {
  std::string message = a.message;
  for (std::size_t at = message.find(path); at != std::string::npos;
       at = message.find(path)) {
    message.erase(at, path.size());
  }
  bool named = false;
  for (const char* r : reasons) {
    if (message.find(r) != std::string::npos) {
      named = true;
      break;
    }
  }
  const bool ok = (!a.ok) && named;
  std::printf("  REFUSED %-59s %s\n", what, ok ? "ok" : "FAIL");
  std::printf("            reason=%s message=\"%s\"\n",
              named ? "named" : "NOT NAMED",
              a.ok ? "(the file was ACCEPTED)" : a.message.c_str());
  if (!ok) {
    ++failures;
  }
  return ok;
}

// ---------------------------------------------------------------------------
// Fixture authoring. Every file below is written by this test, next to the
// ctest working directory, with a name unique to this test; none of them is
// shared with another test.
// ---------------------------------------------------------------------------

/// Write a byte string to a fixture path.
/// \param path The file to create.
/// \param bytes The exact contents.
/// \return true on success.
bool write_file(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    std::fprintf(stderr, "FAIL: cannot create fixture %s\n", path.c_str());
    ++failures;
    return false;
  }
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  out.close();
  if (!out) {
    std::fprintf(stderr, "FAIL: cannot write fixture %s\n", path.c_str());
    ++failures;
    return false;
  }
  return true;
}

/// Delete one fixture (so a rerun never reads a stale file).
/// \param path The fixture path.
void remove_file(const std::string& path) { std::remove(path.c_str()); }

/// Big-endian encoding of a uint16 -- the payload's byte order (design note
/// section 2.3: VTK legacy binary, and Mérope byte-swaps on little-endian
/// hosts).
/// \param v The value.
/// \return Its two big-endian bytes.
std::string bytes_16be(std::uint16_t v) {
  std::string s;
  s.push_back(static_cast<char>((v >> 8) & 0xFFu));
  s.push_back(static_cast<char>(v & 0xFFu));
  return s;
}

/// Big-endian encoding of a uint32 (the bit pattern of a float payload).
/// \param v The value.
/// \return Its four big-endian bytes.
std::string bytes_32be(std::uint32_t v) {
  std::string s;
  for (int shift = 24; shift >= 0; shift -= 8) {
    s.push_back(static_cast<char>((v >> shift) & 0xFFu));
  }
  return s;
}

/// Big-endian encoding of a uint64 (the bit pattern of a double payload).
/// \param v The value.
/// \return Its eight big-endian bytes.
std::string bytes_64be(std::uint64_t v) {
  std::string s;
  for (int shift = 56; shift >= 0; shift -= 8) {
    s.push_back(static_cast<char>((v >> shift) & 0xFFu));
  }
  return s;
}

/// The VTK-legacy header as Mérope's writer emits it (design note section 2).
///
/// Every field is overridable so each malformed fixture deviates in exactly one
/// visible way; the defaults reproduce the writer byte for byte, including the
/// bare `BINARY` FORMAT token (VTKStream.cxx:13-21) and the two spaces after
/// ORIGIN (VTKStream.cxx:56, hence the leading space in `origin`). The reader
/// tokenizes, so the extra space is convention rather than syntax -- and the
/// CRLF fixture in the read_ascii mode deviates from it deliberately.
struct Header {
  std::string magic = "# vtk DataFile Version 4.0";
  std::string title = "alouette voxel fixture";
  std::string format = "BINARY";
  std::string dataset = "STRUCTURED_POINTS";
  std::string dimensions = "9 7 5";
  std::string origin = " 0. 0. 0.";  ///< leading space: the writer's two-space form
  std::string spacing = "0.125 0.25 0.5";
  std::string cell_data = "192";
  std::string scalar_name = "MaterialId";
  std::string dtype = "unsigned_short";
  bool lookup_line = true;           ///< false for the missing-LOOKUP_TABLE fixture
  std::string table = "default";
  std::string eol = "\n";            ///< "\r\n" for the tokenizer fixture
};

/// Render a header, token by token (never a byte match: the reader tokenizes).
/// \param h The header fields.
/// \return The header text, ending at the newline the payload starts after.
std::string header_text(const Header& h) {
  std::string s = h.magic + h.eol;
  s += h.title + h.eol;
  s += h.format + h.eol;
  s += "DATASET " + h.dataset + h.eol;
  s += "DIMENSIONS " + h.dimensions + h.eol;
  s += "ORIGIN " + h.origin + h.eol;
  s += "SPACING " + h.spacing + h.eol;
  s += "CELL_DATA " + h.cell_data + h.eol;
  s += "SCALARS " + h.scalar_name + " " + h.dtype + h.eol;
  if (h.lookup_line) {
    s += "LOOKUP_TABLE " + h.table + h.eol;
  }
  return s;
}

/// The fixture's 384 payload bytes, hand-authored.
///
/// Provenance: the byte-level format of docs/DESIGN_VOXEL_INPUT.md section 2,
/// extracted from Mérope at commit 6aaaa00 (VTKStream.cxx writes BINARY, emits
/// DIMENSIONS = voxels + 1 and CELL_DATA = voxels, and loops i fastest, j, k
/// outermost, VTKStream.ixx:106-110; VTK_adapter.ixx:59-60 starts the payload
/// at the byte after LOOKUP_TABLE's newline). Big-endian uint16 x-fastest C
/// order, so the file drops into the (Nz, Ny, Nx) Field layout with no
/// transpose.
///
/// The values encode `id(x, y, z) = 100 + 37*((x + 2y + 3z) mod 7)` over an
/// 8x6x4 voxel grid, one 16-byte line per (y, z) row with x fastest -- exactly
/// the writer's loop order, so a transposed or wrong-offset reader fails the
/// full-array comparison. `0x01 0x1D` (285) and `0x01 0x42` (322) carry a
/// non-zero high byte, `0x00 0x64` (100) a zero one: a byte swap yields
/// 0x1D01/0x4201 and a low-byte-only read yields 29/66, both wrong everywhere.
const unsigned char kIdsBigEndian[2 * kVoxelCount] = {
    // z=0 y=0: ids 100, 137, 174, 211, 248, 285, 322, 100
    0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64,
    // z=0 y=1: ids 174, 211, 248, 285, 322, 100, 137, 174
    0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE,
    // z=0 y=2: ids 248, 285, 322, 100, 137, 174, 211, 248
    0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8,
    // z=0 y=3: ids 322, 100, 137, 174, 211, 248, 285, 322
    0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42,
    // z=0 y=4: ids 137, 174, 211, 248, 285, 322, 100, 137
    0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89,
    // z=0 y=5: ids 211, 248, 285, 322, 100, 137, 174, 211
    0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3,
    // z=1 y=0: ids 211, 248, 285, 322, 100, 137, 174, 211
    0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3,
    // z=1 y=1: ids 285, 322, 100, 137, 174, 211, 248, 285
    0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D,
    // z=1 y=2: ids 100, 137, 174, 211, 248, 285, 322, 100
    0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64,
    // z=1 y=3: ids 174, 211, 248, 285, 322, 100, 137, 174
    0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE,
    // z=1 y=4: ids 248, 285, 322, 100, 137, 174, 211, 248
    0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8,
    // z=1 y=5: ids 322, 100, 137, 174, 211, 248, 285, 322
    0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42,
    // z=2 y=0: ids 322, 100, 137, 174, 211, 248, 285, 322
    0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42,
    // z=2 y=1: ids 137, 174, 211, 248, 285, 322, 100, 137
    0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89,
    // z=2 y=2: ids 211, 248, 285, 322, 100, 137, 174, 211
    0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3,
    // z=2 y=3: ids 285, 322, 100, 137, 174, 211, 248, 285
    0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D,
    // z=2 y=4: ids 100, 137, 174, 211, 248, 285, 322, 100
    0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64,
    // z=2 y=5: ids 174, 211, 248, 285, 322, 100, 137, 174
    0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE,
    // z=3 y=0: ids 174, 211, 248, 285, 322, 100, 137, 174
    0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE,
    // z=3 y=1: ids 248, 285, 322, 100, 137, 174, 211, 248
    0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8,
    // z=3 y=2: ids 322, 100, 137, 174, 211, 248, 285, 322
    0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42,
    // z=3 y=3: ids 137, 174, 211, 248, 285, 322, 100, 137
    0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89,
    // z=3 y=4: ids 211, 248, 285, 322, 100, 137, 174, 211
    0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3,
    // z=3 y=5: ids 285, 322, 100, 137, 174, 211, 248, 285
    0x01, 0x1D, 0x01, 0x42, 0x00, 0x64, 0x00, 0x89, 0x00, 0xAE, 0x00, 0xD3, 0x00, 0xF8, 0x01, 0x1D,
};

static_assert(sizeof(kIdsBigEndian) == 2 * kVoxelCount,
              "the fixture is two bytes per voxel");

/// The authored literal bytes as a byte string.
/// \return The 384 payload bytes.
std::string authored_binary_payload() {
  std::string s;
  s.reserve(sizeof(kIdsBigEndian));
  for (unsigned char b : kIdsBigEndian) {
    s.push_back(static_cast<char>(b));
  }
  return s;
}

/// The same ids as ASCII text, one (y, z) row per line, x fastest, ending at
/// the last value: the reader only counts TOKENS after the last one, so the
/// file must not carry a trailing token -- that refusal (an ASCII payload
/// "longer than CELL_DATA") is the negative control's job, not the fixture's.
/// \param eol The line ending to use ("\n" or "\r\n").
/// \return The payload text.
std::string authored_ascii_payload(const std::string& eol) {
  std::string s;
  bool first_row = true;
  for (int z = 0; z < kNz; ++z) {
    for (int y = 0; y < kNy; ++y) {
      if (!first_row) {
        s += eol;
      }
      first_row = false;
      for (int x = 0; x < kNx; ++x) {
        if (x != 0) {
          s += ' ';
        }
        s += std::to_string(expected_id(x, y, z));
      }
    }
  }
  return s;
}

/// `n` consecutive ids as a big-endian payload, for the fixtures whose defect
/// is in the header (so the payload itself must be well-formed).
/// \param n The number of ids.
/// \param first The first id.
/// \return The 2n bytes.
std::string ascending_payload(std::size_t n, std::uint16_t first = 0) {
  std::string s;
  for (std::size_t i = 0; i < n; ++i) {
    s += bytes_16be(static_cast<std::uint16_t>(first + i));
  }
  return s;
}

// ---------------------------------------------------------------------------
// The comparisons. The full array is compared at EVERY position -- a sample
// would let a single wrong voxel through, and a wrong voxel is a wrong
// microstructure.
// ---------------------------------------------------------------------------

/// Compare the whole read id array against the authored pattern.
/// \param label Which read this is.
/// \param ids The read payload.
void check_full_id_array(const char* label,
                         const std::vector<std::uint16_t>& ids) {
  const std::size_t n = std::min(ids.size(), kVoxelCount);
  std::size_t matched = 0;
  bool any_bad = false;
  std::size_t first_bad = 0;
  std::uint16_t bad_got = 0;
  std::uint16_t bad_want = 0;
  for (std::size_t p = 0; p < n; ++p) {
    const int x = static_cast<int>(p % kNx);
    const int y = static_cast<int>((p / kNx) % kNy);
    const int z = static_cast<int>(p / (static_cast<std::size_t>(kNx) * kNy));
    const std::uint16_t want = expected_id(x, y, z);
    if (ids[p] == want) {
      ++matched;
    } else if (!any_bad) {
      any_bad = true;
      first_bad = p;
      bad_got = ids[p];
      bad_want = want;
    }
  }
  const bool ok = ids.size() == kVoxelCount && matched == kVoxelCount;
  if (ok) {
    std::printf("  FULL-ARRAY %-42s %zu/%zu ids match (every position compared)\n",
                label, matched, kVoxelCount);
  } else {
    std::printf("  FULL-ARRAY %-42s FAIL: size=%zu, %zu/%zu match; first "
                "mismatch p=%zu (x=%d y=%d z=%d) computed=%u reference=%u\n",
                label, ids.size(), matched, kVoxelCount, first_bad,
                static_cast<int>(first_bad % kNx),
                static_cast<int>((first_bad / kNx) % kNy),
                static_cast<int>(first_bad /
                                 (static_cast<std::size_t>(kNx) * kNy)),
                static_cast<unsigned>(bad_got),
                static_cast<unsigned>(bad_want));
    ++failures;
  }
}

/// Compare a whole read id array against `first + p` (the small fixtures whose
/// pattern is just an ascending ramp).
/// \param label Which read this is.
/// \param ids The read payload.
/// \param first The first id.
void check_ascending_ids(const char* label,
                         const std::vector<std::uint16_t>& ids,
                         std::uint16_t first) {
  std::size_t matched = 0;
  for (std::size_t p = 0; p < ids.size(); ++p) {
    if (ids[p] == static_cast<std::uint16_t>(first + p)) {
      ++matched;
    }
  }
  const bool ok = matched == ids.size() && !ids.empty();
  if (ok) {
    std::printf("  FULL-ARRAY %-42s %zu/%zu ids match (every position compared)\n",
                label, matched, ids.size());
  } else {
    std::printf("  FULL-ARRAY %-42s FAIL: %zu/%zu match\n", label, matched,
                ids.size());
    ++failures;
  }
}

/// Print and gate the ids' histogram against the derived reference.
/// \param label Which read this is.
/// \param ids The read payload.
void check_histogram(const char* label,
                     const std::vector<std::uint16_t>& ids) {
  long long counts[7] = {0, 0, 0, 0, 0, 0, 0};
  for (const std::uint16_t v : ids) {
    if (v >= 100 && (v - 100) % 37 == 0 && (v - 100) / 37 < 7) {
      ++counts[(v - 100) / 37];
    }
  }
  for (int r = 0; r < 7; ++r) {
    char what[64];
    std::snprintf(what, sizeof what, "%s histogram id %u", label,
                  static_cast<unsigned>(100 + 37 * r));
    check_int(what, counts[r], kHistogram[r]);
  }
  long long total = 0;
  for (const long long c : counts) {
    total += c;
  }
  check_int("histogram covers every voxel", total,
            static_cast<long long>(kVoxelCount));
}

/// Print one probe id at (x, y, z), computed vs authored.
/// \param ids The read payload.
/// \param x The probe's x index.
/// \param y The probe's y index.
/// \param z The probe's z index.
void check_probe(const std::vector<std::uint16_t>& ids, int x, int y, int z) {
  const std::size_t p = static_cast<std::size_t>(x) +
                        static_cast<std::size_t>(kNx) *
                            (static_cast<std::size_t>(y) +
                             static_cast<std::size_t>(kNy) * z);
  char what[64];
  std::snprintf(what, sizeof what, "probe id(%d, %d, %d)", x, y, z);
  const long long got = p < ids.size() ? static_cast<long long>(ids[p]) : -1;
  check_int(what, got, static_cast<long long>(expected_id(x, y, z)));
}

/// Print and gate a real payload, value by value, EXACTLY.
/// \param label Which read this is.
/// \param got The read values.
/// \param want The reference values.
/// \param n The reference count.
void check_values_exact(const char* label, const std::vector<double>& got,
                        const double* want, std::size_t n) {
  char what[96];
  std::snprintf(what, sizeof what, "%s: value count", label);
  check_int(what, static_cast<long long>(got.size()),
            static_cast<long long>(n));
  const std::size_t m = std::min(got.size(), n);
  for (std::size_t i = 0; i < m; ++i) {
    std::snprintf(what, sizeof what, "%s[%zu]", label, i);
    check_double_exact(what, got[i], want[i]);
  }
}

/// Evidence for design note section 5 rule a: the fixture-as-read varies along
/// every axis, so an offset or transpose bug cannot hide. The authored pattern
/// changes by +37 mod 7 at every adjacent step on every axis (the residue moves
/// by 1, 2, 3 respectively, none of them 0 mod 7), so EVERY adjacent pair must
/// differ; the reference is the number of adjacent pairs.
/// \param label Which read this is.
/// \param ids The read payload.
void check_non_degenerate(const char* label,
                          const std::vector<std::uint16_t>& ids) {
  if (ids.size() != kVoxelCount) {
    std::printf("  (non-degeneracy evidence skipped: %s has %zu ids, not %zu)\n",
                label, ids.size(), kVoxelCount);
    return;
  }
  long long xvar = 0;
  long long yvar = 0;
  long long zvar = 0;
  for (int z = 0; z < kNz; ++z) {
    for (int y = 0; y < kNy; ++y) {
      for (int x = 0; x < kNx; ++x) {
        const std::size_t p = static_cast<std::size_t>(x) +
                              static_cast<std::size_t>(kNx) *
                                  (static_cast<std::size_t>(y) +
                                   static_cast<std::size_t>(kNy) * z);
        if (x + 1 < kNx && ids[p] != ids[p + 1]) {
          ++xvar;
        }
        if (y + 1 < kNy && ids[p] != ids[p + kNx]) {
          ++yvar;
        }
        if (z + 1 < kNz &&
            ids[p] != ids[p + static_cast<std::size_t>(kNx) * kNy]) {
          ++zvar;
        }
      }
    }
  }
  char what[96];
  std::snprintf(what, sizeof what, "%s varies along x (adjacent pairs)", label);
  check_int(what, xvar, static_cast<long long>(kNx - 1) * kNy * kNz);
  std::snprintf(what, sizeof what, "%s varies along y (adjacent pairs)", label);
  check_int(what, yvar, static_cast<long long>(kNx) * (kNy - 1) * kNz);
  std::snprintf(what, sizeof what, "%s varies along z (adjacent pairs)", label);
  check_int(what, zvar, static_cast<long long>(kNx) * kNy * (kNz - 1));
}

/// The two-parser comparison: `got` must be IDENTICAL to `ref` in every field.
/// This is the check that makes the ASCII fixture more than a mirror of the
/// binary one -- same dims, same spacing (bit for bit), same name, same
/// integral flag, same full payload, same emptiness of the other payload.
/// \param got The structure under test.
/// \param ref The BINARY-read reference.
/// \param label The comparison's name.
/// \return true when every field is identical.
bool require_identical(const alouette::voxel::VoxelStructure& got,
                       const alouette::voxel::VoxelStructure& ref,
                       const char* label) {
  bool ok = true;
  const bool dims_ok = got.nx == ref.nx && got.ny == ref.ny && got.nz == ref.nz;
  const bool spacing_ok = got.dx == ref.dx && got.dy == ref.dy &&
                          got.dz == ref.dz;
  const bool name_ok = got.scalar_name == ref.scalar_name;
  const bool integral_ok = got.integral == ref.integral;
  const bool ids_ok = got.ids == ref.ids;
  const bool values_ok = got.values == ref.values;
  ok = dims_ok && spacing_ok && name_ok && integral_ok && ids_ok && values_ok;
  std::printf("  IDENTICAL [%s]\n", label);
  std::printf("    dims      computed=%dx%dx%d reference=%dx%dx%d %s\n", got.nx,
              got.ny, got.nz, ref.nx, ref.ny, ref.nz, dims_ok ? "ok" : "FAIL");
  std::printf("    spacing   computed=%.17g %.17g %.17g reference=%.17g %.17g "
              "%.17g %s\n",
              got.dx, got.dy, got.dz, ref.dx, ref.dy, ref.dz,
              spacing_ok ? "ok" : "FAIL");
  std::printf("    name      computed=\"%s\" reference=\"%s\" %s\n",
              got.scalar_name.c_str(), ref.scalar_name.c_str(),
              name_ok ? "ok" : "FAIL");
  std::printf("    integral  computed=%s reference=%s %s\n",
              got.integral ? "true" : "false", ref.integral ? "true" : "false",
              integral_ok ? "ok" : "FAIL");
  std::printf("    ids       computed=%zu reference=%zu full-array %s\n",
              got.ids.size(), ref.ids.size(),
              ids_ok ? "equal (every position compared)" : "DIFFER");
  std::printf("    values    computed=%zu reference=%zu %s\n",
              got.values.size(), ref.values.size(), values_ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
  return ok;
}

// ---------------------------------------------------------------------------
// Mode `read_binary`.
// ---------------------------------------------------------------------------

/// Write, read and fully check the hand-authored BINARY fixture.
/// \return true when every check passed.
bool run_read_binary() {
  const int before = failures;
  std::printf(
      "voxel.read_binary: hand-authored BINARY uint16 fixture, %dx%dx%d voxels\n",
      kNx, kNy, kNz);

  const std::string path = "voxel_read_binary_materialid.vtk";
  Header h;
  h.title = "alouette voxel.read_binary fixture: MaterialId, 8x6x4 voxels";
  const std::string contents = header_text(h) + authored_binary_payload();
  if (write_file(path, contents)) {
    std::printf("  fixture %s: %zu header bytes + %zu payload bytes (%zu ids)\n",
                path.c_str(), contents.size() - sizeof(kIdsBigEndian),
                sizeof(kIdsBigEndian), kVoxelCount);

    const ReadAttempt a = read_attempt(path);
    if (require_read(a, "read_structure(the binary fixture)")) {
      const alouette::voxel::VoxelStructure& s = a.structure;
      check_int("nx (VOXELS: DIMENSIONS x 9 minus 1)", s.nx, kNx);
      check_int("ny (VOXELS: DIMENSIONS y 7 minus 1)", s.ny, kNy);
      check_int("nz (VOXELS: DIMENSIONS z 5 minus 1)", s.nz, kNz);
      check_int("voxel_count()",
                static_cast<long long>(s.voxel_count()),
                static_cast<long long>(kVoxelCount));
      check_double_exact("dx (SPACING 0.125, exact ==)", s.dx, kDx);
      check_double_exact("dy (SPACING 0.25, exact ==)", s.dy, kDy);
      check_double_exact("dz (SPACING 0.5, exact ==)", s.dz, kDz);
      check_true("scalar_name == \"MaterialId\"",
                 s.scalar_name == "MaterialId");
      check_true("integral == true (unsigned_short SCALARS)", s.integral);
      check_true("values is empty (exactly one payload is populated)",
                 s.values.empty());
      check_full_id_array("binary", s.ids);
      check_histogram("binary", s.ids);
      check_probe(s.ids, 0, 0, 0);
      check_probe(s.ids, 7, 0, 0);
      check_probe(s.ids, 0, 1, 0);
      check_probe(s.ids, 0, 0, 1);
      check_probe(s.ids, 7, 5, 3);
      check_non_degenerate("binary", s.ids);
    }
  }
  remove_file(path);

  if (failures == before) {
    std::printf(
        "PASS: voxel.read_binary (byte-level BINARY fixture: dims, spacing, "
        "name, the FULL id array and its histogram)\n");
    return true;
  }
  std::fprintf(stderr, "FAIL: voxel.read_binary\n");
  return false;
}

// ---------------------------------------------------------------------------
// Mode `read_ascii`.
// ---------------------------------------------------------------------------

/// Read the same structure as ASCII and compare it, field by field, against the
/// BINARY read; a second ASCII fixture pins the tokenizer (single spaces, CRLF).
/// \return true when every check passed.
bool run_read_ascii() {
  const int before = failures;
  std::printf(
      "voxel.read_ascii: the same structure as ASCII, compared to the BINARY "
      "read\n");

  const std::string bin_path = "voxel_read_ascii_ref_binary.vtk";
  const std::string ascii_path = "voxel_read_ascii_writer_style.vtk";
  const std::string crlf_path = "voxel_read_ascii_crlf.vtk";

  Header bh;  // The BINARY ground truth: the same bytes the read_binary mode uses.
  bh.title = "alouette voxel.read_ascii reference: the read_binary fixture";

  Header wh;  // ASCII with the writer's conventions: \n and the two-space ORIGIN.
  wh.title = "alouette voxel.read_ascii fixture: ASCII, writer-style header";
  wh.format = "ASCII";

  Header ch;  // The tokenizer fixture: single spaces, integer ORIGIN tokens, CRLF.
  ch.title = "alouette voxel.read_ascii fixture: single spaces, CRLF endings";
  ch.format = "ASCII";
  ch.origin = "0 0 0";
  ch.eol = "\r\n";

  write_file(bin_path, header_text(bh) + authored_binary_payload());
  write_file(ascii_path, header_text(wh) + authored_ascii_payload("\n"));
  write_file(crlf_path, header_text(ch) + authored_ascii_payload("\r\n"));

  const ReadAttempt ref = read_attempt(bin_path);
  const ReadAttempt asc = read_attempt(ascii_path);
  const ReadAttempt crlf = read_attempt(crlf_path);
  require_read(ref, "BINARY reference (the read_binary fixture's bytes)");
  require_read(asc, "ASCII, writer-style header (\\n, two-space ORIGIN)");
  require_read(crlf, "ASCII, tokenizer fixture (single spaces, CRLF lines)");

  if (asc.ok) {
    require_identical(asc.structure, ref.structure, "ascii vs binary");
    check_full_id_array("ascii-vs-authored-pattern", asc.structure.ids);
    check_probe(asc.structure.ids, 7, 5, 3);
  }
  if (crlf.ok) {
    require_identical(crlf.structure, ref.structure, "crlf ascii vs binary");
  }

  remove_file(bin_path);
  remove_file(ascii_path);
  remove_file(crlf_path);

  if (failures == before) {
    std::printf(
        "PASS: voxel.read_ascii (two parsers on one structure: identical dims, "
        "spacing, name, integral flag and full id array; CRLF/precision "
        "tokenizing pinned)\n");
    return true;
  }
  std::fprintf(stderr, "FAIL: voxel.read_ascii\n");
  return false;
}

// ---------------------------------------------------------------------------
// Mode `merope_semantics`.
// ---------------------------------------------------------------------------

/// The format's semantics, each as an exact check or an expect-throw negative
/// control: the +1 node/voxel trap, the 2D z-rule, float/double payloads,
/// CELL_DATA == 0, LOOKUP_TABLE presence and naming, ORIGIN, SPACING validity,
/// truncated and over-long payloads, an unknown dtype, and an empty title.
/// \return true when every check passed.
bool run_merope_semantics() {
  const int before = failures;
  std::printf("voxel.merope_semantics: the format's semantics and refusals\n");

  // (a) The +1 trap. DIMENSIONS are NODE counts; a file that writes the VOXEL
  // counts instead has a payload matching a naive reading, and the cross-check
  // must refuse it. 4x3x2 nodes give 3*2*1 = 6 voxels, not CELL_DATA 24.
  {
    const std::string path = "voxel_sem_dims_are_voxels.vtk";
    Header h;
    h.title = "+1 trap: DIMENSIONS 4 3 2 are the VOXEL counts, CELL_DATA 24";
    h.dimensions = "4 3 2";
    h.cell_data = "24";
    h.spacing = "1 1 1";
    write_file(path, header_text(h) + ascending_payload(24));
    require_refusal(read_attempt(path), path,
                    "+1 trap (DIMENSIONS written as voxel counts)",
                    {"CELL_DATA", "DIMENSIONS"});
    remove_file(path);
  }

  // (b) The 2D z-rule: a 2D Mérope file carries DIMENSIONS nx+1 ny+1 1 (the 2D
  // printer delegates with nz = 0), so the voxel z-count is max(DIM_z - 1, 1).
  {
    const std::string path = "voxel_sem_2d.vtk";
    Header h;
    h.title = "2D: DIMENSIONS 6 4 1 with CELL_DATA 15";
    h.dimensions = "6 4 1";
    h.cell_data = "15";
    h.spacing = "1 1 1";
    write_file(path, header_text(h) + ascending_payload(15, 10));
    const ReadAttempt a = read_attempt(path);
    if (require_read(a, "2D file DIMENSIONS 6 4 1 -> 5x3x1 voxels")) {
      check_int("2D nx (DIMENSIONS x 6 minus 1)", a.structure.nx, 5);
      check_int("2D ny (DIMENSIONS y 4 minus 1)", a.structure.ny, 3);
      check_int("2D nz (max(DIMENSIONS z 1 - 1, 1))", a.structure.nz, 1);
      check_int("2D voxel_count()",
                static_cast<long long>(a.structure.voxel_count()), 15);
      check_double_exact("2D dx", a.structure.dx, 1.0);
      check_double_exact("2D dy", a.structure.dy, 1.0);
      check_double_exact("2D dz", a.structure.dz, 1.0);
      check_true("2D integral == true", a.structure.integral);
      check_ascending_ids("2D ids (10 + p)", a.structure.ids, 10);
    }
    remove_file(path);
  }

  // (c1) float SCALARS, BINARY. The name says MaterialId ON PURPOSE: design
  // decision D5, the dtype (not the name) selects the path. The bit patterns
  // are hand-authored IEEE-754 singles.
  {
    const std::string path = "voxel_sem_float.vtk";
    Header h;
    h.title = "float SCALARS named MaterialId (D5: the dtype selects the path)";
    h.dimensions = "4 3 1";
    h.cell_data = "6";
    h.spacing = "0.5 0.5 0.5";
    h.dtype = "float";
    const std::uint32_t bits[6] = {0x3FC00000u, 0x3E800000u, 0x40800000u,
                                   0x40200000u, 0x3E000000u, 0x41000000u};
    std::string payload;
    for (const std::uint32_t b : bits) {
      payload += bytes_32be(b);
    }
    write_file(path, header_text(h) + payload);
    const ReadAttempt a = read_attempt(path);
    if (require_read(a, "float SCALARS file (named MaterialId)")) {
      check_true("integral == false for a float SCALARS file",
                 !a.structure.integral);
      check_true("ids is empty for a real-valued structure",
                 a.structure.ids.empty());
      check_int("float nx", a.structure.nx, 3);
      check_int("float ny", a.structure.ny, 2);
      check_int("float nz", a.structure.nz, 1);
      check_true("scalar_name is carried verbatim (never interpreted)",
                 a.structure.scalar_name == "MaterialId");
      const double want[6] = {1.5, 0.25, 4.0, 2.5, 0.125, 8.0};
      check_values_exact("float values", a.structure.values, want, 6);
    }
    remove_file(path);
  }

  // (c2) double SCALARS, BINARY: the same exactness through the 8-byte path.
  {
    const std::string path = "voxel_sem_double_binary.vtk";
    Header h;
    h.title = "double SCALARS, BINARY (1.5 0.25 4.0 2.5)";
    h.dimensions = "3 3 1";
    h.cell_data = "4";
    h.spacing = "1 1 1";
    h.dtype = "double";
    h.scalar_name = "lambda";
    const std::uint64_t bits[4] = {0x3FF8000000000000ull,
                                   0x3FD0000000000000ull,
                                   0x4010000000000000ull,
                                   0x4004000000000000ull};
    std::string payload;
    for (const std::uint64_t b : bits) {
      payload += bytes_64be(b);
    }
    write_file(path, header_text(h) + payload);
    const ReadAttempt a = read_attempt(path);
    if (require_read(a, "double SCALARS file, BINARY")) {
      check_true("integral == false for a double SCALARS file",
                 !a.structure.integral);
      check_int("double nx", a.structure.nx, 2);
      check_int("double ny", a.structure.ny, 2);
      check_int("double nz", a.structure.nz, 1);
      const double want[4] = {1.5, 0.25, 4.0, 2.5};
      check_values_exact("double values", a.structure.values, want, 4);
    }
    remove_file(path);
  }

  // (c3) double SCALARS, ASCII, with the design note's section 2.5 round-trip
  // rule: 17 significant digits, the exact decimal expansion of the payload
  // double. A parser that keeps 6 digits lands on a different double.
  {
    const std::string path = "voxel_sem_double_ascii.vtk";
    Header h;
    h.title = "double SCALARS, ASCII at 17 significant digits";
    h.dimensions = "3 2 1";
    h.cell_data = "2";
    h.spacing = "1 1 1";
    h.dtype = "double";
    h.scalar_name = "lambda";
    h.format = "ASCII";
    write_file(path,
               header_text(h) + "0.10000000000000001 0.66666666666666663");
    const ReadAttempt a = read_attempt(path);
    if (require_read(a, "double SCALARS file, ASCII 17-digit round-trips")) {
      check_true("integral == false for an ASCII double file",
                 !a.structure.integral);
      const double want[2] = {0.1, 2.0 / 3.0};
      check_values_exact("ascii double values", a.structure.values, want, 2);
    }
    remove_file(path);
  }

  // (d1) CELL_DATA == 0 with an otherwise valid header: a structure with no
  // cells is not a structure, and the reader refuses the file at the count.
  {
    const std::string path = "voxel_sem_no_cells.vtk";
    Header h;
    h.title = "CELL_DATA 0 with a valid DIMENSIONS line";
    h.dimensions = "4 3 2";
    h.cell_data = "0";
    h.spacing = "1 1 1";
    write_file(path, header_text(h));
    require_refusal(read_attempt(path), path, "CELL_DATA == 0",
                    {"CELL_DATA", "cells"});
    remove_file(path);
  }

  // (d2) The note's own degenerate example: DIMENSIONS 1 1 1 gives a
  // non-positive voxel count (x: 1 - 1 = 0), refused at the cause.
  {
    const std::string path = "voxel_sem_degenerate_dims.vtk";
    Header h;
    h.title = "DIMENSIONS 1 1 1 (a non-positive voxel count)";
    h.dimensions = "1 1 1";
    h.cell_data = "0";
    h.spacing = "1 1 1";
    write_file(path, header_text(h));
    require_refusal(read_attempt(path), path,
                    "DIMENSIONS 1 1 1 (degenerate voxel count)",
                    {"non-positive", "voxel count", "CELL_DATA"});
    remove_file(path);
  }

  // (e1) The LOOKUP_TABLE line is required: the payload's boundary IS its
  // newline, so a file without the line has no defined payload start.
  {
    const std::string path = "voxel_sem_missing_lookup_table.vtk";
    Header h;
    h.title = "missing LOOKUP_TABLE line";
    h.dimensions = "4 3 1";
    h.cell_data = "6";
    h.spacing = "1 1 1";
    h.lookup_line = false;
    write_file(path, header_text(h) + ascending_payload(6));
    require_refusal(read_attempt(path), path,
                    "missing LOOKUP_TABLE line", {"LOOKUP_TABLE", "lookup"});
    remove_file(path);
  }

  // (e2) Any table name is accepted -- the writer's `default`, or anything
  // else; the name is never interpreted.
  {
    const std::string path = "voxel_sem_named_lookup_table.vtk";
    Header h;
    h.title = "LOOKUP_TABLE merope_phases (any name is accepted)";
    h.dimensions = "4 3 1";
    h.cell_data = "6";
    h.spacing = "1 1 1";
    h.table = "merope_phases";
    write_file(path, header_text(h) + ascending_payload(6, 3));
    const ReadAttempt a = read_attempt(path);
    if (require_read(a, "LOOKUP_TABLE merope_phases (non-default name)")) {
      check_int("named-table voxel_count()",
                static_cast<long long>(a.structure.voxel_count()), 6);
      check_ascending_ids("named-table ids (3 + p)", a.structure.ids, 3);
    }
    remove_file(path);
  }

  // (f1) ORIGIN 0 0 0 is accepted (Mérope writes exactly zero; integer tokens
  // are the same origin).
  {
    const std::string path = "voxel_sem_origin_zero.vtk";
    Header h;
    h.title = "ORIGIN 0 0 0 accepted";
    h.dimensions = "4 3 2";
    h.cell_data = "6";
    h.spacing = "1 2 4";
    h.origin = "0 0 0";
    write_file(path, header_text(h) + ascending_payload(6, 5));
    const ReadAttempt a = read_attempt(path);
    if (require_read(a, "ORIGIN 0 0 0")) {
      check_int("origin-zero voxel_count()",
                static_cast<long long>(a.structure.voxel_count()), 6);
      check_double_exact("origin-zero dx", a.structure.dx, 1.0);
      check_double_exact("origin-zero dy", a.structure.dy, 2.0);
      check_double_exact("origin-zero dz", a.structure.dz, 4.0);
      check_ascending_ids("origin-zero ids (5 + p)", a.structure.ids, 5);
    }
    remove_file(path);
  }

  // (f2) A non-zero ORIGIN is refused: it is not this format's meaning of
  // spacing, and silently ignoring it would shift every voxel centre.
  {
    const std::string path = "voxel_sem_origin_nonzero.vtk";
    Header h;
    h.title = "ORIGIN 1 0 0 refused";
    h.dimensions = "4 3 2";
    h.cell_data = "6";
    h.spacing = "1 2 4";
    h.origin = "1 0 0";
    write_file(path, header_text(h) + ascending_payload(6));
    require_refusal(read_attempt(path), path, "ORIGIN 1 0 0",
                    {"ORIGIN", "origin"});
    remove_file(path);
  }

  // (g) SPACING must be positive AND finite. `inf` is the sharp case: it is
  // positive, so only an isfinite check catches it; `nan` and 0 are the rest of
  // the rule.
  {
    const char* const tokens[3] = {"inf", "nan", "0"};
    const char* const names[3] = {"voxel_sem_spacing_inf.vtk",
                                  "voxel_sem_spacing_nan.vtk",
                                  "voxel_sem_spacing_zero.vtk"};
    const char* const labels[3] = {"SPACING inf (non-finite)",
                                   "SPACING nan (non-finite)",
                                   "SPACING 0 (non-positive)"};
    for (int i = 0; i < 3; ++i) {
      Header h;
      h.title = std::string("SPACING ") + tokens[i] + " 1 1";
      h.dimensions = "4 3 1";
      h.cell_data = "6";
      h.spacing = std::string(tokens[i]) + " 1 1";
      write_file(names[i], header_text(h) + ascending_payload(6));
      require_refusal(read_attempt(names[i]), names[i], labels[i],
                      {"SPACING", "spacing"});
      remove_file(names[i]);
    }
  }

  // (h) A truncated payload: CELL_DATA 6, six bytes present.
  {
    const std::string path = "voxel_sem_truncated_payload.vtk";
    Header h;
    h.title = "truncated payload: CELL_DATA 6, 3 ids present";
    h.dimensions = "4 3 2";
    h.cell_data = "6";
    h.spacing = "1 1 1";
    write_file(path, header_text(h) + ascending_payload(3));
    require_refusal(read_attempt(path), path, "truncated payload",
                    {"truncat", "payload", "short"});
    remove_file(path);
  }

  // (i) An over-long payload: trailing bytes contradict the header (Mérope's
  // own reader ignores them; we refuse).
  {
    const std::string path = "voxel_sem_overlong_payload.vtk";
    Header h;
    h.title = "over-long payload: CELL_DATA 6, 10 ids present";
    h.dimensions = "4 3 2";
    h.cell_data = "6";
    h.spacing = "1 1 1";
    write_file(path, header_text(h) + ascending_payload(10));
    require_refusal(read_attempt(path), path, "payload longer than CELL_DATA",
                    {"longer", "trailing", "extra", "leftover", "payload"});
    remove_file(path);
  }

  // (j) An unknown dtype token. The pinned set is the writer's:
  // unsigned_short, float, double.
  {
    const std::string path = "voxel_sem_unknown_dtype.vtk";
    Header h;
    h.title = "unknown SCALARS dtype: int";
    h.dimensions = "4 3 1";
    h.cell_data = "6";
    h.spacing = "1 1 1";
    h.dtype = "int";
    write_file(path, header_text(h) + ascending_payload(6));
    require_refusal(read_attempt(path), path, "unknown SCALARS dtype 'int'",
                    {"dtype", "SCALARS", "unsigned_short"});
    remove_file(path);
  }

  // (k) A title line with unusual content -- here the empty line -- is
  // accepted: the line is arbitrary (VTKStream.cxx:15-19).
  {
    const std::string path = "voxel_sem_empty_title.vtk";
    Header h;
    h.title = "";
    h.dimensions = "4 3 1";
    h.cell_data = "6";
    h.spacing = "1 1 1";
    write_file(path, header_text(h) + ascending_payload(6, 2));
    const ReadAttempt a = read_attempt(path);
    if (require_read(a, "empty title line")) {
      check_int("empty-title voxel_count()",
                static_cast<long long>(a.structure.voxel_count()), 6);
      check_ascending_ids("empty-title ids (2 + p)", a.structure.ids, 2);
    }
    remove_file(path);
  }

  if (failures == before) {
    std::printf(
        "PASS: voxel.merope_semantics (the +1 trap, the 2D z-rule, float/double "
        "payloads, and every structural refusal names its reason)\n");
    return true;
  }
  std::fprintf(stderr, "FAIL: voxel.merope_semantics\n");
  return false;
}

}  // namespace

/**
 * \brief Test entry point.
 *
 * argv[1] selects the mode -- `read_binary`, `read_ascii` or
 * `merope_semantics`, one per ctest entry -- with `all` (the default when no
 * argument is given) running the three in sequence for a manual invocation.
 * The mode words are plain tokens: Runtime::init forwards argc/argv to MPI and
 * Kokkos untouched.
 *
 * \param argc Forwarded to alouette::Runtime::init; argv[1] is the mode.
 * \param argv Forwarded likewise.
 * \return 0 on success, non-zero if any check failed (2: unknown mode).
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string mode = argc > 1 ? argv[1] : "all";
  int rc = 0;
  if (mode == "read_binary") {
    rc = run_read_binary() ? 0 : 1;
  } else if (mode == "read_ascii") {
    rc = run_read_ascii() ? 0 : 1;
  } else if (mode == "merope_semantics") {
    rc = run_merope_semantics() ? 0 : 1;
  } else if (mode == "all") {
    const bool bin_ok = run_read_binary();
    const bool ascii_ok = run_read_ascii();
    const bool sem_ok = run_merope_semantics();
    rc = (bin_ok && ascii_ok && sem_ok) ? 0 : 1;
    std::printf("voxel reader, all modes: %s\n",
                rc == 0 ? "PASS" : "FAILURES (see above)");
  } else {
    std::fprintf(stderr,
                 "usage: %s [read_binary|read_ascii|merope_semantics|all]\n",
                 argv[0]);
    rc = 2;
  }
  alouette::Runtime::finalize();
  return rc;
}
