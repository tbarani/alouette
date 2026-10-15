// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_voxel_cross_read.cxx
 * \brief voxel.vtk_cross_read: one hand-authored Merope-format BINARY .vtk
 *        fixture, read by TWO independent readers -- the real VTK legacy
 *        reader (`vtkStructuredPointsReader`, through
 *        scripts/verify_voxel_vtk.sh) and alouette::voxel::read_structure --
 *        with the FULL id array, the dims and the scalar name compared.
 * \author Tommaso Barani
 *
 * WHY THIS GATE EXISTS. The voxel fixtures cannot come from Merope itself
 * (it is not buildable here: MKL, voro++, numba, a CEA-internal procedure),
 * so they are hand-authored to the byte-level spec in
 * docs/DESIGN_VOXEL_INPUT.md section 2, which was extracted from Merope's
 * writer at commit 6aaaa00 with file+line citations (design note D7). A
 * fixture authored and read by the same understanding of the format proves
 * nothing -- the house pattern is explicit about it, "a callable that
 * mirrors a kernel is not a test of the kernel until something compares
 * them". Here the independent reader is VTK's own legacy reader, run OUT of
 * process by scripts/verify_voxel_vtk.sh, and the comparison is voxel by
 * voxel over the whole array, not a sample: a permutation of the payload
 * order or a one-voxel offset must not survive.
 *
 * CASE 2 (run_real): the same three-party comparison on the file the REAL
 * Merope wrote -- tests/reference/merope_zone64/Zone.vtk, checked in with
 * its provenance README and generation script. The hand-authored fixture
 * proves the reader against the SPEC; the real file proves it against the
 * WRITER: Merope's own header bytes (the +1 DIMENSIONS, the two-space
 * ORIGIN, CELL_DATA, the big-endian payload) on a 64^3 structure, read
 * back identically by VTK and by alouette, with the file's identity (the
 * 18121 sphere voxels) pinned.
 *
 * Two traps this file is written around, both of which cost review rounds:
 *
 *   1. LEGACY STRUCTURED-POINTS VOXEL DATA IS CELL DATA. The file's
 *      DIMENSIONS are NODE counts (voxels + 1), so the payload lives in
 *      GetCellData().GetScalars(). The verify_vti.sh precedent reads POINT
 *      data and must not be copied verbatim -- GetPointData() returns an
 *      EMPTY array here, which would look like "no scalars" rather than a
 *      wrong layer (design note review catch, section 8.3).
 *   2. THE FIXTURE IS ALSO THE ENDIANNESS ORACLE (D6). VTK legacy BINARY is
 *      big-endian; a payload authored little-endian is read back
 *      byte-swapped (ids 1/2/3 -> 256/512/768), so the negative control
 *      below authors exactly that file and requires the script's dump to
 *      DISAGREE with the file's intent or to fail. The ids are
 *      non-palindromic (1 and 2 are included): a swap changes them, while
 *      0 or 0x0101 would not.
 *
 * PATH CONVENTION. The test is its own driver and shells out with
 * std::system. The script path defaults to
 * `../../scripts/verify_voxel_vtk.sh`, i.e. relative to the ctest working
 * directory (the binary dir build/tests, two levels under the repo root --
 * the AGENTS.md default build layout; every io test writes its fixtures
 * relative to that same cwd). argv[1] overrides the path, so the binary can
 * also be run by hand from the repo root with `scripts/verify_voxel_vtk.sh`.
 * State of the art in the house: tests locates binaries via argv[0]
 * (test_checkpoint.cxx) and ctest passes script paths as CMake-expanded
 * absolutes (io.verify_vti_script); this gate has to locate a repo script
 * from inside the binary, so it makes the ctest cwd the contract and prints
 * the exact command it runs.
 */
#include "alouette/core/Runtime.h"
#include "alouette/io/voxel.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

/// Voxels along x (the fast axis). Small but NON-degenerate: the design
/// note's fixture rule (section 5, rule (a)) is that a good fixture varies
/// along every axis, or a wrongly-sliced/reordered payload stays invisible.
constexpr int kNx = 4;
/// Voxels along y.
constexpr int kNy = 3;
/// Voxels along z.
constexpr int kNz = 2;
/// The voxel pitch along x, written into SPACING.
constexpr double kDx = 0.5;
/// The voxel pitch along y.
constexpr double kDy = 0.25;
/// The voxel pitch along z.
constexpr double kDz = 0.125;
/// The SCALARS name (Merope's default for id voxelizations; carried, D5).
constexpr const char* kScalarName = "MaterialId";
/// The fixture's voxel count (the file's CELL_DATA).
constexpr std::size_t kVoxels =
    static_cast<std::size_t>(kNx) * static_cast<std::size_t>(kNy) *
    static_cast<std::size_t>(kNz);

/// The script path relative to the ctest working directory (build/tests).
constexpr const char* kDefaultScript = "../../scripts/verify_voxel_vtk.sh";
/// The REAL Merope fixture (tests/reference/merope_zone64/; see its README):
/// written by Merope itself, 64^3, MaterialId, 18121 voxels of phase 1.
constexpr const char* kDefaultRealFixture =
    "../../tests/reference/merope_zone64/Zone.vtk";
/// The real fixture's x voxel count (pinned: the file is frozen; a different
/// file is a new provenance, not this one).
constexpr int kRealNx = 64;
/// The real fixture's y voxel count.
constexpr int kRealNy = 64;
/// The real fixture's z voxel count.
constexpr int kRealNz = 64;
/// The real fixture's phase-1 (sphere) voxel count, pinned from the file
/// (tests/reference/merope_zone64/README.md records the identity).
constexpr long long kRealPhase1Count = 18121;

/// The authored (big-endian) fixture and the mis-authored control.
constexpr const char* kFixtureBe = "voxel_cross_read_be.vtk";
constexpr const char* kFixtureLe = "voxel_cross_read_le.vtk";

/// Failed checks; main returns non-zero when this is non-zero.
int failures = 0;

/**
 * \brief Record one named check and print its outcome.
 * \param ok   Whether the check passed.
 * \param what Human-readable description of the check.
 */
void check(bool ok, const std::string& what) {
  std::printf("  %-70s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/**
 * \brief The id authored at one voxel.
 *
 * The strides 1/3/9 modulo 11 are pairwise distinct, so the value CHANGES
 * when any single index is incremented -- the non-degeneracy the design note
 * requires. The ids are non-palindromic (the pattern attains 1 and 2): a
 * little-endian mis-read turns id v into 256*v, so both the oracle and the
 * negative control below have teeth (D6).
 *
 * \param i Index along x (the fast axis).
 * \param j Index along y.
 * \param k Index along z (the slow axis).
 * \return The phase id at (i, j, k), in [1, 11].
 */
std::uint16_t id_at(int i, int j, int k) {
  return static_cast<std::uint16_t>(1 + ((i + 3 * j + 9 * k) % 11));
}

/**
 * \brief Serialize the fixture: the section-2 header, then the payload.
 *
 * Hand-authored to the byte-level spec of docs/DESIGN_VOXEL_INPUT.md
 * section 2, extracted from Merope's writer (GitHub MarcJos/Merope, commit
 * 6aaaa00). Every field is the writer's, with the source citation the design
 * note records:
 *
 *   - DIMENSIONS are NODE counts, one more than the voxels (VTKStream.cxx:55);
 *   - ORIGIN is zero, with the writer's double space (:56) -- readers
 *     tokenize, so it is reproduced but never byte-matched;
 *   - SPACING is the voxel pitch (:57);
 *   - CELL_DATA is the VOXEL count (:66);
 *   - the SCALARS dtype is the writer's `unsigned_short` (VTK_adapter.ixx
 *     name_type);
 *   - LOOKUP_TABLE is required by our reader (its newline defines the
 *     payload boundary);
 *   - the payload is big-endian and x-fastest: the writer's loops are
 *     `for k, for j, for i` with i innermost (VTKStream.ixx:106-110), so
 *     file position p holds voxel (p mod Nx, (p/Nx) mod Ny, p/(Nx*Ny)).
 *
 * \param little_endian false authors the format's big-endian payload; true
 *        authors the mis-authored little-endian control of design note D6.
 * \return The complete file bytes.
 */
std::string make_fixture(bool little_endian) {
  std::ostringstream header;
  header << "# vtk DataFile Version 4.0\n"
         << "hand-authored Merope-format fixture (DESIGN_VOXEL_INPUT.md s2)\n"
         << "BINARY\n"
         << "DATASET STRUCTURED_POINTS\n"
         << "DIMENSIONS " << (kNx + 1) << " " << (kNy + 1) << " " << (kNz + 1)
         << "\n"
         << "ORIGIN  0. 0. 0.\n"
         << "SPACING " << kDx << " " << kDy << " " << kDz << "\n"
         << "CELL_DATA " << kVoxels << "\n"
         << "SCALARS " << kScalarName << " unsigned_short\n"
         << "LOOKUP_TABLE default\n";
  std::string bytes = header.str();
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        const std::uint16_t v = id_at(i, j, k);
        // The two bytes in file order: most significant first for the
        // format's big-endian payload, reversed for the negative control.
        const char hi = static_cast<char>((v >> 8) & 0xFFu);
        const char lo = static_cast<char>(v & 0xFFu);
        bytes.push_back(little_endian ? lo : hi);
        bytes.push_back(little_endian ? hi : lo);
      }
    }
  }
  return bytes;
}

/**
 * \brief Write bytes to a file in binary mode.
 * \param path  Destination file.
 * \param bytes The bytes to write.
 * \return true on success.
 */
bool write_file(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    return false;
  }
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  return static_cast<bool>(out);
}

/**
 * \brief Read a text file whole (empty on failure, so failures surface as a
 *        missing dump rather than an exception inside the comparison).
 * \param path The file to read.
 * \return The file contents, or an empty string.
 */
std::string read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return std::string();
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

/**
 * \brief Run scripts/verify_voxel_vtk.sh on one fixture, capturing its
 *        streams to files so the dump can be parsed and also printed.
 *
 * std::system returns a wait status; 0 is success (the same contract
 * tests/test_checkpoint.cxx uses for its mpirun launches). The stdout/stderr
 * split matters: VTK prints warnings and errors on stderr, and mixing them
 * into the dump would make the canonical form unparseable.
 *
 * \param script      Path to verify_voxel_vtk.sh.
 * \param fixture     The .vtk to verify.
 * \param stdout_path File capturing the canonical dump.
 * \param stderr_path File capturing VTK's diagnostics.
 * \return The wait status (0 == the script printed PASS and exited 0).
 */
int run_script(const std::string& script, const std::string& fixture,
               const std::string& stdout_path, const std::string& stderr_path) {
  const std::string cmd = "\"" + script + "\" \"" + fixture + "\" > \"" +
                          stdout_path + "\" 2> \"" + stderr_path + "\"";
  std::printf("  $ %s\n", cmd.c_str());
  return std::system(cmd.c_str());
}

/// The parsed canonical dump of scripts/verify_voxel_vtk.sh.
struct VtkDump {
  int nx = 0;                     ///< Voxel count along x (dims line 1).
  int ny = 0;                     ///< Voxel count along y.
  int nz = 0;                     ///< Voxel count along z.
  std::string scalar_name;        ///< The SCALARS name (line 2).
  std::vector<int> ijk;           ///< 3 entries per voxel, dump order.
  std::vector<long long> values;  ///< One value per voxel, dump order.
  std::string verdict;            ///< The trailing PASS/FAIL line.
  bool parsed = false;            ///< The dump parsed up to a verdict line.
};

/**
 * \brief Parse the script's canonical text form.
 *
 * The grammar is the script's contract: `dims nx ny nz`, `scalars name`, one
 * `<i> <j> <k> <value>` line per voxel (x-fastest), then a PASS/FAIL line.
 * Any deviation is a parse failure (`parsed == false`), never a guess.
 *
 * \param text The stdout of scripts/verify_voxel_vtk.sh.
 * \return The parsed dump; `parsed == false` when the text does not match.
 */
VtkDump parse_dump(const std::string& text) {
  VtkDump dump;
  std::istringstream in(text);
  std::string line;
  if (!std::getline(in, line) || line.rfind("dims ", 0) != 0) {
    return dump;
  }
  {
    std::istringstream dims(line.substr(5));
    if (!(dims >> dump.nx >> dump.ny >> dump.nz)) {
      return dump;
    }
  }
  if (!std::getline(in, line) || line.rfind("scalars ", 0) != 0) {
    return dump;
  }
  dump.scalar_name = line.substr(8);
  while (std::getline(in, line)) {
    if (line.rfind("PASS", 0) == 0 || line.rfind("FAIL", 0) == 0) {
      dump.verdict = line;
      break;
    }
    std::istringstream voxel(line);
    int i = 0;
    int j = 0;
    int k = 0;
    long long v = 0;
    if (!(voxel >> i >> j >> k >> v)) {
      return VtkDump();  // a line that is neither a voxel nor a verdict
    }
    dump.ijk.push_back(i);
    dump.ijk.push_back(j);
    dump.ijk.push_back(k);
    dump.values.push_back(v);
  }
  dump.parsed = !dump.verdict.empty();
  return dump;
}

/**
 * \brief Decode a dump order index p into the voxel (i, j, k) it must name.
 *
 * The dump iterates the cell array in file order, and the format's contract
 * is x-fastest (design note 2.3), so p -> (p mod Nx, (p/Nx) mod Ny,
 * p/(Nx*Ny)). Comparing these decoded coordinates, not just the values, is
 * what makes a permuted dump detectable.
 *
 * \param p The dump order index.
 * \param i OUT: index along x.
 * \param j OUT: index along y.
 * \param k OUT: index along z.
 */
void decode(std::size_t p, int& i, int& j, int& k) {
  i = static_cast<int>(p % static_cast<std::size_t>(kNx));
  j = static_cast<int>((p / static_cast<std::size_t>(kNx)) %
                       static_cast<std::size_t>(kNy));
  k = static_cast<int>(p / (static_cast<std::size_t>(kNx) *
                            static_cast<std::size_t>(kNy)));
}

/**
 * \brief The test body: author, read with both readers, compare, and run the
 *        endianness negative control.
 *
 * \param script Path to scripts/verify_voxel_vtk.sh.
 * \return 0 when every check passed, 1 otherwise.
 */
int run(const std::string& script) {
  const std::string dump_be = "voxel_cross_read_be.dump.txt";
  const std::string err_be = "voxel_cross_read_be.err.txt";
  const std::string dump_le = "voxel_cross_read_le.dump.txt";
  const std::string err_le = "voxel_cross_read_le.err.txt";

  std::printf("voxel.vtk_cross_read: two independent readers on one file\n");
  std::printf("  fixture: %dx%dx%d voxels, dx/dy/dz = %g/%g/%g, SCALARS %s, "
              "BINARY big-endian\n",
              kNx, kNy, kNz, kDx, kDy, kDz, kScalarName);

  // ---- (a) author the fixture in-test --------------------------------------
  const bool wrote_be = write_file(kFixtureBe, make_fixture(false));
  const bool wrote_le = write_file(kFixtureLe, make_fixture(true));
  check(wrote_be && wrote_le, "authored the fixture and its mis-authored "
                              "control in the test cwd");

  // The authored pattern must have the properties the design note requires,
  // or the full-array comparison below could pass vacuously.
  bool varies = true;
  bool has_1_2 = false;
  for (int k = 0; k < kNz; ++k) {
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        const std::uint16_t v = id_at(i, j, k);
        if (v == 1 || v == 2) {
          has_1_2 = true;
        }
        if (i + 1 < kNx && id_at(i + 1, j, k) == v) {
          varies = false;
        }
        if (j + 1 < kNy && id_at(i, j + 1, k) == v) {
          varies = false;
        }
        if (k + 1 < kNz && id_at(i, j, k + 1) == v) {
          varies = false;
        }
      }
    }
  }
  check(varies, "the authored ids vary along every axis (non-degenerate)");
  check(has_1_2, "the authored ids include 1 and 2 (non-palindromic, D6)");

  // ---- (d) alouette's own reader -------------------------------------------
  alouette::voxel::VoxelStructure s;
  bool read_ok = true;
  std::string read_error;
  try {
    s = alouette::voxel::read_structure(kFixtureBe);
  } catch (const std::exception& e) {
    read_ok = false;
    read_error = e.what();
  }
  check(read_ok, "alouette::voxel::read_structure accepts the fixture");
  if (!read_ok) {
    std::fprintf(stderr, "  read_structure threw: %s\n", read_error.c_str());
    return 1;
  }
  std::printf("  alouette: nx=%d ny=%d nz=%d dx=%.17g dy=%.17g dz=%.17g "
              "scalar_name=\"%s\" integral=%s n=%zu\n",
              s.nx, s.ny, s.nz, s.dx, s.dy, s.dz, s.scalar_name.c_str(),
              s.integral ? "yes" : "no", s.voxel_count());

  check(s.nx == kNx && s.ny == kNy && s.nz == kNz, "alouette dims == 4x3x2");
  check(s.dx == kDx && s.dy == kDy && s.dz == kDz,
        "alouette spacing == the file's SPACING (exact)");
  check(s.scalar_name == kScalarName, "alouette scalar name == MaterialId");
  check(s.integral && s.ids.size() == kVoxels && s.values.empty(),
        "alouette payload: uint16 ids, full length, no real values");

  // ---- (b) the independent reader, out of process ---------------------------
  const int status_be = run_script(script, kFixtureBe, dump_be, err_be);
  const std::string text_be = read_text(dump_be);
  const VtkDump dump = parse_dump(text_be);
  check(status_be == 0, "verify_voxel_vtk.sh exits 0 on the fixture");
  check(dump.parsed, "the dump matches the script's canonical grammar");
  if (!dump.parsed) {
    std::fprintf(stderr, "  script stdout:\n%s\n  script stderr:\n%s\n",
                 text_be.c_str(), read_text(err_be).c_str());
    return 1;
  }
  std::printf("  vtk:      dims %d %d %d, scalars %s, %zu voxel lines, "
              "verdict: %s\n",
              dump.nx, dump.ny, dump.nz, dump.scalar_name.c_str(),
              dump.values.size(), dump.verdict.c_str());

  // ---- (e) the full-array comparison ----------------------------------------
  check(dump.nx == s.nx && dump.ny == s.ny && dump.nz == s.nz,
        "VTK dims == alouette dims");
  check(dump.scalar_name == s.scalar_name, "VTK scalar name == alouette's");
  check(dump.verdict.rfind("PASS", 0) == 0,
        "the script's internal consistency check passed");
  check(dump.values.size() == kVoxels,
        "the dump carries one line per voxel (the FULL array)");

  std::size_t agree = 0;
  std::size_t mismatches = 0;
  std::size_t first_mismatch = 0;
  const std::size_t n = std::min(dump.values.size(), kVoxels);
  for (std::size_t p = 0; p < n; ++p) {
    int i = 0;
    int j = 0;
    int k = 0;
    decode(p, i, j, k);
    const long long authored = id_at(i, j, k);
    const bool coords_ok =
        dump.ijk[3 * p] == i && dump.ijk[3 * p + 1] == j &&
        dump.ijk[3 * p + 2] == k;
    const bool values_ok =
        dump.values[p] == authored &&
        static_cast<long long>(s.ids[p]) == authored;
    if (coords_ok && values_ok) {
      ++agree;
    } else {
      if (mismatches == 0) {
        first_mismatch = p;
      }
      ++mismatches;
    }
  }
  check(dump.ijk.size() == 3 * n, "every dump line carries (i, j, k, value)");

  // A few probes, chosen to exercise both axes AND the z-step: the first
  // voxel, the second x (id 2), the first y-step, the first z-step, and the
  // last voxel.
  const std::size_t probes[] = {0, 1, static_cast<std::size_t>(kNx),
                                static_cast<std::size_t>(kNx) * kNy,
                                kVoxels - 1};
  for (std::size_t q = 0; q < sizeof(probes) / sizeof(probes[0]); ++q) {
    const std::size_t p = probes[q];
    if (p >= n) {
      continue;
    }
    int i = 0;
    int j = 0;
    int k = 0;
    decode(p, i, j, k);
    std::printf("  probe p=%-3zu (%d,%d,%d): vtk=%-6lld alouette=%-6d "
                "authored=%lld  %s\n",
                p, i, j, k, dump.values[p], static_cast<int>(s.ids[p]),
                static_cast<long long>(id_at(i, j, k)),
                (dump.values[p] == id_at(i, j, k) &&
                 static_cast<long long>(s.ids[p]) == id_at(i, j, k))
                    ? "ok"
                    : "FAIL");
  }

  std::printf("  full array: %zu/%zu voxels agree "
              "(VTK dump == alouette::voxel::read_structure == authored "
              "intent)\n",
              agree, kVoxels);
  if (mismatches != 0) {
    std::fprintf(stderr,
                 "  first disagreement at dump order p=%zu; script dump:\n%s\n",
                 first_mismatch, text_be.c_str());
  }
  check(mismatches == 0 && agree == kVoxels,
        "FULL id array agreement (every voxel, not a sample)");

  // ---- (f) negative control: the endianness oracle (D6) ---------------------
  // The little-endian payload must NOT be read as the authored ids: either
  // the script fails, or its dump disagrees with the intent. VTK legacy
  // BINARY is big-endian, so the measured outcome is a byte-swapped dump
  // (id -> 256*id); a script that agreed here would mean neither reader has
  // an endianness contract at all.
  const int status_le = run_script(script, kFixtureLe, dump_le, err_le);
  const VtkDump dump_le_parsed = parse_dump(read_text(dump_le));
  bool neg_ok = false;
  std::size_t neg_bad = 0;
  long long neg_first_vtk = 0;
  long long neg_first_authored = 0;
  if (status_le != 0) {
    neg_ok = true;
    std::printf("  negative control: the script FAILED on the little-endian "
                "payload (status %d)\n",
                status_le);
  } else if (dump_le_parsed.parsed &&
             dump_le_parsed.values.size() == kVoxels) {
    const std::size_t m = std::min(dump_le_parsed.values.size(), kVoxels);
    for (std::size_t p = 0; p < m; ++p) {
      int i = 0;
      int j = 0;
      int k = 0;
      decode(p, i, j, k);
      if (dump_le_parsed.values[p] != id_at(i, j, k)) {
        ++neg_bad;
      }
    }
    neg_first_vtk = dump_le_parsed.values.empty() ? 0 : dump_le_parsed.values[0];
    neg_first_authored = static_cast<long long>(id_at(0, 0, 0));
    neg_ok = neg_bad != 0;
    std::printf("  negative control: little-endian payload read back as "
                "%zu/%zu byte-swapped values (first: %lld vs intent %lld)\n",
                neg_bad, kVoxels, neg_first_vtk, neg_first_authored);
  } else {
    std::fprintf(stderr, "  the negative control dump did not parse:\n%s\n",
                 read_text(dump_le).c_str());
  }
  check(neg_ok, "mis-authored little-endian fixture DISAGREES (or fails) -- "
                "the real reader is a valid endianness oracle");

  if (failures == 0) {
    std::printf("PASS: voxel.vtk_cross_read -- the REAL VTK legacy reader and "
                "alouette::voxel::read_structure agree on every voxel of the "
                "hand-authored fixture\n");
  } else {
    std::fprintf(stderr, "FAIL: voxel.vtk_cross_read -- %d check(s) failed\n",
                 failures);
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace

/**
 * \brief The REAL-Merope case: the checked-in Zone.vtk that Merope itself
 *        wrote (tests/reference/merope_zone64/), read by both readers.
 *
 * The hand-authored fixture above proves the reader against the SPEC; this
 * case proves it against the WRITER. Three independent parties must agree:
 * Merope wrote the file (recorded in the fixture's README), the real VTK
 * legacy reader reads it (the script), and alouette::voxel::read_structure
 * reads it -- the FULL array, not samples. The endianness and the +1
 * node-count trap are both exercised for real here: a mis-scaled or
 * mis-decoded payload cannot agree on 262144 voxels.
 *
 * Local failure accounting (not the file-level check() counter): the two
 * cases report independently, so this case's verdict names itself.
 *
 * \param script Path to scripts/verify_voxel_vtk.sh.
 * \param real_path Path to the checked-in Zone.vtk.
 * \return 0 when every check passed, 1 otherwise.
 */
int run_real(const std::string& script, const std::string& real_path) {
  int failures = 0;
  const auto check_real = [&failures](bool ok, const std::string& what) {
    if (!ok) {
      ++failures;
    }
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
  };

  std::printf("\nvoxel.vtk_cross_read, case 2: the REAL Merope fixture "
              "(%s)\n",
              real_path.c_str());

  // ---- alouette's reader ----------------------------------------------------
  alouette::voxel::VoxelStructure s;
  bool read_ok = true;
  std::string read_error;
  try {
    s = alouette::voxel::read_structure(real_path);
  } catch (const std::exception& e) {
    read_ok = false;
    read_error = e.what();
  }
  check_real(read_ok, "read_structure accepts the REAL Merope file");
  if (!read_ok) {
    std::fprintf(stderr, "  read_structure threw: %s\n", read_error.c_str());
    return 1;
  }
  std::printf("  alouette: nx=%d ny=%d nz=%d dx=%g dy=%g dz=%g scalar=\"%s\" "
              "integral=%s n=%zu\n",
              s.nx, s.ny, s.nz, s.dx, s.dy, s.dz, s.scalar_name.c_str(),
              s.integral ? "yes" : "no", s.voxel_count());
  check_real(s.nx == kRealNx && s.ny == kRealNy && s.nz == kRealNz,
             "dims are 64x64x64 (the real file's DIMENSIONS are 65 65 65: "
             "the +1 node-count trap, exercised by the real writer)");
  check_real(s.scalar_name == "MaterialId", "scalar name is MaterialId");
  check_real(s.integral && s.voxel_count() ==
                                static_cast<std::size_t>(kRealNx) * kRealNy *
                                    kRealNz,
             "integral payload of full length");

  long long n_phase1 = 0;
  for (const std::uint16_t id : s.ids) {
    if (id == 1) {
      ++n_phase1;
    }
  }
  std::printf("  phase histogram: %zu matrix, %lld spheres\n",
              s.voxel_count() - static_cast<std::size_t>(n_phase1), n_phase1);
  check_real(n_phase1 == kRealPhase1Count,
             "the sphere voxel count is the recorded 18121 (the file's "
             "identity; a different count is a different fixture)");

  // ---- the independent reader, out of process -------------------------------
  const int status = run_script(script, real_path, "voxel_cross_read_real.dump.txt",
                                "voxel_cross_read_real.err.txt");
  const VtkDump dump = parse_dump(read_text("voxel_cross_read_real.dump.txt"));
  check_real(status == 0, "verify_voxel_vtk.sh exits 0 on the REAL file");
  check_real(dump.parsed, "the dump matches the script's canonical grammar");
  if (!dump.parsed) {
    std::fprintf(stderr, "  script stdout:\n%s\n  script stderr:\n%s\n",
                 read_text("voxel_cross_read_real.dump.txt").c_str(),
                 read_text("voxel_cross_read_real.err.txt").c_str());
    return 1;
  }
  std::printf("  vtk:      dims %d %d %d, scalars %s, %zu voxel lines, "
              "verdict: %s\n",
              dump.nx, dump.ny, dump.nz, dump.scalar_name.c_str(),
              dump.values.size(), dump.verdict.c_str());
  check_real(dump.nx == s.nx && dump.ny == s.ny && dump.nz == s.nz,
             "VTK dims == alouette dims");
  check_real(dump.scalar_name == s.scalar_name,
             "VTK scalar name == alouette's");
  check_real(dump.verdict.rfind("PASS", 0) == 0,
             "the script's internal consistency check passed");
  check_real(dump.values.size() == s.voxel_count(),
             "the dump carries one line per voxel (the FULL array)");

  // ---- the full-array comparison: the two readers against each other ---------
  std::size_t agree = 0;
  std::size_t mismatches = 0;
  const std::size_t n = std::min(dump.values.size(), s.voxel_count());
  for (std::size_t p = 0; p < n; ++p) {
    if (dump.values[p] == static_cast<long long>(s.ids[p])) {
      ++agree;
    } else if (mismatches == 0) {
      std::fprintf(stderr, "  first disagreement at p=%zu: vtk=%lld "
                   "alouette=%d\n",
                   p, dump.values[p], static_cast<int>(s.ids[p]));
      ++mismatches;
    } else {
      ++mismatches;
    }
  }
  std::printf("  full array: %zu/%zu voxels agree (the REAL VTK legacy reader "
              "== alouette::voxel::read_structure, on the file the REAL "
              "Merope wrote)\n",
              agree, s.voxel_count());
  check_real(mismatches == 0 && agree == s.voxel_count(),
             "FULL id array agreement on the REAL Merope file");

  if (failures == 0) {
    std::printf("PASS: voxel.vtk_cross_read case 2 -- two independent readers "
                "agree on every voxel of the file the REAL Merope wrote\n");
  } else {
    std::fprintf(stderr,
                 "FAIL: voxel.vtk_cross_read case 2 -- %d check(s) failed\n",
                 failures);
  }
  return failures == 0 ? 0 : 1;
}

/**
 * \brief Test entry point.
 * \param argc Argument count; argv[1] optionally overrides the script path,
 *        argv[2] the REAL-Merope fixture path (both default to the ctest-cwd
 *        relative paths).
 * \param argv Argument vector; forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string script = (argc > 1) ? argv[1] : kDefaultScript;
  const std::string real_fixture = (argc > 2) ? argv[2] : kDefaultRealFixture;
  const int rc = run(script) + run_real(script, real_fixture);
  alouette::Runtime::finalize();
  return rc == 0 ? 0 : 1;
}
