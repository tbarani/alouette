// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_voxel_png.cxx
 * \brief The PNG-input checks `voxel.png_read` and `voxel.png_thermal_cell`:
 *        the checked-in fixtures read EXACTLY against the generator's own
 *        formulas, an independent PIL re-read compared full-array out of
 *        process, every refusal expect-thrown with its reason named, and the
 *        gray=id semantics proved by a negative control.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/png.h"
#include "alouette/io/voxel.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "gold.h"

namespace {

/// Failed checks; main returns non-zero when this is non-zero.
int failures = 0;

// ---------------------------------------------------------------------------
// The fixture inventory, with generate.py's EXACT formula per fixture.
// ---------------------------------------------------------------------------

/// The default verifier script path (relative to the ctest cwd, build/tests).
constexpr const char* kDefaultScript = "../../scripts/verify_png_gray.py";
/// The default fixture directory (relative to the ctest cwd).
constexpr const char* kDefaultFixtureDir = "../../tests/reference/png";
/// The five 16-bit labels pattern_16bit.png cycles through (generate.py's
/// LABELS): nonzero high AND low bytes, so a dropped high byte cannot read the
/// fixture correctly. Copied, not shared -- there is no C++ header for the
/// generator's constants, and the full-array comparison is what ties them.
constexpr std::uint16_t kLabels[5] = {0x1234, 0x2345, 0x3456, 0x4567, 0x5678};
/// The two-layer laminate's split (the m4 checks' kNx/2).
constexpr int kLamSplit = 32;
/// The filter bitmask with all five spec filters: the coverage assertion's
/// reference. The reader cannot report filters; this asserts the INVENTORY
/// exercises 0..4 (see the file header).
constexpr unsigned kAllFilters = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) |
                                 (1u << 4);

/// lam2d_8bit.png / multi_idat.png / ancillary.png: 0 for x < 32, 255 else.
/// \param x Fast voxel index (the PNG column).
/// \param y Slow voxel index (the PNG row).
/// \return The fixture's gray value.
std::uint16_t lam_gray(int x, int /*y*/) {
  return x < kLamSplit ? 0u : 255u;
}

/// pattern_16bit.png: LABELS[(x + 2y) % 5].
/// \param x Fast voxel index.
/// \param y Slow voxel index.
/// \return The fixture's gray value.
std::uint16_t pattern_gray(int x, int y) {
  return kLabels[(x + 2 * y) % 5];
}

/// filters_planted.png: (3x + 5y) % 7.
/// \param x Fast voxel index.
/// \param y Slow voxel index.
/// \return The fixture's gray value.
std::uint16_t planted_gray(int x, int y) {
  return static_cast<std::uint16_t>((3 * x + 5 * y) % 7);
}

/// filters_16bit.png: 0x0100 + (2x + y).
/// \param x Fast voxel index.
/// \param y Slow voxel index.
/// \return The fixture's gray value.
std::uint16_t planted16_gray(int x, int y) {
  return static_cast<std::uint16_t>(0x0100 + 2 * x + y);
}

/// One valid fixture: what the file says, what it must read as, and which
/// filter bytes generate.py planted in it.
struct PngFixture {
  const char* file;              ///< The file's name under the fixture dir.
  int nx;                        ///< Expected voxel count along x (image width).
  int ny;                        ///< Expected voxel count along y (image height).
  const char* scalar_name;       ///< Expected VoxelStructure scalar_name.
  std::uint16_t (*gray)(int, int);  ///< The generator's exact formula.
  unsigned filter_mask;          ///< Planted filter bits (0: encoder's choice).
  const char* filter_note;       ///< The printed mapping, from generate.py.
};

/// The six valid fixtures, in generation order. `filter_mask` is 0 for the
/// PIL-written files (its encoder picks adaptively -- measured {1,2} -- and
/// that choice is not this check's contract); the two hand-authored IDATs
/// carry the planted filters the coverage assertion needs.
const PngFixture kValidFixtures[] = {
    {"lam2d_8bit.png", 64, 64, "Gray8", lam_gray, 0u,
     "PIL encoder (adaptive; measured {1,2})"},
    {"pattern_16bit.png", 16, 8, "Gray16", pattern_gray, 0u,
     "PIL encoder (adaptive)"},
    {"multi_idat.png", 64, 64, "Gray8", lam_gray, 0u,
     "byte-split twin of lam2d_8bit (3 IDATs, middle zero-length)"},
    {"ancillary.png", 64, 64, "Gray8", lam_gray, 0u,
     "PIL encoder + pHYs/tEXt (ancillary: skipped, not refused)"},
    {"filters_planted.png", 12, 10, "Gray8", planted_gray, 0x1Fu,
     "PLANTED rows 0,1,2,3,4,0,1,2,3,4 (hand-authored IDAT)"},
    {"filters_16bit.png", 8, 6, "Gray16", planted16_gray, 1u << 4,
     "PLANTED Paeth (4) every row, bpp = 2 (hand-authored IDAT)"},
};

/// The number of valid fixtures.
constexpr std::size_t kValidCount =
    sizeof(kValidFixtures) / sizeof(kValidFixtures[0]);

// ---------------------------------------------------------------------------
// The laminates' anchors (the m4.laminate_2d / voxel.thermal_cell values).
// ---------------------------------------------------------------------------

/// The 8-bit laminate's two gray ids, in ascending order.
constexpr std::uint16_t kGrayLow = 0;
/// The high gray id: an 8-bit black/white segmentation is the two phases
/// {0, 255} (design note section 12).
constexpr std::uint16_t kGrayHigh = 255;
/// The map's conductivity for gray 0 (the m4 two-layer fixture's kLam1).
constexpr double kLam1 = 1.0;
/// The map's conductivity for gray 255 (the m4 two-layer fixture's first
/// contrast: 10, so the pinned anchors are m4's own harmonic/arithmetic means).
constexpr double kLam2 = 10.0;
/// The pinned series anchor: the 50/50 two-layer harmonic mean
/// 2 lam1 lam2 / (lam1 + lam2) = 20/11.
constexpr double kRefSeries = 1.8181818181818181;
/// The pinned parallel anchor: (lam1 + lam2) / 2.
constexpr double kRefParallel = 5.5;
/// The pre-registered relative GOLD margin (the m4 laminate's own).
constexpr double kRelTol = 1e-8;
/// The solve controls, inherited from test_m4_laminate_2d.cxx.
constexpr double kEtaTol = 1e-10;
/// The outer-iteration budget per solve (pre-registered).
constexpr int kMaxIter = 2000;
/// The noise amplitude of the deterministic noisy initial condition (shared
/// with the m4 checks, so the vacuous-start discipline is the same one).
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586;
/// The pipeline fixture's grid extents: 64x64 at h = 1, so Lx = Ly = 64.
constexpr int kPngNx = 64;
/// The pipeline fixture's y extent.
constexpr int kPngNy = 64;

// ---------------------------------------------------------------------------
// Printing and checking helpers (the house style: computed vs reference in the
// same line, full arrays, and every refusal's own words printed).
// ---------------------------------------------------------------------------

/// Print an exact integer comparison.
/// \param what The check's name.
/// \param got The computed value.
/// \param want The reference value.
/// \return 0 when equal, 1 otherwise (so callers can sum failures).
int check_int(const char* what, long long got, long long want) {
  const bool ok = got == want;
  std::printf("  %-46s computed=%-12lld reference=%-12lld %s\n", what, got,
              want, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

/// Print an EXACT double comparison (the spacing is (1,1,1) by contract, so
/// there is no tolerance to justify here).
/// \param what The check's name.
/// \param got The computed value.
/// \param want The reference value.
/// \return 0 when equal, 1 otherwise.
int check_double_exact(const char* what, double got, double want) {
  const bool ok = got == want;
  std::printf("  %-46s computed=%-14.17g reference=%-14.17g %s\n", what, got,
              want, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

/// Print a boolean check.
/// \param what The check's name.
/// \param ok The outcome.
/// \return 0 when true, 1 otherwise.
int check_true(const char* what, bool ok) {
  std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

/// One read attempt: whether it succeeded, and either way what was said.
struct ReadAttempt {
  bool ok = false;                              ///< true: the read returned.
  std::string message;                          ///< e.what() when it threw.
  alouette::voxel::VoxelStructure structure;    ///< valid when ok.
};

/// Run read_png_gray and capture both outcomes.
/// \param path The fixture to read.
/// \return The attempt.
ReadAttempt read_attempt(const std::string& path) {
  ReadAttempt a;
  try {
    a.structure = alouette::voxel::read_png_gray(path);
    a.ok = true;
  } catch (const std::exception& e) {
    a.message = e.what();
  }
  return a;
}

/// Check a read that MUST succeed.
/// \param a The attempt.
/// \param what The check's name.
/// \return 0 when the read succeeded, 1 otherwise.
int require_read(const ReadAttempt& a, const std::string& what) {
  std::printf("  READ    %-58s %s\n", what.c_str(), a.ok ? "ok" : "FAIL");
  if (!a.ok) {
    std::printf("            threw: %s\n", a.message.c_str());
    return 1;
  }
  return 0;
}

/// Erase the fixture's path -- and its basename -- from a message.
///
/// Every refusal names the file, and a fixture named e.g. `..png_1_bit...`
/// could otherwise satisfy a search for its own name. The message is
/// MODIFIED in place; the caller still prints the original.
/// \param message The reader's message (rewritten).
/// \param path The fixture's path.
void strip_path(std::string& message, const std::string& path) {
  const std::size_t slash = path.find_last_of('/');
  const std::string base =
      slash == std::string::npos ? path : path.substr(slash + 1);
  for (const std::string& needle : {path, base}) {
    if (needle.empty()) {
      continue;
    }
    for (std::size_t at = message.find(needle); at != std::string::npos;
         at = message.find(needle)) {
      message.erase(at, needle.size());
    }
  }
}

/// Check a read that MUST throw, with a message that names the reason.
///
/// At least one of `reasons` must appear in the thrown message; the reader's
/// own words are printed either way, so a refusal for the WRONG reason is
/// visible instead of being counted as a pass.
/// \param a The attempt.
/// \param path The fixture's path (stripped before matching).
/// \param what The check's name.
/// \param reasons Acceptable spellings of the reason.
/// \return 0 when the read was refused for a named reason, 1 otherwise.
int require_refusal(const ReadAttempt& a, const std::string& path,
                    const char* what,
                    std::initializer_list<const char*> reasons) {
  std::string message = a.message;
  strip_path(message, path);
  bool named = false;
  for (const char* reason : reasons) {
    if (message.find(reason) != std::string::npos) {
      named = true;
      break;
    }
  }
  const bool ok = (!a.ok) && named;
  std::printf("  REFUSED %-57s %s\n", what, ok ? "ok" : "FAIL");
  std::printf("            reason=%s message=\"%s\"\n",
              named ? "named" : "NOT NAMED",
              a.ok ? "(the file was ACCEPTED)" : a.message.c_str());
  return ok ? 0 : 1;
}

/// Whether a message names an id, in decimal or either hex spelling.
/// \param message The message to search.
/// \param id The id.
/// \return true when one of the spellings is present.
bool message_names_id(const std::string& message, unsigned id) {
  char lower[16];
  char upper[16];
  std::snprintf(lower, sizeof lower, "0x%x", id);
  std::snprintf(upper, sizeof upper, "0X%X", id);
  const std::string decimal = std::to_string(id);
  for (const std::string& needle :
       {decimal, std::string(lower), std::string(upper)}) {
    if (message.find(needle) != std::string::npos) {
      return true;
    }
  }
  return false;
}

/// The D2 production-path negative control: require `std::out_of_range` AND
/// that the message names the unmapped id (the test_voxel_fill.cxx helper,
/// reused because the rule is the same one).
/// \tparam F The callable type, invoked with no arguments.
/// \param label The check's label, printed with the outcome.
/// \param fn The callable expected to throw (`fill_local`, never `at()`).
/// \param id The unmapped id the message must name.
/// \return 0 on success, 1 on no throw, a wrong type, or an unnamed id.
template <class F>
int expect_out_of_range_naming_id(const std::string& label, F&& fn,
                                  unsigned id) {
  try {
    fn();
  } catch (const std::out_of_range& e) {
    const std::string what = e.what();
    const bool named = message_names_id(what, id);
    std::printf("  %-62s threw std::out_of_range: \"%s\" -- names id %u: %s\n",
                label.c_str(), what.c_str(), id, named ? "ok" : "FAIL");
    return named ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("  %-62s WRONG exception type: \"%s\" (expected "
                "std::out_of_range)\n",
                label.c_str(), e.what());
    return 1;
  }
  std::printf("  %-62s NO exception (expected std::out_of_range) -- FAIL\n",
              label.c_str());
  return 1;
}

/// Count the ids into a value -> count map (the characteristics summary in
/// miniature: the frontends print each phase's surface fraction).
/// \param ids The payload.
/// \return The histogram.
std::map<std::uint16_t, long long> histogram(
    const std::vector<std::uint16_t>& ids) {
  std::map<std::uint16_t, long long> counts;
  for (const std::uint16_t v : ids) {
    ++counts[v];
  }
  return counts;
}

/// Compare the whole read id array against the fixture's formula, and print
/// the histogram, checked value by value. A sample would let a single wrong
/// voxel through, and a wrong voxel is a wrong microstructure.
/// \param fx The fixture (its formula and dims are the reference).
/// \param ids The read payload.
/// \return Number of failed checks.
int check_full_array_and_histogram(const PngFixture& fx,
                                   const std::vector<std::uint16_t>& ids) {
  int fails = 0;
  const std::size_t n = static_cast<std::size_t>(fx.nx) *
                        static_cast<std::size_t>(fx.ny);
  const std::size_t m = std::min(ids.size(), n);
  std::size_t matched = 0;
  std::size_t first_bad = 0;
  bool any_bad = false;
  std::uint16_t bad_got = 0;
  std::uint16_t bad_want = 0;
  for (std::size_t p = 0; p < m; ++p) {
    const int x = static_cast<int>(p % static_cast<std::size_t>(fx.nx));
    const int y = static_cast<int>(p / static_cast<std::size_t>(fx.nx));
    const std::uint16_t want = fx.gray(x, y);
    if (ids[p] == want) {
      ++matched;
    } else if (!any_bad) {
      any_bad = true;
      first_bad = p;
      bad_got = ids[p];
      bad_want = want;
    }
  }
  if (ids.size() == n && matched == n) {
    std::printf("  FULL-ARRAY %-26s %zu/%zu ids match (every position "
                "compared)\n",
                fx.file, matched, n);
  } else {
    std::printf("  FULL-ARRAY %-26s FAIL: size=%zu, %zu/%zu match; first "
                "mismatch p=%zu (x=%d y=%d) computed=%u reference=%u\n",
                fx.file, ids.size(), matched, n, first_bad,
                static_cast<int>(first_bad % static_cast<std::size_t>(fx.nx)),
                static_cast<int>(first_bad / static_cast<std::size_t>(fx.nx)),
                static_cast<unsigned>(bad_got),
                static_cast<unsigned>(bad_want));
    ++fails;
  }

  std::map<std::uint16_t, long long> want_hist;
  for (int y = 0; y < fx.ny; ++y) {
    for (int x = 0; x < fx.nx; ++x) {
      ++want_hist[fx.gray(x, y)];
    }
  }
  const std::map<std::uint16_t, long long> got_hist = histogram(ids);
  bool hist_ok = got_hist.size() == want_hist.size();
  for (const auto& entry : want_hist) {
    const auto it = got_hist.find(entry.first);
    const long long got = it == got_hist.end() ? 0 : it->second;
    std::printf("  HIST      %-26s id %-6u computed=%-6lld reference=%-6lld "
                "%s\n",
                fx.file, static_cast<unsigned>(entry.first), got,
                entry.second, got == entry.second ? "ok" : "MISMATCH");
    if (got != entry.second) {
      hist_ok = false;
    }
  }
  if (!hist_ok) {
    std::printf("  HIST      %-26s FAIL: %zu distinct ids read, %zu expected\n",
                fx.file, got_hist.size(), want_hist.size());
    ++fails;
  }
  return fails;
}

/// Check the full VoxelStructure the frozen header promises: (nx, ny, 1)
/// voxels, spacing (1, 1, 1) EXACT, the Gray8/Gray16 name, the integral
/// payload populated and no real values.
/// \param fx The fixture (the expectations).
/// \param s The read structure.
/// \return Number of failed checks.
int check_structure_contract(const PngFixture& fx,
                             const alouette::voxel::VoxelStructure& s) {
  int fails = 0;
  std::printf("  STRUCTURE %-24s nx=%d ny=%d nz=%d spacing=(%.17g,%.17g,%.17g) "
              "scalar=\"%s\" integral=%s ids=%zu values=%zu\n",
              fx.file, s.nx, s.ny, s.nz, s.dx, s.dy, s.dz,
              s.scalar_name.c_str(), s.integral ? "true" : "false",
              s.ids.size(), s.values.size());
  const std::string tag(fx.file);
  fails += check_int((tag + ": nx").c_str(), s.nx, fx.nx);
  fails += check_int((tag + ": ny").c_str(), s.ny, fx.ny);
  fails += check_int((tag + ": nz (a PNG is one plane: nz == 1)").c_str(),
                     s.nz, 1);
  fails += check_double_exact((tag + ": dx (spacing is exactly 1)").c_str(),
                              s.dx, 1.0);
  fails += check_double_exact((tag + ": dy (spacing is exactly 1)").c_str(),
                              s.dy, 1.0);
  fails += check_double_exact((tag + ": dz (spacing is exactly 1)").c_str(),
                              s.dz, 1.0);
  fails += check_true((tag + ": scalar_name == \"" + fx.scalar_name + "\"")
                          .c_str(),
                      s.scalar_name == fx.scalar_name);
  fails += check_true((tag + ": integral == true (the gray=id path)").c_str(),
                      s.integral);
  fails += check_true((tag + ": values is empty (one payload, fully)").c_str(),
                      s.values.empty());
  fails += check_int((tag + ": voxel_count()").c_str(),
                     static_cast<long long>(s.voxel_count()),
                     static_cast<long long>(fx.nx) * fx.ny);
  return fails;
}

/// Check that two structures are IDENTICAL in every field (the two-paths
/// precedent: multi_idat must equal its single-IDAT twin, and the
/// ancillary-chunk file must equal the plain one).
/// \param label The comparison's name.
/// \param got The structure under test.
/// \param ref The reference structure.
/// \return Number of failed checks.
int check_structures_identical(const char* label,
                               const alouette::voxel::VoxelStructure& got,
                               const alouette::voxel::VoxelStructure& ref) {
  int fails = 0;
  const bool dims_ok = got.nx == ref.nx && got.ny == ref.ny && got.nz == ref.nz;
  const bool spacing_ok = got.dx == ref.dx && got.dy == ref.dy &&
                          got.dz == ref.dz;
  const bool name_ok = got.scalar_name == ref.scalar_name;
  const bool integral_ok = got.integral == ref.integral;
  const bool ids_ok = got.ids == ref.ids;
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
  if (!(dims_ok && spacing_ok && name_ok && integral_ok && ids_ok)) {
    ++fails;
  }
  return fails;
}

// ---------------------------------------------------------------------------
// The independent reader: scripts/verify_png_gray.py through a pipe.
// ---------------------------------------------------------------------------

/// The bound on a captured dump; the fixtures' dumps are a few hundred KB at
/// most (64x64 lines), so anything past this is a runaway and is reported.
constexpr std::size_t kMaxDumpBytes = 64u * 1024u * 1024u;

/// One script run: the wait status and the captured stdout.
struct ScriptRun {
  int status = -1;         ///< pclose's wait status (0 == SUCCESS).
  std::string text;        ///< The script's stdout (the canonical dump).
  bool truncated = false;  ///< true when the capture hit kMaxDumpBytes.
};

/// Whether a file can be opened for reading.
/// \param path The path to test.
/// \return true when it opens.
bool readable_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return static_cast<bool>(in);
}

/// Run `script file`, capturing stdout through a PIPE.
///
/// A pipe rather than a temporary file: the check writes nothing (the house
/// rule for the read checks), and the script's canonical dump is small enough
/// to hold in memory. stderr is left inherited, so a PIL warning stays visible
/// in the log where it belongs instead of corrupting the dump. pclose's status
/// is a wait status: only "0" and "non-zero" are interpreted (the
/// test_voxel_cross_read.cxx convention).
/// \param script The verifier script's path.
/// \param file The fixture to verify.
/// \return The run's status and captured dump.
ScriptRun run_script(const std::string& script, const std::string& file) {
  ScriptRun run;
  const std::string cmd = "\"" + script + "\" \"" + file + "\"";
  std::printf("  $ %s\n", cmd.c_str());
  FILE* pipe = popen(cmd.c_str(), "r");
  if (pipe == nullptr) {
    std::fprintf(stderr, "FAIL: popen failed for: %s\n", cmd.c_str());
    return run;
  }
  std::array<char, 4096> buffer{};
  while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) !=
         nullptr) {
    run.text += buffer.data();
    if (run.text.size() > kMaxDumpBytes) {
      run.truncated = true;
      break;
    }
  }
  run.status = pclose(pipe);
  return run;
}

/// The parsed canonical dump of scripts/verify_png_gray.py.
struct PngDump {
  int nx = 0;                      ///< Width, from the `dims` line.
  int ny = 0;                      ///< Height, from the `dims` line.
  std::vector<int> i;              ///< One x index per pixel line.
  std::vector<int> j;              ///< One y index per pixel line.
  std::vector<long long> values;   ///< One gray value per pixel line.
  std::string verdict;             ///< The trailing PASS/FAIL line.
  bool parsed = false;             ///< The dump matched the grammar.
};

/// Parse the script's canonical text form.
///
/// The grammar is the script's contract: `dims nx ny`, one `<i> <j> <value>`
/// line per pixel (x-fastest), then a PASS/FAIL line. Any deviation is a parse
/// failure (`parsed == false`), never a guess.
/// \param text The script's stdout.
/// \return The parsed dump.
PngDump parse_dump(const std::string& text) {
  PngDump dump;
  std::size_t start = 0;
  bool first = true;
  while (start <= text.size()) {
    const std::size_t eol = text.find('\n', start);
    const std::string line =
        text.substr(start, eol == std::string::npos ? std::string::npos
                                                    : eol - start);
    start = eol == std::string::npos ? text.size() + 1 : eol + 1;
    if (line.empty() && eol == std::string::npos) {
      break;
    }
    if (first) {
      first = false;
      if (line.rfind("dims ", 0) != 0) {
        return dump;
      }
      if (std::sscanf(line.c_str(), "dims %d %d", &dump.nx, &dump.ny) != 2) {
        return dump;
      }
      continue;
    }
    if (line.rfind("PASS", 0) == 0 || line.rfind("FAIL", 0) == 0) {
      dump.verdict = line;
      break;
    }
    int i = 0;
    int j = 0;
    long long v = 0;
    if (std::sscanf(line.c_str(), "%d %d %lld", &i, &j, &v) != 3) {
      return PngDump();  // a line that is neither a pixel nor a verdict
    }
    dump.i.push_back(i);
    dump.j.push_back(j);
    dump.values.push_back(v);
  }
  dump.parsed = !dump.verdict.empty();
  return dump;
}

/// The first FAIL line of a script's stdout, for the negative control's
/// printed evidence ("" when there is none).
/// \param text The script's stdout.
/// \return The first line starting with FAIL, or "".
std::string first_fail_line(const std::string& text) {
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t eol = text.find('\n', start);
    const std::string line =
        text.substr(start, eol == std::string::npos ? std::string::npos
                                                    : eol - start);
    if (line.rfind("FAIL", 0) == 0) {
      return line;
    }
    if (eol == std::string::npos) {
      break;
    }
    start = eol + 1;
  }
  return std::string();
}

/// The two-reader comparison: the PIL dump's FULL array against both
/// read_png_gray's payload and the generator's formula.
/// \param fx The fixture (its formula and dims).
/// \param dump The parsed PIL dump.
/// \param s The structure read_png_gray produced.
/// \return Number of failed checks.
int check_cross_read(const PngFixture& fx, const PngDump& dump,
                     const alouette::voxel::VoxelStructure& s) {
  int fails = 0;
  const std::size_t n = static_cast<std::size_t>(fx.nx) *
                        static_cast<std::size_t>(fx.ny);
  fails += check_int((std::string(fx.file) + ": PIL dims nx").c_str(), dump.nx,
                     fx.nx);
  fails += check_int((std::string(fx.file) + ": PIL dims ny").c_str(), dump.ny,
                     fx.ny);
  fails += check_true(
      (std::string(fx.file) + ": the dump carries one line per pixel (FULL "
                             "array)").c_str(),
      dump.values.size() == n);
  const std::size_t m = std::min(dump.values.size(), n);
  std::size_t agree = 0;
  std::size_t first_bad = 0;
  bool any_bad = false;
  for (std::size_t p = 0; p < m; ++p) {
    const int x = static_cast<int>(p % static_cast<std::size_t>(fx.nx));
    const int y = static_cast<int>(p / static_cast<std::size_t>(fx.nx));
    const bool coords_ok = dump.i[p] == x && dump.j[p] == y;
    // A successful read can still carry the wrong payload LENGTH; the
    // comparison then reports the mismatch instead of indexing past the end.
    const bool values_ok =
        p < s.ids.size() &&
        dump.values[p] == static_cast<long long>(s.ids[p]) &&
        dump.values[p] == static_cast<long long>(fx.gray(x, y));
    if (coords_ok && values_ok) {
      ++agree;
    } else if (!any_bad) {
      any_bad = true;
      first_bad = p;
    }
  }
  std::printf("  CROSS     %-26s PIL == read_png_gray == the formula: %zu/%zu "
              "pixels agree\n",
              fx.file, agree, n);
  if (agree != n || dump.i.size() != n) {
    std::printf("            FAIL: first disagreement at p=%zu "
                "(coords %d,%d vs %d,%d; PIL=%lld alouette=%d formula=%u)\n",
                first_bad, dump.i.size() > first_bad ? dump.i[first_bad] : -1,
                dump.j.size() > first_bad ? dump.j[first_bad] : -1,
                static_cast<int>(first_bad % static_cast<std::size_t>(fx.nx)),
                static_cast<int>(first_bad / static_cast<std::size_t>(fx.nx)),
                dump.values.size() > first_bad ? dump.values[first_bad] : -1,
                s.ids.size() > first_bad ? static_cast<int>(s.ids[first_bad])
                                         : -1,
                static_cast<unsigned>(
                    fx.gray(static_cast<int>(first_bad %
                                             static_cast<std::size_t>(fx.nx)),
                            static_cast<int>(first_bad /
                                             static_cast<std::size_t>(fx.nx)))));
    ++fails;
  }
  return fails;
}

// ---------------------------------------------------------------------------
// Mode `png_read`.
// ---------------------------------------------------------------------------

/// The filter-coverage table: print generate.py's per-fixture mapping and check
/// the union against {0,1,2,3,4}.
/// \return Number of failed checks.
int check_filter_coverage() {
  std::printf("\n-- filter coverage (the reader cannot report filters; the "
              "table is generate.py's, the teeth are the full arrays)\n");
  unsigned union_mask = 0;
  for (const PngFixture& fx : kValidFixtures) {
    union_mask |= fx.filter_mask;
    std::printf("  FILTERS %-22s %-58s %s\n", fx.file, fx.filter_note,
                fx.filter_mask == 0u ? "(encoder's choice)" : "PLANTED");
  }
  const bool ok = union_mask == kAllFilters;
  std::printf("  FILTERS %-22s union over the inventory = {%s%s%s%s%s} %s\n",
              "asserted {0,1,2,3,4}",
              (union_mask & 1u) ? "0" : "", (union_mask & 2u) ? ",1" : "",
              (union_mask & 4u) ? ",2" : "", (union_mask & 8u) ? ",3" : "",
              (union_mask & 16u) ? ",4" : "", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

/// The gray=id negative control, bounded by its positive control.
///
/// A map covering only {0, 1} on the 0/255 fixture must refuse through
/// fill_local (naming 255, as std::out_of_range): a renumbering decoder that
/// turned the two grays into 0 and 1 would fill it happily, so the refusal IS
/// the proof that nothing was renumbered. The full map must then fill the
/// same structure, placing each value on exactly half the voxels.
/// \param dir The fixture directory.
/// \return Number of failed checks.
int check_gray_is_id(const std::string& dir) {
  std::printf("\n-- the gray=id semantics: a {{0,1}}-map on the 0/255 fixture "
              "must refuse, naming 255\n");
  int fails = 0;
  const std::string path = dir + "/lam2d_8bit.png";
  const ReadAttempt a = read_attempt(path);
  fails += require_read(a, "lam2d_8bit.png (the gray=id control's fixture)");
  if (!a.ok) {
    return fails;
  }
  const alouette::voxel::VoxelStructure& s = a.structure;

  alouette::voxel::PhaseMap renumbered;
  renumbered.define(0, 1.0);
  renumbered.define(1, 2.0);
  alouette::Field<double> lambda("lambda_renumbered", s.nx, s.ny);
  fails += expect_out_of_range_naming_id(
      "fill_local: a {0,1} map on the 0/255 fixture (a renumbering decoder "
      "would fill it)",
      [&] { alouette::voxel::fill_local(s, renumbered, 0, 0, 0, lambda); },
      255);

  // The positive control: the map that COVERS the fixture's grays fills, and
  // each value lands on exactly the 64x64/2 voxels the 50/50 split has.
  alouette::voxel::PhaseMap full;
  full.define(kGrayLow, kLam1);
  full.define(kGrayHigh, kLam2);
  std::printf("  CONTROL %-56s map covers {%u, %u}, size=%zu\n",
              "a full map on the same structure fills", kGrayLow, kGrayHigh,
              full.size());
  alouette::voxel::fill_local(s, full, 0, 0, 0, lambda);
  long long n_low = 0;
  long long n_high = 0;
  for (int j = 0; j < lambda.extent(1); ++j) {
    for (int i = 0; i < lambda.extent(0); ++i) {
      if (lambda.host(i, j) == kLam1) {
        ++n_low;
      } else if (lambda.host(i, j) == kLam2) {
        ++n_high;
      }
    }
  }
  fails += check_int("positive control: voxels at lambda(gray 0)", n_low,
                     static_cast<long long>(kPngNx) * kPngNy / 2);
  fails += check_int("positive control: voxels at lambda(gray 255)", n_high,
                     static_cast<long long>(kPngNx) * kPngNy / 2);
  return fails;
}

/// Compute the PNG / IEEE 802.3 CRC-32 checksum over `length` bytes.
/// \param data Pointer to the chunk type followed by chunk payload.
/// \param length Number of bytes in `type || data`.
/// \return The 32-bit CRC checksum.
std::uint32_t png_crc32(const unsigned char* data, std::size_t length) {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < length; ++i) {
    crc ^= static_cast<std::uint32_t>(data[i]);
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc & 1u) != 0u ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
    }
  }
  return crc ^ 0xFFFFFFFFu;
}

/// Append a 32-bit unsigned integer in big-endian byte order.
/// \param out Destination byte buffer.
/// \param value Value to encode.
void append_be32(std::vector<unsigned char>& out, std::uint32_t value) {
  out.push_back(static_cast<unsigned char>((value >> 24) & 0xFFu));
  out.push_back(static_cast<unsigned char>((value >> 16) & 0xFFu));
  out.push_back(static_cast<unsigned char>((value >> 8) & 0xFFu));
  out.push_back(static_cast<unsigned char>(value & 0xFFu));
}

/// Append one PNG chunk (length, type, data, and IEEE CRC-32).
/// \param out Destination byte buffer.
/// \param type Four-character chunk type.
/// \param data Chunk payload bytes.
void append_png_chunk(std::vector<unsigned char>& out, const char (&type)[5],
                      const std::vector<unsigned char>& data) {
  append_be32(out, static_cast<std::uint32_t>(data.size()));
  const std::size_t crc_start = out.size();
  for (std::size_t i = 0; i < 4; ++i) {
    out.push_back(static_cast<unsigned char>(type[i]));
  }
  out.insert(out.end(), data.begin(), data.end());
  const std::uint32_t crc =
      png_crc32(out.data() + crc_start, out.size() - crc_start);
  append_be32(out, crc);
}

/// RAII guard that removes a temporary file on scope exit.
struct TempFileGuard {
  std::string path;  ///< File path to remove.
  ~TempFileGuard() {
    if (!path.empty()) {
      std::remove(path.c_str());
    }
  }
};

/// Verify that a tiny valid-CRC PNG claiming 100000x100000 grayscale pixels
/// triggers the inflated-size guard immediately (`std::runtime_error`)
/// without attempting a multi-gigabyte allocation.
/// \return 0 when refused as `std::runtime_error` naming the size limit, 1 else.
int check_ihdr_oom_bomb_refusal() {
  const std::string path = "test_voxel_png_oom_bomb.png";
  TempFileGuard cleanup{path};

  std::vector<unsigned char> png = {0x89u, 0x50u, 0x4Eu, 0x47u,
                                    0x0Du, 0x0Au, 0x1Au, 0x0Au};
  std::vector<unsigned char> ihdr;
  ihdr.reserve(13);
  append_be32(ihdr, 100000u);  // width
  append_be32(ihdr, 100000u);  // height
  ihdr.push_back(8u);          // bit depth 8
  ihdr.push_back(0u);          // color type 0 (grayscale)
  ihdr.push_back(0u);          // compression 0
  ihdr.push_back(0u);          // filter 0
  ihdr.push_back(0u);          // interlace 0
  append_png_chunk(png, "IHDR", ihdr);
  append_png_chunk(png, "IDAT", {0x78u, 0x9Cu});
  append_png_chunk(png, "IEND", {});

  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    for (const unsigned char byte : png) {
      out.put(static_cast<char>(byte));
    }
    out.flush();
    if (!out) {
      std::printf("  REFUSED %-57s FAIL\n",
                  "crafted 100000x100000 IHDR OOM bomb");
      std::printf("            could not write temporary fixture %s\n",
                  path.c_str());
      return 1;
    }
  }

  bool threw_runtime_error = false;
  std::string message;
  try {
    (void)alouette::voxel::read_png_gray(path);
  } catch (const std::runtime_error& e) {
    threw_runtime_error = true;
    message = e.what();
  } catch (const std::exception& e) {
    message = e.what();
  }

  std::string stripped = message;
  strip_path(stripped, path);
  const bool named =
      stripped.find("inflated") != std::string::npos &&
      stripped.find("maximum") != std::string::npos;
  const bool ok = threw_runtime_error && named;
  std::printf("  REFUSED %-57s %s\n",
              "crafted 100000x100000 IHDR OOM bomb (valid CRCs)",
              ok ? "ok" : "FAIL");
  std::printf("            runtime_error=%s reason=%s message=\"%s\"\n",
              threw_runtime_error ? "yes" : "no",
              named ? "named" : "NOT NAMED",
              message.empty() ? "(the file was ACCEPTED)" : message.c_str());
  return ok ? 0 : 1;
}

/// The nine malformed fixtures: each must be refused, with the reason named.
/// \param dir The fixture directory.
/// \return Number of failed checks.
int check_refusals(const std::string& dir) {
  std::printf("\n-- the refusals (each expect-thrown, the reason named; the "
              "fixture's path stripped before matching)\n");
  int fails = 0;
  const auto refusal = [&dir](const char* file, const char* what,
                              std::initializer_list<const char*> reasons) {
    const std::string path = dir + "/" + file;
    return require_refusal(read_attempt(path), path, what, reasons);
  };

  fails += refusal("rgb_color.png", "rgb_color.png (color type 2)", {"color"});
  // Phase 3: bw_palette.png (color type 3) and bw_1bit.png (bit depth 1) are now
  // supported and verified as exact 8x8 (x + y) % 2 checkerboards.
  for (const char* name : {"bw_palette.png", "bw_1bit.png"}) {
    const ReadAttempt attempt = read_attempt(dir + "/" + name);
    const int rc = require_read(attempt, name);
    fails += rc;
    if (rc == 0) {
      bool match = (attempt.structure.nx == 8 && attempt.structure.ny == 8 &&
                    attempt.structure.nz == 1 &&
                    attempt.structure.ids.size() == 64);
      if (match) {
        for (int y = 0; y < 8; ++y) {
          for (int x = 0; x < 8; ++x) {
            if (attempt.structure.ids[static_cast<std::size_t>(y) * 8 + x] !=
                static_cast<std::uint16_t>((x + y) % 2)) {
              match = false;
            }
          }
        }
      }
      fails += check_true((std::string(name) + ": exact 8x8 checkerboard ids").c_str(),
                          match);
    }
  }
  // interlaced_ihdr.png claims Adam7 in IHDR while retaining non-interlaced IDAT
  // bytes, so libpng rejects it at IDAT/zlib stream decode.
  fails += refusal("interlaced_ihdr.png",
                   "interlaced_ihdr.png (IHDR claims Adam7 on non-interlaced IDAT)",
                   {"zlib", "IDAT", "deflate", "stream", "compressed", "short"});
  fails += refusal("corrupt_crc.png",
                   "corrupt_crc.png (an IHDR byte flipped, CRC stale)",
                   {"CRC", "crc", "checksum"});
  fails += refusal("truncated.png",
                   "truncated.png (cut mid-IDAT: the chunk framing)",
                   {"framing", "chunk", "length", "truncat"});
  // The stream refusal must NAME THE COMPRESSION LAYER -- "truncated" alone
  // would be indistinguishable from the framing refusal above, and these are
  // two different defects.
  fails += refusal("truncated_zlib.png",
                   "truncated_zlib.png (framing OK, deflate stream short)",
                   {"zlib", "inflate", "deflate", "stream"});
  fails += refusal("bad_filter.png", "bad_filter.png (filter byte 5)",
                   {"filter"});
  fails += refusal("zero_extents.png", "zero_extents.png (IHDR width 0)",
                   {"extent", "zero", "width"});
  // The two header-promised refusals with no dedicated fixture: a missing
  // path, and a real non-PNG file (the generator script itself).
  fails += require_refusal(read_attempt(dir + "/does_not_exist.png"),
                           dir + "/does_not_exist.png",
                           "a missing file (cannot open)", {"open", "missing"});
  fails += require_refusal(read_attempt(dir + "/generate.py"),
                           dir + "/generate.py",
                           "a non-PNG file (the signature is checked first)",
                           {"signature", "not a PNG"});
  fails += check_ihdr_oom_bomb_refusal();
  return fails;
}

/// Mode `png_read`: every valid fixture pinned against its formula, the two
/// twins compared, the PIL cross-read, the script's self-test, the refusals,
/// and the gray=id control.
/// \param script The verifier script path (argv[2]).
/// \param dir The fixture directory (argv[3]).
/// \return true when every check passed.
bool run_png_read(const std::string& script, const std::string& dir) {
  const int before = failures;
  std::printf("voxel.png_read: the checked-in PNG fixtures (%s), read by "
              "read_png_gray and by PIL\n",
              dir.c_str());
  std::printf("  verifier: %s\n", script.c_str());

  // ---- the filter coverage table -----------------------------------------
  failures += check_filter_coverage();

  // ---- every valid fixture, full-array -----------------------------------
  std::printf("\n-- the valid fixtures, against generate.py's own formulas\n");
  for (const PngFixture& fx : kValidFixtures) {
    const std::string path = dir + "/" + fx.file;
    std::printf("\n[%s] %d x %d, gray = %s\n", fx.file, fx.nx, fx.ny,
                fx.filter_note);
    const ReadAttempt a = read_attempt(path);
    failures += require_read(a, fx.file);
    if (a.ok) {
      failures += check_structure_contract(fx, a.structure);
      failures += check_full_array_and_histogram(fx, a.structure.ids);
    }
  }

  // ---- the twins: multi-IDAT and ancillary against their single-IDAT twin --
  std::printf("\n-- the two-paths checks: a byte-split file and an "
              "ancillary-chunk file must read as their twin\n");
  {
    const ReadAttempt twin = read_attempt(dir + "/lam2d_8bit.png");
    const ReadAttempt multi = read_attempt(dir + "/multi_idat.png");
    const ReadAttempt anc = read_attempt(dir + "/ancillary.png");
    const int twin_rc = require_read(twin, "lam2d_8bit.png (the twins' reference)");
    failures += twin_rc;
    const int multi_rc =
        require_read(multi, "multi_idat.png (three IDATs, one empty)");
    failures += multi_rc;
    const int anc_rc =
        require_read(anc, "ancillary.png (pHYs + tEXt present)");
    failures += anc_rc;
    if (twin_rc == 0 && multi_rc == 0) {
      failures += check_structures_identical(
          "multi_idat vs lam2d_8bit (IDAT concatenation)", multi.structure,
          twin.structure);
    }
    if (twin_rc == 0 && anc_rc == 0) {
      failures += check_structures_identical(
          "ancillary vs lam2d_8bit (ancillary chunks skipped)", anc.structure,
          twin.structure);
    }
  }

  // ---- the independent reader ---------------------------------------------
  std::printf("\n-- the independent PIL re-read (scripts/verify_png_gray.py, "
              "out of process)\n");
  const bool have_script = readable_file(script);
  if (!have_script) {
    std::fprintf(stderr,
                 "FAIL: the PIL verifier is not readable: %s\n"
                 "      (argv[2]; the ctest entries pass the absolute path, "
                 "the default is %s)\n",
                 script.c_str(), kDefaultScript);
    ++failures;
  } else {
    // The cross-read fixtures: both bit depths, both hand-authored IDATs, and
    // the 8-bit laminate (the pipeline's fixture).
    const char* const cross[] = {"lam2d_8bit.png", "pattern_16bit.png",
                                 "filters_planted.png", "filters_16bit.png"};
    for (const char* file : cross) {
      const PngFixture* fx = nullptr;
      for (const PngFixture& candidate : kValidFixtures) {
        if (std::string(candidate.file) == file) {
          fx = &candidate;
          break;
        }
      }
      const std::string path = dir + "/" + file;
      const ScriptRun run = run_script(script, path);
      const PngDump dump = parse_dump(run.text);
      const ReadAttempt own = read_attempt(path);
      std::printf("  PIL      %-26s exit=%d verdict=\"%s\"\n", file, run.status,
                  dump.verdict.c_str());
      failures += check_true(
          (std::string(file) + ": the script exits 0 on a valid fixture")
              .c_str(),
          run.status == 0);
      failures += check_true(
          (std::string(file) + ": the dump matches the canonical grammar")
              .c_str(),
          dump.parsed && !run.truncated);
      if (!dump.parsed || fx == nullptr) {
        std::fprintf(stderr, "  script stdout did not parse:\n%s\n",
                     run.text.c_str());
        ++failures;
        continue;
      }
      if (require_read(own, file) == 0) {
        failures += check_cross_read(*fx, dump, own.structure);
      }
    }

    // The script's SELF-TEST (scripts/verify_vti_selftest.sh's discipline): a
    // verifier that cannot reject makes the cross-read vacuous.
    std::printf("\n  SELFTEST: the script must REJECT corrupt_crc.png\n");
    const std::string bad = dir + "/corrupt_crc.png";
    const ScriptRun run = run_script(script, bad);
    const bool rejected = run.status != 0 || !first_fail_line(run.text).empty();
    std::printf("  SELFTEST %-26s exit=%d %s\n", "corrupt_crc.png", run.status,
                rejected ? "REJECTED ok" : "ACCEPTED FAIL");
    std::printf("            the script said: \"%s\"\n",
                first_fail_line(run.text).c_str());
    failures += check_true(
        "the PIL verifier REJECTS corrupt_crc.png (a verifier with teeth)",
        rejected);
  }

  // ---- the refusals --------------------------------------------------------
  failures += check_refusals(dir);

  // ---- the semantics: gray = id, no renumbering ----------------------------
  failures += check_gray_is_id(dir);

  if (failures == before) {
    std::printf(
        "\nPASS: voxel.png_read (the fixture inventory read exactly, PIL "
        "agreeing full-array, every refusal named, and the gray=id semantics "
        "pinned by a negative control)\n");
    return true;
  }
  std::fprintf(stderr, "FAIL: voxel.png_read: %d check(s) failed\n",
               failures - before);
  return false;
}

// ---------------------------------------------------------------------------
// Mode `png_thermal_cell`.
// ---------------------------------------------------------------------------

/// Grid extents and sizes of an already-read structure.
/// \param s The structure.
/// \return The 2D spectral grid (L = n*dx per axis).
alouette::SpectralGrid grid_from_structure(
    const alouette::voxel::VoxelStructure& s) {
  return alouette::SpectralGrid(s.nx, s.ny, static_cast<double>(s.nx) * s.dx,
                                static_cast<double>(s.ny) * s.dy);
}

/// Add the deterministic noisy perturbation to every axis' iterate (the m4
/// checks' discipline: call AFTER set_applied_gradient, which resets the
/// iterate to eps = E and clears the Anderson history).
/// \param cell The solver; its non-const gradient(axis) views are perturbed.
void perturb_iterate(alouette::homogenization::thermal::ThermalCell& cell) {
  for (int axis = 0; axis < cell.d(); ++axis) {
    alouette::Field<double>& eps = cell.gradient(axis);
    const int nx = eps.extent(0);
    const int ny = eps.extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        eps.host(i, j) +=
            kNoiseAmplitude *
            std::sin(kTwoPi * static_cast<double>(i) /
                     static_cast<double>(nx)) *
            std::cos(kTwoPi * static_cast<double>(j) /
                     static_cast<double>(ny));
      }
    }
  }
}

/// Apply a unit load, perturb the iterate, and solve to tolerance.
/// \param cell The solver (constructed; the load's column is written here).
/// \param E The applied unit load.
/// \param label The case label for the printed line and failures.
/// \return Number of failed checks.
int load_solve_noisy(alouette::homogenization::thermal::ThermalCell& cell,
                     const std::array<double, 3>& E, const char* label) {
  cell.set_applied_gradient(E);
  perturb_iterate(cell);
  const bool converged = cell.solve(kMaxIter, kEtaTol);
  std::printf("   %-24s iterations=%-5d eta=%.3e converged=%s\n", label,
              cell.iterations(), cell.residual(), converged ? "yes" : "no");
  int fails = 0;
  fails += check_true((std::string(label) +
                       ": solve() must converge from the noisy iterate")
                          .c_str(),
                      converged);
  fails += check_true((std::string(label) +
                       ": the noisy start must force at least one iteration")
                          .c_str(),
                      cell.iterations() >= 1);
  return fails;
}

/// Mode `png_thermal_cell`: the 8-bit laminate fixture -> read_png_gray ->
/// PhaseMap (0 -> 1.0, 255 -> 10.0) -> fill_local -> ThermalCell -> the m4
/// laminate's pinned anchors, both directions, from a noisy iterate.
/// \param dir The fixture directory (argv[3]).
/// \return true when every check passed.
bool run_png_thermal_cell(const std::string& dir) {
  const int before = failures;
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  if (np != 1) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: voxel.png_thermal_cell is the np=1 mode; it is "
                   "wired without mpirun (np=%d). The reader is MPI-free and "
                   "fill_local is format-blind, so there is no PNG MPI check "
                   "(design note section 12).\n",
                   np);
    }
    return false;
  }

  std::printf("voxel.png_thermal_cell: lam2d_8bit.png -> read_png_gray -> "
              "PhaseMap(0=1, 255=10) -> fill_local -> ThermalCell\n");
  const std::string path = dir + "/lam2d_8bit.png";
  const alouette::voxel::VoxelStructure s =
      alouette::voxel::read_png_gray(path);
  std::printf("   read: %d x %d x %d, spacing (%.17g, %.17g, %.17g), "
              "scalar \"%s\", %zu ids\n",
              s.nx, s.ny, s.nz, s.dx, s.dy, s.dz, s.scalar_name.c_str(),
              s.voxel_count());
  failures += check_int("the pipeline fixture's nx", s.nx, kPngNx);
  failures += check_int("the pipeline fixture's ny", s.ny, kPngNy);
  failures += check_int("the pipeline fixture's nz", s.nz, 1);
  failures += check_true("the pipeline fixture is integral (gray=id)",
                         s.integral);
  failures += check_true("scalar_name == \"Gray8\" (the 8-bit path)",
                         s.scalar_name == "Gray8");

  alouette::voxel::PhaseMap map;
  map.define(kGrayLow, kLam1);
  map.define(kGrayHigh, kLam2);
  failures += check_int("the map's phase count", static_cast<long long>(map.size()),
                        2);
  alouette::Field<double> lambda("lambda_png", s.nx, s.ny);
  alouette::voxel::fill_local(s, map, 0, 0, 0, lambda);
  long long n_low = 0;
  long long n_high = 0;
  for (int j = 0; j < lambda.extent(1); ++j) {
    for (int i = 0; i < lambda.extent(0); ++i) {
      if (lambda.host(i, j) == kLam1) {
        ++n_low;
      } else if (lambda.host(i, j) == kLam2) {
        ++n_high;
      }
    }
  }
  std::printf("   filled field: %lld voxels at lambda=%g (gray 0), %lld at "
              "lambda=%g (gray 255)\n",
              n_low, kLam1, n_high, kLam2);
  failures += check_int("the 50/50 split: voxels at lambda(gray 0)", n_low,
                        static_cast<long long>(kPngNx) * kPngNy / 2);
  failures += check_int("the 50/50 split: voxels at lambda(gray 255)", n_high,
                        static_cast<long long>(kPngNx) * kPngNy / 2);

  const alouette::SpectralGrid grid = grid_from_structure(s);
  std::printf("   grid from the file: Lx = %d * %.17g = %.17g, Ly = %.17g "
              "(the m4 fixture is 64 x 64 at h = 1)\n",
              s.nx, s.dx, grid.Lx, grid.Ly);
  failures += check_double_exact("L = n*dx reproduces the h = 1 grid (Lx)",
                                 grid.Lx, 64.0);
  failures += check_double_exact("L = n*dx reproduces the h = 1 grid (Ly)",
                                 grid.Ly, 64.0);

  alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                      lambda);
  failures += check_int("the fixture is 2D (cell.d())", cell.d(), 2);

  // The references recomputed from the FILLED field -- the same bookkeeping as
  // the solve's input -- and the pre-registered m4 anchors they must coincide
  // with.
  double ref_series = 0.0;
  double ref_parallel = 0.0;
  {
    double inv_sum = 0.0;
    double sum = 0.0;
    const double n = static_cast<double>(lambda.extent(0)) *
                     static_cast<double>(lambda.extent(1));
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        inv_sum += 1.0 / lambda.host(i, j);
        sum += lambda.host(i, j);
      }
    }
    ref_series = n / inv_sum;
    ref_parallel = sum / n;
  }
  std::printf("   references from the filled field: harmonic=%.17g "
              "arithmetic=%.17g\n",
              ref_series, ref_parallel);
  gold::record("voxel.png.ref_series_recomputed", ref_series);
  gold::record("voxel.png.ref_parallel_recomputed", ref_parallel);
  failures += gold::check("voxel.png.ref_series_vs_m4_anchor", ref_series,
                          kRefSeries, 1e-12);
  failures += gold::check("voxel.png.ref_parallel_vs_m4_anchor", ref_parallel,
                          kRefParallel, 1e-12);

  // SERIES: layers normal to x, load along x -> the harmonic mean.
  failures += load_solve_noisy(cell, {1.0, 0.0, 0.0}, "png.lam series");
  failures += gold::check("voxel.png.series_lamxx", cell.effective(0, 0),
                          kRefSeries, kRelTol);

  // PARALLEL: layers tangent to the load, load along y -> the arithmetic mean.
  // eps = E is the exact solution here, so the noisy start is what makes this
  // half non-vacuous.
  failures += load_solve_noisy(cell, {0.0, 1.0, 0.0}, "png.lam parallel");
  failures += gold::check("voxel.png.parallel_lamyy", cell.effective(1, 1),
                          kRefParallel, kRelTol);

  if (failures == before) {
    std::printf(
        "\nPASS: voxel.png_thermal_cell (the PNG file's bytes -> read -> map "
        "-> fill -> solve: the m4 laminate's pinned values, both directions, "
        "from a noisy start)\n");
    return true;
  }
  std::fprintf(stderr, "FAIL: voxel.png_thermal_cell: %d check(s) failed\n",
               failures - before);
  return false;
}

}  // namespace

/**
 * \brief Test entry point.
 *
 * argv[1] selects the mode -- `png_read` or `png_thermal_cell`, one per ctest
 * entry -- with `all` (the default when no argument is given) running both in
 * sequence for a manual invocation. argv[2] is the verifier script and argv[3]
 * the fixture directory; both default to the ctest-cwd relative paths. The
 * mode words are plain tokens: Runtime::init forwards argc/argv to MPI and
 * Kokkos untouched, and the registered entries pass CMake-expanded absolute
 * paths for the two filesystem arguments.
 *
 * \param argc Forwarded to alouette::Runtime::init; argv[1] is the mode.
 * \param argv Forwarded likewise.
 * \return 0 on success, non-zero if any check failed (2: unknown mode).
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string mode = argc > 1 ? argv[1] : "all";
  const std::string script = argc > 2 ? argv[2] : kDefaultScript;
  const std::string dir = argc > 3 ? argv[3] : kDefaultFixtureDir;
  int rc = 1;
  try {
    if (mode == "png_read") {
      rc = run_png_read(script, dir) ? 0 : 1;
    } else if (mode == "png_thermal_cell") {
      rc = run_png_thermal_cell(dir) ? 0 : 1;
    } else if (mode == "all") {
      const bool read_ok = run_png_read(script, dir);
      const bool cell_ok = run_png_thermal_cell(dir);
      rc = (read_ok && cell_ok) ? 0 : 1;
      std::printf("voxel png reader, all modes: %s\n",
                  rc == 0 ? "PASS" : "FAILURES (see above)");
    } else {
      std::fprintf(stderr,
                   "usage: %s [png_read|png_thermal_cell|all] [script] "
                   "[fixture-dir]\n",
                   argv[0]);
      rc = 2;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: test_voxel_png threw: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
