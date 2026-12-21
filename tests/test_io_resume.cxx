// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_io_resume.cxx
 * \brief Pin the OutputSeries append/restart collector contract: append and
 *        cutoff semantics, missing and valid-empty collectors, and the
 *        collective refusal of arbitrary or truncated collectors before any
 *        truncation (Track C C1, task 1; task 2 adds the xdmf mode and the
 *        shared collector helpers to this same binary).
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Small grid and one solver field: the collector contract depends only on
// the frame times and indices, not on the physics.
constexpr int kN = 16;
constexpr double kL = 4.0;
constexpr double kDt = 0.1;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

// The exact malformed inputs. The arbitrary text is the defect case: the
// unfixed parser accepts it as zero entries and then truncates the file. The
// truncated tag already throws before the fix (characterization).
const std::string kArbitraryText = "this is not a PVD collector\n";
const std::string kTruncatedText = "<DataSet timestep=\"0\"";

/// One `<DataSet timestep="..." file="..."/>` entry of a .pvd collector.
struct CollectorEntry {
  double time;       ///< Parsed `timestep` attribute.
  std::string file;  ///< Verbatim `file` attribute.
};

std::string slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void write_file(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << bytes;
}

// Test-side attribute extraction, deliberately independent of the production
// parser in src/io/pvd.cxx.
std::string extract_attr(const std::string& tag, const std::string& key) {
  const std::string needle = key + "=\"";
  const std::size_t pos = tag.find(needle);
  if (pos == std::string::npos) {
    return {};
  }
  const std::size_t start = pos + needle.size();
  const std::size_t end = tag.find('"', start);
  if (end == std::string::npos) {
    return {};
  }
  return tag.substr(start, end - start);
}

// Rank 0 only: read the <DataSet> entries of a .pvd collector, in document
// order. Never called on other ranks, and never on a malformed collector.
std::vector<CollectorEntry> read_pvd_collector(const std::string& path) {
  const std::string text = slurp(path);
  std::vector<CollectorEntry> entries;
  std::size_t pos = 0;
  while (true) {
    const std::size_t start = text.find("<DataSet", pos);
    if (start == std::string::npos) {
      break;
    }
    const std::size_t end = text.find('>', start);
    if (end == std::string::npos) {
      break;
    }
    const std::string tag = text.substr(start, end - start + 1);
    const std::string ts = extract_attr(tag, "timestep");
    double time = std::numeric_limits<double>::quiet_NaN();
    const auto res = std::from_chars(ts.data(), ts.data() + ts.size(), time);
    if (res.ec != std::errc{} || res.ptr != ts.data() + ts.size()) {
      time = std::numeric_limits<double>::quiet_NaN();
    }
    entries.push_back({time, extract_attr(tag, "file")});
    pos = end + 1;
  }
  return entries;
}

void expect_times(const std::vector<CollectorEntry>& entries,
                  const std::vector<double>& expected, const std::string& what,
                  int& failures) {
  if (entries.size() != expected.size()) {
    std::fprintf(stderr, "FAIL: %s: %zu collector entries, expected %zu\n",
                 what.c_str(), entries.size(), expected.size());
    ++failures;
    return;
  }
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (entries[i].time != expected[i]) {
      std::fprintf(stderr,
                   "FAIL: %s: entry %zu has time %.17g, expected %.17g\n",
                   what.c_str(), i, entries[i].time, expected[i]);
      ++failures;
    }
  }
}

void expect_file_token(const std::vector<CollectorEntry>& entries,
                       std::size_t index, const std::string& token,
                       const std::string& what, int& failures) {
  if (index < entries.size() &&
      entries[index].file.find(token) == std::string::npos) {
    std::fprintf(stderr, "FAIL: %s: entry %zu file '%s' lacks '%s'\n",
                 what.c_str(), index, entries[index].file.c_str(),
                 token.c_str());
    ++failures;
  }
}

// Every rank constructs the series with append=true over an existing
// malformed collector; the constructor coordinates the rank-0 parse failure
// across the communicator, so EVERY rank must observe the same
// std::runtime_error refusal -- no rank-local escape, no deadlock. Returns
// true when THIS rank observed the refusal.
bool expect_refusal(const std::string& dir, const std::string& label,
                    const alouette::OutputGrid& grid, void* comm,
                    alouette::OutputFormat format,
                    const std::string& collector, const std::string& what,
                    bool check_message, int& failures) {
  bool threw = false;
  std::string message;
  try {
    alouette::OutputSeries out(dir, label, grid, comm, format, true, kNan);
  } catch (const std::runtime_error& error) {
    threw = true;
    message = error.what();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s: wrong exception type: %s\n", what.c_str(),
                 error.what());
    ++failures;
    return false;
  }
  if (!threw) {
    std::fprintf(stderr, "FAIL: %s: malformed collector was accepted\n",
                 what.c_str());
    ++failures;
    return false;
  }
  if (check_message) {
    if (message.find("PvdWriter") == std::string::npos) {
      std::fprintf(stderr, "FAIL: %s: refusal does not name PvdWriter: %s\n",
                   what.c_str(), message.c_str());
      ++failures;
    }
    if (message.find("malformed collector") == std::string::npos) {
      std::fprintf(stderr,
                   "FAIL: %s: refusal does not say 'malformed collector': %s\n",
                   what.c_str(), message.c_str());
      ++failures;
    }
    if (message.find(collector) == std::string::npos) {
      std::fprintf(stderr, "FAIL: %s: refusal does not name %s: %s\n",
                   what.c_str(), collector.c_str(), message.c_str());
      ++failures;
    }
  }
  return true;
}

// Rank 0 plants the exact malformed bytes, then every rank must refuse.
void scenario_malformed(const std::string& root,
                        alouette::StabilizedSemiImplicit& solver,
                        alouette::OutputFormat format, int rank,
                        const std::string& scenario, const std::string& label,
                        const std::string& bytes, bool check_message,
                        bool require_unanimous, int& failures) {
  const std::string tag = alouette::output_format_name(format);
  const std::string dir = root + "/" + scenario;
  const std::string collector = dir + "/" + label + ".pvd";
  const alouette::OutputGrid grid = alouette::output_grid(solver.grid());
  void* comm = alouette::Runtime::mpi_comm();
  const std::string what = "[" + tag + "] " + scenario;

  if (rank == 0) {
    std::filesystem::create_directories(dir);
    write_file(collector, bytes);
    if (slurp(collector) != bytes) {
      std::fprintf(stderr, "FAIL: %s: could not plant the malformed input\n",
                   what.c_str());
      ++failures;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  const bool threw = expect_refusal(dir, label, grid, comm, format, collector,
                                    what, check_message, failures);
  if (require_unanimous) {
    // A rank-local escape is a failure even on the ranks that did refuse.
    const int local = threw ? 1 : 0;
    int min_threw = 0;
    MPI_Allreduce(&local, &min_threw, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (rank == 0 && min_threw == 0) {
      std::fprintf(stderr,
                   "FAIL: %s: the refusal was not collective (a rank escaped)\n",
                   what.c_str());
      ++failures;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // The refusal must happen BEFORE any truncation: the input bytes are
  // untouched.
  if (rank == 0 && slurp(collector) != bytes) {
    std::fprintf(stderr, "FAIL: %s: the malformed collector bytes changed\n",
                 what.c_str());
    ++failures;
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

// The first three cases reopen the SAME collector in sequence.
void scenario_sequence(const std::string& root,
                       alouette::StabilizedSemiImplicit& solver,
                       alouette::OutputFormat format, int rank, int& failures) {
  const std::string tag = alouette::output_format_name(format);
  const std::string dir = root + "/sequence";
  const std::string label = "seq";
  const std::string collector = dir + "/" + label + ".pvd";
  const alouette::OutputGrid grid = alouette::output_grid(solver.grid());
  void* comm = alouette::Runtime::mpi_comm();

  // Initial run: frames at 0.0, 0.5, 1.0.
  {
    alouette::OutputSeries out(dir, label, grid, comm, format, false, kNan);
    out.add("phi", solver.field(0));
    out.write(0.0);
    out.write(0.5);
    out.write(1.0);
    if (out.frame_count() != 3) {
      std::fprintf(stderr, "FAIL: [%s] initial frame_count=%d, expected 3\n",
                   tag.c_str(), out.frame_count());
      ++failures;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // Case 1: append=true with a NaN cutoff keeps every entry; the resumed
  // series writes frame index 3.
  {
    alouette::OutputSeries out(dir, label, grid, comm, format, true, kNan);
    out.add("phi", solver.field(0));
    if (out.frame_count() != 3) {
      std::fprintf(stderr,
                   "FAIL: [%s] append/NaN: frame_count=%d before writing, "
                   "expected 3\n",
                   tag.c_str(), out.frame_count());
      ++failures;
    }
    out.write(1.5);
    if (rank == 0 && !std::filesystem::exists(out.frame_path(3))) {
      std::fprintf(stderr, "FAIL: [%s] append/NaN: %s was not written\n",
                   tag.c_str(), out.frame_path(3).c_str());
      ++failures;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    const std::vector<CollectorEntry> entries = read_pvd_collector(collector);
    const std::string what = "[" + tag + "] append/NaN collector";
    expect_times(entries, {0.0, 0.5, 1.0, 1.5}, what, failures);
    expect_file_token(entries, 3, "seq_000003", what, failures);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // Case 2: append=true with cutoff 0.5 drops the entries at or after 0.5;
  // only time 0.0 remains and the next frame is index 1.
  {
    alouette::OutputSeries out(dir, label, grid, comm, format, true, 0.5);
    out.add("phi", solver.field(0));
    if (out.frame_count() != 1) {
      std::fprintf(stderr,
                   "FAIL: [%s] append/0.5: frame_count=%d before writing, "
                   "expected 1\n",
                   tag.c_str(), out.frame_count());
      ++failures;
    }
    out.write(0.75);
    if (rank == 0 && !std::filesystem::exists(out.frame_path(1))) {
      std::fprintf(stderr, "FAIL: [%s] append/0.5: %s was not written\n",
                   tag.c_str(), out.frame_path(1).c_str());
      ++failures;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    const std::vector<CollectorEntry> entries = read_pvd_collector(collector);
    const std::string what = "[" + tag + "] append/0.5 collector";
    expect_times(entries, {0.0, 0.75}, what, failures);
    expect_file_token(entries, 0, "seq_000000", what, failures);
    expect_file_token(entries, 1, "seq_000001", what, failures);
    for (const CollectorEntry& entry : entries) {
      if (entry.time == 0.5 || entry.time == 1.0 || entry.time == 1.5) {
        std::fprintf(stderr, "FAIL: %s: dropped entry at %.17g survives\n",
                     what.c_str(), entry.time);
        ++failures;
      }
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // Case 3: append=false truncates the collector and IGNORES the cutoff.
  {
    alouette::OutputSeries out(dir, label, grid, comm, format, false, 0.0);
    out.add("phi", solver.field(0));
    if (out.frame_count() != 0) {
      std::fprintf(stderr, "FAIL: [%s] truncate: frame_count=%d, expected 0\n",
                   tag.c_str(), out.frame_count());
      ++failures;
    }
    out.write(2.0);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    const std::vector<CollectorEntry> entries = read_pvd_collector(collector);
    const std::string what = "[" + tag + "] truncate collector";
    expect_times(entries, {2.0}, what, failures);
    expect_file_token(entries, 0, "seq_000000", what, failures);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

// A missing collector with append=true starts a new series at frame zero.
void scenario_missing(const std::string& root,
                      alouette::StabilizedSemiImplicit& solver,
                      alouette::OutputFormat format, int rank, int& failures) {
  const std::string tag = alouette::output_format_name(format);
  const std::string dir = root + "/missing";
  const std::string label = "miss";
  const std::string collector = dir + "/" + label + ".pvd";
  const alouette::OutputGrid grid = alouette::output_grid(solver.grid());
  void* comm = alouette::Runtime::mpi_comm();

  {
    alouette::OutputSeries out(dir, label, grid, comm, format, true, kNan);
    out.add("phi", solver.field(0));
    if (out.frame_count() != 0) {
      std::fprintf(stderr,
                   "FAIL: [%s] missing collector: frame_count=%d, expected 0\n",
                   tag.c_str(), out.frame_count());
      ++failures;
    }
    out.write(0.25);
    if (rank == 0 && !std::filesystem::exists(out.frame_path(0))) {
      std::fprintf(stderr, "FAIL: [%s] missing collector: %s was not written\n",
                   tag.c_str(), out.frame_path(0).c_str());
      ++failures;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    const std::vector<CollectorEntry> entries = read_pvd_collector(collector);
    const std::string what = "[" + tag + "] missing collector";
    expect_times(entries, {0.25}, what, failures);
    expect_file_token(entries, 0, "miss_000000", what, failures);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

// A valid empty collector (created without writes) stays appendable at frame
// zero.
void scenario_empty(const std::string& root,
                    alouette::StabilizedSemiImplicit& solver,
                    alouette::OutputFormat format, int rank, int& failures) {
  const std::string tag = alouette::output_format_name(format);
  const std::string dir = root + "/empty";
  const std::string label = "empty";
  const std::string collector = dir + "/" + label + ".pvd";
  const alouette::OutputGrid grid = alouette::output_grid(solver.grid());
  void* comm = alouette::Runtime::mpi_comm();

  {
    alouette::OutputSeries out(dir, label, grid, comm, format, false, kNan);
    out.add("phi", solver.field(0));
    if (out.frame_count() != 0) {
      std::fprintf(stderr, "FAIL: [%s] empty: frame_count=%d, expected 0\n",
                   tag.c_str(), out.frame_count());
      ++failures;
    }
    // No write(): the collector on disk is a valid, empty document.
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    const std::string bytes = slurp(collector);
    if (bytes.find("<VTKFile") == std::string::npos ||
        bytes.find("<Collection>") == std::string::npos ||
        bytes.find("</Collection>") == std::string::npos ||
        bytes.find("</VTKFile>") == std::string::npos ||
        bytes.find("<DataSet") != std::string::npos) {
      std::fprintf(stderr,
                   "FAIL: [%s] empty: the collector is not a valid empty "
                   "document\n",
                   tag.c_str());
      ++failures;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  {
    alouette::OutputSeries out(dir, label, grid, comm, format, true, kNan);
    out.add("phi", solver.field(0));
    if (out.frame_count() != 0) {
      std::fprintf(stderr,
                   "FAIL: [%s] empty collector did not resume at frame zero "
                   "(frame_count=%d)\n",
                   tag.c_str(), out.frame_count());
      ++failures;
    }
    out.write(0.5);
    if (rank == 0 && !std::filesystem::exists(out.frame_path(0))) {
      std::fprintf(stderr, "FAIL: [%s] empty collector: %s was not written\n",
                   tag.c_str(), out.frame_path(0).c_str());
      ++failures;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    const std::vector<CollectorEntry> entries = read_pvd_collector(collector);
    const std::string what = "[" + tag + "] empty collector";
    expect_times(entries, {0.5}, what, failures);
    expect_file_token(entries, 0, "empty_000000", what, failures);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

int run_pvd(const std::string& root) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  int failures = 0;

  // Rank 0 removes the stale test root BEFORE the solver is constructed;
  // the barrier keeps a lagging rank from deleting the tree rank 0 has
  // already re-created.
  if (rank == 0) {
    std::filesystem::remove_all(root);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  // VtiAscii and VtiBinary share the .pvd collector, so both are covered.
  for (const alouette::OutputFormat format :
       {alouette::OutputFormat::VtiAscii, alouette::OutputFormat::VtiBinary}) {
    const std::string root_format =
        root + "/" + alouette::output_format_name(format);
    scenario_sequence(root_format, solver, format, rank, failures);
    scenario_missing(root_format, solver, format, rank, failures);
    scenario_empty(root_format, solver, format, rank, failures);
    // Arbitrary text: refused before truncation, bytes unchanged. This is
    // the defect case and fails before the parser is hardened.
    scenario_malformed(root_format, solver, format, rank, "arbitrary", "bad",
                       kArbitraryText, true, false, failures);
    // Truncated entry: already refused before the fix (characterization).
    scenario_malformed(root_format, solver, format, rank, "truncated", "trunc",
                       kTruncatedText, false, false, failures);
    // On np=2 the malformed file is planted on rank 0 and EVERY rank must
    // refuse collectively.
    scenario_malformed(root_format, solver, format, rank, "collective", "col",
                       kArbitraryText, true, true, failures);
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0 && total == 0) {
    std::printf("PASS: PVD append/restart collector contract (np=%d, ascii + "
                "binary)\n",
                np);
  }
  return total == 0 ? 0 : 1;
}

}  // namespace

/**
 * \brief Test entry point: `test_io_resume <pvd> <directory>`.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init; after init, argv[1]
 *             selects the collector mode (`pvd`; task 2 adds `xdmf`) and
 *             argv[2] is the scratch directory.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string mode = (argc > 1) ? argv[1] : "pvd";
  const std::string dir = (argc > 2) ? argv[2] : "out_io_resume";
  int rc = 1;
  if (mode == "pvd") {
    rc = run_pvd(dir);
  } else {
    std::fprintf(stderr, "FAIL: unknown mode '%s' (expected 'pvd')\n",
                 mode.c_str());
  }
  alouette::Runtime::finalize();
  return rc;
}
