// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_offline_batch.cxx
 * \brief S1 gate: the offline batch's I/O round trip -- a macro dump in, an
 *        exact homogeneous-cell response table out, and every refusal loud.
 * \author Tommaso Barani
 *
 * WHY THIS GATE EXISTS. The offline variant (docs/DESIGN_SLOTH_COUPLING.md
 * 3.10 and 6) makes a TEXT FILE the interface between the macro solver and
 * alouette: SLOTH writes a dump, `alouette_offline_batch` writes a table, SLOTH
 * reads it back. A file interface is the one kind that fails silently -- a
 * misread row produces a plausible number, not a crash -- so the format needs
 * a gate on both halves of the trip and on the refusals.
 *
 * WHAT IT PINS.
 *
 * 1. THE HOMOGENEOUS RESPONSE IS EXACT. Each material point is a uniform
 *    layer, so the M4 cell's answer is `lambda* = lambda I` and
 *    `<J> = lambda* . E` (the ABI's positive-conductivity convention). The
 *    fixture carries two layers (40 below the interface, 2 above), a pure-x
 *    load on one point and a two-component load on the other, so a transposed
 *    tensor, a swapped layer assignment or a dropped gradient component all
 *    fail. The references are analytic, not recorded output.
 *
 * 2. THE TABLE IS STEP-INVARIANT IN lambda*. S1's microstructure is
 *    time-constant, and the SLOTH reader is specified to REFUSE a table whose
 *    lambda* moves. That contract is only worth having if the writer's output
 *    actually satisfies it, so the two steps are compared EXACTLY (the %.17g
 *    round trip is exact for IEEE doubles).
 *
 * 3. THE REFUSALS ARE LOUD AND LEAVE NO TABLE. A wrong format version, a
 *    missing row, an out-of-order row, a 3D dump, a non-positive conductivity,
 *    an interface outside the extent, a straddling element, a quadrature
 *    geometry that moves between steps, a NaN gradient, a z layer axis and
 *    trailing content are each refused with a non-zero exit AND no output
 *    file. The last half is the load-bearing one: a refusal that
 *    leaves a half table is indistinguishable, to the macro side, from a
 *    successful run with a short table.
 *
 * The batch is a SEPARATE PROCESS (`std::system`), exactly as S1 runs it. That
 * is deliberate: this test never calls the C ABI itself, so it cannot mask an
 * ABI/lifecycle bug behind a shared runtime. The batch's own lifecycle is the
 * ABI gates' (t.abi) job.
 *
 * WHAT IS NOT COVERED, RECORDED RATHER THAN ASSUMED. A genuinely 3D batch is
 * not exercised: S1 refuses it by design, and the refusal is what is gated. The
 * wall-time behaviour at 400 material points is S2's measurement, not this
 * gate's.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gold.h"

namespace {

/// Checks failed so far; the exit code.
int g_failures = 0;

/// The conductivity below the interface in the fixture.
constexpr double kLambdaBelow = 40.0;
/// The conductivity above the interface in the fixture.
constexpr double kLambdaAbove = 2.0;
/// The fixture's interface position along the layer axis.
constexpr double kInterface = 0.5;
/// The exact comparison tolerance for the analytic anchors. The uniform cell
/// converges at its first iteration with a zero polarization, so the only
/// error left is floating-point roundoff.
constexpr double kTolerance = 1e-12;

/**
 * \brief Report one check.
 * \param ok   The condition.
 * \param what What the check establishes.
 */
void check(bool ok, const std::string& what) {
  std::printf("%-72s %s\n", what.c_str(), ok ? "ok" : "FAILED");
  if (!ok) {
    ++g_failures;
  }
}

/**
 * \brief Write a file from a list of lines.
 * \param path  The file.
 * \param lines The lines, written with a trailing newline each.
 * \return True on success.
 */
bool write_lines(const std::string& path,
                 const std::vector<std::string>& lines) {
  std::ofstream out(path);
  if (!out) {
    return false;
  }
  for (const std::string& line : lines) {
    out << line << '\n';
  }
  out.flush();
  return static_cast<bool>(out);
}

/**
 * \brief The canonical macro dump the gate perturbs.
 *
 * Two steps, two material points, two quadrature points each, layers along x
 * with the interface at 0.5 and the element boundary ON the interface (the
 * batch refuses a straddling element). Element 0 sits below the interface and
 * element 1 above it; element 1 carries a y gradient so the response's second
 * component is exercised.
 *
 * \return The lines.
 */
std::vector<std::string> canonical_dump() {
  return {
      "alouette-macro-dump 1",
      "dim 2",
      "extent 1 1 1",
      "n_steps 2",
      "n_material_points 2",
      "n_qp 2",
      // Step 0: element 0 mean gradient (0.4, 0), element 1 (0.2, 0.2).
      "step 0 time 0 dt 0.1",
      "qp 0 0 0.25 0.25 0 0.3 0 0 300",
      "qp 0 1 0.25 0.75 0 0.5 0 0 300",
      "qp 1 0 0.75 0.25 0 0.1 0 0 300",
      "qp 1 1 0.75 0.75 0 0.3 0.4 0 300",
      // Step 1: element 0 (0.6, 0), element 1 (0.3, 0.2).
      "step 1 time 0.1 dt 0.1",
      "qp 0 0 0.25 0.25 0 0.5 0 0 300",
      "qp 0 1 0.25 0.75 0 0.7 0 0 300",
      "qp 1 0 0.75 0.25 0 0.2 0 0 300",
      "qp 1 1 0.75 0.75 0 0.4 0.4 0 300",
  };
}

/**
 * \brief The default command line for a fixture.
 * \param in  The dump path.
 * \param out The table path.
 * \return The arguments, before any per-case override.
 */
std::vector<std::string> base_args(const std::string& in,
                                   const std::string& out) {
  return {"--in",  in,          "--out",       out,        "--lambda",
          "40",   "2",          "--interface", "0.5",      "--layer-axis",
          "x"};
}

/**
 * \brief Run the batch as a child process.
 * \param binary The batch executable.
 * \param args   Its arguments.
 * \return The child's wait status (0 is success).
 */
int run_batch(const std::string& binary,
              const std::vector<std::string>& args) {
  std::string command = "\"" + binary + "\"";
  for (const std::string& argument : args) {
    command += " \"" + argument + "\"";
  }
  return std::system(command.c_str());
}

/**
 * \brief One material point's row of the response table.
 */
struct TableRow {
  /// The material point.
  int element = 0;
  /// The effective conductivity, row-major.
  double lambda[4] = {0.0, 0.0, 0.0, 0.0};
  /// The mean current.
  double current[2] = {0.0, 0.0};
};

/**
 * \brief One step's rows.
 */
struct TableStep {
  /// The macro time the row was produced at.
  double time = 0.0;
  /// The rows, in file order.
  std::vector<TableRow> rows;
};

/**
 * \brief The parsed response table.
 */
struct Table {
  /// The first line, verbatim (the tag and version check).
  std::string tag;
  /// The declared dimension.
  int dim = 0;
  /// The declared step count.
  int n_steps = 0;
  /// The declared material-point count.
  int n_material_points = 0;
  /// The steps.
  std::vector<TableStep> steps;
};

/**
 * \brief Parse a response table, refusing anything the writer should not emit.
 * \param path The table.
 * \param ok   Output: false when the file is malformed.
 * \return The table (empty on failure).
 */
Table read_table(const std::string& path, bool* ok) {
  *ok = false;
  std::ifstream in(path);
  if (!in) {
    return Table{};
  }
  Table table;
  std::string line;
  if (!std::getline(in, line)) {
    return Table{};
  }
  table.tag = line;
  auto next = [&](std::istringstream& stream) {
    if (!std::getline(in, line)) {
      return false;
    }
    stream.clear();
    stream.str(line);
    return true;
  };
  std::istringstream stream;
  std::string keyword;
  if (!next(stream) || !(stream >> keyword >> table.dim) || keyword != "dim") {
    return Table{};
  }
  if (!next(stream) ||
      !(stream >> keyword >> table.n_steps) || keyword != "n_steps") {
    return Table{};
  }
  if (!next(stream) || !(stream >> keyword >> table.n_material_points) ||
      keyword != "n_material_points") {
    return Table{};
  }
  table.steps.resize(static_cast<std::size_t>(table.n_steps));
  for (int s = 0; s < table.n_steps; ++s) {
    int index = -1;
    std::string first;
    std::string second;
    if (!next(stream) ||
        !(stream >> first >> index >> second >> table.steps[s].time) ||
        first != "step" || second != "time" || index != s) {
      return Table{};
    }
    table.steps[s].rows.resize(
        static_cast<std::size_t>(table.n_material_points));
    for (int e = 0; e < table.n_material_points; ++e) {
      TableRow& row = table.steps[s].rows[static_cast<std::size_t>(e)];
      if (!next(stream) ||
          !(stream >> keyword >> row.element >> row.lambda[0] >>
            row.lambda[1] >> row.lambda[2] >> row.lambda[3] >>
            row.current[0] >> row.current[1]) ||
          keyword != "point" || row.element != e) {
        return Table{};
      }
    }
  }
  *ok = true;
  return table;
}

/**
 * \brief The positive case: the exact homogeneous response, both steps.
 * \param binary The batch executable.
 */
void positive_case(const std::string& binary) {
  const std::string dump = "offline_batch_ok.dump";
  const std::string table = "offline_batch_ok.table";
  std::filesystem::remove(dump);
  std::filesystem::remove(table);
  check(write_lines(dump, canonical_dump()), "write the canonical macro dump");

  const int status = run_batch(binary, base_args(dump, table));
  check(status == 0, "the batch accepts the canonical dump");
  bool parsed = false;
  const Table result = read_table(table, &parsed);
  check(parsed, "the response table parses");
  if (!parsed) {
    return;
  }
  check(result.tag == "alouette-response-table 1",
        "the table's tag and version");
  check(result.dim == 2, "the table declares dim 2");
  check(result.n_steps == 2, "the table declares two steps");
  check(result.n_material_points == 2, "the table declares two material points");
  if (result.steps.size() != 2) {
    return;
  }
  const TableRow& below = result.steps[0].rows[0];
  const TableRow& above = result.steps[0].rows[1];
  // The analytic anchor: a uniform cell's lambda* is lambda I, exactly.
  g_failures += gold::check("offline.lambda_below_xx", below.lambda[0],
                            kLambdaBelow, kTolerance);
  g_failures += gold::check("offline.lambda_below_yy", below.lambda[3],
                            kLambdaBelow, kTolerance);
  g_failures += gold::check_abs("offline.lambda_below_xy", below.lambda[1],
                                0.0, kTolerance);
  g_failures += gold::check("offline.lambda_above_xx", above.lambda[0],
                            kLambdaAbove, kTolerance);
  g_failures += gold::check("offline.lambda_above_yy", above.lambda[3],
                            kLambdaAbove, kTolerance);
  g_failures += gold::check_abs("offline.lambda_above_yx", above.lambda[2],
                                0.0, kTolerance);
  // <J> = lambda* . E, with the fixture's element means (0.4, 0) and
  // (0.2, 0.2).
  g_failures += gold::check("offline.current_below_x", below.current[0],
                            kLambdaBelow * 0.4, kTolerance);
  g_failures += gold::check_abs("offline.current_below_y", below.current[1],
                                0.0, kTolerance);
  g_failures += gold::check("offline.current_above_x", above.current[0],
                            kLambdaAbove * 0.2, kTolerance);
  g_failures += gold::check("offline.current_above_y", above.current[1],
                            kLambdaAbove * 0.2, kTolerance);
  // The second step's loads: (0.6, 0) and (0.3, 0.2).
  const TableRow& below1 = result.steps[1].rows[0];
  const TableRow& above1 = result.steps[1].rows[1];
  g_failures += gold::check("offline.step1.current_below_x", below1.current[0],
                            kLambdaBelow * 0.6, kTolerance);
  g_failures += gold::check("offline.step1.current_above_x", above1.current[0],
                            kLambdaAbove * 0.3, kTolerance);
  g_failures += gold::check("offline.step1.current_above_y", above1.current[1],
                            kLambdaAbove * 0.2, kTolerance);
  // The step invariance the SLOTH reader relies on: bit-exact through the
  // %.17g round trip.
  bool invariant = true;
  for (int i = 0; i < 4; ++i) {
    invariant = invariant && below.lambda[i] == below1.lambda[i] &&
                above.lambda[i] == above1.lambda[i];
  }
  check(invariant, "lambda* is step-invariant (exact)");
}

/**
 * \brief One refusal case: non-zero exit and NO table left behind.
 * \param binary The batch executable.
 * \param what   The case's description.
 * \param lines  The dump to write.
 * \param args   The complete command line.
 */
void refusal_case(const std::string& binary, const std::string& what,
                  const std::vector<std::string>& lines,
                  const std::vector<std::string>& args) {
  const std::string dump = "offline_batch_refusal.dump";
  const std::string table = "offline_batch_refusal.table";
  std::filesystem::remove(dump);
  std::filesystem::remove(table);
  check(write_lines(dump, lines), what + ": fixture written");
  const int status = run_batch(binary, args);
  check(status != 0, what + ": refused");
  check(!std::filesystem::exists(table), what + ": no table written");
}

}  // namespace

/**
 * \brief The gate's entry point.
 * \param argc The argument count; `argv[1]` is the batch executable.
 * \param argv The arguments.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s <alouette_offline_batch executable>\n", argv[0]);
    return 2;
  }
  const std::string binary = argv[1];
  std::printf("S1 offline batch: %s\n", binary.c_str());

  positive_case(binary);

  // ---- the refusals -----------------------------------------------------
  const std::string dump = "offline_batch_refusal.dump";
  const std::string table = "offline_batch_refusal.table";

  {
    std::vector<std::string> lines = canonical_dump();
    lines[0] = "alouette-macro-dump 2";
    refusal_case(binary, "wrong format version", lines,
                 base_args(dump, table));
  }
  {
    std::vector<std::string> lines = canonical_dump();
    lines.erase(lines.begin() + 8);  // drop `qp 0 1 ...`
    refusal_case(binary, "missing row", lines, base_args(dump, table));
  }
  {
    std::vector<std::string> lines = canonical_dump();
    std::swap(lines[7], lines[8]);  // element 0's qp rows out of order
    refusal_case(binary, "out-of-order row", lines, base_args(dump, table));
  }
  {
    std::vector<std::string> lines = canonical_dump();
    lines[1] = "dim 3";
    refusal_case(binary, "3D dump", lines, base_args(dump, table));
  }
  {
    std::vector<std::string> args = base_args(dump, table);
    args[5] = "-1";  // --lambda -1 2
    refusal_case(binary, "non-positive conductivity", canonical_dump(), args);
  }
  {
    std::vector<std::string> args = base_args(dump, table);
    args[8] = "1.5";  // --interface 1.5, outside [0, 1]
    refusal_case(binary, "interface outside the extent", canonical_dump(),
                 args);
  }
  {
    std::vector<std::string> lines = canonical_dump();
    // Move element 0's second point across the interface in BOTH steps (the
    // geometry is time-invariant, so moving it in one step would trip that
    // refusal instead): [0.25, 0.75] now straddles 0.5.
    lines[8] = "qp 0 1 0.75 0.75 0 0.5 0 0 300";
    lines[13] = "qp 0 1 0.75 0.75 0 0.7 0 0 300";
    refusal_case(binary, "straddling material point", lines,
                 base_args(dump, table));
  }
  {
    // The refusal the straddling case above deliberately steers around: the
    // S1 geometry is time-invariant, so a quadrature point that moves between
    // steps is refused rather than resolved by picking one step's reading.
    // The move is element 0's first point from x = 0.25 to x = 0.30 in step 1
    // ONLY: still below the interface and inside the extent, so the exclusivity
    // is the point -- nothing but the time-invariance check can reject this
    // dump, and a case that also straddled would pass for the wrong reason.
    // Added because the S1 oracle-gate review (2026-10-24) found this refusal
    // documented (docs/DESIGN_SLOTH_COUPLING.md, the S1 exchange format's
    // loud-refusal list) and implemented, but unpinned: a documented refusal
    // no gate exercises is an untested path.
    std::vector<std::string> lines = canonical_dump();
    lines[12] = "qp 0 0 0.3 0.25 0 0.5 0 0 300";
    refusal_case(binary, "moving quadrature geometry between steps", lines,
                 base_args(dump, table));
  }
  {
    // `operator>>` refuses the literal `nan`/`inf` spellings itself (measured
    // with libstdc++), so this case exercises the non-numeric half of the
    // number guard. The `isfinite` half is live on the command line, where
    // `strtod` does accept those spellings -- the case below it.
    std::vector<std::string> lines = canonical_dump();
    lines[7] = "qp 0 0 0.25 0.25 0 nan 0 0 300";
    refusal_case(binary, "non-numeric gradient", lines, base_args(dump, table));
  }
  {
    std::vector<std::string> args = base_args(dump, table);
    args[8] = "nan";  // --interface nan: strtod accepts it, the guard refuses
    refusal_case(binary, "non-finite interface", canonical_dump(), args);
  }
  {
    std::vector<std::string> args = base_args(dump, table);
    args[10] = "z";  // --layer-axis z on a 2D dump
    refusal_case(binary, "z layer axis on a 2D dump", canonical_dump(), args);
  }
  {
    std::vector<std::string> lines = canonical_dump();
    lines.push_back("qp 0 0 0.25 0.25 0 0.3 0 0 300");
    refusal_case(binary, "trailing content", lines, base_args(dump, table));
  }

  std::printf("%s\n", g_failures == 0 ? "PASS" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
