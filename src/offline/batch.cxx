// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file batch.cxx
 * \brief The S1 offline batch: a macro dump in, a `lambda*(t)` response table
 *        out, through the frozen C ABI.
 * \author Tommaso Barani
 *
 * WHY THIS PROGRAM EXISTS. S1 is the offline variant of the coupling
 * (docs/DESIGN_SLOTH_COUPLING.md 3.10 and 6): SLOTH writes the macro states it
 * would have fed to the micro solver, this program computes the responses in a
 * separate process, and SLOTH re-reads the table. The separate process is the
 * point -- it needs no shared runtime, no MPI handshake and no link against
 * libalouette_core, because the two sides exchange text.
 *
 * IT CONSUMES THE FROZEN ABI, IT DOES NOT EXTEND IT. Every micro operation goes
 * through include/alouette/coupling/alouette_micro.h at
 * ALOUETTE_MICRO_ABI_VERSION 2: one thermal handle per material point, the
 * uniform layer conductivity through set_microstructure, one solve, then per
 * macro step the element-averaged gradient through set_macro_state and the
 * response through effective/flux. It selects AL_MICRO_CASE_T0 EXPLICITLY: the
 * S1 batch is the isothermal case, and v2 refuses a configuration that leaves
 * the selector unset rather than defaulting it. A batch that needed a new ABI
 * entry point would be an ABI bump, and S1 would stop there rather than bump
 * it.
 *
 * WHY ONE SOLVE AND NOT ONE PER STEP. The cell problem is linear and the
 * microstructure is time-constant in S1, so lambda* depends on neither the
 * macro gradient nor the clock. The solve therefore runs once per material
 * point and every step only re-applies the load. That is the whole S1
 * simplification, and it is why the table's lambda* columns are step-invariant
 * BY CONSTRUCTION. The SLOTH reader is expected to REFUSE a time-varying
 * table: accepting one would silently imply an evolving microstructure, which
 * is S3 scope and not what this program computed.
 *
 * THE WRITE IS TRANSACTIONAL. The table goes to `<out>.tmp` and is renamed only
 * after every row has been produced, so a refusal leaves no half table for the
 * macro side to read as if it were an answer.
 *
 * THE FORMAT IS DOCUMENTED IN THE DESIGN NOTE (3.10, the S1 format block), not
 * only here. The two sides are separate programs, so the file IS the
 * interface; an interface that lives only in one side's source is how the two
 * drift apart. This file's parser is deliberately strict about the parts the
 * note fixes -- the tag and version, the row order, the finiteness of every
 * number, the layer geometry -- and its refusals name the line they came from.
 *
 * WHAT IT REFUSES, AND WHY EACH REFUSAL IS LOUD. A 3D dump (S1 is 2D only); a
 * format version it does not know (a version it guessed at would be a silent
 * misread); a missing, duplicated or out-of-order row (a short table is a wrong
 * answer that still looks plausible); a non-positive conductivity (the ABI
 * refuses it too, but the dump-level message names the material point); a
 * number the stream cannot read, or a non-finite one on the command line
 * (`strtod` accepts `nan`/`inf`, so that guard is live there; the stream
 * refuses the spellings itself, which is why the dump-side guard is defensive);
 * an
 * interface outside the extent or an element whose quadrature points STRADDLE
 * it (the layer assignment would be ambiguous, so the macro mesh must resolve
 * the layer boundary -- the test app's mesh does); and a dump whose quadrature
 * geometry moves between steps (the S1 geometry is time-invariant, so a moving
 * one means the writer and this reader disagree about what a step is).
 */
#include "alouette/coupling/alouette_micro.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/// The S1 format version this program reads and writes.
constexpr int kFormatVersion = 1;
/// The macro dump's first token.
constexpr char kDumpTag[] = "alouette-macro-dump";
/// The response table's first token.
constexpr char kTableTag[] = "alouette-response-table";
/// S1 is 2D: the cell is a 3D grid with `nz = 1`.
constexpr int kS1Dim = 2;
/// The default micro cell, in voxels per side.
constexpr int kDefaultCell = 16;
/// The default micro cell edge (a dimensionless S1 cell; the response is a
/// ratio, so the edge cancels).
constexpr double kDefaultCellSize = 1.0;
/// The coexistence pair the ABI requires for BOTH kinds. The S0 thermal
/// response does not read it (the S2 property map will); the spinodal pair is
/// the declared value the macro side uses.
constexpr double kCoexistenceLow = -1.0;
/// The upper member of the coexistence pair.
constexpr double kCoexistenceHigh = 1.0;
/// The macro-to-micro clock scale. The thermal kind is steady, so it is inert;
/// the ABI requires a positive value.
constexpr double kClockScale = 1.0;
/// Micro substeps per advance; inert for the steady kind.
constexpr int kSubsteps = 1;
/// The ABI's error-message buffer size used by this program.
constexpr int kErrorBuffer = 512;

/**
 * \brief Abort the batch with a message (the one error channel of this file).
 * \param message The refusal, including the file and line where it applies.
 */
[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error(message);
}

/**
 * \brief A line-oriented reader that skips blank lines and numbers the rest.
 *
 * Line numbers are part of the contract with the operator: a refusal that
 * cannot be located in a 200 000-line dump is a refusal nobody can act on.
 */
class LineReader {
 public:
  /**
   * \brief Open the file.
   * \param path The macro dump.
   */
  explicit LineReader(const std::string& path) : path_(path), in_(path) {
    if (!in_) {
      fail("cannot open the macro dump '" + path + "'");
    }
  }

  /**
   * \brief Read the next non-blank line.
   * \param line Output: the line, without its line terminator.
   * \return False at end of file.
   */
  bool next(std::string& line) {
    while (std::getline(in_, line)) {
      ++line_no_;
      if (!line.empty() && line.back() == '\r') {
        line.pop_back();
      }
      if (line.find_first_not_of(" \t") != std::string::npos) {
        return true;
      }
    }
    return false;
  }

  /**
   * \brief The current line's location, for messages.
   * \return `path:line`.
   */
  std::string where() const {
    return path_ + ":" + std::to_string(line_no_);
  }

 private:
  /// The dump's path, for messages.
  std::string path_;
  /// The stream.
  std::ifstream in_;
  /// The 1-based line counter.
  int line_no_ = 0;
};

/**
 * \brief Tokenize one line.
 * \param line  The line's text.
 * \param where The location, for messages.
 * \return The stream over the line's tokens.
 */
std::istringstream tokenize(const std::string& line,
                            const std::string& where) {
  std::istringstream stream(line);
  if (!stream) {
    fail(where + ": cannot tokenize the line");
  }
  return stream;
}

/**
 * \brief Consume a required keyword.
 * \param stream  The line's tokens.
 * \param keyword The exact token expected.
 * \param where   The location, for messages.
 */
void require_keyword(std::istringstream& stream, const char* keyword,
                     const std::string& where) {
  std::string token;
  if (!(stream >> token)) {
    fail(where + ": expected '" + keyword + "', found end of line");
  }
  if (token != keyword) {
    fail(where + ": expected '" + keyword + "', got '" + token + "'");
  }
}

/**
 * \brief Consume a required finite number.
 * \param stream The line's tokens.
 * \param where  The location, for messages.
 * \param what   The field's name, for messages.
 * \return The value.
 */
double require_double(std::istringstream& stream, const std::string& where,
                      const char* what) {
  double value = 0.0;
  if (!(stream >> value)) {
    fail(where + ": expected the number '" + std::string(what) +
         "', found end of line or a non-number");
  }
  if (!std::isfinite(value)) {
    fail(where + ": '" + std::string(what) + "' must be finite");
  }
  return value;
}

/**
 * \brief Consume a required non-negative integer.
 * \param stream The line's tokens.
 * \param where  The location, for messages.
 * \param what   The field's name, for messages.
 * \return The value.
 */
int require_int(std::istringstream& stream, const std::string& where,
                const char* what) {
  long long value = 0;
  if (!(stream >> value)) {
    fail(where + ": expected the integer '" + std::string(what) +
         "', found end of line or a non-integer");
  }
  if (value < 0) {
    fail(where + ": '" + std::string(what) + "' must be non-negative");
  }
  if (value > 1000000000LL) {
    fail(where + ": '" + std::string(what) + "' is implausibly large");
  }
  return static_cast<int>(value);
}

/**
 * \brief Refuse trailing content on a line that has been fully parsed.
 * \param stream The line's tokens.
 * \param where  The location, for messages.
 */
void require_end(std::istringstream& stream, const std::string& where) {
  std::string extra;
  if (stream >> extra) {
    fail(where + ": unexpected trailing token '" + extra + "'");
  }
}

/**
 * \brief One quadrature-point sample of the macro state.
 */
struct MacroSample {
  /// The macro element (0-based, the material point).
  int element = 0;
  /// The quadrature point within the element (0-based).
  int qp = 0;
  /// The physical coordinates of the point.
  double x = 0.0;
  /// The physical y coordinate.
  double y = 0.0;
  /// The physical z coordinate (0 on a 2D dump).
  double z = 0.0;
  /// The macro gradient, in the cell's units.
  double gradient[3] = {0.0, 0.0, 0.0};
  /// The macro temperature (K); S1 carries it, the ABI refuses a non-zero one.
  double temperature = 0.0;
};

/**
 * \brief One macro step: the clock and every material point's samples.
 */
struct MacroStep {
  /// The macro time (s).
  double time = 0.0;
  /// The macro step (s).
  double dt = 0.0;
  /// The samples, `(element, qp)` row-major.
  std::vector<MacroSample> samples;
};

/**
 * \brief The parsed macro dump.
 */
struct MacroDump {
  /// The macro dimension (S1: 2).
  int dim = 0;
  /// The macro extent along x, y, z (z unused at dim 2).
  double extent[3] = {0.0, 0.0, 0.0};
  /// The number of material points (macro elements).
  int n_material_points = 0;
  /// The quadrature points per element.
  int n_qp = 0;
  /// The steps, in file order.
  std::vector<MacroStep> steps;
};

/**
 * \brief Parse and validate a macro dump.
 * \param path The file.
 * \return The dump; every refusal names the offending line.
 */
MacroDump parse_dump(const std::string& path) {
  LineReader reader(path);
  MacroDump dump;

  std::string line;
  auto next_or_fail = [&](const char* what) -> std::istringstream {
    if (!reader.next(line)) {
      fail(path + ": unexpected end of file while reading " +
           std::string(what));
    }
    return tokenize(line, reader.where());
  };

  // The tag line: the format's identity and version, checked before anything
  // else so a foreign file is refused by name rather than misparsed.
  {
    std::istringstream stream = next_or_fail("the format tag");
    const std::string where = reader.where();
    require_keyword(stream, kDumpTag, where);
    const int version = require_int(stream, where, "version");
    require_end(stream, where);
    if (version != kFormatVersion) {
      fail(where + ": " + kDumpTag + " version " + std::to_string(version) +
           " is not the version this batch reads (" +
           std::to_string(kFormatVersion) + ")");
    }
  }

  {
    std::istringstream stream = next_or_fail("'dim'");
    const std::string where = reader.where();
    require_keyword(stream, "dim", where);
    dump.dim = require_int(stream, where, "dim");
    require_end(stream, where);
    if (dump.dim != kS1Dim) {
      fail(where + ": dim " + std::to_string(dump.dim) +
           " is refused: S1 is 2D only (a 3D dump is S2 scope)");
    }
  }

  {
    std::istringstream stream = next_or_fail("'extent'");
    const std::string where = reader.where();
    require_keyword(stream, "extent", where);
    dump.extent[0] = require_double(stream, where, "extent x");
    dump.extent[1] = require_double(stream, where, "extent y");
    dump.extent[2] = require_double(stream, where, "extent z");
    require_end(stream, where);
    for (int axis = 0; axis < 3; ++axis) {
      if (!(dump.extent[axis] > 0.0)) {
        fail(where + ": extent component " + std::to_string(axis) +
             " must be positive");
      }
    }
  }

  {
    std::istringstream stream = next_or_fail("'n_steps'");
    const std::string where = reader.where();
    require_keyword(stream, "n_steps", where);
    const int n_steps = require_int(stream, where, "n_steps");
    require_end(stream, where);
    if (n_steps < 1) {
      fail(where + ": n_steps must be at least 1");
    }
    dump.steps.resize(static_cast<std::size_t>(n_steps));
  }

  {
    std::istringstream stream = next_or_fail("'n_material_points'");
    const std::string where = reader.where();
    require_keyword(stream, "n_material_points", where);
    dump.n_material_points =
        require_int(stream, where, "n_material_points");
    require_end(stream, where);
    if (dump.n_material_points < 1) {
      fail(where + ": n_material_points must be at least 1");
    }
  }

  {
    std::istringstream stream = next_or_fail("'n_qp'");
    const std::string where = reader.where();
    require_keyword(stream, "n_qp", where);
    dump.n_qp = require_int(stream, where, "n_qp");
    require_end(stream, where);
    if (dump.n_qp < 1) {
      fail(where + ": n_qp must be at least 1");
    }
  }

  const std::size_t samples_per_step =
      static_cast<std::size_t>(dump.n_material_points) *
      static_cast<std::size_t>(dump.n_qp);
  for (std::size_t s = 0; s < dump.steps.size(); ++s) {
    MacroStep& step = dump.steps[s];
    {
      std::istringstream stream = next_or_fail("a 'step' line");
      const std::string where = reader.where();
      require_keyword(stream, "step", where);
      const int index = require_int(stream, where, "step index");
      require_keyword(stream, "time", where);
      step.time = require_double(stream, where, "time");
      require_keyword(stream, "dt", where);
      step.dt = require_double(stream, where, "dt");
      require_end(stream, where);
      if (index != static_cast<int>(s)) {
        fail(where + ": step index " + std::to_string(index) +
             " is out of order (expected " + std::to_string(s) + ")");
      }
      if (step.time < 0.0) {
        fail(where + ": time must be non-negative");
      }
      if (!(step.dt > 0.0)) {
        fail(where + ": dt must be positive");
      }
    }
    step.samples.resize(samples_per_step);
    for (std::size_t r = 0; r < samples_per_step; ++r) {
      std::istringstream stream = next_or_fail("a 'qp' row");
      const std::string where = reader.where();
      require_keyword(stream, "qp", where);
      MacroSample& sample = step.samples[r];
      sample.element = require_int(stream, where, "element");
      sample.qp = require_int(stream, where, "qp");
      sample.x = require_double(stream, where, "x");
      sample.y = require_double(stream, where, "y");
      sample.z = require_double(stream, where, "z");
      sample.gradient[0] = require_double(stream, where, "gradient x");
      sample.gradient[1] = require_double(stream, where, "gradient y");
      sample.gradient[2] = require_double(stream, where, "gradient z");
      sample.temperature = require_double(stream, where, "temperature");
      require_end(stream, where);
      // The documented row order is (element, qp) row-major. Enforcing it is
      // what makes "a row is missing" detectable at all: a coverage set would
      // accept a file that repeats one point and drops another.
      const std::size_t expected_element =
          r / static_cast<std::size_t>(dump.n_qp);
      const std::size_t expected_qp =
          r % static_cast<std::size_t>(dump.n_qp);
      if (sample.element != static_cast<int>(expected_element) ||
          sample.qp != static_cast<int>(expected_qp)) {
        fail(where + ": row out of order: got element " +
             std::to_string(sample.element) + " qp " +
             std::to_string(sample.qp) + ", expected element " +
             std::to_string(expected_element) + " qp " +
             std::to_string(expected_qp) +
             " (rows are ordered step, element, qp)");
      }
    }
  }

  if (reader.next(line)) {
    fail(reader.where() + ": trailing content after the last step");
  }
  return dump;
}

/**
 * \brief The batch's command line.
 */
struct BatchOptions {
  /// The macro dump.
  std::string input;
  /// The response table to write.
  std::string output;
  /// The conductivity below the interface along the layer axis.
  double lambda_below = 0.0;
  /// The conductivity above the interface along the layer axis.
  double lambda_above = 0.0;
  /// The interface position along the layer axis.
  double interface = 0.0;
  /// The layer axis: 0 = x, 1 = y, 2 = z.
  int axis = 0;
  /// The micro cell, in voxels, `{nx, ny}`.
  int cell[2] = {kDefaultCell, kDefaultCell};
  /// The micro cell edge, `{lx, ly}`.
  double cell_size[2] = {kDefaultCellSize, kDefaultCellSize};
};

/**
 * \brief Print the batch's usage and the format's identity.
 * \param program `argv[0]`.
 */
void print_usage(const char* program) {
  std::printf(
      "usage: %s --in <dump> --out <table> --lambda <below> <above>\n"
      "          --interface <position> --layer-axis <x|y|z>\n"
      "          [--cell <nx> <ny>] [--cell-size <lx> <ly>]\n"
      "\n"
      "The S1 offline batch: read a '%s %d' macro dump, solve one steady M4\n"
      "cell per material point through the frozen C ABI, and write a\n"
      "'%s %d' response table.\n"
      "\n"
      "The material points are HOMOGENEOUS layered cells: each element's\n"
      "conductivity is the layer value its quadrature points sit in, so the\n"
      "response is exact (lambda* = lambda I). An element whose quadrature\n"
      "points straddle the interface is refused: the macro mesh must resolve\n"
      "the layer boundary.\n",
      program, kDumpTag, kFormatVersion, kTableTag, kFormatVersion);
}

/**
 * \brief Consume one required flag's values.
 * \param argc  The argument count.
 * \param index The flag's index; advanced past its values on return.
 * \param count The number of values the flag takes.
 * \param flag  The flag's spelling, for messages.
 * \return The first value's index.
 */
int require_values(int argc, int* index, int count, const char* flag) {
  if (*index + count >= argc) {
    fail(std::string("the option ") + flag + " takes " +
         std::to_string(count) + " value(s)");
  }
  const int first = *index + 1;
  *index += count;
  return first;
}

/**
 * \brief Parse a double argument.
 * \param text The argument text.
 * \param flag The flag's spelling, for messages.
 * \return The value.
 */
double parse_argument_double(const char* text, const char* flag) {
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0') {
    fail(std::string("the option ") + flag + " expects a number, got '" +
         text + "'");
  }
  if (!std::isfinite(value)) {
    fail(std::string("the option ") + flag + " must be finite");
  }
  return value;
}

/**
 * \brief Parse an integer argument.
 * \param text The argument text.
 * \param flag The flag's spelling, for messages.
 * \return The value.
 */
int parse_argument_int(const char* text, const char* flag) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0') {
    fail(std::string("the option ") + flag + " expects an integer, got '" +
         text + "'");
  }
  if (value < 1 || value > 1000000L) {
    fail(std::string("the option ") + flag + " must be in [1, 1000000]");
  }
  return static_cast<int>(value);
}

/**
 * \brief Parse and validate the command line.
 * \param argc The argument count.
 * \param argv The arguments.
 * \return The options; a refusal names the offending flag.
 */
BatchOptions parse_options(int argc, char** argv) {
  BatchOptions options;
  bool have_input = false;
  bool have_output = false;
  bool have_lambda = false;
  bool have_interface = false;
  bool have_axis = false;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help" || flag == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else if (flag == "--in") {
      const int first = require_values(argc, &i, 1, "--in");
      options.input = argv[first];
      have_input = true;
    } else if (flag == "--out") {
      const int first = require_values(argc, &i, 1, "--out");
      options.output = argv[first];
      have_output = true;
    } else if (flag == "--lambda") {
      const int first = require_values(argc, &i, 2, "--lambda");
      options.lambda_below =
          parse_argument_double(argv[first], "--lambda");
      options.lambda_above =
          parse_argument_double(argv[first + 1], "--lambda");
      have_lambda = true;
    } else if (flag == "--interface") {
      const int first = require_values(argc, &i, 1, "--interface");
      options.interface =
          parse_argument_double(argv[first], "--interface");
      have_interface = true;
    } else if (flag == "--layer-axis") {
      const int first = require_values(argc, &i, 1, "--layer-axis");
      const std::string axis = argv[first];
      if (axis == "x") {
        options.axis = 0;
      } else if (axis == "y") {
        options.axis = 1;
      } else if (axis == "z") {
        options.axis = 2;
      } else {
        fail("--layer-axis expects x, y or z, got '" + axis + "'");
      }
      have_axis = true;
    } else if (flag == "--cell") {
      const int first = require_values(argc, &i, 2, "--cell");
      options.cell[0] = parse_argument_int(argv[first], "--cell");
      options.cell[1] = parse_argument_int(argv[first + 1], "--cell");
    } else if (flag == "--cell-size") {
      const int first = require_values(argc, &i, 2, "--cell-size");
      options.cell_size[0] =
          parse_argument_double(argv[first], "--cell-size");
      options.cell_size[1] =
          parse_argument_double(argv[first + 1], "--cell-size");
      if (!(options.cell_size[0] > 0.0) || !(options.cell_size[1] > 0.0)) {
        fail("--cell-size must be positive on both axes");
      }
    } else {
      fail("unknown argument '" + flag + "' (see --help)");
    }
  }
  if (!have_input || !have_output || !have_lambda || !have_interface ||
      !have_axis) {
    fail(
        "--in, --out, --lambda, --interface and --layer-axis are all required "
        "(see --help)");
  }
  if (!(options.lambda_below > 0.0) || !(options.lambda_above > 0.0)) {
    fail("--lambda values must be positive (got " +
         std::to_string(options.lambda_below) + " and " +
         std::to_string(options.lambda_above) + ")");
  }
  if (options.input.empty() || options.output.empty()) {
    fail("--in and --out must not be empty");
  }
  if (options.axis == 2) {
    fail("--layer-axis z is refused: the dump is 2D (dim 2), so z is not a "
         "layer axis");
  }
  return options;
}

/**
 * \brief Derive each material point's layer conductivity from its geometry.
 *
 * The layer rule: a point whose layer-axis coordinate is at or below the
 * interface takes `lambda_below`, otherwise `lambda_above`. An element whose
 * samples straddle the interface is refused -- a half-and-half cell would make
 * the material point's conductivity depend on a sub-element geometry the macro
 * side never declared.
 *
 * \param dump      The parsed dump.
 * \param options   The command line (axis, interface, both conductivities).
 * \return One conductivity per material point.
 */
std::vector<double> derive_lambdas(const MacroDump& dump,
                                   const BatchOptions& options) {
  const int axis = options.axis;
  const double extent = dump.extent[axis];
  if (!(options.interface > 0.0 && options.interface < extent)) {
    fail("--interface " + std::to_string(options.interface) +
         " is outside the dump's extent (0, " + std::to_string(extent) +
         ") along the layer axis");
  }
  // The geometry is time-invariant in S1: the macro mesh does not move, so a
  // dump whose coordinates change between steps is a writer/reader mismatch
  // and must not be resolved by picking one step's reading.
  const MacroStep& first = dump.steps.front();
  for (std::size_t s = 1; s < dump.steps.size(); ++s) {
    const MacroStep& step = dump.steps[s];
    for (std::size_t r = 0; r < first.samples.size(); ++r) {
      const MacroSample& a = first.samples[r];
      const MacroSample& b = step.samples[r];
      if (a.x != b.x || a.y != b.y || a.z != b.z) {
        fail("the quadrature geometry moves between step 0 and step " +
             std::to_string(s) + " (element " + std::to_string(a.element) +
             ", qp " + std::to_string(a.qp) +
             "); the S1 geometry is time-invariant, so this dump is refused");
      }
    }
  }
  std::vector<double> lambda(static_cast<std::size_t>(dump.n_material_points),
                            0.0);
  for (int e = 0; e < dump.n_material_points; ++e) {
    double low = 0.0;
    double high = 0.0;
    for (int q = 0; q < dump.n_qp; ++q) {
      const MacroSample& sample =
          first.samples[static_cast<std::size_t>(e) *
                            static_cast<std::size_t>(dump.n_qp) +
                        static_cast<std::size_t>(q)];
      const double coordinate =
          axis == 0 ? sample.x : (axis == 1 ? sample.y : sample.z);
      if (q == 0 || coordinate < low) {
        low = coordinate;
      }
      if (q == 0 || coordinate > high) {
        high = coordinate;
      }
    }
    if (low < options.interface && high > options.interface) {
      fail("material point " + std::to_string(e) +
           " straddles the interface: its quadrature coordinates span [" +
           std::to_string(low) + ", " + std::to_string(high) +
           "] around " + std::to_string(options.interface) +
           "; the macro mesh must resolve the layer boundary");
    }
    lambda[static_cast<std::size_t>(e)] =
        high <= options.interface ? options.lambda_below
                                  : options.lambda_above;
  }
  return lambda;
}

/**
 * \brief The runtime's lifetime, tied to the ABI's ordered lifecycle.
 */
class RuntimeGuard {
 public:
  /// Bring the runtime up; a refusal is fatal for the batch.
  RuntimeGuard() {
    if (alouette_micro_init() != AL_MICRO_OK) {
      fail("alouette_micro_init refused: the runtime is not usable");
    }
  }
  /// Tear down only what alouette owns. Every handle must be gone by now.
  ~RuntimeGuard() {
    if (alouette_micro_finalize() != AL_MICRO_OK) {
      std::fprintf(stderr,
                   "alouette_offline_batch: alouette_micro_finalize refused "
                   "(a handle was still live)\n");
    }
  }
  RuntimeGuard(const RuntimeGuard&) = delete;
  RuntimeGuard& operator=(const RuntimeGuard&) = delete;
  RuntimeGuard(RuntimeGuard&&) = delete;
  RuntimeGuard& operator=(RuntimeGuard&&) = delete;
};

/**
 * \brief The handle's deleter: the ABI's destroy, so `unique_ptr` owns it.
 */
struct HandleDeleter {
  /**
   * \brief Destroy a handle.
   * \param handle The handle; NULL is the ABI's documented no-op.
   */
  void operator()(alouette_micro* handle) const {
    alouette_micro_destroy(handle);
  }
};

/// One material point's handle.
using HandlePtr = std::unique_ptr<alouette_micro, HandleDeleter>;

/**
 * \brief Read a handle's last refusal message.
 * \param handle The handle.
 * \return The message, or an empty string.
 */
std::string handle_error(alouette_micro* handle) {
  char buffer[kErrorBuffer] = {0};
  alouette_micro_last_error(handle, buffer, sizeof(buffer));
  return std::string(buffer);
}

/**
 * \brief Create one material point's thermal handle.
 * \param options The command line.
 * \param lambda  The material point's uniform conductivity.
 * \param element The material point's index (also the ABI seed).
 * \return The handle.
 */
HandlePtr make_handle(const BatchOptions& options, double lambda,
                      int element) {
  alouette_micro_config config{};
  config.kind = AL_MICRO_THERMAL;
  config.dim = kS1Dim;
  config.nx = options.cell[0];
  config.ny = options.cell[1];
  config.nz = 1;
  config.lx = options.cell_size[0];
  config.ly = options.cell_size[1];
  config.lz = 1.0;
  config.model = nullptr;
  // The ABI requires both phase values positive even though a homogeneous
  // cell's response uses only its own. The second entry is the OTHER layer's
  // value, which is what the S2 property map will interpolate between.
  const double parameters[2] = {lambda, options.lambda_above};
  config.parameters = parameters;
  config.n_parameters = 2;
  config.phases = 0;
  config.coexistence[0] = kCoexistenceLow;
  config.coexistence[1] = kCoexistenceHigh;
  config.clock_scale = kClockScale;
  config.seed = static_cast<unsigned long long>(element);
  config.n_sub = kSubsteps;
  // S1 is the isothermal case, and v2 refuses an unset selector rather than
  // defaulting it: the batch states T0 explicitly.
  config.case_selector = AL_MICRO_CASE_T0;
  char error[kErrorBuffer] = {0};
  alouette_micro* raw =
      alouette_micro_create(&config, nullptr, error, sizeof(error));
  if (raw == nullptr) {
    fail("alouette_micro_create refused material point " +
         std::to_string(element) + ": " + error);
  }
  return HandlePtr(raw);
}

/**
 * \brief Install a uniform conductivity on a handle.
 * \param handle The handle.
 * \param options The command line (cell shape).
 * \param lambda The uniform value.
 * \param element The material point, for messages.
 */
void set_uniform(HandlePtr& handle, const BatchOptions& options,
                 double lambda, int element) {
  const std::size_t count = static_cast<std::size_t>(options.cell[0]) *
                            static_cast<std::size_t>(options.cell[1]);
  std::vector<double> field(count, lambda);
  const int dims[2] = {options.cell[1], options.cell[0]};
  const int status =
      alouette_micro_set_microstructure(handle.get(), field.data(), 2, dims);
  if (status != AL_MICRO_OK) {
    fail("alouette_micro_set_microstructure refused material point " +
         std::to_string(element) + ": " + handle_error(handle.get()));
  }
}

/**
 * \brief Solve one handle's steady cell problem.
 * \param handle The handle.
 * \param element The material point, for messages.
 */
void solve_cell(HandlePtr& handle, int element) {
  if (alouette_micro_solve(handle.get()) != AL_MICRO_OK) {
    fail("alouette_micro_solve refused material point " +
         std::to_string(element) + ": " + handle_error(handle.get()));
  }
}

/**
 * \brief One material point's response at one step.
 */
struct Response {
  /// The effective conductivity, row-major 2x2.
  double lambda[4] = {0.0, 0.0, 0.0, 0.0};
  /// The mean current `<J> = lambda* . E`, two components.
  double current[2] = {0.0, 0.0};
};

/**
 * \brief Write the response table transactionally.
 * \param path      The output path.
 * \param dump      The parsed dump (the header's counts and clocks).
 * \param responses The responses, `[step][element]`.
 */
void write_table(const std::string& path, const MacroDump& dump,
                 const std::vector<std::vector<Response>>& responses) {
  const std::string temporary = path + ".tmp";
  try {
    {
      std::ofstream out(temporary);
      if (!out) {
        fail("cannot open '" + temporary + "' for writing");
      }
      out << kTableTag << ' ' << kFormatVersion << '\n';
      out << "dim " << dump.dim << '\n';
      out << "n_steps " << dump.steps.size() << '\n';
      out << "n_material_points " << dump.n_material_points << '\n';
      out.precision(17);
      for (std::size_t s = 0; s < dump.steps.size(); ++s) {
        out << "step " << s << " time " << dump.steps[s].time << '\n';
        for (int e = 0; e < dump.n_material_points; ++e) {
          const Response& response =
              responses[s][static_cast<std::size_t>(e)];
          out << "point " << e;
          for (double value : response.lambda) {
            out << ' ' << value;
          }
          out << ' ' << response.current[0] << ' ' << response.current[1]
              << '\n';
        }
      }
      out.flush();
      if (!out) {
        fail("writing '" + temporary + "' failed");
      }
    }
    if (std::rename(temporary.c_str(), path.c_str()) != 0) {
      fail("cannot rename '" + temporary + "' to '" + path + "'");
    }
  } catch (...) {
    std::remove(temporary.c_str());
    throw;
  }
}

/**
 * \brief Run the batch: parse, solve, write.
 * \param options The command line.
 */
void run(const BatchOptions& options) {
  const MacroDump dump = parse_dump(options.input);
  const std::vector<double> lambda = derive_lambdas(dump, options);

  RuntimeGuard runtime;
  std::vector<HandlePtr> handles;
  handles.reserve(lambda.size());
  for (std::size_t e = 0; e < lambda.size(); ++e) {
    handles.push_back(make_handle(
        options, lambda[e], static_cast<int>(e)));
    set_uniform(handles.back(), options, lambda[e], static_cast<int>(e));
    solve_cell(handles.back(), static_cast<int>(e));
  }

  std::vector<std::vector<Response>> responses(
      dump.steps.size(),
      std::vector<Response>(static_cast<std::size_t>(dump.n_material_points)));
  for (std::size_t s = 0; s < dump.steps.size(); ++s) {
    const MacroStep& step = dump.steps[s];
    for (int e = 0; e < dump.n_material_points; ++e) {
      // The element's mean gradient: the arithmetic mean over its quadrature
      // points, which is the load the macro side's own assembly would see for
      // a Q1 field under equal weights. The S1 gate's mesh and rule are
      // 2x2 Gauss, whose weights ARE equal.
      double mean[3] = {0.0, 0.0, 0.0};
      for (int q = 0; q < dump.n_qp; ++q) {
        const MacroSample& sample =
            step.samples[static_cast<std::size_t>(e) *
                             static_cast<std::size_t>(dump.n_qp) +
                         static_cast<std::size_t>(q)];
        for (int axis = 0; axis < 3; ++axis) {
          mean[axis] += sample.gradient[axis];
        }
      }
      for (int axis = 0; axis < 3; ++axis) {
        mean[axis] /= static_cast<double>(dump.n_qp);
      }
      alouette_macro_state state{};
      state.gradient[0] = mean[0];
      state.gradient[1] = mean[1];
      state.gradient[2] = mean[2];
      state.temperature = 0.0;
      state.time = step.time;
      state.dt = step.dt;
      alouette_micro* handle = handles[static_cast<std::size_t>(e)].get();
      if (alouette_micro_set_macro_state(handle, &state) != AL_MICRO_OK) {
        fail("alouette_micro_set_macro_state refused material point " +
             std::to_string(e) + " at step " + std::to_string(s) + ": " +
             handle_error(handle));
      }
      Response& response = responses[s][static_cast<std::size_t>(e)];
      if (alouette_micro_effective(handle, response.lambda) != AL_MICRO_OK) {
        fail("alouette_micro_effective refused material point " +
             std::to_string(e) + " at step " + std::to_string(s) + ": " +
             handle_error(handle));
      }
      if (alouette_micro_flux(handle, response.current) != AL_MICRO_OK) {
        fail("alouette_micro_flux refused material point " +
             std::to_string(e) + " at step " + std::to_string(s) + ": " +
             handle_error(handle));
      }
    }
  }

  write_table(options.output, dump, responses);
  // The handles own FFT plans and cells: destroy them while the runtime is
  // still up (the ABI's ordered lifecycle).
  handles.clear();
}

}  // namespace

/**
 * \brief The batch's entry point.
 * \param argc The argument count.
 * \param argv The arguments.
 * \return 0 on success, 1 on a refusal.
 */
int main(int argc, char** argv) {
  try {
    const BatchOptions options = parse_options(argc, argv);
    run(options);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "alouette_offline_batch: %s\n", error.what());
    return 1;
  }
  return 0;
}
