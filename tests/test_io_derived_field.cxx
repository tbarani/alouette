// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_io_derived_field.cxx
 * \brief Derived fields in the frames: `mu` must be present, correct, and FRESH.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_gp_fixture.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

constexpr int kN = 32;
constexpr double kTwoPi = 6.283185307179586;

void check(const char* what, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("  GOLD %-52s computed=%-19.12g reference=%-19.12g %s\n", what,
              got, want, ok ? "ok" : "MISMATCH");
  if (!ok) {
    ++failures;
  }
}

void check_true(const char* what, bool ok) {
  std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

/// Extract one named DataArray from an ASCII .vti payload, in row-major order.
///
/// \param path The .vti file.
/// \param name The DataArray name.
/// \return The values, or an empty vector when the array is absent.
std::vector<double> read_array(const std::string& path, const std::string& name) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open " + path);
  }
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  const std::string needle = "Name=\"" + name + "\"";
  const std::size_t at = text.find(needle);
  if (at == std::string::npos) {
    return {};
  }
  const std::size_t open = text.find('>', at);
  const std::size_t close = text.find("</DataArray>", open);
  if (open == std::string::npos || close == std::string::npos) {
    throw std::runtime_error("malformed DataArray for " + name);
  }
  std::vector<double> out;
  std::size_t i = open + 1;
  while (i < close) {
    while (i < close && !(std::isdigit(static_cast<unsigned char>(text[i])) ||
                          text[i] == '-' || text[i] == '+' || text[i] == '.')) {
      ++i;
    }
    if (i >= close) {
      break;
    }
    std::size_t j = i;
    while (j < close &&
           (std::isdigit(static_cast<unsigned char>(text[j])) ||
            text[j] == '-' || text[j] == '+' || text[j] == '.' ||
            text[j] == 'e' || text[j] == 'E')) {
      ++j;
    }
    out.push_back(std::stod(text.substr(i, j - i)));
    i = j;
  }
  return out;
}

}  // namespace

/**
 * \brief Test body. All Field allocations live here, so they are destroyed
 *        before Runtime::finalize().
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  // The model must outlive the series: add_derived borrows it, exactly as add()
  // borrows the fields. Declared first, so it is destroyed last.
  alouette::generated::FreeEnergy_gp_fixture model;
  const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, model, 0.02);

  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double x = static_cast<double>(x0 + i) * grid.dx;
      const double y = static_cast<double>(y0 + j) * grid.dy;
      solver.field(0).host(i, j) = 0.45 + 0.08 * std::cos(x) * std::cos(y);
      solver.field(1).host(i, j) = 0.42 + 0.03 * std::sin(x) * std::sin(y);
    }
  }

  alouette::ConstFields us{std::cref(solver.field(0)),
                           std::cref(solver.field(1))};

  const std::string dir = "out_derived_field";
  alouette::OutputSeries out(dir, "derived",
                             alouette::output_grid(solver.grid()),
                             alouette::Runtime::mpi_comm());

  // The contract: a computed field needs a frame shape to exist, so registering
  // one before any ordinary field is refused rather than guessed at.
  bool refused = false;
  try {
    out.add_derived("mu", model, us);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check_true("add_derived before add() is refused", refused);

  out.add("phi", solver.field(0)).add("c", solver.field(1));

  // A04 (the 2026-11-09 audit): the model form indexes the supplied vector by
  // the MODEL's field count. A short vector used to read past the end and
  // segfault; the count must be refused before the probe calls the model. The
  // check runs in-process on purpose: a subprocess wrapper would pass while
  // the interpreter dies.
  alouette::ConstFields one_field{std::cref(solver.field(0))};
  bool count_refused = false;
  try {
    out.add_derived("mu", model, one_field);
  } catch (const std::invalid_argument&) {
    count_refused = true;
  }
  check_true("a field-count mismatch is refused (no out-of-bounds index)",
             count_refused);

  // The extents must match the frame's too: a model kernel reads every field
  // at this rank's (i, j, k), so a differently shaped slab would be silently
  // misindexed across ranks.
  alouette::Field<double> short_field("short", nx - 1, ny,
                                      solver.field(0).extent(2));
  alouette::ConstFields wrong_extent{std::cref(solver.field(0)),
                                     std::cref(short_field)};
  bool extent_refused = false;
  try {
    out.add_derived("mu", model, wrong_extent);
  } catch (const std::invalid_argument&) {
    extent_refused = true;
  }
  check_true("a field-extent mismatch is refused", extent_refused);

  // Defence in depth: the generated model itself refuses the short vector at
  // derived_field entry (the codegen emitter's check), so a caller that
  // bypasses OutputSeries cannot reach the kernel's u[1] either.
  alouette::Field<double> probe("probe", nx, ny, solver.field(0).extent(2));
  bool kernel_refused = false;
  try {
    model.derived_field("mu", one_field, probe);
  } catch (const std::invalid_argument&) {
    kernel_refused = true;
  }
  check_true("the generated model refuses a short field vector at entry",
             kernel_refused);

  out.add_derived("mu", model, us);

  // A name the model does not answer to must be refused NOW, not discovered
  // inside write() -- by which point the frames carry an empty array, which in
  // ParaView looks like a field of zeros.
  bool bad_name = false;
  try {
    out.add_derived("not_a_field", model, us);
  } catch (const std::invalid_argument&) {
    bad_name = true;
  }
  check_true("an unknown derived name is refused up front", bad_name);

  // A duplicate of an existing array must be refused too.
  bool dup = false;
  try {
    out.add_derived("mu", model, us);
  } catch (const std::invalid_argument&) {
    dup = true;
  }
  check_true("a duplicate array name is refused", dup);

  // ---- frame 0, then evolve, then frame 1 --------------------------------
  std::vector<double> mu_expected0;
  mu_expected0.reserve(static_cast<std::size_t>(nx) * ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      mu_expected0.push_back(model.chemical_potential(
          solver.field(0).host(i, j), solver.field(1).host(i, j)));
    }
  }
  out.write(0.0);
  for (int n = 0; n < 50; ++n) {
    solver.step();
  }
  std::vector<double> mu_expected1;
  mu_expected1.reserve(static_cast<std::size_t>(nx) * ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      mu_expected1.push_back(model.chemical_potential(
          solver.field(0).host(i, j), solver.field(1).host(i, j)));
    }
  }
  out.write(solver.time());

  check_true("two frames were written", out.frame_count() == 2);

  if (np != 1) {
    // The parallel path writes a mosaic plus per-rank pieces; the mosaic is
    // checked with the real reader by scripts/verify_vti.sh, and the CLI test
    // does that. Parsing a piece here would double-count the halo row.
    std::printf(
        "  (np=%d: array-content checks are single-rank; the mosaic is checked "
        "by scripts/verify_vti.sh)\n",
        np);
    if (failures != 0) {
      std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
      return 1;
    }
    std::printf("PASS: derived field registration contract (spec D2)\n");
    return 0;
  }

  const std::vector<double> mu0 = read_array(out.frame_path(0), "mu");
  const std::vector<double> mu1 = read_array(out.frame_path(1), "mu");
  check_true("frame 0 carries a 'mu' array", !mu0.empty());
  check_true("frame 1 carries a 'mu' array", !mu1.empty());
  if (mu0.empty() || mu1.empty()) {
    std::fprintf(stderr, "FAIL: no mu array in the frames\n");
    return 1;
  }

  const double n = static_cast<double>(kN) * kN;
  check_true("the mu array has one value per cell",
             mu0.size() == static_cast<std::size_t>(n));

  // (2) VALUES: cell by cell against an independent evaluation of the
  // constitutive inversion. This is the check that would catch a mu written
  // with the wrong chi -- the defect the specification's unequal-chi fixture
  // exposed in the kernel.
  double worst0 = 0.0;
  double worst1 = 0.0;
  const std::size_t m = std::min(mu0.size(), mu_expected0.size());
  for (std::size_t k = 0; k < m; ++k) {
    worst0 = std::max(worst0, std::abs(mu0[k] - mu_expected0[k]));
  }
  const std::size_t m1 = std::min(mu1.size(), mu_expected1.size());
  for (std::size_t k = 0; k < m1; ++k) {
    worst1 = std::max(worst1, std::abs(mu1[k] - mu_expected1[k]));
  }
  check("frame 0 mu vs the constitutive inversion", worst0, 0.0, 1e-12);
  check("frame 1 mu vs the constitutive inversion", worst1, 0.0, 1e-12);

  // (3) FRESHNESS: frame 1's mu must match frame 1's state, which it cannot do
  // if the buffer still holds frame 0's values.
  double drift = 0.0;
  double stale = 0.0;
  for (std::size_t k = 0; k < std::min(mu0.size(), mu1.size()); ++k) {
    drift = std::max(drift, std::abs(mu1[k] - mu0[k]));
    stale = std::max(stale, std::abs(mu1[k] - mu_expected0[k]));
  }
  std::printf("  mu moved by %.6e between the frames; a stale buffer would "
              "differ from the truth by %.6e\n",
              drift, stale);
  check_true("mu is refreshed per frame, not carried over", drift > 1e-6);
  check_true("a stale frame-0 buffer would have been DETECTED",
             stale > 1e-6);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: derived fields in the frames (spec D2): present, correct, "
              "and fresh\n");
  return 0;
}

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
