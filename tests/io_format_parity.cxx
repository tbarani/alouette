// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file io_format_parity.cxx
 * \brief Serial C++ anchor for cross-frontend output-format parity checks.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <mpi.h>

#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <system_error>

namespace {

int positive_int(const std::string& text) {
  int value = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(),
                                      value);
  if (text.empty() || result.ec != std::errc{} ||
      result.ptr != text.data() + text.size() || value <= 0) {
    throw std::invalid_argument(
        "test_io_format_parity: expected a positive integer, got '" + text +
        "'");
  }
  return value;
}

void write_mode(const std::string& directory, const std::string& format,
                int nx, int ny) {
  constexpr double kTwoPi = 6.283185307179586;
  constexpr double kDt = 0.01;
  constexpr double kPhi0 = 0.3;
  const alouette::OutputFormat output_format =
      alouette::parse_output_format(format);
  auto model = alouette::generated::make_model("mms_ch");
  if (!model) {
    throw std::runtime_error("test_io_format_parity: mms_ch is unavailable");
  }
  alouette::SpectralGrid grid(nx, ny, 1, kTwoPi, kTwoPi, 1.0);
  alouette::StabilizedSemiImplicit solver(grid, *model, kDt);
  const auto [lnx, lny, lnz] = solver.field(0).shape3();
  for (int k = 0; k < lnz; ++k) {
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        solver.field(0).host(i, j, k) = kPhi0;
      }
    }
  }
  solver.step();
  alouette::OutputSeries series(directory, "mms_ch",
                                alouette::output_grid(solver.grid()),
                                alouette::Runtime::mpi_comm(), output_format);
  series.add("u0", solver.field(0));
  series.write(solver.time());
}

}  // namespace

/**
 * \brief Run the serial output parity anchor.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Zero on success, non-zero on refusal or failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    int np = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    if (np != 1) {
      throw std::invalid_argument(
          "test_io_format_parity: the anchor is serial-only");
    }
    if (argc < 2) {
      throw std::invalid_argument(
          "usage: test_io_format_parity write <directory> "
          "<ascii|binary|hdf5> <nx> <ny>");
    }
    const std::string mode = argv[1];
    if (mode != "write") {
      throw std::invalid_argument("test_io_format_parity: unknown command mode '" +
                                  mode + "'");
    }
    if (argc != 6) {
      throw std::invalid_argument(
          "usage: test_io_format_parity write <directory> "
          "<ascii|binary|hdf5> <nx> <ny>");
    }
    write_mode(argv[2], argv[3], positive_int(argv[4]), positive_int(argv[5]));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    rc = 2;
  }
  alouette::Runtime::finalize();
  return rc;
}
