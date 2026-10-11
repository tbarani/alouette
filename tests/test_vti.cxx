// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_vti.cxx
 * \brief M0 gate (partial): write a .vti file and check it can be opened, is non-
 *         empty, and carries the expected ParaView markers. A real
 * \author Tommaso Barani
 *
 * "opens in ParaView" check is a manual gate.
 *
 * backend-agnostic.
 *
 * The test body lives in run(): all Field allocations are destroyed when it
 * returns, before Runtime::finalize().
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/io/vti.h"

#include <cmath>
#include <cstdio>
#include <locale>
#include <fstream>
#include <sstream>
#include <string>

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  constexpr int Nx = 16;
  constexpr int Ny = 8;
  alouette::Field<double> phi("phi", Nx, Ny);
  for (int j = 0; j < Ny; ++j) {
    for (int i = 0; i < Nx; ++i) {
      phi.host(i, j) = static_cast<double>(i + j * Nx);
    }
  }

  const std::string path = "out_vti_test.vti";
  const std::string array_name = "phi";
  alouette::write_vti_2d(path, array_name, phi, 0.0, 0.0, 1.0, 1.0);

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "FAIL: cannot open written .vti %s\n", path.c_str());
    return 1;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string content = ss.str();

  const std::string pre1 = "<?xml version=\"1.0\"?>";
  const std::string pre2 = "<VTKFile type=\"ImageData\"";
  const std::string pre3 = "</VTKFile>";
  if (content.find(pre1) == std::string::npos ||
      content.find(pre2) == std::string::npos ||
      content.find(pre3) == std::string::npos) {
    std::fprintf(stderr, "FAIL: .vti missing expected markers\n");
    return 1;
  }

  // The writer uses format="ascii" (no appended-binary section). Check the
  // attributes ParaView needs and round-trip the payload back to values.
  // NOTE: this test previously asserted an appended-binary block that
  // ParaView actually refused to open, so the payload round-trip below is the
  // check that matters -- a marker-only test can pass on a broken writer.
  const std::string arr_attrs =
      "<DataArray type=\"Float64\" Name=\"" + array_name + "\" format=\"ascii\"";
  if (content.find(arr_attrs) == std::string::npos) {
    std::fprintf(stderr,
                 "FAIL: .vti missing the ascii DataArray declaration "
                 "('%s'); ParaView will refuse to open it\n",
                 arr_attrs.c_str());
    return 1;
  }

  const std::size_t body = content.find("format=\"ascii\"", 0);
  if (body == std::string::npos) {
    std::fprintf(stderr, "FAIL: .vti has no ascii format attribute\n");
    return 1;
  }
  const std::size_t open = content.find('>', body) + 1;
  const std::size_t close = content.find("</DataArray>", open);
  if (open == std::string::npos || close == std::string::npos ||
      close < open) {
    std::fprintf(stderr, "FAIL: .vti ascii DataArray is unterminated\n");
    return 1;
  }

  std::istringstream pay(
      content.substr(open, close - open));
  pay.imbue(std::locale::classic());
  pay >> std::skipws;
  double v = 0.0;
  std::size_t n = 0;
  bool ok = true;
  while (pay >> v) {
    if (n >= static_cast<std::size_t>(Nx) * Ny) {
      ok = false;
      break;
    }
    // The test field is i + j*Nx, exactly representable.
    const double want =
        static_cast<double>(n % Nx) + static_cast<double>(n / Nx) * Nx;
    if (v != want) {
      std::fprintf(stderr, "FAIL: .vti payload[%zu] = %g, expected %g\n", n, v,
                   want);
      ok = false;
    }
    ++n;
  }
  if ((n != static_cast<std::size_t>(Nx) * Ny) || !ok) {
    if (n != static_cast<std::size_t>(Nx) * Ny) {
      std::fprintf(stderr, "FAIL: .vti payload has %zu values, expected %zu\n",
                   n, static_cast<std::size_t>(Nx) * Ny);
    }
    return 1;
  }

  // Geometry must be recorded at FULL precision, not the default 6 digits.
  // The payload above round-trips exactly, so a consumer that reconstructs
  // coordinates (or differentiates) from the recorded Spacing would otherwise
  // silently inherit ~1e-7 relative error.
  {
    const std::string gpath = "out_vti_geom.vti";
    const double dx = 2.0 * M_PI / 64.0;  // 0.098174770424681035...
    const double dy = 1.0 / 3.0;
    alouette::write_vti_2d(gpath, array_name, phi, 0.0, 0.0, dx, dy);
    std::ifstream gin(gpath, std::ios::binary);
    if (!gin) {
      std::fprintf(stderr, "FAIL: cannot open %s\n", gpath.c_str());
      return 1;
    }
    std::ostringstream gss;
    gss << gin.rdbuf();
    const std::string g = gss.str();
    const std::size_t sp = g.find("Spacing=\"");
    double sx = 0.0;
    double sy = 0.0;
    if (sp == std::string::npos ||
        std::sscanf(g.c_str() + sp + 9, "%lf %lf", &sx, &sy) != 2) {
      std::fprintf(stderr, "FAIL: cannot parse Spacing from the .vti\n");
      return 1;
    }
    if (sx != dx || sy != dy) {
      std::fprintf(stderr,
                   "FAIL: .vti Spacing lost precision: got %.17g %.17g, "
                   "expected %.17g %.17g\n",
                   sx, sy, dx, dy);
      return 1;
    }
    std::remove(gpath.c_str());
  }

  std::remove(path.c_str());

  std::printf("PASS: vti write + ascii payload round-trip (%zu values), "
              "geometry exact\n", n);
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
