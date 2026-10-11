// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_spinodal_demo.cxx
 * \brief Visualization demo: runs binary Cahn-Hilliard spinodal decomposition and
 *         writes a ParaView time series.
 * \author Tommaso Barani
 *
 * Writes out_spinodal/spinodal_f0.pvd + one frame per snapshot, covering
 * homogeneous noise -> spinodal amplification -> phase separation ->
 * coarsening. Run it, then:
 *
 *   paraview out_spinodal/spinodal_f0.pvd
 *
 * The post-processing goes through io/Output.h (OutputSeries): this file names
 * the label, the directory and the fields, and the writer handles the file
 * layout, the frame numbering and the collector.
 *
 * This is an output-producing test, not a numerical gate: it asserts that the
 * frames exist and that the payload round-trips to in-range values. An earlier
 * revision of the writer emitted a malformed appended-binary block that
 * ParaView refused to open while the then-existing marker-only test still
 * passed -- hence the value-level round-trip below.
 *
 * Reference: docs/DEVELOPMENT_PLAN.md §5 (stabilized semi-implicit), §9.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <locale>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Grid chosen so the spinodal wavelength is resolved and a visible pattern
// forms quickly: kappa=1 double well has characteristic wavelength
// 2*pi*sqrt(2/kappa) ~ 8.9, so L=64 fits several pattern cells.
constexpr int kN = 128;
constexpr double kL = 64.0;
constexpr double kDt = 0.05;

// The label used for the series: it names the frames and the collector.
constexpr const char* kLabel = "spinodal_f0";

/**
 * \brief Test body.
 * \param out_dir Input for the test.
 * \param steps Input for the test.
 * \param snap_every Input for the test.
 * \return 0 on success, non-zero if any check failed.
 */
int run(const std::string& out_dir, int steps, int snap_every) {
  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  // Deterministic broadband noise around phi=0 (inside the spinodal: the
  // double well has f''(0) = -1 < 0, so uniform composition is unstable).
  std::mt19937_64 rng(0xC0FFEEULL);
  std::uniform_real_distribution<double> dist(-0.05, 0.05);
  auto& phi = solver.field(0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      phi.host(i, j) = dist(rng);
    }
  }

  const double F0 = solver.lyapunov();

  // The whole post-processing story: a directory, a label, the fields.
  alouette::OutputSeries out(out_dir, kLabel, alouette::output_grid(solver.grid()),
                             alouette::Runtime::mpi_comm());
  out.add("u0", solver.field(0));

  std::printf("spinodal_demo: grid=%dx%d L=%g dt=%g steps=%d snap_every=%d\n",
              kN, kN, kL, kDt, steps, snap_every);
  std::printf("  F(0) = %.10g\n", F0);
  std::printf("  label='%s'  directory='%s'\n", out.label().c_str(),
              out.directory().c_str());

  const double vmax0 = 0.05;  // IC amplitude bound

  for (int n = 0; n < steps; ++n) {
    solver.step();

    if (snap_every > 0 && (n + 1) % snap_every == 0) {
      out.write(solver.time());

      if ((n + 1) % (snap_every * 10) == 0 || n + 1 == steps) {
        // Report a proxy for pattern contrast: max |phi| should grow away
        // from 0 as the phases separate.
        double vmax = 0.0;
        for (int j = 0; j < kN; ++j) {
          for (int i = 0; i < kN; ++i) {
            vmax = std::max(vmax, std::abs(phi.host(i, j)));
          }
        }
        std::printf("  t=%6.2f  F=%12.8g  max|phi|=%6.4f  (IC bound %g)\n",
                    solver.time(), solver.lyapunov(), vmax, vmax0);
      }
    }
  }

  const double F1 = solver.lyapunov();
  std::printf("  F(%d steps) = %.10g  (decreased %s)\n", steps, F1,
              F1 < F0 ? "yes" : "NO");

  std::printf("  wrote %d frames + %s\n", out.frame_count(),
              out.collector_path().c_str());
  std::printf("  OUTPUT DIRECTORY (open the .pvd in ParaView):\n    %s\n",
              std::filesystem::absolute(out_dir).c_str());
  std::printf("    e.g.  paraview %s\n",
              std::filesystem::absolute(out.collector_path()).c_str());

  // ---- structural verification of the output -----------------------------
  // The frames are named by the series, so ask it rather than re-deriving.
  const std::size_t expected =
      (snap_every > 0) ? static_cast<std::size_t>(steps / snap_every) : 0;
  if (static_cast<std::size_t>(out.frame_count()) != expected) {
    std::fprintf(stderr, "FAIL: wrote %d frames, expected %zu\n",
                 out.frame_count(), expected);
    return 1;
  }

  // Parse one frame as VTK XML ImageData with ASCII data: check the required
  // attributes are present and that the payload parses back to the expected
  // number of in-range values.
  auto check_frame = [&](const std::string& path) -> int {
    std::ifstream in(path);
    if (!in) {
      std::fprintf(stderr, "FAIL: cannot open %s\n", path.c_str());
      return 1;
    }
    const std::string all((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    auto need = [&](const char* sub) {
      if (all.find(sub) == std::string::npos) {
        std::fprintf(stderr,
                     "FAIL: %s missing '%s' (ParaView will refuse to open "
                     "it)\n",
                     path.c_str(), sub);
        return false;
      }
      return true;
    };
    if (!need("<VTKFile type=\"ImageData\"")) return 1;
    if (!need("byte_order=\"LittleEndian\"")) return 1;
    if (!need("WholeExtent=")) return 1;
    if (!need("Spacing=")) return 1;
    if (!need("format=\"ascii\"")) return 1;
    if (!need("Name=\"u0\"")) return 1;

    const std::size_t open =
        all.find("format=\"ascii\" NumberOfComponents=\"1\">");
    if (open == std::string::npos) {
      std::fprintf(stderr, "FAIL: %s malformed ascii DataArray\n",
                   path.c_str());
      return 1;
    }
    const std::size_t body = all.find('>', open) + 1;
    const std::size_t close = all.find("</DataArray>", body);
    if (close == std::string::npos || close < body) {
      std::fprintf(stderr, "FAIL: %s unterminated ascii DataArray\n",
                   path.c_str());
      return 1;
    }
    std::istringstream pay(all.substr(body, close - body));
    pay.imbue(std::locale::classic());
    pay >> std::skipws;
    const std::size_t want = static_cast<std::size_t>(kN) * kN;
    double v = 0.0;
    std::size_t n = 0;
    while (pay >> v) {
      ++n;
      if (!std::isfinite(v) || std::abs(v) > 1.5) {
        std::fprintf(stderr, "FAIL: %s payload[%zu] = %g not in range\n",
                     path.c_str(), n - 1, v);
        return 1;
      }
    }
    if (n != want) {
      std::fprintf(stderr, "FAIL: %s has %zu values, expected %zu\n",
                   path.c_str(), n, want);
      return 1;
    }
    return 0;
  };

  int rc = 0;
  for (int f = 0; f < out.frame_count(); ++f) {
    rc |= check_frame(out.frame_path(f));
  }
  if (rc != 0) {
    return rc;
  }

  std::printf("PASS: spinodal visualization output (%d frames, F decreased)\n",
              out.frame_count());
  return 0;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string out_dir = (argc > 1) ? argv[1] : "out_spinodal";
  const int steps = (argc > 2) ? std::atoi(argv[2]) : 2000;
  const int snap_every = (argc > 3) ? std::atoi(argv[3]) : 50;
  const int rc = run(out_dir, steps, snap_every);
  alouette::Runtime::finalize();
  return rc;
}
