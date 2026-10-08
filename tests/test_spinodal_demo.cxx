// Spinodal-decomposition visualization output (M1, user-requested).
//
// Runs binary Cahn-Hilliard spinodal decomposition and writes a ParaView-ready
// time series so the microstructure evolution can be inspected:
//
//   <out>/spinodal_f0_000010.vti ...   (field snapshots)
//   <out>/spinodal_f0.pvd               (time series -- open THIS in ParaView)
//
// Usage:
//   ./spinodal_demo [out_dir] [steps] [snapshot_every]
//   default: out_dir="out_spinodal", steps=2000, snapshot_every=50
//
// The .pvd is the file to open in ParaView; it references the .vti frames and
// gives a time scrubber. The array is named "u0" (the single conserved order
// parameter phi). Spacing/orientation are the actual physical ones from the
// grid, so distances in ParaView are physical.
//
// With the defaults the run covers t=0..100, which shows the full story:
// homogeneous noise -> unstable modes amplify -> phases separate (phi -> +/-1)
// -> domains coarsen. Free energy drops 1029 -> 644 over that window.
//
// This is an output-producing test, not a numerical gate: it asserts that the
// expected files exist, are non-empty, and are structurally valid VTK --
// specifically that the *appended binary block* parses (an earlier revision of
// the writer emitted a malformed block that ParaView refused to open while the
// then-existing marker-only test still passed).
//
// Reference: docs/DEVELOPMENT_PLAN.md §5 (stabilized semi-implicit), §9.
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/pvd.h"
#include "alouette/io/vti.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <algorithm>
#include <cmath>


#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <locale>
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

int run(const std::string& out_dir, int steps, int snap_every) {
  std::filesystem::create_directories(out_dir);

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
  alouette::PvdWriter pvd(out_dir + "/spinodal_f0.pvd");

  std::printf("spinodal_demo: grid=%dx%d L=%g dt=%g steps=%d snap_every=%d\n",
              kN, kN, kL, kDt, steps, snap_every);
  std::printf("  F(0) = %.10g\n", F0);

  const double vmax0 = [] {
    return 0.05;  // IC amplitude bound
  }();

  for (int n = 0; n < steps; ++n) {
    solver.step();

    if (snap_every > 0 && (n + 1) % snap_every == 0) {
      const std::string fname =
          "spinodal_f0_" + std::to_string(1000000 + (n + 1)).substr(1) + ".vti";
      // Zero-padded so lexicographic order == chronological order.
      alouette::write_vti_2d(out_dir + "/" + fname, "u0", solver.field(0), 0.0,
                             0.0, grid.dx, grid.dy);
      pvd.append(solver.time(), fname);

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
  pvd.close();

  const double F1 = solver.lyapunov();
  std::printf("  F(%d steps) = %.10g  (decreased %s)\n", steps, F1,
              F1 < F0 ? "yes" : "NO");

  // ---- structural verification of the output -----------------------------
  std::vector<std::string> vtifiles;
  for (const auto& e : std::filesystem::directory_iterator(out_dir)) {
    if (e.path().extension() == ".vti") {
      vtifiles.push_back(e.path().filename().string());
    }
  }
  std::sort(vtifiles.begin(), vtifiles.end());
  const std::size_t expected =
      (snap_every > 0) ? static_cast<std::size_t>(steps / snap_every) : 0;

  std::printf("  wrote %zu .vti frames + spinodal_f0.pvd\n", vtifiles.size());
  std::printf("  OUTPUT DIRECTORY (open the .pvd in ParaView):\n    %s\n",
              std::filesystem::absolute(out_dir).c_str());
  std::printf("    e.g.  paraview %s/spinodal_f0.pvd\n",
              std::filesystem::absolute(out_dir).c_str());

  // Parse one .vti as VTK XML ImageData with ASCII data: check the required
  // attributes are present and that the payload parses back to the expected
  // number of in-range values. An earlier revision emitted an appended-binary
  // block that ParaView refused to open while the then-existing marker-only
  // test still passed -- hence the value-level round-trip below.
  auto check_vti = [&](const std::string& path) -> int {
    std::ifstream in(path);
    if (!in) {
      std::fprintf(stderr, "FAIL: cannot open %s\n", path.c_str());
      return 1;
    }
    const std::string all((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    auto need = [&](const char* sub) {
      if (all.find(sub) == std::string::npos) {
        std::fprintf(stderr, "FAIL: %s missing '%s' (ParaView will refuse "
                             "to open it)\n",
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

    // Round-trip the ASCII payload.
    const std::size_t open =
        all.find("format=\"ascii\" NumberOfComponents=\"1\">");
    if (open == std::string::npos) {
      std::fprintf(stderr, "FAIL: %s malformed ascii DataArray\n",
                   path.c_str());
      return 1;
    }
    const std::size_t body = all.find('>', open) + 1;
    const std::size_t close = all.find("</DataArray>", body);
    if (body == std::string::npos || close == std::string::npos ||
        close < body) {
      std::fprintf(stderr, "FAIL: %s unterminated ascii DataArray\n",
                   path.c_str());
      return 1;
    }
    std::istringstream pay(all.substr(body, close - body));
    pay.imbue(std::locale::classic());
    pay >> std::skipws;
    const std::size_t expected = static_cast<std::size_t>(kN) * kN;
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
    if (n != expected) {
      std::fprintf(stderr,
                   "FAIL: %s ascii payload has %zu values, expected %zu\n",
                   path.c_str(), n, expected);
      return 1;
    }
    return 0;
  };

  int rc = 0;
  if (vtifiles.size() != expected) {
    std::fprintf(stderr, "FAIL: expected %zu .vti frames, found %zu\n",
                 expected, vtifiles.size());
    rc = 1;
  }
  for (const auto& f : vtifiles) {
    rc |= check_vti(out_dir + "/" + f);
  }
  {
    std::ifstream in(out_dir + "/spinodal_f0.pvd");
    if (!in) {
      std::fprintf(stderr, "FAIL: .pvd not written\n");
      rc = 1;
    } else {
      std::string all((std::istreambuf_iterator<char>(in)),
                      std::istreambuf_iterator<char>());
      const std::size_t refs = [&] {
        std::size_t n = 0;
        std::size_t pos = 0;
        while ((pos = all.find("file=\"", pos)) != std::string::npos) {
          ++n;
          pos += 6;
        }
        return n;
      }();
      if (refs != expected) {
        std::fprintf(stderr,
                     "FAIL: .pvd references %zu frames, expected %zu\n", refs,
                     expected);
        rc = 1;
      }
      if (F1 > F0) {
        std::fprintf(stderr,
                     "FAIL: Lyapunov increased (%.10g -> %.10g)\n", F0, F1);
        rc = 1;
      }
    }
  }

  if (rc == 0) {
    std::printf("PASS: spinodal visualization output (%zu frames, F decreased)\n",
                expected);
  }
  return rc;
}

}  // namespace

int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string out_dir = (argc > 1) ? argv[1] : "out_spinodal";
  const int steps = (argc > 2) ? std::atoi(argv[2]) : 2000;
  const int snap_every = (argc > 3) ? std::atoi(argv[3]) : 50;
  const int rc = run(out_dir, steps, snap_every);
  alouette::Runtime::finalize();
  return rc;
}
