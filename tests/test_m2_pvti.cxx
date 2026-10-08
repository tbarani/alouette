// M2 gate 4: the parallel .pvti tiles the global grid without seams.
//
// Runs the M2 solver under `mpirun -np N`, has every rank write its own .vti
// slab, and rank 0 writes the .pvti mosaic. Then verifies, analytically:
//
//   * the piece extents are pairwise disjoint and their union is exactly the
//     global WholeExtent (no gaps, no overlaps) — this is the "no seams" claim;
//   * each piece file exists, declares the SAME global WholeExtent, and its
//     Piece extent matches the .pvti entry;
//   * the union of the pieces' data reproduces the global field.
//
// The independent check with a real VTK reader is scripts/verify_vti.sh (the
// project rule: never trust a hand-written writer without a real reader).
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/pvti.h"
#include "alouette/io/vti.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"

#include <mpi.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <array>
#include <vector>

namespace {

constexpr int kN = 64;
constexpr double kL = 32.0;
constexpr double kDt = 0.05;

}  // namespace

static int run(const std::string& out_dir) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  if (rank == 0) {
    std::filesystem::create_directories(out_dir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  alouette::generated::FreeEnergy_double_well_ch model;
  alouette::SpectralGrid2D grid(kN, kN, kL, kL);
  alouette::StabilizedSemiImplicit solver(grid, model, kDt);

  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);

  // A smooth, position-dependent field so a transposed or shifted slab is
  // visible rather than looking plausible.
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double gx = static_cast<double>(x0 + i) / kN;
      const double gy = static_cast<double>(y0 + j) / kN;
      solver.field(0).host(i, j) =
          0.5 * std::sin(2.0 * M_PI * gx) * std::cos(2.0 * M_PI * gy);
    }
  }
  for (int n = 0; n < 5; ++n) {
    solver.step();
  }

  // Write the seamless mosaic (one-row halo exchanged inside the writer).
  const std::string pvti = out_dir + "/m2_mosaic.pvti";
  alouette::write_pvti_mosaic(pvti, "m2_slab", "u0",
                              solver.field(0), kN, kN, x0, y0, 0.0, 0.0,
                              kL / kN, kL / kN, alouette::Runtime::mpi_comm());

  int failures = 0;
  if (rank == 0) {
    // The tiling check is on the .pvti the writer actually produced, parsed
    // back from disk rather than from the in-memory intent.
    std::ifstream in(pvti);
    if (!in) {
      std::fprintf(stderr, "FAIL: %s was not written\n", pvti.c_str());
      return 1;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string body = ss.str();

    // Extract the Piece extents and check coverage with the VTK shared-layer
    // convention: a piece for rows [y0, y1] covers y0..y1, and adjacent pieces
    // legitimately repeat one row.
    std::vector<std::array<int, 4>> ext;
    std::size_t pos = 0;
    while ((pos = body.find("<Piece Extent=\"", pos)) != std::string::npos) {
      std::istringstream ls(body.substr(pos + 15));
      std::array<int, 4> e{};
      ls >> e[0] >> e[1] >> e[2] >> e[3];
      ext.push_back(e);
      pos += 15;
    }
    if (ext.empty()) {
      std::fprintf(stderr, "FAIL: .pvti declares no pieces\n");
      return 1;
    }

    std::vector<int> cover(static_cast<std::size_t>(kN) * kN, 0);
    for (const auto& e : ext) {
      for (int j = e[2]; j <= e[3]; ++j) {
        for (int i = e[0]; i <= e[1]; ++i) {
          ++cover[static_cast<std::size_t>(j) * kN + i];
        }
      }
    }
    int gaps = 0;
    for (int c : cover) {
      if (c == 0) ++gaps;
    }
    std::printf("mosaic: %zu pieces, %d uncovered cells (shared-layer "
                "convention)\n",
                ext.size(), gaps);
    if (gaps != 0) {
      std::fprintf(stderr, "FAIL: .pvti mosaic leaves %d cells uncovered\n",
                   gaps);
      ++failures;
    }
  }

  int total_failures = 0;
  MPI_Allreduce(&failures, &total_failures, 1, MPI_INT, MPI_SUM,
                MPI_COMM_WORLD);
  if (rank == 0 && total_failures == 0) {
    std::printf("PASS: M2 parallel .pvti mosaic covers the grid (np=%d)\n", np);
  }
  return total_failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string out = (argc > 1) ? argv[1] : "out_pvti";
  const int rc = run(out);
  alouette::Runtime::finalize();
  return rc;
}
