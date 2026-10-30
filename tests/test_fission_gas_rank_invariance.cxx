// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_fission_gas_rank_invariance.cxx
 * \brief Stage 5, the rank-invariance trio (docs/DESIGN_STAGE5_MULTID.md):
 *        `fission_gas.rank_invariance_{1,2,4}`.
 * \author Tommaso Barani
 *
 * THE PINNED PROBLEM. A 3D 32 x 32 x 4 grid, L = (2 pi)^3, the nondimensional
 * stage-5 set (Va = 1, the curvatures 1 and 4, the equilibria 0 and 1/2,
 * D = 1, mobility L = 1, kappa = 1, m = 1, the interaction table 0.922
 * bubble-grain / 1.5 grain-grain, three phases so FIVE fields), a
 * deterministic IC that is a function of the GLOBAL index, 20 steps at
 * dt = 1e-2. Nz = 4 is deliberate: at np = 4 the backend's single-axis z-split
 * gives each rank ONE plane, the "one-plane local slab" the plan names, and
 * the test ASSERTS the local z extent is 1 at np = 4.
 *
 * THE MECHANISM. The np = 1 entry (--anchor) evolves the pinned problem and
 * writes `anchor.h5` (save_checkpoint, the canonical GLOBAL layout) plus the
 * Lyapunov and the field means as C99 hexfloat in `anchor.txt`. Each np > 1
 * entry evolves the SAME problem, then constructs a second solver with the
 * same model and grid, loads the np = 1 anchor into it, and compares the two
 * solvers' LOCAL slabs byte for byte: both solvers have the same
 * decomposition, so the comparison is a memcmp of their own storage, and the
 * checkpoint load is the gather. The one non-bit comparison is lyapunov(),
 * an MPI_Allreduce whose summation order changes with np, compared to a
 * relative 1e-12 against the anchor's hexfloat, exactly as m8.rank_invariance
 * and m4.rank_invariance do.
 *
 * Usage:
 *   test_fission_gas_rank_invariance `<dir>` --anchor   # np = 1, fixture setup
 *   test_fission_gas_rank_invariance `<dir>`            # np > 1, under mpirun
 */
#include "alouette/core/Runtime.h"
#include "alouette/models/FissionGas.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

constexpr int kNx = 32;
constexpr int kNy = 32;
constexpr int kNz = 4;
constexpr int kSteps = 20;
constexpr double kDt = 0.01;
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr int kPhases = 3;
constexpr int kFields = kPhases + 2;  // the order parameters and c_g, c_v

/// The pinned parameter set, repeated nowhere else.
alouette::FissionGasParams pinned_parameters() {
  alouette::FissionGasParams p;
  p.phases = kPhases;
  p.barrier_coeff = 1.0;
  p.kappa = 1.0;
  p.interaction = {0.0, 0.922, 0.922, 0.922, 0.0, 1.5, 0.922, 1.5, 0.0};
  p.mobility = 1.0;
  p.stabilization = 0.0;
  p.atomic_volume = 1.0;
  p.gas = {1.0, 4.0, 0.0, 0.5};
  p.vacancy = {1.0, 4.0, 0.0, 0.5};
  p.diffusivity_gas = 1.0;
  p.diffusivity_vacancy = 1.0;
  p.reference_diffusivity_gas = 1.0;
  p.reference_diffusivity_vacancy = 1.0;
  p.production_gas = 0.0;
  p.production_vacancy = 0.0;
  return p;
}

/// The deterministic initial condition, a function of the GLOBAL index
/// (never of the local one: with a pencil decomposition each rank owns a
/// different slab, so a local-index formula would change the run with np).
double initial_value(int field, int i, int j, int k) {
  const double x = kTwoPi * static_cast<double>(i) / static_cast<double>(kNx);
  const double y = kTwoPi * static_cast<double>(j) / static_cast<double>(kNy);
  const double z = kTwoPi * static_cast<double>(k) / static_cast<double>(kNz);
  switch (field) {
    case 0:
      return 0.30 + 0.10 * std::cos(x) * std::sin(y) + 0.03 * std::cos(z);
    case 1:
      return 0.40 + 0.08 * std::cos(y) + 0.04 * std::sin(2.0 * x);
    case 2:
      return 0.35 + 0.06 * std::sin(x + y) + 0.03 * std::sin(z);
    case 3:
      return 0.20 + 0.05 * std::cos(x) * std::cos(y) * std::cos(z);  // c_g
    default:
      return 0.25 + 0.05 * std::sin(y + z);                          // c_v
  }
}

/// Lay the IC down on a solver, looping over THIS RANK'S LOCAL slab with the
/// physical coordinate from the GLOBAL index.
void init_ic(alouette::StabilizedSemiImplicit& solver) {
  const int x0 = solver.local_x0();
  const int y0 = solver.local_y0();
  const int z0 = solver.local_z0();
  for (int a = 0; a < kFields; ++a) {
    alouette::Field<double>& f = solver.field(a);
    const int nx = f.extent(0);
    const int ny = f.extent(1);
    const int nz = f.extent(2);
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          f.host(i, j, k) = initial_value(a, x0 + i, y0 + j, z0 + k);
  }
}

}  // namespace

/**
 * \brief The rank-invariance gate entry point.
 * \param argc Argument count: `<dir>` and optionally `--anchor`.
 * \param argv `argv[1]` is the anchor directory, `argv[2]` optionally
 *             `--anchor`.
 * \return 0 when every check passed; 1 on the first failure; 2 on usage.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
      std::fprintf(stderr,
                   "usage: test_fission_gas_rank_invariance <dir> [--anchor]\n");
      alouette::Runtime::finalize();
      return 2;
    }
    const std::filesystem::path dir(argv[1]);
    const bool anchor = argc >= 3 && std::string(argv[2]) == "--anchor";

    const alouette::FissionGas model(pinned_parameters());
    const alouette::SpectralGrid grid(kNx, kNy, kNz, kTwoPi, kTwoPi, kTwoPi);

    if (anchor) {
      if (size != 1) {
        throw std::runtime_error("the anchor is written at np = 1 only");
      }
      std::filesystem::create_directories(dir);
      alouette::StabilizedSemiImplicit solver(grid, model, kDt);
      init_ic(solver);
      for (int s = 0; s < kSteps; ++s) solver.step();
      solver.save_checkpoint((dir / "anchor.h5").string());
      std::ofstream txt(dir / "anchor.txt");
      const double f = solver.lyapunov();
      txt << "F " << std::hexfloat << f << std::endl;
      for (int a = 0; a < kFields; ++a) {
        double total = 0.0;
        const auto& field = solver.field(a);
        for (int k = 0; k < field.extent(2); ++k)
          for (int j = 0; j < field.extent(1); ++j)
            for (int i = 0; i < field.extent(0); ++i)
              total += field.host(i, j, k);
        const double mean =
            total / static_cast<double>(kNx * kNy * kNz);
        txt << "mean " << a << " " << std::hexfloat << mean << std::endl;
      }
      if (!txt) throw std::runtime_error("cannot write anchor.txt");
      std::printf("anchor written: %s (np=1, %d steps)\n",
                  (dir / "anchor.h5").string().c_str(), kSteps);
    } else {
      // The comparison entry. Evolve the pinned problem, then load the np=1
      // anchor into a second solver with the same model and grid; the load
      // is the gather, and the two solvers share this rank's decomposition,
      // so their local slabs compare with a memcmp.
      alouette::StabilizedSemiImplicit evolved(grid, model, kDt);
      init_ic(evolved);
      for (int s = 0; s < kSteps; ++s) evolved.step();

      alouette::StabilizedSemiImplicit from_anchor(grid, model, kDt);
      from_anchor.load_checkpoint((dir / "anchor.h5").string());

      // At np = 4 the z-split must give one plane per rank: a decomposition
      // that instead split y would silently not test the one-plane case.
      if (size == 4) {
        const int lz = evolved.field(0).extent(2);
        if (lz != 1) {
          throw std::runtime_error(
              "at np=4 the local z extent must be 1 (one-plane slab), got " +
              std::to_string(lz));
        }
      }

      for (int a = 0; a < kFields; ++a) {
        const alouette::Field<double>& fa = evolved.field(a);
        const alouette::Field<double>& fb = from_anchor.field(a);
        const std::size_t bytes = static_cast<std::size_t>(fa.extent(0)) *
                                  static_cast<std::size_t>(fa.extent(1)) *
                                  static_cast<std::size_t>(fa.extent(2)) *
                                  sizeof(double);
        if (std::memcmp(fa.host_data(), fb.host_data(), bytes) != 0) {
          throw std::runtime_error("field " + std::to_string(a) +
                                   " differs from the np=1 anchor (np=" +
                                   std::to_string(size) + ")");
        }
      }

      // The one non-bit comparison: lyapunov() is an MPI_Allreduce whose
      // summation order changes with np.
      std::ifstream txt(dir / "anchor.txt");
      std::string label, token;
      txt >> label >> token;
      if (label != "F") throw std::runtime_error("malformed anchor.txt");
      // strtod parses C99 hexfloats; stream extraction of %a is not portable.
      const double anchor_f = std::strtod(token.c_str(), nullptr);
      const double f = evolved.lyapunov();
      const double scale = std::max(std::abs(anchor_f), 1e-280);
      if (!std::isfinite(f) || std::abs(f - anchor_f) > 1e-12 * scale) {
        throw std::runtime_error("lyapunov differs from the anchor beyond "
                                 "1e-12 relative (np=" +
                                 std::to_string(size) + ")");
      }
      std::printf("GOLD fission_gas.rank_lyapunov np=%d computed=%a "
                  "anchor=%a\n",
                  size, f, anchor_f);
      std::printf("PASS: fission_gas.rank_invariance_%d (fields bit-exact "
                  "against the anchor)\n",
                  size);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_fission_gas_rank_invariance: %s\n", e.what());
    alouette::Runtime::finalize();
    return 1;
  }
  alouette::Runtime::finalize();
  return 0;
}
