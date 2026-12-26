// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file composable_equations.cxx
 * \brief Example 17: closed and driven Cahn-Hilliard evolution built from
 *        composable equation recipes without writing a custom Model subclass.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <numbers>

namespace {

constexpr int kNx = 32;
constexpr int kNy = 32;
constexpr double kL = 16.0;
constexpr double kDt = 0.05;
constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Compute globally reduced mean value of a distributed 2D field.
 * \param f     Local field slab.
 * \param cells Global cell count.
 * \param comm  Opaque MPI communicator handle.
 * \return Global mean value.
 */
double globalMean(const alouette::Field<double>& f, double cells, void* comm) {
  double local = 0.0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      local += f.host(i, j, 0);
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM,
                reinterpret_cast<MPI_Comm>(comm));  // MPI_Comm handle as void*
  return total / cells;
}

}  // namespace

/**
 * \brief Example 17 entry point.
 * \param argc Argument count forwarded to `alouette::Runtime::init`.
 * \param argv Argument vector.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    void* comm = alouette::Runtime::mpiComm();
    int rank = 0;
    MPI_Comm_rank(reinterpret_cast<MPI_Comm>(comm), &rank);  // MPI_Comm handle

    alouette::SpectralGrid grid(kNx, kNy, kL, kL);
    const double cells = static_cast<double>(kNx * kNy);

    // 1. Closed Cahn-Hilliard matching free_energies/spinodal_ch.json.
    alouette::EquationSystem closed_sys("closed_spinodal");
    closed_sys.addField("phi", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addBulkEnergy(alouette::doubleWellSymmetric("f_dw", "phi", 1.0))
        .addEquation(alouette::cahnHilliard("phi", 1.0, 0.125, "f_dw"));
    auto closed_model = alouette::assembleSpectral(closed_sys);
    alouette::StabilizedSemiImplicit closed_solver(grid, *closed_model, kDt,
                                                   comm);

    // 2. Driven Cahn-Hilliard: append a local reaction without editing the recipe.
    alouette::EquationSystem driven_sys("driven_spinodal");
    driven_sys.setParameter("rate", 0.25)
        .addField("c", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addInput("T", alouette::FieldLayout::Nonconserved)
        .addBulkEnergy(alouette::doubleWellSymmetric("f_dw", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", 1.0, 0.125, "f_dw")
                         .add(alouette::reaction("rate * (T - c)")));
    auto driven_model = alouette::assembleSpectral(driven_sys);
    alouette::StabilizedSemiImplicit driven_solver(grid, *driven_model, kDt,
                                                   comm);

    const int c_slot = driven_model->fieldSlot("c");
    const int t_slot = driven_model->fieldSlot("T");

    auto& phi = closed_solver.field(0);
    auto& c = driven_solver.field(c_slot);
    auto& T = driven_solver.field(t_slot);
    for (int j = 0; j < phi.extent(1); ++j) {
      const double y = kTwoPi * (closed_solver.localY0() + j) / kNy;
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = kTwoPi * (closed_solver.localX0() + i) / kNx;
        const double v = 0.05 + 0.2 * std::sin(x) * std::cos(y);
        phi.host(i, j, 0) = v;
        c.host(i, j, 0) = v;
        T.host(i, j, 0) = 0.8 + 0.1 * std::cos(x);
      }
    }

    if (rank == 0) {
      std::printf(
          "closed: conservesMass=%d groups=%zu | driven: conservesMass=%d groups=%zu\n",
          closed_model->conservesMass(0) ? 1 : 0,
          closed_model->densityGroupCount(),
          driven_model->conservesMass(c_slot) ? 1 : 0,
          driven_model->densityGroupCount());
    }

    for (int step = 0; step <= 10; ++step) {
      if (step == 5) {
        for (int j = 0; j < T.extent(1); ++j) {
          for (int i = 0; i < T.extent(0); ++i) {
            T.host(i, j, 0) = 1.6;
          }
        }
      }
      if (step % 5 == 0) {
        const double m_closed = globalMean(phi, cells, comm);
        const double f_closed = closed_solver.lyapunov();
        const double m_driven = globalMean(c, cells, comm);
        if (rank == 0) {
          std::printf(
              "step %2d: closed_mean=%+.6f F=%.6f | driven_mean=%+.6f\n", step,
              m_closed, f_closed, m_driven);
        }
      }
      if (step < 10) {
        closed_solver.step();
        driven_solver.step();
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "example composable_equations failed: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
