// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_collective.cxx
 * \brief P2 MPI verification: distributed 2D/3D assembled solves, rank
 *        agreement refusals before planning, and disjoint communicator isolation.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Throw on assertion failure.
 * \param condition Required condition.
 * \param msg       Diagnostic description.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_equation_collective failed: " + msg);
  }
}

/**
 * \brief Compute global maximum absolute value across `comm`.
 * \param local_max Rank-local maximum.
 * \param comm      MPI communicator.
 * \return Global maximum.
 */
double globalMax(double local_max, MPI_Comm comm) {
  double out = 0.0;
  MPI_Allreduce(&local_max, &out, 1, MPI_DOUBLE, MPI_MAX, comm);
  return out;
}

/**
 * \brief Distributed 2D heat mode and 2-field coupled mode with frozen input.
 * \param comm MPI communicator.
 */
void testDistributed2D(MPI_Comm comm) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*
  constexpr int kNx = 32;
  constexpr int kNy = 24;
  constexpr double kLx = kTwoPi;
  constexpr double kLy = 2.0 * kTwoPi;
  constexpr double kKx = 2.0;
  constexpr double kKy = 1.5;
  constexpr double kQ = 6.25;
  constexpr double kC = 2.5;
  constexpr double kD = 0.7;
  constexpr double kH = 0.01;
  constexpr double kSrc = 0.3;

  auto heat_model = alouette::assembleSpectral(
      alouette::EquationSystem("dist_heat_2d")
          .addField("T", alouette::FieldLayout::Conserved)
          .addEquation(
              alouette::heat("T", kC, kD).add(alouette::reaction("0.3"))));
  const double gain = 1.0 / (1.0 + kH * kD * kQ / kC);
  const double shift = kH * kSrc / kC;

  alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
    alouette::StabilizedSemiImplicit s(grid, *heat_model, kH, opaque, kind);
    const auto& g = s.grid();
    auto& f = s.field(0);
    for (int j = 0; j < f.extent(1); ++j) {
      const double y = (s.localY0() + j) * g.dy;
      for (int i = 0; i < f.extent(0); ++i) {
        const double x = (s.localX0() + i) * g.dx;
        f.host(i, j, 0) = 1.2 + 0.4 * std::cos(kKx * x + kKy * y);
      }
    }
    s.step();
    double local_err = 0.0;
    for (int j = 0; j < f.extent(1); ++j) {
      const double y = (s.localY0() + j) * g.dy;
      for (int i = 0; i < f.extent(0); ++i) {
        const double x = (s.localX0() + i) * g.dx;
        const double exact = (1.2 + shift) + 0.4 * gain * std::cos(kKx * x + kKy * y);
        local_err = std::fmax(local_err, std::fabs(f.host(i, j, 0) - exact));
      }
    }
    require(globalMax(local_err, comm) <= 1e-12,
            "distributed 2D heat max_abs_error <= 1e-12");
  }

  // Distributed 2-field coupled mode with frozen input T (24x18x1).
  alouette::EquationSystem sys("dist_coupled_frozen");
  sys.addField("u", alouette::FieldLayout::Conserved);
  sys.addField("v", alouette::FieldLayout::Conserved);
  sys.addInput("T", alouette::FieldLayout::Nonconserved);
  sys.addEquation(
      alouette::reactionDiffusion("u", 2.0, 0.5, "-0.2*u + 0.3*v + 0.1*T"));
  sys.addEquation(alouette::reactionDiffusion("v", 1.5, 0.4, "0.4*u - 0.1*v"));
  auto cm = alouette::assembleSpectral(sys);
  const int su = cm->fieldSlot("u");
  const int sv = cm->fieldSlot("v");
  const int st = cm->fieldSlot("T");

  alouette::SpectralGrid g2(24, 18, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit sc(g2, *cm, kH, opaque);
  for (int j = 0; j < sc.field(su).extent(1); ++j) {
    const double y = (sc.localY0() + j) * sc.grid().dy;
    for (int i = 0; i < sc.field(su).extent(0); ++i) {
      const double x = (sc.localX0() + i) * sc.grid().dx;
      const double cs = std::cos(x + y);
      sc.field(su).host(i, j, 0) = 0.5 + 0.2 * cs;
      sc.field(sv).host(i, j, 0) = -0.2 + 0.1 * cs;
      sc.field(st).host(i, j, 0) = 3.0;
    }
  }
  sc.step();
  const double m_u1 = 0.5 + kH * (-0.2 * 0.5 + 0.3 * (-0.2) + 0.1 * 3.0) / 2.0;
  const double m_v1 = -0.2 + kH * (0.4 * 0.5 - 0.1 * (-0.2)) / 1.5;
  const double a_u1 = (0.2 + kH * (-0.2 * 0.2 + 0.3 * 0.1) / 2.0) /
                      (1.0 + kH * 0.5 * 2.0 / 2.0);
  const double a_v1 = (0.1 + kH * (0.4 * 0.2 - 0.1 * 0.1) / 1.5) /
                      (1.0 + kH * 0.4 * 2.0 / 1.5);
  double local_err = 0.0;
  for (int j = 0; j < sc.field(su).extent(1); ++j) {
    const double y = (sc.localY0() + j) * sc.grid().dy;
    for (int i = 0; i < sc.field(su).extent(0); ++i) {
      const double x = (sc.localX0() + i) * sc.grid().dx;
      const double cs = std::cos(x + y);
      local_err = std::fmax(
          local_err, std::fabs(sc.field(su).host(i, j, 0) - (m_u1 + a_u1 * cs)));
      local_err = std::fmax(
          local_err, std::fabs(sc.field(sv).host(i, j, 0) - (m_v1 + a_v1 * cs)));
      local_err = std::fmax(local_err, std::fabs(sc.field(st).host(i, j, 0) - 3.0));
    }
  }
  require(globalMax(local_err, comm) <= 1e-12,
          "distributed coupled+frozen max_abs_error <= 1e-12");
}

/**
 * \brief Distributed 3D heat mode with z-variation.
 * \param comm MPI communicator.
 */
void testDistributed3D(MPI_Comm comm) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*
  constexpr double kDt = 0.01;
  auto model = alouette::assembleSpectral(
      alouette::EquationSystem("dist_heat_3d")
          .addField("T", alouette::FieldLayout::Conserved)
          .addEquation(alouette::heat("T", 1.0, 0.4)));
  const double gain = 1.0 / (1.0 + kDt * 0.4 * 6.0);  // mode (1, 1, 2)
  alouette::SpectralGrid g3(16, 12, 8, kTwoPi, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit s(g3, *model, kDt, opaque);
  auto& f = s.field(0);
  for (int k = 0; k < f.extent(2); ++k) {
    const double z = (s.localZ0() + k) * s.grid().dz;
    for (int j = 0; j < f.extent(1); ++j) {
      const double y = (s.localY0() + j) * s.grid().dy;
      for (int i = 0; i < f.extent(0); ++i) {
        const double x = (s.localX0() + i) * s.grid().dx;
        f.host(i, j, k) = 0.7 + 0.25 * std::cos(x + y + 2.0 * z);
      }
    }
  }
  s.step();
  double local_err = 0.0;
  for (int k = 0; k < f.extent(2); ++k) {
    const double z = (s.localZ0() + k) * s.grid().dz;
    for (int j = 0; j < f.extent(1); ++j) {
      const double y = (s.localY0() + j) * s.grid().dy;
      for (int i = 0; i < f.extent(0); ++i) {
        const double x = (s.localX0() + i) * s.grid().dx;
        const double exact = 0.7 + 0.25 * gain * std::cos(x + y + 2.0 * z);
        local_err = std::fmax(local_err, std::fabs(f.host(i, j, k) - exact));
      }
    }
  }
  require(globalMax(local_err, comm) <= 1e-12,
          "distributed 3D heat max_abs_error <= 1e-12");
}

/**
 * \brief Verify coordinated pre-plan refusals on D, dt, and FftKind mismatches.
 * \param comm MPI communicator.
 * \param rank Caller rank.
 * \param np   Communicator size.
 */
void testCoordinatedPrePlanRefusals(MPI_Comm comm, int rank, int np) {
  if (np < 2) {
    return;
  }
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*
  alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);

  auto legacy = alouette::generated::makeModel("spinodal_ch");
  auto heat = alouette::assembleSpectral(
      alouette::EquationSystem("preflight")
          .addField("T", alouette::FieldLayout::Conserved)
          .addEquation(alouette::heat("T", 0.7)));
  const auto expectRefusal = [&](const alouette::Model& model, double dt, const char* reason) {
    int refused = 0;
    try {
      alouette::StabilizedSemiImplicit solver(grid, model, dt, opaque);
    } catch (const std::exception& e) {
      refused = std::string(e.what()).find(reason) != std::string::npos;
    }
    int count = 0;
    MPI_Allreduce(&refused, &count, 1, MPI_INT, MPI_SUM, comm);
    require(count == np, std::string("expected collective refusal: ") + reason);
  };
  const alouette::Model& route = rank == 1 ? *legacy : static_cast<const alouette::Model&>(*heat);
  expectRefusal(route, 0.01, "assembled vs legacy");
  expectRefusal(*heat, rank == 1 ? 0.0 : 0.01, "dt must be positive and finite");
  // Both homogeneous routes must still construct successfully on the same communicator.
  {
    alouette::StabilizedSemiImplicit matching_legacy(grid, *legacy, 0.01, opaque);
    alouette::StabilizedSemiImplicit matching_heat(grid, *heat, 0.01, opaque);
  }

  // 1) Diffusivity mismatch.
  {
    const double D = (rank == 1) ? 0.8 : 0.7;
    auto model = alouette::assembleSpectral(
        alouette::EquationSystem("mismatch_d")
            .addField("T", alouette::FieldLayout::Conserved)
            .addEquation(alouette::heat("T", 1.0, D)));
    bool threw = false;
    try {
      alouette::StabilizedSemiImplicit s(grid, *model, 0.01, opaque);
      (void)s;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "D mismatch must throw on all ranks before planning");
  }

  // 2) dt mismatch.
  {
    const double dt = (rank == 1) ? 0.02 : 0.01;
    auto model = alouette::assembleSpectral(
        alouette::EquationSystem("mismatch_dt")
            .addField("T", alouette::FieldLayout::Conserved)
            .addEquation(alouette::heat("T", 1.0, 0.7)));
    bool threw = false;
    try {
      alouette::StabilizedSemiImplicit s(grid, *model, dt, opaque);
      (void)s;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "dt mismatch must throw on all ranks before planning");
  }

  // 3) FftKind mismatch.
  {
    const auto kind =
        (rank == 1) ? alouette::FftKind::C2C : alouette::FftKind::R2C;
    auto model = alouette::assembleSpectral(
        alouette::EquationSystem("mismatch_fft")
            .addField("T", alouette::FieldLayout::Conserved)
            .addEquation(alouette::heat("T", 1.0, 0.7)));
    bool threw = false;
    try {
      alouette::StabilizedSemiImplicit s(grid, *model, 0.01, opaque, kind);
      (void)s;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "FftKind mismatch must throw on all ranks before planning");
  }
}

/**
 * \brief Refuse a rank-local replacement before any batched transform.
 * \param comm Solver communicator.
 * \param rank Local rank.
 * \param np Communicator size.
 */
void testStepRefusal(MPI_Comm comm, int rank, int np) {
  const auto model = alouette::generated::makeModel("grain_growth");
  alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*
  alouette::StabilizedSemiImplicit solver(grid, *model, 0.01, opaque);
  auto& last = solver.field(solver.nFields() - 1);
  alouette::Field<double> wrong("wrong_shape", 1, static_cast<int>(last.size()));
  const auto check = [&](alouette::Field<double>& replacement, const char* reason) {
    const double before = solver.time();
    if (rank == 0) std::swap(last, replacement);
    int refused = 0;
    try {
      solver.step();
    } catch (const std::exception& error) {
      refused = std::string(error.what()).find(reason) != std::string::npos;
    }
    if (rank == 0) std::swap(last, replacement);
    int count = 0;
    MPI_Allreduce(&refused, &count, 1, MPI_INT, MPI_SUM, comm);
    require(count == np && solver.time() == before, "rank-local step refusal");
    solver.step();
    require(solver.time() == before + solver.dt(), "step retry failed");
  };
  check(wrong, "step field shape mismatch");
  solver.setSubsteps(2);
  auto binding = last.binding();
  binding.access = alouette::FieldAccessMode::ReadOnly;
  auto read_only = alouette::Field<double>::borrow(binding);
  check(read_only, "read-only evolving step field");
}

/**
 * \brief Verify rank 0 can run an independent MPI_COMM_SELF solve without hanging peers.
 * \param comm World communicator.
 * \param rank Caller rank.
 */
void testDisjointSelfIsolation(MPI_Comm comm, int rank) {
  if (rank == 0) {
    MPI_Comm self = MPI_COMM_SELF;
    void* opaque_self =
        reinterpret_cast<void*>(self);  // MPI_Comm handle as void*
    auto model = alouette::assembleSpectral(
        alouette::EquationSystem("self_heat")
            .addField("T", alouette::FieldLayout::Conserved)
            .addEquation(alouette::heat("T", 1.0, 0.5)));
    alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit s(grid, *model, 0.01, opaque_self);
    for (int j = 0; j < 16; ++j) {
      for (int i = 0; i < 16; ++i) {
        s.field(0).host(i, j, 0) = 1.0 + 0.2 * std::cos(i * s.grid().dx);
      }
    }
    s.step();
    const double exact = 1.0 + 0.2 / (1.0 + 0.01 * 0.5);
    require(std::fabs(s.field(0).host(0, 0, 0) - exact) <= 1e-12,
            "isolated SELF heat solve matches oracle");
  }
  MPI_Barrier(comm);
}

}  // namespace

/**
 * \brief Entry point for P2 collective agreement and distributed tests.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  MPI_Comm world = reinterpret_cast<MPI_Comm>(
      alouette::Runtime::mpiComm());  // MPI_Comm handle as void*
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(world, &rank);
  MPI_Comm_size(world, &np);

  int rc = 0;
  try {
    testDistributed2D(world);
    testCoordinatedPrePlanRefusals(world, rank, np);
    testStepRefusal(world, rank, np);
    testDisjointSelfIsolation(world, rank);
    testDistributed3D(world);
    if (rank == 0) {
      std::printf("PASS: test_equation_collective (np=%d)\n", np);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
