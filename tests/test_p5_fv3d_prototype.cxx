// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_p5_fv3d_prototype.cxx
 * \brief P5.4 tests pinning the 2D baseline and verifying the 3D Host FV prototype.
 * \author Tommaso Barani
 */

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/BoundaryGrid3D.h"
#include "alouette/core/ConjugateGradient.h"
#include "alouette/core/FVOperator2D.h"
#include "alouette/core/FVOperator3D.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = std::numbers::pi;

void requireAll(bool cond, MPI_Comm comm, const std::string& msg) {
  int local = cond ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (global == 0) {
    throw std::runtime_error("test_p5_fv3d_prototype: " + msg);
  }
}

double globalSum(const std::vector<double>& v, double weight, MPI_Comm comm) {
  double local = 0.0;
  for (double x : v) {
    local += x;
  }
  local *= weight;
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global;
}

// Pin 2D face conventions and conservation baseline before 3D verification.
void testPinned2DBaseline(MPI_Comm comm, void* opaque_comm) {
  const alouette::core::BoundaryGrid g(8, 8, 2.0, 1.0, opaque_comm);
  const alouette::core::BoundaryData faces{
      alouette::core::FaceKind::Dirichlet, alouette::core::FaceKind::Insulated,
      100.0, 200.0, 0.0, 0.0};
  constexpr double kD = 2.5;
  alouette::core::FVOperator2D op(g, faces);
  std::vector<double> k(static_cast<std::size_t>(g.nx() * g.localNy()), kD);
  op.setConductivity(k);
  std::vector<double> u(k.size(), 0.0);
  for (int j = 0; j < g.localNy(); ++j) {
    for (int i = 0; i < g.nx(); ++i) {
      const double x = g.xCenter(i);
      u[static_cast<std::size_t>(j * g.nx() + i)] = 100.0 + 50.0 * x;
    }
  }
  const double q_left = op.boundaryFluxOut(2, u);
  const double q_right = op.boundaryFluxOut(3, u);
  const double q_want = kD * g.ly() * 100.0 / g.lx();
  requireAll(std::fabs(q_left - q_want) <= 1e-12 &&
                 std::fabs(q_right + q_want) <= 1e-12 &&
                 std::fabs(op.boundaryFluxOut(0, u)) == 0.0 &&
                 std::fabs(op.boundaryFluxOut(1, u)) == 0.0,
             comm, "pinned 2D linear fluxes");
}

std::vector<double> solve3D(const alouette::core::FVOperator3D& op, double mass,
                            const std::vector<double>& source, int max_iter,
                            double rtol, double atol) {
  const std::size_t n = source.size();
  std::vector<double> rhs(n, 0.0);
  op.boundaryRhs(rhs);
  for (std::size_t i = 0; i < n; ++i) {
    rhs[i] += source[i];
  }
  std::vector<double> diag(n, 0.0);
  op.diagonal(mass, diag);
  std::vector<double> x(n, 0.0);
  alouette::core::PcgParams params;
  params.max_iter = max_iter;
  params.rtol = rtol;
  params.atol = atol;
  params.weight = op.grid().cellMeasure();
  params.label = "FV3D";
  auto apply = [&op, mass](std::span<const double> in,
                           std::span<double> out) {
    op.apply(mass, in, out);
  };
  auto precond = [&diag](std::span<const double> in, std::span<double> out) {
    for (std::size_t i = 0; i < in.size(); ++i) {
      out[i] = in[i] / diag[i];
    }
  };
  (void)alouette::core::preconditionedCg(apply, precond, rhs, x,
                                         op.grid().communicator(), params);
  return x;
}

void testLinearProfilesAllAxes(MPI_Comm comm, void* opaque_comm) {
  constexpr double kD = 2.0;
  constexpr double kLx = 2.0;
  constexpr double kLy = 1.5;
  constexpr double kLz = 1.2;
  const alouette::core::BoundaryGrid3D g(6, 6, 8, kLx, kLy, kLz, opaque_comm);
  const std::size_t n = static_cast<std::size_t>(g.nx()) *
                        static_cast<std::size_t>(g.ny()) *
                        static_cast<std::size_t>(g.localNz());
  const std::vector<double> zero(n, 0.0);

  for (int axis = 0; axis < 3; ++axis) {
    alouette::core::BoundaryData3D faces;
    if (axis == 0) {
      faces.x_faces = alouette::core::FaceKind::Dirichlet;
      faces.left = 100.0;
      faces.right = 160.0;
    } else if (axis == 1) {
      faces.y_faces = alouette::core::FaceKind::Dirichlet;
      faces.south = 200.0;
      faces.north = 230.0;
    } else {
      faces.z_faces = alouette::core::FaceKind::Dirichlet;
      faces.bottom = 300.0;
      faces.top = 348.0;
    }
    alouette::core::FVOperator3D op(g, faces, kD);
    op.validateSteadySolvable();
    const auto u = solve3D(op, 0.0, zero, 1000, 1e-13, 1e-12);
    double max_err = 0.0;
    double scale = 1.0;
    for (int k = 0; k < g.localNz(); ++k) {
      const double z = g.zCenter(g.localZ0() + k);
      for (int j = 0; j < g.ny(); ++j) {
        const double y = g.yCenter(j);
        for (int i = 0; i < g.nx(); ++i) {
          const double x = g.xCenter(i);
          const double exact =
              (axis == 0) ? (100.0 + 60.0 * x / kLx)
                          : (axis == 1 ? (200.0 + 30.0 * y / kLy)
                                       : (300.0 + 48.0 * z / kLz));
          scale = std::max(scale, std::fabs(exact));
          const std::size_t idx =
              static_cast<std::size_t>((k * g.ny() + j) * g.nx() + i);
          max_err = std::max(max_err, std::fabs(u[idx] - exact));
        }
      }
    }
    double g_err = 0.0;
    MPI_Allreduce(&max_err, &g_err, 1, MPI_DOUBLE, MPI_MAX, comm);
    requireAll(g_err <= 1e-11 * scale, comm,
               "3D linear profile axis=" + std::to_string(axis) +
                   " err=" + std::to_string(g_err));

    double q_sum = 0.0;
    for (int f = 0; f < 6; ++f) {
      q_sum += op.boundaryFluxOut(f, u);
    }
    requireAll(std::fabs(q_sum) <= 1e-10, comm,
               "3D linear net flux balance axis=" + std::to_string(axis));
    if (axis == 2) {
      const double q_want = kD * (kLx * kLy) * 48.0 / kLz;
      requireAll(std::fabs(op.boundaryFluxOut(0, u) - q_want) <= 1e-10 &&
                     std::fabs(op.boundaryFluxOut(1, u) + q_want) <= 1e-10,
                 comm, "3D z-axis signed face fluxes");
    }
  }
}

void testManufacturedRefinement(int rank, MPI_Comm comm, void* opaque_comm) {
  constexpr double kD = 1.5;
  constexpr double kLx = 1.0;
  constexpr double kLy = 1.2;
  constexpr double kLz = 0.8;
  const double lam =
      kD * kPi * kPi *
      (1.0 / (kLx * kLx) + 1.0 / (kLy * kLy) + 1.0 / (kLz * kLz));

  std::vector<double> l2_errs;
  for (int n : {8, 16, 32}) {
    const alouette::core::BoundaryGrid3D g(n, n, n, kLx, kLy, kLz, opaque_comm);
    alouette::core::BoundaryData3D faces;
    faces.x_faces = alouette::core::FaceKind::Dirichlet;
    faces.y_faces = alouette::core::FaceKind::Insulated;
    faces.z_faces = alouette::core::FaceKind::Dirichlet;
    alouette::core::FVOperator3D op(g, faces, kD);

    const std::size_t local_n = static_cast<std::size_t>(g.nx()) *
                              static_cast<std::size_t>(g.ny()) *
                              static_cast<std::size_t>(g.localNz());
    std::vector<double> src(local_n, 0.0);
    std::vector<double> exact(local_n, 0.0);
    for (int k = 0; k < g.localNz(); ++k) {
      const double sz = std::sin(kPi * g.zCenter(g.localZ0() + k) / kLz);
      for (int j = 0; j < g.ny(); ++j) {
        const double cy = std::cos(kPi * g.yCenter(j) / kLy);
        for (int i = 0; i < g.nx(); ++i) {
          const double sx = std::sin(kPi * g.xCenter(i) / kLx);
          const std::size_t idx =
              static_cast<std::size_t>((k * g.ny() + j) * g.nx() + i);
          exact[idx] = sx * cy * sz;
          src[idx] = lam * exact[idx];
        }
      }
    }
    const auto u = solve3D(op, 0.0, src, 2000, 1e-12, 1e-13);
    std::vector<double> sq(local_n, 0.0);
    for (std::size_t idx = 0; idx < local_n; ++idx) {
      const double d = u[idx] - exact[idx];
      sq[idx] = d * d;
    }
    const double l2 = std::sqrt(globalSum(sq, g.cellMeasure(), comm));
    l2_errs.push_back(l2);
    if (rank == 0) {
      std::printf("FV3D MMS N=%d L2=%.6e\n", n, l2);
    }
  }
  const double p1 = std::log2(l2_errs[0] / l2_errs[1]);
  const double p2 = std::log2(l2_errs[1] / l2_errs[2]);
  if (rank == 0) {
    std::printf("FV3D MMS orders: p1=%.3f p2=%.3f\n", p1, p2);
  }
  requireAll(p1 >= 1.95 && p2 >= 1.95, comm,
             "3D MMS spatial order must be >= 1.95");
}

void testEvolutionConservationAndOneCellSlab(int size, MPI_Comm comm,
                                             void* opaque_comm) {
  // 1. Evolution with positive mass and all-Insulated source conservation.
  {
    const alouette::core::BoundaryGrid3D g(6, 6, 8, 1.0, 1.0, 1.0, opaque_comm);
    const alouette::core::BoundaryData3D faces;
    alouette::core::FVOperator3D op(g, faces, 0.5);
    const std::size_t n = static_cast<std::size_t>(g.nx()) *
                          static_cast<std::size_t>(g.ny()) *
                          static_cast<std::size_t>(g.localNz());
    constexpr double kDt = 0.05;
    constexpr double kMass = 1.0 / kDt;
    constexpr double kS = 2.0;
    std::vector<double> u0(n, 0.3);
    std::vector<double> rhs(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      rhs[i] = kMass * u0[i] + kS;
    }
    const auto u1 = solve3D(op, kMass, rhs, 500, 1e-12, 1e-12);
    const double m0 = globalSum(u0, g.cellMeasure(), comm);
    const double m1 = globalSum(u1, g.cellMeasure(), comm);
    double flux = 0.0;
    for (int f = 0; f < 6; ++f) {
      flux += op.boundaryFluxOut(f, u1);
    }
    const double bal = (m1 - m0) / kDt + flux - kS;
    requireAll(std::fabs(bal) <= 1e-11, comm,
               "3D insulated evolution conservation balance");
  }

  // 2. Exact 1-cell local z-slab (nz == size => local_nz == 1 on every rank).
  {
    const alouette::core::BoundaryGrid3D g(4, 4, size, 1.0, 1.0, 1.0,
                                           opaque_comm);
    requireAll(g.localNz() == 1, comm, "local_nz == 1 slab");
    alouette::core::BoundaryData3D faces;
    faces.z_faces = alouette::core::FaceKind::Dirichlet;
    faces.bottom = 10.0;
    faces.top = 20.0;
    alouette::core::FVOperator3D op(g, faces, 1.0);
    const std::size_t n = static_cast<std::size_t>(g.nx()) *
                          static_cast<std::size_t>(g.ny()) *
                          static_cast<std::size_t>(g.localNz());
    const auto u = solve3D(op, 0.0, std::vector<double>(n, 0.0), 500, 1e-12,
                           1e-12);
    const double exact = 10.0 + 10.0 * g.zCenter(g.localZ0());
    double err = 0.0;
    for (double v : u) {
      err = std::max(err, std::fabs(v - exact));
    }
    requireAll(err <= 1e-10, comm, "1-cell local z-slab linear z solution");
  }
}

void testNegativeControls(int size, MPI_Comm comm, void* opaque_comm) {
  const alouette::core::BoundaryGrid3D g(4, 4, std::max(4, size), 1.0, 1.0, 1.0,
                                         opaque_comm);
  // All-Insulated steady refusal.
  bool steady_null_refused = false;
  try {
    alouette::core::FVOperator3D op(g, {}, 1.0);
    op.validateSteadySolvable();
  } catch (const std::invalid_argument&) {
    steady_null_refused = true;
  }
  requireAll(steady_null_refused, comm, "all-Insulated steady refused");

  // Negative diffusivity refusal.
  bool neg_d_refused = false;
  try {
    alouette::core::FVOperator3D op(g, {}, -0.1);
  } catch (const std::invalid_argument&) {
    neg_d_refused = true;
  }
  requireAll(neg_d_refused, comm, "negative D refused");

  // Non-zero prescribed value on insulated face refusal.
  bool ins_val_refused = false;
  try {
    alouette::core::BoundaryData3D bad;
    bad.left = 1.0;
    alouette::core::FVOperator3D op(g, bad, 1.0);
  } catch (const std::invalid_argument&) {
    ins_val_refused = true;
  }
  requireAll(ins_val_refused, comm, "insulated face data refused");

  // size > nz refusal.
  if (size > 1) {
    bool ceiling_refused = false;
    try {
      alouette::core::BoundaryGrid3D bad_g(4, 4, size - 1, 1.0, 1.0, 1.0,
                                           opaque_comm);
      (void)bad_g;
    } catch (const std::invalid_argument&) {
      ceiling_refused = true;
    }
    requireAll(ceiling_refused, comm, "size > nz rank ceiling refused");
  }
}

}  // namespace

/**
 * \brief Entry point for the P5.4 3D Cartesian FV prototype test suite.
 * \param argc Process argument count.
 * \param argv Process argument vector.
 * \return Exit code 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int exit_code = 0;
  try {
    void* opaque_comm = alouette::Runtime::mpiComm();
    // Sanctioned opaque void* -> MPI_Comm boundary conversion.
    MPI_Comm comm = reinterpret_cast<MPI_Comm>(opaque_comm);
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    testPinned2DBaseline(comm, opaque_comm);
    testLinearProfilesAllAxes(comm, opaque_comm);
    testManufacturedRefinement(rank, comm, opaque_comm);
    testEvolutionConservationAndOneCellSlab(size, comm, opaque_comm);
    testNegativeControls(size, comm, opaque_comm);

    if (rank == 0) {
      std::printf("test_p5_fv3d_prototype PASSED (np=%d)\n", size);
    }
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "ERROR: %s\n", exc.what());
    exit_code = 1;
  }
  alouette::Runtime::finalize();
  return exit_code;
}
