// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_boundary_distributed.cxx
 * \brief Distributed mixed-boundary transform, halo, solve and refusal checks.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/fft/DistributedRealTransform.h"
#include "alouette/thermal/BoundaryConduction.h"
#include "bc_dense_oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <mpi.h>

namespace {
using alouette::Field;
using alouette::core::BoundaryGrid;
using alouette::fft::DistributedRealTransform;
using alouette::fft::RealBasis;
using alouette::fft::RealTransform;
using alouette::thermal::BoundaryConduction;
using alouette::thermal::BoundaryData;
using alouette::thermal::FaceKind;
constexpr double kPi = 3.14159265358979323846;
constexpr double kTransformTol = 2e-12;
constexpr double kSolveTol = 2e-10;

// Every assertion reduces first so a failed rank cannot strand its peers.
void check(bool ok, const char* label, MPI_Comm comm) {
  int local = ok ? 0 : 1, failed = 0, rank = 0;
  MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_MAX, comm);
  MPI_Comm_rank(comm, &rank);
  if (rank == 0) std::printf("%s %s\n", failed ? "FAIL" : "ok", label);
  if (failed) throw std::runtime_error(label);
}

template<class Fn>
void refused(Fn&& fn, const char* label, MPI_Comm comm) {
  bool caught = false;
  try { fn(); } catch (const std::invalid_argument&) { caught = true; }
  check(caught, label, comm);
}

// Whole-box replication is confined to this explicitly labelled test oracle.
std::vector<double> gather_oracle(const double* slab, const BoundaryGrid& g,
                                  MPI_Comm comm) {
  std::vector<int> counts(g.size()), displacements(g.size());
  for (int r = 0; r < g.size(); ++r) {
    counts[r] = g.nx() * BoundaryGrid::block_count(g.ny(), g.size(), r);
    displacements[r] = g.nx() * BoundaryGrid::block_start(g.ny(), g.size(), r);
  }
  std::vector<double> all(static_cast<std::size_t>(g.nx()) * g.ny());
  MPI_Allgatherv(slab, g.nx() * g.local_ny(), MPI_DOUBLE, all.data(),
                 counts.data(), displacements.data(), MPI_DOUBLE, comm);
  return all;
}

double max_error(const double* a, const double* b, std::size_t n) {
  double error = 0.0;
  for (std::size_t c = 0; c < n; ++c) error = std::max(error, std::abs(a[c] - b[c]));
  return error;
}

void transforms(MPI_Comm comm) {
  int size = 1, rank = 0;
  MPI_Comm_size(comm, &size);
  MPI_Comm_rank(comm, &rank);
  // The sanctioned opaque MPI boundary: carry the handle value, not its address.
  void* opaque = reinterpret_cast<void*>(comm);
  for (const auto& [nx, ny] : {std::pair{7, 11}, {12, 5}, {5, 12}, {4, 4}}) {
    BoundaryGrid g(nx, ny, 1.3 * nx, 2.1 * ny, opaque);
    for (const auto bx : {RealBasis::CosineII, RealBasis::SineII}) {
      for (const auto by : {RealBasis::CosineII, RealBasis::SineII}) {
        DistributedRealTransform dt(g, bx, by);
        std::vector<double> u(dt.row_layout_size()), coeff(dt.column_layout_size());
        std::vector<double> back(u.size()), cols(coeff.size());
        for (int j = 0; j < g.local_ny(); ++j)
          for (int i = 0; i < nx; ++i)
            u[i + nx * j] = 3 * i + .5 * (j + g.local_y0()) +
                7 * std::sin(.9 * i) + 2 * std::cos(1.7 * (j + g.local_y0()));
        const auto saved = u;
        dt.to_columns(u.data(), cols.data());
        // Pin the intermediate layout, not only the mutually inverse pair.
        bool layout = true;
        const auto all = gather_oracle(u.data(), g, comm);
        for (int j = 0; j < ny; ++j)
          for (int i = 0; i < g.local_nx(); ++i)
            layout &= cols[i + g.local_nx() * j] == all[g.local_x0() + i + nx * j];
        check(layout, "transpose global layout", comm);
        dt.to_rows(cols.data(), back.data());
        check(std::memcmp(u.data(), back.data(), u.size() * sizeof(double)) == 0,
              "transpose byte identity", comm);
        dt.forward(u.data(), coeff.data());
        dt.inverse(coeff.data(), back.data());
        check(max_error(u.data(), back.data(), u.size()) < kTransformTol,
              "full transform roundtrip", comm);
        RealTransform serial(nx, ny, g.hx(), g.hy(), bx, by);
        Field<double> input("oracle_in", nx, ny), sc("oracle_coeff", nx, ny);
        Field<double> result("oracle_inverse", nx, ny);
        std::copy(all.begin(), all.end(), input.host_data());
        serial.forward(input, sc);
        double error = 0.0;
        for (int j = 0; j < ny; ++j)
          for (int i = 0; i < g.local_nx(); ++i)
            error = std::max(error, std::abs(coeff[i + g.local_nx() * j] -
                                        sc.host(g.local_x0() + i, j)));
        check(error < kTransformTol, "coefficients vs serial oracle", comm);
        dt.apply_inverse(u.data(), back.data(), 2.5, .75);
        serial.apply_inverse(input, result, 2.5, .75);
        check(max_error(back.data(), result.host_data() + nx * g.local_y0(),
                        back.size()) < kTransformTol,
              "reference inverse vs serial oracle", comm);
        check(u == saved, "input remains unchanged", comm);

        // A high global x mode in the LAST coefficient block exposes local-p
        // indexing. The denominator is derived independently from the FV mode.
        const int p = nx - 1, q = ny - 2;
        const double ax = bx == RealBasis::CosineII ? p : p + 1;
        const double ay = by == RealBasis::CosineII ? q : q + 1;
        const double lambda = 4 * std::pow(std::sin(kPi * ax / (2 * nx)) / g.hx(), 2)
                            + 4 * std::pow(std::sin(kPi * ay / (2 * ny)) / g.hy(), 2);
        for (int j = 0; j < g.local_ny(); ++j) {
          for (int i = 0; i < nx; ++i) {
            const double x = kPi * ax * (i + .5) / nx;
            const double y = kPi * ay * (j + g.local_y0() + .5) / ny;
            u[i + nx * j] = (bx == RealBasis::CosineII ? std::cos(x) : std::sin(x)) *
                           (by == RealBasis::CosineII ? std::cos(y) : std::sin(y));
          }
        }
        dt.apply_inverse(u.data(), back.data(), 1.0, .7);
        for (std::size_t c = 0; c < u.size(); ++c) u[c] /= 1 + .7 * lambda;
        check(max_error(u.data(), back.data(), u.size()) < kTransformTol,
              "last-block global mode inverse", comm);
        if (size > 1) {
          const int wrong_p = p - BoundaryGrid::block_start(nx, size, size - 1);
          check(std::abs(dt.eigenvalue(wrong_p, q) - lambda) > .01,
                "local-mode offset negative control has teeth", comm);
        }
        refused([&] { dt.to_columns(u.data(), rank == size - 1 ? u.data() : cols.data()); },
                "rank-local alias refusal is coordinated", comm);
        refused([&] { dt.divide_diagonal(cols.data(), 0, 0); },
                "zero operator refused", comm);
        refused([&] { dt.divide_diagonal(cols.data(), 1, std::numeric_limits<double>::max()); },
                "overflow diagonal refused", comm);
        if (bx == RealBasis::CosineII && by == RealBasis::CosineII)
          refused([&] { dt.divide_diagonal(cols.data(), 0, 1); },
                  "ungauged insulated inverse refused", comm);
      }
    }
  }
  refused([&] {
    BoundaryGrid huge(46341, 46341, 1, 1, opaque);
    DistributedRealTransform dt(huge, RealBasis::CosineII, RealBasis::SineII);
  }, "MPI int count overflow refused before allocation", comm);
  if (size > 1)
    refused([&] { BoundaryGrid small(1, 9, 1, 1, opaque); },
            "rank ceiling refused", comm);
}

void conduction(MPI_Comm comm) {
  int rank = 0, size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  for (const auto& [nx, ny] : {std::pair{7, 11}, {5, 4}, {4, 5}}) {
  for (const bool xd : {false, true}) {
    BoundaryGrid g(nx, ny, 2.3, 4.7, reinterpret_cast<void*>(comm));
    BoundaryData faces;
    faces.x_faces = xd ? FaceKind::Dirichlet : FaceKind::Insulated;
    faces.y_faces = xd ? FaceKind::Insulated : FaceKind::Dirichlet;
    if (xd) { faces.left = 390; faces.right = 440; }
    else { faces.bottom = 390; faces.top = 440; }
    BoundaryConduction solver(g, faces);
    Field<double> k("k", g.nx(), g.local_ny()), s("s", g.nx(), g.local_ny());
    Field<double> v("v", g.nx(), g.local_ny()), av("av", g.nx(), g.local_ny());
    for (int j = 0; j < g.local_ny(); ++j) {
      const int y = j + g.local_y0();
      for (int i = 0; i < g.nx(); ++i) {
        k.host(i, j) = 1 + (i * 3 + y * 7) % 13;
        s.host(i, j) = .3 + std::sin(.7 * i + 1.3 * y);
        v.host(i, j) = .4 * i + y * y + std::sin(1.2 * i + .8 * y);
      }
    }
    const auto all_k = gather_oracle(k.host_data(), g, comm);
    const auto all_s = gather_oracle(s.host_data(), g, comm);
    const auto all_v = gather_oracle(v.host_data(), g, comm);
    solver.set_conductivity(k);
    solver.set_source(s);
    refused([&] { solver.solve(rank == size - 1 ? 0 : 100, 1e-12, 1e-9); },
            "rank-local invalid solve control refused", comm);
    solver.apply_operator(v, av);
    const auto matrix = bcoracle::assemble(g.nx(), g.ny(), g.hx(), g.hy(), all_k, faces);
    std::vector<double> oracle_av(all_v.size());
    matrix.apply(all_v, oracle_av);
    check(max_error(av.host_data(), oracle_av.data() + g.nx() * g.local_y0(),
                    av.size()) < 3e-11, "non-wrapping MPI operator vs dense FV", comm);
    // Deliberately add a periodic top-bottom bond: it must change the end row.
    const double ring_bond = 2 * all_k[0] * all_k[g.nx() * (g.ny() - 1)] /
                            (all_k[0] + all_k[g.nx() * (g.ny() - 1)]);
    check(std::abs(ring_bond * (all_v[0] - all_v[g.nx() * (g.ny() - 1)]) /
                   (g.hy() * g.hy())) > 1, "wrap negative control has teeth", comm);
    solver.solve(1000, 1e-12, 1e-10);
    const auto expected = bcoracle::solve(g.nx(), g.ny(), g.hx(), g.hy(), all_k, all_s, faces);
    check(max_error(solver.temperature().host_data(),
                    expected.data() + g.nx() * g.local_y0(), k.size()) < kSolveTol,
          "distributed temperature vs dense solve", comm);
    solver.apply_operator(solver.temperature(), av);
    const auto b = bcoracle::boundary_rhs(g.nx(), g.ny(), g.hx(), g.hy(), all_k, faces);
    double residual = 0, norm = 0, source = 0;
    for (std::size_t c = 0; c < av.size(); ++c) {
      const auto global = c + static_cast<std::size_t>(g.nx()) * g.local_y0();
      residual += std::pow(av.host_data()[c] - all_s[global] - b[global], 2);
      norm += std::pow(all_s[global] + b[global], 2);
      source += s.host_data()[c] * g.cell_measure();
    }
    double sums[3] = {residual, norm, source}, totals[3];
    MPI_Allreduce(sums, totals, 3, MPI_DOUBLE, MPI_SUM, comm);
    check(std::sqrt(totals[0] / totals[1]) < 2e-12, "independent true residual", comm);
    double heat = 0;
    for (int f = 0; f < 4; ++f) heat += solver.boundary_heat_out(f);
    check(std::abs(heat - totals[2]) < 2e-8, "global heat balance W/m", comm);
    if (rank == 0) std::printf("MEASURE np=%d xd=%d residual=%.5e balance=%.5e\n",
        size, xd, std::sqrt(totals[0] / totals[1]), std::abs(heat - totals[2]));

    const double old_k = k.host(0, 0);
    if (rank == size - 1) k.host(0, 0) = -1;
    refused([&] { solver.set_conductivity(k); }, "rank-local bad coefficient refused", comm);
    k.host(0, 0) = old_k;
    Field<double> bad("bad", g.nx() + (rank == size - 1 ? 1 : 0), g.local_ny());
    refused([&] { solver.set_conductivity(bad); }, "rank-local bad conductivity shape refused", comm);
    refused([&] { solver.set_source(bad); }, "rank-local bad source shape refused", comm);
    refused([&] { solver.apply_operator(rank == size - 1 ? bad : v, av); },
            "rank-local bad operator shape refused", comm);
    const double old_source = s.host(0, 0);
    if (rank == size - 1) s.host(0, 0) = std::numeric_limits<double>::quiet_NaN();
    refused([&] { solver.set_source(s); }, "rank-local NaN source refused", comm);
    s.host(0, 0) = old_source;
    for (std::size_t c = 0; c < k.size(); ++c) {
      k.host_data()[c] = 3;
      s.host_data()[c] = 0;
    }
    solver.set_conductivity(k);
    solver.set_source(s);
    const int iterations = solver.solve(100, 1e-12, 1e-9);
    const auto linear = bcoracle::lift(nx, ny, faces);
    check(iterations == 0 && max_error(solver.temperature().host_data(),
          linear.data() + nx * g.local_y0(), k.size()) < 1e-12,
          "distributed constant-k lift accepted without iterations", comm);
  }
  }
}
} // namespace

/**
 * \brief Run the MPI boundary gates and a rank-zero-only SELF isolation leg.
 * \param argc Number of arguments.
 * \param argv Optional mode and expected communicator size.
 * \return Zero on success; an unexpected exception aborts the test communicator.
 */
int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  alouette::Runtime::init(argc, argv);
  // Sanctioned opaque MPI handle boundary.
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(alouette::Runtime::mpi_comm());
  try {
    int size = 1;
    MPI_Comm_size(comm, &size);
    if (argc > 2) check(size == std::stoi(argv[2]), "expected MPI world size", comm);
    const bool thermal = argc > 1 && std::string(argv[1]) == "conduction";
    if (thermal) conduction(comm); else transforms(comm);
    // Only rank zero enters: any accidental WORLD collective hangs this gate.
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
      if (thermal) conduction(MPI_COMM_SELF); else transforms(MPI_COMM_SELF);
    }
    MPI_Barrier(comm);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "boundary distributed: %s\n", e.what());
    MPI_Abort(comm, 1);
  }
  alouette::Runtime::finalize();
  return 0;
}
