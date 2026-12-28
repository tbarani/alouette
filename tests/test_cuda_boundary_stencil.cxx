// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_boundary_stencil.cxx
 * \brief Dense matrix and physical halo checks for CUDA boundary conduction.
 * \author Tommaso Barani
 */
#include "../src/thermal/DeviceBoundaryConduction.h"
#include "../src/fft/FieldRealTransform.h"
#include "../src/core/DeviceFlexibleGmres.h"
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "alouette/fft/DistributedRealTransform.h"
#include "bc_dense_oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mpi.h>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace alouette;
using core::BoundaryGrid;
using detail::DeviceBoundaryConduction;
using detail::DeviceBoundaryStencil;
using detail::FieldRealTransform;
using fft::RealBasis;
using thermal::BoundaryData;
using thermal::FaceKind;

void require(const BoundaryGrid& g, bool ok, const char* what) {
  const auto failure = core::collectiveFailure(ok, what, g.communicator());
  if (!failure.empty()) throw std::runtime_error(failure);
}

void checkCase(const BoundaryGrid& g, const BoundaryData& faces) {
  const int nx = g.nx(), ny = g.ny(), ln = g.localNy();
  const int offset = nx * g.localY0(), count = nx * ny;
  std::vector<double> k(count), u(count), s(count), expected(count);
  Field<double> host("test staging", nx, ln);
  auto device = [&](const char* name) { return Field<double>(name, nx, ln, 1, FieldResidency::Cuda); };
  auto dk = device("test k"), du = device("test u"), ds = device("test source");
  auto result = device("test result");
  auto upload = [&](Field<double>& field, const std::vector<double>& global) {
    std::copy_n(global.data() + offset, host.size(), host.hostData());
    field.copyFrom(host);
  };
  for (int c = 0; c < count; ++c) {
    k[c] = 0.5 + 0.1 * c + 0.2 * (c % 3);
    u[c] = std::sin(0.6 * c) + 0.05 * c;
    s[c] = 0.4 - 0.02 * c;
  }
  upload(dk, k);
  upload(du, u);
  upload(ds, s);
  const auto matrix = bcoracle::assemble(nx, ny, g.hx(), g.hy(), k, faces);
  DeviceBoundaryStencil stencil(g, faces, dk);
  auto compare = [&](const char* what) {
    host.copyFrom(result);
    double error = 0.0;
    for (std::size_t c = 0; c < host.size(); ++c) {
      const double ref = expected[offset + c];
      const double err = std::abs(host.hostData()[c] - ref) / (1.0 + std::abs(ref));
      error = std::isfinite(err) ? std::max(error, err) : err;
      if (!std::isfinite(error)) break;
    }
    std::printf("CUDA %s %dx%d rank %d scaled max error %.3g\n", what, nx, ny, g.rank(), error);
    require(g, error <= 2e-13, what);
  };
  matrix.apply(u, expected);
  stencil.apply(du, result);
  compare("dense stencil");
  // A second unrelated vector requires fresh iterate halos, with cached k.
  for (int c = 0; c < count; ++c) u[c] = std::cos(c) - 0.2 * c;
  upload(du, u);
  matrix.apply(u, expected);
  stencil.apply(du, result);
  compare("updated halos");
  for (int c = 0; c < count; ++c) expected[c] = matrix.at(c, c);
  stencil.diagonal(result);
  compare("diagonal");
  expected = bcoracle::boundaryRhs(nx, ny, g.hx(), g.hy(), k, faces);
  for (int c = 0; c < count; ++c) expected[c] += s[c];
  stencil.rhs(ds, result);
  compare("boundary forcing");

  DeviceBoundaryConduction pcg(g, faces, dk);
  constexpr double kRtol = 1e-13, kAtol = 1e-13;
  const auto report = pcg.solveJacobi(ds, result, 3 * count, kRtol, kAtol);
  expected = bcoracle::solve(nx, ny, g.hx(), g.hy(), k, s, faces);
  compare("Jacobi PCG dense solution");
  require(g, report.residual <= kAtol + kRtol * report.rhs_norm, "PCG reported residual");
  std::vector<int> counts(g.size()), offsets(g.size());
  for (int r = 0; r < g.size(); ++r) {
    counts[r] = nx * BoundaryGrid::blockCount(ny, g.size(), r);
    offsets[r] = nx * BoundaryGrid::blockStart(ny, g.size(), r);
  }
  // Gather only in this tiny test: independently recompute the full physical residual.
  std::vector<double> solution(count), image(count);
  MPI_Allgatherv(host.hostData(), counts[g.rank()], MPI_DOUBLE, solution.data(),
                 counts.data(), offsets.data(), MPI_DOUBLE,
                 reinterpret_cast<MPI_Comm>(g.communicator()));
  matrix.apply(solution, image);
  const auto bc = bcoracle::boundaryRhs(nx, ny, g.hx(), g.hy(), k, faces);
  double rr = 0.0;
  for (int c = 0; c < count; ++c) {
    const double r = s[c] + bc[c] - image[c];
    rr += r * r;
  }
  const double true_residual = std::sqrt(rr * g.cellMeasure());
  require(g, true_residual <= kAtol + kRtol * report.rhs_norm + 4e-13,
          "independent physical residual");
  std::printf("CUDA Jacobi PCG %dx%d rank %d iterations %d true residual %.3g\n",
              nx, ny, g.rank(), report.iterations, true_residual);
  if (report.iterations > 1) {
    bool exhausted = false;
    try {
      pcg.solveJacobi(ds, result, 1, 0.0, kAtol);
    } catch (const std::runtime_error& e) {
      exhausted = std::string_view(e.what()).find("exhausted") != std::string_view::npos;
    }
    require(g, exhausted, "PCG cap refusal");
    host.copyFrom(result);
    require(g, std::equal(solution.data() + offset, solution.data() + offset + host.size(),
                          host.hostData()), "failed PCG leaves accepted field unchanged");
  }

  // Built-in resident spectral PCG must match the dense oracle and CPU iteration count.
  const auto spec_report = pcg.solveSpectral(ds, result, 3 * count, kRtol, kAtol);
  compare("Spectral PCG dense solution");
  require(g, spec_report.residual <= kAtol + kRtol * spec_report.rhs_norm,
          "spectral PCG reported residual");
  {
    thermal::BoundaryConduction cpu_solver(g, faces);
    Field<double> hk("cpu k", nx, ln), hs("cpu s", nx, ln);
    std::copy_n(k.data() + offset, hk.size(), hk.hostData());
    std::copy_n(s.data() + offset, hs.size(), hs.hostData());
    cpu_solver.setConductivity(hk);
    cpu_solver.setSource(hs);
    const int cpu_iters = cpu_solver.solve(3 * count, kRtol, kAtol);
    std::printf("CUDA Spectral PCG %dx%d rank %d iterations %d (CPU %d) residual %.3g\n",
                nx, ny, g.rank(), spec_report.iterations, cpu_iters, spec_report.residual);
    require(g, spec_report.iterations == cpu_iters,
            "spectral PCG iteration parity with CPU BoundaryConduction");
  }

  bool refused = false;
  try {
    stencil.apply(du, g.rank() == g.size() - 1 ? du : result);
  } catch (const std::exception& e) {
    refused = std::string_view(e.what()).find("in place") != std::string_view::npos;
  }
  require(g, refused, "rank-local alias refusal");
  if (g.rank() == g.size() - 1) {
    host.copyFrom(dk);
    host.hostData()[0] = std::numeric_limits<double>::quiet_NaN();
    dk.copyFrom(host);
  }
  refused = false;
  try {
    DeviceBoundaryStencil bad(g, faces, dk);
  } catch (const std::exception& e) {
    refused = std::string_view(e.what()).find("finite and positive") != std::string_view::npos;
  }
  require(g, refused, "rank-local conductivity refusal");
}

void transformCase(const BoundaryGrid& g, RealBasis bx, RealBasis by) {
  const int nx = g.nx(), ny = g.ny(), lx = g.localNx(), ly = g.localNy();
  Field<double> u("input rows", nx, ly), back("output rows", nx, ly);
  Field<double> hcoeff("output columns", lx, ny);
  Field<double> du("input rows CUDA", nx, ly, 1, FieldResidency::Cuda);
  Field<double> result("output rows CUDA", nx, ly, 1, FieldResidency::Cuda);
  Field<double> coeff("coeff CUDA", lx, ny, 1, FieldResidency::Cuda);
  FieldRealTransform transform(g, bx, by, alouette::ExecutionKind::Device,
                               alouette::DeviceTransport::Staged);
  // Independently sum the tensor-product basis against a nonsymmetric field.
  // The two axes have distinct extents in most cases; the global mode offset
  // puts this test's coefficients beyond the first rank's columns.
  const auto signal = [](int i, int j) {
    return 0.3 * i - 0.2 * j + std::cos(0.8 * i * (j + 1)) + (i == j ? 1.0 : 0.0);
  };
  const auto basis = [](RealBasis kind, int n, int k, int j) {
    const bool sine = kind == RealBasis::SineII;
    const double arg = std::numbers::pi * (k + sine) * (j + 0.5) / n;
    return 2.0 * (sine ? std::sin(arg) : std::cos(arg));
  };
  for (int j = 0; j < ly; ++j)
    for (int i = 0; i < nx; ++i)
      u.host(i, j) = signal(i, g.localY0() + j);
  du.copyFrom(u);
  transform.forward(du, coeff);
  hcoeff.copyFrom(coeff);
  double fw = 0.0, scale = 1.0;
  bool finite = true;
  for (int q = 0; q < ny; ++q) {
    for (int p = 0; p < lx; ++p) {
      double expected = 0.0;
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          expected += signal(i, j) * basis(bx, nx, p + g.localX0(), i) * basis(by, ny, q, j);
      finite &= std::isfinite(hcoeff.host(p, q));
      fw = std::max(fw, std::abs(hcoeff.host(p, q) - expected));
      scale = std::max(scale, std::abs(expected));
    }
  }
  require(g, finite && fw <= 4e-13 * scale, "CUDA analytic forward basis");
  transform.inverse(coeff, result);
  back.copyFrom(result);
  auto check_rows = [&](const double* expected, const char* label) {
    double err = 0.0;
    bool values_finite = true;
    for (std::size_t c = 0; c < u.size(); ++c) {
      const double v = back.hostData()[c];
      values_finite &= std::isfinite(v);
      err = std::max(err, std::abs(v - expected[c]) / (1.0 + std::abs(expected[c])));
    }
    std::printf("CUDA %s %dx%d rank %d scaled max error %.3g\n", label, nx, ny, g.rank(), err);
    require(g, values_finite && err <= 4e-13, label);
  };
  check_rows(u.hostData(), "normalized inverse");
  fft::DistributedRealTransform reference(g, bx, by);
  std::vector<double> ref(u.size());
  constexpr double mass = 0.73, diffusion = 2.31;
  reference.applyInverse(u.hostData(), ref.data(), mass, diffusion);
  transform.applyInverse(du, result, mass, diffusion);
  back.copyFrom(result);
  check_rows(ref.data(), "shifted reference inverse");
  // Validate normalized inverse against coefficients not produced by CUDA.
  for (int q = 0; q < ny; ++q)
    for (int p = 0; p < lx; ++p)
      hcoeff.host(p, q) = signal(p + g.localX0(), q);
  coeff.copyFrom(hcoeff);
  reference.inverse(hcoeff.hostData(), ref.data());
  transform.inverse(coeff, result);
  back.copyFrom(result);
  check_rows(ref.data(), "independent FFTW inverse");
  if (bx != by) {
    BoundaryData faces;
    if (bx == RealBasis::SineII) {
      faces.x_faces = FaceKind::Dirichlet;
      faces.left = 4.0;
      faces.right = -2.0;
    } else {
      faces.y_faces = FaceKind::Dirichlet;
      faces.bottom = 4.0;
      faces.top = -2.0;
    }
    const std::vector<double> k(nx * ny, diffusion);
    std::vector<double> source(k.size());
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) source[i + nx * j] = signal(i, j);
    std::fill_n(back.hostData(), back.size(), diffusion);
    result.copyFrom(back);
    DeviceBoundaryConduction pcg(g, faces, result);
    const auto report = pcg.solve(du, result, 4, 1e-12, 1e-12,
        [&](const Field<double>& in, Field<double>& out) {
          transform.applyInverse(in, out, 0.0, diffusion);
        });
    back.copyFrom(result);
    ref = bcoracle::solve(nx, ny, g.hx(), g.hy(), k, source, faces);
    check_rows(ref.data() + nx * g.localY0(), "spectral PCG constant k");
    require(g, report.iterations == 1, "exact constant-k preconditioner");
  }
}

void solveFgmres(const BoundaryGrid& g) {
  const int nx = g.nx(), ny = g.ny(), offset = nx * g.localY0();
  const int n = nx * ny;
  std::vector<double> k(n), rhs(n), image(n);
  for (int c = 0; c < n; ++c) {
    k[c] = 1.0 + 0.1 * (c % 7);
    rhs[c] = std::sin(c + 0.2) + 0.1;
  }
  Field<double> h("FGMRES host", nx, g.localNy());
  auto make = [&](const char* name) {
    return Field<double>(name, nx, g.localNy(), 1, FieldResidency::Cuda);
  };
  auto dk = make("FGMRES conductivity"), b = make("FGMRES rhs"), x = make("FGMRES x");
  std::copy_n(k.data() + offset, h.size(), h.hostData());
  dk.copyFrom(h);
  std::copy_n(rhs.data() + offset, h.size(), h.hostData());
  b.copyFrom(h);
  const BoundaryData faces{FaceKind::Insulated, FaceKind::Dirichlet};
  DeviceBoundaryStencil stencil(g, faces, dk);
  const auto matrix = bcoracle::assemble(nx, ny, g.hx(), g.hy(), k, faces);
  const auto exact = matrix.solve(rhs);
  detail::DeviceFlexibleGmres gmres(h.shape3(), 6, g.communicator());
  auto apply = [&](const auto& in, auto& out) { stencil.apply(in, out); };
  int cycle = 0;
  auto prec = [&](const auto& in, auto& out) {
    // Deliberately varying right preconditioner; must use the stored z basis.
    detail::FieldOps::fill(out, 0.0);
    detail::FieldOps::axpy(out, cycle++ % 2 == 0 ? 0.75 : 1.25, in);
  };
  constexpr double limit = 1e-11;
  core::FlexibleGmresStats stats[2];
  for (int cgs2 = 0; cgs2 <= 1; ++cgs2) {
    const int it = gmres.solve(apply, prec, b, x, {6, 400, limit, cgs2 != 0}, &stats[cgs2]);
    std::vector<double> actual(n);
    std::vector<int> counts(g.size()), offsets(g.size());
    for (int rank = 0; rank < g.size(); ++rank) {
      counts[rank] = nx * BoundaryGrid::blockCount(ny, g.size(), rank);
      offsets[rank] = nx * BoundaryGrid::blockStart(ny, g.size(), rank);
    }
    h.copyFrom(x);
    MPI_Allgatherv(h.hostData(), counts[g.rank()], MPI_DOUBLE, actual.data(), counts.data(),
                   offsets.data(), MPI_DOUBLE, reinterpret_cast<MPI_Comm>(g.communicator()));
    matrix.apply(actual, image);
    double r2 = 0.0, b2 = 0.0, err = 0.0;
    for (int c = 0; c < n; ++c) {
      const double r = rhs[c] - image[c];
      r2 += r * r;
      b2 += rhs[c] * rhs[c];
      err = std::max(err, std::abs(actual[c] - exact[c]));
    }
    require(g, std::sqrt(r2 / b2) <= 1.01 * limit && err < 1e-9, "FGMRES dense residual and solution");
    const auto& st = stats[cgs2];
    require(g, st.restarts > 1 && it == st.iterations && st.preconditioner_calls == it &&
                   st.operator_calls == it + st.true_residual_checks &&
                   st.true_residual_checks == st.restarts, "FGMRES restarted true-residual accounting");
    if (g.rank() == 0)
      std::printf("CUDA %s: %d iterations, %zu projections, relative residual %.3g\n",
                  cgs2 ? "CGS2" : "MGS", it, st.arnoldi_reductions, std::sqrt(r2 / b2));
  }
  require(g, stats[1].arnoldi_reductions == static_cast<std::size_t>(3 * stats[1].iterations) &&
                 stats[0].arnoldi_reductions > 3 * static_cast<std::size_t>(stats[0].iterations),
          "distinct CGS2 packed and MGS dependent reductions");
  bool exhausted = false;
  try {
    gmres.solve(apply, prec, b, x, {1, 1, limit, false});
  } catch (const std::runtime_error& e) {
    exhausted = std::string_view(e.what()).find("iteration cap") != std::string_view::npos;
  }
  require(g, exhausted, "FGMRES cap refusal");
  std::vector<double> saved(h.hostData(), h.hostData() + h.size());
  h.copyFrom(x);
  require(g, std::equal(saved.begin(), saved.end(), h.hostData()), "FGMRES cap is transactional");
}
}  // namespace

/**
 * \brief Run distributed CUDA stencil, transform or FGMRES comparisons.
 * \param argc Argument count.
 * \param argv Optional mode: `transform` or `fgmres`; default is conduction.
 * \return Nonzero on a failed comparison.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int status = 0;
  try {
    const auto comm = alouette::Runtime::mpiComm();
    alouette::Runtime::configureCuda(comm, true);
    alouette::Runtime::init(argc, argv);
    int np = 0;
    // Runtime carries the MPI handle as an opaque value.
    MPI_Comm_size(reinterpret_cast<MPI_Comm>(comm), &np);
    const bool transforms = argc > 1 && std::string_view(argv[1]) == "transform";
    if (argc > 1 && std::string_view(argv[1]) == "fgmres") {
      solveFgmres(BoundaryGrid(9, 11, 9.0, 16.5, comm));
    } else {
      for (auto [nx, ny] : {std::pair{7, np + 1}, {1, np + 1}, {5, np}, {np, 11}}) {
        if (nx < np) continue;  // BoundaryGrid requires nonempty rows and columns.
        const BoundaryGrid grid(nx, ny, 0.9 * nx, 1.7 * ny, comm);
        if (transforms) {
          for (auto bx : {RealBasis::CosineII, RealBasis::SineII})
            for (auto by : {RealBasis::CosineII, RealBasis::SineII})
              transformCase(grid, bx, by);
          continue;
        }
        for (const auto faces : {
            BoundaryData{FaceKind::Insulated, FaceKind::Dirichlet, 0., 0., -2., 3.},
            BoundaryData{FaceKind::Dirichlet, FaceKind::Insulated, 5., -7., 0., 0.}}) {
          checkCase(grid, faces);
        }
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    status = 1;
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
  return status;
}
