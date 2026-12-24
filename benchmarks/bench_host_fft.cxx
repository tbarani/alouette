// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file bench_host_fft.cxx
 * \brief Micro-benchmark for the selectable host FFT backend
 *        (ALOUETTE_HOST_FFT_BACKEND = FFTW | POCKETFFT): RealLineTransform
 *        construction vs steady-state X/Y passes, RealTransform and
 *        DistributedRealTransform applyInverse (the PCG preconditioner
 *        kernel), BatchedR2C<HostExec>, and FieldRealTransform applyInverse.
 *        Reports median / IQR / min / max over repeated samples with warmup
 *        discarded, as CSV on stdout. NOT a pass/fail check: the A/B
 *        comparison against the other backend lives in
 *        scripts/bench_host_fft_backend.sh.
 * \author Tommaso Barani
 */
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Runtime.h"
#include "alouette/fft/DistributedRealTransform.h"
#include "alouette/fft/RealTransform.h"
#include "fft/BatchedR2C.h"
#include "fft/FieldRealTransform.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include <mpi.h>

namespace {

using alouette::fft::RealBasis;
using alouette::fft::RealLineTransform;
using alouette::fft::RealTransform;
using Clock = std::chrono::steady_clock;

/// Only rank 0 prints (the distributed cases run under mpirun; every rank
/// times its local share of the collective, rank 0's wall time is the
/// collective time).
bool g_rank0 = true;

/// Fill a buffer with O(1) deterministic data (no denormals: FFT timing must
/// not depend on the data values).
void fill(double* data, std::size_t n, double seed) {
  for (std::size_t i = 0; i < n; ++i) {
    const double x = static_cast<double>(i) + seed;
    data[i] = std::sin(0.31 * x) + 0.5 * std::cos(0.113 * x * x + 0.7);
  }
}

struct Stats {
  double median;
  double q1;
  double q3;
  double min;
  double max;
};

/**
 * \brief Time `fn` over `samples` samples, warmup discarded.
 *
 * Each sample times `reps` back-to-back calls (calibrated so one sample is
 * ~2 ms, which dwarfs clock noise) and reports the per-call nanoseconds.
 */
Stats measure(const std::function<void()>& fn, int samples) {
  fn();
  fn();
  const auto t0 = Clock::now();
  fn();
  const auto t1 = Clock::now();
  const double oneNs =
      static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  const int reps = std::max(1, std::min(100000, static_cast<int>(2e6 / std::max(oneNs, 1.0))));
  std::vector<double> ts;
  ts.reserve(static_cast<std::size_t>(samples));
  for (int s = 0; s < samples; ++s) {
    const auto a = Clock::now();
    for (int r = 0; r < reps; ++r) fn();
    const auto b = Clock::now();
    ts.push_back(static_cast<double>(
                     std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count()) /
                 reps);
  }
  std::sort(ts.begin(), ts.end());
  const std::size_t n = ts.size();
  return {ts[n / 2], ts[n / 4], ts[(3 * n) / 4], ts.front(), ts.back()};
}

void report(const std::string& testCase, const std::string& detail,
            const Stats& s, int samples) {
  if (!g_rank0) return;
  std::printf("%s,%s,%.1f,%.1f,%.1f,%.1f,%.1f,%d\n", testCase.c_str(),
              detail.c_str(), s.median, s.q1, s.q3, s.min, s.max, samples);
}

/// The grids of the FFTW3-removal plan PR 1 §4.3: square power-of-two,
/// non-square, and non-power-of-two sizes representative of the workloads.
const std::pair<int, int> kGrids[] = {{64, 64},   {128, 128}, {256, 256},
                                      {512, 512}, {256, 192}, {257, 127}};

void benchRealLine(int samples, const std::string& only) {
  for (const auto& [nx, ny] : kGrids) {
    const std::string grid = std::to_string(nx) + "x" + std::to_string(ny);
    for (const RealBasis basis : {RealBasis::CosineII, RealBasis::SineII}) {
      const std::string b = basis == RealBasis::CosineII ? "cos" : "sin";
      // X-pass: n = nx, howmany = ny, istride = 1, idist = nx.
      {
        const std::string tag = "real_line_x_" + b + "_" + grid;
        if (!only.empty() && tag.find(only) == std::string::npos) continue;
        RealLineTransform t(nx, basis, ny, 1, nx);
        std::vector<double> in(static_cast<std::size_t>(t.span())), out(t.span());
        fill(in.data(), in.size(), 1.0);
        report(tag + "_forward", grid, measure([&] { t.forward(in.data(), out.data()); }, samples),
               samples);
        report(tag + "_inverse", grid, measure([&] { t.inverse(in.data(), out.data()); }, samples),
               samples);
      }
      // Y-pass: n = ny, howmany = nx, istride = nx, idist = 1 (non-monotonic
      // strides: idist < istride).
      {
        const std::string tag = "real_line_y_" + b + "_" + grid;
        if (!only.empty() && tag.find(only) == std::string::npos) continue;
        RealLineTransform t(ny, basis, nx, nx, 1);
        std::vector<double> in(static_cast<std::size_t>(t.span())), out(t.span());
        fill(in.data(), in.size(), 2.0);
        report(tag + "_forward", grid, measure([&] { t.forward(in.data(), out.data()); }, samples),
               samples);
        report(tag + "_inverse", grid, measure([&] { t.inverse(in.data(), out.data()); }, samples),
               samples);
      }
    }
    // Cold construction (plan time), X-pass layout, both bases.
    for (const RealBasis basis : {RealBasis::CosineII, RealBasis::SineII}) {
      const std::string tag = "real_line_construct_" +
                              std::string(basis == RealBasis::CosineII ? "cos" : "sin") + "_" +
                              grid;
      if (!only.empty() && tag.find(only) == std::string::npos) continue;
      report(tag, grid,
             measure([&] { RealLineTransform t(nx, basis, ny, 1, nx); }, samples), samples);
    }
  }
}

void benchRealTransform(int samples, const std::string& only) {
  for (const auto& [nx, ny] : {std::pair{256, 256}, {512, 512}}) {
    const std::string tag = "real_transform_apply_inverse_" + std::to_string(nx) + "x" +
                            std::to_string(ny);
    if (!only.empty() && tag.find(only) == std::string::npos) continue;
    RealTransform rt(nx, ny, 1.0 / nx, 1.0 / ny, RealBasis::CosineII, RealBasis::SineII);
    alouette::Field<double> rhs("bench_rhs", nx, ny);
    alouette::Field<double> out("bench_out", nx, ny);
    fill(rhs.hostData(), rhs.size(), 3.0);
    report(tag, std::to_string(nx) + "x" + std::to_string(ny),
           measure([&] { rt.applyInverse(rhs, out, 1.3, 0.7); }, samples), samples);
  }
}

void benchDistributed(int samples, const std::string& only) {
  const std::string tag = "distributed_apply_inverse";
  if (!only.empty() && tag.find(only) == std::string::npos) return;
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const int nx = 512;
  const int ny = 512;
  // The sanctioned opaque MPI boundary: carry the handle value, not its
  // address (same pattern as tests/test_boundary_distributed.cxx).
  void* opaque = reinterpret_cast<void*>(MPI_COMM_WORLD);
  alouette::core::BoundaryGrid g(nx, ny, 1.0, 1.0, opaque);
  alouette::fft::DistributedRealTransform dt(g, RealBasis::CosineII, RealBasis::SineII);
  std::vector<double> rhs(static_cast<std::size_t>(dt.rowLayoutSize()));
  std::vector<double> out(rhs.size());
  fill(rhs.data(), rhs.size(), 4.0);
  const std::string detail = std::to_string(nx) + "x" + std::to_string(ny) + "_np" +
                             std::to_string(size);
  report(tag, detail, measure([&] { dt.applyInverse(rhs.data(), out.data(), 1.3, 0.7); }, samples),
         samples);
}

void benchBatchedR2C(int samples, const std::string& only) {
  const alouette::detail::HostExec exec{};
  for (const int m : {256, 1024, 2048}) {
    for (const int batch : {64, 256}) {
      const std::string tag = "batched_r2c_" + std::to_string(m) + "x" +
                              std::to_string(batch);
      if (!only.empty() && tag.find(only) == std::string::npos) continue;
      const int half = m / 2 + 1;
      alouette::detail::BatchedR2C<alouette::detail::HostExec> t(exec, m, batch);
      std::vector<double> real(static_cast<std::size_t>(m) * batch);
      std::vector<Kokkos::complex<double>> spec(static_cast<std::size_t>(half) * batch);
      fill(real.data(), real.size(), 5.0);
      // NOTE: the host contract permits the backend to overwrite its inputs
      // (FFTW's executor does); repeated calls therefore transform whatever
      // the previous call left, which is timing-equivalent (FFT cost is not
      // data-dependent) and stays O(1) in magnitude.
      report(tag + "_forward", std::to_string(m) + "x" + std::to_string(batch),
             measure([&] { t.forward(real.data(), spec.data()); }, samples), samples);
      report(tag + "_backward", std::to_string(m) + "x" + std::to_string(batch),
             measure([&] { t.backward(spec.data(), real.data()); }, samples), samples);
    }
  }
}

void benchFieldRealTransform(int samples, const std::string& only) {
  const std::string tag = "field_real_apply_inverse";
  if (!only.empty() && tag.find(only) == std::string::npos) return;
  const int nx = 256;
  const int ny = 256;
  alouette::core::BoundaryGrid grid(nx, ny, 1.0, 1.0, alouette::Runtime::mpiComm());
  alouette::detail::FieldRealTransform frt(grid, RealBasis::CosineII, RealBasis::SineII,
                                           alouette::ExecutionKind::Host);
  alouette::Field<double> rhs("bench_fr_rhs", nx, ny);
  alouette::Field<double> out("bench_fr_out", nx, ny);
  fill(rhs.hostData(), rhs.size(), 6.0);
  report(tag, "256x256_np1",
         measure([&] { frt.applyInverse(rhs, out, 1.1, 0.6); }, samples), samples);
}

}  // namespace

/**
 * \brief Run the requested benchmark cases and print CSV on rank 0.
 * \param argc Argument count.
 * \param argv Argument vector: `[samples] [--only <substring>]`.
 * \return 0 always (this is a measurement, not a check).
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int samples = 25;
  std::string only;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--only" && i + 1 < argc) {
      only = argv[++i];
    } else {
      samples = std::max(3, std::atoi(arg.c_str()));
    }
  }
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  g_rank0 = (rank == 0);
  if (g_rank0) {
    std::printf("case,detail,median_ns,q1_ns,q3_ns,min_ns,max_ns,samples\n");
  }
  benchRealLine(samples, only);
  benchRealTransform(samples, only);
  benchDistributed(samples, only);
  benchBatchedR2C(samples, only);
  benchFieldRealTransform(samples, only);
  alouette::Runtime::finalize();
  return 0;
}
