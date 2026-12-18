// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_anderson.cxx
 * \brief Check device-resident Anderson mixing against a global analytic oracle.
 * \author Tommaso Barani
 */
#include "alouette/core/Anderson.h"
#include "alouette/core/Runtime.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace {
using namespace alouette;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void run(int rank, int ranks) {
  constexpr int n = 6, depth = 3;
  constexpr auto cuda = FieldResidency::Cuda;
  auto* comm = Runtime::mpi_comm();
  core::Anderson aa(n, 1, 1, 1, depth, comm, cuda);
  Field<double> x("iterate", n, 1, 1, cuda);
  Field<double> g("image", n, 1, 1, cuda);
  Field<double> f("residual", n, 1, 1, cuda);
  Field<double> host("wrong residency", n, 1, 1);
  Field<double> seed("residual seed", n, 1, 1);
  const std::vector<Field<double>*> xs{&x}, gs{&g}, fs{&f};
  const auto allocations = Field<double>::total_allocations();
  std::array<double, n> norm2{};
  double max_error = 0.0;
  for (int t = 0; t < n; ++t) {
    const double scale = std::pow(0.25, t);
    const auto amplitude = [=](int r) { return scale * (t % 2 ? 1.0 : r + 1.0); };
    // Make the inputs device-current before counting transfers in the step.
    std::fill_n(seed.data(), n, 0.0);
    seed.data()[t] = rank + 1.0;
    g.copy_from(seed);
    seed.data()[t] = amplitude(rank);
    f.copy_from(seed);
    const auto before = field_transfers();
    const double actual = aa.step(xs, gs, fs);
    const auto after = field_transfers();
    require(before.host_to_device_calls == after.host_to_device_calls &&
            before.device_to_host_calls == after.device_to_host_calls, "step staged a full field");
    for (int r = 0; r < ranks; ++r) norm2[t] += std::pow(amplitude(r), 2);
    require(std::abs(actual / norm2[t] - 1.0) < 1e-13, "wrong global residual norm");
    const int start = std::max(0, t + 1 - depth);
    require(aa.history_size() == t + 1 - start, "wrong live history");
    double sum = 0.0;
    for (int i = start; i <= t; ++i) sum += 1.0 / norm2[i];
    auto output = x.read_host();
    for (int i = 0; i < n; ++i) {
      const double want = i < start || i > t ? 0.0 : (rank + 1.0) / (sum * norm2[i]);
      require(std::isfinite(output.values()[i]), "nonfinite mixture");
      max_error = std::max(max_error, std::abs(output.values()[i] - want));
    }
  }
  require(max_error < 2e-13, "wrong constrained LS mixture or circular history order");
  require(Field<double>::total_allocations() == allocations, "step allocated a Field");

  // Only the last rank supplies the wrong operand. Every rank must refuse
  // before changing the circular history or entering the Gram reduction.
  bool refused = false;
  try {
    aa.step(rank == ranks - 1 ? std::vector<Field<double>*>{&host} : xs, gs, fs);
  } catch (const std::invalid_argument& e) {
    refused = std::string_view(e.what()).find("wrong residency") != std::string_view::npos;
  }
  require(refused && aa.history_size() == depth, "rank-local operand refusal was not transactional");
  aa.step(xs, gs, fs);  // Same residual: stagnation must use the newest image.
  require(aa.history_size() == 1, "stagnation did not discard old history");
  require(x.read_host().values()[n - 1] == rank + 1.0, "stagnation did not use the newest image");
  aa.reset();
  require(aa.history_size() == 0, "reset kept live history");
  double global_error = 0.0;
  MPI_Allreduce(&max_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) std::printf("CUDA AA, np=%d: maximum analytic mix error %.3g\n", ranks, global_error);
}
}  // namespace

/// \brief Run the Anderson CUDA oracle, including rank-local refusal.
/// \param argc Runtime argument count.
/// \param argv Runtime argument vector.
/// \return Zero when the checks pass.
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    alouette::Runtime::configure_cuda(alouette::Runtime::mpi_comm(), true);
    alouette::Runtime::init(argc, argv);
    run(rank, ranks);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "rank %d: %s\n", rank, error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
}
