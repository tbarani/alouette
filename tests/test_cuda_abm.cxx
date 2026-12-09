// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_abm.cxx
 * \brief G9: resident CUDA Adams-Bashforth-Moulton history and updates.
 * \author Tommaso Barani
 */
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Checkpoint.h"
#include "alouette/time/AdamsBashforthMoulton.h"

#include "free_energy_registry.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace alouette;
constexpr double kTolerance = 5e-11;

void require(bool ok, std::string_view what) {
  if (!ok) throw std::runtime_error(std::string(what));
}

template <class Fn>
void no_bulk_transfers(Fn action) {
  const auto before = field_transfers();
  action();
  const auto after = field_transfers();
  require(before.host_to_device_bytes == after.host_to_device_bytes &&
              before.device_to_host_bytes == after.device_to_host_bytes,
          "resident CUDA ABM step staged a whole field");
}

void fill(StabilizedSemiImplicit& solver, int nz) {
  const auto [nx, ny, _] = solver.field(0).shape3();
  const auto& grid = solver.grid();
  Field<double> host("abm IC", nx, ny, nz);
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const int gi = grid.ox0 + i;
        const int gj = grid.oy0 + j;
        const int gk = grid.oz0 + k;
        const double x = 2 * std::numbers::pi * gi / grid.Nx;
        const double y = 2 * std::numbers::pi * gj / grid.Ny;
        const double z = 2 * std::numbers::pi * gk / grid.Nz;
        host.host(i, j, k) = 0.31 + 0.08 * std::cos(x) * std::sin(y + z);
      }
  solver.field(0).copy_from(host);
}

double compare_fields(const StabilizedSemiImplicit& host,
                      const StabilizedSemiImplicit& device, std::string_view label) {
  require(host.time() == device.time(), "ABM clocks differ");
  double worst = 0.0;
  for (int f = 0; f < host.n_fields(); ++f) {
    // Host data is direct; the device side uses the scoped staging lease, so
    // this comparison allocates no Field and cannot disturb the allocation gate.
    const auto& a = host.field(f);
    const auto b = device.field(f).read_host();
    require(a.size() == b.values().size(), "ABM field sizes differ");
    for (std::size_t i = 0; i < a.size(); ++i) {
      const double error = std::abs(a.data()[i] - b.values()[i]) /
                           std::max(1.0, std::abs(a.data()[i]));
      require(std::isfinite(error), "nonfinite CUDA ABM trajectory");
      worst = std::max(worst, error);
    }
  }
  require(worst < kTolerance, label);
  return worst;
}

// One ABM configuration, including a mid-run dt/substep change so the history
// reset is exercised on both executors. Host is the numerical reference.
double run_case(FftKind fft, int nz, int predictor, int corrector, int corrector_steps,
                bool change_schedule) {
  const SpectralGrid grid(12, 9, nz, 6.0, 5.0, nz == 1 ? 1.0 : 4.0);
  const auto model = generated::make_model("spinodal_ch");
  AdamsBashforthMoulton host(grid, *model, 0.017, nullptr, fft);
  AdamsBashforthMoulton device(grid, *model, 0.017, nullptr, fft,
                              ExecutionKind::Cuda, CudaTransport::Staged);
  for (auto* solver : {&host, &device}) {
    solver->set_predictor_order(predictor);
    solver->set_corrector_order(corrector);
    solver->set_corrector_steps(corrector_steps);
    solver->set_substeps(2);
  }
  require(device.execution() == ExecutionKind::Cuda &&
              device.field(0).residency() == FieldResidency::Cuda,
          "CUDA ABM was not selected");
  fill(host, nz);
  fill(device, nz);

  double worst = compare_fields(host, device, "initial ABM state");
  const auto allocations = Field<double>::total_allocations();
  require(Field<double>::total_allocations() == allocations, "ABM fixture allocated late");
  for (int step = 0; step < 6; ++step) {
    no_bulk_transfers([&] { host.step(); });
    no_bulk_transfers([&] { device.step(); });
    worst = std::max(worst, compare_fields(host, device, "CUDA ABM trajectory"));
  }
  require(Field<double>::total_allocations() == allocations,
          "warm CUDA ABM steps allocated a Field");
  if (change_schedule) {
    for (auto* solver : {&host, &device}) {
      solver->set_dt(0.011);
      solver->set_substeps(3);
    }
    for (int step = 0; step < 5; ++step) {
      no_bulk_transfers([&] { host.step(); });
      no_bulk_transfers([&] { device.step(); });
      worst = std::max(worst, compare_fields(host, device, "post-change ABM trajectory"));
    }
  }
  return worst;
}

// The omitted history is not in the file: strict restart refuses, the explicit
// permission resets it, and the restored physical state is byte-exact.
void run_checkpoint(FftKind fft) {
  const SpectralGrid grid(10, 8, 6.0, 5.0);
  const auto model = generated::make_model("spinodal_ch");
  AdamsBashforthMoulton device(grid, *model, 0.017, nullptr, fft,
                                ExecutionKind::Cuda);
  device.set_predictor_order(4);
  fill(device, 1);
  for (int step = 0; step < 3; ++step) device.step();
  const std::string path = "g9_abm_checkpoint.h5";
  device.save_checkpoint(path);

  // Phase 3: ABM CUDA checkpoint saves multistep history so strict restart
  // succeeds without allow_history_reset and matches uninterrupted stepping.
  AdamsBashforthMoulton strict(grid, *model, 0.017, nullptr, fft,
                                ExecutionKind::Cuda);
  strict.set_predictor_order(4);
  const auto strict_report =
      strict.load_checkpoint(path, CheckpointRestartOptions{});
  require(!strict_report.history_reset && strict_report.abm_hist_len == 3,
          "ABM CUDA restart did not restore saved multistep history");
  require(strict.time() == device.time(), "ABM restart clock differs");
  const auto [nx, ny, nz] = strict.field(0).shape3();
  Field<double> a("saved", nx, ny, nz), b("restored", nx, ny, nz);
  a.copy_from(device.field(0));
  b.copy_from(strict.field(0));
  require(std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0,
          "ABM CUDA restart changed field bytes");

  // Changing timestep still refuses without allow_history_reset and resets when allowed.
  AdamsBashforthMoulton dt_changed(grid, *model, 0.02, nullptr, fft,
                                    ExecutionKind::Cuda);
  dt_changed.set_predictor_order(4);
  bool refused = false;
  try {
    CheckpointRestartOptions opts;
    opts.allow_timestep_change = true;
    dt_changed.load_checkpoint(path, opts);
  } catch (const std::exception& error) {
    std::cout << "strict dt-change restart refusal: " << error.what() << '\n';
    refused = std::string_view(error.what()).find("allow_history_reset") !=
              std::string_view::npos;
  }
  require(refused, "ABM CUDA dt-change restart did not require history-reset permission");

  CheckpointRestartOptions reset;
  reset.allow_timestep_change = true;
  reset.allow_history_reset = true;
  const auto report = dt_changed.load_checkpoint(path, reset);
  require(report.history_reset && report.timestep_changed,
          "permitted ABM history reset was not reported");
}

}  // namespace

/**
 * \brief Run the serial CUDA ABM gate in 2D and 3D.
 * \param argc Argument count forwarded to Runtime.
 * \param argv First argument selects the dimension.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  const auto mode = argc == 2 ? std::string_view(argv[1]) : "2";
  Runtime::init(argc, argv);
  int status = 0;
  try {
    const int nz = mode == "3" ? 5 : 1;
    double worst = 0.0;
    for (auto fft : {FftKind::R2C, FftKind::C2C}) {
      for (int predictor = 1; predictor <= AdamsBashforthMoulton::kMaxOrder; ++predictor) {
        worst = std::max(worst, run_case(fft, nz, predictor, 2, 0, predictor % 2 == 0));
      }
      worst = std::max(worst, run_case(fft, nz, 5, 3, 2, true));
      if (nz == 1) run_checkpoint(fft);
    }
    std::cout << "PASS CUDA ABM " << mode << "D: AB1-AB5, correctors, dt/substep "
              << "history resets and checkpoint reset policy; worst Host/CUDA scaled "
              << "error=" << worst << '\n';
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    status = 1;
  }
  Runtime::finalize();
  return status;
}
