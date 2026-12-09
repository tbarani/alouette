// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_phase3_abm_checkpoint.cxx
 * \brief Phase 3 tests for ABM multistep history checkpointing (Host and CUDA).
 * \author Tommaso Barani
 */
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Checkpoint.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "free_energy_registry.h"

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_phase3_abm_checkpoint: " + msg);
  }
}

void seed_state(alouette::StabilizedSemiImplicit& solver) {
  const auto [nx, ny, nz] = solver.local_shape();
  const auto& grid = solver.grid();
  alouette::Field<double> host("ic", nx, ny, nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const int gi = grid.ox0 + i;
        const int gj = grid.oy0 + j;
        const int gk = grid.oz0 + k;
        const double x = 2.0 * std::numbers::pi * gi / grid.Nx;
        const double y = 2.0 * std::numbers::pi * gj / grid.Ny;
        const double z = 2.0 * std::numbers::pi * gk / grid.Nz;
        host.host(i, j, k) = 0.28 + 0.09 * std::cos(x) * std::sin(y + z);
      }
    }
  }
  solver.field(0).copy_from(host);
}

double max_rel_diff(const alouette::StabilizedSemiImplicit& a,
                    const alouette::StabilizedSemiImplicit& b) {
  require(a.time() == b.time(), "solver clocks differ");
  require(a.n_fields() == b.n_fields(), "field counts differ");
  double worst = 0.0;
  for (int f = 0; f < a.n_fields(); ++f) {
    alouette::Field<double> ha("ha", a.local_shape()[0], a.local_shape()[1],
                               a.local_shape()[2]);
    alouette::Field<double> hb("hb", b.local_shape()[0], b.local_shape()[1],
                               b.local_shape()[2]);
    ha.copy_from(a.field(f));
    hb.copy_from(b.field(f));
    for (std::size_t i = 0; i < ha.size(); ++i) {
      const double scale = std::max(1.0, std::abs(ha.data()[i]));
      worst = std::max(worst, std::abs(ha.data()[i] - hb.data()[i]) / scale);
    }
  }
  double global_worst = 0.0;
  MPI_Allreduce(&worst, &global_worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global_worst;
}

void run_abm_roundtrip(alouette::FftKind fft, int nz, int pred_order,
                       int corr_order, int corr_steps,
                       alouette::ExecutionKind exec) {
  using namespace alouette;
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const auto model = generated::make_model("spinodal_ch");
  const SpectralGrid grid(12, 10, nz, 6.0, 5.0, nz == 1 ? 1.0 : 3.0);
  constexpr double kDt = 0.015;
  const std::string path = "phase3_abm_" +
                           std::string(exec == ExecutionKind::Cuda ? "cuda_" : "host_") +
                           std::string(fft == FftKind::R2C ? "r2c_" : "c2c_") +
                           std::to_string(nz) + "d_p" +
                           std::to_string(pred_order) + ".h5";

  AdamsBashforthMoulton ref(grid, *model, kDt, Runtime::mpi_comm(), fft, exec);
  ref.set_predictor_order(pred_order);
  ref.set_corrector_order(corr_order);
  ref.set_corrector_steps(corr_steps);
  seed_state(ref);

  for (int s = 0; s < 5; ++s) {
    ref.step();
  }
  // Saving mid-run must NOT mutate live history on ref!
  ref.save_checkpoint(path);

  AdamsBashforthMoulton restarted(grid, *model, kDt, Runtime::mpi_comm(), fft,
                                  exec);
  restarted.set_predictor_order(pred_order);
  restarted.set_corrector_order(corr_order);
  restarted.set_corrector_steps(corr_steps);
  // Strict load without allow_history_reset!
  const CheckpointInfo info =
      restarted.load_checkpoint(path, CheckpointRestartOptions{});
  require(info.abm_hist_len == AdamsBashforthMoulton::kMaxOrder - 1,
          "expected full saved ABM history length");
  require(std::abs(info.abm_last_h - kDt) < 1e-15, "saved abm_last_h mismatch");
  require(!info.history_reset, "history_reset must be false when restored");
  require(info.integration.history == "saved",
          "integration.history must be 'saved'");

  for (int s = 0; s < 5; ++s) {
    ref.step();
    restarted.step();
  }
  const double diff = max_rel_diff(ref, restarted);
  require(diff < 1e-13,
          "ABM strict restart diverged from uninterrupted run: diff=" +
              std::to_string(diff));

  if (rank == 0) {
    std::remove(path.c_str());
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

void run_abm_v4_and_dt_fallback() {
  using namespace alouette;
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const auto model = generated::make_model("spinodal_ch");
  const SpectralGrid grid(12, 10, 1, 6.0, 5.0, 1.0);
  const std::string path = "phase3_abm_v4_fallback.h5";

  AdamsBashforthMoulton src(grid, *model, 0.015, Runtime::mpi_comm(),
                            FftKind::R2C);
  src.set_predictor_order(3);
  seed_state(src);
  for (int s = 0; s < 4; ++s) {
    src.step();
  }
  src.save_checkpoint(path);

  // 1. dt change with allow_timestep_change=true still requires
  // allow_history_reset=true because equal-spacing history is invalid.
  AdamsBashforthMoulton dt_changed(grid, *model, 0.02, Runtime::mpi_comm(),
                                   FftKind::R2C);
  dt_changed.set_predictor_order(3);
  CheckpointRestartOptions opts;
  opts.allow_timestep_change = true;
  bool refused = false;
  try {
    dt_changed.load_checkpoint(path, opts);
  } catch (const std::runtime_error& e) {
    refused = std::string(e.what()).find("allow_history_reset") !=
              std::string::npos;
  }
  require(refused, "dt-changed ABM restart must require allow_history_reset");
  opts.allow_history_reset = true;
  const CheckpointInfo dt_info = dt_changed.load_checkpoint(path, opts);
  require(dt_info.timestep_changed && dt_info.history_reset,
          "dt-changed ABM restart must report history_reset");

  // 2. Simulate a format_version == 4 checkpoint (omitted_reset_required).
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    const hid_t f = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    require(f >= 0, "cannot open v5 fixture for v4 downgrade");
    const hid_t a_ver = H5Aopen(f, "format_version", H5P_DEFAULT);
    const int v4 = 4;
    require(H5Awrite(a_ver, H5T_NATIVE_INT, &v4) >= 0, "write v4");
    H5Aclose(a_ver);
    H5Adelete(f, "integration_history");
    const hid_t stype = H5Tcopy(H5T_C_S1);
    H5Tset_size(stype, H5T_VARIABLE);
    const hid_t space = H5Screate(H5S_SCALAR);
    const hid_t a_hist = H5Acreate2(f, "integration_history", stype, space,
                                    H5P_DEFAULT, H5P_DEFAULT);
    const char* txt = "omitted_reset_required";
    require(H5Awrite(a_hist, stype, &txt) >= 0, "write v4 history attr");
    H5Aclose(a_hist);
    H5Sclose(space);
    H5Tclose(stype);
    H5Fclose(f);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  AdamsBashforthMoulton v4_loader(grid, *model, 0.015, Runtime::mpi_comm(),
                                  FftKind::R2C);
  v4_loader.set_predictor_order(3);
  bool v4_refused = false;
  try {
    v4_loader.load_checkpoint(path);
  } catch (const std::runtime_error& e) {
    v4_refused = std::string(e.what()).find("allow_history_reset") !=
                 std::string::npos;
  }
  require(v4_refused, "format_version == 4 ABM must require allow_history_reset");
  CheckpointRestartOptions reset;
  reset.allow_history_reset = true;
  const CheckpointInfo v4_info = v4_loader.load_checkpoint(path, reset);
  require(v4_info.history_reset && v4_info.abm_hist_len == 0,
          "format_version == 4 ABM must report history_reset");

  if (rank == 0) {
    std::remove(path.c_str());
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

}  // namespace

/**
 * \brief Entry point for Phase 3 ABM history checkpoint tests.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument values forwarded to Runtime::init.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int status = 0;
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  try {
    for (auto fft : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
      run_abm_roundtrip(fft, 1, 4, 2, 0, alouette::ExecutionKind::Host);
      run_abm_roundtrip(fft, 4, 3, 3, 1, alouette::ExecutionKind::Host);
      run_abm_roundtrip(fft, 1, 5, 2, 0, alouette::ExecutionKind::Host);
#ifdef ALOUETTE_HAVE_GPU
      int np = 1;
      MPI_Comm_size(MPI_COMM_WORLD, &np);
      if (np == 1) {
        run_abm_roundtrip(fft, 1, 4, 2, 0, alouette::ExecutionKind::Cuda);
        run_abm_roundtrip(fft, 4, 3, 3, 1, alouette::ExecutionKind::Cuda);
      }
#endif
    }
    run_abm_v4_and_dt_fallback();
    if (rank == 0) {
      std::cout << "PASS phase3_abm_checkpoint (exact ABM history restart & v4 fallback)\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL [rank " << rank << "]: " << e.what() << '\n';
    status = 1;
  }
  alouette::Runtime::finalize();
  return status;
}
