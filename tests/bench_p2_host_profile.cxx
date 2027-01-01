// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file bench_p2_host_profile.cxx
 * \brief P2 Host phase-breakdown, FFT-vs-physics isolation, memory, and HDF5 I/O probe.
 * \author Tommaso Barani
 */

#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_double_well_ch.h"
#include "free_energy_grain_growth.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef ALOUETTE_PROFILE_HDF5
#include <hdf5.h>

// Single-threaded probe. Accumulate local HDF5 call durations, not differences
// between independently reduced maxima. No extra collectives in timed windows.
namespace {
double open_seconds{}, close_seconds{}, data_seconds{};
}
extern "C" {
decltype(H5Fopen) __real_H5Fopen;
decltype(H5Fclose) __real_H5Fclose;
decltype(H5Dwrite) __real_H5Dwrite;
decltype(H5Dread) __real_H5Dread;
hid_t __wrap_H5Fopen(const char* path, unsigned flags, hid_t access) {
  const double start = MPI_Wtime();
  const auto result = __real_H5Fopen(path, flags, access);
  open_seconds += MPI_Wtime() - start;
  return result;
}
herr_t __wrap_H5Fclose(hid_t file) {
  const double start = MPI_Wtime();
  const auto result = __real_H5Fclose(file);
  close_seconds += MPI_Wtime() - start;
  return result;
}
herr_t __wrap_H5Dwrite(hid_t ds, hid_t type, hid_t mem, hid_t file, hid_t xfer,
                       const void* data) {
  const double start = MPI_Wtime();
  const auto result = __real_H5Dwrite(ds, type, mem, file, xfer, data);
  data_seconds += MPI_Wtime() - start;
  return result;
}
herr_t __wrap_H5Dread(hid_t ds, hid_t type, hid_t mem, hid_t file, hid_t xfer,
                      void* data) {
  const double start = MPI_Wtime();
  const auto result = __real_H5Dread(ds, type, mem, file, xfer, data);
  data_seconds += MPI_Wtime() - start;
  return result;
}
}
#endif

namespace {

namespace fs = std::filesystem;
constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Read a kilobyte-valued key from a Linux `/proc` text file.
 * \param path      Proc file path (e.g. `/proc/self/status`, `/proc/meminfo`).
 * \param key_prefix Key prefix including trailing colon (e.g. `"VmHWM:"`).
 * \return Value converted to bytes, or 0 if unavailable.
 */
std::uint64_t readProcBytes(const char* path, const std::string& key_prefix) {
  std::ifstream in(path);
  if (!in) {
    return 0;
  }
  std::string line;
  while (std::getline(in, line)) {
    if (line.compare(0, key_prefix.size(), key_prefix) == 0) {
      std::istringstream iss(line.substr(key_prefix.size()));
      std::uint64_t kb = 0;
      if (iss >> kb) {
        return kb * 1024ULL;
      }
    }
  }
  return 0;
}

/**
 * \brief Return instantaneous node used memory (`MemTotal - MemAvailable`) in bytes.
 * \return Used node bytes, or 0 if unavailable.
 */
std::uint64_t readNodeUsedBytes() {
  const std::uint64_t total = readProcBytes("/proc/meminfo", "MemTotal:");
  const std::uint64_t avail = readProcBytes("/proc/meminfo", "MemAvailable:");
  return (total >= avail) ? (total - avail) : 0;
}

/**
 * \brief Determine filesystem type hosting `target` by longest mount-point match.
 * \param target File path whose filesystem should be reported.
 * \return Filesystem type string (e.g. `ext4`, `xfs`, `tmpfs`) or `"unknown"`.
 */
std::string detectFsType(const fs::path& target) {
  std::string abs_str;
  try {
    abs_str = fs::weakly_canonical(target).string();
  } catch (...) {
    abs_str = target.string();
  }
  std::ifstream in("/proc/mounts");
  if (!in) {
    return "unknown";
  }
  std::string best_mount;
  std::string best_type = "unknown";
  std::string dev;
  std::string mount;
  std::string fstype;
  while (in >> dev >> mount >> fstype) {
    std::string rest;
    std::getline(in, rest);
    if (abs_str.compare(0, mount.size(), mount) == 0 &&
        mount.size() > best_mount.size()) {
      best_mount = mount;
      best_type = fstype;
    }
  }
  return best_type;
}

/**
 * \brief Build the pinned 3-phase FissionGas parameter set matching P2 tests.
 * \return Configured `FissionGasParams`.
 */
alouette::FissionGasParams makeFgParams() {
  alouette::FissionGasParams p;
  p.phases = 3;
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

/**
 * \brief Deterministic global-index initial condition for any P2 profile model.
 * \param solver     Target solver whose local fields are initialized.
 * \param model_name Model key (`ch`, `ac`, or `fg`).
 */
void initProfileIc(alouette::StabilizedSemiImplicit& solver,
                   const std::string& model_name) {
  const auto& g = solver.grid();
  const int nf = solver.nFields();
  const int x0 = solver.localX0();
  const int y0 = solver.localY0();
  const int z0 = solver.localZ0();
  for (int a = 0; a < nf; ++a) {
    auto& f = solver.field(a);
    const int nx = f.extent(0);
    const int ny = f.extent(1);
    const int nz = f.extent(2);
    for (int k = 0; k < nz; ++k) {
      const double z = kTwoPi * (z0 + k) / g.Nz;
      for (int j = 0; j < ny; ++j) {
        const double y = kTwoPi * (y0 + j) / g.Ny;
        for (int i = 0; i < nx; ++i) {
          const double x = kTwoPi * (x0 + i) / g.Nx;
          double v = 0.0;
          if (model_name == "ch") {
            v = 0.05 * std::cos(x) * std::sin(y + z) +
                0.02 * std::sin(2.0 * x - y);
          } else if (model_name == "ac") {
            v = (a == 0 ? 0.8 : 0.1) +
                0.15 * std::cos(x + 0.5 * a) * std::sin(y - 0.3 * a + z);
          } else {
            switch (a) {
              case 0:
                v = 0.30 + 0.10 * std::cos(x) * std::sin(y) + 0.03 * std::cos(z);
                break;
              case 1:
                v = 0.40 + 0.08 * std::cos(y) + 0.04 * std::sin(2.0 * x);
                break;
              case 2:
                v = 0.35 + 0.06 * std::sin(x + y) + 0.03 * std::sin(z);
                break;
              case 3:
                v = 0.20 + 0.05 * std::cos(x) * std::cos(y) * std::cos(z);
                break;
              default:
                v = 0.25 + 0.05 * std::sin(y + z);
                break;
            }
          }
          f.host(i, j, k) = v;
        }
      }
    }
  }
}

/**
 * \brief Reduce slowest-rank wall time across `comm` onto rank 0.
 * \param local_sec Local elapsed seconds.
 * \param comm      MPI communicator.
 * \return Maximum elapsed seconds (valid on rank 0).
 */
double maxSeconds(double local_sec, MPI_Comm comm) {
  double slowest = 0.0;
  MPI_Reduce(&local_sec, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
  return slowest;
}

/**
 * \brief Global sum-of-squares checksum over all evolved fields in `solver`.
 * \param solver Source solver.
 * \param comm   MPI communicator.
 * \return Global checksum across all ranks and fields.
 */
double globalSumSquares(const alouette::StabilizedSemiImplicit& solver,
                        MPI_Comm comm) {
  double local = 0.0;
  for (int a = 0; a < solver.nFields(); ++a) {
    const auto& f = solver.field(a);
    const double* d = f.hostData();
    for (std::size_t i = 0; i < f.size(); ++i) {
      local += d[i] * d[i];
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
  return total;
}

/**
 * \brief Execute phase-breakdown, FFT-vs-physics isolation, and memory profiling.
 * \param model_name Model key (`ch`, `ac`, or `fg`).
 * \param nx         Global x extent.
 * \param ny         Global y extent.
 * \param nz         Global z extent.
 * \param steps      Number of timed warm steps.
 * \param comm       MPI communicator.
 * \return 0 on success, non-zero on failure.
 */
int runProfile(const std::string& model_name, int nx, int ny, int nz, int steps,
               MPI_Comm comm) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.

  std::unique_ptr<alouette::Model> owned_model;
  double dt = 0.01;
  if (model_name == "ch") {
    owned_model = std::make_unique<alouette::generated::FreeEnergy_double_well_ch>();
    dt = 0.05;
  } else if (model_name == "ac") {
    owned_model = std::make_unique<alouette::generated::FreeEnergy_grain_growth>();
    dt = 0.01;
  } else if (model_name == "fg") {
    owned_model = std::make_unique<alouette::FissionGas>(makeFgParams());
    dt = 0.01;
  } else {
    throw std::invalid_argument("unknown profile model: " + model_name);
  }

  const std::uint64_t node_before = (rank == 0) ? readNodeUsedBytes() : 0;
  const alouette::SpectralGrid grid(nx, ny, nz, 128.0, 128.0,
                                    nz == 1 ? 1.0 : 128.0);

  MPI_Barrier(comm);
  double t0 = MPI_Wtime();
  auto solver = std::make_unique<alouette::StabilizedSemiImplicit>(
      grid, *owned_model, dt, opaque, alouette::FftKind::R2C,
      alouette::ExecutionKind::Host);
  const double t_init_plan = maxSeconds(MPI_Wtime() - t0, comm);

  MPI_Barrier(comm);
  t0 = MPI_Wtime();
  initProfileIc(*solver, model_name);
  const double t_ic = maxSeconds(MPI_Wtime() - t0, comm);

  const double f_init = (model_name == "ac") ? solver->lyapunov() : 0.0;

  MPI_Barrier(comm);
  t0 = MPI_Wtime();
  for (int w = 0; w < 2; ++w) {
    solver->step();
  }
  const double t_warmup = maxSeconds(MPI_Wtime() - t0, comm);

  MPI_Barrier(comm);
  t0 = MPI_Wtime();
  for (int s = 0; s < steps; ++s) {
    solver->step();
  }
  const double t_steps = maxSeconds(MPI_Wtime() - t0, comm);

  MPI_Barrier(comm);
  t0 = MPI_Wtime();
  const double f_end = solver->lyapunov();
  const double t_diag = maxSeconds(MPI_Wtime() - t0, comm);

  if (!std::isfinite(f_end)) {
    throw std::runtime_error("non-finite final lyapunov in profile mode");
  }
  if (model_name == "ac" && !(std::isfinite(f_init) && f_end < f_init)) {
    throw std::runtime_error("AC energy did not decrease in profile mode");
  }

  const alouette::SolverWorkload wl = solver->workloadReport();
  const std::size_t exact_ffts = wl.exactTransformsPerStep();

  // Isolate FFT + MPI all-to-all cost on the exact same R2C grid and comm.
  auto fft = alouette::makeHeffteBackend(alouette::FftKind::R2C, nx, ny, nz,
                                         opaque);
  const auto [lnx, lny, lnz] = solver->localShape();
  const auto [snx, sny, snz] = solver->spectralShape();
  alouette::Field<double> rbuf("rbuf", lnx, lny, lnz);
  alouette::Field<std::complex<double>> cbuf("cbuf", snx, sny, snz);
  rbuf.copyFrom(solver->field(0));
  // One warmup round-trip.
  fft->forward(rbuf.data(), cbuf.data());
  fft->inverse(cbuf.data(), rbuf.data());

  MPI_Barrier(comm);
  t0 = MPI_Wtime();
  for (int s = 0; s < steps; ++s) {
    fft->forward(rbuf.data(), cbuf.data());
    fft->inverse(cbuf.data(), rbuf.data());
  }
  const double t_fft_pair = maxSeconds(MPI_Wtime() - t0, comm);
  const double t_fft_equiv = t_fft_pair * (static_cast<double>(exact_ffts) / 2.0);

  // Isolate pointwise explicitRhs cost on the local slab (no MPI).
  alouette::ConstFields u_view;
  std::vector<alouette::Field<double>> n_bufs;
  alouette::Fields n_view;
  const int nf = solver->nFields();
  u_view.reserve(static_cast<std::size_t>(nf));
  n_bufs.reserve(static_cast<std::size_t>(nf));
  n_view.reserve(static_cast<std::size_t>(nf));
  for (int a = 0; a < nf; ++a) {
    u_view.emplace_back(std::cref(solver->field(a)));
    n_bufs.emplace_back("nbuf_" + std::to_string(a), lnx, lny, lnz);
  }
  for (int a = 0; a < nf; ++a) {
    n_view.emplace_back(std::ref(n_bufs[static_cast<std::size_t>(a)]));
  }
  std::vector<alouette::Field<double>> grad_bufs;
  std::vector<alouette::Field<double>> lap_bufs;
  alouette::FieldDerivatives derivs;
  const bool need_grad = owned_model->needsGradients();
  if (need_grad) {
    const int dim = (nz == 1) ? 2 : 3;
    grad_bufs.reserve(static_cast<std::size_t>(nf * dim));
    lap_bufs.reserve(static_cast<std::size_t>(nf));
    derivs.dim = dim;
    for (int a = 0; a < nf; ++a) {
      for (int d = 0; d < dim; ++d) {
        grad_bufs.emplace_back("gb_" + std::to_string(a) + "_" + std::to_string(d),
                               lnx, lny, lnz);
      }
      lap_bufs.emplace_back("lb_" + std::to_string(a), lnx, lny, lnz);
    }
    for (auto& g : grad_bufs) {
      derivs.grad.emplace_back(std::cref(g));
    }
    for (auto& l : lap_bufs) {
      derivs.lap.emplace_back(std::cref(l));
    }
  }
  // Warmup physics evaluation.
  if (need_grad) {
    owned_model->explicitRhs(u_view, derivs, n_view);
  } else {
    owned_model->explicitRhs(u_view, n_view);
  }
  MPI_Barrier(comm);
  t0 = MPI_Wtime();
  for (int s = 0; s < steps; ++s) {
    if (need_grad) {
      owned_model->explicitRhs(u_view, derivs, n_view);
    } else {
      owned_model->explicitRhs(u_view, n_view);
    }
  }
  const double t_phys = maxSeconds(MPI_Wtime() - t0, comm);

  const std::uint64_t vmhwm = readProcBytes("/proc/self/status", "VmHWM:");
  std::vector<unsigned long long> all_hwm(rank == 0 ? size : 0, 0);
  const unsigned long long my_hwm = static_cast<unsigned long long>(vmhwm);
  MPI_Gather(&my_hwm, 1, MPI_UNSIGNED_LONG_LONG, all_hwm.data(), 1,
             MPI_UNSIGNED_LONG_LONG, 0, comm);
  const std::uint64_t node_after = (rank == 0) ? readNodeUsedBytes() : 0;

  if (rank == 0) {
    std::sort(all_hwm.begin(), all_hwm.end());
    const unsigned long long hwm_min = all_hwm.front();
    const unsigned long long hwm_med = all_hwm[all_hwm.size() / 2];
    const unsigned long long hwm_max = all_hwm.back();
    unsigned long long hwm_sum = 0;
    for (const auto v : all_hwm) {
      hwm_sum += v;
    }
    const long long node_delta =
        static_cast<long long>(node_after) - static_cast<long long>(node_before);
    std::printf(
        "PROFILE model=%s np=%d grid=%dx%dx%d steps=%d ffts_per_step=%zu "
        "t_init_plan=%.9f t_ic=%.9f t_warmup=%.9f t_steps=%.9f "
        "t_per_step=%.9f t_diag=%.9f t_fft_equiv=%.9f t_physics=%.9f "
        "lyapunov=%.12g\n",
        model_name.c_str(), size, nx, ny, nz, steps, exact_ffts, t_init_plan,
        t_ic, t_warmup, t_steps, t_steps / steps, t_diag, t_fft_equiv, t_phys,
        f_end);
    std::printf(
        "MEMORY model=%s np=%d grid=%dx%dx%d state_payload=%zu state_real=%zu "
        "state_spectral=%zu shared_spectral=%zu deriv=%zu flux=%zu history=%zu "
        "solver_total=%zu rss_min=%llu rss_med=%llu rss_max=%llu rss_sum=%llu "
        "node_before=%llu node_after=%llu node_delta=%lld\n",
        model_name.c_str(), size, nx, ny, nz, wl.state_payload_bytes,
        wl.state_real_bytes, wl.state_spectral_bytes, wl.shared_spectral_bytes,
        wl.derivative_bytes, wl.flux_bytes, wl.scheme_history_bytes,
        wl.totalBytes(), hwm_min, hwm_med, hwm_max, hwm_sum,
        static_cast<unsigned long long>(node_before),
        static_cast<unsigned long long>(node_after), node_delta);
  }
  return 0;
}

/**
 * \brief Write a 4-field `grain_growth` checkpoint and record write+close bandwidth.
 * \param path Destination HDF5 path.
 * \param nx   Global x extent.
 * \param ny   Global y extent.
 * \param nz   Global z extent.
 * \param comm MPI communicator.
 * \return 0 on success.
 */
int runIoWrite(const std::string& path, int nx, int ny, int nz, MPI_Comm comm) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_grain_growth model;
  const alouette::SpectralGrid grid(nx, ny, nz, 128.0, 128.0,
                                    nz == 1 ? 1.0 : 128.0);
  alouette::StabilizedSemiImplicit solver(grid, model, 0.01, opaque,
                                          alouette::FftKind::R2C,
                                          alouette::ExecutionKind::Host);
  initProfileIc(solver, "ac");
  for (int s = 0; s < 2; ++s) {
    solver.step();
  }
  const double energy = solver.lyapunov();
  const double sumsq = globalSumSquares(solver, comm);
  const double t_ckpt = solver.time();
  const std::uint64_t payload = static_cast<std::uint64_t>(nx) * ny * nz *
                                solver.nFields() * sizeof(double);

  MPI_Barrier(comm);
  const double t0 = MPI_Wtime();
  solver.saveCheckpoint(path);
  const double elapsed = maxSeconds(MPI_Wtime() - t0, comm);
#ifdef ALOUETTE_PROFILE_HDF5
  const double write_time = maxSeconds(data_seconds, comm);
  const double close_time = maxSeconds(close_seconds, comm);
  if (rank == 0) {
    std::printf("H5_WRITE data=%.12g close=%.12g\n", write_time, close_time);
  }
#endif

  if (rank == 0) {
    const std::uint64_t file_bytes = fs::file_size(path);
    const std::string fstype = detectFsType(path);
    const double bw_mib_s =
        (elapsed > 0.0)
            ? (static_cast<double>(payload) / (1024.0 * 1024.0)) / elapsed
            : 0.0;
    std::ofstream meta(path + ".meta");
    meta << std::setprecision(17) << t_ckpt << " " << energy << " " << sumsq
         << " " << payload << " " << file_bytes << " " << size << "\n";
    if (!meta) {
      throw std::runtime_error("failed to write meta sidecar: " + path + ".meta");
    }
    std::printf(
        "IO_WRITE np=%d grid=%dx%dx%d fields=%d payload=%llu file_bytes=%llu "
        "fstype=%s seconds=%.9f bw_mib_s=%.3f\n",
        size, nx, ny, nz, solver.nFields(),
        static_cast<unsigned long long>(payload),
        static_cast<unsigned long long>(file_bytes), fstype.c_str(), elapsed,
        bw_mib_s);
  }
  return 0;
}

/**
 * \brief Read back a 4-field checkpoint on any legal rank count and verify contents.
 * \param path Source HDF5 path (expects `<path>.meta` sidecar).
 * \param nx   Global x extent.
 * \param ny   Global y extent.
 * \param nz   Global z extent.
 * \param comm MPI communicator.
 * \return 0 on success.
 */
int runIoRead(const std::string& path, int nx, int ny, int nz, MPI_Comm comm) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_grain_growth model;
  const alouette::SpectralGrid grid(nx, ny, nz, 128.0, 128.0,
                                    nz == 1 ? 1.0 : 128.0);
  alouette::StabilizedSemiImplicit solver(grid, model, 0.01, opaque,
                                          alouette::FftKind::R2C,
                                          alouette::ExecutionKind::Host);

  MPI_Barrier(comm);
  const double t0 = MPI_Wtime();
  solver.loadCheckpoint(path);
  const double elapsed = maxSeconds(MPI_Wtime() - t0, comm);
#ifdef ALOUETTE_PROFILE_HDF5
  const double open_time = maxSeconds(open_seconds, comm);
  const double read_time = maxSeconds(data_seconds, comm);
  if (rank == 0) {
    std::printf("H5_READ open=%.12g data=%.12g\n", open_time, read_time);
  }
#endif

  // Regenerate the same global initial condition on the reader layout.
  // A scalar checksum alone misses permutations of fields and grid points.
  alouette::StabilizedSemiImplicit reference(grid, model, 0.01, opaque,
                                            alouette::FftKind::R2C,
                                            alouette::ExecutionKind::Host);
  initProfileIc(reference, "ac");
  reference.step();
  reference.step();
  double local_error = 0.0;
  for (int a = 0; a < solver.nFields(); ++a) {
    const auto& actual = solver.field(a);
    const auto& expected = reference.field(a);
    for (std::size_t i = 0; i < actual.size(); ++i) {
      const double delta = std::abs(actual.hostData()[i] - expected.hostData()[i]);
      local_error = std::max(local_error, std::isfinite(delta) ? delta : 1.0);
    }
  }
  double field_error = 0.0;
  MPI_Allreduce(&local_error, &field_error, 1, MPI_DOUBLE, MPI_MAX, comm);
  if (field_error > 1e-12) {
    throw std::runtime_error("checkpoint field differs from reader evolution");
  }

  const double energy = solver.lyapunov();
  const double sumsq = globalSumSquares(solver, comm);
  const double t_ckpt = solver.time();

  if (rank == 0) {
    std::ifstream meta(path + ".meta");
    double ref_t = 0.0;
    double ref_e = 0.0;
    double ref_s = 0.0;
    unsigned long long payload = 0;
    unsigned long long file_bytes = 0;
    int writer_np = 0;
    if (!(meta >> ref_t >> ref_e >> ref_s >> payload >> file_bytes >>
          writer_np)) {
      throw std::runtime_error("failed to read meta sidecar: " + path + ".meta");
    }
    const double rel_e =
        std::abs(energy - ref_e) / std::max(1.0, std::abs(ref_e));
    const double rel_s =
        std::abs(sumsq - ref_s) / std::max(1.0, std::abs(ref_s));
    if (!std::isfinite(t_ckpt) || !std::isfinite(rel_e) || !std::isfinite(rel_s) ||
        std::abs(t_ckpt - ref_t) > 1e-15 || rel_e > 1e-12 || rel_s > 1e-12) {
      throw std::runtime_error("checkpoint readback mismatch");
    }
    const double bw_mib_s =
        (elapsed > 0.0)
            ? (static_cast<double>(payload) / (1024.0 * 1024.0)) / elapsed
            : 0.0;
    std::printf(
        "IO_READ writer_np=%d reader_np=%d grid=%dx%dx%d payload=%llu "
        "file_bytes=%llu seconds=%.9f bw_mib_s=%.3f rel_e=%.3e rel_s=%.3e "
        "verified=1 field_linf=%.12g\n",
        writer_np, size, nx, ny, nz, payload, file_bytes, elapsed, bw_mib_s,
        rel_e, rel_s, field_error);
  }
  return 0;
}

}  // namespace

/**
 * \brief Entry point for `bench_p2_host_profile`.
 * \param argc Argument count.
 * \param argv Mode (`profile`, `io-write`, `io-read`) and parameters.
 * \return 0 on success, non-zero on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  int rc = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  try {
    if (argc >= 2 && std::string(argv[1]) == "profile" && argc == 7) {
      rc = runProfile(argv[2], std::stoi(argv[3]), std::stoi(argv[4]),
                      std::stoi(argv[5]), std::stoi(argv[6]), MPI_COMM_WORLD);
    } else if (argc >= 2 && std::string(argv[1]) == "io-write" && argc == 6) {
      rc = runIoWrite(argv[2], std::stoi(argv[3]), std::stoi(argv[4]),
                      std::stoi(argv[5]), MPI_COMM_WORLD);
    } else if (argc >= 2 && std::string(argv[1]) == "io-read" && argc == 6) {
      rc = runIoRead(argv[2], std::stoi(argv[3]), std::stoi(argv[4]),
                     std::stoi(argv[5]), MPI_COMM_WORLD);
    } else {
      throw std::invalid_argument(
          "usage: bench_p2_host_profile profile <ch|ac|fg> <nx> <ny> <nz> <steps> | "
          "io-write|io-read <path> <nx> <ny> <nz>");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
