// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file bench_p4_phase_field.cxx
 * \brief P4 paired Host/Device P11 benchmark comparing assembled AC/CH systems
 *        against generated `spinodal_ch` and 1 vs 10 compatible reactions.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/physics/ComposedModel.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "../src/time/DeviceStep.h"
#include "free_energy_registry.h"

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using namespace alouette;
constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr int kTrials = 5;
constexpr double kInitialC = 0.1;
constexpr double kFrozenT = 0.8;
constexpr double kReactionRate = 0.1;
constexpr double kStabilizer = 2.0;
constexpr int kDrivenTransforms = 7;

/// Kokkos Tools marker for isolating a warmed trial in an external trace.
class TraceRegion {
 public:
  /// \param label Region name.
  explicit TraceRegion(const std::string& label) { Kokkos::Profiling::pushRegion(label); }
  ~TraceRegion() { Kokkos::Profiling::popRegion(); }
  TraceRegion(const TraceRegion&) = delete;
  TraceRegion& operator=(const TraceRegion&) = delete;
};

/**
 * \brief Return elapsed milliseconds since `t0`.
 * \param t0 Start timestamp.
 * \return Elapsed time in milliseconds.
 */
double elapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/**
 * \brief Seed a smooth deterministic field into `solver`.
 * \param solver Solver instance.
 * \param slot   Field slot index.
 * \param base   Constant mean offset.
 * \param amp    Oscillation amplitude.
 */
void seedField(StabilizedSemiImplicit& solver, int slot, double base, double amp) {
  const auto& g = solver.grid();
  auto& f = solver.field(slot);
  Field<double> initial("benchmark_seed", f.extent(0), f.extent(1), f.extent(2));
  for (int k = 0; k < f.extent(2); ++k) {
    const double z = kTwoPi * (solver.localZ0() + k) / g.Nz;
    for (int j = 0; j < f.extent(1); ++j) {
      const double y = kTwoPi * (solver.localY0() + j) / g.Ny;
      for (int i = 0; i < f.extent(0); ++i) {
        const double x = kTwoPi * (solver.localX0() + i) / g.Nx;
        initial.host(i, j, k) =
            base + amp * (std::sin(2.0 * x - y + z) + 0.5 * std::cos(3.0 * y - z));
      }
    }
  }
  f.copyFrom(initial);
}

/**
 * \brief Reduce a measurement outside its timed region.
 * \param value Rank-local measurement.
 * \param op MPI reduction operation.
 * \return Global value.
 */
double globalDouble(double value, MPI_Op op = MPI_MAX) {
  double result = 0.0;
  MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, op, MPI_COMM_WORLD);
  return result;
}

/**
 * \brief Take the maximum per-rank counter value.
 * \param value Rank-local counter.
 * \return Maximum counter.
 */
unsigned long long maxCount(std::size_t value) {
  unsigned long long local = value, result = 0;
  MPI_Allreduce(&local, &result, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  return result;
}

/**
 * \brief Reject inconsistent results collectively.
 * \param ok Rank-local condition.
 * \param message Error text.
 */
void requireAll(bool ok, const char* message) {
  if (maxCount(!ok)) {
    throw std::runtime_error(message);
  }
}

/**
 * \brief Fence and align ranks before taking a timestamp.
 * \return Start timestamp.
 */
Clock::time_point beginTiming() {
  Kokkos::fence("p4 benchmark begin");
  MPI_Barrier(MPI_COMM_WORLD);
  return Clock::now();
}

/**
 * \brief Fence then record the slowest rank's elapsed time.
 * \param start Start timestamp.
 * \return Elapsed milliseconds.
 */
double endTiming(Clock::time_point start) {
  Kokkos::fence("p4 benchmark end");
  return globalDouble(elapsedMs(start));
}

/**
 * \brief Subtract explicit field transfer snapshots.
 * \param before Starting counters.
 * \param after Ending counters.
 * \return Transfer deltas.
 */
FieldTransfers transferDelta(const FieldTransfers& before, const FieldTransfers& after) {
  return {after.host_to_device_calls - before.host_to_device_calls,
          after.host_to_device_bytes - before.host_to_device_bytes,
          after.device_to_host_calls - before.device_to_host_calls,
          after.device_to_host_bytes - before.device_to_host_bytes,
          after.device_to_device_calls - before.device_to_device_calls,
          after.device_to_device_bytes - before.device_to_device_bytes};
}

/**
 * \brief Validate explicit Field counters with a known round trip.
 * \param exec Selected execution target.
 * \param rank Local MPI rank.
 */
void validateTransfers(ExecutionKind exec, int rank) {
  if (exec == ExecutionKind::Host) {
    if (rank == 0) {
      std::puts("known H2D/D2H transfer check: unavailable on Host");
    }
    return;
  }
  constexpr int extent = 16;
  Field<double> source("probe_source", extent, extent), sink("probe_sink", extent, extent);
  Field<double> device("probe_device", extent, extent, 1, FieldResidency::Device);
  Field<double> relay("probe_relay", extent, extent, 1, FieldResidency::Device);
  source.host(0, 0) = 2.5;
  const auto start = beginTiming();
  const auto before = fieldTransfers();
  device.copyFrom(source);
  relay.copyFrom(device);
  sink.copyFrom(relay);
  const auto elapsed = endTiming(start);
  const auto delta = transferDelta(before, fieldTransfers());
  const auto bytes = source.size() * sizeof(double);
  requireAll(delta.host_to_device_calls == 1 && delta.host_to_device_bytes == bytes &&
                 delta.device_to_host_calls == 1 && delta.device_to_host_bytes == bytes &&
                 delta.device_to_device_calls == 1 && delta.device_to_device_bytes == bytes &&
                 sink.host(0, 0) == 2.5,
             "known Field transfer round trip did not match counters");
  if (rank == 0) {
    std::printf("known transfer: h2d=%zu/%zuB d2d=%zu/%zuB d2h=%zu/%zuB roundtrip=%.4fms\n",
                delta.host_to_device_calls, delta.host_to_device_bytes,
                delta.device_to_device_calls, delta.device_to_device_bytes,
                delta.device_to_host_calls, delta.device_to_host_bytes, elapsed);
  }
}

/// One benchmark configuration; paired solvers share every setting.
struct Case {
  int nx, ny, nz;
  FftKind kind;
  double dt;
  int warm, steps;
  bool driven = false;
  bool thermal = false;
};

/**
 * \brief Read a KiB memory metric from a proc status stream.
 * \param in Status stream.
 * \param key Field prefix including colon (e.g. `"VmHWM:"`).
 * \return Value in KiB, or no value if unavailable.
 */
std::optional<unsigned long long> procStatusKb(std::istream& in, std::string_view key) {
  std::string line;
  while (std::getline(in, line)) {
    if (line.starts_with(key)) {
      std::istringstream values(line.substr(key.size()));
      std::string number, unit, extra;
      if (!(values >> number >> unit) || unit != "kB" || values >> extra) {
        return std::nullopt;
      }
      unsigned long long value = 0;
      const auto end = number.data() + number.size();
      const auto [ptr, ec] = std::from_chars(number.data(), end, value);
      if (ec == std::errc{} && ptr == end) {
        return value;
      }
      return std::nullopt;
    }
  }
  return std::nullopt;
}

/**
 * \brief Format independent proc status metrics for the snapshot.
 * \param rss_in Stream positioned at the start of proc status for RSS.
 * \param hwm_in Stream positioned at the start of proc status for HWM.
 * \return Formatted metrics, including unavailable markers.
 */
std::string formatMemMetrics(std::istream& rss_in, std::istream& hwm_in) {
  const auto format = [](std::optional<unsigned long long> value) -> std::string {
    return value ? std::to_string(*value) + "KiB" : "unavailable";
  };
  return "VmRSS=" + format(procStatusKb(rss_in, "VmRSS:")) +
         " VmHWM=" + format(procStatusKb(hwm_in, "VmHWM:"));
}

/// Check the exact snapshot text without depending on live proc status or device state.
void checkMemSnapshot() {
  const auto check = [](const char* status, bool unreadable, std::string_view expected) {
    std::istringstream rss(status), hwm(status);
    if (unreadable) {
      rss.setstate(std::ios::badbit);
      hwm.setstate(std::ios::badbit);
    }
    const auto actual = formatMemMetrics(rss, hwm);
    if (actual != expected) {
      throw std::runtime_error("memory snapshot self-check: expected " + std::string(expected) +
                               ", got " + actual);
    }
    std::puts(actual.c_str());
  };
  check("VmRSS:\t0 kB\nVmHWM:\t42 kB\n", false, "VmRSS=0KiB VmHWM=42KiB");
  check("VmHWM:\t0 kB\n", false, "VmRSS=unavailable VmHWM=0KiB");
  check("VmRSS:\t0 kB\n", false, "VmRSS=0KiB VmHWM=unavailable");
  check("VmRSS:\t0x kB\nVmHWM:\t42 kB\n", false, "VmRSS=unavailable VmHWM=42KiB");
  check("VmRSS:\t42 kB\nVmHWM:\t-1 kB\n", false, "VmRSS=42KiB VmHWM=unavailable");
  check("VmRSS:\t0 kB\nVmHWM:\t42 kB\n", true, "VmRSS=unavailable VmHWM=unavailable");
  std::puts("memory snapshot self-check passed");
}

/**
 * \brief Print a memory snapshot for the restart audit.
 * \param tag Phase label.
 * \param rank Local MPI rank.
 */
void printMemSnapshot(const char* tag, int rank) {
  if (rank != 0) {
    return;
  }
  const auto st = fieldStorageBytes();
  std::ifstream rss("/proc/self/status"), hwm("/proc/self/status");
  const auto metrics = formatMemMetrics(rss, hwm);
  std::printf("  [mem %-14s] field_host=%zuB field_dev=%zuB field_stage=%zuB %s\n",
              tag, st.host, st.device, st.staging, metrics.c_str());
}

/// Per-instance timing and memory observations.
struct Sample {
  std::unique_ptr<StabilizedSemiImplicit> solver;
  int evolved_slot = 0, frozen_slot = -1;
  double ctor_ms{}, first_ms{};
  std::size_t estimated_bytes{}, estimated_fft_workspace{}, expected_transforms{};
  unsigned long long live_host_bytes{}, live_device_bytes{}, live_staging_bytes{};
  std::array<double, kTrials> trials{};
};

/**
 * \brief Seed the same initial conditions before every warmed trial.
 * \param sample Solver and observations.
 * \param config Case settings.
 */
void resetSample(Sample& sample, const Case& config) {
  auto& solver = *sample.solver;
  solver.setTime(0.0);
  if (config.driven) {
    seedField(solver, sample.evolved_slot, kInitialC, 0.2);
    seedField(solver, sample.frozen_slot, kFrozenT, 0.0);
  } else if (config.thermal) {
    seedField(solver, 0, 0.5, 0.1);
    seedField(solver, 1, 1.3, 0.08);
  } else {
    for (int a = 0; a < solver.nFields(); ++a) {
      seedField(solver, a, kInitialC, 0.2);
    }
  }
}

/**
 * \brief Measure construction and the first step, excluding initialization copies.
 * \param model Model to run.
 * \param config Case settings.
 * \param exec Selected execution target.
 * \return Benchmark instance.
 */
Sample makeSample(const Model& model, const Case& config, ExecutionKind exec) {
  const int nx = config.nx, ny = config.ny, nz = config.nz;
  const SpectralGrid grid = nz > 1 ? SpectralGrid(nx, ny, nz, 16.0, 16.0, 16.0)
                                   : SpectralGrid(nx, ny, 16.0, 16.0);
  Sample sample;
  if (config.driven) {
    const auto& assembled = dynamic_cast<const SpectralModel&>(model);
    sample.evolved_slot = assembled.fieldSlot("c");
    sample.frozen_slot = assembled.fieldSlot("T");
  }
  const auto storage_before = fieldStorageBytes();
  const auto start = beginTiming();
  sample.solver = std::make_unique<StabilizedSemiImplicit>(
      grid, model, config.dt, Runtime::mpiComm(), config.kind, exec);
  sample.ctor_ms = endTiming(start);
  const auto storage_after = fieldStorageBytes();
  sample.live_host_bytes = maxCount(storage_after.host - storage_before.host);
  sample.live_device_bytes = maxCount(storage_after.device - storage_before.device);
  sample.live_staging_bytes = maxCount(storage_after.staging - storage_before.staging);
  const auto wl = sample.solver->workloadReport();
  sample.estimated_bytes = maxCount(wl.totalBytes());
  sample.estimated_fft_workspace = maxCount(wl.cuda_fft_workspace_bytes);
  sample.expected_transforms = wl.exactTransformsPerStep();
  requireAll(!config.driven || sample.expected_transforms == kDrivenTransforms,
             "driven workload prediction must be seven FFTs per step");
  resetSample(sample, config);
  const auto first = beginTiming();
  sample.solver->step();
  sample.first_ms = endTiming(first);
  return sample;
}

/**
 * \brief Time one output-free trial and verify FFT and Field counter deltas.
 * \param sample Solver and observations.
 * \param config Case settings.
 * \param trial Trial index.
 * \param ranks MPI rank count.
 * \param rank Local MPI rank.
 * \param label Sample label.
 * \param trace_prefix Target, case and shape for the trace.
 */
void runTrial(Sample& sample, const Case& config, int trial, int ranks, int rank,
              const char* label, const std::string& trace_prefix) {
  auto& solver = *sample.solver;
  resetSample(sample, config);
  for (int s = 0; s < config.warm; ++s) {
    solver.step();
  }
  Kokkos::fence("p4 warmup complete");
  const auto before_fft = detail::executedTransformCounts(solver);
  const auto before_storage = fieldStorageBytes();
  const auto before_copy = fieldTransfers();
  {
    const TraceRegion trace(trace_prefix + "/" + label + "/" + std::to_string(trial + 1));
    const auto start = beginTiming();
    for (int s = 0; s < config.steps; ++s) {
      solver.step();
    }
    sample.trials[trial] = endTiming(start) / config.steps;
  }
  const auto copies = transferDelta(before_copy, fieldTransfers());
  const auto after_storage = fieldStorageBytes();
  const auto after_fft = detail::executedTransformCounts(solver);
  const auto forwards = after_fft.forwards - before_fft.forwards;
  const auto inverses = after_fft.inverses - before_fft.inverses;
  const auto fwd = maxCount(forwards), inv = maxCount(inverses);
  const auto h2d_calls = maxCount(copies.host_to_device_calls);
  const auto h2d_bytes = maxCount(copies.host_to_device_bytes);
  const auto d2h_calls = maxCount(copies.device_to_host_calls);
  const auto d2h_bytes = maxCount(copies.device_to_host_bytes);
  const auto d2d_calls = maxCount(copies.device_to_device_calls);
  const auto d2d_bytes = maxCount(copies.device_to_device_bytes);
  const auto live_changed = maxCount(before_storage.host != after_storage.host ||
                                    before_storage.device != after_storage.device ||
                                    before_storage.staging != after_storage.staging);
  if (rank == 0) {
    std::printf("  %s trial=%d %.4fms/step fft_fwd/inv=%llu/%llu predicted_total=%zu "
                "field_h2d=%llu/%lluB field_d2h=%llu/%lluB field_d2d=%llu/%lluB "
                "field_live_changed=%s (max/rank)\n",
                label, trial + 1, sample.trials[trial], fwd, inv,
                sample.expected_transforms * config.steps, h2d_calls, h2d_bytes,
                d2h_calls, d2h_bytes, d2d_calls, d2d_bytes, live_changed ? "yes" : "no");
  }
  requireAll(forwards + inverses == sample.expected_transforms * config.steps,
             "executed FFT count differs from workload prediction");
  requireAll(ranks != 1 || (!h2d_calls && !h2d_bytes && !d2h_calls && !d2h_bytes && !live_changed),
             "single-rank warmed step changed bulk Field residency or live bytes");
}

/**
 * \brief Check paired fields, frozen input, and discrete driven zero-mode production.
 * \param baseline Baseline sample.
 * \param candidate Candidate sample.
 * \param config Case settings.
 * \param rank Local MPI rank.
 */
void verifyPair(Sample& baseline, Sample& candidate, const Case& config, int rank) {
  const auto start = beginTiming();
  const auto before = fieldTransfers();
  double max_error = 0.0;
  double local_sums[2]{};
  const int check_fields = config.driven ? 2 : (config.thermal ? baseline.solver->nFields() : 1);
  for (int a = 0; a < check_fields; ++a) {
    const int slot_l = config.driven ? (a == 0 ? baseline.evolved_slot : baseline.frozen_slot) : a;
    const int slot_r =
        config.driven ? (a == 0 ? candidate.evolved_slot : candidate.frozen_slot) : a;
    const auto& lhs = baseline.solver->field(slot_l);
    const auto& rhs = candidate.solver->field(slot_r);
    Field<double> left("verify_left", lhs.extent(0), lhs.extent(1), lhs.extent(2));
    Field<double> right("verify_right", rhs.extent(0), rhs.extent(1), rhs.extent(2));
    left.copyFrom(lhs);
    right.copyFrom(rhs);
    for (std::size_t i = 0; i < left.size(); ++i) {
      const auto l = left.data()[i], r = right.data()[i];
      if (!std::isfinite(l) || !std::isfinite(r)) {
        max_error = std::numeric_limits<double>::infinity();
      } else {
        max_error = std::max(max_error, std::abs(l - r));
        if (a == 0) {
          local_sums[0] += l;
          local_sums[1] += r;
        } else if (config.driven) {
          max_error = std::max({max_error, std::abs(l - kFrozenT), std::abs(r - kFrozenT)});
        }
      }
    }
  }
  const auto field_error = globalDouble(max_error);
  const auto cells = static_cast<double>(config.nx) * config.ny * config.nz;
  const auto mean_l = globalDouble(local_sums[0], MPI_SUM) / cells;
  const auto mean_r = globalDouble(local_sums[1], MPI_SUM) / cells;
  // At k=0 CH vanishes; SSI adds dt*production/(1+dt*S) to the current mean.
  const double alpha = config.dt * kReactionRate / (1.0 + config.dt * kStabilizer);
  const double expected = config.driven
                              ? kFrozenT + (kInitialC - kFrozenT) *
                                               std::pow(1.0 - alpha, config.warm + config.steps)
                              : (config.thermal ? mean_l : kInitialC);
  const auto elapsed = endTiming(start);
  const auto readback_bytes = maxCount(transferDelta(before, fieldTransfers()).device_to_host_bytes);
  if (rank == 0) {
    std::printf("  verification/readback=%.4fms max_field_error=%.3g "
                "mean_baseline=%.15g mean_candidate=%.15g expected=%.15g "
                "field_d2h=%lluB (max/rank)\n",
                elapsed, field_error, mean_l, mean_r, expected, readback_bytes);
  }
  const double tol = config.thermal ? 1e-12 : 1e-10;
  requireAll(field_error < tol && (config.thermal || (std::abs(mean_l - expected) < tol &&
                                                      std::abs(mean_r - expected) < tol)),
             "paired field or mean verification failed");
}

/**
 * \brief Print a sample's timing distribution and storage observations.
 * \param label Display name.
 * \param sample Measured sample.
 * \param rank Local MPI rank.
 * \return Median milliseconds per step.
 */
double summarize(const char* label, Sample& sample, int rank) {
  auto& times = sample.trials;
  std::sort(times.begin(), times.end());
  const auto start = beginTiming();
  const double energy = sample.solver->lyapunov();
  const double diagnostic_ms = endTiming(start);
  requireAll(std::isfinite(energy), "nonfinite benchmark energy");
  if (rank == 0) {
    const auto workspace = sample.estimated_fft_workspace
                               ? std::to_string(sample.estimated_fft_workspace) + "B"
                               : std::string("unavailable");
    std::printf("  %-10s ctor=%.4fms first=%.4fms step_ms=%.4f [%.4f,%.4f] "
                "energy_ms=%.4f solver_est=%zuB cuda_fft_workspace_report=%s "
                "constructed_field_payload_host/device/staging=%llu/%llu/%lluB (max/rank)\n",
                label, sample.ctor_ms, sample.first_ms, times[kTrials / 2], times.front(),
                times.back(), diagnostic_ms, sample.estimated_bytes, workspace.c_str(),
                sample.live_host_bytes, sample.live_device_bytes, sample.live_staging_bytes);
  }
  return times[kTrials / 2];
}

/**
 * \brief Run paired alternating trials or a standalone AC sample.
 * \param label Case label.
 * \param model Baseline or standalone model.
 * \param paired Candidate model, null for standalone cases.
 * \param config Case settings.
 * \param exec Selected execution target.
 * \param ranks MPI rank count.
 * \param rank Local MPI rank.
 */
void runCase(const char* label, const Model& model, const Model* paired, const Case& config,
             ExecutionKind exec, int ranks, int rank) {
  const char* kind = config.kind == FftKind::R2C ? "r2c" : "c2c";
  const std::string trace = std::string("p4/warmed/") +
                            (exec == ExecutionKind::Host ? "host/" : "device/") + label + "/" +
                            std::to_string(config.nx) + "x" + std::to_string(config.ny) + "x" +
                            std::to_string(config.nz) + "/" + kind;
  if (rank == 0) {
    std::printf("%s %dx%dx%d %s dt=%.3g warm=%d steps=%d trials=%d\n", label, config.nx,
                config.ny, config.nz, kind, config.dt, config.warm, config.steps, kTrials);
  }
  auto baseline = makeSample(model, config, exec);
  Sample candidate;
  if (paired) {
    candidate = makeSample(*paired, config, exec);
  }
  std::array<double, kTrials> ratios{};
  for (int tr = 0; tr < kTrials; ++tr) {
    if (paired && tr % 2 == 1) {
      runTrial(candidate, config, tr, ranks, rank, "candidate", trace);
      runTrial(baseline, config, tr, ranks, rank, "baseline", trace);
    } else {
      runTrial(baseline, config, tr, ranks, rank, "baseline", trace);
      if (paired) {
        runTrial(candidate, config, tr, ranks, rank, "candidate", trace);
      }
    }
    if (paired) {
      ratios[tr] = candidate.trials[tr] / baseline.trials[tr];
      verifyPair(baseline, candidate, config, rank);
    }
  }
  const auto base_ms = summarize("baseline", baseline, rank);
  if (paired) {
    const auto candidate_ms = summarize("candidate", candidate, rank);
    if (rank == 0) {
      std::sort(ratios.begin(), ratios.end());
      std::printf("  same-target candidate/baseline ratio_of_medians=%.3f "
                  "paired_ratio=%.3f [%.3f,%.3f]\n",
                  candidate_ms / base_ms, ratios[kTrials / 2], ratios.front(), ratios.back());
    }
  }
}

/**
 * \brief Compute mean of a solver field via explicit Host copy.
 * \param solver Solver instance.
 * \param slot   Field index.
 * \param nx     Global x extent.
 * \param ny     Global y extent.
 * \param nz     Global z extent.
 * \return Global mean.
 */
double fieldMean(const StabilizedSemiImplicit& solver, int slot, int nx, int ny, int nz) {
  const auto& f = solver.field(slot);
  Field<double> host("mean_read", f.extent(0), f.extent(1), f.extent(2));
  host.copyFrom(f);
  double sum = 0.0;
  for (std::size_t i = 0; i < host.size(); ++i) {
    sum += host.data()[i];
  }
  return globalDouble(sum, MPI_SUM) / (static_cast<double>(nx) * ny * nz);
}

/**
 * \brief Build the legacy `ComposedModel` matching `ThermalPhaseField`.
 * \param tp Thermal phase-field parameters.
 * \return Constructed finalized `ComposedModel`.
 */
std::unique_ptr<ComposedModel> makeComposedThermal(const ThermalPhaseFieldParams& tp) {
  auto comp = std::make_unique<ComposedModel>("composed_tpf_bench");
  comp->addField("phi", false, tp.stabilization, tp.kappa);
  comp->addField("H", true, 0.0, 0.0);
  comp->addTerm(std::make_unique<AllenCahnTerm>(
      "phi", tp.L_phi, tp.kappa, tp.W, DoubleWellKind::ZeroOne));
  comp->addTerm(std::make_unique<LatentHeatSourceTerm>(
      "phi", "H", tp.cp, tp.latent, tp.melting, tp.L_phi, InterpKind::Cubic));
  comp->addTerm(std::make_unique<FluxTransportTerm>(
      "H", "phi", tp.alpha_alpha, tp.alpha_beta, InterpKind::Cubic, tp.cp, tp.latent));
  comp->finalize();
  return comp;
}

/**
 * \brief Benchmark two simultaneous driven-CH cells in the same process.
 * \param model Assembled driven-CH model.
 * \param exec  Execution target.
 * \param ranks MPI rank count.
 * \param rank  Local MPI rank.
 */
void runMultiCell(const SpectralModel& model, ExecutionKind exec, int ranks, int rank) {
  constexpr int nx = 64, ny = 64, warm = 2, steps = 20;
  constexpr double dt = 0.02;
  constexpr double c_a = 0.1, t_a = 0.8;
  constexpr double c_b = -0.2, t_b = 0.4;
  const int c_slot = model.fieldSlot("c");
  const int t_slot = model.fieldSlot("T");
  const SpectralGrid grid(nx, ny, 16.0, 16.0);
  const std::string target = exec == ExecutionKind::Host ? "host" : "device";
  if (rank == 0) {
    std::printf("multi_cell_2x_driven_ch %dx%dx1 r2c dt=%.3g warm=%d steps=%d trials=%d\n",
                nx, ny, dt, warm, steps, kTrials);
  }
  const auto storage_before = fieldStorageBytes();
  StabilizedSemiImplicit cell_a(grid, model, dt, Runtime::mpiComm(), FftKind::R2C, exec);
  StabilizedSemiImplicit cell_b(grid, model, dt, Runtime::mpiComm(), FftKind::R2C, exec);
  const auto storage_after = fieldStorageBytes();
  const auto wl_a = cell_a.workloadReport();
  const auto wl_b = cell_b.workloadReport();
  requireAll(wl_a.exactTransformsPerStep() == kDrivenTransforms &&
                 wl_b.exactTransformsPerStep() == kDrivenTransforms,
             "multi-cell expected 7 FFTs/step per cell");

  std::array<double, kTrials> times_a{}, times_b{};
  const double alpha = dt * kReactionRate / (1.0 + dt * kStabilizer);
  const double exp_a = t_a + (c_a - t_a) * std::pow(1.0 - alpha, warm + steps);
  const double exp_b = t_b + (c_b - t_b) * std::pow(1.0 - alpha, warm + steps);
  const auto init_cell = [&](StabilizedSemiImplicit& s, double c0, double t0) {
    s.setTime(0.0);
    seedField(s, c_slot, c0, 0.2);
    seedField(s, t_slot, t0, 0.0);
  };
  const auto step_cell = [&](StabilizedSemiImplicit& s, int trial, const char* tag) {
    const auto before_fft = detail::executedTransformCounts(s);
    const auto before_copy = fieldTransfers();
    double ms = 0.0;
    {
      const TraceRegion trace(std::string("p4/warmed/") + target + "/multi_cell/" + tag + "/" +
                              std::to_string(trial + 1));
      const auto t0 = beginTiming();
      for (int i = 0; i < steps; ++i) {
        s.step();
      }
      ms = endTiming(t0) / steps;
    }
    const auto after_fft = detail::executedTransformCounts(s);
    const auto copies = transferDelta(before_copy, fieldTransfers());
    const auto fwd = after_fft.forwards - before_fft.forwards;
    const auto inv = after_fft.inverses - before_fft.inverses;
    requireAll(fwd + inv == kDrivenTransforms * steps, "multi-cell FFT count mismatch");
    requireAll(ranks != 1 || (!copies.host_to_device_calls && !copies.device_to_host_calls),
               "multi-cell warmed step performed H2D/D2H transfer");
    return ms;
  };
  for (int tr = 0; tr < kTrials; ++tr) {
    init_cell(cell_a, c_a, t_a);
    init_cell(cell_b, c_b, t_b);
    for (int w = 0; w < warm; ++w) {
      cell_a.step();
      cell_b.step();
    }
    if (tr % 2 == 0) {
      times_a[tr] = step_cell(cell_a, tr, "a");
      times_b[tr] = step_cell(cell_b, tr, "b");
    } else {
      times_b[tr] = step_cell(cell_b, tr, "b");
      times_a[tr] = step_cell(cell_a, tr, "a");
    }
    const double mean_a = fieldMean(cell_a, c_slot, nx, ny, 1);
    const double mean_b = fieldMean(cell_b, c_slot, nx, ny, 1);
    requireAll(std::abs(mean_a - exp_a) < 1e-10 && std::abs(mean_b - exp_b) < 1e-10,
               "multi-cell mean mismatch");
  }
  std::sort(times_a.begin(), times_a.end());
  std::sort(times_b.begin(), times_b.end());
  if (rank == 0) {
    std::printf("  cell_a step_ms=%.4f [%.4f,%.4f] exp_mean=%.12g\n",
                times_a[kTrials / 2], times_a.front(), times_a.back(), exp_a);
    std::printf("  cell_b step_ms=%.4f [%.4f,%.4f] exp_mean=%.12g\n",
                times_b[kTrials / 2], times_b.front(), times_b.back(), exp_b);
    std::printf("  combined_payload_delta host=%zuB dev=%zuB stage=%zuB "
                "solver_est_sum=%zuB xforms_per_cell=%zu\n",
                storage_after.host - storage_before.host,
                storage_after.device - storage_before.device,
                storage_after.staging - storage_before.staging,
                wl_a.totalBytes() + wl_b.totalBytes(), wl_a.exactTransformsPerStep());
  }
}

/**
 * \brief Benchmark repeated outer coupling updates on a single driven-CH cell.
 * \param model Assembled driven-CH model.
 * \param exec  Execution target.
 * \param rank  Local MPI rank.
 */
void runRepeatedCoupling(const SpectralModel& model, ExecutionKind exec, int rank) {
  constexpr int nx = 64, ny = 64, outer_iters = 10;
  constexpr double dt = 0.02;
  const int c_slot = model.fieldSlot("c");
  const int t_slot = model.fieldSlot("T");
  const SpectralGrid grid(nx, ny, 16.0, 16.0);
  const std::string target = exec == ExecutionKind::Host ? "host" : "device";
  StabilizedSemiImplicit solver(grid, model, dt, Runtime::mpiComm(), FftKind::R2C, exec);
  const int lnx = solver.field(c_slot).extent(0);
  const int lny = solver.field(c_slot).extent(1);
  const int lnz = solver.field(c_slot).extent(2);
  Field<double> host_t("coupling_T", lnx, lny, lnz);
  Field<double> host_c("coupling_c", lnx, lny, lnz);
  const double alpha = dt * kReactionRate / (1.0 + dt * kStabilizer);
  const double cells = static_cast<double>(nx) * ny;

  for (const int microsteps : {1, 5, 20}) {
    if (rank == 0) {
      std::printf("repeated_coupling_driven_ch %dx%dx1 r2c outer=%d microsteps=%d trials=%d\n",
                  nx, ny, outer_iters, microsteps, kTrials);
    }
    std::array<double, kTrials> step_ms{}, stage_ms{}, total_ms{};
    unsigned long long last_h2d_calls = 0, last_h2d_bytes = 0;
    unsigned long long last_d2h_calls = 0, last_d2h_bytes = 0;
    for (int tr = 0; tr < kTrials; ++tr) {
      solver.setTime(0.0);
      seedField(solver, c_slot, kInitialC, 0.2);
      seedField(solver, t_slot, kFrozenT, 0.0);
      // Warm up one outer exchange before timing.
      solver.step();
      solver.setTime(0.0);
      seedField(solver, c_slot, kInitialC, 0.2);
      double expected_mean = kInitialC;
      double acc_step = 0.0, acc_stage = 0.0;
      const auto before_tx = fieldTransfers();
      const auto t_total0 = beginTiming();
      {
        const TraceRegion trace(std::string("p4/warmed/") + target + "/coupling_M" +
                                std::to_string(microsteps) + "/" + std::to_string(tr + 1));
        for (int k = 0; k < outer_iters; ++k) {
          const double t_val = kFrozenT - 0.03 * k;
          for (std::size_t idx = 0; idx < host_t.size(); ++idx) {
            host_t.data()[idx] = t_val;
          }
          const auto ts0 = Clock::now();
          solver.field(t_slot).copyFrom(host_t);
          Kokkos::fence("coupling stage H2D");
          const auto ts1 = Clock::now();
          for (int m = 0; m < microsteps; ++m) {
            solver.step();
          }
          Kokkos::fence("coupling microsteps");
          const auto ts2 = Clock::now();
          host_c.copyFrom(solver.field(c_slot));
          Kokkos::fence("coupling readback D2H");
          const auto ts3 = Clock::now();
          acc_stage += std::chrono::duration<double, std::milli>(ts1 - ts0).count() +
                       std::chrono::duration<double, std::milli>(ts3 - ts2).count();
          acc_step += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
          expected_mean = t_val + (expected_mean - t_val) * std::pow(1.0 - alpha, microsteps);
        }
      }
      total_ms[tr] = endTiming(t_total0);
      step_ms[tr] = globalDouble(acc_step);
      stage_ms[tr] = globalDouble(acc_stage);
      const auto delta = transferDelta(before_tx, fieldTransfers());
      last_h2d_calls = maxCount(delta.host_to_device_calls);
      last_h2d_bytes = maxCount(delta.host_to_device_bytes);
      last_d2h_calls = maxCount(delta.device_to_host_calls);
      last_d2h_bytes = maxCount(delta.device_to_host_bytes);
      double sum = 0.0;
      for (std::size_t idx = 0; idx < host_c.size(); ++idx) {
        sum += host_c.data()[idx];
      }
      const double got_mean = globalDouble(sum, MPI_SUM) / cells;
      requireAll(std::abs(got_mean - expected_mean) < 1e-10,
                 "repeated coupling final mean mismatch");
    }
    std::sort(step_ms.begin(), step_ms.end());
    std::sort(stage_ms.begin(), stage_ms.end());
    std::sort(total_ms.begin(), total_ms.end());
    if (rank == 0) {
      std::printf("  per_outer: microsteps=%.4fms [%.4f,%.4f] stage=%.4fms [%.4f,%.4f] "
                  "total=%.4fms [%.4f,%.4f] h2d=%llu/%lluB d2h=%llu/%lluB (per trial)\n",
                  step_ms[kTrials / 2] / outer_iters, step_ms.front() / outer_iters,
                  step_ms.back() / outer_iters, stage_ms[kTrials / 2] / outer_iters,
                  stage_ms.front() / outer_iters, stage_ms.back() / outer_iters,
                  total_ms[kTrials / 2] / outer_iters, total_ms.front() / outer_iters,
                  total_ms.back() / outer_iters, last_h2d_calls, last_h2d_bytes,
                  last_d2h_calls, last_d2h_bytes);
    }
  }
}

/**
 * \brief Run peak restart-memory and plan/history audit for one solver configuration.
 * \param model  Assembled driven-CH model.
 * \param nx     Global x extent.
 * \param ny     Global y extent.
 * \param nz     Global z extent.
 * \param exec   Primary execution target.
 * \param abm    Use `AdamsBashforthMoulton` (pred=2, corr=2, steps=2) when true.
 * \param rank   Local MPI rank.
 */
void runRestartAuditCase(const SpectralModel& model, int nx, int ny, int nz,
                         ExecutionKind exec, bool abm, int rank) {
  const char* scheme = abm ? "abm22c2" : "ssi";
  const char* tgt = exec == ExecutionKind::Host ? "host" : "device";
  const std::string tag = std::string(tgt) + "/" + scheme + "/" + std::to_string(nx) + "x" +
                          std::to_string(ny) + "x" + std::to_string(nz);
  const std::string prefix = "p4r/audit/" + tag;
  const std::string path = "/tmp/p4r_audit_" + std::string(tgt) + "_" + scheme + "_" +
                           std::to_string(nx) + "x" + std::to_string(ny) + "x" +
                           std::to_string(nz) + ".h5";
  const SpectralGrid grid = nz > 1 ? SpectralGrid(nx, ny, nz, 16.0, 16.0, 16.0)
                                   : SpectralGrid(nx, ny, 16.0, 16.0);
  const int c_slot = model.fieldSlot("c");
  const int t_slot = model.fieldSlot("T");
  constexpr double dt = 0.02;
  const auto make = [&](ExecutionKind target) -> std::unique_ptr<StabilizedSemiImplicit> {
    if (!abm) {
      return std::make_unique<StabilizedSemiImplicit>(grid, model, dt, Runtime::mpiComm(),
                                                      FftKind::R2C, target);
    }
    auto s = std::make_unique<AdamsBashforthMoulton>(grid, model, dt, Runtime::mpiComm(),
                                                     FftKind::R2C, target);
    s->setPredictorOrder(2);
    s->setCorrectorOrder(2);
    s->setCorrectorSteps(2);
    return s;
  };
  if (rank == 0) {
    std::printf("restart_audit %s\n", tag.c_str());
  }
  printMemSnapshot("pre_ctor", rank);
  std::unique_ptr<StabilizedSemiImplicit> solver;
  {
    const TraceRegion trace(prefix + "/ctor");
    solver = make(exec);
  }
  printMemSnapshot("post_ctor", rank);
  const auto wl = solver->workloadReport();
  if (rank == 0) {
    std::printf("  workload: real=%zuB spec=%zuB shared=%zuB deriv=%zuB flux=%zuB hist=%zuB "
                "total=%zuB cuda_fft_ws=%zuB payload=%zuB restart_host_est=%zuB "
                "restart_cand_est=%zuB xforms_exact=%zu\n",
                wl.state_real_bytes, wl.state_spectral_bytes, wl.shared_spectral_bytes,
                wl.derivative_bytes, wl.flux_bytes, wl.scheme_history_bytes, wl.totalBytes(),
                wl.cuda_fft_workspace_bytes, wl.state_payload_bytes,
                wl.cuda_restart_host_staging_bytes, wl.cuda_restart_candidate_bytes,
                wl.exactTransformsPerStep());
  }
  seedField(*solver, c_slot, kInitialC, 0.2);
  seedField(*solver, t_slot, kFrozenT, 0.0);
  {
    const TraceRegion trace(prefix + "/steps");
    for (int s = 0; s < 3; ++s) {
      solver->step();
    }
  }
  printMemSnapshot("post_3steps", rank);
  const auto meta = solver->integrationMetadata();
  if (rank == 0) {
    std::printf("  integration: scheme=%s history=%s\n", meta.scheme.c_str(), meta.history.c_str());
  }
  {
    const TraceRegion trace(prefix + "/save");
    solver->saveCheckpoint(path);
  }
  printMemSnapshot("post_save", rank);

  // Same-target restore into a fresh peer instance (both live simultaneously).
  std::unique_ptr<StabilizedSemiImplicit> peer;
  {
    const TraceRegion trace(prefix + "/peer_ctor");
    peer = make(exec);
  }
  printMemSnapshot("post_peer_ctor", rank);
  {
    const TraceRegion trace(prefix + "/load_same");
    peer->loadCheckpoint(path);
  }
  printMemSnapshot("post_load_same", rank);
  solver->step();
  peer->step();
  double max_err = 0.0;
  for (int a = 0; a < 2; ++a) {
    const auto& lhs = solver->field(a);
    const auto& rhs = peer->field(a);
    Field<double> hl("audit_l", lhs.extent(0), lhs.extent(1), lhs.extent(2));
    Field<double> hr("audit_r", rhs.extent(0), rhs.extent(1), rhs.extent(2));
    hl.copyFrom(lhs);
    hr.copyFrom(rhs);
    for (std::size_t i = 0; i < hl.size(); ++i) {
      max_err = std::max(max_err, std::abs(hl.data()[i] - hr.data()[i]));
    }
  }
  const double err = globalDouble(max_err);
  if (rank == 0) {
    std::printf("  continuation_after_same_load max_err=%.3e\n", err);
  }
  requireAll(err < 1e-12, "restart audit same-target continuation mismatch");
  peer.reset();

#ifdef ALOUETTE_HAVE_GPU
  const ExecutionKind other =
      exec == ExecutionKind::Device ? ExecutionKind::Host : ExecutionKind::Device;
  const char* other_tag = other == ExecutionKind::Device ? "load_x_dev" : "load_x_host";
  std::unique_ptr<StabilizedSemiImplicit> cross;
  {
    const TraceRegion trace(prefix + "/cross_ctor");
    cross = make(other);
  }
  printMemSnapshot("post_x_ctor", rank);
  {
    const TraceRegion trace(prefix + "/" + other_tag);
    cross->loadCheckpoint(path);
  }
  printMemSnapshot("post_x_load", rank);
  cross->step();
  double x_err = 0.0;
  for (int a = 0; a < 2; ++a) {
    const auto& lhs = solver->field(a);
    const auto& rhs = cross->field(a);
    Field<double> hl("audit_xl", lhs.extent(0), lhs.extent(1), lhs.extent(2));
    Field<double> hr("audit_xr", rhs.extent(0), rhs.extent(1), rhs.extent(2));
    hl.copyFrom(lhs);
    hr.copyFrom(rhs);
    for (std::size_t i = 0; i < hl.size(); ++i) {
      x_err = std::max(x_err, std::abs(hl.data()[i] - hr.data()[i]));
    }
  }
  const double g_xerr = globalDouble(x_err);
  if (rank == 0) {
    std::printf("  continuation_after_cross_load(%s) max_err=%.3e\n", other_tag, g_xerr);
  }
  requireAll(g_xerr < 1e-10, "restart audit cross-target continuation mismatch");
  cross.reset();
#endif
  if (rank == 0) {
    std::remove(path.c_str());
  }
}

}  // namespace

/**
 * \brief Entry point for `bench_p4_phase_field`.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success.
 */
int main(int argc, char** argv) {
  int status = 0;
  bool owns_mpi = false;
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--self-check-memory") {
      checkMemSnapshot();
      return 0;
    }
    const std::string mode = argc > 1 ? argv[1] : "--host";
    const std::string scope = argc > 2 ? argv[2] : "";
    if (argc > 3 || (mode != "--host" && mode != "--device" && mode != "--both") ||
        (!scope.empty() && scope != "--sweep" && scope != "--restart-audit" &&
         scope != "--all")) {
      throw std::invalid_argument(
          "usage: bench_p4_phase_field [--host|--device|--both] "
          "[--sweep|--restart-audit|--all] or bench_p4_phase_field --self-check-memory");
    }
    const bool do_sweep = scope == "--sweep" || scope == "--all";
    const bool do_audit = scope == "--restart-audit" || scope == "--all";
    const bool do_default = scope.empty();
    if (mode != "--host") {
      MPI_Init(&argc, &argv);
      owns_mpi = true;
      requireAll(deviceExecutionCompiled() && Runtime::deviceCount() > 0,
                 "Device benchmark requested but GPU support or visible hardware is unavailable");
      Runtime::configureDevice(Runtime::mpiComm(), true);
    }
    Runtime::init(argc, argv);
    int rank = 0, ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    auto gen_ch = alouette::generated::makeModel("spinodal_ch");
    alouette::EquationSystem ch_sys("spinodal_ch_asm");
    ch_sys.addField("phi", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "phi", 1.0))
        .addEquation(alouette::cahnHilliard("phi", 1.0, 0.125, "f"));
    auto asm_ch = alouette::assembleSpectral(ch_sys);

    alouette::EquationSystem dr1_sys("driven_ch_1");
    dr1_sys.addField("c", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addInput("T", alouette::FieldLayout::Nonconserved)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", 1.0, 0.125, "f")
                         .add(alouette::reaction("0.1 * (T - c)")));
    auto dr1 = alouette::assembleSpectral(dr1_sys);

    alouette::Equation eq10 = alouette::cahnHilliard("c", 1.0, 0.125, "f");
    for (int i = 0; i < 10; ++i) {
      eq10.add(alouette::reaction("0.01 * (T - c)"));
    }
    alouette::EquationSystem dr10_sys("driven_ch_10");
    dr10_sys.addField("c", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addInput("T", alouette::FieldLayout::Nonconserved)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(std::move(eq10));
    auto dr10 = alouette::assembleSpectral(dr10_sys);

    alouette::EquationSystem ac_sys("ac_dw");
    ac_sys.addField("phi", alouette::FieldLayout::Nonconserved, 1.0, 0.1)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", 1.0))
        .addEquation(alouette::allenCahn("phi", 1.0, 0.1, "dw"));
    auto ac = alouette::assembleSpectral(ac_sys);

    alouette::EquationSystem bar_sys("ac_barrier_2f");
    bar_sys.addField("eta0", alouette::FieldLayout::Nonconserved, 1.0, 0.1)
        .addField("eta1", alouette::FieldLayout::Nonconserved, 1.0, 0.1)
        .addBulkEnergy(
            alouette::multiPhaseBarrier("B", {"eta0", "eta1"}, 1.0, 1.5))
        .addEquation(alouette::allenCahn("eta0", 1.0, 0.1, "B"))
        .addEquation(alouette::allenCahn("eta1", 1.0, 0.1, "B"));
    auto bar = alouette::assembleSpectral(bar_sys);

    const alouette::ThermalPhaseFieldParams tp{2.0, 0.5, 0.4, 1.2, 1.5,
                                               1.8, 0.03, 1.3, 0.2};
    alouette::ThermalPhaseField tpf(tp);
    auto comp_tpf = makeComposedThermal(tp);

    for (const auto exec : {ExecutionKind::Host, ExecutionKind::Device}) {
      const bool device = exec == ExecutionKind::Device;
      if ((device && mode == "--host") || (!device && mode == "--device")) {
        continue;
      }
      const auto concurrency = Kokkos::DefaultHostExecutionSpace().concurrency();
      const auto min_threads = globalDouble(concurrency, MPI_MIN);
      const auto max_threads = globalDouble(concurrency);
      if (rank == 0) {
        const char* omp = std::getenv("OMP_NUM_THREADS");
        std::printf("=== P4 P11 target=%s ranks=%d execution_space=%s "
                    "OMP_NUM_THREADS(rank0)=%s host_concurrency=[%.0f,%.0f] scope=%s ===\n",
                    device ? "Device" : "Host", ranks,
                    device ? Kokkos::DefaultExecutionSpace::name()
                           : Kokkos::DefaultHostExecutionSpace::name(),
                    omp ? omp : "unset", min_threads, max_threads,
                    scope.empty() ? "default" : scope.c_str());
        std::puts("timings use slowest rank; Field counters exclude backend and MPI traffic");
        if (device && ranks > 1) {
          std::puts("Device MPI uses staged FFT transport and permits shared GPUs; "
                    "single-rank residency gate does not apply");
        }
        std::puts("kernel launches, allocation events, peak memory, and backend traffic: "
                  "unavailable in-process; collect a separate profiler trace");
      }
      validateTransfers(exec, rank);
      const auto run = [&](const char* label, const Model& model, const Model* paired,
                           const Case& config) {
        runCase(label, model, paired, config, exec, ranks, rank);
      };
      if (do_default) {
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {64, 64, 1, FftKind::R2C, 0.05, 2, 20});
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {64, 64, 1, FftKind::C2C, 0.05, 2, 20});
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {512, 512, 1, FftKind::R2C, 0.05, 2, 3});
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {64, 64, 64, FftKind::R2C, 0.05, 2, 3});
        run("driven_ch_1_vs_10", *dr1, dr10.get(), {64, 64, 1, FftKind::R2C, 0.02, 2, 20, true});
        run("driven_ch_1_vs_10", *dr1, dr10.get(), {512, 512, 1, FftKind::R2C, 0.02, 2, 3, true});
        run("ac_dw", *ac, nullptr, {64, 64, 1, FftKind::R2C, 0.02, 2, 20});
        run("ac_barrier_2f", *bar, nullptr, {64, 64, 1, FftKind::R2C, 0.02, 2, 20});
      }
      if (do_sweep) {
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {64, 64, 1, FftKind::R2C, 0.05, 2, 20});
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {128, 128, 1, FftKind::R2C, 0.05, 2, 10});
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {256, 256, 1, FftKind::R2C, 0.05, 2, 5});
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {512, 512, 1, FftKind::R2C, 0.05, 2, 3});
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {1024, 1024, 1, FftKind::R2C, 0.05, 2, 3});
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {64, 64, 64, FftKind::R2C, 0.05, 2, 3});
        try {
          run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
              {128, 128, 128, FftKind::R2C, 0.05, 2, 2});
        } catch (const std::exception& err) {
          if (rank == 0) {
            std::printf("SKIPPED generated_vs_assembled_ch 128x128x128 r2c (%s): %s\n",
                        device ? "Device" : "Host", err.what());
          }
        }
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {64, 64, 1, FftKind::C2C, 0.05, 2, 20});
        run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(),
            {256, 256, 1, FftKind::C2C, 0.05, 2, 5});
        run("driven_ch_1_vs_10", *dr1, dr10.get(), {64, 64, 1, FftKind::R2C, 0.02, 2, 20, true});
        run("driven_ch_1_vs_10", *dr1, dr10.get(), {256, 256, 1, FftKind::R2C, 0.02, 2, 5, true});
        run("driven_ch_1_vs_10", *dr1, dr10.get(), {512, 512, 1, FftKind::R2C, 0.02, 2, 3, true});
        run("driven_ch_1_vs_10", *dr1, dr10.get(),
            {1024, 1024, 1, FftKind::R2C, 0.02, 2, 3, true});
        run("driven_ch_1_vs_10", *dr1, dr10.get(), {64, 64, 64, FftKind::R2C, 0.02, 2, 3, true});
        try {
          if (device) {
            run("thermal_flux", tpf, nullptr, {64, 64, 1, FftKind::R2C, 1e-3, 2, 20, false, true});
            run("thermal_flux", tpf, nullptr,
                {512, 512, 1, FftKind::R2C, 1e-3, 2, 3, false, true});
          } else {
            run("thermal_flux_vs_composed", tpf, comp_tpf.get(),
                {64, 64, 1, FftKind::R2C, 1e-3, 2, 20, false, true});
            run("thermal_flux_vs_composed", tpf, comp_tpf.get(),
                {512, 512, 1, FftKind::R2C, 1e-3, 2, 3, false, true});
          }
        } catch (const std::exception& err) {
          if (rank == 0) {
            std::printf("thermal_flux (%s) unavailable: %s\n", device ? "Device" : "Host",
                        err.what());
          }
        }
        runMultiCell(*dr1, exec, ranks, rank);
        runRepeatedCoupling(*dr1, exec, rank);
      }
      if (do_audit) {
        for (const auto& [nx, ny, nz] :
             {std::array<int, 3>{64, 64, 1}, std::array<int, 3>{512, 512, 1},
              std::array<int, 3>{64, 64, 64}}) {
          runRestartAuditCase(*dr1, nx, ny, nz, exec, false, rank);
          runRestartAuditCase(*dr1, nx, ny, nz, exec, true, rank);
        }
      }
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "P4 benchmark failed: %s\n", error.what());
    status = 1;
  }
  if (Runtime::usable()) {
    Runtime::finalize();
  }
  if (owns_mpi) {
    MPI_Finalize();
  }
  return status;
}
