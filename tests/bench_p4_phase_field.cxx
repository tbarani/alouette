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
#include "alouette/time/StabilizedSemiImplicit.h"
#include "../src/time/DeviceStep.h"
#include "free_energy_registry.h"

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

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
};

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
  for (int a = 0; a < (config.driven ? 2 : 1); ++a) {
    const auto& lhs = baseline.solver->field(a == 0 ? baseline.evolved_slot : baseline.frozen_slot);
    const auto& rhs =
        candidate.solver->field(a == 0 ? candidate.evolved_slot : candidate.frozen_slot);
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
        } else {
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
                              : kInitialC;
  const auto elapsed = endTiming(start);
  const auto readback_bytes = maxCount(transferDelta(before, fieldTransfers()).device_to_host_bytes);
  if (rank == 0) {
    std::printf("  verification/readback=%.4fms max_field_error=%.3g "
                "mean_baseline=%.15g mean_candidate=%.15g expected=%.15g "
                "field_d2h=%lluB (max/rank)\n",
                elapsed, field_error, mean_l, mean_r, expected, readback_bytes);
  }
  constexpr double tol = 1e-10;
  requireAll(field_error < tol && std::abs(mean_l - expected) < tol &&
                 std::abs(mean_r - expected) < tol,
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
    const std::string mode = argc > 1 ? argv[1] : "--host";
    if (argc > 2 || (mode != "--host" && mode != "--device" && mode != "--both")) {
      throw std::invalid_argument("usage: bench_p4_phase_field [--host|--device|--both]");
    }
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
                    "OMP_NUM_THREADS(rank0)=%s host_concurrency=[%.0f,%.0f] ===\n",
                    device ? "Device" : "Host", ranks,
                    device ? Kokkos::DefaultExecutionSpace::name()
                           : Kokkos::DefaultHostExecutionSpace::name(),
                    omp ? omp : "unset", min_threads, max_threads);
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
      run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(), {64, 64, 1, FftKind::R2C, 0.05, 2, 20});
      run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(), {64, 64, 1, FftKind::C2C, 0.05, 2, 20});
      run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(), {512, 512, 1, FftKind::R2C, 0.05, 2, 3});
      run("generated_vs_assembled_ch", *gen_ch, asm_ch.get(), {64, 64, 64, FftKind::R2C, 0.05, 2, 3});
      run("driven_ch_1_vs_10", *dr1, dr10.get(), {64, 64, 1, FftKind::R2C, 0.02, 2, 20, true});
      run("driven_ch_1_vs_10", *dr1, dr10.get(), {512, 512, 1, FftKind::R2C, 0.02, 2, 3, true});
      run("ac_dw", *ac, nullptr, {64, 64, 1, FftKind::R2C, 0.02, 2, 20});
      run("ac_barrier_2f", *bar, nullptr, {64, 64, 1, FftKind::R2C, 0.02, 2, 20});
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
