// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file sloth_batch.cxx
 * \brief Installed-consumer checks for BATCH-1 rank-local batched thermal RVEs.
 * \author Tommaso Barani
 */
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/equations/Recipes.h"
#include "alouette/problems/ThermalRve.h"
#include "alouette/problems/ThermalRveBatch.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using alouette::ExecutionKind;
using alouette::Field;
using alouette::FieldState;
using alouette::HomogenizationKind;
using alouette::RvePointStatus;
using alouette::SpectralGrid;
using alouette::SpectralModel;
using alouette::ThermalRve;
using alouette::ThermalRveBatch;

constexpr int kNx = 8;
constexpr int kNy = 8;
constexpr double kDt = 0.125;
constexpr double kParityTol = 1.0e-12;
constexpr double kAnalyticTol = 2.0e-7;
constexpr double kLaminateTol = 2.0e-5;
constexpr double kProp0 = 2.0;
constexpr double kProp1 = 5.0;
constexpr double kRate = 0.5;
constexpr std::uint64_t kGlobalSeed = 0x5deece66dULL;

int g_rank = 0;

template <typename Comm>
void* opaqueComm(Comm comm) noexcept {
  if constexpr (std::is_pointer_v<Comm>) {
    return reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  } else {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(comm));
  }
}

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("sloth_batch: " + message);
  }
}

void requireOn(MPI_Comm comm, bool condition, const char* message) {
  const int local = condition ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (!global) {
    throw std::runtime_error(message);
  }
}

template <typename Exception, typename Fn>
bool throwsAs(Fn&& fn) {
  try {
    fn();
  } catch (const Exception&) {
    return true;
  } catch (...) {
  }
  return false;
}

void fill(Field<double>& field, double value) {
  for (int k = 0; k < field.extent(2); ++k) {
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        field.host(i, j, k) = value;
      }
    }
  }
}

std::vector<double> snapshot(const Field<double>& field) {
  return std::vector<double>(field.hostData(), field.hostData() + field.size());
}

double fieldError(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "field snapshot size mismatch");
  double error = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    error = std::max(error, std::abs(a[i] - b[i]));
  }
  return error;
}

double fieldMean(const std::vector<double>& values) {
  double sum = 0.0;
  for (const double v : values) {
    sum += v;
  }
  return values.empty() ? 0.0 : sum / static_cast<double>(values.size());
}

double elapsedSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

long peakRssKb() {
#if defined(__linux__)
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.starts_with("VmHWM:")) {
      return std::atol(line.c_str() + 6);
    }
  }
#endif
  return -1;
}

// One immutable resolved snapshot is shared by every point of a compatible
// group; each point assembles its own mutable model from it.
alouette::ResolvedSystem makeResolved() {
  alouette::EquationSystem system("sloth_batch_micro");
  system.setParameter("r", kRate);
  system.addField("c", alouette::FieldLayout::Nonconserved);
  system.addField("phi", alouette::FieldLayout::Nonconserved);
  system.addInput("T", alouette::FieldLayout::Nonconserved);
  system.addEquation(alouette::reactionDiffusion("c", 1.0, 0.0, "r*(T-c)"));
  system.addEquation(alouette::reactionDiffusion("phi", 1.0, 0.0, "0.0"));
  return alouette::resolve(system);
}

enum class PhiInit { Uniform0, Uniform1, LaminateX, Noise };

struct PointSpec {
  std::uint64_t global_id{0};
  int nx{kNx};
  int ny{kNy};
  int nz{1};
  double lx{1.0};
  double ly{1.0};
  double lz{1.0};
  double temperature{0.5};
  PhiInit phi_init{PhiInit::Uniform0};
  bool fail_homogenize{false};
  bool borrow_all{false};
  std::string group_tag{};
};

PointSpec makeSpec(std::uint64_t id, double temperature, PhiInit init,
                   bool fail = false, std::string tag = "") {
  PointSpec spec;
  spec.global_id = id;
  spec.temperature = temperature;
  spec.phi_init = init;
  spec.fail_homogenize = fail;
  spec.group_tag = std::move(tag);
  return spec;
}

PointSpec makeSpecOn(std::uint64_t id, int nx, int ny, int nz, double lx,
                     double ly, double lz, double temperature, PhiInit init,
                     bool fail = false, std::string tag = "") {
  PointSpec spec = makeSpec(id, temperature, init, fail, std::move(tag));
  spec.nx = nx;
  spec.ny = ny;
  spec.nz = nz;
  spec.lx = lx;
  spec.ly = ly;
  spec.lz = lz;
  return spec;
}

SpectralGrid makeGrid(const PointSpec& spec) {
  if (spec.nz == 1) {
    return SpectralGrid(spec.nx, spec.ny, spec.lx, spec.ly);
  }
  return SpectralGrid(spec.nx, spec.ny, spec.nz, spec.lx, spec.ly, spec.lz);
}

// One owning Host RVE point on MPI_COMM_SELF, mirroring the SLOTH pool's
// rank-local per-point construction.
struct PointFixture {
  PointFixture(const PointSpec& spec, const alouette::ResolvedSystem& resolved,
               MPI_Comm comm = MPI_COMM_SELF)
      : grid(makeGrid(spec)),
        evolution("sloth_batch_evolution_" + std::to_string(spec.global_id),
                  grid, ExecutionKind::Host, opaqueComm(comm)),
        homogenization("sloth_batch_thermal_" + std::to_string(spec.global_id),
                       grid, HomogenizationKind::Thermal, ExecutionKind::Host,
                       opaqueComm(comm)) {
    model = std::shared_ptr<SpectralModel>(alouette::assembleSpectral(resolved));
    const std::vector<std::string> names = resolved.slotToName();
    require(names.size() == static_cast<std::size_t>(model->nFields()),
            "slot name count matches model fields");
    evolution.setModel(model, names);
    alouette::Parameters integrator;
    integrator.set("dt", kDt);
    evolution.setTimeIntegrator("StabilizedSemiImplicit", integrator);

    alouette::StabilizedSemiImplicit layout(grid, *model, kDt,
                                            opaqueComm(comm),
                                            alouette::FftKind::R2C,
                                            ExecutionKind::Host);
    const auto shape = layout.localShape();
    state = std::make_unique<FieldState>(grid, ExecutionKind::Host, shape[0],
                                         shape[1], shape[2], layout.localX0(),
                                         layout.localY0(), layout.localZ0());
    if (spec.borrow_all) {
      // Fully borrowed state, valid for the latest ThermalRve::prepare:
      // evolved fields are explicitly ReadWrite (the contiguous default is
      // ReadOnly) and the frozen input is explicitly ReadOnly.
      const std::size_t count = static_cast<std::size_t>(shape[0]) *
                                 static_cast<std::size_t>(shape[1]) *
                                 static_cast<std::size_t>(shape[2]);
      c_buf_.assign(count, 0.25);
      phi_buf_.assign(count, 0.0);
      t_buf_.assign(count, spec.temperature);
      const auto& g = state->geometry();
      const std::array<int, 3> offsets{g.ox0, g.oy0, g.oz0};
      state->bindField(alouette::FieldBinding::contiguous(
          "c", c_buf_.data(), shape, offsets,
          alouette::FieldAccessMode::ReadWrite,
          alouette::FieldScalarType::Float64));
      state->bindField(alouette::FieldBinding::contiguous(
          "phi", phi_buf_.data(), shape, offsets,
          alouette::FieldAccessMode::ReadWrite,
          alouette::FieldScalarType::Float64));
      state->bindField(alouette::FieldBinding::contiguous(
          "T", t_buf_.data(), shape, offsets,
          alouette::FieldAccessMode::ReadOnly,
          alouette::FieldScalarType::Float64));
      initializePhi(spec);
    } else {
      state->addField("c", true);
      state->addField("phi", true);
      state->addField("T", false);
      fill(state->current("T"), spec.temperature);
      fill(state->current("c"), 0.25);
      initializePhi(spec);
      state->update();
    }

    homogenization.setPhaseField("phi", 0.0, 1.0);
    homogenization.setScalarMap(
        alouette::homogenization::composite::ScalarMap::Threshold, kProp0,
        kProp1);
    alouette::Parameters cell_options;
    cell_options.set("max_iter", spec.fail_homogenize ? 0 : 300);
    cell_options.set("eta_tol", 1.0e-11);
    homogenization.setSolverParameters(cell_options);

    rve = std::make_unique<ThermalRve>(
        evolution, homogenization, *state,
        alouette::ExecutionContext(opaqueComm(comm)));
  }

  void fixHomogenization() {
    alouette::Parameters cell_options;
    cell_options.set("max_iter", 300);
    cell_options.set("eta_tol", 1.0e-11);
    homogenization.setSolverParameters(cell_options);
  }

  void initializePhi(const PointSpec& spec) {
    auto& phi = state->current("phi");
    const auto& g = state->geometry();
    switch (spec.phi_init) {
      case PhiInit::Uniform0:
        fill(phi, 0.0);
        return;
      case PhiInit::Uniform1:
        fill(phi, 1.0);
        return;
      case PhiInit::LaminateX:
        for (int k = 0; k < g.local_nz; ++k) {
          for (int j = 0; j < g.local_ny; ++j) {
            for (int i = 0; i < g.local_nx; ++i) {
              phi.host(i, j, k) = (g.ox0 + i) >= g.nx / 2 ? 1.0 : 0.0;
            }
          }
        }
        return;
      case PhiInit::Noise: {
        std::mt19937_64 rng(
            ThermalRveBatch::pointSeed(kGlobalSeed, spec.global_id));
        for (int k = 0; k < g.local_nz; ++k) {
          for (int j = 0; j < g.local_ny; ++j) {
            for (int i = 0; i < g.local_nx; ++i) {
              const double u = static_cast<double>(rng() >> 11) * 0x1.0p-53;
              phi.host(i, j, k) = 0.25 + 0.5 * u;
            }
          }
        }
        return;
      }
    }
  }

  SpectralGrid grid;
  std::shared_ptr<SpectralModel> model;
  alouette::SpectralEvolutionProblem evolution;
  alouette::HomogenizationProblem homogenization;
  std::unique_ptr<FieldState> state;
  std::unique_ptr<ThermalRve> rve;
  std::vector<double> c_buf_;
  std::vector<double> phi_buf_;
  std::vector<double> t_buf_;
};

enum class RunMode { Scalar, Batched };

struct PointOutcome {
  std::uint64_t global_id{0};
  RvePointStatus status{RvePointStatus::Pending};
  int retries{0};
  std::string error{};
  std::vector<double> tensor{};
  std::vector<double> c_field{};
  std::vector<double> phi_field{};
};

struct ScenarioOutcome {
  std::vector<PointOutcome> points{};
  std::vector<std::vector<std::uint64_t>> groups{};
  double setup_seconds{0.0};
  double advance_seconds{0.0};
  double homogenize_seconds{0.0};
  std::size_t plan_creations{0};
  std::size_t allocated_bytes{0};
  std::size_t staged_bytes{0};
  std::size_t group_count{0};
  std::size_t scalar_fallback_points{0};
};

std::size_t allocatedBytes(const FieldState& state) {
  std::size_t bytes = 0;
  for (const auto& name : state.fieldNames()) {
    bytes += state.current(name).size() * sizeof(double);
    if (state.hasHistory(name)) {
      bytes += state.previous(name).size() * sizeof(double);
    }
  }
  return bytes;
}

// Run one batch shape either point-by-point (scalar baseline) or through
// ThermalRveBatch (grouped), with identical per-point operation sequences.
ScenarioOutcome runScenario(RunMode mode, const std::vector<PointSpec>& specs,
                            const alouette::ResolvedSystem& resolved) {
  const std::size_t count = specs.size();
  std::vector<std::unique_ptr<PointFixture>> fixtures;
  fixtures.reserve(count);
  for (const auto& spec : specs) {
    fixtures.push_back(std::make_unique<PointFixture>(spec, resolved));
  }

  std::unique_ptr<ThermalRveBatch> batch;
  if (mode == RunMode::Batched) {
    std::vector<ThermalRveBatch::Point> points;
    points.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      points.push_back(
          {specs[i].global_id, fixtures[i]->rve.get(), specs[i].group_tag});
    }
    batch = std::make_unique<ThermalRveBatch>(std::move(points));
  }

  std::vector<bool> failed(count, false);
  std::vector<std::string> errors(count);
  std::vector<int> retries(count, 0);

  const auto syncFromBatch = [&]() {
    if (mode != RunMode::Batched) {
      return;
    }
    for (std::size_t i = 0; i < count; ++i) {
      failed[i] =
          batch->status(specs[i].global_id) == RvePointStatus::Failed;
      errors[i] = batch->pointError(specs[i].global_id);
      retries[i] = batch->pointRetries(specs[i].global_id);
    }
  };

  ScenarioOutcome outcome;

  const auto setup_start = std::chrono::steady_clock::now();
  if (mode == RunMode::Batched) {
    batch->prepare();
    syncFromBatch();
  } else {
    for (std::size_t i = 0; i < count; ++i) {
      try {
        fixtures[i]->rve->prepare();
      } catch (const std::exception& error) {
        failed[i] = true;
        errors[i] = error.what();
      }
    }
  }
  outcome.setup_seconds = elapsedSince(setup_start);

  for (int step = 0; step < 2; ++step) {
    const double t = static_cast<double>(step) * kDt;

    if (step == 1) {
      // Repair the injected failure and retry the point from accepted state.
      for (std::size_t i = 0; i < count; ++i) {
        if (!specs[i].fail_homogenize || !failed[i]) {
          continue;
        }
        fixtures[i]->fixHomogenization();
        if (mode == RunMode::Batched) {
          batch->retry(specs[i].global_id, kDt);
          syncFromBatch();
        } else {
          if (fixtures[i]->rve->trialActive()) {
            fixtures[i]->rve->discard();
          }
          ++retries[i];
          try {
            fixtures[i]->rve->beginTrial(kDt);
            failed[i] = false;
            errors[i].clear();
          } catch (const std::exception& error) {
            errors[i] = error.what();
          }
        }
      }
    }

    if (mode == RunMode::Batched) {
      batch->beginTrial(kDt);
      syncFromBatch();
    } else {
      for (std::size_t i = 0; i < count; ++i) {
        if (failed[i] || fixtures[i]->rve->trialActive()) {
          continue;
        }
        try {
          fixtures[i]->rve->beginTrial(kDt);
        } catch (const std::exception& error) {
          failed[i] = true;
          errors[i] = error.what();
        }
      }
    }

    // Heterogeneous per-point frozen temperatures inside the active trials.
    for (std::size_t i = 0; i < count; ++i) {
      if (failed[i]) {
        continue;
      }
      const bool active =
          mode == RunMode::Batched
              ? batch->status(specs[i].global_id) == RvePointStatus::TrialActive
              : fixtures[i]->rve->trialActive();
      if (!active) {
        continue;
      }
      const double temperature = specs[i].temperature + 0.125 * step;
      const bool updated =
          mode == RunMode::Batched
              ? batch->point(specs[i].global_id).setTrialTemperature(temperature)
              : fixtures[i]->rve->setTrialTemperature(temperature);
      require(updated, "frozen T missing for point " +
                           std::to_string(specs[i].global_id));
    }

    const auto advance_start = std::chrono::steady_clock::now();
    if (mode == RunMode::Batched) {
      batch->advance(t, kDt);
      syncFromBatch();
    } else {
      for (std::size_t i = 0; i < count; ++i) {
        if (failed[i] || !fixtures[i]->rve->trialActive()) {
          continue;
        }
        try {
          const auto report = fixtures[i]->rve->advance(t, kDt);
          if (!report.converged) {
            failed[i] = true;
            errors[i] = "advance did not converge";
            fixtures[i]->rve->discard();
          }
        } catch (const std::exception& error) {
          failed[i] = true;
          errors[i] = error.what();
          if (fixtures[i]->rve->trialActive()) {
            fixtures[i]->rve->discard();
          }
        }
      }
    }
    outcome.advance_seconds += elapsedSince(advance_start);

    const auto homogenize_start = std::chrono::steady_clock::now();
    if (mode == RunMode::Batched) {
      batch->homogenize(t, kDt);
      syncFromBatch();
    } else {
      for (std::size_t i = 0; i < count; ++i) {
        if (failed[i] || !fixtures[i]->rve->trialActive()) {
          continue;
        }
        try {
          const auto report = fixtures[i]->rve->homogenize(t, kDt);
          if (!report.converged) {
            failed[i] = true;
            errors[i] = "homogenize did not converge";
            fixtures[i]->rve->discard();
          }
        } catch (const std::exception& error) {
          failed[i] = true;
          errors[i] = error.what();
          if (fixtures[i]->rve->trialActive()) {
            fixtures[i]->rve->discard();
          }
        }
      }
    }
    outcome.homogenize_seconds += elapsedSince(homogenize_start);

    if (mode == RunMode::Batched) {
      batch->accept();
      syncFromBatch();
    } else {
      for (std::size_t i = 0; i < count; ++i) {
        if (failed[i] || !fixtures[i]->rve->trialActive()) {
          continue;
        }
        try {
          fixtures[i]->rve->accept();
        } catch (const std::exception& error) {
          failed[i] = true;
          errors[i] = error.what();
          if (fixtures[i]->rve->trialActive()) {
            fixtures[i]->rve->discard();
          }
        }
      }
    }
  }

  for (std::size_t i = 0; i < count; ++i) {
    PointOutcome point;
    point.global_id = specs[i].global_id;
    point.status = failed[i] ? RvePointStatus::Failed : RvePointStatus::Accepted;
    point.retries = retries[i];
    point.error = errors[i];
    if (mode == RunMode::Batched) {
      point.status = batch->status(specs[i].global_id);
    }
    point.tensor = fixtures[i]->rve->acceptedEffectiveTensor();
    const FieldState& accepted =
        std::as_const(*fixtures[i]->rve).acceptedState();
    point.c_field = snapshot(accepted.current("c"));
    point.phi_field = snapshot(accepted.current("phi"));
    outcome.points.push_back(std::move(point));
  }

  if (mode == RunMode::Batched) {
    const auto m = batch->measurements();
    outcome.setup_seconds = m.setup_seconds;
    outcome.advance_seconds = m.advance_seconds;
    outcome.homogenize_seconds = m.homogenize_seconds;
    outcome.plan_creations = m.plan_creations;
    outcome.allocated_bytes = m.allocated_bytes;
    outcome.staged_bytes = m.staged_bytes;
    outcome.group_count = m.group_count;
    outcome.scalar_fallback_points = m.scalar_fallback_points;
    for (std::size_t g = 0; g < batch->groupCount(); ++g) {
      outcome.groups.push_back(batch->groupPointIds(g));
    }
  } else {
    // Last-trial scope, mirroring ThermalRveBatch::measurements().
    for (const auto& fixture : fixtures) {
      outcome.plan_creations += fixture->rve->planCreationCount();
      outcome.allocated_bytes += allocatedBytes(*fixture->state);
      outcome.staged_bytes += fixture->rve->transferReport().bytes_staged;
    }
    outcome.group_count = count;
  }
  return outcome;
}

const char* statusName(RvePointStatus status) {
  switch (status) {
    case RvePointStatus::Pending:
      return "Pending";
    case RvePointStatus::Prepared:
      return "Prepared";
    case RvePointStatus::TrialActive:
      return "TrialActive";
    case RvePointStatus::Accepted:
      return "Accepted";
    case RvePointStatus::Discarded:
      return "Discarded";
    case RvePointStatus::Failed:
      return "Failed";
  }
  return "Unknown";
}

void compareScenarios(const ScenarioOutcome& scalar,
                      const ScenarioOutcome& batched,
                      const std::string& label) {
  require(scalar.points.size() == batched.points.size(),
          label + ": point count");
  double max_tensor_diff = 0.0;
  double max_field_diff = 0.0;
  for (std::size_t i = 0; i < scalar.points.size(); ++i) {
    const auto& a = scalar.points[i];
    const auto& b = batched.points[i];
    require(a.global_id == b.global_id, label + ": point order");
    require(a.status == b.status,
            label + ": status mismatch for point " +
                std::to_string(a.global_id) + " scalar=" + statusName(a.status) +
                " batched=" + statusName(b.status));
    require(a.retries == b.retries,
            label + ": retry count for point " + std::to_string(a.global_id));
    require(a.tensor.size() == b.tensor.size(), label + ": tensor size");
    for (std::size_t k = 0; k < a.tensor.size(); ++k) {
      max_tensor_diff =
          std::max(max_tensor_diff, std::abs(a.tensor[k] - b.tensor[k]));
    }
    max_field_diff = std::max(max_field_diff, fieldError(a.c_field, b.c_field));
    max_field_diff =
        std::max(max_field_diff, fieldError(a.phi_field, b.phi_field));
  }
  require(max_tensor_diff <= kParityTol,
          label + ": tensor parity diff " + std::to_string(max_tensor_diff));
  require(max_field_diff <= kParityTol,
          label + ": field parity diff " + std::to_string(max_field_diff));
  require(scalar.plan_creations == batched.plan_creations,
          label + ": plan count parity");
  require(scalar.allocated_bytes == batched.allocated_bytes,
          label + ": allocated byte parity");
  require(scalar.staged_bytes == batched.staged_bytes,
          label + ": staged byte parity");
  if (g_rank == 0) {
    std::printf(
        "PARITY %s points=%zu max_tensor_diff=%.3e max_field_diff=%.3e\n",
        label.c_str(), scalar.points.size(), max_tensor_diff, max_field_diff);
  }
}

// Independent analytic anchors: uniform phases give prop0/prop1 isotropy, an
// x-laminate gives the series/parallel means, and c must move toward T.
void checkAnchors(const std::vector<PointSpec>& specs,
                  const ScenarioOutcome& outcome, const std::string& label) {
  require(specs.size() == outcome.points.size(), label + ": anchor count");
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const auto& spec = specs[i];
    const auto& point = outcome.points[i];
    const std::string id = std::to_string(spec.global_id);
    require(point.status == RvePointStatus::Accepted,
            label + ": point " + id + " not accepted: " + point.error);
    require(point.retries == (spec.fail_homogenize ? 1 : 0),
            label + ": point " + id + " retry count");
    require(point.tensor.size() == 9, label + ": point " + id + " tensor size");
    const auto& t = point.tensor;
    const bool three_d = spec.nz > 1;
    switch (spec.phi_init) {
      case PhiInit::Uniform0:
        require(std::abs(t[0] - kProp0) <= kAnalyticTol &&
                    std::abs(t[4] - kProp0) <= kAnalyticTol,
                label + ": point " + id + " uniform phase-0 conductivity");
        if (three_d) {
          require(std::abs(t[8] - kProp0) <= kAnalyticTol,
                  label + ": point " + id + " uniform phase-0 zz");
        }
        break;
      case PhiInit::Uniform1:
        require(std::abs(t[0] - kProp1) <= kAnalyticTol &&
                    std::abs(t[4] - kProp1) <= kAnalyticTol,
                label + ": point " + id + " uniform phase-1 conductivity");
        break;
      case PhiInit::LaminateX:
        require(!three_d, label + ": laminate anchor is 2D only");
        require(std::abs(t[0] - 20.0 / 7.0) <= kLaminateTol,
                label + ": point " + id + " laminate series conductivity");
        require(std::abs(t[4] - 3.5) <= kLaminateTol,
                label + ": point " + id + " laminate parallel conductivity");
        break;
      case PhiInit::Noise:
        for (const double v : t) {
          require(std::isfinite(v), label + ": point " + id + " finite tensor");
        }
        require(t[0] >= kProp0 - 1e-9 && t[0] <= kProp1 + 1e-9 &&
                    t[4] >= kProp0 - 1e-9 && t[4] <= kProp1 + 1e-9,
                label + ": point " + id + " mixture bounds");
        break;
    }
    const double t_last = spec.temperature + 0.125;
    const double mean_c = fieldMean(point.c_field);
    require(std::isfinite(mean_c) &&
                std::abs(mean_c - t_last) < std::abs(0.25 - t_last),
            label + ": point " + id + " c did not move toward T");
  }
}

void runShape(const std::string& label, const std::vector<PointSpec>& specs,
              const alouette::ResolvedSystem& resolved,
              const std::vector<std::vector<std::uint64_t>>& expected_groups) {
  const auto scalar = runScenario(RunMode::Scalar, specs, resolved);
  const auto batched = runScenario(RunMode::Batched, specs, resolved);
  compareScenarios(scalar, batched, label);
  checkAnchors(specs, scalar, label);
  require(batched.groups == expected_groups,
          label + ": compatibility groups mismatch");
  if (g_rank == 0) {
    const double points = static_cast<double>(specs.size());
    const double scalar_per_rve =
        points > 0.0
            ? (scalar.advance_seconds + scalar.homogenize_seconds) / points
            : 0.0;
    const double batched_per_rve =
        points > 0.0
            ? (batched.advance_seconds + batched.homogenize_seconds) / points
            : 0.0;
    std::printf(
        "MEASURE %s points=%zu groups=%zu fallback=%zu setup_s(%.6f/%.6f) "
        "step_s_per_rve(%.6f/%.6f) plans(%zu/%zu) bytes(%zu/%zu) "
        "staged(%zu/%zu)\n",
        label.c_str(), specs.size(), batched.group_count,
        batched.scalar_fallback_points, scalar.setup_seconds,
        batched.setup_seconds, scalar_per_rve, batched_per_rve,
        scalar.plan_creations, batched.plan_creations, scalar.allocated_bytes,
        batched.allocated_bytes, scalar.staged_bytes, batched.staged_bytes);
  }
}

// A borrowed field buffer is sharing-unsafe: the batch must force the point
// into a singleton scalar-fallback group and refuse duplicate registrations.
// The probe state is fully borrowed with explicit access modes: ReadWrite on
// the evolved fields (the contiguous default is ReadOnly) and ReadOnly on the
// frozen input.
void classificationProbe(const alouette::ResolvedSystem& resolved) {
  PointSpec borrowed_spec = makeSpec(777, 0.5, PhiInit::Uniform0);
  borrowed_spec.borrow_all = true;
  PointFixture borrowed(borrowed_spec, resolved);
  PointFixture owning(makeSpec(778, 0.5, PhiInit::Uniform0), resolved);
  PointFixture early(makeSpec(776, 0.5, PhiInit::Uniform0), resolved);

  require(ThermalRveBatch::sharingUnsafe(*borrowed.rve),
          "probe: borrowed point must be sharing-unsafe");
  require(!ThermalRveBatch::sharingUnsafe(*owning.rve),
          "probe: owning point must be shareable");

  std::vector<ThermalRveBatch::Point> pair;
  pair.push_back({777, borrowed.rve.get(), ""});
  pair.push_back({778, owning.rve.get(), ""});
  ThermalRveBatch batch(std::move(pair));
  require(batch.groupCount() == 2, "probe: borrowed point forced singleton");
  require(!batch.sharesGroup(777, 778), "probe: sharesGroup across fallback");
  require(batch.measurements().scalar_fallback_points == 1,
          "probe: scalar fallback count");
  require(batch.groupSize(batch.groupOf(777)) == 1,
          "probe: fallback group is a singleton");

  std::vector<ThermalRveBatch::Point> unordered;
  unordered.push_back({778, owning.rve.get(), ""});
  unordered.push_back({776, early.rve.get(), ""});
  ThermalRveBatch ordered(std::move(unordered));
  require(ordered.groupCount() == 1, "probe: same-grid points share a group");
  require(ordered.pointIds() == std::vector<std::uint64_t>({776, 778}),
          "probe: deterministic order independent of insertion order");
  require(ordered.sharesGroup(776, 778), "probe: sharesGroup on same grid");

  bool duplicate_refused = false;
  try {
    std::vector<ThermalRveBatch::Point> bad;
    bad.push_back({778, owning.rve.get(), ""});
    bad.push_back({778, borrowed.rve.get(), ""});
    ThermalRveBatch refused(std::move(bad));
    (void)refused;
  } catch (const std::invalid_argument&) {
    duplicate_refused = true;
  }
  require(duplicate_refused, "probe: duplicate global id refused");

  ThermalRve alias(early.evolution, early.homogenization, *owning.state,
                   alouette::ExecutionContext(opaqueComm(MPI_COMM_SELF)));
  bool shared_refused = false;
  try {
    ThermalRveBatch refused({{778, owning.rve.get(), ""}, {779, &alias, ""}});
  } catch (const std::invalid_argument&) {
    shared_refused = true;
  }
  require(shared_refused, "probe: distinct coordinators sharing state refused");

  bool null_refused = false;
  try {
    std::vector<ThermalRveBatch::Point> bad;
    bad.push_back({779, nullptr, ""});
    ThermalRveBatch refused(std::move(bad));
    (void)refused;
  } catch (const std::invalid_argument&) {
    null_refused = true;
  }
  require(null_refused, "probe: null coordinator refused");
}

// Registration must reject distributed points before setup: a fixture on
// MPI_COMM_WORLD is refused when the world size exceeds 1 and accepted when
// it is 1 (noncollective MPI_Comm_size at registration).
void distributedRejectionProbe(const alouette::ResolvedSystem& resolved) {
  int world_size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  PointFixture world_point(makeSpec(778, 0.5, PhiInit::Uniform0), resolved,
                           MPI_COMM_WORLD);
  std::vector<ThermalRveBatch::Point> points;
  points.push_back({778, world_point.rve.get(), ""});
  if (world_size > 1) {
    bool refused = false;
    try {
      ThermalRveBatch batch(std::move(points));
      (void)batch;
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    require(refused, "distributed point was not rejected at registration");
  } else {
    ThermalRveBatch batch(std::move(points));
    require(batch.groupCount() == 1, "size-1 world point was rejected");
  }
}

// Rank 0 runs two points while every other rank runs an empty batch: local
// point counts may be unequal or zero without any world collective inside.
bool independenceSuite(const alouette::ResolvedSystem& resolved, int rank) {
  int local_ok = 1;
  try {
    std::vector<PointSpec> specs;
    if (rank == 0) {
      specs.push_back(makeSpec(901, 0.5, PhiInit::Uniform0));
      specs.push_back(makeSpec(902, 0.75, PhiInit::Noise));
    }
    const auto outcome = runScenario(RunMode::Batched, specs, resolved);
    local_ok = outcome.points.size() == specs.size() ? 1 : 0;
    for (const auto& point : outcome.points) {
      if (point.status != RvePointStatus::Accepted || point.tensor.empty()) {
        local_ok = 0;
      }
    }
  } catch (...) {
    local_ok = 0;
  }
  MPI_Barrier(MPI_COMM_WORLD);
  int global_ok = 0;
  MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  return global_ok == 1;
}

// The same global id and seed must produce bit-identical microstructures on
// every rank, and a different id must produce a different one.
bool determinismSuite(const alouette::ResolvedSystem& resolved) {
  double checksum = 0.0;
  int local_ok = 1;
  try {
    const PointSpec spec = makeSpec(999, 0.5, PhiInit::Noise);
    PointFixture first(spec, resolved);
    PointFixture second(spec, resolved);
    const auto& phi_a = first.state->current("phi");
    const auto& phi_b = second.state->current("phi");
    double self_diff = 0.0;
    for (std::size_t i = 0; i < phi_a.size(); ++i) {
      self_diff = std::max(
          self_diff, std::abs(phi_a.hostData()[i] - phi_b.hostData()[i]));
      checksum += phi_a.hostData()[i];
    }
    PointFixture other(makeSpec(1000, 0.5, PhiInit::Noise), resolved);
    const auto& phi_c = other.state->current("phi");
    double other_diff = 0.0;
    for (std::size_t i = 0; i < phi_a.size(); ++i) {
      other_diff = std::max(
          other_diff, std::abs(phi_a.hostData()[i] - phi_c.hostData()[i]));
    }
    local_ok = (self_diff == 0.0 && other_diff > 0.0) ? 1 : 0;
  } catch (...) {
    local_ok = 0;
  }
  int global_ok = 0;
  MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  if (!global_ok) {
    return false;
  }
  double global_min = 0.0;
  double global_max = 0.0;
  MPI_Allreduce(&checksum, &global_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&checksum, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global_min == global_max;
}

// The batch refuses cross-point buffer overlaps that involve a writable
// buffer: exact and partial borrowed aliases, borrowed aliases of another
// point's owning buffer, writable vs read-only overlaps, and overlaps
// introduced by a rebind after registration are all rejected before any
// operation or commit runs, while discard() stays available for recovery.
// Aliasing inside a single point and read-only/read-only overlaps stay
// accepted.
void overlapRejectionProbe(const alouette::ResolvedSystem& resolved) {
  const auto rebindC = [](PointFixture& fixture, const void* data) {
    const auto shape = fixture.state->localShape();
    const auto& g = fixture.state->geometry();
    fixture.state->rebindField(alouette::FieldBinding::contiguous(
        "c", data, shape, {g.ox0, g.oy0, g.oz0},
        alouette::FieldAccessMode::ReadWrite,
        alouette::FieldScalarType::Float64));
  };
  const auto borrowAll = [](std::uint64_t id) {
    PointSpec spec = makeSpec(id, 0.5, PhiInit::Uniform0);
    spec.borrow_all = true;
    return spec;
  };

  // Exact borrowed-vs-borrowed alias refused at registration.
  {
    PointFixture a(borrowAll(801), resolved);
    PointFixture b(borrowAll(802), resolved);
    rebindC(b, a.c_buf_.data());
    require(throwsAs<std::invalid_argument>([&] {
              ThermalRveBatch batch({{801, a.rve.get(), ""},
                                     {802, b.rve.get(), ""}});
              (void)batch;
            }),
            "exact cross-point borrowed alias accepted at registration");
  }

  // Partial overlap (shifted window over the same buffer) refused.
  {
    PointFixture a(borrowAll(811), resolved);
    PointFixture b(borrowAll(812), resolved);
    require(a.c_buf_.size() >= 2,
            "probe: buffer too small for a partial overlap");
    rebindC(b, a.c_buf_.data() + a.c_buf_.size() / 2);
    require(throwsAs<std::invalid_argument>([&] {
              ThermalRveBatch batch({{811, a.rve.get(), ""},
                                     {812, b.rve.get(), ""}});
              (void)batch;
            }),
            "partial cross-point overlap accepted at registration");
  }

  // Borrowed alias of another point's OWNING buffer refused.
  {
    PointFixture a(makeSpec(821, 0.5, PhiInit::Uniform0), resolved);
    PointFixture b(borrowAll(822), resolved);
    rebindC(b, a.state->current("c").hostData());
    require(throwsAs<std::invalid_argument>([&] {
              ThermalRveBatch batch({{821, a.rve.get(), ""},
                                     {822, b.rve.get(), ""}});
              (void)batch;
            }),
            "borrowed alias of an owning buffer accepted at registration");
  }

  // A rebind after registration is caught before operations and commit.
  {
    PointFixture a(makeSpec(831, 0.5, PhiInit::Uniform0), resolved);
    PointFixture b(borrowAll(832), resolved);
    ThermalRveBatch batch({{831, a.rve.get(), ""}, {832, b.rve.get(), ""}});
    const auto shape = b.state->localShape();
    const auto& g = b.state->geometry();
    const std::array<int, 3> offsets{g.ox0, g.oy0, g.oz0};
    batch.point(832).acceptedState().rebindField(
        alouette::FieldBinding::contiguous(
            "c", a.state->current("c").hostData(), shape, offsets,
            alouette::FieldAccessMode::ReadWrite,
            alouette::FieldScalarType::Float64));
    require(throwsAs<std::logic_error>([&] { batch.beginTrial(kDt); }),
            "post-registration rebind overlap not refused before beginTrial");
    require(throwsAs<std::logic_error>([&] { batch.accept(); }),
            "post-registration rebind overlap not refused before commit");
    require(batch.status(831) == RvePointStatus::Pending &&
                batch.status(832) == RvePointStatus::Pending,
            "a point ran before the overlap rejection");
    // discard() remains available as the recovery path during a conflict.
    batch.discard();
    // Rebinding back to disjoint buffers lifts the refusal.
    batch.point(832).acceptedState().rebindField(
        alouette::FieldBinding::contiguous(
            "c", b.c_buf_.data(), shape, offsets,
            alouette::FieldAccessMode::ReadWrite,
            alouette::FieldScalarType::Float64));
    require(!throwsAs<std::logic_error>([&] { batch.discard(); }),
            "repaired batch still refuses operations");
    require(!throwsAs<std::invalid_argument>([&] {
              ThermalRveBatch repaired({{831, a.rve.get(), ""},
                                         {832, b.rve.get(), ""}});
              (void)repaired;
            }),
            "repaired buffers still refused at registration");
  }

  // Out of scope, still accepted: aliasing inside ONE point, and
  // read-only/read-only overlaps between points.
  {
    PointFixture a(borrowAll(851), resolved);
    const auto shape = a.state->localShape();
    const auto& g = a.state->geometry();
    a.state->rebindField(alouette::FieldBinding::contiguous(
        "phi", a.c_buf_.data(), shape, {g.ox0, g.oy0, g.oz0},
        alouette::FieldAccessMode::ReadWrite,
        alouette::FieldScalarType::Float64));
    require(!throwsAs<std::invalid_argument>([&] {
              ThermalRveBatch batch({{851, a.rve.get(), ""}});
              (void)batch;
            }),
            "single-point aliasing refused at registration");
  }
  {
    // Read-only/read-only overlap between two points stays accepted.
    PointFixture a(borrowAll(852), resolved);
    PointFixture b(borrowAll(853), resolved);
    const auto shape = b.state->localShape();
    const auto& g = b.state->geometry();
    b.state->rebindField(alouette::FieldBinding::contiguous(
        "T", a.t_buf_.data(), shape, {g.ox0, g.oy0, g.oz0},
        alouette::FieldAccessMode::ReadOnly,
        alouette::FieldScalarType::Float64));
    require(!throwsAs<std::invalid_argument>([&] {
              ThermalRveBatch batch({{852, a.rve.get(), ""},
                                     {853, b.rve.get(), ""}});
              (void)batch;
            }),
            "read-only/read-only overlap refused at registration");
  }
  {
    // Writable vs read-only overlap between two points is refused.
    PointFixture owning(makeSpec(854, 0.5, PhiInit::Uniform0), resolved);
    PointFixture viewer(borrowAll(855), resolved);
    const auto shape = viewer.state->localShape();
    const auto& g = viewer.state->geometry();
    viewer.state->rebindField(alouette::FieldBinding::contiguous(
        "T", owning.state->current("c").hostData(), shape,
        {g.ox0, g.oy0, g.oz0}, alouette::FieldAccessMode::ReadOnly,
        alouette::FieldScalarType::Float64));
    require(throwsAs<std::invalid_argument>([&] {
              ThermalRveBatch batch({{854, owning.rve.get(), ""},
                                     {855, viewer.rve.get(), ""}});
              (void)batch;
            }),
            "writable vs read-only overlap accepted at registration");
  }
}

}  // namespace

/**
 * \brief Run installed BATCH-1 scalar-vs-grouped acceptance checks.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Zero on success, nonzero on failure.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  alouette::Runtime::init(argc, argv);
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int rc = 0;
  const long peak_before = peakRssKb();
  try {
    const auto resolved = makeResolved();

    // 2D shapes first, then 3D (project milestone order).
    runShape("empty", {}, resolved, {});
    runShape("singleton", {makeSpec(101, 0.5, PhiInit::Uniform0, true)},
             resolved, {{101}});
    runShape("partial",
             {makeSpec(201, 0.5, PhiInit::Uniform0),
              makeSpec(202, 0.625, PhiInit::Noise, true),
              makeSpecOn(203, 8, 4, 1, 1.0, 0.5, 1.0, 0.75, PhiInit::Uniform1),
              makeSpec(204, 0.875, PhiInit::LaminateX, false, "alternate")},
             resolved, {{203}, {201, 202}, {204}});
    runShape("full",
             {makeSpec(301, 0.5, PhiInit::Uniform0),
              makeSpec(302, 0.625, PhiInit::Uniform1),
              makeSpec(303, 0.75, PhiInit::LaminateX),
              makeSpec(304, 0.875, PhiInit::Noise, true)},
             resolved, {{301, 302, 303, 304}});
    runShape("full3d",
             {makeSpecOn(401, 4, 4, 2, 1.0, 1.0, 0.5, 0.5, PhiInit::Uniform0),
              makeSpecOn(402, 4, 4, 2, 1.0, 1.0, 0.5, 0.75, PhiInit::Noise,
                         true)},
             resolved, {{401, 402}});

    classificationProbe(resolved);
    distributedRejectionProbe(resolved);
    overlapRejectionProbe(resolved);

    requireOn(MPI_COMM_WORLD, independenceSuite(resolved, g_rank),
              "rank-local independent batches failed");
    requireOn(MPI_COMM_WORLD, determinismSuite(resolved),
              "deterministic initialization differs across partitions");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", g_rank, error.what());
    rc = 1;
  }
  int global_rc = 0;
  MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  const long peak_after = peakRssKb();
  if (g_rank == 0 && global_rc == 0) {
    std::printf(
        "PASS: sloth_batch (np=%d, scalar vs grouped parity, per-point "
        "status/retry, MPI_COMM_SELF isolation, peak_rss_kb %ld -> %ld)\n",
        size, peak_before, peak_after);
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
  return global_rc;
}
