// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file sloth_rve.cxx
 * \brief Installed-consumer checks for owning and borrowed Host thermal RVE
 * transactions.
 * \author Tommaso Barani
 */
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/equations/Recipes.h"
#include "alouette/problems/ThermalRve.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using alouette::ExecutionKind;
using alouette::Field;
using alouette::FieldResidency;
using alouette::FieldState;
using alouette::HomogenizationKind;
using alouette::SpectralGrid;
using alouette::SpectralModel;

constexpr int kNx = 8;
constexpr int kNy = 8;
constexpr double kDt = 0.125;
constexpr double kTolerance = 2.0e-7;

// MPI_Comm <-> void* conversion at the public opaque communicator boundary.
template <typename Comm>
void* opaqueComm(Comm comm) noexcept {
  if constexpr (std::is_pointer_v<Comm>) {
    return reinterpret_cast<void*>(comm);
  } else {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(comm));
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

void requireNearOn(MPI_Comm comm, double actual, double expected,
                   double tolerance, const char* message) {
  const double local = std::abs(actual - expected);
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm);
  if (!(global <= tolerance)) {
    throw std::runtime_error(message);
  }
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

double fieldError(const Field<double>& a, const Field<double>& b) {
  double error = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    error = std::max(error, std::abs(a.hostData()[i] - b.hostData()[i]));
  }
  return error;
}

void requireFieldEqualOn(MPI_Comm comm, const Field<double>& a,
                         const Field<double>& b, const char* message) {
  const double local = fieldError(a, b);
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm);
  if (!(global <= kTolerance)) {
    throw std::runtime_error(message);
  }
}

template <typename Fn>
void requireThrowsOn(MPI_Comm comm, Fn&& fn, const char* message) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  requireOn(comm, threw, message);
}

std::shared_ptr<SpectralModel> makeModel(bool with_temperature,
                                         bool single_phase) {
  alouette::EquationSystem system("sloth_rve_installed");
  if (!single_phase) {
    system.addField("c", alouette::FieldLayout::Nonconserved);
  }
  system.addField("phi", alouette::FieldLayout::Nonconserved);
  if (with_temperature) {
    system.addInput("T", alouette::FieldLayout::Nonconserved);
  }
  if (!single_phase) {
    system.addEquation(alouette::reactionDiffusion(
        "c", 1.0, 0.0,
        with_temperature ? "0.5*(T-c)" : "0.5*(0.5-c)"));
  }
  system.addEquation(alouette::reactionDiffusion(
      "phi", 1.0, 0.0,
      single_phase && with_temperature ? "0.0*T" : "0.0"));
  return alouette::assembleSpectral(system);
}

struct Fixture {
  Fixture(MPI_Comm comm, bool laminate = false, bool with_temperature = true,
          bool single_phase = false, bool borrowed = false)
      : comm_(comm),
        grid(kNx, kNy, 1.0, 1.0),
        evolution("sloth_rve_evolution", grid, ExecutionKind::Host,
                  opaqueComm(comm)),
        homogenization("sloth_rve_thermal", grid, HomogenizationKind::Thermal,
                       ExecutionKind::Host, opaqueComm(comm)) {
    model = makeModel(with_temperature, single_phase);
    std::vector<std::string> names(model->nFields());
    if (!single_phase) {
      names[model->fieldSlot("c")] = "c";
    }
    names[model->fieldSlot("phi")] = "phi";
    if (with_temperature) {
      names[model->fieldSlot("T")] = "T";
    }
    evolution.setModel(model, names);
    alouette::Parameters integrator;
    integrator.set("dt", kDt);
    evolution.setTimeIntegrator("StabilizedSemiImplicit", integrator);

    std::array<int, 3> shape{};
    std::array<int, 3> offsets{};
    {
      alouette::StabilizedSemiImplicit layout(
          grid, *model, kDt, opaqueComm(comm), alouette::FftKind::R2C,
          ExecutionKind::Host);
      const auto [nx, ny, nz] = layout.localShape();
      shape = {nx, ny, nz};
      offsets = {layout.localX0(), layout.localY0(), layout.localZ0()};
      state = std::make_unique<FieldState>(
          grid, ExecutionKind::Host, nx, ny, nz, layout.localX0(),
          layout.localY0(), layout.localZ0());
    }
    if (borrowed) {
      const std::size_t count =
          static_cast<std::size_t>(shape[0]) *
          static_cast<std::size_t>(shape[1]) *
          static_cast<std::size_t>(shape[2]);
      auto bind_buffer = [&](const std::string& name,
                             const std::shared_ptr<std::vector<double>>& buffer,
                             alouette::FieldAccessMode access) {
        state->bindField(alouette::FieldBinding::contiguous(
            name, buffer->data(), shape, offsets, access,
            alouette::FieldScalarType::Float64, buffer));
      };
      if (!single_phase) {
        c_buffer_ = std::make_shared<std::vector<double>>(count, 0.25);
        bind_buffer("c", c_buffer_, alouette::FieldAccessMode::ReadWrite);
      }
      phi_buffer_ = std::make_shared<std::vector<double>>(count, 0.0);
      for (int k = 0; k < shape[2]; ++k) {
        for (int j = 0; j < shape[1]; ++j) {
          for (int i = 0; i < shape[0]; ++i) {
            const std::size_t index = static_cast<std::size_t>(i) +
                static_cast<std::size_t>(shape[0]) *
                    (static_cast<std::size_t>(j) +
                     static_cast<std::size_t>(shape[1]) *
                         static_cast<std::size_t>(k));
            (*phi_buffer_)[index] =
                laminate && offsets[0] + i >= kNx / 2 ? 1.0 : 0.0;
          }
        }
      }
      bind_buffer("phi", phi_buffer_, alouette::FieldAccessMode::ReadWrite);
      if (with_temperature) {
        t_buffer_ = std::make_shared<std::vector<double>>(count, 0.5);
        bind_buffer("T", t_buffer_, alouette::FieldAccessMode::ReadOnly);
      }
    } else {
      if (!single_phase) {
        state->addField("c", true);
      }
      state->addField("phi", true);
      if (with_temperature) {
        state->addField("T", false);
        fill(state->current("T"), 0.5);
      }
      if (!single_phase) {
        fill(state->current("c"), 0.25);
      }
      const auto& g = state->geometry();
      for (int k = 0; k < g.local_nz; ++k) {
        for (int j = 0; j < g.local_ny; ++j) {
          for (int i = 0; i < g.local_nx; ++i) {
            const int global_i = g.ox0 + i;
            state->current("phi").host(i, j, k) =
                laminate && global_i >= g.nx / 2 ? 1.0 : 0.0;
          }
        }
      }
      state->update();
    }

    homogenization.setPhaseField("phi", 0.0, 1.0);
    homogenization.setScalarMap(
        alouette::homogenization::composite::ScalarMap::Threshold, 2.0, 5.0);
    alouette::Parameters cell_options;
    cell_options.set("max_iter", 300);
    cell_options.set("eta_tol", 1.0e-11);
    homogenization.setSolverParameters(cell_options);
    rve = std::make_unique<alouette::ThermalRve>(
        evolution, homogenization, *state,
        alouette::ExecutionContext(opaqueComm(comm)));
    rve->prepare();
  }

  MPI_Comm comm_;
  SpectralGrid grid;
  std::shared_ptr<SpectralModel> model;
  alouette::SpectralEvolutionProblem evolution;
  alouette::HomogenizationProblem homogenization;
  std::shared_ptr<std::vector<double>> c_buffer_;
  std::shared_ptr<std::vector<double>> phi_buffer_;
  std::shared_ptr<std::vector<double>> t_buffer_;
  std::unique_ptr<FieldState> state;
  std::unique_ptr<alouette::ThermalRve> rve;
};

Field<double> mappedFieldLike(const Field<double>& like, double value) {
  const auto shape = like.shape3();
  Field<double> result("sloth_caller_conductivity", shape[0], shape[1], shape[2],
                       FieldResidency::Host);
  fill(result, value);
  return result;
}

void runTrial(Fixture& fixture, double t, double dt, double temperature,
              int nsub = 1) {
  fixture.rve->beginTrial(dt);
  requireOn(fixture.comm_, fixture.rve->setTrialTemperature(temperature),
            "installed RVE lost its frozen T field");
  fixture.rve->setTrialSubsteps(nsub);
  fixture.rve->advance(t, dt);
  fixture.rve->homogenize(t, dt);
  fixture.rve->accept();
}

const FieldState& acceptedInspection(const Fixture& fixture) {
  return std::as_const(*fixture.rve).acceptedState();
}

void compareAccepted(Fixture& a, Fixture& b) {
  for (const auto& name : {std::string("c"), std::string("phi"),
                           std::string("T")}) {
    requireFieldEqualOn(a.comm_, acceptedInspection(a).current(name),
                        acceptedInspection(b).current(name),
                        "retry and clean accepted fields differ");
  }
  const auto& ta = a.rve->acceptedEffectiveTensor();
  const auto& tb = b.rve->acceptedEffectiveTensor();
  requireOn(a.comm_, ta.size() == tb.size(), "accepted tensor sizes differ");
  for (std::size_t i = 0; i < ta.size(); ++i) {
    requireNearOn(a.comm_, ta[i], tb[i], kTolerance,
                  "retry and clean accepted tensors differ");
  }
}

void transactionSuite(MPI_Comm comm) {
  Fixture retried(comm);
  Fixture clean(comm);
  const std::size_t plans = retried.rve->planCreationCount();
  requireOn(comm, plans > 0, "RVE preparation created no plan-owning objects");

  const auto accepted_c = snapshot(acceptedInspection(retried).current("c"));
  const auto accepted_phi = snapshot(acceptedInspection(retried).current("phi"));
  const auto accepted_t = snapshot(acceptedInspection(retried).current("T"));
  retried.rve->beginTrial(kDt);
  requireOn(comm, retried.rve->setTrialTemperature(0.75),
            "optional T was not found in the transaction fixture");
  retried.rve->setTrialSubsteps(2);
  retried.rve->advance(0.0, kDt);
  retried.rve->homogenize(0.0, kDt);
  requireOn(comm, retried.rve->trialEffectiveTensor().size() == 9,
            "successful trial did not produce a thermal tensor");
  requireNearOn(comm, retried.rve->acceptedTime(), 0.0, 0.0,
                "accepted micro clock moved during a trial");
  requireNearOn(comm, retried.rve->trialTime(), kDt, 1.0e-15,
                "trial micro clock did not advance");
  requireOn(comm,
            snapshot(acceptedInspection(retried).current("c")) == accepted_c &&
                snapshot(acceptedInspection(retried).current("phi")) ==
                    accepted_phi &&
                snapshot(acceptedInspection(retried).current("T")) == accepted_t &&
                retried.rve->acceptedEffectiveTensor().empty(),
            "accepted state changed before commit");
  requireOn(comm, retried.rve->planCreationCount() == plans,
            "temperature-only trial rebuilt a plan");
  retried.rve->discard();
  requireOn(comm,
            snapshot(acceptedInspection(retried).current("c")) == accepted_c &&
                snapshot(acceptedInspection(retried).current("phi")) ==
                    accepted_phi &&
                snapshot(acceptedInspection(retried).current("T")) == accepted_t,
            "reject did not preserve accepted fields");
  requireOn(comm, retried.rve->planCreationCount() == plans,
            "reject rebuilt a plan");
  requireNearOn(comm, retried.rve->acceptedTime(), 0.0, 0.0,
                "reject did not restore the accepted micro clock");

  constexpr double retry_dt = 0.0625;
  runTrial(clean, 0.0, retry_dt, 0.75, 1);
  runTrial(retried, 0.0, retry_dt, 0.75, 1);
  compareAccepted(retried, clean);
  requireNearOn(comm, retried.rve->acceptedEffectiveTensor()[0], 2.0,
                kTolerance, "homogeneous phase-0 conductivity is not analytic");
  requireNearOn(comm, retried.rve->acceptedEffectiveTensor()[4], 2.0,
                kTolerance, "homogeneous yy conductivity is not analytic");

  runTrial(clean, retry_dt, kDt, 0.5, 2);
  runTrial(retried, retry_dt, kDt, 0.5, 2);
  compareAccepted(retried, clean);

  const auto before_stale_tensor = retried.rve->acceptedEffectiveTensor();
  const auto before_stale_c =
      snapshot(acceptedInspection(retried).current("c"));
  retried.rve->beginTrial(kDt);
  bool stale_accept_refused = false;
  try {
    retried.rve->accept();
  } catch (const std::exception&) {
    stale_accept_refused = true;
  }
  requireOn(comm, stale_accept_refused,
            "trial without homogenization was accepted");
  requireOn(comm,
            retried.rve->acceptedEffectiveTensor() == before_stale_tensor &&
                snapshot(acceptedInspection(retried).current("c")) ==
                    before_stale_c,
            "stale trial acceptance changed accepted state");
  retried.rve->discard();

  {
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    if (size > 1) {
      retried.rve->beginTrial(kDt);
      const int before_substeps = retried.evolution.solver().substeps();
      bool mismatch_refused = false;
      try {
        retried.evolution.setTrialSubsteps(before_substeps + 1 + rank);
      } catch (const std::exception&) {
        mismatch_refused = true;
      }
      requireOn(comm, mismatch_refused,
                "rank-disagreeing substeps were not rejected");
      requireOn(comm,
                retried.evolution.solver().substeps() == before_substeps,
                "rejected substep mismatch mutated a matching rank");
      retried.rve->discard();
    }
  }

  const auto accepted_tensor = retried.rve->acceptedEffectiveTensor();
  retried.rve->beginTrial(kDt);
  auto caller = mappedFieldLike(
      std::as_const(*retried.rve).trialState().current("phi"), 7.0);
  retried.rve->setTrialConductivity(caller);
  retried.rve->homogenize(retry_dt + kDt, kDt);
  requireNearOn(comm, retried.rve->trialEffectiveTensor()[0], 7.0,
                kTolerance, "caller conductivity mapping was not used");
  requireOn(comm, retried.rve->acceptedEffectiveTensor() == accepted_tensor,
            "caller mapping published before commit");
  retried.rve->discard();
  requireOn(comm, retried.rve->acceptedEffectiveTensor() == accepted_tensor,
            "caller mapping reject changed accepted properties");

  for (auto* fixture : {&clean, &retried}) {
    fixture->rve->beginTrial(kDt);
    auto mapped = mappedFieldLike(
        std::as_const(*fixture->rve).trialState().current("phi"), 7.0);
    fixture->rve->setTrialConductivity(mapped);
    fixture->rve->homogenize(retry_dt + kDt, kDt);
    fixture->rve->accept();
  }
  compareAccepted(retried, clean);
  requireNearOn(comm, retried.rve->acceptedEffectiveTensor()[0], 7.0,
                kTolerance, "accepted caller conductivity was not retained");

  retried.rve->beginTrial(kDt);
  auto bad = mappedFieldLike(
      std::as_const(*retried.rve).trialState().current("phi"), 7.0);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  if (rank == 0 && bad.size() > 0) {
    bad.host(0, 0, 0) = std::numeric_limits<double>::quiet_NaN();
  }
  retried.rve->setTrialConductivity(bad);
  bool failed = false;
  try {
    retried.rve->homogenize(retry_dt + 2.0 * kDt, kDt);
  } catch (const std::exception&) {
    failed = true;
  }
  requireOn(comm, failed, "rank-local conductivity failure was not coordinated");
  requireOn(comm, retried.rve->trialFailed(),
            "failed trial was not marked discardable");
  bool accept_refused = false;
  try {
    retried.rve->accept();
  } catch (const std::exception&) {
    accept_refused = true;
  }
  requireOn(comm, accept_refused,
            "failed trial published accepted state");
  retried.rve->discard();
  requireOn(comm, !retried.rve->trialFailed(),
            "discard did not clear the failed-trial marker");

  runTrial(clean, retry_dt + 2.0 * kDt, 0.5 * kDt, 0.625, 1);
  runTrial(retried, retry_dt + 2.0 * kDt, 0.5 * kDt, 0.625, 1);
  compareAccepted(retried, clean);
  requireOn(comm, retried.rve->planCreationCount() == plans,
            "retry or failure recovery rebuilt a plan");
}

void borrowedRetrySuite(MPI_Comm comm) {
  Fixture owned(comm);
  Fixture borrowed(comm, false, true, false, true);
  requireOn(comm, borrowed.rve->bindingReport().direct_fields > 0,
            "borrowed FIELD-1 bindings were not validated");

  const auto initial_c = *borrowed.c_buffer_;
  const auto initial_phi = *borrowed.phi_buffer_;
  const auto initial_t = *borrowed.t_buffer_;
  borrowed.rve->beginTrial(kDt);
  requireOn(comm, borrowed.rve->setTrialTemperature(0.75),
            "borrowed trial lost frozen T");
  borrowed.rve->setTrialSubsteps(2);
  borrowed.rve->advance(0.0, kDt);
  borrowed.rve->homogenize(0.0, kDt);
  requireOn(comm,
            *borrowed.c_buffer_ == initial_c &&
                *borrowed.phi_buffer_ == initial_phi &&
                *borrowed.t_buffer_ == initial_t,
            "borrowed accepted buffers changed before commit");
  requireOn(comm,
            borrowed.rve->transferReport().copy_calls > 0 &&
                borrowed.rve->transferReport().bytes_staged > 0,
            "borrowed rollback staging was not reported");
  borrowed.rve->discard();
  requireOn(comm,
            *borrowed.c_buffer_ == initial_c &&
                *borrowed.phi_buffer_ == initial_phi &&
                *borrowed.t_buffer_ == initial_t,
            "borrowed reject changed caller buffers");

  constexpr double retry_dt = 0.0625;
  runTrial(owned, 0.0, retry_dt, 0.75, 1);
  runTrial(borrowed, 0.0, retry_dt, 0.75, 1);
  compareAccepted(owned, borrowed);
  requireOn(comm, *borrowed.t_buffer_ == initial_t,
            "accept wrote a frozen borrowed field");

  const auto& typed = borrowed.rve->acceptedConductivityResult();
  requireOn(comm,
            typed.converged && typed.values.has_value() &&
                typed.kind == alouette::homogenization::TensorKind::Secant &&
                typed.columns[0].converged && typed.columns[1].converged &&
                typed.iterations > 0,
            "typed conductivity evidence is incomplete");
  requireNearOn(comm, typed(0, 0), 2.0, kTolerance,
                "typed homogeneous conductivity mismatch");

  borrowed.rve->beginTrial(kDt);
  requireOn(comm, borrowed.rve->setTrialTemperature(0.875),
            "borrowed validation trial lost T");
  borrowed.rve->advance(retry_dt, kDt);
  borrowed.rve->homogenize(retry_dt, kDt);
  const auto before_c = *borrowed.c_buffer_;
  const auto before_phi = *borrowed.phi_buffer_;
  const auto before_t = *borrowed.t_buffer_;
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  auto valid_binding = borrowed.state->binding("c");
  if (rank == 0) {
    auto invalid_binding = valid_binding;
    invalid_binding.access = alouette::FieldAccessMode::ReadOnly;
    borrowed.state->rebindField(invalid_binding);
  }
  bool accept_refused = false;
  try {
    borrowed.rve->accept();
  } catch (const std::exception&) {
    accept_refused = true;
  }
  requireOn(comm, accept_refused,
            "rank-local binding validation error was not coordinated");
  requireOn(comm,
            *borrowed.c_buffer_ == before_c &&
                *borrowed.phi_buffer_ == before_phi &&
                *borrowed.t_buffer_ == before_t,
            "refused publication partially changed borrowed buffers");
  if (rank == 0) {
    borrowed.state->rebindField(valid_binding);
  }
  borrowed.rve->discard();

  runTrial(owned, retry_dt, kDt, 0.875, 1);
  runTrial(borrowed, retry_dt, kDt, 0.875, 1);
  compareAccepted(owned, borrowed);
  requireOn(comm, *borrowed.t_buffer_ == initial_t,
            "borrowed retry published frozen T");
}

void mixedOwnershipSuite(MPI_Comm comm) {
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (size < 2) {
    return;
  }
  bool refused = false;
  try {
    Fixture mixed(comm, false, true, false, rank == 0);
  } catch (const std::exception&) {
    refused = true;
  }
  requireOn(comm, refused,
            "mixed rank ownership was not refused collectively");
}

void laminateSuite(MPI_Comm comm) {
  Fixture laminate(comm, true);
  laminate.rve->beginTrial(kDt);
  laminate.rve->homogenize(0.0, kDt);
  const auto& tensor = laminate.rve->trialEffectiveTensor();
  requireNearOn(comm, tensor[0], 20.0 / 7.0, 2.0e-5,
                "laminate series conductivity mismatch");
  requireNearOn(comm, tensor[4], 3.5, 2.0e-5,
                "laminate parallel conductivity mismatch");
  laminate.rve->discard();
}

void slothLikeSuite(MPI_Comm comm) {
  Fixture fixture(comm, false, true, true);
  fixture.rve->beginTrial(kDt);
  requireOn(comm, fixture.rve->setTrialTemperature(0.75),
            "SLOTH-style frozen T slot was not bound by name");
  fixture.rve->setTrialSubsteps(3);
  fixture.rve->advance(0.0, kDt);
  auto caller = mappedFieldLike(
      std::as_const(*fixture.rve).trialState().current("phi"), 7.0);
  fixture.rve->setTrialConductivity(caller);
  fixture.rve->homogenize(0.0, kDt);
  fixture.rve->accept();
  requireNearOn(comm, fixture.rve->acceptedEffectiveTensor()[0], 7.0,
                kTolerance, "SLOTH-style caller mapping or substeps failed");
}

void optionalTemperatureAndFrozenSuite(MPI_Comm comm) {
  Fixture fixture(comm, false, false, true);
  fixture.rve->beginTrial(kDt);
  requireOn(comm, !fixture.rve->setTrialTemperature(123.0),
            "absent optional T was not a no-op");
  fixture.rve->setTrialSubsteps(2);
  fixture.rve->homogenize(0.0, 0.0);
  fixture.rve->accept();
  requireNearOn(comm, fixture.rve->acceptedEffectiveTensor()[0], 2.0,
                kTolerance, "frozen microstructure changed conductivity");
}

void frozenInputSuite(MPI_Comm comm) {
  Fixture fixture(comm);
  const auto accepted_phi =
      snapshot(acceptedInspection(fixture).current("phi"));

  fixture.rve->beginTrial(kDt);
  requireOn(comm, fixture.rve->setTrialTemperature(0.75),
            "frozen T was not settable in a trial");
  fixture.rve->advance(0.0, kDt);
  const auto evolved_phi =
      snapshot(std::as_const(*fixture.rve).trialState().current("phi"));
  requireOn(comm, fixture.rve->trialState().current("phi").binding().access ==
                      alouette::FieldAccessMode::ReadOnly,
            "trial inspection exported a writable phase alias");
  requireOn(comm, !fixture.rve->setTrialTemperature(0.5, "missing"),
            "absent field was not a no-op");

  // The temperature setter is frozen-only: evolved fields are refused
  // collectively, and a refused setter leaves the evolved working state
  // untouched.
  requireThrowsOn(comm, [&] { fixture.rve->setTrialTemperature(0.9, "phi"); },
                  "evolved phi overwrite via the temperature setter was not "
                  "refused");
  requireThrowsOn(comm, [&] { fixture.rve->setTrialTemperature(0.9, "c"); },
                  "evolved c overwrite via the temperature setter was not "
                  "refused");
  requireThrowsOn(
      comm,
      [&] {
        fixture.rve->setTrialTemperature(
            std::numeric_limits<double>::quiet_NaN());
      },
      "non-finite temperature was not refused");
  requireOn(comm,
            snapshot(std::as_const(*fixture.rve).trialState().current("phi")) ==
                evolved_phi,
            "a refused temperature setter mutated the evolved working phi");
  requireOn(comm,
            snapshot(acceptedInspection(fixture).current("phi")) ==
                accepted_phi,
            "a refused temperature setter mutated the accepted phi");
  fixture.rve->discard();
}

void invalidationSuite(MPI_Comm comm) {
  Fixture fixture(comm);
  runTrial(fixture, 0.0, kDt, 0.75, 1);
  const auto accepted_tensor = fixture.rve->acceptedEffectiveTensor();
  requireOn(comm, accepted_tensor.size() == 9,
            "baseline trial produced no accepted tensor");

  // A frozen-input change after homogenize invalidates the pending result:
  // accept is refused until homogenize runs again.
  fixture.rve->beginTrial(kDt);
  fixture.rve->homogenize(kDt, kDt);
  requireOn(comm, fixture.rve->trialEffectiveTensor().size() == 9,
            "pending tensor missing before the input change");
  requireOn(comm, fixture.rve->setTrialTemperature(0.9),
            "frozen T update failed");
  requireThrowsOn(comm, [&] { fixture.rve->accept(); },
                  "accept after a frozen-input change was not refused");
  requireOn(comm, fixture.rve->acceptedEffectiveTensor() == accepted_tensor,
            "refused accept changed the accepted tensor");
  fixture.rve->discard();

  // A fresh trial must not present the previous accepted tensor as its own
  // pending result before homogenize runs.
  fixture.rve->beginTrial(kDt);
  bool stale_presented = false;
  try {
    stale_presented = fixture.rve->trialEffectiveTensor() == accepted_tensor;
  } catch (const std::exception&) {
    stale_presented = false;
  }
  requireOn(comm, !stale_presented,
            "a fresh trial presented the previous tensor as pending");
  fixture.rve->discard();

  // Rank-zero-only NaN conductivity after advance: every rank must throw, the
  // pre-failure pending result must not stay readable, and the next trial
  // must match an untouched reference.
  Fixture retried(comm);
  Fixture clean(comm);
  runTrial(retried, 0.0, kDt, 0.75, 1);
  runTrial(clean, 0.0, kDt, 0.75, 1);
  const auto accepted_before = retried.rve->acceptedEffectiveTensor();

  retried.rve->beginTrial(kDt);
  requireOn(comm, retried.rve->setTrialTemperature(0.875),
            "frozen T update failed");
  retried.rve->advance(kDt, kDt);
  auto good = mappedFieldLike(
      std::as_const(*retried.rve).trialState().current("phi"), 7.0);
  retried.rve->setTrialConductivity(good);
  retried.rve->homogenize(kDt, kDt);
  requireNearOn(comm, retried.rve->trialEffectiveTensor()[0], 7.0, kTolerance,
                "pending caller conductivity missing before the failure");

  auto bad = mappedFieldLike(
      std::as_const(*retried.rve).trialState().current("phi"), 7.0);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  if (rank == 0 && bad.size() > 0) {
    bad.host(0, 0, 0) = std::numeric_limits<double>::quiet_NaN();
  }
  retried.rve->setTrialConductivity(bad);
  requireThrowsOn(comm, [&] { retried.rve->homogenize(kDt, kDt); },
                  "rank-zero-only NaN homogenize after advance was not refused "
                  "on every rank");
  requireOn(comm, retried.rve->trialFailed(),
            "failed homogenize did not mark the trial failed");
  bool stale_after_failure = false;
  try {
    const auto& pending = retried.rve->trialEffectiveTensor();
    stale_after_failure =
        pending.size() == 9 && std::abs(pending[0] - 7.0) <= kTolerance;
  } catch (const std::exception&) {
    stale_after_failure = false;
  }
  requireOn(comm, !stale_after_failure,
            "failed homogenize left the pre-failure tensor readable as pending");
  requireThrowsOn(comm, [&] { retried.rve->accept(); },
                  "failed trial was accepted");
  requireOn(comm, retried.rve->acceptedEffectiveTensor() == accepted_before,
            "failed trial changed the accepted tensor");
  retried.rve->discard();
  requireOn(comm, !retried.rve->trialFailed(),
            "discard did not clear the failed-trial marker");

  runTrial(retried, kDt, kDt, 0.875, 1);
  runTrial(clean, kDt, kDt, 0.875, 1);
  compareAccepted(retried, clean);
}

void zeroDurationSuite(MPI_Comm comm) {
  Fixture fixture(comm);
  const std::size_t plans = fixture.rve->planCreationCount();
  const auto accepted_c = snapshot(acceptedInspection(fixture).current("c"));
  const auto accepted_phi =
      snapshot(acceptedInspection(fixture).current("phi"));
  const auto accepted_t = snapshot(acceptedInspection(fixture).current("T"));

  // A zero-duration trial homogenizes the frozen working state without
  // evolution and without moving the micro clock.
  fixture.rve->beginTrial(0.0);
  requireOn(comm,
            fixture.rve->trialActive() && fixture.rve->zeroDurationTrial(),
            "zero-duration trial did not start");
  requireOn(comm, fixture.rve->setTrialTemperature(0.9),
            "frozen T update failed in a zero-duration trial");
  const auto report = fixture.rve->homogenize(0.0, 0.0);
  requireOn(comm, report.converged,
            "zero-duration homogenize did not converge");
  requireOn(comm, fixture.rve->trialEffectiveTensor().size() == 9,
            "zero-duration homogenize produced no tensor");
  requireNearOn(comm, fixture.rve->trialEffectiveTensor()[0], 2.0, kTolerance,
                "zero-duration tensor mismatch");
  requireOn(comm, fixture.rve->trialTime() == fixture.rve->acceptedTime(),
            "zero-duration trial moved the micro clock");
  fixture.rve->accept();
  requireOn(comm, !fixture.rve->trialActive(),
            "zero-duration accept left the trial active");
  requireNearOn(comm, fixture.rve->acceptedEffectiveTensor()[0], 2.0,
                kTolerance, "zero-duration accept did not publish the tensor");
  requireNearOn(comm, fixture.rve->acceptedTime(), 0.0, 0.0,
                "zero-duration accept moved the accepted micro clock");
  requireOn(comm,
            snapshot(acceptedInspection(fixture).current("c")) == accepted_c &&
                snapshot(acceptedInspection(fixture).current("phi")) ==
                    accepted_phi &&
                snapshot(acceptedInspection(fixture).current("T")) == accepted_t,
            "zero-duration accept changed accepted fields");
  requireOn(comm, fixture.rve->planCreationCount() == plans,
            "zero-duration trial rebuilt a plan");

  // advance and substeps are refused in a zero-duration trial, on every rank.
  fixture.rve->beginTrial(0.0);
  requireThrowsOn(comm, [&] { fixture.rve->advance(0.0, kDt); },
                  "advance in a zero-duration trial was not refused");
  requireOn(comm, fixture.rve->trialFailed(),
            "refused advance did not mark the trial failed");
  fixture.rve->discard();

  fixture.rve->beginTrial(0.0);
  requireThrowsOn(comm, [&] { fixture.rve->setTrialSubsteps(2); },
                  "substeps in a zero-duration trial were not refused");
  fixture.rve->discard();

  // Negative and non-finite durations are refused collectively.
  requireThrowsOn(comm, [&] { fixture.rve->beginTrial(-kDt); },
                  "negative trial dt was not refused");
  requireThrowsOn(
      comm,
      [&] {
        fixture.rve->beginTrial(std::numeric_limits<double>::quiet_NaN());
      },
      "non-finite trial dt was not refused");
  requireOn(comm, !fixture.rve->trialActive(),
            "refused beginTrial left a trial active");
}

double isolatedTrial(double temperature) {
  Fixture fixture(MPI_COMM_SELF);
  runTrial(fixture, 0.0, kDt, temperature, 2);
  return acceptedInspection(fixture).current("c").host(0, 0, 0);
}

}  // namespace

/**
 * \brief Run installed Host RVE transaction and MPI isolation checks.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return Zero on success, nonzero on failure.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int rc = 0;
  try {
    transactionSuite(MPI_COMM_WORLD);
    borrowedRetrySuite(MPI_COMM_WORLD);
    mixedOwnershipSuite(MPI_COMM_WORLD);
    laminateSuite(MPI_COMM_WORLD);
    slothLikeSuite(MPI_COMM_WORLD);
    optionalTemperatureAndFrozenSuite(MPI_COMM_WORLD);
    frozenInputSuite(MPI_COMM_WORLD);
    invalidationSuite(MPI_COMM_WORLD);
    zeroDurationSuite(MPI_COMM_WORLD);

    if (rank == 0) {
      (void)isolatedTrial(0.75);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double first = isolatedTrial(0.5 + 0.125 * rank);
    const double second = isolatedTrial(0.625 + 0.125 * rank);
    requireOn(MPI_COMM_WORLD, std::isfinite(first) && std::isfinite(second),
              "independent MPI_COMM_SELF RVE produced non-finite state");
    if (size > 1) {
      requireOn(MPI_COMM_WORLD, first != second,
                "independent RVE inputs did not produce distinct trajectories");
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, error.what());
    rc = 1;
  }
  int global_rc = 0;
  MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0 && global_rc == 0) {
    std::printf("PASS: sloth_rve (np=%d, owning/borrowed Host retries, frozen "
                "inputs, caller mapping, typed tensors, substeps, "
                "MPI_COMM_SELF isolation)\n",
                size);
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
  return global_rc;
}
