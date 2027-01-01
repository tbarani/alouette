// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_problem.cxx
 * \brief Verify equation field binding, transactional coupling, and SSI restart.
 * \author Tommaso Barani
 */
#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/equations/Recipes.h"
#include "alouette/physics/PhysicsPlugin.h"
#include "alouette/problems/Coupling.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

#include <mpi.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using alouette::ExecutionKind;
using alouette::Field;
using alouette::FieldState;
using alouette::SolveReport;
using alouette::SpectralEvolutionProblem;
using alouette::SpectralGrid;

constexpr double dt = 0.125;
constexpr double tolerance = 2.e-12;
constexpr double bias = 0.0625;
const SpectralGrid grid(13, 11, 2.0, 3.0);

void requireAll(bool pass, const char* message) {
  int local = pass, global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  if (!global) {
    throw std::runtime_error(message);
  }
}

template <class Fn>
void refuse(Fn&& fn, const char* expected) {
  bool rejected = false;
  try {
    fn();
  } catch (const std::runtime_error& e) {
    rejected = std::string(e.what()).find(expected) != std::string::npos;
    if (!rejected) {
      std::fprintf(stderr, "expected %s, got %s\n", expected, e.what());
    }
  }
  requireAll(rejected, expected);
}

Field<double> hostBuffer(const Field<double>& field) {
  const auto [nx, ny, nz] = field.shape3();
  return Field<double>("test_host", nx, ny, nz);
}

void fill(Field<double>& field, double value) {
  auto host = hostBuffer(field);
  std::fill_n(host.hostData(), host.size(), value);
  field.copyFrom(host);
}

bool matches(const Field<double>& field, double value, double tol) {
  auto host = hostBuffer(field);
  host.copyFrom(field);
  return std::all_of(host.hostData(), host.hostData() + host.size(), [&](double x) {
    return std::abs(x - value) <= tol;
  });
}

double fieldError(const Field<double>& a, const Field<double>& b) {
  auto ha = hostBuffer(a);
  auto hb = hostBuffer(b);
  ha.copyFrom(a);
  hb.copyFrom(b);
  double error = 0.0;
  for (std::size_t i = 0; i < ha.size(); ++i) {
    const double diff = std::abs(ha.hostData()[i] - hb.hostData()[i]);
    error = std::isfinite(diff) ? std::max(error, diff) :
                                  std::numeric_limits<double>::infinity();
  }
  double global = 0.0;
  MPI_Allreduce(&error, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

std::uint64_t inputHash(const Field<double>& field) {
  auto host = hostBuffer(field);
  host.copyFrom(field);
  std::uint64_t hash = 14695981039346656037ull;
  for (std::size_t i = 0; i < host.size(); ++i) {
    hash = (hash ^ std::bit_cast<std::uint64_t>(host.hostData()[i])) * 1099511628211ull;
  }
  return hash;
}

std::shared_ptr<alouette::SpectralModel> model(std::string rate = "T + b - u*u") {
  using alouette::FieldLayout;
  alouette::EquationSystem system("problem_reaction");
  system.addField("u", FieldLayout::Conserved);
  system.addInput("T", FieldLayout::Nonconserved);
  system.addInput("b", FieldLayout::Nonconserved);
  system.addEquation(alouette::reactionDiffusion("u", 1.0, 0.5, std::move(rate)));
  return alouette::assembleSpectral(system);
}

struct Fixture {
  std::shared_ptr<alouette::SpectralModel> physics;
  SpectralEvolutionProblem problem;
  std::unique_ptr<FieldState> state;

  Fixture(ExecutionKind exec, bool abm, bool swap_inputs = false,
          std::string rate = "T + b - u*u", void* comm = nullptr)
      : physics(model(std::move(rate))), problem("spectral", grid, exec, comm) {
    std::vector<std::string> names(physics->nFields());
    names[physics->fieldSlot("u")] = "result";
    names[physics->fieldSlot("T")] = swap_inputs ? "fixed" : "forcing";
    names[physics->fieldSlot("b")] = swap_inputs ? "forcing" : "fixed";
    problem.setModel(physics, names);
    alouette::Parameters options;
    options.set("dt", dt);
    if (abm) {
      options.set("order", 3);
      options.set("correctors", 1);
    }
    problem.setTimeIntegrator(abm ? "AdamsBashforthMoulton" : "StabilizedSemiImplicit",
                              options);
    const alouette::StabilizedSemiImplicit layout(grid, *physics, dt, comm,
                                                  alouette::FftKind::R2C, exec);
    const auto [nx, ny, nz] = layout.localShape();
    state = std::make_unique<FieldState>(grid, exec, nx, ny, nz, layout.localX0(),
                                         layout.localY0(), layout.localZ0());
    state->addField("result");
    state->addField("forcing", false);
    state->addField("fixed", false);
    fill(state->current("result"), 0.5);
    fill(state->current("forcing"), 0.25);
    fill(state->current("fixed"), bias);
    state->update();
    problem.initialize(*state);
  }
};

class Forcing final : public alouette::Problem {
 public:
  int fail_rank{-1};
  void setValue(const FieldState& state, double value) {
    const auto [nx, ny, nz] = state.localShape();
    if (!value_) {
      value_.emplace("resident_forcing", nx, ny, nz, state.residency());
    }
    fill(*value_, value);
  }
  std::string name() const override { return "forcing_driver"; }
  std::vector<std::string> reads() const override { return {}; }
  std::vector<std::string> writes() const override { return {"forcing"}; }
  SolveReport solve(FieldState& state, double, double) override {
    state.current("forcing").copyFrom(*value_);
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == fail_rank) {
      throw std::runtime_error("injected post-spectral failure");
    }
    SolveReport report;
    report.converged = true;
    return report;
  }

 private:
  std::optional<Field<double>> value_;
};

void inputLayout(ExecutionKind exec, int rank, int size) {
  Fixture f(exec, false);
  const auto read = f.problem.reads();
  requireAll(read.size() == 3 && std::find(read.begin(), read.end(), "forcing") != read.end() &&
                 f.problem.writes() == std::vector<std::string>{"result"},
             "binding reads and writes");
  const auto g = f.state->geometry();
  const bool corrupt = rank == size - 1;
  const SpectralGrid bad_grid(grid.Nx, grid.Ny, corrupt && size == 1 ? 2.5 : grid.Lx, grid.Ly);
  int wrong_y = g.oy0;
  int wrong_x = g.ox0;
  if (corrupt && size > 1 && g.local_ny < g.ny) {
    wrong_y = g.oy0 == 0 ? 1 : 0;
  } else if (corrupt && size > 1) {
    wrong_x = g.ox0 == 0 ? 1 : 0;
  }
  FieldState bad(bad_grid, exec, g.local_nx, g.local_ny, g.local_nz, wrong_x, wrong_y, g.oz0);
  for (const auto& name : read) {
    bad.addField(name);
    fill(bad.current(name), 17.0);
  }
  refuse([&] { f.problem.solve(bad, 0.0, dt); }, "geometry/layout mismatch");
  requireAll(matches(bad.current("result"), 17.0, 0.0) && f.problem.solver().time() == 0.0,
             "layout refusal before mutation");
  if (exec == ExecutionKind::Device) {
    const auto check_lease = [&] {
      refuse([&] { f.problem.solve(*f.state, 0.0, dt); }, "host staging lease is active");
    };
    if (corrupt) {
      const auto input_lease = f.state->current("result").readHost();
      check_lease();
    } else {
      check_lease();
    }
  }
  if (size > 1) {
    alouette::StaggeredCoupling mismatched(reinterpret_cast<void*>(MPI_COMM_SELF));
    mismatched.addProblem(f.problem);
    refuse([&] { mismatched.execute(*f.state, 0.0, dt); }, "communicator mismatch");
    refuse([&] { mismatched.initialize(*f.state); }, "communicator mismatch");
    MPI_Comm subcomm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, rank, 0, &subcomm);
    {
      // Opaque MPI_Comm boundary; each disjoint group uses a different input.
      auto* opaque = reinterpret_cast<void*>(subcomm);
      Fixture isolated(exec, false, false, "T + b - u*u", opaque);
      alouette::StaggeredCoupling subgroup(opaque);
      subgroup.addProblem(isolated.problem);
      const double input = 0.25 + 0.125 * rank;
      fill(isolated.state->current("forcing"), input);
      const auto isolated_report = subgroup.execute(*isolated.state, 0.0, dt);
      requireAll(isolated_report.converged &&
                     matches(isolated.state->current("result"),
                             0.5 + dt * (input + bias - 0.25), tolerance),
                 "disjoint rank groups advance independently");
    }
    MPI_Comm_free(&subcomm);
  }
  const auto report = f.problem.solve(*f.state, 0.0, dt);
  requireAll(!report.metrics.contains("lyapunov") &&
                 matches(f.state->current("result"), 0.5 + dt * bias, tolerance) &&
                 matches(f.state->current("fixed"), bias, 0.0) &&
                 matches(f.state->current("forcing"), 0.25, 0.0),
             "uniform SSI oracle; no energy; read-only slots unchanged");
}

void trialRetry(ExecutionKind exec, int size) {
  Fixture retried(exec, true), clean(exec, true);
  auto fixed = hostBuffer(retried.state->current("fixed"));
  const auto& g = retried.state->geometry();
  for (int j = 0; j < g.local_ny; ++j) {
    for (int i = 0; i < g.local_nx; ++i) {
      fixed.host(i, j) = bias + 0.01 * std::cos(2.0 * std::numbers::pi * (j + g.oy0) / g.ny);
    }
  }
  retried.state->current("fixed").copyFrom(fixed);
  clean.state->current("fixed").copyFrom(fixed);
  const auto fixed_hash = inputHash(retried.state->current("fixed"));
  Forcing forcing;
  alouette::PicardCoupling picard(nullptr, 5, tolerance);
  picard.addProblem(retried.problem);
  picard.addProblem(forcing);
  int outputs = 0;
  retried.problem.addPostProcessing(std::make_unique<alouette::FunctionPostProcessing>(
      "count", [&](const FieldState&, double, double, const alouette::Parameters&) { ++outputs; }));
  double t = 0.0;
  for (int step = 0; step < 3; ++step) {
    const double input = 0.25 + 0.0625 * step;
    forcing.setValue(*retried.state, input);
    fill(clean.state->current("forcing"), input);
    clean.problem.solve(*clean.state, t, dt);
    const auto before = alouette::fieldTransfers();
    const auto accepted = picard.execute(*retried.state, t, dt);
    const auto after = alouette::fieldTransfers();
    requireAll(after.host_to_device_calls == before.host_to_device_calls &&
                   after.device_to_host_calls == before.device_to_host_calls,
               "trial native Field copies do not stage bulk state or history");
    requireAll(accepted.converged && accepted.iterations >= 2 && accepted.residual < tolerance,
               "Picard accepted one physical step using latest inputs");
    t += dt;
    picard.executePostProcessings(*retried.state, t, dt);
    requireAll(fieldError(retried.state->current("result"), clean.state->current("result")) <
                   tolerance,
               "Picard does not advance evolved fields or ABM history on every sweep");
  }
  constexpr double accepted_forcing = 0.375;
  forcing.setValue(*retried.state, 0.75);
  forcing.fail_rank = size - 1;
  const auto before_failure = alouette::fieldTransfers();
  refuse([&] { picard.execute(*retried.state, t, 0.5 * dt); }, "injected post-spectral failure");
  const auto after_failure = alouette::fieldTransfers();
  requireAll(after_failure.host_to_device_calls == before_failure.host_to_device_calls &&
                 after_failure.device_to_host_calls == before_failure.device_to_host_calls,
             "rollback native Field copies do not stage bulk state or history");
  forcing.fail_rank = -1;
  alouette::PicardCoupling short_picard(nullptr, 1, tolerance);
  short_picard.addProblem(retried.problem);
  short_picard.addProblem(forcing);
  refuse([&] { short_picard.execute(*retried.state, t, 0.5 * dt); }, "failed to converge");
  const double rollback_error =
      fieldError(retried.state->current("result"), clean.state->current("result"));
  requireAll(retried.problem.solver().time() == t && retried.problem.solver().dt() == dt &&
                 retried.problem.lastReport().metrics.get<double>("time") == t &&
                 matches(retried.state->current("forcing"), accepted_forcing, 0.0) &&
                 inputHash(retried.state->current("fixed")) == fixed_hash && outputs == 3 &&
                 rollback_error < tolerance,
             "failure and nonconvergence restore fields, report and clock without output");
  double max_error = 0.0;
  for (int k = 0; k < 2; ++k) {
    const double input = 0.5 + k * 0.0625;
    forcing.setValue(*retried.state, input);
    fill(clean.state->current("forcing"), input);
    clean.problem.solve(*clean.state, t, dt);
    const auto accepted = picard.execute(*retried.state, t, dt);
    t += dt;
    picard.executePostProcessings(*retried.state, t, dt);
    max_error = std::max(max_error, fieldError(retried.state->current("result"),
                                               clean.state->current("result")));
    requireAll(accepted.converged && accepted.residual < tolerance &&
                   max_error < tolerance && retried.problem.solver().time() == t &&
                   outputs == 4 + k && inputHash(retried.state->current("fixed")) == fixed_hash,
               "two accepted retry steps match clean ABM history and output count");
  }
  std::printf("trial_retry: max_error=%.3e, accepted_outputs=%d\n", max_error, outputs);
}

void problemRestart(ExecutionKind exec, const std::string& path, int rank) {
  Fixture uninterrupted(exec, false), resumed(exec, false), wrong(exec, false, true),
      abm(exec, true), wrong_physics(exec, false, false, "T + b - 2*u*u");
  double t = 0.0;
  constexpr double h = 0.0625;
  for (int k = 0; k < 3; ++k) {
    uninterrupted.problem.solve(*uninterrupted.state, t, h);
    t += h;
    uninterrupted.state->update();
  }
  uninterrupted.problem.saveStateCheckpoint(path, *uninterrupted.state);
  refuse([&] { wrong.problem.loadStateCheckpoint(path, *wrong.state); }, "identity mismatch");
  refuse([&] { wrong_physics.problem.loadStateCheckpoint(path, *wrong_physics.state); },
         "identity mismatch");
  refuse([&] { abm.problem.loadStateCheckpoint(path, *abm.state); }, "identity mismatch");
  {
    SpectralEvolutionProblem legacy_abm("legacy_abm", grid, exec);
    std::shared_ptr<alouette::Model> legacy_model(alouette::makePhysics("spinodal_ch"));
    legacy_abm.setModel(legacy_model, {"result"});
    alouette::Parameters lp;
    lp.set("dt", h);
    lp.set("order", 3);
    legacy_abm.setTimeIntegrator("AdamsBashforthMoulton", lp);
    auto legacy_state = std::make_unique<FieldState>(
        grid, exec, abm.state->geometry().local_nx, abm.state->geometry().local_ny,
        abm.state->geometry().local_nz, abm.state->geometry().ox0,
        abm.state->geometry().oy0, abm.state->geometry().oz0);
    legacy_state->addField("result");
    fill(legacy_state->current("result"), 0.5);
    legacy_state->update();
    bool legacy_save_refused = false;
    try {
      legacy_abm.saveStateCheckpoint(path + ".legacy.h5", *legacy_state);
    } catch (const std::exception& e) {
      legacy_save_refused =
          std::string(e.what()).find("legacy models") != std::string::npos;
    }
    bool legacy_load_refused = false;
    try {
      legacy_abm.loadStateCheckpoint(path + ".legacy.h5", *legacy_state);
    } catch (const std::exception& e) {
      legacy_load_refused =
          std::string(e.what()).find("legacy models") != std::string::npos;
    }
    requireAll(legacy_save_refused && legacy_load_refused,
               "legacy non-assembled ABM state checkpoint must refuse");
  }
  requireAll(matches(wrong.state->current("result"), 0.5, 0.0) &&
                 matches(wrong_physics.state->current("result"), 0.5, 0.0) &&
                 matches(abm.state->current("result"), 0.5, 0.0) &&
                 wrong.problem.solver().time() == 0.0 &&
                 wrong_physics.problem.solver().time() == 0.0 &&
                 abm.problem.solver().time() == 0.0,
             "checkpoint refusal before state or clock mutation");
  // Exact assembled ABM state checkpoint round-trip and order mismatch refusal.
  {
    Fixture abm_cont(exec, true), abm_res(exec, true), abm_bad_order(exec, true);
    alouette::Parameters bad_p;
    bad_p.set("dt", h);
    bad_p.set("order", 2);
    bad_p.set("correctors", 1);
    abm_bad_order.problem.setTimeIntegrator("AdamsBashforthMoulton", bad_p);
    double ta = 0.0;
    for (int k = 0; k < 3; ++k) {
      abm_cont.problem.solve(*abm_cont.state, ta, h);
      ta += h;
      abm_cont.state->update();
    }
    const std::string abm_ckpt = path + ".abm.h5";
    abm_cont.problem.saveStateCheckpoint(abm_ckpt, *abm_cont.state);
    refuse([&] { abm_bad_order.problem.loadStateCheckpoint(abm_ckpt, *abm_bad_order.state); },
           "identity mismatch");
    abm_res.problem.loadStateCheckpoint(abm_ckpt, *abm_res.state);
    for (int k = 0; k < 2; ++k) {
      abm_cont.problem.solve(*abm_cont.state, ta, h);
      abm_res.problem.solve(*abm_res.state, ta, h);
      ta += h;
      abm_cont.state->update();
      abm_res.state->update();
    }
    requireAll(fieldError(abm_res.state->current("result"),
                          abm_cont.state->current("result")) < tolerance &&
                   abm_res.problem.solver().time() == ta,
               "assembled ABM state checkpoint continuation matches clean run");
    if (rank == 0) {
      std::remove(abm_ckpt.c_str());
    }
  }
  fill(resumed.state->current("forcing"), 0.75);
  resumed.problem.loadStateCheckpoint(path, *resumed.state);
  const double previous_error = fieldError(resumed.state->previous("result"),
                                          uninterrupted.state->previous("result"));
  requireAll(resumed.problem.solver().time() == t && resumed.problem.solver().dt() == h &&
                 matches(resumed.state->current("forcing"), 0.75, 0.0) &&
                 previous_error == 0.0,
             "restart clock, previous field and externally owned inputs");
  double max_error = 0.0;
  for (int k = 0; k < 2; ++k) {
    for (auto* run : {&resumed, &uninterrupted}) {
      fill(run->state->current("forcing"), 0.375 + k * 0.125);
      run->problem.solve(*run->state, t, h);
    }
    t += h;
    max_error = std::max(max_error, fieldError(resumed.state->current("result"),
                                               uninterrupted.state->current("result")));
    requireAll(max_error < tolerance && resumed.problem.solver().time() == t,
               "SSI replay after split checkpoint");
  }
  const auto& g = resumed.state->geometry();
  FieldState state_only(grid, exec, g.local_nx, g.local_ny, g.local_nz,
                        g.ox0, g.oy0, g.oz0);
  state_only.addField("result");
  fill(state_only.current("result"), 9.0);
  state_only.update();
  alouette::saveFieldStateH5(path, state_only, t, h, {}, alouette::Runtime::mpiComm());
  refuse([&] { resumed.problem.loadStateCheckpoint(path, *resumed.state); },
         "checkpoint identity mismatch");
  const auto state_only_error = fieldError(resumed.state->current("result"),
                                            uninterrupted.state->current("result"));
  requireAll(state_only_error < tolerance && resumed.problem.solver().time() == t,
             "legacy state-only data cannot mutate a composed problem");
#ifdef ALOUETTE_HAVE_GPU
  if (exec == ExecutionKind::Device) {
    const auto check_cross = [&](ExecutionKind src_exec, ExecutionKind dst_exec,
                                 const std::string& ckpt_path, const char* label) {
      Fixture src(src_exec, false), dst(dst_exec, false),
          dst_wrong(dst_exec, false, true),
          dst_wrong_physics(dst_exec, false, false, "T + b - 2*u*u");
      double tc = 0.0;
      for (int k = 0; k < 3; ++k) {
        src.problem.solve(*src.state, tc, h);
        tc += h;
        src.state->update();
      }
      src.problem.saveStateCheckpoint(ckpt_path, *src.state);
      refuse([&] { dst_wrong.problem.loadStateCheckpoint(ckpt_path, *dst_wrong.state); },
             "identity mismatch");
      refuse([&] {
        dst_wrong_physics.problem.loadStateCheckpoint(ckpt_path, *dst_wrong_physics.state);
      }, "identity mismatch");
      requireAll(matches(dst_wrong.state->current("result"), 0.5, 0.0) &&
                     matches(dst_wrong_physics.state->current("result"), 0.5, 0.0) &&
                     dst_wrong.problem.solver().time() == 0.0 &&
                     dst_wrong_physics.problem.solver().time() == 0.0,
                 "cross-residency checkpoint refusal before state or clock mutation");
      fill(dst.state->current("forcing"), 0.75);
      dst.problem.loadStateCheckpoint(ckpt_path, *dst.state);
      const double prev_err = fieldError(dst.state->previous("result"),
                                         src.state->previous("result"));
      requireAll(dst.problem.solver().time() == tc && dst.problem.solver().dt() == h &&
                     matches(dst.state->current("forcing"), 0.75, 0.0) &&
                     prev_err == 0.0,
                 label);
      double cross_error = 0.0;
      for (int k = 0; k < 2; ++k) {
        for (auto* run : {&dst, &src}) {
          fill(run->state->current("forcing"), 0.375 + k * 0.125);
          run->problem.solve(*run->state, tc, h);
        }
        tc += h;
        cross_error = std::max(cross_error, fieldError(dst.state->current("result"),
                                                       src.state->current("result")));
        requireAll(cross_error < tolerance && dst.problem.solver().time() == tc,
                   "cross-residency SSI replay after checkpoint");
      }
      if (rank == 0) {
        std::remove(ckpt_path.c_str());
      }
      max_error = std::max(max_error, cross_error);
    };
    check_cross(ExecutionKind::Host, ExecutionKind::Device, path + ".h2d.h5",
                "host-to-device restart clock, previous field and inputs");
    check_cross(ExecutionKind::Device, ExecutionKind::Host, path + ".d2h.h5",
                "device-to-host restart clock, previous field and inputs");
  }
#endif
  if (rank == 0) {
    std::remove(path.c_str());
    std::printf("problem_restart: max_error=%.3e\n", max_error);
  }
}
}  // namespace

/// \brief Execute one P5 regression family.
/// \param argc Argument count.
/// \param argv Test mode and optional Device selection.
/// \return Test status.
int main(int argc, char** argv) {
  const bool device = argc == 3 && std::string(argv[2]) == "--device";
  if (device) {
    MPI_Init(&argc, &argv);
    alouette::Runtime::configureDevice(alouette::Runtime::mpiComm(), true);
  }
  alouette::Runtime::init(argc, argv);
  int rank = 0, size = 0, status = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  try {
    const auto exec = device ? ExecutionKind::Device : ExecutionKind::Host;
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "layout") {
      inputLayout(exec, rank, size);
    } else if (mode == "retry") {
      trialRetry(exec, size);
    } else if (mode == "restart") {
      problemRestart(exec, "eq_problem_restart_" + std::to_string(size) +
                               (device ? "_device.h5" : "_host.h5"), rank);
    } else {
      throw std::invalid_argument("expected layout, retry or restart");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rank %d equation problem: %s\n", rank, e.what());
    if (size > 1) {
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    status = 1;
  }
  alouette::Runtime::finalize();
  if (device) {
    MPI_Finalize();
  }
  return status;
}
