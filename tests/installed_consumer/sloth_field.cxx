// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file sloth_field.cxx
 * \brief Installed-client acceptance checks for FIELD-1 borrowed spectral fields.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Runtime.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

constexpr double kRate = 0.25;
constexpr double kDt = 0.1;
constexpr double kTolerance = 1.0e-11;

using Shape = std::array<int, 3>;

static_assert(!noexcept(std::declval<alouette::Field<double>&>().data()));
static_assert(!noexcept(std::declval<alouette::Field<double>&>().hostData()));
static_assert(!noexcept(std::declval<alouette::Field<double>&>().host(0, 0)));
static_assert(!noexcept(std::declval<alouette::Field<double>&>().host(0, 0, 0)));

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("sloth_field: " + message);
  }
}

template <typename Fn>
void expectInvalidArgument(Fn&& fn, const std::string& label) {
  bool rejected = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, label);
}

Shape solverOffsets(const alouette::StabilizedSemiImplicit& solver) {
  return {solver.localX0(), solver.localY0(), solver.localZ0()};
}

std::unique_ptr<alouette::SpectralModel> makeModel(bool diagnostic) {
  alouette::EquationSystem system(diagnostic ? "sloth_field_diagnostic"
                                             : "sloth_field_none");
  system.setParameter("r", kRate)
      .addInput("T", alouette::FieldLayout::Nonconserved)
      .addField("c", alouette::FieldLayout::Conserved)
      .addEquation(alouette::Equation("c").add(
          alouette::reaction("r * (T - c)")));
  if (diagnostic) {
    system.addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .setEnergyPolicy(alouette::EnergyPolicy::Diagnostic);
  } else {
    system.setEnergyPolicy(alouette::EnergyPolicy::None);
  }
  return alouette::assembleSpectral(system);
}

// Deliberately return c before T: canonical slot order must come from names.
std::vector<alouette::FieldBinding> makeBindings(
    double* c, const double* t, const Shape& shape, const Shape& offsets,
    std::shared_ptr<const void> c_lifetime = {},
    std::shared_ptr<const void> t_lifetime = {}) {
  return {
      alouette::FieldBinding::contiguous(
          "c", c, shape, offsets, alouette::FieldAccessMode::ReadWrite,
          alouette::FieldScalarType::Float64, std::move(c_lifetime)),
      alouette::FieldBinding::contiguous(
          "T", t, shape, offsets, alouette::FieldAccessMode::ReadOnly,
          alouette::FieldScalarType::Float64, std::move(t_lifetime)),
  };
}

void fillSolverField(alouette::StabilizedSemiImplicit& solver, int slot,
                     double value) {
  auto& field = solver.field(slot);
  std::fill_n(field.hostData(), field.size(), value);
}

void rebindSolver(alouette::StabilizedSemiImplicit& solver,
                  const alouette::SpectralModel& model,
                  const std::vector<alouette::FieldBinding>& bindings,
                  void* mpi_comm) {
  auto fields = alouette::borrowSpectralFields(
      model.resolvedSystem(), solver.localShape(), solverOffsets(solver),
      bindings, mpi_comm);
  require(fields.size() == static_cast<std::size_t>(model.nFields()),
          "canonical borrowed field count");
  for (int slot = 0; slot < model.nFields(); ++slot) {
    solver.field(slot).rebind(fields[static_cast<std::size_t>(slot)].binding());
  }
}

void checkStep(const alouette::StabilizedSemiImplicit& borrowed,
               const alouette::StabilizedSemiImplicit& owned, int c_slot,
               int t_slot, double expected_c, double expected_t,
               MPI_Comm comm, const std::string& label) {
  const auto& c = borrowed.field(c_slot);
  const auto& t = borrowed.field(t_slot);
  const auto& owned_c = owned.field(c_slot);
  const auto& owned_t = owned.field(t_slot);
  double local_error = 0.0;
  for (int k = 0; k < c.extent(2); ++k) {
    for (int j = 0; j < c.extent(1); ++j) {
      for (int i = 0; i < c.extent(0); ++i) {
        const double cv = c.host(i, j, k);
        const double tv = t.host(i, j, k);
        local_error = std::max(local_error, std::fabs(cv - expected_c));
        local_error = std::max(local_error, std::fabs(tv - expected_t));
        local_error = std::max(
            local_error, std::fabs(cv - owned_c.host(i, j, k)));
        local_error = std::max(
            local_error, std::fabs(tv - owned_t.host(i, j, k)));
      }
    }
  }
  double global_error = 0.0;
  MPI_Allreduce(&local_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, comm);
  require(global_error <= kTolerance,
          label + " error " + std::to_string(global_error));
}

void expectCollectiveRejection(
    const alouette::ResolvedSystem& resolved, const Shape& shape,
    const Shape& offsets, const std::vector<alouette::FieldBinding>& bindings,
    void* opaque_comm, MPI_Comm comm, const std::string& label) {
  bool rejected = false;
  try {
    (void)alouette::validateSpectralBindings(resolved, shape, offsets,
                                              bindings, opaque_comm);
  } catch (const std::exception&) {
    rejected = true;
  }
  const int local = rejected ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_SUM, comm);
  int ranks = 1;
  MPI_Comm_size(comm, &ranks);
  require(global == ranks, label + " was not rejected on every rank");
}

}  // namespace

/**
 * \brief Run installed FIELD-1 acceptance checks.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on pass, 1 on failure.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int ranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    // Sanctioned opaque MPI_Comm <-> void* boundary used by the public API.
    void* opaque_world = reinterpret_cast<void*>(MPI_COMM_WORLD);
    alouette::SpectralGrid grid(8, 6, 8.0, 6.0);
    auto model = makeModel(false);
    require(model->fieldSlot("T") == 0, "T must occupy slot zero");
    require(model->fieldSlot("c") > 0, "c must occupy a later slot");
    require(model->energyPolicy() == alouette::EnergyPolicy::None,
            "explicit none energy policy");
    require(!model->hasEnergy(), "none policy has no energy functional");

    alouette::StabilizedSemiImplicit owned(grid, *model, kDt, opaque_world);
    alouette::StabilizedSemiImplicit borrowed(grid, *model, kDt, opaque_world);
    const int c_slot = model->fieldSlot("c");
    const int t_slot = model->fieldSlot("T");
    const Shape shape = borrowed.localShape();
    const Shape offsets = solverOffsets(borrowed);
    const std::size_t count = alouette::fieldElementCount(shape);

    constexpr double c0 = 0.2;
    constexpr double t0 = 0.8;
    std::vector<double> c(count, c0);
    std::vector<double> t(count, t0);
    const std::vector<double> t_before = t;

    const std::vector<double> const_c(count, c0);
    auto default_binding = alouette::FieldBinding::contiguous(
        "c", const_c.data(), shape, offsets);
    require(default_binding.access == alouette::FieldAccessMode::ReadOnly &&
                alouette::FieldBinding{}.access ==
                    alouette::FieldAccessMode::ReadOnly,
            "const buffers must default to ReadOnly");
    alouette::Field<double> default_field(default_binding);
    bool default_write_refused = false;
    try {
      (void)default_field.hostData();
    } catch (const std::logic_error&) {
      default_write_refused = true;
    }
    require(default_write_refused,
            "default const binding permitted mutable host access");

    alignas(double) unsigned char misaligned_storage[sizeof(double) + alignof(double)]{};
    expectInvalidArgument(
        [&] {
          (void)alouette::FieldBinding::contiguous(
              "bad", misaligned_storage + 1, {1, 1, 1}, {0, 0, 0},
              alouette::FieldAccessMode::ReadWrite);
        },
        "factory accepted a misaligned buffer");
    expectInvalidArgument(
        [&] {
          (void)alouette::FieldBinding::contiguous(
              "bad", c.data(), shape, offsets,
              static_cast<alouette::FieldAccessMode>(99));
        },
        "factory accepted an invalid access enum");

    auto invalid_access = alouette::FieldBinding::contiguous(
        "c", c.data(), shape, offsets, alouette::FieldAccessMode::ReadWrite);
    invalid_access.access = static_cast<alouette::FieldAccessMode>(99);
    expectInvalidArgument(
        [&] {
          alouette::Field<double> field(invalid_access);
          (void)field;
        },
        "constructor accepted an invalid access enum");
    auto misaligned_binding = alouette::FieldBinding::contiguous(
        "c", c.data(), {1, 1, 1}, {0, 0, 0},
        alouette::FieldAccessMode::ReadWrite);
    misaligned_binding.data = misaligned_storage + 1;
    expectInvalidArgument(
        [&] {
          alouette::Field<double> field(misaligned_binding);
          (void)field;
        },
        "constructor accepted a misaligned buffer");

    fillSolverField(owned, c_slot, c0);
    fillSolverField(owned, t_slot, t0);

    auto bindings = makeBindings(c.data(), t.data(), shape, offsets);
    // Nz == 1 makes the unused z stride irrelevant, including a zero value.
    bindings[1].strides[2] = 0;
    const auto report = alouette::validateSpectralBindings(
        model->resolvedSystem(), shape, offsets, bindings, opaque_world);
    require(report.direct_fields == bindings.size() &&
                report.staged_fields == 0 && report.copy_calls == 0 &&
                report.bytes_staged == 0,
            "direct Host bindings must report zero staged copies");
    rebindSolver(borrowed, *model, bindings, opaque_world);
    require(borrowed.field(c_slot).isBorrowed() &&
                borrowed.field(c_slot).writable(),
            "evolved c binding is writable and borrowed");
    require(borrowed.field(t_slot).isBorrowed() &&
                !borrowed.field(t_slot).writable(),
            "frozen T binding is read-only and borrowed");
    require(borrowed.field(c_slot).hostData() == c.data(),
            "c aliases the caller buffer");
    const auto& borrowed_t = borrowed.field(t_slot);
    require(borrowed_t.hostData() == t.data(), "T aliases the caller buffer");

    bool read_only_refused = false;
    try {
      (void)borrowed.field(t_slot).hostData();
    } catch (const std::logic_error&) {
      read_only_refused = true;
    }
    require(read_only_refused, "read-only T rejects mutable host access");

    owned.step();
    borrowed.step();
    checkStep(borrowed, owned, c_slot, t_slot,
              c0 + kDt * kRate * (t0 - c0), t0, MPI_COMM_WORLD,
              "first borrowed/owned reaction step");
    require(t == t_before, "frozen T buffer changed during first step");

    // Named FieldState binding and rebinding use the same public descriptor.
    alouette::FieldState state(grid, alouette::ExecutionKind::Host,
                               shape[0], shape[1], shape[2], offsets[0],
                               offsets[1], offsets[2]);
    state.bindField(bindings[0]);
    state.bindField(bindings[1]);
    require(state.isBorrowed("c") && state.isBorrowed("T"),
            "FieldState records borrowed entries");
    if (count != 0) {
      bool projection_refused = false;
      try {
        state.project("T", alouette::ConstantCoefficient(99.0));
      } catch (const std::logic_error&) {
        projection_refused = true;
      }
      require(projection_refused,
              "mutable FieldAccess projection bypassed read-only T");
      require(t == t_before,
              "read-only projection modified the frozen input");
    }
    std::vector<double> state_c(count, 0.37);
    auto state_c_binding = alouette::FieldBinding::contiguous(
        "c", state_c.data(), shape, offsets,
        alouette::FieldAccessMode::ReadWrite);
    state.rebindField(state_c_binding);
    require(state.current("c").hostData() == state_c.data() &&
                state.binding("c").data == state_c.data(),
            "FieldState rebinding updates the current buffer");

    // FieldState::binding returns by value: the copy is a stable snapshot
    // across rebinding, and its lifetime token keeps the referenced buffer
    // alive independently of the state manager.
    static_assert(
        std::is_same_v<decltype(std::declval<const alouette::FieldState&>()
                                    .binding("c")),
                       alouette::FieldBinding>,
        "FieldState::binding must return FieldBinding by value");
    const alouette::FieldBinding& snapshot_binding = state.binding("c");
    std::vector<double> newer_c(count, 0.55);
    state.rebindField(alouette::FieldBinding::contiguous(
        "c", newer_c.data(), shape, offsets,
        alouette::FieldAccessMode::ReadWrite));
    require(snapshot_binding.data == state_c.data() &&
                state.binding("c").data == newer_c.data(),
            "by-value binding snapshot changed across a rebind");

    // Binding lifetime: the returned copy retains the lifetime token, so
    // the buffer outlives both a rebind and the destruction of the manager.
    auto token_buffer = std::make_shared<std::vector<double>>(count, 0.75);
    std::weak_ptr<std::vector<double>> weak_token = token_buffer;
    alouette::FieldBinding retained;
    {
      alouette::FieldState transient(grid, alouette::ExecutionKind::Host,
                                     shape[0], shape[1], shape[2], offsets[0],
                                     offsets[1], offsets[2]);
      transient.bindField(alouette::FieldBinding::contiguous(
          "c", token_buffer->data(), shape, offsets,
          alouette::FieldAccessMode::ReadWrite,
          alouette::FieldScalarType::Float64, token_buffer));
      retained = transient.binding("c");
      token_buffer.reset();
      require(!weak_token.expired(),
              "state manager dropped the binding lifetime token");
    }
    require(!weak_token.expired(),
            "by-value binding did not keep the buffer alive after state "
            "destruction");
    require(retained.data != nullptr &&
                *static_cast<const double*>(retained.data) == 0.75,
            "retained binding lost its live buffer");
    retained.lifetime.reset();
    require(weak_token.expired(),
            "binding lifetime token outlived its last owner");

    // Rebind both slots between steps. The shared c owner is released locally;
    // the solver must retain it through the borrowed Field lifetime token.
    constexpr double c1 = 0.4;
    constexpr double t1 = 1.2;
    auto next_c = std::make_shared<std::vector<double>>(count, c1);
    std::weak_ptr<std::vector<double>> weak_next_c = next_c;
    double* next_c_data = next_c->data();
    std::vector<double> next_t(count, t1);
    auto next_bindings = makeBindings(next_c_data, next_t.data(), shape,
                                      offsets, next_c);
    rebindSolver(borrowed, *model, next_bindings, opaque_world);
    for (auto& binding : next_bindings) binding.lifetime.reset();
    next_c.reset();
    require(!weak_next_c.expired(), "borrowed Field lost its lifetime token");
    fillSolverField(owned, c_slot, c1);
    fillSolverField(owned, t_slot, t1);
    owned.step();
    borrowed.step();
    checkStep(borrowed, owned, c_slot, t_slot,
              c1 + kDt * kRate * (t1 - c1), t1, MPI_COMM_WORLD,
              "rebound borrowed/owned reaction step");
    require(next_t == std::vector<double>(count, t1),
            "frozen T buffer changed during rebound step");
    require(!weak_next_c.expired(), "lifetime token expired after execution");

    // EnergyPolicy::None is distinct from a declared diagnostic functional.
    bool none_refused = false;
    try {
      (void)owned.lyapunov();
    } catch (const std::logic_error&) {
      none_refused = true;
    }
    require(none_refused, "EnergyPolicy::None did not refuse lyapunov");
    auto diagnostic_model = makeModel(true);
    require(diagnostic_model->energyPolicy() ==
                alouette::EnergyPolicy::Diagnostic &&
                diagnostic_model->hasEnergy(),
            "declared diagnostic energy policy");
    alouette::StabilizedSemiImplicit diagnostic(
        grid, *diagnostic_model, kDt, opaque_world);
    fillSolverField(diagnostic, diagnostic_model->fieldSlot("c"), c0);
    fillSolverField(diagnostic, diagnostic_model->fieldSlot("T"), t0);
    require(std::isfinite(diagnostic.lyapunov()),
            "declared diagnostic energy is not finite");

    // Each malformed case is injected on rank zero only. The validator must
    // coordinate the failure before any subsequent solver collective.
    auto bad = bindings;
    if (rank == 0) bad[0].name = "T";
    expectCollectiveRejection(model->resolvedSystem(), shape, offsets, bad,
                              opaque_world, MPI_COMM_WORLD, "duplicate binding");
    bad = bindings;
    if (rank == 0) bad.pop_back();
    expectCollectiveRejection(model->resolvedSystem(), shape, offsets, bad,
                              opaque_world, MPI_COMM_WORLD, "missing binding");
    bad = bindings;
    if (rank == 0) bad[1].access = alouette::FieldAccessMode::ReadWrite;
    expectCollectiveRejection(model->resolvedSystem(), shape, offsets, bad,
                              opaque_world, MPI_COMM_WORLD, "wrong-role binding");
    bad = bindings;
    if (rank == 0) bad[1].access = static_cast<alouette::FieldAccessMode>(99);
    expectCollectiveRejection(model->resolvedSystem(), shape, offsets, bad,
                              opaque_world, MPI_COMM_WORLD, "invalid access binding");
    bad = bindings;
    if (rank == 0) bad[0].strides[1] += 1;
    expectCollectiveRejection(model->resolvedSystem(), shape, offsets, bad,
                              opaque_world, MPI_COMM_WORLD, "layout binding");
    bad = bindings;
    if (rank == 0) bad[0].data = bad[1].data;
    expectCollectiveRejection(model->resolvedSystem(), shape, offsets, bad,
                              opaque_world, MPI_COMM_WORLD, "alias binding");

    // Repeat the numerical parity check on a 3D slab after the 2D checks.
    {
      alouette::SpectralGrid grid3d(4, 4, 2, 4.0, 4.0, 2.0);
      auto model3d = makeModel(false);
      alouette::StabilizedSemiImplicit owned3d(grid3d, *model3d, kDt,
                                                opaque_world);
      alouette::StabilizedSemiImplicit borrowed3d(grid3d, *model3d, kDt,
                                                   opaque_world);
      const int c3_slot = model3d->fieldSlot("c");
      const int t3_slot = model3d->fieldSlot("T");
      const Shape shape3d = borrowed3d.localShape();
      const Shape offsets3d = solverOffsets(borrowed3d);
      const std::size_t count3d = alouette::fieldElementCount(shape3d);
      std::vector<double> c3(count3d, c0);
      std::vector<double> t3(count3d, t0);
      fillSolverField(owned3d, c3_slot, c0);
      fillSolverField(owned3d, t3_slot, t0);
      auto bindings3d = makeBindings(c3.data(), t3.data(), shape3d, offsets3d);
      rebindSolver(borrowed3d, *model3d, bindings3d, opaque_world);
      owned3d.step();
      borrowed3d.step();
      checkStep(borrowed3d, owned3d, c3_slot, t3_slot,
                c0 + kDt * kRate * (t0 - c0), t0, MPI_COMM_WORLD,
                "3D borrowed/owned reaction step");
      require(t3 == std::vector<double>(count3d, t0),
              "3D frozen T buffer changed");
    }

    if (ranks >= 2) {
      // Only one group injects a refusal; the other runs a different grid
      // and an extra step. A world collective here would cross the groups.
      const int color = rank % 2;
      MPI_Comm group = MPI_COMM_NULL;
      MPI_Comm_split(MPI_COMM_WORLD, color, rank, &group);
      {
        // Public opaque MPI_Comm <-> void* boundary.
        void* context = reinterpret_cast<void*>(group);
        alouette::SpectralGrid local_grid(8 + color, 6, 8.0, 6.0);
        auto local_model = makeModel(color != 0);
        alouette::StabilizedSemiImplicit solver(local_grid, *local_model, kDt, context);
        const auto extents = solver.localShape();
        const auto origin = solverOffsets(solver);
        std::vector<double> phase(alouette::fieldElementCount(extents), c0);
        std::vector<double> temperature(phase.size(), t0 + color);
        const auto inputs = makeBindings(phase.data(), temperature.data(), extents, origin);
        if (color == 0) {
          auto invalid = inputs;
          if (rank == 0) invalid.pop_back();
          expectCollectiveRejection(local_model->resolvedSystem(), extents, origin,
                                    invalid, context, group, "isolated refusal");
        }
        rebindSolver(solver, *local_model, inputs, context);
        double expected = c0;
        for (int step = 0; step <= color; ++step) {
          solver.step();
          expected += kDt * kRate * (t0 + color - expected);
        }
        for (double value : phase) {
          require(std::abs(value - expected) < kTolerance, "isolated reaction");
        }
      }
      MPI_Comm_free(&group);
    }

    if (rank == 0) {
      std::printf(
          "PASS: sloth_field (np=%d, tolerance=%.3e, staged_copies=%zu, "
          "staged_bytes=%zu)\n",
          ranks, kTolerance, report.copy_calls, report.bytes_staged);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, error.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
  return rc;
}
