// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_device_qualification.cxx
 * \brief Comprehensive Host/Device qualification for P6/P7 recipes, barrier AC,
 *        resident derived fields, selective memory, scratch reuse, concurrent
 *        solver instances, and staged/aware MPI transport.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/equations/Recipes.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "core/FieldAccess.h"
#include "free_energy_gp_fixture.h"
#include "free_energy_gp_varmob.h"
#include "time/DeviceStep.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using alouette::AdamsBashforthMoulton;
using alouette::ConstFields;
using alouette::DeviceTransport;
using alouette::EquationSystem;
using alouette::ExecutionKind;
using alouette::FftKind;
using alouette::Field;
using alouette::FieldLayout;
using alouette::FieldResidency;
using alouette::FieldTransfers;
using alouette::GrandPotentialParams;
using alouette::Model;
using alouette::MultiOpGrandPotentialParams;
using alouette::SpectralGrid;
using alouette::StabilizedSemiImplicit;
using alouette::ThermalPhaseField;
using alouette::ThermalPhaseFieldParams;

constexpr int kNx = 8;
constexpr int kNy = 8;
constexpr double kPeriod = 2.0 * std::numbers::pi;
constexpr double kDt = 0.01;
constexpr double kTolerance = 2e-11;
constexpr int kSteps = 6;
constexpr int kRestartStep = 3;

/// \brief Subclass exposing protected StepOpsBase for internal qualification checks.
class InspectableSolver final : public StabilizedSemiImplicit {
 public:
  using StabilizedSemiImplicit::StabilizedSemiImplicit;

  /// \return Non-owning pointer to the solver's execution-space step helper.
  const alouette::detail::StepOpsBase* ops() const noexcept { return stepOps(); }
};

/// \brief Recorded slab allocation identity for scratch-reuse checks.
struct SlabIdentity {
  std::size_t size{0};  ///< Element count of the slab.
  const void* ptr{nullptr};  ///< Resident data pointer, or null when empty.
  FieldResidency residency{FieldResidency::Host};  ///< Primary residency.
};

/// \brief Collectively verify a condition across all ranks in `comm`.
/// \param ok Local condition value.
/// \param message Error description thrown when any rank fails.
/// \param comm Participating MPI communicator.
void requireAll(bool ok, const std::string& message, MPI_Comm comm = MPI_COMM_WORLD) {
  int local = ok ? 1 : 0;
  int all = 0;
  MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, comm);
  if (!all) {
    throw std::runtime_error(message);
  }
}

/// \brief Return true when two transfer snapshots record zero H2D and D2H traffic.
/// \param before Transfer snapshot taken before the operation.
/// \param after Transfer snapshot taken after the operation.
/// \return True when H2D and D2H call counts and byte counts are unchanged.
bool noHostDeviceTransfers(const FieldTransfers& before, const FieldTransfers& after) noexcept {
  return before.host_to_device_calls == after.host_to_device_calls &&
         before.host_to_device_bytes == after.host_to_device_bytes &&
         before.device_to_host_calls == after.device_to_host_calls &&
         before.device_to_host_bytes == after.device_to_host_bytes;
}

/// \brief Format an FFT representation tag for logs and filenames.
/// \param fft Transform representation.
/// \return `"r2c"` or `"c2c"`.
std::string fftTag(FftKind fft) { return fft == FftKind::R2C ? "r2c" : "c2c"; }

/// \brief Lowercase a copy of an ASCII string.
/// \param text Input string.
/// \return Lowercased string.
std::string toLower(std::string text) {
  for (char& ch : text) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return text;
}

/// \brief Extract the resident backing pointer without triggering host access checks.
/// \param field Field to inspect.
/// \return Data pointer in the field's resident memory space, or null if empty.
const void* rawResidentPtr(const Field<double>& field) {
  if (field.size() == 0) {
    return nullptr;
  }
  const auto exec = field.residency() == FieldResidency::Device ? ExecutionKind::Device
                                                                : ExecutionKind::Host;
  const void* ptr = nullptr;
  alouette::detail::dispatchExec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    ptr = alouette::detail::FieldAccess::view<Exec>(field, true).data();
  });
  return ptr;
}

/// \brief Construct a periodic SpectralGrid for the requested z plane count.
/// \param nz Global z extent (`1` for 2D, `4` for 3D).
/// \return Configured periodic grid.
SpectralGrid makeGrid(int nz) {
  return SpectralGrid(kNx, kNy, nz, kPeriod, kPeriod, nz == 1 ? 1.0 : kPeriod);
}

/// \brief Construct either an SSI or AB2/AM2(2) solver instance.
/// \param grid Periodic mesh.
/// \param model Borrowed model to integrate.
/// \param abm When true, construct AdamsBashforthMoulton (AB2/AM2, 2 correctors).
/// \param comm Solver MPI communicator.
/// \param fft Transform representation.
/// \param execution Target execution space.
/// \param transport Distributed device MPI transport policy.
/// \return Owning pointer to the constructed solver.
std::unique_ptr<StabilizedSemiImplicit> makeSolver(const SpectralGrid& grid, const Model& model,
                                                   bool abm, MPI_Comm comm, FftKind fft,
                                                   ExecutionKind execution,
                                                   DeviceTransport transport =
                                                       DeviceTransport::Staged) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  if (!abm) {
    return std::make_unique<StabilizedSemiImplicit>(grid, model, kDt, opaque, fft, execution,
                                                    transport);
  }
  auto solver =
      std::make_unique<AdamsBashforthMoulton>(grid, model, kDt, opaque, fft, execution, transport);
  solver->setPredictorOrder(2);
  solver->setCorrectorOrder(2);
  solver->setCorrectorSteps(2);
  return solver;
}

/// \brief Compute the global maximum absolute difference across all fields of two host states.
/// \param expected Expected Host-resident fields.
/// \param actual Actual Host-resident fields.
/// \param comm Participating MPI communicator.
/// \return Global maximum pointwise error (infinity if any entry is non-finite).
double maxFieldError(const std::vector<Field<double>>& expected,
                     const std::vector<Field<double>>& actual, MPI_Comm comm) {
  double worst = expected.size() == actual.size() ? 0.0 : INFINITY;
  for (std::size_t a = 0; a < expected.size() && a < actual.size(); ++a) {
    const auto& lhs = expected[a];
    const auto& rhs = actual[a];
    if (lhs.shape3() != rhs.shape3()) {
      worst = INFINITY;
      continue;
    }
    for (int k = 0; k < lhs.extent(2); ++k) {
      for (int j = 0; j < lhs.extent(1); ++j) {
        for (int i = 0; i < lhs.extent(0); ++i) {
          const double error = std::abs(lhs.host(i, j, k) - rhs.host(i, j, k));
          worst = std::isfinite(error) ? std::max(worst, error) : INFINITY;
        }
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE, MPI_MAX, comm);
  return worst;
}

/// \brief Compute the global maximum absolute difference between two single Host fields.
/// \param expected Expected Host field.
/// \param actual Actual Host field.
/// \param comm Participating MPI communicator.
/// \return Global maximum pointwise error (infinity if any entry is non-finite).
double maxSingleFieldError(const Field<double>& expected, const Field<double>& actual,
                           MPI_Comm comm) {
  double worst = 0.0;
  if (expected.shape3() != actual.shape3()) {
    worst = INFINITY;
  } else {
    for (int k = 0; k < expected.extent(2); ++k) {
      for (int j = 0; j < expected.extent(1); ++j) {
        for (int i = 0; i < expected.extent(0); ++i) {
          const double error = std::abs(expected.host(i, j, k) - actual.host(i, j, k));
          worst = std::isfinite(error) ? std::max(worst, error) : INFINITY;
        }
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE, MPI_MAX, comm);
  return worst;
}

/// \brief Compute the global arithmetic mean of one Host-staged field slot.
/// \param state Host-staged solver state.
/// \param slot Field slot index.
/// \param global_cells Global cell count across all ranks.
/// \param comm Participating MPI communicator.
/// \return Global mean value.
double globalMean(const std::vector<Field<double>>& state, std::size_t slot,
                  std::size_t global_cells, MPI_Comm comm) {
  const auto& field = state.at(slot);
  double local_sum = 0.0;
  for (int k = 0; k < field.extent(2); ++k) {
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        local_sum += field.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local_sum, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
  return total / static_cast<double>(global_cells);
}

/// \brief Verify that all entries in a Host-staged state are finite across ranks.
/// \param state Host-staged solver state.
/// \param comm Participating MPI communicator.
/// \return True when every element on every rank is finite.
bool allFinite(const std::vector<Field<double>>& state, MPI_Comm comm) {
  int local_ok = 1;
  for (const auto& field : state) {
    for (int k = 0; k < field.extent(2); ++k) {
      for (int j = 0; j < field.extent(1); ++j) {
        for (int i = 0; i < field.extent(0); ++i) {
          if (!std::isfinite(field.host(i, j, k))) {
            local_ok = 0;
          }
        }
      }
    }
  }
  int global_ok = 0;
  MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_MIN, comm);
  return global_ok == 1;
}

/// \brief Initialize a two-field `(phi, second)` state with smooth 2D/3D modes.
/// \param solver Target solver providing global offsets and local extents.
/// \param base Mean value of the second field (`H` or `c`).
/// \return Host-resident initial state ready for `restoreHostState`.
std::vector<Field<double>> initTwoField(const StabilizedSemiImplicit& solver, double base) {
  auto state = solver.stageHostState();
  const auto& grid = solver.grid();
  for (int k = 0; k < state[0].extent(2); ++k) {
    for (int j = 0; j < state[0].extent(1); ++j) {
      for (int i = 0; i < state[0].extent(0); ++i) {
        const double x = (solver.localX0() + i) * grid.dx;
        const double y = (solver.localY0() + j) * grid.dy;
        const double z = (solver.localZ0() + k) * grid.dz;
        state[0].host(i, j, k) = 0.5 + 0.2 * std::sin(x + y) + 0.1 * std::cos(z);
        state[1].host(i, j, k) = base + 0.15 * std::cos(x - y + z);
      }
    }
  }
  return state;
}

/// \brief Initialize a three-OP state `(eta0, eta1, eta2)` strictly positive everywhere.
/// \param solver Target solver providing global offsets and local extents.
/// \param with_composition When true, initialize a trailing composition slot `c` at index 3.
/// \return Host-resident initial state ready for `restoreHostState`.
std::vector<Field<double>> initThreeOp(const StabilizedSemiImplicit& solver,
                                       bool with_composition) {
  auto state = solver.stageHostState();
  const auto& grid = solver.grid();
  for (int k = 0; k < state[0].extent(2); ++k) {
    for (int j = 0; j < state[0].extent(1); ++j) {
      for (int i = 0; i < state[0].extent(0); ++i) {
        const double x = (solver.localX0() + i) * grid.dx;
        const double y = (solver.localY0() + j) * grid.dy;
        const double z = (solver.localZ0() + k) * grid.dz;
        state[0].host(i, j, k) = 0.55 + 0.18 * std::sin(x + y) + 0.08 * std::cos(z);
        state[1].host(i, j, k) = 0.30 + 0.14 * std::cos(x - y) - 0.06 * std::sin(z);
        state[2].host(i, j, k) = 0.25 + 0.12 * std::sin(2.0 * x - y + z);
        if (with_composition) {
          state[3].host(i, j, k) = 0.45 + 0.15 * std::cos(x - y + z);
        }
      }
    }
  }
  return state;
}

/// \brief Initialize the single-field driven Cahn-Hilliard state.
/// \param solver Target solver providing global offsets and local extents.
/// \return Host-resident initial state ready for `restoreHostState`.
std::vector<Field<double>> initDrivenCh(const StabilizedSemiImplicit& solver) {
  auto state = solver.stageHostState();
  const auto& grid = solver.grid();
  for (int k = 0; k < state[0].extent(2); ++k) {
    for (int j = 0; j < state[0].extent(1); ++j) {
      for (int i = 0; i < state[0].extent(0); ++i) {
        const double x = (solver.localX0() + i) * grid.dx;
        const double y = (solver.localY0() + j) * grid.dy;
        const double z = (solver.localZ0() + k) * grid.dz;
        state[0].host(i, j, k) =
            0.27 + 0.09 * std::cos(x) - 0.07 * std::sin(y) + 0.05 * std::cos(x + z);
      }
    }
  }
  return state;
}

/// \brief Build a multi-phase barrier Allen-Cahn system.
/// \param num_phases Number of order-parameter fields.
/// \return Mutable EquationSystem ready for `assembleSpectral`.
EquationSystem makeBarrierSystem(int num_phases) {
  constexpr double kappa = 0.02;
  EquationSystem sys("multi_phase_barrier_ac");
  std::vector<std::string> names;
  names.reserve(static_cast<std::size_t>(num_phases));
  for (int phase = 0; phase < num_phases; ++phase) {
    const std::string name = "eta" + std::to_string(phase);
    names.push_back(name);
    sys.addField(name, FieldLayout::Nonconserved, 0.1, kappa);
  }
  sys.addBulkEnergy(alouette::multiPhaseBarrier("barrier", names, 1.0, 1.5));
  for (const auto& name : names) {
    sys.addEquation(alouette::allenCahn(name, 1.0, 0.8, kappa, "barrier"));
  }
  return sys;
}

/// \brief Initialize a barrier state, retaining the legacy three-OP profile.
/// \param solver     Target solver providing global offsets and local extents.
/// \param num_phases Number of order-parameter fields.
/// \return Host-resident initial state ready for `restoreHostState`.
std::vector<Field<double>> initBarrierState(const StabilizedSemiImplicit& solver,
                                             int num_phases) {
  if (num_phases == 3) {
    return initThreeOp(solver, false);
  }

  auto state = solver.stageHostState();
  const auto& grid = solver.grid();
  for (int k = 0; k < state[0].extent(2); ++k) {
    const int gz = solver.localZ0() + k;
    for (int j = 0; j < state[0].extent(1); ++j) {
      const int gy = solver.localY0() + j;
      for (int i = 0; i < state[0].extent(0); ++i) {
        const int gx = solver.localX0() + i;
        const double x = gx * grid.dx;
        const double y = gy * grid.dy;
        const double z = gz * grid.dz;
        const int owner = (gx + 2 * gy + 4 * gz + 3 * gx * gy) % num_phases;
        const double owner_value = 0.55 + 0.18 * std::sin(x + y) + 0.08 * std::cos(z);
        for (int phase = 0; phase < num_phases; ++phase) {
          const double background =
              0.02 * (1.0 + 0.5 * std::sin(x - y + 0.1 * phase) +
                      0.25 * std::cos(z + 0.07 * phase));
          state[static_cast<std::size_t>(phase)].host(i, j, k) =
              phase == owner ? owner_value : background;
        }
      }
    }
  }
  return state;
}

/// \brief Build the standard ThermalPhaseField parameters used by qualification tests.
/// \return Model parameter struct.
ThermalPhaseFieldParams makeThermalParams() {
  return ThermalPhaseFieldParams{2.0, 0.5, 0.4, 1.2, 1.5, 1.8, 0.03, 1.3, 0.2};
}

/// \brief Build the unequal-susceptibility constant-mobility GP parameters.
/// \return Constant-mobility GP parameter struct matching `FreeEnergy_gp_fixture`.
GrandPotentialParams makeGpConstParams() {
  GrandPotentialParams gp{};
  gp.alpha = {0.8, 0.7, 0.0};
  gp.beta = {1.2, 0.2, 0.0};
  gp.mu_eq = 0.1;
  gp.mobility = 0.05;
  gp.barrier_W = 1.0;
  gp.kappa = 0.02;
  return gp;
}

/// \brief Build the variable-mobility GP parameters matching `FreeEnergy_gp_varmob`.
/// \return Variable-mobility GP parameter struct.
GrandPotentialParams makeGpVarParams() {
  GrandPotentialParams gp = makeGpConstParams();
  gp.alpha_mobility = 0.025;
  return gp;
}

/// \brief Build the three-OP unequal-susceptibility constant-mobility GP parameters.
/// \return Multi-OP GP parameter struct.
MultiOpGrandPotentialParams makeMultiOpGpParams() {
  MultiOpGrandPotentialParams mp{};
  mp.phi_fields = {"eta0", "eta1", "eta2"};
  mp.comp_field = "c";
  mp.phases = {{0.8, 0.7, 0.0}, {1.1, 0.45, 0.02}, {1.4, 0.2, -0.01}};
  mp.mu_eq = 0.1;
  mp.mobility = 0.05;
  mp.phi_mobility = 0.8;
  mp.barrier_W = 1.0;
  mp.kappa = 0.02;
  mp.stabilization = 0.1;
  return mp;
}

/// \brief Build a simple single-field heat equation system for selective-memory checks.
/// \return Heat EquationSystem with zero derivative and flux requirements.
EquationSystem makeHeatSystem() {
  EquationSystem sys("heat_selective");
  sys.addField("u", FieldLayout::Nonconserved);
  sys.addEquation(alouette::heat("u", 2.0, 0.6));
  return sys;
}

/// \brief Build a driven Cahn-Hilliard system for aware-transport checks.
/// \return Driven CH EquationSystem with multi-group density evaluation.
EquationSystem makeDrivenChSystem() {
  EquationSystem sys("driven_ch");
  sys.addField("u", FieldLayout::Conserved, 0.0, 0.3);
  sys.addBulkEnergy(alouette::doubleWellZeroOne("well", "u", 0.8));
  sys.addEquation(
      alouette::cahnHilliard("u", 2.0, 0.7, 0.3, "well").add(alouette::reaction("0.32 - 0.45*u*u")));
  return sys;
}

/// \brief Build a system with one stage-used derived slot and one output-only derived slot.
/// \return EquationSystem testing selective `derived_scratch` allocation.
EquationSystem makeSelectiveDerivedSystem() {
  EquationSystem sys("selective_derived");
  sys.addField("phi", FieldLayout::Nonconserved, 0.0, 0.02);
  sys.addDerived("stage_used", "phi*(1-phi)");
  sys.addDerived("report_only", "2*phi+0.5");
  sys.addEquation(alouette::Equation("phi")
                      .add(alouette::selfDiffusion(0.02))
                      .add(alouette::reaction("-0.3*stage_used")));
  return sys;
}

/// \brief Verify resident `derivedField` values match Host and perform zero H2D/D2H copies.
/// \param model Assembled model exposing the requested derived names.
/// \param host_solver Live Host reference solver.
/// \param dev_solver Live Device solver (ignored when `check_device` is false).
/// \param derived_names Derived output identifiers to verify.
/// \param label Log/failure context.
/// \param comm Participating MPI communicator.
/// \param check_device When true, evaluate on Device and require zero H2D/D2H transfers.
void checkDerivedFields(const Model& model, const StabilizedSemiImplicit& host_solver,
                        const StabilizedSemiImplicit* dev_solver,
                        const std::vector<std::string>& derived_names, const std::string& label,
                        MPI_Comm comm, bool check_device) {
  const auto shape = host_solver.localShape();
  ConstFields host_inputs;
  host_inputs.reserve(static_cast<std::size_t>(host_solver.nFields()));
  for (int a = 0; a < host_solver.nFields(); ++a) {
    host_inputs.emplace_back(host_solver.field(a));
  }
  Field<double> host_out("derived_host", shape[0], shape[1], shape[2], FieldResidency::Host);
  for (const auto& name : derived_names) {
    requireAll(model.derivedField(name, host_inputs, host_out),
               label + ": missing Host derived field " + name, comm);
    if (!check_device || dev_solver == nullptr) {
      continue;
    }
    ConstFields dev_inputs;
    dev_inputs.reserve(static_cast<std::size_t>(dev_solver->nFields()));
    for (int a = 0; a < dev_solver->nFields(); ++a) {
      dev_inputs.emplace_back(dev_solver->field(a));
    }
    Field<double> dev_out("derived_dev", shape[0], shape[1], shape[2], FieldResidency::Device);
    // Warm up once before measuring steady-state H2D/D2H traffic.
    requireAll(model.derivedField(name, dev_inputs, dev_out),
               label + ": missing Device derived field " + name, comm);
    const auto before = alouette::fieldTransfers();
    requireAll(model.derivedField(name, dev_inputs, dev_out),
               label + ": second Device derivedField failed for " + name, comm);
    const auto after = alouette::fieldTransfers();
    requireAll(noHostDeviceTransfers(before, after),
               label + ": resident derivedField(" + name + ") transferred across Host/Device",
               comm);
    Field<double> downloaded("derived_dl", shape[0], shape[1], shape[2], FieldResidency::Host);
    downloaded.copyFrom(dev_out);
    const double err = maxSingleFieldError(host_out, downloaded, comm);
    requireAll(err < kTolerance, label + ": derivedField(" + name + ") mismatch", comm);
  }
}

/// \brief Run the multi-phase barrier AC system with checkpoint continuation across targets.
/// \param grid Periodic mesh.
/// \param mode Unique mode tag for checkpoint filenames.
/// \param comm Participating MPI communicator.
/// \param rank World rank.
/// \param check_device Run Device execution and cross-target checkpoint continuation.
/// \param residency  Require zero warmed H2D/D2H explicit Field transfers.
/// \param num_phases Number of order-parameter fields.
void runBarrierSuite(const SpectralGrid& grid, const std::string& mode, MPI_Comm comm, int rank,
                     bool check_device, bool residency, int num_phases) {
  const auto model = alouette::assembleSpectral(makeBarrierSystem(num_phases));
  std::string case_name = "barrier";
  if (num_phases != 3) {
    case_name += std::to_string(num_phases);
  }
  for (const auto fft : {FftKind::R2C, FftKind::C2C}) {
    for (const bool abm : {false, true}) {
      const std::string scheme = abm ? "abm" : "ssi";
      const std::string label = case_name + "/" + fftTag(fft) + "/" + scheme;
      auto host = makeSolver(grid, *model, abm, comm, fft, ExecutionKind::Host);
      const auto init = initBarrierState(*host, num_phases);
      host->restoreHostState(init, 0.0, "", {}, {});

      std::unique_ptr<StabilizedSemiImplicit> dev;
      if (check_device) {
        dev = makeSolver(grid, *model, abm, comm, fft, ExecutionKind::Device);
        dev->restoreHostState(init, 0.0, "", {}, {});
      }

      double worst = 0.0;
      std::unique_ptr<StabilizedSemiImplicit> resumed_from_host;
      std::unique_ptr<StabilizedSemiImplicit> resumed_from_dev;
      const std::string host_path = "eq_qual_" + mode + "_" + case_name + "_host_" +
                                    fftTag(fft) + "_" + scheme + ".h5";
      const std::string dev_path = "eq_qual_" + mode + "_" + case_name + "_dev_" +
                                   fftTag(fft) + "_" + scheme + ".h5";

      for (int step = 1; step <= kSteps; ++step) {
        host->step();
        if (dev) {
          const auto before = alouette::fieldTransfers();
          dev->step();
          const auto after = alouette::fieldTransfers();
          if (residency && step >= 2) {
            requireAll(noHostDeviceTransfers(before, after),
                       label + ": warmed step transferred across Host/Device", comm);
          }
          const double e_host = host->lyapunov();
          const double e_dev = dev->lyapunov();
          requireAll(std::isfinite(e_host) && std::isfinite(e_dev),
                     label + ": non-finite Lyapunov energy", comm);
          requireAll(std::abs(e_host - e_dev) < kTolerance, label + ": energy mismatch", comm);
          requireAll(std::abs(host->time() - dev->time()) < kTolerance, label + ": clock mismatch",
                     comm);
          worst = std::max(worst,
                           maxFieldError(host->stageHostState(), dev->stageHostState(), comm));
        } else {
          requireAll(std::isfinite(host->lyapunov()), label + ": non-finite Host energy", comm);
          requireAll(allFinite(host->stageHostState(), comm), label + ": non-finite Host state",
                     comm);
        }

        if (step == kRestartStep) {
          requireAll(!abm || host->integrationMetadata().history == "saved",
                     label + ": missing Host ABM history", comm);
          host->saveCheckpoint(host_path);
          resumed_from_host =
              makeSolver(grid, *model, abm, comm, fft,
                         check_device ? ExecutionKind::Device : ExecutionKind::Host);
          resumed_from_host->loadCheckpoint(host_path);
          requireAll(
              resumed_from_host->integrationMetadata().history ==
                      host->integrationMetadata().history &&
                  std::abs(resumed_from_host->time() - host->time()) < kTolerance,
              label + ": Host->peer restart lost history or time", comm);
          worst = std::max(
              worst, maxFieldError(host->stageHostState(), resumed_from_host->stageHostState(),
                                   comm));
          if (rank == 0) {
            std::remove(host_path.c_str());
          }

          if (dev) {
            requireAll(!abm || dev->integrationMetadata().history == "saved",
                       label + ": missing Device ABM history", comm);
            dev->saveCheckpoint(dev_path);
            resumed_from_dev = makeSolver(grid, *model, abm, comm, fft, ExecutionKind::Host);
            resumed_from_dev->loadCheckpoint(dev_path);
            requireAll(
                resumed_from_dev->integrationMetadata().history ==
                        dev->integrationMetadata().history &&
                    std::abs(resumed_from_dev->time() - dev->time()) < kTolerance,
                label + ": Device->Host restart lost history or time", comm);
            worst = std::max(
                worst, maxFieldError(host->stageHostState(), resumed_from_dev->stageHostState(),
                                     comm));
            if (rank == 0) {
              std::remove(dev_path.c_str());
            }
          }
        } else if (resumed_from_host) {
          resumed_from_host->step();
          worst = std::max(
              worst, maxFieldError(host->stageHostState(), resumed_from_host->stageHostState(),
                                   comm));
          requireAll(std::abs(resumed_from_host->time() - host->time()) < kTolerance,
                     label + ": Host->peer restart clock mismatch", comm);
          if (resumed_from_dev) {
            resumed_from_dev->step();
            worst = std::max(
                worst, maxFieldError(host->stageHostState(), resumed_from_dev->stageHostState(),
                                     comm));
            requireAll(std::abs(resumed_from_dev->time() - host->time()) < kTolerance,
                       label + ": Device->Host restart clock mismatch", comm);
          }
        }
      }

      requireAll(worst < kTolerance, label + ": field parity exceeded tolerance", comm);
      if (rank == 0) {
        std::printf("PASS %s/%s max_error=%.3e%s\n", label.c_str(),
                    check_device ? "device" : "host", worst,
                    residency ? " H2D/D2H=0" : "");
      }
    }
  }
}

/// \brief Run one recipe across R2C/C2C and SSI/ABM, checking parity, energy, mass, and derived.
/// \param name Short recipe label.
/// \param model Assembled recipe model.
/// \param legacy Optional legacy Host reference model (compared on SSI).
/// \param init_fn Callable producing the initial Host state for a solver.
/// \param conserved_slot Optional conserved field slot index (`-1` if none).
/// \param derived_names Derived output identifiers to check.
/// \param grid Periodic mesh.
/// \param comm Participating MPI communicator.
/// \param rank World rank.
/// \param check_device Run Device execution against Host assembled reference.
/// \param residency Require zero warmed H2D/D2H explicit Field transfers.
template <class InitFn>
void runRecipeSuite(const std::string& name, const Model& model, const Model* legacy,
                    InitFn&& init_fn, int conserved_slot,
                    const std::vector<std::string>& derived_names, const SpectralGrid& grid,
                    MPI_Comm comm, int rank, bool check_device, bool residency) {
  const std::size_t global_cells =
      static_cast<std::size_t>(grid.Nx) * static_cast<std::size_t>(grid.Ny) *
      static_cast<std::size_t>(grid.Nz);

  for (const auto fft : {FftKind::R2C, FftKind::C2C}) {
    for (const bool abm : {false, true}) {
      const std::string scheme = abm ? "abm" : "ssi";
      const std::string label = name + "/" + fftTag(fft) + "/" + scheme;
      auto host = makeSolver(grid, model, abm, comm, fft, ExecutionKind::Host);
      const auto init = init_fn(*host);
      host->restoreHostState(init, 0.0, "", {}, {});

      const double mass_0 = conserved_slot >= 0
                                ? globalMean(init, static_cast<std::size_t>(conserved_slot),
                                             global_cells, comm)
                                : 0.0;

      std::unique_ptr<StabilizedSemiImplicit> legacy_host;
      if (legacy != nullptr && !abm) {
        legacy_host = makeSolver(grid, *legacy, false, comm, fft, ExecutionKind::Host);
        legacy_host->restoreHostState(init, 0.0, "", {}, {});
      }

      std::unique_ptr<StabilizedSemiImplicit> dev;
      if (check_device) {
        dev = makeSolver(grid, model, abm, comm, fft, ExecutionKind::Device);
        dev->restoreHostState(init, 0.0, "", {}, {});
      }

      double worst_host_dev = 0.0;
      double worst_legacy = 0.0;
      for (int step = 1; step <= kSteps; ++step) {
        host->step();
        if (legacy_host) {
          legacy_host->step();
          worst_legacy = std::max(
              worst_legacy,
              maxFieldError(legacy_host->stageHostState(), host->stageHostState(), comm));
        }
        if (dev) {
          const auto before = alouette::fieldTransfers();
          dev->step();
          const auto after = alouette::fieldTransfers();
          if (residency && step >= 2) {
            requireAll(noHostDeviceTransfers(before, after),
                       label + ": warmed step transferred across Host/Device", comm);
          }
          const double e_host = host->lyapunov();
          const double e_dev = dev->lyapunov();
          requireAll(std::isfinite(e_host) && std::isfinite(e_dev),
                     label + ": non-finite Lyapunov energy", comm);
          requireAll(std::abs(e_host - e_dev) < kTolerance, label + ": energy mismatch", comm);
          worst_host_dev = std::max(
              worst_host_dev, maxFieldError(host->stageHostState(), dev->stageHostState(), comm));
        } else {
          requireAll(std::isfinite(host->lyapunov()), label + ": non-finite Host energy", comm);
          requireAll(allFinite(host->stageHostState(), comm), label + ": non-finite Host state",
                     comm);
        }
      }

      if (legacy_host) {
        requireAll(worst_legacy < kTolerance, label + ": assembled vs legacy mismatch", comm);
        if (check_device && dev) {
          const double dev_vs_legacy =
              maxFieldError(legacy_host->stageHostState(), dev->stageHostState(), comm);
          requireAll(dev_vs_legacy < kTolerance, label + ": device vs legacy mismatch", comm);
        }
      }
      if (dev) {
        requireAll(worst_host_dev < kTolerance, label + ": device vs host mismatch", comm);
      }

      if (conserved_slot >= 0) {
        const auto host_final = host->stageHostState();
        const double host_mass = globalMean(host_final, static_cast<std::size_t>(conserved_slot),
                                            global_cells, comm);
        requireAll(std::abs(host_mass - mass_0) < kTolerance,
                   label + ": Host mass conservation violated", comm);
        if (dev) {
          const auto dev_final = dev->stageHostState();
          const double dev_mass = globalMean(dev_final, static_cast<std::size_t>(conserved_slot),
                                             global_cells, comm);
          requireAll(std::abs(dev_mass - mass_0) < kTolerance,
                     label + ": Device mass conservation violated", comm);
        }
      }

      checkDerivedFields(model, *host, dev.get(), derived_names, label, comm, check_device);
      if (rank == 0) {
        std::printf("PASS %s/%s max_error=%.3e legacy_err=%.3e%s\n", label.c_str(),
                    check_device ? "device" : "host", worst_host_dev, worst_legacy,
                    residency ? " H2D/D2H=0" : "");
      }
    }
  }
}

/// \brief Verify exact selective derivative and flux workload byte counts against capabilities.
/// \param solver Solver whose workload report is checked.
/// \param label Log/failure context.
/// \param expect_zero_deriv Expect zero derivative bytes.
/// \param expect_zero_flux Expect zero flux bytes.
/// \param comm Participating MPI communicator.
void checkWorkloadBytes(const StabilizedSemiImplicit& solver, const std::string& label,
                        bool expect_zero_deriv, bool expect_zero_flux, MPI_Comm comm) {
  const auto report = solver.workloadReport();
  const auto& model = solver.model();
  const int dim = report.derivative_dim;
  std::size_t expected_deriv = 0;
  std::size_t expected_flux = 0;
  for (int a = 0; a < model.nFields(); ++a) {
    const auto cap = model.fieldCapabilities(a);
    const std::size_t deriv_slabs =
        static_cast<std::size_t>(cap.needs_gradient ? dim : 0) + (cap.needs_laplacian ? 1u : 0u);
    const std::size_t flux_slabs = static_cast<std::size_t>(cap.has_flux ? dim : 0);
    expected_deriv += deriv_slabs * report.local_real_cells * sizeof(double);
    expected_flux += flux_slabs * report.local_real_cells * sizeof(double);
  }
  requireAll(report.derivative_bytes == expected_deriv,
             label + ": derivative_bytes does not match fieldCapabilities", comm);
  requireAll(report.flux_bytes == expected_flux,
             label + ": flux_bytes does not match fieldCapabilities", comm);
  if (expect_zero_deriv) {
    requireAll(report.derivative_bytes == 0 && !report.needs_gradients,
               label + ": expected zero derivative_bytes and needs_gradients=false", comm);
  } else {
    requireAll(report.derivative_bytes > 0 && report.needs_gradients,
               label + ": expected positive derivative_bytes and needs_gradients=true", comm);
  }
  if (expect_zero_flux) {
    requireAll(report.flux_bytes == 0, label + ": expected zero flux_bytes", comm);
  } else {
    requireAll(report.flux_bytes > 0, label + ": expected positive flux_bytes", comm);
  }
}

/// \brief Verify `derived_scratch` allocation, unused zero-size slots, and pointer reuse.
/// \param solver Inspectable solver instance.
/// \param expect_residency Expected residency of live derived scratch slabs.
/// \param expect_unused_slot When true, assert exactly one unused zero-size slot exists.
/// \param check_transfers Require zero H2D/D2H transfers during warmed steps 2..5.
/// \param label Log/failure context.
/// \param comm Participating MPI communicator.
void checkDerivedScratchReuse(InspectableSolver& solver, FieldResidency expect_residency,
                              bool expect_unused_slot, bool check_transfers,
                              const std::string& label, MPI_Comm comm) {
  const auto* ops = solver.ops();
  requireAll(ops != nullptr, label + ": stepOps() returned null", comm);

  solver.step();
  const auto& scratch = ops->derived_scratch;
  requireAll(!scratch.empty(), label + ": expected non-empty derived_scratch", comm);

  const std::size_t local_cells = solver.workloadReport().local_real_cells;
  std::vector<SlabIdentity> baseline;
  baseline.reserve(scratch.size());
  std::size_t live_count = 0;
  std::size_t empty_count = 0;
  for (const auto& slab : scratch) {
    SlabIdentity id{slab.size(), rawResidentPtr(slab), slab.residency()};
    if (id.size == 0) {
      ++empty_count;
    } else {
      ++live_count;
      requireAll(id.size == local_cells, label + ": live derived_scratch size mismatch", comm);
      requireAll(id.residency == expect_residency,
                 label + ": live derived_scratch residency mismatch", comm);
    }
    baseline.push_back(id);
  }
  requireAll(live_count > 0, label + ": expected at least one live derived_scratch slot", comm);
  if (expect_unused_slot) {
    requireAll(scratch.size() == 2 && live_count == 1 && empty_count == 1,
               label + ": expected one live and one empty reporting-only scratch slot", comm);
  }

  for (int step = 2; step <= 5; ++step) {
    const auto before = alouette::fieldTransfers();
    solver.step();
    const auto after = alouette::fieldTransfers();
    if (check_transfers) {
      requireAll(noHostDeviceTransfers(before, after),
                 label + ": warmed scratch-reuse step transferred across Host/Device", comm);
    }
    requireAll(scratch.size() == baseline.size(),
               label + ": derived_scratch vector resized across steps", comm);
    for (std::size_t i = 0; i < scratch.size(); ++i) {
      requireAll(scratch[i].size() == baseline[i].size &&
                     rawResidentPtr(scratch[i]) == baseline[i].ptr &&
                     scratch[i].residency() == baseline[i].residency,
                 label + ": derived_scratch slot reallocated across steps", comm);
    }
  }
}

/// \brief Verify selective memory, `derived_scratch` reuse, and concurrent independent solvers.
/// \param grid Periodic mesh.
/// \param comm Participating MPI communicator.
/// \param rank World rank.
/// \param check_device Run checks on Device solvers (otherwise Host).
/// \param check_transfers Require zero H2D/D2H transfers during warmed steps.
void runMemoryScratchAndConcurrency(const SpectralGrid& grid, MPI_Comm comm, int rank,
                                    bool check_device, bool check_transfers) {
  const ExecutionKind exec = check_device ? ExecutionKind::Device : ExecutionKind::Host;
  const FieldResidency residency = check_device ? FieldResidency::Device : FieldResidency::Host;
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.

  const auto heat_model = alouette::assembleSpectral(makeHeatSystem());
  const auto gp_const_model = alouette::assembleSpectral(alouette::grandPotential(makeGpConstParams()));
  const auto tp_params = makeThermalParams();
  const auto thermal_model = alouette::assembleSpectral(alouette::thermalPhaseField(tp_params, 0.08));
  const auto gp_var_model = alouette::assembleSpectral(alouette::grandPotential(makeGpVarParams()));
  const auto selective_model = alouette::assembleSpectral(makeSelectiveDerivedSystem());

  InspectableSolver heat_solver(grid, *heat_model, kDt, opaque, FftKind::R2C, exec);
  InspectableSolver gp_const_solver(grid, *gp_const_model, kDt, opaque, FftKind::R2C, exec);
  InspectableSolver thermal_solver(grid, *thermal_model, kDt, opaque, FftKind::R2C, exec);
  InspectableSolver gp_var_solver(grid, *gp_var_model, kDt, opaque, FftKind::R2C, exec);
  InspectableSolver selective_solver(grid, *selective_model, kDt, opaque, FftKind::R2C, exec);

  checkWorkloadBytes(heat_solver, "workload/heat", true, true, comm);
  checkWorkloadBytes(gp_const_solver, "workload/gp_const", true, true, comm);
  checkWorkloadBytes(thermal_solver, "workload/thermal", false, false, comm);
  checkWorkloadBytes(gp_var_solver, "workload/gp_varmob", false, false, comm);

  thermal_solver.restoreHostState(initTwoField(thermal_solver, 1.3), 0.0, "", {}, {});
  checkDerivedScratchReuse(thermal_solver, residency, false, check_transfers,
                           "scratch/thermal", comm);

  auto sel_init = selective_solver.stageHostState();
  for (int k = 0; k < sel_init[0].extent(2); ++k) {
    for (int j = 0; j < sel_init[0].extent(1); ++j) {
      for (int i = 0; i < sel_init[0].extent(0); ++i) {
        const double x = (selective_solver.localX0() + i) * grid.dx;
        const double y = (selective_solver.localY0() + j) * grid.dy;
        sel_init[0].host(i, j, k) = 0.5 + 0.15 * std::sin(x + y);
      }
    }
  }
  selective_solver.restoreHostState(sel_init, 0.0, "", {}, {});
  checkDerivedScratchReuse(selective_solver, residency, true, check_transfers,
                           "scratch/selective_derived", comm);

  // Two independent solver instances alive simultaneously and stepped interleaved.
  auto thermal_ref = makeSolver(grid, *thermal_model, false, comm, FftKind::R2C, ExecutionKind::Host);
  auto gp_var_ref = makeSolver(grid, *gp_var_model, false, comm, FftKind::R2C, ExecutionKind::Host);
  const auto tp_init = initTwoField(*thermal_ref, 1.3);
  const auto gp_init = initTwoField(*gp_var_ref, 0.45);
  thermal_ref->restoreHostState(tp_init, 0.0, "", {}, {});
  gp_var_ref->restoreHostState(gp_init, 0.0, "", {}, {});
  for (int step = 0; step < 4; ++step) {
    thermal_ref->step();
  }
  for (int step = 0; step < 4; ++step) {
    gp_var_ref->step();
  }

  auto thermal_live = makeSolver(grid, *thermal_model, false, comm, FftKind::R2C, exec);
  auto gp_var_live = makeSolver(grid, *gp_var_model, false, comm, FftKind::R2C, exec);
  thermal_live->restoreHostState(tp_init, 0.0, "", {}, {});
  gp_var_live->restoreHostState(gp_init, 0.0, "", {}, {});
  for (int step = 0; step < 4; ++step) {
    thermal_live->step();
    gp_var_live->step();
  }
  const double tp_err =
      maxFieldError(thermal_ref->stageHostState(), thermal_live->stageHostState(), comm);
  const double gp_err =
      maxFieldError(gp_var_ref->stageHostState(), gp_var_live->stageHostState(), comm);
  requireAll(tp_err < kTolerance && gp_err < kTolerance,
             "concurrent solvers: field mismatch against isolated Host references", comm);
  requireAll(std::abs(thermal_ref->lyapunov() - thermal_live->lyapunov()) < kTolerance &&
                 std::abs(gp_var_ref->lyapunov() - gp_var_live->lyapunov()) < kTolerance,
             "concurrent solvers: energy mismatch against isolated Host references", comm);

  if (rank == 0) {
    std::printf("PASS selective_memory/scratch_reuse/concurrent/%s tp_err=%.3e gp_err=%.3e\n",
                check_device ? "device" : "host", tp_err, gp_err);
  }
}

/// \brief Verify negative controls for unsupported execution/transport combinations.
/// \param grid Periodic mesh.
/// \param comm Participating MPI communicator.
/// \param rank World rank.
void runNegativeControls(const SpectralGrid& grid, MPI_Comm comm, int rank) {
  const auto model = alouette::assembleSpectral(makeHeatSystem());
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.

  bool host_aware_refused = false;
  try {
    StabilizedSemiImplicit bad(grid, *model, kDt, opaque, FftKind::R2C, ExecutionKind::Host,
                               DeviceTransport::Aware);
    (void)bad;
  } catch (const std::invalid_argument&) {
    host_aware_refused = true;
  }
  requireAll(host_aware_refused, "Host + DeviceTransport::Aware was not refused", comm);

  if (!alouette::deviceExecutionCompiled()) {
    bool device_refused = false;
    try {
      StabilizedSemiImplicit bad(grid, *model, kDt, opaque, FftKind::R2C, ExecutionKind::Device);
      (void)bad;
    } catch (const std::invalid_argument&) {
      device_refused = true;
    }
    requireAll(device_refused, "Device execution without GPU build was not refused", comm);
  }
  if (rank == 0) {
    std::printf("PASS negative_controls host+aware_refused=true device_compiled=%s\n",
                alouette::deviceExecutionCompiled() ? "true" : "false");
  }
}

/// \brief Exercise `DeviceTransport::Aware` on distributed Device runs without silent fallback.
/// \param name Case label.
/// \param model Assembled model to step.
/// \param init_fn Callable producing the initial Host state.
/// \param grid Periodic mesh.
/// \param fft Transform representation.
/// \param comm Participating MPI communicator.
/// \param rank World rank.
template <class InitFn>
void checkAwareTransport(const std::string& name, const Model& model, InitFn&& init_fn,
                         const SpectralGrid& grid, FftKind fft, MPI_Comm comm, int rank) {
  const std::string label = name + "/" + fftTag(fft);
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.

  std::unique_ptr<StabilizedSemiImplicit> aware;
  int local_refused = 0;
  int local_explicit_refusal = 0;
  std::string err_text;
  try {
    aware = std::make_unique<StabilizedSemiImplicit>(grid, model, kDt, opaque, fft,
                                                     ExecutionKind::Device,
                                                     DeviceTransport::Aware);
  } catch (const std::exception& e) {
    local_refused = 1;
    err_text = toLower(e.what());
    if (err_text.find("gpu-aware") != std::string::npos ||
        err_text.find("cuda-aware") != std::string::npos) {
      local_explicit_refusal = 1;
    }
  }

  int any_refused = 0;
  int all_explicit = 0;
  MPI_Allreduce(&local_refused, &any_refused, 1, MPI_INT, MPI_MAX, comm);
  MPI_Allreduce(&local_explicit_refusal, &all_explicit, 1, MPI_INT, MPI_MIN, comm);
  if (any_refused) {
    int all_refused = 0;
    MPI_Allreduce(&local_refused, &all_refused, 1, MPI_INT, MPI_MIN, comm);
    requireAll(all_refused == 1 && all_explicit == 1,
               label + ": aware transport threw unexpected/non-explicit error: " + err_text, comm);
    if (rank == 0) {
      std::printf("REFUSED %s transport=aware (no GPU-aware MPI)\n", label.c_str());
    }
    return;
  }

  requireAll(aware->cudaTransport() == DeviceTransport::Aware,
             label + ": aware solver silently downgraded transport", comm);
  StabilizedSemiImplicit staged(grid, model, kDt, opaque, fft, ExecutionKind::Device,
                                DeviceTransport::Staged);
  const auto init = init_fn(staged);
  staged.restoreHostState(init, 0.0, "", {}, {});
  aware->restoreHostState(init, 0.0, "", {}, {});
  for (int step = 0; step < 4; ++step) {
    staged.step();
    aware->step();
  }
  const double err = maxFieldError(staged.stageHostState(), aware->stageHostState(), comm);
  const double e_err = std::abs(staged.lyapunov() - aware->lyapunov());
  requireAll(err < kTolerance && e_err < kTolerance,
             label + ": aware transport differs from staged transport", comm);
  if (rank == 0) {
    std::printf("PASS %s transport=aware (shared-GPU correctness only) max_error=%.3e\n",
                label.c_str(), err);
  }
}

}  // namespace

/// \brief Run the requested qualification mode.
/// \param argc Argument count (expects 2).
/// \param argv Argument vector (`argv[1]` selects qualification mode).
/// \return Zero on success, non-zero on failure.
int main(int argc, char** argv) {
  const std::string mode = argc >= 2 ? std::string(argv[1]) : std::string();
  const bool device_mode = mode == "device_2d" || mode == "device_3d" || mode == "residency_2d" ||
                           mode == "residency_3d" || mode == "mpi_2d" || mode == "mpi_3d";
  if (device_mode) {
    MPI_Init(&argc, &argv);
    // Sharing one GPU verifies distributed transport correctness, not multi-GPU scaling.
    alouette::Runtime::configureDevice(alouette::Runtime::mpiComm(), true);
  }
  alouette::Runtime::init(argc, argv);

  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  int status = 0;
  try {
    if (argc != 2) {
      throw std::invalid_argument("expected qualification mode argument");
    }
    const bool host_only = mode == "host_2d" || mode == "host_3d";
    const bool mpi_mode = mode == "mpi_2d" || mode == "mpi_3d";
    const bool residency = mode == "residency_2d" || mode == "residency_3d";
    const bool is_3d = mode == "host_3d" || mode == "device_3d" || mode == "residency_3d" ||
                       mode == "mpi_3d";
    if (!host_only && !device_mode) {
      throw std::invalid_argument("unknown qualification mode: " + mode);
    }
    requireAll(mpi_mode ? size == 2 : size == 1, "unexpected MPI rank count for mode " + mode,
               comm);

    const int nz = is_3d ? 4 : 1;
    if (device_mode) {
      char node[MPI_MAX_PROCESSOR_NAME];
      int node_len = 0;
      MPI_Get_processor_name(node, &node_len);
      const auto placement = alouette::Runtime::devicePlacement();
      std::printf("rank=%d node=%.*s device=%d nz=%d transport=staged\n", rank, node_len, node,
                  placement.ordinal, nz);
    }

    const SpectralGrid grid = makeGrid(nz);
    const ThermalPhaseFieldParams tp = makeThermalParams();
    ThermalPhaseField thermal_legacy(tp);
    const auto thermal_q0 = alouette::assembleSpectral(alouette::thermalPhaseField(tp, 0.0));
    const auto thermal_q = alouette::assembleSpectral(alouette::thermalPhaseField(tp, 0.08));

    const GrandPotentialParams gp_params = makeGpConstParams();
    alouette::generated::FreeEnergy_gp_fixture gp_legacy;
    const auto gp_model = alouette::assembleSpectral(alouette::grandPotential(gp_params));

    const GrandPotentialParams gp_var_params = makeGpVarParams();
    alouette::generated::FreeEnergy_gp_varmob gp_var_legacy;
    const auto gp_var_model = alouette::assembleSpectral(alouette::grandPotential(gp_var_params));

    const auto multi_op_model =
        alouette::assembleSpectral(alouette::grandPotential(makeMultiOpGpParams()));

    if (host_only) {
      runNegativeControls(grid, comm, rank);
    }

    runBarrierSuite(grid, mode, comm, rank, device_mode, residency, 3);
    if (device_mode) {
      for (const int num_phases : {30, 64}) {
        if (num_phases <= alouette::kMaxEquationFields &&
            num_phases <= alouette::kMaxBulkLawFields) {
          runBarrierSuite(grid, mode, comm, rank, device_mode, residency, num_phases);
        }
      }
    }

    if (!mpi_mode) {
      runRecipeSuite("thermal_q0", *thermal_q0, &thermal_legacy,
                     [](const StabilizedSemiImplicit& s) { return initTwoField(s, 1.3); }, -1,
                     {"T", "alpha", "h_phi", "hp_phi"}, grid, comm, rank, device_mode, residency);
    }
    runRecipeSuite("thermal_q008", *thermal_q, nullptr,
                   [](const StabilizedSemiImplicit& s) { return initTwoField(s, 1.3); }, -1,
                   {"T", "alpha", "h_phi", "hp_phi"}, grid, comm, rank, device_mode, residency);
    runRecipeSuite("gp_const", *gp_model, &gp_legacy,
                   [](const StabilizedSemiImplicit& s) { return initTwoField(s, 0.45); }, 1,
                   {"mu"}, grid, comm, rank, device_mode, residency);
    runRecipeSuite("gp_varmob", *gp_var_model, &gp_var_legacy,
                   [](const StabilizedSemiImplicit& s) { return initTwoField(s, 0.45); }, 1,
                   {"mu"}, grid, comm, rank, device_mode, residency);
    runRecipeSuite("multi_op_gp", *multi_op_model, nullptr,
                   [](const StabilizedSemiImplicit& s) { return initThreeOp(s, true); }, 3,
                   {"mu", "gp_sum_eta2", "gp_omega"}, grid, comm, rank, device_mode, residency);

    if (host_only || mode == "device_2d" || residency) {
      runMemoryScratchAndConcurrency(grid, comm, rank, device_mode, residency);
    }

    if (mpi_mode) {
      runNegativeControls(grid, comm, rank);
      const auto driven_ch = alouette::assembleSpectral(makeDrivenChSystem());
      for (const auto fft : {FftKind::R2C, FftKind::C2C}) {
        checkAwareTransport("driven_ch", *driven_ch, initDrivenCh, grid, fft, comm, rank);
        checkAwareTransport("thermal_q008", *thermal_q,
                            [](const StabilizedSemiImplicit& s) { return initTwoField(s, 1.3); },
                            grid, fft, comm, rank);
        checkAwareTransport("gp_varmob", *gp_var_model,
                            [](const StabilizedSemiImplicit& s) { return initTwoField(s, 0.45); },
                            grid, fft, comm, rank);
        checkAwareTransport("multi_op_gp", *multi_op_model,
                            [](const StabilizedSemiImplicit& s) { return initThreeOp(s, true); },
                            grid, fft, comm, rank);
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rank %d qualification (%s): %s\n", rank, mode.c_str(), e.what());
    if (size > 1) {
      MPI_Abort(comm, 1);
    }
    status = 1;
  }

  alouette::Runtime::finalize();
  if (device_mode) {
    MPI_Finalize();
  }
  return status;
}
