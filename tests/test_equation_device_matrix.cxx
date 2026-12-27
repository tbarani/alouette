// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_device_matrix.cxx
 * \brief Qualify assembled heat and phase-field solvers against a standalone discrete DFT.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/equations/Recipes.h"
#include "alouette/models/ThermalPhaseField.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "free_energy_gp_fixture.h"
#include "free_energy_gp_varmob.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using alouette::ExecutionKind;
using alouette::FftKind;
using alouette::StabilizedSemiImplicit;
using Values = std::vector<double>;
using Spectrum = std::vector<std::complex<double>>;
constexpr double period = 2.0 * std::numbers::pi;
constexpr double dt = 0.02;
constexpr double capacity = 2.0;
constexpr double mobility = 0.7;
constexpr double kappa = 0.3;
constexpr double barrier = 0.8;
constexpr double conductivity = 0.6;
constexpr double tolerance = 2e-11;
enum class EquationKind { Heat, AllenCahn, ClosedCH, DrivenCH };

/// \brief Small periodic mesh with a normalized, full-complex direct DFT.
struct Reference {
  int nz;                  ///< Number of z planes.
  int cells;               ///< Global number of samples.
  Spectrum basis;          ///< Forward Fourier basis, mode-major.
  Values q;                ///< Squared wave numbers (period 2 pi).
  std::vector<bool> kept;  ///< Nonlinear two-thirds filter.
  static constexpr int nx = 8;  ///< Number of x samples.
  static constexpr int ny = 8;  ///< Number of y samples.

  /// \brief Build the reference Fourier basis.
  /// \param planes Number of z planes.
  explicit Reference(int planes)
      : nz(planes), cells(nx * ny * nz), basis(cells * cells), q(cells), kept(cells) {
    for (int m = 0; m < cells; ++m) {
      const auto [a, b, c] = coordinate(m);
      const int i = a < nx / 2 ? a : a - nx;
      const int j = b < ny / 2 ? b : b - ny;
      const int k = c < (nz + 1) / 2 ? c : c - nz;
      q[m] = i * i + j * j + k * k;
      kept[m] = std::abs(i) <= nx / 3 && std::abs(j) <= ny / 3 && std::abs(k) <= nz / 3;
      for (int p = 0; p < cells; ++p) {
        const auto [x, y, z] = coordinate(p);
        const double phase = static_cast<double>(i * x) / nx +
                             static_cast<double>(j * y) / ny +
                             static_cast<double>(k * z) / nz;
        basis[m * cells + p] = std::polar(1.0, -period * phase);
      }
    }
  }

  /// \brief Unflatten a row-major index.
  /// \param p Flat index.
  /// \return Coordinates in x,y,z order.
  static std::array<int, 3> coordinate(int p) { return {p % nx, p / nx % ny, p / (nx * ny)}; }

  /// \brief Compute normalized Fourier coefficients.
  /// \param u Real samples.
  /// \return Full spectrum.
  Spectrum forward(const Values& u) const {
    Spectrum out(cells);
    for (int m = 0; m < cells; ++m) {
      for (int p = 0; p < cells; ++p) {
        out[m] += basis[m * cells + p] * u[p];
      }
      out[m] /= cells;
    }
    return out;
  }

  /// \brief Evaluate the real inverse Fourier series.
  /// \param u Fourier coefficients.
  /// \return Real samples.
  Values inverse(const Spectrum& u) const {
    Values out(cells);
    for (int m = 0; m < cells; ++m) {
      for (int p = 0; p < cells; ++p) {
        out[p] += (std::conj(basis[m * cells + p]) * u[m]).real();
      }
    }
    return out;
  }

  /// \brief Build a nonuniform field with modes in every active dimension.
  /// \return Initial samples.
  Values initial() const {
    Values u(cells);
    for (int p = 0; p < cells; ++p) {
      const auto [x, y, z] = coordinate(p);
      u[p] = 0.27 + 0.09 * std::cos(period * x / nx) -
             0.07 * std::sin(period * y / ny);
      if (nz > 1) {
        u[p] += 0.05 * std::cos(period * (static_cast<double>(x) / nx +
                                        static_cast<double>(z) / nz));
      }
    }
    return u;
  }

  /// \brief Evaluate and filter the independent explicit PDE contributions.
  /// \param kind Equation under test.
  /// \param u Current samples.
  /// \return Filtered nonlinear forcing spectrum.
  Spectrum forcing(EquationKind kind, const Values& u) const {
    if (kind == EquationKind::Heat) {
      return Spectrum(cells);
    }
    Values bulk(cells), reaction(cells);
    for (int p = 0; p < cells; ++p) {
      const double v = u[p];
      bulk[p] = 2 * barrier * v * (1 - v) * (1 - 2 * v);
      reaction[p] = (0.32 - 0.45 * v * v) / capacity;
    }
    auto out = forward(bulk);
    const auto source = kind == EquationKind::DrivenCH ? forward(reaction) : Spectrum(cells);
    for (int m = 0; m < cells; ++m) {
      const double factor = kind == EquationKind::AllenCahn ? 1.0 : q[m];
      out[m] = kept[m] ? source[m] - mobility * factor * out[m] / capacity : 0.0;
    }
    return out;
  }

  /// \brief Advance by SSI or AB2 with two iterated trapezoidal corrections.
  /// \param kind Equation under test.
  /// \param abm Whether ABM is enabled.
  /// \param u Current samples.
  /// \param previous Previous explicit forcing; empty on first step.
  /// \return Accepted samples.
  Values advance(EquationKind kind, bool abm, const Values& u, Spectrum& previous) const {
    const auto old = forward(u);
    const auto now = forcing(kind, u);
    const auto solve = [&](const Spectrum& a, double aw, const Spectrum& b, double bw) {
      Spectrum next(cells);
      for (int m = 0; m < cells; ++m) {
        double decay = conductivity * q[m] / capacity;
        if (kind != EquationKind::Heat) {
          decay = mobility * kappa * q[m] / capacity;
          if (kind != EquationKind::AllenCahn) {
            decay *= q[m];
          }
        }
        next[m] = (old[m] + dt * (aw * a[m] + bw * b[m])) / (1 + dt * decay);
      }
      return inverse(next);
    };
    auto next = abm && !previous.empty() ? solve(now, 1.5, previous, -0.5)
                                         : solve(now, 1.0, now, 0.0);
    if (abm) {
      for (int i = 0; i < 2; ++i) {
        next = solve(forcing(kind, next), 0.5, now, 0.5);
      }
    }
    previous = now;
    return next;
  }

  /// \brief Integrate the double-well and spectral gradient energy.
  /// \param u Real samples.
  /// \return Total discrete energy.
  double energy(const Values& u) const {
    double density = 0.0;
    const auto modes = forward(u);
    for (int p = 0; p < cells; ++p) {
      const double well = u[p] * (1 - u[p]);
      density += barrier * well * well / cells + 0.5 * kappa * q[p] * std::norm(modes[p]);
    }
    return density * period * period * (nz == 1 ? 1.0 : period);
  }
};

/// \brief Check a condition on every rank before continuing collectively.
/// \param ok Local result.
/// \param message Failure description.
void requireAll(bool ok, const std::string& message) {
  int local = ok ? 1 : 0;
  int all = 0;
  MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!all) {
    throw std::runtime_error(message);
  }
}

/// \brief Compare every local sample and the global mean against the reference.
/// \param solver Solver whose local partition is checked.
/// \param expected Global expected samples.
/// \param label Failure context.
/// \return Maximum absolute error on this rank.
double checkField(const StabilizedSemiImplicit& solver, const Values& expected,
                const std::string& label) {
  const auto state = solver.stageHostState();
  const auto& field = state.front();
  double max_error = 0.0;
  double local_sum = 0.0;
  for (int z = 0; z < field.extent(2); ++z) {
    for (int y = 0; y < field.extent(1); ++y) {
      for (int x = 0; x < field.extent(0); ++x) {
        const int p = ((z + solver.localZ0()) * Reference::ny + y + solver.localY0()) *
                          Reference::nx + x + solver.localX0();
        const double value = field.host(x, y, z);
        local_sum += value;
        const double error = std::abs(value - expected[p]);
        max_error = std::isfinite(error) ? std::max(max_error, error) : INFINITY;
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local_sum, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  for (double value : expected) {
    total -= value;
  }
  requireAll(max_error < tolerance && std::abs(total) / expected.size() < tolerance,
             label + ": full field or global mean differs from oracle");
  return max_error;
}

/// \brief Run one solver and continue from its checkpoint on the other target.
/// \param ref Independent spectral calculation.
/// \param grid Global periodic mesh.
/// \param equation Physics case.
/// \param fft FFT storage kind.
/// \param abm Use AB2 with two AM2 iterations.
/// \param target Initial execution target.
/// \param peer Restart execution target.
/// \param comm Solver communicator.
/// \param residency Require no explicit bulk Field transfer during warmed steps.
/// \param run Unique CTest family tag for checkpoint files.
/// \param rank World rank.
void runCase(const Reference& ref, const alouette::SpectralGrid& grid, EquationKind equation,
             FftKind fft, bool abm, ExecutionKind target, ExecutionKind peer, MPI_Comm comm,
             bool residency, const std::string& run, int rank) {
  using namespace alouette;
  const bool heat_case = equation == EquationKind::Heat;
  const bool ac = equation == EquationKind::AllenCahn;
  const bool driven = equation == EquationKind::DrivenCH;
  const std::string name = heat_case ? "heat" : ac ? "ac" : driven ? "driven_ch" : "closed_ch";
  const std::string label = name + (fft == FftKind::R2C ? "/r2c" : "/c2c") +
                            (abm ? "/abm" : "/ssi") +
                            (target == ExecutionKind::Device ? "/device" : "/host");
  EquationSystem system(name);
  system.addField("u", ac || heat_case ? FieldLayout::Nonconserved : FieldLayout::Conserved,
                  0.0, heat_case ? 0.0 : kappa);
  if (heat_case) {
    system.addEquation(heat("u", capacity, conductivity));
  } else {
    system.addBulkEnergy(doubleWellZeroOne("well", "u", barrier));
    auto eq = ac ? allenCahn("u", capacity, mobility, kappa, "well")
                 : cahnHilliard("u", capacity, mobility, kappa, "well");
    if (driven) {
      // Exercise repeated-expression fusion against the unsplit DFT oracle.
      eq.add(reaction("0.16 - 0.225*u*u")).add(reaction("0.16 - 0.225*u*u"));
    }
    system.addEquation(eq);
  }
  const auto model = assembleSpectral(system);
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  const auto make = [&](ExecutionKind execution) -> std::unique_ptr<StabilizedSemiImplicit> {
    if (!abm) {
      return std::make_unique<StabilizedSemiImplicit>(grid, *model, dt, opaque, fft, execution,
                                                      DeviceTransport::Staged);
    }
    auto solver = std::make_unique<AdamsBashforthMoulton>(grid, *model, dt, opaque, fft, execution,
                                                        DeviceTransport::Staged);
    solver->setPredictorOrder(2);
    solver->setCorrectorOrder(2);
    solver->setCorrectorSteps(2);
    return solver;
  };
  auto solver = make(target);
  auto u = ref.initial();
  auto state = solver->stageHostState();
  auto& field = state.front();
  for (int z = 0; z < field.extent(2); ++z) {
    for (int y = 0; y < field.extent(1); ++y) {
      for (int x = 0; x < field.extent(0); ++x) {
        field.host(x, y, z) = u[((z + solver->localZ0()) * Reference::ny + y + solver->localY0()) *
                                  Reference::nx + x + solver->localX0()];
      }
    }
  }
  solver->restoreHostState(state, 0.0, "", {}, {});
  double worst = checkField(*solver, u, label);
  Spectrum previous;
  double prior_energy = heat_case ? 0.0 : ref.energy(u);
  if (heat_case) {
    bool refused = false;
    try {
      (void)solver->lyapunov();
    } catch (const std::logic_error&) {
      refused = true;
    }
    requireAll(refused, label + ": heat unexpectedly exposes a Lyapunov energy");
  }
  std::unique_ptr<StabilizedSemiImplicit> resumed;
  const auto path = "eq_matrix_" + run + ".h5";
  for (int step = 1; step <= 6; ++step) {
    const auto before = fieldTransfers();
    solver->step();
    const auto after = fieldTransfers();
    if (residency && step > 1) {
      requireAll(before.host_to_device_calls == after.host_to_device_calls &&
                     before.device_to_host_calls == after.device_to_host_calls,
                 label + ": warmed step copied a Field across Host/Device");
    }
    u = ref.advance(equation, abm, u, previous);
    worst = std::max(worst, checkField(*solver, u, label + " step " + std::to_string(step)));
    requireAll(std::abs(solver->time() - step * dt) < tolerance, label + ": clock");
    if (!heat_case) {
      const double energy = solver->lyapunov();
      requireAll(std::abs(energy - ref.energy(u)) < tolerance, label + ": energy oracle");
      if (!driven) {
        requireAll(energy < prior_energy, label + ": closed energy did not decrease");
      }
      prior_energy = energy;
    }
    if (step == 3) {
      requireAll(!abm || solver->integrationMetadata().history == "saved",
                 label + ": missing ABM history");
      solver->saveCheckpoint(path);
      resumed = make(peer);
      resumed->loadCheckpoint(path);
      requireAll(resumed->integrationMetadata().history == solver->integrationMetadata().history &&
                     resumed->time() == solver->time(),
                 label + ": restart lost history or time");
      worst = std::max(worst, checkField(*resumed, u, label + " at restart"));
      if (rank == 0) {
        std::remove(path.c_str());
      }
    } else if (resumed) {
      resumed->step();
      worst = std::max(worst, checkField(*resumed, u, label + " after restart"));
      requireAll(std::abs(resumed->time() - step * dt) < tolerance, label + ": restart clock");
    }
  }
  double global_error = 0.0;
  MPI_Allreduce(&worst, &global_error, 1, MPI_DOUBLE, MPI_MAX, comm);
  if (rank == 0) {
    std::printf("PASS %s, max_error=%.3e restart=%s%s\n", label.c_str(), global_error,
                peer == ExecutionKind::Device ? "device" : "host",
                residency ? ", warmed explicit Field copies H2D/D2H=0" : "");
  }
}
/**
 * \brief Compare two-field device recipes with independent host kernels.
 * \param name Recipe label.
 * \param legacy Reference host model.
 * \param recipe Assembled device model.
 * \param base Mean of the second field.
 * \param grid Periodic mesh.
 * \param fft Transform convention.
 * \param comm Participating ranks.
 * \param residency Check warmed Field transfers on a single device.
 */
void checkRecipeDevice(const std::string& name, alouette::Model& legacy, alouette::Model& recipe,
                       double base, const alouette::SpectralGrid& grid, FftKind fft, MPI_Comm comm,
                       bool residency) {
  using namespace alouette;
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  StabilizedSemiImplicit host(grid, legacy, dt, opaque, fft, ExecutionKind::Host);
  StabilizedSemiImplicit device(grid, recipe, dt, opaque, fft, ExecutionKind::Device,
                               DeviceTransport::Staged);
  auto state = host.stageHostState();
  for (int k = 0; k < state[0].extent(2); ++k) {
    for (int j = 0; j < state[0].extent(1); ++j) {
      for (int i = 0; i < state[0].extent(0); ++i) {
        const double x = (host.localX0() + i) * grid.dx;
        const double y = (host.localY0() + j) * grid.dy;
        const double z = (host.localZ0() + k) * grid.dz;
        state[0].host(i, j, k) = 0.5 + 0.2 * std::sin(x + y) + 0.1 * std::cos(z);
        state[1].host(i, j, k) = base + 0.2 * std::cos(x - y + z);
      }
    }
  }
  host.restoreHostState(state, 0.0, "", {}, {});
  device.restoreHostState(state, 0.0, "", {}, {});
  for (int step = 0; step < 5; ++step) {
    host.step();
    const auto before = fieldTransfers();
    device.step();
    const auto after = fieldTransfers();
    if (residency && step > 0) {
      requireAll(before.host_to_device_calls == after.host_to_device_calls &&
                     before.device_to_host_calls == after.device_to_host_calls,
                 name + " warmed step transferred a Field");
    }
  }
  const auto expected = host.stageHostState();
  const auto actual = device.stageHostState();
  double worst = 0.0;
  for (int a : {0, 1}) {
    for (int k = 0; k < expected[a].extent(2); ++k) {
      for (int j = 0; j < expected[a].extent(1); ++j) {
        for (int i = 0; i < expected[a].extent(0); ++i) {
          const double error = std::abs(expected[a].host(i, j, k) - actual[a].host(i, j, k));
          worst = std::isfinite(error) ? std::max(worst, error) : HUGE_VAL;
        }
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE, MPI_MAX, comm);
  requireAll(worst < tolerance, name + " device vs legacy host mismatch");
  std::printf("PASS %s/%s/ssi/device max_error=%.3e\n", name.c_str(),
              fft == FftKind::R2C ? "r2c" : "c2c", worst);
}
}  // namespace

/// \brief Run the registered matrix family.
/// \param argc Argument count.
/// \param argv Argument vector (family and active z extent).
/// \return Test status.
int main(int argc, char** argv) {
  const bool managed_device = argc == 3 && !std::string(argv[1]).starts_with("native");
  if (managed_device) {
    MPI_Init(&argc, &argv);
    // Sharing a device tests staged transport correctness, not multi-GPU scaling.
    alouette::Runtime::configureDevice(alouette::Runtime::mpiComm(), true);
  }
  alouette::Runtime::init(argc, argv);
  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0, size = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  int status = 0;
  try {
    if (argc != 3) {
      throw std::invalid_argument("expected matrix family and number of z planes");
    }
    const std::string run(argv[1]);
    const int nz = std::stoi(argv[2]);
    const bool native = run.starts_with("native");
    const bool residency = run == "residency";
    requireAll((run.starts_with("mpi") ? size == 2 : size == 1), "unexpected rank count");
    char node[MPI_MAX_PROCESSOR_NAME];
    int count = 0;
    MPI_Get_processor_name(node, &count);
    if (managed_device) {
      const auto placement = alouette::Runtime::devicePlacement();
      std::printf("rank=%d node=%.*s device=%d transport=staged nz=%d\n",
                  rank, count, node, placement.ordinal, nz);
    }
    const Reference reference(nz);
    const alouette::SpectralGrid grid(Reference::nx, Reference::ny, nz, period, period,
                                     nz == 1 ? 1.0 : period);
    if (!native) {
      const alouette::ThermalPhaseFieldParams tp{2.0, 0.5, 0.4, 1.2, 1.5, 1.8, 0.03, 1.3, 0.2};
      alouette::ThermalPhaseField thermal(tp);
      auto heat_model = alouette::assembleSpectral(alouette::thermalPhaseField(tp));
      alouette::GrandPotentialParams gp{};
      gp.alpha = {0.8, 0.7, 0.0};
      gp.beta = {1.2, 0.2, 0.0};
      gp.mu_eq = 0.1;
      gp.mobility = 0.05;
      gp.barrier_W = 1.0;
      gp.kappa = 0.02;
      alouette::generated::FreeEnergy_gp_fixture generated;
      auto gp_model = alouette::assembleSpectral(alouette::grandPotential(gp));
      // gp_varmob uses M(phi) = 0.05 * (1 - 0.5 h(phi)).
      gp.alpha_mobility = 0.025;
      alouette::generated::FreeEnergy_gp_varmob variable;
      auto variable_model = alouette::assembleSpectral(alouette::grandPotential(gp));
      for (auto fft : {FftKind::R2C, FftKind::C2C}) {
        checkRecipeDevice("thermal", thermal, *heat_model, 1.3, grid, fft, comm, residency);
        checkRecipeDevice("gp", generated, *gp_model, 0.45, grid, fft, comm, residency);
        checkRecipeDevice("gp_varmob", variable, *variable_model, 0.45, grid, fft, comm, residency);
      }
    }
    for (auto equation : {EquationKind::Heat, EquationKind::AllenCahn, EquationKind::ClosedCH,
                          EquationKind::DrivenCH}) {
      for (auto fft : {FftKind::R2C, FftKind::C2C}) {
        for (bool abm : {false, true}) {
          if (!residency) {
            runCase(reference, grid, equation, fft, abm, ExecutionKind::Host,
                    native ? ExecutionKind::Host : ExecutionKind::Device, comm, false, run, rank);
          }
          if (!native) {
            runCase(reference, grid, equation, fft, abm, ExecutionKind::Device,
                    ExecutionKind::Host, comm, residency, run, rank);
          }
        }
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rank %d equation matrix: %s\n", rank, e.what());
    // A backend exception can be rank-local; do not strand peers in collectives.
    if (size > 1) {
      MPI_Abort(comm, 1);
    }
    status = 1;
  }
  alouette::Runtime::finalize();
  if (managed_device) {
    MPI_Finalize();
  }
  return status;
}
