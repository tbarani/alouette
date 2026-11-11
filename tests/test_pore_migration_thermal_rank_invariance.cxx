// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_pore_migration_thermal_rank_invariance.cxx
 * \brief The M-d thermal rank-invariance trio:
 *        `pore_migration.thermal_rank_invariance_{1,2,4}`.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// The M-d rank invariance: the M-c migration fixture with the temperature
// EVOLVING (`evolve_temperature = true`, `E = 0`, `mobility > 0`,
// `diffusivity_vapor > 0`). Both thermal couplings are live under every
// decomposition: field 1 owns flux slabs (the `1 * dim + c` indexing) and field
// 2's density carries the `(rho_T - theta_ref) d_t T` source. The np = 1 entry
// writes an HDF5 anchor (the GLOBAL fields, reassembled from slabs) plus a
// text report; the np = 2/4 entries evolve the same problem, LOAD the anchor
// into a second solver on their own decomposition and memcmp the local slabs
// (the fission_gas / M-c pattern). The Lyapunov is the one non-bit comparison
// (an MPI_Allreduce whose summation order changes with np), checked at 1e-12.
//
// "The path is active" is NOT assumed from the coefficients: the anchor leg
// snapshots the initial `rho`, asserts the field moved by more than a stated
// floor, and accounts for `mean(rho)`'s move with the accumulated model source
//   dt * mean( (rho_phi - b) rate_phi_full + (rho_T - theta_ref) rate_T_full )
// evaluated on the live state (the pointwise rates from the spectral derivative
// view, the model's own lagged bookkeeping). The comparison legs recompute the
// same diagnostics and compare them with the anchor's report.
// ---------------------------------------------------------------------------
namespace {

/// Grid points along x (and y: the box is square).
constexpr int kN = 64;
/// Steps of the pinned problem.
constexpr int kSteps = 20;
/// Time step. `thickness = 0.5` puts omega at 24, so the AC explicit bound is
/// 2/(M 2 omega) = 4.2e-2: 1e-3 has two orders of margin.
constexpr double kDt = 1.0e-3;
constexpr double kTwoPi = 6.283185307179586476925286766559;
/// Interface width: eps/dx = 5.1 at 64^2, the design note's resolution floor.
constexpr double kThickness = 0.5;
/// Pore radius: the collar to the periodic image is Lx/2 - R = 1.64.
constexpr double kRadius = 1.5;
/// Half the imposed temperature contrast. Larger than the M-c fixture's 0.1:
/// the THERMAL source contribution must be non-vacuous on its own, and at
/// psi = psi_eq with T ~ 1 the reference's approximate theta_ref nearly equals
/// rho_T (measured: the signed integral is 5e-9 with kDeltaT = 0.1).
constexpr double kDeltaT = 1.0;
/// The frozen departure `psi - psi_eq` of the pinned state [J/(mol K)]: with
/// psi = psi_eq the thermal coefficient difference is at its smallest, so the
/// activity proof would be measuring the cancellation, not the coupling.
constexpr double kPsiDeparture = 1.0;
/// Number of fields (phi, T, rho).
constexpr int kFields = 3;
/// Derivative axes of the 2D fixture.
constexpr int kDim = 2;
/// The activity floor: `max|rho - rho_ic|` must exceed this (the source moves
/// rho by ~2e-2 over the window; the floor is two decades below that).
constexpr double kRhoChangeFloor = 1.0e-3;
/// The bookkeeping tolerance, relative to the accumulated source's own scale.
constexpr double kSourceRelativeTol = 1.0e-2;
/// The temperature must MOVE over the window (the thermal equation is live).
constexpr double kTemperatureChangeFloor = 1.0e-4;
/// The THERMAL part of the rho source must be a non-vacuous contribution on its
/// own: the total-rho checks above also pass for pure phase kinetics, so this
/// is the assertion that the temperature coupling moves mass. The measure is
/// the accumulated ABSOLUTE contribution (the signed mean of the product can
/// cancel, and then a real term would look vacuous).
constexpr double kThermalSourceFloor = 1.0e-5;
/// The np-comparison tolerance for the reported reductions. Referenced to the
/// rho scale (the means are O(0.2) and the move is a cancelling difference), so
/// what it bounds is the reduction order's noise, not the summation error.
constexpr double kReductionTol = 1.0e-12;

/**
 * \brief The pinned parameter set: the non-dimensional set, widened, thermal.
 *
 * Repeating the set here (rather than mutating the factory's return) means a
 * change to the factory cannot silently move the anchor. `evolve_temperature`
 * is the M-d switch; `mobility` and `diffusivity_vapor` stay at the non-
 * dimensional set's values, so both the Allen-Cahn source and the thermal
 * source are live.
 *
 * \return The parameters.
 */
alouette::PoreMigrationParams pinned_parameters() {
  alouette::PoreMigrationParams p = alouette::PoreMigration::nondim_parameters();
  p.thickness = kThickness;
  p.evolve_temperature = true;
  return p;
}

/**
 * \brief The deterministic initial condition, from the GLOBAL index.
 *
 * Never the local index: with a pencil decomposition each rank owns a different
 * slab, so a local-index formula would change the run with np -- the M2 lesson
 * that produces a self-consistent-looking wrong answer.
 *
 * \param model The model (for the constitutive callable).
 * \param phi The order parameter slab to fill.
 * \param temp The temperature slab to fill.
 * \param rho The concentration slab to fill.
 * \param grid The solver's authoritative grid (global origin and spacings).
 */
void init_ic(const alouette::PoreMigration& model, alouette::Field<double>& phi,
             alouette::Field<double>& temp, alouette::Field<double>& rho,
             const alouette::SpectralGrid& grid) {
  const double cx = 0.5 * grid.Lx;
  const double cy = 0.5 * grid.Ly;
  for (int j = 0; j < phi.extent(1); ++j) {
    const double y = static_cast<double>(grid.oy0 + j) * grid.dy;
    const double t0 =
        model.params().temp_ref -
        0.5 * kDeltaT * std::sin(kTwoPi * (y - 0.5 * grid.Ly) / grid.Ly);
    for (int i = 0; i < phi.extent(0); ++i) {
      const double x = static_cast<double>(grid.ox0 + i) * grid.dx;
      const double r = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
      const double profile =
          0.5 + 0.5 * std::tanh(2.0 * (r - kRadius) / kThickness);
      phi.host(i, j) = profile;
      temp.host(i, j) = t0;
      rho.host(i, j) = model.rho_of(profile, model.psi_eq(t0) + kPsiDeparture,
                                    t0);
    }
  }
}

/**
 * \brief Neumaier-compensated accumulator.
 *
 * The reported means are differences of nearly cancelling global sums: a plain
 * sequential sum of 4096 slab values carries `n eps |sum| / 2 ~ 2e-13`
 * absolute, which is a tenth of the mean(rho) MOVE the report compares. The
 * accumulator is compensated so the np comparison measures the reduction
 * order, not the summation error.
 */
struct KahanSum {
  double sum{0.0};         ///< Running sum.
  double correction{0.0};  ///< Accumulated lost low-order bits.
  /**
   * \brief Add one value.
   * \param value The value to add.
   */
  void add(double value) {
    const double t = sum + value;
    if (std::abs(sum) >= std::abs(value)) {
      correction += (sum - t) + value;
    } else {
      correction += (value - t) + sum;
    }
    sum = t;
  }
  /**
   * \brief The compensated total.
   * \return `sum + correction`.
   */
  double value() const { return sum + correction; }
};

/// The diagnostic bundle the anchor reports and the comparison legs reproduce.
struct Diagnostics {
  double rho_change{0.0};        ///< max|rho_end - rho_initial| (global max).
  double temperature_change{0.0};  ///< max|T_end - T_initial| (global max).
  double mean_rho_initial{0.0};    ///< mean(rho) at t = 0.
  double mean_rho_move{0.0};     ///< mean(rho_end) - mean(rho_initial).
  double source_phi{0.0};        ///< Accumulated dt * mean(phi source).
  double source_thermal{0.0};    ///< Accumulated dt * mean(thermal source).
  double source_thermal_l1{0.0};  ///< Accumulated dt * mean(|thermal source|).
  double source_accum{0.0};      ///< The signed sum of the two.
  double lyapunov{0.0};          ///< The final Lyapunov.
};

/**
 * \brief Spectral gradients and Laplacians of a set of real fields.
 *
 * The symbols are the grid's own `ksq`/`kx_at`/`ky_at` reads at the GLOBAL
 * index; the derivative view is the same operator the solver builds.
 *
 * \param grid The authoritative grid.
 * \param fft A backend of the same box.
 * \param u The fields.
 * \param grad OUT: `n_fields * dim` slabs.
 * \param lap OUT: one Laplacian per field.
 */
void spectral_derivatives(const alouette::SpectralGrid& grid,
                          alouette::FftBackend& fft,
                          const std::vector<alouette::Field<double>>& u,
                          std::vector<alouette::Field<double>>& grad,
                          std::vector<alouette::Field<double>>& lap) {
  const int nx = u[0].extent(0);
  const int ny = u[0].extent(1);
  const int nz = u[0].extent(2);
  alouette::Field<std::complex<double>> uhat("uhat", nx, ny, nz);
  alouette::Field<std::complex<double>> work("work", nx, ny, nz);
  for (std::size_t a = 0; a < u.size(); ++a) {
    fft.forward(u[a].data(), uhat.data());
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          work.host(i, j, k) =
              std::complex<double>(-grid.ksq(i, j, k), 0.0) * uhat.host(i, j, k);
    fft.inverse(work.data(), lap[a].data());
    for (int c = 0; c < kDim; ++c) {
      for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
          for (int i = 0; i < nx; ++i) {
            const double kc = (c == 0) ? grid.kx_at(i) : grid.ky_at(j);
            work.host(i, j, k) =
                std::complex<double>(0.0, kc) * uhat.host(i, j, k);
          }
      fft.inverse(work.data(),
                  grad[a * static_cast<std::size_t>(kDim) +
                       static_cast<std::size_t>(c)].data());
    }
  }
}

/**
 * \brief Global sum of a per-rank contribution (house rule 8).
 * \param local This rank's contribution.
 * \return The sum over every rank.
 */
double global_sum(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return global;
}

/**
 * \brief Global maximum of a per-rank value.
 * \param local This rank's contribution.
 * \return The maximum over every rank.
 */
double global_max(double local) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

/**
 * \brief Evolve the pinned problem and collect the activation diagnostics.
 *
 * \param solver The solver (its fields are initialised here).
 * \param model The model.
 * \param rho_initial OUT: a copy of the initial `rho` slab.
 * \return The diagnostics (Lyapunov last).
 */
Diagnostics evolve(alouette::StabilizedSemiImplicit& solver,
                   const alouette::PoreMigration& model,
                   alouette::Field<double>& rho_initial) {
  const alouette::SpectralGrid& grid = solver.grid();
  init_ic(model, solver.field(0), solver.field(1), solver.field(2), grid);
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  alouette::Field<double> rho_start("rho_start", nx, ny);
  alouette::Field<double> temperature_start("T_start", nx, ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      rho_start.host(i, j) = solver.field(2).host(i, j);
      temperature_start.host(i, j) = solver.field(1).host(i, j);
    }
  }

  // The source integral needs the pointwise rates; the derivative view is the
  // solver's own operator, and the coefficients are the model's own callables.
  std::vector<alouette::Field<double>> u;
  std::vector<alouette::Field<double>> grad;
  std::vector<alouette::Field<double>> lap;
  for (int a = 0; a < kFields; ++a) {
    u.emplace_back("u", nx, ny);
    for (int c = 0; c < kDim; ++c) grad.emplace_back("grad", nx, ny);
    lap.emplace_back("lap", nx, ny);
  }
  std::unique_ptr<alouette::FftBackend> fft = alouette::make_heffte_backend_2d_c2c(
      grid.Nx, grid.Ny, alouette::Runtime::mpi_comm());

  const double mean0 = [&] {
    KahanSum local;
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) local.add(rho_start.host(i, j));
    return global_sum(local.value()) /
           (static_cast<double>(grid.Nx) * static_cast<double>(grid.Ny));
  }();

  const auto& p = model.params();
  const double omega = 12.0 * p.sigma / p.thickness;
  const double lambda = 1.5 * p.sigma * p.thickness;
  const double latent_scale = p.xi * p.rhos_tilde;

  double acc_phi = 0.0;
  double acc_thermal = 0.0;
  double acc_thermal_l1 = 0.0;
  for (int s = 0; s < kSteps; ++s) {
    for (int a = 0; a < kFields; ++a)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          u[a].host(i, j) = solver.field(a).host(i, j);
    spectral_derivatives(grid, *fft, u, grad, lap);
    KahanSum local_phi;
    KahanSum local_thermal;
    KahanSum local_thermal_abs;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double phi = u[0].host(i, j);
        const double T = u[1].host(i, j);
        const double rho = u[2].host(i, j);
        const double psi = model.psi_of(phi, rho, T);
        const double rate_phi0 =
            -p.mobility * (2.0 * omega * phi * (1.0 - phi) * (1.0 - 2.0 * phi)) +
            p.mobility * model.interpolation_prime(phi) * p.rhos * T *
                (psi - model.psi_eq(T));
        const double rate_phi_full =
            rate_phi0 + p.mobility * lambda * lap[0].host(i, j);
        const double latent = p.evap_enthalpy * latent_scale *
                              model.interpolation_prime(phi) * rate_phi_full;
        // The full continuum thermal rate, transcribed from the model's own
        // parameters (the pointwise assembly the source uses).
        const double cp = model.heat_capacity(phi);
        const double kcond = model.conductivity(phi);
        const double pp_clamped = (phi > 0.0 && phi < 1.0)
                                      ? model.interpolation_prime(phi)
                                      : 0.0;
        const double dkdphi = pp_clamped * (p.kappa_s - p.kappa_g) * p.xi;
        const double div_F = kcond * lap[1].host(i, j) +
                             dkdphi * grad[0 * 2 + 0].host(i, j) *
                                 grad[1 * 2 + 0].host(i, j) +
                             dkdphi * grad[0 * 2 + 1].host(i, j) *
                                 grad[1 * 2 + 1].host(i, j);
        const double rate_T_full = (div_F + latent) / cp;
        const double b = model.interpolation_prime(phi) * latent_scale;
        local_phi.add((model.rho_phi(phi, rho, T) - b) * rate_phi_full);
        const double thermal_point =
            (model.rho_T(phi, rho, T) - model.theta_ref(phi, psi, T)) *
            rate_T_full;
        local_thermal.add(thermal_point);
        local_thermal_abs.add(std::abs(thermal_point));
      }
    }
    const double cells =
        static_cast<double>(grid.Nx) * static_cast<double>(grid.Ny);
    acc_phi += kDt * global_sum(local_phi.value()) / cells;
    acc_thermal += kDt * global_sum(local_thermal.value()) / cells;
    acc_thermal_l1 += kDt * global_sum(local_thermal_abs.value()) / cells;
    solver.step();
  }

  Diagnostics d;
  double local_change = 0.0;
  KahanSum local_end;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      local_change = std::max(
          local_change,
          std::abs(solver.field(2).host(i, j) - rho_start.host(i, j)));
      local_end.add(solver.field(2).host(i, j));
    }
  }
  double local_t_change = 0.0;
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      local_t_change = std::max(
          local_t_change, std::abs(solver.field(1).host(i, j) -
                                   temperature_start.host(i, j)));
  d.rho_change = global_max(local_change);
  d.temperature_change = global_max(local_t_change);
  d.mean_rho_initial = mean0;
  d.mean_rho_move = global_sum(local_end.value()) /
                        (static_cast<double>(grid.Nx) *
                         static_cast<double>(grid.Ny)) -
                    mean0;
  d.source_phi = acc_phi;
  d.source_thermal = acc_thermal;
  d.source_thermal_l1 = acc_thermal_l1;
  d.source_accum = acc_phi + acc_thermal;
  d.lyapunov = solver.lyapunov();
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      rho_initial.host(i, j) = rho_start.host(i, j);
  return d;
}

/// Write the anchor report (rank 0 only).
void write_report(const std::filesystem::path& path, const Diagnostics& d) {
  std::ofstream txt(path);
  txt << "F " << std::hexfloat << d.lyapunov << std::endl;
  txt << "mean_rho_initial " << std::setprecision(17) << d.mean_rho_initial
      << std::endl;
  txt << "temperature_change " << std::setprecision(17) << d.temperature_change
      << std::endl;
  txt << "source_phi " << std::setprecision(17) << d.source_phi << std::endl;
  txt << "source_thermal " << std::setprecision(17) << d.source_thermal
      << std::endl;
  txt << "source_thermal_l1 " << std::setprecision(17) << d.source_thermal_l1
      << std::endl;
  txt << "rho_change " << std::setprecision(17) << d.rho_change << std::endl;
  txt << "mean_rho_move " << std::setprecision(17) << d.mean_rho_move
      << std::endl;
  txt << "source_accum " << std::setprecision(17) << d.source_accum << std::endl;
  if (!txt) {
    throw std::runtime_error("cannot write the anchor report");
  }
}

/// Read one labelled value from the anchor report.
double read_report(const std::filesystem::path& path, const std::string& label) {
  std::ifstream txt(path);
  std::string token;
  while (txt >> token) {
    if (token == label) {
      std::string value;
      txt >> value;
      return std::strtod(value.c_str(), nullptr);
    }
  }
  throw std::runtime_error("the anchor report is missing '" + label + "'");
}

}  // namespace

/**
 * \brief The rank-invariance check entry point.
 * \param argc Argument count: `<dir>` and optionally `--anchor`.
 * \param argv `argv[1]` is the anchor directory, `argv[2]` optionally
 *             `--anchor`.
 * \return 0 when every check passed; 1 on a failure; 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  try {
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
      std::fprintf(stderr,
                   "usage: test_pore_migration_thermal_rank_invariance <dir> "
                   "[--anchor]\n");
      alouette::Runtime::finalize();
      return 2;
    }
    const std::filesystem::path dir(argv[1]);
    const bool anchor = argc >= 3 && std::string(argv[2]) == "--anchor";

    const alouette::PoreMigration model(pinned_parameters());
    const alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);

    if (anchor) {
      if (size != 1) {
        throw std::runtime_error("the anchor is written at np = 1 only");
      }
      std::filesystem::create_directories(dir);
      alouette::StabilizedSemiImplicit solver(grid, model, kDt);
      alouette::Field<double> rho_initial("rho_initial", kN, kN);
      const Diagnostics d = evolve(solver, model, rho_initial);
      solver.save_checkpoint((dir / "anchor.h5").string());
      write_report(dir / "anchor.txt", d);
      if (!(d.rho_change > kRhoChangeFloor)) {
        throw std::runtime_error(
            "the thermal path is not ACTIVE: max|rho - rho_ic| = " +
            std::to_string(d.rho_change) + " is not above the floor " +
            std::to_string(kRhoChangeFloor));
      }
      // Phase kinetics and vapor transport move rho WITHOUT the temperature
      // evolving, so the total-rho checks above are not thermal-specific. The
      // two assertions below are: T itself must move, and the THERMAL part of
      // the source must be a non-vacuous contribution on its own.
      if (!(d.temperature_change > kTemperatureChangeFloor)) {
        throw std::runtime_error(
            "the temperature did not evolve: max|T - T_ic| = " +
            std::to_string(d.temperature_change) + " is not above the floor " +
            std::to_string(kTemperatureChangeFloor));
      }
      if (!(d.source_thermal_l1 > kThermalSourceFloor)) {
        throw std::runtime_error(
            "the THERMAL source contribution is vacuous: accumulated "
            "|(rho_T - theta_ref) rate_T| = " +
            std::to_string(d.source_thermal_l1) + " (floor " +
            std::to_string(kThermalSourceFloor) + "; signed integral " +
            std::to_string(d.source_thermal) + ", total source " +
            std::to_string(d.source_accum) + ")");
      }
      const double scale =
          std::max(std::abs(d.source_accum), 1.0e-3 * std::abs(d.mean_rho_move));
      if (std::abs(d.mean_rho_move - d.source_accum) >
          kSourceRelativeTol * scale) {
        throw std::runtime_error(
            "the source does not account for mean(rho)'s move: move = " +
            std::to_string(d.mean_rho_move) + ", accumulated source = " +
            std::to_string(d.source_accum));
      }
      std::printf(
          "anchor written: %s (np=1, %d steps, max|drho| = %.6e, "
          "max|dT| = %.6e, mean(rho) move = %.6e, source = %.6e "
          "[phi %.6e + thermal %.6e, |thermal| %.6e])\n",
          (dir / "anchor.h5").string().c_str(), kSteps, d.rho_change,
          d.temperature_change, d.mean_rho_move, d.source_accum, d.source_phi,
          d.source_thermal, d.source_thermal_l1);
    } else {
      // The comparison entry. Evolve the pinned problem, then load the np=1
      // anchor into a second solver with the same model and grid; the load is
      // the gather, and the two solvers share this rank's decomposition, so
      // their local slabs compare with a memcmp.
      //
      // EVERY validation below runs through `core::collective_failure`
      // (AGENTS.md rule 9): a per-rank mismatch must not unwind THIS rank while
      // its peers walk into the next collective (`lyapunov()` is one).
      void* const comm = alouette::Runtime::mpi_comm();
      alouette::StabilizedSemiImplicit evolved(grid, model, kDt);
      alouette::Field<double> rho_initial("rho_initial", kN, kN);
      const Diagnostics d = evolve(evolved, model, rho_initial);

      // Under r2c x is never split, so this rank's slab must span the whole
      // axis 0. A decomposition that split x would still "work" and would
      // silently not exercise the layout the rest of the suite assumes.
      {
        std::string message;
        for (int a = 0; a < kFields; ++a) {
          const int lx = evolved.field(a).extent(0);
          if (lx != kN) {
            message = "field " + std::to_string(a) +
                      " has local x extent " + std::to_string(lx) +
                      " at np=" + std::to_string(size) +
                      " (the x axis must never be split)";
            break;
          }
        }
        const std::string failure =
            alouette::core::collective_failure(message.empty(), message, comm);
        if (!failure.empty()) {
          throw std::runtime_error(failure);
        }
      }

      alouette::StabilizedSemiImplicit from_anchor(grid, model, kDt);
      from_anchor.load_checkpoint((dir / "anchor.h5").string());

      for (int a = 0; a < kFields; ++a) {
        const alouette::Field<double>& fa = evolved.field(a);
        const alouette::Field<double>& fb = from_anchor.field(a);
        const std::size_t bytes = static_cast<std::size_t>(fa.extent(0)) *
                                  static_cast<std::size_t>(fa.extent(1)) *
                                  static_cast<std::size_t>(fa.extent(2)) *
                                  sizeof(double);
        const bool local_ok =
            std::memcmp(fa.host_data(), fb.host_data(), bytes) == 0;
        const std::string message =
            local_ok ? std::string()
                     : "field " + std::to_string(a) +
                           " differs from the np=1 anchor (np=" +
                           std::to_string(size) + ")";
        const std::string failure =
            alouette::core::collective_failure(local_ok, message, comm);
        if (!failure.empty()) {
          throw std::runtime_error(failure);
        }
      }

      // The one non-bit comparison: lyapunov() is an MPI_Allreduce whose
      // summation order changes with np. It must be reached by EVERY rank, so
      // the anchor file is read on every rank and the verdict is reduced like
      // the memcmp's.
      double anchor_f = 0.0;
      double anchor_change = 0.0;
      double anchor_t_change = 0.0;
      double anchor_mean_initial = 0.0;
      double anchor_move = 0.0;
      double anchor_source = 0.0;
      double anchor_source_phi = 0.0;
      double anchor_source_thermal = 0.0;
      double anchor_source_thermal_l1 = 0.0;
      alouette::core::collective_guard(comm, "the anchor report", [&] {
        anchor_f = read_report(dir / "anchor.txt", "F");
        anchor_change = read_report(dir / "anchor.txt", "rho_change");
        anchor_mean_initial = read_report(dir / "anchor.txt", "mean_rho_initial");
        anchor_t_change = read_report(dir / "anchor.txt", "temperature_change");
        anchor_source_phi = read_report(dir / "anchor.txt", "source_phi");
        anchor_source_thermal =
            read_report(dir / "anchor.txt", "source_thermal");
        anchor_source_thermal_l1 =
            read_report(dir / "anchor.txt", "source_thermal_l1");
        anchor_move = read_report(dir / "anchor.txt", "mean_rho_move");
        anchor_source = read_report(dir / "anchor.txt", "source_accum");
        if (!std::isfinite(anchor_f) || !std::isfinite(anchor_change)) {
          throw std::runtime_error("the anchor report carries a non-finite F");
        }
      });
      const double scale = std::max(std::abs(anchor_f), 1e-280);
      const bool same =
          std::isfinite(d.lyapunov) &&
          std::abs(d.lyapunov - anchor_f) <= 1e-12 * scale;
      const std::string message =
          same ? std::string()
               : "lyapunov differs from the anchor beyond 1e-12 relative (np=" +
                     std::to_string(size) + ")";
      const std::string failure =
          alouette::core::collective_failure(same, message, comm);
      if (!failure.empty()) {
        throw std::runtime_error(failure);
      }

      // The thermal path must be ACTIVE here too, and the source accounting
      // must reproduce the anchor's (the fields are bit-identical, so the
      // accumulated source differs only by the reduction's summation order).
      std::string activations;
      if (!(d.rho_change > kRhoChangeFloor)) {
        activations = "the thermal path is not ACTIVE at np=" +
                      std::to_string(size) + " (max|drho| = " +
                      std::to_string(d.rho_change) + ")";
      } else if (!(d.temperature_change > kTemperatureChangeFloor)) {
        activations = "the temperature did not evolve at np=" +
                      std::to_string(size) + " (max|dT| = " +
                      std::to_string(d.temperature_change) + ")";
      } else if (!(d.source_thermal_l1 > kThermalSourceFloor)) {
        activations = "the thermal source is vacuous at np=" +
                      std::to_string(size) + " (|integral| " +
                      std::to_string(d.source_thermal_l1) + ")";
      } else if (std::abs(d.source_thermal_l1 - anchor_source_thermal_l1) >
                 kReductionTol *
                     std::max(std::abs(anchor_source_thermal_l1), 1e-30)) {
        activations = "the accumulated |thermal source| differs from the "
                      "anchor (np=" + std::to_string(size) + ")";
      } else if (std::abs(d.temperature_change - anchor_t_change) >
                 kReductionTol * std::max(std::abs(anchor_t_change), 1e-30)) {
        activations = "max|dT| differs from the anchor (np=" +
                      std::to_string(size) + ")";
      } else if (std::abs(d.source_thermal - anchor_source_thermal) >
                 kReductionTol * std::max({std::abs(anchor_source_thermal),
                                           std::abs(anchor_source),
                                           1e-30})) {
        activations = "the accumulated THERMAL source differs from the anchor "
                      "(np=" + std::to_string(size) + ")";
      } else if (std::abs(d.source_phi - anchor_source_phi) >
                 kReductionTol * std::max({std::abs(anchor_source_phi),
                                           std::abs(anchor_source),
                                           1e-30})) {
        activations = "the accumulated phi source differs from the anchor "
                      "(np=" + std::to_string(size) + ")";
      } else if (std::abs(d.rho_change - anchor_change) >
                 kReductionTol * std::max(std::abs(anchor_change), 1e-30)) {
        activations = "max|drho| differs from the anchor (np=" +
                      std::to_string(size) + ")";
      } else if (std::abs(d.mean_rho_move - anchor_move) >
                 kReductionTol * std::max({std::abs(anchor_move),
                                           std::abs(anchor_mean_initial),
                                           1e-30})) {
        // The move is a DIFFERENCE of two O(0.2) means, so its np noise is
        // referenced to the rho scale, not to the (much smaller) move itself.
        activations = "mean(rho)'s move differs from the anchor (np=" +
                      std::to_string(size) + ")";
      } else if (std::abs(d.source_accum - anchor_source) >
                 kReductionTol * std::max({std::abs(anchor_source),
                                           std::abs(anchor_mean_initial),
                                           1e-30})) {
        activations = "the accumulated source differs from the anchor (np=" +
                      std::to_string(size) + ")";
      } else if (std::abs(d.mean_rho_move - d.source_accum) >
                 kSourceRelativeTol *
                     std::max(std::abs(d.source_accum),
                              1.0e-3 * std::abs(d.mean_rho_move))) {
        activations = "the source does not account for mean(rho)'s move at np=" +
                      std::to_string(size);
      }
      const std::string activation_failure =
          alouette::core::collective_failure(activations.empty(), activations,
                                             comm);
      if (!activation_failure.empty()) {
        throw std::runtime_error(activation_failure);
      }

      std::printf("GOLD pore_migration.thermal_rank_lyapunov np=%d "
                  "computed=%a anchor=%a\n",
                  size, d.lyapunov, anchor_f);
      std::printf("GOLD pore_migration.thermal_rank_rho_change np=%d "
                  "computed=%.12g anchor=%.12g\n",
                  size, d.rho_change, anchor_change);
      std::printf("GOLD pore_migration.thermal_rank_source np=%d "
                  "computed=%.12g anchor=%.12g\n",
                  size, d.source_accum, anchor_source);
      std::printf("GOLD pore_migration.thermal_rank_T_change np=%d "
                  "computed=%.12g anchor=%.12g\n",
                  size, d.temperature_change, anchor_t_change);
      std::printf("GOLD pore_migration.thermal_rank_thermal_source np=%d "
                  "computed=%.12g anchor=%.12g\n",
                  size, d.source_thermal, anchor_source_thermal);
      std::printf("GOLD pore_migration.thermal_rank_thermal_source_l1 np=%d "
                  "computed=%.12g anchor=%.12g\n",
                  size, d.source_thermal_l1, anchor_source_thermal_l1);
      std::printf("PASS: pore_migration.thermal_rank_invariance_%d (fields "
                  "bit-exact against the anchor; thermal path active: "
                  "max|drho| = %.3e, max|dT| = %.3e, |thermal source| "
                  "%.3e (signed %.3e) of the total %.3e, mean(rho) move "
                  "accounted to %.3e)\n",
                  size, d.rho_change, d.temperature_change, d.source_thermal_l1,
                  d.source_thermal, d.source_accum,
                  d.mean_rho_move - d.source_accum);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr,
                 "test_pore_migration_thermal_rank_invariance: %s\n", e.what());
    alouette::Runtime::finalize();
    return 1;
  }
  alouette::Runtime::finalize();
  return 0;
}
