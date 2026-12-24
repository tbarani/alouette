// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file mechanics_cell.cxx
 * \brief Example 13: the M5 steady elastic cell problem -- a two-phase disk
 *        homogenized over the five 2D generalized-plane-strain unit loads,
 *        optionally with the same solve driven by an MFront/MGIS behaviour
 *        (`--mgis <lib>:<behaviour>`).
 * \author Tommaso Barani
 */

#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/GreenOperator.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#ifdef ALOUETTE_HAVE_MGIS
#include "alouette/materials/MgisLaw.h"

#include <map>
#endif

// examples/support.h: the rank-0 guard, make_periodic_state, and global reductions.
#include "support.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace {

/// Cells along x; the fixture lives on this grid.
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 64;
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = 64.0;

/// The disk fixture's target area fraction: pi r^2 = 0.25 Nx Ny.
constexpr double kDiskAreaFraction = 0.25;
/// The disk centre, in grid-index coordinates.
constexpr double kDiskCenter = 32.0;
/// First Lame coefficient of the matrix phase (nu = 0.25, E = 1).
constexpr double kMatrixLambda = 0.4;
/// Shear modulus of the matrix phase.
constexpr double kMatrixMu = 0.4;
/// First Lame coefficient of the inclusion phase (contrast 10, nu = 0.25, E = 10).
constexpr double kInclusionLambda = 4.0;
/// Shear modulus of the inclusion phase.
constexpr double kInclusionMu = 4.0;

/// Explicit C0 lambda (midpoint of voxel extremes, design note D4).
constexpr double kC0Lambda = 0.5 * (kMatrixLambda + kInclusionLambda);
/// Explicit C0 mu (midpoint of voxel extremes, design note D4).
constexpr double kC0Mu = 0.5 * (kMatrixMu + kInclusionMu);

/// The MGIS pseudo-time step (rate-independent Elasticity behaviour).
constexpr double kMgisTimeStep = 1.0;
/// The Temperature external state variable MGIS requires on every voxel.
constexpr double kMgisTemperature = 293.15;

/// pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;
/// 2 pi; same reason.
constexpr double kTwoPi = 6.283185307179586;

/// Convergence tolerance on the monitor eta (1/length, h = 1 here).
constexpr double kEtaTol = 1e-8;
/// Outer-iteration budget per solve.
constexpr int kMaxIter = 20000;

/// Amplitude of the deterministic perturbation of the initial iterate.
constexpr double kNoiseAmplitude = 0.3;
/// Per-component phase step of the noise pattern: 2 pi / 12.
constexpr double kNoisePhaseStep = kTwoPi / 12.0;

/// FFT kind shared between `make_periodic_state` and `MechanicsCell`.
constexpr alouette::FftKind kProbeFftKind = alouette::FftKind::R2C;

/// The five 2D generalized-plane-strain unit loads, in TFEL index order.
constexpr std::array<int, 5> kLoadComponents2d = {0, 1, 3, 4, 5};
/// The printed label of each unit load, in kLoadComponents2d order.
constexpr std::array<const char*, 5> kLoadLabels2d = {"e_xx", "e_yy", "e_xy",
                                                      "e_xz", "e_yz"};
/// The six TFEL component names, in index order, for the C* table's headers.
constexpr std::array<const char*, 6> kComponentNames = {"xx", "yy", "zz",
                                                        "xy", "xz", "yz"};
/// The zz column index (unwritten in 2D generalized plane strain).
constexpr int kZzComponent = 2;

/**
 * \brief A command-line usage error: exit 2, distinct from a runtime failure.
 */
class UsageError : public std::runtime_error {
 public:
  /**
   * \brief Construct from the refusal message.
   * \param what The message, printed as `mechanics_cell: <what>`.
   */
  explicit UsageError(const std::string& what) : std::runtime_error(what) {}
};

/**
 * \brief Build the default typed parameter set for the M5 disk fixture.
 * \return Populated `alouette::Parameters` container.
 */
alouette::Parameters default_fixture_params() {
  return alouette::Parameters{
      {"nx", kNx},
      {"ny", kNy},
      {"lx", kLx},
      {"ly", kLy},
      {"disk_area_fraction", kDiskAreaFraction},
      {"disk_center", kDiskCenter},
      {"matrix_lambda", kMatrixLambda},
      {"matrix_mu", kMatrixMu},
      {"inclusion_lambda", kInclusionLambda},
      {"inclusion_mu", kInclusionMu},
      {"c0_lambda", kC0Lambda},
      {"c0_mu", kC0Mu},
      {"eta_tol", kEtaTol},
      {"max_iter", kMaxIter},
      {"noise_amplitude", kNoiseAmplitude},
  };
}

/**
 * \brief Compute the disk radius in cells from grid size and area fraction.
 * \param nx            Global cell count along x.
 * \param area_fraction Target inclusion area fraction.
 * \return The radius, in cells.
 */
double disk_radius(int nx, double area_fraction) {
  return static_cast<double>(nx) * std::sqrt(area_fraction / kPi);
}

/**
 * \brief Fill the (lambda, mu) slabs with the disk fixture, by GLOBAL index.
 * \param lambda OUT: the per-voxel first Lame coefficient.
 * \param mu     OUT: the per-voxel shear modulus.
 * \param gx0    Global x index of this rank's local i = 0.
 * \param gy0    Global y index of this rank's local j = 0.
 * \param params Fixture parameter container.
 */
void fill_disk(alouette::Field<double>& lambda, alouette::Field<double>& mu,
               int gx0, int gy0, const alouette::Parameters& params) {
  const double r = disk_radius(params.get<int>("nx"),
                               params.get_double("disk_area_fraction"));
  const double r2 = r * r;
  const double center = params.get_double("disk_center");
  const double lam_in = params.get_double("inclusion_lambda");
  const double lam_out = params.get_double("matrix_lambda");
  const double mu_in = params.get_double("inclusion_mu");
  const double mu_out = params.get_double("matrix_mu");

  const int nx = lambda.extent(0);
  const int ny = lambda.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double dx = (static_cast<double>(gx0 + i) + 0.5) - center;
      const double dy = (static_cast<double>(gy0 + j) + 0.5) - center;
      const bool inside = (dx * dx + dy * dy) <= r2;
      lambda.host(i, j) = inside ? lam_in : lam_out;
      mu.host(i, j) = inside ? mu_in : mu_out;
    }
  }
}

/**
 * \brief Global count of the voxels holding exactly `value`.
 *
 * COLLECTIVE: every rank must call this.
 *
 * \param f     The per-voxel field (a 2D slab here).
 * \param value The value to count (the inclusion's shear modulus).
 * \return The global number of cells holding `value`.
 */
int global_count_equal(const alouette::Field<double>& f, double value) {
  int local = 0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      if (f.host(i, j) == value) {
        ++local;
      }
    }
  }
  int total = 0;
  MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  return total;
}

/**
 * \brief Add the deterministic perturbation to every strain component.
 *
 * \verbatim
 *   eps_a(i, j) += A sin(2 pi (gx0+i)/Nx + a (2 pi/12)) cos(2 pi (gy0+j)/Ny)
 * \endverbatim
 *
 * \param cell      The solver; its six non-const `strain(a)` views are perturbed.
 * \param gx0       Global x index of this rank's local i = 0.
 * \param gy0       Global y index of this rank's local j = 0.
 * \param Nx        Global x extent (the noise's period along x).
 * \param Ny        Global y extent (the noise's period along y).
 * \param amplitude Perturbation amplitude.
 */
void perturb_iterate(alouette::homogenization::mechanics::MechanicsCell& cell,
                     int gx0, int gy0, int Nx, int Ny, double amplitude) {
  for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents;
       ++a) {
    alouette::Field<double>& eps = cell.strain(a);
    const int nx = eps.extent(0);
    const int ny = eps.extent(1);
    const double phase = static_cast<double>(a) * kNoisePhaseStep;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        eps.host(i, j) +=
            amplitude *
            std::sin(kTwoPi * static_cast<double>(gx0 + i) /
                         static_cast<double>(Nx) +
                     phase) *
            std::cos(kTwoPi * static_cast<double>(gy0 + j) /
                     static_cast<double>(Ny));
      }
    }
  }
}

/**
 * \brief The printed name of a Green operator kind.
 * \param kind The operator kind (the cell's own report).
 * \return "WillotHEX1" or "Continuum".
 */
const char* operator_name(
    alouette::homogenization::mechanics::GreenOperatorKind kind) {
  switch (kind) {
    case alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1:
      return "WillotHEX1";
    case alouette::homogenization::mechanics::GreenOperatorKind::Continuum:
      return "Continuum";
  }
  return "unknown";
}

/**
 * \brief Apply a unit load, perturb the iterate, solve, and print the outcome.
 *
 * COLLECTIVE: every rank must call this.
 *
 * \param cell      The solver (the load's C* column lands in `mean_stress`).
 * \param component The unit load's TFEL index (the zz load is refused in 2D).
 * \param gx0       Global x index of this rank's local i = 0.
 * \param gy0       Global y index of this rank's local j = 0.
 * \param params    Fixture parameter container.
 * \param label     Name of the loaded component, for the printed line.
 */
void run_load(alouette::homogenization::mechanics::MechanicsCell& cell,
              int component, int gx0, int gy0,
              const alouette::Parameters& params, const char* label) {
  const int nx = params.get<int>("nx");
  const int ny = params.get<int>("ny");
  const int max_iter = params.get<int>("max_iter");
  const double eta_tol = params.get_double("eta_tol");
  const double amplitude = params.get_double("noise_amplitude");

  std::array<double, alouette::homogenization::mechanics::kSymComponents> E{};
  E[static_cast<std::size_t>(component)] = 1.0;
  cell.set_applied_strain(E);
  perturb_iterate(cell, gx0, gy0, nx, ny, amplitude);
  const bool converged = cell.solve(max_iter, eta_tol);
  if (alouette_examples::is_rank0()) {
    std::printf("   load E = %-4s  iterations = %-6d  eta = %.3e  "
                "converged = %s\n",
                label, cell.iterations(), cell.residual(),
                converged ? "yes" : "no");
  }
}

/**
 * \brief Sweep the five 2D unit loads and assemble the measured C*.
 *
 * COLLECTIVE: every rank must call this.
 *
 * \param cell   The solver (reused across loads).
 * \param gx0    Global x index of this rank's local i = 0.
 * \param gy0    Global y index of this rank's local j = 0.
 * \param params Fixture parameter container.
 * \param cstar  OUT: the 6x6 measured stiffness; column zz is left untouched.
 */
void sweep(alouette::homogenization::mechanics::MechanicsCell& cell, int gx0,
           int gy0, const alouette::Parameters& params, double cstar[6][6]) {
  for (std::size_t l = 0; l < kLoadComponents2d.size(); ++l) {
    const int component = kLoadComponents2d[l];
    run_load(cell, component, gx0, gy0, params, kLoadLabels2d[l]);
    for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents;
         ++ij) {
      cstar[ij][component] = cell.mean_stress(ij);
    }
  }
}

/**
 * \brief Print a 6x6 C* table in the example's log form.
 * \param c       The measured stiffness; c[ij][kl] = C*_{ij,kl}.
 * \param caption The table's title (the path that produced it).
 */
void print_cstar(const double c[6][6], const char* caption) {
  std::printf("   %s =\n", caption);
  std::printf("        %-6s", "load:");
  for (const char* name : kComponentNames) {
    std::printf("%15s", name);
  }
  std::printf("\n");
  for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents;
       ++ij) {
    std::printf("        %-6s", kComponentNames[static_cast<std::size_t>(ij)]);
    for (int kl = 0;
         kl < alouette::homogenization::mechanics::kStrainComponents; ++kl) {
      if (kl == kZzComponent) {
        std::printf("%15s", "--");
      } else {
        std::printf("%15.9g", c[ij][kl]);
      }
    }
    std::printf("\n");
  }
}

#ifdef ALOUETTE_HAVE_MGIS

/**
 * \brief Young's modulus from the (lambda, mu) pair.
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \return Young's modulus.
 */
double lame_to_young(double lambda, double mu) {
  return mu * (3.0 * lambda + 2.0 * mu) / (lambda + mu);
}

/**
 * \brief Poisson's ratio from the (lambda, mu) pair.
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \return Poisson's ratio.
 */
double lame_to_poisson(double lambda, double mu) {
  return lambda / (2.0 * (lambda + mu));
}

/**
 * \brief Print the entry-wise comparison of the two measured C* tables.
 * \param direct  The direct path's measured stiffness.
 * \param mgis    The --mgis path's measured stiffness.
 * \param eta_tol Convergence tolerance on the monitor eta.
 */
void print_cstar_comparison(const double direct[6][6],
                            const double mgis[6][6], double eta_tol) {
  std::printf("   entry-wise comparison (direct vs --mgis; the 6 measured "
              "rows x 5 load columns):\n");
  std::printf("        %-10s %20s %20s %12s\n", "entry", "direct path",
              "--mgis path", "abs diff");
  double worst = 0.0;
  double scale = 0.0;
  for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents;
       ++ij) {
    for (std::size_t l = 0; l < kLoadComponents2d.size(); ++l) {
      const int kl = kLoadComponents2d[l];
      char name[16];
      std::snprintf(name, sizeof(name), "C*_%s,%s",
                    kComponentNames[static_cast<std::size_t>(ij)],
                    kComponentNames[static_cast<std::size_t>(kl)]);
      const double d = direct[ij][kl];
      const double m = mgis[ij][kl];
      const double diff = std::abs(m - d);
      worst = std::max(worst, diff);
      scale = std::max(scale, std::max(std::abs(d), std::abs(m)));
      std::printf("        %-10s %20.12g %20.12g %12.3e\n", name, d, m, diff);
    }
  }
  std::printf("   worst |C*_mgis - C*_direct| = %.3e; table scale (max |C*|) "
              "= %.12g\n",
              worst, scale);
  std::printf("   worst deviation / scale = %.3e  vs eta_tol = %g: %s\n",
              worst / scale, eta_tol,
              (worst / scale <= eta_tol) ? "within the solve tolerance"
                                         : "ABOVE the solve tolerance");
}

#endif  // ALOUETTE_HAVE_MGIS

/// The command line: optional MFront/MGIS behaviour request and help flag.
struct Options {
  /// The `--mgis` value exactly as given (empty = not requested).
  std::string mgis_spec;
  /// The library path half of `mgis_spec`.
  std::string mgis_lib;
  /// The behaviour name half of `mgis_spec`.
  std::string mgis_behaviour;
  /// True when `--help` / `-h` was requested.
  bool help = false;
};

/**
 * \brief Print the command-line usage text.
 * \param stream Output stream (`stdout` for `--help`).
 */
void print_usage(FILE* stream) {
  std::fprintf(
      stream,
      "mechanics_cell: M5 steady elastic cell problem on a 2D two-phase disk.\n"
      "\n"
      "usage:\n"
      "  mechanics_cell [--mgis <library.so>:<behaviour>] [--help]\n"
      "\n"
      "  --mgis  solve the same fixture through an MFront/MGIS behaviour\n"
      "          (requires ALOUETTE_WITH_MGIS=ON; refused informatively on\n"
      "          OFF builds while continuing on the built-in path)\n"
      "  --help  print this help message and exit 0\n");
}

/**
 * \brief Split a `<lib>:<behaviour>` spec at its LAST colon.
 * \param spec      The raw value to split.
 * \param library   OUT: the library path half.
 * \param behaviour OUT: the behaviour name half.
 * \throws UsageError If the spec has no colon or an empty half.
 */
void parse_mgis_spec(const std::string& spec, std::string& library,
                     std::string& behaviour) {
  const std::size_t colon = spec.rfind(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) {
    throw UsageError(
        "--mgis expects <library.so>:<behaviour> (e.g. "
        "/path/to/libBehaviour.so:Elasticity); got '" +
        spec + "'");
  }
  library = spec.substr(0, colon);
  behaviour = spec.substr(colon + 1);
}

/**
 * \brief Parse the command line.
 * \param argc Argument count (argv[0] is the program name).
 * \param argv Argument vector.
 * \return The parsed options.
 * \throws UsageError On an unknown option, missing value, repeated `--mgis`,
 *         malformed `<lib>:<behaviour>` spec, or unexpected positional arg.
 */
Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      opt.help = true;
    } else if (arg == "--mgis") {
      if (i + 1 >= argc) {
        throw UsageError("--mgis needs its <library.so>:<behaviour> value");
      }
      if (!opt.mgis_spec.empty()) {
        throw UsageError("--mgis given twice ('" + opt.mgis_spec + "' and '" +
                         argv[i + 1] + "'): one behaviour per run");
      }
      opt.mgis_spec = argv[++i];
      parse_mgis_spec(opt.mgis_spec, opt.mgis_lib, opt.mgis_behaviour);
    } else if (!arg.empty() && arg[0] == '-') {
      throw UsageError("unknown option '" + arg +
                       "' (usage: mechanics_cell "
                       "[--mgis <library.so>:<behaviour>] [--help])");
    } else {
      throw UsageError(
          "unexpected positional argument '" + arg +
          "': mechanics_cell prints its tables and writes no files, so it "
          "takes no positional arguments (usage: mechanics_cell "
          "[--mgis <library.so>:<behaviour>] [--help])");
    }
  }
  return opt;
}

#ifdef ALOUETTE_HAVE_MGIS

/**
 * \brief The MFront/MGIS path: the same fixture through one MgisLaw.
 * \param opt         The parsed command line (the library and behaviour).
 * \param grid        The spectral grid (same box as the direct path).
 * \param params      Fixture parameter container.
 * \param lambda_disk The direct path's lambda slab (the conversion source).
 * \param mu_disk     The direct path's mu slab (the conversion source).
 * \param direct      The direct path's measured C*.
 * \param gx0         Global x index of this rank's local i = 0.
 * \param gy0         Global y index of this rank's local j = 0.
 * \param local_nx    This rank's slab extent along x.
 * \param local_ny    This rank's slab extent along y.
 * \return 0 on success.
 */
int run_mgis(const Options& opt, const alouette::SpectralGrid& grid,
             const alouette::Parameters& params,
             const alouette::Field<double>& lambda_disk,
             const alouette::Field<double>& mu_disk, const double direct[6][6],
             int gx0, int gy0, int local_nx, int local_ny) {
  alouette::Field<double> young("YoungModulus", local_nx, local_ny);
  alouette::Field<double> poisson("PoissonRatio", local_nx, local_ny);
  for (int j = 0; j < local_ny; ++j) {
    for (int i = 0; i < local_nx; ++i) {
      const double lam = lambda_disk.host(i, j);
      const double mu = mu_disk.host(i, j);
      young.host(i, j) = lame_to_young(lam, mu);
      poisson.host(i, j) = lame_to_poisson(lam, mu);
    }
  }
  std::map<std::string, alouette::Field<double>> properties;
  properties.emplace("YoungModulus", young);
  properties.emplace("PoissonRatio", poisson);

  const double c0_lambda = params.get_double("c0_lambda");
  const double c0_mu = params.get_double("c0_mu");
  const double eta_tol = params.get_double("eta_tol");

  if (alouette_examples::is_rank0()) {
    std::printf("\n-- MFront/MGIS path: --mgis %s\n", opt.mgis_spec.c_str());
    std::printf("   library:   %s\n", opt.mgis_lib.c_str());
    std::printf("   behaviour: %s (MgisHypothesis::Tridimensional, the 2D "
                "generalized-plane-strain carrier)\n",
                opt.mgis_behaviour.c_str());
    std::printf("   material properties per voxel, from the SAME (lambda, "
                "mu) slab: YoungModulus = mu (3 lambda + 2 mu)/(lambda + mu), "
                "PoissonRatio = lambda/(2 (lambda + mu))\n");
    std::printf("   pseudo-time step %g (rate-independent behaviour), "
                "Temperature %g K\n",
                kMgisTimeStep, kMgisTemperature);
    std::printf("   C0 explicit (a law has no voxel moduli to derive the "
                "midpoint from): (lambda0, mu0) = (%g, %g)\n",
                c0_lambda, c0_mu);
  }

  alouette::materials::MgisLaw law(
      local_nx, local_ny, 1, opt.mgis_lib, opt.mgis_behaviour,
      alouette::materials::MgisHypothesis::Tridimensional, kMgisTimeStep,
      properties, kMgisTemperature);
  alouette::homogenization::mechanics::MechanicsCell cell(
      grid, alouette::Runtime::mpi_comm(), law,
      alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
      c0_lambda, c0_mu);

  double mgis[6][6] = {};
  sweep(cell, gx0, gy0, params, mgis);

  if (alouette_examples::is_rank0()) {
    print_cstar(mgis, "C* (--mgis path)");
    print_cstar_comparison(direct, mgis, eta_tol);
  }
  return 0;
}

#endif  // ALOUETTE_HAVE_MGIS

/**
 * \brief The body: fixture setup via FieldState, direct sweep, optional MGIS.
 * \param opt The parsed command line.
 * \return 0 on success.
 */
int run(const Options& opt) {
  const alouette::Parameters params = default_fixture_params();
  const int nx = params.get<int>("nx");
  const int ny = params.get<int>("ny");
  const double lx = params.get_double("lx");
  const double ly = params.get_double("ly");

  const alouette::SpectralGrid2D grid(nx, ny, lx, ly);

  // Decomposition-matched FieldState holding the per-voxel Lame coefficients.
  alouette::FieldState state = alouette_examples::make_periodic_state(
      grid, alouette::ExecutionKind::Host, kProbeFftKind,
      alouette::Runtime::mpi_comm());
  state.add_field("lambda_disk", false);
  state.add_field("mu_disk", false);

  const auto& geom = state.geometry();
  const int local_nx = geom.local_nx;
  const int local_ny = geom.local_ny;
  const int gx0 = geom.ox0;
  const int gy0 = geom.oy0;

  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  if (alouette_examples::is_rank0()) {
    std::printf("mechanics_cell: M5 steady elastic cell problem, %dx%d cells "
                "(2D), Lx = Ly = %g (h = %g), np = %d\n",
                nx, ny, lx, lx / static_cast<double>(nx), np);
    std::printf("   solver: MechanicsCell, WillotHEX1 Green operator, C0 = "
                "midpoint of the voxel extremes (D4), Anderson AA(5)\n");
    std::printf("   this rank's slab: %d x %d cells, local origin "
                "(x0 = %d, y0 = %d)\n",
                local_nx, local_ny, gx0, gy0);
  }

  auto& lambda_disk = state.current("lambda_disk");
  auto& mu_disk = state.current("mu_disk");
  fill_disk(lambda_disk, mu_disk, gx0, gy0, params);

  const double incl_mu = params.get_double("inclusion_mu");
  const int n_incl = global_count_equal(mu_disk, incl_mu);
  const double cells = static_cast<double>(nx) * static_cast<double>(ny);
  const double f2 = static_cast<double>(n_incl) / cells;
  const double f1 = 1.0 - f2;

  alouette::homogenization::mechanics::MechanicsCell cell(
      grid, alouette::Runtime::mpi_comm(), lambda_disk, mu_disk);
  if (alouette_examples::is_rank0()) {
    std::printf("\n-- Fixture: two-phase disk (cell-centre rule)\n");
    std::printf("   dims: %d x %d voxels, h = 1; disk r = %.9g cells at "
                "(%.0f, %.0f), nominal area fraction %g\n",
                nx, ny,
                disk_radius(nx, params.get_double("disk_area_fraction")),
                params.get_double("disk_center"),
                params.get_double("disk_center"),
                params.get_double("disk_area_fraction"));
    std::printf("   phases (2): 1 (matrix) (lambda, mu) = (%g, %g);  2 "
                "(inclusion) (lambda, mu) = (%g, %g), contrast %g\n",
                params.get_double("matrix_lambda"),
                params.get_double("matrix_mu"),
                params.get_double("inclusion_lambda"), incl_mu,
                params.get_double("inclusion_lambda") /
                    params.get_double("matrix_lambda"));
    std::printf("   measured fractions (global voxel counts): f1 = %d/%d = "
                "%.10g, f2 = %d/%d = %.10g\n",
                nx * ny - n_incl, nx * ny, f1, n_incl, nx * ny, f2);
    std::printf("   operator: %s;  C0 = (lambda0, mu0) = (%g, %g)  [the D4 "
                "midpoint of the voxel extremes]\n",
                operator_name(cell.kind()), cell.lambda0(), cell.mu0());
  }

  double direct[6][6] = {};
  sweep(cell, gx0, gy0, params, direct);
  if (alouette_examples::is_rank0()) {
    print_cstar(direct, "C* (direct path, built-in IsotropicLaw)");
  }

  if (!opt.mgis_lib.empty()) {
#ifdef ALOUETTE_HAVE_MGIS
    run_mgis(opt, grid, params, lambda_disk, mu_disk, direct, gx0, gy0,
             local_nx, local_ny);
#endif
  }
  return 0;
}

}  // namespace

/**
 * \brief Example 13 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; supports `--mgis <lib>:<behaviour>` and `--help`.
 * \return 0 on success (including OFF-build `--mgis` refusal or `--help`),
 *         2 on a usage error, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  int rc = 0;
  try {
    const Options opt = parse_args(argc, argv);
    if (opt.help) {
      if (alouette_examples::is_rank0()) {
        print_usage(stdout);
      }
    } else {
#ifndef ALOUETTE_HAVE_MGIS
      if (!opt.mgis_spec.empty() && alouette_examples::is_rank0()) {
        std::fprintf(stderr,
                     "mechanics_cell: --mgis %s was given, but this build was "
                     "configured with MFront/MGIS support OFF "
                     "(ALOUETTE_WITH_MGIS=OFF; reconfigure with "
                     "-DALOUETTE_WITH_MGIS=ON for the behaviour path). "
                     "Continuing on the built-in isotropic path.\n",
                     opt.mgis_spec.c_str());
      }
#endif
      rc = run(opt);
    }
  } catch (const UsageError& e) {
    std::fprintf(stderr, "mechanics_cell: %s\n", e.what());
    rc = 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mechanics_cell: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
