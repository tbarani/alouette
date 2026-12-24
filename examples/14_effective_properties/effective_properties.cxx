// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file effective_properties.cxx
 * \brief Example 14: the M6 post-hoc pipeline -- a Cahn-Hilliard spinodal
 *        drives a per-snapshot thermal homogenization using the composable
 *        FieldState, SpectralEvolutionProblem, HomogenizationProblem,
 *        VtiPostProcessing, and HDF5 FieldState persistence APIs.
 * \author Tommaso Barani
 */

#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/problems/HomogenizationProblem.h"
#include "alouette/problems/PostProcessing.h"
#include "alouette/problems/SpectralEvolutionProblem.h"

// Generated from free_energies/spinodal_ch.json by tools/codegen_free_energy.py.
#include "free_energy_spinodal_ch.h"
// examples/support.h: decomposition-safe noise, global reductions, makePeriodicState.
#include "support.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

/// Cells along x of the demonstration box.
constexpr int kNx = 128;
/// Cells along y of the demonstration box.
constexpr int kNy = 128;
/// Domain length along x: h = Lx / Nx = 0.5, the M1 spinodal resolution.
constexpr double kLx = 64.0;
/// Domain length along y: h = 0.5.
constexpr double kLy = 64.0;

/// The phase-1 coexistence composition: `spinodal_ch`'s left well.
constexpr double kC1 = -1.0;
/// The phase-2 coexistence composition: `spinodal_ch`'s right well.
constexpr double kC2 = 1.0;

/// The default phase-1 property (contrast 10 with kLambda2).
constexpr double kLambda1 = 1.0;
/// The default phase-2 property.
constexpr double kLambda2 = 10.0;

/// Default time step (the M1 spinodal value).
constexpr double kDt = 0.05;
/// Default number of CH steps (t = 50).
constexpr long kSteps = 1000;
/// Default snapshot cadence, in steps.
constexpr long kSnapshotEvery = 100;

/// Initial noise amplitude around phi = 0.
constexpr double kNoiseAmplitude = 0.05;
/// Fixed IC seed, so the run is reproducible.
constexpr unsigned kSeed = 20261018u;

/// Convergence tolerance on the cell monitor eta.
constexpr double kEtaTol = 1e-8;
/// Outer-iteration budget per cell solve.
constexpr int kMaxIter = 20000;

/**
 * \brief A command-line usage error: exit 2, distinct from a runtime failure.
 */
class UsageError : public std::runtime_error {
 public:
  /**
   * \brief Construct from the refusal message.
   * \param what The message, printed as `effective_properties: <what>`.
   */
  explicit UsageError(const std::string& what) : std::runtime_error(what) {}
};

/**
 * \brief Parsed command-line options for Example 14.
 */
struct Options {
  alouette::ExecutionKind execution = alouette::ExecutionKind::Host;
  bool allow_shared = false;
  alouette::homogenization::composite::ScalarMap map =
      alouette::homogenization::composite::ScalarMap::ReussMixture;
  std::string map_name = "reuss";
  long steps = kSteps;
  double dt = kDt;
  long snapshot_every = kSnapshotEvery;
  long checkpoint_every = 0;
  std::string out_dir;
  std::string from_checkpoint;
  double lambda1 = kLambda1;
  double lambda2 = kLambda2;
  bool help = false;
  bool steps_given = false;
  bool snapshot_every_given = false;
};

/**
 * \brief Map a `--map` token onto the `ScalarMap` enum and its printed name.
 * \param token The `--map` value.
 * \param map   OUT: the selected enum value.
 * \param name  OUT: the printed name (the same token).
 * \throws UsageError On an unknown token.
 */
void parseMap(const std::string& token,
               alouette::homogenization::composite::ScalarMap& map,
               std::string& name) {
  using alouette::homogenization::composite::ScalarMap;
  if (token == "threshold") {
    map = ScalarMap::Threshold;
  } else if (token == "h") {
    map = ScalarMap::HInterpolation;
  } else if (token == "reuss") {
    map = ScalarMap::ReussMixture;
  } else if (token == "voigt") {
    map = ScalarMap::VoigtMixture;
  } else {
    throw UsageError("--map expects one of threshold, h, reuss, voigt (got '" +
                     token + "'); the four rules are design note D3");
  }
  name = token;
}

/**
 * \brief Parse a strictly positive, finite double, refusing trailing junk.
 * \param raw  The token to parse.
 * \param flag The flag's name, for the error message.
 * \return The parsed value (> 0, finite).
 * \throws UsageError On a malformed, non-positive, or non-finite value.
 */
double parsePositiveDouble(const std::string& raw, const char* flag) {
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(raw, &consumed);
  } catch (const std::exception&) {
    throw UsageError(std::string(flag) + " expects a number (got '" + raw +
                     "')");
  }
  if (consumed != raw.size() || !std::isfinite(value) || !(value > 0.0)) {
    throw UsageError(std::string(flag) +
                     " expects a positive, finite number (got '" + raw + "')");
  }
  return value;
}

/**
 * \brief Parse a strictly positive integer, refusing trailing junk.
 * \param raw  The token to parse.
 * \param flag The flag's name, for the error message.
 * \return The parsed value (>= 1).
 * \throws UsageError On a malformed or non-positive value.
 */
long parsePositiveLong(const std::string& raw, const char* flag) {
  std::size_t consumed = 0;
  long value = 0;
  try {
    value = std::stol(raw, &consumed);
  } catch (const std::exception&) {
    throw UsageError(std::string(flag) + " expects an integer (got '" + raw +
                     "')");
  }
  if (consumed != raw.size() || value < 1) {
    throw UsageError(std::string(flag) +
                     " expects a positive integer (got '" + raw + "')");
  }
  return value;
}

/**
 * \brief Print the command-line grammar to stdout.
 */
void printUsage() {
  std::printf(
      "effective_properties: M6 post-hoc pipeline -- a CH spinodal drives a\n"
      "  per-snapshot thermal homogenization; lambda*(t) prints as a table.\n"
      "\n"
      "usage:\n"
      "  effective_properties [--map threshold|h|reuss|voigt] [--steps N]\n"
      "                       [--dt X] [--snapshot-every N]\n"
      "                       [--lambdas L1,L2] [--out DIR]\n"
      "                       [--checkpoint-every N]\n"
      "  effective_properties --from-checkpoint FILE [--map ...]\n"
      "                       [--lambdas L1,L2] [--dt X]\n"
      "\n"
      "  --map               the scalar composite rule (default reuss)\n"
      "  --steps             CH steps (default %ld)\n"
      "  --dt                time step (default %g)\n"
      "  --snapshot-every    steps between snapshots (default %ld)\n"
      "  --lambdas           the property pair lambda1,lambda2 (default %g,%g)\n"
      "  --out               write VtiPostProcessing .vti/.pvti frames here\n"
      "  --checkpoint-every  write an HDF5 FieldState checkpoint every N steps\n"
      "  --from-checkpoint   load ONE FieldState checkpoint, map, solve, print\n"
      "  --execution         host (default) or cuda; applies to evolution\n"
      "  --cuda-allow-shared allow MPI ranks to share a GPU (tests only)\n"
      "  --help              this text\n",
      kSteps, kDt, kSnapshotEvery, kLambda1, kLambda2);
}

/**
 * \brief Parse the command line.
 * \param argc Argument count (argv[0] is the program name).
 * \param argv Argument vector.
 * \return The parsed options.
 * \throws UsageError On an unknown flag, missing/malformed value, or
 *         incompatible flag combination.
 */
Options parseArgs(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&i, argc, argv](const char* flag) {
      if (i + 1 >= argc) {
        throw UsageError(std::string(flag) + " needs a value");
      }
      return std::string(argv[++i]);
    };
    if (arg == "--map") {
      parseMap(value("--map"), opt.map, opt.map_name);
    } else if (arg == "--execution") {
      const auto what = value("--execution");
      if (what == "cuda") {
        opt.execution = alouette::ExecutionKind::Cuda;
      } else if (what == "host") {
        opt.execution = alouette::ExecutionKind::Host;
      } else {
        throw UsageError("--execution expects host or cuda");
      }
    } else if (arg == "--cuda-allow-shared") {
      opt.allow_shared = true;
    } else if (arg == "--steps") {
      opt.steps = parsePositiveLong(value("--steps"), "--steps");
      opt.steps_given = true;
    } else if (arg == "--dt") {
      opt.dt = parsePositiveDouble(value("--dt"), "--dt");
    } else if (arg == "--snapshot-every") {
      opt.snapshot_every =
          parsePositiveLong(value("--snapshot-every"), "--snapshot-every");
      opt.snapshot_every_given = true;
    } else if (arg == "--lambdas") {
      const std::string raw = value("--lambdas");
      const std::size_t comma = raw.find(',');
      if (comma == std::string::npos || comma == 0 ||
          comma + 1 >= raw.size()) {
        throw UsageError(
            "--lambdas expects the property pair as two comma-separated "
            "positive values (e.g. 1,10); got '" +
            raw + "'");
      }
      opt.lambda1 = parsePositiveDouble(raw.substr(0, comma), "--lambdas");
      opt.lambda2 = parsePositiveDouble(raw.substr(comma + 1), "--lambdas");
    } else if (arg == "--out") {
      opt.out_dir = value("--out");
      if (opt.out_dir.empty()) {
        throw UsageError("--out needs a non-empty directory");
      }
    } else if (arg == "--checkpoint-every") {
      opt.checkpoint_every =
          parsePositiveLong(value("--checkpoint-every"), "--checkpoint-every");
    } else if (arg == "--from-checkpoint") {
      opt.from_checkpoint = value("--from-checkpoint");
      if (opt.from_checkpoint.empty()) {
        throw UsageError("--from-checkpoint needs a file path");
      }
    } else if (arg == "--help" || arg == "-h") {
      opt.help = true;
    } else {
      throw UsageError("unknown option '" + arg + "' (try --help)");
    }
  }

  if (opt.allow_shared && opt.execution != alouette::ExecutionKind::Cuda) {
    throw UsageError("--cuda-allow-shared requires --execution cuda");
  }
  if (!opt.from_checkpoint.empty()) {
    if (!opt.out_dir.empty()) {
      throw UsageError(
          "--from-checkpoint processes ONE loaded snapshot and writes no "
          "frames; drop --out");
    }
    if (opt.checkpoint_every > 0) {
      throw UsageError(
          "--from-checkpoint writes no checkpoint; drop --checkpoint-every");
    }
    if (opt.steps_given || opt.snapshot_every_given) {
      throw UsageError(
          "--steps/--snapshot-every do not apply to --from-checkpoint: the "
          "file's own time decides the single snapshot");
    }
  }
  return opt;
}

/**
 * \brief Compute the global mean of `"phi"` across all ranks (Host or Device).
 *
 * COLLECTIVE: every rank must call this.
 *
 * \param state FieldState owning `"phi"`.
 * \param grid  Global spectral grid.
 * \return Globally averaged value of `"phi"`.
 */
double meanPhi(const alouette::FieldState& state,
                const alouette::SpectralGrid& grid) {
  const auto& phi = state.current("phi");
  if (phi.residency() == alouette::FieldResidency::Host) {
    return alouette_examples::globalMean(phi, grid);
  }
  const auto shape = phi.shape3();
  alouette::Field<double> host_phi("phi_host", shape[0], shape[1], shape[2],
                                   alouette::FieldResidency::Host);
  host_phi.copyFrom(phi);
  return alouette_examples::globalMean(host_phi, grid);
}

/**
 * \brief Scalar map formula restated for one uniform fraction (t = 0 anchor).
 * \param map     Selected rule.
 * \param f       Phase-2 fraction in [0, 1].
 * \param lambda1 Phase-1 property.
 * \param lambda2 Phase-2 property.
 * \return Rule value at fraction `f`.
 */
double uniformProperty(alouette::homogenization::composite::ScalarMap map,
                        double f, double lambda1, double lambda2) {
  using alouette::homogenization::composite::ScalarMap;
  if (f <= 0.0) {
    return lambda1;
  }
  if (f >= 1.0) {
    return lambda2;
  }
  switch (map) {
    case ScalarMap::Threshold:
      return (f > 0.5) ? lambda2 : lambda1;
    case ScalarMap::HInterpolation: {
      const double weight = f * f * f * (6.0 * f * f - 15.0 * f + 10.0);
      return weight * lambda2 + (1.0 - weight) * lambda1;
    }
    case ScalarMap::ReussMixture:
      return 1.0 / (f / lambda2 + (1.0 - f) / lambda1);
    case ScalarMap::VoigtMixture:
      return f * lambda2 + (1.0 - f) * lambda1;
  }
  return lambda1;
}

/**
 * \brief Measured quantities for one homogenized snapshot.
 */
struct SnapshotRow {
  long step = -1;
  double time = 0.0;
  double f2_lever = 0.0;
  double band_fraction = 0.0;
  long band_voxels = 0;
  long fallback_voxels = 0;
  int iters = 0;
  double lambda_star[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
};

/**
 * \brief Print the run configuration summary once on rank 0.
 * \param opt     Parsed command-line options.
 * \param state   Decomposition-matched FieldState.
 * \param restart Checkpoint path, or empty for in-process runs.
 */
void printCharacteristics(const Options& opt, const alouette::FieldState& state,
                           const std::string& restart) {
  if (!alouette_examples::isRank0()) {
    return;
  }
  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  const auto& g = state.geometry();
  std::printf(
      "effective_properties: M6 post-hoc pipeline -- a CH spinodal drives a "
      "thermal cell, np = %d\n",
      np);
  std::printf(
      "   model: spinodal_ch (SpectralEvolutionProblem, wells at +-1)\n");
  std::printf("   grid: %d x %d cells, Lx = Ly = %g (h = %g)\n", kNx, kNy,
              kLx, kLx / static_cast<double>(kNx));
  std::printf("   execution: %s\n",
              (opt.execution == alouette::ExecutionKind::Cuda) ? "cuda"
                                                               : "host");
  std::printf(
      "   coexistence pair (c1, c2) = (%g, %g): band is {c1 < phi < c2}; "
      "f2 = (phi - c1)/(c2 - c1) at the conserved mean composition\n",
      kC1, kC2);
  std::printf(
      "   property pair (lambda1, lambda2) = (%g, %g) (contrast %g)\n",
      opt.lambda1, opt.lambda2, opt.lambda2 / opt.lambda1);
  std::printf("   scalar map: %s\n", opt.map_name.c_str());
  std::printf(
      "   this rank's slab: %d x %d x %d cells, local origin "
      "(x0 = %d, y0 = %d, z0 = %d)\n",
      g.local_nx, g.local_ny, g.local_nz, g.ox0, g.oy0, g.oz0);
  if (!restart.empty()) {
    std::printf(
        "   restart: %s (loaded via loadFieldStateH5; layout validated)\n",
        restart.c_str());
  } else {
    std::printf(
        "   solver: StabilizedSemiImplicit via SpectralEvolutionProblem, "
        "dt = %g; %ld steps, snapshot every %ld\n",
        opt.dt, opt.steps, opt.snapshot_every);
  }
}

/**
 * \brief Print the lambda*(t) table header.
 * \param map_name Selected map name.
 */
void printTableHeader(const std::string& map_name) {
  std::printf(
      "\n-- lambda*(t) under the %s map (HomogenizationProblem::Thermal; "
      "max iters across loads)\n",
      map_name.c_str());
  std::printf("   %6s %10s %13s %10s %8s %8s %7s %13s %13s\n", "step", "t",
              "f2_lever", "f_band", "band", "fallbk", "iters", "lambda*_xx",
              "lambda*_yy");
}

/**
 * \brief Print one row of the lambda*(t) table.
 * \param row Snapshot measurements.
 */
void printTableRow(const SnapshotRow& row) {
  const std::string step =
      (row.step >= 0) ? std::to_string(row.step) : std::string("-");
  std::printf("   %6s %10.4f %13.9f %10.3e %8ld %8ld %7d %13.8g %13.8g\n",
              step.c_str(), row.time, row.f2_lever, row.band_fraction,
              row.band_voxels, row.fallback_voxels, row.iters,
              row.lambda_star[0][0], row.lambda_star[1][1]);
}

/**
 * \brief Construct the HDF5 FieldState checkpoint path for a given step.
 * \param opt  Parsed command-line options.
 * \param step CH step index.
 * \return Checkpoint file path.
 */
std::string checkpointPath(const Options& opt, long step) {
  const std::string dir = opt.out_dir.empty() ? std::string(".") : opt.out_dir;
  char name[64];
  std::snprintf(name, sizeof name, "effective_properties_%06ld.h5", step);
  return dir + "/" + name;
}

/**
 * \brief Update `"lambda"` and `"f2"` in `state` from `"phi"` for output frames.
 * \param pf_map Phase-field composite map (Host).
 * \param state  FieldState holding `"phi"`, `"lambda"`, and `"f2"`.
 * \param opt    Parsed command-line options (map and property pair).
 */
void populateFrameFields(
    alouette::homogenization::composite::PhaseFieldMap& pf_map,
    alouette::FieldState& state, const Options& opt) {
  const auto& phi = state.current("phi");
  const auto shape = phi.shape3();
  alouette::Field<double> phi_host("phi_host", shape[0], shape[1], shape[2],
                                   alouette::FieldResidency::Host);
  phi_host.copyFrom(phi);
  auto geom = pf_map.compute(phi_host);
  const auto prop =
      pf_map.scalarProperty(geom, opt.map, opt.lambda1, opt.lambda2);
  state.current("lambda").copyFrom(prop);
  state.current("f2").copyFrom(geom.f2);
}

/**
 * \brief Evaluate one snapshot with `HomogenizationProblem` and optional frames.
 * \param hom    Configured thermal `HomogenizationProblem`.
 * \param pf_map Host `PhaseFieldMap` used to populate frame fields when needed.
 * \param state  Shared `FieldState`.
 * \param grid   Global spectral grid.
 * \param opt    Parsed command-line options.
 * \param t      Current simulation time.
 * \param step   CH step index (-1 for checkpoint restarts).
 * \param fill_frames True to populate `"lambda"` and `"f2"` on `state`.
 * \return Measured snapshot row.
 */
SnapshotRow analyseSnapshot(
    alouette::HomogenizationProblem& hom,
    alouette::homogenization::composite::PhaseFieldMap& pf_map,
    alouette::FieldState& state, const alouette::SpectralGrid& grid,
    const Options& opt, double t, long step, bool fill_frames) {
  const alouette::SolveReport report = hom.solve(state, t, opt.dt);
  if (!report.converged) {
    throw std::runtime_error("thermal load exhausted its iteration budget");
  }
  if (fill_frames) {
    populateFrameFields(pf_map, state, opt);
  }

  SnapshotRow row;
  row.step = step;
  row.time = t;
  row.f2_lever = (meanPhi(state, grid) - kC1) / (kC2 - kC1);
  row.band_voxels =
      static_cast<long>(report.metrics.getOr<int>("bandVoxels", 0));
  row.fallback_voxels =
      static_cast<long>(report.metrics.getOr<int>("fallbackVoxels", 0));
  const double cells = static_cast<double>(kNx) * static_cast<double>(kNy);
  row.band_fraction = static_cast<double>(row.band_voxels) / cells;
  row.iters = report.iterations;

  const auto& k_eff = hom.lastEffectiveTensor();
  if (k_eff.size() >= 5) {
    row.lambda_star[0][0] = k_eff[0];
    row.lambda_star[0][1] = k_eff[1];
    row.lambda_star[1][0] = k_eff[3];
    row.lambda_star[1][1] = k_eff[4];
  }
  return row;
}

/**
 * \brief Create and configure the `FieldState` layout shared by both modes.
 * \param grid Global spectral grid.
 * \param opt  Parsed command-line options.
 * \return Decomposition-matched `FieldState` with `phi`, `lambda`, and `f2`.
 */
alouette::FieldState makeState(const alouette::SpectralGrid& grid,
                                const Options& opt) {
  alouette::FieldState state = alouette_examples::makePeriodicState(
      grid, opt.execution, alouette::FftKind::R2C,
      alouette::Runtime::mpiComm());
  state.addField("phi", true);
  state.addField("lambda", false);
  state.addField("f2", false);
  return state;
}

/**
 * \brief Configure a thermal `HomogenizationProblem` from CLI options.
 * \param hom Target `HomogenizationProblem` to configure.
 * \param opt Parsed command-line options.
 */
void configureHomogenization(alouette::HomogenizationProblem& hom,
                              const Options& opt) {
  hom.setPhaseField("phi", kC1, kC2);
  hom.setScalarMap(opt.map, opt.lambda1, opt.lambda2);
  hom.setCadence(1);
  hom.setSolverParameters(alouette::Parameters{
      {"max_iter", kMaxIter}, {"eta_tol", kEtaTol}, {"fft", "r2c"}});
}

/**
 * \brief The in-process pipeline: evolve, snapshot, homogenize, report.
 * \param opt Parsed command-line options.
 * \return 0 on success.
 */
int runPipeline(const Options& opt) {
  void* comm = alouette::Runtime::mpiComm();
  const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);
  alouette::FieldState state = makeState(grid, opt);

  // Initialize phi with deterministic global-index noise around 0.
  const auto& g = state.geometry();
  auto& phi = state.current("phi");
  if (phi.residency() == alouette::FieldResidency::Device) {
    alouette::Field<double> seed("phase_ic", g.local_nx, g.local_ny,
                                 g.local_nz, alouette::FieldResidency::Host);
    alouette_examples::fillNoise(seed, g.ox0, g.oy0, 0.0, kNoiseAmplitude,
                                  kSeed);
    phi.copyFrom(seed);
  } else {
    alouette_examples::fillNoise(phi, g.ox0, g.oy0, 0.0, kNoiseAmplitude,
                                  kSeed);
  }
  state.update();

  auto model = std::make_shared<alouette::generated::FreeEnergy_spinodal_ch>();
  alouette::SpectralEvolutionProblem evolution("ch", grid, opt.execution, comm);
  evolution.setModel(model, {"phi"});
  evolution.setTimeIntegrator(
      "StabilizedSemiImplicit",
      alouette::Parameters{{"fft", "r2c"}, {"dt", opt.dt}});
  evolution.initialize(state);

  alouette::HomogenizationProblem hom(
      "thermal", grid, alouette::HomogenizationKind::Thermal, opt.execution,
      comm);
  configureHomogenization(hom, opt);
  hom.initialize(state);

  alouette::homogenization::composite::PhaseFieldMap pf_map(
      grid, comm, kC1, kC2, alouette::FftKind::R2C,
      alouette::ExecutionKind::Host);

  const bool have_out = !opt.out_dir.empty();
  std::unique_ptr<alouette::VtiPostProcessing> vti_pp;
  if (have_out) {
    vti_pp = std::make_unique<alouette::VtiPostProcessing>(
        opt.out_dir, "effective_properties",
        std::vector<std::string>{"phi", "lambda", "f2"}, 1, comm);
  }

  printCharacteristics(opt, state, "");

  const double F0 = evolution.lyapunov();
  const double mean0 = meanPhi(state, grid);

  if (alouette_examples::isRank0()) {
    printTableHeader(opt.map_name);
  }

  const bool need_frames_0 = have_out || (opt.checkpoint_every > 0);
  double t = 0.0;
  SnapshotRow first = analyseSnapshot(hom, pf_map, state, grid, opt, t, 0,
                                       need_frames_0);
  if (alouette_examples::isRank0()) {
    printTableRow(first);
    const double anchor =
        uniformProperty(opt.map, first.f2_lever, opt.lambda1, opt.lambda2);
    const double dev_xx = std::abs(first.lambda_star[0][0] - anchor) / anchor;
    const double dev_yy = std::abs(first.lambda_star[1][1] - anchor) / anchor;
    std::printf(
        "   t=0 anchor: uniform map at the measured f2 = %.9f gives %.8g; "
        "max rel dev = %.2e (O(noise^2))\n",
        first.f2_lever, anchor, std::max(dev_xx, dev_yy));
  }

  if (have_out) {
    vti_pp->execute(state, t, opt.dt, alouette::Parameters{});
  }
  long checkpoints = 0;
  if (opt.checkpoint_every > 0) {
    const std::string path = checkpointPath(opt, 0);
    alouette::saveFieldStateH5(path, state, t, opt.dt,
                                  alouette::Parameters{{"step", 0}}, comm);
    ++checkpoints;
    if (alouette_examples::isRank0()) {
      std::printf("   checkpoint: %s (step 0)\n", path.c_str());
    }
  }

  SnapshotRow last = first;
  double lever_drift = 0.0;
  long fallbacks = first.fallback_voxels;
  double max_asym = std::abs(first.lambda_star[0][1] - first.lambda_star[1][0]);

  for (long n = 1; n <= opt.steps; ++n) {
    evolution.solve(state, t, opt.dt);
    state.update();
    t += opt.dt;

    const bool do_snap = (n % opt.snapshot_every == 0);
    const bool do_ckpt = (opt.checkpoint_every > 0 && n % opt.checkpoint_every == 0);
    if (do_snap) {
      last = analyseSnapshot(hom, pf_map, state, grid, opt, t, n,
                              have_out || do_ckpt);
      if (alouette_examples::isRank0()) {
        printTableRow(last);
      }
      lever_drift =
          std::max(lever_drift, std::abs(last.f2_lever - first.f2_lever));
      fallbacks += last.fallback_voxels;
      max_asym = std::max(
          max_asym, std::abs(last.lambda_star[0][1] - last.lambda_star[1][0]));
      if (have_out) {
        vti_pp->execute(state, t, opt.dt, alouette::Parameters{});
      }
    } else if (do_ckpt) {
      populateFrameFields(pf_map, state, opt);
    }
    if (do_ckpt) {
      const std::string path = checkpointPath(opt, n);
      alouette::saveFieldStateH5(
          path, state, t, opt.dt,
          alouette::Parameters{{"step", static_cast<int>(n)}}, comm);
      ++checkpoints;
      if (alouette_examples::isRank0()) {
        std::printf("   checkpoint: %s (step %ld)\n", path.c_str(), n);
      }
    }
  }

  const double F1 = evolution.lyapunov();
  const double mean1 = meanPhi(state, grid);

  if (alouette_examples::isRank0()) {
    std::printf("\n-- invariants and the series' endpoints\n");
    std::printf(
        "   lever fraction: max |f2(t) - f2(0)| = %.3e (CH conserves <phi>)\n",
        lever_drift);
    std::printf(
        "   band fraction: %.3e -> %.3e\n", first.band_fraction,
        last.band_fraction);
    std::printf("   sub-floor fallbacks over the run: %ld\n", fallbacks);
    std::printf(
        "   lambda* series: first (xx, yy) = (%.8g, %.8g), last = (%.8g, "
        "%.8g)\n",
        first.lambda_star[0][0], first.lambda_star[1][1],
        last.lambda_star[0][0], last.lambda_star[1][1]);
    std::printf("   self-adjointness: max |lambda*_xy - lambda*_yx| = %.3e\n",
                max_asym);
    std::printf(
        "   F(0) = %.10g  F(%ld) = %.10g  (%s);  mean phi drift = %.3e\n", F0,
        opt.steps, F1, (F1 < F0) ? "decreased" : "DID NOT DECREASE",
        mean1 - mean0);
    if (have_out) {
      std::printf(
          "\n   wrote VTI/PVTI frames to %s/effective_properties.pvd\n"
          "   independent check: ./scripts/verify_vti.sh %s\n",
          opt.out_dir.c_str(), opt.out_dir.c_str());
    } else {
      std::printf("\n   no --out directory given: no frames written\n");
    }
    if (opt.checkpoint_every > 0) {
      std::printf(
          "   %ld checkpoint(s) written via saveFieldStateH5; load one with "
          "--from-checkpoint <file>\n",
          checkpoints);
    }
  }
  return 0;
}

/**
 * \brief The two-run workflow's second half: load FieldState HDF5, solve, print.
 * \param opt Parsed command-line options.
 * \return 0 on success.
 */
int runFromCheckpoint(const Options& opt) {
  void* comm = alouette::Runtime::mpiComm();
  const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);
  alouette::FieldState state = makeState(grid, opt);

  const alouette::FieldStateCheckpointInfo info =
      alouette::loadFieldStateH5(opt.from_checkpoint, state, comm);

  auto model = std::make_shared<alouette::generated::FreeEnergy_spinodal_ch>();
  alouette::SpectralEvolutionProblem evolution("ch", grid, opt.execution, comm);
  evolution.setModel(model, {"phi"});
  evolution.setTimeIntegrator(
      "StabilizedSemiImplicit",
      alouette::Parameters{{"fft", "r2c"}, {"dt", opt.dt}});
  evolution.initialize(state);

  alouette::HomogenizationProblem hom(
      "thermal", grid, alouette::HomogenizationKind::Thermal, opt.execution,
      comm);
  configureHomogenization(hom, opt);
  hom.initialize(state);
  alouette::homogenization::composite::PhaseFieldMap pf_map(
      grid, comm, kC1, kC2, alouette::FftKind::R2C,
      alouette::ExecutionKind::Host);

  printCharacteristics(opt, state, opt.from_checkpoint);

  const double F = evolution.lyapunov();
  const double mean = meanPhi(state, grid);
  const long step = info.metrics.getOr<int>("step", -1);

  if (alouette_examples::isRank0()) {
    std::printf(
        "   loaded state: t = %.10g, F = %.10g, mean phi = %.12g\n",
        info.time, F, mean);
    printTableHeader(opt.map_name);
  }

  const SnapshotRow row =
      analyseSnapshot(hom, pf_map, state, grid, opt, info.time, step, false);
  if (alouette_examples::isRank0()) {
    printTableRow(row);
  }
  return 0;
}

}  // namespace

/**
 * \brief Example 14 entry point.
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; see printUsage() for the grammar.
 * \return 0 on success, 2 on a usage error, 1 if the run threw.
 */
int main(int argc, char** argv) {
  bool own_mpi = false;
  int rc = 0;
  try {
    const Options opt = parseArgs(argc, argv);
    if (opt.help) {
      printUsage();
    } else {
      if (opt.execution == alouette::ExecutionKind::Cuda) {
        if (!alouette::cudaExecutionCompiled()) {
          throw UsageError("--execution cuda requires ALOUETTE_WITH_GPU=ON");
        }
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (!initialized) {
          MPI_Init(&argc, &argv);
          own_mpi = true;
        }
        alouette::Runtime::configureCuda(alouette::Runtime::mpiComm(),
                                          opt.allow_shared);
      }
      alouette::Runtime::init(argc, argv);
      rc = opt.from_checkpoint.empty() ? runPipeline(opt)
                                       : runFromCheckpoint(opt);
    }
  } catch (const UsageError& e) {
    std::fprintf(stderr, "effective_properties: %s\n", e.what());
    rc = 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "effective_properties: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  if (own_mpi) {
    MPI_Finalize();
  }
  return rc;
}
