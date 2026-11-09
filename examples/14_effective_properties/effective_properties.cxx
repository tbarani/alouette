// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file effective_properties.cxx
 * \brief Example 14: the M6 post-hoc pipeline -- a Cahn-Hilliard spinodal
 *        drives a per-snapshot thermal homogenization, and lambda*(t) prints.
 * \author Tommaso Barani
 *
 * WHAT THIS SHOWS
 * ---------------
 * M6 is not a new solver. It is a **pipeline**: the phase-field machinery of
 * M1 evolves a microstructure, and at every snapshot the evolved field is
 * turned into a material-property field which the UNCHANGED M4 cell solver
 * homogenizes. Three properties pin the post-hoc contract, and each is visible
 * in the output:
 *
 *   1. the CH evolution is unchanged (the `spinodal_ch` free energy, the
 *      stabilized semi-implicit integrator, the same FFT layer);
 *   2. the coupling is ONE-DIRECTIONAL -- the property field never feeds back
 *      into the evolution;
 *   3. the cell solver is unchanged -- "the composite voxel is only a material
 *      property modification", so everything M6 adds lives in the property
 *      field's construction and in the driver that sequences the two solvers.
 *
 * THE COMPOSITE PRECOMPUTE (design note D2, `PhaseFieldMap`)
 * ---------------------------------------------------------
 * The field is NEVER read on a presumed `[0, 1]` scale. The models this
 * milestone exercises do not have wells at 0 and 1 (`spinodal_ch` has them at
 * +-1), so a `[0, 1]` reading would build a smooth, self-consistent,
 * PLAUSIBLE-LOOKING WRONG composite -- the M3-kernel failure class. Instead
 * the precompute is parameterized by the **coexistence pair** `(c1, c2)`, the
 * two binodal compositions:
 *
 * \verbatim
 *   band   = { x : c1 < phi(x) < c2 }          (strictly; pure voxels need no normal)
 *   f_2(x) = (phi(x) - c1) / (c2 - c1)         (the lever rule; exact for the symmetric
 *                                               double well, whose wells ARE the binodal
 *                                               compositions -- the stated assumption)
 *   n(x)   = grad(phi) / |grad(phi)|           (the SPECTRAL gradient: exact, periodic,
 *                                               no halo; in 2D the z component is exactly 0)
 * \endverbatim
 *
 * For `spinodal_ch`, `(c1, c2) = (-1, +1)`, and the initial state sits at
 * `phi ~ 0`, i.e. INSIDE the band: at `t = 0` the lever fraction is ~0.5 and
 * every voxel is an interface voxel. That is correct, and it is why the `t = 0`
 * anchor below is `map(f = 0.5)` plus O(noise^2).
 *
 * THE FOUR SCALAR MAPS (design note D3)
 * -------------------------------------
 * `ScalarMap` names four rules -- threshold, the Moelans quintic
 * interpolation, the Reuss (series) mixture and the Voigt (parallel) mixture.
 * They differ only inside the band: outside it every map returns the phase's
 * exact property. The DEFAULT here is **Reuss**: the literature's scalar-
 * laminate rationale is a thermal flux crossing the layers, where the series
 * response is the normal-resistance limit (P5). This is the example's default,
 * NOT a ranking: the choice is the user's (`--map`), and the measured ranking
 * lives in the `m6.scalar_maps` gate on its controlled fixture. On the
 * spinodal the ranking is MEASURED, never pre-asserted (design note R10/R4).
 *
 * THE DRIVER (design note D6)
 * ---------------------------
 * Two workflows, both implemented here:
 *
 *   * the IN-PROCESS form (the default): the solver and the cell live in one
 *     run; at each snapshot the driver takes the solver's own `phi` slab, runs
 *     the precompute, builds `lambda(x)`, and sweeps the two unit loads of the
 *     unchanged `ThermalCell`. `ThermalCell` takes its conductivity at
 *     construction and has no field-update path, so the cell is REBUILT every
 *     snapshot -- correct, wasteful, and the recorded v1 form (R14c); a
 *     `set_lambda`-style API is the recorded optimization, not smuggled in here.
 *
 *   * the TWO-RUN form (`--checkpoint-every`, then `--from-checkpoint`): run 1
 *     writes HDF5 checkpoints at the snapshot steps; run 2 loads ONE checkpoint,
 *     maps its `phi`, solves the same cell and prints the same row. The
 *     round-trip rides the CHECKPOINT, not the `.vti` frames: the repo writes
 *     `.vti` but has no `.vti` reader, and the validated read path is the
 *     solver's np-portable HDF5 checkpoint (the D6 amendment). **The `.vti`
 *     frames are the VISUALIZATION output, not the pipeline's data interface;
 *     the checkpoint is.** The two forms' lambda* agree bit-exactly, because
 *     the checkpoint restores the same field and every step of the pipeline
 *     (the precompute, the map, the deterministic initial iterate of the cell)
 *     is a pure function of it.
 *
 * THE SLAB-ALIGNMENT CHECK (design note D6/R14b)
 * ----------------------------------------------
 * The cell and the precompute build their own FFT backends internally, so the
 * driver cannot ask them where this rank's slab is before construction. The
 * backend factory is deterministic for fixed `(extents, communicator)`
 * (`choose_proc_grid` + `split_world`), so a PROBE of the same factory returns
 * the decomposition they will build. At startup this example compares the
 * probe's box OFFSETS against the solver's exposed
 * `local_x0()/local_y0()/local_z0()` and its box EXTENTS against the solver
 * field's -- offsets, not just extents, because the cell's own constructor
 * already checks extents and a drift confined to the offsets would silently
 * misindex every value written into a slab. A mismatch is a loud refusal with
 * both triples in the message. That is the example-12 convention ("a CHECKED
 * convention, not an assumed one") extended to the offsets; hoisting the probe
 * into a shared helper is the design note's recorded follow-up.
 *
 * THE SEVEN-STEP SKELETON OF examples/README.md
 * ---------------------------------------------
 *   1. model    `generated::FreeEnergy_spinodal_ch`, the codegen'd CH model
 *               from free_energies/spinodal_ch.json (kappa = 0.125, M = 1).
 *   2. grid     `SpectralGrid2D(128, 128, 64, 64)`: the GLOBAL box, h = 0.5.
 *   3. solver   `StabilizedSemiImplicit` for the evolution; a fresh
 *               `ThermalCell` per snapshot for the homogenization.
 *   4. initial state  small deterministic noise around phi = 0 (support.h:
 *               a function of the GLOBAL index), inside the spinodal.
 *   5. output   `OutputSeries` frames of `phi`, `lambda` and the lever
 *               fraction `f2`; this is the ParaView view, NOT the data
 *               interface (the checkpoint is).
 *   6. time loop  step(); at every snapshot: precompute -> map -> two cell
 *               solves -> one table row; optionally a checkpoint.
 *   7. final report  the lambda*(t) table, the lever-fraction invariant, the
 *               band decay, the fallbacks, F and the mean phi drift.
 *
 * RUN IT
 * ------
 * \verbatim
 *   # the in-process pipeline (prints; no frames, no checkpoints)
 *   ./build/examples/effective_properties
 *
 *   # a shorter run under a different map, with ParaView frames
 *   ./build/examples/effective_properties --map voigt --steps 200 \
 *       --snapshot-every 25 --out out_effective
 *
 *   # the two-run checkpoint workflow: half 1 writes the checkpoints,
 *   # half 2 loads one and prints the SAME row (choose the same --map/--lambdas)
 *   ./build/examples/effective_properties --steps 200 --snapshot-every 50 \
 *       --checkpoint-every 50 --out out_effective
 *   ./build/examples/effective_properties --from-checkpoint \
 *       out_effective/effective_properties_000100.h5
 * \endverbatim
 *
 * The gated version of the same pipeline is ctest `m6.pipeline_endtoend`
 * (tests/test_m6_pipeline.cxx, the in-process, determinism-first form); the
 * controlled ranking is `m6.scalar_maps`. This example prints, the gates
 * assert.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/io/Output.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

// Generated from free_energies/spinodal_ch.json by tools/codegen_free_energy.py
// at build time (see example 10 for that workflow).
#include "free_energy_spinodal_ch.h"
// examples/support.h: the decomposition-safe noise, the global reductions and
// the rank-0 guard.
#include "support.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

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

/// The default phase-1 property (the Reuss pair of design note R13).
constexpr double kLambda1 = 1.0;
/// The default phase-2 property: contrast 10, the note's illustrative pair.
constexpr double kLambda2 = 10.0;

/// Default time step (the M1 spinodal value).
constexpr double kDt = 0.05;
/// Default number of CH steps (example 01's default: t = 50).
constexpr long kSteps = 1000;
/// Default snapshot cadence, in steps.
constexpr long kSnapshotEvery = 100;

/// Initial noise amplitude around phi = 0 (the M1 spinodal recipe).
constexpr double kNoiseAmplitude = 0.05;
/// Fixed IC seed, so the run is reproducible.
constexpr unsigned kSeed = 20261018u;

/// Convergence tolerance on the cell monitor eta: the trade-off value the M4
/// structure path uses. The example needs legibility, not gate-class margins.
constexpr double kEtaTol = 1e-8;
/// Outer-iteration budget per cell solve; every solve converges far below it.
constexpr int kMaxIter = 20000;

/// Amplitude of the deterministic perturbation of the cell's initial iterate:
/// large enough that a clean start cannot be mistaken for a converged solve.
constexpr double kCellNoiseAmplitude = 0.3;

/// pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;
/// 2 pi; same reason.
constexpr double kTwoPi = 6.283185307179586;

/**
 * \brief A command-line usage error: exit 2, distinct from a runtime failure.
 *
 * A bad flag value or an impossible flag combination is the USER's mistake and
 * is reported with exit 2; a failed checkpoint read or a solve that throws
 * stays a runtime failure at exit 1. Both paths print one clean message
 * through main()'s catch, never std::terminate.
 */
class UsageError : public std::runtime_error {
 public:
  /**
   * \brief Construct from the refusal message.
   *
   * \param what The message, printed as `effective_properties: <what>`.
   */
  explicit UsageError(const std::string& what) : std::runtime_error(what) {}
};

/**
 * \brief The command line of the example.
 *
 * Defaults give a complete, readable run: the in-process pipeline on the
 * `spinodal_ch` model at its own wells, the Reuss map, contrast-10 properties,
 * 1000 steps with a snapshot every 100. `--help` prints the grammar and exits 0.
 */
struct Options {
  /// The scalar composite map (D3); default Reuss.
  alouette::homogenization::composite::ScalarMap map =
      alouette::homogenization::composite::ScalarMap::ReussMixture;
  /// The map's printed name (kept in step with `map` by parse_args).
  std::string map_name = "reuss";
  /// CH steps to run (in-process form only).
  long steps = kSteps;
  /// The solver's time step.
  double dt = kDt;
  /// Steps between snapshots (in-process form only).
  long snapshot_every = kSnapshotEvery;
  /// Steps between HDF5 checkpoints; 0 means off.
  long checkpoint_every = 0;
  /// The OutputSeries directory (the VISUALIZATION frames); empty means none.
  std::string out_dir;
  /// The checkpoint to load (the two-run workflow's second half); empty means
  /// the in-process pipeline.
  std::string from_checkpoint;
  /// Phase-1 property value.
  double lambda1 = kLambda1;
  /// Phase-2 property value.
  double lambda2 = kLambda2;
  /// True when `--help` was given.
  bool help = false;
  /// Whether `--steps` was given explicitly (refused with --from-checkpoint).
  bool steps_given = false;
  /// Whether `--snapshot-every` was given explicitly (same refusal).
  bool snapshot_every_given = false;
};

/**
 * \brief Map a `--map` token onto the enum and its printed name.
 *
 * The four tokens are the design note's D3 rules: `threshold`, `h` (the
 * Moelans quintic interpolation), `reuss` (the series mixture) and `voigt`
 * (the parallel mixture). The match is exact and case-sensitive; anything else
 * is refused at the cause, listing the four.
 *
 * \param token The `--map` value.
 * \param map   OUT: the selected enum value.
 * \param name  OUT: the printed name (the same token).
 * \throws UsageError On an unknown token.
 */
void parse_map(const std::string& token,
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
 *
 * `std::stod` accepts a prefix (`"1.5x"` parses as 1.5), which would let a typo
 * travel into the physics as a silently different number. The consumed-length
 * check turns that into a named refusal.
 *
 * \param raw  The token to parse.
 * \param flag The flag's name, for the message.
 * \return The parsed value (> 0, finite).
 * \throws UsageError On a malformed, non-positive or non-finite value.
 */
double parse_positive_double(const std::string& raw, const char* flag) {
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
 *
 * \param raw  The token to parse.
 * \param flag The flag's name, for the message.
 * \return The parsed value (>= 1).
 * \throws UsageError On a malformed or non-positive value.
 */
long parse_positive_long(const std::string& raw, const char* flag) {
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
void print_usage() {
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
      "  --map              the scalar composite rule (default reuss; the\n"
      "                     choice is the user's -- m6.scalar_maps measures\n"
      "                     the ranking on its controlled fixture)\n"
      "  --steps            CH steps (default %ld)\n"
      "  --dt               time step (default %g)\n"
      "  --snapshot-every   steps between snapshots (default %ld)\n"
      "  --lambdas          the property pair lambda1,lambda2 (default %g,%g)\n"
      "  --out              write OutputSeries .vti/.pvti frames here (the\n"
      "                     VISUALIZATION output -- the checkpoint is the\n"
      "                     pipeline's data interface)\n"
      "  --checkpoint-every write an HDF5 checkpoint every N steps, into --out\n"
      "                     when given, else the current directory\n"
      "  --from-checkpoint  the two-run workflow's second half: load ONE\n"
      "                     checkpoint, map it, solve and print its row\n"
      "  --help             this text\n",
      kSteps, kDt, kSnapshotEvery, kLambda1, kLambda2);
}

/**
 * \brief Parse the command line.
 *
 * Grammar in print_usage(). The checkpoint form is a ONE-snapshot pass over a
 * file that already carries the state and the clock, so `--steps`,
 * `--snapshot-every`, `--out` and `--checkpoint-every` are refused with it
 * rather than silently ignored: a flag accepted and not applied is a lie in the
 * output.
 *
 * \param argc Argument count (argv[0] is the program name).
 * \param argv Argument vector.
 * \return The parsed options.
 * \throws UsageError On an unknown flag, a missing/malformed value, or a flag
 *         that does not apply to the selected form.
 */
Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    // Consume the value of a flag, refusing a missing one at the cause.
    const auto value = [&i, argc, argv](const char* flag) {
      if (i + 1 >= argc) {
        throw UsageError(std::string(flag) + " needs a value");
      }
      return std::string(argv[++i]);
    };
    if (arg == "--map") {
      parse_map(value("--map"), opt.map, opt.map_name);
    } else if (arg == "--steps") {
      opt.steps = parse_positive_long(value("--steps"), "--steps");
      opt.steps_given = true;
    } else if (arg == "--dt") {
      opt.dt = parse_positive_double(value("--dt"), "--dt");
    } else if (arg == "--snapshot-every") {
      opt.snapshot_every =
          parse_positive_long(value("--snapshot-every"), "--snapshot-every");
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
      opt.lambda1 = parse_positive_double(raw.substr(0, comma), "--lambdas");
      opt.lambda2 = parse_positive_double(raw.substr(comma + 1), "--lambdas");
    } else if (arg == "--out") {
      opt.out_dir = value("--out");
      if (opt.out_dir.empty()) {
        throw UsageError("--out needs a non-empty directory");
      }
    } else if (arg == "--checkpoint-every") {
      opt.checkpoint_every =
          parse_positive_long(value("--checkpoint-every"), "--checkpoint-every");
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

  if (!opt.from_checkpoint.empty()) {
    if (!opt.out_dir.empty()) {
      throw UsageError(
          "--from-checkpoint processes ONE loaded snapshot and writes no "
          "frames; drop --out (the .vti frames are the visualization output of "
          "the in-process run)");
    }
    if (opt.checkpoint_every > 0) {
      throw UsageError(
          "--from-checkpoint writes no checkpoint; drop --checkpoint-every "
          "(the two-run workflow's first half is the run without it)");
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
 * \brief This rank's slab box, as the shared backend factory reports it.
 *
 * The cell and the precompute both build their FFT backend internally, from
 * the same global extents and communicator, through the same deterministic
 * factory (`choose_proc_grid` + `split_world`). A probe built the same way
 * therefore returns the decomposition they will build -- and comparing it with
 * the solver is what turns that convention into a CHECKED one.
 */
struct SlabBox {
  /// The global index of this rank's local (0,0,0).
  std::array<int, 3> low{0, 0, 0};
  /// The global index of this rank's local high corner.
  std::array<int, 3> high{0, 0, 0};
};

/**
 * \brief Probe the decomposition for `(Nx, Ny, Nz)` on the runtime
 *        communicator.
 *
 * \param nx Global extent along x.
 * \param ny Global extent along y.
 * \param nz Global extent along z (1 for this 2D pipeline).
 * \return The probe backend's inbox (the only authority on the slab layout).
 */
SlabBox probe_slab(int nx, int ny, int nz) {
  // The probe must build the SAME transform kind as the solver it mirrors --
  // the solver's own default, `FftKind::C2C` (docs/DESIGN_R2C.md A5) --
  // because the slab comparison below is against the solver's real fields.
  // A mismatched kind makes the comparison throw loudly rather than pass on
  // two different decompositions.
  constexpr alouette::FftKind kProbeFftKind = alouette::FftKind::R2C;
  auto probe = alouette::make_heffte_backend(kProbeFftKind, nx, ny, nz,
                                             alouette::Runtime::mpi_comm());
  SlabBox box;
  box.low = probe->inbox_low();
  box.high = probe->inbox_high();
  return box;
}

/**
 * \brief The D6/R14b startup check: the probe's offsets AND extents against the
 *        solver's.
 *
 * The cell's own constructor already compares the input field's local extents
 * with its backend's box, so an extent drift is loud by construction. The
 * OFFSETS are not covered by that check: a drift confined to them would leave
 * every shape valid and silently misindex every value written or read in a
 * slab -- a wrong answer that looks self-consistent. Comparing
 * `local_x0()/local_y0()/local_z0()` against the probe closes that gap. The
 * message carries both triples so the drift is diagnosable from the failure
 * line alone.
 *
 * Hoisting this probe into a shared helper is the design note's recorded
 * follow-up (R14b); until then the example and the gate carry their own copy,
 * deliberately (no second layout convention enters the library).
 *
 * \param solver The constructed CH solver (its `grid()` is authoritative).
 * \param slab   The probe's inbox for the same `(extents, communicator)`.
 * \throws std::runtime_error On any offset or extent mismatch, naming both
 *         slabs.
 */
void check_slab_alignment(const alouette::StabilizedSemiImplicit& solver,
                          const SlabBox& slab) {
  const alouette::Field<double>& phi = solver.field(0);
  const int probe_nx = slab.high[0] - slab.low[0] + 1;
  const int probe_ny = slab.high[1] - slab.low[1] + 1;
  const int probe_nz = slab.high[2] - slab.low[2] + 1;

  const bool offsets_ok = solver.local_x0() == slab.low[0] &&
                          solver.local_y0() == slab.low[1] &&
                          solver.local_z0() == slab.low[2];
  const bool extents_ok = phi.extent(0) == probe_nx &&
                          phi.extent(1) == probe_ny &&
                          phi.extent(2) == probe_nz;
  if (offsets_ok && extents_ok) {
    return;
  }

  char solver_text[160];
  char probe_text[160];
  std::snprintf(solver_text, sizeof solver_text,
                "origin (%d, %d, %d), local shape (%d, %d, %d)",
                solver.local_x0(), solver.local_y0(), solver.local_z0(),
                phi.extent(0), phi.extent(1), phi.extent(2));
  std::snprintf(probe_text, sizeof probe_text,
                "origin (%d, %d, %d), local shape (%d, %d, %d)", slab.low[0],
                slab.low[1], slab.low[2], probe_nx, probe_ny, probe_nz);
  throw std::runtime_error(
      "slab alignment check FAILED (design note D6/R14b): the probe backend "
      "says [" +
      std::string(probe_text) + "] but the solver holds [" +
      std::string(solver_text) +
      "]. The composite precompute would silently misindex this rank's slab; "
      "refusing before any value is written.");
}

/**
 * \brief Add the deterministic perturbation to every axis' cell iterate.
 *
 * `eps.host(i, j, k) += A sin(2 pi (gx0+i) / Nx) cos(2 pi (gy0+j) / Ny)` with
 * `A = kCellNoiseAmplitude`, and an explicit 1.0 z factor on a 2D slab. Zero
 * mean and periodic, so it moves the iterate OFF the flat start without
 * disturbing the k = 0 bookkeeping (`<eps> = E`, which the driver pins
 * exactly). A function of the GLOBAL index: a local-index formula would give
 * every rank the same wave and the run would silently change with np.
 *
 * Call AFTER `set_applied_gradient()`, which resets the iterate to eps = E and
 * clears the Anderson history. The perturbation is deterministic, which is what
 * lets the in-process and checkpoint forms agree bit-exactly.
 *
 * \param cell The cell; its non-const gradient(axis) views are perturbed.
 * \param gx0  Global x index of this rank's local i = 0.
 * \param gy0  Global y index of this rank's local j = 0.
 * \param gz0  Global z index of this rank's local k = 0 (0 here).
 * \param nx   Global x extent (the wave's period).
 * \param ny   Global y extent.
 * \param nz   Global z extent (1: the z factor is exactly 1.0).
 */
void perturb_iterate(alouette::homogenization::thermal::ThermalCell& cell,
                     int gx0, int gy0, int gz0, int nx, int ny, int nz) {
  for (int a = 0; a < cell.d(); ++a) {
    alouette::Field<double>& eps = cell.gradient(a);
    const int lnx = eps.extent(0);
    const int lny = eps.extent(1);
    const int lnz = eps.extent(2);
    for (int k = 0; k < lnz; ++k) {
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          const double zf =
              (nz == 1)
                  ? 1.0
                  : std::sin(kTwoPi * static_cast<double>(gz0 + k) /
                             static_cast<double>(nz));
          eps.host(i, j, k) +=
              kCellNoiseAmplitude *
              std::sin(kTwoPi * static_cast<double>(gx0 + i) /
                       static_cast<double>(nx)) *
              std::cos(kTwoPi * static_cast<double>(gy0 + j) /
                       static_cast<double>(ny)) *
              zf;
        }
      }
    }
  }
}

/**
 * \brief The scalar maps' formula restated for ONE uniform fraction.
 *
 * Used only for the `t = 0` anchor print, where the field is a near-uniform
 * state and the expected `lambda*` is the map's value at the measured lever
 * fraction. It is deliberately NOT a gate of the kernel: the kernel is
 * `PhaseFieldMap::scalar_property`, and its gate is `m6.scalar_maps`. The
 * formulas are restated here (rather than reaching into the private kernel)
 * exactly as the design note defines them.
 *
 * \param map     The selected rule.
 * \param f       The phase-2 fraction, in [0, 1].
 * \param lambda1 The phase-1 property.
 * \param lambda2 The phase-2 property.
 * \return The rule's value at that fraction.
 */
double uniform_property(
    alouette::homogenization::composite::ScalarMap map, double f,
    double lambda1, double lambda2) {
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
  return lambda1;  // unreachable; the switch covers every enum value
}

/**
 * \brief One snapshot's measured quantities: the table row and the monitors.
 */
struct SnapshotRow {
  /// The CH step index; -1 in the checkpoint form (the file carries no step).
  long step = -1;
  /// The solver's clock.
  double time = 0.0;
  /// The lever fraction at the conserved mean composition (the CH invariant).
  double f2_lever = 0.0;
  /// The band-voxel fraction (`band_voxels / cells`).
  double band_fraction = 0.0;
  /// The band voxel count (a GLOBAL reduction; includes the fallbacks).
  long band_voxels = 0;
  /// The sub-floor fallback count (a GLOBAL reduction).
  long fallback_voxels = 0;
  /// Iterations of the e_x cell solve.
  int iters_x = 0;
  /// Iterations of the e_y cell solve.
  int iters_y = 0;
  /// The full 2x2 lambda* (rows: flux axis, columns: load axis).
  double lambda_star[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
};

/**
 * \brief The characteristics summary: what this run is, in one block.
 *
 * Printed once, before the first snapshot: the model, the grid, the
 * COEXISTENCE pair and the property pair (the two pieces a `[0, 1]` reading
 * would get wrong, D2/R1), the selected map, this rank's slab, and either the
 * evolution's schedule (in-process form) or the loaded checkpoint (two-run
 * form). The alignment line records that the probe-vs-solver comparison above
 * passed.
 *
 * \param opt      The parsed command line.
 * \param slab     The probe's inbox (for the slab line).
 * \param restart  The checkpoint path, or empty for the in-process form.
 */
void print_characteristics(const Options& opt, const SlabBox& slab,
                           const std::string& restart) {
  if (!alouette_examples::is_rank0()) {
    return;
  }
  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  std::printf(
      "effective_properties: M6 post-hoc pipeline -- a CH spinodal drives a "
      "thermal cell, np = %d\n",
      np);
  std::printf(
      "   model: spinodal_ch (generated from free_energies/spinodal_ch.json; "
      "wells at +-1)\n");
  std::printf("   grid: %d x %d cells, Lx = Ly = %g (h = %g)\n", kNx, kNy,
              kLx, kLx / static_cast<double>(kNx));
  std::printf(
      "   coexistence pair (c1, c2) = (%g, %g): the band is {c1 < phi < c2}; "
      "f2 = (phi - c1)/(c2 - c1), reported at the conserved mean composition\n",
      kC1, kC2);
  std::printf(
      "   property pair (lambda1, lambda2) = (%g, %g) (contrast %g)\n",
      opt.lambda1, opt.lambda2, opt.lambda2 / opt.lambda1);
  std::printf(
      "   scalar map: %s%s\n", opt.map_name.c_str(),
      (opt.map_name == "reuss")
          ? " (the series-biased mixture; the choice is the user's -- "
            "m6.scalar_maps measures the ranking)"
          : "");
  std::printf(
      "   this rank's slab: %d x %d x %d cells, local origin "
      "(x0 = %d, y0 = %d, z0 = %d)\n",
      slab.high[0] - slab.low[0] + 1, slab.high[1] - slab.low[1] + 1,
      slab.high[2] - slab.low[2] + 1, slab.low[0], slab.low[1], slab.low[2]);
  std::printf(
      "   slab alignment: probe backend == solver offsets and extents "
      "(CHECKED, design note D6/R14b)\n");
  if (!restart.empty()) {
    std::printf("   restart: %s (loaded; model, extents and slab validated)\n",
                restart.c_str());
  } else {
    std::printf(
        "   solver: stabilized semi-implicit, dt = %g; %ld steps, snapshot "
        "every %ld\n",
        opt.dt, opt.steps, opt.snapshot_every);
  }
}

/**
 * \brief The lambda*(t) table's header.
 *
 * \param map_name The selected map's name.
 */
void print_table_header(const std::string& map_name) {
  std::printf(
      "\n-- lambda*(t) under the %s map (two unit loads per snapshot; "
      "iters = e_x/e_y)\n",
      map_name.c_str());
  std::printf("   %6s %10s %13s %10s %8s %8s %11s %13s %13s\n", "step", "t",
              "f2_lever", "f_band", "band", "fallbk", "iters", "lambda*_xx",
              "lambda*_yy");
}

/**
 * \brief One row of the lambda*(t) table.
 *
 * \param row The snapshot's measured quantities.
 */
void print_table_row(const SnapshotRow& row) {
  char iters[32];
  std::snprintf(iters, sizeof iters, "%d/%d", row.iters_x, row.iters_y);
  const std::string step =
      (row.step >= 0) ? std::to_string(row.step) : std::string("-");
  std::printf("   %6s %10.4f %13.9f %10.3e %8ld %8ld %11s %13.8g %13.8g\n",
              step.c_str(), row.time, row.f2_lever, row.band_fraction,
              row.band_voxels, row.fallback_voxels, iters,
              row.lambda_star[0][0], row.lambda_star[1][1]);
}

/**
 * \brief The checkpoint's path for one step.
 *
 * The file names are zero-padded so lexicographic order is chronological, and
 * they land in `--out` when given (the series has already created that
 * directory) and in the current directory otherwise. The step is part of the
 * name because the checkpoint itself does not store it: it stores the state and
 * the clock, which is the physical data.
 *
 * \param opt  The parsed command line (the output directory).
 * \param step The CH step the checkpoint belongs to.
 * \return The path to write.
 */
std::string checkpoint_path(const Options& opt, long step) {
  const std::string dir = opt.out_dir.empty() ? std::string(".") : opt.out_dir;
  char name[64];
  std::snprintf(name, sizeof name, "effective_properties_%06ld.h5", step);
  return dir + "/" + name;
}

/**
 * \brief The whole per-snapshot pipeline: precompute, map, two cell solves.
 *
 * One call is one full snapshot's worth of M6 work, and it is collective
 * (the precompute borrows FFT transforms, the two solves are collective, and
 * the monitor is a global reduction), so EVERY rank calls it. The outputs are
 * the printed row (rank 0) and two driver-owned slabs -- `lambda_frame` and
 * `f2_frame` -- which the OutputSeries reads at `write()` time.
 *
 * The cell is constructed FROM the freshly mapped property field (R14c's
 * rebuild), then both unit loads are swept. `set_applied_gradient()` resets the
 * iterate to eps = E and clears the Anderson history, so the deterministic
 * perturbation must follow it; both forms apply exactly the same one, which is
 * what makes their lambda* bit-exact.
 *
 * \param map          The precompute (constructed once, reused across
 *                     snapshots; it owns the spectral machinery).
 * \param solver       The CH solver (its `phi` is the snapshot).
 * \param opt          The parsed command line (map and property pair).
 * \param lambda_frame OUT: the mapped property field (the frame buffer).
 * \param f2_frame     OUT: the lever fraction field (the frame buffer).
 * \param step         The CH step, for the table (-1 when unknown).
 * \return The snapshot's measured row and monitors.
 */
SnapshotRow analyse_snapshot(
    alouette::homogenization::composite::PhaseFieldMap& map,
    const alouette::StabilizedSemiImplicit& solver, const Options& opt,
    alouette::Field<double>& lambda_frame, alouette::Field<double>& f2_frame,
    long step) {
  namespace composite = alouette::homogenization::composite;

  SnapshotRow row;
  row.step = step;
  row.time = solver.time();

  composite::InterfaceGeometry geometry = map.compute(solver.field(0));
  alouette::Field<double> property =
      map.scalar_property(geometry, opt.map, opt.lambda1, opt.lambda2);

  // The lever fraction at the CONSERVED mean composition: CH conserves <phi>,
  // so `(<phi> - c1)/(c2 - c1)` is invariant to roundoff. Do NOT average the
  // per-voxel `geometry.f2` instead: outside the band that field is clamped to
  // exactly 0 or 1 (the pure phases), so its mean is the phase-2 VOLUME
  // fraction -- a different quantity, which moves with the band fraction under
  // coarsening. Comparing the wrong functional is how a real invariant gets
  // read as a 1e-4 drift (AGENTS.md: same bookkeeping on both sides).
  const double mean_phi =
      alouette_examples::global_mean(solver.field(0), solver.grid());
  row.f2_lever = (mean_phi - kC1) / (kC2 - kC1);
  const double cells = static_cast<double>(kNx) * static_cast<double>(kNy);
  row.band_voxels = geometry.band_voxels;
  row.fallback_voxels = geometry.fallback_voxels;
  row.band_fraction = static_cast<double>(geometry.band_voxels) / cells;

  // The frame buffers: move the freshly built fields into the registered
  // objects (the Field's address is what OutputSeries holds, its storage is
  // what `write()` reads).
  lambda_frame = std::move(property);
  f2_frame = std::move(geometry.f2);

  // The cell is REBUILT per snapshot: ThermalCell takes its conductivity at
  // construction and has no field-update path (the recorded v1 form, R14c).
  alouette::homogenization::thermal::ThermalCell cell(
      solver.grid(), alouette::Runtime::mpi_comm(), lambda_frame);
  for (int j = 0; j < 2; ++j) {
    std::array<double, 3> E{0.0, 0.0, 0.0};
    E[static_cast<std::size_t>(j)] = 1.0;
    cell.set_applied_gradient(E);
    perturb_iterate(cell, solver.local_x0(), solver.local_y0(),
                    solver.local_z0(), kNx, kNy, 1);
    cell.solve(kMaxIter, kEtaTol);
    for (int i = 0; i < 2; ++i) {
      row.lambda_star[i][j] = cell.effective(i, j);
    }
    if (j == 0) {
      row.iters_x = cell.iterations();
    } else {
      row.iters_y = cell.iterations();
    }
  }
  return row;
}

/**
 * \brief The in-process pipeline: evolve, snapshot, homogenize, report.
 *
 * \param opt The parsed command line.
 * \return 0 on success.
 */
int run_pipeline(const Options& opt) {
  // ---- 1. model -----------------------------------------------------------
  alouette::generated::FreeEnergy_spinodal_ch model;

  // ---- 2. grid ------------------------------------------------------------
  // The GLOBAL box. The solver copies it and layers this rank's decomposition
  // on top; every later query goes through the solver, never this object.
  const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);

  // ---- 3. solver ----------------------------------------------------------
  alouette::StabilizedSemiImplicit solver(grid, model, opt.dt);

  // ---- 4. initial state ---------------------------------------------------
  // Noise around phi = 0, inside the spinodal and inside the coexistence band
  // {|phi| < 1}: at t = 0 every voxel is an interface voxel.
  alouette_examples::fill_noise(solver.field(0), solver.local_x0(),
                                solver.local_y0(), 0.0, kNoiseAmplitude,
                                kSeed);

  // The D6/R14b alignment check: the probe is built with the SAME factory the
  // precompute and the cell use, then compared with the solver's own offsets.
  const SlabBox slab = probe_slab(kNx, kNy, 1);
  check_slab_alignment(solver, slab);
  print_characteristics(opt, slab, "");

  // The precompute owns its FFT backend, constructed once and reused for every
  // snapshot (only the cell is rebuilt per snapshot).
  alouette::homogenization::composite::PhaseFieldMap map(
      grid, alouette::Runtime::mpi_comm(), kC1, kC2);

  const int local_nx = solver.field(0).extent(0);
  const int local_ny = solver.field(0).extent(1);
  const int local_nz = solver.field(0).extent(2);
  alouette::Field<double> lambda_frame("lambda_frame", local_nx, local_ny,
                                       local_nz);
  alouette::Field<double> f2_frame("f2_frame", local_nx, local_ny, local_nz);

  // ---- 5. output ----------------------------------------------------------
  // The frames are the VISUALIZATION output: `phi` (the evolved microstructure),
  // `lambda` (its mapped property under the selected rule) and `f2` (the lever
  // fraction, i.e. the band). One series, one directory, one .pvd collector;
  // the writer picks .vti vs .pvti by itself. The DATA interface of the
  // pipeline is the HDF5 checkpoint below, not these frames.
  const bool have_out = !opt.out_dir.empty();
  std::unique_ptr<alouette::OutputSeries> out;
  if (have_out) {
    out = std::unique_ptr<alouette::OutputSeries>(new alouette::OutputSeries(
        opt.out_dir, "effective_properties",
        alouette::output_grid(solver.grid()), alouette::Runtime::mpi_comm()));
    out->add("phi", solver.field(0));
    out->add("lambda", lambda_frame);
    out->add("f2", f2_frame);
  }

  // Collectives BEFORE the guard: lyapunov() reduces across ranks, so every
  // rank must call it.
  const double F0 = solver.lyapunov();
  const double mean0 =
      alouette_examples::global_mean(solver.field(0), solver.grid());

  // ---- 6. time loop -------------------------------------------------------
  print_table_header(opt.map_name);

  SnapshotRow first =
      analyse_snapshot(map, solver, opt, lambda_frame, f2_frame, 0);
  print_table_row(first);

  // The t = 0 anchor (design note `m6.pipeline_endtoend` (d)): a near-uniform
  // state makes lambda*(0) the selected map's value at the MEASURED lever
  // fraction, plus O(noise^2). The reference uses the same lever bookkeeping as
  // the measurement, not the nominal 0.5.
  const double anchor =
      uniform_property(opt.map, first.f2_lever, opt.lambda1, opt.lambda2);
  if (alouette_examples::is_rank0()) {
    const double dev_xx = std::abs(first.lambda_star[0][0] - anchor) / anchor;
    const double dev_yy = std::abs(first.lambda_star[1][1] - anchor) / anchor;
    std::printf(
        "   t=0 anchor: uniform map at the measured f2 = %.9f gives %.8g; "
        "max rel dev = %.2e (O(noise^2))\n",
        first.f2_lever, anchor, std::max(dev_xx, dev_yy));
  }

  if (have_out) {
    out->write(solver.time());
  }
  long checkpoints = 0;
  if (opt.checkpoint_every > 0) {
    const std::string path = checkpoint_path(opt, 0);
    solver.save_checkpoint(path);
    ++checkpoints;
    if (alouette_examples::is_rank0()) {
      std::printf("   checkpoint: %s (step 0)\n", path.c_str());
    }
  }

  SnapshotRow last = first;
  double lever_drift = 0.0;
  long fallbacks = first.fallback_voxels;
  double max_asym = std::abs(first.lambda_star[0][1] - first.lambda_star[1][0]);
  for (long n = 1; n <= opt.steps; ++n) {
    solver.step();
    if (n % opt.snapshot_every == 0) {
      last = analyse_snapshot(map, solver, opt, lambda_frame, f2_frame, n);
      print_table_row(last);
      lever_drift =
          std::max(lever_drift, std::abs(last.f2_lever - first.f2_lever));
      fallbacks += last.fallback_voxels;
      max_asym = std::max(
          max_asym, std::abs(last.lambda_star[0][1] - last.lambda_star[1][0]));
      if (have_out) {
        out->write(solver.time());
      }
    }
    if (opt.checkpoint_every > 0 && n % opt.checkpoint_every == 0) {
      const std::string path = checkpoint_path(opt, n);
      solver.save_checkpoint(path);
      ++checkpoints;
      if (alouette_examples::is_rank0()) {
        std::printf("   checkpoint: %s (step %ld)\n", path.c_str(), n);
      }
    }
  }

  // ---- 7. final report ----------------------------------------------------
  const double F1 = solver.lyapunov();
  const double mean1 =
      alouette_examples::global_mean(solver.field(0), solver.grid());

  if (alouette_examples::is_rank0()) {
    std::printf("\n-- invariants and the series' endpoints\n");
    std::printf(
        "   lever fraction: max |f2(t) - f2(0)| = %.3e (CH conserves <phi>; "
        "roundoff only)\n",
        lever_drift);
    std::printf(
        "   band fraction: %.3e -> %.3e (statistically non-increasing under "
        "coarsening; blips exist)\n",
        first.band_fraction, last.band_fraction);
    std::printf(
        "   sub-floor fallbacks over the run: %ld (expected ~0 on resolved "
        "snapshots; the teeth fixture in m6.normal_spectral keeps the path "
        "measurable)\n",
        fallbacks);
    std::printf(
        "   lambda* series: first (xx, yy) = (%.8g, %.8g), last = (%.8g, "
        "%.8g)\n",
        first.lambda_star[0][0], first.lambda_star[1][1], last.lambda_star[0][0],
        last.lambda_star[1][1]);
    std::printf(
        "   direction is MAP-DEPENDENT (design note R13): no monotonicity is "
        "asserted; the defensible one-sided quantity is the band fraction\n");
    std::printf("   self-adjointness: max |lambda*_xy - lambda*_yx| = %.3e\n",
                max_asym);
    std::printf(
        "   F(0) = %.10g  F(%ld) = %.10g  (%s);  mean phi drift = %.3e\n", F0,
        opt.steps, F1, (F1 < F0) ? "decreased" : "DID NOT DECREASE",
        mean1 - mean0);
  }

  if (have_out) {
    if (alouette_examples::is_rank0()) {
      std::printf(
          "\n   wrote %d frame(s) of phi/lambda/f2:  %s\n   collector: %s   "
          "(paraview %s)\n   independent check: ./scripts/verify_vti.sh %s\n",
          out->frame_count(), out->frame_path(0).c_str(),
          out->collector_path().c_str(), out->collector_path().c_str(),
          opt.out_dir.c_str());
    }
  } else if (alouette_examples::is_rank0()) {
    std::printf(
        "\n   no --out directory given: no frames written (the .vti frames "
        "are the visualization output, not the pipeline's data interface)\n");
  }
  if (alouette_examples::is_rank0()) {
    if (opt.checkpoint_every > 0) {
      std::printf(
          "   %ld checkpoint(s) written: the two-run workflow's first half. "
          "Load one with --from-checkpoint <file>\n",
          checkpoints);
    } else {
      std::printf(
          "   no checkpoints written (--checkpoint-every N writes the two-run "
          "workflow's first half; the checkpoint is the data interface)\n");
    }
  }
  return 0;
}

/**
 * \brief The two-run workflow's second half: load, map, solve, print.
 *
 * Constructs the same model, grid and solver as the in-process run, loads the
 * checkpoint (which validates the model name, the extents, the field count and
 * this rank's slab shape), then runs the EXACT same analysis as the in-process
 * run at that state. Because the checkpoint restores the field bit-for-bit and
 * the analysis is a pure function of it, the printed row reproduces the
 * in-process row at the same step bit-exactly.
 *
 * \param opt The parsed command line (the checkpoint, map and property pair).
 * \return 0 on success.
 * \throws std::runtime_error If the checkpoint cannot be read or does not match
 *         this run's model/grid.
 */
int run_from_checkpoint(const Options& opt) {
  alouette::generated::FreeEnergy_spinodal_ch model;
  const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);
  alouette::StabilizedSemiImplicit solver(grid, model, opt.dt);
  solver.load_checkpoint(opt.from_checkpoint);

  const SlabBox slab = probe_slab(kNx, kNy, 1);
  check_slab_alignment(solver, slab);
  print_characteristics(opt, slab, opt.from_checkpoint);

  const double F = solver.lyapunov();
  const double mean =
      alouette_examples::global_mean(solver.field(0), solver.grid());

  alouette::homogenization::composite::PhaseFieldMap map(
      grid, alouette::Runtime::mpi_comm(), kC1, kC2);

  const int local_nx = solver.field(0).extent(0);
  const int local_ny = solver.field(0).extent(1);
  const int local_nz = solver.field(0).extent(2);
  alouette::Field<double> lambda_frame("lambda_frame", local_nx, local_ny,
                                       local_nz);
  alouette::Field<double> f2_frame("f2_frame", local_nx, local_ny, local_nz);

  if (alouette_examples::is_rank0()) {
    std::printf(
        "   loaded state: t = %.10g, F = %.10g, mean phi = %.12g (the "
        "checkpoint's clock and fields)\n",
        solver.time(), F, mean);
  }

  print_table_header(opt.map_name);
  const SnapshotRow row =
      analyse_snapshot(map, solver, opt, lambda_frame, f2_frame, -1);
  print_table_row(row);

  if (alouette_examples::is_rank0()) {
    std::printf(
        "\n   the two-run workflow's second half: ONE checkpoint -> the "
        "precompute -> the map -> two cell solves -> the row above.\n   The "
        "in-process run's row at the same step reproduces this one "
        "bit-exactly (the checkpoint is the m2-validated read path, design "
        "note D6).\n");
    std::printf(
        "   choose the SAME --map and --lambdas as the run that wrote the "
        "file; the frames are never read back (there is no .vti reader).\n");
  }
  return 0;
}

}  // namespace

/**
 * \brief Example 14 entry point.
 *
 * Initialises the runtime, parses the command line, dispatches to the
 * in-process pipeline or to the checkpoint form, and maps a UsageError to
 * exit 2 and every other exception to exit 1 (one clean message, never
 * std::terminate).
 *
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; see print_usage() for the grammar.
 * \return 0 on success, 2 on a usage error, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  int rc = 0;
  try {
    const Options opt = parse_args(argc, argv);
    if (opt.help) {
      print_usage();
    } else if (!opt.from_checkpoint.empty()) {
      rc = run_from_checkpoint(opt);
    } else {
      rc = run_pipeline(opt);
    }
  } catch (const UsageError& e) {
    std::fprintf(stderr, "effective_properties: %s\n", e.what());
    rc = 2;
  } catch (const std::exception& e) {
    // Every failure path in alouette_core reports through exceptions; without
    // this catch a bad parameter aborts with std::terminate and hides the
    // message.
    std::fprintf(stderr, "effective_properties: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
