// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_monotone_schedule.cxx
 * \brief S3/T0 check: the coupled schedule's micro-energy monotonicity, measured
 *        on a DIRECT StabilizedSemiImplicit and archived byte for byte
 *        (ALOUETTE-MONO-1). The archive originally served as the reference the
 *        SLOTH-side evolving manager reproduced through the retired C ABI v2
 *        (retired 2026-12-24, commit 4e2cff1); the test now stands on its own
 *        as the byte-stable c2c pin and the per-advance monotonicity gate.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_registry.h"

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "gold.h"

#if defined(__GLIBC__)
#include <gnu/libc-version.h>
#endif

namespace {

/// The steady clock the timings use (monotonic; never the wall clock).
using Clock = std::chrono::steady_clock;

/**
 * \brief The seconds between two clock readings.
 * \param start The earlier reading.
 * \param stop  The later reading.
 * \return The elapsed seconds.
 */
double secondsBetween(const Clock::time_point& start, const Clock::time_point& stop) {
  return std::chrono::duration<double>(stop - start).count();
}

// ---------------------------------------------------------------------------
// The frozen fixture's parameters (tests/Alouette/2D/test4/fixture_freeze.json)
// ---------------------------------------------------------------------------

/// The cell's side, in voxels (the frozen fixture's grid).
constexpr int kGrid = 64;
/// The cell's physical length (diagram units: `spinodal_ch` is nondimensional).
constexpr double kCellLength = 12.0;
/// The seeded band's inner radius, in cycles across the cell.
constexpr double kBandMin = 3.0;
/// The band's width in cycles across the cell (the outer radius is 5).
constexpr double kBandSpan = 2.0;
/// The composition threshold, in units of the field's own standard deviation
/// (fitted by the freeze so the seed-set mean is 0.70).
constexpr double kThresholdSigma = -1.3970928192138672;
/// The equilibrium interface width of `spinodal_ch` (`sqrt(2 kappa)`), in cell
/// length units.
constexpr double kInterfaceWidth = 0.5;
/// The seeded mode count (the S2 generator's `kInitialModes`).
constexpr int kModes = 128;
/// The micro rate: `clock_scale` of the frozen fixture (1/128, dyadic).
constexpr double kClockScale = 0.0078125;
/// The substeps per advance.
constexpr int kNSub = 4;
/// The macro step (s).
constexpr double kMacroDt = 1.0;
/// The window, in macro steps.
constexpr int kSteps = 20;
/// The archived points: the frozen fixture's seed subset.
constexpr long long kSeeds[4] = {0, 1, 2, 3};
/// The number of archived points.
constexpr int kPoints = 4;
/// The frozen fixture's conductivity pair (recorded for provenance; the
/// phase-field model does not consume it, the map in the macro manager does).
constexpr double kLambda1 = 2.0;
/// The second phase's conductivity.
constexpr double kLambda2 = 40.0;

/// The FNV-1a (64 bit) of the four initial states, each in x-fastest order.
///
/// The cross-implementation pin (historical): the SLOTH side generated the same
/// states from the same parameters through the retired C ABI v2, and the archive
/// comparison below proved the bytes. The pinned hash remains as the IC identity
/// record of the ALOUETTE-MONO-1 archive.
constexpr std::uint64_t kExpectedIcFnv1a = 0xde6827f8c9cb2e93ull;
/// The FNV-1a (64 bit) of the whole ALouette-MONO-1 archive.
constexpr std::uint64_t kExpectedArchiveFnv1a = 0x4170ce4ef95557a7ull;

/// Failures so far; the exit code.
int g_failures = 0;

/**
 * \brief The 64-bit FNV-1a of a byte range.
 * \param data The bytes.
 * \param size The byte count.
 * \return The hash.
 */
std::uint64_t fnv1a64(const void* data, std::size_t size) {
  const unsigned char* bytes = static_cast<const unsigned char*>(data);
  std::uint64_t hash = 0xcbf29ce484222325ull;
  for (std::size_t n = 0; n < size; ++n) {
    hash ^= static_cast<std::uint64_t>(bytes[n]);
    hash *= 0x100000001b3ull;
  }
  return hash;
}

/**
 * \brief Format a hash as the 0x-prefixed hex the artifacts carry.
 * \param hash The hash.
 * \return The text.
 */
std::string hashText(std::uint64_t hash) {
  char buffer[24] = {0};
  std::snprintf(buffer, sizeof(buffer), "0x%016llx",
                static_cast<unsigned long long>(hash));
  return std::string(buffer);
}

// ---------------------------------------------------------------------------
// The off-critical initial state: the SLOTH-side generator, transcribed
// (historical provenance; the C ABI v2 coupling was retired on 2026-12-24)
// ---------------------------------------------------------------------------

/**
 * \brief Print and check a hash against its pinned reference (a GOLD line).
 * \param name     The label.
 * \param computed The hash the run produced.
 * \param expected The pinned hash.
 * \return True when they are equal.
 */
bool checkHash(const char* name, std::uint64_t computed, std::uint64_t expected) {
  const bool ok = computed == expected;
  std::printf("  GOLD %-32s computed=%s reference=%s %s\n", name,
              hashText(computed).c_str(), hashText(expected).c_str(),
              ok ? "ok" : "MISMATCH");
  return ok;
}

/**
 * \brief Whether the byte-exact reference hashes are enforced.
 *
 * The ALOUETTE-MONO-1 bytes depend on the floating-point code generation as
 * well as on the physics: GCC contracts multiply-adds into FMA under the
 * Kokkos target flags (`-march=skylake-avx512` on this build), and the host
 * libm supplies the transcendental functions. The pinned hashes were recorded
 * on a different toolchain, so they are a SAME-TOOLCHAIN contract, not a
 * portable regression pin. The portable checks (regenerability, monotonicity,
 * second-pass byte identity) always run; the byte comparison is enforced only
 * when this opt-in is set on the reference environment.
 *
 * \return True when `ALOUETTE_MONOTONE_STRICT=1`.
 */
bool strictReferenceHashes() {
  const char* value = std::getenv("ALOUETTE_MONOTONE_STRICT");
  return value != nullptr && std::string(value) == "1";
}

/**
 * \brief Describe the floating-point environment, for the diagnostic line.
 * \return Compiler, FMA availability and (on glibc) the libm version.
 */
std::string environmentText() {
  std::string text = "compiler " + std::string(__VERSION__);
#if defined(__FMA__)
  text += ", FMA contraction available";
#else
  text += ", no FMA";
#endif
#if defined(__GLIBC__)
  text += ", glibc " + std::string(gnu_get_libc_version());
#endif
  return text;
}

/**
 * \brief Enforce a reference hash in strict mode, otherwise record it.
 * \param name     The GOLD label.
 * \param computed The hash this run produced.
 * \param expected The reference-environment hash.
 * \param strict   Whether the byte contract is enforced.
 */
void checkOrRecordHash(const char* name, std::uint64_t computed,
                          std::uint64_t expected, bool strict) {
  if (strict) {
    g_failures += checkHash(name, computed, expected) ? 0 : 1;
    return;
  }
  std::printf("  RECORDED %-30s computed=%s reference=%s "
              "(reference toolchain only; set ALOUETTE_MONOTONE_STRICT=1)\n",
              name, hashText(computed).c_str(), hashText(expected).c_str());
}

/**
 * \brief The standard 64-bit mixer (splitmix64): the generator's own.
 *
 * A transcription of `sloth_alouette::evolving_splitmix64`, the S2 generator's
 * stream function (historical provenance: the same identity gave the same cell
 * on both sides of the retired C ABI v2 coupling, so the construction was
 * copied, not re-derived).
 *
 * \param value The input bits.
 * \return The mixed bits.
 */
std::uint64_t splitmix64(std::uint64_t value) {
  value += 0x9E3779B97F4A7C15ull;
  std::uint64_t mixed = value;
  mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ull;
  mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBull;
  return mixed ^ (mixed >> 31);
}

/**
 * \brief One seeded uniform value in [0, 1) from a stream's bits.
 * \param bits The mixed bits.
 * \return The value (53 bits: the mantissa width).
 */
double unitInterval(std::uint64_t bits) {
  return static_cast<double>(bits >> 11) * (1.0 / 9007199254740992.0);
}

/**
 * \brief One material point's initial state and what it measures.
 */
struct InitialState {
  /// The phase field, `kGrid * kGrid` values in x-fastest order.
  std::vector<double> phi;
  /// The mean composition (the conserved quantity).
  double mean = 0.0;
  /// The measured fraction of the second phase under the lever rule.
  double fraction_second = 0.0;
  /// The band's rms physical wavenumber (the interface width's scale).
  double rms_wavenumber = 0.0;
};

/**
 * \brief Build one material point's off-critical state, exactly as the
 *        SLOTH-side manager did (historical provenance; the coupling was
 *        retired on 2026-12-24).
 *
 * The construction (transcribed from `sloth_alouette::buildOffcriticalState`,
 * `tests/Alouette/EvolvingMicroManager.hpp`, itself the S2 generator
 * transplanted):
 *
 * \verbatim
 *   s(x, y)   = sum_{m=1..128} sin( 2 pi (kx_m x / lx + ky_m y / ly) + phase_m )
 *   (kx, ky)_m = round( r_m cos t_m ), round( r_m sin t_m )     [integer cycles]
 *   t_m, r_m, phase_m ~ three seeded streams from
 *                       splitmix64( id * 1000003 + 3m + s ),
 *                       r_m in [3, 5] cycles per cell
 *   deviate   = s / sqrt(128/2)                                 [unit variance]
 *   phi       = tanh( (deviate - theta) / (k_rms * xi) )
 *   theta     = -1.3970928192138672                              [mean 0.70]
 * \endverbatim
 *
 * The expression shapes are the source's, token for token: the arithmetic order
 * is part of the cross-repository contract, so a "cleaner" rearrangement here
 * would be a different initial condition.
 *
 * @param identity The material point's persistent identity (the seed).
 * @return The state and its measured composition.
 */
InitialState buildOffcriticalState(long long identity) {
  const double pi = 3.14159265358979323846;
  std::vector<int> wave_x(static_cast<std::size_t>(kModes), 0);
  std::vector<int> wave_y(static_cast<std::size_t>(kModes), 0);
  std::vector<double> phase(static_cast<std::size_t>(kModes), 0.0);
  double wavenumber_square_sum = 0.0;
  for (int m = 0; m < kModes; ++m) {
    const std::uint64_t stream =
        static_cast<std::uint64_t>(identity) * 1000003u + static_cast<std::uint64_t>(m) * 3u;
    const double angle = 2.0 * pi * unitInterval(splitmix64(stream));
    const double radius = kBandMin + kBandSpan * unitInterval(splitmix64(stream + 1u));
    const double radians = 2.0 * pi * unitInterval(splitmix64(stream + 2u));
    const int kx = static_cast<int>(std::llround(radius * std::cos(angle)));
    const int ky = static_cast<int>(std::llround(radius * std::sin(angle)));
    wave_x[static_cast<std::size_t>(m)] = kx;
    wave_y[static_cast<std::size_t>(m)] = ky;
    phase[static_cast<std::size_t>(m)] = radians;
    const double kx_physical = 2.0 * pi * static_cast<double>(kx) / kCellLength;
    const double ky_physical = 2.0 * pi * static_cast<double>(ky) / kCellLength;
    wavenumber_square_sum += kx_physical * kx_physical + ky_physical * ky_physical;
  }
  const double rms_wavenumber =
      std::sqrt(wavenumber_square_sum / static_cast<double>(kModes));
  const double deviate_scale = rms_wavenumber * kInterfaceWidth;
  InitialState state;
  state.phi.assign(static_cast<std::size_t>(kGrid) * static_cast<std::size_t>(kGrid), 0.0);
  state.rms_wavenumber = rms_wavenumber;
  const double sigma = std::sqrt(0.5 * static_cast<double>(kModes));
  double sum = 0.0;
  double second_phase_cells = 0.0;
  std::size_t index = 0;
  for (int j = 0; j < kGrid; ++j) {
    const double y = (static_cast<double>(j) + 0.5) * kCellLength / static_cast<double>(kGrid);
    for (int i = 0; i < kGrid; ++i, ++index) {
      const double x = (static_cast<double>(i) + 0.5) * kCellLength / static_cast<double>(kGrid);
      double raw = 0.0;
      for (int m = 0; m < kModes; ++m) {
        const double argument =
            2.0 * pi * (static_cast<double>(wave_x[static_cast<std::size_t>(m)]) * x / kCellLength +
                        static_cast<double>(wave_y[static_cast<std::size_t>(m)]) * y / kCellLength) +
            phase[static_cast<std::size_t>(m)];
        raw += std::sin(argument);
      }
      const double deviate = raw / sigma;
      const double value = std::tanh((deviate - kThresholdSigma) / deviate_scale);
      state.phi[index] = value;
      sum += value;
      // The lever rule over the declared coexistence pair {-1, +1}.
      if ((value - (-1.0)) / (1.0 - (-1.0)) > 0.5) {
        second_phase_cells += 1.0;
      }
    }
  }
  const double count = static_cast<double>(state.phi.size());
  state.mean = sum / count;
  state.fraction_second = second_phase_cells / count;
  return state;
}

// ---------------------------------------------------------------------------
// The coupled schedule, driven directly
// ---------------------------------------------------------------------------

/**
 * \brief One trajectory: the per-step fields, the Lyapunov and the micro clock.
 */
struct Trajectory {
  /// `kSteps * kPoints * kGrid * kGrid` doubles: step-major, point-major,
  /// x fastest (the archive's payload order).
  std::vector<double> fields;
  /// The Lyapunov AFTER each advance, `kSteps` values.
  std::vector<double> lyapunov_after;
  /// The Lyapunov BEFORE each advance, `kSteps` values.
  std::vector<double> lyapunov_before;
  /// The solver's own clock after each advance, `kSteps` values.
  std::vector<double> micro_time;
};

/**
 * \brief Drive the four archived points through the coupled schedule.
 *
 * One solver PER POINT, mirroring the one handle per material point the
 * retired C ABI v2 exposed. Each point's schedule is the coupled `advance`:
 * `setDt(clock_scale * dt)`, `setSubsteps(n_sub)`, `step()`. The Lyapunov is
 * sampled before and after each advance (the per-advance monotonicity the
 * record claims).
 *
 * @param states The four initial states.
 * @return The trajectory.
 * @throws std::exception If the model or a solver refuses (a test failure
 *         reported by the caller's exit code, not swallowed here).
 */
Trajectory runSchedule(const std::vector<InitialState>& states) {
  Trajectory trajectory;
  const std::size_t cells =
      static_cast<std::size_t>(kGrid) * static_cast<std::size_t>(kGrid);
  trajectory.fields.assign(
      static_cast<std::size_t>(kSteps) * static_cast<std::size_t>(kPoints) * cells, 0.0);
  trajectory.lyapunov_after.assign(static_cast<std::size_t>(kSteps), 0.0);
  trajectory.lyapunov_before.assign(static_cast<std::size_t>(kSteps), 0.0);
  trajectory.micro_time.assign(static_cast<std::size_t>(kSteps), 0.0);

  std::unique_ptr<alouette::Model> model = alouette::generated::makeModel("spinodal_ch");
  if (!model) {
    throw std::runtime_error("the registry does not resolve 'spinodal_ch'");
  }
  model->setMpiComm(reinterpret_cast<void*>(MPI_COMM_SELF));

  std::vector<std::unique_ptr<alouette::StabilizedSemiImplicit>> solvers;
  solvers.reserve(states.size());
  for (const InitialState& state : states) {
    const alouette::SpectralGrid grid(kGrid, kGrid, kCellLength, kCellLength);
    // The coupled construction: the same grid, the model, the initial dt and
    // MPI_COMM_SELF (the serial per-point communicator).
    // Pinned to c2c on purpose: the archived trajectory (ALOUETTE-MONO-1) is
    // a c2c bit-exact contract (historically shared with the SLOTH-side
    // t.monotone_micro check through the retired C ABI v2), so this test must
    // NOT follow the r2c default flip.
    solvers.push_back(std::make_unique<alouette::StabilizedSemiImplicit>(
        grid, *model, 1.0, reinterpret_cast<void*>(MPI_COMM_SELF),
        alouette::FftKind::C2C));
    alouette::Field<double>& phi = solvers.back()->field(0);
    for (int j = 0; j < kGrid; ++j) {
      for (int i = 0; i < kGrid; ++i) {
        phi.host(i, j, 0) = state.phi[static_cast<std::size_t>(j) * kGrid +
                                      static_cast<std::size_t>(i)];
      }
    }
    solvers.back()->setTime(0.0);
  }

  for (int s = 0; s < kSteps; ++s) {
    double before = 0.0;
    double after = 0.0;
    for (std::size_t e = 0; e < solvers.size(); ++e) {
      alouette::StabilizedSemiImplicit& solver = *solvers[e];
      const double energy_before = solver.lyapunov();
      // The coupled advance, in the coupled order.
      solver.setDt(kClockScale * kMacroDt);
      solver.setSubsteps(kNSub);
      solver.step();
      const double energy_after = solver.lyapunov();
      if (e == 0) {
        before = energy_before;
        after = energy_after;
        trajectory.micro_time[static_cast<std::size_t>(s)] = solver.time();
      }
      // The field after the advance, x fastest (the archive's export order).
      const alouette::Field<double>& phi = solver.field(0);
      const std::size_t base =
          (static_cast<std::size_t>(s) * static_cast<std::size_t>(kPoints) + e) * cells;
      for (int j = 0; j < kGrid; ++j) {
        for (int i = 0; i < kGrid; ++i) {
          trajectory.fields[base + static_cast<std::size_t>(j) * kGrid +
                            static_cast<std::size_t>(i)] = phi.host(i, j, 0);
        }
      }
    }
    trajectory.lyapunov_before[static_cast<std::size_t>(s)] = before;
    trajectory.lyapunov_after[static_cast<std::size_t>(s)] = after;
  }
  return trajectory;
}

// ---------------------------------------------------------------------------
// The archive
// ---------------------------------------------------------------------------

/**
 * \brief The archive's header: the ALOUETTE-MONO-1 layout (historically parsed
 *        by the SLOTH-side verifier through the retired C ABI v2).
 *
 * \verbatim
 *   offset 0   char   magic[16] = "ALOUETTE-MONO-1\0"
 *   offset 16  u32    version = 1
 *   offset 20  u32    steps
 *   offset 24  u32    points
 *   offset 28  u32    nx   (== ny, the cell is square)
 *   offset 32  u32    n_sub
 *   offset 36  u32    reserved = 0
 *   offset 40  f64    clock_scale
 *   offset 48  f64    macro_dt
 *   offset 56  f64    delta_tau
 *   offset 64  f64    cell_length
 *   offset 72  f64    mean_target
 *   offset 80  f64    threshold_sigma
 *   offset 88  f64    band_cell_min
 *   offset 96  f64    band_cell_max
 *   offset 104 f64    interface_width
 *   offset 112 u64    seed[points]
 *   then per step, in step order:
 *     u32 step_index, u32 reserved, f64 micro_time, f64 lyapunov,
 *     f64 u0[points][nx*ny]   (point-major, x fastest)
 * \endverbatim
 *
 * The struct has no padding (16 bytes of magic plus six 4-byte members reach
 * offset 40, where the doubles start), so it is written and read as raw bytes.
 */
struct ArchiveHeader {
  /// The magic, with its terminator.
  char magic[16];
  /// The format version.
  std::uint32_t version;
  /// The number of macro steps.
  std::uint32_t steps;
  /// The number of material points.
  std::uint32_t points;
  /// The cell's side, in voxels.
  std::uint32_t nx;
  /// The substeps per advance.
  std::uint32_t n_sub;
  /// Reserved (zero).
  std::uint32_t reserved;
  /// The micro rate.
  double clock_scale;
  /// The macro step.
  double macro_dt;
  /// `clock_scale * macro_dt`.
  double delta_tau;
  /// The cell's physical length.
  double cell_length;
  /// The target mean composition.
  double mean_target;
  /// The fitted composition threshold.
  double threshold_sigma;
  /// The band's per-cell inner radius.
  double band_cell_min;
  /// The band's per-cell outer radius.
  double band_cell_max;
  /// The interface width.
  double interface_width;
};

/**
 * \brief Serialise the trajectory to the ALOUETTE-MONO-1 archive.
 * \param path       The file to write.
 * \param trajectory The trajectory.
 * \param bytes_out  Output: the file's size in bytes.
 * \return The file's FNV-1a, for the pinned check.
 * @throws std::runtime_error When the file cannot be written.
 */
std::uint64_t writeArchive(const std::string& path, const Trajectory& trajectory,
                            std::size_t& bytes_out) {
  ArchiveHeader header{};
  std::memcpy(header.magic, "ALOUETTE-MONO-1", 16);
  header.version = 1;
  header.steps = static_cast<std::uint32_t>(kSteps);
  header.points = static_cast<std::uint32_t>(kPoints);
  header.nx = static_cast<std::uint32_t>(kGrid);
  header.n_sub = static_cast<std::uint32_t>(kNSub);
  header.reserved = 0;
  header.clock_scale = kClockScale;
  header.macro_dt = kMacroDt;
  header.delta_tau = kClockScale * kMacroDt;
  header.cell_length = kCellLength;
  header.mean_target = 0.70;
  header.threshold_sigma = kThresholdSigma;
  header.band_cell_min = kBandMin;
  header.band_cell_max = kBandMin + kBandSpan;
  header.interface_width = kInterfaceWidth;

  std::vector<unsigned char> bytes;
  bytes.reserve(sizeof(header) + sizeof(std::uint64_t) * kPoints +
                (sizeof(std::uint32_t) * 2 + sizeof(double) * 2 +
                 sizeof(double) * static_cast<std::size_t>(kPoints) *
                     static_cast<std::size_t>(kGrid) * static_cast<std::size_t>(kGrid)) *
                    kSteps);
  const unsigned char* header_bytes = reinterpret_cast<const unsigned char*>(&header);
  bytes.insert(bytes.end(), header_bytes, header_bytes + sizeof(header));
  for (int e = 0; e < kPoints; ++e) {
    const std::uint64_t seed = static_cast<std::uint64_t>(kSeeds[e]);
    const unsigned char* seed_bytes = reinterpret_cast<const unsigned char*>(&seed);
    bytes.insert(bytes.end(), seed_bytes, seed_bytes + sizeof(seed));
  }
  const std::size_t cells =
      static_cast<std::size_t>(kGrid) * static_cast<std::size_t>(kGrid);
  for (int s = 0; s < kSteps; ++s) {
    const std::uint32_t step_index = static_cast<std::uint32_t>(s);
    const std::uint32_t reserved = 0;
    const double micro_time = trajectory.micro_time[static_cast<std::size_t>(s)];
    const double lyapunov = trajectory.lyapunov_after[static_cast<std::size_t>(s)];
    for (const auto& scalar : {step_index, reserved}) {
      const unsigned char* scalar_bytes = reinterpret_cast<const unsigned char*>(&scalar);
      bytes.insert(bytes.end(), scalar_bytes, scalar_bytes + sizeof(scalar));
    }
    for (const double scalar : {micro_time, lyapunov}) {
      const unsigned char* scalar_bytes = reinterpret_cast<const unsigned char*>(&scalar);
      bytes.insert(bytes.end(), scalar_bytes, scalar_bytes + sizeof(scalar));
    }
    const std::size_t base =
        static_cast<std::size_t>(s) * static_cast<std::size_t>(kPoints) * cells;
    const unsigned char* field_bytes =
        reinterpret_cast<const unsigned char*>(trajectory.fields.data() + base);
    bytes.insert(bytes.end(), field_bytes,
                 field_bytes + sizeof(double) * static_cast<std::size_t>(kPoints) * cells);
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("cannot open the archive '" + path + "' for writing");
  }
  bytes_out = bytes.size();
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  out.flush();
  if (!out) {
    throw std::runtime_error("writing the archive '" + path + "' failed");
  }
  return fnv1a64(bytes.data(), bytes.size());
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init; `argv[1]` optionally names
 *             the archive to write.
 * \param argv The process arguments.
 * \return 0 when every check passed, non-zero otherwise.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string archive_path = (argc > 1) ? argv[1] : "monotone_trajectory.bin";

  // 1. The initial states, and their regenerability. The generator is called
  //    twice per point and the two byte ranges must be identical: a generator
  //    that depended on anything but its identity would break the archive's
  //    reproducibility, which is the whole point of a frozen reference.
  std::vector<InitialState> states(static_cast<std::size_t>(kPoints));
  std::vector<InitialState> regenerated(static_cast<std::size_t>(kPoints));
  for (int e = 0; e < kPoints; ++e) {
    states[static_cast<std::size_t>(e)] =
        buildOffcriticalState(kSeeds[e]);
    regenerated[static_cast<std::size_t>(e)] =
        buildOffcriticalState(kSeeds[e]);
  }
  for (int e = 0; e < kPoints; ++e) {
    const InitialState& first = states[static_cast<std::size_t>(e)];
    const InitialState& second = regenerated[static_cast<std::size_t>(e)];
    if (first.phi.size() != second.phi.size() ||
        std::memcmp(first.phi.data(), second.phi.data(),
                    first.phi.size() * sizeof(double)) != 0) {
      ++g_failures;
      std::fprintf(stderr, "FAIL: the initial state of seed %lld is not reproducible\n",
                   kSeeds[e]);
    }
    if (first.mean != second.mean || first.fraction_second != second.fraction_second) {
      ++g_failures;
      std::fprintf(stderr, "FAIL: seed %lld's measured composition is not reproducible\n",
                   kSeeds[e]);
    }
  }
  std::uint64_t ic_hash = 0xcbf29ce484222325ull;
  {
    // The FNV-1a over the four states in point order, x fastest: the identity
    // the SLOTH-side generator's own bytes had to share (historical cross-check
    // through the retired C ABI v2).
    std::vector<double> concatenated;
    concatenated.reserve(states.size() * states.front().phi.size());
    for (const InitialState& state : states) {
      concatenated.insert(concatenated.end(), state.phi.begin(), state.phi.end());
    }
    ic_hash = fnv1a64(concatenated.data(), concatenated.size() * sizeof(double));
  }
  double mean_ensemble = 0.0;
  double fraction_ensemble = 0.0;
  for (const InitialState& state : states) {
    mean_ensemble += state.mean / static_cast<double>(kPoints);
    fraction_ensemble += state.fraction_second / static_cast<double>(kPoints);
  }
  std::printf("IC: %d points, %d^2 cell on %.1f, band [%g, %g] cycles, threshold %.17g,\n",
              kPoints, kGrid, kCellLength, kBandMin, kBandMin + kBandSpan, kThresholdSigma);
  std::printf("IC: mean %.17g, second-phase fraction %.17g, FNV %s (map contrast %g/%g)\n",
              mean_ensemble, fraction_ensemble, hashText(ic_hash).c_str(), kLambda1, kLambda2);
  const bool strict = strictReferenceHashes();
  std::printf("ENVIRONMENT: %s; byte-exact reference %s\n", environmentText().c_str(),
              strict ? "ENFORCED" : "recorded only (set ALOUETTE_MONOTONE_STRICT=1)");
  checkOrRecordHash("t.monotone_schedule.ic_fnv1a", ic_hash, kExpectedIcFnv1a, strict);

  // 2. The trajectory, driven directly on the coupled schedule.
  const Clock::time_point start = Clock::now();
  Trajectory trajectory;
  try {
    trajectory = runSchedule(states);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: the coupled schedule threw: %s\n", error.what());
    alouette::Runtime::finalize();
    return 1;
  }
  const double seconds = secondsBetween(start, Clock::now());
  std::printf("SCHEDULE: %d points x %d steps, Delta_tau = %.17g, n_sub = %d, %.2f s\n",
              kPoints, kSteps, kClockScale * kMacroDt, kNSub, seconds);

  // 3. The Lyapunov is non-increasing PER ADVANCE (step() is atomic, so the
  //    substeps are not observable and per-substep monotonicity is not
  //    claimed).
  std::printf("LYAPUNOV (per advance; step() is atomic, so this is the observable form):\n");
  for (int s = 0; s < kSteps; ++s) {
    const double before = trajectory.lyapunov_before[static_cast<std::size_t>(s)];
    const double after = trajectory.lyapunov_after[static_cast<std::size_t>(s)];
    char name[64] = {0};
    std::snprintf(name, sizeof(name), "t.monotone_schedule.dF_advance_%02d", s);
    g_failures += gold::checkLe(name, after - before, 0.0);
    std::printf("  advance %2d  F_before=%.12g  F_after=%.12g  dF=%.3e\n", s, before, after,
                after - before);
  }
  const double drop = trajectory.lyapunov_after.front() -
                      trajectory.lyapunov_after[static_cast<std::size_t>(kSteps) - 1];
  g_failures += gold::checkLe("t.monotone_schedule.total_drop_nonpositive", -drop, 0.0);
  gold::record("t.monotone_schedule.lyapunov_first", trajectory.lyapunov_after.front());
  gold::record("t.monotone_schedule.lyapunov_last", trajectory.lyapunov_after.back());
  gold::record("t.monotone_schedule.micro_time_final", trajectory.micro_time.back());

  // 4. Regenerability: a SECOND full pass, from freshly generated states and
  //    fresh solvers, must produce byte-identical fields and Lyapunov values.
  //    This is what makes the archive a reference rather than a log line.
  {
    const Trajectory again = runSchedule(regenerated);
    const bool fields_equal =
        again.fields.size() == trajectory.fields.size() &&
        std::memcmp(again.fields.data(), trajectory.fields.data(),
                    trajectory.fields.size() * sizeof(double)) == 0;
    const bool energies_equal =
        std::memcmp(again.lyapunov_after.data(), trajectory.lyapunov_after.data(),
                    trajectory.lyapunov_after.size() * sizeof(double)) == 0 &&
        std::memcmp(again.lyapunov_before.data(), trajectory.lyapunov_before.data(),
                    trajectory.lyapunov_before.size() * sizeof(double)) == 0;
    if (!fields_equal || !energies_equal) {
      ++g_failures;
      std::fprintf(stderr,
                   "FAIL: a second run of the same schedule is not byte-identical "
                   "(fields %s, energies %s)\n",
                   fields_equal ? "equal" : "DIFFER", energies_equal ? "equal" : "DIFFER");
    } else {
      std::printf("REGENERATED: a second full pass is byte-identical (%zu doubles, %zu energies)\n",
                  trajectory.fields.size(), trajectory.lyapunov_after.size());
    }
  }

  // 5. The archive, and its pinned identity. The pinned hash was historically
  //    defended by the SLOTH-side manager reproducing these bytes through the
  //    frozen C ABI v2 (`--mode freeze --archive`, recorded in the freeze
  //    artifact); that coupling was retired on 2026-12-24 (commit 4e2cff1),
  //    and the hash now stands as the archive's own identity record.
  std::uint64_t archive_hash = 0;
  std::size_t archive_bytes = 0;
  try {
    archive_hash = writeArchive(archive_path, trajectory, archive_bytes);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    alouette::Runtime::finalize();
    return 1;
  }
  std::printf("ARCHIVE %s: %zu bytes, FNV %s\n", archive_path.c_str(), archive_bytes,
              hashText(archive_hash).c_str());
  checkOrRecordHash("t.monotone_schedule.archive_fnv1a", archive_hash,
                       kExpectedArchiveFnv1a, strict);

  alouette::Runtime::finalize();
  if (g_failures == 0) {
    std::printf("PASS: the coupled schedule is monotone per advance and the archive is "
                "reproducible%s\n",
                strict ? " and matches the reference bytes" : "");
  }
  return g_failures == 0 ? 0 : 1;
}
