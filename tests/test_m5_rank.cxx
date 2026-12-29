// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_m5_rank.cxx
 * \brief M5 check trio `m5.rank_invariance_{1,2,4}`: the steady tensor cell
 *        solve is invariant under the MPI rank count -- the six strain
 *        components of all five 2D unit loads BIT-IDENTICAL across np, the
 *        mean-stress evidence (`C*`) to the documented rel <= 1e-12 x scale.
 * \author Tommaso Barani
 */
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include "m5_fixtures.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

// ---- the pinned fixture ----------------------------------------------------

/// Cells along x; the disk lives on this grid.
constexpr int kNx = 64;
/// Cells along y; the disk lives on this grid.
constexpr int kNy = 64;
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = 64.0;
/// pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;
/// The disk's area fraction (Willot's 25% fixture): `pi r^2 = 0.25 Lx Ly`.
constexpr double kAreaFraction = 0.25;
/// The disk centre in VOXEL units (the m4 rank test's centre, cell-centre
/// rasterized: with h = 1 the centre sits on the cell corner between voxels
/// 31 and 32, so the disk is exactly mirror-symmetric).
constexpr double kDiskCentre = 32.0;
/// The disk's SQUARED radius, `r^2 = Lx Ly f / pi` for `r = 64 sqrt(f / pi)`.
constexpr double kDiskRadiusSquared = kLx * kLy * kAreaFraction / kPi;

// ---- the solve controls ----------------------------------------------------

/// Outer-iteration budget per load. See the file header: with eta_tol = 0.0
/// this IS the schedule, so every np runs exactly this many iterations.
constexpr int kMaxIter = 50;
/// The convergence tolerance that disables early exit (see the file header).
constexpr double kEtaTol = 0.0;

// ---- tolerances ------------------------------------------------------------

/// Bound for the C* evidence across np: the MPI_Allreduce summation order,
/// fixed by the design note's `m5.rank_invariance_{1,2,4}` row. Applied
/// against the anchor's magnitude scale (see compareWithAnchor), because
/// the storage's structural-zero entries are cancellation residues whose
/// np-dependence is absolute, not a fraction of their own value -- a pure
/// relative bound on them is ill-posed (the m4 measured precedent). The
/// FIELDS are NOT affected by the summation order (they are compared
/// byte-for-byte).
constexpr double kCSRelTol = 1e-12;
/// Bound on `|meanStrain(a) - E_a|` (the k = 0 bookkeeping self-check:
/// exact by construction, so this only absorbs the summation roundoff; the
/// exemplar's value).
constexpr double kMeanStrainTol = 1e-12;

// ---- the load set and the component names ----------------------------------

/// The number of 2D unit loads (the generalized-plane-strain set).
constexpr int kNumLoads = static_cast<int>(m5ref::kLoadComponents2d.size());
/// The TFEL component names, for labels and evidence lines (the order of
/// alouette::homogenization::mechanics::kStrainComponents).
constexpr std::array<const char*, alouette::homogenization::mechanics::kStrainComponents>
    kComponentNames = {"xx", "yy", "zz", "xy", "xz", "yz"};

/// The largest file this test ever reads: the global field's byte count
/// (`kNx kNy` doubles; every slab is a sub-block of it). `readBytes` refuses
/// anything larger BEFORE allocating: a directory or a corrupt file can report
/// a bogus stream size, so the size is validated first.
constexpr std::size_t kMaxReadBytes = static_cast<std::size_t>(kNx) *
                                      static_cast<std::size_t>(kNy) *
                                      sizeof(double);

/**
 * \brief The per-load evidence: the C* column and the solve's own record.
 *
 * `mean_stress` is the measured effective-stiffness column of the load
 * (`mean_stress[a] = C*_{a,component}`); `mean_strain` is the k = 0
 * bookkeeping evidence (`<eps_a>`, globally reduced); `eta`, `iterations`
 * and `converged` are the solve's own record, so an unconverged or
 * early-stopped load is visible where it is used rather than averaged into
 * a C* comparison.
 */
struct LoadRecord {
  /// The applied unit load (the TFEL component set to 1.0).
  int component = -1;
  /// The measured column `mean_stress[a] = C*_{a,component}`.
  std::array<double, alouette::homogenization::mechanics::kStrainComponents> mean_stress{};
  /// The globally-reduced mean strain per component.
  std::array<double, alouette::homogenization::mechanics::kStrainComponents> mean_strain{};
  /// The final monitor value (the M5 eta; see MechanicsCell::residual).
  double eta = 0.0;
  /// The outer iterations actually run.
  int iterations = 0;
  /// Whether the monitor reached kEtaTol within the budget.
  bool converged = false;
};

/**
 * \brief The dump file name of one load's strain component.
 *
 * The anchor writes `strain_<load>_<comp>.bin` (the np = 1 GLOBAL field);
 * the comparison mode writes `slab_<load>_<comp>_<rank>.bin` (this rank's
 * slab). `load` and `comp` are TFEL component indices, so the names are
 * self-describing; the two name families never collide.
 *
 * \param load   The unit load's TFEL component index.
 * \param comp   The strain component's TFEL index.
 * \param anchor True for the anchor's global dump, false for a rank slab.
 * \param rank   This process' rank (used only when `anchor` is false).
 * \return The file name (not a path).
 */
std::string strainFileName(int load, int comp, bool anchor, int rank) {
  std::string name = anchor ? "strain_" : "slab_";
  name += std::to_string(load);
  name += "_";
  name += std::to_string(comp);
  if (!anchor) {
    name += "_";
    name += std::to_string(rank);
  }
  return name + ".bin";
}

/**
 * \brief Fill the pinned fixture's (lambda, mu) slabs and build the cell.
 *
 * The two fields are FILLED here but OWNED BY THE CALLER: `IsotropicLaw`
 * holds them by reference ("borrowed (read-only) and must outlive the law",
 * IsotropicLaw.h), so a helper that constructs them locally and returns only
 * the cell leaves the law dangling -- measured during validation as a SIGSEGV
 * in IsotropicLaw::stress on the first `solve()`, i.e. after the helper
 * returned and destroyed them. The caller therefore declares both fields
 * BEFORE the cell in its own scope (the test_m5_laminate.cxx pattern), so
 * they outlive it.
 *
 * `m5ref::fillDisk` rasterizes in the FIELD's own frame (its file header:
 * an MPI caller that needs a global-index fixture builds its own pattern).
 * A distributed slab's local row j is the GLOBAL row `y0 + j`, so the disk
 * centre is passed shifted (`cy = kDiskCentre - y0`): the resulting pattern
 * is the same function of the global cell at any np -- filling from the local
 * j alone would give every rank the same rows (the M2 IC bug), and the
 * memcmp against the np = 1 anchor is what proves the mapping. The returned
 * fractions are the LOCAL counts at np > 1 and the true measured fractions at
 * np = 1 (where the anchor prints them).
 *
 * The cell is constructed with `use_anderson = false` and the D4 midpoint
 * references (kAutoMidpoint -> the global min/max midpoint); both choices are
 * required by the file header's bit-comparability argument.
 *
 * \param lambda    OUT: the first Lame coefficient slab (caller-owned).
 * \param mu        OUT: the shear modulus slab (caller-owned).
 * \param y0        Global index of this rank's first owned row.
 * \param fractions OUT: the measured voxel counts of the raster call.
 * \return The cell (never null; construction failures throw). It BORROWS
 *         `lambda` and `mu`: both must outlive it.
 */
std::unique_ptr<alouette::homogenization::mechanics::MechanicsCell> buildCell(
    alouette::Field<double>& lambda, alouette::Field<double>& mu, int y0,
    m5ref::VoxelFractions& fractions) {
  fractions = m5ref::fillDisk(
      lambda, mu, m5ref::kWillotPhases[0].lambda, m5ref::kWillotPhases[0].mu,
      m5ref::kWillotPhases[1].lambda, m5ref::kWillotPhases[1].mu, kDiskCentre,
      kDiskCentre - static_cast<double>(y0), std::sqrt(kDiskRadiusSquared));
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  return std::make_unique<alouette::homogenization::mechanics::MechanicsCell>(
      grid, alouette::Runtime::mpiComm(), lambda, mu,
      alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
      alouette::homogenization::mechanics::kAutoMidpoint, alouette::homogenization::mechanics::kAutoMidpoint,
      /*use_anderson=*/false);
}

/**
 * \brief Perturb the strain iterate deterministically, in GLOBAL index space.
 *
 * `strain(a)(i,j) += A sin(2 pi i / Nx + a * (2 pi / 12)) cos(2 pi (y0+j) /
 * Ny)` with A = m5ref::kNoiseAmplitude: the m5ref::perturbIterate pattern
 * with the row index taken GLOBAL, so the perturbation is the same function
 * of the global cell at any np (that helper's own header prescribes exactly
 * this for an MPI rank-invariance check). Zero mean and periodic, so it moves
 * the iterate OFF the flat start without disturbing the k = 0 bookkeeping.
 * Call AFTER `setAppliedStrain`, which resets the iterate to `eps = E` and
 * clears the Anderson history.
 *
 * \param cell The solver; its six non-const strain(a) views are perturbed.
 * \param y0   Global index of this rank's first owned row.
 */
void perturbIterateGlobal(alouette::homogenization::mechanics::MechanicsCell& cell, int y0) {
  for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
    alouette::Field<double>& eps = cell.strain(a);
    const double phase = static_cast<double>(a) * m5ref::kNoisePhaseStep;
    for (int j = 0; j < eps.extent(1); ++j) {
      const double cj = std::cos(m5ref::kTwoPi * static_cast<double>(y0 + j) /
                                 static_cast<double>(kNy));
      for (int i = 0; i < eps.extent(0); ++i) {
        const double si =
            std::sin(m5ref::kTwoPi * static_cast<double>(i) /
                         static_cast<double>(kNx) +
                     phase);
        eps.host(i, j) += m5ref::kNoiseAmplitude * si * cj;
      }
    }
  }
}

// ---- byte-exact file I/O ---------------------------------------------------

/**
 * \brief Serialize a field's doubles into bytes, in the field's storage order.
 *
 * The storage is axis-0-contiguous (`offset = i + Nx (j + Ny k)`), so a 2D
 * slab's bytes are exactly the rows the global reassembly concatenates.
 * `memcpy` into a `vector<char>` is used instead of a `reinterpret_cast` on
 * the field pointer: the byte view is the I/O boundary, and the house rules
 * reserve `reinterpret_cast` for the sanctioned MPI_Comm one.
 *
 * \param f The field (this rank's slab) to serialize.
 * \return The raw bytes of the field's doubles.
 */
std::vector<char> fieldBytes(const alouette::Field<double>& f) {
  std::vector<char> bytes(f.size() * sizeof(double));
  std::memcpy(bytes.data(), f.hostData(), bytes.size());
  return bytes;
}

/**
 * \brief Write a byte buffer to a file (binary, truncating).
 * \param path  The destination file.
 * \param bytes The bytes to write.
 * \return true on success; a diagnostic is printed on failure.
 */
bool writeBytes(const std::filesystem::path& path,
                 const std::vector<char>& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    std::fprintf(stderr, "FAIL: cannot open '%s' for writing\n", path.c_str());
    return false;
  }
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!out) {
    std::fprintf(stderr, "FAIL: short write on '%s'\n", path.c_str());
    return false;
  }
  return true;
}

/**
 * \brief Write a text file (truncating).
 * \param path The destination file.
 * \param text The content to write.
 * \return true on success; a diagnostic is printed on failure.
 */
bool writeText(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    std::fprintf(stderr, "FAIL: cannot open '%s' for writing\n", path.c_str());
    return false;
  }
  out << text;
  if (!out) {
    std::fprintf(stderr, "FAIL: short write on '%s'\n", path.c_str());
    return false;
  }
  return true;
}

/**
 * \brief Read a whole file as bytes, refusing an implausible stream size.
 * \param path      The source file.
 * \param max_bytes The largest size the caller could possibly need; a larger
 *                  reported size is refused before allocating, so a corrupt
 *                  or non-regular file yields a diagnosis, not an abort.
 * \param bytes     OUT: the file's bytes, resized to the file's length.
 * \return true on success; a diagnostic is printed on failure.
 */
bool readBytes(const std::filesystem::path& path, std::size_t max_bytes,
                std::vector<char>& bytes) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    std::fprintf(stderr, "FAIL: cannot open '%s' for reading\n", path.c_str());
    return false;
  }
  const std::streamoff n = in.tellg();
  if (n < 0) {
    std::fprintf(stderr, "FAIL: cannot size '%s'\n", path.c_str());
    return false;
  }
  if (static_cast<std::size_t>(n) > max_bytes) {
    std::fprintf(stderr,
                 "FAIL: '%s' reports %lld bytes, more than the %zu this test "
                 "ever reads; refusing to allocate (corrupt or non-regular "
                 "file?)\n",
                 path.c_str(), static_cast<long long>(n), max_bytes);
    return false;
  }
  in.seekg(0);
  bytes.resize(static_cast<std::size_t>(n));
  if (n > 0) {
    in.read(bytes.data(), n);
    if (!in) {
      std::fprintf(stderr, "FAIL: short read on '%s'\n", path.c_str());
      return false;
    }
  }
  return true;
}

/**
 * \brief Read a file holding exactly one decimal integer.
 * \param path  The source file (e.g. `info_<rank>.txt`).
 * \param value OUT: the parsed value.
 * \return true on success; a diagnostic is printed on failure.
 */
bool readIntFile(const std::filesystem::path& path, int& value) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "FAIL: cannot open '%s' for reading\n", path.c_str());
    return false;
  }
  std::string token;
  in >> token;
  if (!in) {
    std::fprintf(stderr, "FAIL: '%s' holds no integer\n", path.c_str());
    return false;
  }
  char* end = nullptr;
  const long parsed = std::strtol(token.c_str(), &end, 10);
  if (end == token.c_str() || *end != '\0') {
    std::fprintf(stderr, "FAIL: '%s' holds '%s', which is not an integer\n",
                 path.c_str(), token.c_str());
    return false;
  }
  value = static_cast<int>(parsed);
  return true;
}

/**
 * \brief Read a file of C99 hexfloats (`%a`), one per non-blank line.
 *
 * `strtod` parses hexfloat syntax (`0x1.9p+6`) exactly, so the anchor's
 * values cross the file boundary without a decimal round trip.
 *
 * \param path     The source file.
 * \param expected The exact number of values the file must hold.
 * \param values   OUT: the parsed values, in file order.
 * \return true on success; a diagnostic is printed on failure.
 */
bool readHexFloats(const std::filesystem::path& path, std::size_t expected,
                     std::vector<double>& values) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "FAIL: cannot open '%s' for reading\n", path.c_str());
    return false;
  }
  values.clear();
  std::string line;
  while (std::getline(in, line)) {
    const std::size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      continue;  // a blank line
    }
    const char* start = line.c_str() + first;
    char* end = nullptr;
    values.push_back(std::strtod(start, &end));
    if (end == start) {
      std::fprintf(stderr,
                   "FAIL: '%s' holds a line that is not a hexfloat: '%s'\n",
                   path.c_str(), line.c_str());
      return false;
    }
  }
  if (values.size() != expected) {
    std::fprintf(stderr, "FAIL: '%s' holds %zu value(s), expected %zu\n",
                 path.c_str(), values.size(), expected);
    return false;
  }
  return true;
}

/**
 * \brief Run the five unit loads on the cell: set, perturb (global indices),
 *        solve, record, dump.
 *
 * The load protocol is m5ref::runOneLoad's (reset, deterministic
 * perturbation, solve, record), with the global-index perturbation this MPI
 * test needs. The dump happens INSIDE the loop because the cell reuses one
 * set of six iterate fields across the loads: a later load's
 * `setAppliedStrain` overwrites an earlier one's, so the slabs must be
 * serialized while their load is still live.
 *
 * \param cell    The solver (reused across loads).
 * \param y0      Global index of this rank's first owned row.
 * \param dir     The output directory (shared with the anchor).
 * \param rank    This process' rank, for the slab file names.
 * \param anchor True to write the anchor's global dumps, false for slabs.
 * \param records OUT: one evidence record per load, in the sweep order.
 * \return Number of failed writes (0 on success).
 */
int runAllLoads(alouette::homogenization::mechanics::MechanicsCell& cell, int y0,
                  const std::filesystem::path& dir, int rank, bool anchor,
                  std::array<LoadRecord, kNumLoads>& records) {
  int write_fails = 0;
  for (int l = 0; l < kNumLoads; ++l) {
    const int load = m5ref::kLoadComponents2d[static_cast<std::size_t>(l)];
    std::array<double, alouette::homogenization::mechanics::kStrainComponents> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    cell.setAppliedStrain(E);
    perturbIterateGlobal(cell, y0);
    const bool converged = cell.solve(kMaxIter, kEtaTol);

    LoadRecord& rec = records[static_cast<std::size_t>(l)];
    rec.component = load;
    rec.eta = cell.residual();
    rec.iterations = cell.iterations();
    rec.converged = converged;
    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      rec.mean_stress[static_cast<std::size_t>(a)] = cell.meanStress(a);
      rec.mean_strain[static_cast<std::size_t>(a)] = cell.meanStrain(a);
    }

    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      const std::vector<char> bytes = fieldBytes(cell.strain(a));
      if (!writeBytes(dir / strainFileName(load, a, anchor, rank), bytes)) {
        ++write_fails;
      }
    }
  }
  return write_fails;
}

/**
 * \brief Check this rank's local solve invariants: the full iteration budget
 *        ran on every load, the k = 0 bookkeeping holds, everything is
 *        finite.
 *
 * The budget check is the guard on the file header's determinism argument: if
 * a solve stopped early, the comparison would no longer be between like
 * iterates. The k = 0 check is the driver's mean-strain invariant
 * (`<eps> = E` to roundoff); meanStrain() is globally reduced, so every rank
 * sees the same value. It is a rank-LOCAL diagnostic; the verdict is still
 * rank 0's (the commented SPMD argument in runDefault covers how a bad local
 * state reaches rank 0's decision).
 *
 * \param cell    The solved cell.
 * \param records The per-load evidence from runAllLoads.
 * \param rank    This process' rank, for the diagnostic lines.
 * \return Number of failed local checks (0 on success).
 */
int checkLocalState(alouette::homogenization::mechanics::MechanicsCell& cell,
                      const std::array<LoadRecord, kNumLoads>& records,
                      int rank) {
  int fails = 0;
  for (int l = 0; l < kNumLoads; ++l) {
    const LoadRecord& rec = records[static_cast<std::size_t>(l)];
    const char* load_name =
        kComponentNames[static_cast<std::size_t>(rec.component)];
    if (rec.iterations != kMaxIter) {
      std::fprintf(stderr,
                   "FAIL: rank %d: load %s ran %d iterations, expected the "
                   "full kMaxIter=%d budget. The eta_tol = 0.0 determinism "
                   "assumption of this comparison broke (the monitor reached "
                   "exactly zero); the iterates are not comparable.\n",
                   rank, load_name, rec.iterations, kMaxIter);
      ++fails;
    }
    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      const double want = (a == rec.component) ? 1.0 : 0.0;
      const double got = rec.mean_strain[static_cast<std::size_t>(a)];
      if (std::abs(got - want) > kMeanStrainTol) {
        std::fprintf(stderr,
                     "FAIL: rank %d: load %s: <eps_%s>=%.17g, expected %.17g "
                     "to within %g (the k = 0 bookkeeping: the driver pins "
                     "eps_hat(0) = Ntot E)\n",
                     rank, load_name, kComponentNames[static_cast<std::size_t>(a)],
                     got, want, kMeanStrainTol);
        ++fails;
      }
      const double stress = rec.mean_stress[static_cast<std::size_t>(a)];
      if (!std::isfinite(stress)) {
        std::fprintf(stderr,
                     "FAIL: rank %d: load %s: meanStress(%s) is not finite "
                     "(%.17g)\n",
                     rank, load_name,
                     kComponentNames[static_cast<std::size_t>(a)], stress);
        ++fails;
      }
    }
    bool finite = true;
    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents && finite; ++a) {
      const alouette::Field<double>& eps = cell.strain(a);
      for (int j = 0; j < eps.extent(1) && finite; ++j) {
        for (int i = 0; i < eps.extent(0); ++i) {
          if (!std::isfinite(eps.host(i, j))) {
            std::fprintf(stderr,
                         "FAIL: rank %d: load %s: non-finite iterate value on "
                         "component %s at (i=%d, j=%d)\n",
                         rank, load_name,
                         kComponentNames[static_cast<std::size_t>(a)], i, j);
            finite = false;
            ++fails;
            break;
          }
        }
      }
    }
  }
  return fails;
}

/**
 * \brief `memcmp` two byte images, decoding the first difference on failure.
 *
 * This IS the field comparison of the check: byte-for-byte, so it also pins
 * signed zeros and NaN payloads that a value comparison would let through
 * (the m8.rank_invariance precedent). The diagnostic decodes the first
 * differing byte into its double index and its (i, j), which turns "some byte
 * differs" into "row j, column i differs, and here are both values".
 *
 * \param label     The field's name for the printed line (e.g.
 *                  "strain[xx][yy]").
 * \param computed  The reassembled global bytes from this run.
 * \param reference The anchor's bytes.
 * \return 0 when bit-identical, 1 otherwise.
 */
int compareBytes(const char* label, const std::vector<char>& computed,
                  const std::vector<char>& reference) {
  const std::size_t n = computed.size();
  if (reference.size() != n) {
    std::fprintf(stderr,
                 "FAIL: %s: the anchor holds %zu bytes, the reassembled "
                 "global field holds %zu -- the anchor was not produced by "
                 "this fixture\n",
                 label, reference.size(), n);
    return 1;
  }
  if (std::memcmp(computed.data(), reference.data(), n) == 0) {
    std::printf("  %s: %zu bytes compared -- BIT-IDENTICAL to the np=1 "
                "anchor\n",
                label, n);
    return 0;
  }
  std::size_t off = 0;
  while (off < n && computed[off] == reference[off]) {
    ++off;
  }
  const std::size_t element = off / sizeof(double);
  double c = 0.0;
  double r = 0.0;
  std::memcpy(&c, computed.data() + element * sizeof(double), sizeof(double));
  std::memcpy(&r, reference.data() + element * sizeof(double), sizeof(double));
  const int i = static_cast<int>(element % static_cast<std::size_t>(kNx));
  const int j = static_cast<int>(element / static_cast<std::size_t>(kNx));
  std::fprintf(stderr,
               "FAIL: %s: byte comparison failed at byte %zu of %zu (double "
               "%zu, i=%d, j=%d): computed %a != reference %a\n",
               label, off, n, element, i, j, c, r);
  return 1;
}

/**
 * \brief Reassemble the GLOBAL bytes of one load's strain component from the
 *        per-rank slab files.
 *
 * The house 2D layout is a contiguous y-split in rank order, and the slab
 * files hold each rank's own storage order (axis 0 contiguous), so
 * concatenating them IN RANK ORDER is the global field's byte image. Every
 * slab's byte count is checked against its reported y extent first: a size
 * that does not match means the assumed layout is not the one the backend
 * produced, and the function reports that instead of assembling a
 * plausible-looking wrong field.
 *
 * \param dir     The output directory holding `slab<load>_<comp>_<rank>.bin`.
 * \param load    The unit load's TFEL component index (the file name).
 * \param comp    The strain component's TFEL index (the file name).
 * \param np      The rank count (one slab file per rank to read).
 * \param extents Per-rank y extents from `info_<rank>.txt`, already validated
 *                by the caller (they tile kNy).
 * \param global  OUT: the reassembled global bytes, `kNx kNy sizeof(double)`.
 * \return 0 on success, 1 on a missing file or a size mismatch.
 */
int assembleField(const std::filesystem::path& dir, int load, int comp,
                   int np, const std::vector<int>& extents,
                   std::vector<char>& global) {
  const std::size_t row_bytes =
      static_cast<std::size_t>(kNx) * sizeof(double);
  const std::size_t global_bytes =
      static_cast<std::size_t>(kNx) * static_cast<std::size_t>(kNy) *
      sizeof(double);
  global.clear();
  global.reserve(global_bytes);
  for (int r = 0; r < np; ++r) {
    const std::filesystem::path path =
        dir / strainFileName(load, comp, /*anchor=*/false, r);
    std::vector<char> slab;
    if (!readBytes(path, kMaxReadBytes, slab)) {
      return 1;
    }
    const std::size_t expected =
        row_bytes *
        static_cast<std::size_t>(extents[static_cast<std::size_t>(r)]);
    if (slab.size() != expected) {
      std::fprintf(stderr,
                   "FAIL: slab file '%s' holds %zu bytes but info_%d.txt "
                   "declares %d row(s) -> %zu bytes expected. The 2D "
                   "contiguous y-split layout assumption has broken; refusing "
                   "to reassemble a global field from it.\n",
                   path.c_str(), slab.size(), r,
                   extents[static_cast<std::size_t>(r)], expected);
      return 1;
    }
    global.insert(global.end(), slab.begin(), slab.end());
  }
  if (global.size() != global_bytes) {
    std::fprintf(stderr,
                 "FAIL: the reassembled field holds %zu bytes, expected %zu "
                 "(kNx kNy doubles)\n",
                 global.size(), global_bytes);
    return 1;
  }
  return 0;
}

/**
 * \brief Rank 0's whole comparison-mode decision: verify the layout,
 *        reassemble, compare the 30 fields byte-for-byte and the five C*
 *        columns at kCSRelTol times the anchor's magnitude scale.
 *
 * \param dir     The output directory (anchor files and this run's slabs).
 * \param np      The rank count (how many slab/info files to read).
 * \param records Rank 0's per-load evidence (its globally-reduced
 *                mean_stress columns).
 * \return 0 when every check passed, 1 otherwise.
 */
int compareWithAnchor(const std::filesystem::path& dir, int np,
                        const std::array<LoadRecord, kNumLoads>& records) {
  // ---- 1. the layout assumption, checked BEFORE it is used ----------------
  std::vector<int> extents(static_cast<std::size_t>(np), 0);
  long long rows_total = 0;
  bool layout_ok = true;
  std::string extent_list;
  for (int r = 0; r < np; ++r) {
    int ny_r = 0;
    const std::filesystem::path path =
        dir / ("info_" + std::to_string(r) + ".txt");
    if (!readIntFile(path, ny_r)) {
      layout_ok = false;
      break;
    }
    extents[static_cast<std::size_t>(r)] = ny_r;
    rows_total += ny_r;
    extent_list += (r == 0 ? "" : "+") + std::to_string(ny_r);
  }
  if (!layout_ok) {
    return 1;
  }
  if (rows_total != kNy) {
    std::fprintf(stderr,
                 "FAIL: the reported local y extents (%s) sum to %lld, "
                 "expected %d -- the 2D contiguous y-split layout assumption "
                 "broke; refusing to reassemble a global field from a layout "
                 "this test does not model\n",
                 extent_list.c_str(), rows_total, kNy);
    return 1;
  }
  std::printf("  layout: local y extents %s sum to kNy=%d (the house "
              "contiguous rank-ordered y-split)\n",
              extent_list.c_str(), kNy);

  // ---- 2. reassemble and compare the 30 strain fields ---------------------
  int failures = 0;
  for (int l = 0; l < kNumLoads; ++l) {
    const int load = m5ref::kLoadComponents2d[static_cast<std::size_t>(l)];
    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      std::vector<char> global;
      if (assembleField(dir, load, a, np, extents, global) != 0) {
        return 1;
      }
      std::vector<char> anchor;
      if (!readBytes(dir / strainFileName(load, a, /*anchor=*/true, 0),
                      kMaxReadBytes, anchor)) {
        std::fprintf(stderr,
                     "  (the np=1 anchor must run first: ctest wires this "
                     "mode with FIXTURES_REQUIRED on the np=1 entry, and both "
                     "modes share the output directory)\n");
        return 1;
      }
      const std::string label =
          std::string("strain[") +
          kComponentNames[static_cast<std::size_t>(load)] + "][" +
          kComponentNames[static_cast<std::size_t>(a)] + "]";
      failures += compareBytes(label.c_str(), global, anchor);
    }
  }

  // ---- 3. the C* evidence: the one documented non-bit comparison ----------
  std::array<std::array<double, alouette::homogenization::mechanics::kStrainComponents>,
             kNumLoads>
      reference{};
  for (int l = 0; l < kNumLoads; ++l) {
    const int load = m5ref::kLoadComponents2d[static_cast<std::size_t>(l)];
    std::vector<double> values;
    if (!readHexFloats(
            dir / ("stress_" + std::to_string(load) + ".txt"),
            alouette::homogenization::mechanics::kStrainComponents, values)) {
      return 1;
    }
    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      reference[static_cast<std::size_t>(l)][static_cast<std::size_t>(a)] =
          values[static_cast<std::size_t>(a)];
    }
  }
  // The magnitude the bound is measured against: the largest |value| in the
  // anchor's evidence, floored at 1. For a physical entry (e.g. C*_xx,xx of
  // the xx load) this is the relative 1e-12 comparison of the check row; for a
  // structural zero (the disk's mirror symmetry makes e.g. <sigma_xz> under
  // the xx load vanish; measured ~1e-15) it is the same bound at the
  // problem's scale -- the only well-posed form there, since comparing the
  // residue's own vanishing value would compare noise (the Allreduce-order
  // difference is ~eps * scale, not a fraction of the residue).
  double scale = 1.0;
  for (const auto& column : reference) {
    for (const double v : column) {
      scale = std::max(scale, std::abs(v));
    }
  }
  std::printf("  C*: meanStress evidence (5 columns x 6 entries) vs the "
              "anchor, |d| <= %g * scale with scale=%a (max(1, "
              "max|reference|)); the MPI_Allreduce summation order\n",
              kCSRelTol, scale);
  for (int l = 0; l < kNumLoads; ++l) {
    const LoadRecord& rec = records[static_cast<std::size_t>(l)];
    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      const double computed =
          rec.mean_stress[static_cast<std::size_t>(a)];
      const double want =
          reference[static_cast<std::size_t>(l)][static_cast<std::size_t>(a)];
      const double rel = std::abs(computed - want) / scale;
      const bool ok = rel <= kCSRelTol;
      std::printf("    load %s: C*[%s] computed=%a reference=%a rel=%.3e %s\n",
                  kComponentNames[static_cast<std::size_t>(rec.component)],
                  kComponentNames[static_cast<std::size_t>(a)], computed, want,
                  rel, ok ? "ok" : "MISMATCH");
      if (!ok) {
        ++failures;
      }
    }
  }
  return failures == 0 ? 0 : 1;
}

/**
 * \brief The mpirun side: run the same five loads, dump this rank's slabs,
 *        let rank 0 compare the reassembled global fields.
 *
 * \param dir      The output directory (shared with the anchor).
 * \param rank     This process' rank.
 * \param np       The communicator's size.
 * \param ny_local This rank's local y extent (the house uniform split).
 * \return The broadcast verdict: rank 0's decision, seen by every rank.
 */
int runDefault(const std::filesystem::path& dir, int rank, int np,
                int ny_local) {
  const int y0 = rank * ny_local;
  // The law borrows the Lame fields (IsotropicLaw.h): both must outlive the
  // cell, so they are declared BEFORE it in this scope (see buildCell's doc
  // for the crash a shorter-lived pair produced).
  alouette::Field<double> lambda("lambda_disk", kNx, ny_local);
  alouette::Field<double> mu("mu_disk", kNx, ny_local);
  m5ref::VoxelFractions fractions;  // the local counts; evidence only at np=1
  auto cell = buildCell(lambda, mu, y0, fractions);
  std::array<LoadRecord, kNumLoads> records{};
  const int write_fails =
      runAllLoads(*cell, y0, dir, rank, /*anchor=*/false, records);
  const int local_fails = checkLocalState(*cell, records, rank);
  if (rank == 0) {
    std::printf("m5.rank_invariance (np=%d): plain scheme "
                "(use_anderson=false), eta_tol=%g, the 5 2D unit loads x %d "
                "iterations; disk r=%.6f, contrast %.0f, Willot phases\n",
                np, kEtaTol, kMaxIter, std::sqrt(kDiskRadiusSquared),
                m5ref::kWillotPhases[1].mu / m5ref::kWillotPhases[0].mu);
    for (int l = 0; l < kNumLoads; ++l) {
      const LoadRecord& rec = records[static_cast<std::size_t>(l)];
      std::printf("  load %s: iterations=%d eta_final=%.6e converged=%s\n",
                  kComponentNames[static_cast<std::size_t>(rec.component)],
                  rec.iterations, rec.eta, rec.converged ? "yes" : "no");
    }
  }

  // The per-rank layout record the comparison reads back (info_<rank>.txt,
  // the file header's protocol): this rank's local y extent. It is written
  // HERE, before the barrier below -- that ordering is what lets rank 0's
  // read of every info_<r>.txt see this rank's file. A failed write is
  // counted into the same all-reduced total as the slab dumps: the
  // comparison cannot run without it.
  const int info_fail =
      writeText(dir / ("info_" + std::to_string(rank) + ".txt"),
                 std::to_string(ny_local) + "\n")
          ? 0
          : 1;

  // A failed write must not be swallowed: the comparison READS those files
  // back, and a stale leftover -- a previous run of this same deterministic
  // fixture at this same np is bit-identical -- would let the test pass on
  // evidence this run never produced. The count is a collective so every
  // rank's failure reaches rank 0's verdict (MPI_COMM_WORLD: what
  // Runtime::mpiComm() returns and what the cell reduces over).
  const int local_write_fails = write_fails + info_fail;
  int total_write_fails = 0;
  MPI_Allreduce(&local_write_fails, &total_write_fails, 1, MPI_INT, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);

  int verdict = 0;
  if (rank == 0) {
    verdict = compareWithAnchor(dir, np, records);
    if (local_fails != 0) {
      verdict = 1;  // rank 0's own state is broken; it decides.
    }
    if (total_write_fails != 0) {
      std::fprintf(stderr,
                   "FAIL: %d per-rank dump write(s) failed; the files read "
                   "back below are not this run's evidence\n",
                   total_write_fails);
      verdict = 1;
    }
  }
  // The verdict is RANK 0's, broadcast so every rank (and mpirun, and thence
  // ctest) returns one consistent exit status. A non-zero rank's local_fails
  // is a diagnostic only: the solve is SPMD and deterministic, so anything a
  // non-zero rank can see locally (a wrong slab shape, a non-finite value)
  // also shows up in rank 0's reassembled bytes or its own state.
  MPI_Bcast(&verdict, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    if (verdict == 0) {
      std::printf("\nPASS: m5.rank_invariance (np=%d): the 30 strain fields "
                  "are BIT-IDENTICAL to the np=1 anchor; the C* columns "
                  "within %g x scale (the Allreduce summation order)\n",
                  np, kCSRelTol);
    } else {
      std::fprintf(stderr,
                   "FAIL: m5.rank_invariance (np=%d): the rank-invariance "
                   "comparison failed\n",
                   np);
    }
  }
  return verdict;
}

/**
 * \brief The np = 1 anchor side: solve every load, self-check, write the
 *        reference files.
 *
 * \param dir  The output directory (shared with the mpirun entries).
 * \param rank This process' rank.
 * \param np   The communicator's size (must be 1: this writes the np=1
 *             reference, and a multi-rank anchor run would mislabel it).
 * \return 0 on success, 1 on a failed check or a write failure.
 */
int runAnchor(const std::filesystem::path& dir, int rank, int np) {
  if (np != 1) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: the m5.rank_invariance anchor is the np=1 mode: it "
                   "writes the files the mpirun entries compare against, so a "
                   "multi-rank anchor run (np=%d) would mislabel its output as "
                   "np=1. Run it without mpirun.\n",
                   np);
    }
    return 1;
  }

  // The law borrows the Lame fields (IsotropicLaw.h): both must outlive the
  // cell, so they are declared BEFORE it in this scope (see buildCell).
  alouette::Field<double> lambda("lambda_disk", kNx, kNy);
  alouette::Field<double> mu("mu_disk", kNx, kNy);
  m5ref::VoxelFractions fractions;
  auto cell = buildCell(lambda, mu, 0, fractions);
  std::array<LoadRecord, kNumLoads> records{};
  const int write_fails =
      runAllLoads(*cell, 0, dir, rank, /*anchor=*/true, records);
  int failures = checkLocalState(*cell, records, rank) + write_fails;

  std::printf("  plain scheme (use_anderson=false, eta_tol=%g): %d loads x %d "
              "iterations\n",
              kEtaTol, kNumLoads, kMaxIter);
  std::printf("  disk: r=%.6f cells (%.4f nominal area fraction), measured "
              "f2=%.6f (%lld of %lld voxels, cell-centre rule)\n",
              std::sqrt(kDiskRadiusSquared), kAreaFraction, fractions.f2,
              fractions.count2, fractions.count1 + fractions.count2);
  for (int l = 0; l < kNumLoads; ++l) {
    const LoadRecord& rec = records[static_cast<std::size_t>(l)];
    double max_dev = 0.0;
    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      const double want = (a == rec.component) ? 1.0 : 0.0;
      max_dev = std::max(
          max_dev,
          std::abs(rec.mean_strain[static_cast<std::size_t>(a)] - want));
    }
    std::printf("  load %s: iterations=%d eta_final=%.6e <eps_%s>=%.17g "
                "max|meanStrain-E|=%.3e\n",
                kComponentNames[static_cast<std::size_t>(rec.component)],
                rec.iterations, rec.eta,
                kComponentNames[static_cast<std::size_t>(rec.component)],
                rec.mean_strain[static_cast<std::size_t>(rec.component)],
                max_dev);
  }

  // The C* evidence (the one non-bit quantity): the six mean_stress entries
  // of every load as hexfloats. One solve writes one column -- the load's own
  // -- so the five files together are the measured storage this fixture has.
  for (int l = 0; l < kNumLoads; ++l) {
    const int load = m5ref::kLoadComponents2d[static_cast<std::size_t>(l)];
    std::string text;
    char line[64];
    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      std::snprintf(line, sizeof(line), "%a\n",
                    records[static_cast<std::size_t>(l)]
                        .mean_stress[static_cast<std::size_t>(a)]);
      text += line;
    }
    if (!writeText(dir / ("stress_" + std::to_string(load) + ".txt"),
                    text)) {
      ++failures;
    }
  }

  if (failures != 0) {
    std::fprintf(stderr,
                 "FAIL: m5.rank_invariance (np=1 anchor): %d check(s) failed; "
                 "the written files are NOT a valid reference\n",
                 failures);
    return 1;
  }
  std::printf("  wrote the 30 strain dumps (strain_<load>_<comp>.bin) and the "
              "5 stress columns (stress_<load>.txt) under '%s'\n",
              dir.c_str());
  std::printf("\nPASS: m5.rank_invariance (np=1 anchor): the k=%d "
              "deterministic plain iterations per load are dumped as the "
              "reference\n",
              kMaxIter);
  return 0;
}

/**
 * \brief Time a normal load across four equal mixed-Poisson-ratio layers with
 *        known exact continuum stiffness.
 *
 * The four layers have equal thickness along `y` in 2D (`256^2`) and along `z`
 * in 3D (`64^3`), matching M4's single-axis decomposition. For layers normal
 * to `axis`, the voxel-centred scheme reproduces the continuum laminate
 * stiffness identically: `C*_{axis,axis} = 1 / A`, `C*_{b,axis} = B / A` for
 * the two transverse normal components `b != axis`, and zero shear stress.
 *
 * \param volume   Select the 3D z-split (`64^3`) rather than the 2D y-split
 *                 (`256^2`).
 * \param fft_kind Transform backend kind (`FftKind::R2C` or `FftKind::C2C`).
 * \param device   Run single-GPU device execution (`ExecutionKind::Device`).
 * \param rank     World rank.
 * \param np       World size.
 * \return Zero if every repeated solve converges and matches the exact
 *         continuum stiffness within tolerance.
 */
int scaleLaminate(bool volume, alouette::FftKind fft_kind, bool device,
                  int rank, int np) {
  constexpr std::array<double, 4> kLayerMu{1.0, 2.0, 5.0, 10.0};
  constexpr std::array<double, 4> kLayerLambda{1.5, 2.0, 7.5, 12.0};
  constexpr double kTolerance = 1e-10;
  constexpr double kRelTol = 1e-8;
  constexpr double kShearTolFactor = 1e-9;
  constexpr double kMeanStrainCheckTol = 1e-10;
  constexpr int kMaxIterations = 2000;
  constexpr int kSamples = 5;

  if (device) {
    if (!alouette::deviceExecutionCompiled()) {
      if (rank == 0) {
        std::fprintf(stderr, "FAIL: --device requested on a build without GPU support\n");
      }
      return 1;
    }
    if (np != 1) {
      if (rank == 0) {
        std::fprintf(stderr,
                     "FAIL: --device scaling mode is single-GPU (np=1) only; got np=%d\n",
                     np);
      }
      return 1;
    }
  }

  double sum_inv = 0.0;
  double sum_lam_inv = 0.0;
  for (std::size_t m = 0; m < kLayerMu.size(); ++m) {
    const double p = kLayerLambda[m] + 2.0 * kLayerMu[m];
    sum_inv += 1.0 / p;
    sum_lam_inv += kLayerLambda[m] / p;
  }
  const double a_mean = 0.25 * sum_inv;
  const double b_mean = 0.25 * sum_lam_inv;
  const double expected_normal = 1.0 / a_mean;
  const double expected_transverse = b_mean / a_mean;

  const int edge = volume ? 64 : 256;
  if (edge % np != 0) {
    if (rank == 0) {
      std::fprintf(stderr, "rank count %d must divide %d\n", np, edge);
    }
    return 1;
  }
  const int slab = edge / np;
  const int axis = volume ? 2 : 1;
  const double length = static_cast<double>(edge);
  const alouette::SpectralGrid grid(edge, edge, volume ? edge : 1, length,
                                    length, volume ? length : 1.0);

  // IsotropicLaw borrows both fields by reference; declare before cell.
  alouette::Field<double> lambda("laminate_lambda", edge,
                                 volume ? edge : slab, volume ? slab : 1);
  alouette::Field<double> mu("laminate_mu", edge,
                             volume ? edge : slab, volume ? slab : 1);
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      const int plane = rank * slab + (volume ? k : j);
      const std::size_t layer =
          static_cast<std::size_t>(plane) * kLayerMu.size() /
          static_cast<std::size_t>(edge);
      const double lam_val = kLayerLambda[layer];
      const double mu_val = kLayerMu[layer];
      for (int i = 0; i < edge; ++i) {
        lambda.host(i, j, k) = lam_val;
        mu.host(i, j, k) = mu_val;
      }
    }
  }

  std::unique_ptr<alouette::Field<double>> lambda_device;
  std::unique_ptr<alouette::Field<double>> mu_device;
  if (device) {
    lambda_device = std::make_unique<alouette::Field<double>>(
        "laminate_lambda_device", edge, volume ? edge : slab, volume ? slab : 1,
        alouette::FieldResidency::Device);
    mu_device = std::make_unique<alouette::Field<double>>(
        "laminate_mu_device", edge, volume ? edge : slab, volume ? slab : 1,
        alouette::FieldResidency::Device);
    lambda_device->copyFrom(lambda);
    mu_device->copyFrom(mu);
  }
  const alouette::Field<double>& lambda_in = device ? *lambda_device : lambda;
  const alouette::Field<double>& mu_in = device ? *mu_device : mu;
  const alouette::ExecutionKind exec =
      device ? alouette::ExecutionKind::Device : alouette::ExecutionKind::Host;

  alouette::homogenization::mechanics::MechanicsCell cell(
      grid, alouette::Runtime::mpiComm(), lambda_in, mu_in,
      alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
      alouette::homogenization::mechanics::kAutoMidpoint,
      alouette::homogenization::mechanics::kAutoMidpoint,
      /*use_anderson=*/true, fft_kind, exec);

  const std::array<int, 3> expected_low{0, volume ? 0 : rank * slab,
                                        volume ? rank * slab : 0};
  const std::array<int, 3> actual_low = cell.localLow();
  if (actual_low != expected_low) {
    std::fprintf(stderr,
                 "FAIL: rank %d: unexpected localLow (%d,%d,%d), expected "
                 "(%d,%d,%d)\n",
                 rank, actual_low[0], actual_low[1], actual_low[2],
                 expected_low[0], expected_low[1], expected_low[2]);
    return 1;
  }

  std::array<double, alouette::homogenization::mechanics::kSymComponents> load{};
  load[static_cast<std::size_t>(axis)] = 1.0;
  const char* kind_label = (fft_kind == alouette::FftKind::R2C) ? "r2c" : "c2c";

  // Prebuild deterministic zero-mean global-index perturbation (exact zero mean
  // along x on every (j, k) line) so non-zero k_x modes are exercised and R2C
  // vs C2C differ genuinely across all active axes.
  std::vector<alouette::Field<double>> init_eps;
  init_eps.reserve(alouette::homogenization::mechanics::kSymComponents);
  const double inv_edge = m5ref::kTwoPi / static_cast<double>(edge);
  for (int a = 0; a < alouette::homogenization::mechanics::kSymComponents;
       ++a) {
    alouette::Field<double> eps("laminate_init_" + std::to_string(a), edge,
                                volume ? edge : slab, volume ? slab : 1);
    const double base = load[static_cast<std::size_t>(a)];
    const double phase = static_cast<double>(a) * m5ref::kNoisePhaseStep;
    for (int k = 0; k < eps.extent(2); ++k) {
      const int gk = volume ? (rank * slab + k) : 0;
      const double ck =
          volume ? std::cos(inv_edge * static_cast<double>(gk)) : 1.0;
      for (int j = 0; j < eps.extent(1); ++j) {
        const int gj = volume ? j : (rank * slab + j);
        const double cjk =
            std::cos(inv_edge * static_cast<double>(gj)) * ck;
        for (int i = 0; i < eps.extent(0); ++i) {
          eps.host(i, j, k) =
              base + m5ref::kNoiseAmplitude *
                         std::sin(inv_edge * static_cast<double>(i) + phase) *
                         cjk;
        }
      }
    }
    init_eps.push_back(std::move(eps));
  }

  for (int sample = 0; sample < kSamples; ++sample) {
    cell.setAppliedStrain(load);
    for (int a = 0; a < alouette::homogenization::mechanics::kSymComponents;
         ++a) {
      cell.strain(a).copyFrom(init_eps[static_cast<std::size_t>(a)]);
    }
    const alouette::FieldTransfers transfers_before = alouette::fieldTransfers();
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const bool converged = cell.solve(kMaxIterations, kTolerance);
    const double elapsed = MPI_Wtime() - start;
    const alouette::FieldTransfers transfers_after = alouette::fieldTransfers();
    if (device &&
        (transfers_after.host_to_device_calls != transfers_before.host_to_device_calls ||
         transfers_after.device_to_host_calls != transfers_before.device_to_host_calls)) {
      if (rank == 0) {
        std::fprintf(stderr, "FAIL: unexpected H2D/D2H Field transfer during timed device solve\n");
      }
      return 1;
    }
    double slowest = 0.0;
    MPI_Reduce(&elapsed, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    bool ok = converged;
    double max_rel_err = 0.0;
    double max_shear_abs = 0.0;
    const double c_normal = cell.meanStress(axis);
    if (!std::isfinite(c_normal)) {
      ok = false;
    } else {
      const double rel =
          std::abs(c_normal - expected_normal) / expected_normal;
      max_rel_err = std::max(max_rel_err, rel);
      if (rel > kRelTol) {
        ok = false;
      }
    }
    for (int b = 0; b < 3; ++b) {
      if (b == axis) {
        continue;
      }
      const double c_trans = cell.meanStress(b);
      if (!std::isfinite(c_trans)) {
        ok = false;
      } else {
        const double rel =
            std::abs(c_trans - expected_transverse) / expected_transverse;
        max_rel_err = std::max(max_rel_err, rel);
        if (rel > kRelTol) {
          ok = false;
        }
      }
    }
    for (int s = 3; s < alouette::homogenization::mechanics::kSymComponents;
         ++s) {
      const double c_shear = cell.meanStress(s);
      if (!std::isfinite(c_shear)) {
        ok = false;
      } else {
        const double abs_err = std::abs(c_shear);
        max_shear_abs = std::max(max_shear_abs, abs_err);
        if (abs_err > kShearTolFactor * expected_normal) {
          ok = false;
        }
      }
    }
    for (int a = 0; a < alouette::homogenization::mechanics::kSymComponents;
         ++a) {
      const double eps_a = cell.meanStrain(a);
      if (!std::isfinite(eps_a) ||
          std::abs(eps_a - load[static_cast<std::size_t>(a)]) >
              kMeanStrainCheckTol) {
        ok = false;
      }
    }

    if (rank == 0) {
      std::printf("LAMINATE %s %d %d %.9f %d %.9e %.17g %.3e %.3e\n",
                  kind_label, np, sample, slowest, cell.iterations(),
                  cell.residual(), c_normal, max_rel_err, max_shear_abs);
    }
    if (!ok) {
      return 1;
    }
  }
  if (device && rank == 0) {
    const alouette::FieldStorageBytes mem = alouette::fieldStorageBytes();
    std::printf("DEVICE_MEM field_dev=%zu field_host=%zu field_stage=%zu\n",
                mem.device, mem.host, mem.staging);
  }
  return 0;
}

/**
 * \brief Dispatch the anchor, comparison, or optional laminate timing modes.
 *
 * `--anchor` is optional: the ctest wiring of this trio passes only the
 * output directory, so np = 1 IS the anchor mode. An explicit `--anchor` at
 * np > 1 is refused by runAnchor rather than mislabelling its output.
 *
 * \param argc The process' argument count.
 * \param argv The process' argument vector.
 * \return 0 on success, non-zero on a failure or a misuse of the modes.
 */
int run(int argc, char** argv) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  if (argc >= 2 && (std::strcmp(argv[1], "--scale-2d") == 0 ||
                    std::strcmp(argv[1], "--scale-3d") == 0)) {
    const bool volume = (std::strcmp(argv[1], "--scale-3d") == 0);
    alouette::FftKind fft_kind = alouette::FftKind::R2C;
    bool device = false;
    bool seen_kind = false;
    for (int idx = 2; idx < argc; ++idx) {
      if (std::strcmp(argv[idx], "--device") == 0 && !device) {
        device = true;
      } else if (!seen_kind && std::strcmp(argv[idx], "r2c") == 0) {
        fft_kind = alouette::FftKind::R2C;
        seen_kind = true;
      } else if (!seen_kind && std::strcmp(argv[idx], "c2c") == 0) {
        fft_kind = alouette::FftKind::C2C;
        seen_kind = true;
      } else {
        if (rank == 0) {
          std::fprintf(stderr,
                       "usage: test_m5_rank --scale-2d|--scale-3d [r2c|c2c] [--device]\n");
        }
        return 1;
      }
    }
    return scaleLaminate(volume, fft_kind, device, rank, np);
  }

  const char* usage =
      "usage: test_m5_rank <out_dir> [--anchor]\n"
      "       test_m5_rank --scale-2d|--scale-3d [r2c|c2c] [--device]\n"
      "  <out_dir>   directory shared by the np=1 anchor and the mpirun "
      "entries\n"
      "  --anchor    np=1 only: write strain_<load>_<comp>.bin and "
      "stress_<load>.txt\n"
      "              (when omitted, np = 1 is the anchor mode: the ctest "
      "wiring\n"
      "              of this trio passes only the directory)\n";
  if (argc < 2 || argc > 3) {
    if (rank == 0) {
      std::fprintf(stderr, "%s", usage);
    }
    return 1;
  }
  const std::filesystem::path dir(argv[1]);
  bool anchor = false;
  if (argc == 3) {
    if (std::string(argv[2]) != "--anchor") {
      if (rank == 0) {
        std::fprintf(stderr, "FAIL: unknown argument '%s'\n%s", argv[2], usage);
      }
      return 1;
    }
    anchor = true;
  }
  if (!anchor && np == 1) {
    anchor = true;  // the wired np=1 entry carries no --anchor; see the header
  }

  // The house 2D layout gives every rank a uniform block of kNy/np rows, so
  // the fixture (filled in GLOBAL index space) needs np to divide kNy. Refuse
  // loudly rather than filling the wrong rows.
  if (!anchor && (np <= 0 || kNy % np != 0)) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: np=%d does not divide kNy=%d, so the house uniform "
                   "2D y-split this test models does not apply (the check trio "
                   "is wired for np in {1, 2, 4})\n",
                   np, kNy);
    }
    return 1;
  }

  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    if (rank == 0) {
      std::fprintf(stderr, "FAIL: cannot create '%s': %s\n", dir.c_str(),
                   ec.message().c_str());
    }
    return 1;
  }

  if (anchor) {
    return runAnchor(dir, rank, np);
  }
  return runDefault(dir, rank, np, kNy / np);
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed (the rank-0 verdict,
 *         broadcast to every rank).
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run(argc, argv);
  alouette::Runtime::finalize();
  return rc;
}
