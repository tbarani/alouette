// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m5_rank.cxx
 * \brief M5 gate trio `m5.rank_invariance_{1,2,4}`: the steady tensor cell
 *        solve is invariant under the MPI rank count -- the six strain
 *        components of all five 2D unit loads BIT-IDENTICAL across np, the
 *        mean-stress evidence (`C*`) to the documented rel <= 1e-12 x scale.
 * \author Tommaso Barani
 *
 * One problem, two modes. np = 1 is the anchor (ctest FIXTURES_SETUP): it
 * solves the pinned fixture load by load and writes
 *
 * \verbatim
 *   <dir>/strain_<load>_<comp>.bin  the raw doubles of that load's
 *                                   strain(comp), storage order (load and comp
 *                                   are TFEL component indices)
 *   <dir>/stress_<load>.txt         that load's six mean_stress entries as C99
 *                                   %a hexfloats (the C* column of the load)
 * \endverbatim
 *
 * The comparison mode is the np = 2 / np = 4 entry (ctest FIXTURES_REQUIRED,
 * launched through `mpirun -x OMP_NUM_THREADS=1`): every rank runs the SAME
 * five solves, writes its slab to `<dir>/slab_<load>_<comp>_<rank>.bin` and
 * its local y extent to `<dir>/info_<rank>.txt`; rank 0 then reassembles each
 * GLOBAL field, verifies the reassembly's layout assumption before using it,
 * and compares. Only rank 0 decides; the verdict is broadcast so every rank
 * returns the same exit code (ctest needs one process status).
 *
 * MODE DISPATCH. The ctest wiring of this trio passes only the output
 * directory -- unlike its m4 parent, the np = 1 entry carries no `--anchor`
 * argument -- so np = 1 IS the anchor mode. `--anchor` is still accepted for
 * the m4-style explicit invocation and must agree with np = 1.
 *
 * THE PINNED PROBLEM (docs/DESIGN_M5_ELASTICITY.md section 6, the
 * `m5.rank_invariance_{1,2,4}` row): the 2D disk, Nx = Ny = 64, Lx = Ly = 64
 * (h = 1), a disk of radius `64 sqrt(0.25 / pi) ~ 18.0541` cells centred on
 * the grid at (32, 32) (the m4 rank test's comparable geometry, rasterized
 * with m5ref::fill_disk's cell-centre rule), the Willot (0.4, 0.4) / (4, 4)
 * phase pair (contrast 10), the five generalized-plane-strain unit loads
 * {xx, yy, xy, xz, yz}, and a NOISY initial iterate (the m4 rank test's
 * choice; m5ref::perturb_iterate is the serial-frame form, so the GLOBAL-index
 * perturbation this test needs is its documented MPI-caller variant).
 *
 * WHY THE PLAIN SCHEME IS REQUIRED (`use_anderson = false`). Anderson's Gram
 * matrix is an MPI_SUM over ranks, so its summation order -- and therefore the
 * mixed iterate's last bits -- changes with np. Only the plain direct scheme's
 * per-cell arithmetic is rank-count-independent, which the M2 anchors
 * established for this stack's transforms (tests/test_m2_np_invariance.cxx:
 * the transforms are bit-identical across np). This test pins the one path
 * whose bit-comparability is structural, not incidental.
 *
 * WHY THE ITERATION COUNT IS DETERMINISTIC (the load-bearing trick). If any
 * solve could stop early, a rank-count-dependent monitor -- an MPI_Allreduce
 * -- could flip the STOPPING DECISION and the two modes would compare
 * different iterates. Solving every load with `eta_tol = 0.0` and
 * `max_iter = 50 (kMaxIter)` removes the decision entirely: `solve()` returns
 * true only when `eta <= 0.0`, i.e. the residual is EXACTLY zero in every
 * mode, which the noisy contrast-10 disk does not reach. Every np therefore
 * runs EXACTLY kMaxIter plain iterations per load, and the final iterate is a
 * deterministic function of the fixture. Every mode asserts
 * `iterations() == kMaxIter` for every load: had the assumption broken, that
 * fails loudly instead of silently comparing different iterates. The
 * per-iteration monitor's own Allreduce cannot flip a decision that never
 * happens -- and it does not feed the iterate (only the stopping test and the
 * reported `residual()`).
 *
 * WHY THIS GATE EXISTS FOR M5. Under the voxel-centered constitutive sampling
 * (note section 3(b), v3) the tensor path has NO halos and NO face precompute,
 * so the decomposition teeth are not a stencil exchange but:
 *
 * - the k = 0-owner discipline: the unique rank owning global mode (0,0,0)
 *   pins `eps_hat(0) = Ntot * E` after every operator application, which is
 *   what makes `<eps> = E` exact (checked here as the k = 0 bookkeeping);
 * - the GLOBAL-mode offsets: a rank holding local mode index li owns global
 *   mode `oy0 + li`, so the acoustic tensor must be evaluated from the global
 *   wave numbers -- a local-only symbol collapses the operator at np = Ny
 *   (the M2 bug class, docs/HEFFTE_LIMITATION.md);
 * - the C0 midpoint's global min/max reductions: lambda0/mu0 are the midpoint
 *   of the GLOBAL voxel extremes (MechanicsCell's constructor resolves them
 *   with core::cell::global_minmax), so a rank-local midpoint would make the
 *   operator differ from rank to rank and the solves would no longer describe
 *   one problem.
 *
 * WHY THE REASSEMBLY IS ENTITLED TO `memcmp`. The house 2D layout splits y in
 * contiguous blocks in rank order (`heffte::split_world(world, {1, np, 1})`:
 * rank r owns the global rows `[r Ny/np, (r+1) Ny/np)`), and a Field's
 * storage is axis-0-contiguous (`offset = i + Nx (j + Ny k)`). At np = 1 that
 * storage IS the global field, so concatenating the rank-ordered slabs
 * reproduces the anchor's bytes exactly -- if the layout is what this test
 * assumes. The assumption is checked BEFORE it is used: the reported local y
 * extents must sum to kNy and every slab file's byte count must equal
 * `kNx * rows * sizeof(double)`. A mismatch is reported and the comparison is
 * abandoned -- never a silently assembled, plausible-looking wrong field (the
 * M2 `oy0` lesson). The same reasoning makes a FAILED WRITE fatal: the dump
 * files are read back, and a stale leftover from an earlier run of this
 * deterministic fixture would be bit-identical, so it could impersonate this
 * run's evidence. Every rank's write result is all-reduced into rank 0's
 * verdict.
 *
 * THE ONE NON-BIT COMPARISON. The mean-stress evidence
 * (`mean_stress(ij) = C*_{ij,(kl)}`) comes from `<sigma>`, an MPI_Allreduce;
 * a floating-point sum depends on the summation order, which is a function of
 * the rank count -- exactly the `m8.rank_invariance` and `m4.rank_invariance`
 * precedent. It is compared with kCSRelTol = 1e-12 fixed by the design note's
 * gate row, printed as hexfloats on both sides, and the bound is measured
 * against the ANCHOR's magnitude scale (see the C* block in
 * compare_with_anchor): for a physical entry that IS the relative 1e-12
 * comparison of the design row; for a STRUCTURAL ZERO (the disk is
 * mirror-symmetric, so e.g. `<sigma_xz>` under the xx load is a cancellation
 * residue ~1e-15) it is the same bound at the problem's scale -- the only
 * well-posed form there, since a relative bound on the residue's own
 * vanishing value compares noise to noise (the m4 measured precedent). The
 * FIELDS stay byte-for-byte; nothing here loosens the field comparison.
 *
 * SPMD. Every rank constructs the fixture and runs the same `solve()` calls;
 * file I/O is the ONLY rank-gated work. `solve()` reduces over the
 * communicator every iteration (the monitor, the mean stresses), so a rank
 * that skipped it would deadlock. Do not "optimize" this by branching a
 * collective onto rank 0.
 */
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
/// against the anchor's magnitude scale (see compare_with_anchor), because
/// the storage's structural-zero entries are cancellation residues whose
/// np-dependence is absolute, not a fraction of their own value -- a pure
/// relative bound on them is ill-posed (the m4 measured precedent). The
/// FIELDS are NOT affected by the summation order (they are compared
/// byte-for-byte).
constexpr double kCSRelTol = 1e-12;
/// Bound on `|mean_strain(a) - E_a|` (the k = 0 bookkeeping self-check:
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
/// (`kNx kNy` doubles; every slab is a sub-block of it). `read_bytes` refuses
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
std::string strain_file_name(int load, int comp, bool anchor, int rank) {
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
 * `m5ref::fill_disk` rasterizes in the FIELD's own frame (its file header:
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
std::unique_ptr<alouette::homogenization::mechanics::MechanicsCell> build_cell(
    alouette::Field<double>& lambda, alouette::Field<double>& mu, int y0,
    m5ref::VoxelFractions& fractions) {
  fractions = m5ref::fill_disk(
      lambda, mu, m5ref::kWillotPhases[0].lambda, m5ref::kWillotPhases[0].mu,
      m5ref::kWillotPhases[1].lambda, m5ref::kWillotPhases[1].mu, kDiskCentre,
      kDiskCentre - static_cast<double>(y0), std::sqrt(kDiskRadiusSquared));
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  return std::make_unique<alouette::homogenization::mechanics::MechanicsCell>(
      grid, alouette::Runtime::mpi_comm(), lambda, mu,
      alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
      alouette::homogenization::mechanics::kAutoMidpoint, alouette::homogenization::mechanics::kAutoMidpoint,
      /*use_anderson=*/false);
}

/**
 * \brief Perturb the strain iterate deterministically, in GLOBAL index space.
 *
 * `strain(a)(i,j) += A sin(2 pi i / Nx + a * (2 pi / 12)) cos(2 pi (y0+j) /
 * Ny)` with A = m5ref::kNoiseAmplitude: the m5ref::perturb_iterate pattern
 * with the row index taken GLOBAL, so the perturbation is the same function
 * of the global cell at any np (that helper's own header prescribes exactly
 * this for an MPI rank-invariance gate). Zero mean and periodic, so it moves
 * the iterate OFF the flat start without disturbing the k = 0 bookkeeping.
 * Call AFTER `set_applied_strain`, which resets the iterate to `eps = E` and
 * clears the Anderson history.
 *
 * \param cell The solver; its six non-const strain(a) views are perturbed.
 * \param y0   Global index of this rank's first owned row.
 */
void perturb_iterate_global(alouette::homogenization::mechanics::MechanicsCell& cell, int y0) {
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
std::vector<char> field_bytes(const alouette::Field<double>& f) {
  std::vector<char> bytes(f.size() * sizeof(double));
  std::memcpy(bytes.data(), f.host_data(), bytes.size());
  return bytes;
}

/**
 * \brief Write a byte buffer to a file (binary, truncating).
 * \param path  The destination file.
 * \param bytes The bytes to write.
 * \return true on success; a diagnostic is printed on failure.
 */
bool write_bytes(const std::filesystem::path& path,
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
bool write_text(const std::filesystem::path& path, const std::string& text) {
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
bool read_bytes(const std::filesystem::path& path, std::size_t max_bytes,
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
bool read_int_file(const std::filesystem::path& path, int& value) {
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
bool read_hex_floats(const std::filesystem::path& path, std::size_t expected,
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
 * The load protocol is m5ref::run_one_load's (reset, deterministic
 * perturbation, solve, record), with the global-index perturbation this MPI
 * test needs. The dump happens INSIDE the loop because the cell reuses one
 * set of six iterate fields across the loads: a later load's
 * `set_applied_strain` overwrites an earlier one's, so the slabs must be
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
int run_all_loads(alouette::homogenization::mechanics::MechanicsCell& cell, int y0,
                  const std::filesystem::path& dir, int rank, bool anchor,
                  std::array<LoadRecord, kNumLoads>& records) {
  int write_fails = 0;
  for (int l = 0; l < kNumLoads; ++l) {
    const int load = m5ref::kLoadComponents2d[static_cast<std::size_t>(l)];
    std::array<double, alouette::homogenization::mechanics::kStrainComponents> E{};
    E[static_cast<std::size_t>(load)] = 1.0;
    cell.set_applied_strain(E);
    perturb_iterate_global(cell, y0);
    const bool converged = cell.solve(kMaxIter, kEtaTol);

    LoadRecord& rec = records[static_cast<std::size_t>(l)];
    rec.component = load;
    rec.eta = cell.residual();
    rec.iterations = cell.iterations();
    rec.converged = converged;
    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      rec.mean_stress[static_cast<std::size_t>(a)] = cell.mean_stress(a);
      rec.mean_strain[static_cast<std::size_t>(a)] = cell.mean_strain(a);
    }

    for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
      const std::vector<char> bytes = field_bytes(cell.strain(a));
      if (!write_bytes(dir / strain_file_name(load, a, anchor, rank), bytes)) {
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
 * (`<eps> = E` to roundoff); mean_strain() is globally reduced, so every rank
 * sees the same value. It is a rank-LOCAL diagnostic; the verdict is still
 * rank 0's (the commented SPMD argument in run_default covers how a bad local
 * state reaches rank 0's decision).
 *
 * \param cell    The solved cell.
 * \param records The per-load evidence from run_all_loads.
 * \param rank    This process' rank, for the diagnostic lines.
 * \return Number of failed local checks (0 on success).
 */
int check_local_state(alouette::homogenization::mechanics::MechanicsCell& cell,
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
                     "FAIL: rank %d: load %s: mean_stress(%s) is not finite "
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
 * This IS the field comparison of the gate: byte-for-byte, so it also pins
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
int compare_bytes(const char* label, const std::vector<char>& computed,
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
int assemble_field(const std::filesystem::path& dir, int load, int comp,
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
        dir / strain_file_name(load, comp, /*anchor=*/false, r);
    std::vector<char> slab;
    if (!read_bytes(path, kMaxReadBytes, slab)) {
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
int compare_with_anchor(const std::filesystem::path& dir, int np,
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
    if (!read_int_file(path, ny_r)) {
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
      if (assemble_field(dir, load, a, np, extents, global) != 0) {
        return 1;
      }
      std::vector<char> anchor;
      if (!read_bytes(dir / strain_file_name(load, a, /*anchor=*/true, 0),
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
      failures += compare_bytes(label.c_str(), global, anchor);
    }
  }

  // ---- 3. the C* evidence: the one documented non-bit comparison ----------
  std::array<std::array<double, alouette::homogenization::mechanics::kStrainComponents>,
             kNumLoads>
      reference{};
  for (int l = 0; l < kNumLoads; ++l) {
    const int load = m5ref::kLoadComponents2d[static_cast<std::size_t>(l)];
    std::vector<double> values;
    if (!read_hex_floats(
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
  // the xx load) this is the relative 1e-12 comparison of the gate row; for a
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
  std::printf("  C*: mean_stress evidence (5 columns x 6 entries) vs the "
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
int run_default(const std::filesystem::path& dir, int rank, int np,
                int ny_local) {
  const int y0 = rank * ny_local;
  // The law borrows the Lame fields (IsotropicLaw.h): both must outlive the
  // cell, so they are declared BEFORE it in this scope (see build_cell's doc
  // for the crash a shorter-lived pair produced).
  alouette::Field<double> lambda("lambda_disk", kNx, ny_local);
  alouette::Field<double> mu("mu_disk", kNx, ny_local);
  m5ref::VoxelFractions fractions;  // the local counts; evidence only at np=1
  auto cell = build_cell(lambda, mu, y0, fractions);
  std::array<LoadRecord, kNumLoads> records{};
  const int write_fails =
      run_all_loads(*cell, y0, dir, rank, /*anchor=*/false, records);
  const int local_fails = check_local_state(*cell, records, rank);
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
      write_text(dir / ("info_" + std::to_string(rank) + ".txt"),
                 std::to_string(ny_local) + "\n")
          ? 0
          : 1;

  // A failed write must not be swallowed: the comparison READS those files
  // back, and a stale leftover -- a previous run of this same deterministic
  // fixture at this same np is bit-identical -- would let the test pass on
  // evidence this run never produced. The count is a collective so every
  // rank's failure reaches rank 0's verdict (MPI_COMM_WORLD: what
  // Runtime::mpi_comm() returns and what the cell reduces over).
  const int local_write_fails = write_fails + info_fail;
  int total_write_fails = 0;
  MPI_Allreduce(&local_write_fails, &total_write_fails, 1, MPI_INT, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);

  int verdict = 0;
  if (rank == 0) {
    verdict = compare_with_anchor(dir, np, records);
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
int run_anchor(const std::filesystem::path& dir, int rank, int np) {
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
  // cell, so they are declared BEFORE it in this scope (see build_cell).
  alouette::Field<double> lambda("lambda_disk", kNx, kNy);
  alouette::Field<double> mu("mu_disk", kNx, kNy);
  m5ref::VoxelFractions fractions;
  auto cell = build_cell(lambda, mu, 0, fractions);
  std::array<LoadRecord, kNumLoads> records{};
  const int write_fails =
      run_all_loads(*cell, 0, dir, rank, /*anchor=*/true, records);
  int failures = check_local_state(*cell, records, rank) + write_fails;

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
                "max|mean_strain-E|=%.3e\n",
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
    if (!write_text(dir / ("stress_" + std::to_string(load) + ".txt"),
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
 * \brief Dispatch: the np = 1 anchor (FIXTURES_SETUP) or the np > 1
 *        comparison.
 *
 * `--anchor` is optional: the ctest wiring of this trio passes only the
 * output directory, so np = 1 IS the anchor mode. An explicit `--anchor` at
 * np > 1 is refused by run_anchor rather than mislabelling its output.
 *
 * \param argc The process' argument count (argv[1] is the output directory,
 *             argv[2], when present, must be --anchor).
 * \param argv The process' argument vector.
 * \return 0 on success, non-zero on a failure or a misuse of the modes.
 */
int run(int argc, char** argv) {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  const char* usage =
      "usage: test_m5_rank <out_dir> [--anchor]\n"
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
                   "2D y-split this test models does not apply (the gate trio "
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
    return run_anchor(dir, rank, np);
  }
  return run_default(dir, rank, np, kNy / np);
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
