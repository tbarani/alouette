// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_rank_invariance.cxx
 * \brief M4 gate trio `m4.rank_invariance_{1,2,4}`: the steady scalar cell
 *        solve is invariant under the MPI rank count -- the `eps` fields
 *        BIT-IDENTICAL across np, `lambda*` to the documented rel <= 1e-12.
 * \author Tommaso Barani
 *
 * One problem, two modes. `--anchor` is the np = 1 entry (ctest
 * FIXTURES_SETUP): it solves the pinned fixture and writes
 *
 * \verbatim
 *   <dir>/eps0.bin         the raw doubles of gradient(0), storage order
 *   <dir>/eps1.bin         the raw doubles of gradient(1), storage order
 *   <dir>/lambda_star.txt  the 3x3 effective() storage as C99 %a hexfloats
 * \endverbatim
 *
 * The default mode is the np = 2 / np = 4 entry (ctest FIXTURES_REQUIRED,
 * launched through `mpirun -x OMP_NUM_THREADS=1`): every rank runs the SAME
 * solve, writes its slab to `<dir>/slab0_<rank>.bin`, `slab1_<rank>.bin` and
 * its local y extent to `<dir>/info_<rank>.txt`; rank 0 then reassembles the
 * GLOBAL fields, verifies the reassembly's layout assumption before using it,
 * and compares. Only rank 0 decides; the verdict is broadcast so every rank
 * returns the same exit code (ctest needs one process status).
 *
 * THE PINNED PROBLEM (docs/DESIGN_M4_HOMOGENIZATION.md section 6, the
 * `m4.rank_invariance_{1,2,4}` row): Willot's 2D disk inclusion, Nx = Ny = 64,
 * Lx = Ly = 64 (h = 1), a disk of radius `64 sqrt(0.25 / pi) ~ 18.0541` cells
 * centred on grid index (32, 32), kLam1 = 1 (matrix), kLam2 = 100
 * (inclusion), unit load E = e_x, and a NOISY initial iterate (the
 * test_m4_laminate_2d helper, adapted to GLOBAL indices).
 *
 * WHY THE PLAIN SCHEME IS REQUIRED (`use_anderson = false`). Anderson's Gram
 * matrix is an MPI_SUM over ranks, so its summation order -- and therefore
 * the mixed iterate's last bits -- changes with np. Only the plain direct
 * scheme's per-cell arithmetic is rank-count-independent, which the M2
 * anchors established for this stack's transforms
 * (tests/test_m2_np_invariance.cxx: the transforms are bit-identical across
 * np). This test pins the one path whose bit-comparability is structural, not
 * incidental.
 *
 * WHY THE ITERATION COUNT IS DETERMINISTIC (the load-bearing trick). If both
 * solves could stop early, a rank-count-dependent monitor -- an MPI_Allreduce
 * -- could flip the STOPPING DECISION and the two modes would compare
 * different iterates. Solving with `eta_tol = 0.0` and `max_iter = 50
 * (kMaxIter)` removes the decision entirely: `solve()` returns true only when
 * `eta <= 0.0`, i.e. the residual is EXACTLY zero in every mode, which the
 * noisy contrast-100 solve does not reach. Every np therefore runs EXACTLY
 * kMaxIter plain iterations, and the final iterate is a deterministic
 * function of the fixture. Both modes assert `iterations() == kMaxIter`: had
 * the assumption broken, that fails loudly instead of silently comparing
 * different iterates. The per-iteration monitor's own Allreduce cannot flip a
 * decision that never happens -- and it does not feed the iterate (only the
 * stopping test and the reported `residual()`).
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
 * THE ONE NON-BIT COMPARISON. `lambda*` comes from `<J_i>`, an MPI_Allreduce;
 * a floating-point sum depends on the summation order, which is a function of
 * the rank count -- exactly the `m8.rank_invariance` precedent. It is
 * compared with the tolerance kLambdaRelTol = 1e-12 fixed by the design
 * note's gate row, printed as hexfloats on both sides, and the bound is
 * measured against the MATRIX's magnitude scale (see the `lambda*` block in
 * compare_with_anchor). The FIELDS stay byte-for-byte; nothing here loosens
 * the field comparison.
 *
 * WHY lambda* NEEDS A SCALE, MEASURED. The storage's off-diagonal entry
 * `lambda*(1,0) = <J_1^(0)>` is a STRUCTURAL zero: under the x-load the disk
 * is mirror-symmetric about y = 32, so the exact discrete solution has
 * `J_1` odd in y and `<J_1> = 0`. The computed value is a cancellation
 * residue -- measured at np=1/2/4: `0x1.6e774p-50` / `-0x1p-51` / `0x1.2p-51`
 * (~1e-15). A RELATIVE comparison of that entry compares noise to noise (rel
 * ~ 0.6-1.4 > 1e-12) even though the rank dependence is a healthy
 * `~eps * scale`. The Allreduce-order effect is absolute, so the bound is
 * applied as `|computed - reference| <= kLambdaRelTol * scale` with
 * `scale = max(1, max |reference|)` (the matrix's own magnitude). For an O(1)
 * entry that IS the relative 1e-12 comparison of the design row; for the
 * structural zero it is the same bound at the problem's scale. This is the
 * house rule -- the reference must be measured in the same bookkeeping as the
 * thing compared -- not a loosened gate: the exactly-zero stale entries still
 * gate at `kLambdaRelTol * scale`, so a physical value leaking into a stale
 * column is caught.
 *
 * SPMD. Every rank constructs the fixture and runs the same `solve()` calls;
 * file I/O is the ONLY rank-gated work. `solve()` reduces over the
 * communicator every iteration (the monitor, the mean currents), so a rank
 * that skipped it would deadlock. Do not "optimize" this by branching a
 * collective onto rank 0.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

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
/// The disk centre in INDEX space (h = 1, so the index is the coordinate).
constexpr double kDiskCentre = 32.0;
/// The disk's SQUARED radius, `r^2 = Lx Ly f / pi` for `r = 64 sqrt(f / pi)`.
constexpr double kDiskRadiusSquared = kLx * kLy * kAreaFraction / kPi;
/// Conductivity of the matrix (outside the disk).
constexpr double kLam1 = 1.0;
/// Conductivity of the inclusion (inside the disk); contrast = kLam2 / kLam1.
constexpr double kLam2 = 100.0;
/// The applied unit load: E = e_x (the design note's gate row).
constexpr std::array<double, 3> kLoad = {1.0, 0.0, 0.0};

// ---- the solve controls ----------------------------------------------------

/// Outer-iteration budget. See the file header: with eta_tol = 0.0 this IS the
/// schedule, so every np runs exactly this many iterations.
constexpr int kMaxIter = 50;
/// The convergence tolerance that disables early exit (see the file header).
constexpr double kEtaTol = 0.0;

// ---- tolerances ------------------------------------------------------------

/// Bound for lambda* across np: the MPI_Allreduce summation order, fixed by
/// the design note's `m4.rank_invariance_{1,2,4}` row. Applied against the
/// matrix's magnitude scale (see compare_with_anchor), because the storage's
/// structural-zero entries are cancellation residues whose np-dependence is
/// absolute, not a fraction of their own value -- a pure relative bound on
/// them is ill-posed (measured; see the file header). The fields are NOT
/// affected by the summation order (they are compared byte-for-byte).
constexpr double kLambdaRelTol = 1e-12;
/// Bound on `|mean(eps_i) - E_i|` in the anchor's k = 0 self-check (exact by
/// construction, so this only absorbs the summation roundoff; the exemplar's
/// value).
constexpr double kMeanGradientTol = 1e-12;

// ---- the noisy initial iterate ---------------------------------------------

/// Amplitude of the deterministic noisy initial condition (the exemplar's
/// value): large enough that the flat start is unmistakably off the answer.
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586;

// ---- file names (the two modes share <dir>) --------------------------------

/// The anchor's field dumps (raw doubles, storage order).
constexpr const char* kAnchorEps0 = "eps0.bin";
/// \copydoc kAnchorEps0
constexpr const char* kAnchorEps1 = "eps1.bin";
/// The anchor's lambda* dump: nine `%a` lines, row-major (i*3 + j) order.
constexpr const char* kAnchorLambdaStar = "lambda_star.txt";

/// The largest file this test ever reads: the global field's byte count
/// (`kNx kNy` doubles; every slab is a sub-block of it). `read_bytes` refuses
/// anything larger BEFORE allocating: a directory or a corrupt file can report
/// a bogus stream size (measured: pointing a slab name at a directory made
/// `tellg()` return a huge value and an unguarded resize aborted with
/// `std::bad_alloc` instead of a diagnosis), so the size is validated first.
constexpr std::size_t kMaxReadBytes = static_cast<std::size_t>(kNx) *
                                      static_cast<std::size_t>(kNy) *
                                      sizeof(double);

/**
 * \brief Fill the LOCAL slab of the disk fixture in GLOBAL index space.
 *
 * A cell is inclusion (kLam2) when its centre (h = 1, so the index IS the
 * coordinate) is at most the radius from (32, 32): the 25% area-fraction
 * fixture of Willot (2014), `r = 64 sqrt(0.25 / pi)`. Local row j maps to the
 * GLOBAL row `y0 + j`; filling from the local j alone would give every rank
 * the same rows -- the M2 IC bug -- and the memcmp against the np = 1 anchor
 * is what proves the mapping.
 *
 * \param lambda The voxel conductivity field (this rank's local slab).
 * \param y0     Global index of this rank's first owned row.
 */
void fill_disk(alouette::Field<double>& lambda, int y0) {
  for (int j = 0; j < lambda.extent(1); ++j) {
    const double dj = static_cast<double>(y0 + j) - kDiskCentre;
    for (int i = 0; i < lambda.extent(0); ++i) {
      const double di = static_cast<double>(i) - kDiskCentre;
      lambda.host(i, j) =
          (di * di + dj * dj <= kDiskRadiusSquared) ? kLam2 : kLam1;
    }
  }
}

/**
 * \brief Add the exemplar's deterministic noise to every axis' iterate, in
 *        GLOBAL index space.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi (y0 + j) / Ny)` with
 * A = kNoiseAmplitude (test_m4_laminate_2d.cxx's helper, with the row index
 * taken GLOBAL so the perturbation is the same function of the global cell at
 * any np). Zero mean and periodic, so it moves the iterate OFF the flat start
 * without disturbing the k = 0 bookkeeping. Call AFTER `set_applied_gradient`,
 * which resets the iterate to `eps = E` and clears the Anderson history.
 *
 * \param cell The solver; its non-const gradient(axis) views are perturbed.
 * \param y0   Global index of this rank's first owned row.
 */
void perturb_iterate(alouette::homogenization::thermal::ThermalCell& cell, int y0) {
  for (int a = 0; a < cell.d(); ++a) {
    alouette::Field<double>& eps = cell.gradient(a);
    for (int j = 0; j < eps.extent(1); ++j) {
      const double cj = std::cos(kTwoPi * static_cast<double>(y0 + j) /
                                 static_cast<double>(kNy));
      for (int i = 0; i < eps.extent(0); ++i) {
        const double si = std::sin(kTwoPi * static_cast<double>(i) /
                                   static_cast<double>(kNx));
        eps.host(i, j) += kNoiseAmplitude * si * cj;
      }
    }
  }
}

/**
 * \brief Build the pinned fixture, apply the load and the noisy iterate, run
 *        the deterministic solve, and return the solver.
 *
 * Every rank calls this with the same problem in GLOBAL index space: the
 * local slab is filled from the rank's own y block (`y0`), the load is E = e_x
 * and the solve runs the full kMaxIter budget (kEtaTol = 0.0; see the file
 * header). The returned cell owns its FFT backend and is not copyable, so it
 * is handed back by `unique_ptr`.
 *
 * \param y0       Global index of this rank's first owned row.
 * \param ny_local This rank's local y extent (the house uniform split).
 * \return The solved cell (never null; construction failures throw).
 */
std::unique_ptr<alouette::homogenization::thermal::ThermalCell> solve_fixture(int y0,
                                                              int ny_local) {
  alouette::Field<double> lambda("lambda_disk", kNx, ny_local);
  fill_disk(lambda, y0);
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  // The plain scheme is REQUIRED for bit-comparability (see the file header).
  // lambda_ref stays NaN, i.e. the D4 midpoint of the field's extremes.
  auto cell = std::make_unique<alouette::homogenization::thermal::ThermalCell>(
      grid, alouette::Runtime::mpi_comm(), lambda,
      alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
      alouette::homogenization::thermal::FaceRule::HarmonicMean,
      std::numeric_limits<double>::quiet_NaN(), /*use_anderson=*/false);
  cell->set_applied_gradient(kLoad);
  perturb_iterate(*cell, y0);
  cell->solve(kMaxIter, kEtaTol);
  return cell;
}

/**
 * \brief Check this rank's local solve invariants: the full iteration budget
 *        ran and both iterates are finite.
 *
 * The budget check is the guard on the file header's determinism argument: if
 * a solve stopped early, the comparison would no longer be between like
 * iterates. It is a rank-LOCAL diagnostic; the verdict is still rank 0's (the
 * commented SPMD argument in run_default covers how a bad local state reaches
 * rank 0's decision).
 *
 * \param cell The solved cell.
 * \param rank This process' rank, for the diagnostic line.
 * \return Number of failed local checks (0 on success).
 */
int check_local_state(const alouette::homogenization::thermal::ThermalCell& cell, int rank) {
  int fails = 0;
  if (cell.iterations() != kMaxIter) {
    std::fprintf(stderr,
                 "FAIL: rank %d: the solve ran %d iterations, expected the "
                 "full kMaxIter=%d budget. The eta_tol = 0.0 determinism "
                 "assumption of this comparison broke (the monitor reached "
                 "exactly zero); the iterates are not comparable.\n",
                 rank, cell.iterations(), kMaxIter);
    ++fails;
  }
  bool finite = true;
  for (int a = 0; a < cell.d() && finite; ++a) {
    const alouette::Field<double>& eps = cell.gradient(a);
    for (int j = 0; j < eps.extent(1) && finite; ++j) {
      for (int i = 0; i < eps.extent(0); ++i) {
        if (!std::isfinite(eps.host(i, j))) {
          std::fprintf(stderr,
                       "FAIL: rank %d: non-finite iterate value on axis %d at "
                       "(i=%d, j=%d)\n",
                       rank, a, i, j);
          finite = false;
          ++fails;
          break;
        }
      }
    }
  }
  return fails;
}

/**
 * \brief The arithmetic mean of a field's local entries.
 *
 * At np = 1 this is the global mean, which is why only the anchor may use it
 * for the k = 0 self-check (the exemplar documents the same restriction).
 *
 * \param f The field (this rank's slab).
 * \return `sum / (nx ny)` of the local entries.
 */
double mean_of(const alouette::Field<double>& f) {
  double sum = 0.0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      sum += f.host(i, j);
    }
  }
  const double n = static_cast<double>(f.extent(0)) *
                   static_cast<double>(f.extent(1));
  return sum / n;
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
      std::fprintf(stderr, "FAIL: '%s' holds a line that is not a hexfloat: "
                           "'%s'\n",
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
 * \brief `memcmp` two byte images, decoding the first difference on failure.
 *
 * This IS the field comparison of the gate: byte-for-byte, so it also pins
 * signed zeros and NaN payloads that a value comparison would let through
 * (the m8.rank_invariance precedent). The diagnostic decodes the first
 * differing byte into its double index and its (i, j), which turns "some byte
 * differs" into "row j, column i differs, and here are both values".
 *
 * \param label     The field's name for the printed line (e.g. "eps0").
 * \param computed  The reassembled global bytes from this run.
 * \param reference The anchor's bytes.
 * \return 0 when bit-identical, 1 otherwise.
 */
int compare_bytes(const char* label, const std::vector<char>& computed,
                  const std::vector<char>& reference) {
  const std::size_t n = computed.size();
  if (reference.size() != n) {
    std::fprintf(stderr,
                 "FAIL: %s: the anchor holds %zu bytes, the reassembled global "
                 "field holds %zu -- the anchor was not produced by this "
                 "fixture\n",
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
 * \brief Reassemble the GLOBAL bytes of one axis' iterate from the per-rank
 *        slab files.
 *
 * The house 2D layout is a contiguous y-split in rank order, and the slab
 * files hold each rank's own storage order (axis 0 contiguous), so
 * concatenating them IN RANK ORDER is the global field's byte image. Every
 * slab's byte count is checked against its reported y extent first: a size
 * that does not match means the assumed layout is not the one the backend
 * produced, and the function reports that instead of assembling a
 * plausible-looking wrong field.
 *
 * \param dir     The output directory holding `slab<axis>_<rank>.bin`.
 * \param axis    The iterate's axis (0 or 1), used in the file name.
 * \param np      The rank count (one slab file per rank to read).
 * \param extents Per-rank y extents from `info_<rank>.txt`, already validated
 *                by the caller (they tile kNy).
 * \param global  OUT: the reassembled global bytes, `kNx kNy sizeof(double)`.
 * \return 0 on success, 1 on a missing file or a size mismatch.
 */
int assemble_axis(const std::filesystem::path& dir, int axis, int np,
                  const std::vector<int>& extents, std::vector<char>& global) {
  const std::size_t row_bytes =
      static_cast<std::size_t>(kNx) * sizeof(double);
  const std::size_t global_bytes =
      static_cast<std::size_t>(kNx) * static_cast<std::size_t>(kNy) *
      sizeof(double);
  global.clear();
  global.reserve(global_bytes);
  for (int r = 0; r < np; ++r) {
    const std::filesystem::path path =
        dir / ("slab" + std::to_string(axis) + "_" + std::to_string(r) +
               ".bin");
    std::vector<char> slab;
    if (!read_bytes(path, kMaxReadBytes, slab)) {
      return 1;
    }
    const std::size_t expected =
        row_bytes * static_cast<std::size_t>(extents[static_cast<std::size_t>(r)]);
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
 * \brief Rank 0's whole default-mode decision: verify the layout, reassemble,
 *        compare the fields byte-for-byte and `lambda*` at `kLambdaRelTol`
 *        times the matrix's magnitude scale.
 *
 * \param dir  The output directory (anchor files and this run's slabs).
 * \param np   The rank count (how many slab/info files to read).
 * \param cell Rank 0's solved cell, for the `lambda*` comparison.
 * \return 0 when every check passed, 1 otherwise.
 */
int compare_with_anchor(const std::filesystem::path& dir, int np,
                        const alouette::homogenization::thermal::ThermalCell& cell) {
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

  // ---- 2. reassemble and compare the two fields ---------------------------
  std::vector<char> global0;
  std::vector<char> global1;
  int failures = 0;
  failures += assemble_axis(dir, 0, np, extents, global0);
  failures += assemble_axis(dir, 1, np, extents, global1);
  if (failures != 0) {
    return 1;
  }
  std::vector<char> anchor0;
  std::vector<char> anchor1;
  {
    bool anchor_ok = read_bytes(dir / kAnchorEps0, kMaxReadBytes, anchor0);
    anchor_ok = read_bytes(dir / kAnchorEps1, kMaxReadBytes, anchor1) && anchor_ok;
    if (!anchor_ok) {
      std::fprintf(stderr,
                   "  (the np=1 anchor must run first: ctest wires this mode "
                   "with FIXTURES_REQUIRED on the `--anchor` entry, and both "
                   "modes share the output directory)\n");
      return 1;
    }
  }
  failures += compare_bytes("eps0", global0, anchor0);
  failures += compare_bytes("eps1", global1, anchor1);

  // ---- 3. lambda*: the one documented non-bit comparison ------------------
  std::vector<double> reference;
  if (!read_hex_floats(dir / kAnchorLambdaStar, 9, reference)) {
    return 1;
  }
  // The magnitude the bound is measured against: the largest |value| in the
  // anchor's storage, floored at 1. For a physical entry (lambda*(0,0), the
  // series response) this is the relative 1e-12 comparison of the gate row;
  // for a structural zero it is the same bound at the problem's scale -- the
  // only well-posed form there, since comparing the residue's own vanishing
  // value would compare noise (measured: lambda*(1,0) ~ 0x1.6e774p-50 at
  // np=1, and the Allreduce-order difference is ~eps * scale, not a fraction
  // of the residue).
  double scale = 1.0;
  for (const double v : reference) {
    scale = std::max(scale, std::abs(v));
  }
  std::printf("  lambda*: effective() storage (9 entries) vs the anchor, "
              "|d| <= %g * scale with scale=%a (max(1, max|reference|)); the "
              "MPI_Allreduce summation order\n",
              kLambdaRelTol, scale);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const std::size_t k =
          static_cast<std::size_t>(i) * 3 + static_cast<std::size_t>(j);
      const double computed = cell.effective(i, j);
      const double want = reference[k];
      const double rel = std::abs(computed - want) / scale;
      const bool ok = rel <= kLambdaRelTol;
      std::printf("    lambda*[%d][%d] computed=%a reference=%a rel=%.3e %s\n",
                  i, j, computed, want, rel, ok ? "ok" : "MISMATCH");
      if (!ok) {
        ++failures;
      }
    }
  }
  return failures == 0 ? 0 : 1;
}

/**
 * \brief The mpirun side: run the same solve, dump this rank's slab, let
 *        rank 0 compare the reassembled global fields.
 *
 * \param dir      The output directory (shared with the anchor).
 * \param rank     This process' rank.
 * \param np       The communicator's size.
 * \param ny_local This rank's local y extent (the house uniform split).
 * \return The broadcast verdict: rank 0's decision, seen by every rank.
 */
int run_default(const std::filesystem::path& dir, int rank, int np,
                int ny_local) {
  auto cell = solve_fixture(rank * ny_local, ny_local);
  const int local_fails = check_local_state(*cell, rank);
  if (rank == 0) {
    std::printf("m4.rank_invariance (np=%d): plain scheme, load E=e_x, "
                "contrast %g, iterations=%d eta_final=%.6e lambda0=%.6f\n",
                np, kLam2 / kLam1, cell->iterations(), cell->residual(),
                cell->lambda0());
  }

  // Per-rank dumps: the scopes close the streams before the barrier.
  int write_fails = 0;
  {
    const std::vector<char> bytes0 = field_bytes(cell->gradient(0));
    const std::vector<char> bytes1 = field_bytes(cell->gradient(1));
    if (!write_bytes(dir / ("slab0_" + std::to_string(rank) + ".bin"), bytes0)) {
      ++write_fails;
    }
    if (!write_bytes(dir / ("slab1_" + std::to_string(rank) + ".bin"), bytes1)) {
      ++write_fails;
    }
    // The local y extent of gradient(0): rank 0 sums these over the ranks and
    // refuses to reassemble unless they tile kNy.
    if (!write_text(dir / ("info_" + std::to_string(rank) + ".txt"),
                    std::to_string(cell->gradient(0).extent(1)) + "\n")) {
      ++write_fails;
    }
  }
  // A failed write must not be swallowed: the comparison READS those files
  // back, and a stale leftover -- a previous run of this same deterministic
  // fixture at this same np is bit-identical -- would let the test pass on
  // evidence this run never produced. The count is a collective so every
  // rank's failure reaches rank 0's verdict (MPI_COMM_WORLD: what
  // Runtime::mpi_comm() returns and what the cell reduces over).
  int total_write_fails = 0;
  MPI_Allreduce(&write_fails, &total_write_fails, 1, MPI_INT, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);

  int verdict = 0;
  if (rank == 0) {
    verdict = compare_with_anchor(dir, np, *cell);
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
      std::printf("\nPASS: m4.rank_invariance (np=%d): the eps fields are "
                  "BIT-IDENTICAL to the np=1 anchor; lambda* within %g x "
                  "scale (the Allreduce summation order)\n",
                  np, kLambdaRelTol);
    } else {
      std::fprintf(stderr,
                   "FAIL: m4.rank_invariance (np=%d): the rank-invariance "
                   "comparison failed\n",
                   np);
    }
  }
  return verdict;
}

/**
 * \brief The np = 1 anchor side: solve, self-check, write the reference files.
 *
 * \param dir  The output directory (shared with the mpirun entries).
 * \param rank This process' rank.
 * \param np   The communicator's size (must be 1: this writes the np=1
 *             reference, and a multi-rank --anchor run would mislabel it).
 * \return 0 on success, 1 on a failed check or a write failure.
 */
int run_anchor(const std::filesystem::path& dir, int rank, int np) {
  if (np != 1) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: m4.rank_invariance --anchor is the np=1 anchor: it "
                   "writes the files the mpirun entries compare against, so a "
                   "multi-rank --anchor run (np=%d) would mislabel its output "
                   "as np=1. Run it without mpirun.\n",
                   np);
    }
    return 1;
  }

  auto cell = solve_fixture(0, kNy);
  int failures = check_local_state(*cell, rank);
  std::printf("  plain scheme (use_anderson=false, eta_tol=%g): iterations=%d "
              "eta_final=%.6e\n",
              kEtaTol, cell->iterations(), cell->residual());

  // k = 0 bookkeeping self-check (the exemplar's miniature m4.mean_gradient):
  // at np=1 the local mean IS the global mean, and it must equal the applied
  // load -- the Green operator leaves k = 0 alone and the driver pins it to E.
  // A dump that is not the bookkept iterate is not a reference.
  const double mean_x = mean_of(cell->gradient(0));
  const double mean_y = mean_of(cell->gradient(1));
  std::printf("  k=0 bookkeeping: <eps_0>=%.17g (E=1), <eps_1>=%.17g (E=0)\n",
              mean_x, mean_y);
  if (std::abs(mean_x - 1.0) > kMeanGradientTol) {
    std::fprintf(stderr,
                 "FAIL: the anchor's <eps_0>=%.17g differs from E_0=1 by more "
                 "than %g\n",
                 mean_x, kMeanGradientTol);
    ++failures;
  }
  if (std::abs(mean_y) > kMeanGradientTol) {
    std::fprintf(stderr,
                 "FAIL: the anchor's <eps_1>=%.17g differs from E_1=0 by more "
                 "than %g\n",
                 mean_y, kMeanGradientTol);
    ++failures;
  }

  // The reference dumps: raw doubles in the field's storage order, and the
  // 3x3 effective() storage as hexfloats. Load E = e_x fills column j = 0
  // (effective(0,0) is the series value, effective(1,0) the off-diagonal);
  // the other columns are the documented stale entries of the storage. They
  // are written and compared anyway: the file is the STORAGE, not a selection
  // of it, so a future change that leaves different stale entries behind is
  // visible instead of being filtered out by the test.
  if (!write_bytes(dir / kAnchorEps0, field_bytes(cell->gradient(0)))) {
    ++failures;
  }
  if (!write_bytes(dir / kAnchorEps1, field_bytes(cell->gradient(1)))) {
    ++failures;
  }
  std::string lambda_text;
  char line[64];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      std::snprintf(line, sizeof(line), "%a\n", cell->effective(i, j));
      lambda_text += line;
    }
  }
  if (!write_text(dir / kAnchorLambdaStar, lambda_text)) {
    ++failures;
  }

  if (failures != 0) {
    std::fprintf(stderr,
                 "FAIL: m4.rank_invariance --anchor: %d check(s) failed; the "
                 "written files are NOT a valid reference\n",
                 failures);
    return 1;
  }
  std::printf("  wrote %s, %s, %s under '%s' (fixture: Nx=Ny=%d, r=%.6f, "
              "lambda1=%g, lambda2=%g)\n",
              kAnchorEps0, kAnchorEps1, kAnchorLambdaStar, dir.c_str(), kNx,
              std::sqrt(kDiskRadiusSquared), kLam1, kLam2);
  std::printf("\nPASS: m4.rank_invariance (--anchor, np=1): the k=%d "
              "deterministic plain iterations are dumped as the reference\n",
              kMaxIter);
  return 0;
}

/**
 * \brief Dispatch: `--anchor` (np=1, FIXTURES_SETUP) or the np>1 comparison.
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
      "usage: test_m4_rank_invariance <out_dir> [--anchor]\n"
      "  <out_dir>   directory shared by the np=1 anchor and the mpirun "
      "entries\n"
      "  --anchor    np=1 only: write eps0.bin, eps1.bin, lambda_star.txt\n";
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
