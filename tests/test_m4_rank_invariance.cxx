// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_rank_invariance.cxx
 * \brief M4 check trio `m4.rank_invariance_{1,2,4}`: the steady scalar cell
 *        solve is invariant under the MPI rank count -- the `eps` fields
 *        BIT-IDENTICAL across np, `lambda*` to the documented rel <= 1e-12.
 * \author Tommaso Barani
 */
#include "alouette/core/Execution.h"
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
/// The applied unit load: E = e_x (the design note's check row).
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
/// matrix's magnitude scale (see compareWithAnchor), because the storage's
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
/// (`kNx kNy` doubles; every slab is a sub-block of it). `readBytes` refuses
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
void fillDisk(alouette::Field<double>& lambda, int y0) {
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
 * without disturbing the k = 0 bookkeeping. Call AFTER `setAppliedGradient`,
 * which resets the iterate to `eps = E` and clears the Anderson history.
 *
 * \param cell The solver; its non-const gradient(axis) views are perturbed.
 * \param y0   Global index of this rank's first owned row.
 */
void perturbIterate(alouette::homogenization::thermal::ThermalCell& cell, int y0) {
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
std::unique_ptr<alouette::homogenization::thermal::ThermalCell> solveFixture(int y0,
                                                              int ny_local) {
  alouette::Field<double> lambda("lambda_disk", kNx, ny_local);
  fillDisk(lambda, y0);
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  // The plain scheme is REQUIRED for bit-comparability (see the file header).
  // lambda_ref stays NaN, i.e. the D4 midpoint of the field's extremes.
  auto cell = std::make_unique<alouette::homogenization::thermal::ThermalCell>(
      grid, alouette::Runtime::mpiComm(), lambda,
      alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
      alouette::homogenization::thermal::FaceRule::HarmonicMean,
      std::numeric_limits<double>::quiet_NaN(), /*use_anderson=*/false);
  cell->setAppliedGradient(kLoad);
  perturbIterate(*cell, y0);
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
 * commented SPMD argument in runDefault covers how a bad local state reaches
 * rank 0's decision).
 *
 * \param cell The solved cell.
 * \param rank This process' rank, for the diagnostic line.
 * \return Number of failed local checks (0 on success).
 */
int checkLocalState(const alouette::homogenization::thermal::ThermalCell& cell, int rank) {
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
double meanOf(const alouette::Field<double>& f) {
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
 * This IS the field comparison of the check: byte-for-byte, so it also pins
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
int compareBytes(const char* label, const std::vector<char>& computed,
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
int assembleAxis(const std::filesystem::path& dir, int axis, int np,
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
    if (!readBytes(path, kMaxReadBytes, slab)) {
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
int compareWithAnchor(const std::filesystem::path& dir, int np,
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

  // ---- 2. reassemble and compare the two fields ---------------------------
  std::vector<char> global0;
  std::vector<char> global1;
  int failures = 0;
  failures += assembleAxis(dir, 0, np, extents, global0);
  failures += assembleAxis(dir, 1, np, extents, global1);
  if (failures != 0) {
    return 1;
  }
  std::vector<char> anchor0;
  std::vector<char> anchor1;
  {
    bool anchor_ok = readBytes(dir / kAnchorEps0, kMaxReadBytes, anchor0);
    anchor_ok = readBytes(dir / kAnchorEps1, kMaxReadBytes, anchor1) && anchor_ok;
    if (!anchor_ok) {
      std::fprintf(stderr,
                   "  (the np=1 anchor must run first: ctest wires this mode "
                   "with FIXTURES_REQUIRED on the `--anchor` entry, and both "
                   "modes share the output directory)\n");
      return 1;
    }
  }
  failures += compareBytes("eps0", global0, anchor0);
  failures += compareBytes("eps1", global1, anchor1);

  // ---- 3. lambda*: the one documented non-bit comparison ------------------
  std::vector<double> reference;
  if (!readHexFloats(dir / kAnchorLambdaStar, 9, reference)) {
    return 1;
  }
  // The magnitude the bound is measured against: the largest |value| in the
  // anchor's storage, floored at 1. For a physical entry (lambda*(0,0), the
  // series response) this is the relative 1e-12 comparison of the check row;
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
int runDefault(const std::filesystem::path& dir, int rank, int np,
                int ny_local) {
  auto cell = solveFixture(rank * ny_local, ny_local);
  const int local_fails = checkLocalState(*cell, rank);
  if (rank == 0) {
    std::printf("m4.rank_invariance (np=%d): plain scheme, load E=e_x, "
                "contrast %g, iterations=%d eta_final=%.6e lambda0=%.6f\n",
                np, kLam2 / kLam1, cell->iterations(), cell->residual(),
                cell->lambda0());
  }

  // Per-rank dumps: the scopes close the streams before the barrier.
  int write_fails = 0;
  {
    const std::vector<char> bytes0 = fieldBytes(cell->gradient(0));
    const std::vector<char> bytes1 = fieldBytes(cell->gradient(1));
    if (!writeBytes(dir / ("slab0_" + std::to_string(rank) + ".bin"), bytes0)) {
      ++write_fails;
    }
    if (!writeBytes(dir / ("slab1_" + std::to_string(rank) + ".bin"), bytes1)) {
      ++write_fails;
    }
    // The local y extent of gradient(0): rank 0 sums these over the ranks and
    // refuses to reassemble unless they tile kNy.
    if (!writeText(dir / ("info_" + std::to_string(rank) + ".txt"),
                    std::to_string(cell->gradient(0).extent(1)) + "\n")) {
      ++write_fails;
    }
  }
  // A failed write must not be swallowed: the comparison READS those files
  // back, and a stale leftover -- a previous run of this same deterministic
  // fixture at this same np is bit-identical -- would let the test pass on
  // evidence this run never produced. The count is a collective so every
  // rank's failure reaches rank 0's verdict (MPI_COMM_WORLD: what
  // Runtime::mpiComm() returns and what the cell reduces over).
  int total_write_fails = 0;
  MPI_Allreduce(&write_fails, &total_write_fails, 1, MPI_INT, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);

  int verdict = 0;
  if (rank == 0) {
    verdict = compareWithAnchor(dir, np, *cell);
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
int runAnchor(const std::filesystem::path& dir, int rank, int np) {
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

  auto cell = solveFixture(0, kNy);
  int failures = checkLocalState(*cell, rank);
  std::printf("  plain scheme (use_anderson=false, eta_tol=%g): iterations=%d "
              "eta_final=%.6e\n",
              kEtaTol, cell->iterations(), cell->residual());

  // k = 0 bookkeeping self-check (the exemplar's miniature m4.mean_gradient):
  // at np=1 the local mean IS the global mean, and it must equal the applied
  // load -- the Green operator leaves k = 0 alone and the driver pins it to E.
  // A dump that is not the bookkept iterate is not a reference.
  const double mean_x = meanOf(cell->gradient(0));
  const double mean_y = meanOf(cell->gradient(1));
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
  if (!writeBytes(dir / kAnchorEps0, fieldBytes(cell->gradient(0)))) {
    ++failures;
  }
  if (!writeBytes(dir / kAnchorEps1, fieldBytes(cell->gradient(1)))) {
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
  if (!writeText(dir / kAnchorLambdaStar, lambda_text)) {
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
 * \brief Time a normal load across four equal layers with known series conductivity.
 * \param volume Select the 3D z split rather than the 2D y split.
 * \param device Run single-GPU device execution (`ExecutionKind::Device`).
 * \param rank World rank.
 * \param np World size.
 * \return Zero if every repeated solve converges to the harmonic mean.
 */
int scaleLaminate(bool volume, bool device, int rank, int np) {
  constexpr std::array conductivity{1.0, 4.0, 10.0, 100.0};
  constexpr double expected = 4.0 / (1.0 + 0.25 + 0.1 + 0.01);
  constexpr double tolerance = 1e-10;
  constexpr int max_iterations = 2000;
  if (device) {
    if (!alouette::deviceExecutionCompiled()) {
      if (rank == 0) {
        std::fprintf(stderr, "FAIL: --device requested on a build without GPU support\n");
      }
      return 1;
    }
    if (np != 1) {
      if (rank == 0) {
        std::fprintf(stderr, "FAIL: --device scaling mode is single-GPU (np=1) only; got np=%d\n",
                     np);
      }
      return 1;
    }
  }
  const int edge = volume ? 64 : 256;
  if (edge % np != 0) {
    if (rank == 0) std::fprintf(stderr, "rank count must divide %d\n", edge);
    return 1;
  }
  const int slab = edge / np;
  const int axis = volume ? 2 : 1;
  const double length = edge;
  const alouette::SpectralGrid grid(edge, edge, volume ? edge : 1, length, length,
                                    volume ? length : 1.0);
  alouette::Field<double> lambda("laminate", edge, volume ? edge : slab, volume ? slab : 1);
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      const int plane = rank * slab + (volume ? k : j);
      const double value = conductivity[plane * conductivity.size() / edge];
      for (int i = 0; i < edge; ++i) lambda.host(i, j, k) = value;
    }
  }
  std::unique_ptr<alouette::Field<double>> lambda_device;
  if (device) {
    lambda_device = std::make_unique<alouette::Field<double>>(
        "laminate_device", edge, volume ? edge : slab, volume ? slab : 1,
        alouette::FieldResidency::Device);
    lambda_device->copyFrom(lambda);
  }
  const alouette::Field<double>& lambda_in = device ? *lambda_device : lambda;
  const alouette::ExecutionKind exec =
      device ? alouette::ExecutionKind::Device : alouette::ExecutionKind::Host;
  alouette::homogenization::thermal::ThermalCell cell(
      grid, alouette::Runtime::mpiComm(), lambda_in,
      alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
      alouette::homogenization::thermal::FaceRule::HarmonicMean,
      std::numeric_limits<double>::quiet_NaN(), true,
      alouette::FftKind::R2C, exec);
  std::array<double, 3> load{};
  load[axis] = 1.0;
  for (int sample = 0; sample < 5; ++sample) {
    cell.setAppliedGradient(load);
    const alouette::FieldTransfers transfers_before = alouette::fieldTransfers();
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const bool converged = cell.solve(max_iterations, tolerance);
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
    const double result = cell.effective(axis, axis);
    if (rank == 0)
      std::printf("LAMINATE %d %d %.9f %d %.9e %.17g\n", np, sample, slowest,
                  cell.iterations(), cell.residual(), result);
    if (!converged || !std::isfinite(result) || std::abs(result - expected) > 1e-8 * expected)
      return 1;
  }
  if (device && rank == 0) {
    const alouette::FieldStorageBytes mem = alouette::fieldStorageBytes();
    std::printf("DEVICE_MEM field_dev=%zu field_host=%zu field_stage=%zu\n",
                mem.device, mem.host, mem.staging);
  }
  return 0;
}

/**
 * \brief Dispatch the anchor, comparison or optional laminate timing modes.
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
    const bool volume = std::strcmp(argv[1], "--scale-3d") == 0;
    const bool device = (argc == 3 && std::strcmp(argv[2], "--device") == 0);
    if (argc > 3 || (argc == 3 && !device)) {
      if (rank == 0) {
        std::fprintf(stderr, "usage: test_m4_rank_invariance --scale-2d|--scale-3d [--device]\n");
      }
      return 1;
    }
    return scaleLaminate(volume, device, rank, np);
  }

  const char* usage =
      "usage: test_m4_rank_invariance <out_dir> [--anchor]\n"
      "       test_m4_rank_invariance --scale-2d|--scale-3d [--device]\n"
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
