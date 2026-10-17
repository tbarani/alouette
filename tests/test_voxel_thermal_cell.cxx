// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_voxel_thermal_cell.cxx
 * \brief Voxel gate `voxel.thermal_cell`: the WHOLE Mérope input pipeline's
 *        values -- hand-authored file bytes -> read_structure -> PhaseMap ->
 *        fill_local -> ThermalCell -> the pinned analytic answers of the m4
 *        gates.
 * \author Tommaso Barani
 *
 * The authority is docs/DESIGN_VOXEL_INPUT.md; this file implements the
 * `voxel.thermal_cell` row of its section 5. Section 5's rule (b) shapes
 * everything here and is worth restating because it looks like a weakness and
 * is a deliberate boundary: THIS IS A VALUE/SEMANTICS GATE, NOT AN ASSEMBLY
 * GATE. The voxel-aligned laminate's exact answers are invariant under any
 * translation of its layers (and the fixture is y-invariant), so a slab-offset
 * bug in fill_local is INVISIBLE to this gate BY DESIGN -- the offset teeth
 * live entirely in the fill-level memcmp gates (`voxel.fill_local`,
 * `voxel.fill_local_mpi`). What is proved HERE is that the chain transmits the
 * VALUES: the file bytes, the reader's dims/spacing/payload decode, the
 * Coeffs.txt line-i-is-phase-i contract, the map-free real path, and the cell
 * solve's effective conductivity against references that are defensible
 * without the solver (the exact discrete laminate limits).
 *
 * NOISY-ITERATE DISCIPLINE, inherited from test_m4_laminate_2d.cxx (its
 * header, lines 29-33, and its `load_solve_noisy` helper): the parallel
 * laminate's exact solution is eps = E, so a clean start sits ON the answer
 * and that half of the gate would pass vacuously. The noise is written AFTER
 * set_applied_gradient, which resets the iterate to eps = E and clears the
 * Anderson history.
 *
 * FIXTURE PROVENANCE. Every file this gate reads is authored IN-TEST, to the
 * byte level, from the format specification of docs/DESIGN_VOXEL_INPUT.md
 * section 2, which was extracted from Mérope's source (GitHub MarcJos/Merope,
 * commit 6aaaa00):
 *   - header layout: VTKStream.cxx:13-21 (BINARY is hardwired by the writer),
 *     :15-19 (an arbitrary title line), :55 (DIMENSIONS are NODE counts,
 *     voxels + 1), :56 (ORIGIN literally "ORIGIN  0. 0. 0."), :57 (SPACING at
 *     the default ostream precision), :66 (CELL_DATA = the VOXEL count);
 *     VTK_adapter.ixx:14-25 (the dtype tokens "unsigned_short" / "double");
 *     LOOKUP_TABLE required, any table name accepted (VTKRead.cxx:128-132);
 *   - the 2D z-rule: the 2D printer delegates to the 3D one with nz = 0
 *     (VTKStream.cxx:47-50), so a 2D file carries DIMENSIONS nx+1 ny+1 1;
 *   - payload order: file position p -> (x = p mod nx, y = (p/nx) mod ny),
 *     x-fastest C order (section 2.3) -- exactly a Field's layout, so no
 *     transpose; BINARY payloads are BIG-ENDIAN (VTKStream.ixx:30-95) and
 *     start at the byte after the LOOKUP_TABLE line's newline
 *     (VTK_adapter.ixx:59-60);
 *   - Coeffs.txt: what `printCoeffs` writes (VTK_adapter.ixx:78-84), one
 *     number per line, line i (0-based) = the coefficient of phase i -- the
 *     AMITEX contract.
 *
 * CASES (all serial; the reader is MPI-free by design note D1 and this gate
 * is registered np = 1):
 *   1. the two-layer 50/50 laminate (the test_m4_laminate_2d.cxx fixture:
 *      kNx = kNy = 64, h = 1, split at i = 32, kLam1 = 1 with lam2 in
 *      {10, 1000}) through the FILE path, BOTH directions, against the SAME
 *      pinned analytic values and the SAME pre-registered 1e-8 margin:
 *      series (load normal to the layers) = the voxel harmonic mean
 *      2 lam1 lam2 / (lam1 + lam2); parallel = the arithmetic mean
 *      (lam1 + lam2) / 2.
 *   2. the test_m4_hs_bounds_2d.cxx disk raster (nominal 25 % AREA fraction,
 *      radius r = L sqrt(0.25/pi), raster (i-32)^2 + (j-32)^2 <= r^2) through
 *      the file path; lambda*_xx must lie inside the d = 2
 *      Hashin--Shtrikman bounds evaluated at the MEASURED voxel fraction
 *      counted from the payload (the m4 gate's rule: the nominal 0.25 is a
 *      microstructure the discrete grid does not have).
 *   3. the real-valued path: a small double-SCALARS file whose payload IS the
 *      conductivity field (what Mérope's apply_coefficients bakes per phase
 *      before printing), read and filled through the MAP-FREE overload; the
 *      same 50/50 laminate baked with SPACING 2, so the grid L = n*dx can
 *      only have come from the file, checked against the same analytic series
 *      limit.
 *
 * The negative control for an unmapped id through fill_local is deliberately
 * NOT duplicated here: it belongs to the fill gates (design note D2 and the
 * `voxel.phase_map` row), and a second copy would only be a second thing to
 * keep in sync.
 *
 * argv: `test_voxel_thermal_cell [out_dir]`, out_dir defaulting to
 * `out_voxel_thermal_cell` (gitignored: the `out_*` glob). The fixtures are
 * written there on every run; nothing is read from the source tree.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/voxel.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gold.h"

namespace {

// ----------------------------------------------------------- fixture values

/// Cells along x of the two 64-grid fixtures (the m4 gates' kNx).
constexpr int kNx = 64;
/// Cells along y of the two 64-grid fixtures (the m4 gates' kNy).
constexpr int kNy = 64;
/// The m4 fixtures' domain length along x at h = 1 (the file's SPACING is 1).
constexpr double kLx = 64.0;
/// The m4 fixtures' domain length along y.
constexpr double kLy = 64.0;

/// The two-layer laminate's interface: the split at i = kNx/2 is a 50/50
/// volume fraction (test_m4_laminate_2d.cxx's kTwoLayerSplit).
constexpr int kTwoLayerSplit = kNx / 2;
/// The first layer's conductivity (test_m4_laminate_2d.cxx's kLam1).
constexpr double kLam1 = 1.0;
/// The tested second-layer conductivities (the m4 fixture's two contrasts).
constexpr int kTwoLayerCount = 2;
constexpr double kTwoLayerLam2[kTwoLayerCount] = {10.0, 1000.0};

/// The m4 laminate gate's pre-registered solve controls, inherited verbatim
/// (docs/DESIGN_M4_HOMOGENIZATION.md section 6, the m4.laminate_2d row; the
/// voxel.thermal_cell row inherits them: "same discrete answer, same solver").
constexpr double kEtaTol = 1e-10;
constexpr int kMaxIter = 2000;
/// The pre-registered relative GOLD margin. The discrete laminate answer is
/// exact once the faces carry the harmonic mean, so only the solve tolerance
/// and the mean-current summation remain (the m4 gate's own justification).
constexpr double kRelTol = 1e-8;

/// The m4.hs_bounds_2d pre-registered solve controls (its section 6 row).
constexpr double kHsEtaTol = 1e-8;
constexpr int kHsMaxIter = 20000;
/// The m4.hs_bounds_2d interval slack: `lo (1 - slack) <= v <= hi (1 +
/// slack)`.
constexpr double kBoundsSlack = 1e-9;

/// The m4.hs_bounds_2d disk fixture: a nominal 25 % AREA fraction centred at
/// the voxel (32, 32), `pi r^2 / L^2 = 0.25` -> `r^2 = L^2 0.25 / pi`, the
/// raster `(i - 32)^2 + (j - 32)^2 <= r^2`. Squared, so the rasteriser needs
/// no sqrt and this stays constexpr (std::sqrt is not constexpr in C++20).
constexpr double kNominalFraction = 0.25;
/// The disk centre's x voxel index.
constexpr int kCenterX = 32;
/// The disk centre's y voxel index.
constexpr int kCenterY = 32;
/// Pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;
constexpr double kRadiusSquared = kLx * kLx * kNominalFraction / kPi;
/// The measured inclusion count test_m4_hs_bounds_2d.cxx prints for this
/// raster (1033 of 4096; f2 = 0.252197265625). Pinned so a mistyped raster in
/// THIS file cannot silently substitute a different disk: the bounds adapt to
/// the measured fraction, so without this pin a wrong raster would still
/// "pass" the containment check.
constexpr int kDiskInclusionCount = 1033;
/// The disk file's inclusion conductivity (the m4 gate's first contrast).
constexpr double kHsLam2 = 10.0;

/// CASE 3 (the real-valued path): a small laminate, 16 x 16 voxels, with
/// SPACING 2 so the grid it is solved on can only come from the file
/// (L = n*dx = 32, not the h = 1 of every other fixture here). The analytic
/// series limit is pitch-free: doubling h doubles every bond's resistance and
/// it cancels in `N h / Sum(h / lambda_layer)`.
constexpr int kRealNx = 16;
constexpr int kRealNy = 16;
constexpr double kRealDx = 2.0;
constexpr double kRealDy = 2.0;
/// The real laminate's 50/50 interface.
constexpr int kRealSplit = kRealNx / 2;
/// The real laminate's second-layer conductivity (the m4 first contrast).
constexpr double kRealLam2 = 10.0;

/// Amplitude of the deterministic noisy initial condition (identical to the
/// m4 gates', so the vacuous-start discipline is the same one).
constexpr double kNoiseAmplitude = 0.3;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586;

static_assert(kNx == kNy && kLx == kLy,
              "the disk's area fraction assumes a square cell, so the radius "
              "is defined by one length and one plane of cells");
static_assert(kRealNx == kRealNy, "the real laminate fixture is square");
static_assert(kLx == static_cast<double>(kNx),
              "the m4 fixtures are h = 1: the authored SPACING is 1 and "
              "L = n*dx must reproduce kLx");

// ---------------------------------------------------------------- helpers

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every NUMERIC check in this test goes through gold::check / check_le /
 * record (computed AND reference printed); this helper carries the exact
 * structural conditions that have no scalar reference (dims, spacing, id and
 * value histograms, "the solve converged").
 *
 * \param ok   The condition under test.
 * \param what Human-readable description of the condition.
 * \return 0 if the check passed, 1 otherwise, so callers can sum failures.
 */
static int check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
  }
  return 0;
}

/**
 * \brief The header of a 2D Mérope/VTK-legacy structured-points file.
 *
 * Byte-level per this file's provenance block: DIMENSIONS are NODE counts
 * (voxels + 1), the 2D printer's z entry is its nz + 1 = 1, ORIGIN is written
 * as Mérope's writer writes it (two spaces; the reader tokenizes, so the
 * space count is fidelity, not contract), SPACING uses the default ostream
 * precision, and the payload boundary is the LOOKUP_TABLE line's newline. The
 * z pitch is 1: alouette's 2D convention is a single plane with Lz = 1, and
 * this gate asserts both on read.
 *
 * \param title       The arbitrary title line (VTKStream.cxx:15-19).
 * \param nx          The structure's VOXEL count along x.
 * \param ny          The structure's VOXEL count along y.
 * \param dx          The x pitch (SPACING), written at default precision.
 * \param dy          The y pitch.
 * \param scalar_name The SCALARS name (carried, never interpreted: D5).
 * \param dtype       "unsigned_short" or "double" (the writer's set, 2.4).
 * \return The header text, ending in the newline that starts the payload.
 */
static std::string structure_header(const char* title, int nx, int ny,
                                    double dx, double dy,
                                    const char* scalar_name,
                                    const char* dtype) {
  std::ostringstream out;
  out << "# vtk DataFile Version 4.0\n";
  out << title << "\n";
  out << "BINARY\n";
  out << "DATASET STRUCTURED_POINTS\n";
  out << "DIMENSIONS " << (nx + 1) << ' ' << (ny + 1) << " 1\n";
  out << "ORIGIN  0. 0. 0.\n";
  out << "SPACING " << dx << ' ' << dy << " 1\n";
  out << "CELL_DATA " << (nx * ny) << "\n";
  out << "SCALARS " << scalar_name << ' ' << dtype << "\n";
  out << "LOOKUP_TABLE default\n";
  return out.str();
}

/**
 * \brief Write `<header><payload>` as a binary file, truncating.
 *
 * \param path    The file to write.
 * \param header  The ASCII header (see structure_header).
 * \param payload The raw payload bytes (see the big_endian overloads).
 * \return true on success; the path and the byte counts are printed either
 *         way, so the authored fixture is visible in the log.
 */
static bool write_structure_file(const std::filesystem::path& path,
                                 const std::string& header,
                                 const std::vector<char>& payload) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    std::fprintf(stderr, "FAIL: cannot open '%s' for writing\n",
                 path.string().c_str());
    return false;
  }
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  out.close();
  if (!out) {
    std::fprintf(stderr, "FAIL: writing '%s' failed\n", path.string().c_str());
    return false;
  }
  std::printf("   authored %s (header %zu B + payload %zu B, BINARY, "
              "big-endian)\n",
              path.string().c_str(), header.size(), payload.size());
  return true;
}

/**
 * \brief The big-endian uint16 payload a VTK-legacy BINARY file carries.
 *
 * \param ids The ids in x-fastest C order (position p -> (p mod nx, p/nx)).
 * \return The 2-bytes-per-id payload, most significant byte first.
 */
static std::vector<char> big_endian(const std::vector<std::uint16_t>& ids) {
  std::vector<char> bytes;
  bytes.reserve(ids.size() * 2);
  for (const std::uint16_t id : ids) {
    bytes.push_back(static_cast<char>((id >> 8) & 0xFFu));
    bytes.push_back(static_cast<char>(id & 0xFFu));
  }
  return bytes;
}

/**
 * \brief The big-endian IEEE-754 binary64 payload (VTK legacy BINARY doubles).
 *
 * The bit pattern is extracted with memcpy (host-endianness-independent) and
 * emitted most significant byte first, so the file is identical on any host.
 *
 * \param values The values in x-fastest C order.
 * \return The 8-bytes-per-value payload.
 */
static std::vector<char> big_endian(const std::vector<double>& values) {
  static_assert(sizeof(double) == 8, "VTK legacy double is IEEE-754 binary64");
  std::vector<char> bytes;
  bytes.reserve(values.size() * 8);
  for (const double v : values) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    for (int shift = 56; shift >= 0; shift -= 8) {
      bytes.push_back(static_cast<char>((bits >> shift) & 0xFFu));
    }
  }
  return bytes;
}

/**
 * \brief Write a Mérope Coeffs.txt: one number per line, line i = phase i.
 *
 * The default ostream formatting matches the printer's
 * (VTK_adapter.ixx:78-84); the values here are exact integers, so every
 * representation round-trips.
 *
 * \param path    The file to write.
 * \param lambdas The coefficient of phase 0, phase 1, ... in order.
 * \return true on success; the path is printed so the map is visible.
 */
static bool write_coeffs(const std::filesystem::path& path,
                         const std::vector<double>& lambdas) {
  std::ostringstream text;
  for (const double v : lambdas) {
    text << v << "\n";
  }
  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    std::fprintf(stderr, "FAIL: cannot open '%s' for writing\n",
                 path.string().c_str());
    return false;
  }
  out << text.str();
  out.close();
  if (!out) {
    std::fprintf(stderr, "FAIL: writing '%s' failed\n", path.string().c_str());
    return false;
  }
  std::printf("   authored %s (Coeffs.txt, %zu phases, line i = phase i)\n",
              path.string().c_str(), lambdas.size());
  return true;
}

/**
 * \brief Count the field's voxels exactly equal to `value`.
 *
 * Exact equality is the right comparison on both paths: the fixture values
 * are exact integers and the reader is bit-preserving for double SCALARS
 * (design note section 2.4), so any inequality means wrong file content, not
 * round-off.
 *
 * \param f     The field (a local slab; at np = 1 the whole grid).
 * \param value The fixture value to count.
 * \return The number of voxels equal to `value`.
 */
static int count_equal(const alouette::Field<double>& f, double value) {
  int n = 0;
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      if (f.host(i, j) == value) {
        ++n;
      }
    }
  }
  return n;
}

/**
 * \brief Add the deterministic noisy perturbation to every axis' iterate.
 *
 * `gradient(a).host(i,j) += A sin(2 pi i / Nx) cos(2 pi j / Ny)` with
 * A = kNoiseAmplitude and Nx/Ny the field's OWN extents (the m4 gates use
 * their compile-time constants; this gate has three fixture sizes, and the
 * extents keep the perturbation periodic and zero-mean in each). Call AFTER
 * set_applied_gradient, which resets the iterate to eps = E and clears the
 * Anderson history.
 *
 * \param cell The solver; its non-const gradient(axis) views are perturbed.
 */
static void perturb_iterate(alouette::homogenization::thermal::ThermalCell& cell) {
  for (int a = 0; a < cell.d(); ++a) {
    alouette::Field<double>& eps = cell.gradient(a);
    const int nx = eps.extent(0);
    const int ny = eps.extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        eps.host(i, j) +=
            kNoiseAmplitude *
            std::sin(kTwoPi * static_cast<double>(i) /
                     static_cast<double>(nx)) *
            std::cos(kTwoPi * static_cast<double>(j) /
                     static_cast<double>(ny));
      }
    }
  }
}

/**
 * \brief Apply a unit load, perturb the iterate, and solve to tolerance.
 *
 * Order matters: set_applied_gradient resets eps to E and clears the Anderson
 * history, so the noise must follow it. The noisy start is what forces the
 * iteration to FIND the solution -- a clean start on the parallel load would
 * sit on eps = E and pass vacuously (design note section 6).
 *
 * \param cell     The solver (constructed; the load's column is written here).
 * \param E        The applied unit load.
 * \param label    Case label for the printed line and failure messages.
 * \param max_iter The fixture's pre-registered iteration budget.
 * \param eta_tol  The fixture's pre-registered monitor tolerance.
 * \return Number of failed checks (0 on a converged solve that iterated).
 */
static int load_solve_noisy(alouette::homogenization::thermal::ThermalCell& cell,
                            const std::array<double, 3>& E, const char* label,
                            int max_iter, double eta_tol) {
  cell.set_applied_gradient(E);
  perturb_iterate(cell);
  const bool converged = cell.solve(max_iter, eta_tol);
  std::printf("   %-24s iterations=%-5d eta=%.3e converged=%s\n", label,
              cell.iterations(), cell.residual(), converged ? "yes" : "no");
  int fails = 0;
  fails += check(converged, (std::string(label) +
                             ": solve() must converge from the noisy iterate")
                                .c_str());
  fails += check(cell.iterations() >= 1,
                 (std::string(label) +
                  ": the noisy start must force at least one iteration")
                     .c_str());
  return fails;
}

/**
 * \brief Build the 2D spectral grid the file describes: L = n*dx per axis.
 *
 * Design note section 3: "the grid is built from the file", with the
 * reconstruction asserted. The 2D constructor's own convention is Nz = 1,
 * Lz = 1, so a file whose nz*dz is not 1 is not representable by it; the gate
 * makes that loud here rather than solving on a silently wrong box.
 *
 * \param s     The structure (already read).
 * \param fails Failure counter, incremented on a bad z-rule.
 * \return The grid (Nx = s.nx, Ny = s.ny, Lx = s.nx*s.dx, Ly = s.ny*s.dy).
 */
static alouette::SpectralGrid grid_from_structure(
    const alouette::voxel::VoxelStructure& s, int& fails) {
  fails += check(s.nz == 1 && s.dz == 1.0,
                 "the 2D grid is a single plane with Lz = 1: the file's "
                 "nz*dz must be 1");
  return alouette::SpectralGrid(s.nx, s.ny, static_cast<double>(s.nx) * s.dx,
                                static_cast<double>(s.ny) * s.dy);
}

/**
 * \brief The Hashin--Shtrikman interval of a two-phase mixture (section 3(e)).
 *
 * The same shape as test_m4_hs_bounds_2d.cxx's `HsBounds`: the two bounds
 * travel together so a caller cannot silently swap them.
 */
struct HsBounds {
  double minus;  ///< The lower bound.
  double plus;   ///< The upper bound.
};

/**
 * \brief The Hashin--Shtrikman bounds of a two-phase mixture in `d`
 *        dimensions (design note section 3(e)).
 *
 * Transcribed verbatim from test_m4_hs_bounds_2d.cxx (its evaluator, lines
 * 188-194), which is the design note's formula. That gate carries the
 * evaluator's own unit asserts (at d = 1 both bounds collapse to the harmonic
 * mean; as d grows they widen towards the arithmetic mean) -- they pin the
 * evaluator, and are deliberately not duplicated here.
 *
 * \verbatim
 * lam_minus = lam1 + f2 / ( 1/(lam2-lam1) + f1/(d*lam1) )
 * lam_plus  = lam2 + f1 / ( 1/(lam1-lam2) + f2/(d*lam2) )
 * \endverbatim
 *
 * The formulae require `lam1 < lam2` (the lower bound coats the matrix with
 * the worse conductor), and they widen with `d`, which is the dimension trap:
 * a 2D fixture MUST be evaluated at d = 2.
 *
 * \param lam1 The matrix conductivity (the smaller of the two).
 * \param lam2 The inclusion conductivity (the larger of the two).
 * \param f1   The matrix volume fraction.
 * \param f2   The inclusion volume fraction (`f1 + f2 = 1`).
 * \param d    The dimension the fixture lives in: 2 here.
 * \return The `(minus, plus)` interval, with `minus <= plus`.
 */
static HsBounds hs_bounds(double lam1, double lam2, double f1, double f2,
                          double d) {
  HsBounds bounds;
  bounds.minus = lam1 + f2 / (1.0 / (lam2 - lam1) + f1 / (d * lam1));
  bounds.plus = lam2 + f1 / (1.0 / (lam1 - lam2) + f2 / (d * lam2));
  return bounds;
}

// ------------------------------------------------------------------ cases

/**
 * \brief CASE 1: the m4 two-layer laminate through the whole file pipeline.
 *
 * ONE hand-authored structure file and one Coeffs.txt PER CONTRAST: the same
 * ids, a different phase -> lambda map, so the map's line-i-is-phase-i
 * contract is exercised as meaning assignment rather than as a value copy
 * (ids are opaque, design note section 2.7).
 *
 * \param dir The output directory the fixtures are authored into.
 * \return Number of failed checks.
 */
static int run_laminate_case(const std::filesystem::path& dir) {
  int fails = 0;
  std::printf("\n-- CASE 1: the two-layer laminate through the file path "
              "(design note section 5, row voxel.thermal_cell)\n");

  // The geometry as ids: phase 0 (the m4 fixture's kLam1) for i < 32, phase 1
  // for i >= 32, written in the payload order p -> (x = p mod 64, y = p/64).
  std::vector<std::uint16_t> ids(static_cast<std::size_t>(kNx) * kNy);
  for (int j = 0; j < kNy; ++j) {
    for (int i = 0; i < kNx; ++i) {
      ids[static_cast<std::size_t>(i) + static_cast<std::size_t>(kNx) * j] =
          (i < kTwoLayerSplit) ? 0u : 1u;
    }
  }
  const std::filesystem::path structure_path = dir / "laminate_2d.vtk";
  if (!write_structure_file(
          structure_path,
          structure_header("alouette voxel.thermal_cell: two-layer laminate",
                           kNx, kNy, 1.0, 1.0, "MaterialId", "unsigned_short"),
          big_endian(ids))) {
    return 1;
  }

  // Read it back through the public API and check what the solve depends on.
  const alouette::voxel::VoxelStructure s =
      alouette::voxel::read_structure(structure_path.string());
  const std::size_t id0 = static_cast<std::size_t>(
      std::count(s.ids.begin(), s.ids.end(), static_cast<std::uint16_t>(0)));
  const std::size_t id1 = static_cast<std::size_t>(
      std::count(s.ids.begin(), s.ids.end(), static_cast<std::uint16_t>(1)));
  std::printf("   read back: dims (VOXELS) %d x %d x %d, SPACING "
              "(%.17g, %.17g, %.17g), SCALARS '%s', %zu ids (phase0=%zu, "
              "phase1=%zu)\n",
              s.nx, s.ny, s.nz, s.dx, s.dy, s.dz, s.scalar_name.c_str(),
              s.voxel_count(), id0, id1);
  fails += check(s.nx == kNx && s.ny == kNy && s.nz == 1,
                 "CASE 1: the file's voxel dims must be 64 x 64 x 1");
  fails += check(s.dx == 1.0 && s.dy == 1.0 && s.dz == 1.0,
                 "CASE 1: SPACING must be (1, 1, 1): the m4 fixture's h = 1");
  fails += check(s.scalar_name == "MaterialId",
                 "CASE 1: the fixture announces MaterialId (the Merope "
                 "default)");
  fails += check(s.integral && s.values.empty(),
                 "CASE 1: unsigned_short SCALARS read as the integral path");
  fails += check(id0 == 2048 && id1 == 2048,
                 "CASE 1: the payload is a 50/50 two-phase laminate");

  const alouette::SpectralGrid grid = grid_from_structure(s, fails);
  fails += check(grid.Lx == kLx && grid.Ly == kLy,
                 "CASE 1: L = n*dx must reproduce the m4 fixture's h = 1 grid "
                 "(L = 64)");
  std::printf("   grid from the file: Lx = %d * %.17g = %.17g, Ly = %.17g "
              "(the m4 fixture is 64 x 64 at h = 1)\n",
              s.nx, s.dx, grid.Lx, grid.Ly);

  for (int c = 0; c < kTwoLayerCount; ++c) {
    const double lam2 = kTwoLayerLam2[c];

    // The phase map: line i = phase i, one Coeffs.txt per contrast.
    char coeffs_name[64];
    std::snprintf(coeffs_name, sizeof(coeffs_name), "laminate_coeffs_x%g.txt",
                  lam2);
    const std::filesystem::path coeffs_path = dir / coeffs_name;
    if (!write_coeffs(coeffs_path, {kLam1, lam2})) {
      return 1;
    }
    const alouette::voxel::PhaseMap map =
        alouette::voxel::PhaseMap::from_coeffs(coeffs_path.string());
    fails += check(map.size() == 2 && map.covers(0) && map.covers(1),
                   "CASE 1: Coeffs.txt must define phases 0 and 1");

    // Fill the full box: at np = 1 the field IS the structure's whole grid,
    // which is how the m4 gates build their lambda field.
    alouette::Field<double> lambda("lambda_laminate", s.nx, s.ny);
    alouette::voxel::fill_local(s, map, 0, 0, 0, lambda);

    const int n_lam1 = count_equal(lambda, kLam1);
    const int n_lam2 = count_equal(lambda, lam2);
    std::printf("   filled field: %d voxels at phase-0 lambda=%g, %d at "
                "phase-1 lambda=%g (total %d)\n",
                n_lam1, kLam1, n_lam2, lam2, kNx * kNy);
    fails += check(n_lam1 == 2048 && n_lam2 == 2048,
                   "CASE 1: the map must place each phase's value on exactly "
                   "half the voxels");

    // The pre-registered analytic references (test_m4_laminate_2d.cxx): the
    // exact discrete answers once the faces carry the harmonic mean.
    const double ref_harmonic = 2.0 * kLam1 * lam2 / (kLam1 + lam2);
    const double ref_arithmetic = 0.5 * (kLam1 + lam2);
    std::printf("\n-- lam2 = %g, 50/50 split at i = %d (h = 1, np = 1)\n",
                lam2, kTwoLayerSplit);
    std::printf("   analytic references: harmonic=%.17g arithmetic=%.17g\n",
                ref_harmonic, ref_arithmetic);

    alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                        lambda);

    char tag[64];
    std::snprintf(tag, sizeof(tag), "voxel.lam2x%g", lam2);

    // SERIES: layers normal to x, load along x -> the harmonic mean.
    fails += load_solve_noisy(cell, {1.0, 0.0, 0.0},
                              (std::string(tag) + " series").c_str(), kMaxIter,
                              kEtaTol);
    fails += gold::check((std::string(tag) + ".series_lamxx").c_str(),
                         cell.effective(0, 0), ref_harmonic, kRelTol);

    // PARALLEL: layers tangent to the load, load along y -> the arithmetic
    // mean. eps = E is the exact solution here, so the noisy start is what
    // makes this half non-vacuous (design note section 6).
    fails += load_solve_noisy(cell, {0.0, 1.0, 0.0},
                              (std::string(tag) + " parallel").c_str(),
                              kMaxIter, kEtaTol);
    fails += gold::check((std::string(tag) + ".parallel_lamyy").c_str(),
                         cell.effective(1, 1), ref_arithmetic, kRelTol);
  }
  return fails;
}

/**
 * \brief CASE 2: the m4 disk raster through the file path, against the 2D
 *        Hashin--Shtrikman bounds at the MEASURED voxel fraction.
 *
 * The raster expression, nominal fraction and centre are
 * test_m4_hs_bounds_2d.cxx's, so the geometry is that gate's disk; the ids
 * are opaque and the Coeffs.txt assigns the contrast. The bounds are evaluated
 * at the fraction COUNTED FROM THE PAYLOAD -- the nominal 0.25 would test the
 * solve against a microstructure the grid does not have (the m4 gate's rule).
 *
 * \param dir The output directory the fixtures are authored into.
 * \return Number of failed checks.
 */
static int run_disk_case(const std::filesystem::path& dir) {
  int fails = 0;
  std::printf("\n-- CASE 2: the m4 disk through the file path vs the d = 2 "
              "Hashin-Shtrikman bounds\n");

  // The m4 disk raster: (i - 32)^2 + (j - 32)^2 <= r^2 with r^2 = L^2/4/pi.
  std::vector<std::uint16_t> ids(static_cast<std::size_t>(kNx) * kNy);
  int raster_count = 0;
  for (int j = 0; j < kNy; ++j) {
    for (int i = 0; i < kNx; ++i) {
      const int di = i - kCenterX;
      const int dj = j - kCenterY;
      const bool inside =
          static_cast<double>(di * di + dj * dj) <= kRadiusSquared;
      ids[static_cast<std::size_t>(i) + static_cast<std::size_t>(kNx) * j] =
          inside ? 1u : 0u;
      raster_count += inside ? 1 : 0;
    }
  }
  std::printf("   raster (the m4.hs_bounds_2d geometry): r^2=%.17g, %d "
              "inclusion voxels of %d (nominal area fraction %g)\n",
              kRadiusSquared, raster_count, kNx * kNy, kNominalFraction);
  fails += check(raster_count == kDiskInclusionCount,
                 "CASE 2: the raster must be the m4.hs_bounds_2d disk (its "
                 "measured count)");

  const std::filesystem::path structure_path = dir / "disk_2d.vtk";
  if (!write_structure_file(
          structure_path,
          structure_header("alouette voxel.thermal_cell: disk inclusion", kNx,
                           kNy, 1.0, 1.0, "MaterialId", "unsigned_short"),
          big_endian(ids))) {
    return 1;
  }
  const std::filesystem::path coeffs_path = dir / "disk_coeffs_x10.txt";
  if (!write_coeffs(coeffs_path, {kLam1, kHsLam2})) {
    return 1;
  }

  const alouette::voxel::VoxelStructure s =
      alouette::voxel::read_structure(structure_path.string());
  fails += check(s.nx == kNx && s.ny == kNy && s.nz == 1 && s.integral,
                 "CASE 2: the file's voxel dims and dtype must be the "
                 "fixture's");
  fails += check(s.dx == 1.0 && s.dy == 1.0 && s.dz == 1.0,
                 "CASE 2: SPACING must be (1, 1, 1)");

  // The MEASURED fraction: counted from the payload, never assumed nominal.
  const std::size_t payload_inclusions = static_cast<std::size_t>(
      std::count(s.ids.begin(), s.ids.end(), static_cast<std::uint16_t>(1)));
  const double f2 = static_cast<double>(payload_inclusions) /
                    (static_cast<double>(kNx) * static_cast<double>(kNy));
  const double f1 = 1.0 - f2;
  std::printf("   MEASURED inclusion fraction from the payload: f2=%.17g "
              "(%zu of %d voxels), f1=%.17g\n",
              f2, payload_inclusions, kNx * kNy, f1);

  const alouette::SpectralGrid grid = grid_from_structure(s, fails);
  const alouette::voxel::PhaseMap map =
      alouette::voxel::PhaseMap::from_coeffs(coeffs_path.string());
  alouette::Field<double> lambda("lambda_disk", s.nx, s.ny);
  alouette::voxel::fill_local(s, map, 0, 0, 0, lambda);
  const int n_inclusions = count_equal(lambda, kHsLam2);
  std::printf("   filled field: %d voxels at lambda=%g (the payload has %zu "
              "inclusion ids)\n",
              n_inclusions, kHsLam2, payload_inclusions);
  fails += check(static_cast<std::size_t>(n_inclusions) == payload_inclusions,
                 "CASE 2: the map must place the inclusion value on every "
                 "inclusion voxel");

  alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                      lambda);
  // The dimension trap: the fixture is 2D, so the bounds MUST be evaluated at
  // d = 2 (they widen with d); take it from the solver, not from a constant.
  fails += check(cell.d() == 2,
                 "CASE 2: the disk fixture is 2D: the bounds must be "
                 "evaluated at d = 2, not d = 3 (the bounds widen with d)");
  const double dim = static_cast<double>(cell.d());
  const HsBounds bounds = hs_bounds(kLam1, kHsLam2, f1, f2, dim);

  fails += load_solve_noisy(cell, {1.0, 0.0, 0.0}, "voxel.hs disk Ex",
                            kHsMaxIter, kHsEtaTol);
  const double lam_xx = cell.effective(0, 0);

  // Everything is printed FIRST, then the containment is gated one-sided:
  // "inside by 3e-3" and "inside by 1e-14" are both a pass and only the
  // margins tell them apart (the m4 hs gate's printout rule).
  std::printf("  BOUND %-30s computed=%-19.17g lower=%-19.17g upper=%-19.17g "
              "margins=[%+.8e, %+.8e]\n",
              "voxel.hs.lamxx", lam_xx, bounds.minus, bounds.plus,
              lam_xx - bounds.minus, bounds.plus - lam_xx);
  gold::record("voxel.hs.f2_measured", f2);
  gold::record("voxel.hs.bound_minus", bounds.minus);
  gold::record("voxel.hs.bound_plus", bounds.plus);
  gold::record("voxel.hs.lamxx", lam_xx);
  fails += gold::check_le("voxel.hs.lamxx_ge_lower",
                          bounds.minus * (1.0 - kBoundsSlack), lam_xx);
  fails += gold::check_le("voxel.hs.lamxx_le_upper", lam_xx,
                          bounds.plus * (1.0 + kBoundsSlack));
  return fails;
}

/**
 * \brief CASE 3: the real-valued (double SCALARS) path.
 *
 * The payload IS the conductivity field, what Mérope's apply_coefficients
 * bakes per phase before printing (design note D4), so the MAP-FREE
 * fill_local overload consumes it. The fixture bakes the same 50/50 laminate
 * in doubles with SPACING 2: the grid is then 16 voxels over L = 32, i.e.
 * L = n*dx can only have come from the file, and the analytic series limit is
 * the anchor (pitch-free, see the constants' comment). ONE direction: the
 * series load, whose exact solution is not eps = E, so the check is
 * non-vacuous by construction; the noisy start is kept as the same discipline
 * every other solve here uses.
 *
 * \param dir The output directory the fixtures are authored into.
 * \return Number of failed checks.
 */
static int run_real_case(const std::filesystem::path& dir) {
  int fails = 0;
  std::printf("\n-- CASE 3: the real-valued path (double SCALARS, the "
              "map-free fill)\n");

  // The baked field: the same two-layer laminate, in doubles.
  std::vector<double> values(static_cast<std::size_t>(kRealNx) * kRealNy);
  for (int j = 0; j < kRealNy; ++j) {
    for (int i = 0; i < kRealNx; ++i) {
      values[static_cast<std::size_t>(i) +
             static_cast<std::size_t>(kRealNx) * j] =
          (i < kRealSplit) ? kLam1 : kRealLam2;
    }
  }
  const std::filesystem::path structure_path = dir / "real_laminate.vtk";
  if (!write_structure_file(
          structure_path,
          structure_header("alouette voxel.thermal_cell: baked coefficients",
                           kRealNx, kRealNy, kRealDx, kRealDy, "Lambda",
                           "double"),
          big_endian(values))) {
    return 1;
  }

  const alouette::voxel::VoxelStructure s =
      alouette::voxel::read_structure(structure_path.string());
  fails += check(s.nx == kRealNx && s.ny == kRealNy && s.nz == 1,
                 "CASE 3: the file's voxel dims must be 16 x 16 x 1");
  fails += check(!s.integral && s.ids.empty(),
                 "CASE 3: double SCALARS must take the real-valued path (the "
                 "dtype selects it, not the name -- design note D5)");
  fails += check(s.dx == kRealDx && s.dy == kRealDy && s.dz == 1.0,
                 "CASE 3: SPACING must be (2, 2, 1)");
  std::printf("   read back: dims (VOXELS) %d x %d x %d, SPACING "
              "(%.17g, %.17g, %.17g), SCALARS '%s'\n",
              s.nx, s.ny, s.nz, s.dx, s.dy, s.dz, s.scalar_name.c_str());

  // The map-free overload: the payload is already the conductivity field.
  alouette::Field<double> lambda("lambda_real", s.nx, s.ny);
  alouette::voxel::fill_local(s, 0, 0, 0, lambda);
  const int n_lo = count_equal(lambda, kLam1);
  const int n_hi = count_equal(lambda, kRealLam2);
  std::printf("   filled field (1:1, no map): %d voxels at exactly %g, %d at "
              "exactly %g (of %d)\n",
              n_lo, kLam1, n_hi, kRealLam2, kRealNx * kRealNy);
  fails += check(n_lo == kRealNx * kRealNy / 2 &&
                     n_hi == kRealNx * kRealNy / 2,
                 "CASE 3: every baked value must arrive exactly (1:1 fill, no "
                 "map)");

  const alouette::SpectralGrid grid = grid_from_structure(s, fails);
  std::printf("   grid from the file: Lx = %d * %.17g = %.17g, Ly = %.17g\n",
              s.nx, s.dx, grid.Lx, grid.Ly);
  fails += check(grid.Lx == static_cast<double>(kRealNx) * kRealDx,
                 "CASE 3: L = n*dx must be the file's spacing (32), not the "
                 "h = 1 of the other fixtures");

  alouette::homogenization::thermal::ThermalCell cell(
      grid, alouette::Runtime::mpi_comm(), lambda);
  const double ref_harmonic = 2.0 * kLam1 * kRealLam2 / (kLam1 + kRealLam2);
  std::printf("   analytic series reference: 2*%g*%g/(%g+%g) = %.17g "
              "(pitch-free: the bond resistances' h cancels)\n",
              kLam1, kRealLam2, kLam1, kRealLam2, ref_harmonic);

  fails += load_solve_noisy(cell, {1.0, 0.0, 0.0}, "voxel.real series",
                            kMaxIter, kEtaTol);
  fails += gold::check("voxel.real.series_lamxx", cell.effective(0, 0),
                       ref_harmonic, kRelTol);
  return fails;
}

/**
 * \brief Test body: author the fixtures, run the three cases, count failures.
 *
 * argv[1], when present, is the directory the fixtures are authored into
 * (created if needed) -- the test_m8_anchor / test_io_output convention.
 *
 * \param argc The (post-Runtime::init) argument count.
 * \param argv The argument vector.
 * \return 0 on success, non-zero if any check failed or argv was misused.
 */
static int run(int argc, char** argv) {
  const char* usage =
      "usage: test_voxel_thermal_cell [out_dir]\n"
      "  out_dir   directory the hand-authored Merope fixtures are written "
      "into\n"
      "            (default: out_voxel_thermal_cell)\n";
  if (argc > 2) {
    std::fprintf(stderr, "FAIL: unexpected extra argument\n%s", usage);
    return 1;
  }
  const std::filesystem::path dir =
      (argc > 1) ? std::filesystem::path(argv[1])
                 : std::filesystem::path("out_voxel_thermal_cell");
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    std::fprintf(stderr, "FAIL: cannot create '%s': %s\n",
                 dir.string().c_str(), ec.message().c_str());
    return 1;
  }
  std::printf("voxel.thermal_cell: np = 1, fixtures authored under '%s'\n",
              dir.string().c_str());

  int failures = 0;
  failures += run_laminate_case(dir);
  failures += run_disk_case(dir);
  failures += run_real_case(dir);

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: voxel.thermal_cell: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("\nPASS: voxel.thermal_cell (file bytes -> read -> map -> fill "
              "-> solve: the m4 laminate values in both directions, the disk "
              "inside the d = 2 HS bounds at the measured fraction, and the "
              "real-valued path)\n");
  return 0;
}

}  // namespace

/**
 * \brief Test entry point.
 *
 * The exception wrapper is deliberate: every stage of this gate's pipeline
 * throws on malformed input (read_structure, from_coeffs, fill_local), and a
 * wrong hand-authored byte should read as a named test failure with the
 * reader's reason, not as an uncaught exception in the log.
 *
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed or anything threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 1;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: voxel.thermal_cell threw: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
