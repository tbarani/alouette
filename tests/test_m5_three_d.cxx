// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m5_three_d.cxx
 * \brief The M5 3D gates `m5.three_d` (np = 1) and `m5.three_d_2`
 *        (mpirun -np 2): the laminate exactness theorem on BOTH axes, the
 *        2 % sphere against the 3D Hashin-Shtrikman bounds and the 3D dilute
 *        reference, and the z-laminate decomposition edge case.
 * \author Tommaso Barani
 *
 * ONE binary, THREE sections, no argv modes. Both ctest entries run all
 * three: the np = 2 wiring passes the ctest working directory as `argv[1]`
 * and it is IGNORED (the house binary convention -- the parameter carries no
 * mode). Every section is SPMD: all ranks build the same fixture, run the
 * same collective solves and print the same GOLD lines; the failure count is
 * an MPI_Allreduce MAX (never a SUM: every rank evaluates the same checks, so
 * summing would multiply one failure by np).
 *
 * WHY THIS GATE EXISTS (docs/DESIGN_M5_ELASTICITY.md section 6, the
 * `m5.three_d` row). The milestone rule is 2D first, 3D repeats the analytic
 * ones. The 2D analogues are `m5.laminate_exact` (the full 6x6 continuum
 * laminate closed form), `m5.hs_bounds` / the dilute reference, and
 * `m5.rank_invariance_{1,2,4}` (the decomposition discipline). This gate
 * re-runs their criteria in 3D at 64^3 and at np = 2, where the decomposition
 * edge case lives: the fixtures are 64^3, the house single-axis 3D split is
 * `{1, 1, np}`, so at np = 2 rank r owns global z in `[32 r, 32 (r + 1))` and
 * the z-laminate's interface at k = 32 lands EXACTLY ON the slab boundary.
 * Under the v3 voxel-centered sampling the tensor path has NO halos and NO
 * face precompute (the constitutive law is pointwise, the operator is
 * spectral), so the decomposition TEETH are not a stencil exchange:
 *
 * - the k = 0-owner discipline: the unique rank owning global mode (0,0,0)
 *   pins `eps_hat(0) = Ntot E` after every operator application, which is
 *   what makes `<eps> = E` exact -- checked after the z-laminate sweep as the
 *   np = 2 evidence (the last sweep load is yz, so `mean_strain(5)` must be 1
 *   and the five others 0);
 * - the GLOBAL-INDEX discipline: every slab fill is a function of the GLOBAL
 *   cell (`fill_sphere` with `cz = 32 - z0`, the z-laminate raster by global
 *   k), and the operator's symbols must use GLOBAL wavenumbers (the M2 bug
 *   class). A local-index fill passes at np = 1 and fails here, because the
 *   fixture would not be the same medium; the closed-form comparisons are
 *   what expose it.
 *
 * SECTION 1 -- the x1-normal two-layer laminate, 64^3, contrast 10
 * (`m5ref::kWillotPhases`, the Willot nu = 0.25 pair). The section 3(b) v3
 * theorem -- the exact continuum solution sampled at voxel centres satisfies
 * the discrete scheme IDENTICALLY, so the discrete `C*` IS the continuum
 * laminate stiffness with ZERO interface corrections -- is
 * dimension-agnostic, so EVERY component of the six-load sweep is compared
 * against `m5ref::laminate_stiffness_x1` at the MEASURED fraction: a
 * relative GOLD check at `kExactTol` on the structural entries and an
 * absolute check at `kZeroFloor` on the closed form's structural zeros (a
 * pure relative bound on a residue near zero is ill-posed -- the
 * `m4.rank_invariance` precedent). The sweep starts from the m5ref noisy
 * iterate (a clean start on the series load would BE the answer, and that
 * half of the gate would pass vacuously).
 *
 * SECTION 2 -- the 2 % sphere at the box centre, radius
 * `64 cbrt(3 phi / 4 pi)` with phi = 0.02, contrast 10, six-load sweep:
 *
 * - ISOTROPY. The cell-centre raster at (32, 32, 32) on 64^3 is mirror
 *   symmetric under `i -> 63 - i` on all three axes (the voxel centres
 *   `i + 1/2` map onto each other), so the voxelised sphere has the full
 *   cubic point group: the exact effective tensor must satisfy
 *   `C_1111 = C_2222 = C_3333` and `C_1212 = C_1313 = C_2323`. The four
 *   comparisons are gated at `kIsotropyTol`; they are ALSO what legitimises
 *   the extraction below (the extraction formula assumes the cubic
 *   equalities, and nothing in the solver imposes them -- each entry is an
 *   independently solved load).
 * - EXTRACTION. `kappa* = (C_1111 + 2 C_1122)/3` (the hydrostatic response
 *   under the cubic equalities) and `mu* = C_1212/2` (one of the two cubic
 *   shear constants; the other is `(C_1111 - C_1122)/2`, their difference
 *   recorded -- the section 3(f) extraction, as the gate row prescribes).
 * - STRICTLY INSIDE THE 3D HS BOUNDS at the MEASURED volume fraction, both
 *   margins printed. The bounds are the d = 3 forms of `hs_bounds.h` on the
 *   3D bulk moduli `kappa = lambda + 2 mu/3`; running the 2D forms on a 3D
 *   fixture would be the dimension trap of section 3(f).
 * - THE 3D DILUTE PRINTED BESIDE, RECORDED, NEVER GATED. The dilute
 *   estimate is the TANGENT of `HS-` at `f2 = 0` and the bound is convex, so
 *   the dilute line lies STRICTLY BELOW `HS-` for every `0 < f2 < 1`
 *   (derived in `hs_bounds.h`; asserted there by its own ordering check).
 *   Only the SOLVER's measured value is asserted against the bounds; the
 *   dilute gaps are recorded evidence (`gold::record`), never a check.
 * - The two reference headers this section consumes -- `hs_bounds.h` and
 *   `eshelby_dilute.h` -- carry their own transcription self-checks; both
 *   run here (they throw on the first violation, so their silence is the
 *   reference-math proof) and their worst deviations are recorded.
 *
 * SECTION 3 -- the z-normal two-layer laminate (the decomposition edge
 * case), in BOTH entries. The reference is the SAME closed form
 * `laminate_stiffness_x1`, relabeled from an x1-laminate to a z-normal one
 * by the component PERMUTATION of the 90-degree rotation about y:
 *
 * \verbatim
 *   R : e_x -> e_z, e_z -> -e_x, e_y -> e_y     (det R = +1)
 *   swap = {2, 1, 0, 5, 4, 3}
 *   C'_{ij,kl} = C_{swap[ij], swap[kl]}
 * \endverbatim
 *
 * (xx <-> zz: 0 <-> 2; yy fixed: 1; xy <-> yz: 3 <-> 5; xz fixed: 4. The
 * rotation maps the laminate normal e_x onto e_z; the single minus sign in
 * the images e_z -> -e_x enters every shear component TWICE and cancels in
 * the stored symmetric-pair convention, so the relabeling is a pure
 * permutation of BOTH indices -- no sign table. The permutation is exact
 * physics, not a convenience: a z-laminate IS an x-laminate under this
 * rotation, and the closed form's arithmetic never saw the axis name. The
 * gate's 36 component comparisons are the referee: a wrong permutation
 * shows up as an O(1) miss on the structural entries, e.g. `C'zzzz = 1/A`
 * against `C*zzyy = B/A`.) At np = 2 the interface sits ON the slab
 * boundary (rank 1's first plane is global k = 32), which is the v3 edge
 * case: nothing is exchanged because nothing needs to be -- the law is
 * pointwise and the operator is spectral -- and the gate PROVES the
 * decomposition is only that: the same closed form must come back at both
 * np.
 *
 * THE SLAB CONVENTION, and its stated caveat. Rank r owns global z in
 * `[z0, z0 + nz)` with the heFFTe `split_world` remainder rule (the m4
 * test's `slab_z_range`); the ranges must tile the axis exactly once
 * (checked). The MechanicsCell constructor validates the slab SHAPE against
 * the backend's inbox, not which half of the axis a rank holds, and the
 * laminate fixtures are invariant under `z -> 63 - z`, so an offset SWAP
 * would not show in these numbers -- the convention is the one `split_world`
 * realises and the one the global-index fills assume. The sphere is NOT
 * offset-symmetric in the same easy way only because it is centred on the
 * domain; a wrong z0 there shows up as a wrong measured fraction and a
 * wrong fixture (the global-count reduction is what makes the fraction
 * honest).
 *
 * THE PINS (pre-registered, then pinned by the measured runs; the M4
 * section 8 discipline). Both entries run the same binary; where the two
 * np differ the numbers below quote the WORSE (usually np = 1):
 *
 * - structural relative miss: worst 1.07e-12 (np = 1, the x-laminate's
 *   shear entries C44/C55; the z-laminate is 5.0e-13 and np = 2 is
 *   5.2e-14 / 6.6e-14 -- the theorem says roundoff, and what is left is
 *   the sweep's own tolerance); `kExactTol = 1e-8` leaves ~9e3 headroom.
 * - structural zeros: worst 3.6e-26 absolute across both laminates and
 *   both entries (the closed form's zeros annihilate in the six global
 *   means), sixteen orders below the `kZeroFloor = 1e-9` the 2D
 *   `m5.laminate_exact` pinned against contrast-1e4 solve-level zeros.
 * - the k = 0 bookkeeping after the yz load: worst 2.11e-12 (np = 1;
 *   5.61e-13 at np = 2) against `kMeanStrainTol = 1e-10` -- ~47x headroom,
 *   the 64^3 Allreduce summation floor (the m4 `kMeanGradientTol`
 *   precedent).
 * - the sphere's cubic equalities: worst relative gap 7.8e-12 across both
 *   entries (the six independently solved loads agree far better than
 *   their `kSphereEtaTol = 1e-8` budgets); `kIsotropyTol = 1e-6` leaves
 *   ~1.3e5 headroom.
 * - the sphere's HS margins (identical at both np to 1e-12): `kappa*`
 *   +2.00e-4 above `HS-` (margin vs `HS+` 4.00e-2), `mu*` +2.98e-4 above
 *   `HS-` (vs +2.68e-2). Both strictly inside, with the LOWER margins
 *   where the section 3(e)/3(f) analysis puts them (the true curve sits
 *   just above the tangent-carrying lower bound at the measured
 *   f2 = 0.01995849609375).
 * - the dilute-beside gaps (recorded): `kappa* - kappa_dilute` +5.38e-4,
 *   `mu* - mu_dilute` +5.18e-4 -- both POSITIVE, i.e. the solver's value
 *   sits above the dilute line, which itself sits below `HS-` by 3.4e-4
 *   (kappa) and 2.2e-4 (mu): the section 3(e) ordering trap, measured
 *   rather than assumed (dilute < HS- < kappa* < HS+ on both
 *   extractions).
 * - timing (measured): sections 1/2/3 take 80.3/127.3/72.3 s at np = 1
 *   (total 279.9 s) and 43.4/81.4/46.4 s at np = 2 (total 171.2 s), so
 *   the wired 1800 s TIMEOUT leaves >6x headroom and the 64^3 sizing
 *   stands -- no resize.
 *
 * WHAT THIS GATE CANNOT REFEREE, stated: the laminate's 1D spectral support
 * makes both candidate operator assemblies coincide identically, so the
 * eq. (24) transposition class is invisible here (it needs the
 * `m5.monitor_equilibrium` disk/sphere fixture); and the fixture's phase
 * pair has `lambda == mu`, which is exactly the blind regime for the
 * `m5.laminate_teeth` `C*_1122` deviation (derived there). Neither is
 * claimed by this gate.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "eshelby_dilute.h"
#include "gold.h"
#include "hs_bounds.h"
#include "laminate_stiffness.h"
#include "m5_fixtures.h"

namespace {

// ---------------------------------------------------------------------------
// The fixture constants (h = 1, cubic 64^3)
// ---------------------------------------------------------------------------

/// Cells along x.
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 64;
/// Cells along z; the single-axis 3D decomposition splits THIS axis.
constexpr int kNz = 64;
/// Domain length along x (h = 1: kLx / kNx = 1).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1).
constexpr double kLy = 64.0;
/// Domain length along z (h = 1).
constexpr double kLz = 64.0;

/// Phase 1 (matrix / first layer) first Lame coefficient: `kWillotPhases[0]`.
constexpr double kLam1 = m5ref::kWillotPhases[0].lambda;
/// Phase 1 shear modulus (the table's `lambda == mu` Willot convention).
constexpr double kMu1 = m5ref::kWillotPhases[0].mu;
/// Phase 2 (inclusion / second layer) first Lame coefficient: contrast 10.
constexpr double kLam2 = m5ref::kWillotPhases[1].lambda;
/// Phase 2 shear modulus.
constexpr double kMu2 = m5ref::kWillotPhases[1].mu;

/// The x1-laminate split: voxels with global `i < kLaminateSplitX` are
/// phase 1 (x is whole on every rank under the z-only split, so the local i
/// IS the global one).
constexpr int kLaminateSplitX = kNx / 2;
/// The z-laminate split: voxels with global `k < kLaminateSplitZ` are phase
/// 1. At np = 2 this is exactly rank 1's first plane (the edge case).
constexpr int kLaminateSplitZ = kNz / 2;

// ---------------------------------------------------------------------------
// The solve controls (pre-registered)
// ---------------------------------------------------------------------------

/// Convergence tolerance on the monitor eta for the laminate sweeps (the m4
/// / `m5.laminate_exact` value; the discrete answers are exact, so only the
/// solve tolerance is left).
constexpr double kLamEtaTol = 1e-10;
/// Outer-iteration budget per laminate solve.
constexpr int kLamMaxIter = 2000;
/// Convergence tolerance on eta for the sphere sweeps (pre-registered; the
/// m4 `m4.three_d` sphere value).
constexpr double kSphereEtaTol = 1e-8;
/// Outer-iteration budget per sphere solve (a cap, not an expected count).
constexpr int kSphereMaxIter = 20000;

// ---------------------------------------------------------------------------
// The tolerances (pre-registered, pinned in the file header)
// ---------------------------------------------------------------------------

/// Relative GOLD margin on the structural (nonzero) entries of the laminate
/// closed form: the v3 theorem says the discrete answer is exact, so only
/// the solve tolerance and the mean-stress summation remain.
constexpr double kExactTol = 1e-8;

/// Absolute floor for the closed form's structural ZERO entries (a pure
/// relative bound on a residue near zero is ill-posed; the
/// `m4.rank_invariance` precedent). Measured worst 3.6e-26 across both
/// laminates and both entry points -- the zeros annihilate in the six
/// global means -- so this floor only guards against a regression that
/// breaks the cancellation; the 2D gate pinned the same value against
/// contrast-1e4 solve-level zeros.
constexpr double kZeroFloor = 1e-9;

/// Bound on `|mean_strain(a) - E_a|` after a solve: the k = 0 bookkeeping is
/// exact in exact arithmetic, so this absorbs only the 64^3 MPI_Allreduce
/// summation floor (measured worst 2.11e-12 here at np = 1; the m4
/// `kMeanGradientTol` amendment).
constexpr double kMeanStrainTol = 1e-10;

/// Relative margin on the sphere's cubic equalities
/// (`C_1111 = C_2222 = C_3333`, `C_1212 = C_1313 = C_2323`). The equality
/// is a property of the EXACT solution under the fixture's cubic symmetry,
/// not of the algorithm, so the gap is a solve-level quantity: measured
/// worst 7.8e-12 across both entries, and this pre-registered 1e-6 leaves
/// ~1.3e5 headroom.
constexpr double kIsotropyTol = 1e-6;

// ---------------------------------------------------------------------------
// The sphere fixture (the 2 % dilute sphere)
// ---------------------------------------------------------------------------

/// pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;
/// The nominal sphere volume fraction: `(4/3) pi R^3 = phi * 64^3` before
/// the voxels are cut. The MEASURED fraction is what the references
/// consume; this only sets the radius.
constexpr double kSphereVolumeFraction = 0.02;
/// The sphere centre, in index units on all three axes (32 = kNx / 2): the
/// cell-centre raster is then exactly mirror symmetric, which the cubic
/// equalities rely on.
constexpr double kSphereCentre = 32.0;
/// Sphere radius: `64 cbrt(3 phi / (4 pi))` (h = 1), the m4 disk's
/// dimension-analogue.
const double kSphereRadius =
    static_cast<double>(kNz) *
    std::cbrt(3.0 * kSphereVolumeFraction / (4.0 * kPi));

// ---------------------------------------------------------------------------
// The component names (TFEL order) and the x<->z permutation
// ---------------------------------------------------------------------------

/// The TFEL component names, for labels and printed evidence.
constexpr std::array<const char*, alouette::homogenization::mechanics::kStrainComponents>
    kComponentNames = {"xx", "yy", "zz", "xy", "xz", "yz"};

/// The x <-> z relabeling of the stored components (see the file header for
/// the rotation proof): xx<->zz, yy fixed, xy<->yz, xz fixed.
constexpr std::array<int, alouette::homogenization::mechanics::kStrainComponents> kSwapXZ = {
    2, 1, 0, 5, 4, 3};

}  // namespace

/**
 * \brief A single boolean gate: print on failure, count it in the caller.
 *
 * Every numeric check goes through gold::check / gold::check_abs (computed
 * AND reference printed) or the bound helper below; this carries only the
 * conditions that have no reference value, e.g. "the solve converged".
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
 * \brief The global z-range rank `rank` owns under the house single-axis 3D
 *        z-split (the m4 `slab_z_range`, the heFFTe `split_world` rule).
 *
 * For a kNz-long axis over np ranks: `nz = kNz / np + (rank < kNz % np)`,
 * `z0 = rank * (kNz / np) + min(rank, kNz % np)` -- the remainder planes
 * stay on the lowest ranks. For the registered np in {1, 2}, kNz = 64
 * divides exactly, so this reduces to `[rank * 32, (rank + 1) * 32)`.
 *
 * \param rank This process's MPI rank.
 * \param np   The communicator size.
 * \param z0   OUT: global index of this rank's first z plane.
 * \param nz   OUT: number of z planes this rank owns.
 */
static void slab_z_range(int rank, int np, int& z0, int& nz) {
  const int base = kNz / np;
  const int rem = kNz % np;
  nz = base + ((rank < rem) ? 1 : 0);
  z0 = rank * base + ((rank < rem) ? rank : rem);
}

/**
 * \brief Reduce per-rank voxel counts into the GLOBAL measured fractions.
 *
 * The rasterizers count what they wrote on THEIR slab, so at np > 1 the
 * returned fractions describe one rank's half. The reference computations
 * consume the GLOBAL fraction (the MEASURED-fraction discipline: never the
 * nominal), so the counts travel in two MPI_Allreduce and the fractions are
 * recomputed from the integer sums. At np = 1 this is the identity.
 *
 * \param local The local counts and fractions from a raster call.
 * \return The global counts and the fractions recomputed from them.
 */
static m5ref::VoxelFractions global_fractions(
    const m5ref::VoxelFractions& local) {
  long long c1 = 0;
  long long c2 = 0;
  MPI_Allreduce(&local.count1, &c1, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local.count2, &c2, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  m5ref::VoxelFractions g;
  g.count1 = c1;
  g.count2 = c2;
  const double total = static_cast<double>(c1 + c2);
  g.f1 = static_cast<double>(c1) / total;
  g.f2 = static_cast<double>(c2) / total;
  return g;
}

/**
 * \brief Fill this rank's slab of a two-layer laminate with layers normal
 *        to z, phased on the GLOBAL z index.
 *
 * Voxels with global `k < split` are phase 1, the rest phase 2. The x and y
 * axes are whole on every rank (the decomposition splits z only), so the
 * local i and j here ARE the global ones; only the phase test needs the
 * global k. This is the m4 `fill_lambda_laminate` pattern extended to the
 * (lambda, mu) pair, and it is the fixture that puts the interface ON the
 * np = 2 slab boundary.
 *
 * \param lambda  OUT: the per-voxel first Lame coefficient (local slab).
 * \param mu      OUT: the per-voxel shear modulus (local slab).
 * \param lambda1 Phase 1 (layers `kz < split`) first Lame coefficient.
 * \param mu1     Phase 1 shear modulus.
 * \param lambda2 Phase 2 first Lame coefficient.
 * \param mu2     Phase 2 shear modulus.
 * \param split   The global k index where phase 2 starts.
 * \param z0      Global z index of the slab's local k = 0.
 * \return The LOCAL voxel counts (reduce with global_fractions).
 * \throws std::invalid_argument If the two fields' extents differ.
 */
static m5ref::VoxelFractions fill_layers_z1(
    alouette::Field<double>& lambda, alouette::Field<double>& mu, double lambda1,
    double mu1, double lambda2, double mu2, int split, int z0) {
  if (lambda.extent(0) != mu.extent(0) || lambda.extent(1) != mu.extent(1) ||
      lambda.extent(2) != mu.extent(2)) {
    throw std::invalid_argument(
        "fill_layers_z1: lambda and mu must have the same extents");
  }
  m5ref::VoxelFractions frac;
  for (int k = 0; k < lambda.extent(2); ++k) {
    const bool second = (z0 + k) >= split;
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        lambda.host(i, j, k) = second ? lambda2 : lambda1;
        mu.host(i, j, k) = second ? mu2 : mu1;
        if (second) {
          ++frac.count2;
        } else {
          ++frac.count1;
        }
      }
    }
  }
  return frac;
}

/**
 * \brief The x1-laminate closed form relabeled onto a z-normal laminate.
 *
 * `C'_{ij,kl} = C_{swap[ij], swap[kl]}` with `swap = {2, 1, 0, 5, 4, 3}`
 * (xx<->zz, yy fixed, xy<->yz, xz fixed). The rotation proof -- why the
 * relabeling is exact, with no sign table -- is in the file header. This is
 * a transcription of the invariance argument, not a new reference: the
 * arithmetic underneath is `laminate_stiffness_x1`'s own, so a bug in the
 * closed form cannot be masked here and a bug in the PERMUTATION cannot
 * hide in the closed form.
 *
 * \param ref The x1-laminate stiffness at the measured fraction.
 * \return The same medium with the laminate normal relabeled x1 -> z.
 */
static m5ref::Stiffness6 permute_xz(const m5ref::Stiffness6& ref) {
  m5ref::Stiffness6 out;
  for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
    for (int kl = 0; kl < alouette::homogenization::mechanics::kStrainComponents; ++kl) {
      out.at(ij, kl) = ref.at(kSwapXZ[static_cast<std::size_t>(ij)],
                              kSwapXZ[static_cast<std::size_t>(kl)]);
    }
  }
  return out;
}

/**
 * \brief A STRICT two-sided interval check in the gold-print style.
 *
 * `gold.h` has `check_le` (one side) and the m4 `check_bound` (inclusive);
 * this gate's criterion is STRICTLY inside (the gate row: "strict inside"),
 * so the shared helper is spelled with `>` and `<` and prints BOTH margins.
 *
 * \param name     Label printed in the GOLD line.
 * \param computed The value under test.
 * \param lo_bound The exclusive lower bound.
 * \param hi_bound The exclusive upper bound.
 * \return 0 if the value lies strictly inside, 1 otherwise.
 */
static int check_inside(const char* name, double computed, double lo_bound,
                        double hi_bound) {
  const bool ok = (computed > lo_bound) && (computed < hi_bound);
  std::printf(
      "  GOLD %-32s computed=%-19.12g in (%.12g, %.12g) margin_lower=%-9.2e "
      "margin_upper=%-9.2e %s\n",
      name, computed, lo_bound, hi_bound, computed - lo_bound,
      hi_bound - computed, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

/**
 * \brief Print and gate the per-load evidence of a sweep.
 *
 * An unconverged column that silently enters a `C*` comparison is exactly
 * what the evidence exists to refuse (`m5_fixtures.h`), so every load must
 * have converged and must have iterated at least once (the noisy start
 * forces that; a zero-iteration solve would mean the perturbation was not
 * seen).
 *
 * \param tag   The gold-name prefix for the failure messages.
 * \param sweep The sweep result.
 * \return Number of failed checks (0 when every load converged).
 */
static int check_sweep_evidence(const char* tag,
                                const m5ref::SweepResult& sweep) {
  int failures = 0;
  for (const m5ref::LoadEvidence& ev : sweep.loads) {
    std::printf("   load %-2s iterations=%-5d eta=%.3e converged=%s\n",
                kComponentNames[static_cast<std::size_t>(ev.component)],
                ev.iterations, ev.eta, ev.converged ? "yes" : "no");
    failures += check(
        ev.converged,
        (std::string(tag) + ": the " +
         kComponentNames[static_cast<std::size_t>(ev.component)] +
         " load must converge from the noisy iterate")
            .c_str());
    failures += check(
        ev.iterations >= 1,
        (std::string(tag) +
         ": the noisy start must force at least one iteration")
            .c_str());
  }
  failures +=
      check(sweep.all_converged(), (std::string(tag) + ": every load must converge").c_str());
  return failures;
}

/**
 * \brief Gate EVERY component of a six-load sweep against a laminate closed
 *        form at the measured fraction.
 *
 * The structural entries (a nonzero reference) get a RELATIVE gold check at
 * `kExactTol`; the closed form's structural zeros get an ABSOLUTE check at
 * `kZeroFloor` (a relative bound on a residue near zero is ill-posed). One
 * gold line per component, 36 in total, with the running worst misses
 * returned so the caller can pin them.
 *
 * \param tag         The gold-name prefix (e.g. "xlam").
 * \param sweep       The measured sweep.
 * \param ref         The reference stiffness (already permuted if needed).
 * \param worst_rel   IN/OUT: running worst relative miss on structural
 *                    entries.
 * \param worst_zero  IN/OUT: running worst absolute residue on structural
 *                    zeros.
 * \return Number of failed checks.
 */
static int check_laminate_components(const char* tag,
                                     const m5ref::SweepResult& sweep,
                                     const m5ref::Stiffness6& ref,
                                     double* worst_rel, double* worst_zero) {
  int failures = 0;
  for (const int kl : m5ref::kLoadComponents3d) {
    for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
      const double measured = sweep.stiffness.at(ij, kl);
      const double expected = ref.at(ij, kl);
      char name[64];
      std::snprintf(name, sizeof(name), "%s.C%d%d", tag, ij + 1, kl + 1);
      if (expected != 0.0) {
        failures += gold::check(name, measured, expected, kExactTol);
        *worst_rel =
            std::max(*worst_rel,
                     std::abs(measured - expected) / std::abs(expected));
      } else {
        failures += gold::check_abs(name, measured, 0.0, kZeroFloor);
        *worst_zero = std::max(*worst_zero, std::abs(measured));
      }
    }
  }
  return failures;
}

/**
 * \brief Section 1: the x1-normal two-layer laminate, six loads, every
 *        component against the closed form.
 *
 * \param grid      The spectral grid (64^3, h = 1).
 * \param nz_local  This rank's local z extent (the slab shape).
 * \param np        The communicator size (for the printed header).
 * \return Number of failed checks (0 on success).
 */
static int run_x_laminate(const alouette::SpectralGrid& grid, int nz_local,
                          int np) {
  int failures = 0;
  const auto t0 = std::chrono::steady_clock::now();

  // The law borrows the Lame fields (IsotropicLaw): both must outlive the
  // cell, so they are declared BEFORE it in this scope.
  alouette::Field<double> lambda("lambda_xlam", kNx, kNy, nz_local);
  alouette::Field<double> mu("mu_xlam", kNx, kNy, nz_local);
  const m5ref::VoxelFractions frac = global_fractions(m5ref::fill_layers_x1(
      lambda, mu, kLam1, kMu1, kLam2, kMu2, kLaminateSplitX));
  const m5ref::Stiffness6 ref =
      m5ref::laminate_stiffness_x1(kLam1, kMu1, kLam2, kMu2, frac.f2);

  std::printf("\n-- section 1: x1-normal two-layer laminate (x = %d), phases "
              "(%g, %g)/(%g, %g), np = %d\n",
              kLaminateSplitX, kLam1, kMu1, kLam2, kMu2, np);
  std::printf("   measured fractions: count1=%lld count2=%lld f2=%.17g\n",
              frac.count1, frac.count2, frac.f2);

  alouette::homogenization::mechanics::MechanicsCell cell(grid, alouette::Runtime::mpi_comm(),
                                          lambda, mu);
  const m5ref::LoadControls controls{kLamMaxIter, kLamEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);

  failures += check_sweep_evidence("xlam", sweep);

  double worst_rel = 0.0;
  double worst_zero = 0.0;
  failures +=
      check_laminate_components("xlam", sweep, ref, &worst_rel, &worst_zero);
  std::printf("   SUMMARY xlam: worst structural rel=%.3e (tol %.1e), worst "
              "structural zero=%.3e (floor %.1e)\n",
              worst_rel, kExactTol, worst_zero, kZeroFloor);
  gold::record("xlam.worst_rel", worst_rel);
  gold::record("xlam.worst_zero", worst_zero);

  const double secs = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
  std::printf("   TIMING xlam: %.1f s (fill + cell + six-load sweep + checks)\n",
              secs);
  gold::record("xlam.seconds", secs);
  return failures;
}

/**
 * \brief Section 2: the 2 % sphere, isotropy, extraction, strict HS bounds,
 *        dilute recorded beside.
 *
 * \param grid     The spectral grid (64^3, h = 1).
 * \param z0       Global z index of this rank's first plane (the sphere's
 *                 centre is shifted by it so the raster is a function of the
 *                 GLOBAL cell).
 * \param nz_local This rank's local z extent.
 * \param np       The communicator size (for the printed header).
 * \return Number of failed checks (0 on success).
 */
static int run_sphere(const alouette::SpectralGrid& grid, int z0, int nz_local,
                      int np) {
  int failures = 0;
  const auto t0 = std::chrono::steady_clock::now();

  alouette::Field<double> lambda("lambda_sphere", kNx, kNy, nz_local);
  alouette::Field<double> mu("mu_sphere", kNx, kNy, nz_local);
  // The raster is a function of the GLOBAL cell: the centre's z coordinate
  // is shifted by z0 (fill_sphere works in the field's own frame; at np > 1
  // a local-index fill would give every rank the same rows -- the M2 IC bug
  // class -- and the measured fraction would lie).
  const m5ref::VoxelFractions frac =
      global_fractions(m5ref::fill_sphere(
          lambda, mu, kLam1, kMu1, kLam2, kMu2, kSphereCentre, kSphereCentre,
          kSphereCentre - static_cast<double>(z0), kSphereRadius));

  std::printf("\n-- section 2: sphere R=%.15g at (%g, %g, %g), phases "
              "(%g, %g)/(%g, %g), np = %d\n",
              kSphereRadius, kSphereCentre, kSphereCentre, kSphereCentre,
              kLam1, kMu1, kLam2, kMu2, np);
  std::printf("   measured fractions: count1=%lld count2=%lld f2=%.17g "
              "(nominal %g)\n",
              frac.count1, frac.count2, frac.f2, kSphereVolumeFraction);

  // The two reference headers this section consumes carry their own
  // transcription self-checks; they throw on the first violation, so their
  // clean return is the reference-math proof (the m5.hs_bounds pattern).
  try {
    const m5ref::HsCheckReport hs_rep = m5ref::check_hs_reference_math();
    const m5ref::EshelbyCheckReport es_rep =
        m5ref::check_eshelby_reference_math();
    std::printf("   reference math: HS %d checks (worst %.3e rel), Eshelby "
                "%d checks (worst %.3e of tol) -- both clean\n",
                hs_rep.checks, hs_rep.worst_rel, es_rep.checks,
                es_rep.worst_rel);
    gold::record("sph.hs_check_worst", hs_rep.worst_rel);
    gold::record("sph.eshelby_check_worst", es_rep.worst_rel);
  } catch (const std::exception& e) {
    std::fprintf(stderr,
                 "FAIL: the reference-math self-check threw: %s\n", e.what());
    ++failures;
  }

  alouette::homogenization::mechanics::MechanicsCell cell(grid, alouette::Runtime::mpi_comm(),
                                          lambda, mu);
  const m5ref::LoadControls controls{kSphereMaxIter, kSphereEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);

  failures += check_sweep_evidence("sph", sweep);

  // The six diagonal/quasi-diagonal entries the extraction and the isotropy
  // statements consume: C_1111 (xx load), C_2222 (yy), C_3333 (zz),
  // C_1122 (yy load's sigma_xx), C_1212 (xy), C_1313 (xz), C_2323 (yz).
  const double c1111 = sweep.stiffness.at(m5ref::kCompXX, m5ref::kCompXX);
  const double c2222 = sweep.stiffness.at(m5ref::kCompYY, m5ref::kCompYY);
  const double c3333 = sweep.stiffness.at(m5ref::kCompZZ, m5ref::kCompZZ);
  const double c1122 = sweep.stiffness.at(m5ref::kCompXX, m5ref::kCompYY);
  const double c1212 = sweep.stiffness.at(m5ref::kCompXY, m5ref::kCompXY);
  const double c1313 = sweep.stiffness.at(m5ref::kCompXZ, m5ref::kCompXZ);
  const double c2323 = sweep.stiffness.at(m5ref::kCompYZ, m5ref::kCompYZ);
  gold::record("sph.C1111", c1111);
  gold::record("sph.C2222", c2222);
  gold::record("sph.C3333", c3333);
  gold::record("sph.C1122", c1122);
  gold::record("sph.C1212", c1212);
  gold::record("sph.C1313", c1313);
  gold::record("sph.C2323", c2323);

  // The cubic equalities: each of the six entries is an INDEPENDENTLY solved
  // load, so the gaps measure the six solves' consistency with the exact
  // symmetry of the fixture, not an algebraic identity.
  failures += gold::check("sph.iso_C1111_C2222", c1111, c2222, kIsotropyTol);
  failures += gold::check("sph.iso_C1111_C3333", c1111, c3333, kIsotropyTol);
  failures += gold::check("sph.iso_C1212_C1313", c1212, c1313, kIsotropyTol);
  failures += gold::check("sph.iso_C1212_C2323", c1212, c2323, kIsotropyTol);
  // The second cubic shear constant, (C_1111 - C_1122)/2, and its gap to
  // C_1212/2: RECORDED, never gated -- the extraction formula is the gate
  // row's, and the difference is a physical cubic-anisotropy number the row
  // does not bound.
  gold::record("sph.cubic_shear_gap",
               c1212 - 0.5 * (c1111 - c1122));

  // The extraction (design note section 3(f)): the hydrostatic response and
  // one cubic shear constant, both legitimate under the cubic equalities
  // asserted above.
  const double kappa_star = (c1111 + 2.0 * c1122) / 3.0;
  const double mu_star = 0.5 * c1212;
  gold::record("sph.kappa_star", kappa_star);
  gold::record("sph.mu_star", mu_star);

  // The 3D HS bounds at the MEASURED fraction (the 3D bulk moduli: the
  // dimension trap of section 3(f) is running the 2D forms here).
  const double kappa1 = kLam1 + 2.0 * kMu1 / 3.0;
  const double kappa2 = kLam2 + 2.0 * kMu2 / 3.0;
  const double kappa_lo =
      m5ref::kappa_hs_lower_3d(kappa1, kMu1, kappa2, kMu2, frac.f2);
  const double kappa_hi =
      m5ref::kappa_hs_upper_3d(kappa1, kMu1, kappa2, kMu2, frac.f2);
  const double mu_lo =
      m5ref::mu_hs_lower_3d(kappa1, kMu1, kappa2, kMu2, frac.f2);
  const double mu_hi =
      m5ref::mu_hs_upper_3d(kappa1, kMu1, kappa2, kMu2, frac.f2);
  failures += check_inside("sph.kappa_hs", kappa_star, kappa_lo, kappa_hi);
  failures += check_inside("sph.mu_hs", mu_star, mu_lo, mu_hi);

  // The 3D dilute, PRINTED BESIDE and RECORDED, NEVER GATED: the dilute is
  // the tangent of HS- at f2 = 0 and lies strictly below it for every
  // 0 < f2 < 1 (the ordering trap derived in hs_bounds.h), so asserting it
  // inside the bounds would assert a falsehood. Only the solver's measured
  // value is asserted against the interval.
  const m5ref::EshelbyDilute3d dil =
      m5ref::eshelby_dilute_coefficients_3d(kLam1, kMu1, kLam2, kMu2, frac.f2);
  std::printf("   dilute beside (recorded, NOT gated -- the section 3(e) "
              "ordering trap):\n");
  std::printf("     kappa*: computed=%.17g dilute=%.17g gap=%+.3e\n",
              kappa_star, dil.kappa, kappa_star - dil.kappa);
  std::printf("     mu*:    computed=%.17g dilute=%.17g gap=%+.3e\n", mu_star,
              dil.mu, mu_star - dil.mu);
  gold::record("sph.kappa_dilute", dil.kappa);
  gold::record("sph.mu_dilute", dil.mu);
  gold::record("sph.kappa_minus_dilute", kappa_star - dil.kappa);
  gold::record("sph.mu_minus_dilute", mu_star - dil.mu);

  const double secs = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
  std::printf("   TIMING sph: %.1f s (fill + cell + six-load sweep + checks)\n",
              secs);
  gold::record("sph.seconds", secs);
  return failures;
}

/**
 * \brief Section 3: the z-normal two-layer laminate (the decomposition edge
 *        case), six loads, every component against the PERMUTED closed form,
 *        plus the k = 0 bookkeeping after the last (yz) load.
 *
 * \param grid     The spectral grid (64^3, h = 1).
 * \param z0       Global z index of this rank's first plane (the raster is a
 *                 function of the GLOBAL k: at np = 2 the interface at
 *                 k = 32 is rank 1's first plane).
 * \param nz_local This rank's local z extent.
 * \param np       The communicator size (for the printed header).
 * \return Number of failed checks (0 on success).
 */
static int run_z_laminate(const alouette::SpectralGrid& grid, int z0,
                          int nz_local, int np) {
  int failures = 0;
  const auto t0 = std::chrono::steady_clock::now();

  alouette::Field<double> lambda("lambda_zlam", kNx, kNy, nz_local);
  alouette::Field<double> mu("mu_zlam", kNx, kNy, nz_local);
  const m5ref::VoxelFractions frac = global_fractions(fill_layers_z1(
      lambda, mu, kLam1, kMu1, kLam2, kMu2, kLaminateSplitZ, z0));
  const m5ref::Stiffness6 ref =
      permute_xz(m5ref::laminate_stiffness_x1(kLam1, kMu1, kLam2, kMu2,
                                              frac.f2));

  std::printf("\n-- section 3: z-normal two-layer laminate (z = %d, the "
              "np = %d decomposition edge case), phases (%g, %g)/(%g, %g)\n",
              kLaminateSplitZ, np, kLam1, kMu1, kLam2, kMu2);
  std::printf("   measured fractions: count1=%lld count2=%lld f2=%.17g\n",
              frac.count1, frac.count2, frac.f2);
  std::printf("   reference: laminate_stiffness_x1 relabeled by the x<->z "
              "permutation swap={2,1,0,5,4,3}\n");

  alouette::homogenization::mechanics::MechanicsCell cell(grid, alouette::Runtime::mpi_comm(),
                                          lambda, mu);
  const m5ref::LoadControls controls{kLamMaxIter, kLamEtaTol};
  const m5ref::SweepResult sweep = m5ref::sweep_stiffness(cell, controls);

  failures += check_sweep_evidence("zlam", sweep);

  double worst_rel = 0.0;
  double worst_zero = 0.0;
  failures +=
      check_laminate_components("zlam", sweep, ref, &worst_rel, &worst_zero);
  std::printf("   SUMMARY zlam: worst structural rel=%.3e (tol %.1e), worst "
              "structural zero=%.3e (floor %.1e)\n",
              worst_rel, kExactTol, worst_zero, kZeroFloor);
  gold::record("zlam.worst_rel", worst_rel);
  gold::record("zlam.worst_zero", worst_zero);

  // The k = 0 bookkeeping (the np = 2 teeth): the last sweep load is yz
  // (component 5), so the cell's live state is that load's, and the GLOBAL
  // mean of every strain component must equal E: 1 on yz, 0 elsewhere. This
  // is the k = 0-owner discipline of the file header, in its SPMD form (the
  // driver's `mean_strain` is globally reduced).
  for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
    char name[64];
    std::snprintf(name, sizeof(name), "zlam.mean_eps_%s",
                  kComponentNames[static_cast<std::size_t>(a)]);
    const double want = (a == m5ref::kCompYZ) ? 1.0 : 0.0;
    failures += gold::check_abs(name, cell.mean_strain(a), want,
                                kMeanStrainTol);
  }

  const double secs = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
  std::printf("   TIMING zlam: %.1f s (fill + cell + six-load sweep + checks)\n",
              secs);
  gold::record("zlam.seconds", secs);
  return failures;
}

/**
 * \brief Test body: the slab convention, the three sections, the verdict.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  int failures = 0;
  const auto t_total0 = std::chrono::steady_clock::now();

  // ---- the slab convention ------------------------------------------------
  // Rank r owns global z in [r * Nz / np, (r + 1) * Nz / np) for this
  // single-axis z-split; the ranges must tile the axis exactly once. The
  // MechanicsCell constructor independently validates the slab SHAPE against
  // the backend's inbox, so a wrong convention is a loud throw.
  int z0 = 0;
  int nz_local = 0;
  slab_z_range(rank, np, z0, nz_local);
  int nz_sum = 0;
  MPI_Allreduce(&nz_local, &nz_sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  failures += check(nz_sum == kNz,
                    "the slab z-ranges must tile the global axis exactly once");
  std::printf("m5.three_d (np=%d): rank %d owns global z in [%d, %d); sphere "
              "R=%.6f at 32^3, laminates split at %d\n",
              np, rank, z0, z0 + nz_local, kSphereRadius, kLaminateSplitZ);

  const alouette::SpectralGrid grid(kNx, kNy, kNz, kLx, kLy, kLz);

  failures += run_x_laminate(grid, nz_local, np);
  failures += run_sphere(grid, z0, nz_local, np);
  failures += run_z_laminate(grid, z0, nz_local, np);

  int total = 0;
  // MAX, not SUM: every rank evaluates the same checks, so summing would
  // multiply one failure by np.
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

  const double total_secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0)
          .count();
  std::printf("\nTOTAL wall time (np=%d): %.1f s\n", np, total_secs);
  gold::record("three_d.total_seconds", total_secs);

  if (rank == 0) {
    if (total != 0) {
      std::fprintf(stderr, "FAIL: m5.three_d: %d check(s) failed\n", total);
    } else {
      std::printf("\nPASS: m5.three_d (np=%d): both 3D laminates reproduce "
                  "the closed form on every component; the 2%% sphere is "
                  "cubic-isotropic, and its extracted kappa* and mu* are "
                  "strictly inside the 3D HS bounds\n",
                  np);
    }
  }
  return total == 0 ? 0 : 1;
}

/**
 * \brief Test entry point.
 *
 * The binary has no argv modes: both ctest entries run all three sections.
 * The np = 2 wiring passes the ctest working directory as `argv[1]`; the
 * parameter is forwarded to `Runtime::init` and otherwise ignored.
 *
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  return rc;
}
