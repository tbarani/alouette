// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file LaminateLaw.cxx
 * \brief The M6 rank-one laminate effective stiffness, as a `LocalLaw`: the
 *        implementation.
 * \author Tommaso Barani
 *
 * docs/DESIGN_M6_PIPELINE.md D4 / sec 3.1. The rule is the exact rank-one
 * laminate of Lendvai-Kabel-Schneider (P11): traction continuity plus Hadamard
 * compatibility give the jump vector `a` from a 3x3 system, and the effective
 * stress from a two-term closed form. The system is LINEAR in the mean strain,
 * so `C*` is a fixed per-voxel stiffness and this class assembles it ONCE, at
 * construction: six 3x3 solves per band voxel (one per strain basis vector),
 * after which `stress()` is a pointwise contraction -- the `IsotropicLaw` cost
 * class, which is the point of the precompute-per-snapshot design.
 *
 * Five implementation decisions are load-bearing and each has bitten a
 * neighbouring project, so each is stated where it is used:
 *
 * - **The true-shear convention, once, everywhere.** The strain and stress
 *   6-vectors are TFEL's `(xx, yy, zz, xy, xz, yz)` with the shear slots
 *   carrying the TENSOR components (never doubled) -- the measured M5
 *   convention, where the isotropic tangent's shear-shear diagonal reads
 *   `2 mu`. The basis vector for a shear slot is therefore the symmetric unit
 *   strain whose true component is 1 (`eps_xy = 1`, i.e. `e_x(x)e_y + e_y(x)e_x`
 *   as a tensor), which is why it is the plain Unit vector in the 6-space: the
 *   6x6 `C_ab` IS the map on true components. Writing an engineering-shear
 *   factor anywhere here would make the columns of `C*` disagree with
 *   `sigma_a = K_ab eps_b` and the assembled law would be silently 2x wrong on
 *   the shear-diagonal -- the exact defect class the M5 section 3(g)-iii
 *   measurement was made to catch.
 *
 * - **The acoustic tensor uses its isotropic closed form,**
 *   `D(C)_ik = C_ijkl n_j n_l = (lambda + mu) n_i n_k + mu delta_ik`. It is the
 *   contraction of the SAME `C` whose 6x6 enters the strain and stress
 *   products, so the two are one constitutive object; the gate's pure-voxel
 *   identity against `IsotropicLaw` is the proof that they agree, not an
 *   appeal to it.
 *
 * - **The fraction weights are the OTHER phase's.** `eps_1` carries `+f_2 S`
 *   and `eps_2` carries `-f_1 S` (so the mean comes out right), hence the
 *   system's matrix is `f_2 D(C_1) + f_1 D(C_2)` and the traction jump is
 *   `(C_2 - C_1):<eps>`. Getting that pairing backwards is invisible in the
 *   equal-fraction case and wrong everywhere else; the driver's Backus check
 *   (`n` along x: `C*_xx` must be the harmonic mean of `lambda + 2 mu`) is
 *   exactly the fixture that catches it.
 *
 * - **The assembled 6x6 is NOT raw-symmetric, and must not be symmetrised.**
 *   In the TRUE-shear representation the fourth-order tensor's major symmetry
 *   is the WEIGHTED symmetry `w_a K_ab = w_b K_ba` with
 *   `w = (1,1,1,2,2,2)`: a shear slot stands for two tensor components, so its
 *   row/column carries a factor 2 relative to a normal slot. The laminate at a
 *   tilt therefore produces `K_ab != K_ba` (measured asymmetry of order the
 *   coupling itself) while being a perfectly symmetric stiffness -- the
 *   isotropic pure-phase blocks are symmetric only because they have no
 *   normal-shear coupling. Writing `(K + K^T)/2` "for tidiness" would silently
 *   halve the coupling terms and break `sigma_a = K_ab eps_b`.
 *
 * - **Pure voxels take their phase's EXACT isotropic stiffness**, assembled
 *   with the same expressions as `IsotropicLaw::stress_and_tangent` (the same
 *   named `kShearFactor`, the same branch structure), so the M5 anchors
 *   reproduce bit-for-bit. A band voxel whose fraction reached the geometry as
 *   through a fallback arrives here as exactly 0 or 1 and takes this branch --
 *   that is what "the downstream consumers see a pure voxel" means.
 *
 * - **The assembly is a serial loop**, deliberately: it refuses non-physical
 *   input per voxel (a fraction outside `[0, 1]`, a degenerate normal, a
 *   non-finite one), and a throw out of a Kokkos parallel region is undefined
 *   behaviour (the `IsotropicLaw` precedent). `stress()` keeps the same
 *   two-phase discipline: validate serially, then kernel.
 *
 * The degeneracy record (sec 3.5) lives on the header; `stiffness_ratio()` is
 * its audit trail, and nothing here switches rules on its own.
 */
#include "alouette/homogenization/composite/LaminateLaw.h"

#include "alouette/core/Runtime.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace homogenization {
namespace composite {

namespace {

/// The number of symmetric components (TFEL order, true shears; the value is
/// `LocalLaw`'s, aliased here so a future change cannot desynchronise the two).
constexpr int kComponents = mechanics::kStrainComponents;

/// The per-voxel tangent entry count, row-major `K[a*kComponents + b]`.
constexpr int kTangentComponents = kComponents * kComponents;

/// The number of normal (diagonal) components, in TFEL order (xx, yy, zz), as
/// in `IsotropicLaw`.
constexpr int kNormalComponents = 3;

/// The true-shear factor: `sigma_xy = 2 mu eps_xy`, so the isotropic tangent's
/// shear-shear diagonal reads `2 mu`, never `mu`. Shared by the isotropic
/// stiffness and by the volumetric part of the acoustic tensor.
constexpr double kShearFactor = 2.0;

/// The factor of the ellipticity condition `3 lambda + 2 mu > 0` (that
/// combination is `3 K`, three times the bulk modulus).
constexpr double kEllipticityFactor = 3.0;

/**
 * \brief The pinned floor on a band voxel's `|n|`.
 *
 * The geometry's contract is a UNIT normal for every band voxel, so anything
 * above this floor is a direction and is renormalised before use (a
 * hand-authored fixture's `(1,1,1)/sqrt(3)` carries a couple of ulps of
 * length, and refusing that would be pedantry). At or below the floor there is
 * no direction left: the acoustic tensor would be built from a vector that
 * carries no interface orientation, which is a construction bug and is refused
 * -- the note's D4 rule, "`|n|` below the floor in an interface voxel refused".
 */
constexpr double kNormalFloor = 1e-12;

/// A 6x6 stiffness in the stored true-shear order, row-major.
using Stiffness = std::array<double, kTangentComponents>;
/// A 6-component stress or strain vector in the stored true-shear order.
using VoigtVector = std::array<double, kComponents>;
/// A 3-vector (a normal, or the jump vector `a`).
using Vector3 = std::array<double, 3>;
/// A 3x3 matrix, row-major.
using Matrix3 = std::array<double, 9>;

/**
 * \brief The local shape of a field, for the refusal messages.
 *
 * \param f The field to describe.
 * \return `"(Nx, Ny, Nz)"` of the LOCAL slab.
 */
std::string shape_of(const Field<double>& f) {
  return "(" + std::to_string(f.extent(0)) + ", " +
         std::to_string(f.extent(1)) + ", " + std::to_string(f.extent(2)) + ")";
}

/**
 * \brief The isotropic stiffness `sigma = lambda tr(eps) I + 2 mu eps` in the
 *        stored true-shear order.
 *
 * The branch structure and the arithmetic are `IsotropicLaw`'s own (the normal
 * block `lambda + 2 mu` on the diagonal and `lambda` off it, the shear block
 * `2 mu` on its diagonal, structural zeros elsewhere), which is what makes a
 * pure-phase voxel's `C*` reproduce the M5 tangent EXACTLY rather than to a
 * tolerance.
 *
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \return The 6x6 stiffness, row-major `K[a*kComponents + b]`.
 */
Stiffness isotropic_stiffness(double lambda, double mu) {
  Stiffness stiffness{};  // value-initialised: every entry starts at 0.0
  for (int a = 0; a < kComponents; ++a) {
    for (int b = 0; b < kComponents; ++b) {
      double value = 0.0;
      if (a < kNormalComponents && b < kNormalComponents) {
        value = (a == b) ? lambda + kShearFactor * mu : lambda;
      } else if (a == b) {
        value = kShearFactor * mu;
      }
      stiffness[static_cast<std::size_t>(a * kComponents + b)] = value;
    }
  }
  return stiffness;
}

/**
 * \brief The acoustic tensor `D(C)_ik = C_ijkl n_j n_l` of an isotropic phase.
 *
 * For `C_ijkl = lambda delta_ij delta_kl + mu (delta_ik delta_jl + delta_il
 * delta_jk)` the contraction is `(lambda + mu) n_i n_k + mu delta_ik`. The
 * closed form is used instead of reconstructing the fourth-order tensor from
 * the 6x6 because it is the same object for an isotropic phase and it is
 * exact: the driver's Backus fixture (`C*_xx` = the harmonic mean of
 * `lambda + 2 mu` for `n` along x) is the measurement that pins it.
 *
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \param n      The unit interface normal.
 * \return The 3x3 acoustic tensor, row-major.
 */
Matrix3 acoustic_tensor(double lambda, double mu, const Vector3& n) {
  Matrix3 tensor{};
  const double longitudinal = lambda + mu;
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) {
      const double identity = (i == k) ? 1.0 : 0.0;
      tensor[static_cast<std::size_t>(i * 3 + k)] =
          longitudinal * n[static_cast<std::size_t>(i)] *
              n[static_cast<std::size_t>(k)] +
          mu * identity;
    }
  }
  return tensor;
}

/**
 * \brief The product of a symmetric 3x3 tensor (given in true-shear Voigt
 *        components) with a vector: `(M n)_i = M_ij n_j`.
 *
 * The off-diagonal Voigt slots are the tensor's own `xy`, `xz`, `yz` entries
 * (true components), so the symmetric matrix is assembled once and multiplied
 * once; no engineering-shear factor enters.
 *
 * \param voigt The symmetric tensor in the stored true-shear order.
 * \param n     The vector to multiply by.
 * \return `M n`.
 */
Vector3 symmetric_matvec(const VoigtVector& voigt, const Vector3& n) {
  Vector3 out{};
  out[0] = voigt[0] * n[0] + voigt[3] * n[1] + voigt[4] * n[2];
  out[1] = voigt[3] * n[0] + voigt[1] * n[1] + voigt[5] * n[2];
  out[2] = voigt[4] * n[0] + voigt[5] * n[1] + voigt[2] * n[2];
  return out;
}

/**
 * \brief The 6x6 stiffness applied to a true-shear strain vector.
 *
 * `sigma_a = C_ab eps_b` is the definition of the stored 6x6, so this is the
 * whole of the constitutive product -- the same expression `stress()` runs
 * per voxel, kept separate because the assembly needs it for basis vectors.
 *
 * \param stiffness The 6x6 stiffness, row-major.
 * \param strain    The true-shear strain vector.
 * \return The true-shear stress vector.
 */
VoigtVector apply_stiffness(const Stiffness& stiffness,
                            const VoigtVector& strain) {
  VoigtVector stress{};
  for (int a = 0; a < kComponents; ++a) {
    double value = 0.0;
    for (int b = 0; b < kComponents; ++b) {
      value += stiffness[static_cast<std::size_t>(a * kComponents + b)] *
               strain[static_cast<std::size_t>(b)];
    }
    stress[static_cast<std::size_t>(a)] = value;
  }
  return stress;
}

/**
 * \brief The symmetric outer product `a (x)^s n = (a (x) n + n (x) a) / 2` in
 *        true-shear Voigt components.
 *
 * The diagonal slots carry `a_i n_i`; each off-diagonal slot carries the
 * TENSOR component `(a_i n_j + n_i a_j)/2` -- the half is the symmetrisation,
 * not an engineering-shear factor, and it is what keeps `eps_1 - eps_2 =
 * a (x)^s n` true in the stored components.
 *
 * \param a The jump vector.
 * \param n The unit interface normal.
 * \return The symmetric tensor in the stored true-shear order.
 */
VoigtVector symmetric_outer(const Vector3& a, const Vector3& n) {
  VoigtVector out{};
  out[0] = a[0] * n[0];
  out[1] = a[1] * n[1];
  out[2] = a[2] * n[2];
  out[3] = 0.5 * (a[0] * n[1] + n[0] * a[1]);
  out[4] = 0.5 * (a[0] * n[2] + n[0] * a[2]);
  out[5] = 0.5 * (a[1] * n[2] + n[1] * a[2]);
  return out;
}

/**
 * \brief Solve a 3x3 system by Gaussian elimination with partial pivoting.
 *
 * Hand-rolled on purpose: the M5 Newton driver's precedent is that a 3x3 solve
 * is smaller than any LAPACK call's overhead, and the project links no dense
 * linear algebra. The matrix is `f_2 D(C_1) + f_1 D(C_2)`, positive definite
 * for any admissible Lame pair, so no pivot is small; the guard exists so that
 * a future non-elliptic pair is a named refusal rather than an infinity.
 *
 * \param matrix The 3x3 matrix, row-major (taken by value: it is eliminated in
 *               place).
 * \param rhs    The right-hand side (taken by value, for the same reason).
 * \return The solution vector.
 * \throws std::runtime_error If every candidate pivot of a column vanishes
 *         (the matrix is singular).
 */
Vector3 solve3(Matrix3 matrix, Vector3 rhs) {
  for (int column = 0; column < 3; ++column) {
    int pivot = column;
    double magnitude = std::abs(
        matrix[static_cast<std::size_t>(column * 3 + column)]);
    for (int row = column + 1; row < 3; ++row) {
      const double candidate =
          std::abs(matrix[static_cast<std::size_t>(row * 3 + column)]);
      if (candidate > magnitude) {
        magnitude = candidate;
        pivot = row;
      }
    }
    if (!(magnitude > 0.0)) {
      throw std::runtime_error(
          "LaminateLaw: the laminate system is singular (a non-elliptic "
          "stiffness pair); the ellipticity guard at construction should have "
          "refused it");
    }
    if (pivot != column) {
      for (int c = 0; c < 3; ++c) {
        std::swap(matrix[static_cast<std::size_t>(pivot * 3 + c)],
                  matrix[static_cast<std::size_t>(column * 3 + c)]);
      }
      std::swap(rhs[static_cast<std::size_t>(pivot)],
                rhs[static_cast<std::size_t>(column)]);
    }
    for (int row = column + 1; row < 3; ++row) {
      const double factor =
          matrix[static_cast<std::size_t>(row * 3 + column)] /
          matrix[static_cast<std::size_t>(column * 3 + column)];
      for (int c = column; c < 3; ++c) {
        matrix[static_cast<std::size_t>(row * 3 + c)] -=
            factor * matrix[static_cast<std::size_t>(column * 3 + c)];
      }
      rhs[static_cast<std::size_t>(row)] -=
          factor * rhs[static_cast<std::size_t>(column)];
    }
  }
  Vector3 solution{};
  for (int row = 2; row >= 0; --row) {
    double value = rhs[static_cast<std::size_t>(row)];
    for (int c = row + 1; c < 3; ++c) {
      value -= matrix[static_cast<std::size_t>(row * 3 + c)] *
               solution[static_cast<std::size_t>(c)];
    }
    solution[static_cast<std::size_t>(row)] =
        value / matrix[static_cast<std::size_t>(row * 3 + row)];
  }
  return solution;
}

/**
 * \brief Refuse a non-physical Lame pair, naming the phase and the values.
 *
 * The ellipticity requirement is `mu > 0` and `3 lambda + 2 mu > 0` (the
 * latter is `3 K > 0` with `K` the bulk modulus). The predicate
 * `!(value > 0.0)` catches NaN (every comparison with NaN is false), both
 * infinities and zero/negative values, so a single expression covers the whole
 * contract -- the `IsotropicLaw` idiom, kept for consistency of the messages.
 *
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \param phase  Which phase ("phase 1" / "phase 2"), for the message.
 * \throws std::invalid_argument If the pair is not elliptic.
 */
void check_elliptic(double lambda, double mu, const char* phase) {
  if (!std::isfinite(lambda) || !std::isfinite(mu) ||
      !(mu > 0.0) ||
      !(kEllipticityFactor * lambda + kShearFactor * mu > 0.0)) {
    throw std::invalid_argument(
        std::string("LaminateLaw: ") + phase + " is not elliptic (lambda = " +
        std::to_string(lambda) + ", mu = " + std::to_string(mu) +
        "); the isotropy requirement is mu > 0 and 3 lambda + 2 mu > 0, "
        "because the laminate's acoustic tensor must stay positive definite");
  }
}

}  // namespace

/**
 * \brief Construct the law: validate, then assemble every voxel's `C*`.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in LaminateLaw.h. The order is load-bearing: the phases are validated before
 * any field is allocated (a non-elliptic pair can never produce a meaningful
 * tangent), the geometry's four fields are compared before any voxel is
 * touched, and the pure-voxel branch is checked BEFORE the band branch so a
 * fallback voxel's exact 0/1 fraction can never enter the 3x3 system (where a
 * division by the fraction-weighted matrix would still be finite but the
 * intended answer is the pure phase's own stiffness).
 *
 * \throws std::invalid_argument On a non-elliptic Lame pair, disagreeing
 *         geometry extents, a fraction outside `[0, 1]`, a non-finite normal
 *         component, or a band voxel whose `|n|` is below the pinned floor.
 * \throws std::runtime_error If a 3x3 solve is singular (unreachable for an
 *         elliptic pair; refused rather than inf'd).
 */
LaminateLaw::LaminateLaw(const InterfaceGeometry& geometry, double lambda1,
                         double mu1, double lambda2, double mu2)
    : stiffness_ratio_(0.0), band_voxels_(0) {
  check_elliptic(lambda1, mu1, "phase 1");
  check_elliptic(lambda2, mu2, "phase 2");

  const std::array<const Field<double>*, 4> geometry_fields = {
      &geometry.f2, &geometry.nx, &geometry.ny, &geometry.nz};
  const std::array<const char*, 4> geometry_names = {"f2", "nx", "ny", "nz"};
  const int nx = geometry.f2.extent(0);
  const int ny = geometry.f2.extent(1);
  const int nz = geometry.f2.extent(2);
  for (std::size_t a = 0; a < geometry_fields.size(); ++a) {
    const Field<double>& field = *geometry_fields[a];
    if (field.extent(0) != nx || field.extent(1) != ny ||
        field.extent(2) != nz) {
      throw std::invalid_argument(
          "LaminateLaw: the geometry's " + std::string(geometry_names[a]) +
          " has local shape " + shape_of(field) + " but f2 has local shape (" +
          std::to_string(nx) + ", " + std::to_string(ny) + ", " +
          std::to_string(nz) +
          "); the fractions and the normals must describe one slab");
    }
  }

  // The stiffness ratio is a phase-pair property (the note sec 3.5's
  // degeneracy diagnostic), so it is independent of the geometry.
  const double longitudinal1 = lambda1 + kShearFactor * mu1;
  const double longitudinal2 = lambda2 + kShearFactor * mu2;
  const double largest =
      (longitudinal1 > longitudinal2) ? longitudinal1 : longitudinal2;
  const double smallest =
      (longitudinal1 > longitudinal2) ? longitudinal2 : longitudinal1;
  stiffness_ratio_ = largest / smallest;
  // The geometry's own band count is the precompute's monitor (the note's
  // results-JSON row); a fallback voxel reaches this law as a pure voxel but
  // still counts as an interface voxel upstream, and keeping the precompute's
  // number is what makes the two records agree.
  band_voxels_ = geometry.band_voxels;

  cstar_.reserve(static_cast<std::size_t>(kTangentComponents));
  for (int a = 0; a < kTangentComponents; ++a) {
    cstar_.emplace_back("cstar_" + std::to_string(a), nx, ny, nz);
  }

  const Stiffness stiffness1 = isotropic_stiffness(lambda1, mu1);
  const Stiffness stiffness2 = isotropic_stiffness(lambda2, mu2);

  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double f2 = geometry.f2.host(i, j, k);
        // The note's D4 guard: a fraction outside [0, 1] is a construction bug
        // (the geometry is inconsistent with the band definition), refused
        // loudly -- never clamped. NaN is caught by the same predicate.
        if (!(f2 >= 0.0 && f2 <= 1.0)) {
          throw std::invalid_argument(
              "LaminateLaw: f2(" + std::to_string(i) + ", " +
              std::to_string(j) + ", " + std::to_string(k) + ") = " +
              std::to_string(f2) +
              " is outside [0, 1] (the geometry is inconsistent with the band "
              "definition -- a loud refusal, never a clamp)");
        }

        Stiffness values{};
        if (f2 == 0.0) {
          values = stiffness1;
        } else if (f2 == 1.0) {
          values = stiffness2;
        } else {
          const double f1 = 1.0 - f2;

          const Vector3 raw{geometry.nx.host(i, j, k),
                            geometry.ny.host(i, j, k),
                            geometry.nz.host(i, j, k)};
          if (!std::isfinite(raw[0]) || !std::isfinite(raw[1]) ||
              !std::isfinite(raw[2])) {
            throw std::invalid_argument(
                "LaminateLaw: the normal at (" + std::to_string(i) + ", " +
                std::to_string(j) + ", " + std::to_string(k) +
                ") is not finite; a band voxel needs a direction");
          }
          const double magnitude = std::hypot(raw[0], raw[1], raw[2]);
          if (!(magnitude >= kNormalFloor)) {
            throw std::invalid_argument(
                "LaminateLaw: the normal at (" + std::to_string(i) + ", " +
                std::to_string(j) + ", " + std::to_string(k) + ") has |n| = " +
                std::to_string(magnitude) +
                " (below the pinned floor): a band voxel with fraction " +
                std::to_string(f2) +
                " has no interface direction -- the band definition and the "
                "normal must agree (refused, never a default direction)");
          }
          const Vector3 normal{raw[0] / magnitude, raw[1] / magnitude,
                               raw[2] / magnitude};

          const Matrix3 acoustic1 = acoustic_tensor(lambda1, mu1, normal);
          const Matrix3 acoustic2 = acoustic_tensor(lambda2, mu2, normal);
          Matrix3 system{};
          for (std::size_t e = 0; e < system.size(); ++e) {
            system[e] = f2 * acoustic1[e] + f1 * acoustic2[e];
          }

          // One 3x3 solve per strain basis vector; the columns are the
          // effective stiffness itself, because the rule is linear in <eps>.
          std::array<VoigtVector, kComponents> columns{};
          for (int b = 0; b < kComponents; ++b) {
            VoigtVector basis{};
            basis[static_cast<std::size_t>(b)] = 1.0;
            const VoigtVector stress1 = apply_stiffness(stiffness1, basis);
            const VoigtVector stress2 = apply_stiffness(stiffness2, basis);

            VoigtVector jump{};
            for (int e = 0; e < kComponents; ++e) {
              jump[static_cast<std::size_t>(e)] =
                  stress2[static_cast<std::size_t>(e)] -
                  stress1[static_cast<std::size_t>(e)];
            }
            const Vector3 rhs = symmetric_matvec(jump, normal);
            const Vector3 a = solve3(system, rhs);
            const VoigtVector jump_strain = symmetric_outer(a, normal);
            const VoigtVector from1 =
                apply_stiffness(stiffness1, jump_strain);
            const VoigtVector from2 =
                apply_stiffness(stiffness2, jump_strain);
            for (int e = 0; e < kComponents; ++e) {
              const double base =
                  f1 * stress1[static_cast<std::size_t>(e)] +
                  f2 * stress2[static_cast<std::size_t>(e)];
              columns[static_cast<std::size_t>(b)]
                     [static_cast<std::size_t>(e)] =
                  base + f1 * f2 *
                             (from1[static_cast<std::size_t>(e)] -
                              from2[static_cast<std::size_t>(e)]);
            }
          }
          // C*_{ab} is the a-component of the stress under the unit true
          // strain e_b: the column b of the rule IS row/column b of C*.
          for (int a = 0; a < kComponents; ++a) {
            for (int b = 0; b < kComponents; ++b) {
              values[static_cast<std::size_t>(a * kComponents + b)] =
                  columns[static_cast<std::size_t>(b)]
                         [static_cast<std::size_t>(a)];
            }
          }
        }

        for (int e = 0; e < kTangentComponents; ++e) {
          cstar_[static_cast<std::size_t>(e)].host(i, j, k) =
              values[static_cast<std::size_t>(e)];
        }
      }
    }
  }
}

/**
 * \brief The pointwise laminate stress `sigma = C*(x) : eps`.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in LaminateLaw.h. The two phases are deliberate (the `IsotropicLaw`
 * discipline): every refusal -- component count, slab shape, non-finite strain
 * -- completes serially before anything is written, so a refused call leaves
 * `sigma` untouched, and the kernel that follows cannot throw.
 *
 * \throws std::invalid_argument On a component-count or slab-shape mismatch.
 * \throws std::runtime_error On the first non-finite strain value.
 */
void LaminateLaw::stress(const std::vector<Field<double>>& strain,
                         std::vector<Field<double>>& sigma) {
  const std::size_t n_components = static_cast<std::size_t>(kComponents);
  if (strain.size() != n_components || sigma.size() != n_components) {
    throw std::invalid_argument(
        "LaminateLaw::stress: expected " + std::to_string(n_components) +
        " strain and " + std::to_string(n_components) +
        " stress components, got " + std::to_string(strain.size()) + " and " +
        std::to_string(sigma.size()));
  }
  const int nx = cstar_[0].extent(0);
  const int ny = cstar_[0].extent(1);
  const int nz = cstar_[0].extent(2);
  for (int a = 0; a < kComponents; ++a) {
    const Field<double>& test = strain[static_cast<std::size_t>(a)];
    const Field<double>& out = sigma[static_cast<std::size_t>(a)];
    if (test.extent(0) != nx || test.extent(1) != ny ||
        test.extent(2) != nz) {
      throw std::invalid_argument(
          "LaminateLaw::stress: strain_" + std::to_string(a) +
          " has local shape " + shape_of(test) + " but the assembled C* has " +
          shape_of(cstar_[0]));
    }
    if (out.extent(0) != nx || out.extent(1) != ny || out.extent(2) != nz) {
      throw std::invalid_argument(
          "LaminateLaw::stress: sigma_" + std::to_string(a) +
          " has local shape " + shape_of(out) + " but the assembled C* has " +
          shape_of(cstar_[0]));
    }
  }
  for (int a = 0; a < kComponents; ++a) {
    const Field<double>& test = strain[static_cast<std::size_t>(a)];
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double value = test.host(i, j, k);
          if (!std::isfinite(value)) {
            throw std::runtime_error(
                "LaminateLaw::stress: strain_" + std::to_string(a) + "(" +
                std::to_string(i) + ", " + std::to_string(j) + ", " +
                std::to_string(k) + ") = " + std::to_string(value) +
                " is not finite (the seam's loud refusal, LocalLaw.h)");
          }
        }
      }
    }
  }

  for (int a = 0; a < kComponents; ++a) {
    Field<double>& out = sigma[static_cast<std::size_t>(a)];
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D c) {
      double value = 0.0;
      for (int b = 0; b < kComponents; ++b) {
        value +=
            cstar_[static_cast<std::size_t>(a * kComponents + b)].host(
                c.i, c.j, c.k) *
            strain[static_cast<std::size_t>(b)].host(c.i, c.j, c.k);
      }
      out.host(c.i, c.j, c.k) = value;
    });
  }
}

/**
 * \brief The stress and the consistent tangent, which IS the assembled C*.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in LaminateLaw.h. The tangent is rebuilt with named entries when the caller's
 * vector has the wrong size (as `IsotropicLaw` does -- `Field` is not
 * default-constructible, so a resize cannot be a `resize`), validated before
 * anything is written, and then filled with a deep copy of the assembled
 * fields: the seam's contract is that the buffers belong to the CALLER, so the
 * law must never hand out its own storage.
 *
 * \throws std::invalid_argument On a tangent slab-shape mismatch, or from
 *         `stress()` on a strain mismatch.
 * \throws std::runtime_error On the first non-finite strain value (from
 *         `stress()`).
 */
void LaminateLaw::stress_and_tangent(
    const std::vector<Field<double>>& strain,
    std::vector<Field<double>>& sigma,
    std::vector<Field<double>>& tangent) {
  const int nx = cstar_[0].extent(0);
  const int ny = cstar_[0].extent(1);
  const int nz = cstar_[0].extent(2);
  const std::size_t n_entries = static_cast<std::size_t>(kTangentComponents);
  if (tangent.size() != n_entries) {
    tangent.clear();
    tangent.reserve(n_entries);
    for (int a = 0; a < kTangentComponents; ++a) {
      tangent.emplace_back("K_" + std::to_string(a), nx, ny, nz);
    }
  }
  for (int a = 0; a < kTangentComponents; ++a) {
    const Field<double>& entry = tangent[static_cast<std::size_t>(a)];
    if (entry.extent(0) != nx || entry.extent(1) != ny ||
        entry.extent(2) != nz) {
      throw std::invalid_argument(
          "LaminateLaw::stress_and_tangent: tangent_" + std::to_string(a) +
          " has local shape " + shape_of(entry) +
          " but the assembled C* has " + shape_of(cstar_[0]));
    }
  }

  // The stress first (it carries the strain validation), then the copy: a
  // refused call leaves both outputs untouched.
  stress(strain, sigma);

  for (int a = 0; a < kTangentComponents; ++a) {
    Field<double>& entry = tangent[static_cast<std::size_t>(a)];
    const Field<double>& source = cstar_[static_cast<std::size_t>(a)];
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D c) {
      entry.host(c.i, c.j, c.k) = source.host(c.i, c.j, c.k);
    });
  }
}

}  // namespace composite
}  // namespace homogenization
}  // namespace alouette
