// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file m5_fixtures.h
 * \brief M5 reference fixtures: the TFEL component conventions, the
 *        (lambda, mu) phase tables, the voxel rasterizers, the noisy-iterate
 *        perturber and the load-sweep harness shared by the `m5.*` checks.
 * \author Tommaso Barani
 *
 * This header is REFERENCE MATH, not a check: it is the in-test counterpart of
 * `gold.h` (sampled values) and of the closed forms in `laminate_stiffness.h`.
 * The fixtures it builds are the media the M5 checks homogenize, and the
 * conventions it names are the ones every comparison below depends on, so a
 * silent error here would corrupt every check that cites it. The derivations
 * and the numeric anchors that pin them live in `laminate_stiffness.h` and in
 * the checks themselves; this file only has to be unambiguous.
 *
 * FOUR house disciplines are baked in, each the m4 precedent:
 *
 * - **The MEASURED fraction, never the nominal.** A disk of nominal 25 % area
 *   fraction does not contain 25 % of the voxels (the boundary shell is not
 *   voxel-aligned), and the laminate splits on voxel boundaries. Every
 *   rasterizer therefore COUNTS what it wrote and returns the realised counts
 *   and volume fractions; the reference computations take those, never the
 *   number the fixture was designed for (the m4 disk and `m4.laminate_2d`
 *   both work this way).
 * - **The cell-CENTRE convention** (`tests/test_m4_symmetry.cxx`'s raster):
 *   a voxel belongs to phase 2 when its centre `(i + 0.5, j + 0.5[, k + 0.5])`
 *   lies inside the inclusion. The domain `[0, N]^d` with `h = 1` then has its
 *   geometric centre exactly on a cell centre, so a centred disk/sphere is
 *   exactly mirror-symmetric -- which some `m5.*` checks rely on.
 * - **The NOISY iterate** (the m4 laminate discipline): the sweep starts from
 *   a deterministic, periodic, zero-mean perturbation of the strain iterate,
 *   so a solve must FIND the answer rather than start on it. A clean start on
 *   the series load is already the exact solution, and that half of the check
 *   would pass vacuously.
 * - **One solve, one COLUMN.** `MechanicsCell::solve()` writes the effective
 *   stiffness column of the applied unit load into `mean_stress`; the sweep
 *   collects the per-load evidence (eta, iterations, converged) beside it,
 *   because an unconverged column that silently enters a `C*` comparison is
 *   exactly what the evidence exists to refuse.
 *
 * The 2D component set is GENERALIZED PLANE STRAIN (docs/DESIGN_M5_ELASTICITY
 * .md section 2): all six components are carried, `eps_zz == 0` is a
 * CONSTRAINT (`sigma_zz` is a reaction, not an unknown), and the five unit
 * loads are `{11, 22, 12, 13, 23}` -- the anti-plane block `{13, 23}` is part
 * of the 2D set (it is where the M4-continuity proof lives). The zz load
 * (index 2) is refused by the driver.
 *
 * FRAMES. The rasterizers work in the FIELD's own index frame: at np = 1
 * (where every closed-form comparison runs) that is the global frame; an MPI
 * caller that needs a global-index fixture builds its own pattern, exactly as
 * the m4 rank-invariance test does. The perturber is likewise the serial
 * frame form; its noise is a product of single Fourier modes of the local
 * extents, periodic and exactly zero-mean in exact arithmetic, so it moves the
 * iterate off the answer without confounding the k = 0 bookkeeping.
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace m5ref {

// ---------------------------------------------------------------------------
// The component conventions
// ---------------------------------------------------------------------------

/// The TFEL component order: xx, yy, zz, xy, xz, yz = 0..5, with TRUE tensor
/// shear components (never doubled) -- the order of `kStrainComponents` in
/// `alouette/homogenization/mechanics/LocalLaw.h`, measured against MFront/MGIS
/// (docs/DESIGN_M5_ELASTICITY.md section 3(g)-iii).
inline constexpr int kCompXX = 0;
/// The TFEL yy index (see the order above).
inline constexpr int kCompYY = 1;
/// The TFEL zz index (see the order above).
inline constexpr int kCompZZ = 2;
/// The TFEL xy index (see the order above).
inline constexpr int kCompXY = 3;
/// The TFEL xz index (see the order above).
inline constexpr int kCompXZ = 4;
/// The TFEL yz index (see the order above).
inline constexpr int kCompYZ = 5;

/**
 * \brief The 2D generalized-plane-strain load set: xx, yy, xy, xz, yz.
 *
 * Five unit loads. `zz` (index 2) is absent by construction: in a 2D run
 * `eps_zz == 0` is the constraint and `sigma_zz` a reaction, so the driver
 * refuses the zz load (docs/DESIGN_M5_ELASTICITY.md section 2).
 */
inline constexpr std::array<int, 5> kLoadComponents2d = {
    kCompXX, kCompYY, kCompXY, kCompXZ, kCompYZ};

/// The 3D load set: all six TFEL components.
inline constexpr std::array<int, 6> kLoadComponents3d = {
    kCompXX, kCompYY, kCompZZ, kCompXY, kCompXZ, kCompYZ};

// ---------------------------------------------------------------------------
// The shared return types
// ---------------------------------------------------------------------------

/**
 * \brief A stored 6x6 stiffness in the TRUE-component convention.
 *
 * `at(ij, kl)` is the coefficient multiplying `eps_kl` in `sigma_ij`, both in
 * the TFEL order with true tensor shear components: the stored
 * `at(kCompXY, kCompXY)` of an isotropic phase is `2 mu`, not `mu` (the
 * measured MGIS convention, note section 3(g)-iii). This is the shared return
 * type of both the exact closed forms (`laminate_stiffness.h`) and the
 * measured load sweeps below, so a comparison never has to translate between
 * two storage conventions.
 */
struct Stiffness6 {
  /// The entries; default zero.
  std::array<std::array<double, alouette::homogenization::mechanics::kStrainComponents>,
             alouette::homogenization::mechanics::kStrainComponents>
      c{};

  /**
   * \brief Read one entry.
   * \param ij The stress component (TFEL order, 0..5).
   * \param kl The strain component (TFEL order, 0..5).
   * \return The stored coefficient.
   */
  double at(int ij, int kl) const { return c[ij][kl]; }

  /**
   * \brief Write one entry.
   * \param ij The stress component (TFEL order, 0..5).
   * \param kl The strain component (TFEL order, 0..5).
   * \return A reference to the entry.
   */
  double& at(int ij, int kl) { return c[ij][kl]; }
};

/**
 * \brief The measured voxel counts and volume fractions of a two-phase
 *        fixture.
 *
 * Phase 1 is the matrix (or the first layer / the `i < split` block); phase 2
 * is the inclusion (or the second layer). The fractions are computed from the
 * counts, so `f1 + f2` is 1 up to summation roundoff and both are exactly
 * what the raster wrote (the MEASURED-fraction discipline; the nominal design
 * value is never used by a reference).
 */
struct VoxelFractions {
  /// The number of voxels written as phase 1.
  long long count1 = 0;
  /// The number of voxels written as phase 2.
  long long count2 = 0;
  /// The measured volume fraction of phase 1, `count1 / (count1 + count2)`.
  double f1 = 0.0;
  /// The measured volume fraction of phase 2, `count2 / (count1 + count2)`.
  double f2 = 0.0;
};

/**
 * \brief An isotropic phase's Lame pair.
 *
 * The tables below give Young's modulus and Poisson's ratio the pair came
 * from, and the formulas
 * `lambda = E nu / ((1 + nu)(1 - 2 nu))`, `mu = E / (2 (1 + nu))`.
 */
struct PhaseModuli {
  /// The first Lame coefficient.
  double lambda = 0.0;
  /// The shear modulus.
  double mu = 0.0;
};

/**
 * \brief Willot's nu = 0.25 convention: `lambda == mu` (his 3D fixtures).
 *
 * Phase 1 (index 0): E = 1.0 -> (0.4, 0.4). Phase 2 (index 1): E = 10.0 ->
 * (4.0, 4.0). The contrast is 10.
 *
 * THE `lambda == mu` COINCIDENCE IS LOAD-BEARING AND BLINDING: at
 * `lambda0 == mu0` the paper's printed eq. (24) and its transpose coincide
 * (note section 3a), so a fixture built only on this table cannot referee the
 * transposition error class. The `m5.monitor_equilibrium` check REQUIRES the
 * off-nu table below for exactly that reason.
 */
inline constexpr std::array<PhaseModuli, 2> kWillotPhases = {
    {{0.4, 0.4}, {4.0, 4.0}}};

/**
 * \brief The off-nu pair: nu = 0.3, so `lambda != mu` for both phases.
 *
 * Phase 1 (index 0): E = 1.3 -> (0.75, 0.5). Phase 2 (index 1): E = 13.0 ->
 * (7.5, 5.0). The contrast is 10 and every number is round: at nu = 0.3 the
 * formulas give `lambda = (3/4) E`, `mu = E/2`.
 *
 * Required by `m5.monitor_equilibrium`: the monitor must see `lambda0 != mu0`
 * (the driver's midpoint of the extremes is then lambda0 != mu0 as well), the
 * only regime where the eq. (24) transposition is observable (note section
 * 3a: the printed and corrected assemblies coincide at `lambda0 == mu0`).
 */
inline constexpr std::array<PhaseModuli, 2> kOffNuPhases = {
    {{0.75, 0.5}, {7.5, 5.0}}};

// ---------------------------------------------------------------------------
// Shared constants
// ---------------------------------------------------------------------------

/// 2 pi; a named constant because strict `-std=c++20` has no `M_PI`. The
/// noise pattern's frequencies and phase steps derive from it.
inline constexpr double kTwoPi = 6.283185307179586;

/// The deterministic noisy-iterate amplitude (the m4 constant,
/// `tests/test_m4_laminate_2d.cxx`): large enough that a clean start cannot
/// be mistaken for a converged solve.
inline constexpr double kNoiseAmplitude = 0.3;

/// The per-component phase step of the noise pattern: `kTwoPi / 12`, so the
/// six components carry six distinct single-mode patterns. A named constant:
/// it is a convention, not a tunable.
inline constexpr double kNoisePhaseStep = kTwoPi / 12.0;

// ---------------------------------------------------------------------------
// The rasterizers
// ---------------------------------------------------------------------------

/**
 * \brief Fill a 2D disk inclusion into (lambda, mu) fields, cell-centre rule.
 *
 * A voxel is phase 2 (the inclusion) iff its centre `(i + 0.5, j + 0.5)` lies
 * within `radius` of `(cx, cy)`; the squared-distance test matches
 * `tests/test_m4_symmetry.cxx`'s raster, and with `h = 1` the centre and
 * radius are plain cell counts (the fixture's own frame; see the file
 * header). Every `k`-plane is written identically: a 2D fixture has `Nz = 1`,
 * so there is exactly one plane; a 3D caller gets the same disk stacked (a
 * cylinder), which is stated rather than implied.
 *
 * \param lambda   OUT: the per-voxel first Lame coefficient.
 * \param mu       OUT: the per-voxel shear modulus.
 * \param lambda1  Phase 1 (matrix) first Lame coefficient.
 * \param mu1      Phase 1 (matrix) shear modulus.
 * \param lambda2  Phase 2 (inclusion) first Lame coefficient.
 * \param mu2      Phase 2 (inclusion) shear modulus.
 * \param cx       The disk centre along x, in voxel units.
 * \param cy       The disk centre along y, in voxel units.
 * \param radius   The disk radius, in voxel units.
 * \return The MEASURED voxel counts and volume fractions of the two phases.
 * \throws std::invalid_argument If the two fields' extents differ.
 */
inline VoxelFractions fill_disk(alouette::Field<double>& lambda,
                                alouette::Field<double>& mu, double lambda1,
                                double mu1, double lambda2, double mu2,
                                double cx, double cy, double radius) {
  if (lambda.extent(0) != mu.extent(0) || lambda.extent(1) != mu.extent(1) ||
      lambda.extent(2) != mu.extent(2)) {
    throw std::invalid_argument(
        "m5ref::fill_disk: lambda and mu must have the same extents");
  }
  const double r2 = radius * radius;
  VoxelFractions frac;
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        const double dx = (static_cast<double>(i) + 0.5) - cx;
        const double dy = (static_cast<double>(j) + 0.5) - cy;
        const bool inside = dx * dx + dy * dy <= r2;
        lambda.host(i, j, k) = inside ? lambda2 : lambda1;
        mu.host(i, j, k) = inside ? mu2 : mu1;
        if (inside) {
          ++frac.count2;
        } else {
          ++frac.count1;
        }
      }
    }
  }
  const double total =
      static_cast<double>(frac.count1 + frac.count2);
  frac.f1 = static_cast<double>(frac.count1) / total;
  frac.f2 = static_cast<double>(frac.count2) / total;
  return frac;
}

/**
 * \brief Fill a 3D sphere inclusion into (lambda, mu) fields, cell-centre
 *        rule (the 3D analogue of fill_disk).
 *
 * A voxel is phase 2 iff its centre `(i + 0.5, j + 0.5, k + 0.5)` lies within
 * `radius` of `(cx, cy, cz)`.
 *
 * \param lambda   OUT: the per-voxel first Lame coefficient.
 * \param mu       OUT: the per-voxel shear modulus.
 * \param lambda1  Phase 1 (matrix) first Lame coefficient.
 * \param mu1      Phase 1 (matrix) shear modulus.
 * \param lambda2  Phase 2 (inclusion) first Lame coefficient.
 * \param mu2      Phase 2 (inclusion) shear modulus.
 * \param cx       The sphere centre along x, in voxel units.
 * \param cy       The sphere centre along y, in voxel units.
 * \param cz       The sphere centre along z, in voxel units.
 * \param radius   The sphere radius, in voxel units.
 * \return The MEASURED voxel counts and volume fractions of the two phases.
 * \throws std::invalid_argument If the two fields' extents differ.
 */
inline VoxelFractions fill_sphere(alouette::Field<double>& lambda,
                                  alouette::Field<double>& mu, double lambda1,
                                  double mu1, double lambda2, double mu2,
                                  double cx, double cy, double cz,
                                  double radius) {
  if (lambda.extent(0) != mu.extent(0) || lambda.extent(1) != mu.extent(1) ||
      lambda.extent(2) != mu.extent(2)) {
    throw std::invalid_argument(
        "m5ref::fill_sphere: lambda and mu must have the same extents");
  }
  const double r2 = radius * radius;
  VoxelFractions frac;
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        const double dx = (static_cast<double>(i) + 0.5) - cx;
        const double dy = (static_cast<double>(j) + 0.5) - cy;
        const double dz = (static_cast<double>(k) + 0.5) - cz;
        const bool inside = dx * dx + dy * dy + dz * dz <= r2;
        lambda.host(i, j, k) = inside ? lambda2 : lambda1;
        mu.host(i, j, k) = inside ? mu2 : mu1;
        if (inside) {
          ++frac.count2;
        } else {
          ++frac.count1;
        }
      }
    }
  }
  const double total = static_cast<double>(frac.count1 + frac.count2);
  frac.f1 = static_cast<double>(frac.count1) / total;
  frac.f2 = static_cast<double>(frac.count2) / total;
  return frac;
}

/**
 * \brief Fill an N-layer laminate with layers normal to x1 (the general
 *        variant; see the two-layer overload below).
 *
 * Layer `l` spans `widths[l]` voxels along x1 starting at the running offset;
 * the voxel at GLOBAL x-index `I` gets phase `phase_of_layer[l]`, and the
 * layer tables must tile the slab's global range exactly (every global index
 * of this field's voxels must fall in a layer, else the call throws -- a
 * fixture whose layers do not tile the grid would silently leave voxels
 * unassigned). Layers span every y and z. The widths and phases are given per
 * layer; the two phase moduli are the only two `(lambda, mu)` pairs (the
 * closed form `laminate_stiffness_x1` is two-phase; an N-layer stack of two
 * phases is still a two-phase medium, and its measured f2 is what the closed
 * form consumes -- the m4 five-layer precedent, `fill_five_layer`).
 *
 * \param lambda         OUT: the per-voxel first Lame coefficient.
 * \param mu             OUT: the per-voxel shear modulus.
 * \param widths         The layer widths in voxels along x1 (global x axis).
 * \param phase_of_layer The phase (1 or 2) of each layer, same length.
 * \param lambda1        Phase 1 first Lame coefficient.
 * \param mu1            Phase 1 shear modulus.
 * \param lambda2        Phase 2 first Lame coefficient.
 * \param mu2            Phase 2 shear modulus.
 * \return The MEASURED voxel counts and volume fractions of the two phases.
 * \throws std::invalid_argument On mismatched table lengths, a non-positive
 *         width, a phase other than 1 or 2, differing field extents, or a
 *         slab voxel not covered by the layer table.
 */
inline VoxelFractions fill_layers_x1(alouette::Field<double>& lambda,
                                     alouette::Field<double>& mu,
                                     const std::vector<int>& widths,
                                     const std::vector<int>& phase_of_layer,
                                     double lambda1, double mu1,
                                     double lambda2, double mu2) {
  if (lambda.extent(0) != mu.extent(0) || lambda.extent(1) != mu.extent(1) ||
      lambda.extent(2) != mu.extent(2)) {
    throw std::invalid_argument(
        "m5ref::fill_layers_x1: lambda and mu must have the same extents");
  }
  if (widths.size() != phase_of_layer.size() || widths.empty()) {
    throw std::invalid_argument(
        "m5ref::fill_layers_x1: widths and phase_of_layer must have the same "
        "non-zero length");
  }
  for (std::size_t l = 0; l < widths.size(); ++l) {
    if (widths[l] <= 0) {
      throw std::invalid_argument(
          "m5ref::fill_layers_x1: layer widths must be positive");
    }
    if (phase_of_layer[l] != 1 && phase_of_layer[l] != 2) {
      throw std::invalid_argument(
          "m5ref::fill_layers_x1: phases must be 1 or 2");
    }
  }
  VoxelFractions frac;
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        // The field's own frame: its first voxel is global x-index 0 (see the
        // file header on frames). Walk the layer table for this voxel.
        int start = 0;
        int phase = 0;
        for (std::size_t l = 0; l < widths.size(); ++l) {
          if (i >= start && i < start + widths[l]) {
            phase = phase_of_layer[l];
            break;
          }
          start += widths[l];
        }
        if (phase == 0) {
          throw std::invalid_argument(
              "m5ref::fill_layers_x1: the layer widths do not cover voxel i = " +
              std::to_string(i) + " of the field (the table must tile the "
              "field's x extent exactly)");
        }
        const bool second = (phase == 2);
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
  const double total = static_cast<double>(frac.count1 + frac.count2);
  frac.f1 = static_cast<double>(frac.count1) / total;
  frac.f2 = static_cast<double>(frac.count2) / total;
  return frac;
}

/**
 * \brief Fill a two-layer laminate with layers normal to x1: voxels with
 *        `i < split` are phase 1, the rest phase 2.
 *
 * The m4 `fill_two_layer` shape (`tests/test_m4_laminate_2d.cxx`), extended to
 * the `(lambda, mu)` pair. Delegating to the N-layer variant would need the
 * global x extent (unknown to a slab), so this overload partitions on the
 * global x index directly: with the serial frame, `split` is the plain
 * voxel split.
 *
 * \param lambda  OUT: the per-voxel first Lame coefficient.
 * \param mu      OUT: the per-voxel shear modulus.
 * \param lambda1 Phase 1 (first layer) first Lame coefficient.
 * \param mu1     Phase 1 (first layer) shear modulus.
 * \param lambda2 Phase 2 (second layer) first Lame coefficient.
 * \param mu2     Phase 2 (second layer) shear modulus.
 * \param split   The voxel index where phase 2 starts (a global x index).
 * \return The MEASURED voxel counts and volume fractions of the two phases.
 * \throws std::invalid_argument If the two fields' extents differ.
 */
inline VoxelFractions fill_layers_x1(alouette::Field<double>& lambda,
                                     alouette::Field<double>& mu,
                                     double lambda1, double mu1, double lambda2,
                                     double mu2, int split) {
  if (lambda.extent(0) != mu.extent(0) || lambda.extent(1) != mu.extent(1) ||
      lambda.extent(2) != mu.extent(2)) {
    throw std::invalid_argument(
        "m5ref::fill_layers_x1: lambda and mu must have the same extents");
  }
  VoxelFractions frac;
  for (int k = 0; k < lambda.extent(2); ++k) {
    for (int j = 0; j < lambda.extent(1); ++j) {
      for (int i = 0; i < lambda.extent(0); ++i) {
        const bool second = (i >= split);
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
  const double total = static_cast<double>(frac.count1 + frac.count2);
  frac.f1 = static_cast<double>(frac.count1) / total;
  frac.f2 = static_cast<double>(frac.count2) / total;
  return frac;
}

// ---------------------------------------------------------------------------
// The noisy-iterate perturber
// ---------------------------------------------------------------------------

/**
 * \brief Perturb the strain iterate deterministically, for the noisy-start
 *        discipline (the m4 laminate precedent).
 *
 * Every one of the six components is filled through the non-const
 * `MechanicsCell::strain(a)` accessor with
 *
 * \verbatim
 *   eps_a(i, j, k) += amplitude
 *                     * sin(2 pi i / nx + a * (2 pi / 12))
 *                     * cos(2 pi j / ny)
 *                     * cos(2 pi k / nz)
 * \endverbatim
 *
 * where `nx, ny, nz` are the field's own extents and `2 pi / 12` is the
 * per-component phase step (`kNoisePhaseStep`), so the six components carry
 * six distinct single-mode patterns. The pattern is periodic on the field and
 * EXACTLY zero-mean in exact arithmetic (a product of factors whose discrete
 * sums vanish over a full period), so it moves the iterate off the answer
 * without confounding the k = 0 bookkeeping; in a 2D run `k = 0` and the
 * last factor is 1. In a 2D run the zz component is perturbed too, and the
 * driver's k = 0 pin (`eps_zz == 0`) removes it on the first operator
 * application -- perturbing it is permitted, not required.
 *
 * ORDER MATTERS: `set_applied_strain` resets the iterate to `eps = E` and
 * clears the Anderson history, so the perturbation must FOLLOW it and PRECEDE
 * `solve()` -- the `run_one_load` harness below does exactly that. Call this
 * helper only on the serial frame: the noise is a function of the field's own
 * indices, so at np > 1 it is not a function of the global index (an MPI
 * rank-invariance check builds its own global-index perturbation, the m4
 * rank-invariance precedent).
 *
 * \param cell      The solver; its six `strain(a)` views are perturbed.
 * \param amplitude The perturbation amplitude; 0.0 leaves the iterate clean.
 */
inline void perturb_iterate(alouette::homogenization::mechanics::MechanicsCell& cell,
                            double amplitude = kNoiseAmplitude) {
  const int nx = cell.strain(0).extent(0);
  const int ny = cell.strain(0).extent(1);
  const int nz = cell.strain(0).extent(2);
  const double two_pi_over_nx = kTwoPi / static_cast<double>(nx);
  const double two_pi_over_ny = kTwoPi / static_cast<double>(ny);
  const double two_pi_over_nz = kTwoPi / static_cast<double>(nz);
  for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents; ++a) {
    alouette::Field<double>& eps = cell.strain(a);
    const double phase = static_cast<double>(a) * kNoisePhaseStep;
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          eps.host(i, j, k) +=
              amplitude *
              std::sin(two_pi_over_nx * static_cast<double>(i) + phase) *
              std::cos(two_pi_over_ny * static_cast<double>(j)) *
              std::cos(two_pi_over_nz * static_cast<double>(k));
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// The load-sweep harness
// ---------------------------------------------------------------------------

/**
 * \brief The controls one load's solve runs under.
 *
 * `max_iter` and `eta_tol` are REQUIRED (no defaults): every `m5.*` check
 * PRE-REGISTERS its margins (docs/DESIGN_M5_ELASTICITY.md section 6), and a
 * silent harness default would let a check run against a budget it never
 * chose. Only the noise has a defensible default (the house amplitude), and
 * `0.0` disables it for the checks that need a clean start.
 */
struct LoadControls {
  /// The outer-iteration budget of one load's solve.
  int max_iter;
  /// The monitor tolerance of one load's solve (dimensionless; the M4 D6
  /// bookkeeping, tolerances are h = 1 numbers).
  double eta_tol;
  /// The noisy-start amplitude (the m4 discipline); 0.0 = clean start.
  double noise_amplitude = kNoiseAmplitude;
};

/**
 * \brief The evidence of one solved unit load.
 *
 * `mean_stress` is the measured effective-stiffness column of the load
 * (`mean_stress[ij] = C*_{ij,component}`); the other members are the
 * solve's own record, so an unconverged column is visible where it is used
 * rather than averaged into a `C*` comparison.
 */
struct LoadEvidence {
  /// The applied unit load (the TFEL component set to 1.0).
  int component = -1;
  /// The measured column `mean_stress[ij] = C*_{ij,component}`.
  std::array<double, alouette::homogenization::mechanics::kStrainComponents> mean_stress{};
  /// The final monitor value (the M5 eta; see MechanicsCell::residual).
  double eta = 0.0;
  /// The outer iterations actually run.
  int iterations = 0;
  /// Whether the monitor reached `controls.eta_tol` within the budget.
  bool converged = false;
};

/**
 * \brief Run ONE unit load: set the load, perturb the iterate, solve, and
 *        record the column and the solve evidence.
 *
 * The order is the load protocol: `set_applied_strain` (which resets
 * `eps = E` and clears the Anderson history), then the perturbation when
 * `controls.noise_amplitude != 0.0` (the checks must FIND the answer), then
 * `solve`. One solve writes one effective-stiffness column; sweep the loads
 * (`sweep_stiffness`) to fill the matrix.
 *
 * \param cell      The solver (reused across loads; a fresh load resets the
 *                  iterate and the accelerator history).
 * \param component The unit load's TFEL index (0..5; the zz load is refused
 *                  by the driver in a 2D run).
 * \param controls  The pre-registered solve controls.
 * \return The load's column and solve evidence.
 * \throws std::invalid_argument If the component is out of range, or on the
 *         2D zz load (from the driver, with its own message).
 */
inline LoadEvidence run_one_load(alouette::homogenization::mechanics::MechanicsCell& cell,
                                 int component, const LoadControls& controls) {
  if (component < 0 || component >= alouette::homogenization::mechanics::kStrainComponents) {
    throw std::invalid_argument(
        "m5ref::run_one_load: component out of range for a 6-component strain "
        "vector (TFEL order)");
  }
  std::array<double, alouette::homogenization::mechanics::kStrainComponents> E{};
  E[static_cast<std::size_t>(component)] = 1.0;
  cell.set_applied_strain(E);
  if (controls.noise_amplitude != 0.0) {
    perturb_iterate(cell, controls.noise_amplitude);
  }
  const bool converged = cell.solve(controls.max_iter, controls.eta_tol);
  LoadEvidence ev;
  ev.component = component;
  for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
    ev.mean_stress[static_cast<std::size_t>(ij)] = cell.mean_stress(ij);
  }
  ev.eta = cell.residual();
  ev.iterations = cell.iterations();
  ev.converged = converged;
  return ev;
}

/**
 * \brief The assembled effective stiffness plus the per-load evidence.
 */
struct SweepResult {
  /// The measured `C*_{ij,kl}`: column `kl` is the load `kl`, row `ij` the
  /// mean stress component. In a 2D sweep the zz COLUMN (index 2) stays zero
  /// (the zz load does not exist); the zz ROW is measured (`sigma_zz` is a
  /// reaction).
  Stiffness6 stiffness{};
  /// One evidence record per load, in the sweep's load order.
  std::vector<LoadEvidence> loads;

  /**
   * \brief Whether the sweep has loads and every one of them converged.
   * \return true when `loads` is non-empty and no load exhausted its budget
   *         (an empty sweep is not a converged sweep).
   */
  bool all_converged() const {
    for (const LoadEvidence& ev : loads) {
      if (!ev.converged) {
        return false;
      }
    }
    return !loads.empty();
  }
};

/**
 * \brief Sweep all unit loads of the cell's dimensionality, assembling the
 *        full measured stiffness with one solve per column.
 *
 * The 2D set is the generalized-plane-strain five `{xx, yy, xy, xz, yz}`; the
 * 3D set is all six (docs/DESIGN_M5_ELASTICITY.md section 2), chosen from
 * `cell.d()`. Each load takes the full protocol (`run_one_load`): reset,
 * deterministic perturbation, solve, record. The stiffness is assembled from
 * the recorded columns, not re-read off the cell, so the matrix and the
 * evidence describe the same solves.
 *
 * \param cell     The solver.
 * \param controls The pre-registered solve controls.
 * \return The measured stiffness and the per-load evidence.
 */
inline SweepResult sweep_stiffness(alouette::homogenization::mechanics::MechanicsCell& cell,
                                   const LoadControls& controls) {
  SweepResult out;
  const bool is_2d = (cell.d() == 2);
  const std::size_t n_loads =
      is_2d ? kLoadComponents2d.size() : kLoadComponents3d.size();
  out.loads.reserve(n_loads);
  for (std::size_t l = 0; l < n_loads; ++l) {
    const int component = is_2d ? kLoadComponents2d[l] : kLoadComponents3d[l];
    const LoadEvidence ev = run_one_load(cell, component, controls);
    for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents; ++ij) {
      out.stiffness.at(ij, component) = ev.mean_stress[static_cast<std::size_t>(ij)];
    }
    out.loads.push_back(ev);
  }
  return out;
}

}  // namespace m5ref
