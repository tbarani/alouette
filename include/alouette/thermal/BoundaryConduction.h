// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryConduction.h
 * \brief BoundaryConduction: the steady source-driven conduction problem
 *        `-div(k(x) grad T) = S` on a cell-centred rectangle with insulated and
 *        Dirichlet faces, solved by PCG preconditioned by the real transform.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryFaces.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"
#include "alouette/fft/DistributedRealTransform.h"

#include <memory>
#include <string>
#include <vector>

namespace alouette {
namespace thermal {

/// What one face of the rectangle imposes; alias for `core::FaceKind`.
using FaceKind = core::FaceKind;

/// The four faces of one solve; alias for `core::BoundaryData`.
using BoundaryData = core::BoundaryData;

/**
 * \brief The steady mixed-boundary conduction solve.
 *
 * \verbatim
 *   -div( k(x) grad T ) = S          in the rectangle
 *   T = T_face                       on Dirichlet faces
 *   k grad T . n = 0                 on insulated faces
 * \endverbatim
 *
 * HOW THE INHOMOGENEOUS DATA ENTER. Let `A_hom` be the operator with the
 * HOMOGENEOUS version of each face condition, and let `b_bc` be the boundary
 * contribution built from the ACTUAL face values. The solve is for the
 * perturbation about a lift:
 *
 * \verbatim
 *   ell(y)   = T_bottom + (T_top - T_bottom) * (y - y_origin) / Ly
 *   A_hom(theta) = S + b_bc - A_hom(ell),     T = ell + theta
 * \endverbatim
 *
 * For a variable `k` the lift is NOT a solution and the `b_bc - A_hom(ell)`
 * residual is kept: dropping it is the approximation that only constant `k`
 * entitles you to (with constant k and S = 0 it cancels to roundoff, which is
 * one of the checks).
 *
 * WHY A LIFT AT ALL, when `b_bc` alone would do: the preconditioner is the
 * constant-coefficient operator, and a lift that already carries the linear
 * profile leaves `theta` small and smooth, which is what makes the fixed point
 * contract fast. It also makes the zero-source constant-k case exact at the
 * cell centres, which is a checkable property.
 *
 * THE PRECONDITIONER. `P = k0 * A_unit`, `A_unit` being the homogeneous operator
 * with unit coefficient, whose eigenvectors are the tensor-product real basis and
 * whose eigenvalues are `k0 * (lambda_x(p) + lambda_y(q))`. `k0` is the midpoint
 * of the GLOBALLY reduced conductivity extremes and is frozen for the whole
 * solve: an ordinary PCG may not change its preconditioner mid-iteration, and a
 * flexible variant is a different algorithm, not a flag.
 *
 * \verbatim
 *   A note on what is NOT here: no source-mean subtraction and no uniform
 *   thermostat. Zero-mean and non-zero-mean S are both legal; the Dirichlet
 *   reservoirs carry the imbalance, and that is the physics (an inclusion
 *   migrating in a gradient is exchanging heat with reservoirs, not with a
 *   thermostat).
 *   An all-insulated box is therefore refused outright: it is singular, needs a
 *   compatibility condition and a gauge, and this API does not invent either.
 * \endverbatim
 *
 * \verbatim
 *   UNITS AND THE 2D CONVENTION. Everything integrated is PER UNIT OUT-OF-PLANE
 *   DEPTH, because no thickness was supplied: cell measure is hx*hy, a boundary
 *   face measure is hx or hy. `source_integral()` and `boundary_heat_out()` are
 *   therefore in W/m, not W, and the names say "per unit depth" nowhere because
 *   the convention is the type's, stated here once.
 * \endverbatim
 *
 * REPORTED HEAT FLOW uses the SAME resistances as the operator, by construction
 * rather than by luck: the harmonic-mean face conductance `2 k_c k_n/(k_c+k_n)`
 * is exactly the series of the two half-cell resistances `(h/2)/k_c` and
 * `(h/2)/k_n`, and the Dirichlet row's `2 k_c/h^2` is the half-cell resistance
 * `(h/2)/k_c` to the face. The discrete network IS that resistor chain, so the
 * boundary balance `sum_faces q_out A_face = sum_cells S V_cell` is a discrete
 * identity of the scheme, not an approximation of it -- and a laminate normal to
 * the gradient is reproduced EXACTLY (to roundoff), including the two half-cell
 * boundary resistances.
 *
 * Distributed over uneven y slabs, with non-wrapping halos and a distributed
 * DCT-II/DST-II reference inverse; no rank holds the whole production box.
 * The reference oracle for the discrete operator is tests/bc_dense_oracle.h.
 */
class BoundaryConduction {
 public:
  /**
   * \brief Build the solver for a grid and a face configuration.
   *
   * \param grid   The cell-centred rectangle and its rank layouts.
   * \param faces  The four faces' kinds and prescribed temperatures.
   * \throws std::invalid_argument On a mixed-kind axis, on a non-zero
   *         temperature prescribed on an insulated axis, on a non-finite or
   *         negative temperature, on an all-insulated box (singular), or on
   *         Dirichlet data on BOTH axes (the v1 lift is one-dimensional).
   */
  BoundaryConduction(core::BoundaryGrid grid, BoundaryData faces);
  /// Release persistent solver workspace.
  ~BoundaryConduction();
  /// \brief Move-construct from another solver.
  /// \param other Source solver.
  BoundaryConduction(BoundaryConduction&& other) noexcept;
  /// \brief Move-assign from another solver.
  /// \param other Source solver.
  /// \return `*this`.
  BoundaryConduction& operator=(BoundaryConduction&& other) noexcept;

  /**
   * \brief Set the per-cell thermal conductivity (the local slab).
   *
   * Validated POSITIVE and FINITE on every cell, collectively: a rank-local bad
   * coefficient becomes a uniform refusal through `core::collective_failure`
   * before the next collective (the F07 failure mode is a hang, not an
   * exception). Zero is not legal here: this is the thermal coefficient, it
   * divides into the face rule and into the boundary flux, and a zero makes the
   * operator singular in a way no gauge fixes.
   *
   * \param k Local slab `(nx, local_ny)`.
   * \throws std::invalid_argument On an extent mismatch or a bad coefficient,
   *         uniformly on every rank.
   */
  void set_conductivity(const Field<double>& k);

  /**
   * \brief Set the volumetric heat source (the local slab), positive into the
   *        solid, in W/m^3 (so integrals come out in W/m).
   *
   * \param s Local slab `(nx, local_ny)`. May have non-zero mean.
   * \throws std::invalid_argument On an extent mismatch or a non-finite value,
   *         uniformly on every rank.
   */
  void set_source(const Field<double>& s);

  /**
   * \brief Solve the steady problem and publish the temperature.
   *
   * Staged: the iterate is written into a buffer and only committed to
   * `temperature()` when the true unpreconditioned residual has met the
   * criterion and is finite. A non-converged or non-finite solve leaves the
   * previously published temperature untouched, which is what keeps a coupled
   * driver from stepping on a plausible-looking half-solve.
   *
   * \param max_iter PCG iteration cap (> 0).
   * \param rtol     Relative tolerance on the V-weighted residual, against
   *                 `||rhs||_V + atol` (>= 0).
   * \param atol     Absolute floor on the same norm (> 0). The floor, not a
   *                 division: a legitimately tiny right-hand side must stop on
   *                 an absolute criterion.
   * \return The number of PCG iterations taken.
   * \throws std::invalid_argument If `set_conductivity`/`set_source` have not
   *         been called, on a non-positive `max_iter`, or on a negative or
   *         non-finite tolerance.
   * \throws std::runtime_error If the iteration cap is exhausted, or the result
   *         is not finite. Both leave the published temperature unchanged.
   */
  int solve(int max_iter, double rtol, double atol);

  /// The accepted temperature (local slab). Empty until the first accepted solve.
  /// \return A reference to this rank's slab; the next accepted solve replaces it.
  const Field<double>& temperature() const { return temperature_; }

  /**
   * \brief The local slab of the global field, for the caller's own stencils.
   * \return The first GLOBAL row index of `temperature()`'s row 0.
   */
  int local_y0() const { return grid_.local_y0(); }
  /// The grid this solver is distributed over.
  /// \return The grid the solver was constructed with.
  const core::BoundaryGrid& grid() const { return grid_; }
  /// The face configuration it was built with.
  /// \return The face data the solver was constructed with.
  const BoundaryData& faces() const { return faces_; }

  /// PCG iterations of the last accepted solve. NOTE: `0` is a legitimate value,
  /// meaning the lift alone already solved the problem (constant `k`, a linear
  /// load, no source). It is NOT the "no solve yet" sentinel; `has_solution_` is.
  /// \return The count, or `0` before an accepted solve.
  int iterations() const { return iterations_; }
  /**
   * \brief The true unpreconditioned residual of the accepted temperature.
   * \return `||rhs - A T||_V`, the volume-weighted discrete L2 norm, in the
   *         units of `S` times a length (per unit depth). Zero before any solve.
   */
  double residual() const { return residual_; }
  /// `||rhs||_V` of the last accepted solve, same norm and units.
  /// \return `||rhs||_V`, zero before an accepted solve.
  double rhs_norm() const { return rhs_norm_; }
  /// The frozen preconditioner scale `k0` (0 until the first solve).
  /// \return `k0`, zero before the first solve.
  double reference_conductivity() const { return k0_; }
  /// Conductivity extrema over the GLOBAL field, reduced and reported: `min`.
  /// \return The global minimum of `k`, zero before a conductivity is set.
  double k_min() const { return k_min_; }
  /// Conductivity extrema over the GLOBAL field, reduced and reported: `max`.
  /// \return The global maximum of `k`, zero before a conductivity is set.
  double k_max() const { return k_max_; }

  /**
   * \brief Integrated heat source over the whole box (per unit depth).
   * \return `sum_cells S * hx * hy`, in W/m.
   */
  double source_integral() const;

  /**
   * \brief Heat flowing OUT of the domain through one face (per unit depth).
   *
   * \verbatim
   *   q_out = -k grad(T) . n_face,   integral = sum q_out * A_face
   *
   *   The sample is a CELL CENTRE and therefore always on the INTERIOR side of
   *   the face, so grad T . n ~ (T_face - T_cell)/(h/2) and EVERY face takes the
   *   same form, with no end-to-end sign change:
   *     bottom:  q = +k (T_0    - T_bottom) / (hy/2)   A_face = hx
   *     top:     q = +k (T_Ny-1 - T_top)    / (hy/2)   A_face = hx
   *     left:    q = +k (T_0    - T_left)   / (hx/2)   A_face = hy
   *     right:   q = +k (T_Nx-1 - T_right)  / (hx/2)   A_face = hy
   *
   *   A minus on the far faces (the tempting "but the normal flipped") is not a
   *   sign convention, it is an error: the heat ENTERING the hot end and the heat
   *   LEAVING the cold end would then both count as leaving, and the zero-source
   *   balance would report -2 k dT Lx/Ly where the scheme says 0. The measured
   *   balance is what pins the convention.
   * \endverbatim
   *
   * The `k` here is the CELL's own conductivity and the distance is the half
   * cell: the same resistance the boundary row used, so the sum over the four
   * faces balances `source_integral()` as a discrete identity. Insulated faces
   * report exactly 0.
   *
   * \param face Which face: 0 bottom (y_min), 1 top (y_max), 2 left (x_min),
   *             3 right (x_max).
   * \return The integrated outward heat flow in W/m.
   * \throws std::invalid_argument On an unknown face index, or before an
   *         accepted solve.
   */
  double boundary_heat_out(int face) const;

  /**
   * \brief Apply the homogeneous operator to a local-slab field.
   *
   * Independent of the transform: harmonic-mean interior faces, no wrap, the
   * boundary rows of section 4.1. This is the method the checks compare against
   * a dense matrix assembled in the test, which is the only way to catch a
   * boundary row that was written down wrong.
   *
   * \param u     Local slab `(nx, local_ny)`, read-only.
   * \param out   Local slab `(nx, local_ny)`; must not alias `u`.
   * \throws std::invalid_argument On an extent mismatch or an unset conductivity.
   */
  void apply_operator(const Field<double>& u, Field<double>& out) const;

 private:
  struct Impl;

  core::BoundaryGrid grid_;
  BoundaryData faces_;
  bool has_k_ = false;
  bool has_source_ = false;
  Field<double> k_;
  Field<double> source_;
  Field<double> temperature_;
  std::unique_ptr<Impl> impl_;
  double k0_ = 0.0;
  double k_min_ = 0.0;
  double k_max_ = 0.0;
  /// True once a solve has been ACCEPTED. Separate from `iterations_ == 0`,
  /// because a solve that needs zero iterations (the lift already solves it) is a
  /// real accepted state, and a query must not confuse the two.
  bool has_solution_ = false;
  int iterations_ = 0;
  double residual_ = 0.0;
  double rhs_norm_ = 0.0;
};

}  // namespace thermal
}  // namespace alouette
