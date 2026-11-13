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

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"
#include "alouette/fft/RealTransform.h"

#include <memory>
#include <string>
#include <vector>

namespace alouette {
namespace thermal {

/**
 * \brief What one face of the rectangle imposes.
 *
 * \verbatim
 *   Insulated  Neumann, zero flux:  the face contributes NOTHING to the
 *            operator and there is no periodic wrap around it. This is the
 *            condition that makes a wall-attached pore a wall-attached pore:
 *            the reference AMR case's reflecting symmetry plane.
 *   Dirichlet  Prescribed temperature T_b on the face. The cell-centred closure
 *            is a HALF-cell distance: the face is h/2 from the sample, so the
 *            boundary row carries +2 k_c / h^2 on the diagonal and +2 k_c T_b /
 *            h^2 on the right. With one Dirichlet face a boundary row therefore
 *            reads (3 k u_0 - k u_1) / h^2, not (2 k u_0 - k u_1) / h^2, and a
 *            single-cell axis with Dirichlet data on both faces reads
 *            4 k u_0 / h^2. Those two rows are asserted in the checks.
 * \endverbatim
 */
enum class FaceKind { Insulated, Dirichlet };

/**
 * \brief The four faces of one solve, as the two per-axis homogeneous kinds plus
 *        the prescribed temperatures.
 *
 * Both faces of an axis MUST share a kind: the transform that preconditioning
 * uses is a tensor product of one basis per axis, and a Dirichlet/Neumann pair
 * on the same axis has no simple product basis (docs/HANDOFF_NONPERIODIC_BC.md
 * section 4.2). A mixed-kind axis is refused, not silently homogenised.
 *
 * An insulated axis must not carry a non-zero prescribed temperature. There is
 * no "was it set?" state to query on a defaulted member, so a non-zero value on
 * an insulated face is refused instead: it is certainly a mistake, and silently
 * dropping a boundary condition is exactly the invisible wrong answer this
 * project has been bitten by.
 */
struct BoundaryData {
  /// Kind of both x faces (x = x_origin and x = x_origin + Lx).
  FaceKind x_faces = FaceKind::Insulated;
  /// Kind of both y faces (y = y_origin and y = y_origin + Ly).
  FaceKind y_faces = FaceKind::Insulated;
  /// Prescribed temperature on the x = x_origin face (Dirichlet x only).
  double left = 0.0;
  /// Prescribed temperature on the x = x_origin + Lx face (Dirichlet x only).
  double right = 0.0;
  /// Prescribed temperature on the y = y_origin face (Dirichlet y only).
  double bottom = 0.0;
  /// Prescribed temperature on the y = y_origin + Ly face (Dirichlet y only).
  double top = 0.0;
};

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
 *   reservoirs carry the imbalance, and that is the physics (a pore migrating
 *   in a gradient is exchanging heat with reservoirs, not with a thermostat).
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
 * DISTRIBUTED STATUS. The operator, the reductions and the refusal coordination
 * are written for the y-slab decomposition of `BoundaryGrid` (the halo exchange
 * takes `MPI_PROC_NULL` at the physical top and bottom, which is what makes a
 * boundary a boundary instead of a wrap). The PRECONDITIONER is not: v1 holds
 * the whole box on every rank, which is the replicated-transform anti-pattern
 * that AGENTS.md records as the M1 near-miss. The v1 refusal of `size > 1` is
 * therefore about the preconditioner, and step 4 of
 * docs/HANDOFF_NONPERIODIC_BC.md lifts it when `DistributedRealTransform` exists.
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
  /// The V-weighted discrete L2 norm `sqrt(sum v^2 * cell_measure)` (global).
  double weighted_norm(const Field<double>& v) const;
  /// The global volume-weighted inner product `<u, v>_V`.
  double weighted_inner(const Field<double>& a, const Field<double>& b) const;
  /// The lift `ell` evaluated on the local slab, using GLOBAL row indices.
  void evaluate_lift(Field<double>& ell) const;
  /// Fill `rhs` with `S + b_bc - A_hom(ell)` (local slab).
  void assemble_right_hand_side(Field<double>& rhs) const;
  /// Copy `slab` into a `(local_ny + 2)`-row buffer and exchange the two halo rows,
/// with `MPI_PROC_NULL` at the physical top and bottom: that is the difference
/// between a boundary row and a periodic wrap, and the serial path needs no
/// separate code because both neighbours are then `MPI_PROC_NULL`.
///
/// Called for BOTH fields a y bond needs: the iterate (whose neighbour row is the
/// bond's difference) AND the conductivity (whose neighbour value is the bond's
/// face rule). Exchanging only the first is the defect the SPD and dense-oracle
/// gates pin: the face rule then reads a TEMPERATURE as a CONDUCTIVITY, so the
/// operator becomes nonlinear in the iterate, hence asymmetric, hence invalid for
/// CG (measured: `p.Ap < 0`, and a matrix whose diagonal loses the bond term).
///
/// \param slab             The rank's own `(nx, local_ny)` slab, x-fastest.
/// \param slab_with_halos  `(local_ny + 2)` rows: halo, slab, halo. Resized here.
  void pad_y_slab(const double* slab, std::vector<double>& slab_with_halos) const;

  core::BoundaryGrid grid_;
  BoundaryData faces_;
  bool has_k_ = false;
  bool has_source_ = false;
  Field<double> k_;
  Field<double> source_;
  Field<double> temperature_;
  std::unique_ptr<fft::RealTransform> unit_transform_;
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
