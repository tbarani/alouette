// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DistributedRealTransform.h
 * \brief Distributed DCT-II/DST-II transforms and reference inverse.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/fft/RealTransform.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace alouette {
namespace fft {

/**
 * \brief The mixed-boundary reference inverse on `size > 1` ranks.
 *
 * This is step 4 of docs/HANDOFF_NONPERIODIC_BC.md, and it exists because
 * `fft::RealTransform` holds the WHOLE box on every rank: that is numerically
 * correct at any rank count, which is precisely why it is dangerous — it is the
 * replicated-transform anti-pattern M1 passed with and M2 had to undo. Here the
 * box is distributed, and the two layouts are different objects on purpose:
 *
 * \verbatim
 *   ROW    (physical)     rank r owns the global rows  [y0_r, y0_r + ny_r)
 *                         for ALL nx columns;  storage x-fastest, so element
 *                         (i, j_global) sits at  i + nx * (j_global - y0_r).
 *   COLUMN (coefficient)  rank r owns the global cols  [x0_r, x0_r + nx_r)
 *                         for ALL ny rows;     storage x-fastest, so element
 *                         (i_global, j) sits at  (i_global - x0_r) + nx_r * j.
 * \endverbatim
 *
 * A y-column is therefore contiguous in NEITHER layout, and the transform is
 * the five-step sequence the note prescribes: transform the complete x rows
 * locally, alltoallv into the column layout, transform the complete y columns,
 * divide by the diagonal with GLOBAL mode indices, and run it backwards. Steps
 * 1 and 3 are the same `RealLineTransform` batch machinery the serial class
 * uses, planned with the `istride`/`idist` each layout needs; only step 2 is
 * new, and it is the whole of the risk here.
 *
 * Two facts about step 2 are load-bearing and are what the gates test.
 *
 *   - The FORWARD receive IS contiguous: rank r's destination block from
 *     source s is rows `[y0_s, y0_s + ny_s)` x its own `nx_r` columns, which in
 *     x-fastest column storage starts at `y0_s * nx_r` and runs for
 *     `ny_s * nx_r` elements. `MPI_Alltoallv` may therefore write straight into
 *     the caller's buffer. The SEND side is the strided one (a source holds all
 *     nx columns and must hand over a sub-range of each row), so it packs.
 *   - The REVERSE is the mirror image, and "mirror image" is not "reuse": the
 *     receive block is a sub-range of each of the receiver's rows, which is
 *     NEVER contiguous in the row layout (the leading dimension is the global
 *     nx, not the block width). So the reverse receives into a stage and then
 *     scatters. Reusing the forward displacements here would write a plausible
 *     field out of the wrong columns, and only the boundary rows would notice.
 *
 * Every collective — both transposes and buffer-validation reductions — runs
 * on `grid().communicator()`, never on
 * `MPI_COMM_WORLD`: a coupling layer hands this class a private communicator
 * and a stray WORLD call would talk to the other party's ranks.
 *
 * The class is stateless apart from scratch: `const` methods execute FFTW plans
 * out-of-place through the pimpl's own aligned buffers (`RealLineTransform`
 * stages every call), so the mutable members are buffers, not state.
 */
class DistributedRealTransform {
 public:
  /**
   * \brief Plan both line transforms and derive every transpose count.
   *
   * Collective: local plan/allocation failures are coordinated before use.
   * Grid geometry and bases must agree across ranks. All execution methods
   * except `eigenvalue` and `divide_diagonal` are collective as well.
   *
   * \param grid The rectangle, its communicator and both rank layouts. The
   *             grid's `np <= min(nx, ny)` refusal is this class's refusal too:
   *             a rank with no rows could neither transform nor receive.
   * \param bx   Basis along the fast axis (`CosineII` = insulated,
   *             `SineII` = Dirichlet).
   * \param by   Basis along the slow axis.
   * \throws std::invalid_argument If one element count cannot be carried by an
   *         `int` MPI count (`nx * ny > INT_MAX`), which `BoundaryGrid` alone
   *         permits.
   * \throws std::runtime_error If a rank cannot allocate or plan its transform.
   */
  DistributedRealTransform(const core::BoundaryGrid& grid, RealBasis bx,
                           RealBasis by);

  /// Global cell count along the fast axis.
  /// \return `grid().nx()`.
  int nx() const { return grid_.nx(); }
  /// Global cell count along the slow axis.
  /// \return `grid().ny()`.
  int ny() const { return grid_.ny(); }
  /// Rows of this rank's physical slab.
  /// \return `grid().local_ny()`.
  int local_ny() const { return grid_.local_ny(); }
  /// Columns of this rank's coefficient block.
  /// \return `grid().local_nx()`.
  int local_nx() const { return grid_.local_nx(); }
  /// First GLOBAL row of this rank's physical slab.
  /// \return `grid().local_y0()`.
  int local_y0() const { return grid_.local_y0(); }
  /// First GLOBAL column of this rank's coefficient block, the mode offset the
  /// diagonal must use.
  /// \return `grid().local_x0()`.
  int local_x0() const { return grid_.local_x0(); }
  /// The rectangle and communicator this transform is bound to.
  /// \return The grid passed to the constructor.
  const core::BoundaryGrid& grid() const { return grid_; }
  /// Basis along the fast axis.
  /// \return `bx`.
  RealBasis basis_x() const { return bx_; }
  /// Basis along the slow axis.
  /// \return `by`.
  RealBasis basis_y() const { return by_; }

  /// Elements of one rank's ROW (physical) slab.
  /// \return `nx * local_ny`.
  std::size_t row_layout_size() const { return row_size_; }
  /// Elements of one rank's COLUMN (coefficient) block.
  /// \return `local_nx * ny`.
  std::size_t column_layout_size() const { return column_size_; }

  /**
   * \brief The 2D eigenvalue of `A_unit` at GLOBAL mode indices.
   *
   * The offsets are the dangerous part of this class: a rank holding global
   * column block `[x0_r, x0_r + nx_r)` that indexes its modes `0 .. nx_r - 1`
   * collapses every one of its modes toward `p = 0`, which is a smooth,
   * plausible, wrong preconditioner (the M2 lesson, in a new costume). So the
   * only entry point takes global indices, and the block's own `local_x0()` is
   * added by the caller of THIS function inside `divide_diagonal`.
   *
   * \param p Global fast-axis mode index, `0 <= p < nx()`.
   * \param q Global slow-axis mode index, `0 <= q < ny()`.
   * \return `lambda_x(p) + lambda_y(q)`, in the physical units the cell sizes
   *         `grid().hx()` / `grid().hy()` give.
   * \throws std::invalid_argument On an out-of-range mode or a non-positive
   *         extent (through `real_eigenvalue`).
   */
  double eigenvalue(int p, int q) const;

  // The stages are public so a gate can pin each one alone. A whole-pipeline
  // test cannot tell a wrong transpose from a wrong diagonal: both smear the
  // answer, and only the isolated stage names the culprit.

  /**
   * \brief Forward along the fast axis, in the ROW layout.
   * \param in  Physical slab, `row_layout_size()` elements, read-only.
   * \param out Coefficient slab in the ROW layout. Must not alias `in`.
   * \throws std::invalid_argument If `in` and `out` alias.
   */
  void transform_rows(const double* in, double* out) const;
  /**
   * \brief Inverse along the fast axis, in the ROW layout.
   * \param in  Coefficient slab in the ROW layout, read-only.
   * \param out Physical slab. Must not alias `in`.
   * \throws std::invalid_argument If `in` and `out` alias.
   */
  void inverse_rows(const double* in, double* out) const;
  /**
   * \brief Forward along the slow axis, in the COLUMN layout.
   * \param in  Coefficient slab in the COLUMN layout, read-only.
   * \param out Output in the COLUMN layout. Must not alias `in`.
   * \throws std::invalid_argument If `in` and `out` alias.
   */
  void transform_columns(const double* in, double* out) const;
  /**
   * \brief Inverse along the slow axis, in the COLUMN layout.
   * \param in  Slab in the COLUMN layout, read-only.
   * \param out Output in the COLUMN layout. Must not alias `in`.
   * \throws std::invalid_argument If `in` and `out` alias.
   */
  void inverse_columns(const double* in, double* out) const;

  /**
   * \brief ROW layout -> COLUMN layout: one `MPI_Alltoallv`.
   *
   * Counts, derived (not reused from the reverse): source `s` sends
   * `ny_s * nx_r` elements to rank `r` at send displacement `ny_s * x0_r`;
   * rank `r` receives `ny_s * nx_r` from `s` at receive displacement
   * `y0_s * nx_r`, which is exactly where that block lives in the column
   * layout, so the receive goes straight into the caller's buffer.
   *
   * \param rows    Physical slab, `row_layout_size()` elements, read-only.
   * \param columns Coefficient block, `column_layout_size()` elements, written
   *                in full by the exchange. Must not alias `rows`.
   * \throws std::invalid_argument On aliasing.
   * \throws std::runtime_error If MPI reports a failure.
   */
  void to_columns(const double* rows, double* columns) const;

  /**
   * \brief COLUMN layout -> ROW layout: one `MPI_Alltoallv` plus a scatter.
   *
   * The roles swap and the displacements are re-derived: source `r` sends
   * `nx_r * ny_s` to rank `s` at send displacement `nx_r * y0_s` (a contiguous
   * run of the source's column slab), and rank `s` receives `nx_r * ny_s` from
   * `r` into a stage, then scatters row by row to columns `[x0_r, x0_r + nx_r)`
   * of its own slab. The destination of a block is NOT contiguous here — the
   * row layout's leading dimension is the global `nx` — which is why this
   * direction cannot write into the caller's buffer directly.
   *
   * \param columns Coefficient block, `column_layout_size()` elements,
   *                read-only.
   * \param rows    Physical slab, `row_layout_size()` elements. Must not alias
   *                `columns`.
   * \throws std::invalid_argument On aliasing.
   * \throws std::runtime_error If MPI reports a failure.
   */
  void to_rows(const double* columns, double* rows) const;

  /**
   * \brief Divide a coefficient block in place by `mass + scale * lambda(p,q)`.
   *
   * \param columns Coefficient block in the COLUMN layout, exactly
   *                `column_layout_size()` elements (overwritten). The size is a
   *                precondition: a raw pointer cannot be checked, and the two
   *                layouts have different extents on every rank but one.
   * \param mass    Constant diagonal part, >= 0 and finite; identical on all ranks.
   * \param scale   Coefficient of `A_unit`, >= 0 and finite; identical on all ranks.
   * \throws std::invalid_argument On a bad `mass`/`scale`, or on the one
   *         zero or non-finite diagonal (including the zero operator and an
   *         all-insulated box with `mass == 0`, whose constant mode needs a
   *         compatibility condition and a gauge. Both refusals are functions of
   *         the CONFIGURATION alone, so every rank makes them identically and
   *         the preconditioner's hot path carries no collective — the class of
   *         failure that would need `core::collective_failure` (house rule 9)
   *         cannot occur here, and `bc.distributed_transform` checks that the
   *         singular refusal really is what it claims to be.
   */
  void divide_diagonal(double* columns, double mass, double scale) const;

  /**
   * \brief Full forward: physical ROW slab -> coefficient COLUMN block.
   * \param rows  Physical slab, `row_layout_size()` elements, read-only.
   * \param coeff Coefficient block, `column_layout_size()` elements.
   * \throws std::invalid_argument On aliasing (through the stages).
   */
  void forward(const double* rows, double* coeff) const;

  /**
   * \brief Full inverse: coefficient COLUMN block -> physical ROW slab.
   * \param coeff Coefficient block, `column_layout_size()` elements, read-only.
   * \param rows  Physical slab, `row_layout_size()` elements.
   * \throws std::invalid_argument On aliasing (through the stages).
   */
  void inverse(const double* coeff, double* rows) const;

  /**
   * \brief Apply `(mass * I + scale * A_unit)^{-1}` to a distributed slab.
   *
   * Rows in, rows out: the caller (the PCG preconditioner) never sees the
   * coefficient layout. Three scratch buffers and the transpose stage are
   * allocated once, at construction, because this runs once per PCG iteration.
   *
   * \param rhs  Right-hand side physical slab, read-only.
   * \param out  Result physical slab. May alias `rhs` (the stages make that
   *             safe), though PCG never asks it to.
   * \param mass Constant diagonal part, >= 0 and finite.
   * \param scale Coefficient of `A_unit`, >= 0 and finite.
   * \throws std::invalid_argument On a bad `mass`/`scale` or a vanishing
   *         diagonal (coordinated, as in `divide_diagonal`).
   */
  void apply_inverse(const double* rhs, double* out, double mass,
                     double scale) const;

 private:
  /// Refuse aliased in/out buffers before a stage reads through them. The two
  /// extents are passed separately: the row and column layouts have different
  /// sizes, and an overlap test on one of them alone would miss the other.
  /// \param in    Input buffer.
  /// \param n_in  Elements read from `in`.
  /// \param out   Output buffer.
  /// \param n_out Elements written to `out`.
  /// \param who   Calling method's name, for the message.
  /// \throws std::invalid_argument If the two ranges overlap.
  void check_alias(const double* in, std::size_t n_in, double* out,
                   std::size_t n_out, const char* who) const;

  core::BoundaryGrid grid_;
  RealBasis bx_ = RealBasis::CosineII;
  RealBasis by_ = RealBasis::CosineII;
  /// The fast-axis batch: `nx` elements per line, `local_ny` lines, contiguous
  /// elements `nx` apart — the ROW layout.
  std::unique_ptr<RealLineTransform> line_x_;
  /// The slow-axis batch: `ny` elements per line, `local_nx` lines, lines 1
  /// apart and elements `local_nx` apart — the COLUMN layout, where a y-column
  /// has stride `local_nx`, not 1.
  std::unique_ptr<RealLineTransform> line_y_;

  std::size_t row_size_ = 0;
  std::size_t column_size_ = 0;

  /// Fast-axis eigenvalues for THIS rank's global column block, precomputed
  /// once in the constructor. `lambda_x_[i]` is the eigenvalue at global mode
  /// `local_x0() + i`; the global offset is therefore still applied, just once.
  std::vector<double> lambda_x_;
  /// Slow-axis eigenvalues for every global row, precomputed once.
  std::vector<double> lambda_y_;

  /// Forward send and receive counts/displacements, derived once from the grid.
  std::vector<int> forward_send_, forward_sdispls_, forward_recv_, forward_rdispls_;
  /// Reverse send and receive counts/displacements; independently derived.
  std::vector<int> reverse_send_, reverse_sdispls_, reverse_recv_, reverse_rdispls_;

  /// Scratch: the ROW-layout intermediate of `forward`/`inverse`.
  mutable std::vector<double> stage_rows_;
  /// Scratch: the COLUMN-layout coefficient buffer (forward pass).
  mutable std::vector<double> stage_columns_a_;
  /// Scratch: the COLUMN-layout buffer after the diagonal (inverse pass).
  mutable std::vector<double> stage_columns_b_;
  /// Scratch: the contiguous receive region of `to_rows`, which cannot receive
  /// into its destination because a block is a sub-range of each row.
  mutable std::vector<double> transpose_stage_;
};

}  // namespace fft
}  // namespace alouette
