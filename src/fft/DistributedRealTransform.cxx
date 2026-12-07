// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DistributedRealTransform.cxx
 * \brief Distributed real line transforms, transposes and reference inverse.
 * \author Tommaso Barani
 */
#include "alouette/fft/DistributedRealTransform.h"
#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

namespace alouette {
namespace fft {
namespace {

/// The largest element count one MPI message may carry: every count and
/// displacement below is an `int`, because `MPI_Alltoallv` takes `int` arrays.
constexpr int kMaxMessageCount = std::numeric_limits<int>::max();

/**
 * \brief Wrap an MPI return code: an error is an exception, never a silent
 *        fallthrough and never an `assert` (the suite runs the release build).
 * \param code The code MPI returned.
 * \param who  Calling method's name, for the message.
 * \throws std::runtime_error If `code != MPI_SUCCESS`.
 */
void check_mpi(int code, const char* who) {
  if (code != MPI_SUCCESS) {
    throw std::runtime_error(std::string("DistributedRealTransform::") + who +
                             ": MPI_Alltoallv failed, error code " +
                             std::to_string(code));
  }
}

}  // namespace

DistributedRealTransform::DistributedRealTransform(const core::BoundaryGrid& grid,
                                                   RealBasis bx, RealBasis by)
    : grid_(grid), bx_(bx), by_(by) {
  // An `int` MPI count bounds the PRODUCT, which `BoundaryGrid` cannot check on
  // its own: it validates each extent separately, and a 46341 x 46341 box
  // satisfies that while its transpose cannot be described in `int` counts.
  const long long cells =
      static_cast<long long>(grid_.nx()) * static_cast<long long>(grid_.ny());
  if (cells > static_cast<long long>(kMaxMessageCount)) {
    throw std::invalid_argument(
        "DistributedRealTransform: nx * ny must fit an int MPI count, got " +
        std::to_string(grid_.nx()) + " x " + std::to_string(grid_.ny()) +
        " = " + std::to_string(cells));
  }

  // ROW layout: `local_ny` lines of `nx` contiguous elements, `nx` apart.
  // COLUMN layout: `local_nx` lines of `ny` elements at stride `local_nx`, the
  // lines 1 apart — the layout in which a y-COLUMN is a line, which is the only
  // reason the transpose exists. Planning is what pins these signatures: a wrong
  // `idist` still round-trips, so only a comparison against the serial transform
  // on the same box can catch it.
  core::collective_guard(grid_.communicator(), "DistributedRealTransform planning", [&] {
  line_x_ = std::make_unique<RealLineTransform>(grid_.nx(), bx_, grid_.local_ny(),
                                                1, grid_.nx());
  line_y_ = std::make_unique<RealLineTransform>(grid_.ny(), by_, grid_.local_nx(),
                                                grid_.local_nx(), 1);

  row_size_ = static_cast<std::size_t>(grid_.nx()) *
              static_cast<std::size_t>(grid_.local_ny());
  column_size_ = static_cast<std::size_t>(grid_.local_nx()) *
                 static_cast<std::size_t>(grid_.ny());

  // Fixed grid eigenvalues: the diagonal is applied once per PCG iteration, so
  // the trigonometric evaluation is hoisted to construction. The GLOBAL mode
  // offset is applied here, once, exactly as the per-call loop did before.
  lambda_x_.resize(static_cast<std::size_t>(grid_.local_nx()));
  for (int i = 0; i < grid_.local_nx(); ++i) {
    lambda_x_[static_cast<std::size_t>(i)] =
        real_eigenvalue(bx_, grid_.local_x0() + i, grid_.nx(), grid_.hx());
  }
  lambda_y_.resize(static_cast<std::size_t>(grid_.ny()));
  for (int j = 0; j < grid_.ny(); ++j) {
    lambda_y_[static_cast<std::size_t>(j)] =
        real_eigenvalue(by_, j, grid_.ny(), grid_.hy());
  }

  // Allocated once, here: `apply_inverse` is the PCG preconditioner and runs once
  // per iteration, so a per-call allocation would make the preconditioner cost a
  // malloc per iteration (the same reason the serial class owns its scratch).
  stage_rows_.assign(row_size_, 0.0);
  stage_columns_a_.assign(column_size_, 0.0);
  stage_columns_b_.assign(column_size_, 0.0);
  transpose_stage_.assign(std::max(row_size_, column_size_), 0.0);
  const int size = grid_.size();
  forward_send_.resize(size);
  forward_sdispls_.resize(size);
  forward_recv_.resize(size);
  forward_rdispls_.resize(size);
  reverse_send_.resize(size);
  reverse_sdispls_.resize(size);
  reverse_recv_.resize(size);
  reverse_rdispls_.resize(size);
  int reverse_offset = 0;
  for (int r = 0; r < size; ++r) {
    const int xr = core::BoundaryGrid::block_count(nx(), size, r);
    const int x0 = core::BoundaryGrid::block_start(nx(), size, r);
    const int yr = core::BoundaryGrid::block_count(ny(), size, r);
    const int y0 = core::BoundaryGrid::block_start(ny(), size, r);
    forward_send_[r] = local_ny() * xr;
    forward_sdispls_[r] = local_ny() * x0;
    forward_recv_[r] = yr * local_nx();
    forward_rdispls_[r] = y0 * local_nx();
    reverse_send_[r] = local_nx() * yr;
    reverse_sdispls_[r] = local_nx() * y0;
    reverse_recv_[r] = xr * local_ny();
    reverse_rdispls_[r] = reverse_offset;
    reverse_offset += reverse_recv_[r];
  }
  });
}

void DistributedRealTransform::check_alias(const double* in, std::size_t n_in,
                                           double* out, std::size_t n_out,
                                           const char* who) const {
  // A real overlap test on the two ACTUAL extents: the layouts differ in size,
  // so a single-extent test would miss an overlap in the longer one.
  // std::less supplies a total order even for unrelated allocated arrays.
  const std::less<const double*> less;
  const bool valid = in != nullptr && out != nullptr;
  const bool overlap = valid && less(in, out + n_out) && less(out, in + n_in);
  const std::string refusal = core::collective_failure(
      valid && !overlap, "null or overlapping input/output buffers",
      grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument(std::string("DistributedRealTransform::") + who +
                                ": " + refusal);
  }
}

double DistributedRealTransform::eigenvalue(int p, int q) const {
  return real_eigenvalue(bx_, p, grid_.nx(), grid_.hx()) +
         real_eigenvalue(by_, q, grid_.ny(), grid_.hy());
}

void DistributedRealTransform::transform_rows(const double* in, double* out) const {
  check_alias(in, row_size_, out, row_size_, "transform_rows");
  line_x_->forward(in, out);
}

void DistributedRealTransform::inverse_rows(const double* in, double* out) const {
  check_alias(in, row_size_, out, row_size_, "inverse_rows");
  line_x_->inverse(in, out);
}

void DistributedRealTransform::transform_columns(const double* in,
                                                 double* out) const {
  check_alias(in, column_size_, out, column_size_, "transform_columns");
  line_y_->forward(in, out);
}

void DistributedRealTransform::inverse_columns(const double* in,
                                               double* out) const {
  check_alias(in, column_size_, out, column_size_, "inverse_columns");
  line_y_->inverse(in, out);
}

void DistributedRealTransform::to_columns(const double* rows,
                                          double* columns) const {
  check_alias(rows, row_size_, columns, column_size_, "to_columns");
  const int size = grid_.size();
  // The sanctioned opaque boundary (house rule 5): the MPI handle VALUE carried
  // as `void*`, never the address of an `MPI_Comm` variable. An address-of-handle
  // error aborted an earlier pore harness in this tree.
  MPI_Comm comm = core::to_mpi_comm(grid_.communicator());

  // Source `s` (= this rank) holds rows [y0_s, y0_s + ny_s) x all nx columns and
  // hands rank r the sub-range [x0_r, x0_r + nx_r) of each of its rows:
  //   sendcount[r] = ny_s * nx_r,   sdispls[r] = ny_s * x0_r.
  // Rank r (= this rank) receives from s the rows of s x its OWN columns:
  //   recvcount[s] = ny_s * nx_r,   rdispls[s] = y0_s * nx_r,
  // which is exactly where that block sits in x-fastest column storage: the
  // receive is contiguous and goes straight into the caller's buffer, and only
  // the send packs. No Sendrecv pairing is involved, so the circular wait that
  // the M4 halo exchange hit cannot arise: Alltoallv is one collective.
  const int ny_s = grid_.local_ny();

  // Pack the send side in x-fast order: `nx_r` contiguous doubles per row, which
  // is the order the receiver's block already has.
  for (int r = 0; r < size; ++r) {
    const int nx_r = core::BoundaryGrid::block_count(grid_.nx(), size, r);
    const int x0_r = core::BoundaryGrid::block_start(grid_.nx(), size, r);
    double* dst = transpose_stage_.data() + forward_sdispls_[r];
    for (int jj = 0; jj < ny_s; ++jj) {
      std::memcpy(dst + static_cast<std::size_t>(jj) * static_cast<std::size_t>(nx_r),
                  rows + static_cast<std::size_t>(jj) *
                             static_cast<std::size_t>(grid_.nx()) +
                             static_cast<std::size_t>(x0_r),
                  static_cast<std::size_t>(nx_r) * sizeof(double));
    }
  }

  check_mpi(MPI_Alltoallv(transpose_stage_.data(), forward_send_.data(), forward_sdispls_.data(),
                          MPI_DOUBLE, columns, forward_recv_.data(), forward_rdispls_.data(),
                          MPI_DOUBLE, comm),
            "to_columns");
}

void DistributedRealTransform::to_rows(const double* columns, double* rows) const {
  check_alias(columns, column_size_, rows, row_size_, "to_rows");
  const int size = grid_.size();
  MPI_Comm comm = core::to_mpi_comm(grid_.communicator());

  // The roles swap, and the displacements are DERIVED AGAIN rather than turned
  // around. Source r (= this rank) sends rank s the rows of s x its own columns:
  //   sendcount[s] = nx_r * ny_s,   sdispls[s] = nx_r * y0_s,
  // a contiguous run of its own column slab (the destination blocks sit in
  // ascending global-row order with no gap), so this direction packs nothing and
  // sends the caller's buffer itself. Rank s (= this rank) receives
  //   recvcount[r] = nx_r * ny_s,
  // and here the symmetry breaks: that block is a sub-range of each of the
  // receiver's rows, whose leading dimension is the GLOBAL `nx`, so no
  // displacement makes it contiguous. It receives into a stage and scatters.
  // Reusing the forward displacements — the tempting move, since the counts are
  // identical — would fill the slab from the wrong columns and leave a field that
  // is smooth, plausible and wrong everywhere except in the boundary rows.
  check_mpi(MPI_Alltoallv(columns, reverse_send_.data(), reverse_sdispls_.data(), MPI_DOUBLE,
                          transpose_stage_.data(), reverse_recv_.data(), reverse_rdispls_.data(),
                          MPI_DOUBLE, comm),
            "to_rows");

  for (int r = 0; r < size; ++r) {
    const int nx_from = core::BoundaryGrid::block_count(grid_.nx(), size, r);
    const int x0_from = core::BoundaryGrid::block_start(grid_.nx(), size, r);
    const double* src =
        transpose_stage_.data() + reverse_rdispls_[r];
    for (int jj = 0; jj < grid_.local_ny(); ++jj) {
      std::memcpy(rows + static_cast<std::size_t>(jj) *
                             static_cast<std::size_t>(grid_.nx()) +
                             static_cast<std::size_t>(x0_from),
                  src + static_cast<std::size_t>(jj) *
                            static_cast<std::size_t>(nx_from),
                  static_cast<std::size_t>(nx_from) * sizeof(double));
    }
  }
}

void DistributedRealTransform::divide_diagonal(double* columns, double mass,
                                               double scale) const {
  if (!std::isfinite(mass) || mass < 0.0 || !std::isfinite(scale) || scale < 0.0) {
    // A LOCAL throw is deliberate and safe on the preconditioner's hot path:
    // both scalars come from a reduction in the solver, so every rank passes the
    // same value and every rank throws. These are preconditions of the CALLER,
    // not rank-local properties of the data, which is the failure class
    // `core::collective_failure` exists for (house rule 9).
    throw std::invalid_argument(
        "DistributedRealTransform::divide_diagonal: mass and scale must be "
        "finite and non-negative, got mass = " +
        std::to_string(mass) + " and scale = " + std::to_string(scale));
  }

  const double smallest = mass + scale * eigenvalue(0, 0);
  const double largest = mass + scale * eigenvalue(nx() - 1, ny() - 1);
  if (!(smallest > 0.0) || !std::isfinite(largest)) {
    throw std::invalid_argument(
        "DistributedRealTransform::divide_diagonal: zero or non-finite diagonal");
  }

  // GLOBAL mode indices — the whole point of the offset argument in the header:
  // `p = local_x0() + i`. A rank that indexed `0 .. local_nx - 1` would collapse
  // every one of its modes toward `p = 0`, and the preconditioner would stay
  // symmetric, positive and wrong: exactly the M2 failure class, in a new
  // costume. The gate `bc.distributed_transform` puts a single mode in the LAST
  // block precisely so this line cannot be wrong and the check still pass.
  for (int j = 0; j < grid_.ny(); ++j) {
    const double ly = lambda_y_[static_cast<std::size_t>(j)];
    for (int i = 0; i < grid_.local_nx(); ++i) {
      const double lx = lambda_x_[static_cast<std::size_t>(i)];
      const std::size_t c =
          static_cast<std::size_t>(i) +
          static_cast<std::size_t>(grid_.local_nx()) * static_cast<std::size_t>(j);
      columns[c] /= mass + scale * (lx + ly);
    }
  }
}

void DistributedRealTransform::forward(const double* rows, double* coeff) const {
  check_alias(rows, row_size_, coeff, column_size_, "forward");
  // x first, while every line is complete on this rank; the transpose then lands
  // the coefficients in the layout where the y lines are complete; and only THEN
  // is the slow axis transformed. The order is forced — after the transpose the x
  // lines are broken across ranks — and so is the third step: a pipeline that
  // transposes and stops has a half-transformed array that still looks like
  // coefficients, still round-trips its own x pass, and is simply wrong (measured
  // here: a 26-unit round-trip error on an O(10) field, which is how this was
  // caught).
  line_x_->forward(rows, stage_rows_.data());
  to_columns(stage_rows_.data(), stage_columns_a_.data());
  line_y_->forward(stage_columns_a_.data(), coeff);
}

void DistributedRealTransform::inverse(const double* coeff, double* rows) const {
  check_alias(coeff, column_size_, rows, row_size_, "inverse");
  // The exact reverse: y first (the coefficient layout is where y lines are
  // complete), transpose, then x.
  line_y_->inverse(coeff, stage_columns_b_.data());
  to_rows(stage_columns_b_.data(), stage_rows_.data());
  line_x_->inverse(stage_rows_.data(), rows);
}

void DistributedRealTransform::apply_inverse(const double* rhs, double* out,
                                             double mass, double scale) const {
  const std::string refusal = core::collective_failure(
      rhs != nullptr && out != nullptr, "null reference-inverse buffer",
      grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument("DistributedRealTransform::apply_inverse: " + refusal);
  }
  // The per-iteration path, and the full five-step sequence: transform the
  // complete x rows, transpose, transform the complete y columns, divide by the
  // diagonal with GLOBAL mode indices, and run it backwards. Note what is NOT
  // here: no gather, no rank-0 assembly, no replicated box. Each rank touches
  // `local_ny*nx` samples and `local_nx*ny` coefficients, and the only global
  // traffic is the two transposes.
  line_x_->forward(rhs, stage_rows_.data());
  to_columns(stage_rows_.data(), stage_columns_a_.data());
  line_y_->forward(stage_columns_a_.data(), stage_columns_b_.data());
  divide_diagonal(stage_columns_b_.data(), mass, scale);
  line_y_->inverse(stage_columns_b_.data(), stage_columns_a_.data());
  to_rows(stage_columns_a_.data(), stage_rows_.data());
  line_x_->inverse(stage_rows_.data(), out);
}

}  // namespace fft
}  // namespace alouette
