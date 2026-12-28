// SPDX-License-Identifier: BSD-3-Clause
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
void checkMpi(int code, const char* who) {
  if (code != MPI_SUCCESS) {
    throw std::runtime_error(std::string("DistributedRealTransform::") + who +
                             ": MPI_Alltoallv failed, error code " +
                             std::to_string(code));
  }
}

void toColumnsUnchecked(const core::BoundaryGrid& grid,
                          std::vector<double>& transpose_stage,
                          const std::vector<int>& forward_send,
                          const std::vector<int>& forward_sdispls,
                          const std::vector<int>& forward_recv,
                          const std::vector<int>& forward_rdispls,
                          const double* rows, double* columns) {
  const int size = grid.size();
  MPI_Comm comm = core::toMpiComm(grid.communicator());
  const int ny_s = grid.localNy();
  for (int r = 0; r < size; ++r) {
    const int nx_r = core::BoundaryGrid::blockCount(grid.nx(), size, r);
    const int x0_r = core::BoundaryGrid::blockStart(grid.nx(), size, r);
    double* dst = transpose_stage.data() + forward_sdispls[r];
    for (int jj = 0; jj < ny_s; ++jj) {
      std::memcpy(dst + static_cast<std::size_t>(jj) * static_cast<std::size_t>(nx_r),
                  rows + static_cast<std::size_t>(jj) *
                             static_cast<std::size_t>(grid.nx()) +
                             static_cast<std::size_t>(x0_r),
                  static_cast<std::size_t>(nx_r) * sizeof(double));
    }
  }
  checkMpi(MPI_Alltoallv(transpose_stage.data(), forward_send.data(), forward_sdispls.data(),
                          MPI_DOUBLE, columns, forward_recv.data(), forward_rdispls.data(),
                          MPI_DOUBLE, comm),
            "toColumns");
}

void toRowsUnchecked(const core::BoundaryGrid& grid,
                       std::vector<double>& transpose_stage,
                       const std::vector<int>& reverse_send,
                       const std::vector<int>& reverse_sdispls,
                       const std::vector<int>& reverse_recv,
                       const std::vector<int>& reverse_rdispls,
                       const double* columns, double* rows) {
  const int size = grid.size();
  MPI_Comm comm = core::toMpiComm(grid.communicator());
  checkMpi(MPI_Alltoallv(columns, reverse_send.data(), reverse_sdispls.data(), MPI_DOUBLE,
                          transpose_stage.data(), reverse_recv.data(), reverse_rdispls.data(),
                          MPI_DOUBLE, comm),
            "toRows");
  for (int r = 0; r < size; ++r) {
    const int nx_from = core::BoundaryGrid::blockCount(grid.nx(), size, r);
    const int x0_from = core::BoundaryGrid::blockStart(grid.nx(), size, r);
    const double* src = transpose_stage.data() + reverse_rdispls[r];
    for (int jj = 0; jj < grid.localNy(); ++jj) {
      std::memcpy(rows + static_cast<std::size_t>(jj) *
                             static_cast<std::size_t>(grid.nx()) +
                             static_cast<std::size_t>(x0_from),
                  src + static_cast<std::size_t>(jj) *
                            static_cast<std::size_t>(nx_from),
                  static_cast<std::size_t>(nx_from) * sizeof(double));
    }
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
  core::collectiveGuard(grid_.communicator(), "DistributedRealTransform planning", [&] {
  line_x_ = std::make_unique<RealLineTransform>(grid_.nx(), bx_, grid_.localNy(),
                                                1, grid_.nx());
  line_y_ = std::make_unique<RealLineTransform>(grid_.ny(), by_, grid_.localNx(),
                                                grid_.localNx(), 1);

  row_size_ = static_cast<std::size_t>(grid_.nx()) *
              static_cast<std::size_t>(grid_.localNy());
  column_size_ = static_cast<std::size_t>(grid_.localNx()) *
                 static_cast<std::size_t>(grid_.ny());

  // Fixed grid eigenvalues: the diagonal is applied once per PCG iteration, so
  // the trigonometric evaluation is hoisted to construction. The GLOBAL mode
  // offset is applied here, once, exactly as the per-call loop did before.
  lambda_x_.resize(static_cast<std::size_t>(grid_.localNx()));
  for (int i = 0; i < grid_.localNx(); ++i) {
    lambda_x_[static_cast<std::size_t>(i)] =
        realEigenvalue(bx_, grid_.localX0() + i, grid_.nx(), grid_.hx());
  }
  lambda_y_.resize(static_cast<std::size_t>(grid_.ny()));
  for (int j = 0; j < grid_.ny(); ++j) {
    lambda_y_[static_cast<std::size_t>(j)] =
        realEigenvalue(by_, j, grid_.ny(), grid_.hy());
  }

  // Allocated once, here: `applyInverse` is the PCG preconditioner and runs once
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
    const int xr = core::BoundaryGrid::blockCount(nx(), size, r);
    const int x0 = core::BoundaryGrid::blockStart(nx(), size, r);
    const int yr = core::BoundaryGrid::blockCount(ny(), size, r);
    const int y0 = core::BoundaryGrid::blockStart(ny(), size, r);
    forward_send_[r] = localNy() * xr;
    forward_sdispls_[r] = localNy() * x0;
    forward_recv_[r] = yr * localNx();
    forward_rdispls_[r] = y0 * localNx();
    reverse_send_[r] = localNx() * yr;
    reverse_sdispls_[r] = localNx() * y0;
    reverse_recv_[r] = xr * localNy();
    reverse_rdispls_[r] = reverse_offset;
    reverse_offset += reverse_recv_[r];
  }
  });
}

void DistributedRealTransform::checkAlias(const double* in, std::size_t n_in,
                                           double* out, std::size_t n_out,
                                           const char* who) const {
  // A real overlap test on the two ACTUAL extents: the layouts differ in size,
  // so a single-extent test would miss an overlap in the longer one.
  // std::less supplies a total order even for unrelated allocated arrays.
  const std::less<const double*> less;
  const bool valid = in != nullptr && out != nullptr;
  const bool overlap = valid && less(in, out + n_out) && less(out, in + n_in);
  const std::string refusal = core::collectiveFailure(
      valid && !overlap, "null or overlapping input/output buffers",
      grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument(std::string("DistributedRealTransform::") + who +
                                ": " + refusal);
  }
}

double DistributedRealTransform::eigenvalue(int p, int q) const {
  return realEigenvalue(bx_, p, grid_.nx(), grid_.hx()) +
         realEigenvalue(by_, q, grid_.ny(), grid_.hy());
}

void DistributedRealTransform::transformRows(const double* in, double* out) const {
  checkAlias(in, row_size_, out, row_size_, "transformRows");
  line_x_->forward(in, out);
}

void DistributedRealTransform::inverseRows(const double* in, double* out) const {
  checkAlias(in, row_size_, out, row_size_, "inverseRows");
  line_x_->inverse(in, out);
}

void DistributedRealTransform::transformColumns(const double* in,
                                                 double* out) const {
  checkAlias(in, column_size_, out, column_size_, "transformColumns");
  line_y_->forward(in, out);
}

void DistributedRealTransform::inverseColumns(const double* in,
                                               double* out) const {
  checkAlias(in, column_size_, out, column_size_, "inverseColumns");
  line_y_->inverse(in, out);
}

void DistributedRealTransform::toColumns(const double* rows,
                                          double* columns) const {
  checkAlias(rows, row_size_, columns, column_size_, "toColumns");
  // The sanctioned opaque boundary (house rule 5): the MPI handle VALUE carried
  // as `void*`, never the address of an `MPI_Comm` variable.
  // Source `s` (= this rank) sends ny_s * nx_r to rank r; receive is contiguous.
  toColumnsUnchecked(grid_, transpose_stage_, forward_send_, forward_sdispls_,
                       forward_recv_, forward_rdispls_, rows, columns);
}

void DistributedRealTransform::toRows(const double* columns, double* rows) const {
  checkAlias(columns, column_size_, rows, row_size_, "toRows");
  // The roles swap: send is contiguous, receive scatters from transpose_stage_.
  toRowsUnchecked(grid_, transpose_stage_, reverse_send_, reverse_sdispls_,
                    reverse_recv_, reverse_rdispls_, columns, rows);
}

void DistributedRealTransform::divideDiagonal(double* columns, double mass,
                                               double scale) const {
  if (!std::isfinite(mass) || mass < 0.0 || !std::isfinite(scale) || scale < 0.0) {
    // A LOCAL throw is deliberate and safe on the preconditioner's hot path:
    // both scalars come from a reduction in the solver, so every rank passes the
    // same value and every rank throws. These are preconditions of the CALLER,
    // not rank-local properties of the data, which is the failure class
    // `core::collectiveFailure` exists for (house rule 9).
    throw std::invalid_argument(
        "DistributedRealTransform::divideDiagonal: mass and scale must be "
        "finite and non-negative, got mass = " +
        std::to_string(mass) + " and scale = " + std::to_string(scale));
  }

  const double smallest = mass + scale * eigenvalue(0, 0);
  const double largest = mass + scale * eigenvalue(nx() - 1, ny() - 1);
  if (!(smallest > 0.0) || !std::isfinite(largest)) {
    throw std::invalid_argument(
        "DistributedRealTransform::divideDiagonal: zero or non-finite diagonal");
  }

  // GLOBAL mode indices — the whole point of the offset argument in the header:
  // `p = localX0() + i`. A rank that indexed `0 .. local_nx - 1` would collapse
  // every one of its modes toward `p = 0`, and the preconditioner would stay
  // symmetric, positive and wrong: exactly the M2 failure class, in a new
  // costume. The gate `bc.distributed_transform` puts a single mode in the LAST
  // block precisely so this line cannot be wrong and the check still pass.
  for (int j = 0; j < grid_.ny(); ++j) {
    const double ly = lambda_y_[static_cast<std::size_t>(j)];
    for (int i = 0; i < grid_.localNx(); ++i) {
      const double lx = lambda_x_[static_cast<std::size_t>(i)];
      const std::size_t c =
          static_cast<std::size_t>(i) +
          static_cast<std::size_t>(grid_.localNx()) * static_cast<std::size_t>(j);
      columns[c] /= mass + scale * (lx + ly);
    }
  }
}

void DistributedRealTransform::forward(const double* rows, double* coeff) const {
  checkAlias(rows, row_size_, coeff, column_size_, "forward");
  // x first, while every line is complete on this rank; the transpose then lands
  // the coefficients in the layout where the y lines are complete; and only THEN
  // is the slow axis transformed. The order is forced — after the transpose the x
  // lines are broken across ranks — and so is the third step: a pipeline that
  // transposes and stops has a half-transformed array that still looks like
  // coefficients, still round-trips its own x pass, and is simply wrong (measured
  // here: a 26-unit round-trip error on an O(10) field, which is how this was
  // caught).
  line_x_->forward(rows, stage_rows_.data());
  if (grid_.size() == 1) {
    line_y_->forward(stage_rows_.data(), coeff);
    return;
  }
  toColumnsUnchecked(grid_, transpose_stage_, forward_send_, forward_sdispls_,
                       forward_recv_, forward_rdispls_, stage_rows_.data(),
                       stage_columns_a_.data());
  line_y_->forward(stage_columns_a_.data(), coeff);
}

void DistributedRealTransform::inverse(const double* coeff, double* rows) const {
  checkAlias(coeff, column_size_, rows, row_size_, "inverse");
  // The exact reverse: y first (the coefficient layout is where y lines are
  // complete), transpose, then x.
  if (grid_.size() == 1) {
    line_y_->inverse(coeff, stage_rows_.data());
    line_x_->inverse(stage_rows_.data(), rows);
    return;
  }
  line_y_->inverse(coeff, stage_columns_b_.data());
  toRowsUnchecked(grid_, transpose_stage_, reverse_send_, reverse_sdispls_,
                    reverse_recv_, reverse_rdispls_, stage_columns_b_.data(),
                    stage_rows_.data());
  line_x_->inverse(stage_rows_.data(), rows);
}

void DistributedRealTransform::applyInverse(const double* rhs, double* out,
                                             double mass, double scale) const {
  const std::string refusal = core::collectiveFailure(
      rhs != nullptr && out != nullptr, "null reference-inverse buffer",
      grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument("DistributedRealTransform::applyInverse: " + refusal);
  }
  // The per-iteration path, and the full five-step sequence: transform the
  // complete x rows, transpose, transform the complete y columns, divide by the
  // diagonal with GLOBAL mode indices, and run it backwards. Note what is NOT
  // here: no gather, no rank-0 assembly, no replicated box. Each rank touches
  // `local_ny*nx` samples and `local_nx*ny` coefficients, and the only global
  // traffic is the two transposes.
  line_x_->forward(rhs, stage_rows_.data());
  if (grid_.size() == 1) {
    line_y_->forward(stage_rows_.data(), stage_columns_b_.data());
    divideDiagonal(stage_columns_b_.data(), mass, scale);
    line_y_->inverse(stage_columns_b_.data(), stage_rows_.data());
    line_x_->inverse(stage_rows_.data(), out);
    return;
  }
  toColumnsUnchecked(grid_, transpose_stage_, forward_send_, forward_sdispls_,
                       forward_recv_, forward_rdispls_, stage_rows_.data(),
                       stage_columns_a_.data());
  line_y_->forward(stage_columns_a_.data(), stage_columns_b_.data());
  divideDiagonal(stage_columns_b_.data(), mass, scale);
  line_y_->inverse(stage_columns_b_.data(), stage_columns_a_.data());
  toRowsUnchecked(grid_, transpose_stage_, reverse_send_, reverse_sdispls_,
                    reverse_recv_, reverse_rdispls_, stage_columns_a_.data(),
                    stage_rows_.data());
  line_x_->inverse(stage_rows_.data(), out);
}

}  // namespace fft
}  // namespace alouette
