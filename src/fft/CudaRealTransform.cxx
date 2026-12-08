// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaRealTransform.cxx
 * \brief Batched cuFFT real extensions and resident MPI transposes.
 * \author Tommaso Barani
 */
#include "CudaRealTransform.h"
#include "../core/FieldOps.h"
#include "../core/MpiComm.h"
#include "alouette/core/Collective.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <mpi.h>
#if defined(OMPI_MAJOR_VERSION)
#include <mpi-ext.h>
#endif
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette::detail {
namespace {
using View = Kokkos::View<double*, Kokkos::CudaSpace>;
using ConstView = View::const_type;
using Complex = Kokkos::View<cufftDoubleComplex*, Kokkos::CudaSpace>;
using Indices = Kokkos::View<int*, Kokkos::CudaSpace>;
using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;
using fft::RealBasis;

void cufft_check(cufftResult code, const char* operation) {
  if (code != CUFFT_SUCCESS)
    throw std::runtime_error(std::string("CUDA real transform: ") + operation +
                             " returned cuFFT status " + std::to_string(code));
}

class Plan {
 public:
  Plan() { cufft_check(cufftCreate(&handle_), "cufftCreate"); }
  ~Plan() { cufftDestroy(handle_); }
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;
  cufftHandle get() const { return handle_; }
 private:
  cufftHandle handle_{};
};

// With M=2N, mirror f[j] into f[M-1-j] with even (cos) or odd (sin)
// parity. The unnormalised FFT then gives F[k] = exp(i*pi*k/M) times
// the FFTW cosine coefficient, or times -i times the sine coefficient.
// DCT-II uses k=0..N-1, DST-II k=1..N. Restore precisely that Hermitian
// half spectrum before C2R, then divide the reconstructed samples by M.
class LineBatch {
 public:
  LineBatch(const Kokkos::Cuda& exec, int n, int batch, int stride, int distance, RealBasis basis)
      : n_(n), m_(2 * n), batch_(batch), stride_(stride), distance_(distance),
        sine_(basis == RealBasis::SineII), extension_("boundary real extension", std::size_t(m_) * batch),
        spectrum_("boundary real spectrum", std::size_t(n + 1) * batch),
        phase_("boundary transform phase", n + 1) {
    if (basis != RealBasis::CosineII && basis != RealBasis::SineII)
      throw std::invalid_argument("CUDA real transform: invalid basis");
    auto phase = Kokkos::create_mirror_view(phase_);
    for (int k = 0; k <= n; ++k) {
      const double t = std::numbers::pi * k / m_;
      phase(k) = {std::cos(t), std::sin(t)};
    }
    phase(n) = {0.0, 1.0};
    Kokkos::deep_copy(phase_, phase);
    int length = m_, real_embed = m_, complex_embed = n_ + 1;
    std::size_t fbytes = 0, bbytes = 0;
    for (const auto plan : {forward_.get(), backward_.get()}) {
      cufft_check(cufftSetAutoAllocation(plan, 0), "cufftSetAutoAllocation");
      cufft_check(cufftSetStream(plan, exec.cuda_stream()), "cufftSetStream");
    }
    cufft_check(cufftMakePlanMany(forward_.get(), 1, &length, &real_embed, 1, m_,
                                &complex_embed, 1, n_ + 1, CUFFT_D2Z, batch_, &fbytes), "plan D2Z");
    cufft_check(cufftMakePlanMany(backward_.get(), 1, &length, &complex_embed, 1, n_ + 1,
                                &real_embed, 1, m_, CUFFT_Z2D, batch_, &bbytes), "plan Z2D");
    const std::size_t work_bytes = std::max(fbytes, bbytes);
    if (work_bytes > 0) {
      work_ = Kokkos::View<unsigned char*, Kokkos::CudaSpace>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "boundary cuFFT work"), work_bytes);
      cufft_check(cufftSetWorkArea(forward_.get(), work_.data()), "set D2Z work area");
      cufft_check(cufftSetWorkArea(backward_.get(), work_.data()), "set Z2D work area");
    }
  }

  // Public within this private TU so NVCC can take the extended lambda's parent address.
  void forward(const Kokkos::Cuda& e, const ConstView& in, const View& out) const {
    const int n = n_, m = m_, stride = stride_, distance = distance_;
    const bool sine = sine_;
    const auto ext = extension_;
    const auto spec = spectrum_, phase = phase_;
    const auto count = std::size_t(n) * batch_;
    Kokkos::parallel_for("boundary extend", Range(e, 0, count), KOKKOS_LAMBDA(std::size_t c) {
      const auto b = c / n, j = c % n;
      const auto v = in(b * distance + j * stride);
      ext(b * m + j) = v;
      ext(b * m + m - 1 - j) = sine ? -v : v;
    });
    cufft_check(cufftExecD2Z(forward_.get(), ext.data(), spec.data()), "execute D2Z");
    Kokkos::parallel_for("boundary dephase", Range(e, 0, count), KOKKOS_LAMBDA(std::size_t c) {
      const auto b = c / n, j = c % n, k = j + sine;
      const auto z = spec(b * (n + 1) + k), p = phase(k);
      out(b * distance + j * stride) = sine ? z.x * p.y - z.y * p.x : z.x * p.x + z.y * p.y;
    });
  }

  void inverse(const Kokkos::Cuda& e, const ConstView& in, const View& out) const {
    const int n = n_, m = m_, stride = stride_, distance = distance_;
    const bool sine = sine_;
    const auto ext = extension_;
    const auto spec = spectrum_, phase = phase_;
    Kokkos::parallel_for("boundary rephase", Range(e, 0, std::size_t(n + 1) * batch_),
        KOKKOS_LAMBDA(std::size_t c) {
          const auto b = c / (n + 1), k = c % (n + 1);
          if ((sine && k == 0) || (!sine && k == static_cast<std::size_t>(n))) {
            spec(c) = {0.0, 0.0};
          } else {
            const double v = in(b * distance + (k - sine) * stride);
            const auto p = phase(k);
            spec(c) = sine ? cufftDoubleComplex{v * p.y, -v * p.x}
                           : cufftDoubleComplex{v * p.x, v * p.y};
          }
        });
    cufft_check(cufftExecZ2D(backward_.get(), spec.data(), ext.data()), "execute Z2D");
    Kokkos::parallel_for("boundary inverse samples", Range(e, 0, std::size_t(n) * batch_),
        KOKKOS_LAMBDA(std::size_t c) {
          const auto b = c / n, j = c % n;
          out(b * distance + j * stride) = ext(b * m + j) / m;
        });
  }

 private:
  int n_, m_, batch_, stride_, distance_;
  bool sine_;
  View extension_;
  Complex spectrum_, phase_;
  Kokkos::View<unsigned char*, Kokkos::CudaSpace> work_;
  Plan forward_, backward_;
};

void pack_columns(const Kokkos::Cuda& exec, const ConstView& row, const View& packed,
                  const Indices::const_type& map) {
  Kokkos::parallel_for("boundary pack columns", Range(exec, 0, packed.extent(0)),
                       KOKKOS_LAMBDA(std::size_t c) { packed(c) = row(map(c)); });
}

void unpack_rows(const Kokkos::Cuda& exec, const ConstView& packed, const View& row,
                 const Indices::const_type& map) {
  Kokkos::parallel_for("boundary unpack rows", Range(exec, 0, packed.extent(0)),
                       KOKKOS_LAMBDA(std::size_t c) { row(map(c)) = packed(c); });
}

void divide_modes(const Kokkos::Cuda& exec, const View& modes, const ConstView& eigenvalues,
                  double mass, double scale) {
  Kokkos::parallel_for("boundary inverse eigenvalues", Range(exec, 0, modes.extent(0)),
      KOKKOS_LAMBDA(std::size_t c) { modes(c) /= mass + scale * eigenvalues(c); });
}
}  // namespace

/// \cond INTERNAL
struct CudaRealTransform::Impl {
  Impl(const core::BoundaryGrid& g, RealBasis bx, RealBasis by)
      : grid(g), comm(core::to_mpi_comm(g.communicator())),  // Opaque MPI handle.
        basis_x(bx), basis_y(by) {
    if (g.size() > 1) {
      bool aware = false;
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
      aware = MPIX_Query_cuda_support() != 0;
#endif
      const auto failure = core::collective_failure(aware, "CUDA real transposes require CUDA-aware MPI",
                                                     g.communicator());
      if (!failure.empty()) throw std::invalid_argument(failure);
    }
    core::collective_guard(g.communicator(), "CUDA real transform planning", [&] {
      if (static_cast<long long>(g.nx()) * g.ny() > std::numeric_limits<int>::max() / 2)
        throw std::invalid_argument("extended transform must fit cuFFT's plan dimensions");
      x = std::make_unique<LineBatch>(exec, g.nx(), g.local_ny(), 1, g.nx(), bx);
      y = std::make_unique<LineBatch>(exec, g.ny(), g.local_nx(), g.local_nx(), 1, by);
      const int nr = g.nx() * g.local_ny(), nc = g.local_nx() * g.ny();
      row = View("boundary transform rows", nr);
      col = View("boundary transform columns", nc);
      modes = View("boundary transform modes", nc);
      lambda = View("boundary transform eigenvalues", nc);
      auto h_lambda = Kokkos::create_mirror_view(lambda);
      for (int j = 0; j < g.ny(); ++j)
        for (int i = 0; i < g.local_nx(); ++i)
          h_lambda(i + g.local_nx() * j) = eigenvalue(g.local_x0() + i, j);
      Kokkos::deep_copy(lambda, h_lambda);
      if (g.size() == 1) return;
      packed = View("boundary transpose buffer", nr);
      map = Indices("boundary transpose map", nr);
      auto h_map = Kokkos::create_mirror_view(map);
      for (int r = 0; r < g.size(); ++r) {
        const int width = core::BoundaryGrid::block_count(g.nx(), g.size(), r);
        const int x0 = core::BoundaryGrid::block_start(g.nx(), g.size(), r);
        const int h = core::BoundaryGrid::block_count(g.ny(), g.size(), r);
        const int y0 = core::BoundaryGrid::block_start(g.ny(), g.size(), r);
        row_count.push_back(width * g.local_ny());
        row_offset.push_back(x0 * g.local_ny());
        col_count.push_back(h * g.local_nx());
        col_offset.push_back(y0 * g.local_nx());
        for (int j = 0; j < g.local_ny(); ++j)
          for (int i = 0; i < width; ++i)
            h_map(row_offset.back() + j * width + i) = j * g.nx() + x0 + i;
      }
      Kokkos::deep_copy(map, h_map);
    });
  }

  double eigenvalue(int i, int j) const {
    return fft::real_eigenvalue(basis_x, i, grid.nx(), grid.hx()) +
           fft::real_eigenvalue(basis_y, j, grid.ny(), grid.hy());
  }

  void transpose(bool reverse) const {
    if (!reverse) pack_columns(exec, row, packed, map);
    exec.fence();  // MPI consumes a device buffer, never a whole-slab host mirror.
    const int rc = reverse ?
        MPI_Alltoallv(col.data(), col_count.data(), col_offset.data(), MPI_DOUBLE,
                       packed.data(), row_count.data(), row_offset.data(), MPI_DOUBLE, comm) :
        MPI_Alltoallv(packed.data(), row_count.data(), row_offset.data(), MPI_DOUBLE,
                       col.data(), col_count.data(), col_offset.data(), MPI_DOUBLE, comm);
    if (rc != MPI_SUCCESS) throw std::runtime_error("CUDA real transform: MPI_Alltoallv failed");
    if (reverse) unpack_rows(exec, packed, row, map);
  }

  void forward(const ConstView& in, const View& out) const {
    if (grid.size() == 1) {
      x->forward(exec, in, row);
    } else {
      x->forward(exec, in, row);
      transpose(false);
    }
    y->forward(exec, grid.size() == 1 ? row : col, out);
  }

  void inverse(const ConstView& in, const View& out) const {
    if (grid.size() == 1) {
      y->inverse(exec, in, row);
    } else {
      y->inverse(exec, in, col);
      transpose(true);
    }
    x->inverse(exec, row, out);
  }

  void reference_inverse(const ConstView& in, const View& out, double mass, double scale) const {
    forward(in, modes);
    divide_modes(exec, modes, lambda, mass, scale);
    inverse(modes, out);
  }

  core::BoundaryGrid grid;
  MPI_Comm comm;
  RealBasis basis_x, basis_y;
  Kokkos::Cuda exec;
  std::unique_ptr<LineBatch> x, y;
  View row, col, modes, lambda, packed;
  Indices map;
  std::vector<int> row_count, row_offset, col_count, col_offset;
};
/// \endcond

CudaRealTransform::CudaRealTransform(const core::BoundaryGrid& g, RealBasis bx, RealBasis by)
    : impl_(std::make_unique<Impl>(g, bx, by)) {}
CudaRealTransform::~CudaRealTransform() = default;

void CudaRealTransform::forward(const Field<double>& rows, Field<double>& columns) {
  const auto& g = impl_->grid;
  core::collective_guard(g.communicator(), "CUDA real forward", [&] {
    FieldOps::check(rows);
    FieldOps::check(columns);
    if (&rows == &columns || rows.shape3() != std::array{g.nx(), g.local_ny(), 1} ||
        columns.shape3() != std::array{g.local_nx(), g.ny(), 1})
      throw std::invalid_argument("expected distinct row and column slabs");
  });
  impl_->forward(FieldOps::view(rows, true), FieldOps::view(columns, false));
  impl_->exec.fence();
  FieldOps::device_written(columns);
}

void CudaRealTransform::inverse(const Field<double>& columns, Field<double>& rows) {
  const auto& g = impl_->grid;
  core::collective_guard(g.communicator(), "CUDA real inverse", [&] {
    FieldOps::check(rows);
    FieldOps::check(columns);
    if (&rows == &columns || rows.shape3() != std::array{g.nx(), g.local_ny(), 1} ||
        columns.shape3() != std::array{g.local_nx(), g.ny(), 1})
      throw std::invalid_argument("expected distinct column and row slabs");
  });
  impl_->inverse(FieldOps::view(columns, true), FieldOps::view(rows, false));
  impl_->exec.fence();
  FieldOps::device_written(rows);
}

void CudaRealTransform::apply_inverse(const Field<double>& rhs, Field<double>& out,
                                      double mass, double scale) {
  const auto& g = impl_->grid;
  core::collective_guard(g.communicator(), "CUDA real reference inverse", [&] {
    FieldOps::check(rhs);
    FieldOps::check(out);
    if (rhs.shape3() != std::array{g.nx(), g.local_ny(), 1} || out.shape3() != rhs.shape3())
      throw std::invalid_argument("expected compatible row slabs");
    if (!std::isfinite(mass) || !std::isfinite(scale) || mass < 0.0 || scale < 0.0 ||
        !(mass + scale * impl_->eigenvalue(0, 0) > 0.0) ||
        !std::isfinite(mass + scale * impl_->eigenvalue(g.nx() - 1, g.ny() - 1)))
      throw std::invalid_argument("zero or nonfinite reference diagonal");
  });
  if (g.size() > 1) {
    const std::array<double, 4> params{mass, scale, -mass, -scale};
    std::array<double, 4> reduced{};
    MPI_Allreduce(params.data(), reduced.data(), 4, MPI_DOUBLE, MPI_MIN, impl_->comm);
    if (reduced[0] != -reduced[2] || reduced[1] != -reduced[3]) {
      throw std::invalid_argument(
          "CudaRealTransform::apply_inverse: mass or scale differs across ranks");
    }
  }
  impl_->reference_inverse(FieldOps::view(rhs, true), FieldOps::view(out, false), mass, scale);
  impl_->exec.fence();
  FieldOps::device_written(out);
}

void CudaRealTransform::apply_inverse_unchecked(const Field<double>& rhs, Field<double>& out,
                                                double mass, double scale) {
  FieldOps::check(rhs);
  FieldOps::check(out);
  impl_->reference_inverse(FieldOps::view(rhs, true), FieldOps::view(out, false), mass, scale);
  impl_->exec.fence();
  FieldOps::device_written(out);
}
}  // namespace alouette::detail
