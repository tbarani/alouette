// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FieldRealTransform.cxx
 * \brief Single-source Kokkos 2D distributed DCT-II/DST-II transforms with Staged/Aware MPI.
 * \author Tommaso Barani
 */
#include "FieldRealTransform.h"
#include "BatchedR2C.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/MpiComm.h"
#include "alouette/core/Collective.h"

#include <mpi.h>
#if defined(OMPI_MAJOR_VERSION)
#include <mpi-ext.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette::detail {
namespace {

using fft::RealBasis;

bool hasGpuAwareMpi() {
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  return MPIX_Query_cuda_support() != 0;
#elif defined(MPIX_GPU_SUPPORT_CUDA)
  int supported = 0;
  return MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, &supported) == MPI_SUCCESS &&
         supported != 0;
#else
  return false;
#endif
#elif defined(ALOUETTE_GPU_BACKEND_HIP)
#if defined(MPIX_ROCM_AWARE_SUPPORT) && MPIX_ROCM_AWARE_SUPPORT
  return MPIX_Query_rocm_support() != 0;
#elif defined(MPIX_GPU_SUPPORT_HIP)
  int supported = 0;
  return MPIX_GPU_query_support(MPIX_GPU_SUPPORT_HIP, &supported) == MPI_SUCCESS &&
         supported != 0;
#else
  return false;
#endif
#elif defined(ALOUETTE_GPU_BACKEND_SYCL)
#if defined(MPIX_ZE_AWARE_SUPPORT) && MPIX_ZE_AWARE_SUPPORT
  return MPIX_Query_ze_support() != 0;
#elif defined(MPIX_GPU_SUPPORT_ZE)
  int supported = 0;
  return MPIX_GPU_query_support(MPIX_GPU_SUPPORT_ZE, &supported) == MPI_SUCCESS &&
         supported != 0;
#else
  return false;
#endif
#else
  return false;
#endif
}

// With M=2N, mirror f[j] into f[M-1-j] with even (cos) or odd (sin)
// parity. The unnormalised FFT then gives F[k] = exp(i*pi*k/M) times
// the FFTW cosine coefficient, or times -i times the sine coefficient.
// DCT-II uses k=0..N-1, DST-II k=1..N. Restore precisely that Hermitian
// half spectrum before C2R, then divide the reconstructed samples by M.
template <class Exec>
class LineBatch {
 public:
  using View = RealView<Exec>;
  using ConstView = ConstRealView<Exec>;
  using Complex = ComplexView<Exec>;

  LineBatch(const Exec& exec, int n, int batch, int stride, int distance, RealBasis basis)
      : n_(n), m_(2 * n), batch_(batch), stride_(stride), distance_(distance),
        sine_(basis == RealBasis::SineII),
        extension_("boundary real extension", std::size_t(m_) * batch),
        spectrum_("boundary real spectrum", std::size_t(n + 1) * batch),
        phase_("boundary transform phase", n + 1),
        r2c_(exec, m_, batch_) {
    if (basis != RealBasis::CosineII && basis != RealBasis::SineII)
      throw std::invalid_argument("FieldRealTransform: invalid basis");
    auto phase = Kokkos::create_mirror_view(phase_);
    for (int k = 0; k <= n; ++k) {
      const double t = std::numbers::pi * k / m_;
      phase(k) = Kokkos::complex<double>(std::cos(t), std::sin(t));
    }
    phase(n) = Kokkos::complex<double>(0.0, 1.0);
    Kokkos::deep_copy(phase_, phase);
  }

  void forward(const Exec& e, const ConstView& in, const View& out) const {
    const int n = n_, m = m_, stride = stride_, distance = distance_;
    const bool sine = sine_;
    const auto ext = extension_;
    const auto spec = spectrum_, phase = phase_;
    using Policy2D = Kokkos::MDRangePolicy<
        Exec, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
    if (batch_ > 0 && n > 0) {
      Kokkos::parallel_for("boundary extend", Policy2D(e, {0, 0}, {batch_, n}),
                           KOKKOS_LAMBDA(int b, int j) {
                             const auto v = in(static_cast<std::size_t>(b) * distance +
                                               static_cast<std::size_t>(j) * stride);
                             const std::size_t base = static_cast<std::size_t>(b) * m;
                             ext(base + j) = v;
                             ext(base + m - 1 - j) = sine ? -v : v;
                           });
    }
    if constexpr (!is_device_exec_v<Exec>) e.fence();
    r2c_.forward(ext.data(), spec.data());
    if (batch_ > 0 && n > 0) {
      Kokkos::parallel_for("boundary dephase", Policy2D(e, {0, 0}, {batch_, n}),
                           KOKKOS_LAMBDA(int b, int j) {
                             const int k = j + sine;
                             const auto z = spec(static_cast<std::size_t>(b) * (n + 1) + k);
                             const auto p = phase(k);
                             out(static_cast<std::size_t>(b) * distance +
                                 static_cast<std::size_t>(j) * stride) =
                                 sine ? z.real() * p.imag() - z.imag() * p.real()
                                      : z.real() * p.real() + z.imag() * p.imag();
                           });
    }
  }

  void inverse(const Exec& e, const ConstView& in, const View& out) const {
    const int n = n_, m = m_, stride = stride_, distance = distance_;
    const bool sine = sine_;
    const auto ext = extension_;
    const auto spec = spectrum_, phase = phase_;
    using Policy2D = Kokkos::MDRangePolicy<
        Exec, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
    if (batch_ > 0) {
      Kokkos::parallel_for("boundary rephase", Policy2D(e, {0, 0}, {batch_, n + 1}),
                           KOKKOS_LAMBDA(int b, int k) {
                             const std::size_t c = static_cast<std::size_t>(b) * (n + 1) + k;
                             if ((sine && k == 0) || (!sine && k == n)) {
                               spec(c) = Kokkos::complex<double>(0.0, 0.0);
                             } else {
                               const double v = in(static_cast<std::size_t>(b) * distance +
                                                   static_cast<std::size_t>(k - sine) * stride);
                               const auto p = phase(k);
                               spec(c) = sine ? Kokkos::complex<double>(v * p.imag(), -v * p.real())
                                              : Kokkos::complex<double>(v * p.real(), v * p.imag());
                             }
                           });
    }
    if constexpr (!is_device_exec_v<Exec>) e.fence();
    r2c_.backward(spec.data(), ext.data());
    if (batch_ > 0 && n > 0) {
      const double inv_m = 1.0 / static_cast<double>(m);
      Kokkos::parallel_for("boundary inverse samples", Policy2D(e, {0, 0}, {batch_, n}),
                           KOKKOS_LAMBDA(int b, int j) {
                             out(static_cast<std::size_t>(b) * distance +
                                 static_cast<std::size_t>(j) * stride) =
                                 ext(static_cast<std::size_t>(b) * m + j) * inv_m;
                           });
    }
  }

 private:
  int n_, m_, batch_, stride_, distance_;
  bool sine_;
  View extension_;
  Complex spectrum_, phase_;
  BatchedR2C<Exec> r2c_;
};

template <class Exec>
void packColumns(const Exec& exec, const ConstRealView<Exec>& row, const RealView<Exec>& packed,
                  const Kokkos::View<const int*, typename Exec::memory_space>& map) {
  Kokkos::parallel_for("boundary pack columns", RangePolicy<Exec>(exec, 0, packed.extent(0)),
                       KOKKOS_LAMBDA(std::size_t c) { packed(c) = row(map(c)); });
}

template <class Exec>
void unpackRows(const Exec& exec, const ConstRealView<Exec>& packed, const RealView<Exec>& row,
                 const Kokkos::View<const int*, typename Exec::memory_space>& map) {
  Kokkos::parallel_for("boundary unpack rows", RangePolicy<Exec>(exec, 0, packed.extent(0)),
                       KOKKOS_LAMBDA(std::size_t c) { row(map(c)) = packed(c); });
}

template <class Exec>
void divideModes(const Exec& exec, const RealView<Exec>& modes,
                  const ConstRealView<Exec>& eigenvalues, double mass, double scale) {
  Kokkos::parallel_for("boundary inverse eigenvalues", RangePolicy<Exec>(exec, 0, modes.extent(0)),
                       KOKKOS_LAMBDA(std::size_t c) {
                         modes(c) /= mass + scale * eigenvalues(c);
                       });
}

}  // namespace

/// \cond INTERNAL
struct FieldRealTransform::ImplBase {
  virtual ~ImplBase() = default;
  virtual void forward(const Field<double>& rows, Field<double>& columns) = 0;
  virtual void inverse(const Field<double>& columns, Field<double>& rows) = 0;
  virtual void applyInverse(const Field<double>& rhs, Field<double>& out,
                             double mass, double scale) = 0;
  virtual void applyInverseUnchecked(const Field<double>& rhs, Field<double>& out,
                                       double mass, double scale) = 0;
};
/// \endcond

namespace {

template <class Exec>
struct FieldRealTransformImpl final : FieldRealTransform::ImplBase {
  using View = RealView<Exec>;
  using ConstView = ConstRealView<Exec>;
  using Indices = Kokkos::View<int*, typename Exec::memory_space>;
  using HostView = Kokkos::View<double*, Kokkos::HostSpace>;

  FieldRealTransformImpl(const core::BoundaryGrid& g, RealBasis bx, RealBasis by,
                         DeviceTransport transport)
      : grid(g), comm(core::toMpiComm(g.communicator())), basis_x(bx), basis_y(by),
        use_aware(is_device_exec_v<Exec> && transport == DeviceTransport::Aware) {
    if (g.size() > 1 && use_aware) {
      const bool aware = hasGpuAwareMpi();
      const auto failure = core::collectiveFailure(
          aware, "GPU-aware MPI unavailable for real transposes; select staged transport",
          g.communicator());
      if (!failure.empty()) throw std::invalid_argument(failure);
    }
    core::collectiveGuard(g.communicator(), "FieldRealTransform planning", [&] {
      if (static_cast<long long>(g.nx()) * g.ny() > std::numeric_limits<int>::max() / 2)
        throw std::invalid_argument("extended transform must fit plan dimensions");
      x = std::make_unique<LineBatch<Exec>>(exec, g.nx(), g.localNy(), 1, g.nx(), bx);
      y = std::make_unique<LineBatch<Exec>>(exec, g.ny(), g.localNx(), g.localNx(), 1, by);
      const int nr = g.nx() * g.localNy(), nc = g.localNx() * g.ny();
      row = View("boundary transform rows", nr);
      col = View("boundary transform columns", nc);
      modes = View("boundary transform modes", nc);
      lambda = View("boundary transform eigenvalues", nc);
      auto h_lambda = Kokkos::create_mirror_view(lambda);
      for (int j = 0; j < g.ny(); ++j)
        for (int i = 0; i < g.localNx(); ++i)
          h_lambda(i + g.localNx() * j) = eigenvalue(g.localX0() + i, j);
      Kokkos::deep_copy(lambda, h_lambda);
      if (g.size() == 1) return;
      packed = View("boundary transpose buffer", nr);
      if constexpr (is_device_exec_v<Exec>) {
        if (!use_aware) {
          h_packed = HostView("boundary transpose host packed", nr);
          h_col = HostView("boundary transpose host col", nc);
        }
      }
      map = Indices("boundary transpose map", nr);
      auto h_map = Kokkos::create_mirror_view(map);
      for (int r = 0; r < g.size(); ++r) {
        const int width = core::BoundaryGrid::blockCount(g.nx(), g.size(), r);
        const int x0 = core::BoundaryGrid::blockStart(g.nx(), g.size(), r);
        const int h = core::BoundaryGrid::blockCount(g.ny(), g.size(), r);
        const int y0 = core::BoundaryGrid::blockStart(g.ny(), g.size(), r);
        row_count.push_back(width * g.localNy());
        row_offset.push_back(x0 * g.localNy());
        col_count.push_back(h * g.localNx());
        col_offset.push_back(y0 * g.localNx());
        for (int j = 0; j < g.localNy(); ++j)
          for (int i = 0; i < width; ++i)
            h_map(row_offset.back() + j * width + i) = j * g.nx() + x0 + i;
      }
      Kokkos::deep_copy(map, h_map);
    });
  }

  ~FieldRealTransformImpl() override {
    if constexpr (is_device_exec_v<Exec>) {
      exec.fence();
    }
  }

  double eigenvalue(int i, int j) const {
    return fft::realEigenvalue(basis_x, i, grid.nx(), grid.hx()) +
           fft::realEigenvalue(basis_y, j, grid.ny(), grid.hy());
  }

  void transpose(bool reverse) const {
    if (!reverse) packColumns(exec, row, packed, map);
    if constexpr (is_device_exec_v<Exec>) {
      if (use_aware) {
        exec.fence();
        const int rc = reverse
            ? MPI_Alltoallv(col.data(), col_count.data(), col_offset.data(), MPI_DOUBLE,
                            packed.data(), row_count.data(), row_offset.data(), MPI_DOUBLE, comm)
            : MPI_Alltoallv(packed.data(), row_count.data(), row_offset.data(), MPI_DOUBLE,
                            col.data(), col_count.data(), col_offset.data(), MPI_DOUBLE, comm);
        if (rc != MPI_SUCCESS) throw std::runtime_error("FieldRealTransform: MPI_Alltoallv failed");
      } else {
        if (reverse) {
          Kokkos::deep_copy(exec, h_col, col);
          exec.fence();
          const int rc = MPI_Alltoallv(h_col.data(), col_count.data(), col_offset.data(),
                                       MPI_DOUBLE, h_packed.data(), row_count.data(),
                                       row_offset.data(), MPI_DOUBLE, comm);
          if (rc != MPI_SUCCESS)
            throw std::runtime_error("FieldRealTransform: MPI_Alltoallv failed");
          Kokkos::deep_copy(exec, packed, h_packed);
        } else {
          Kokkos::deep_copy(exec, h_packed, packed);
          exec.fence();
          const int rc = MPI_Alltoallv(h_packed.data(), row_count.data(), row_offset.data(),
                                       MPI_DOUBLE, h_col.data(), col_count.data(),
                                       col_offset.data(), MPI_DOUBLE, comm);
          if (rc != MPI_SUCCESS)
            throw std::runtime_error("FieldRealTransform: MPI_Alltoallv failed");
          Kokkos::deep_copy(exec, col, h_col);
        }
      }
    } else {
      exec.fence();
      const int rc = reverse
          ? MPI_Alltoallv(col.data(), col_count.data(), col_offset.data(), MPI_DOUBLE,
                          packed.data(), row_count.data(), row_offset.data(), MPI_DOUBLE, comm)
          : MPI_Alltoallv(packed.data(), row_count.data(), row_offset.data(), MPI_DOUBLE,
                          col.data(), col_count.data(), col_offset.data(), MPI_DOUBLE, comm);
      if (rc != MPI_SUCCESS) throw std::runtime_error("FieldRealTransform: MPI_Alltoallv failed");
    }
    if (reverse) unpackRows(exec, packed, row, map);
  }

  void runForward(const ConstView& in, const View& out) const {
    x->forward(exec, in, row);
    if (grid.size() > 1) transpose(false);
    y->forward(exec, grid.size() == 1 ? row : col, out);
  }

  void runInverse(const ConstView& in, const View& out) const {
    if (grid.size() == 1) {
      y->inverse(exec, in, row);
    } else {
      y->inverse(exec, in, col);
      transpose(true);
    }
    x->inverse(exec, row, out);
  }

  void runReferenceInverse(const ConstView& in, const View& out,
                             double mass, double scale) const {
    runForward(in, modes);
    divideModes(exec, modes, lambda, mass, scale);
    runInverse(modes, out);
  }

  void forward(const Field<double>& rows, Field<double>& columns) override {
    core::collectiveGuard(grid.communicator(), "FieldRealTransform forward", [&] {
      FieldAccess::check<Exec>(rows);
      FieldAccess::check<Exec>(columns);
      if (&rows == &columns || rows.shape3() != std::array{grid.nx(), grid.localNy(), 1} ||
          columns.shape3() != std::array{grid.localNx(), grid.ny(), 1})
        throw std::invalid_argument("expected distinct row and column slabs");
    });
    runForward(FieldAccess::view<Exec>(rows, true), FieldAccess::view<Exec>(columns, false));
    exec.fence();
    FieldAccess::markWritten<Exec>(columns);
  }

  void inverse(const Field<double>& columns, Field<double>& rows) override {
    core::collectiveGuard(grid.communicator(), "FieldRealTransform inverse", [&] {
      FieldAccess::check<Exec>(rows);
      FieldAccess::check<Exec>(columns);
      if (&rows == &columns || rows.shape3() != std::array{grid.nx(), grid.localNy(), 1} ||
          columns.shape3() != std::array{grid.localNx(), grid.ny(), 1})
        throw std::invalid_argument("expected distinct column and row slabs");
    });
    runInverse(FieldAccess::view<Exec>(columns, true), FieldAccess::view<Exec>(rows, false));
    exec.fence();
    FieldAccess::markWritten<Exec>(rows);
  }

  void applyInverse(const Field<double>& rhs, Field<double>& out,
                     double mass, double scale) override {
    core::collectiveGuard(grid.communicator(), "FieldRealTransform reference inverse", [&] {
      FieldAccess::check<Exec>(rhs);
      FieldAccess::check<Exec>(out);
      if (rhs.shape3() != std::array{grid.nx(), grid.localNy(), 1} ||
          out.shape3() != rhs.shape3())
        throw std::invalid_argument("expected compatible row slabs");
      if (!std::isfinite(mass) || !std::isfinite(scale) || mass < 0.0 || scale < 0.0 ||
          !(mass + scale * eigenvalue(0, 0) > 0.0) ||
          !std::isfinite(mass + scale * eigenvalue(grid.nx() - 1, grid.ny() - 1)))
        throw std::invalid_argument("zero or nonfinite reference diagonal");
    });
    if (grid.size() > 1) {
      const std::array<double, 4> params{mass, scale, -mass, -scale};
      std::array<double, 4> reduced{};
      MPI_Allreduce(params.data(), reduced.data(), 4, MPI_DOUBLE, MPI_MIN, comm);
      if (reduced[0] != -reduced[2] || reduced[1] != -reduced[3]) {
        throw std::invalid_argument(
            "FieldRealTransform::applyInverse: mass or scale differs across ranks");
      }
    }
    runReferenceInverse(FieldAccess::view<Exec>(rhs, true), FieldAccess::view<Exec>(out, false),
                          mass, scale);
    exec.fence();
    FieldAccess::markWritten<Exec>(out);
  }

  void applyInverseUnchecked(const Field<double>& rhs, Field<double>& out,
                               double mass, double scale) override {
    FieldAccess::check<Exec>(rhs);
    FieldAccess::check<Exec>(out);
    runReferenceInverse(FieldAccess::view<Exec>(rhs, true), FieldAccess::view<Exec>(out, false),
                          mass, scale);
    if constexpr (!is_device_exec_v<Exec>) exec.fence();
    FieldAccess::markWritten<Exec>(out);
  }

  core::BoundaryGrid grid;
  MPI_Comm comm;
  RealBasis basis_x, basis_y;
  bool use_aware{false};
  Exec exec;
  std::unique_ptr<LineBatch<Exec>> x, y;
  View row, col, modes, lambda, packed;
  HostView h_packed, h_col;
  Indices map;
  std::vector<int> row_count, row_offset, col_count, col_offset;
};

}  // namespace

FieldRealTransform::FieldRealTransform(const core::BoundaryGrid& grid, fft::RealBasis bx,
                                       fft::RealBasis by, ExecutionKind execution,
                                       DeviceTransport transport) {
  {
    const bool transport_ok =
        !(execution == ExecutionKind::Host && transport != DeviceTransport::Staged);
    const std::string failure = core::collectiveFailure(
        transport_ok, "FieldRealTransform: device transport requires Device execution",
        grid.communicator());
    if (!failure.empty()) {
      throw std::invalid_argument(failure);
    }
  }
  if (grid.size() > 1) {
    const std::array<int, 6> local_params{
        grid.nx(), grid.ny(), static_cast<int>(bx), static_cast<int>(by),
        static_cast<int>(execution), static_cast<int>(transport)};
    auto root_params = local_params;
    const int rc = MPI_Bcast(root_params.data(), static_cast<int>(root_params.size()),
                             MPI_INT, 0, core::toMpiComm(grid.communicator()));
    if (rc != MPI_SUCCESS) {
      throw std::runtime_error("FieldRealTransform: MPI_Bcast failed");
    }
    const std::string failure = core::collectiveFailure(
        local_params == root_params,
        "FieldRealTransform: ranks disagree on grid, basis, execution or transport",
        grid.communicator());
    if (!failure.empty()) {
      throw std::invalid_argument(failure);
    }
  }
  impl_ = dispatchExec(execution, [&](auto tag) -> std::unique_ptr<ImplBase> {
    using Exec = typename decltype(tag)::type;
    return std::make_unique<FieldRealTransformImpl<Exec>>(grid, bx, by, transport);
  });
}

FieldRealTransform::~FieldRealTransform() = default;

void FieldRealTransform::forward(const Field<double>& rows, Field<double>& columns) {
  impl_->forward(rows, columns);
}

void FieldRealTransform::inverse(const Field<double>& columns, Field<double>& rows) {
  impl_->inverse(columns, rows);
}

void FieldRealTransform::applyInverse(const Field<double>& rhs, Field<double>& out,
                                       double mass, double scale) {
  impl_->applyInverse(rhs, out, mass, scale);
}

void FieldRealTransform::applyInverseUnchecked(const Field<double>& rhs, Field<double>& out,
                                                 double mass, double scale) {
  impl_->applyInverseUnchecked(rhs, out, mass, scale);
}

}  // namespace alouette::detail
