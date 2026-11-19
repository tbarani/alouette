// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaStep.cxx
 * \brief Resident CUDA spectral operations and local scalar reductions.
 * \author Tommaso Barani
 */
#include "CudaStep.h"

#ifdef ALOUETTE_HAVE_GPU
#include "StabilizedMath.h"
#include "../core/FieldOps.h"
#include "alouette/core/SpectralGrid.h"

#include <stdexcept>

namespace alouette::detail {
namespace {
using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;
}

CudaStep::CudaStep(const SpectralGrid& grid, CudaThermodynamics hooks,
                   FftKind kind, CudaFft&& plan)
    : model(std::move(hooks)), fft(std::move(plan)),
      hermitian(kind == FftKind::R2C),
      k2("cuda_k_squared", fft.spectral_shape()[0], fft.spectral_shape()[1],
         fft.spectral_shape()[2], FieldResidency::Cuda),
      kx("cuda_kx", k2.extent(0), k2.extent(1), k2.extent(2), FieldResidency::Cuda),
      ky("cuda_ky", k2.extent(0), k2.extent(1), k2.extent(2), FieldResidency::Cuda),
      kz("cuda_kz", k2.extent(0), k2.extent(1), k2.extent(2), FieldResidency::Cuda),
      mask_("cuda_dealias_mask", k2.size()) {
  const auto [nx, ny, nz] = fft.spectral_shape();
  Real host_k2("host_k_squared", nx, ny, nz);
  Real host_kx("host_kx", nx, ny, nz), host_ky("host_ky", nx, ny, nz),
      host_kz("host_kz", nx, ny, nz);
  auto mask = Kokkos::create_mirror_view(mask_);
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const auto flat = (static_cast<std::size_t>(k) * ny + j) * nx + i;
        host_k2.data()[flat] = grid.ksq(i, j, k);
        host_kx.data()[flat] = grid.kx[static_cast<std::size_t>(grid.global_i(i))];
        host_ky.data()[flat] = grid.ky[static_cast<std::size_t>(grid.global_j(j))];
        host_kz.data()[flat] = grid.kz[static_cast<std::size_t>(grid.global_k(k))];
        mask(flat) = !(filtered_mode(grid.global_i(i), grid.Nx) ||
                       filtered_mode(grid.global_j(j), grid.Ny) ||
                       filtered_mode(grid.global_k(k), grid.Nz));
      }
  k2.copy_from(host_k2);
  kx.copy_from(host_kx);
  ky.copy_from(host_ky);
  kz.copy_from(host_kz);
  Kokkos::deep_copy(mask_, mask);
}

std::size_t CudaStep::metadata_bytes() const {
  return (k2.size() + kx.size() + ky.size() + kz.size()) * sizeof(double) +
         mask_.size() * sizeof(Mask::value_type);
}

void CudaStep::zero(Real& field) { FieldOps::fill(field, 0.0); }

void CudaStep::check_restart_field(const Real& field) { FieldOps::check(field); }

void CudaStep::copy_filtered(const Spectrum& in, Spectrum& out, bool filter) const {
  if (!filter) {
    out.copy_from(in);
    return;
  }
  FieldOps::check(in);
  FieldOps::check(out);
  if (in.shape3() != k2.shape3() || out.shape3() != k2.shape3()) {
    throw std::invalid_argument("CUDA filter: unexpected spectrum shape");
  }
  const FieldOps::ComplexView::const_type src = FieldOps::view(in, true);
  const auto count = in.size();
  const Mask::const_type mask = mask_;
  const auto dst = FieldOps::view(out, false);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette_cuda_copy_filtered", Range(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    dst(i) = mask(i) ? src(i) : cufftDoubleComplex{0.0, 0.0};
  });
  exec.fence();
  FieldOps::device_written(out);
}

void CudaStep::multiply(Spectrum& target, const Spectrum& p) {
  FieldOps::check(target);
  FieldOps::check(p);
  const auto dst = FieldOps::view(target, true);
  const FieldOps::ComplexView::const_type src = FieldOps::view(p, true);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette_cuda_apply_P", Range(exec, 0, target.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    const double factor = src(i).x;
    dst(i).x *= factor;
    dst(i).y *= factor;
  });
  exec.fence();
  FieldOps::device_written(target);
}

void CudaStep::laplacian_symbol(const Spectrum& src, Spectrum& dst) const {
  FieldOps::check(src);
  FieldOps::check(dst);
  if (src.shape3() != k2.shape3() || dst.shape3() != k2.shape3())
    throw std::invalid_argument("CUDA Laplacian symbol: unexpected spectrum shape");
  const FieldOps::ComplexView::const_type in = FieldOps::view(src, true);
  const auto out = FieldOps::view(dst, false);
  const FieldOps::View::const_type squared = FieldOps::view(k2, true);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette_cuda_laplacian_symbol", Range(exec, 0, src.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    const double factor = -squared(i);
    const auto v = in(i);
    out(i) = {factor * v.x, factor * v.y};
  });
  exec.fence();
  FieldOps::device_written(dst);
}

void CudaStep::derivative_symbol(int axis, const Spectrum& src, Spectrum& dst) const {
  if (axis < 0 || axis > 2) throw std::out_of_range("CUDA derivative axis");
  FieldOps::check(src);
  FieldOps::check(dst);
  if (src.shape3() != k2.shape3() || dst.shape3() != k2.shape3())
    throw std::invalid_argument("CUDA derivative symbol: unexpected spectrum shape");
  const FieldOps::ComplexView::const_type in = FieldOps::view(src, true);
  const auto out = FieldOps::view(dst, false);
  const FieldOps::View::const_type ktab = axis == 0 ? FieldOps::view(kx, true)
                                      : axis == 1 ? FieldOps::view(ky, true)
                                                  : FieldOps::view(kz, true);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette_cuda_derivative_symbol", Range(exec, 0, src.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    const double k = ktab(i);
    const auto v = in(i);
    out(i) = {-k * v.y, k * v.x};
  });
  exec.fence();
  FieldOps::device_written(dst);
}

void CudaStep::multiply_ik_inplace(int axis, Spectrum& buf) const {
  derivative_symbol(axis, buf, buf);
}

void CudaStep::add(Spectrum& target, const Spectrum& source) {
  FieldOps::check(target);
  FieldOps::check(source);
  const auto dst = FieldOps::view(target, true);
  const FieldOps::ComplexView::const_type src = FieldOps::view(source, true);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette_cuda_add_source", Range(exec, 0, target.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    dst(i).x += src(i).x;
    dst(i).y += src(i).y;
  });
  exec.fence();
  FieldOps::device_written(target);
}

void CudaStep::copy_spectrum(const Spectrum& source, Spectrum& destination) {
  FieldOps::check(source);
  FieldOps::check(destination);
  if (source.shape3() != destination.shape3())
    throw std::invalid_argument("CUDA spectrum copy: shapes differ");
  destination.copy_from(source);
}

void CudaStep::abm_combine(Spectrum& state, const Spectrum& previous,
                           const Spectrum& current, const Spectrum& linear,
                           const Spectrum* history, int entries,
                           const double* weights, double h) {
  constexpr int kMaxEntries = 5;
  if (entries < 1 || entries > kMaxEntries)
    throw std::invalid_argument("CUDA ABM update: entries must be 1..5");
  if ((entries > 1) && history == nullptr)
    throw std::invalid_argument("CUDA ABM update: missing history");
  FieldOps::check(state);
  FieldOps::check(previous);
  FieldOps::check(current);
  FieldOps::check(linear);
  if (state.shape3() != previous.shape3() || state.shape3() != current.shape3() ||
      state.shape3() != linear.shape3())
    throw std::invalid_argument("CUDA ABM update: state shapes differ");
  Kokkos::Array<double, kMaxEntries> w{};
  for (int i = 0; i < entries; ++i) w[i] = weights[i];
  Kokkos::Array<FieldOps::ComplexView::const_type, kMaxEntries - 1> hv{};
  for (int i = 1; i < entries; ++i) {
    FieldOps::check(history[i - 1]);
    if (history[i - 1].shape3() != state.shape3())
      throw std::invalid_argument("CUDA ABM update: history shape differs");
    hv[i - 1] = FieldOps::view(history[i - 1], true);
  }
  const auto u = FieldOps::view(state, false);
  const FieldOps::ComplexView::const_type prev = FieldOps::view(previous, true);
  const FieldOps::ComplexView::const_type now = FieldOps::view(current, true);
  const FieldOps::ComplexView::const_type lin = FieldOps::view(linear, true);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette_cuda_abm_combine", Range(exec, 0, state.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    double nr = prev(i).x + h * w[0] * now(i).x;
    double ni = prev(i).y + h * w[0] * now(i).y;
    for (int q = 1; q < entries; ++q) {
      nr += h * w[q] * hv[q - 1](i).x;
      ni += h * w[q] * hv[q - 1](i).y;
    }
    const double den = 1.0 - h * lin(i).x;
    u(i) = {nr / den, ni / den};
  });
  exec.fence();
  FieldOps::device_written(state);
}

void CudaStep::update(Spectrum& state, const Spectrum& density, const Spectrum& linear,
                      double h, double s) {
  FieldOps::check(state);
  FieldOps::check(density);
  FieldOps::check(linear);
  const auto u = FieldOps::view(state, true);
  const FieldOps::ComplexView::const_type n = FieldOps::view(density, true);
  const FieldOps::ComplexView::const_type l = FieldOps::view(linear, true);
  const StabilizedMath formula{h, s, 1.0 + s * h};
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette_cuda_stabilized_update", Range(exec, 0, state.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    const auto den = formula.denominator(l(i).x);
    u(i) = {formula.numerator(u(i).x, n(i).x) / den,
            formula.numerator(u(i).y, n(i).y) / den};
  });
  exec.fence();
  FieldOps::device_written(state);
}

std::pair<double, bool> CudaStep::sum_finite(const Real& field) {
  FieldOps::check(field);
  const FieldOps::View::const_type view = FieldOps::view(field, true);
  double total = 0.0;
  int bad = 0;
  const Kokkos::Cuda exec;
  Kokkos::parallel_reduce("alouette_cuda_real_diagnostics", Range(exec, 0, field.size()),
                          KOKKOS_LAMBDA(std::size_t i, double& sum, int& invalid) {
    const auto value = view(i);
    if (Kokkos::isfinite(value)) sum += value;
    else invalid = 1;
  }, Kokkos::Sum<double>(total), Kokkos::Max<int>(bad));
  exec.fence();
  return {total, bad != 1};
}

double CudaStep::gradient_sum(const SpectralGrid& grid, const Spectrum& field, double kappa) const {
  FieldOps::check(field);
  const FieldOps::ComplexView::const_type spectrum = FieldOps::view(field, true);
  const FieldOps::View::const_type squared = FieldOps::view(k2, true);
  const auto nx = static_cast<std::size_t>(field.extent(0));
  const auto global_nx = grid.Nx;
  const auto ox = grid.ox0;
  const bool half = hermitian;
  const Kokkos::Cuda exec;
  double total = 0.0;
  Kokkos::parallel_reduce("alouette_cuda_gradient_energy", Range(exec, 0, field.size()),
                          KOKKOS_LAMBDA(std::size_t i, double& sum) {
    const int gx = ox + static_cast<int>(i % nx);
    const double weight = half && gx != 0 && !(global_nx % 2 == 0 && gx == global_nx / 2)
        ? 2.0 : 1.0;
    const auto h = spectrum(i);
    sum += weight * 0.5 * kappa * squared(i) * (h.x * h.x + h.y * h.y);
  }, total);
  exec.fence();
  return total;
}
}  // namespace alouette::detail
#endif
