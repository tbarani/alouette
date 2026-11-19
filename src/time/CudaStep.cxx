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

CudaStep::CudaStep(const SpectralGrid& grid, const Model& cpu, FftKind kind, void* comm)
    : model(cuda_thermodynamics(cpu)), fft(kind, {grid.Nx, grid.Ny, grid.Nz}, comm),
      hermitian(kind == FftKind::R2C),
      k2("cuda_k_squared", fft.spectral_shape()[0], fft.spectral_shape()[1],
         fft.spectral_shape()[2], FieldResidency::Cuda),
      mask_("cuda_dealias_mask", k2.size()) {
  const auto [nx, ny, nz] = fft.spectral_shape();
  Real host_k2("host_k_squared", nx, ny, nz);
  auto mask = Kokkos::create_mirror_view(mask_);
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        const auto flat = (static_cast<std::size_t>(k) * ny + j) * nx + i;
        host_k2.data()[flat] = grid.ksq(i, j, k);
        mask(flat) = !(filtered_mode(grid.global_i(i), grid.Nx) ||
                       filtered_mode(grid.global_j(j), grid.Ny) ||
                       filtered_mode(grid.global_k(k), grid.Nz));
      }
  k2.copy_from(host_k2);
  Kokkos::deep_copy(mask_, mask);
}

std::size_t CudaStep::metadata_bytes() const {
  return k2.size() * sizeof(double) + mask_.size() * sizeof(Mask::value_type);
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
