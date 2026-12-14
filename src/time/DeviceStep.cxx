// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceStep.cxx
 * \brief Portable Kokkos::DefaultExecutionSpace spectral operations and local scalar reductions.
 * \author Tommaso Barani
 */
#include "DeviceStep.h"

#ifdef ALOUETTE_HAVE_GPU
#include "StabilizedMath.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/FieldOps.h"
#include "alouette/core/SpectralGrid.h"

#include <stdexcept>

namespace alouette::detail {
namespace {
using Range = RangePolicy<DeviceExec>;
}  // namespace

DeviceStep::DeviceStep(const SpectralGrid& grid, DeviceThermodynamics hooks,
                       FftKind kind, FieldFft&& plan)
    : model(std::move(hooks)), fft(std::move(plan)),
      hermitian(kind == FftKind::R2C),
      k2("device_k_squared", fft.spectral_shape()[0], fft.spectral_shape()[1],
         fft.spectral_shape()[2], FieldResidency::Device),
      kx("device_kx", k2.extent(0), k2.extent(1), k2.extent(2), FieldResidency::Device),
      ky("device_ky", k2.extent(0), k2.extent(1), k2.extent(2), FieldResidency::Device),
      kz("device_kz", k2.extent(0), k2.extent(1), k2.extent(2), FieldResidency::Device),
      mask_("device_dealias_mask", k2.size()) {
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

std::size_t DeviceStep::metadata_bytes() const {
  return (k2.size() + kx.size() + ky.size() + kz.size()) * sizeof(double) +
         mask_.size() * sizeof(Mask::value_type);
}

void DeviceStep::zero(Real& field) { FieldOps::fill(field, 0.0); }

void DeviceStep::check_restart_field(const Real& field) {
  FieldAccess::check<DeviceExec>(field);
}

void DeviceStep::copy_filtered(const Spectrum& in, Spectrum& out, bool filter) const {
  if (!filter) {
    copy_spectrum(in, out);
    return;
  }
  FieldAccess::check<DeviceExec>(in);
  FieldAccess::check<DeviceExec>(out);
  if (in.shape3() != k2.shape3() || out.shape3() != k2.shape3()) {
    throw std::invalid_argument("Device filter: unexpected spectrum shape");
  }
  const ConstComplexView<DeviceExec> src = FieldAccess::view<DeviceExec>(in, true);
  const auto count = in.size();
  const Mask::const_type mask = mask_;
  const auto dst = FieldAccess::view<DeviceExec>(out, false);
  const DeviceExec exec;
  Kokkos::parallel_for("alouette_device_copy_filtered", Range(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    dst(i) = mask(i) ? src(i) : Kokkos::complex<double>(0.0, 0.0);
  });
  FieldAccess::mark_written<DeviceExec>(out);
}

void DeviceStep::multiply(Spectrum& target, const Spectrum& p) {
  FieldAccess::check<DeviceExec>(target);
  FieldAccess::check<DeviceExec>(p);
  const auto dst = FieldAccess::view<DeviceExec>(target, true);
  const ConstComplexView<DeviceExec> src = FieldAccess::view<DeviceExec>(p, true);
  const DeviceExec exec;
  Kokkos::parallel_for("alouette_device_apply_P", Range(exec, 0, target.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    const double factor = src(i).real();
    dst(i) = Kokkos::complex<double>(dst(i).real() * factor, dst(i).imag() * factor);
  });
  FieldAccess::mark_written<DeviceExec>(target);
}

void DeviceStep::laplacian_symbol(const Spectrum& src, Spectrum& dst) const {
  FieldAccess::check<DeviceExec>(src);
  FieldAccess::check<DeviceExec>(dst);
  if (src.shape3() != k2.shape3() || dst.shape3() != k2.shape3())
    throw std::invalid_argument("Device Laplacian symbol: unexpected spectrum shape");
  const ConstComplexView<DeviceExec> in = FieldAccess::view<DeviceExec>(src, true);
  const auto out = FieldAccess::view<DeviceExec>(dst, false);
  const ConstRealView<DeviceExec> squared = FieldAccess::view<DeviceExec>(k2, true);
  const DeviceExec exec;
  Kokkos::parallel_for("alouette_device_laplacian_symbol", Range(exec, 0, src.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    const double factor = -squared(i);
    const auto v = in(i);
    out(i) = Kokkos::complex<double>(factor * v.real(), factor * v.imag());
  });
  FieldAccess::mark_written<DeviceExec>(dst);
}

void DeviceStep::derivative_symbol(int axis, const Spectrum& src, Spectrum& dst) const {
  if (axis < 0 || axis > 2) throw std::out_of_range("Device derivative axis");
  FieldAccess::check<DeviceExec>(src);
  FieldAccess::check<DeviceExec>(dst);
  if (src.shape3() != k2.shape3() || dst.shape3() != k2.shape3())
    throw std::invalid_argument("Device derivative symbol: unexpected spectrum shape");
  const ConstComplexView<DeviceExec> in = FieldAccess::view<DeviceExec>(src, true);
  const auto out = FieldAccess::view<DeviceExec>(dst, false);
  const ConstRealView<DeviceExec> ktab = axis == 0 ? FieldAccess::view<DeviceExec>(kx, true)
                                       : axis == 1 ? FieldAccess::view<DeviceExec>(ky, true)
                                                   : FieldAccess::view<DeviceExec>(kz, true);
  const DeviceExec exec;
  Kokkos::parallel_for("alouette_device_derivative_symbol", Range(exec, 0, src.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    const double k = ktab(i);
    const auto v = in(i);
    out(i) = Kokkos::complex<double>(-k * v.imag(), k * v.real());
  });
  FieldAccess::mark_written<DeviceExec>(dst);
}

void DeviceStep::multiply_ik_inplace(int axis, Spectrum& buf) const {
  derivative_symbol(axis, buf, buf);
}

void DeviceStep::add(Spectrum& target, const Spectrum& source) {
  FieldAccess::check<DeviceExec>(target);
  FieldAccess::check<DeviceExec>(source);
  const auto dst = FieldAccess::view<DeviceExec>(target, true);
  const ConstComplexView<DeviceExec> src = FieldAccess::view<DeviceExec>(source, true);
  const DeviceExec exec;
  Kokkos::parallel_for("alouette_device_add_source", Range(exec, 0, target.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    dst(i) = Kokkos::complex<double>(dst(i).real() + src(i).real(),
                                     dst(i).imag() + src(i).imag());
  });
  FieldAccess::mark_written<DeviceExec>(target);
}

void DeviceStep::copy_spectrum(const Spectrum& source, Spectrum& destination) {
  FieldAccess::check<DeviceExec>(source);
  FieldAccess::check<DeviceExec>(destination);
  if (source.shape3() != destination.shape3()) {
    throw std::invalid_argument("DeviceStep::copy_spectrum: shape mismatch");
  }
  if (&source == &destination || source.size() == 0) {
    return;
  }
  const ConstComplexView<DeviceExec> src = FieldAccess::view<DeviceExec>(source, true);
  const ComplexView<DeviceExec> dst = FieldAccess::view<DeviceExec>(destination, false);
  const DeviceExec exec;
  Kokkos::deep_copy(exec, dst, src);
  FieldAccess::mark_written<DeviceExec>(destination);
}

void DeviceStep::abm_combine(Spectrum& state, const Spectrum& previous,
                             const Spectrum& current, const Spectrum& linear,
                             const Spectrum* history, int entries,
                             const double* weights, double h) {
  constexpr int kMaxEntries = 5;
  if (entries < 1 || entries > kMaxEntries)
    throw std::invalid_argument("Device ABM update: entries must be 1..5");
  if ((entries > 1) && history == nullptr)
    throw std::invalid_argument("Device ABM update: missing history");
  FieldAccess::check<DeviceExec>(state);
  FieldAccess::check<DeviceExec>(previous);
  FieldAccess::check<DeviceExec>(current);
  FieldAccess::check<DeviceExec>(linear);
  if (state.shape3() != previous.shape3() || state.shape3() != current.shape3() ||
      state.shape3() != linear.shape3())
    throw std::invalid_argument("Device ABM update: state shapes differ");
  Kokkos::Array<double, kMaxEntries> w{};
  for (int i = 0; i < entries; ++i) w[i] = weights[i];
  Kokkos::Array<ConstComplexView<DeviceExec>, kMaxEntries - 1> hv{};
  for (int i = 1; i < entries; ++i) {
    FieldAccess::check<DeviceExec>(history[i - 1]);
    if (history[i - 1].shape3() != state.shape3())
      throw std::invalid_argument("Device ABM update: history shape differs");
    hv[i - 1] = FieldAccess::view<DeviceExec>(history[i - 1], true);
  }
  const auto u = FieldAccess::view<DeviceExec>(state, false);
  const ConstComplexView<DeviceExec> prev = FieldAccess::view<DeviceExec>(previous, true);
  const ConstComplexView<DeviceExec> now = FieldAccess::view<DeviceExec>(current, true);
  const ConstComplexView<DeviceExec> lin = FieldAccess::view<DeviceExec>(linear, true);
  const DeviceExec exec;
  Kokkos::parallel_for("alouette_device_abm_combine", Range(exec, 0, state.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    double nr = prev(i).real() + h * w[0] * now(i).real();
    double ni = prev(i).imag() + h * w[0] * now(i).imag();
    for (int q = 1; q < entries; ++q) {
      nr += h * w[q] * hv[q - 1](i).real();
      ni += h * w[q] * hv[q - 1](i).imag();
    }
    const double den = 1.0 - h * lin(i).real();
    u(i) = Kokkos::complex<double>(nr / den, ni / den);
  });
  FieldAccess::mark_written<DeviceExec>(state);
}

void DeviceStep::update(Spectrum& state, const Spectrum& density, const Spectrum& linear,
                        double h, double s) {
  FieldAccess::check<DeviceExec>(state);
  FieldAccess::check<DeviceExec>(density);
  FieldAccess::check<DeviceExec>(linear);
  const auto u = FieldAccess::view<DeviceExec>(state, true);
  const ConstComplexView<DeviceExec> n = FieldAccess::view<DeviceExec>(density, true);
  const ConstComplexView<DeviceExec> l = FieldAccess::view<DeviceExec>(linear, true);
  const StabilizedMath formula{h, s, 1.0 + s * h};
  const DeviceExec exec;
  Kokkos::parallel_for("alouette_device_stabilized_update", Range(exec, 0, state.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
    const auto den = formula.denominator(l(i).real());
    u(i) = Kokkos::complex<double>(formula.numerator(u(i).real(), n(i).real()) / den,
                                   formula.numerator(u(i).imag(), n(i).imag()) / den);
  });
  FieldAccess::mark_written<DeviceExec>(state);
}

std::pair<double, bool> DeviceStep::sum_finite(const Real& field) {
  FieldAccess::check<DeviceExec>(field);
  const ConstRealView<DeviceExec> view = FieldAccess::view<DeviceExec>(field, true);
  double total = 0.0;
  int bad = 0;
  const DeviceExec exec;
  Kokkos::parallel_reduce("alouette_device_real_diagnostics", Range(exec, 0, field.size()),
                          KOKKOS_LAMBDA(std::size_t i, double& sum, int& invalid) {
    const auto value = view(i);
    if (Kokkos::isfinite(value)) sum += value;
    else invalid = 1;
  }, Kokkos::Sum<double>(total), Kokkos::Max<int>(bad));
  return {total, bad != 1};
}

double DeviceStep::gradient_sum(const SpectralGrid& grid, const Spectrum& field,
                                double kappa) const {
  FieldAccess::check<DeviceExec>(field);
  const ConstComplexView<DeviceExec> spectrum = FieldAccess::view<DeviceExec>(field, true);
  const ConstRealView<DeviceExec> squared = FieldAccess::view<DeviceExec>(k2, true);
  const auto nx = static_cast<std::size_t>(field.extent(0));
  const auto global_nx = grid.Nx;
  const auto ox = grid.ox0;
  const bool half = hermitian;
  const DeviceExec exec;
  double total = 0.0;
  Kokkos::parallel_reduce("alouette_device_gradient_energy", Range(exec, 0, field.size()),
                          KOKKOS_LAMBDA(std::size_t i, double& sum) {
    const int gx = ox + static_cast<int>(i % nx);
    const double weight = half && gx != 0 && !(global_nx % 2 == 0 && gx == global_nx / 2)
        ? 2.0 : 1.0;
    const auto h = spectrum(i);
    sum += weight * 0.5 * kappa * squared(i) * (h.real() * h.real() + h.imag() * h.imag());
  }, total);
  return total;
}

}  // namespace alouette::detail
#endif
