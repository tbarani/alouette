// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceStep.cxx
 * \brief Portable Kokkos Host/Device spectral operations and local scalar reductions.
 * \author Tommaso Barani
 */
#include "DeviceStep.h"

#include "StabilizedMath.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/FieldOps.h"
#include "alouette/core/SpectralGrid.h"

#include <algorithm>
#include <stdexcept>

namespace alouette::detail {
namespace {

constexpr int kAbmMaxEntries = 5;

template <class Exec>
void zero_spectrum_impl(const Exec& exec, ComplexSpan<Exec> dst, std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for("alouette_step_zero_spectrum", RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    dst.store(i, Kokkos::complex<double>(0.0, 0.0));
  });
}

template <class Exec>
void copy_filtered_impl(
    const Exec& exec, ConstComplexSpan<Exec> src,
    typename Kokkos::View<unsigned char*, typename Exec::memory_space>::const_type mask,
    ComplexSpan<Exec> dst, std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for("alouette_step_copy_filtered", RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    dst.store(i, mask(i) ? src.load(i) : Kokkos::complex<double>(0.0, 0.0));
  });
}

template <class Exec>
void multiply_impl(const Exec& exec, ComplexSpan<Exec> dst,
                   ConstComplexSpan<Exec> src, std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for("alouette_step_apply_P", RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    const double factor = src.load(i).real();
    const auto v = dst.load(i);
    dst.store(i, Kokkos::complex<double>(v.real() * factor, v.imag() * factor));
  });
}

template <class Exec>
void laplacian_symbol_impl(const Exec& exec, ConstComplexSpan<Exec> in,
                           ComplexSpan<Exec> out, ConstRealView<Exec> squared,
                           std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for("alouette_step_laplacian_symbol", RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    const double factor = -squared(i);
    const auto v = in.load(i);
    out.store(i, Kokkos::complex<double>(factor * v.real(), factor * v.imag()));
  });
}

template <class Exec>
void derivative_symbol_impl(const Exec& exec, ConstComplexSpan<Exec> in,
                            ComplexSpan<Exec> out, ConstRealView<Exec> ktab,
                            std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for("alouette_step_derivative_symbol", RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    const double k = ktab(i);
    const auto v = in.load(i);
    out.store(i, Kokkos::complex<double>(-k * v.imag(), k * v.real()));
  });
}

template <class Exec>
void add_impl(const Exec& exec, ComplexSpan<Exec> dst,
              ConstComplexSpan<Exec> src, std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for("alouette_step_add_source", RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    const auto a = dst.load(i);
    const auto b = src.load(i);
    dst.store(i, Kokkos::complex<double>(a.real() + b.real(), a.imag() + b.imag()));
  });
}

template <class Exec>
void abm_combine_impl(const Exec& exec, ComplexSpan<Exec> u,
                      ConstComplexSpan<Exec> prev, ConstComplexSpan<Exec> now,
                      ConstComplexSpan<Exec> lin,
                      Kokkos::Array<ConstComplexSpan<Exec>, kAbmMaxEntries - 1> hv,
                      Kokkos::Array<double, kAbmMaxEntries> w, int entries,
                      double h, std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for("alouette_step_abm_combine", RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    const auto p = prev.load(i);
    const auto c = now.load(i);
    const auto l = lin.load(i);
    double nr = p.real() + h * w[0] * c.real();
    double ni = p.imag() + h * w[0] * c.imag();
    for (int q = 1; q < entries; ++q) {
      const auto hq = hv[q - 1].load(i);
      nr += h * w[q] * hq.real();
      ni += h * w[q] * hq.imag();
    }
    const double den = 1.0 - h * l.real();
    u.store(i, Kokkos::complex<double>(nr / den, ni / den));
  });
}

template <class Exec>
void update_impl(const Exec& exec, ComplexSpan<Exec> u,
                 ConstComplexSpan<Exec> n, ConstComplexSpan<Exec> l,
                 StabilizedMath formula, std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for("alouette_step_stabilized_update", RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    const auto uv = u.load(i);
    const auto nv = n.load(i);
    const auto lv = l.load(i);
    const auto den = formula.denominator(lv.real());
    u.store(i, Kokkos::complex<double>(formula.numerator(uv.real(), nv.real()) / den,
                                       formula.numerator(uv.imag(), nv.imag()) / den));
  });
}

template <class Exec>
std::pair<double, bool> sum_finite_impl(const Exec& exec, ConstRealView<Exec> view,
                                        std::size_t count) {
  if (count == 0) return {0.0, true};
  double total = 0.0;
  int bad = 0;
  Kokkos::parallel_reduce("alouette_step_real_diagnostics", RangePolicy<Exec>(exec, 0, count),
                          KOKKOS_LAMBDA(std::size_t i, double& sum, int& invalid) {
    const auto value = view(i);
    if (Kokkos::isfinite(value)) {
      sum += value;
    } else {
      invalid = 1;
    }
  }, Kokkos::Sum<double>(total), Kokkos::Max<int>(bad));
  return {total, !(bad > 0)};
}

template <class Exec>
double gradient_sum_impl(const Exec& exec, ConstComplexSpan<Exec> spectrum,
                         ConstRealView<Exec> squared, std::size_t count,
                         std::size_t nx, int global_nx, int ox, bool half,
                         double kappa) {
  if (count == 0 || nx == 0) return 0.0;
  double total = 0.0;
  Kokkos::parallel_reduce("alouette_step_gradient_energy", RangePolicy<Exec>(exec, 0, count),
                          KOKKOS_LAMBDA(std::size_t i, double& sum) {
    const int gx = ox + static_cast<int>(i % nx);
    const double weight = half && gx != 0 && !(global_nx % 2 == 0 && gx == global_nx / 2)
        ? 2.0 : 1.0;
    const auto h = spectrum.load(i);
    sum += weight * 0.5 * kappa * squared(i) * (h.real() * h.real() + h.imag() * h.imag());
  }, total);
  return total;
}

template <class Exec>
std::unique_ptr<StepOpsBase> make_step_ops_impl(
    const SpectralGrid& grid, std::optional<DeviceThermodynamics> hooks,
    FftKind kind, FieldFft&& plan) {
#ifdef ALOUETTE_HAVE_GPU
  if constexpr (is_device_exec_v<Exec>) {
    return std::make_unique<DeviceStep>(grid, std::move(hooks), kind, std::move(plan));
  }
#endif
  return std::make_unique<StepOps<Exec>>(grid, std::move(hooks), kind, std::move(plan));
}

}  // namespace

void StepOpsBase::zero(Real& field) { FieldOps::fill(field, 0.0); }

template <class Exec>
StepOps<Exec>::StepOps(const SpectralGrid& grid,
                       std::optional<DeviceThermodynamics> hooks,
                       FftKind kind, FieldFft&& plan)
    : StepOpsBase(std::move(hooks), kind, std::move(plan),
                  is_device_exec_v<Exec> ? FieldResidency::Device : FieldResidency::Host),
      mask_("step_dealias_mask", k2.size()) {
  const auto [nx, ny, nz] = fft.spectral_shape();
  auto mask = Kokkos::create_mirror_view(mask_);
  if constexpr (is_device_exec_v<Exec>) {
    Real host_k2("host_k_squared", nx, ny, nz);
    Real host_kx("host_kx", nx, ny, nz);
    Real host_ky("host_ky", nx, ny, nz);
    Real host_kz("host_kz", nx, ny, nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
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
      }
    }
    k2.copy_from(host_k2);
    kx.copy_from(host_kx);
    ky.copy_from(host_ky);
    kz.copy_from(host_kz);
    Kokkos::deep_copy(mask_, mask);
  } else {
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const auto flat = (static_cast<std::size_t>(k) * ny + j) * nx + i;
          k2.host_data()[flat] = grid.ksq(i, j, k);
          kx.host_data()[flat] = grid.kx[static_cast<std::size_t>(grid.global_i(i))];
          ky.host_data()[flat] = grid.ky[static_cast<std::size_t>(grid.global_j(j))];
          kz.host_data()[flat] = grid.kz[static_cast<std::size_t>(grid.global_k(k))];
          mask(flat) = !(filtered_mode(grid.global_i(i), grid.Nx) ||
                         filtered_mode(grid.global_j(j), grid.Ny) ||
                         filtered_mode(grid.global_k(k), grid.Nz));
        }
      }
    }
  }
}

template <class Exec>
FieldResidency StepOps<Exec>::residency() const noexcept {
  return is_device_exec_v<Exec> ? FieldResidency::Device : FieldResidency::Host;
}

template <class Exec>
std::size_t StepOps<Exec>::metadata_bytes() const {
  return (k2.size() + kx.size() + ky.size() + kz.size()) * sizeof(double) +
         mask_.size() * sizeof(typename Mask::value_type);
}

template <class Exec>
void StepOps<Exec>::zero_spectrum(Spectrum& field) const {
  FieldAccess::check<Exec>(field);
  const ComplexSpan<Exec> dst = FieldAccess::complex_span<Exec>(field, false);
  zero_spectrum_impl<Exec>(Exec{}, dst, field.size());
  FieldAccess::mark_written<Exec>(field);
}

template <class Exec>
void StepOps<Exec>::check_restart_field(const Real& field) const {
  FieldAccess::check<Exec>(field);
}

template <class Exec>
void StepOps<Exec>::copy_filtered(const Spectrum& in, Spectrum& out, bool filter) const {
  if (!filter) {
    copy_spectrum(in, out);
    return;
  }
  FieldAccess::check<Exec>(in);
  FieldAccess::check<Exec>(out);
  if (in.shape3() != k2.shape3() || out.shape3() != k2.shape3()) {
    throw std::invalid_argument("StepOps filter: unexpected spectrum shape");
  }
  const ConstComplexSpan<Exec> src = FieldAccess::const_complex_span<Exec>(in, true);
  const ComplexSpan<Exec> dst = FieldAccess::complex_span<Exec>(out, false);
  const typename Mask::const_type mask = mask_;
  copy_filtered_impl<Exec>(Exec{}, src, mask, dst, in.size());
  FieldAccess::mark_written<Exec>(out);
}

template <class Exec>
void StepOps<Exec>::multiply(Spectrum& target, const Spectrum& p) const {
  FieldAccess::check<Exec>(target);
  FieldAccess::check<Exec>(p);
  const ComplexSpan<Exec> dst = FieldAccess::complex_span<Exec>(target, true);
  const ConstComplexSpan<Exec> src = FieldAccess::const_complex_span<Exec>(p, true);
  multiply_impl<Exec>(Exec{}, dst, src, target.size());
  FieldAccess::mark_written<Exec>(target);
}

template <class Exec>
void StepOps<Exec>::laplacian_symbol(const Spectrum& src, Spectrum& dst) const {
  FieldAccess::check<Exec>(src);
  FieldAccess::check<Exec>(dst);
  if (src.shape3() != k2.shape3() || dst.shape3() != k2.shape3()) {
    throw std::invalid_argument("StepOps Laplacian symbol: unexpected spectrum shape");
  }
  const ConstComplexSpan<Exec> in = FieldAccess::const_complex_span<Exec>(src, true);
  const ComplexSpan<Exec> out = FieldAccess::complex_span<Exec>(dst, false);
  const ConstRealView<Exec> squared = FieldAccess::view<Exec>(k2, true);
  laplacian_symbol_impl<Exec>(Exec{}, in, out, squared, src.size());
  FieldAccess::mark_written<Exec>(dst);
}

template <class Exec>
void StepOps<Exec>::derivative_symbol(int axis, const Spectrum& src, Spectrum& dst) const {
  if (axis < 0 || axis > 2) throw std::out_of_range("StepOps derivative axis");
  FieldAccess::check<Exec>(src);
  FieldAccess::check<Exec>(dst);
  if (src.shape3() != k2.shape3() || dst.shape3() != k2.shape3()) {
    throw std::invalid_argument("StepOps derivative symbol: unexpected spectrum shape");
  }
  const ConstComplexSpan<Exec> in = FieldAccess::const_complex_span<Exec>(src, true);
  const ComplexSpan<Exec> out = FieldAccess::complex_span<Exec>(dst, false);
  const ConstRealView<Exec> ktab = axis == 0 ? FieldAccess::view<Exec>(kx, true)
                                 : axis == 1 ? FieldAccess::view<Exec>(ky, true)
                                             : FieldAccess::view<Exec>(kz, true);
  derivative_symbol_impl<Exec>(Exec{}, in, out, ktab, src.size());
  FieldAccess::mark_written<Exec>(dst);
}

template <class Exec>
void StepOps<Exec>::multiply_ik_inplace(int axis, Spectrum& buf) const {
  derivative_symbol(axis, buf, buf);
}

template <class Exec>
void StepOps<Exec>::add(Spectrum& target, const Spectrum& source) const {
  FieldAccess::check<Exec>(target);
  FieldAccess::check<Exec>(source);
  const ComplexSpan<Exec> dst = FieldAccess::complex_span<Exec>(target, true);
  const ConstComplexSpan<Exec> src = FieldAccess::const_complex_span<Exec>(source, true);
  add_impl<Exec>(Exec{}, dst, src, target.size());
  FieldAccess::mark_written<Exec>(target);
}

template <class Exec>
void StepOps<Exec>::copy_spectrum(const Spectrum& source, Spectrum& destination) const {
  FieldAccess::check<Exec>(source);
  FieldAccess::check<Exec>(destination);
  if (source.shape3() != destination.shape3()) {
    throw std::invalid_argument("StepOps::copy_spectrum: shape mismatch");
  }
  if (&source == &destination || source.size() == 0) {
    return;
  }
  if constexpr (is_device_exec_v<Exec>) {
    const ConstComplexView<Exec> src = FieldAccess::view<Exec>(source, true);
    const ComplexView<Exec> dst = FieldAccess::view<Exec>(destination, false);
    const Exec exec;
    Kokkos::deep_copy(exec, dst, src);
  } else {
    std::copy_n(source.data(), source.size(), destination.host_data());
  }
  FieldAccess::mark_written<Exec>(destination);
}

template <class Exec>
void StepOps<Exec>::abm_combine(Spectrum& state, const Spectrum& previous,
                                const Spectrum& current, const Spectrum& linear,
                                const Spectrum* history, int entries,
                                const double* weights, double h) const {
  if (entries < 1 || entries > kAbmMaxEntries) {
    throw std::invalid_argument("StepOps ABM update: entries must be 1..5");
  }
  if ((entries > 1) && history == nullptr) {
    throw std::invalid_argument("StepOps ABM update: missing history");
  }
  FieldAccess::check<Exec>(state);
  FieldAccess::check<Exec>(previous);
  FieldAccess::check<Exec>(current);
  FieldAccess::check<Exec>(linear);
  if (state.shape3() != previous.shape3() || state.shape3() != current.shape3() ||
      state.shape3() != linear.shape3()) {
    throw std::invalid_argument("StepOps ABM update: state shapes differ");
  }
  Kokkos::Array<double, kAbmMaxEntries> w{};
  for (int i = 0; i < entries; ++i) w[i] = weights[i];
  Kokkos::Array<ConstComplexSpan<Exec>, kAbmMaxEntries - 1> hv{};
  for (int i = 1; i < entries; ++i) {
    FieldAccess::check<Exec>(history[i - 1]);
    if (history[i - 1].shape3() != state.shape3()) {
      throw std::invalid_argument("StepOps ABM update: history shape differs");
    }
    hv[i - 1] = FieldAccess::const_complex_span<Exec>(history[i - 1], true);
  }
  const ConstComplexSpan<Exec> prev = FieldAccess::const_complex_span<Exec>(previous, true);
  const ConstComplexSpan<Exec> now = FieldAccess::const_complex_span<Exec>(current, true);
  const ConstComplexSpan<Exec> lin = FieldAccess::const_complex_span<Exec>(linear, true);
  const ComplexSpan<Exec> u = FieldAccess::complex_span<Exec>(state, false);
  abm_combine_impl<Exec>(Exec{}, u, prev, now, lin, hv, w, entries, h, state.size());
  FieldAccess::mark_written<Exec>(state);
}

template <class Exec>
void StepOps<Exec>::update(Spectrum& state, const Spectrum& density,
                           const Spectrum& linear, double h, double s) const {
  FieldAccess::check<Exec>(state);
  FieldAccess::check<Exec>(density);
  FieldAccess::check<Exec>(linear);
  const ComplexSpan<Exec> u = FieldAccess::complex_span<Exec>(state, true);
  const ConstComplexSpan<Exec> n = FieldAccess::const_complex_span<Exec>(density, true);
  const ConstComplexSpan<Exec> l = FieldAccess::const_complex_span<Exec>(linear, true);
  const StabilizedMath formula{h, s, 1.0 + s * h};
  update_impl<Exec>(Exec{}, u, n, l, formula, state.size());
  FieldAccess::mark_written<Exec>(state);
}

template <class Exec>
std::pair<double, bool> StepOps<Exec>::sum_finite(const Real& field) const {
  FieldAccess::check<Exec>(field);
  if (field.size() == 0) return {0.0, true};
  const ConstRealView<Exec> view = FieldAccess::view<Exec>(field, true);
  return sum_finite_impl<Exec>(Exec{}, view, field.size());
}

template <class Exec>
double StepOps<Exec>::gradient_sum(const SpectralGrid& grid, const Spectrum& field,
                                   double kappa) const {
  FieldAccess::check<Exec>(field);
  if (field.size() == 0) return 0.0;
  const ConstComplexSpan<Exec> spectrum = FieldAccess::const_complex_span<Exec>(field, true);
  const ConstRealView<Exec> squared = FieldAccess::view<Exec>(k2, true);
  return gradient_sum_impl<Exec>(Exec{}, spectrum, squared, field.size(),
                                 static_cast<std::size_t>(field.extent(0)),
                                 grid.Nx, grid.ox0, hermitian, kappa);
}

template <class Exec>
void StepOps<Exec>::fence() const {
  Exec{}.fence();
}

template class StepOps<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
template class StepOps<DeviceExec>;
#endif

std::unique_ptr<StepOpsBase> make_step_ops(
    ExecutionKind exec, const SpectralGrid& grid,
    std::optional<DeviceThermodynamics> hooks, FftKind kind, FieldFft&& plan) {
  return dispatch_exec(exec, [&](auto tag) -> std::unique_ptr<StepOpsBase> {
    using Exec = typename decltype(tag)::type;
    return make_step_ops_impl<Exec>(grid, std::move(hooks), kind, std::move(plan));
  });
}

}  // namespace alouette::detail
