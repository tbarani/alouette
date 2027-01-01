// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceStep.cxx
 * \brief Portable Kokkos Host/Device spectral operations and local scalar reductions.
 * \author Tommaso Barani
 */
#include "time/DeviceStep.h"

#include "time/StabilizedMath.h"
#include "core/ExecSpace.h"
#include "core/FieldAccess.h"
#include "core/FieldOps.h"
#include "alouette/core/SpectralGrid.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace alouette::detail {
namespace {

constexpr int kAbmMaxEntries = 5;

template <class Exec>
void zeroSpectrumImpl(const Exec& exec, ComplexSpan<Exec> dst, std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for("alouette_step_zero_spectrum", RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
    dst.store(i, Kokkos::complex<double>(0.0, 0.0));
  });
}

template <class Exec>
void copyFilteredImpl(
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
void multiplyImpl(const Exec& exec, ComplexSpan<Exec> dst,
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
void accumulateFilteredScaledImpl(
    const Exec& exec, ConstComplexSpan<Exec> src, ComplexSpan<Exec> dst,
    typename Kokkos::View<unsigned char*, typename Exec::memory_space>::const_type mask,
    ConstRealView<Exec> squared, bool filter, double const_factor,
    double k2_factor, bool overwrite, std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for(
      "alouette_step_accumulate_filtered_scaled",
      RangePolicy<Exec>(exec, 0, count), KOKKOS_LAMBDA(std::size_t i) {
        const double m = (filter && !mask(i))
                             ? 0.0
                             : (const_factor + k2_factor * squared(i));
        const auto sv = src.load(i);
        const Kokkos::complex<double> scaled(sv.real() * m, sv.imag() * m);
        if (overwrite) {
          dst.store(i, scaled);
        } else {
          const auto dv = dst.load(i);
          dst.store(i, Kokkos::complex<double>(dv.real() + scaled.real(),
                                               dv.imag() + scaled.imag()));
        }
      });
}

template <class Exec>
void laplacianSymbolImpl(const Exec& exec, ConstComplexSpan<Exec> in,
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
void derivativeSymbolImpl(const Exec& exec, ConstComplexSpan<Exec> in,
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
void addImpl(const Exec& exec, ComplexSpan<Exec> dst,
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
void abmCombineImpl(const Exec& exec, ComplexSpan<Exec> u,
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
void updateImpl(const Exec& exec, ComplexSpan<Exec> u,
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
void imexArs222Stage1Impl(const Exec& exec, ComplexSpan<Exec> stage1,
                          ConstComplexSpan<Exec> u0, ConstComplexSpan<Exec> n0,
                          ConstComplexSpan<Exec> lin, double gh, double inv1,
                          double s, std::size_t count) {
  if (count == 0) return;
  Kokkos::parallel_for(
      "alouette_step_imex_ars222_stage1", RangePolicy<Exec>(exec, 0, count),
      KOKKOS_LAMBDA(std::size_t i) {
        const auto u0v = u0.load(i);
        const auto n0v = n0.load(i);
        const auto lv = lin.load(i);
        const double den = 1.0 + gh * (s - lv.real());
        stage1.store(
            i, Kokkos::complex<double>((inv1 * u0v.real() + gh * n0v.real()) / den,
                                       (inv1 * u0v.imag() + gh * n0v.imag()) / den));
      });
}

struct ImexReduceAcc {
  double err_sq{0.0};
  double new_sq{0.0};
  double old_sq{0.0};
  int invalid{0};

  KOKKOS_INLINE_FUNCTION void operator+=(const ImexReduceAcc& other) {
    err_sq += other.err_sq;
    new_sq += other.new_sq;
    old_sq += other.old_sq;
    if (other.invalid > invalid) invalid = other.invalid;
  }
};

template <class Exec>
ImexErrorReduction imexArs222Stage2Impl(
    const Exec& exec, ComplexSpan<Exec> u1_io, ConstComplexSpan<Exec> u0,
    ConstComplexSpan<Exec> n0, ConstComplexSpan<Exec> n1,
    ConstComplexSpan<Exec> lin, double h, double s, double gh, double c_u0,
    double c_n0, double c_n1, double one_m_g_h, double h_s, double ssi_inv1,
    std::size_t count, std::size_t nx, int global_nx, int ox, bool half) {
  if (count == 0 || nx == 0) return {};
  ImexReduceAcc acc{};
  Kokkos::parallel_reduce(
      "alouette_step_imex_ars222_stage2", RangePolicy<Exec>(exec, 0, count),
      KOKKOS_LAMBDA(std::size_t i, ImexReduceAcc& sum) {
        const auto u0v = u0.load(i);
        const auto u1v = u1_io.load(i);
        const auto n0v = n0.load(i);
        const auto n1v = n1.load(i);
        const auto lv = lin.load(i);
        const double l_re = lv.real();
        const double den = 1.0 + gh * (s - l_re);
        const double c_u1 = one_m_g_h * l_re + h_s;
        const double unew_re =
            (c_u0 * u0v.real() + c_u1 * u1v.real() + c_n0 * n0v.real() +
             c_n1 * n1v.real()) /
            den;
        const double unew_im =
            (c_u0 * u0v.imag() + c_u1 * u1v.imag() + c_n0 * n0v.imag() +
             c_n1 * n1v.imag()) /
            den;
        u1_io.store(i, Kokkos::complex<double>(unew_re, unew_im));

        const double den1 = 1.0 + h * (s - l_re);
        const double ulow_re = (ssi_inv1 * u0v.real() + h * n0v.real()) / den1;
        const double ulow_im = (ssi_inv1 * u0v.imag() + h * n0v.imag()) / den1;

        if (!Kokkos::isfinite(unew_re) || !Kokkos::isfinite(unew_im) ||
            !Kokkos::isfinite(ulow_re) || !Kokkos::isfinite(ulow_im)) {
          sum.invalid = 1;
          return;
        }
        const int gx = ox + static_cast<int>(i % nx);
        const double w =
            half && gx != 0 && !(global_nx % 2 == 0 && gx == global_nx / 2)
                ? 2.0
                : 1.0;
        const double dr = unew_re - ulow_re;
        const double di = unew_im - ulow_im;
        sum.err_sq += w * (dr * dr + di * di);
        sum.new_sq += w * (unew_re * unew_re + unew_im * unew_im);
        sum.old_sq += w * (u0v.real() * u0v.real() + u0v.imag() * u0v.imag());
      },
      acc);
  return {acc.err_sq, acc.new_sq, acc.old_sq, !(acc.invalid > 0)};
}

template <class Exec>
ImexErrorReduction imexBdf2StepImpl(
    const Exec& exec, ComplexSpan<Exec> u_io, ComplexSpan<Exec> u_prev_io,
    ConstComplexSpan<Exec> n_now, ComplexSpan<Exec> n_prev_io,
    ConstComplexSpan<Exec> lin, double h, double s, double alpha0, double c_u0,
    double c_u1, double c_n0, double c_n1, double ssi_inv1, std::size_t count,
    std::size_t nx, int global_nx, int ox, bool half) {
  if (count == 0 || nx == 0) return {};
  ImexReduceAcc acc{};
  Kokkos::parallel_reduce(
      "alouette_step_imex_bdf2", RangePolicy<Exec>(exec, 0, count),
      KOKKOS_LAMBDA(std::size_t i, ImexReduceAcc& sum) {
        const auto un = u_io.load(i);
        const auto up = u_prev_io.load(i);
        const auto nn = n_now.load(i);
        const auto np = n_prev_io.load(i);
        const auto lv = lin.load(i);
        const double l_re = lv.real();
        const double den = alpha0 + h * (s - l_re);
        const double unew_re =
            (c_u0 * un.real() + c_u1 * up.real() + c_n0 * nn.real() +
             c_n1 * np.real()) /
            den;
        const double unew_im =
            (c_u0 * un.imag() + c_u1 * up.imag() + c_n0 * nn.imag() +
             c_n1 * np.imag()) /
            den;
        const double den1 = 1.0 + h * (s - l_re);
        const double ulow_re = (ssi_inv1 * un.real() + h * nn.real()) / den1;
        const double ulow_im = (ssi_inv1 * un.imag() + h * nn.imag()) / den1;

        u_io.store(i, Kokkos::complex<double>(unew_re, unew_im));
        u_prev_io.store(i, un);
        n_prev_io.store(i, nn);

        if (!Kokkos::isfinite(unew_re) || !Kokkos::isfinite(unew_im) ||
            !Kokkos::isfinite(ulow_re) || !Kokkos::isfinite(ulow_im)) {
          sum.invalid = 1;
          return;
        }
        const int gx = ox + static_cast<int>(i % nx);
        const double w =
            half && gx != 0 && !(global_nx % 2 == 0 && gx == global_nx / 2)
                ? 2.0
                : 1.0;
        const double dr = unew_re - ulow_re;
        const double di = unew_im - ulow_im;
        sum.err_sq += w * (dr * dr + di * di);
        sum.new_sq += w * (unew_re * unew_re + unew_im * unew_im);
        sum.old_sq += w * (un.real() * un.real() + un.imag() * un.imag());
      },
      acc);
  return {acc.err_sq, acc.new_sq, acc.old_sq, !(acc.invalid > 0)};
}

template <class Exec>
std::pair<double, bool> sumFiniteImpl(const Exec& exec, ConstRealView<Exec> view,
                                        std::size_t count) {
  if (count == 0) return {0.0, true};
  // Large Host volumes accumulate millions of nearly equal bulk densities.
  // Round once per rank where extended precision is available.
  using accumulator = std::conditional_t<is_device_exec_v<Exec>, double, long double>;
  accumulator total = 0.0;
  int bad = 0;
  Kokkos::parallel_reduce("alouette_step_real_diagnostics", RangePolicy<Exec>(exec, 0, count),
                          KOKKOS_LAMBDA(std::size_t i, accumulator& sum, int& invalid) {
    const auto value = view(i);
    if (Kokkos::isfinite(value)) {
      sum += value;
    } else {
      invalid = 1;
    }
  }, Kokkos::Sum<accumulator>(total), Kokkos::Max<int>(bad));
  return {static_cast<double>(total), !(bad > 0)};
}

template <class Exec>
double gradientSumImpl(const Exec& exec, ConstComplexSpan<Exec> spectrum,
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

struct TailReduceAcc {
  double total_sq{0.0};
  double ac_sq{0.0};
  double tail_sq{0.0};
  double cubic_tail_sq{0.0};
  double nyquist_sq{0.0};
  double max_tail_mag{0.0};
  int invalid{0};

  KOKKOS_INLINE_FUNCTION void operator+=(const TailReduceAcc& other) {
    total_sq += other.total_sq;
    ac_sq += other.ac_sq;
    tail_sq += other.tail_sq;
    cubic_tail_sq += other.cubic_tail_sq;
    nyquist_sq += other.nyquist_sq;
    if (other.max_tail_mag > max_tail_mag) max_tail_mag = other.max_tail_mag;
    if (other.invalid > invalid) invalid = other.invalid;
  }
};

template <class Exec>
SpectralTailReduction spectralTailReduceImpl(
    const Exec& exec, ConstComplexSpan<Exec> spectrum, std::size_t count,
    std::size_t snx, std::size_t sny, int global_nx, int global_ny,
    int global_nz, int ox, int oy, int oz, bool half) {
  if (count == 0 || snx == 0 || sny == 0) return {};
  TailReduceAcc acc{};
  Kokkos::parallel_reduce(
      "alouette_step_spectral_tail_reduce", RangePolicy<Exec>(exec, 0, count),
      KOKKOS_LAMBDA(std::size_t idx, TailReduceAcc& sum) {
        const auto v = spectrum.load(idx);
        const double vr = v.real();
        const double vi = v.imag();
        if (!Kokkos::isfinite(vr) || !Kokkos::isfinite(vi)) {
          sum.invalid = 1;
          return;
        }
        const std::size_t i = idx % snx;
        const std::size_t jk = idx / snx;
        const std::size_t j = jk % sny;
        const std::size_t k = jk / sny;
        const int gi = ox + static_cast<int>(i);
        const int gj = oy + static_cast<int>(j);
        const int gk = oz + static_cast<int>(k);
        const double w =
            half && gi != 0 && !(global_nx % 2 == 0 && gi == global_nx / 2)
                ? 2.0
                : 1.0;
        const double mag_sq = vr * vr + vi * vi;
        const double e = w * mag_sq;
        sum.total_sq += e;
        if (!(gi == 0 && gj == 0 && gk == 0)) {
          sum.ac_sq += e;
        }
        const bool in_tail = filteredMode(gi, global_nx) ||
                             filteredMode(gj, global_ny) ||
                             filteredMode(gk, global_nz);
        if (in_tail) {
          sum.tail_sq += e;
          const double mag = Kokkos::sqrt(mag_sq);
          if (mag > sum.max_tail_mag) sum.max_tail_mag = mag;
        }
        const bool in_cubic_tail = halfBandFilteredMode(gi, global_nx) ||
                                   halfBandFilteredMode(gj, global_ny) ||
                                   halfBandFilteredMode(gk, global_nz);
        if (in_cubic_tail) {
          sum.cubic_tail_sq += e;
        }
        const bool in_nyq = nyquistMode(gi, global_nx) ||
                            nyquistMode(gj, global_ny) ||
                            nyquistMode(gk, global_nz);
        if (in_nyq) {
          sum.nyquist_sq += e;
        }
      },
      acc);
  return {acc.total_sq, acc.ac_sq, acc.tail_sq, acc.cubic_tail_sq,
          acc.nyquist_sq, acc.max_tail_mag, !(acc.invalid > 0)};
}

KOKKOS_INLINE_FUNCTION int mapBaseToPadIndex(int g, int base_n, int pad_n) noexcept {
  if (base_n <= 1) return g == 0 ? 0 : -1;
  const int kmax = (base_n - 1) / 2;
  if (g >= 0 && g <= kmax) return g;
  if (g >= base_n - kmax && g < base_n) return pad_n + (g - base_n);
  return -1;
}

template <class Exec>
void prolongSerialImpl(const Exec& exec, ConstComplexSpan<Exec> src,
                       ComplexSpan<Exec> dst, std::size_t base_count,
                       int base_snx, int base_sny, int pad_snx, int pad_sny,
                       int base_nx, int base_ny, int base_nz, int pad_nx,
                       int pad_ny, int pad_nz, double scale) {
  if (base_count == 0 || base_snx == 0 || base_sny == 0) return;
  Kokkos::parallel_for(
      "alouette_step_prolong_serial", RangePolicy<Exec>(exec, 0, base_count),
      KOKKOS_LAMBDA(std::size_t idx) {
        const int i = static_cast<int>(idx % static_cast<std::size_t>(base_snx));
        const std::size_t jk = idx / static_cast<std::size_t>(base_snx);
        const int j = static_cast<int>(jk % static_cast<std::size_t>(base_sny));
        const int k = static_cast<int>(jk / static_cast<std::size_t>(base_sny));
        const int pi = mapBaseToPadIndex(i, base_nx, pad_nx);
        const int pj = mapBaseToPadIndex(j, base_ny, pad_ny);
        const int pk = mapBaseToPadIndex(k, base_nz, pad_nz);
        if (pi < 0 || pj < 0 || pk < 0) return;
        const std::size_t pidx =
            (static_cast<std::size_t>(pk) * static_cast<std::size_t>(pad_sny) +
             static_cast<std::size_t>(pj)) *
                static_cast<std::size_t>(pad_snx) +
            static_cast<std::size_t>(pi);
        const auto v = src.load(idx);
        dst.store(pidx, Kokkos::complex<double>(v.real() * scale, v.imag() * scale));
      });
}

template <class Exec>
void restrictSerialImpl(const Exec& exec, ConstComplexSpan<Exec> src,
                        ComplexSpan<Exec> dst, std::size_t base_count,
                        int base_snx, int base_sny, int pad_snx, int pad_sny,
                        int base_nx, int base_ny, int base_nz, int pad_nx,
                        int pad_ny, int pad_nz, double scale) {
  if (base_count == 0 || base_snx == 0 || base_sny == 0) return;
  Kokkos::parallel_for(
      "alouette_step_restrict_serial", RangePolicy<Exec>(exec, 0, base_count),
      KOKKOS_LAMBDA(std::size_t idx) {
        const int i = static_cast<int>(idx % static_cast<std::size_t>(base_snx));
        const std::size_t jk = idx / static_cast<std::size_t>(base_snx);
        const int j = static_cast<int>(jk % static_cast<std::size_t>(base_sny));
        const int k = static_cast<int>(jk / static_cast<std::size_t>(base_sny));
        const int pi = mapBaseToPadIndex(i, base_nx, pad_nx);
        const int pj = mapBaseToPadIndex(j, base_ny, pad_ny);
        const int pk = mapBaseToPadIndex(k, base_nz, pad_nz);
        if (pi < 0 || pj < 0 || pk < 0) {
          dst.store(idx, Kokkos::complex<double>(0.0, 0.0));
          return;
        }
        const std::size_t pidx =
            (static_cast<std::size_t>(pk) * static_cast<std::size_t>(pad_sny) +
             static_cast<std::size_t>(pj)) *
                static_cast<std::size_t>(pad_snx) +
            static_cast<std::size_t>(pi);
        const auto v = src.load(pidx);
        dst.store(idx, Kokkos::complex<double>(v.real() * scale, v.imag() * scale));
      });
}

template <class Exec>
std::unique_ptr<StepOpsBase> makeStepOpsImpl(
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
  const auto [nx, ny, nz] = fft.spectralShape();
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
          host_kx.data()[flat] = grid.kx[static_cast<std::size_t>(grid.globalI(i))];
          host_ky.data()[flat] = grid.ky[static_cast<std::size_t>(grid.globalJ(j))];
          host_kz.data()[flat] = grid.kz[static_cast<std::size_t>(grid.globalK(k))];
          mask(flat) = !(filteredMode(grid.globalI(i), grid.Nx) ||
                         filteredMode(grid.globalJ(j), grid.Ny) ||
                         filteredMode(grid.globalK(k), grid.Nz));
        }
      }
    }
    k2.copyFrom(host_k2);
    kx.copyFrom(host_kx);
    ky.copyFrom(host_ky);
    kz.copyFrom(host_kz);
    Kokkos::deep_copy(mask_, mask);
  } else {
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const auto flat = (static_cast<std::size_t>(k) * ny + j) * nx + i;
          k2.hostData()[flat] = grid.ksq(i, j, k);
          kx.hostData()[flat] = grid.kx[static_cast<std::size_t>(grid.globalI(i))];
          ky.hostData()[flat] = grid.ky[static_cast<std::size_t>(grid.globalJ(j))];
          kz.hostData()[flat] = grid.kz[static_cast<std::size_t>(grid.globalK(k))];
          mask(flat) = !(filteredMode(grid.globalI(i), grid.Nx) ||
                         filteredMode(grid.globalJ(j), grid.Ny) ||
                         filteredMode(grid.globalK(k), grid.Nz));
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
std::size_t StepOps<Exec>::metadataBytes() const {
  return (k2.size() + kx.size() + ky.size() + kz.size()) * sizeof(double) +
         mask_.size() * sizeof(typename Mask::value_type);
}

template <class Exec>
void StepOps<Exec>::zeroSpectrum(Spectrum& field) const {
  FieldAccess::check<Exec>(field);
  const ComplexSpan<Exec> dst = FieldAccess::complexSpan<Exec>(field, false);
  zeroSpectrumImpl<Exec>(Exec{}, dst, field.size());
  FieldAccess::markWritten<Exec>(field);
}

template <class Exec>
void StepOps<Exec>::checkRestartField(const Real& field) const {
  FieldAccess::check<Exec>(field);
}

template <class Exec>
void StepOps<Exec>::copyFiltered(const Spectrum& in, Spectrum& out, bool filter) const {
  if (!filter) {
    copySpectrum(in, out);
    return;
  }
  FieldAccess::check<Exec>(in);
  FieldAccess::check<Exec>(out);
  if (in.shape3() != k2.shape3() || out.shape3() != k2.shape3()) {
    throw std::invalid_argument("StepOps filter: unexpected spectrum shape");
  }
  const ConstComplexSpan<Exec> src = FieldAccess::constComplexSpan<Exec>(in, true);
  const ComplexSpan<Exec> dst = FieldAccess::complexSpan<Exec>(out, false);
  const typename Mask::const_type mask = mask_;
  copyFilteredImpl<Exec>(Exec{}, src, mask, dst, in.size());
  FieldAccess::markWritten<Exec>(out);
}

template <class Exec>
void StepOps<Exec>::multiply(Spectrum& target, const Spectrum& p) const {
  FieldAccess::check<Exec>(target);
  FieldAccess::check<Exec>(p);
  const ComplexSpan<Exec> dst = FieldAccess::complexSpan<Exec>(target, true);
  const ConstComplexSpan<Exec> src = FieldAccess::constComplexSpan<Exec>(p, true);
  multiplyImpl<Exec>(Exec{}, dst, src, target.size());
  FieldAccess::markWritten<Exec>(target);
}

template <class Exec>
void StepOps<Exec>::accumulateFilteredScaled(const Spectrum& src, Spectrum& dst,
                                             bool filter, double const_factor,
                                             double k2_factor,
                                             bool overwrite) const {
  FieldAccess::check<Exec>(src);
  FieldAccess::check<Exec>(dst);
  if (src.shape3() != k2.shape3() || dst.shape3() != k2.shape3()) {
    throw std::invalid_argument(
        "StepOps accumulateFilteredScaled: unexpected spectrum shape");
  }
  const ConstComplexSpan<Exec> in = FieldAccess::constComplexSpan<Exec>(src, true);
  const ComplexSpan<Exec> out = FieldAccess::complexSpan<Exec>(dst, !overwrite);
  const typename Mask::const_type mask = mask_;
  const ConstRealView<Exec> squared = FieldAccess::view<Exec>(k2, true);
  accumulateFilteredScaledImpl<Exec>(Exec{}, in, out, mask, squared, filter,
                                     const_factor, k2_factor, overwrite,
                                     src.size());
  FieldAccess::markWritten<Exec>(dst);
}

template <class Exec>
void StepOps<Exec>::laplacianSymbol(const Spectrum& src, Spectrum& dst) const {
  FieldAccess::check<Exec>(src);
  FieldAccess::check<Exec>(dst);
  if (src.shape3() != k2.shape3() || dst.shape3() != k2.shape3()) {
    throw std::invalid_argument("StepOps Laplacian symbol: unexpected spectrum shape");
  }
  const ConstComplexSpan<Exec> in = FieldAccess::constComplexSpan<Exec>(src, true);
  const ComplexSpan<Exec> out = FieldAccess::complexSpan<Exec>(dst, false);
  const ConstRealView<Exec> squared = FieldAccess::view<Exec>(k2, true);
  laplacianSymbolImpl<Exec>(Exec{}, in, out, squared, src.size());
  FieldAccess::markWritten<Exec>(dst);
}

template <class Exec>
void StepOps<Exec>::derivativeSymbol(int axis, const Spectrum& src, Spectrum& dst) const {
  if (axis < 0 || axis > 2) throw std::out_of_range("StepOps derivative axis");
  FieldAccess::check<Exec>(src);
  FieldAccess::check<Exec>(dst);
  if (src.shape3() != k2.shape3() || dst.shape3() != k2.shape3()) {
    throw std::invalid_argument("StepOps derivative symbol: unexpected spectrum shape");
  }
  const ConstComplexSpan<Exec> in = FieldAccess::constComplexSpan<Exec>(src, true);
  const ComplexSpan<Exec> out = FieldAccess::complexSpan<Exec>(dst, false);
  const ConstRealView<Exec> ktab = axis == 0 ? FieldAccess::view<Exec>(kx, true)
                                 : axis == 1 ? FieldAccess::view<Exec>(ky, true)
                                             : FieldAccess::view<Exec>(kz, true);
  derivativeSymbolImpl<Exec>(Exec{}, in, out, ktab, src.size());
  FieldAccess::markWritten<Exec>(dst);
}

template <class Exec>
void StepOps<Exec>::multiplyIkInplace(int axis, Spectrum& buf) const {
  derivativeSymbol(axis, buf, buf);
}

template <class Exec>
void StepOps<Exec>::add(Spectrum& target, const Spectrum& source) const {
  FieldAccess::check<Exec>(target);
  FieldAccess::check<Exec>(source);
  const ComplexSpan<Exec> dst = FieldAccess::complexSpan<Exec>(target, true);
  const ConstComplexSpan<Exec> src = FieldAccess::constComplexSpan<Exec>(source, true);
  addImpl<Exec>(Exec{}, dst, src, target.size());
  FieldAccess::markWritten<Exec>(target);
}

template <class Exec>
void StepOps<Exec>::copySpectrum(const Spectrum& source, Spectrum& destination) const {
  FieldAccess::check<Exec>(source);
  FieldAccess::check<Exec>(destination);
  if (source.shape3() != destination.shape3()) {
    throw std::invalid_argument("StepOps::copySpectrum: shape mismatch");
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
    std::copy_n(source.data(), source.size(), destination.hostData());
  }
  FieldAccess::markWritten<Exec>(destination);
}

template <class Exec>
void StepOps<Exec>::abmCombine(Spectrum& state, const Spectrum& previous,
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
    hv[i - 1] = FieldAccess::constComplexSpan<Exec>(history[i - 1], true);
  }
  const ConstComplexSpan<Exec> prev = FieldAccess::constComplexSpan<Exec>(previous, true);
  const ConstComplexSpan<Exec> now = FieldAccess::constComplexSpan<Exec>(current, true);
  const ConstComplexSpan<Exec> lin = FieldAccess::constComplexSpan<Exec>(linear, true);
  const ComplexSpan<Exec> u = FieldAccess::complexSpan<Exec>(state, false);
  abmCombineImpl<Exec>(Exec{}, u, prev, now, lin, hv, w, entries, h, state.size());
  FieldAccess::markWritten<Exec>(state);
}

template <class Exec>
void StepOps<Exec>::update(Spectrum& state, const Spectrum& density,
                           const Spectrum& linear, double h, double s) const {
  FieldAccess::check<Exec>(state);
  FieldAccess::check<Exec>(density);
  FieldAccess::check<Exec>(linear);
  const ComplexSpan<Exec> u = FieldAccess::complexSpan<Exec>(state, true);
  const ConstComplexSpan<Exec> n = FieldAccess::constComplexSpan<Exec>(density, true);
  const ConstComplexSpan<Exec> l = FieldAccess::constComplexSpan<Exec>(linear, true);
  const StabilizedMath formula{h, s, 1.0 + s * h};
  updateImpl<Exec>(Exec{}, u, n, l, formula, state.size());
  FieldAccess::markWritten<Exec>(state);
}

template <class Exec>
void StepOps<Exec>::imexArs222Stage1(Spectrum& stage1, const Spectrum& u0,
                                     const Spectrum& n0, const Spectrum& linear,
                                     double h, double s) const {
  FieldAccess::check<Exec>(stage1);
  FieldAccess::check<Exec>(u0);
  FieldAccess::check<Exec>(n0);
  FieldAccess::check<Exec>(linear);
  if (stage1.shape3() != u0.shape3() || stage1.shape3() != n0.shape3() ||
      stage1.shape3() != linear.shape3()) {
    throw std::invalid_argument("StepOps::imexArs222Stage1: shape mismatch");
  }
  const double gamma = 1.0 - 1.0 / std::sqrt(2.0);
  const double gh = gamma * h;
  const double inv1 = 1.0 + gh * s;
  const ComplexSpan<Exec> out = FieldAccess::complexSpan<Exec>(stage1, false);
  const ConstComplexSpan<Exec> u0s = FieldAccess::constComplexSpan<Exec>(u0, true);
  const ConstComplexSpan<Exec> n0s = FieldAccess::constComplexSpan<Exec>(n0, true);
  const ConstComplexSpan<Exec> ls = FieldAccess::constComplexSpan<Exec>(linear, true);
  imexArs222Stage1Impl<Exec>(Exec{}, out, u0s, n0s, ls, gh, inv1, s, stage1.size());
  FieldAccess::markWritten<Exec>(stage1);
}

template <class Exec>
ImexErrorReduction StepOps<Exec>::imexArs222Stage2(
    const SpectralGrid& grid, Spectrum& u1_io, const Spectrum& u0,
    const Spectrum& n0, const Spectrum& n1, const Spectrum& linear,
    double h, double s) const {
  FieldAccess::check<Exec>(u1_io);
  FieldAccess::check<Exec>(u0);
  FieldAccess::check<Exec>(n0);
  FieldAccess::check<Exec>(n1);
  FieldAccess::check<Exec>(linear);
  if (u1_io.shape3() != u0.shape3() || u1_io.shape3() != n0.shape3() ||
      u1_io.shape3() != n1.shape3() || u1_io.shape3() != linear.shape3()) {
    throw std::invalid_argument("StepOps::imexArs222Stage2: shape mismatch");
  }
  const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
  const double gamma = 1.0 - inv_sqrt2;
  const double delta = -inv_sqrt2;
  const double gh = gamma * h;
  const double c_u0 = 1.0 + delta * h * s;
  const double c_n0 = delta * h;
  const double c_n1 = (1.0 - delta) * h;
  const double one_m_g_h = (1.0 - gamma) * h;
  const double h_s = h * s;
  const double ssi_inv1 = 1.0 + h * s;
  const ComplexSpan<Exec> u1s = FieldAccess::complexSpan<Exec>(u1_io, true);
  const ConstComplexSpan<Exec> u0s = FieldAccess::constComplexSpan<Exec>(u0, true);
  const ConstComplexSpan<Exec> n0s = FieldAccess::constComplexSpan<Exec>(n0, true);
  const ConstComplexSpan<Exec> n1s = FieldAccess::constComplexSpan<Exec>(n1, true);
  const ConstComplexSpan<Exec> ls = FieldAccess::constComplexSpan<Exec>(linear, true);
  const ImexErrorReduction res = imexArs222Stage2Impl<Exec>(
      Exec{}, u1s, u0s, n0s, n1s, ls, h, s, gh, c_u0, c_n0, c_n1, one_m_g_h,
      h_s, ssi_inv1, u1_io.size(), static_cast<std::size_t>(u1_io.extent(0)),
      grid.Nx, grid.ox0, hermitian);
  FieldAccess::markWritten<Exec>(u1_io);
  return res;
}

template <class Exec>
ImexErrorReduction StepOps<Exec>::imexBdf2Step(
    const SpectralGrid& grid, Spectrum& u_io, Spectrum& u_prev_io,
    const Spectrum& n_now, Spectrum& n_prev_io, const Spectrum& linear,
    double h, double omega, double s) const {
  FieldAccess::check<Exec>(u_io);
  FieldAccess::check<Exec>(u_prev_io);
  FieldAccess::check<Exec>(n_now);
  FieldAccess::check<Exec>(n_prev_io);
  FieldAccess::check<Exec>(linear);
  if (u_io.shape3() != u_prev_io.shape3() || u_io.shape3() != n_now.shape3() ||
      u_io.shape3() != n_prev_io.shape3() || u_io.shape3() != linear.shape3()) {
    throw std::invalid_argument("StepOps::imexBdf2Step: shape mismatch");
  }
  const double op1 = 1.0 + omega;
  const double alpha0 = (1.0 + 2.0 * omega) / op1;
  const double c_u0 = op1 * (1.0 + h * s);
  const double c_u1 = -omega * (omega / op1 + h * s);
  const double c_n0 = h * op1;
  const double c_n1 = -h * omega;
  const double ssi_inv1 = 1.0 + h * s;
  const ComplexSpan<Exec> us = FieldAccess::complexSpan<Exec>(u_io, true);
  const ComplexSpan<Exec> ups = FieldAccess::complexSpan<Exec>(u_prev_io, true);
  const ConstComplexSpan<Exec> nns = FieldAccess::constComplexSpan<Exec>(n_now, true);
  const ComplexSpan<Exec> nps = FieldAccess::complexSpan<Exec>(n_prev_io, true);
  const ConstComplexSpan<Exec> ls = FieldAccess::constComplexSpan<Exec>(linear, true);
  const ImexErrorReduction res = imexBdf2StepImpl<Exec>(
      Exec{}, us, ups, nns, nps, ls, h, s, alpha0, c_u0, c_u1, c_n0, c_n1,
      ssi_inv1, u_io.size(), static_cast<std::size_t>(u_io.extent(0)), grid.Nx,
      grid.ox0, hermitian);
  FieldAccess::markWritten<Exec>(u_io);
  FieldAccess::markWritten<Exec>(u_prev_io);
  FieldAccess::markWritten<Exec>(n_prev_io);
  return res;
}

template <class Exec>
std::pair<double, bool> StepOps<Exec>::sumFinite(const Real& field) const {
  FieldAccess::check<Exec>(field);
  if (field.size() == 0) return {0.0, true};
  const ConstRealView<Exec> view = FieldAccess::view<Exec>(field, true);
  return sumFiniteImpl<Exec>(Exec{}, view, field.size());
}

template <class Exec>
double StepOps<Exec>::gradientSum(const SpectralGrid& grid, const Spectrum& field,
                                   double kappa) const {
  FieldAccess::check<Exec>(field);
  if (field.size() == 0) return 0.0;
  const ConstComplexSpan<Exec> spectrum = FieldAccess::constComplexSpan<Exec>(field, true);
  const ConstRealView<Exec> squared = FieldAccess::view<Exec>(k2, true);
  return gradientSumImpl<Exec>(Exec{}, spectrum, squared, field.size(),
                                 static_cast<std::size_t>(field.extent(0)),
                                 grid.Nx, grid.ox0, hermitian, kappa);
}

template <class Exec>
void StepOps<Exec>::setFilterMask(const SpectralGrid& grid,
                                  SpectralFilter filter) {
  const auto [nx, ny, nz] = fft.spectralShape();
  auto mask = Kokkos::create_mirror_view(mask_);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const auto flat = (static_cast<std::size_t>(k) * ny + j) * nx + i;
        bool rejected = false;
        if (filter == SpectralFilter::TwoThirds) {
          rejected = filteredMode(grid.globalI(i), grid.Nx) ||
                     filteredMode(grid.globalJ(j), grid.Ny) ||
                     filteredMode(grid.globalK(k), grid.Nz);
        } else if (filter == SpectralFilter::HalfBand) {
          rejected = halfBandFilteredMode(grid.globalI(i), grid.Nx) ||
                     halfBandFilteredMode(grid.globalJ(j), grid.Ny) ||
                     halfBandFilteredMode(grid.globalK(k), grid.Nz);
        } else if (filter != SpectralFilter::None) {
          throw std::invalid_argument("StepOps::setFilterMask: unknown filter");
        }
        mask(flat) = rejected ? 0 : 1;
      }
    }
  }
  if constexpr (is_device_exec_v<Exec>) {
    Kokkos::deep_copy(mask_, mask);
  }
}

template <class Exec>
SpectralTailReduction StepOps<Exec>::spectralTailReduce(
    const SpectralGrid& grid, const Spectrum& field) const {
  FieldAccess::check<Exec>(field);
  if (field.shape3() != k2.shape3()) {
    throw std::invalid_argument(
        "StepOps::spectralTailReduce: unexpected spectrum shape");
  }
  if (field.size() == 0) return {};
  const ConstComplexSpan<Exec> spectrum =
      FieldAccess::constComplexSpan<Exec>(field, true);
  return spectralTailReduceImpl<Exec>(
      Exec{}, spectrum, field.size(), static_cast<std::size_t>(field.extent(0)),
      static_cast<std::size_t>(field.extent(1)), grid.Nx, grid.Ny, grid.Nz,
      grid.ox0, grid.oy0, grid.oz0, hermitian);
}

template <class Exec>
void StepOps<Exec>::prolongSpectrumSerial(const SpectralGrid& base_grid,
                                          const SpectralGrid& pad_grid,
                                          const Spectrum& src, Spectrum& dst,
                                          double scale) const {
  FieldAccess::check<Exec>(src);
  FieldAccess::check<Exec>(dst);
  const ComplexSpan<Exec> out = FieldAccess::complexSpan<Exec>(dst, false);
  zeroSpectrumImpl<Exec>(Exec{}, out, dst.size());
  const ConstComplexSpan<Exec> in = FieldAccess::constComplexSpan<Exec>(src, true);
  prolongSerialImpl<Exec>(
      Exec{}, in, out, src.size(), src.extent(0), src.extent(1), dst.extent(0),
      dst.extent(1), base_grid.Nx, base_grid.Ny, base_grid.Nz, pad_grid.Nx,
      pad_grid.Ny, pad_grid.Nz, scale);
  FieldAccess::markWritten<Exec>(dst);
}

template <class Exec>
void StepOps<Exec>::restrictSpectrumSerial(const SpectralGrid& base_grid,
                                           const SpectralGrid& pad_grid,
                                           const Spectrum& src, Spectrum& dst,
                                           double scale) const {
  FieldAccess::check<Exec>(src);
  FieldAccess::check<Exec>(dst);
  const ConstComplexSpan<Exec> in = FieldAccess::constComplexSpan<Exec>(src, true);
  const ComplexSpan<Exec> out = FieldAccess::complexSpan<Exec>(dst, false);
  restrictSerialImpl<Exec>(
      Exec{}, in, out, dst.size(), dst.extent(0), dst.extent(1), src.extent(0),
      src.extent(1), base_grid.Nx, base_grid.Ny, base_grid.Nz, pad_grid.Nx,
      pad_grid.Ny, pad_grid.Nz, scale);
  FieldAccess::markWritten<Exec>(dst);
}

template <class Exec>
void StepOps<Exec>::fence() const {
  Exec{}.fence();
}

template class StepOps<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
template class StepOps<DeviceExec>;
#endif

std::unique_ptr<StepOpsBase> makeStepOps(
    ExecutionKind exec, const SpectralGrid& grid,
    std::optional<DeviceThermodynamics> hooks, FftKind kind, FieldFft&& plan) {
  return dispatchExec(exec, [&](auto tag) -> std::unique_ptr<StepOpsBase> {
    using Exec = typename decltype(tag)::type;
    return makeStepOpsImpl<Exec>(grid, std::move(hooks), kind, std::move(plan));
  });
}

}  // namespace alouette::detail
