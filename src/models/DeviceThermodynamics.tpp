// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceThermodynamics.tpp
 * \brief Portable Kokkos::DefaultExecutionSpace launchers for generated pointwise models.
 * \author Tommaso Barani
 */
#pragma once

#include "DeviceThermodynamics.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "alouette/core/SpectralGrid.h"

#include <stdexcept>

namespace alouette::detail {

#ifdef ALOUETTE_HAVE_GPU
template <int Count>
void DeviceThermodynamics::validate(
    const ConstFields& u, std::span<const std::reference_wrapper<Field<double>>> out,
    const std::array<int, 3>& shape) {
  if (u.size() != Count) throw std::invalid_argument("Device thermodynamics: input count");
  for (const auto& input : u) {
    FieldAccess::check<DeviceExec>(input.get());
    if (input.get().shape3() != shape)
      throw std::invalid_argument("Device thermodynamics: input shape");
  }
  for (std::size_t a = 0; a < out.size(); ++a) {
    auto& field = out[a].get();
    FieldAccess::check<DeviceExec>(field);
    if (field.shape3() != shape)
      throw std::invalid_argument("Device thermodynamics: output shape");
    for (const auto& input : u) {
      if (&field == &input.get())
        throw std::invalid_argument("Device thermodynamics: input alias");
    }
    for (std::size_t b = 0; b < a; ++b) {
      if (&field == &out[b].get())
        throw std::invalid_argument("Device thermodynamics: output alias");
    }
  }
}

template <class Pointwise>
const DeviceThermodynamics& DeviceThermodynamics::bind() {
  using Range = RangePolicy<DeviceExec>;
  constexpr int n = Pointwise::count;
  using ReadViews = Kokkos::Array<ConstRealView<DeviceExec>, n>;
  using WriteViews = Kokkos::Array<RealView<DeviceExec>, n>;
  static const DeviceThermodynamics ops = [] {
    DeviceThermodynamics bound{
      Pointwise::nc, Pointwise::kappa, Pointwise::stabilization, {},
      [](const void*, int a, const Field<double>& k2, ComplexField& l, ComplexField& p) {
        if (a < 0 || a >= n) throw std::out_of_range("Device thermodynamics: symbol field index");
        if (&l == &p || l.shape3() != k2.shape3() || p.shape3() != k2.shape3()) {
          throw std::invalid_argument("Device thermodynamics: incompatible symbol fields");
        }
        FieldAccess::check<DeviceExec>(k2);
        FieldAccess::check<DeviceExec>(l);
        FieldAccess::check<DeviceExec>(p);
        const ConstRealView<DeviceExec> squared = FieldAccess::view<DeviceExec>(k2, true);
        const auto linear = FieldAccess::view<DeviceExec>(l, false);
        const auto nonlinear = FieldAccess::view<DeviceExec>(p, false);
        const auto m = Pointwise::mobility[a];
        const auto kappa = Pointwise::kappa[a];
        const bool conserved = a >= Pointwise::nc;
        const DeviceExec exec;
        if constexpr (requires { &Pointwise::symbols; }) {
          Kokkos::parallel_for("alouette_device_symbols", Range(exec, 0, k2.size()),
                               KOKKOS_LAMBDA(std::size_t i) {
            double l_value = 0.0, p_value = 0.0;
            Pointwise::symbols(a, squared(i), l_value, p_value);
            linear(i) = Kokkos::complex<double>(l_value, 0.0);
            nonlinear(i) = Kokkos::complex<double>(p_value, 0.0);
          });
        } else {
          Kokkos::parallel_for("alouette_device_symbols", Range(exec, 0, k2.size()),
                               KOKKOS_LAMBDA(std::size_t i) {
            const auto k = squared(i);
            const auto l0 = -m * kappa * k;
            linear(i) = Kokkos::complex<double>(conserved ? l0 * k : l0, 0.0);
            nonlinear(i) = Kokkos::complex<double>(conserved ? -m * k : 1.0, 0.0);
          });
        }
        FieldAccess::mark_written<DeviceExec>(l);
        FieldAccess::mark_written<DeviceExec>(p);
      },
      [](const void*, const ConstFields& u, const Fields& out) {
        if (out.size() != n) throw std::invalid_argument("Device thermodynamics: density count");
        const auto& first = out.front().get();
        validate<n>(u, out, first.shape3());
        ReadViews in;
        WriteViews rhs;
        for (int a = 0; a < n; ++a) {
          in[a] = FieldAccess::view<DeviceExec>(u[a].get(), true);
          rhs[a] = FieldAccess::view<DeviceExec>(out[a].get(), false);
        }
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_density", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          double values[n], result[n];
          for (int a = 0; a < n; ++a) values[a] = in[a](i);
          Pointwise::rhs(values, result);
          for (int a = 0; a < n; ++a) rhs[a](i) = result[a];
        });
        for (const auto& field : out) FieldAccess::mark_written<DeviceExec>(field.get());
      },
      [](const void*, const ConstFields& u, Field<double>& out) {
        const std::array outputs{std::ref(out)};
        validate<n>(u, outputs, out.shape3());
        ReadViews in;
        for (int a = 0; a < n; ++a) in[a] = FieldAccess::view<DeviceExec>(u[a].get(), true);
        const auto bulk = FieldAccess::view<DeviceExec>(out, false);
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_bulk", Range(exec, 0, out.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          double values[n];
          for (int a = 0; a < n; ++a) values[a] = in[a](i);
          bulk(i) = Pointwise::bulk(values);
        });
        FieldAccess::mark_written<DeviceExec>(out);
      },
      nullptr,
      nullptr,
      nullptr,
      nullptr,
    };
    if constexpr (requires { &Pointwise::rhs3; }) {
      bound.density3 = [](const void*, const ConstFields& u, const ConstFields& grad,
                          const ConstFields& lap, const Fields& out) {
        if (out.size() != n) throw std::invalid_argument("Device thermodynamics: density count");
        const auto& first = out.front().get();
        validate<n>(u, out, first.shape3());
        if (lap.size() != static_cast<std::size_t>(n) ||
            grad.size() % static_cast<std::size_t>(n) != 0)
          throw std::invalid_argument("Device thermodynamics: derivative layout");
        const int dim = static_cast<int>(grad.size() / static_cast<std::size_t>(n));
        if (dim < 1 || dim > 3)
          throw std::invalid_argument("Device thermodynamics: derivative dim must be in 1..3");
        for (const auto& g : grad) {
          FieldAccess::check<DeviceExec>(g.get());
          if (g.get().shape3() != first.shape3())
            throw std::invalid_argument("Device thermodynamics: gradient shape");
        }
        for (const auto& l : lap) {
          FieldAccess::check<DeviceExec>(l.get());
          if (l.get().shape3() != first.shape3())
            throw std::invalid_argument("Device thermodynamics: Laplacian shape");
        }
        ReadViews in;
        WriteViews rhs;
        Kokkos::Array<ConstRealView<DeviceExec>, n> lap_views;
        for (int a = 0; a < n; ++a) {
          in[a] = FieldAccess::view<DeviceExec>(u[a].get(), true);
          rhs[a] = FieldAccess::view<DeviceExec>(out[a].get(), false);
          lap_views[a] = FieldAccess::view<DeviceExec>(lap[static_cast<std::size_t>(a)].get(), true);
        }
        Kokkos::Array<ConstRealView<DeviceExec>, n * 3> grad_views;
        for (std::size_t b = 0; b < grad.size(); ++b)
          grad_views[b] = FieldAccess::view<DeviceExec>(grad[b].get(), true);
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_density3", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          double values[n], result[n], lap_values[n];
          for (int a = 0; a < n; ++a) values[a] = in[a](i);
          for (int a = 0; a < n; ++a) lap_values[a] = lap_views[a](i);
          double grad_values[n * 3];
          for (int b = 0; b < n * dim; ++b) grad_values[b] = grad_views[b](i);
          Pointwise::rhs3(values, grad_values, lap_values, result, dim);
          for (int a = 0; a < n; ++a) rhs[a](i) = result[a];
        });
        for (const auto& field : out) FieldAccess::mark_written<DeviceExec>(field.get());
      };
    }
    if constexpr (requires { &Pointwise::flux; }) {
      bound.flux = [](const void*, const ConstFields& u, const ConstFields& grad,
                      Fields& J) {
        if (u.size() != n) throw std::invalid_argument("Device thermodynamics: input count");
        if (J.size() != grad.size() || grad.size() % static_cast<std::size_t>(n) != 0)
          throw std::invalid_argument("Device thermodynamics: flux layout");
        const int dim = static_cast<int>(grad.size() / static_cast<std::size_t>(n));
        if (dim < 1 || dim > 3)
          throw std::invalid_argument("Device thermodynamics: derivative dim must be in 1..3");
        const auto& first = u[0].get();
        const auto shape = first.shape3();
        for (const auto& input : u) {
          FieldAccess::check<DeviceExec>(input.get());
          if (input.get().shape3() != shape)
            throw std::invalid_argument("Device thermodynamics: input shape");
        }
        for (const auto& g : grad) {
          FieldAccess::check<DeviceExec>(g.get());
          if (g.get().shape3() != shape)
            throw std::invalid_argument("Device thermodynamics: gradient shape");
        }
        constexpr std::array<int, 3> empty_shape{0, 0, 0};
        for (std::size_t a = 0; a < J.size(); ++a) {
          auto& field = J[a].get();
          FieldAccess::check<DeviceExec>(field);
          if (field.size() > 0) {
            if (field.shape3() != shape)
              throw std::invalid_argument("Device thermodynamics: output shape");
          } else if (field.shape3() != empty_shape && field.shape3() != shape) {
            throw std::invalid_argument("Device thermodynamics: output shape");
          }
          for (const auto& input : u) {
            if (&field == &input.get())
              throw std::invalid_argument("Device thermodynamics: input alias");
          }
          for (std::size_t b = 0; b < a; ++b) {
            if (&field == &J[b].get())
              throw std::invalid_argument("Device thermodynamics: output alias");
          }
        }
        ReadViews in;
        for (int a = 0; a < n; ++a) in[a] = FieldAccess::view<DeviceExec>(u[a].get(), true);
        Kokkos::Array<ConstRealView<DeviceExec>, n * 3> grad_views;
        Kokkos::Array<RealView<DeviceExec>, n * 3> out_views;
        Kokkos::Array<bool, n * 3> active_out{};
        for (std::size_t b = 0; b < grad.size(); ++b) {
          grad_views[b] = FieldAccess::view<DeviceExec>(grad[b].get(), true);
          active_out[b] = J[b].get().size() > 0;
          if (active_out[b]) out_views[b] = FieldAccess::view<DeviceExec>(J[b].get(), false);
        }
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_flux", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          double values[n];
          for (int a = 0; a < n; ++a) values[a] = in[a](i);
          double grad_values[n * 3];
          for (int b = 0; b < n * dim; ++b) grad_values[b] = grad_views[b](i);
          double flux_values[n * 3];
          Pointwise::flux(values, grad_values, flux_values, dim);
          for (int b = 0; b < n * dim; ++b) {
            if (active_out[b]) out_views[b](i) = flux_values[b];
          }
        });
        for (std::size_t b = 0; b < J.size(); ++b) {
          if (active_out[b]) FieldAccess::mark_written<DeviceExec>(J[b].get());
        }
      };
    }
    if constexpr (requires { &Pointwise::mu; }) {
      bound.derived = [](const void*, const std::string& name, const ConstFields& u,
                         Field<double>& out) {
        if (name != "mu") return false;
        const auto& first = u.front().get();
        validate<n>(u, std::array{std::ref(out)}, first.shape3());
        ReadViews in;
        for (int a = 0; a < n; ++a) in[a] = FieldAccess::view<DeviceExec>(u[a].get(), true);
        const auto output = FieldAccess::view<DeviceExec>(out, false);
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_derived_mu", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          double values[n];
          for (int a = 0; a < n; ++a) values[a] = in[a](i);
          output(i) = Pointwise::mu(values);
        });
        FieldAccess::mark_written<DeviceExec>(out);
        return true;
      };
    }
    if constexpr (requires { &Pointwise::source; }) {
      bound.source = [](const void*, int a, const SpectralGrid& grid, double t,
                        Field<double>& out) {
        if (a < 0 || a >= n) throw std::out_of_range("Device thermodynamics: source field index");
        FieldAccess::check<DeviceExec>(out);
        const auto [nx, ny, nz] = out.shape3();
        const auto [ox, oy, oz] = std::array{grid.ox0, grid.oy0, grid.oz0};
        if (ox < 0 || oy < 0 || oz < 0 ||
            ox > grid.Nx - nx || oy > grid.Ny - ny || oz > grid.Nz - nz) {
          throw std::invalid_argument("Device thermodynamics: source slab outside grid");
        }
        const auto [dx, dy, dz] = std::array{grid.dx, grid.dy, grid.dz};
        const auto output = FieldAccess::view<DeviceExec>(out, false);
        const DeviceExec exec;
        Kokkos::parallel_for("alouette_device_source", Range(exec, 0, out.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const auto x = (ox + static_cast<int>(i % nx)) * dx;
          const auto y = (oy + static_cast<int>((i / nx) % ny)) * dy;
          const auto z = (oz + static_cast<int>(i / nx / ny)) * dz;
          output(i) = Pointwise::source(a, x, y, z, t);
        });
        FieldAccess::mark_written<DeviceExec>(out);
      };
    }
    bound.can_fail_locally = false;
    return bound;
  }();
  return ops;
}
#endif

}  // namespace alouette::detail
