// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
#pragma once

#include "CudaThermodynamics.h"
#include "../core/FieldOps.h"
#include "alouette/core/SpectralGrid.h"

#include <stdexcept>

namespace alouette::detail {

template <int Count>
void CudaThermodynamics::validate(
    const ConstFields& u, std::span<const std::reference_wrapper<Field<double>>> out,
    const std::array<int, 3>& shape) {
  if (u.size() != Count) throw std::invalid_argument("CUDA thermodynamics: input count");
  for (const auto& input : u) {
    FieldOps::check(input.get());
    if (input.get().shape3() != shape) throw std::invalid_argument("CUDA thermodynamics: input shape");
  }
  for (std::size_t a = 0; a < out.size(); ++a) {
    auto& field = out[a].get();
    FieldOps::check(field);
    if (field.shape3() != shape) throw std::invalid_argument("CUDA thermodynamics: output shape");
    for (const auto& input : u) {
      if (&field == &input.get()) throw std::invalid_argument("CUDA thermodynamics: input alias");
    }
    for (std::size_t b = 0; b < a; ++b) {
      if (&field == &out[b].get()) throw std::invalid_argument("CUDA thermodynamics: output alias");
    }
  }
}

template <class Pointwise>
const CudaThermodynamics& CudaThermodynamics::bind() {
  using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;
  constexpr int n = Pointwise::count;
  using ReadViews = Kokkos::Array<FieldOps::View::const_type, n>;
  using WriteViews = Kokkos::Array<FieldOps::View, n>;
  static const CudaThermodynamics ops = [] {
    CudaThermodynamics bound{
      Pointwise::nc, Pointwise::kappa, Pointwise::stabilization,
      [](int a, const Field<double>& k2, ComplexField& l, ComplexField& p) {
        if (a < 0 || a >= n) throw std::out_of_range("CUDA thermodynamics: symbol field index");
        if (&l == &p || l.shape3() != k2.shape3() || p.shape3() != k2.shape3()) {
          throw std::invalid_argument("CUDA thermodynamics: incompatible symbol fields");
        }
        FieldOps::check(k2);
        FieldOps::check(l);
        FieldOps::check(p);
        const FieldOps::View::const_type squared = FieldOps::view(k2, true);
        const auto linear = FieldOps::view(l, false);
        const auto nonlinear = FieldOps::view(p, false);
        const auto m = Pointwise::mobility[a];
        const auto kappa = Pointwise::kappa[a];
        const bool conserved = a >= Pointwise::nc;
        const Kokkos::Cuda exec;
        if constexpr (requires { &Pointwise::symbols; }) {
          Kokkos::parallel_for("alouette_cuda_symbols", Range(exec, 0, k2.size()),
                               KOKKOS_LAMBDA(std::size_t i) {
            double l_value = 0.0, p_value = 0.0;
            Pointwise::symbols(a, squared(i), l_value, p_value);
            linear(i) = {l_value, 0.0};
            nonlinear(i) = {p_value, 0.0};
          });
        } else {
          Kokkos::parallel_for("alouette_cuda_symbols", Range(exec, 0, k2.size()),
                               KOKKOS_LAMBDA(std::size_t i) {
            const auto k = squared(i);
            const auto l0 = -m * kappa * k;
            linear(i) = {conserved ? l0 * k : l0, 0.0};
            nonlinear(i) = {conserved ? -m * k : 1.0, 0.0};
          });
        }
        exec.fence();
        FieldOps::device_written(l);
        FieldOps::device_written(p);
      },
      [](const ConstFields& u, const Fields& out) {
        if (out.size() != n) throw std::invalid_argument("CUDA thermodynamics: density count");
        const auto& first = out.front().get();
        validate<n>(u, out, first.shape3());
        ReadViews in;
        WriteViews rhs;
        for (int a = 0; a < n; ++a) {
          in[a] = FieldOps::view(u[a].get(), true);
          rhs[a] = FieldOps::view(out[a].get(), false);
        }
        const Kokkos::Cuda exec;
        Kokkos::parallel_for("alouette_cuda_density", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          double values[n], result[n];
          for (int a = 0; a < n; ++a) values[a] = in[a](i);
          Pointwise::rhs(values, result);
          for (int a = 0; a < n; ++a) rhs[a](i) = result[a];
        });
        exec.fence();
        for (const auto& field : out) FieldOps::device_written(field.get());
      },
      [](const ConstFields& u, Field<double>& out) {
        const std::array outputs{std::ref(out)};
        validate<n>(u, outputs, out.shape3());
        ReadViews in;
        for (int a = 0; a < n; ++a) in[a] = FieldOps::view(u[a].get(), true);
        const auto bulk = FieldOps::view(out, false);
        const Kokkos::Cuda exec;
        Kokkos::parallel_for("alouette_cuda_bulk", Range(exec, 0, out.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          double values[n];
          for (int a = 0; a < n; ++a) values[a] = in[a](i);
          bulk(i) = Pointwise::bulk(values);
        });
        exec.fence();
        FieldOps::device_written(out);
      },
      nullptr,
      nullptr,
    };
    if constexpr (requires { &Pointwise::mu; }) {
      bound.derived = [](const std::string& name, const ConstFields& u, Field<double>& out) {
        if (name != "mu") return false;
        const auto& first = u.front().get();
        validate<n>(u, std::array{std::ref(out)}, first.shape3());
        ReadViews in;
        for (int a = 0; a < n; ++a) in[a] = FieldOps::view(u[a].get(), true);
        const auto output = FieldOps::view(out, false);
        const Kokkos::Cuda exec;
        Kokkos::parallel_for("alouette_cuda_derived_mu", Range(exec, 0, first.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          double values[n];
          for (int a = 0; a < n; ++a) values[a] = in[a](i);
          output(i) = Pointwise::mu(values);
        });
        exec.fence();
        FieldOps::device_written(out);
        return true;
      };
    }
    if constexpr (requires { &Pointwise::source; }) {
      bound.source = [](int a, const SpectralGrid& grid, double t, Field<double>& out) {
        if (a < 0 || a >= n) throw std::out_of_range("CUDA thermodynamics: source field index");
        FieldOps::check(out);
        const auto [nx, ny, nz] = out.shape3();
        const auto [ox, oy, oz] = std::array{grid.ox0, grid.oy0, grid.oz0};
        if (ox < 0 || oy < 0 || oz < 0 ||
            ox > grid.Nx - nx || oy > grid.Ny - ny || oz > grid.Nz - nz) {
          throw std::invalid_argument("CUDA thermodynamics: source slab outside grid");
        }
        const auto [dx, dy, dz] = std::array{grid.dx, grid.dy, grid.dz};
        const auto output = FieldOps::view(out, false);
        const Kokkos::Cuda exec;
        Kokkos::parallel_for("alouette_cuda_source", Range(exec, 0, out.size()),
                             KOKKOS_LAMBDA(std::size_t i) {
          const auto x = (ox + static_cast<int>(i % nx)) * dx;
          const auto y = (oy + static_cast<int>((i / nx) % ny)) * dy;
          const auto z = (oz + static_cast<int>(i / nx / ny)) * dz;
          output(i) = Pointwise::source(a, x, y, z, t);
        });
        exec.fence();
        FieldOps::device_written(out);
      };
    }
    return bound;
  }();
  return ops;
}

}  // namespace alouette::detail
