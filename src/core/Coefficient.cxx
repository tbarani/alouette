// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Coefficient.cxx
 * \brief Host and Device implementations of Coefficient functors.
 * \author Tommaso Barani
 */
#include "alouette/core/Coefficient.h"

#include "ExecSpace.h"
#include "FieldAccess.h"
#include "alouette/core/ScalarExpr.h"

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace {

using detail::ConstRealView;
using detail::FieldAccess;
using detail::RangePolicy;
using detail::RealView;
using detail::dispatch_exec;

constexpr std::size_t kBuiltinVarCount = 7;
constexpr double kHalf = 0.5;
constexpr double kOne = 1.0;
constexpr double kTwo = 2.0;
constexpr unsigned int kNoiseSeedMix = 0x9E3779B9u;
constexpr unsigned int kNoiseMulX = 0x85EBCA6Bu;
constexpr unsigned int kNoiseMulY = 0xC2B2AE35u;
constexpr unsigned int kNoiseMulZ = 0x27D4EB2Fu;
constexpr unsigned int kNoiseShift = 15u;
constexpr unsigned int kNoiseMask = 0xFFFFFFu;
constexpr double kNoiseScale = 16777216.0;

constexpr std::array<const char*, kBuiltinVarCount> kBuiltinVars = {
    "x", "y", "z", "Lx", "Ly", "Lz", "t"};

ExecutionKind exec_kind_of(const Field<double>& field) noexcept {
  return field.residency() == FieldResidency::Host ? ExecutionKind::Host
                                                   : ExecutionKind::Device;
}

void require_finite(double value, const char* context, const char* name) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(std::string(context) + ": '" + name +
                                "' must be finite");
  }
}

void validate_grid_and_output(const CoefficientGrid& grid, double t,
                              const Field<double>& out, const char* context) {
  if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0) {
    throw std::invalid_argument(std::string(context) +
                                ": global grid extents must be positive");
  }
  if (!std::isfinite(grid.lx) || grid.lx <= 0.0 || !std::isfinite(grid.ly) ||
      grid.ly <= 0.0 || !std::isfinite(grid.lz) || grid.lz <= 0.0) {
    throw std::invalid_argument(std::string(context) +
                                ": domain lengths must be positive and finite");
  }
  if (!std::isfinite(grid.x_origin) || !std::isfinite(grid.y_origin) ||
      !std::isfinite(grid.z_origin)) {
    throw std::invalid_argument(std::string(context) +
                                ": grid origins must be finite");
  }
  if (grid.local_nx < 0 || grid.local_ny < 0 || grid.local_nz < 0 ||
      grid.ox0 < 0 || grid.oy0 < 0 || grid.oz0 < 0 ||
      grid.ox0 + grid.local_nx > grid.nx ||
      grid.oy0 + grid.local_ny > grid.ny ||
      grid.oz0 + grid.local_nz > grid.nz) {
    throw std::invalid_argument(std::string(context) +
                                ": local slab lies outside global grid");
  }
  const std::array<int, 3> expected{grid.local_nx, grid.local_ny,
                                    grid.local_nz};
  if (out.shape3() != expected) {
    throw std::invalid_argument(std::string(context) +
                                ": output field shape does not match "
                                "CoefficientGrid local extents");
  }
  require_finite(t, context, "t");
}

struct GridEvalParams {
  int local_nx{0};
  int local_ny{0};
  int ox0{0};
  int oy0{0};
  int oz0{0};
  double lx{1.0};
  double ly{1.0};
  double lz{1.0};
  double dx{0.0};
  double dy{0.0};
  double dz{0.0};
  double x_origin{0.0};
  double y_origin{0.0};
  double z_origin{0.0};
  double shift{0.0};
  double t{0.0};
};

GridEvalParams make_eval_params(const CoefficientGrid& grid, double t) noexcept {
  return GridEvalParams{grid.local_nx,
                        grid.local_ny,
                        grid.ox0,
                        grid.oy0,
                        grid.oz0,
                        grid.lx,
                        grid.ly,
                        grid.lz,
                        grid.dx(),
                        grid.dy(),
                        grid.dz(),
                        grid.x_origin,
                        grid.y_origin,
                        grid.z_origin,
                        grid.cell_centered ? kHalf : 0.0,
                        t};
}

template <class Exec, class Formula>
struct EvalKernel {
  RealView<Exec> dst;
  GridEvalParams g;
  Formula fn;

  KOKKOS_INLINE_FUNCTION void operator()(std::size_t idx) const {
    const std::size_t nx = static_cast<std::size_t>(g.local_nx);
    const std::size_t ny = static_cast<std::size_t>(g.local_ny);
    const std::size_t nxy = nx * ny;
    const std::size_t k = idx / nxy;
    const std::size_t rem = idx - k * nxy;
    const std::size_t j = rem / nx;
    const std::size_t i = rem - j * nx;

    const int gi = g.ox0 + static_cast<int>(i);
    const int gj = g.oy0 + static_cast<int>(j);
    const int gk = g.oz0 + static_cast<int>(k);

    const double x = g.x_origin + (static_cast<double>(gi) + g.shift) * g.dx;
    const double y = g.y_origin + (static_cast<double>(gj) + g.shift) * g.dy;
    const double z = g.z_origin + (static_cast<double>(gk) + g.shift) * g.dz;

    dst(idx) = fn(gi, gj, gk, x, y, z, g.lx, g.ly, g.lz, g.t);
  }
};

template <class Exec, class Formula>
void run_eval_in_space(const CoefficientGrid& grid, double t,
                       Field<double>& out, const char* label, Formula fn) {
  const std::size_t total = out.size();
  if (total == 0) {
    return;
  }
  auto dst = FieldAccess::view<Exec>(out, false);
  const GridEvalParams g = make_eval_params(grid, t);
  Kokkos::parallel_for(label, RangePolicy<Exec>(0, total),
                       EvalKernel<Exec, Formula>{dst, g, fn});
  Exec().fence();
  FieldAccess::mark_written<Exec>(out);
}

template <class Formula>
void eval_portable(const CoefficientGrid& grid, double t, Field<double>& out,
                   const char* label, Formula fn) {
  validate_grid_and_output(grid, t, out, label);
  if (out.size() == 0) {
    return;
  }
  dispatch_exec(exec_kind_of(out), [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    run_eval_in_space<Exec>(grid, t, out, label, fn);
  });
}

template <class Exec>
struct MaxIntoKernel {
  RealView<Exec> dst;
  ConstRealView<Exec> src;

  KOKKOS_INLINE_FUNCTION void operator()(std::size_t idx) const {
    const double a = dst(idx);
    const double b = src(idx);
    dst(idx) = (b > a) ? b : a;
  }
};

template <class Exec>
struct AddIntoKernel {
  RealView<Exec> dst;
  ConstRealView<Exec> src;

  KOKKOS_INLINE_FUNCTION void operator()(std::size_t idx) const {
    dst(idx) += src(idx);
  }
};

template <class Exec>
struct MaskSelectKernel {
  RealView<Exec> dst;
  ConstRealView<Exec> base;
  ConstRealView<Exec> inside;
  double threshold;

  KOKKOS_INLINE_FUNCTION void operator()(std::size_t idx) const {
    if (base(idx) >= threshold) {
      dst(idx) = inside(idx);
    }
  }
};

template <class Exec>
void max_into_space(Field<double>& dst_field, const Field<double>& src_field) {
  const std::size_t total = dst_field.size();
  if (total == 0) {
    return;
  }
  auto dst = FieldAccess::view<Exec>(dst_field, true);
  auto src = FieldAccess::view<Exec>(src_field, true);
  Kokkos::parallel_for("alouette::UnionMaxCoefficient",
                       RangePolicy<Exec>(0, total),
                       MaxIntoKernel<Exec>{dst, src});
  Exec().fence();
  FieldAccess::mark_written<Exec>(dst_field);
}

template <class Exec>
void add_into_space(Field<double>& dst_field, const Field<double>& src_field) {
  const std::size_t total = dst_field.size();
  if (total == 0) {
    return;
  }
  auto dst = FieldAccess::view<Exec>(dst_field, true);
  auto src = FieldAccess::view<Exec>(src_field, true);
  Kokkos::parallel_for("alouette::SumCoefficient",
                       RangePolicy<Exec>(0, total),
                       AddIntoKernel<Exec>{dst, src});
  Exec().fence();
  FieldAccess::mark_written<Exec>(dst_field);
}

template <class Exec>
void mask_select_space(Field<double>& dst_field,
                       const Field<double>& base_field,
                       const Field<double>& inside_field, double threshold) {
  const std::size_t total = dst_field.size();
  if (total == 0) {
    return;
  }
  auto dst = FieldAccess::view<Exec>(dst_field, true);
  auto base = FieldAccess::view<Exec>(base_field, true);
  auto inside = FieldAccess::view<Exec>(inside_field, true);
  Kokkos::parallel_for("alouette::MaskCoefficient",
                       RangePolicy<Exec>(0, total),
                       MaskSelectKernel<Exec>{dst, base, inside, threshold});
  Exec().fence();
  FieldAccess::mark_written<Exec>(dst_field);
}

struct ConstantFormula {
  double value;

  KOKKOS_INLINE_FUNCTION double operator()(int, int, int, double, double,
                                           double, double, double, double,
                                           double) const noexcept {
    return value;
  }
};

struct TanhCircleFormula {
  double cx;
  double cy;
  double radius;
  double inv_width;
  double inside;
  double outside;

  KOKKOS_INLINE_FUNCTION double operator()(int, int, int, double x, double y,
                                           double, double, double, double,
                                           double) const noexcept {
    const double dx = x - cx;
    const double dy = y - cy;
    const double r = Kokkos::sqrt(dx * dx + dy * dy);
    return outside +
           (inside - outside) * kHalf * (kOne - Kokkos::tanh((r - radius) * inv_width));
  }
};

struct TanhSphereFormula {
  double cx;
  double cy;
  double cz;
  double radius;
  double inv_width;
  double inside;
  double outside;

  KOKKOS_INLINE_FUNCTION double operator()(int, int, int, double x, double y,
                                           double z, double, double, double,
                                           double) const noexcept {
    const double dx = x - cx;
    const double dy = y - cy;
    const double dz = z - cz;
    const double r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
    return outside +
           (inside - outside) * kHalf * (kOne - Kokkos::tanh((r - radius) * inv_width));
  }
};

struct TanhPlaneFormula {
  double nx;
  double ny;
  double nz;
  double offset;
  double inv_width;
  double negative_side;
  double positive_side;

  KOKKOS_INLINE_FUNCTION double operator()(int, int, int, double x, double y,
                                           double z, double, double, double,
                                           double) const noexcept {
    const double s = nx * x + ny * y + nz * z - offset;
    return positive_side + (negative_side - positive_side) * kHalf *
                               (kOne - Kokkos::tanh(s * inv_width));
  }
};

struct NoiseFormula {
  double mean;
  double amplitude;
  unsigned seed;

  KOKKOS_INLINE_FUNCTION double operator()(int gi, int gj, int gk, double,
                                           double, double, double, double,
                                           double, double) const noexcept {
    unsigned int h = kNoiseSeedMix ^ (seed * kNoiseMulX);
    h ^= static_cast<unsigned int>(gi) * kNoiseMulX;
    h ^= static_cast<unsigned int>(gj) * kNoiseMulY;
    h ^= static_cast<unsigned int>(gk) * kNoiseMulZ;
    h *= kNoiseMulZ;
    h ^= h >> kNoiseShift;
    const double u = static_cast<double>(h & kNoiseMask) / kNoiseScale;
    return mean + amplitude * (-kOne + kTwo * u);
  }
};

struct SineFormula {
  double mean;
  double amplitude;
  double kx;
  double ky;
  double kz;
  double phase;

  KOKKOS_INLINE_FUNCTION double operator()(int, int, int, double x, double y,
                                           double z, double, double, double,
                                           double) const noexcept {
    return mean + amplitude * Kokkos::sin(kx * x + ky * y + kz * z + phase);
  }
};

struct RampFormula {
  double value0;
  double slope_x;
  double slope_y;
  double slope_z;

  KOKKOS_INLINE_FUNCTION double operator()(int, int, int, double x, double y,
                                           double z, double, double, double,
                                           double) const noexcept {
    return value0 + slope_x * x + slope_y * y + slope_z * z;
  }
};

struct ExprFormula {
  CompiledExpr program{};
  double base_vars[CompiledExpr::kMaxVars]{};
  int n_vars{0};

  KOKKOS_INLINE_FUNCTION double operator()(int, int, int, double x, double y,
                                           double z, double lx, double ly,
                                           double lz, double t) const noexcept {
    double vars[CompiledExpr::kMaxVars]{};
    for (int i = 0; i < n_vars; ++i) {
      vars[i] = base_vars[i];
    }
    vars[0] = x;
    vars[1] = y;
    vars[2] = z;
    vars[3] = lx;
    vars[4] = ly;
    vars[5] = lz;
    vars[6] = t;
    return program.eval(vars);
  }
};

}  // namespace

// --- CoefficientGrid ---

CoefficientGrid CoefficientGrid::from_spectral(const SpectralGrid& grid,
                                               int local_nx, int local_ny,
                                               int local_nz, int ox0, int oy0,
                                               int oz0) {
  if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
    throw std::invalid_argument(
        "CoefficientGrid::from_spectral: global extents must be positive");
  }
  if (!std::isfinite(grid.Lx) || grid.Lx <= 0.0 || !std::isfinite(grid.Ly) ||
      grid.Ly <= 0.0 || !std::isfinite(grid.Lz) || grid.Lz <= 0.0) {
    throw std::invalid_argument(
        "CoefficientGrid::from_spectral: domain lengths must be positive and "
        "finite");
  }
  if (local_nx < 0 || local_ny < 0 || local_nz < 0 || ox0 < 0 || oy0 < 0 ||
      oz0 < 0 || ox0 + local_nx > grid.Nx || oy0 + local_ny > grid.Ny ||
      oz0 + local_nz > grid.Nz) {
    throw std::invalid_argument(
        "CoefficientGrid::from_spectral: local slab lies outside global grid");
  }
  CoefficientGrid out;
  out.nx = grid.Nx;
  out.ny = grid.Ny;
  out.nz = grid.Nz;
  out.local_nx = local_nx;
  out.local_ny = local_ny;
  out.local_nz = local_nz;
  out.ox0 = ox0;
  out.oy0 = oy0;
  out.oz0 = oz0;
  out.lx = grid.Lx;
  out.ly = grid.Ly;
  out.lz = grid.Lz;
  out.x_origin = 0.0;
  out.y_origin = 0.0;
  out.z_origin = 0.0;
  out.cell_centered = false;
  return out;
}

CoefficientGrid CoefficientGrid::from_boundary(const core::BoundaryGrid& grid) {
  CoefficientGrid out;
  out.nx = grid.nx();
  out.ny = grid.ny();
  out.nz = 1;
  out.local_nx = grid.nx();
  out.local_ny = grid.local_ny();
  out.local_nz = 1;
  out.ox0 = 0;
  out.oy0 = grid.local_y0();
  out.oz0 = 0;
  out.lx = grid.lx();
  out.ly = grid.ly();
  out.lz = kOne;
  out.x_origin = grid.x_origin();
  out.y_origin = grid.y_origin();
  out.z_origin = 0.0;
  out.cell_centered = true;
  return out;
}

// --- Coefficient ---

double Coefficient::eval_point(double, double, double, double, double, double,
                               double) const {
  throw std::logic_error(
      "Coefficient::eval_point: grid-only coefficient does not support "
      "pointwise evaluation");
}

// --- ConstantCoefficient ---

ConstantCoefficient::ConstantCoefficient(double value) : value_(value) {
  require_finite(value_, "ConstantCoefficient", "value");
}

void ConstantCoefficient::evaluate(const CoefficientGrid& grid, double t,
                                   Field<double>& out) const {
  eval_portable(grid, t, out, "alouette::ConstantCoefficient",
                ConstantFormula{value_});
}

double ConstantCoefficient::eval_point(double, double, double, double, double,
                                       double, double) const {
  return value_;
}

// --- FunctionCoefficient ---

FunctionCoefficient::FunctionCoefficient(
    std::function<double(double x, double y, double z, double t)> fn)
    : fn_(std::move(fn)) {
  if (!fn_) {
    throw std::invalid_argument(
        "FunctionCoefficient: callback must not be empty");
  }
}

FunctionCoefficient::FunctionCoefficient(
    std::function<double(double x, double y, double z)> fn) {
  if (!fn) {
    throw std::invalid_argument(
        "FunctionCoefficient: callback must not be empty");
  }
  fn_ = [f = std::move(fn)](double x, double y, double z, double) {
    return f(x, y, z);
  };
}

void FunctionCoefficient::evaluate(const CoefficientGrid& grid, double t,
                                   Field<double>& out) const {
  validate_grid_and_output(grid, t, out, "FunctionCoefficient::evaluate");
  if (out.size() == 0) {
    return;
  }

  auto fill_host = [&](Field<double>& dst) {
    for (int k = 0; k < grid.local_nz; ++k) {
      const double z = grid.z_at(grid.oz0 + k);
      for (int j = 0; j < grid.local_ny; ++j) {
        const double y = grid.y_at(grid.oy0 + j);
        for (int i = 0; i < grid.local_nx; ++i) {
          const double x = grid.x_at(grid.ox0 + i);
          dst.host(i, j, k) = fn_(x, y, z, t);
        }
      }
    }
  };

  if (out.residency() == FieldResidency::Host) {
    fill_host(out);
    return;
  }

  Field<double> staging("FunctionCoefficient::staging", grid.local_nx,
                        grid.local_ny, grid.local_nz, FieldResidency::Host);
  fill_host(staging);
  out.copy_from(staging);
}

double FunctionCoefficient::eval_point(double x, double y, double z, double,
                                       double, double, double t) const {
  return fn_(x, y, z, t);
}

// --- ExprCoefficient ---

/// Pimpl holding the compiled scalar expression formula.
struct ExprCoefficient::Impl {
  ExprFormula formula{};  ///< Compiled expression and bound parameter values.
};

ExprCoefficient::ExprCoefficient(const std::string& formula,
                                 const Parameters& params) {
  if (formula.empty()) {
    throw std::invalid_argument("ExprCoefficient: formula must not be empty");
  }

  const std::vector<std::string> param_keys = params.keys();
  std::vector<std::string> var_names;
  var_names.reserve(kBuiltinVarCount + param_keys.size());
  for (const char* name : kBuiltinVars) {
    var_names.emplace_back(name);
  }

  ExprFormula ef{};
  for (const std::string& key : param_keys) {
    const auto builtin_it =
        std::find_if(kBuiltinVars.begin(), kBuiltinVars.end(),
                     [&](const char* b) { return key == b; });
    if (builtin_it != kBuiltinVars.end()) {
      throw std::invalid_argument(
          "ExprCoefficient: parameter '" + key +
          "' conflicts with built-in coordinate variable");
    }
    if (var_names.size() >= static_cast<std::size_t>(CompiledExpr::kMaxVars)) {
      throw std::invalid_argument(
          "ExprCoefficient: total variable count exceeds "
          "CompiledExpr::kMaxVars (" +
          std::to_string(CompiledExpr::kMaxVars) + ")");
    }
    const double val = params.get_double(key);
    require_finite(val, "ExprCoefficient", key.c_str());
    ef.base_vars[var_names.size()] = val;
    var_names.push_back(key);
  }

  const ScalarExpr compiled = ScalarExpr::compile(formula, var_names);
  ef.program = compiled.program();
  ef.n_vars = static_cast<int>(var_names.size());

  auto impl = std::make_shared<Impl>();
  impl->formula = ef;
  impl_ = std::move(impl);
}

void ExprCoefficient::evaluate(const CoefficientGrid& grid, double t,
                               Field<double>& out) const {
  eval_portable(grid, t, out, "alouette::ExprCoefficient", impl_->formula);
}

double ExprCoefficient::eval_point(double x, double y, double z, double Lx,
                                   double Ly, double Lz, double t) const {
  return impl_->formula(0, 0, 0, x, y, z, Lx, Ly, Lz, t);
}

// --- TanhCircleCoefficient ---

TanhCircleCoefficient::TanhCircleCoefficient(double cx, double cy,
                                             double radius, double width,
                                             double inside, double outside)
    : cx_(cx),
      cy_(cy),
      radius_(radius),
      width_(width),
      inside_(inside),
      outside_(outside) {
  require_finite(cx_, "TanhCircleCoefficient", "cx");
  require_finite(cy_, "TanhCircleCoefficient", "cy");
  require_finite(radius_, "TanhCircleCoefficient", "radius");
  require_finite(width_, "TanhCircleCoefficient", "width");
  require_finite(inside_, "TanhCircleCoefficient", "inside");
  require_finite(outside_, "TanhCircleCoefficient", "outside");
  if (radius_ < 0.0) {
    throw std::invalid_argument("TanhCircleCoefficient: radius must be >= 0");
  }
  if (width_ <= 0.0) {
    throw std::invalid_argument("TanhCircleCoefficient: width must be > 0");
  }
}

void TanhCircleCoefficient::evaluate(const CoefficientGrid& grid, double t,
                                     Field<double>& out) const {
  eval_portable(grid, t, out, "alouette::TanhCircleCoefficient",
                TanhCircleFormula{cx_, cy_, radius_, kOne / width_, inside_,
                                  outside_});
}

double TanhCircleCoefficient::eval_point(double x, double y, double z,
                                         double Lx, double Ly, double Lz,
                                         double t) const {
  return TanhCircleFormula{cx_, cy_, radius_, kOne / width_, inside_, outside_}(
      0, 0, 0, x, y, z, Lx, Ly, Lz, t);
}

// --- TanhSphereCoefficient ---

TanhSphereCoefficient::TanhSphereCoefficient(double cx, double cy, double cz,
                                             double radius, double width,
                                             double inside, double outside)
    : cx_(cx),
      cy_(cy),
      cz_(cz),
      radius_(radius),
      width_(width),
      inside_(inside),
      outside_(outside) {
  require_finite(cx_, "TanhSphereCoefficient", "cx");
  require_finite(cy_, "TanhSphereCoefficient", "cy");
  require_finite(cz_, "TanhSphereCoefficient", "cz");
  require_finite(radius_, "TanhSphereCoefficient", "radius");
  require_finite(width_, "TanhSphereCoefficient", "width");
  require_finite(inside_, "TanhSphereCoefficient", "inside");
  require_finite(outside_, "TanhSphereCoefficient", "outside");
  if (radius_ < 0.0) {
    throw std::invalid_argument("TanhSphereCoefficient: radius must be >= 0");
  }
  if (width_ <= 0.0) {
    throw std::invalid_argument("TanhSphereCoefficient: width must be > 0");
  }
}

void TanhSphereCoefficient::evaluate(const CoefficientGrid& grid, double t,
                                     Field<double>& out) const {
  eval_portable(grid, t, out, "alouette::TanhSphereCoefficient",
                TanhSphereFormula{cx_, cy_, cz_, radius_, kOne / width_,
                                  inside_, outside_});
}

double TanhSphereCoefficient::eval_point(double x, double y, double z,
                                         double Lx, double Ly, double Lz,
                                         double t) const {
  return TanhSphereFormula{cx_, cy_, cz_, radius_, kOne / width_, inside_,
                           outside_}(0, 0, 0, x, y, z, Lx, Ly, Lz, t);
}

// --- TanhPlaneCoefficient ---

TanhPlaneCoefficient::TanhPlaneCoefficient(double nx, double ny, double nz,
                                           double offset, double width,
                                           double negative_side,
                                           double positive_side)
    : nx_(nx),
      ny_(ny),
      nz_(nz),
      offset_(offset),
      width_(width),
      negative_side_(negative_side),
      positive_side_(positive_side) {
  require_finite(nx_, "TanhPlaneCoefficient", "nx");
  require_finite(ny_, "TanhPlaneCoefficient", "ny");
  require_finite(nz_, "TanhPlaneCoefficient", "nz");
  require_finite(offset_, "TanhPlaneCoefficient", "offset");
  require_finite(width_, "TanhPlaneCoefficient", "width");
  require_finite(negative_side_, "TanhPlaneCoefficient", "negative_side");
  require_finite(positive_side_, "TanhPlaneCoefficient", "positive_side");
  if (width_ <= 0.0) {
    throw std::invalid_argument("TanhPlaneCoefficient: width must be > 0");
  }
  const double norm = std::sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_);
  if (!(norm > 0.0) || !std::isfinite(norm)) {
    throw std::invalid_argument(
        "TanhPlaneCoefficient: normal vector must have positive finite norm");
  }
  nx_ /= norm;
  ny_ /= norm;
  nz_ /= norm;
}

void TanhPlaneCoefficient::evaluate(const CoefficientGrid& grid, double t,
                                    Field<double>& out) const {
  eval_portable(grid, t, out, "alouette::TanhPlaneCoefficient",
                TanhPlaneFormula{nx_, ny_, nz_, offset_, kOne / width_,
                                 negative_side_, positive_side_});
}

double TanhPlaneCoefficient::eval_point(double x, double y, double z, double Lx,
                                        double Ly, double Lz, double t) const {
  return TanhPlaneFormula{nx_, ny_, nz_, offset_, kOne / width_, negative_side_,
                          positive_side_}(0, 0, 0, x, y, z, Lx, Ly, Lz, t);
}

// --- NoiseCoefficient ---

NoiseCoefficient::NoiseCoefficient(double mean, double amplitude, unsigned seed)
    : mean_(mean), amplitude_(amplitude), seed_(seed) {
  require_finite(mean_, "NoiseCoefficient", "mean");
  require_finite(amplitude_, "NoiseCoefficient", "amplitude");
}

void NoiseCoefficient::evaluate(const CoefficientGrid& grid, double t,
                                Field<double>& out) const {
  eval_portable(grid, t, out, "alouette::NoiseCoefficient",
                NoiseFormula{mean_, amplitude_, seed_});
}

// --- SineCoefficient ---

SineCoefficient::SineCoefficient(double mean, double amplitude, double kx,
                                 double ky, double kz, double phase)
    : mean_(mean),
      amplitude_(amplitude),
      kx_(kx),
      ky_(ky),
      kz_(kz),
      phase_(phase) {
  require_finite(mean_, "SineCoefficient", "mean");
  require_finite(amplitude_, "SineCoefficient", "amplitude");
  require_finite(kx_, "SineCoefficient", "kx");
  require_finite(ky_, "SineCoefficient", "ky");
  require_finite(kz_, "SineCoefficient", "kz");
  require_finite(phase_, "SineCoefficient", "phase");
}

void SineCoefficient::evaluate(const CoefficientGrid& grid, double t,
                               Field<double>& out) const {
  eval_portable(grid, t, out, "alouette::SineCoefficient",
                SineFormula{mean_, amplitude_, kx_, ky_, kz_, phase_});
}

double SineCoefficient::eval_point(double x, double y, double z, double Lx,
                                   double Ly, double Lz, double t) const {
  return SineFormula{mean_, amplitude_, kx_, ky_, kz_, phase_}(
      0, 0, 0, x, y, z, Lx, Ly, Lz, t);
}

// --- RampCoefficient ---

RampCoefficient::RampCoefficient(double value0, double slope_x, double slope_y,
                                 double slope_z)
    : value0_(value0),
      slope_x_(slope_x),
      slope_y_(slope_y),
      slope_z_(slope_z) {
  require_finite(value0_, "RampCoefficient", "value0");
  require_finite(slope_x_, "RampCoefficient", "slope_x");
  require_finite(slope_y_, "RampCoefficient", "slope_y");
  require_finite(slope_z_, "RampCoefficient", "slope_z");
}

void RampCoefficient::evaluate(const CoefficientGrid& grid, double t,
                               Field<double>& out) const {
  eval_portable(grid, t, out, "alouette::RampCoefficient",
                RampFormula{value0_, slope_x_, slope_y_, slope_z_});
}

double RampCoefficient::eval_point(double x, double y, double z, double Lx,
                                   double Ly, double Lz, double t) const {
  return RampFormula{value0_, slope_x_, slope_y_, slope_z_}(
      0, 0, 0, x, y, z, Lx, Ly, Lz, t);
}

// --- UnionMaxCoefficient ---

UnionMaxCoefficient::UnionMaxCoefficient(
    std::vector<std::shared_ptr<const Coefficient>> children)
    : children_(std::move(children)) {
  if (children_.empty()) {
    throw std::invalid_argument(
        "UnionMaxCoefficient: children must not be empty");
  }
  for (const auto& child : children_) {
    if (!child) {
      throw std::invalid_argument(
          "UnionMaxCoefficient: child pointer must not be null");
    }
  }
}

void UnionMaxCoefficient::evaluate(const CoefficientGrid& grid, double t,
                                   Field<double>& out) const {
  validate_grid_and_output(grid, t, out, "UnionMaxCoefficient::evaluate");
  if (out.size() == 0) {
    return;
  }

  children_[0]->evaluate(grid, t, out);
  if (children_.size() == 1) {
    return;
  }

  Field<double> scratch("UnionMaxCoefficient::scratch", grid.local_nx,
                        grid.local_ny, grid.local_nz, out.residency());
  const ExecutionKind exec = exec_kind_of(out);
  for (std::size_t c = 1; c < children_.size(); ++c) {
    children_[c]->evaluate(grid, t, scratch);
    dispatch_exec(exec, [&](auto tag) {
      using Exec = typename decltype(tag)::type;
      max_into_space<Exec>(out, scratch);
    });
  }
}

double UnionMaxCoefficient::eval_point(double x, double y, double z, double Lx,
                                       double Ly, double Lz, double t) const {
  double best = children_[0]->eval_point(x, y, z, Lx, Ly, Lz, t);
  for (std::size_t c = 1; c < children_.size(); ++c) {
    best = std::max(best, children_[c]->eval_point(x, y, z, Lx, Ly, Lz, t));
  }
  return best;
}

// --- SumCoefficient ---

SumCoefficient::SumCoefficient(
    std::vector<std::shared_ptr<const Coefficient>> children)
    : children_(std::move(children)) {
  for (const auto& child : children_) {
    if (!child) {
      throw std::invalid_argument(
          "SumCoefficient: child pointer must not be null");
    }
  }
}

void SumCoefficient::evaluate(const CoefficientGrid& grid, double t,
                              Field<double>& out) const {
  validate_grid_and_output(grid, t, out, "SumCoefficient::evaluate");
  if (out.size() == 0) {
    return;
  }
  if (children_.empty()) {
    eval_portable(grid, t, out, "alouette::SumCoefficient::zero",
                  ConstantFormula{0.0});
    return;
  }

  children_[0]->evaluate(grid, t, out);
  if (children_.size() == 1) {
    return;
  }

  Field<double> scratch("SumCoefficient::scratch", grid.local_nx,
                        grid.local_ny, grid.local_nz, out.residency());
  const ExecutionKind exec = exec_kind_of(out);
  for (std::size_t c = 1; c < children_.size(); ++c) {
    children_[c]->evaluate(grid, t, scratch);
    dispatch_exec(exec, [&](auto tag) {
      using Exec = typename decltype(tag)::type;
      add_into_space<Exec>(out, scratch);
    });
  }
}

double SumCoefficient::eval_point(double x, double y, double z, double Lx,
                                  double Ly, double Lz, double t) const {
  double total = 0.0;
  for (const auto& child : children_) {
    total += child->eval_point(x, y, z, Lx, Ly, Lz, t);
  }
  return total;
}

// --- MaskCoefficient ---

MaskCoefficient::MaskCoefficient(std::shared_ptr<const Coefficient> base,
                                 std::shared_ptr<const Coefficient> inside,
                                 std::shared_ptr<const Coefficient> outside,
                                 double threshold)
    : base_(std::move(base)),
      inside_(std::move(inside)),
      outside_(std::move(outside)),
      threshold_(threshold) {
  if (!base_ || !inside_ || !outside_) {
    throw std::invalid_argument(
        "MaskCoefficient: base, inside, and outside must not be null");
  }
  require_finite(threshold_, "MaskCoefficient", "threshold");
}

void MaskCoefficient::evaluate(const CoefficientGrid& grid, double t,
                               Field<double>& out) const {
  validate_grid_and_output(grid, t, out, "MaskCoefficient::evaluate");
  if (out.size() == 0) {
    return;
  }

  Field<double> base_field("MaskCoefficient::base", grid.local_nx,
                           grid.local_ny, grid.local_nz, out.residency());
  Field<double> inside_field("MaskCoefficient::inside", grid.local_nx,
                             grid.local_ny, grid.local_nz, out.residency());
  base_->evaluate(grid, t, base_field);
  inside_->evaluate(grid, t, inside_field);
  outside_->evaluate(grid, t, out);

  dispatch_exec(exec_kind_of(out), [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    mask_select_space<Exec>(out, base_field, inside_field, threshold_);
  });
}

double MaskCoefficient::eval_point(double x, double y, double z, double Lx,
                                   double Ly, double Lz, double t) const {
  return base_->eval_point(x, y, z, Lx, Ly, Lz, t) >= threshold_
             ? inside_->eval_point(x, y, z, Lx, Ly, Lz, t)
             : outside_->eval_point(x, y, z, Lx, Ly, Lz, t);
}

// --- VoxelCoefficient ---

VoxelCoefficient::VoxelCoefficient(
    std::shared_ptr<const Field<double>> local_values)
    : local_values_(std::move(local_values)) {
  if (!local_values_) {
    throw std::invalid_argument(
        "VoxelCoefficient: local_values must not be null");
  }
}

void VoxelCoefficient::evaluate(const CoefficientGrid& grid, double t,
                                Field<double>& out) const {
  validate_grid_and_output(grid, t, out, "VoxelCoefficient::evaluate");
  if (local_values_->shape3() != out.shape3()) {
    throw std::invalid_argument(
        "VoxelCoefficient::evaluate: local_values shape does not match output "
        "field shape");
  }
  if (out.size() == 0) {
    return;
  }
  out.copy_from(*local_values_);
}

}  // namespace alouette
