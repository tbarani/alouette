// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Coefficient.h
 * \brief Spatial and spatio-temporal coefficient functors over periodic and
 *        cell-centred grids.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/SpectralGrid.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace alouette {

/**
 * \brief Local and global geometry metadata used to evaluate a Coefficient.
 *
 * Unifies periodic vertex-sampled spectral grids (`cell_centered = false`) and
 * non-periodic cell-centred boundary grids (`cell_centered = true`):
 * \verbatim
 *   cell_centered == false: x(i) = x_origin + (ox0 + i) * (lx / nx)
 *   cell_centered == true : x(i) = x_origin + (ox0 + i + 0.5) * (lx / nx)
 * \endverbatim
 */
struct CoefficientGrid {
  /// Global number of samples along axis 0.
  int nx{0};
  /// Global number of samples along axis 1.
  int ny{0};
  /// Global number of samples along axis 2 (1 for 2D problems).
  int nz{1};
  /// Local slab extent owned by this rank along axis 0.
  int local_nx{0};
  /// Local slab extent owned by this rank along axis 1.
  int local_ny{0};
  /// Local slab extent owned by this rank along axis 2.
  int local_nz{1};
  /// Global index corresponding to local index 0 along axis 0.
  int ox0{0};
  /// Global index corresponding to local index 0 along axis 1.
  int oy0{0};
  /// Global index corresponding to local index 0 along axis 2.
  int oz0{0};
  /// Global domain length along axis 0.
  double lx{1.0};
  /// Global domain length along axis 1.
  double ly{1.0};
  /// Global domain length along axis 2.
  double lz{1.0};
  /// Origin coordinate along axis 0.
  double x_origin{0.0};
  /// Origin coordinate along axis 1.
  double y_origin{0.0};
  /// Origin coordinate along axis 2.
  double z_origin{0.0};
  /// True for cell-centred sampling (`BoundaryGrid`); false for `SpectralGrid`.
  bool cell_centered{false};

  /**
   * \brief Grid spacing along axis 0.
   * \return `lx / nx` when `nx > 0`, otherwise `0.0`.
   */
  double dx() const noexcept {
    return nx > 0 ? lx / static_cast<double>(nx) : 0.0;
  }

  /**
   * \brief Grid spacing along axis 1.
   * \return `ly / ny` when `ny > 0`, otherwise `0.0`.
   */
  double dy() const noexcept {
    return ny > 0 ? ly / static_cast<double>(ny) : 0.0;
  }

  /**
   * \brief Grid spacing along axis 2.
   * \return `lz / nz` when `nz > 0`, otherwise `0.0`.
   */
  double dz() const noexcept {
    return nz > 0 ? lz / static_cast<double>(nz) : 0.0;
  }

  /**
   * \brief Physical x-coordinate of a global index.
   * \param global_i Global index along axis 0.
   * \return Physical coordinate along axis 0.
   */
  double x_at(int global_i) const noexcept {
    return x_origin +
           (static_cast<double>(global_i) + (cell_centered ? 0.5 : 0.0)) * dx();
  }

  /**
   * \brief Physical y-coordinate of a global index.
   * \param global_j Global index along axis 1.
   * \return Physical coordinate along axis 1.
   */
  double y_at(int global_j) const noexcept {
    return y_origin +
           (static_cast<double>(global_j) + (cell_centered ? 0.5 : 0.0)) * dy();
  }

  /**
   * \brief Physical z-coordinate of a global index.
   * \param global_k Global index along axis 2.
   * \return Physical coordinate along axis 2.
   */
  double z_at(int global_k) const noexcept {
    return z_origin +
           (static_cast<double>(global_k) + (cell_centered ? 0.5 : 0.0)) * dz();
  }

  /**
   * \brief Build geometry metadata from a periodic `SpectralGrid`.
   * \param grid     Global spectral grid supplying extents and domain lengths.
   * \param local_nx Local slab extent along axis 0.
   * \param local_ny Local slab extent along axis 1.
   * \param local_nz Local slab extent along axis 2.
   * \param ox0      Global index of local `i = 0`.
   * \param oy0      Global index of local `j = 0`.
   * \param oz0      Global index of local `k = 0`.
   * \return Vertex-sampled `CoefficientGrid` (`cell_centered = false`).
   * \throws std::invalid_argument If global extents/lengths are invalid or the
   *         local slab lies outside the global grid.
   */
  static CoefficientGrid from_spectral(const SpectralGrid& grid, int local_nx,
                                       int local_ny, int local_nz, int ox0,
                                       int oy0, int oz0);

  /**
   * \brief Build geometry metadata from a 2D cell-centred `BoundaryGrid`.
   *
   * Uses the row (physical) rank layout: all columns `[0, nx)` and rows
   * `[local_y0(), local_y0() + local_ny())`.
   *
   * \param grid Distributed cell-centred boundary grid.
   * \return Cell-centred 2D `CoefficientGrid` (`cell_centered = true`).
   */
  static CoefficientGrid from_boundary(const core::BoundaryGrid& grid);
};

/**
 * \brief Abstract base class for scalar fields evaluated on a `CoefficientGrid`.
 *
 * Analytic and expression coefficients execute directly in the residency of the
 * destination `Field<double>` (Host or Device). Host-only callbacks and voxel
 * sources evaluate on Host and copy cleanly into Device destinations when needed.
 */
class Coefficient {
 public:
  virtual ~Coefficient() = default;

  /**
   * \brief Evaluate this coefficient onto a local destination field.
   * \param grid Geometry and local-slab placement matching `out.shape3()`.
   * \param t    Evaluation time.
   * \param out  Destination field (Host or Device residency).
   * \throws std::invalid_argument On geometry/shape mismatch or non-finite time.
   */
  virtual void evaluate(const CoefficientGrid& grid, double t,
                        Field<double>& out) const = 0;

  /**
   * \brief Evaluate this coefficient at a single physical point.
   * \param x  Coordinate along axis 0.
   * \param y  Coordinate along axis 1.
   * \param z  Coordinate along axis 2.
   * \param Lx Global domain length along axis 0.
   * \param Ly Global domain length along axis 1.
   * \param Lz Global domain length along axis 2.
   * \param t  Evaluation time.
   * \return Scalar coefficient value at `(x, y, z, t)`.
   * \throws std::logic_error For grid-only coefficients without pointwise evaluation.
   */
  virtual double eval_point(double x, double y, double z, double Lx, double Ly,
                            double Lz, double t) const;
};

/**
 * \brief Spatially and temporally uniform scalar coefficient.
 */
class ConstantCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a constant coefficient.
   * \param value Constant finite scalar value.
   * \throws std::invalid_argument If `value` is not finite.
   */
  explicit ConstantCoefficient(double value);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

  /**
   * \brief Retrieve the constant value.
   * \return Stored constant scalar value.
   */
  double value() const noexcept { return value_; }

 private:
  double value_;
};

/**
 * \brief Host-callback scalar coefficient.
 *
 * Evaluates on Host; if the destination `Field<double>` is device-resident,
 * stages into a temporary Host field and copies to Device.
 */
class FunctionCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct from a time-dependent callback.
   * \param fn Callable taking `(x, y, z, t)` and returning a scalar value.
   * \throws std::invalid_argument If `fn` is empty.
   */
  explicit FunctionCoefficient(
      std::function<double(double x, double y, double z, double t)> fn);

  /**
   * \brief Construct from a time-independent callback.
   * \param fn Callable taking `(x, y, z)` and returning a scalar value.
   * \throws std::invalid_argument If `fn` is empty.
   */
  explicit FunctionCoefficient(
      std::function<double(double x, double y, double z)> fn);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  std::function<double(double, double, double, double)> fn_;
};

/**
 * \brief Compiled scalar expression coefficient running natively on Host and Device.
 *
 * Built-in variables bound automatically are:
 * \verbatim
 *   x, y, z, Lx, Ly, Lz, t
 * \endverbatim
 * followed by all parameter keys from `params`. Total variables may not exceed
 * `CompiledExpr::kMaxVars`.
 */
class ExprCoefficient final : public Coefficient {
 public:
  /**
   * \brief Compile a scalar expression with optional named numeric parameters.
   * \param formula Expression string parsed by `ScalarExpr::compile`.
   * \param params  Optional named double parameters bound at construction.
   * \throws std::invalid_argument On empty formula, duplicate variable names,
   *         or exceeding `CompiledExpr::kMaxVars`.
   */
  explicit ExprCoefficient(const std::string& formula,
                           const Parameters& params = {});

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  struct Impl;
  std::shared_ptr<const Impl> impl_;
};

/**
 * \brief Smooth 2D circular inclusion using a hyperbolic-tangent interface:
 * \verbatim
 *   r = sqrt((x - cx)^2 + (y - cy)^2)
 *   f = outside + (inside - outside) * 0.5 * (1 - tanh((r - radius) / width))
 * \endverbatim
 */
class TanhCircleCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a 2D tanh-circle coefficient.
   * \param cx      Circle centre along axis 0.
   * \param cy      Circle centre along axis 1.
   * \param radius  Circle radius (must be >= 0).
   * \param width   Diffuse interface width (must be > 0).
   * \param inside  Plateau value inside the circle.
   * \param outside Plateau value outside the circle.
   * \throws std::invalid_argument If any argument is non-finite, `radius < 0`,
   *         or `width <= 0`.
   */
  TanhCircleCoefficient(double cx, double cy, double radius, double width,
                        double inside = 1.0, double outside = 0.0);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  double cx_;
  double cy_;
  double radius_;
  double width_;
  double inside_;
  double outside_;
};

/**
 * \brief Smooth 3D spherical inclusion using a hyperbolic-tangent interface:
 * \verbatim
 *   r = sqrt((x - cx)^2 + (y - cy)^2 + (z - cz)^2)
 *   f = outside + (inside - outside) * 0.5 * (1 - tanh((r - radius) / width))
 * \endverbatim
 */
class TanhSphereCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a 3D tanh-sphere coefficient.
   * \param cx      Sphere centre along axis 0.
   * \param cy      Sphere centre along axis 1.
   * \param cz      Sphere centre along axis 2.
   * \param radius  Sphere radius (must be >= 0).
   * \param width   Diffuse interface width (must be > 0).
   * \param inside  Plateau value inside the sphere.
   * \param outside Plateau value outside the sphere.
   * \throws std::invalid_argument If any argument is non-finite, `radius < 0`,
   *         or `width <= 0`.
   */
  TanhSphereCoefficient(double cx, double cy, double cz, double radius,
                        double width, double inside = 1.0,
                        double outside = 0.0);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  double cx_;
  double cy_;
  double cz_;
  double radius_;
  double width_;
  double inside_;
  double outside_;
};

/**
 * \brief Smooth planar interface using a hyperbolic-tangent profile:
 * \verbatim
 *   s = dot(n_hat, (x, y, z)) - offset
 *   f = positive_side + (negative_side - positive_side) * 0.5 * (1 - tanh(s / width))
 * \endverbatim
 */
class TanhPlaneCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a tanh-plane coefficient.
   * \param nx            Normal component along axis 0.
   * \param ny            Normal component along axis 1.
   * \param nz            Normal component along axis 2.
   * \param offset        Signed distance offset along the normalized normal.
   * \param width         Diffuse interface width (must be > 0).
   * \param negative_side Plateau value where signed distance `s < 0`.
   * \param positive_side Plateau value where signed distance `s > 0`.
   * \throws std::invalid_argument If any argument is non-finite, `(nx, ny, nz)`
   *         has zero norm, or `width <= 0`.
   */
  TanhPlaneCoefficient(double nx, double ny, double nz, double offset,
                       double width, double negative_side = 1.0,
                       double positive_side = 0.0);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  double nx_;
  double ny_;
  double nz_;
  double offset_;
  double width_;
  double negative_side_;
  double positive_side_;
};

/**
 * \brief Deterministic, MPI-decomposition-independent pseudo-random noise.
 *
 * Uses the global index `(ox0 + i, oy0 + j, oz0 + k)` hash matching
 * `src/cli/main.cxx`:
 * \verbatim
 *   h = 0x9E3779B9u ^ (seed * 0x85EBCA6Bu)
 *   h ^= gi * 0x85EBCA6Bu; h ^= gj * 0xC2B2AE35u; h ^= gk * 0x27D4EB2Fu
 *   h *= 0x27D4EB2Fu; h ^= h >> 15
 *   u = double(h & 0xFFFFFFu) / 16777216.0
 *   f = mean + amplitude * (-1.0 + 2.0 * u)
 * \endverbatim
 * Grid-only: `eval_point()` throws `std::logic_error`.
 */
class NoiseCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a global-index hash noise coefficient.
   * \param mean      Mean value of the distribution.
   * \param amplitude Half-width of the uniform perturbation in `[-amplitude, +amplitude)`.
   * \param seed      Deterministic hash seed.
   * \throws std::invalid_argument If `mean` or `amplitude` is not finite.
   */
  NoiseCoefficient(double mean, double amplitude, unsigned seed = 12345u);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

 private:
  double mean_;
  double amplitude_;
  unsigned seed_;
};

/**
 * \brief Sinusoidal wave coefficient:
 * \verbatim
 *   f = mean + amplitude * sin(kx * x + ky * y + kz * z + phase)
 * \endverbatim
 */
class SineCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a sinusoidal coefficient.
   * \param mean      Constant offset.
   * \param amplitude Wave amplitude.
   * \param kx        Angular wavenumber along axis 0.
   * \param ky        Angular wavenumber along axis 1.
   * \param kz        Angular wavenumber along axis 2.
   * \param phase     Phase offset in radians.
   * \throws std::invalid_argument If any argument is not finite.
   */
  SineCoefficient(double mean, double amplitude, double kx, double ky,
                  double kz = 0.0, double phase = 0.0);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  double mean_;
  double amplitude_;
  double kx_;
  double ky_;
  double kz_;
  double phase_;
};

/**
 * \brief Affine spatial ramp coefficient:
 * \verbatim
 *   f = value0 + slope_x * x + slope_y * y + slope_z * z
 * \endverbatim
 */
class RampCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a linear ramp coefficient.
   * \param value0  Value at `(0, 0, 0)`.
   * \param slope_x Slope along axis 0.
   * \param slope_y Slope along axis 1.
   * \param slope_z Slope along axis 2.
   * \throws std::invalid_argument If any argument is not finite.
   */
  RampCoefficient(double value0, double slope_x, double slope_y = 0.0,
                  double slope_z = 0.0);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  double value0_;
  double slope_x_;
  double slope_y_;
  double slope_z_;
};

/**
 * \brief Pointwise maximum of one or more child coefficients.
 */
class UnionMaxCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a pointwise-max combinator.
   * \param children Non-empty vector of non-null child coefficients.
   * \throws std::invalid_argument If `children` is empty or contains a null pointer.
   */
  explicit UnionMaxCoefficient(
      std::vector<std::shared_ptr<const Coefficient>> children);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  std::vector<std::shared_ptr<const Coefficient>> children_;
};

/**
 * \brief Pointwise sum of child coefficients (empty sum evaluates to `0.0`).
 */
class SumCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a pointwise-sum combinator.
   * \param children Vector of non-null child coefficients.
   * \throws std::invalid_argument If any element of `children` is null.
   */
  explicit SumCoefficient(
      std::vector<std::shared_ptr<const Coefficient>> children);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  std::vector<std::shared_ptr<const Coefficient>> children_;
};

/**
 * \brief Threshold-masked selection between two coefficients:
 * \verbatim
 *   f = (base >= threshold) ? inside : outside
 * \endverbatim
 */
class MaskCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct a masked selector coefficient.
   * \param base      Mask indicator coefficient.
   * \param inside    Value selected where `base >= threshold`.
   * \param outside   Value selected where `base < threshold`.
   * \param threshold Threshold value comparing against `base`.
   * \throws std::invalid_argument If any child pointer is null or `threshold`
   *         is not finite.
   */
  MaskCoefficient(std::shared_ptr<const Coefficient> base,
                  std::shared_ptr<const Coefficient> inside,
                  std::shared_ptr<const Coefficient> outside,
                  double threshold = 0.5);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

  /// \copydoc Coefficient::eval_point
  double eval_point(double x, double y, double z, double Lx, double Ly,
                    double Lz, double t) const override;

 private:
  std::shared_ptr<const Coefficient> base_;
  std::shared_ptr<const Coefficient> inside_;
  std::shared_ptr<const Coefficient> outside_;
  double threshold_;
};

/**
 * \brief Grid-only coefficient backed by a pre-populated local `Field<double>`.
 *
 * Grid-only: `eval_point()` throws `std::logic_error`. Copies transparently
 * across Host and Device residencies via `Field::copy_from`.
 */
class VoxelCoefficient final : public Coefficient {
 public:
  /**
   * \brief Construct from a shared local field slab.
   * \param local_values Non-null field holding local slab values.
   * \throws std::invalid_argument If `local_values` is null.
   */
  explicit VoxelCoefficient(std::shared_ptr<const Field<double>> local_values);

  /// \copydoc Coefficient::evaluate
  void evaluate(const CoefficientGrid& grid, double t,
                Field<double>& out) const override;

 private:
  std::shared_ptr<const Field<double>> local_values_;
};

}  // namespace alouette
