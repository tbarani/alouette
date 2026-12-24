// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ThermalCell.h
 * \brief The M4 solver: the steady scalar cell problem
 *        `div( lambda(x) (grad theta + E) ) = 0` on a periodic voxel grid.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Anderson.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/thermal/GreenOperator.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

namespace alouette {
namespace detail { class CellFft; }
namespace homogenization {
namespace thermal {

/**
 * \brief The face-conductance rule for the bond network.
 *
 * HarmonicMean is the derived rule (design note 3(b)): it makes the
 * voxel-aligned laminate's series limit exact. ArithmeticMean exists only
 * as the m4.laminate_teeth negative control -- the same derivation
 * rejects it.
 */
enum class FaceRule { HarmonicMean, ArithmeticMean };

/**
 * \brief The M4 solver: the steady scalar cell problem
 *        `div( lambda(x) (grad theta + E) ) = 0` on a periodic voxel grid.
 *
 * The driver owns its own FFT backend (as the integrator does), the
 * iteration is the direct Lippmann-Schwinger fixed point in gradient form,
 * accelerated by core::Anderson, with Willot's eta_1 (L2 form) as the
 * convergence monitor. The conventions and the iteration order are in the
 * file header above and in docs/DESIGN_M4_HOMOGENIZATION.md.
 */
class ThermalCell {
 public:
  /**
   * \brief Construct the cell solver.
   *
   * \param grid           The spectral grid (caller-owned, read-only: the
   *                       global extents are taken from it; the slab layout
   *                       is derived from the backend's inbox, which is the
   *                       only authority on it).
   * \param mpi_comm       The MPI communicator (opaque void*).
   * \param lambda_voxels  The voxel conductivity field (per-cell).
   * \param kind           Which Green operator (default WillotFD).
   * \param face_rule      Which face-conductance rule (default HarmonicMean).
   * \param lambda_ref     The reference conductivity; pass NaN to use the
   *                       midpoint of the field's extremes (Willot eq. 12).
   * \param use_anderson   Mix with AA(m) on the fixed-point residual.
   * \param fft_kind       Which FFT the backend implements (docs/DESIGN_R2C.md
   *                       A5): `FftKind::R2C` (the default, the Hermitian half
   *                       spectrum along x, spectral buffers `Nx/2+1` wide)
   *                       or `FftKind::C2C` (the full complex spectrum).
   *                       It changes only the transform and the spectral
   *                       buffer sizing; the fixed point, the operator and
   *                       the physics are identical.
   * \param execution      Host by default; CUDA keeps the iterate and Anderson history on device.
   * \param transport      Distributed CUDA transpose transport.
   * \throws std::invalid_argument On non-positive extents, on a non-finite
   *         explicit lambda_ref, or on a lambda_voxels voxel that is not
   *         positive and finite. The
   *         voxel refusal (A05 of the 2026-11-09 audit) is decided from
   *         THIS rank's data and coordinated through
   *         core::collectiveFailure: every rank throws the first failing
   *         rank's message. It applies with an explicit lambda_ref too.
   * \throws std::runtime_error On a lambda_voxels slab mismatch: the check
   *         reads THIS rank's extents, so the refusal is coordinated through
   *         core::collectiveFailure before the first reduction: every rank
   *         throws the first failing rank's message (house rule 9, the
   *         2026-11-09 audit A03).
   */
  ThermalCell(const SpectralGrid& grid, void* mpi_comm,
              const Field<double>& lambda_voxels,
              GreenOperatorKind kind = GreenOperatorKind::WillotFD,
              FaceRule face_rule = FaceRule::HarmonicMean,
              double lambda_ref = std::numeric_limits<double>::quiet_NaN(),
              bool use_anderson = true,
              FftKind fft_kind = FftKind::R2C,
              ExecutionKind execution = ExecutionKind::Host,
              CudaTransport transport = CudaTransport::Staged);

  /**
   * \brief Construct the cell solver with an anisotropic conductivity tensor.
   *
   * Accepts 3 components `(xx, yy, xy)` or 6 components `(xx, yy, zz, xy, xz, yz)`
   * in 2D (`Nz == 1`), and 6 components `(xx, yy, zz, xy, xz, yz)` in 3D.
   * Evaluates \verbatim J_i = sum_j K_{ij} eps_j \endverbatim and
   * \verbatim P_i = J_i - lambda0 eps_i \endverbatim pointwise at voxel centers.
   *
   * \param grid         The spectral grid.
   * \param mpi_comm     The MPI communicator (opaque void*).
   * \param kappa_tensor Per-voxel symmetric positive-definite conductivity tensor
   *                     components on this rank's slab.
   * \param kind         Which Green operator (default WillotFD).
   * \param lambda_ref   Reference conductivity; NaN uses
   *                     \verbatim 0.5 * (global_min_eig + global_max_eig) \endverbatim.
   * \param use_anderson Mix with AA(m) on the fixed-point residual.
   * \param fft_kind     Which FFT the backend implements (`R2C` or `C2C`).
   * \param execution    Host by default; CUDA keeps state and Anderson history on device.
   * \param transport    Distributed CUDA transpose transport.
   * \throws std::invalid_argument On invalid extents/communicator, invalid component
   *         count, slab shape mismatch, non-finite or non-SPD tensor voxel, or
   *         non-positive/non-finite `lambda_ref`.
   */
  ThermalCell(const SpectralGrid& grid, void* mpi_comm,
              const std::vector<Field<double>>& kappa_tensor,
              GreenOperatorKind kind = GreenOperatorKind::WillotFD,
              double lambda_ref = std::numeric_limits<double>::quiet_NaN(),
              bool use_anderson = true,
              FftKind fft_kind = FftKind::R2C,
              ExecutionKind execution = ExecutionKind::Host,
              CudaTransport transport = CudaTransport::Staged);
  ~ThermalCell();
  /// Transfer ownership of the cell workspace.
  ThermalCell(ThermalCell&&) noexcept;
  /// \brief Replace the workspace by moving another cell.
  /// \return This cell.
  ThermalCell& operator=(ThermalCell&&) noexcept;

  /// The dimensionality (2 or 3).
  int d() const;

  /**
   * \brief The operator kind actually assembled.
   * \return WillotFD or Classical.
   */
  GreenOperatorKind kind() const { return kind_; }

  /**
   * \brief The reference conductivity actually used.
   * \return lambda0 (the midpoint of the field's extremes unless pinned).
   */
  double lambda0() const { return lambda0_; }

  /**
   * \brief Set the applied macroscopic gradient E (a unit load, v1).
   *
   * v1 accepts only unit loads: exactly one component equal to 1.0, the
   * others 0.0. The effective-conductivity column written by the next
   * solve() is indexed by that component (see effective()). Resets the
   * iterate to eps = E and the Anderson history.
   *
   * \param E The applied gradient; a unit vector along one axis.
   * \throws std::invalid_argument If E is not a unit load (v1 scope: the
   *         checks apply unit loads; a general E needs the apparent
   *         conductivity, which is not what the checks pin).
   */
  void setAppliedGradient(const std::array<double, 3>& E);

  /**
   * \brief Set an arbitrary macroscopic gradient for full-field (coupled)
   *        solves, optionally warm-starting from the current iterate.
   *
   * After this call `effective()` is not meaningful (the load is not a unit
   * load); read `meanCurrent()` or `flux()` instead.
   *
   * \param E             Macroscopic gradient (entries `>= d()` must be 0).
   * \param reset_iterate If true, resets `eps = E`; if false, warm-starts
   *                      from the existing iterate. The Anderson history is
   *                      cleared either way.
   * \throws std::invalid_argument If any entry is non-finite or an inactive
   *         axis is non-zero.
   */
  void setMacroGradient(const std::array<double, 3>& E,
                        bool reset_iterate = true);

  /**
   * \brief Replace the voxel conductivity and refresh the face conductances
   *        and the Green operator without rebuilding the FFT backend.
   *
   * Scalar cells only. Clears the Anderson history.
   *
   * \param lambda_voxels New positive, finite conductivity on this rank's slab.
   * \param lambda_ref    Reference conductivity; NaN recomputes the global
   *                      midpoint of @p lambda_voxels.
   * \throws std::invalid_argument On an anisotropic cell, a slab mismatch, a
   *         non-physical voxel, or a non-positive/non-finite reference
   *         (rank-local refusals are coordinated collectively).
   */
  void updateConductivity(
      const Field<double>& lambda_voxels,
      double lambda_ref = std::numeric_limits<double>::quiet_NaN());

  /**
   * \brief Inclusive global low corner of this rank's real-space slab.
   * \return `{ox0, oy0, oz0}` from the FFT backend inbox.
   */
  std::array<int, 3> localLow() const;

  /**
   * \brief Inclusive global high corner of this rank's real-space slab.
   * \return `{ox0 + nx - 1, oy0 + ny - 1, oz0 + nz - 1}`.
   */
  std::array<int, 3> localHigh() const;

  /**
   * \brief The local heat-flux component of the current iterate.
   *
   * Scalar cells: `J_axis = lambda_face_axis * eps_axis`; anisotropic cells:
   * `J_axis = sum_j K_{axis j} eps_j`.
   *
   * \param axis The flux axis (0 .. d() - 1).
   * \return A host-resident Field holding the flux on this rank's slab.
   * \throws std::invalid_argument If the axis is out of range.
   */
  Field<double> flux(int axis) const;

  /**
   * \brief Run the fixed-point iteration to tolerance.
   *
   * The monitor `eta` measures the divergence of the flux ONLY. It is
   * evaluated before the projection (the k = 0 mean pin) has acted, so a
   * caller-seeded iterate that is divergence-free but carries a wrong mean
   * or a curl-incompatible mode can satisfy it. The convergence exit is
   * therefore permitted only from the first PROJECTED iterate: a genuinely
   * converged seed costs one extra iteration, and the converged answer is
   * unchanged (the 2026-11-09 audit, A01).
   *
   * \param max_iter  Maximum outer iterations.
   * \param eta_tol   Convergence tolerance on the monitor eta (inverse length;
   *                  see the design note's section 3(c)).
   * \return true if the monitor reached eta_tol within max_iter, from a
   *         projected iterate.
   */
  bool solve(int max_iter, double eta_tol);

  /**
   * \brief Number of outer iterations actually run (after the last solve()).
   * \return The iteration count.
   */
  int iterations() const { return iterations_; }

  /**
   * \brief Last monitored eta (after the last solve()).
   *
   * The monitor is measured BEFORE the last projection step. On the
   * non-converged (budget-exhausted) return it is therefore NOT the residual
   * of the field `solve()` returns: it is only ever valid for the iterate
   * it measured. The reported lambda* and mean current DO describe the
   * returned field (the 2026-11-09 audit, A02).
   *
   * \return The convergence monitor's final value.
   */
  double residual() const { return residual_; }

  /**
   * \brief The effective-conductivity entry `lambda*_{ij} = <J_i^(j)>` for
   *        the load `E = e_j` of the most recent solve().
   *
   * solve() writes ONE column: for the applied unit load along axis j,
   * every row i of column j is filled with `<J_i>`. The caller fills the
   * full matrix by sweeping j = 0..d-1 (setAppliedGradient, solve,
   * read). Entries in other columns hold whatever an earlier solve left
   * there -- stale by design; the sweep overwrites each column.
   *
   * Only meaningful after a successful solve().
   *
   * \param i The flux axis (the row).
   * \param j The load axis (the column; must match the last applied load).
   * \return The stored `lambda*_{ij}`.
   */
  double effective(int i, int j) const { return lambda_star_[i * 3 + j]; }

  /**
   * \brief The mean current `<J_i>` (global mean over the cell, per axis).
   *
   * Available after solve() for diagnostics.
   *
   * \param axis The flux axis (0 .. d() - 1).
   * \return The globally-reduced mean current along that axis.
   */
  double meanCurrent(int axis) const { return mean_current_[axis]; }

  /// The iterate (the gradient field) along one axis, read-only.
  const Field<double>& gradient(int axis) const;

  /**
   * \brief Non-const access to the iterate along one axis, for initial
   *        conditions.
   *
   * The check fixtures deliberately start from a NOISY iterate so a
   * solve must CONVERGE to the answer rather than start on it: the
   * parallel laminate's exact solution is eps = E, so a clean start
   * sits on the answer and the check would pass vacuously
   * (docs/DESIGN_M4_HOMOGENIZATION.md section 6, the laminate row).
   * Write the initial condition BEFORE solve().
   */
  Field<double>& gradient(int axis);

 private:
  // ---- construction-time state ----
  void* mpi_comm_;
  int d_;
  GreenOperatorKind kind_;
  FaceRule face_rule_;
  double lambda0_;
  /// Physical box lengths (kept to rebuild the Green operator).
  double Lx_, Ly_, Lz_;
  std::array<double, 3> E_;
  /// The axis of the applied unit load (-1 before setAppliedGradient).
  int applied_j_ = -1;
  int nx_, ny_, nz_;
  /// The SPECTRAL buffer extents (the backend's outbox: equal to the real
  /// extents for c2c, `Nx/2+1` along x for r2c). Every complex field is
  /// sized from these, every real field from nx_/ny_/nz_.
  int sx_, sy_, sz_;
  int Nx_, Ny_, Nz_;
  int n_ranks_;
  int my_rank_;
  std::array<bool, 3> axis_is_split_{false, false, false};
  std::array<int, 3> neighbor_plus_{-1, -1, -1};
  std::array<int, 3> neighbor_minus_{-1, -1, -1};
  bool is_anisotropic_ = false;

  std::unique_ptr<detail::CellFft> fft_;

  // The Green operator (owns the d^2 symbol fields and d residual fields).
  std::unique_ptr<GreenOperator> green_op_;

  // Per-axis face conductances (real, local slab; scalar mode).
  std::vector<Field<double>> lambda_face_;

  // Owned per-voxel symmetric conductivity tensor components (anisotropic mode):
  // 2D stores 3 components (xx, yy, xy); 3D stores 6 components (xx, yy, zz, xy, xz, yz).
  std::vector<Field<double>> kappa_tensor_;

  // The real-space polarisation P = (lambda_face - lambda0) . eps, per
  // axis. Assembled once per iteration (pointwise), then transformed.
  std::vector<Field<double>> P_;

  // The iterate (real, local slab) -- one per axis.
  std::vector<Field<double>> eps_;

  // Persistent spectral state: eps_hat_ (one per axis), P_hat_ (one per axis).
  // Sized from the backend's OUTBOX (docs/DESIGN_R2C.md A3): `Nx/2+1` wide
  // under an r2c transform, the real extents under c2c.
  std::vector<Field<std::complex<double>>> eps_hat_;
  std::vector<Field<std::complex<double>>> P_hat_;

  // The inverse writes its result into the iterate directly (real); the
  // former `in_cplx_` forward-embedding staging slot is gone with
  // `FftBackend::forward(double*, complex*)` (docs/DESIGN_R2C.md D3).

  // Anderson (optional).
  std::unique_ptr<alouette::core::Anderson> anderson_;
  // The proposed next iterate (g(x)) when Anderson is on: a scratch real
  // field per axis.
  std::vector<Field<double>> g_eps_;
  // The fixed-point residual f = g(x) - x per axis (Anderson's LS input;
  // NOT the convergence monitor -- that is the double `residual_` in the
  // post-solve state, returned by residual()). Renamed from `residual_`
  // after the name collided with the monitor's member (caught by the
  // m4.laminate_2d fixer's syntax check before anything ever
  // compiled against this header).
  std::vector<Field<double>> fp_residual_;

  // ---- post-solve state ----
  int iterations_ = 0;
  double residual_ = 0.0;
  double lambda_star_[9] = {0};
  double mean_current_[3] = {0};

  // Helpers.
  void computeFaces(const Field<double>& voxels);         // construction-time
  void assemblePolarisation();                           // per-iteration
  void applyOperatorWithEMode();                      // per-iteration
  void runFftPair();                                    // per-iteration
  void computeLambdaStarAndMeanCurrent();            // post-solve
  void localCurrentSums(double* out) const;
  std::array<double, 3> meanCurrents() const;
};

}  // namespace thermal
}  // namespace homogenization
}  // namespace alouette
