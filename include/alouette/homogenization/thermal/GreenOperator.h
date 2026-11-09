// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file GreenOperator.h
 * \brief The Green-operator symbol assembler for the steady scalar cell
 *        problem (M4).
 * \author Tommaso Barani
 *
 * The operator is precomputed as a dense d x d grid of LOCAL-slab complex
 * Fields, one pair (i, j) per mode. The same pattern the integrator uses
 * for `Lhat_` and `Phat_` (StabilizedSemiImplicit). Each entry is built from
 * the GLOBAL wave numbers on the slab, so the M2 offset rule ("a rank
 * holding local j owns global mode oy0 + j") is respected -- a local-only
 * symbol collapses the operator to k = 0 at np = Ny.
 *
 * The two operators supported are
 *
 *   WillotFD  -- the discrete Green operator of Willot 2014, the exact
 *                inverse of the 5-point (2D) / 7-point (3D) FD scheme:
 *                G_ij(q) = (k_i k_j*) / (lambda0 ksq(q)) ,
 *                k_i = 2i sin(q_i h/2)/h * exp(+i q_i h/2) (forward diff),
 *                k_j* = -2i sin(q_j h/2)/h * exp(-i q_j h/2) (backward),
 *                ksq(q) = sum_m 4 sin^2(q_m h/2)/h_m^2.
 *                PHYSICAL units (the 1/h is kept so eps is a physical
 *                gradient and lambda* comes out in physical units -- D6).
 *
 *   Classical -- the Moulinec-Suquet continuous operator:
 *                G_ij(q) = q_i q_j / (lambda0 |q|^2) (real, symmetric).
 *                KEPT BEHIND A SWITCH as the documented negative control.
 *
 * The residual monitor (the backward divergence of J, evaluated with the
 * SAME physical backward symbols as the operator) is INDEPENDENT of the
 * operator choice -- the convergence test is the discrete equilibrium, not
 * the choice of solver -- so the negative control flips only the Green
 * operator symbols, not the monitor. That is what makes the contrast-1e4
 * gate a real test of the operator.
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"

#include <array>
#include <vector>

namespace alouette {
namespace homogenization {
namespace thermal {

/**
 * \brief Which Green operator the cell solve inverts.
 *
 * WillotFD is the default (the exact inverse of the 5/7-point scheme, so
 * the fixed point IS the discrete network); Classical is the
 * Moulinec-Suquet continuous operator, retained behind the switch as the
 * documented negative control (its contrast-1e4 pathology is a gate).
 */
enum class GreenOperatorKind { WillotFD, Classical };

/**
 * \brief The Green-operator symbol assembler for the steady scalar cell
 *        problem.
 *
 * Owns the precomputed per-mode symbol fields over the local slab (one
 * complex Field per (i, j) operator entry plus one per axis for the
 * residual monitor) and applies them to spectral buffers. The conventions
 * (physical units throughout, the k = 0 guard) are in the file header.
 */
class GreenOperator {
 public:
  /**
   * \brief Precompute the operator symbols over the local slab.
   *
   * The local extents (nx, ny, nz) are the backend's inbox/outbox shape
   * (c2c: same shape). The grid carries the global offsets and the
   * physical wave-number tables; the symbols read them at every mode.
   *
   * \param nx        Local SPECTRAL buffer extent along axis 0 (the
   *                  backend's outbox: `Nx` for c2c, `Nx/2+1` for r2c).
   * \param ny        Local spectral buffer extent along axis 1.
   * \param nz        Local spectral buffer extent along axis 2.
   * \param grid      The grid (carries Nx/Ny/Nz, Lx/Ly/Lz, kx/ky/kz, and
   *                 the offsets ox0/oy0/oz0 set from the backend's OUTBOX
   *                 low corner -- x is never split, so it equals the inbox
   *                 one on every rank).
   * \param d         Number of axes (2 for 2D, 3 for 3D).
   * \param kind      Which operator to assemble.
   * \param lambda0   The reference conductivity.
   * \param half_axis Which axis carries the Hermitian half spectrum
   *                  (`FftBackend::half_axis()`: -1 for the full c2c
   *                  spectrum, 0 for the r2c half along x). It selects the
   *                  weights of the residual-monitor L2 sum only; the
   *                  operator symbols are the same either way.
   * \throws std::invalid_argument On non-positive local extents, on
   *         d not in {2, 3}, on a grid with non-positive global extents,
   *         on half_axis not in {-1, 0}, or on lambda0 not positive and
   *         finite.
   */
  GreenOperator(int nx, int ny, int nz, const SpectralGrid& grid, int d,
                GreenOperatorKind kind, double lambda0, int half_axis = -1);

  /**
   * \brief The operator kind actually assembled.
   * \return WillotFD or Classical.
   */
  GreenOperatorKind kind() const { return kind_; }
  /**
   * \brief The reference conductivity the symbols were built with.
   * \return lambda0.
   */
  double lambda0() const { return lambda0_; }
  /**
   * \brief The dimensionality.
   * \return 2 for a 2D cell, 3 for 3D.
   */
  int d() const { return d_; }

  /**
   * \brief Local slab extents (for buffer sizing by the driver).
   * \return The local extent along axis 0.
   */
  int nx() const { return sym_op_[0][0].extent(0); }
  /**
   * \brief Local slab extents (for buffer sizing by the driver).
   * \return The local extent along axis 1.
   */
  int ny() const { return sym_op_[0][0].extent(1); }
  /**
   * \brief Local slab extents (for buffer sizing by the driver).
   * \return The local extent along axis 2.
   */
  int nz() const { return sym_op_[0][0].extent(2); }

  /**
   * \brief Apply the Green operator to a set of d spectral polarisation
   *        fields: eps_corr_hat_i = - sum_j sym_op_[i][j] * P_hat_j .
   *
   * The k = 0 mode is naturally zero (ksq(0) = 0 divides the symbol to
   * 0; we set it explicitly to 0 to avoid 0 / 0). The driver injects the
   * applied-gradient E-mode at k = 0 AFTER this call.
   *
   * \param P_hat         The d polarisation spectral fields (unchanged).
   * \param eps_corr_hat  OUT: the d correction spectral fields (overwritten).
   */
  void apply_operator(const std::vector<Field<std::complex<double>>>& P_hat,
                      std::vector<Field<std::complex<double>>>& eps_corr_hat) const;

  /**
   * \brief Accumulate the LOCAL sum of |r_hat|^2 where
   *        r_hat = sum_i R_sym_[i] * (lambda0 * eps_hat_i + P_hat_i) ,
   *        with R_sym_ the PHYSICAL backward-difference symbols
   *        (-2 sin^2(pi n/N) - i sin(2 pi n/N), per axis, each carrying
   *        its own 1/h). At h = 1 these coincide with Willot 2014's
   *        dimensionless phases; on an anisotropic grid only this form
   *        is a divergence (the h-scaled form does not vanish at the
   *        fixed point -- measured; see the file header).
   *
   * The L2 norm of the convergence monitor is then
   *   eta = sqrt(Sum_q |r_hat|^2) / (N_cells * ||`<J>`||_2) ,
   * a dimensionless number (Parseval under the unnormalised forward
   * transform: Sum_x |r|^2 = (1/N) Sum_q |r_hat|^2). The caller does the
   * Allreduce over the local sum and the normalisation.
   *
   * HERMITIAN WEIGHTS (docs/DESIGN_R2C.md A4): when `half_axis()` is 0 the
   * spectrum is the Hermitian half along x, so a full-spectrum sum is the
   * stored sum with weight 1 on the self-conjugate modes (`gx = 0`, and
   * `gx = Nx/2` for even `Nx`) and weight 2 on every other STORED mode --
   * per MODE, applied once to `|r_hat|^2`. For c2c every weight is 1 and
   * the sum is byte-identical to the pre-r2c form. The normalisation's
   * `N_cells` stays the REAL `Nx*Ny*Nz`.
   *
   * \param eps_hat  The d current-iterate spectral fields.
   * \param P_hat    The d polarisation spectral fields.
   * \return The local sum of |r_hat|^2 (double; needs MPI_Allreduce).
   */
  double residual_norm2_local(
      const std::vector<Field<std::complex<double>>>& eps_hat,
      const std::vector<Field<std::complex<double>>>& P_hat) const;

 private:
  GreenOperatorKind kind_;
  double lambda0_;
  int d_;
  /// The Hermitian half-spectrum axis from `FftBackend::half_axis()`
  /// (-1 c2c, 0 r2c along x); selects the residual sum's mode weights.
  int half_axis_;
  /// The GLOBAL x index of the local spectral mode i = 0 (the outbox low
  /// corner's x; 0 under the D2 invariant, read rather than assumed) and the
  /// GLOBAL x extent (the Nyquist index `Nx/2`). Both only feed the residual
  /// monitor's Hermitian weights.
  int off_x_;
  int nx_global_;
  // The operator: sym_op_[i][j] is a Field<complex> over the local SPECTRAL
  // buffer (outbox), G_ij(q) at the local mode index, GLOBAL wave number.
  std::vector<std::vector<Field<std::complex<double>>>> sym_op_;
  // The PHYSICAL backward-difference symbol per axis (residual monitor; the
  // same 1/h scaling as the operator's symbols, so the monitor is a true
  // divergence on anisotropic grids too). Same shape as a spectral buffer.
  std::vector<Field<std::complex<double>>> sym_res_;
};

}  // namespace thermal
}  // namespace homogenization
}  // namespace alouette
