// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file GreenOperator.h
 * \brief The tensor Green-operator symbol evaluator for the M5 steady
 *        elastic cell problem.
 * \author Tommaso Barani
 *
 * The operator is the tensor continuation of M4's scalar one
 * (thermal/GreenOperator.h): Willot 2015's general modified operator —
 * with ONE RECORDED DEVIATION from the printed eq. (24). The operator that
 * inverts the discrete scheme (his eq. 19) is
 *
 *   G'_ij,kl(q) = { k_i [ k*_m C0_mj,kn k_n ]^{-1} k*_l }_sym ,
 *
 * with the BACKWARD symbol on the stress slot and the forward one on the
 * displacement slot, exactly as eq. (19) assigns them (k* on sigma, k on u).
 * The paper prints the bracket as [k_m C0_mj,kn k*_n] -- the TRANSPOSE of
 * the acoustic tensor the discrete equilibrium produces (they coincide at
 * lambda0 == mu0, at real-symbol modes, and on 1D-support fields; the
 * paper's own nu = 0.25 3D fixtures have lambda == mu exactly, so its 3D
 * measurements are blind to the difference -- oracle-verified 2026-10-17,
 * with the equilibrium residual as the referee: the corrected assembly
 * 4.9e-16, the printed one 8.3e-2). The implemented acoustic tensor is
 * A_ik = k*_j C0_ij,kl k_l (Hermitian, NOT symmetric for complex k).
 * The kinds differ ONLY in the symbol table (note D2):
 *
 *   WillotHEX1 -- the forward-and-backward scheme, k_i = e^{i q_i h} - 1
 *                 (Willot's W scheme, his eq. 21): the exact inverse of
 *                 the discrete scheme, the direct continuation of the
 *                 gated M4 scalar operator (note section 3(a)). Its
 *                 symbol is REAL at q_i = pi, so no Nyquist convention
 *                 is needed (Willot's eq. 27).
 *   Continuum  -- the classical Moulinec-Suquet operator, k_i = i q_i
 *                 (his eq. 8), the NEGATIVE CONTROL. Per his eqs. (13)-(14)
 *                 it carries a declared Nyquist convention: at any mode
 *                 with a q_i = pi component (even global N), the operator
 *                 is replaced by the reference compliance (C0)^{-1} -- his
 *                 own measured choice, with the symmetrisation (eq. 15)
 *                 recorded as measured-inferior (note section 3(c)). A
 *                 control with an undeclared convention is not a control.
 *                 The compliance is the STORED-CONVENTION inverse of the
 *                 6x6 reference stiffness (the normal block lambda0, the
 *                 SHEAR DIAGONAL 2*mu0, the true-component storage), and
 *                 every convention (the 1/(2 mu0) shear entries included)
 *                 carries by construction. It is computed per application
 *                 on the affected modes (the frozen private surface carries
 *                 no cache; the cost is confined to the control's Nyquist
 *                 modes and the value is deterministic).
 *
 * PHYSICAL units throughout (M4's D6 amendment): the 1/h is kept in the
 * symbols so eps is a physical strain and C* comes out in physical units.
 *
 * The symbols are computed ON THE FLY at each application (note section
 * 3(h)): a stored 6x6 complex table would be ~9.7 GB at 256^3, while the
 * per-mode assembly is a 3x3 inverse plus a fixed contraction -- noise
 * against the transforms. This also removes M4's precompute entirely;
 * under the voxel-centered constitutive sampling (note section 3(b), v3)
 * the tensor path needs no face precompute and no halo exchange at all.
 *
 * The k = 0 mode maps to zero (the driver injects the applied mean strain
 * there; `<eps> = E` holds by construction, note section 2). The global-mode
 * rule of M2 applies: a rank holding local index li owns global mode
 * grid.ox0 + li -- a local-only symbol collapses the operator to k = 0 at
 * np = N, the single most dangerous M2 bug class.
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"

#include <array>
#include <vector>

namespace alouette {
namespace homogenization {
namespace mechanics {

/**
 * \brief Which Green operator the cell solve inverts.
 *
 * WillotHEX1 is the default (the exact inverse of the discrete scheme, so
 * the fixed point IS the discrete problem); Continuum is the classical
 * Moulinec-Suquet operator, retained behind the switch as the documented
 * negative control (its ringing and contrast-1e4 pathology are gates).
 */
enum class GreenOperatorKind { WillotHEX1, Continuum };

/// The number of symmetric components (the TFEL order; LocalLaw.h).
inline constexpr int kSymComponents = 6;

/**
 * \brief The tensor Green-operator symbol evaluator.
 *
 * Stateless beyond its configuration: the symbols are evaluated on the
 * fly at apply time from the grid's physical wave-number tables and the
 * global-mode offsets. Owns nothing per mode (see the file header for the
 * memory argument).
 */
class GreenOperator {
 public:
  /**
   * \brief Configure the operator.
   *
   * \param nx, ny, nz  The LOCAL SPECTRAL buffer extents (the backend's
   *                   outbox: the real extents for c2c, `Nx/2+1` along x
   *                   for r2c).
   * \param grid        The spectral grid (carries Nx/Ny/Nz, Lx/Ly/Lz, the
   *                   physical wave-number tables and the offsets
   *                   ox0/oy0/oz0 set from the backend's OUTBOX low
   *                   corner -- x is never split, so it equals the inbox
   *                   one on every rank).
   * \param d           The dimensionality (2 or 3).
   * \param kind        Which operator.
   * \param lambda0     The reference first Lamé coefficient (C0 isotropic).
   * \param mu0         The reference shear modulus.
   * \param half_axis   Which axis carries the Hermitian half spectrum
   *                    (`FftBackend::half_axis()`: -1 for the full c2c
   *                    spectrum, 0 for the r2c half along x). It selects
   *                    the residual-monitor L2 sum's mode weights only.
   * \throws std::invalid_argument On non-positive local extents, on d not
   *         in {2, 3}, on half_axis not in {-1, 0}, on a grid with
   *         non-positive global extents, or on non-positive/non-finite
   *         lambda0 or mu0.
   */
  GreenOperator(int nx, int ny, int nz, const SpectralGrid& grid, int d,
                GreenOperatorKind kind, double lambda0, double mu0,
                int half_axis = -1);

  /**
   * \brief The operator kind.
   * \return WillotHEX1 or Continuum.
   */
  GreenOperatorKind kind() const { return kind_; }
  /**
   * \brief The reference Lamé coefficients the symbols use.
   * \return lambda0.
   */
  double lambda0() const { return lambda0_; }
  /**
   * \brief The reference Lamé coefficients the symbols use.
   * \return mu0.
   */
  double mu0() const { return mu0_; }
  /**
   * \brief The dimensionality.
   * \return 2 for a 2D cell, 3 for 3D.
   */
  int d() const { return d_; }

  /**
   * \brief Apply the operator to the spectral polarisation, per mode, by
   *        ASSEMBLING THROUGH THE DISPLACEMENT (the structural route -- no
   *        stored-contraction bookkeeping to get wrong):
   *
   *          b_i = sum_j k*_j tau_hat_ij    -- each stored shear
   *                component (p,q), p != q, contributes to BOTH b_p
   *                (with k*_q) and b_q (with k*_p): the off-diagonal tau
   *                enters the equilibrium through two rows, a diagonal
   *                one through one.
   *          u   = -A^{-1} b                (the file header's acoustic
   *                tensor; Hermitian, NOT symmetric for complex k)
   *          eps_corr_hat_(ij) = ( k_i u_j + k_j u_i ) / 2
   *
   *        Equivalently, a stored 6x6 operator would DOUBLE the
   *        off-diagonal input columns relative to the naive (1/4)-form
   *        contraction: the full 9-pair contraction counts every
   *        off-diagonal pair twice (tau is minor-symmetric), so the naive
   *        stored form is WRONG BY 2X ON EVERY SHEAR COLUMN
   *        (oracle-verified 2026-10-17, equilibrium residual 0.43 vs
   *        4.9e-16 for the structural route; the naive form still
   *        converges, looks plausible, and corrupts every C*).
   *
   * The k = 0 mode maps to ZERO (documented; the driver injects the
   * applied mean strain there after this call). The 6-component order is
   * TFEL's with true shear components.
   *
   * \param tau_hat       The 6 polarisation spectral fields (unchanged).
   * \param eps_corr_hat  OUT: the 6 correction spectral fields
   *                      (overwritten).
   */
  void apply_operator(
      const std::vector<Field<std::complex<double>>>& tau_hat,
      std::vector<Field<std::complex<double>>>& eps_corr_hat) const;

  /**
   * \brief Evaluate the per-mode 6x6 strain Green symbol at a global wave
   *        number (read-only; the Newton driver's input, note D13).
   *
   * The SAME symbol table apply_operator uses (kind-dependent: WillotHEX1
   * or the Continuum control), so the Newton system the caller assembles
   * is consistent with the operator that defines the fixed point. The
   * caller builds (I + G_hat(k) (K - C0)) delta = -F_hat per mode itself.
   * Row-major in the TFEL TRUE-shear component order, out[a*6+b]; the
   * k = 0 mode maps to ZERO (the driver injects the load there).
   *
   * \param gi, gj, gk  The GLOBAL wave-number indices (the local index
   *                    PLUS the rank's offset -- a local-only index
   *                    collapses to k = 0, the m2 lesson; ask the solver
   *                    for the offsets).
   * \param out         OUT: the 36 complex symbol entries.
   */
  void symbol(int gi, int gj, int gk, std::complex<double> out[36]) const;

  /**
   * \brief Accumulate the LOCAL sum of |r_hat|^2, where
   *        r_i(q) = sum_j k*_j ( tau_hat_ij + (C0:eps_hat)_ij )
   *        is the spectral stress divergence — i runs over ALL THREE
   *        FORCE ROWS always (the x3 row IS the anti-plane equilibrium,
   *        live in 2D generalized plane strain; omitting it made the
   *        anti-plane loads converge vacuously — found by the
   *        m5.antiplane_reduction gate, 2026-10-17), j over the axes.
   *        THE SYMBOLS ARE ALWAYS THE
   *        HEX1 BACKWARD PHYSICAL SYMBOLS (willot_kstar), INDEPENDENT OF
   *        THE OPERATOR KIND -- exactly as M4 fills its sym_res_
   *        unconditionally: the monitor judges the DISCRETE equilibrium,
   *        so the Continuum control's pathology shows up as a residual
   *        instead of being hidden by judging the control against its own
   *        continuum equilibrium (the same monitor shape as M4's eta_1,
   *        tensorised; the stress is reconstructed spectrally from the
   *        polarisation identity sigma = C0:eps + tau, so the monitor
   *        costs no extra transforms).
   *
   * The caller does the MPI_Allreduce over the local sum and the
   * normalisation by the mean stress (Parseval under the unnormalised
   * forward transform, as in M4).
   *
   * HERMITIAN WEIGHTS (docs/DESIGN_R2C.md A4): when `half_axis()` is 0 the
   * spectrum is the Hermitian half along x, so the full-spectrum sum is the
   * stored sum with weight 1 on the self-conjugate modes (`gx = 0`, and
   * `gx = Nx/2` for even `Nx`) and weight 2 on every other stored mode. The
   * weight is per MODE and is applied to all three force rows of that mode
   * at once -- not per component. For c2c every weight is 1 and the sum is
   * byte-identical to the pre-r2c form.
   *
   * \param eps_hat  The 6 current-iterate spectral strain fields.
   * \param tau_hat  The 6 polarisation spectral fields.
   * \return The local sum of |r_hat|^2 (needs MPI_Allreduce).
   */
  double residual_norm2_local(
      const std::vector<Field<std::complex<double>>>& eps_hat,
      const std::vector<Field<std::complex<double>>>& tau_hat) const;

 private:
  GreenOperatorKind kind_;
  double lambda0_;
  double mu0_;
  int d_;
  /// The Hermitian half-spectrum axis from `FftBackend::half_axis()`
  /// (-1 c2c, 0 r2c along x); selects the residual sum's mode weights.
  int half_axis_;
  // The local SPECTRAL buffer shape (the backend's outbox) and the grid (its
  // physical wave-number tables and the global-mode offsets are read at
  // every apply).
  int nx_;
  int ny_;
  int nz_;
  SpectralGrid grid_;
};

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
