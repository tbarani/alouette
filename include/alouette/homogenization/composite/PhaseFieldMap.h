// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PhaseFieldMap.h
 * \brief The M6 composite precompute: the phase field → the interface
 *        geometry (the lever-rule fraction + the spectral normal) and the
 *        scalar property maps — the material-field construction the cell
 *        solvers consume.
 * \author Tommaso Barani
 *
 * docs/DESIGN_M6_PIPELINE.md D2/D3 (reviewed, R1/R7/R14 applied): the
 * composite voxel is -- the literature is unanimous -- ONLY a material
 * property modification: the solvers are unchanged, and everything M6 adds
 * lives in this construction. Three rules pin it:
 *
 * THE COEXISTENCE PAIR, NEVER THE RAW FIELD (R1, the oracle review's first
 * catch). The models this milestone gates do NOT have wells at 0 and 1
 * (`spinodal_ch` has wells at +-1, `pfhub_bm1` at 0.3/0.7), so a `[0,1]`
 * reading of the field would produce a smooth, self-consistent,
 * plausible-looking WRONG composite on exactly those models -- the M3-kernel
 * failure class. The pair `(c1, c2)` parameterizes everything: the band is
 * `{x : c1 < phi(x) < c2}` strictly, and the fraction is the LEVER RULE
 * `f_2 = (phi - c1)/(c2 - c1)` (exact for the symmetric double well, where
 * the wells are the binodal compositions -- stated as the assumption).
 *
 * THE SPECTRAL NORMAL, NO HALO (D2). The interface normal is
 * `n = grad(phi)/|grad(phi)|` computed with the SPECTRAL gradient: exact for
 * the field as given, periodic by construction, and AGENTS.md's "no ghost
 * layers for spectral operators" reservation stands unbroken (the one-ghost
 * real-space fallback is recorded in the note, not used). In 2D (Nz = 1) the
 * z-component vanishes identically (the house FFT fact), so
 * `n = (nx, ny, 0)` exactly. The naive centroid-to-centroid normal is
 * EXCLUDED on the literature's measured systematic bias (P11: it converges
 * to an incorrect result).
 *
 * THE SUB-FLOOR FALLBACK: LOUD AND COUNTED (R7, one rule stated once). A
 * band voxel whose `|grad(phi)|` falls below the pinned floor takes the
 * nearest-well phase's property (nearest well = `phi` vs `(c1+c2)/2`), the
 * fallback is COUNTED per compute, and the count is the results-JSON
 * monitor. The REFUSALS stay for construction bugs only (f outside [0,1]
 * after the lever rule, a non-unit normal above the floor, c1 >= c2) --
 * never a silent clamp (house rule).
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"

#include <memory>

namespace alouette {

class FftBackend;  // the FFT interface (alouette::FftBackend, the library type —
                   // it lives in fft/FftBackend.h but inside namespace alouette)

namespace homogenization {
namespace composite {

/// The scalar property maps (docs/DESIGN_M6_PIPELINE.md D3). All four are in
/// the gate so the ranking is MEASURED; the order prior is DERIVED on the
/// controlled fixture only (the note's `m6.scalar_maps` row, R10) and never
/// pre-asserted on the spinodal.
enum class ScalarMap {
  /// `phi > (c1+c2)/2 ? lam_2 : lam_1` — the plan's thresholding baseline.
  Threshold,
  /// `h(f_2) lam_2 + (1-h(f_2)) lam_1` with the Moelans quintic
  /// `h(x) = x^3 (6x^2 - 15x + 10)` — the phase-field standard; the house's
  /// own `ThermalPhaseField` precedent uses exactly this for `alpha(phi)`.
  HInterpolation,
  /// `1 / (f_2/lam_2 + (1-f_2)/lam_1)` — the Reuss (series-biased) mixture.
  ReussMixture,
  /// `f_2 lam_2 + (1-f_2) lam_1` — the Voigt (parallel-biased) mixture.
  VoigtMixture,
};

/**
 * \brief The interface geometry of one snapshot: the per-voxel lever
 *        fraction and the spectral normal, plus the counted monitors.
 *
 * Outside the band the fraction is exactly 0 or 1 and the normal is zero
 * (the pure-phase voxels need no normal; the band definition supplies the
 * phase). The Fields are the LOCAL slabs, in the field's own storage order.
 */
struct InterfaceGeometry {
  /// The lever-rule phase-2 fraction: exactly 0 or 1 outside the band.
  Field<double> f2;
  /// The normal's x-component (ZERO outside the band).
  Field<double> nx;
  /// The normal's y-component (ZERO outside the band).
  Field<double> ny;
  /// The normal's z-component (ZERO outside the band; IDENTICALLY zero in a
  /// 2D run, the house FFT fact at Nz = 1).
  Field<double> nz;
  /// The band voxel count (the results-JSON monitor; statistically
  /// non-increasing under coarsening, the note's one-sided quantity).
  long band_voxels = 0;
  /// The sub-floor fallback count (R7): expected ~0 on real snapshots; the
  /// teeth fixture plants one so the fallback stays measurable.
  long fallback_voxels = 0;
};

/**
 * \brief The composite precompute over one phase field, per snapshot.
 *
 * Holds the spectral machinery (an FFT backend, constructed once and reused
 * across snapshots) and the coexistence pair. Each `compute()` is one full
 * pass: the spectral gradient of the snapshot field, the band detection,
 * the lever rule, the normal, the floor checks. The transform kind is a
 * trailing constructor argument (`FftKind::C2C` by default,
 * `FftKind::R2C` for the Hermitian half spectrum along x,
 * docs/DESIGN_R2C.md A5); the spectral scratch buffers are sized from the
 * backend's outbox either way.
 *
 * Dependencies (the note's D1, R14a): `core` + `fft` only — never the
 * solvers; the solvers consume the output as plain property fields.
 */
class PhaseFieldMap {
 public:
  /**
   * \brief Constructor: the grid/communicator pair and the coexistence pair.
   *
   * \param grid     The spectral grid (the global extents; the local slab is
   *                 derived from the backend's inbox, the only authority).
   * \param mpi_comm The MPI communicator (opaque void*).
   * \param c1       The phase-1 coexistence composition (the well).
   * \param c2       The phase-2 coexistence composition (the well).
   * \param kind     Which FFT the backend implements (docs/DESIGN_R2C.md A5):
   *                 `FftKind::C2C` (the default, the full complex spectrum) or
   *                 `FftKind::R2C` (the Hermitian half spectrum along x, the
   *                 spectral scratch buffers `Nx/2+1` wide). The spectral
   *                 gradient is the same convention either way; only the
   *                 transform and the scratch sizing change.
   * \throws std::invalid_argument On non-positive extents or `c1 >= c2` (a
   *         construction bug, refused loudly — never a silent clamp).
   */
  PhaseFieldMap(const SpectralGrid& grid, void* mpi_comm, double c1, double c2,
                FftKind kind = FftKind::C2C);

  /// Non-copyable (the owned backend); movable.
  PhaseFieldMap(const PhaseFieldMap&) = delete;
  PhaseFieldMap& operator=(const PhaseFieldMap&) = delete;
  /// \brief The move constructor (the backend and the geometry bookkeeping
  ///        transfer with the map).
  PhaseFieldMap(PhaseFieldMap&&) noexcept;
  /// \brief The move assignment.
  /// \return *this.
  PhaseFieldMap& operator=(PhaseFieldMap&&) noexcept;
  ~PhaseFieldMap();

  /**
   * \brief One precompute pass over the snapshot field.
   *
   * \param phi The phase field (the local slab, the caller's; read-only).
   * \return The interface geometry (the lever fraction, the normal, the
   *         counted monitors).
   * \throws std::invalid_argument On a field whose extents disagree with the
   *         backend's box (the checked-convention rule, example 12's
   *         pattern), or a non-finite phase value (a loud refusal).
   * \throws std::runtime_error On a band voxel whose lever-rule fraction
   *         lands outside [0, 1] (a construction bug: the band definition
   *         and the pair are inconsistent) or whose normal fails to
   *         normalise above the floor.
   */
  InterfaceGeometry compute(const Field<double>& phi);

  /**
   * \brief The scalar property field under the selected map.
   *
   * Pure-phase voxels always get their phase's exact property (all four
   * maps agree there); the maps differ only inside the band.
   *
   * \param geometry The precompute result (this snapshot's).
   * \param map      The scalar map (the note's D3).
   * \param lambda1  The phase-1 property value.
   * \param lambda2  The phase-2 property value.
   * \return A NEW property field (the local slab, the caller owns it).
   * \throws std::invalid_argument On a non-positive property pair.
   */
  Field<double> scalar_property(const InterfaceGeometry& geometry, ScalarMap map,
                               double lambda1, double lambda2) const;

  /// \brief The phase-1 coexistence composition.
  /// \return The composition value.
  double c1() const { return c1_; }
  /// \brief The phase-2 coexistence composition.
  /// \return The composition value.
  double c2() const { return c2_; }

 private:
  double c1_;
  double c2_;
  /// The grid with GLOBAL extents and lengths but THIS RANK'S local
  /// global-mode offsets (filled from the backend's inbox in the constructor —
  /// the M2 authority, the same convention as the integrator's own grid
  /// copy). The spectral symbols read the offsets from it at every compute;
  /// read as "a global grid with zero offsets" it would collapse the symbols
  /// to k = 0 at np > 1 — the m2 lesson.
  SpectralGrid grid_;
  /// The MPI communicator (opaque void*), for the GLOBAL band/fallback counts
  /// (house rule 8: the monitors are global reductions, never per-rank).
  void* mpi_comm_;
  /// The local REAL slab extents (from the backend's inbox, the only
  /// authority on the real field layout).
  int nx_, ny_, nz_;
  /// The local SPECTRAL buffer extents (the backend's outbox: the real
  /// extents for c2c, `Nx/2+1` along x for r2c -- docs/DESIGN_R2C.md A2).
  int sx_, sy_, sz_;
  /// The FFT backend (owned; the spectral gradient's transforms).
  std::unique_ptr<FftBackend> fft_;
};

}  // namespace composite
}  // namespace homogenization
}  // namespace alouette
