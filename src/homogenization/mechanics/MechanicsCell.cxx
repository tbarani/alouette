// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MechanicsCell.cxx
 * \brief The M5 steady tensor cell solver: the implementation.
 * \author Tommaso Barani
 *
 * The driver runs the direct (basic) Lippmann-Schwinger fixed point in
 * STRAIN form (Willot 2015 eq. 9) on the same c2c pencil decomposition as
 * the rest of the code (2D is `Nz = 1`, generalized plane strain, all six
 * components carried):
 *
 * \verbatim
 *   sigma^k  = C(x) : eps^k                       (the law, pointwise)
 *   tau^k    = sigma^k - (C0 : eps^k)             (real, pointwise)
 *   eps_hat  = E-mode at k = 0 - G'0 * tau_hat    (six FFT pairs)
 *   eps^k+1  = IFFT(eps_hat)                      (real)
 * \endverbatim
 *
 * The structure deliberately mirrors M4's ThermalCell.cxx (the
 * sibling-mirroring discipline): backend first, the slab from the backend's
 * inbox (the only authority on it, the M2 rule), the operator's own
 * offset grid, the reference midpoint resolved before the operator consumes
 * it, the defensive re-transform at the top of solve(), the monitor BEFORE
 * the operator application, the operator's k = 0 zeroing followed by the
 * E-mode injection, and the Anderson branch that re-transforms the mixed
 * iterate. The physics-free shared plumbing (the real/complex embedding, the
 * mean-mode injection, the global reductions, the unit-load validation)
 * lives in core/CellSupport.h, extracted from M4 by user direction.
 *
 * Five pieces of bookkeeping are load-bearing, and each is called out at the
 * site that depends on it:
 *
 * - **The k = 0 mode carries the applied load.** The transform pair is the
 *   house c2c pair: the forward transform is UNNORMALISED and the inverse
 *   applies the GLOBAL `1/(Nx*Ny*Nz)` (pinned by `fft.roundtrip`). The DC
 *   value of a real field is therefore `eps_hat(0)/Ntot`, so the unique rank
 *   that owns mode `(0,0,0)` pins each component to `Ntot * E`. The Green
 *   operator zeroes `k = 0` first (its symbols divide by |k|^2), so the
 *   injection must come AFTER `apply_operator`; that ordering is what makes
 *   `<eps> = E` exact (the `m5.mean_strain` gate).
 * - **The monitor and the update share one FFT pair.** At the top of every
 *   iteration `eps_hat_` is the transform of the CURRENT `eps_` (the
 *   constructor's `set_applied_strain` establishes that invariant, the plain
 *   inverse re-establishes it for free, and the Anderson branch re-transforms
 *   the mixed iterate explicitly), so
 *   `residual_norm2_local(eps_hat_, tau_hat_)` measures the residual of one
 *   and the same iterate.
 * - **There is NO real-space stencil anywhere in this driver.** Under the
 *   voxel-centered constitutive sampling (docs/DESIGN_M5_ELASTICITY.md
 *   section 3(b), v3 -- the laminate exactness theorem) the law is pointwise
 *   at voxel centres and the monitor is spectral, so no face precompute, no
 *   halo exchange and no multi-axis decomposition refusal appear here: M4's
 *   single-axis restriction was a halo limitation (its D9) and does not
 *   apply to the tensor path. A multi-axis decomposition is supported for
 *   free, because every spectral quantity already carries its global-mode
 *   offsets.
 * - **Reductions are global, never per-rank** (house rule 8): every mean is
 *   a serial loop over the local slab followed by one `MPI_Allreduce`, via
 *   `core::cell::global_mean` / `global_minmax`. Nothing accumulates inside
 *   a Kokkos parallel loop (which would race on the accumulator).
 * - **The embed staging slot.** MechanicsCell.h (frozen) carries no
 *   dedicated real-to-complex scratch member -- M4's ThermalCell has
 *   `in_cplx_`, this header does not, and adding one is out of scope -- so
 *   the correction scratch `corr_hat_[0]` is reused as the `embed_real()`
 *   staging slot. That is safe by construction: `corr_hat_`'s contents are
 *   live only between `apply_operator()` and the copy into `eps_hat_`, and
 *   every embed site (set_applied_strain, solve()'s defensive re-transform,
 *   run_fft_pair, the Anderson re-transform) lies outside that window.
 *
 * There is no dealiasing (M5 D5, inherited from M4): the fixed point IS the
 * definition of the discrete problem, so the 2/3 rule would silently change
 * which problem is solved. The two constructors share one construction path;
 * because the frozen header declares no private init helper, that path lives
 * in the anonymous-namespace Skeleton/Workspace builders below.
 */
#include "alouette/homogenization/mechanics/MechanicsCell.h"

// IsotropicLaw.h is not pulled in by the frozen MechanicsCell.h (its member is
// the LocalLaw base); the (lambda, mu) constructor owns the built-in law, so
// the concrete header is included here.
#include "alouette/homogenization/mechanics/IsotropicLaw.h"

#include "alouette/core/CellSupport.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace homogenization {
namespace mechanics {

namespace {

/// The AA(m) history depth: M4's D7 default, inherited (five residual pairs
/// is the design default for the shared accelerator).
constexpr int kAndersonM = 5;

/// The number of normal (diagonal) components, in TFEL order (xx, yy, zz).
constexpr int kNormalComponents = 3;

/// The construction skeleton both constructors share: validation, the FFT
/// backend and the local slab it owns. (The frozen header declares no
/// private init helper, so the shared construction path lives in the
/// file-local builders below.)
struct Skeleton {
  std::unique_ptr<FftBackend> fft;
  std::array<int, 3> low{0, 0, 0};
  int nx{0};
  int ny{0};
  int nz{0};
  int n_ranks{1};
  int my_rank{0};
};

/**
 * \brief Validate the global inputs, build the backend, and read the local
 *        slab off its inbox (the only authority on the slab, the M2 rule).
 *
 * \param grid     The caller's grid (global extents and lengths).
 * \param mpi_comm The communicator (opaque `void*`).
 * \return The skeleton: the backend, the slab extents and the rank info.
 * \throws std::invalid_argument On a null communicator or non-positive
 *         global extents.
 */
Skeleton build_skeleton(const SpectralGrid& grid, void* mpi_comm) {
  if (mpi_comm == nullptr) {
    throw std::invalid_argument("MechanicsCell: mpi_comm must not be null");
  }
  if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
    throw std::invalid_argument("MechanicsCell: grid extents must be positive");
  }
  // The sanctioned MPI_Comm <-> void* boundary (house rule 5): mpi.h stays out
  // of the public headers.
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  Skeleton s;
  MPI_Comm_rank(comm, &s.my_rank);
  MPI_Comm_size(comm, &s.n_ranks);
  s.fft = make_heffte_backend_c2c(grid.Nx, grid.Ny, grid.Nz, mpi_comm);
  s.low = s.fft->inbox_low();
  const std::array<int, 3> high = s.fft->inbox_high();
  s.nx = high[0] - s.low[0] + 1;
  s.ny = high[1] - s.low[1] + 1;
  s.nz = high[2] - s.low[2] + 1;
  return s;
}

/**
 * \brief Refuse a voxel field whose slab is not this rank's backend slab.
 *
 * The message mirrors M4's refusal shape: the conductivity/modulus must be
 * exactly this rank's slab, because a field built on the global grid would
 * be silently misindexed at np > 1.
 *
 * \param voxels The per-voxel coefficient field (local slab).
 * \param name   The parameter name, for the message.
 * \param nx     The backend slab extent along axis 0.
 * \param ny     The backend slab extent along axis 1.
 * \param nz     The backend slab extent along axis 2.
 * \throws std::invalid_argument On any extent mismatch.
 */
void check_field_slab(const Field<double>& voxels, const char* name, int nx,
                      int ny, int nz) {
  if (voxels.extent(0) != nx || voxels.extent(1) != ny ||
      voxels.extent(2) != nz) {
    throw std::invalid_argument(
        std::string("MechanicsCell: ") + name + " has local shape (" +
        std::to_string(voxels.extent(0)) + ", " +
        std::to_string(voxels.extent(1)) + ", " +
        std::to_string(voxels.extent(2)) +
        ") but this rank's backend slab is (" + std::to_string(nx) + ", " +
        std::to_string(ny) + ", " + std::to_string(nz) + ")");
  }
}

/**
 * \brief Resolve one reference Lame coefficient of the (lambda, mu)
 *        constructor: NaN -> the midpoint of the field's GLOBAL extremes
 *        (Willot's measured direct-scheme optimum, note D4); otherwise the
 *        explicit value.
 *
 * The extremes are global reductions (`core::cell::global_minmax`): a
 * rank-local midpoint would differ from rank to rank and the operator would
 * not be one operator anymore.
 *
 * \param voxels     The per-voxel coefficient field (local slab).
 * \param ref        The requested reference; NaN means "midpoint".
 * \param mpi_comm   The communicator (opaque `void*`).
 * \param field_name The field's name, for the "midpoint" message.
 * \param ref_name   The reference's name, for both messages.
 * \return The resolved, validated reference.
 * \throws std::invalid_argument On a non-positive/non-finite explicit value,
 *         or a midpoint that is not positive and finite.
 */
double resolve_reference(const Field<double>& voxels, double ref,
                         void* mpi_comm, const char* field_name,
                         const char* ref_name) {
  if (std::isnan(ref)) {
    const std::array<double, 2> extremes =
        core::cell::global_minmax(voxels, mpi_comm);
    const double midpoint = 0.5 * (extremes[0] + extremes[1]);
    if (!(midpoint > 0.0) || !std::isfinite(midpoint)) {
      throw std::invalid_argument(
          std::string("MechanicsCell: the midpoint of the ") + field_name +
          " extremes is not positive and finite; pass an explicit " + ref_name);
    }
    return midpoint;
  }
  if (!(ref > 0.0) || !std::isfinite(ref)) {
    throw std::invalid_argument(std::string("MechanicsCell: ") + ref_name +
                                " must be positive and finite");
  }
  return ref;
}

/// The per-component workspace both constructors share (see Skeleton): the
/// Green operator, the six-per-component buffer set and the accelerator.
struct Workspace {
  std::unique_ptr<GreenOperator> green_op;
  std::vector<Field<double>> eps;
  std::vector<Field<double>> sigma;
  std::vector<Field<double>> tau;
  std::vector<Field<std::complex<double>>> eps_hat;
  std::vector<Field<std::complex<double>>> tau_hat;
  std::vector<Field<std::complex<double>>> corr_hat;
  std::vector<Field<double>> g_eps;
  std::vector<Field<double>> fp_residual;
  std::unique_ptr<core::Anderson> anderson;
};

/**
 * \brief Build the Green operator and the per-component buffer set on the
 *        local slab.
 *
 * The operator's own grid carries the GLOBAL extents and physical wave
 * numbers plus this rank's global-mode offsets (the M2 rule: a
 * local-index-only symbol would collapse the operator at np = Ny). Every
 * buffer is the LOCAL slab, never the global grid.
 *
 * \param grid      The caller's grid.
 * \param skeleton  The slab and backend facts from build_skeleton.
 * \param d         The dimensionality (2 or 3).
 * \param kind      Which Green operator.
 * \param lambda0   The reference first Lame coefficient.
 * \param mu0       The reference shear modulus.
 * \param use_anderson Build the AA(m) accelerator.
 * \param mpi_comm  The communicator (opaque `void*`).
 * \return The workspace, ready to be moved into the members.
 */
Workspace build_workspace(const SpectralGrid& grid, const Skeleton& skeleton,
                          int d, GreenOperatorKind kind, double lambda0,
                          double mu0, bool use_anderson, void* mpi_comm) {
  Workspace ws;

  const SpectralGrid g(grid.Nx, grid.Ny, grid.Nz, grid.Lx, grid.Ly, grid.Lz,
                       skeleton.low[0], skeleton.low[1], skeleton.low[2]);
  ws.green_op = std::make_unique<GreenOperator>(
      skeleton.nx, skeleton.ny, skeleton.nz, g, d, kind, lambda0, mu0);

  ws.eps.reserve(static_cast<std::size_t>(kSymComponents));
  ws.sigma.reserve(static_cast<std::size_t>(kSymComponents));
  ws.tau.reserve(static_cast<std::size_t>(kSymComponents));
  ws.eps_hat.reserve(static_cast<std::size_t>(kSymComponents));
  ws.tau_hat.reserve(static_cast<std::size_t>(kSymComponents));
  ws.corr_hat.reserve(static_cast<std::size_t>(kSymComponents));
  ws.g_eps.reserve(static_cast<std::size_t>(kSymComponents));
  ws.fp_residual.reserve(static_cast<std::size_t>(kSymComponents));
  for (int a = 0; a < kSymComponents; ++a) {
    const std::string tag = std::to_string(a);
    ws.eps.emplace_back("eps_" + tag, skeleton.nx, skeleton.ny, skeleton.nz);
    ws.sigma.emplace_back("sigma_" + tag, skeleton.nx, skeleton.ny, skeleton.nz);
    ws.tau.emplace_back("tau_" + tag, skeleton.nx, skeleton.ny, skeleton.nz);
    ws.eps_hat.emplace_back("eps_hat_" + tag, skeleton.nx, skeleton.ny,
                            skeleton.nz);
    ws.tau_hat.emplace_back("tau_hat_" + tag, skeleton.nx, skeleton.ny,
                            skeleton.nz);
    ws.corr_hat.emplace_back("corr_hat_" + tag, skeleton.nx, skeleton.ny,
                             skeleton.nz);
    ws.g_eps.emplace_back("g_eps_" + tag, skeleton.nx, skeleton.ny, skeleton.nz);
    ws.fp_residual.emplace_back("fp_residual_" + tag, skeleton.nx, skeleton.ny,
                                skeleton.nz);
  }

  // The per-iteration buffers start clean. eps_ = 0 is the "no load yet"
  // state; set_applied_strain() establishes the real one.
  const auto zero_real = [&](Field<double>& f) {
    Runtime::for_each_3d(skeleton.nx, skeleton.ny, skeleton.nz,
                         [&f](Index3D c) { f.host(c.i, c.j, c.k) = 0.0; });
  };
  const auto zero_cplx = [&](Field<std::complex<double>>& f) {
    Runtime::for_each_3d(skeleton.nx, skeleton.ny, skeleton.nz,
                         [&f](Index3D c) {
                           f.host(c.i, c.j, c.k) =
                               std::complex<double>(0.0, 0.0);
                         });
  };
  for (int a = 0; a < kSymComponents; ++a) {
    zero_real(ws.eps[static_cast<std::size_t>(a)]);
    zero_real(ws.sigma[static_cast<std::size_t>(a)]);
    zero_real(ws.tau[static_cast<std::size_t>(a)]);
    zero_real(ws.g_eps[static_cast<std::size_t>(a)]);
    zero_real(ws.fp_residual[static_cast<std::size_t>(a)]);
    zero_cplx(ws.eps_hat[static_cast<std::size_t>(a)]);
    zero_cplx(ws.tau_hat[static_cast<std::size_t>(a)]);
    zero_cplx(ws.corr_hat[static_cast<std::size_t>(a)]);
  }

  // corr_hat_ doubles as the real-to-complex staging slot for embed_real():
  // the frozen MechanicsCell.h carries no dedicated scratch member (M4's
  // ThermalCell has in_cplx_, this header does not). The reuse is safe by
  // construction: corr_hat_'s contents are live only between
  // apply_operator() and its copy into eps_hat_, and every embed site lies
  // outside that window (see the file header).

  if (use_anderson) {
    // The component count is kSymComponents (6), NOT d (2 or 3): the M5
    // iterate carries all six symmetric components, the zeros included.
    ws.anderson = std::make_unique<core::Anderson>(
        skeleton.nx, skeleton.ny, skeleton.nz, kSymComponents, kAndersonM,
        mpi_comm);
  }
  return ws;
}

}  // namespace

/**
 * \brief Construct the cell with the built-in isotropic law: backend first,
 *        then the slab check, the references, the law, the operator and the
 *        buffers.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in MechanicsCell.h; repeating them here would create a second parameter
 * section for the same argument, which Doxygen reports as a warning. The
 * construction order is load-bearing: the backend is built first because its
 * inbox is the only authority on the local slab, the voxel fields are checked
 * against that slab before anything consumes them, and lambda0/mu0 are
 * resolved before the Green operator, which consumes them. The shared path
 * lives in the file-local build_skeleton/build_workspace builders because the
 * frozen header declares no private init helper.
 *
 * \throws std::invalid_argument On a null communicator, non-positive extents,
 *         a voxel-field slab mismatch, a non-positive/non-finite reference
 *         (explicit or midpoint), or a non-physical Lame value (from
 *         IsotropicLaw).
 */
MechanicsCell::MechanicsCell(const SpectralGrid& grid, void* mpi_comm,
                             const Field<double>& lambda_voxels,
                             const Field<double>& mu_voxels,
                             GreenOperatorKind kind, double lambda_ref,
                             double mu_ref, bool use_anderson)
    : mpi_comm_(mpi_comm),
      d_((grid.Nz > 1) ? 3 : 2),
      kind_(kind),
      lambda0_(0.0),
      mu0_(0.0),
      use_anderson_(use_anderson),
      E_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      nx_(0),
      ny_(0),
      nz_(0),
      Nx_(grid.Nx),
      Ny_(grid.Ny),
      Nz_(grid.Nz),
      n_ranks_(1),
      my_rank_(0),
      law_(nullptr) {
  Skeleton skel = build_skeleton(grid, mpi_comm_);
  nx_ = skel.nx;
  ny_ = skel.ny;
  nz_ = skel.nz;
  n_ranks_ = skel.n_ranks;
  my_rank_ = skel.my_rank;
  fft_ = std::move(skel.fft);

  check_field_slab(lambda_voxels, "lambda_voxels", nx_, ny_, nz_);
  check_field_slab(mu_voxels, "mu_voxels", nx_, ny_, nz_);
  lambda0_ = resolve_reference(lambda_voxels, lambda_ref, mpi_comm_,
                               "lambda_voxels", "lambda_ref");
  mu0_ = resolve_reference(mu_voxels, mu_ref, mpi_comm_, "mu_voxels",
                           "mu_ref");

  // The built-in law is OWNED here (the header documents the ownership); its
  // constructor re-validates the voxel values (non-physical Lamé coefficients
  // are a loud refusal, not a NaN that propagates into a plausible C*).
  owned_law_ = std::make_unique<IsotropicLaw>(lambda_voxels, mu_voxels);
  law_ = owned_law_.get();

  // No halo code, no face code and no multi-axis decomposition refusal
  // anywhere in this driver, deliberately: under the voxel-centered
  // constitutive sampling (docs/DESIGN_M5_ELASTICITY.md section 3(b), v3)
  // the constitutive work is pointwise at voxel centres and the monitor is
  // spectral, so the tensor path has NO real-space stencil. M4's single-axis
  // restriction was a halo limitation (its D9) and therefore does not apply
  // here; a multi-axis decomposition is handled by the global-mode offsets
  // the operator's grid already carries.
  Workspace ws = build_workspace(grid, skel, d_, kind_, lambda0_, mu0_,
                                 use_anderson_, mpi_comm_);
  green_op_ = std::move(ws.green_op);
  eps_ = std::move(ws.eps);
  sigma_ = std::move(ws.sigma);
  tau_ = std::move(ws.tau);
  eps_hat_ = std::move(ws.eps_hat);
  tau_hat_ = std::move(ws.tau_hat);
  corr_hat_ = std::move(ws.corr_hat);
  g_eps_ = std::move(ws.g_eps);
  fp_residual_ = std::move(ws.fp_residual);
  anderson_ = std::move(ws.anderson);
}

/**
 * \brief Construct the cell with an explicit local law (the MGIS path, or a
 *        test-local anisotropic law).
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in MechanicsCell.h. The law is BORROWED (the caller must outlive the cell);
 * the reference medium is REQUIRED here (note D4): a law exposes no voxel
 * moduli to derive Willot's midpoint from, so `kAutoMidpoint` (NaN) is not
 * positive and the check below refuses it.
 *
 * \throws std::invalid_argument On a null communicator, non-positive extents,
 *         or a non-positive/non-finite lambda_ref or mu_ref.
 */
MechanicsCell::MechanicsCell(const SpectralGrid& grid, void* mpi_comm,
                             LocalLaw& law, GreenOperatorKind kind,
                             double lambda_ref, double mu_ref,
                             bool use_anderson)
    : mpi_comm_(mpi_comm),
      d_((grid.Nz > 1) ? 3 : 2),
      kind_(kind),
      lambda0_(0.0),
      mu0_(0.0),
      use_anderson_(use_anderson),
      E_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      nx_(0),
      ny_(0),
      nz_(0),
      Nx_(grid.Nx),
      Ny_(grid.Ny),
      Nz_(grid.Nz),
      n_ranks_(1),
      my_rank_(0),
      law_(&law) {
  Skeleton skel = build_skeleton(grid, mpi_comm_);
  nx_ = skel.nx;
  ny_ = skel.ny;
  nz_ = skel.nz;
  n_ranks_ = skel.n_ranks;
  my_rank_ = skel.my_rank;
  fft_ = std::move(skel.fft);

  if (!(lambda_ref > 0.0) || !std::isfinite(lambda_ref)) {
    throw std::invalid_argument(
        "MechanicsCell: lambda_ref must be positive and finite (a LocalLaw "
        "has no voxel moduli to derive a midpoint from)");
  }
  if (!(mu_ref > 0.0) || !std::isfinite(mu_ref)) {
    throw std::invalid_argument(
        "MechanicsCell: mu_ref must be positive and finite (a LocalLaw has no "
        "voxel moduli to derive a midpoint from)");
  }
  lambda0_ = lambda_ref;
  mu0_ = mu_ref;

  // See the (lambda, mu) constructor: no real-space stencil, no halo, no
  // multi-axis refusal (section 3(b), v3).
  Workspace ws = build_workspace(grid, skel, d_, kind_, lambda0_, mu0_,
                                 use_anderson_, mpi_comm_);
  green_op_ = std::move(ws.green_op);
  eps_ = std::move(ws.eps);
  sigma_ = std::move(ws.sigma);
  tau_ = std::move(ws.tau);
  eps_hat_ = std::move(ws.eps_hat);
  tau_hat_ = std::move(ws.tau_hat);
  corr_hat_ = std::move(ws.corr_hat);
  g_eps_ = std::move(ws.g_eps);
  fp_residual_ = std::move(ws.fp_residual);
  anderson_ = std::move(ws.anderson);
}

/**
 * \brief The dimensionality (2 or 3).
 * \return 2 when the grid is a single plane, 3 otherwise.
 */
int MechanicsCell::d() const { return d_; }

/**
 * \brief Set the applied macroscopic unit strain and reset the iterate.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in MechanicsCell.h. The reset is load-specific: every one of the six
 * components is written (`eps = E`, the zeros included -- the state must be
 * fully defined, or a stale component from a previous load would enter the
 * first polarisation), its transform is re-established, and the Anderson
 * history is cleared, so a fresh load never inherits the previous load's
 * mixing.
 *
 * \throws std::invalid_argument If E is not a unit load, or on the zz load
 *         in a 2D run (the generalized plane-strain constraint).
 */
void MechanicsCell::set_applied_strain(
    const std::array<double, kSymComponents>& E) {
  const int loaded = core::cell::unit_load_index(
      E.data(), kSymComponents, "MechanicsCell::set_applied_strain");
  if (d_ == 2 && loaded == 2) {
    throw std::invalid_argument(
        "MechanicsCell::set_applied_strain: the zz load is refused in a 2D run "
        "(eps_zz == 0 is the generalized plane-strain constraint)");
  }
  load_component_ = loaded;
  E_ = E;

  // Reset the iterate to eps = E, and re-establish the invariant
  // eps_hat = FFT(eps) with the six forward transforms: write the component
  // first, then transform it. The embed staging is corr_hat_[0] (see the file
  // header); it is dead here -- the operator's output has not been produced
  // yet in this call.
  for (int a = 0; a < kSymComponents; ++a) {
    Field<double>& xa = eps_[static_cast<std::size_t>(a)];
    Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
      xa.host(c.i, c.j, c.k) = E_[static_cast<std::size_t>(a)];
    });
    core::cell::embed_real(xa, corr_hat_[0]);
    fft_->forward(corr_hat_[0].data(),
                  eps_hat_[static_cast<std::size_t>(a)].data());
  }

  // The mixed sequence is load-specific: a fresh load must not inherit the
  // previous load's history.
  if (anderson_) {
    anderson_->reset();
  }
}

/**
 * \brief Run the fixed-point iteration to the monitor tolerance.
 *
 * Parameter documentation lives on the declaration in MechanicsCell.h; the
 * declaration also documents the \return value. The loop mirrors M4's
 * solve() in structure: the law and the polarisation, the forward transform,
 * the monitor (BEFORE the operator application), the operator with its k = 0
 * zeroing, then the E-mode injection, then the chosen inverse.
 *
 * \throws std::runtime_error If no applied strain was set.
 */
bool MechanicsCell::solve(int max_iter, double eta_tol) {
  if (load_component_ < 0) {
    throw std::runtime_error(
        "MechanicsCell::solve: no applied strain -- call "
        "set_applied_strain() first");
  }
  // The sanctioned MPI_Comm <-> void* boundary (house rule 5).
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);

  // The iterate is writable through strain(int): a caller that perturbed it
  // (the gates' noisy initial condition) leaves eps_hat_ stale -- it is still
  // the transform of the PRE-perturbation iterate, and the first monitor
  // reading would then mix two different states. Re-establish the invariant
  // defensively (six forward transforms, once per solve): the monitor and the
  // polarisation must describe one and the same iterate.
  for (int a = 0; a < kSymComponents; ++a) {
    core::cell::embed_real(eps_[static_cast<std::size_t>(a)], corr_hat_[0]);
    fft_->forward(corr_hat_[0].data(),
                  eps_hat_[static_cast<std::size_t>(a)].data());
  }

  for (int it = 0; it < max_iter; ++it) {
    // The law evaluation (the constitutive seam) and the real-space
    // polarisation tau = sigma - C0:eps, pointwise.
    assemble_polarisation();
    // The forward half of the per-iteration FFT pair: tau_hat = FFT(tau).
    run_fft_pair();

    // ---- the monitor (Willot's eta_1, tensorised; physical units) ---------
    // ||div sigma||_2 / ||<sigma>||_2, evaluated from the (eps_hat, tau_hat)
    // pair of the CURRENT iterate; the residual symbols live in the
    // GreenOperator, so the monitor is independent of the operator kind. The
    // local sum is a serial loop and every reduction is global (house rule 8).
    const double local_r2 =
        green_op_->residual_norm2_local(eps_hat_, tau_hat_);
    double r2 = 0.0;
    MPI_Allreduce(&local_r2, &r2, 1, MPI_DOUBLE, MPI_SUM, comm);

    // The normalizer: the L2 norm of the mean stress over the six components
    // (including sigma_zz -- a REACTION in a 2D run, not a zero -- and the
    // shears). Each mean is one global reduction (house rule 8).
    double stress_norm2 = 0.0;
    for (int a = 0; a < kSymComponents; ++a) {
      const double m = core::cell::global_mean(
          sigma_[static_cast<std::size_t>(a)], mpi_comm_, ntot);
      stress_norm2 += m * m;
    }
    const double stress_norm = std::sqrt(stress_norm2);
    // A zero mean stress cannot occur for a unit load on a positive
    // stiffness field, but eta must not divide by zero if it ever does
    // (M4's zero-guard shape, mu0_ here).
    const double scale = (stress_norm > 0.0) ? stress_norm : mu0_;

    // Parseval under the unnormalised forward transform:
    // rms(r) = sqrt(sum_q |r_hat|^2) / Ntot (M4's design note section 3(c),
    // physical units throughout per M5 D6).
    const double eta = std::sqrt(r2) / (ntot * scale);
    residual_ = eta;
    iterations_ = it + 1;
    if (eta <= eta_tol) {
      compute_means();
      return true;
    }

    // The inverse half of the FFT pair: the Green operator application (the
    // forward half ran in run_fft_pair), the E-mode injection at k = 0, then
    // the copy into the iterate's spectral buffer.
    apply_operator_with_E_mode();

    if (anderson_) {
      for (int a = 0; a < kSymComponents; ++a) {
        fft_->inverse(eps_hat_[static_cast<std::size_t>(a)].data(),
                      g_eps_[static_cast<std::size_t>(a)].data());
      }
      for (int a = 0; a < kSymComponents; ++a) {
        const Field<double>& g = g_eps_[static_cast<std::size_t>(a)];
        const Field<double>& x = eps_[static_cast<std::size_t>(a)];
        Field<double>& f = fp_residual_[static_cast<std::size_t>(a)];
        Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
          f.host(c.i, c.j, c.k) =
              g.host(c.i, c.j, c.k) - x.host(c.i, c.j, c.k);
        });
      }
      std::vector<Field<double>*> xs;
      std::vector<Field<double>*> gs;
      std::vector<Field<double>*> fs;
      xs.reserve(static_cast<std::size_t>(kSymComponents));
      gs.reserve(static_cast<std::size_t>(kSymComponents));
      fs.reserve(static_cast<std::size_t>(kSymComponents));
      for (int a = 0; a < kSymComponents; ++a) {
        xs.push_back(&eps_[static_cast<std::size_t>(a)]);
        gs.push_back(&g_eps_[static_cast<std::size_t>(a)]);
        fs.push_back(&fp_residual_[static_cast<std::size_t>(a)]);
      }
      // AA(m) writes the MIXED next iterate into eps_ (on the first call,
      // with only one live history entry, it writes g(x_0) unchanged).
      anderson_->step(xs, gs, fs);
      // Re-establish the invariant: before the next monitor reads eps_hat_ it
      // must be the transform of the new eps_. The embed staging is
      // corr_hat_[0]; it is dead here -- its contents were consumed by the
      // copy into eps_hat_ above.
      for (int a = 0; a < kSymComponents; ++a) {
        core::cell::embed_real(eps_[static_cast<std::size_t>(a)],
                               corr_hat_[0]);
        fft_->forward(corr_hat_[0].data(),
                      eps_hat_[static_cast<std::size_t>(a)].data());
      }
    } else {
      // The inverse re-establishes the invariant for free: eps is IFFT of the
      // transformed state, exactly.
      for (int a = 0; a < kSymComponents; ++a) {
        fft_->inverse(eps_hat_[static_cast<std::size_t>(a)].data(),
                      eps_[static_cast<std::size_t>(a)].data());
      }
    }
  }

  // Budget exhausted: still report what the final iterate gives (best effort).
  compute_means();
  return false;
}

/**
 * \brief The iterate along one component, writable (initial conditions).
 *
 * The gate fixtures deliberately start from a NOISY iterate so a solve
 * must CONVERGE to the answer rather than start on it (the m4
 * noisy-iterate discipline, declared in MechanicsCell.h). Write the
 * initial condition BEFORE solve().
 *
 * \param component The strain component (0 .. 5, the TFEL order).
 * \return The iterate field for that component.
 * \throws std::invalid_argument If the component is out of range.
 */
Field<double>& MechanicsCell::strain(int component) {
  if (component < 0 || component >= kSymComponents) {
    throw std::invalid_argument(
        "MechanicsCell::strain: component out of range for a " +
        std::to_string(kSymComponents) +
        "-component strain vector (TFEL order)");
  }
  return eps_[static_cast<std::size_t>(component)];
}

/**
 * \brief Evaluate the law and assemble the real-space polarisation
 *        `tau_a = sigma_a - (lambda0 tr(eps) dnorm_a + 2 mu0 eps_a)`.
 *
 * The constitutive evaluation goes through the seam (`LocalLaw::stress`), so
 * this helper is law-agnostic: the built-in isotropic law and any MGIS or
 * test-local implementation plug in here. The `C0 : eps` product is pointwise
 * and uses the TFEL true-shear convention -- the trace term carries
 * `dnorm == 1` for the three normal components only, and the shear
 * components keep the `2 mu0 eps_a` factor with no trace contribution. The
 * trace is computed inside the kernel from the three normal strain fields:
 * the frozen header carries no spare trace buffer, and one pass per
 * component is M4's shape.
 */
void MechanicsCell::assemble_polarisation() {
  law_->stress(eps_, sigma_);
  for (int a = 0; a < kSymComponents; ++a) {
    const Field<double>& e0 = eps_[0];
    const Field<double>& e1 = eps_[1];
    const Field<double>& e2 = eps_[2];
    const Field<double>& ea = eps_[static_cast<std::size_t>(a)];
    const Field<double>& sa = sigma_[static_cast<std::size_t>(a)];
    Field<double>& ta = tau_[static_cast<std::size_t>(a)];
    const double dnorm = (a < kNormalComponents) ? 1.0 : 0.0;
    Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
      const double tr = e0.host(c.i, c.j, c.k) + e1.host(c.i, c.j, c.k) +
                        e2.host(c.i, c.j, c.k);
      ta.host(c.i, c.j, c.k) =
          sa.host(c.i, c.j, c.k) -
          (lambda0_ * tr * dnorm + 2.0 * mu0_ * ea.host(c.i, c.j, c.k));
    });
  }
}

/**
 * \brief Apply the Green operator, copy its output into the iterate's
 *        spectral buffer, and pin the k = 0 mode to the applied load.
 *
 * `apply_operator` zeroes `k = 0` itself (the symbols divide by |k|^2), so
 * the injection comes AFTER it: that ordering is what makes `<eps> = E`
 * exact (the `m5.mean_strain` gate). `inject_mean_mode` lets the unique rank
 * owning global mode (0,0,0) write `Ntot * E` into every component.
 */
void MechanicsCell::apply_operator_with_E_mode() {
  green_op_->apply_operator(tau_hat_, corr_hat_);
  for (int a = 0; a < kSymComponents; ++a) {
    const Field<std::complex<double>>& src = corr_hat_[static_cast<std::size_t>(a)];
    Field<std::complex<double>>& dst = eps_hat_[static_cast<std::size_t>(a)];
    Runtime::for_each_3d(nx_, ny_, nz_, [&](Index3D c) {
      dst.host(c.i, c.j, c.k) = src.host(c.i, c.j, c.k);
    });
  }
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  core::cell::inject_mean_mode(fft_->inbox_low(), eps_hat_, E_.data(),
                               kSymComponents, ntot);
}

/**
 * \brief The forward half of the per-iteration FFT pair: `tau_hat =
 *        FFT(tau)` for all six components.
 *
 * The inverse half is driven by solve(), which chooses its destination (the
 * iterate directly, or the Anderson candidate `g`) and re-establishes the
 * eps/eps_hat invariant afterwards. The embed staging is `corr_hat_[0]` (see
 * the file header): at this point in the iteration the correction scratch is
 * dead -- its contents are consumed between `apply_operator()` and the copy
 * into `eps_hat_`, and both ran for the previous iteration.
 */
void MechanicsCell::run_fft_pair() {
  for (int a = 0; a < kSymComponents; ++a) {
    core::cell::embed_real(tau_[static_cast<std::size_t>(a)], corr_hat_[0]);
    fft_->forward(corr_hat_[0].data(),
                  tau_hat_[static_cast<std::size_t>(a)].data());
  }
}

/**
 * \brief Recompute the six mean stresses and strains from the final iterate.
 *
 * Both are GLOBAL reductions (house rule 8). `mean_stress(a)` is the
 * effective-stiffness column entry `C*_{a,(kl)}` of the applied unit load,
 * and `mean_strain(a)` must equal `E_[a]` to roundoff at the fixed point
 * (the `m5.mean_strain` gate reads it).
 */
void MechanicsCell::compute_means() {
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  for (int a = 0; a < kSymComponents; ++a) {
    mean_stress_[static_cast<std::size_t>(a)] = core::cell::global_mean(
        sigma_[static_cast<std::size_t>(a)], mpi_comm_, ntot);
    mean_strain_[static_cast<std::size_t>(a)] = core::cell::global_mean(
        eps_[static_cast<std::size_t>(a)], mpi_comm_, ntot);
  }
}

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
