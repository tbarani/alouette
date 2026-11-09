// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file HeffteBackend.cxx
 * \brief HeffteBackend.cxx: definitions for the heFFTe-backed FFT backends (full
 *         c2c and the Hermitian r2c half along x) with an MPI pencil
 *         decomposition.
 * \author Tommaso Barani
 *
 * heFFTe 2.4.1 API:
 *   heffte::fft3d<backend_tag> fft(inbox, outbox, comm);   // fft2d is this with Nz=1
 *   fft.forward(in, out, workspace, heffte::scale::none);
 *   fft.backward(in, out, workspace, heffte::scale::full);   // full = 1/N
 *   heffte::fft3d_r2c<backend_tag> r2c(inbox, outbox, 0, comm);
 *   r2c.forward(const double*, complex*, workspace, scale::none);
 *   r2c.backward(const complex*, double*, workspace, scale::full);
 *
 * For c2c the inbox and outbox are identical in shape; the layout is
 * FFTW-style with axis 0 the fastest-varying (contiguous) index.
 *
 * For r2c the outbox is `world.r2c(0)` split with the SAME process grid, i.e.
 * `Nx/2+1` stored x-modes on every rank. Because x is never split, the low
 * corner is preserved and `outbox_low() == inbox_low()`. Both boxes are
 * validated for non-empty cells BEFORE the plan is built: heFFTe's
 * `split_world` does not validate and `compute_transform` segfaults on an
 * empty pencil (measured).
 *
 * The r2c FORWARD stages its real input through an internal scratch. heFFTe's
 * FFTW r2c executor writes into the real array it is handed when it performs
 * no reshape stage (the np == 1, Ny == Nz == 1 line case), which would break
 * `FftBackend::forward`'s read-only contract on the caller's state (measured
 * 2026-11-09; see HeffteBackendR2C::forward and the `fft.r2c_input_preserved`
 * gate). The c2c forward already embeds into a complex scratch and needs no
 * change; neither inverse path writes its input (measured).
 */

#include "alouette/fft/HeffteBackend.h"

#include <heffte.h>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

namespace {

using pencil_fft_t = HeffteBackendC2C::fft_t;
using pencil_r2c_fft_t = HeffteBackendR2C::r2c_fft_t;

// Choose the process grid.
//
// Two layouts exist:
//   * the historical SINGLE-AXIS split (y for 2D, z for 3D). Every M2
//     measurement -- the bit-for-bit np anchors and the strong-scaling table --
//     was taken with it, so it stays the first choice whenever it is legal.
//     Changing the factorisation is a measured decision of its own, not a side
//     effect of lifting the ceiling.
//   * a TWO-AXIS split when that single axis is too short, which for 3D means
//     splitting y and z and leaving x whole.
//
// The two-axis fallback is what lifts the 3D ceiling, and it is only used for
// 3D. For 2D there is nothing to fall back to: Nz == 1, so z cannot be split,
// and the bound below reduces to min(Nx, Ny) whether or not x is split too.
// Measured (tests/test_m2_multiaxis.cxx and the probes in the commit message):
// a 64x2 plane over 4 ranks fails for EVERY layout, including {2,2,1} and
// {4,1,1}.
//
// `what` names the calling backend in the refusal message.
std::array<int, 3> choose_proc_grid(const heffte::box3d<int>& world, int np,
                                    bool is_2d, const char* what) {
  if (is_2d) {
    return {1, np, 1};
  }
  if (np <= world.size[2]) {
    return {1, 1, np};
  }
  // z is too short for one rank per plane: split y and z, leaving x whole.
  // direction_1d == 0 is the axis left whole.
  try {
    return heffte::make_procgrid2d(world, 0, heffte::make_procgrid(np));
  } catch (const std::exception&) {
    throw std::invalid_argument(
        std::string(what) + ": " + std::to_string(np) +
        " ranks cannot be laid out on a " + std::to_string(world.size[0]) +
        "x" + std::to_string(world.size[1]) + "x" +
        std::to_string(world.size[2]) +
        " grid without leaving a rank with an empty box, and heFFTe's transform "
        "segfaults on an empty pencil (measured).");
  }
}

// Build the pencil decomposition of a global (Nx, Ny, Nz) grid and return the
// heFFTe c2c plan for THIS rank's pencil.
//
// The plan is built with the same box for inbox and outbox, so the spectral
// buffer keeps the real-space shape and no transpose is exposed to callers.
pencil_fft_t make_pencil_fft(int Nx, int Ny, int Nz, void* mpi_comm) {
  if (Nx <= 0 || Ny <= 0 || Nz <= 0) {
    throw std::invalid_argument(
        "HeffteBackendC2C: Nx, Ny and Nz must be positive");
  }

  // Reinterpreting because this is the documented void* <-> MPI_Comm boundary
  // in the FFT interface (keeps mpi.h out of public headers).
  const MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &np);

  const std::array<int, 3> order{0, 1, 2};  // axis 0 is fast/contiguous
  const heffte::box3d<int> world({0, 0, 0}, {Nx - 1, Ny - 1, Nz - 1}, order);

  // The real ceiling. heFFTe's pencils algorithm runs the three 1-D transforms
  // in turn and RESHAPES the data before each one so that every rank holds
  // whole lines along the current axis. A reshape to axis a must distribute the
  // other two axes among np ranks, so
  //
  //     np <= min(Ny*Nz, Nx*Nz, Nx*Ny)      (the x, y and z line counts)
  //
  // and exceeding it throws from inside heFFTe's plan builder (measured).
  //
  // This is much weaker than what this code used to enforce for 3D -- np <= Nz,
  // which is only the no-empty-box condition for the z-only split. Measured on
  // a 64x64x4 grid: np <= 4 before, np <= 256 now. For 2D (Nz == 1) the bound
  // reduces to min(Nx, Ny), i.e. exactly the old guard: with a single plane
  // there are only Ny lines to distribute, so a 2D run gains nothing from a
  // two-axis split and none is possible.
  //
  // The other constraint is that no rank may own an EMPTY box: heFFTe's
  // compute_transform SEGFAULTS on a pencil with 0 cells. Everything on our
  // side can REPRESENT an empty rank (Field accepts a zero extent, for_each_*
  // is a no-op on an empty slab, the writers and the checkpoint skip it, and
  // lyapunov() reduces zero contributions), but the transform is collective,
  // so an idle rank cannot simply skip it. choose_proc_grid() therefore never
  // creates one -- that is what the two-axis fallback is for.
  const int max_ranks = std::min({Ny * Nz, Nx * Nz, Nx * Ny});
  if (np > max_ranks) {
    throw std::invalid_argument(
        "HeffteBackendC2C: " + std::to_string(np) + " ranks on a " +
        std::to_string(Nx) + "x" + std::to_string(Ny) + "x" +
        std::to_string(Nz) +
        " grid: heFFTe reshapes to whole 1-D lines before each transform, so np"
        " cannot exceed min(Ny*Nz, Nx*Nz, Nx*Ny) = " +
        std::to_string(max_ranks) +
        " (measured: a larger np throws inside heFFTe's plan builder).");
  }

  const std::array<int, 3> pgrid =
      choose_proc_grid(world, np, Nz == 1, "HeffteBackendC2C");

  // make_pencils(..., dimension, source, order) short-circuits to a
  // plain reorder for these sources, so it is a no-op here and we call
  // split_world directly (see the header for the full note).
  const std::vector<heffte::box3d<int>> pencils =
      heffte::split_world(world, pgrid);

  if (rank < 0 || rank >= static_cast<int>(pencils.size())) {
    throw std::runtime_error(
        "HeffteBackendC2C: this rank has no pencil in the decomposition");
  }
  return pencil_fft_t(pencils[static_cast<std::size_t>(rank)],
                      pencils[static_cast<std::size_t>(rank)], comm);
}

// Build the pencil decomposition of a global (Nx, Ny, Nz) grid and return the
// heFFTe r2c plan for THIS rank's pencil (half spectrum along x).
//
// The real box is the usual pencil split; the spectral box is built by
// splitting `world.r2c(0)` with the SAME process grid. That is valid only
// because the grid never splits x: splitting each inbox first and halving each
// piece would move the low corner and disagree with heFFTe's
// `world_in.r2c(dir) == world_out` plan assertion (which is an `assert`, so in
// Release a wrong outbox is a wrong answer, not a diagnostic).
pencil_r2c_fft_t make_pencil_r2c_fft(int Nx, int Ny, int Nz, void* mpi_comm) {
  if (Nx <= 0 || Ny <= 0 || Nz <= 0) {
    throw std::invalid_argument(
        "HeffteBackendR2C: Nx, Ny and Nz must be positive");
  }

  const MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &np);

  const std::array<int, 3> order{0, 1, 2};  // axis 0 is fast/contiguous
  const heffte::box3d<int> world({0, 0, 0}, {Nx - 1, Ny - 1, Nz - 1}, order);

  // The r2c ceiling. The x-pass runs on the REAL box and needs whole x lines
  // (Ny*Nz of them); the y and z passes run on the HALVED box, whose y-lines
  // are `(Nx/2+1)*Nz` and whose z-lines are `(Nx/2+1)*Ny`. So
  //
  //     np <= min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)
  //
  // which for 2D (Nz == 1) collapses to min(Ny, Nx/2+1). Exceeding it throws
  // from inside heFFTe's plan builder, so it is refused loud and early.
  const int half = Nx / 2 + 1;
  const int max_ranks = std::min({Ny * Nz, half * Nz, half * Ny});
  if (np > max_ranks) {
    throw std::invalid_argument(
        "HeffteBackendR2C: " + std::to_string(np) + " ranks on a " +
        std::to_string(Nx) + "x" + std::to_string(Ny) + "x" +
        std::to_string(Nz) +
        " grid: the r2c half spectrum runs the y and z passes on the halved "
        "box, so np cannot exceed min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny) = " +
        std::to_string(max_ranks) +
        " (measured: a larger np throws inside heFFTe's plan builder).");
  }

  const std::array<int, 3> pgrid =
      choose_proc_grid(world, np, Nz == 1, "HeffteBackendR2C");

  // The D2 invariant, made structural: the r2c half spectrum is along x, so a
  // process grid that split x would both break the outbox low-corner rule and
  // make forward/inverse disagree with SpectralGrid's global-mode origins.
  if (pgrid[0] != 1) {
    throw std::invalid_argument(
        "HeffteBackendR2C: the process grid (" + std::to_string(pgrid[0]) +
        ", " + std::to_string(pgrid[1]) + ", " + std::to_string(pgrid[2]) +
        ") would split x; the r2c half spectrum requires the full x range on "
        "every rank");
  }

  const std::vector<heffte::box3d<int>> real_boxes =
      heffte::split_world(world, pgrid);
  // NOT r2c of each inbox: split the r2c'd WORLD with the same grid (see the
  // function comment).
  const std::vector<heffte::box3d<int>> complex_boxes =
      heffte::split_world(world.r2c(0), pgrid);

  if (rank < 0 || rank >= static_cast<int>(real_boxes.size()) ||
      rank >= static_cast<int>(complex_boxes.size())) {
    throw std::runtime_error(
        "HeffteBackendR2C: this rank has no pencil in the decomposition");
  }

  // Never create an empty pencil on EITHER box: heFFTe's compute_transform
  // segfaults on one (measured), and split_world does not validate.
  for (const heffte::box3d<int>& b : real_boxes) {
    if (b.count() <= 0) {
      throw std::invalid_argument(
          "HeffteBackendR2C: the decomposition would leave a rank with an "
          "empty real box, and heFFTe's transform segfaults on an empty pencil "
          "(measured).");
    }
  }
  for (const heffte::box3d<int>& b : complex_boxes) {
    if (b.count() <= 0) {
      throw std::invalid_argument(
          "HeffteBackendR2C: the decomposition would leave a rank with an "
          "empty spectral box, and heFFTe's transform segfaults on an empty "
          "pencil (measured).");
    }
  }

  const heffte::box3d<int>& real_box =
      real_boxes[static_cast<std::size_t>(rank)];
  const heffte::box3d<int>& complex_box =
      complex_boxes[static_cast<std::size_t>(rank)];
  if (complex_box.low != real_box.low) {
    throw std::invalid_argument(
        "HeffteBackendR2C: r2c requires outbox_low == inbox_low; x must never "
        "be split");
  }

  return pencil_r2c_fft_t(real_box, complex_box, /*r2c_direction=*/0, comm);
}

}  // namespace

HeffteBackendC2C::HeffteBackendC2C(int Nx, int Ny, int Nz, void* mpi_comm)
    : Nx_(Nx), Ny_(Ny), Nz_(Nz), fft_(make_pencil_fft(Nx, Ny, Nz, mpi_comm)) {
  const std::size_t local = static_cast<std::size_t>(size_inbox());
  forward_scratch_.assign(local, std::complex<double>(0.0, 0.0));
  real_scratch_.assign(local, std::complex<double>(0.0, 0.0));
  workspace_.assign(fft_.size_workspace(), std::complex<double>(0.0, 0.0));
}

int HeffteBackendC2C::half_axis() const { return -1; }

std::array<int, 3> HeffteBackendC2C::inbox_low() const {
  return {fft_.inbox().low[0], fft_.inbox().low[1], fft_.inbox().low[2]};
}
std::array<int, 3> HeffteBackendC2C::inbox_high() const {
  return {fft_.inbox().high[0], fft_.inbox().high[1], fft_.inbox().high[2]};
}
int HeffteBackendC2C::size_inbox() const {
  return static_cast<int>(fft_.inbox().count());
}

std::array<int, 3> HeffteBackendC2C::outbox_low() const {
  return {fft_.outbox().low[0], fft_.outbox().low[1], fft_.outbox().low[2]};
}
std::array<int, 3> HeffteBackendC2C::outbox_high() const {
  return {fft_.outbox().high[0], fft_.outbox().high[1], fft_.outbox().high[2]};
}
int HeffteBackendC2C::size_outbox() const {
  return static_cast<int>(fft_.outbox().count());
}

void HeffteBackendC2C::forward(const double* in, std::complex<double>* out) {
  // Embed the real field as a complex one with zero imaginary part: the c2c
  // plan takes complex input. The scratch is this rank's inbox-sized buffer,
  // allocated once in the constructor.
  for (std::size_t i = 0; i < forward_scratch_.size(); ++i) {
    forward_scratch_[i] = std::complex<double>(in[i], 0.0);
  }
  fft_.forward(forward_scratch_.data(), out, workspace_.data(),
               heffte::scale::none);
}

void HeffteBackendC2C::inverse(const std::complex<double>* in, double* out) {
  // heFFTe's `scale::full` applies the GLOBAL 1/(Nx*Ny*Nz) normalisation.
  fft_.backward(in, real_scratch_.data(), workspace_.data(),
                heffte::scale::full);
  for (std::size_t i = 0; i < real_scratch_.size(); ++i) {
    out[i] = real_scratch_[i].real();
  }
}

HeffteBackendR2C::HeffteBackendR2C(int Nx, int Ny, int Nz, void* mpi_comm)
    : Nx_(Nx),
      Ny_(Ny),
      Nz_(Nz),
      fft_(make_pencil_r2c_fft(Nx, Ny, Nz, mpi_comm)) {
  // Forward staging: heFFTe's FFTW r2c executor overwrites the real input it
  // is handed when it performs no reshape of its own (the single-pencil line
  // case, np == 1 and Ny == Nz == 1; measured 2026-11-09, 2048/2048 elements
  // rewritten). The public contract is that `forward` reads its input, so it
  // is given this copy instead of the caller's array. See forward().
  const std::size_t local = static_cast<std::size_t>(size_inbox());
  real_in_scratch_.assign(local, 0.0);
  workspace_.assign(fft_.size_workspace(), std::complex<double>(0.0, 0.0));
}

int HeffteBackendR2C::half_axis() const { return 0; }

std::array<int, 3> HeffteBackendR2C::inbox_low() const {
  return {fft_.inbox().low[0], fft_.inbox().low[1], fft_.inbox().low[2]};
}
std::array<int, 3> HeffteBackendR2C::inbox_high() const {
  return {fft_.inbox().high[0], fft_.inbox().high[1], fft_.inbox().high[2]};
}
int HeffteBackendR2C::size_inbox() const {
  return static_cast<int>(fft_.inbox().count());
}

std::array<int, 3> HeffteBackendR2C::outbox_low() const {
  return {fft_.outbox().low[0], fft_.outbox().low[1], fft_.outbox().low[2]};
}
std::array<int, 3> HeffteBackendR2C::outbox_high() const {
  return {fft_.outbox().high[0], fft_.outbox().high[1], fft_.outbox().high[2]};
}
int HeffteBackendR2C::size_outbox() const {
  return static_cast<int>(fft_.outbox().count());
}

void HeffteBackendR2C::forward(const double* in, std::complex<double>* out) {
  // Copy the reals into the backend-owned scratch BEFORE transforming: FFTW's
  // r2c executor writes on the real input heFFTe hands it whenever no reshape
  // stage intervenes -- the np == 1, Ny == Nz == 1 line case (measured
  // 2026-11-09: 2048 of 2048 input elements rewritten). The caller's array is
  // contractually read-only (FftBackend::forward), so it never reaches FFTW.
  // Pinned by `fft.r2c_input_preserved`.
  std::copy(in, in + real_in_scratch_.size(), real_in_scratch_.begin());
  // Real in, complex half-spectrum out, unnormalised exactly like the c2c plan.
  fft_.forward(real_in_scratch_.data(), out, workspace_.data(),
               heffte::scale::none);
}

void HeffteBackendR2C::inverse(const std::complex<double>* in, double* out) {
  // `scale::full` is 1/(Nx*Ny*Nz) of the REAL box (heFFTe's plan carries the
  // real index count), and backward writes doubles directly: no scratch.
  fft_.backward(in, out, workspace_.data(), heffte::scale::full);
}

std::unique_ptr<FftBackend> make_heffte_backend_c2c(int Nx, int Ny, int Nz,
                                                     void* mpi_comm) {
  return std::make_unique<HeffteBackendC2C>(Nx, Ny, Nz, mpi_comm);
}

std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(int Nx, int Ny,
                                                        void* mpi_comm) {
  return make_heffte_backend_c2c(Nx, Ny, 1, mpi_comm);
}

std::unique_ptr<FftBackend> make_heffte_backend_r2c(int Nx, int Ny, int Nz,
                                                     void* mpi_comm) {
  return std::make_unique<HeffteBackendR2C>(Nx, Ny, Nz, mpi_comm);
}

std::unique_ptr<FftBackend> make_heffte_backend_2d_r2c(int Nx, int Ny,
                                                        void* mpi_comm) {
  return make_heffte_backend_r2c(Nx, Ny, 1, mpi_comm);
}

std::unique_ptr<FftBackend> make_heffte_backend(FftKind kind, int Nx, int Ny,
                                                int Nz, void* mpi_comm) {
  switch (kind) {
    case FftKind::C2C:
      return make_heffte_backend_c2c(Nx, Ny, Nz, mpi_comm);
    case FftKind::R2C:
      return make_heffte_backend_r2c(Nx, Ny, Nz, mpi_comm);
  }
  throw std::invalid_argument(
      "make_heffte_backend: unknown FftKind value");
}

}  // namespace alouette
