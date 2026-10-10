// HeffteBackend.cxx — definitions for the heFFTe-backed c2c FFT with an
// MPI pencil decomposition.
//
// heFFTe 2.4.1 API:
//   heffte::fft3d<backend_tag> fft(inbox, outbox, comm);   // fft2d is this with Nz=1
//   fft.forward(in, out);
//   fft.backward(in, out, heffte::scale::full);   // full = 1/N normalisation
//
// For c2c the inbox and outbox are identical in shape; the layout is
// FFTW-style with axis 0 the fastest-varying (contiguous) index.
//
// Real fields are embedded as complex with zero imaginary part (M0's
// choice, unchanged since); a true r2c path is a later milestone.

#include "alouette/fft/HeffteBackend.h"

#include <heffte.h>
#include <mpi.h>

#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

namespace {

using pencil_fft_t = HeffteBackendC2C::fft_t;

// Build the pencil decomposition of a global (Nx, Ny, Nz) grid and return the
// heFFTe plan for THIS rank's pencil.
//
// 2D (Nz == 1) splits along y and spans x; 3D splits along z and spans x and
// y. Either way the plan is built with the same box for inbox and outbox, so
// the spectral buffer keeps the real-space shape.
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

  // Split axis: y for a 2D problem, z for 3D.
  const std::array<int, 3> pgrid =
      (Nz == 1) ? std::array<int, 3>{1, np, 1} : std::array<int, 3>{1, 1, np};

  // The axes the pencils SPAN (x for 2D, the x-y plane for 3D) must have at
  // least np points, because heFFTe reshapes the pencils across all ranks to
  // run the remaining 1-D transforms.
  //
  // The SPLIT axis (y for 2D, z for 3D) is bounded too, but for a different
  // reason: it is a limitation of heFFTe, not of this code. Everything on our
  // side now REPRESENTS an empty rank -- Field accepts a zero extent,
  // for_each_* is a no-op on an empty slab, the writers and the checkpoint skip
  // it, and lyapunov() reduces zero contributions. But heFFTe's
  // compute_transform SEGFAULTS on a rank whose pencil has 0 cells (measured:
  // np=4 with Ny=2, ranks 2 and 3 get local=(64,0,1) and the transform crashes
  // inside libheffte). So the decomposition must not create one. Revisit when
  // heFFTe (or its successor) can transform an empty pencil.
  const int split_extent = (Nz == 1) ? Ny : Nz;
  if (np > split_extent) {
    throw std::invalid_argument(
        "HeffteBackendC2C: the communicator has " + std::to_string(np) +
        " ranks but the decomposition splits an axis with only " +
        std::to_string(split_extent) +
        " points. An empty pencil would be needed, and heFFTe's transform "
        "segfaults on one (measured), so np <= " +
        std::to_string(split_extent) + " is required.");
  }
  if (Nz == 1) {
    if (np > Nx) {
      throw std::invalid_argument(
          "HeffteBackendC2C: the communicator has " + std::to_string(np) +
          " ranks but the grid has only Nx=" + std::to_string(Nx) +
          " points along the x axis, which the y-split pencils span; np <= Nx"
          " is required.");
    }
  } else if (np > Nx * Ny) {
    throw std::invalid_argument(
        "HeffteBackendC2C: the communicator has " + std::to_string(np) +
        " ranks but the grid has only Nx*Ny=" + std::to_string(Nx * Ny) +
        " cells in the plane the z-split pencils span.");
  }

  // Note that make_pencils(..., dimension, source, order) short-circuits to a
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

}  // namespace

HeffteBackendC2C::HeffteBackendC2C(int Nx, int Ny, int Nz, void* mpi_comm)
    : Nx_(Nx), Ny_(Ny), Nz_(Nz), fft_(make_pencil_fft(Nx, Ny, Nz, mpi_comm)) {
  const std::size_t local = static_cast<std::size_t>(size_inbox());
  real_scratch_.assign(local, std::complex<double>(0.0, 0.0));
  workspace_.assign(fft_.size_workspace(), std::complex<double>(0.0, 0.0));
}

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

void HeffteBackendC2C::forward(const std::complex<double>* in,
                               std::complex<double>* out) {
  fft_.forward(in, out, workspace_.data());
}

void HeffteBackendC2C::inverse(const std::complex<double>* in, double* out) {
  // heFFTe's `scale::full` applies the GLOBAL 1/(Nx*Ny*Nz) normalisation.
  fft_.backward(in, real_scratch_.data(), workspace_.data(),
                heffte::scale::full);
  for (std::size_t i = 0; i < real_scratch_.size(); ++i) {
    out[i] = real_scratch_[i].real();
  }
}

std::unique_ptr<FftBackend> make_heffte_backend_c2c(int Nx, int Ny, int Nz,
                                                     void* mpi_comm) {
  return std::make_unique<HeffteBackendC2C>(Nx, Ny, Nz, mpi_comm);
}

std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(int Nx, int Ny,
                                                        void* mpi_comm) {
  return make_heffte_backend_c2c(Nx, Ny, 1, mpi_comm);
}

}  // namespace alouette
