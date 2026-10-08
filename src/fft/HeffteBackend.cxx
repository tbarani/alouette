// HeffteBackend.cxx — definitions for the heFFTe-backed 2D c2c FFT with an
// MPI pencil decomposition.
//
// heFFTe 2.4.1 API:
//   heffte::fft2d<backend_tag> fft(inbox, outbox, comm);
//   fft.forward(in, out);
//   fft.backward(in, out, heffte::scale::full);   // full = 1/N normalisation
//
// For c2c the inbox and outbox are identical in shape; the layout is
// FFTW-style with axis 0 the slowest-varying index (contiguous in memory).
//
// Real fields are embedded as complex with zero imaginary part (M0's
// choice, unchanged in M1/M2); a true r2c path is a later milestone.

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

using pencil_fft_t = HeffteBackend2DC2C::fft_t;

// Build the pencil decomposition of a global (Nx, Ny) grid and return the
// heFFTe plan for THIS rank's pencil.
//
// The global world box is split along y into `np` pencils, each spanning the
// full x range; the plan is built with the same box for inbox and outbox, so
// the spectral buffer keeps the real-space shape.
pencil_fft_t make_pencil_fft(int Nx, int Ny, void* mpi_comm) {
  if (Nx <= 0 || Ny <= 0) {
    throw std::invalid_argument(
        "HeffteBackend2DC2C: Nx and Ny must be positive");
  }

  // Reinterpreting because this is the documented void* <-> MPI_Comm boundary
  // in the FFT interface (keeps mpi.h out of public headers).
  const MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &np);

  // The feasibility constraint is on Nx -- the axis the pencils SPAN -- not Ny
  // (the axis they are split along). heFFTe reshapes the y-pencils into
  // x-pencils to run the x-direction 1-D transforms, and that reshape splits
  // x across all ranks, so it needs np <= Nx.
  //
  // With np <= Nx but np > Ny the transform still works; it just leaves
  // `np - Ny` ranks with empty pencils, i.e. idle. That is a scaling problem,
  // not a correctness one, and every consumer here copes with zero extents.
  if (np > Nx) {
    throw std::invalid_argument(
        "HeffteBackend2DC2C: the communicator has " + std::to_string(np) +
        " ranks but the grid has only Nx=" + std::to_string(Nx) +
        " points along the (un-split) x axis. The pencils span x, so np <= Nx"
        " is required.");
  }

  const std::array<int, 3> order{0, 1, 2};  // axis 0 is fast/contiguous
  // The full 2D world grid; the third dimension has extent 1, exactly what
  // heffte::box2d builds.
  const heffte::box3d<int> world({0, 0, 0}, {Nx - 1, Ny - 1, 0}, order);

  // Split along y into np pencils, each spanning the full x range. Note that
  // make_pencils(..., dimension=0, source, order) short-circuits to a plain
  // reorder when the source is already a y-split, so it is a no-op here and we
  // call split_world directly (see the header for the full note).
  const std::vector<heffte::box3d<int>> pencils =
      heffte::split_world(world, std::array<int, 3>{1, np, 1});

  if (rank < 0 || rank >= static_cast<int>(pencils.size())) {
    throw std::runtime_error(
        "HeffteBackend2DC2C: this rank has no pencil in the decomposition");
  }
  return pencil_fft_t(pencils[static_cast<std::size_t>(rank)],
                      pencils[static_cast<std::size_t>(rank)], comm);
}

}  // namespace

HeffteBackend2DC2C::HeffteBackend2DC2C(int Nx, int Ny, void* mpi_comm)
    : Nx_(Nx), Ny_(Ny), fft_(make_pencil_fft(Nx, Ny, mpi_comm)) {
  const std::size_t local = static_cast<std::size_t>(size_inbox());
  real_scratch_.assign(local, std::complex<double>(0.0, 0.0));
  workspace_.assign(fft_.size_workspace(), std::complex<double>(0.0, 0.0));
}

std::array<int, 2> HeffteBackend2DC2C::inbox_low() const {
  return {fft_.inbox().low[0], fft_.inbox().low[1]};
}
std::array<int, 2> HeffteBackend2DC2C::inbox_high() const {
  return {fft_.inbox().high[0], fft_.inbox().high[1]};
}
int HeffteBackend2DC2C::size_inbox() const {
  return static_cast<int>(fft_.inbox().count());
}

std::array<int, 2> HeffteBackend2DC2C::outbox_low() const {
  return {fft_.outbox().low[0], fft_.outbox().low[1]};
}
std::array<int, 2> HeffteBackend2DC2C::outbox_high() const {
  return {fft_.outbox().high[0], fft_.outbox().high[1]};
}
int HeffteBackend2DC2C::size_outbox() const {
  return static_cast<int>(fft_.outbox().count());
}

void HeffteBackend2DC2C::forward(const std::complex<double>* in,
                                 std::complex<double>* out) {
  fft_.forward(in, out, workspace_.data());
}

void HeffteBackend2DC2C::inverse(const std::complex<double>* in,
                                 double* out) {
  // heFFTe's `scale::full` applies the GLOBAL 1/(Nx*Ny) normalisation.
  fft_.backward(in, real_scratch_.data(), workspace_.data(), heffte::scale::full);
  for (std::size_t i = 0; i < real_scratch_.size(); ++i) {
    out[i] = real_scratch_[i].real();
  }
}

std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(int Nx, int Ny,
                                                        void* mpi_comm) {
  return std::make_unique<HeffteBackend2DC2C>(Nx, Ny, mpi_comm);
}

}  // namespace alouette
