// HeffteBackend.cxx — definitions for the heFFTe-backed 2D c2c FFT.
//
// heFFTe 2.4.1 API:
//   heffte::fft2d<backend_tag> fft(inbox, outbox, comm);
//   fft.forward(in, out);
//   fft.backward(in, out, heffte::scale::full);   // full = 1/N normalisation
//
// For c2c the inbox and outbox are identical in shape; the layout is
// FFTW-style with axis 0 the slowest-varying index (contiguous in memory).
//
// M0 uses c2c for the whole pipeline (real fields are embedded as
// complex with zero imaginary part). M1 will add a true r2c path; the
// inverse() method already returns a real buffer by copying the real
// parts of the c2c backward result.

#include "alouette/fft/HeffteBackend.h"

#include <heffte.h>
#include <mpi.h>

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

namespace alouette {

HeffteBackend2DC2C::HeffteBackend2DC2C(int Nx, int Ny, void* mpi_comm)
    : fft_(/*inbox=*/heffte::box2d<>(std::array<int, 2>{0, 0},
                                     std::array<int, 2>{Nx - 1, Ny - 1}),
           /*outbox=*/heffte::box2d<>(std::array<int, 2>{0, 0},
                                      std::array<int, 2>{Nx - 1, Ny - 1}),
           // reinterpreting because this is the documented void* <-> MPI_Comm
           // boundary in the FFT interface (keeps mpi.h out of public headers).
           reinterpret_cast<MPI_Comm>(mpi_comm)),
      Nx_(Nx),
      Ny_(Ny),
      scratch_(static_cast<std::size_t>(Nx) * static_cast<std::size_t>(Ny)) {}

std::array<int, 2> HeffteBackend2DC2C::inbox_low() const { return {0, 0}; }
std::array<int, 2> HeffteBackend2DC2C::inbox_high() const {
  return {Nx_ - 1, Ny_ - 1};
}
int HeffteBackend2DC2C::size_inbox() const { return Nx_ * Ny_; }

std::array<int, 2> HeffteBackend2DC2C::outbox_low() const { return {0, 0}; }
std::array<int, 2> HeffteBackend2DC2C::outbox_high() const {
  return {Nx_ - 1, Ny_ - 1};
}
int HeffteBackend2DC2C::size_outbox() const { return Nx_ * Ny_; }

void HeffteBackend2DC2C::forward(const std::complex<double>* in,
                                   std::complex<double>* out) {
  fft_.forward(in, out);
}

void HeffteBackend2DC2C::inverse(const std::complex<double>* in,
                                   double* out) {
  // heFFTe's `scale::full` applies the 1/N normalisation.
  fft_.backward(in, scratch_.data(), heffte::scale::full);
  for (std::size_t i = 0; i < scratch_.size(); ++i) {
    out[i] = scratch_[i].real();
  }
}

std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(int Nx, int Ny,
                                                         void* mpi_comm) {
  return std::make_unique<HeffteBackend2DC2C>(Nx, Ny, mpi_comm);
}

}  // namespace alouette
