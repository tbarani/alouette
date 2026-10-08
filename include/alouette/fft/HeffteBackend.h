// HeffteBackend.h — heFFTe-backed concrete 2D c2c FFT, single-rank (M0).
//
// M0 uses c2c for the whole pipeline. M1 will add a true r2c path.
// M2 will turn this into the multi-rank pencil-decomposition backend.

#pragma once

#include "alouette/fft/FftBackend.h"

// heFFTe is included here (not just in the .cxx) so that the
// `fft_t fft_;` member below is a complete type at every TU that
// instantiates this class. Without this, out-of-line member
// definitions in the .cxx fail with "fft_ was not declared".
#include <heffte.h>

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

namespace alouette {

// Prefer the FFTW backend (it is what the spack env is built with); fall
// back to whatever heFFTe considers the default CPU backend.
#if defined(Heffte_ENABLE_FFTW)
using heffte_backend_t = heffte::backend::fftw;
#else
using heffte_backend_t = heffte::backend::default_backend<heffte::tag::cpu>::type;
#endif

// Concrete heFFTe-backed 2D c2c FFT. The class is in the public namespace
// so it can be tested directly, but production code goes through the
// make_heffte_backend_2d_c2c factory.
class HeffteBackend2DC2C final : public FftBackend {
 public:
  using fft_t = heffte::fft2d<heffte_backend_t>;

  HeffteBackend2DC2C(int Nx, int Ny, void* mpi_comm);

  std::array<int, 2> inbox_low() const override;
  std::array<int, 2> inbox_high() const override;
  int size_inbox() const override;

  std::array<int, 2> outbox_low() const override;
  std::array<int, 2> outbox_high() const override;
  int size_outbox() const override;

  void forward(const std::complex<double>* in,
               std::complex<double>* out) override;

  // heFFTe's `scale::full` applies the 1/N normalisation internally;
  // we copy the real parts into the output buffer.
  void inverse(const std::complex<double>* in, double* out) override;

 private:
  fft_t fft_;
  int Nx_;
  int Ny_;
  std::vector<std::complex<double>> scratch_;
};

// Factory declared in FftBackend.h, defined in HeffteBackend.cxx.
std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(int Nx, int Ny,
                                                         void* mpi_comm);

}  // namespace alouette
