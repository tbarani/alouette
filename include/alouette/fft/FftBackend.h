// FftBackend: abstract 2D c2c Fourier transform interface (M0).
//
// M0 uses complex-to-complex 2D FFT to validate the pipeline.
// M1 will extend with a real-to-complex path; M2 with the MPI pencil
// decomposition. The interface is intentionally narrow.
//
// All methods take raw pointers because heFFTe (and FFTW) work with
// contiguous buffers; callers pass Field<T>::data(). This header has no
// backend dependency.
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <memory>

namespace alouette {

class FftBackend {
 public:
  virtual ~FftBackend() = default;

  // Local box of the real-space input (this rank's owned cells).
  virtual std::array<int, 2> inbox_low() const = 0;
  virtual std::array<int, 2> inbox_high() const = 0;
  virtual int size_inbox() const = 0;

  // Local box of the spectral output (this rank's owned cells).
  // For a c2c 2D FFT the spectral box has the same shape as the real box.
  virtual std::array<int, 2> outbox_low() const = 0;
  virtual std::array<int, 2> outbox_high() const = 0;
  virtual int size_outbox() const = 0;

  // forward (real -> spectral) and inverse (spectral -> real, with 1/N).
  virtual void forward(const std::complex<double>* in,
                       std::complex<double>* out) = 0;
  virtual void inverse(const std::complex<double>* in,
                       double* out) = 0;
};

// HeFFTe-backed factory. Single-rank (np=1) for M0; multi-rank factory
// will be added in M2.
std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(
    int Nx, int Ny, void* mpi_comm);

}  // namespace alouette
