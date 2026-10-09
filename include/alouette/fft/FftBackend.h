// FftBackend: abstract c2c Fourier transform interface over a 3D box.
//
// The interface is 3D; a 2D problem is Nz = 1 (a single plane), exactly as
// heFFTe models it (`heffte::fft2d` is an alias of `heffte::fft3d`). The 2D
// factory `make_heffte_backend_2d_c2c` is kept and forwards with Nz = 1.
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

  // Local box of the real-space input (this rank's owned cells), in GLOBAL
  // index space. For a 2D problem the third component is 0.
  virtual std::array<int, 3> inbox_low() const = 0;
  virtual std::array<int, 3> inbox_high() const = 0;
  virtual int size_inbox() const = 0;

  // Local box of the spectral output (this rank's owned cells).
  // For a c2c transform the spectral box has the same shape as the real box.
  virtual std::array<int, 3> outbox_low() const = 0;
  virtual std::array<int, 3> outbox_high() const = 0;
  virtual int size_outbox() const = 0;

  // forward (real -> spectral) and inverse (spectral -> real, with 1/N).
  virtual void forward(const std::complex<double>* in,
                       std::complex<double>* out) = 0;
  virtual void inverse(const std::complex<double>* in, double* out) = 0;
};

// HeFFTe-backed factory over a 3D box, distributed with an MPI pencil
// decomposition. Throws std::invalid_argument if the communicator has more
// ranks than the decomposition can span.
std::unique_ptr<FftBackend> make_heffte_backend_c2c(int Nx, int Ny, int Nz,
                                                     void* mpi_comm);

// 2D convenience wrapper (Nz = 1).
std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(int Nx, int Ny,
                                                        void* mpi_comm);

}  // namespace alouette
