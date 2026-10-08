// HeffteBackend.h — heFFTe-backed 2D c2c FFT, MPI pencil decomposition (M2).
//
// M0 ownered the FULL GLOBAL world box on every MPI rank. That is a
// replicated transform: it is numerically correct at any np (which is why the
// M1 suite passes unchanged at np>1) but every rank holds the whole grid, so
// it scales nothing and silently assumes all ranks agree. M2 replaces it with
// a genuine pencil decomposition.
//
// Decomposition (M2, verified experimentally):
//   * the global world box is split along the y axis into `np` pencils, each
//     spanning the full x range (axis 0);
//   * `fft2d` is constructed with the SAME box for inbox and outbox, so the
//     spectral buffer has the same shape and the same (low, high) extents as
//     the real-space buffer — no transpose is exposed to callers;
//   * the local layout is axis-0-contiguous, i.e. the row stride is the LOCAL
//     nx, not the global Nx;
//   * the global index of a local entry (i, j) is
//         gx = inbox.low[0] + i,  gy = inbox.low[1] + j
//     and its FFT frequency is signed_mode(g, N);
//   * heFFTe's `scale::full` normalises by the GLOBAL Nx*Ny.
//
// Deliberately NOT used: `heffte::make_pencils(..., dimension=0, source,
// order)` where source = split_world(world, {1,np,1}). `is_pencils()` is
// already true for such a source, so `make_pencils` short-circuits to a plain
// reorder and returns exactly `split_world`'s boxes — the call is dead weight
// and its argument `make_procgrid(np)` is inert. We call `split_world`
// directly.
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

// Concrete heFFTe-backed 2D c2c FFT distributed over an MPI communicator.
// The class is in the public namespace so it can be tested directly, but
// production code goes through the make_heffte_backend_2d_c2c factory.
class HeffteBackend2DC2C final : public FftBackend {
 public:
  using fft_t = heffte::fft2d<heffte_backend_t>;

  // Build the pencil decomposition of a global (Nx, Ny) grid over `mpi_comm`.
  // Throws std::invalid_argument if the communicator has more ranks than Nx
  // (see the ctor notes in the .cxx for why the constraint is on Nx).
  HeffteBackend2DC2C(int Nx, int Ny, void* mpi_comm);

  // Local box of the real-space input (this rank's owned cells), global index.
  std::array<int, 2> inbox_low() const override;
  std::array<int, 2> inbox_high() const override;
  int size_inbox() const override;

  std::array<int, 2> outbox_low() const override;
  std::array<int, 2> outbox_high() const override;
  int size_outbox() const override;

  // complex in / complex out.
  void forward(const std::complex<double>* in,
               std::complex<double>* out) override;

  // heFFTe's `scale::full` applies the GLOBAL 1/(Nx*Ny) normalisation
  // internally; we copy the real parts into the output buffer.
  void inverse(const std::complex<double>* in, double* out) override;

 private:
  int Nx_{0};  // global extents
  int Ny_{0};
  fft_t fft_;
  std::vector<std::complex<double>> real_scratch_;  // size inbox().count()
  std::vector<std::complex<double>> workspace_;     // size fft_.size_workspace()
};

// Factory declared in FftBackend.h, defined in HeffteBackend.cxx.
std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(int Nx, int Ny,
                                                        void* mpi_comm);

}  // namespace alouette
