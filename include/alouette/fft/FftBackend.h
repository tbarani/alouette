// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FftBackend.h
 * \brief FftBackend: abstract c2c Fourier transform interface over a 3D box.
 * \author Tommaso Barani
 *
 * The interface is 3D; a 2D problem is Nz = 1 (a single plane), exactly as
 * heFFTe models it (`heffte::fft2d` is an alias of `heffte::fft3d`). The 2D
 * factory `make_heffte_backend_2d_c2c` is kept and forwards with Nz = 1.
 *
 * All methods take raw pointers because heFFTe (and FFTW) work with
 * contiguous buffers; callers pass Field<T>::data(). This header has no
 * backend dependency.
 */
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <memory>

namespace alouette {

/**
 * \brief Abstract c2c Fourier transform interface over a 3D box.
 *
 * The interface is 3D; a 2D problem is Nz = 1 (a single plane), exactly as
 * heFFTe models it (`heffte::fft2d` is an alias of `heffte::fft3d`). All
 * methods take raw pointers because heFFTe (and FFTW) work with contiguous
 * buffers; callers pass `Field<T>::data()`. This header has no backend
 * dependency.
 *
 * Because the transform is c2c there is no Hermitian half spectrum and hence
 * no Nyquist column to double; a real field is embedded as a complex one with
 * zero imaginary part. The forward transform is UNNORMALISED and the inverse
 * carries the full 1/N normalisation, so the round trip is exact and Parseval
 * holds under that convention (pinned by fft.roundtrip).
 *
 * Both transforms are COLLECTIVE over the communicator the backend was built
 * with: every rank must call them, including a rank that owns no cells.
 */
class FftBackend {
 public:
  /// Polymorphic base: backends are deleted through this pointer.
  virtual ~FftBackend() = default;

  /**
   * \brief Low corner of the local box of the real-space input (this rank's
   *        owned cells), in GLOBAL index space.
   *
   * For a 2D problem the third component is 0.
   *
   * \return The (x, y, z) indices of this rank's first owned cell, expressed in
   *         the global grid rather than as a local offset.
   */
  virtual std::array<int, 3> inbox_low() const = 0;
  /**
   * \brief High corner of the local box of the real-space input (this rank's
   *        owned cells), in GLOBAL index space.
   * \return The (x, y, z) indices of this rank's last owned cell (the box is
   *         inclusive on both ends), in the global grid.
   */
  virtual std::array<int, 3> inbox_high() const = 0;
  /**
   * \brief Number of real-space cells this rank owns.
   * \return The cell count of `inbox`, i.e. how many elements the inverse
   *         transform reads and writes on this rank.
   */
  virtual int size_inbox() const = 0;

  /**
   * \brief Low corner of the local box of the spectral output (this rank's
   *        owned cells), in GLOBAL index space.
   *
   * For a c2c transform the spectral box has the same shape as the real box,
   * so this coincides with `inbox_low()`.
   *
   * \return The (x, y, z) indices of this rank's first owned spectral cell.
   */
  virtual std::array<int, 3> outbox_low() const = 0;
  /**
   * \brief High corner of the local box of the spectral output (this rank's
   *        owned cells), in GLOBAL index space.
   *
   * For a c2c transform the spectral box has the same shape as the real box.
   *
   * \return The (x, y, z) indices of this rank's last owned spectral cell.
   */
  virtual std::array<int, 3> outbox_high() const = 0;
  /**
   * \brief Number of spectral cells this rank owns.
   * \return The cell count of `outbox`, i.e. how many `std::complex<double>`
   *         elements the forward transform writes and the inverse reads on this
   *         rank.
   */
  virtual int size_outbox() const = 0;

  /**
   * \brief Forward (real -> spectral) transform.
   *
   * The transform is unnormalised: the inverse applies the 1/N factor, so
   * forward followed by inverse returns the input exactly.
   *
   * \param in  Contiguous real-space input of at least `size_inbox()` complex
   *            elements.
   * \param out Contiguous spectral output of at least `size_outbox()` complex
   *            elements.
   */
  virtual void forward(const std::complex<double>* in,
                       std::complex<double>* out) = 0;
  /**
   * \brief Inverse (spectral -> real) transform, with the 1/N factor applied.
   *
   * The normalisation is the GLOBAL `Nx*Ny*Nz`, not this rank's cell count,
   * which is what makes the round trip and Parseval hold for a distributed
   * field. Only the real part is kept, so the real-space buffer is `double`.
   *
   * \param in  Contiguous spectral input of at least `size_outbox()` complex
   *            elements.
   * \param out Contiguous real-space output of at least `size_inbox()` `double`
   *            elements.
   */
  virtual void inverse(const std::complex<double>* in, double* out) = 0;
};

/**
 * \brief HeFFTe-backed c2c Fourier transform factory over a 3D box,
 *        distributed with an MPI pencil decomposition.
 * \param Nx       Global extent along axis 0 (the fast/contiguous axis).
 * \param Ny       Global extent along axis 1.
 * \param Nz       Global extent along axis 2; pass 1 for a 2D problem.
 * \param mpi_comm Communicator to decompose over, as an opaque `void*`
 *                 (`Runtime::mpi_comm()`); reinterpreted to `MPI_Comm` inside
 *                 the implementation so that `mpi.h` stays out of the public
 *                 headers.
 * \return A backend owning the plan for this rank's pencil.
 * \throws std::invalid_argument If the communicator has more ranks than the
 *         decomposition can span, or if an extent is not positive. heFFTe
 *         reshapes to whole 1-D lines before each of the three transforms, so
 *         the rank ceiling is `min(Ny*Nz, Nx*Nz, Nx*Ny)` (measured: a larger np
 *         throws inside heFFTe's plan builder).
 */
std::unique_ptr<FftBackend> make_heffte_backend_c2c(int Nx, int Ny, int Nz,
                                                     void* mpi_comm);

/**
 * \brief 2D convenience wrapper around make_heffte_backend_c2c (Nz = 1).
 * \param Nx       Global extent along axis 0 (the fast/contiguous axis).
 * \param Ny       Global extent along axis 1.
 * \param mpi_comm Communicator to decompose over, as an opaque `void*`.
 * \return A backend owning the plan for this rank's pencil.
 * \throws std::invalid_argument Same ceiling as the 3D factory, which for
 *         Nz = 1 collapses to `min(Nx, Ny)`: a single plane offers only `Ny`
 *         lines, so no layout beats the y-split.
 */
std::unique_ptr<FftBackend> make_heffte_backend_2d_c2c(int Nx, int Ny,
                                                        void* mpi_comm);

}  // namespace alouette
